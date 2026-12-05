# SenseNova U1.6 8B MoT

SenseNova U1.6 8B MoT is SenseNova's unified image model: one 42-layer transformer that reads pictures and writes them, both capabilities carried in the same file. Fizgig trains LoRAs on it, with previews, and this guide is where its setup, its sampling defaults and its limits are written down.

> **The card figures here were measured on 2026-12-05 on an RTX PRO 6000 Blackwell.** With previews on — the way a normal run goes — a step peaks at **12.0 GiB at 0.25 MP and 12.7 GiB at 1.0 MP** on the int8 form and **10.3 GiB** at 1.0 MP on the NF4 one (whole-card readings, now in `train_memory`). Both forms keep the base in the file's own INT8 ConvRot codes rather than decoding it, and that is what moved these numbers: the same two int8 cells read 19.1 GiB at both sizes on 4 Dec, when the preview path still decoded the understanding branch to bf16 for its prompts. The pair is no longer flat — 690 MiB between 0.25 and 1.0 MP, where it was 32 — because once the branch stops dominating, the picture's own 524 MiB shows through, the same span the previews-off cells (11.8 and 12.4 GiB) had always carried. The two precisions now sit 2.4 GiB apart rather than 168 MiB. Auto's ladder follows it: on a simulated 12 GiB card it plans nf4 with no swap and the run measures 10,699 MiB, on a 16 or 24 GiB one it plans int8 with no swap, and at 8 GiB the 4-bit form cannot stream at all so it plans int8 with 36 of the 42 blocks streamed — a plan, never run. A second picture adds 0.46 GiB (`batch_gb`). A LoRA trained here also loaded in ComfyUI's released template with no `lora key not loaded` lines and changed the picture. The records are in `user_data/gpu-figures/u16-card-figures.jsonl`. Step time, a reference loss curve and the render comparisons against the reference remain unmeasured; the clean-end share under [The pinned sampler](#the-pinned-sampler-and-the-rule-it-follows) is a CPU measurement and is labelled as one.

What *is* settled is the maths. The port was compared stage by stage against the reference implementation running in the same process, in float32, from identical inputs: the rope helper, the patch embedding, both time embedders, the 3-axis mRoPE, the Q/K/V projections, the MLP, the block norms and the pixel head all match at 0.000e+00, attention matches at 2.682e-07, and one velocity prediction matches at an absolute tolerance of 1e-4 with a measured drift of 1.4e-06 at 64x64 and 3.8e-06 at 100x68. That comparison is `checks/test_sensenova_parity.py`. It is a float32 comparison and shouldn't be read as a bf16 one; two correct bf16 implementations can sit 1 or 2 percent apart per step and compound.

## What the model is

**Mixture of transformers.** Each of the 42 layers holds two parameter sets of identical shape. One is the plain transformer the text side runs; its keys are `language_model.*`, `vision_model.*`, `embed_tokens` and `lm_head`. The other carries the `_mot_gen` marker and is the image generator. Over the released file the rule splits 2296 tensors into 1151 generation and 1145 understanding. That two-way split is the whole of what "mixture of transformers" names on this model: a layer runs one set or the other according to which side of the model its token is on, and nothing is routed between them — no router, no gate picking between experts, no per-expert scale, none of it present in the released file.

**Pixel space, so no VAE.** U1.6 makes and reads pictures directly. There is no latent step and no decode, and there is no VAE file to download. Where another family's `load_vae` returns an autoencoder, this family's returns an identity module: its `encode` and `decode` hand the tensor straight back. That is not a placeholder. It is what ComfyUI itself does for a pixel-space model, and it keeps the cache honest: the latent cache's entries are the training pictures in [-1, 1], which is exactly what the DiT is conditioned on and generated its output in, so nothing is encoded away and nothing has to be recovered.

**The text encoder is inside the DiT's file.** The understanding branch of the same 17.6 GB checkpoint *is* the text encoder, so there is no second download for it and no separate repo to fetch. The driver reads the generation tensors out of the file for the DiT and re-keys the understanding tensors out of the same file for the text side.

Under the hood it's a 4096-wide trunk with 32 query heads and 8 key/value heads at head_dim 128, three RoPE sections, and one 12288-wide swiglu MLP per branch — `mlp.gate_proj`/`up_proj`/`down_proj` on the understanding side, `mlp_mot_gen.*` on the generation side, none of them carrying a bias. The `gate_proj` is swiglu's gate, the one that gates the up projection element by element: this is a dense MLP twice over, one copy per branch, with no expert routing anywhere. And the norms are their own tensors too — `layers.N.input_layernorm_mot_gen.weight`, `layers.N.self_attn.q_norm_mot_gen.weight` and the rest load as themselves and the port builds each as a real RMSNorm, so nothing is folded into the Linears.

## The branch split, and why a LoRA has to mind it

The two branches are the same shape: `layers.0.self_attn.q_proj` and `layers.0.self_attn.q_proj._mot_gen` are both (4096, 4096). A LoRA bound to the wrong one is therefore silent. The run finishes, every step succeeds, and the picture is wrong.

So the family has exactly one owner for the naming rules (`src/fizgig/sensenova/branches.py`), and the DiT loader, the text-encoder loader and `checks/test_sensenova_branch_split.py` all import from it. The predicate is the reference's own, including its negative substring test for `_mot_gen` rather than an `endswith` check. Two ways to get it wrong are worth naming, because both are silent: testing `endswith("_mot_gen")` disagrees with the reference on every key where the marker isn't the last segment, and narrowing `language_model.` to `language_model.model.layers.` drops `language_model.model.norm_mot_gen.weight`, the DiT's final norm. That norm is not a constant (it loads at mean 0.1145), so a strict load fails loudly and a non-strict one runs the model with a wrong norm and produces different pictures with nothing to indicate why.

What this means for you as a trainer: every U1.6 LoRA Fizgig saves sits on the generation branch and carries the `diffusion_model.` prefix. The understanding side is loaded for conditioning and never trained.

## Setup: the files

The weights come from Comfy-Org's build, [Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1). One file, 17.6 GB, into `models/checkpoints/`:

```
checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors     17,628,895,236 B
```

That is the whole download. The family's file list has three rows, and the other two are the interesting part:

| Row | What it means |
|---|---|
| **SenseNova U1.6 checkpoint** | Required. The one file above. It carries the generation DiT and the understanding branch, both halves of the released INT8 ConvRot checkpoint. |
| **VAE (none - pixel space)** | Optional, and marked as living *inside* the checkpoint row. Nothing to set: U1.6 has no VAE, so the image is the latent. The row exists because the shared layer asks every family for a VAE path. |
| **Text encoder (inside the checkpoint)** | Optional, and marked as living inside the checkpoint row too. Nothing to set: the text encoder is the understanding branch of the same file, the same 42 layers with the generation-side names dropped. |

Don't go looking for an autoencoder, and don't go looking for a `qwen3vl_*.safetensors` either.

The tokenizer is the five files the reference reads (`vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`), fetched from the vendor's own repo, [sensenova/SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), through the family's `helper_files`. There is no `tokenizer.json` in that repo, so all five are needed. Preferences fetches them with everything else; there is nothing to place by hand.

**INT8 ConvRot is the only build this family loads.** Comfy-Org also publishes a 35 GB bf16 file, and the family deliberately doesn't offer it, not even as an alternative path: the port's loader reads the INT8 ConvRot build and refuses a bf16 file from its header, and a third download the app then rejects is worse than no download at all. The upstream sharded form (eight files, 35 GB) is not offered either.

**And the INT8 build is loaded as itself.** The file stores each Linear as codes in the rotated basis plus one fp32 scale per output row. The load path used to decode every one to bf16 — 17.45 GiB on the understanding branch, 15.22 GiB on the DiT — and then let the int8 precision re-quantise that decode with a fresh per-row absmax, which measured **0.90–8.62% away from the file's own weights**. Neither step is needed: the regular Hadamard is symmetric and orthogonal, so the rotation moves to the other side of the matmul instead — `(x R)(W_rot)^T = x R Rᵀ Wᵀ = x Wᵀ`. That is `minimax/convrot.py:ConvRotInt8Linear`, the module H3 and Qwen Image 2.1 already train against, so `sensenova/int8_resident.py` adds the placement and nothing new about the arithmetic. The 151,936 × 4096 token embedding is the exception — it gathers a row rather than running a matmul — so its row is scaled in fp32 and un-rotated on the way out, at 0.58 GiB against 1.16 decoded.

One consequence is worth having in mind when the row is set: **a swapped int8 run does not get this base.** The classic mover pairs a block by `weight.data` and a resident ConvRot Linear has no weight parameter to pair, so `load_planned` names the fallback in the log ("0.90-8.62% off the checkpoint against 0.47% for the file's own codes") and takes the re-quantised form. Turning block swap off keeps the better base at no memory cost — from 16 GiB up the 8-bit form fits unswapped anyway.

**LoKR is off.** Only the plain LoRA network is offered. LoKR's factorised decomposition has no parity against anything in the reference (ComfyUI loads one naming, and the vendor adapter is a plain rank-128 LoRA), and no LoKR checkpoint of this model exists to test one on.

## The naming every U1.6 LoRA follows

The vendor's adapter is worth knowing the shape of, because it's the naming convention Fizgig's saves follow and the measurement behind which modules a U1.6 LoRA covers. It is 882 tensors over exactly 294 block Linears and nothing else:

```
diffusion_model.layers.<N>.self_attn.{q,k,v,o}_proj.{alpha,lora_down.weight,lora_up.weight}
diffusion_model.layers.<N>.mlp.{down,gate,up}_proj.{alpha,lora_down.weight,lora_up.weight}
```

42 layers, seven Linears each, 294 in all. Rank 128 throughout, with a 0-dim BF16 `alpha` of 8.0 on each module. Every key carries the `diffusion_model.` prefix, which is the generation branch's mark; nothing in the released file belongs to the understanding side.

It loads through ComfyUI's generic path rather than a SenseNova branch: `model_lora_keys_unet` takes any key that starts with `diffusion_model.` and isn't a `.weight`, and maps it onto the same name with `.weight` appended. So `diffusion_model.layers.7.self_attn.q_proj.lora_down.weight` loads because `layers.7.self_attn.q_proj.weight` is a real tensor in the file.

## The preset

One preset ships: **✨ SenseNova U1.6 (rank 32, full model)** — rank 32 with alpha matching, on Muon at a flat 1e-4, for 30 epochs with every one saved, at the dataset's 1 MP. The numbers are the community's, not a guess: ai-toolkit's `sensenova_u16` architecture ships LoRA rank 32 / alpha 32 with AdamW8Bit at 1e-4 and a 3000-step budget ([RunComfy's SenseNova U1.6 LoRA Training guide](https://www.runcomfy.com/auth/trainer/ai-toolkit/sensenova-u1-6-lora-training), 30 Nov 2026), the same rank and rate turn up in [the upstream style-training experiments](https://github.com/OpenSenseNova/SenseNova-U1/pull/325), and the runs this repo's own harness measured on a card used exactly rank 32 / alpha 32 at 1e-4. Muon's step is matched to AdamW's (`adjust_lr_fn=match_rms_adamw`), so the rate carries over unchanged.

Flat rather than adaptive, because there is no reference loss curve for the plateau detector to read against (see [What this family doesn't do yet](#what-this-family-doesnt-do-yet)). And 30 epochs is not the community's budget: its 3000 steps are roughly 100 epochs on a 30-picture dataset. Treat the epoch count as a starting point, and pick the epoch you want from the saves — every one is written.

What you can still set: picture sizes should be multiples of 32 (the merged patch the DiT pads to), and one picture a step until you ask for a second.

## How a step works, and the sampling defaults

A training step is flow-matching velocity MSE, the same shape as every other image family here: noise the picture, predict the velocity, take the MSE against (noise - picture). The DiT is conditioned by a prefix K/V over the caption's tokens, built by the understanding branch, which is loaded frozen and never trained.

**How to read the loss.** The number is the mean squared error between what the model predicted and what it should have predicted, taken over the whole picture and averaged across the batch. It is not a percentage and it is not bounded by 1. What makes it comparable is the fixed sampling of the noise level, so the same noisy picture is being predicted at each step. A loss of 0.14 means the model predicts the noise 14 percent off on an average picture.

### The pinned sampler, and the rule it follows

The training loop and the preview draw their timestep from the same place, `SenseNovaU16Driver._sample_t`, and that function is the one line of this port worth understanding before you trust a curve:

```
t = sigmoid(randn(1, generator)), scaled into [min_t, max_t]
```

A draw from a normal distribution, pushed through a sigmoid, then stretched to the family's range. For U1.6 `min_t` is 0.0 and `max_t` is 1.0, so the draw lands across the whole range.

The house rule it follows is this: **when the vendor publishes no training-time timestep distribution, Fizgig samples a logistic-normal one and says so.** Flux 3 Image Klein records the same assumption against BFL, Anima makes it, and the U1.6 vendor repo is silent on the point. It isn't a guess at the vendor's schedule; it's a fixed, reproducible convention that makes loss numbers comparable between runs and between cards.

Because a sigmoid of a standard normal is centred at 0.5, the split between "end of the noise" (t below 0.5) and "start of the noise" is about even. Measured on CPU: **49.885 percent** of draws fall below 0.5 (49,885 of 100,000 draws, seed 42, the band is [0.0, 1.0], and the analytic value of the same quantity is 0.5). That is a property of the sampler, not of the model, and it's the only figure in this guide a CPU could produce. It matters because a family whose draws pile up near the start of the noise is the one slow-likeness failure mode the still-image checklist warns about, and at 0.50 U1.6 is as far from that trigger as it can be.

What would settle it is a run long enough to log a real loss curve. Once steps have been logged on a card, that curve lets the port check whether a different band of timesteps fits the vendor's actual training better. Until then the sampler is what it is, it's stated here, and every run uses the same one.

### The rest of the defaults

| Setting | Value | Where it comes from |
|---|---|---|
| Timestep shift | 3.0 | The model's own sampling config in the reference (`comfy/supported_models.py`), vendored as `SHIFT` in `src/fizgig/sensenova/sampling.py` |
| Noise scale | 1.0, with the resolution-dependent path compared against the reference sampler | The same config |
| Resolution noise scale | The picture's own size, always — no choice on the form | The reference has no alternative: ComfyUI's sampler reads the scale off the latent it is handed (`SenseNovaModelSampling.noise_scaling`) and the DiT computes the same number from the render's shape for its time embedding. So one picture, one scale, and `checks/test_sensenova_parity.py` pins it against the reference at 1024², 2048², 2048×1152 and 1000×700. The row this family once carried on the Samples tab — "training time", scaling by the size the LoRA was trained at — is gone: the reference offers no such mode, and only a live run knows a trained size, so the alternative could not be honoured outside a run or tested on fixed weights |
| Preview steps and CFG | 50 steps, CFG 4.0 | The released template's Quality arm, which is its default. The Samples tab reads these from the family rather than from the shared 20 / 1, so it opens on a config the reference actually samples at |
| The two sampling arms | Quality: 50 steps at CFG 4.0. Turbo: 8 steps at CFG 1.0 with the vendor's adapter loaded | Both arms come from the released template's KSampler nodes, and both are euler/simple |
| Preview negative prompt | empty | The released template's own default: its negative `CLIPTextEncode` node carries `""`. Empty is the reference's answer, read off the workflow, not an assumed empty |
| Picture sizes | multiples of 32 | The merged patch size the DiT pads its input to and counts its token grid in |
| Native size | left at 1 MP, previews at 1024 × 1024 | The released template opens on a 4-megapixel resolution preset, but that's a preset and not a training-native size, and nothing on a CPU-only box can measure what the model wants. Unverified, so unset |

One shape of the render is worth knowing, because it decided how this family is configured: a preview is drawn either by the run or by a **helper**, and a helper's worker builds a driver on its own (`families/preview_worker.py`) with no training run behind it. That is now invisible from the outside — the noise scale a render starts from comes from the picture's own size, so a helper's picture and the run's are the same number at the same size — but it is why the family carries **no family options at all**. Anything that only a live run could answer has no place on a form a helper reads too.

## What this family doesn't do yet

U1.6 isn't offered for fine-tuning at all, and it carries a reason for every shared feature it doesn't offer. Fifteen of them are recorded on the family; here they are in plain language, each with the mechanism and the missing measurement behind it. Batch training is the one this guide once declined and no longer does: a second picture a step costs 0.46 GiB at 1.0 MP (12,647 → 13,121 MiB), so the row is live — though Auto still picks one picture until speed is measured.

| Feature | Why not yet |
|---|---|
| Adaptive LR | Its plateau detector reads the per-epoch loss against a reference curve, and there is no U16 reference loss to compare it with. The card runs logged loss, not a comparison. |
| The loss watch and Problem Images | The same missing curve. There is no U16 reference loss to watch against and no per-image loss has been logged. |
| Caption dropout | It trains a share of steps on the empty caption's encoding. U1.6's conditioning is a prefix K/V built over a fixed system message, and no empty-caption variant of it has been built or measured. |
| Resolution stages | Starting at a smaller size blends a smaller-megapixel cache into the full size, and the full size itself is unverified here (see the native-size note above). |
| Detail crops | A Detail crop is a square crop of a still, trained at its own scale. No crop path feeds U1.6's token grid, and none was measured. |
| Training maps | The maps draw on a still's latent grid. U1.6's "latents" are pixel images, and no map path was built or measured for them. |
| Masked training, the mask editor, auto-masking, LoKR background weight | Nothing maps a mask onto U1.6's pixel-space token grid: its latents are 3-channel images at a merged 32-patch step, not VAE latents. The released template has no mask input, and the driver's `training_loss` takes no loss mask. |
| Slider LoRAs, and Repair Studio's slider saves | Slider training needs the difference-reference arguments on `training_loss` plus `noise_latents` and `predict`, and this driver implements none of them. |
| Full fine-tuning | The driver declares no fine-tune spec, so the family isn't offered for fine-tuning at all. The INT8 ConvRot build is the only file the loader accepts, and no fine-tune target on its folded Linears has ever been run. |
| Activation cache | "Reuse unchanged blocks" is a Repair Studio render, and this port ships no U16 workbench engine for it to run on. |
| INT8 attention | The same ground: INT8 attention is a Repair Studio and Royale render path, and there is no U16 render path yet. |
| Editing training (an instruction and a starting picture) | Edit LoRAs need the driver's reference support. The model's own reference-image path is in the released template but isn't wired to training here. |
| Freeing memory while previews render | Parking the optimizer state on CPU during previews only pays where a run nearly fills the card, which is a card measurement, and the park path isn't implemented. The preview itself does run: it uses the training file, at 50 steps and CFG 4.0 with an empty negative. |
| EMA over a short run | The short-run decay is sized to the run, and no U16 run has been measured to size one from. |
| Category masters | A Muon category split is an optimizer choice nobody has compared on U1.6. |

Four more absences that aren't in that table:

**No "In pieces".** That is the Studio's clip tick, and this family renders stills and has no workbench engine — the absence below covers it. Block swap went the other way since this page was written: ComfyUI streams the model per transformer layer, and Fizgig now does too. `max_blocks_to_swap` caps it at 40 of the 42 blocks, `enable_block_swap` hands the streamed tail to the shared offloader, and the measured figures are in [Memory: what the card measured](#memory-what-the-card-measured).

**No Fizgig LoRA Isolation, and no "Your subject and other people".** Both run through the driver's `noise_latents` and `predict` paths, and this driver implements neither. Rather than let the answer arrive mid-run, after the cache, the card is hidden and a saved tick is forced off, so the honest answer comes at Start. Multi Concept itself stays on: subject folders are a dataset feature, and they work.

**No Repair Studio, and no other workbench tab.** Studio, Explore, Compare and Royale all render through a workbench engine, and there is no U16 one yet. `workbench_follows_samples` is set, because a CFG family sets it, but it's inert until an engine exists.

**No fast previews from a speed LoRA.** The vendor's 8-step adapter is the Turbo sampling arm, and the arm itself is on the Samples tab — 8 steps at CFG 1.0 — but it isn't wired up as a Speed-ups tick: that would surface a strength box and preview behaviour nobody has judged on a card.

## Memory: what the card measured

Measured on 2026-12-05 on an RTX PRO 6000 Blackwell (97,887 MiB, driver 620.73.04,
torch 2.15.0+cu134), one run at a time. Where a row carries a figure, it says whether that figure came
off a card or off a simulated one; the logs behind them are in
`user_data/gpu-figures/u16-card-figures.jsonl`.

| What was asked | The answer |
|---|---|
| What does a training step cost, at each of the two sizes we train at? | **12.0 GiB at 0.25 MP, 12.7 GiB at 1.0 MP** (12,233 and 12,923 MiB, whole-card readings, previews on — the way a normal run goes), with the base held in the file's own int8 codes. The same two cells read 19,503 and 19,471 MiB on 4 Dec, when the preview path still decoded the understanding branch: 32 MiB apart then, 690 MiB apart now, because the picture's own 524 MiB — the span the previews-off cells (12,121 and 12,645 MiB) had always carried — is visible once the branch stops covering it. Both are in `train_memory`, and the planner reads them from there. *card* |
| Will a run fit on a 12 GB card? On a 16 GB one? | **Both, and from 12 GiB up nothing is swapped.** On a simulated 12 GiB card Auto plans `nf4, block swap 0` and the run measures 10,699 MiB; on a 16 GiB and a 24 GiB one it plans `int8, block swap 0`, and the card reading for that configuration is 12,923 MiB. All of them complete. The 4 Dec answer was "neither" — the runs died inside the INT8 decode — and two things have changed since: the per-block figure below gave Auto a swap to plan with where 0.0 made it decline on every card, and then the resident base took 7 GiB off the 8-bit peak it was being priced against. *simulated 12 / 16 / 24 GiB* |
| What is the small-card boundary now? | **12 GiB, and it is measured rather than inferred.** 12, 16 and 24 complete on the plans above. At 8 GiB the 4-bit form has no per-block saving to plan with, so Auto answers `int8` with 36 of the 42 blocks streamed at 1.0 MP (32 at 0.25) — a plan, never run. What is measured one stage earlier: an 8 GiB card caps at 9,083 MiB against a 7.2 GiB allowance, because 8.75 GiB of understanding branch has to be resident before any training starts. *simulated 8 GiB* |
| Does a LoRA trained in Fizgig load in ComfyUI? | **It does, and it works.** The LoRA from the two-epoch command-line run loads in the released ComfyUI U1.6 template without a single "lora key not loaded" complaint and visibly changes the render — checked at strengths 0, 1 and 2 |
| Does the plain command line train it end to end? | **It runs:** cache the latents, cache the text, two epochs with previews, 12,911 MiB peak at the family's own defaults — 12 MiB from the harness reading of 12,923 at the same size, which is two paths agreeing rather than one measurement repeated. Whether the previews actually move toward the training pictures is a judgement about the pictures themselves, and nobody has made it yet. *card* |
| Does Extract's rank-reduced output load too? | **Answered by reading the code rather than by card.** Extract runs its rank-reducing SVD on CPU (`extract.py:77`, `:90-96`), and the file holds 294 LoRA pairs with no LoKR or LoHa modules, so there was never a card figure to take — the 915 MiB the sampler saw was the desktop sitting idle |
| Does the text encoder fit a small card on its own, running alone to cache captions? | **It does on 12 GiB now — the stage peaks at 11,259 MiB.** Before the branch stayed in its own codes the same stage needed 19,701 MiB to finish (measured on a 24 GiB card; on a 12 GiB one it died at 13,453 with the ceiling in the way). This is the row that turns 12 GiB from a caches-already-there condition into a floor. Not on 8 GiB — see the boundary row. *simulated 12 / 24 GiB* |
| What does a batched step cost — what would Auto get for a second picture? | **0.46 GiB** (12,647 MiB at batch 1 against 13,121 MiB at batch 2, both at 1.0 MP with previews off), and the figure is in `batch_gb`. That 12,647 and an independent cell's 12,645 are two runs at the same configuration, 2 MiB apart. *card* |
| What does one swapped block save? | **0.173 GB** (12,376 MiB at no swap against 8,833 MiB with 20 of the 42 blocks streamed — both int8 at 1.0 MP with previews off under a simulated 24 GiB card, 5 Dec 2026). It is in `train_memory` for the planner, and it lands where the weights put it: ~95 % of the 8.17 GB int8 base sits in the 42 blocks, about 0.19 GB each. The 4 Dec pair (12,271 and 8,734) gave 0.185, 6 % off. Neither run loads the understanding branch, so the resident base leaves this figure where it was. *simulated 24 GiB* |

The 20 in the swapped row is deliberate: the shared ring streams `blocks_to_swap + ring_size` and takes its
two card buffers out of the resident set (`krea2/offloading.py:140`), so every swapped block counts and
`swap_ring_slots` stays at 0. And the row answers the question this page used to leave open — the family has
a swap, so `train_memory`'s per-block figure is no longer the 0.0 that made Auto answer "int8, 0 blocks"
every card, however small. Where that still decides something is the 8 GiB row: a card that cannot hold the
base unswapped gets an answer only if there is a per-block saving to plan with, and the 4-bit form has none.
From 12 GiB up the base fits unswapped and the figure never comes into play.

Still open:

- The thinking pass: the same text-heavy prompts with and without the thinking prefix, and whether it is worth the tokens.
- Render parity against the reference from identical noise and prompt — the CPU halves are done, only the render is card-side.
- Preview, Pause-Resume and "Override next sample" behaviour.
- The text encoder builds index: the prompt-enhancer build the released template names is recorded but not indexed, and indexing one needs a full SHA-256, a size and a measured cosine.
- The fine-tune, workbench and small-card renders for the abilities this port defers.
- The conditional likeness follow-up — only if the clean-end share lands below about 20 percent. At 49.885 percent the trigger hasn't fired, so it can't even be scoped yet.
- Whether parking the optimizer state on CPU while previews render pays off on a tight card.

What the answered rows add up to is a floor of **12 GB, from scratch**, and the caption cache is what sets
it: the stage that builds it needs 11,259 MiB, which fits a 12 GiB card, and the 4-bit run that follows it
measures 10,699 MiB there. Both bounds used to sit above that ceiling — the cache stage reached 13,453 MiB
on a 12 GiB card with nowhere to go, and previews cost the NF4 form 13,655 MiB. One change moved both:
keeping the base in the file's own INT8 ConvRot codes instead of decoding it to bf16 and re-quantising it
took 8.2 GiB off the cache stage (19,701 → 11,259 MiB) and 2.9 GiB off the NF4 preview peak (13,655 → 10,699
MiB on the same 12 GiB card). A 16 GiB card takes the 8-bit form outright at 12.7 GiB, and an 8 GiB one is
out before training starts — 8.75 GiB of understanding branch has to be resident, and the stage caps at
9,083 MiB against a 7.2 GiB allowance. The usual system-RAM guidance for a single-file image family applies
(32 GB recommended, 16 GB workable with other apps closed), though that hasn't been checked against this
family either.

## In ComfyUI

The same file, loaded the same way: it is the model, and there is nothing else to fetch. The released template samples it with its own sigma schedule and a shift of 3.0, at 50 steps and CFG 4.0 by default. Because the model is pixel-space, the output of the sampler is the picture: there is no decode step and no VAE node to wire in. If a workflow you're copying has a VAEDecode, it isn't a U1.6 workflow.

## From the command line

The stages are the usual ones, and they take the family key like every other family:

```
python -m fizgig.scripts.cache_text    --family sensenova_u16 ...
python -m fizgig.scripts.cache_latents --family sensenova_u16 ...
python -m fizgig.scripts.train         --family sensenova_u16 ...
python -m fizgig.scripts.profile       --family sensenova_u16 ...
```

The usual rules apply: a stage's output is prefixed lines (`[progress]`, `[cache]`, `[state]`), the trainer writes its state folder alongside the LoRA, and `--resume` continues a run.

## Licence

`sensenova/SenseNova-U1.6-8B-MoT`, the vendor repo the tokenizer comes from, is released under the Apache License 2.0, and the Comfy-Org build Fizgig downloads (`Comfy-Org/SenseNova-U1`) inherits it. The vendor repo carries its own `LICENSE` file alongside the config, the sharded upstream weights and the READMEs.

This guide is the only place in Fizgig that states any of it. No hint, `model_note`, preset note or Preferences row carries licence text, and the family sets no `licence_link`, so there isn't even a link under its Download button. Read the Apache 2.0 terms before redistributing a LoRA trained on the model.

That is the weights. The code is separate: five files in `src/fizgig/sensenova/` are ports of
ComfyUI's SenseNova implementation and stay under **GPL-3.0**, not Fizgig's Apache-2.0, each with a
header saying so — see `docs/THIRD_PARTY_NOTICES.md` (ComfyUI).
