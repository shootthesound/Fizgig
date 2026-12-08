# SenseNova U1.6 8B MoT

SenseNova U1.6 8B MoT is SenseNova's unified image model: one 42-layer transformer that reads pictures and writes them, both capabilities carried in the same file. Fizgig trains LoRAs on it, with previews, and this guide is where its setup, its sampling defaults and its limits are written down.

The port is compared stage by stage against the reference implementation running in the same process, in float32, from identical inputs: the rope helper, the patch embedding, both time embedders, the 3-axis mRoPE, the Q/K/V projections, the MLP, the block norms and the pixel head all match at 0.000e+00, attention matches at 2.682e-07, and one velocity prediction matches at an absolute tolerance of 1e-4 with a drift of 1.4e-06 at 64x64 and 3.8e-06 at 100x68. That comparison is `checks/test_sensenova_parity.py`. It is a float32 comparison and shouldn't be read as a bf16 one; two correct bf16 implementations sit a few tenths of a percent apart on one prediction and about 5 percent apart after a full 50-step loop, the gap compounding as it goes.

## What the model is

**Mixture of transformers.** Each of the 42 layers holds two parameter sets of identical shape. One is the plain transformer the text side runs; its keys are `language_model.*`, `vision_model.*`, `embed_tokens` and `lm_head`. The other carries the `_mot_gen` marker and is the image generator. Over the released file the rule splits 2296 tensors into 1151 generation and 1145 understanding. That two-way split is the whole of what "mixture of transformers" names on this model: a layer runs one set or the other according to which side of the model its token is on, and nothing is routed between them — no router, no gate picking between experts, no per-expert scale, none of it present in the released file.

**Pixel space, so no VAE.** U1.6 makes and reads pictures directly. There is no latent step and no decode, and there is no VAE file to download. Where another family's `load_vae` returns an autoencoder, this family's returns an identity module: its `encode` and `decode` hand the tensor straight back. That is not a placeholder. It is what ComfyUI itself does for a pixel-space model, and it keeps the cache honest: the latent cache's entries are the training pictures in [-1, 1], which is exactly what the DiT is conditioned on and generated its output in, so nothing is encoded away and nothing has to be recovered.

**The text encoder is inside the DiT's file.** The understanding branch of the same checkpoint *is* the text encoder, so there is no second download for it and no separate repo to fetch. The driver reads the generation tensors out of the file for the DiT and re-keys the understanding tensors out of the same file for the text side.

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

That is the whole download. The family's file list has four rows; the two in the middle are the interesting part, and the fourth is the vendor's 8-step adapter, which the Speed-ups entry below covers:

| Row | What it means |
|---|---|
| **SenseNova U1.6 checkpoint** | Required. The one file above. It carries the generation DiT and the understanding branch, both halves of the released INT8 ConvRot checkpoint. |
| **VAE (none - pixel space)** | Optional, and marked as living *inside* the checkpoint row. Nothing to set: U1.6 has no VAE, so the image is the latent. The row exists because the shared layer asks every family for a VAE path. |
| **Text encoder (inside the checkpoint)** | Optional, and marked as living inside the checkpoint row too. Nothing to set: the text encoder is the understanding branch of the same file, the same 42 layers with the generation-side names dropped. |

Don't go looking for an autoencoder, and don't go looking for a `qwen3vl_*.safetensors` either.

The tokenizer is the five files the reference reads (`vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`), fetched from the vendor's own repo, [sensenova/SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), through the family's `helper_files`. There is no `tokenizer.json` in that repo, so all five are needed. Preferences fetches them with everything else; there is nothing to place by hand.

**INT8 ConvRot is the only build this family loads.** Comfy-Org also publishes a 35 GB bf16 file, and the family deliberately doesn't offer it, not even as an alternative path: the port's loader reads the INT8 ConvRot build and refuses a bf16 file from its header, and a third download the app then rejects is worse than no download at all. The upstream sharded form (eight files, 35 GB) is not offered either.

**And the INT8 build is loaded as itself.** The file stores each Linear as codes in the rotated basis plus one fp32 scale per output row, and the load path keeps them that way — no decode to bf16, no re-quantisation against a fresh per-row absmax. The regular Hadamard is symmetric and orthogonal, so the rotation moves to the other side of the matmul instead: `(x R)(W_rot)ᵀ = x R Rᵀ Wᵀ = x Wᵀ`. That is `minimax/convrot.py:ConvRotInt8Linear`, the module H3 and Qwen Image 2.1 already train against, so `sensenova/int8_resident.py` adds the placement and nothing new about the arithmetic. The 151,936 × 4096 token embedding is the exception — it gathers a row rather than running a matmul — so its row is scaled in fp32 and un-rotated on the way out.

One consequence follows when the row is set: **a swapped int8 run does not get this base.** The classic mover pairs a block by `weight.data` and a resident ConvRot Linear has no weight parameter to pair, so `load_planned` names the fallback in the log and takes the re-quantised form. Turning block swap off keeps the better base at no memory cost — from 16 GiB up the 8-bit form fits unswapped anyway.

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

One preset ships: **✨ SenseNova U1.6 (rank 32, full model)** — rank 32 with alpha matching, on Automagic v3 at its own 1e-5 starting rate, for 30 epochs with every one saved, at the dataset's 1 MP. The rank is the community's, not a guess: ai-toolkit's `sensenova_u16` architecture ships LoRA rank 32 / alpha 32 with AdamW8Bit at 1e-4 and a 3000-step budget ([RunComfy's SenseNova U1.6 LoRA Training guide](https://www.runcomfy.com/auth/trainer/ai-toolkit/sensenova-u1-6-lora-training), 30 Nov 2026), and the same rank turns up in [the upstream style-training experiments](https://github.com/OpenSenseNova/SenseNova-U1/pull/325).

The optimizer is measured, not inherited. Muon ran on the card across three arms (`scratch-user/u16-runs`, rank 32 / alpha 32, 2 epochs each — A and B on the adaptive band from 2e-4, C flat at 1e-4) and did not reach likeness even over more epochs at 1e-4, while Automagic v3 did at 1e-5. Automagic owns its rate (`training/optimizers.py:owns_its_rate`), so Adaptive LR, per-image LR and the look warm-up stand down, and the Learning Rate box carries the value it starts from. The per-image loss watch is a separate switch and ships on. And 30 epochs is not the community's budget: its 3000 steps are roughly 100 epochs on a 30-picture dataset. Treat the epoch count as a starting point, and pick the epoch you want from the saves — every one is written.

What you can still set: picture sizes should be multiples of 32 (the merged patch the DiT pads to), and one picture a step until you ask for a second.

## How a step works, and the sampling defaults

A training step is flow-matching velocity MSE, the same shape as every other image family here: noise the picture, predict the velocity, take the MSE against (noise - picture). The DiT is conditioned by a prefix K/V over the caption's tokens, built by the understanding branch, which is loaded frozen and never trained.

**How to read the loss.** The number is the mean squared error between what the model predicted and what it should have predicted, taken over the whole picture and averaged across the batch. It is not a percentage and it is not bounded by 1. What makes it comparable is the fixed sampling of the noise level, so the same noisy picture is being predicted at each step. A loss of 0.14 is a squared error — its root, about 0.37, is the average gap between what the model predicted and the velocity it should have predicted.

### The pinned sampler, and the rule it follows

The training loop draws its timestep from `SenseNovaU16Driver._sample_t`, and that function is the one line of this port worth understanding before you trust a curve:

```
t = sigmoid(randn(1, generator)), scaled into [min_t, max_t]
```

A draw from a normal distribution, pushed through a sigmoid, then stretched to the family's range. For U1.6 `min_t` is 0.0 and `max_t` is 1.0, so the draw lands across the whole range. A preview does not go through it: it draws its noise once and walks the shifted sigma schedule, the way ComfyUI samples.

The house rule it follows is this: **when the vendor publishes no training-time timestep distribution, Fizgig samples a logistic-normal one and says so.** Flux 3 Image Klein records the same assumption against BFL, Anima makes it, and the U1.6 vendor repo is silent on the point. It isn't a guess at the vendor's schedule; it's a fixed, reproducible convention that makes loss numbers comparable between runs and between cards.

Because a sigmoid of a standard normal is centred at 0.5, the split between "end of the noise" (t below 0.5) and "start of the noise" is about even: **49.885 percent** of 100,000 CPU draws fall below 0.5, against an analytic 0.5. A family whose draws pile up near the start of the noise is the one slow-likeness failure mode the still-image checklist warns about, and at 0.50 U1.6 is as far from that trigger as it can be.

### What parity means here

The check pins the maths, and the maths is pinned: token ids exact, and one prediction in float32 agreeing at **2.607e-07** on the published file's own weights at the model's real depth — 42 blocks, hidden 4096, both sides handed one shared weight set (`scratch-user/u16_real_weights_parity.py`) — which is the same order as the tiny configuration's 1.431e-06, so depth changes nothing. That probe is the measurement the check cannot make on this box, where the real configuration cannot be instantiated twice in float32. It cannot pin a picture. Both runtimes render in bfloat16, where one matmul rounds at about 0.4%; over the 50 steps a render runs, two implementations on the same weights and the same noise draw land about **5%** apart (measured 7 Dec: 0.27% after 10 steps, 5.15% after 50 — `scratch-user/u16_50step_accumulation.py`). Two pictures from them differ by that much: the precision's noise floor, not a divergence in what the two sides compute.

### The rest of the defaults

| Setting | Value | Where it comes from |
|---|---|---|
| Timestep shift | 3.0 | The model's own sampling config in the reference (`comfy/supported_models.py`), vendored as `SHIFT` in `src/fizgig/sensenova/sampling.py` |
| Noise scale | 1.0, with the resolution-dependent path compared against the reference sampler | The same config |
| Resolution noise scale | The picture's own size, always — no choice on the form | The reference has no alternative: ComfyUI's sampler reads the scale off the latent it is handed (`SenseNovaModelSampling.noise_scaling`) and the DiT computes the same number from the render's shape for its time embedding. One picture, one scale, and `checks/test_sensenova_parity.py` pins it against the reference at 1024², 2048², 2048×1152, the sizes that prove the floor and the cap, and the padded edge a 100×68 picture reaches |
| Preview steps and CFG | 50 steps, CFG 4.0 | The released template's Quality arm, which is its default. The Samples tab reads these from the family rather than from the shared 20 / 1, so it opens on a config the reference actually samples at |
| The two sampling arms | Quality: 50 steps at CFG 4.0. Turbo: 8 steps at CFG 1.0 with the vendor's adapter loaded | Both arms come from the released template's KSampler nodes, and both are euler/simple |
| The thinking pass | Not run — training and previews both use the non-thinking form | The released template's self-correction step; kept out of both paths here |
| Preview negative prompt | empty | The released template's own default: its negative `CLIPTextEncode` node carries `""`. Empty is the reference's answer, read off the workflow, not an assumed empty |
| Picture sizes | multiples of 32 | The merged patch size the DiT pads its input to and counts its token grid in |
| Native size | 1 MP, previews at 1024 × 1024 | The released template opens on a 4-megapixel resolution preset, but that's a preset and not a training-native size. Unverified, so unset |

One shape of the render is worth knowing, because it decided how this family is configured: a preview is drawn either by the run or by a **helper**, and a helper's worker builds a driver on its own (`families/preview_worker.py`) with no training run behind it. The noise scale a render starts from comes from the picture's own size, so a helper's picture and the run's are the same number at the same size — and that is why the family carries **no family options at all**. Anything that only a live run could answer has no place on a form a helper reads too.

## What this family doesn't do yet

U1.6 isn't offered for fine-tuning at all, and it carries a reason for every shared feature it doesn't offer. Batch training is offered: a second picture a step costs 0.46 GiB at 1.0 MP, so the row is live — though Auto still picks one picture until speed is measured.

| Feature | Why not |
|---|---|
| Masked training, the mask editor, auto-masking, LoKR background weight | Nothing maps a mask onto U1.6's pixel-space token grid: its latents are 3-channel images at a merged 32-patch step, not VAE latents. The released template has no mask input, and the driver's `training_loss` takes no loss mask. |
| Slider LoRAs, and Repair Studio's slider saves | Slider training needs the difference-reference pair weighting on `training_loss`; the driver takes `diff_ref` and `diff_weight` and refuses them. |
| Full fine-tuning | The driver declares no fine-tune spec, so the family isn't offered for fine-tuning at all. The INT8 ConvRot build is the only file the loader accepts, and no fine-tune target on its folded Linears has ever been run. |
| Activation cache | "Reuse unchanged blocks" is a Repair Studio render, and this port ships no U16 workbench engine for it to run on. |
| INT8 attention | The same ground: INT8 attention is a Repair Studio and Royale render path, and there is no U16 render path yet. |
| Editing training (an instruction and a starting picture) | Edit LoRAs need the driver's reference support. The model's own reference-image path is in the released template but isn't wired to training here. |
| Freeing memory while previews render | Parking the optimizer state on CPU during previews only pays where a run nearly fills the card, and the park path isn't implemented. The preview itself does run: it uses the training file, at 50 steps and CFG 4.0 with an empty negative. |
| EMA over a short run | The short-run decay is sized to the run, and no U16 run has been measured to size one from. |
| Category masters | A Muon category split is an optimizer choice nobody has compared on U1.6. |

Three more things the table above doesn't cover:

**No "In pieces".** That is the Studio's clip tick, and this family renders stills and has no workbench engine.

**No Repair Studio, and no other workbench tab.** Studio, Explore, Compare and Royale all render through a workbench engine, and there is no U16 one yet. `workbench_follows_samples` is set, because a CFG family sets it, but it's inert until an engine exists.

**Fast previews from a speed LoRA.** The vendor's 8-step adapter is both the Turbo sampling arm and a Speed-ups entry, fetched with the family like every other family's: the Samples tab carries a Turbo LoRA strength box, and at 1 the previews render in 8 steps at CFG 1.0 with the Steps and CFG boxes switching to match, while at 0 they stay on the Quality arm's 50 steps at CFG 4.0. The box defaults to the vendor's 1.0: the loader scales an adapter by alpha/rank, and the file carries alpha 8.0 on rank 128, so 1.0 is what the released workflow ships with rather than a figure picked here. Previews only — never the saved LoRA.

## Memory: what a run costs

| What a card answers | The figure |
|---|---|
| A training step, at each of the two sizes we train at | **12.0 GiB at 0.25 MP, 12.7 GiB at 1.0 MP** — int8 with previews on, the way a normal run goes, with the base held in the file's own int8 codes. Measured 12,233 and 12,923 MiB on 2026-12-05, rounded up; both are in `train_memory`, and the planner reads them from there. |
| A 12 GB card, and a 16 GB one | **Both.** On a simulated 12 GiB card Auto plans `nf4, block swap 0` and the run measures 10,699 MiB; from 16 GiB up it plans `int8, block swap 0`. |
| The small-card boundary | **12 GiB.** At 8 GiB the base cannot be held — 8.75 GiB of understanding branch has to be resident before any training starts, and the caption stage caps at 9,083 MiB against a 7.2 GiB allowance — so an 8 GiB card is out before training begins. |
| A LoRA trained in Fizgig loading in ComfyUI | **It does, and it works** — no "lora key not loaded" lines, and it visibly changes the render (checked at strengths 0, 1 and 2). |
| The plain command line, end to end | **It runs** — cache the latents, cache the text, two epochs with previews, 12,911 MiB peak at the family's own defaults. |
| A batched step | **0.46 GiB** for a second picture at 1.0 MP (batch 1 against batch 2, previews off), and the figure is in `batch_gb`. |
| One swapped block | **0.173 GB** saved (int8 at 1.0 MP, previews off, under a simulated 24 GiB card). About 95 % of the 8.17 GB int8 base sits in the 42 blocks, roughly 0.19 GB each. |
| The text encoder alone, running to cache captions | **12 GiB** — the stage peaks at 11,259 MiB, which is what turns 12 GiB from a caches-already-there condition into a floor. |

The 20 blocks behind that row's 0.173 GB are deliberate: the shared ring streams `blocks_to_swap + ring_size` and takes its two card buffers out of the resident set (`krea2/offloading.py:140`), so every swapped block counts and `swap_ring_slots` stays at 0. Block swap is the reference's own shape — ComfyUI streams the model per transformer layer, and Fizgig does too: `max_blocks_to_swap` caps it at 40 of the 42 blocks and `enable_block_swap` hands the streamed tail to the shared offloader.

The usual system-RAM guidance for a single-file image family applies (32 GB recommended, 16 GB workable with other apps closed).

## In ComfyUI

The same file, loaded the same way: it is the model, and there is nothing else to fetch. The released template samples it with its own sigma schedule and a shift of 3.0, at 50 steps and CFG 4.0 by default. Because the model is pixel-space, the output of the sampler is the picture: there is no decode step and no VAE node to wire in. If a workflow you're copying has a VAEDecode, it isn't a U1.6 workflow.

## From the command line

The stages are the usual ones, and they take the family key like every other family. Both cache stages take the checkpoint as `--model` and the trainer takes it as `--dit`, because the one file is the model:

```
python src/fizgig/families/cache.py --family sensenova_u16 --stage latents --dataset_config my_dataset.toml --model /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors
python src/fizgig/families/cache.py --family sensenova_u16 --stage text    --dataset_config my_dataset.toml --model /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors
python src/fizgig/families/train.py --family sensenova_u16 --dataset_config my_dataset.toml --dit /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors --output_dir ./output_loras/my_subject --output_name my_subject
python src/fizgig/scripts/profile_lora.py --family sensenova_u16 --lora my_subject.safetensors
```

The usual rules apply: a stage's output is prefixed lines (`[progress]`, `[cache]`, `[state]`), the trainer writes its state folder alongside the LoRA, and `--resume` continues a run.

## Licence

`sensenova/SenseNova-U1.6-8B-MoT`, the vendor repo the tokenizer comes from, is released under the Apache License 2.0, and the Comfy-Org build Fizgig downloads (`Comfy-Org/SenseNova-U1`) inherits it. The vendor repo carries its own `LICENSE` file alongside the config, the sharded upstream weights and the READMEs.

This guide is the only place in Fizgig that states any of it. No hint, `model_note`, preset note or Preferences row carries licence text, and the family sets no `licence_link`, so there isn't even a link under its Download button. Read the Apache 2.0 terms before redistributing a LoRA trained on the model.

That is the weights. The code is separate: five files in `src/fizgig/sensenova/` are ports of
ComfyUI's SenseNova implementation and stay under **GPL-3.0**, not Fizgig's Apache-2.0, each with a
header saying so — see `docs/THIRD_PARTY_NOTICES.md` (ComfyUI).
