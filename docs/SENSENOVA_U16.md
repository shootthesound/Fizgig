# SenseNova U1.6

[← Back to the README](../README.md)

SenseNova U1.6 is SenseNova's 8B unified image model: one 42-layer transformer that both reads and writes pictures. It works in pixel space, so there is no VAE and no decode step, and its text encoder is the understanding side of the same file — there is no second download for it. Fizgig trains LoRAs on it, with previews, and every LoRA it saves loads in ComfyUI's standard LoRA loader.

SenseNova support is marked experimental, and one build is offered: the INT8 ConvRot checkpoint, the file ComfyUI's SenseNova workflows use.

## Getting set up

1. On the **Preferences** tab, open the SenseNova U1.6 section and press **Download models for me**. It fetches the checkpoint, the 8-step Turbo LoRA for fast previews and the five tokenizer files, and fills in the paths.
2. On the **Training** tab, pick **SenseNova U1.6** as the Base Model and load the preset.

From the command line:

```bash
python -m fizgig.scripts.fetch_models --family sensenova_u16
```

| Model | File | Size |
|---|---|---|
| Checkpoint | `sensenova_u1.6_8b_mot_int8_convrot.safetensors` from [Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1) | 17.6 GB |
| VAE | none — the picture is the latent | — |
| Text encoder | inside the checkpoint — it is the understanding side of the same file | — |
| Turbo LoRA (previews) | `sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors` from the same repo | 0.8 GB |

The tokenizer is five small files from [sensenova/SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), the vendor's repo, fetched once through the family's `helper_files` — the same pattern MOSS-Image and Anima use. The checkpoint holds the weights only, so the vocabulary is the one thing that lives outside it; after the fetch, everything runs offline.

**A bf16 file is not offered.** The vendor publishes a 35 GB bf16 build and a sharded form; the family's loader reads the INT8 ConvRot file and refuses a bf16 one from its header.

## Presets

| Preset | Rank | Learning rate | Epochs | Size |
|---|---|---|---|---|
| **✨ SenseNova U1.6 Fast (rank 8, adaptive LR)** | 8 / alpha 8 | Adaptive LR 2e-4 to 4e-4 | 30 | 0.5 MP |
| **✨ SenseNova U1.6 (rank 16, adaptive LR)** | 16 / alpha 16 | Adaptive LR 1.5e-4 to 4e-4 | 30 | 0.5 MP |
| **✨ SenseNova U1.6 Slider (rank 8, 1e-4)** | 8 / alpha 8 | 1e-4 | 30 | 0.5 MP |
| **✨ SenseNova U1.6 Edit (rank 16, adaptive LR)** | 16 / alpha 16 | Adaptive LR 1.5e-4 to 4e-4 | 30 | 0.5 MP |

Fast is the default. All four train on Muon. With Adaptive LR a run starts between its two rates, at about 2.8e-4 on Fast and 2.4e-4 on the rank 16 presets, and moves within them. Every epoch is saved, so the count is a starting point and you pick the epoch you want.

The slider preset makes a dial between two looks rather than a plain LoRA. It trains at a fixed 1e-4, because Adaptive LR is off for slider runs. The Edit preset uses the standard rank 16 settings and selects the before/after pair-dataset mode.

- **LoKR is offered** (LoRA (standard) / LoKR (Kronecker), with the LoKR Factor row) — validated: the preset's own settings run with LoKR in place of the plain LoRA came out practically identical, and the saved file validated in ComfyUI (11 Dec 2026).
- **What the LoRA trains:** the generation side — 42 layers, seven Linears each (attention q/k/v/o and the MLP's gate/up/down), under the `diffusion_model.` prefix ComfyUI's generic loader reads. The understanding side is used for conditioning and never trained.

## Memory: 12 GB and up

**Base precision: Auto** picks INT8 or 4-bit NF4 from your free VRAM and sizes Block Swap to match; a swapped run trains the file's own INT8 codes, with no decode and no re-quantisation.

| Card | Auto plan | Training peak, 1 MP |
|---|---|---|
| 12 GB, about 11 GB free | NF4, no block swap | about 10.7 GB |
| 16 GB and up | INT8, no block swap | 12.7 GB (0.25 MP: 12.0 GB) |

- **Caption caching peaks at 11.0 GB on the codes** (11,259 MiB whole-card, measured) — on a 12 GB card that stage, not training (10.7 GB on the same card), is the binding figure. So the floor is a 12 GB card **with about 11 GB of it free**: under Windows the desktop takes that margin, a 12 GB card reports about 10 GB free, and the caption-cache stage stops there with a sentence saying so rather than failing part-way. An 8 GB card is out before training begins: the understanding branch is 8.75 GB resident and the caption stage caps at 9,083 MiB against a 7.2 GiB allowance.
- A second picture a step costs **0.46 GB** at 1 MP. Each swapped block saves **0.17 GB** (INT8, 1 MP, previews off).
- System RAM: 32 GB recommended, 16 GB workable with other apps closed.

## Previews

Without the Turbo LoRA, previews render at 50 steps with CFG 4 against an empty negative prompt — the released template's own default. The thinking pass (the template's self-correction) is off in Fizgig's previews and in training: a preview is for judging the LoRA.

**Fast previews:** the vendor's 8-step Turbo adapter is a Speed-ups entry, fetched with the family. With its strength at 1, the default, the previews render in 8 steps at CFG 1; at 0 they use the 50-step settings above. It is used for previews only, never in your saved LoRA.

**Size:** previews render at 2048 × 2048 by default, the 4 megapixels the model is released at. The Samples tab and Studio both go up to 4096 a side, including the model's own 4 MP shapes, such as 2368 × 1760 and 2720 × 1536. Larger pictures take longer and need more memory, so pick a smaller size for quicker previews. On the command line, use multiples of 32.

## Masks, sliders and edit pairs

**Masked training is on.** A mask is the picture's own `-masklabel.png` stretched onto the cached picture: U1.6 has no VAE, so there is no latent factor to reconcile and the mask is picture-resolution, and the driver weights the velocity MSE with it through the shared weighted loss. **Reduce the background sent through the model** works here too, at Batch size 1, but only helps at large training sizes. On an RTX 4090 a step took the same time with or without it at 0.5 and 1 MP. At 4.2 MP, sending 45% of the picture cut a step from 2.2 to 1.0 seconds. See [Masked training](MASKED_TRAINING.md).

**Slider LoRAs are on**, through the rank-8 preset above and the pair weighting the training loss needs.

**Edit training is on.** A pair dataset's before-picture is encoded into the conditioning — `sensenova/text_model.py` builds one image block per picture, with `Image-N:` labels beyond the first and the reference's 3-axis grid and block mask, and the cache stage encodes each item with its pictures. The DiT has no reference input, so the picture rides in the prefix and previews ignore their `refs`. The card figures above were measured on text-only runs; an edit step's own VRAM is unmeasured.

## Workbench

**Studio, LoRA Royale, the Profiler and Extract all work with it.** Studio has a slider for each of the 42 blocks, a donor LoRA, and a repaired LoRA you can save. With the Turbo LoRA on, its pictures render in 8 steps at CFG 1. An edit LoRA is tried on a before picture. Royale's prompt travel moves smoothly from one prompt to the other; halfway between two opposite prompts, such as laughing and crying, a frame can look double-exposed.

## Not offered yet

Fine-tuning: the family declares no fine-tune target, the INT8 ConvRot build is the only file the loader accepts, and no fine-tune run on its folded Linears has ever been done. Parking the optimizer state on CPU during previews, the short-run EMA decay and a Muon category split are each unmeasured on this family. "In pieces" is the Studio's clip tick, and U1.6 renders stills.

## In ComfyUI

Load the checkpoint as the model — it is the whole thing, encoder and generator in one file. A LoRA trained in Fizgig loads with the standard LoRA loader. Because the model is pixel-space, the sampler's output is the picture: there is no decode step and no VAE node to wire in.

## Command line

Both cache stages take the checkpoint as `--model` and the trainer takes it as `--dit`, because the one file is the model:

```bash
python src/fizgig/families/cache.py --family sensenova_u16 --stage latents --dataset_config my_dataset.toml --model /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors
python src/fizgig/families/cache.py --family sensenova_u16 --stage text    --dataset_config my_dataset.toml --model /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors
python src/fizgig/families/train.py --family sensenova_u16 --dataset_config my_dataset.toml --dit /models/sensenova_u1.6_8b_mot_int8_convrot.safetensors --output_dir ./output_loras/my_subject --output_name my_subject
python src/fizgig/scripts/profile_lora.py --family sensenova_u16 --lora my_subject.safetensors
```

## Licence

The weights are under the Apache License 2.0 ([sensenova/SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)), and the Comfy-Org build Fizgig downloads inherits it. Read the terms before redistributing a LoRA trained on the model. The code is separate: five files in `src/fizgig/sensenova/` are ports of ComfyUI's SenseNova implementation and stay under GPL-3.0, not Fizgig's Apache-2.0 — see [Third-party notices](THIRD_PARTY_NOTICES.md).
