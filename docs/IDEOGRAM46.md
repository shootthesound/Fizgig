# Ideogram 4.6

[← Back to the README](../README.md)

Ideogram 4.6 dev is Ideogram's 9.3B single-stream model for text-to-image and image editing. Its text encoder is Qwen3-VL-8B; reference pictures for an edit go into the model as latents. It renders in 12 steps without CFG, with very strong text and layout, and reads plain prompts as well as Ideogram's JSON captions.

Fizgig trains LoRAs, LoKRs, edit LoRAs, slider LoRAs and full fine-tunes on it, with Multi Concept, Detail crops, masked training, a Context LoRA, EMA, Adaptive LR, the per-image loss watch, training maps and batch size. Every workbench tool works with it: Studio (with Reuse unchanged blocks, a donor, Maps and an edit reference), LoRA Royale with seed and prompt travel, the Profiler and Extract.

## Licence

The weights are under the **Ideogram 4.6 Non-Commercial** licence (`ideogram-4-6-non-commercial`): non-commercial use, and commercial use if your total annual revenue (affiliates included) is under US$1M. Offering the model as an API or hosted service needs a separate agreement with Ideogram. The licence also covers what you may do with generated images and with LoRAs and fine-tunes (Model Derivatives), so read it before you train: [LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). Ideogram's inference code, which Fizgig's model code is ported from, is Apache-2.0.

## Getting set up

Pick **Ideogram 4.6** on the Training tab, then press **Download models for me** in Preferences. It fetches the DiT, the text encoder, the autoencoder and the Fizgig training adapter. The DiT is gated: accept the licence on its Hugging Face page and give Fizgig a Hugging Face token. The other files are ungated, and if Qwen Image 2.1 or Klein / Flux 3 are already set up, Fizgig links their copies instead of downloading them again.

```bash
python -m fizgig.scripts.fetch_models --family ideogram46
```

| Model | File | Size |
|---|---|---|
| DiT | `ideogram_4.6_bf16.safetensors` from [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (gated) | 18.6 GB |
| Text encoder | `qwen3vl_8b_bf16.safetensors`, the same file as Qwen Image 2.1's ([Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)) | 17.5 GB |
| Autoencoder | `flux2-vae.safetensors`, the same file as Klein's and Flux 3's ([Comfy-Org/flux2-klein](https://huggingface.co/Comfy-Org/flux2-klein)) | 0.34 GB |
| Fizgig training adapter | `fizgig_ideogram_4.6_training_adapter_v2.safetensors` from [ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter) | 21 MB |

- **The int8 DiT** (`ideogram_4.6_int8_convrot.safetensors`, 9.6 GB, the Preferences row's second link) halves the download for cards that train in INT8 anyway. Fizgig makes its own INT8 and NF4 from the bf16 file, so either works.
- **Not supported:** the diffusers-format fp8 and nf4 repos (their layouts aren't the ComfyUI file's); the text encoder's int8 / fp8 ComfyUI builds (the encoder's loader, shared with Qwen Image 2.1, doesn't read them).

## The training adapter

Every preset, the Fine-tune included, trains with Fizgig's training adapter: a LoRA that sits under yours, frozen at full strength, for every training step. It's off in previews and never in your saved file. Without it, Ideogram LoRAs smooth the skin as they learn; with it, pictures keep Ideogram's own skin and texture detail, and likeness comes sooner. On one character set with the Fast preset at epoch 30, across nine prompts with demanding light, pose and expression, likeness was 73 with the adapter and 48 without. The current adapter is v2: rank 4, 21 MB, trained for 1,000 steps. The tick is on the Training tab; Fizgig updates fetch it for installs that already have Ideogram 4.6, and move an install on the first adapter to v2. It's free on Hugging Face for any trainer.

## Presets

Ideogram 4.6's presets are MOSS-Image's, adapted to this model.

| Preset | Rank | Learning rate | Epochs | Size |
|---|---|---|---|---|
| **Ideogram 4.6 Fast** (the default) | 16 | Adaptive, 1e-4 to 2e-4 | 70 | 0.25 MP |
| **Ideogram 4.6 Standard** | 32 | Adaptive, 1e-4 to 2e-4 | 70 | 1 MP, Boost the face on |
| **Ideogram 4.6 Style** | 16 | 5e-5 (CAME, EMA off) | 50 | 1 MP |
| **Ideogram 4.6 Edit** | 16 | Adaptive, 1e-4 to 2e-4 | 12 | 0.5 MP |
| **Ideogram 4.6 Slider** | 8 | 5e-5 | 20 | 1 MP |
| **Ideogram 4.6 Turbo Train** | 32 (alpha 16) | Adaptive, 2e-4 to 4e-4, per-image LR | 70 | 0.25 MP |
| **Ideogram 4.6 Fine-tune** | — | 1e-5 (Adafactor) | rotations | 1 MP |

- **Fast, tested:** 24 face-cropped photos, the preset as it ships: likeness by epoch 10, clean at epoch 70 with no overcooking (loss 0.74 falling to about 0.47 from epoch 40; Adaptive LR settled at its 1e-4 floor).
- **Ideogram's own recipe** (its diffusers trainer, `examples/lora_training`), for comparison: rank / alpha 256, AdamW at 1e-5 constant (beta2 0.95, eps 1e-15), batch 48 across 8 GPUs, 2,500 steps, caption dropout 0.1, EMA 0.999, fp32 LoRA weights. Fizgig's presets follow its own conventions (Muon, rank 16-32, Adaptive LR, EMA 0.98) instead.
- **Timesteps:** the official recipe's logit-normal (mean 1, std 1). About 16% of steps fall on the clean half (noise below 0.5), where faces and fine detail are learned; the Fast run above showed no sign of slow likeness or composition jumping between epochs at that share.
- **Sliders at 5e-5:** MOSS-Image's 2e-4 broke a photo-pair slider by epoch 10 on this model (its ends drew unrelated pictures) and 1e-4 drifted to other people by epoch 20. At 5e-5 both a pair slider (colour to sepia) and a prompt slider (frowning to smiling) move only that, on the same person, through 20 epochs at 1 MP, and strength 0 renders exactly as the base model.
- **Captions:** plain captions work; Ideogram says its JSON captions train best for text-to-image.
- **What the LoRA trains:** the 34 blocks' attention (`qkv`, `o`) and MLP (`w1`, `w2`, `w3`). The blocks' AdaLN modulation and the input / output layers stay frozen, as on Qwen Image 2.1 and MOSS-Image; Studio still shows an Input and output group for LoRAs from trainers that train them.
- **Blocks:** the Profiler on two person LoRAs puts the likeness in blocks 15-24 (blocks 20-24 alone gave 59% and 95% of it, 15-19 43% and 24%); the other blocks shape the picture. Studio colours them that way and has Identity only, Look only and Identity ×0.5 presets. There's no Model Area or Fast Identity Mode yet.

## Edits

Edit LoRAs train from before/after pairs: each after picture in the training folder, its before picture with the same name in the Edit pairs folder. The previews and Studio edit the reference picture you set. Studio's Strength box sets how strongly the reference holds (0.5 gives a flatter, looser edit), and LoRA Royale's travel can chain frames. The model edits without a LoRA too (a plain instruction on a reference picture), so an edit LoRA teaches a particular look or change on top of that.

## Memory

| Base | Peak, 0.25 MP | Peak, 1 MP | Per swapped block |
|---|---|---|---|
| bf16 | 22.8 GB | 22.8 GB | 0.53 GB |
| INT8 | 15.2 GB | 15.2 GB | 0.255 GB |
| NF4 | 11.2 GB | 11.2 GB | — |

Measured with 1024 previews, which set the peak (training alone: bf16 19.2 / 21.1 GB, INT8 11.4 / 13.4, NF4 8.0 / 9.9). On cards under 20 GB the previews render at 768 px with the model parked for the decode, and Auto plans from those figures:

| Card | Auto plan (0.5 MP) | Peak |
|---|---|---|
| 8 GB | INT8, 29 blocks swapped | 5.4 GB, 2.8 s/step |
| 12 GB | NF4 | 8.9 GB, 0.85 s/step |
| 16 GB | INT8 | 12.1 GB, 0.75 s/step |
| 24 GB | INT8 | 15.2 GB, 0.74 s/step |
| 32 GB | bf16 | 22.8 GB, 0.83 s/step |

- **Text encoder:** bf16 (16 GB) when it fits, else INT8 weights (about 8 GB); on an 8 GB card the INT8 encoder keeps its token-embedding table on the CPU (about 7 GB).
- **Without gradient checkpointing** (cards of 40 GB and up, compiled, no block swap), Auto turns checkpointing off when it fits: INT8 16.3 / 33.1 / 56.0 GB and bf16 24.4 / 41.7 / 65.1 GB at 0.25 / 1 / 2 MP; where it doesn't, it leaves the last blocks unchecked as far as the card allows.
- **Fine-tune:** the whole model trains as one window on a 32 GB card (24.1 GB at 1 MP), 2 windows on 24 GB, 5 on 16 GB.
- **Compile:** Auto compiles the blocks on runs long enough to repay it: 1.8x faster on INT8 (0.63 to 0.35 s a step), 1.24x on bf16, with no extra memory.
- **Batch size:** each extra picture takes about 3.75 GB per megapixel (0.75 GB at 0.25 MP); at 1 MP a batch of 3 trains each picture 1.46x faster.

## Previews

Previews and Studio render as Ideogram's own pipeline does: 12 Euler steps on its resolution-aware logit-normal schedule, no CFG, so the CFG box and the negative prompt are off on the Samples tab. Fizgig's renders match the reference pipeline exactly in fp32 (text features, a DiT prediction and the full 12-step render, from the same noise); in bf16 they differ only by bf16 rounding, as the reference does against itself.

## Not supported

- **Fast previews:** Ideogram publishes no speed LoRA or distilled model, and the model already renders in 12 steps without CFG.
- **INT8 attention:** measured 1.05x faster (5.10 to 4.85 s for a 1024 render) for a render 34 dB from the reference's own attention, so it's off.
- **Magic Prompt** (Ideogram's prompt-expanding LoRA for the text encoder): it generates text, and Fizgig's text encoders only encode. Write captions yourself or use the Captions tab.
- **Snapback** (copying unchanged pixels back after an edit) and the **JSON caption verifier**: inference extras, not training.

## In ComfyUI

Saved LoRAs use the ComfyUI file's own module names (`lora_unet_layers_N_attention_qkv` …, LoKR as `diffusion_model.layers.N…`), which ComfyUI's generic LoRA loader maps for any model. The load check in ComfyUI itself waits for ComfyUI's Ideogram 4.6 support. LoRAs from Ideogram's own diffusers trainer (split `to_q` / `to_k` / `to_v`) load in Fizgig: they're fused into `qkv` exactly.

## Command line

```bash
python src/fizgig/families/cache.py --family ideogram46 --stage latents --dataset_config ds.toml --model <flux2-vae>
python src/fizgig/families/cache.py --family ideogram46 --stage text    --dataset_config ds.toml --model <qwen3vl_8b>
python src/fizgig/families/train.py --family ideogram46 --dit <ideogram_4.6_bf16> --dataset_config ds.toml \
    --output_dir out --output_name test --network_dim 16 --network_alpha 16 --learning_rate 1e-4 \
    --max_train_epochs 2 --vae <flux2-vae> --text_encoder <qwen3vl_8b> \
    --training_adapter <fizgig_ideogram_4.6_training_adapter_v2>
```
