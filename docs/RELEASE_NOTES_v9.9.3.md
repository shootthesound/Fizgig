# Fizgig v9.9.3: faster masked training by sending less background, Prodigy + Schedule-Free, and two Krea 2 speed-ups

**Faster masked training: send less of the background.** A new row under the masked training tick, **Reduce the background sent through the model (faster training)**, offers To half and To a quarter. Your subject and a narrow ring around it always go through the model; of the rest of the background, a fresh random share goes through each step, so over a run the subject still sees the scene it sits in. Fewer tokens a step means quicker steps. With a quarter, at 1 MP, steps were 24-30% faster on Krea 2, Z-Image, Qwen Image, Klein and MOSS-Image, and 9-14% on Anima and MiniMax H3 Image; the smaller your subject in the frame, the more it saves. It works on every model with masked training except SDXL, MiniMax H3 video and Vimoo, at Batch size 1. Auto leaves it off, except for MOSS-Image on AMD Strix Halo. On Windows the memory plan counts about 1 GB more while it's on, so a card near its limit swaps one more block rather than slowing down.

**Prodigy + Schedule-Free.** Optimizer Type has a new choice, **prodigyplus**: Prodigy, which finds its own learning rate, with Schedule-Free's weight averaging in place of a schedule. Picking it fills Optimizer Args with a recipe from a year of use (`d0=1e-5`, OrthoGrad, Adam-atan2), locks the Learning Rate box to 1.0 and turns off Adaptive LR, EMA and gradient clipping. Saves and previews use the averaged weights. It isn't used by any built-in preset. (#429, thanks @DanPli)

**Krea 2: Attention without padding.** A tick in Krea 2's Memory card runs attention on each picture's own token count, unpadded, on PyTorch's grouped-query path. Steps were 9% faster on an RTX 5090, 6% at Batch size 2, for up to 0.9 GB more memory. With Compile Blocks on, each new caption length compiles once, so a short run comes out slower. (#427, thanks @knoic)

**Krea 2: Compile Blocks with Faster block swap.** With Faster block swap on and Compile Blocks set to On, the swapped run now compiles instead of ignoring the setting. With 10 blocks swapped on an RTX 4090, steps were about 15% faster and used 0.6 GB less memory. Compile Blocks on Auto is unchanged. (#426, thanks @knoic)

**The Captions tab opens fast.** A folder of 200 pictures with two-line captions froze the tab for 15-20 seconds while every caption box was sized twice. All boxes are now sized in one pass, and thumbnails stay loaded through Sort, search and page turns. (#415, thanks @spaghettified26)

**Vimoo clip previews that run out of memory still render.** When a clip preview's decode runs out of memory, it now decodes in overlapping tiles instead of failing; in our tests the tiled clip matched the full decode. (#425, thanks @Hell-Bent-Fox)

**Flux 3 trains on AMD cards.** Flux 3 training stopped at its first step on AMD (ROCm) with "No available kernel". PyTorch now picks the attention kernel there, as it does for the other models. (#412, thanks @PanosPetrou)

**Update without other models' files.** Each update fetches a few default files once, whatever models you have: the Krea 2 and Qwen Image 2.1 Turbo LoRAs and the Qwen Image 2.1 and MiniMax H3 training adapters, about 2.1 GB the first time. Set `FIZGIG_UPDATE_MY_MODELS_ONLY=1` to fetch them only for the models set up in Preferences; without it nothing changes. Details in the install guide. (#430, thanks @Elzoz92)

**The Captions tab lists only pictures training reads.** .gif and .webm files are no longer listed, and .tif and .gif pictures are no longer captioned: no model trains on them.

**To update:** run the updater as usual.
