# Fizgig v9.9.9: SenseNova U1.6

**SenseNova U1.6 trains in Fizgig.** SenseNova's 8B image model takes LoRAs, LoKRs, sliders, edit LoRAs and masked training. It works straight in pixels, so there's no VAE, and its text encoder is inside the one model file. Press **Download models for me** in its section of the Preferences tab (about 18.4 GB, plus the captioner if you don't have it), then pick **SenseNova U1.6** on the Training tab and load a preset. It needs a 12 GB card with about 11 GB free; under Windows that means a 16 GB card. Full fine-tuning isn't offered. [The guide](https://github.com/shootthesound/Fizgig/blob/master/docs/SENSENOVA_U16.md) has the settings and memory figures. (#440, #469, #471, thanks @spaghettified26)

**Studio, LoRA Royale, the Profiler and Extract work with SenseNova too.** Previews use SenseNova's own Turbo LoRA: 8 steps at CFG 1.

**Krea 2 with very long captions.** Auto now counts your longest caption when it plans memory, so a dataset with long ones, such as English and Chinese together, gets the block swap it needs. (#472, thanks @8-lab1627)

**Downloads get past an expired Hugging Face login.** A login saved on your computer that had expired could stop a captioning model or a tokenizer downloading the first time it was used. Fizgig now tries again without it. (#474, thanks @hansolocambo)

**Smaller fixes**
- **MOSS-Image previews:** the look LoRA is at strength 1 (was 1.5), which keeps a trained person's likeness better.
- **H3 in Studio:** on a computer short of memory, a second LoRA and your slider settings stay on after the prompt changes.
- **Loss:** one bad loss value no longer turns the average to "nan" for the rest of a run, or stops the loss graph and the per-image charts opening.
- **Clips and songs:** a file whose name or title has accented or Chinese letters could stop a run before it started. These now read properly, in Gizmo too.
- **Saved instructions:** on a pod, a name with a tab or line break in it is refused in words, as it is on Windows.

**To update:** run the updater as usual.
