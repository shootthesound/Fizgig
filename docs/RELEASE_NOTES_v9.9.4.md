# Fizgig v9.9.4: Ideogram 4.6, a whole-LoRA strength in Studio, and a choice of block swap ring

**Ideogram 4.6 is a new model.** Ideogram's 9.3B text-to-image and editing model trains and renders in Fizgig: Standard LoRA, LoKR, sliders, edit LoRAs from before/after pairs (with one or more reference pictures), and full fine-tunes, with the usual presets led by a Fast preset at rank 16. It renders in 12 steps without CFG, matching Ideogram's own code. Studio has all 34 blocks plus input/output, a block chart with Identity only, Look only and Identity ×0.5 presets, Maps, donor and Reuse unchanged blocks, and LoRA Royale, the Profiler and Extract work too. Its text encoder is the same file as Qwen Image 2.1's and its VAE the same as Klein's and Flux 3's, so if you have either model you only download the main model. Auto fits it from 8 GB cards (INT8 with block swap) to 12 GB (NF4), 16 GB (INT8) and 24 GB and up (bf16), and Compile Blocks makes training up to 1.8× faster. The model is under Ideogram's non-commercial licence: accept it on the model's Hugging Face page and add your token in Preferences before Download. See the [Ideogram 4.6 guide](https://github.com/shootthesound/Fizgig/blob/master/docs/IDEOGRAM46.md).

**Studio: All blocks + and All blocks −.** Beside Invert, two buttons move every unlocked block 0.05 stronger or weaker, so you can turn a whole LoRA up or down and save it without setting each slider. (#441, thanks @DarkAlchy)

**Krea 2: choose the block swap ring.** With Faster block swap on in Preferences, a new setting sets how many blocks are held ready on the card: 2 (default), 3 or 4. One more block is about 4-6% faster for about 0.8 GB more card memory, and the memory plan now counts it. The setting shows only while Faster block swap is on. (#428, thanks @knoic)

**Each optimizer keeps its own Optimizer Args.** Picking an optimizer brings back the args you last used with it, or its own defaults, and Start names any argument the optimizer doesn't take instead of the run stopping as it starts. (#429, thanks @DanPli)

**A new training folder starts with fresh subject settings.** Picking a different training folder on Start resets the Subjects card and the regularisation sets for every model, so a new training never carries over the last run's subjects, Isolation or regularisation folder. The same folder, and Start again with these settings, keep them.

**MOSS-Image Fast and Standard presets** now use Adaptive LR from 1e-4 to 2e-4 (starting at about 1.4e-4).

**Fixes**
- .avif pictures are now included in Make masks, Detail crops, and Image Prep's Resize and Convert; they were skipped without a word.
- Helper previews arrive when the LoRA's name has spaces or brackets. (#436, thanks @Jaybo1389)
- Detail crops on a folder with no still pictures says so and changes nothing. (#432, thanks @DarkAlchy)
- MiniMax H3 RefMod: the token readout is a plain note under the 5,120 default and a warning only above it. (#435, thanks @axymeus)
- Gizmo: Clear queue empties the whole list, including rows for clips already written (their files stay). (#439, thanks @AlonDan)

**To update:** run the updater as usual.
