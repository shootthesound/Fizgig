# Fizgig v9.9.2: Anima Turbo previews and Anima 2.9B, a seed per sample prompt, and drag and drop into your training folder

**Anima previews on Anima Turbo.** CircleStone Labs released Anima Turbo v1.2, a distilled model, and their model card now says to start generating with it. Your Anima LoRA still trains on Base, but its previews now render on Turbo by default: 10 steps with no CFG, much quicker than Base's 20 steps at CFG 4.5. Studio, LoRA Royale and the Profiler use it too. "Download models for me" in Preferences fetches it (4.2 GB). To preview on Base instead, untick **Use Anima Turbo for samples** on the Samples tab; the Turbo LoRA still works there. On a card without room for both models, the training model waits in system memory while a preview renders. (#410, thanks @xiaofange-hash)

**Anima 2.9B.** The community 40-block expansion of Anima Base is its own choice in the model picker, with the same text encoder, VAE and presets as Anima. LoRA training and full fine-tuning both work on it. A LoRA trained on 2.9B is for 2.9B and its merges, not for Anima Base. Measured peaks at 1 MP with previews: 8.3 GB in bf16, 6.0 GB in INT8, 5.0 GB in NF4. Picking one Anima model's file for the other now stops with a message naming the right one. (#410, thanks @xiaofange-hash)

**A seed for any sample prompt.** End a line on the Samples tab with `--seed 77` and that prompt renders on seed 77 every round. Pair a prompt with and without your trigger word on the same seed to see exactly what the LoRA changes. Lines without it keep the usual seeds: 1234 for the first prompt, 1235 for the second, and so on. (#420, thanks @NiceDragon8066)

**One caption for a regularisation set.** A new row under the regularisation folder gives one caption ("a woman") to every picture there without a caption file, so you no longer need a file per picture. (#420, thanks @NiceDragon8066)

**Likeness from the right previews.** When only some of your sample prompts contain the trigger word, the gallery's likeness score now counts only those previews, and says so under the score. (#420, thanks @NiceDragon8066)

**Drop pictures into your training folder.** Pictures, or a folder of them, dropped anywhere on the Image Prep or Captions tab go into the training folder picked on Start, with their caption files. A file whose name is already there is never replaced: it's left out and named. (#392, thanks @AlonDan)

**Studio sizes and shapes.** Width and Height come every 64 pixels: 256 to 2048 for stills, 512 to 1536 for H3 video. Aspect offers twelve shapes from 1:1 to 3:1. A lock beside Aspect keeps the shape while you change one side. For H3 video, the first and last frame can set the clip's shape from the photo, and the crop window has Free crop. For H3 references, Free crop uses any part of the photo at any shape.

**Steps getting slower are named in the training log.** When steps slow down well past the fastest so far, the log says so, with what usually causes it and what to change. Before, it kept saying "Up to speed" while a run slowed from 3.7 to 15 seconds a step. (#422)

**About 1 GB less on tight 16 GB fits.** When Auto keeps a 4-bit base for a big LoKR, optimizer and EMA on a 16 GB card, the EMA's average now lives in system memory and updates in the background while the next step trains. The numbers are the same; the card holds about 1 GB less. (#422, thanks @8-lab1627)

**An edited caption is always re-encoded.** Caching's skip-existing kept a text cache made from a picture's old caption, so the run trained on what the caption used to say. It now re-encodes any caption that changed. (#423, thanks @vitosans)

**A missing Turbo LoRA is named.** A Turbo LoRA set in Preferences but no longer on disk is named on the Samples tab and stops Start, instead of previews quietly rendering without it. (#421, thanks @axymeus)

**RefMod Toolkit's mod list shows every mod.** Clicking a mod row's box now empties it, so the list offers every mod in the folder. Before, a row reading None offered only None. (#424, thanks @DanPli)

**Regularisation sets with a batch size over 1 train exactly their limit.** An epoch could train a batch twice, or drop one, when a picture moved between buckets. Each epoch now trains exactly the limit, with no picture twice. (thanks @mabseyuk)

**MOSS-Image's Turbo tick turns the Turbo on.** A form saved with a Turbo strength of 0 now goes back to the recommended 0.6 when the tick is on.

**To update:** run the updater as usual.
