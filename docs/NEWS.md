# Fizgig news

## 1 Jan 2027: Krea 2 Fast Identity Mode

**Train a person on Krea 2 about 1.5x faster a step.** Fast Identity Mode trains only the blocks that hold the likeness. In our tests on three people, the likeness matched training every block. Pick its preset, or tick it under Training Parameters. Leave it off for a style or concept.

**LoRA Isolation has a ready-made test set.** One button on the Subjects card makes a dataset of two people with captions and masks, and fills in the settings for your model. [The guide](ISOLATION_TEST_SET.md) shows what to look for. On the video models, Isolation now trains each person's clips too.

**SDXL V-Pred checkpoints, such as NoobAI V-Pred, train and preview.** Fizgig reads the type from the checkpoint. Added by @kisuka.

[Fizgig v10.0.2 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.2)

## 29 Dec 2026: New AMD installs work again

**The AMD installer finishes again, on Linux and Windows.** Since 17 December it stopped with an error about `amdclang++`. If yours did, run `git pull` in the Fizgig folder and then the AMD installer again. An AMD install that already works isn't affected.

**Also:** the fixes made since Fizgig 10. Captions changed during a run work on MiniMax H3 with a 16 GB card and on edit LoRAs, LoRA Isolation keeps its trigger words when you change the previews, and training folder downloads on a pod carry on after a stop.

[Fizgig v10.0.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.1)

## 24 Dec 2026: Fizgig 10

**Your Stream Deck, a spare screen or your phone as Fizgig's controls.** Watch a run, steer it and work Studio's sliders from any of them. Switch them on in Preferences.

![Fizgig's own setup on a 15-key deck: Home, Training, Samples and Studio](assets/hardware/deck_pages.png)

**Put anything on any key.** An editor shows your deck: click a key and choose what it does, give it your own label, icon and colour, and add pages. A status screen has its own editor, where you drag the cards into place. Setups can be shared as files.

**Other hardware takes one Python file.** [The hardware guide](HARDWARE_LAYER.md) shows how to add a device Fizgig doesn't know.

**Also:** SenseNova U1.6 trains past its first preview on cards under 20 GB, with quicker presets and previews up to 4096 a side, and 1.5e-4 is a choice for Min LR.

[Fizgig 10 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.0)

## 23 Dec 2026: SenseNova U1.6

**SenseNova's 8B image model trains in Fizgig.** LoRA, LoKR, sliders, edit LoRAs and masked training, from a 12 GB card with about 11 GB free. It works straight in pixels, so there's no VAE, and its text encoder is inside the one model file. Added by @spaghettified26.

**All four workbench tools work with it:** Studio, LoRA Royale, the Profiler and Extract, with previews in 8 steps on SenseNova's own Turbo LoRA.

**Also:** Krea 2's memory plan allows for very long captions, first-time downloads get past an expired Hugging Face login, and a round of smaller fixes.

[Fizgig v9.9.9 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.9)

## 19 Dec 2026: Saved caption instructions, and Revise for captions you already have

**Save your caption instructions under a name.** The Captions tab keeps an AI caption task's instructions under names of your own, to load into any task later.

**Revise captions instead of starting again.** A new tick hands the captioner each file's existing caption to correct against the picture, keeping what's right.

**Also:** a double-click in the picture viewer zooms again, the per-image loss window shows clips as videos, and a saved preset no longer overwrites a new job's LoRA name.

[Fizgig v9.9.8 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.8)

## 16 Dec 2026: An Ideogram training crash fixed, and one set of sample prompts for a whole queue

**Ideogram 4.6 trains again from the smaller download.** A run from ComfyUI's int8 file on a card that needs block swap stopped at its first step. That's fixed, and for Qwen Image 2.1's int8 file too.

**`{trigger}` in sample prompts.** Write `{trigger}` in a prompt on the Samples tab and each run puts its own trigger word there, so one set of prompts serves every run in a queue.

**Also:** switching models keeps your preset, Studio remembers which model it renders with, the Learning Rate box says what a bigger dataset needs, and a round of smaller fixes.

[Fizgig v9.9.7 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.7)

## 11 Dec 2026: A better Ideogram training adapter, and Krea 2 fine-tuning on a B300

**Ideogram 4.6 gets a better training adapter.** It's smaller (rank 4, 1,000 steps) and gave better likeness, more real skin texture and lighting that follows the prompt more closely. The updater switches you over.

**A full fine-tune, measured on two cards.** I fine-tuned Krea 2 on 2,102 public-domain paintings on an NVIDIA B300 and an RTX 5090, and trained a LoRA on the same data. For a full fine-tune the B300 is a hell of a card: the same training took 49 minutes on it and 7.7 hours on the 5090, and cost about 30% less. For a LoRA, a 5090 is the better buy. [Read the write-up](B300_FINETUNE.md), with the pictures, times, costs and settings. RunPod asked for the test and provided the GPU credits. They asked for my own honest results and opinion, and offered none of their own.

**In Fizgig:** a new ✨ Krea 2 Fine-tune preset with the settings from those runs, and the B300 in the Pods tab's list of cards.

[Fizgig v9.9.6 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.6)

## 10 Dec 2026: Ideogram 4.6 training adapter

**A training adapter for Ideogram 4.6.** Following last night's release of Ideogram 4.6 support, Ideogram LoRAs and fine-tunes now train with Fizgig's own training adapter, as Qwen Image 2.1 and Z-Image Turbo do. Results are much improved: skin keeps its real texture through training, and likeness arrives sooner.

**Downloads with the other Ideogram files**, and the updater adds it for anyone who already has Ideogram 4.6.

[Fizgig v9.9.5 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.5)

## 9 Dec 2026: Ideogram 4.6

**Ideogram 4.6 trains in Fizgig.** Ideogram's 9.3B text-to-image and editing model: Standard LoRA, LoKR, sliders, edit LoRAs from before/after pairs and full fine-tunes, with a Fast preset at rank 16. It renders in 12 steps without CFG, matching Ideogram's own code, and Studio has all 34 blocks with a block chart and Identity / Look presets.

**From 8 GB cards.** Auto fits it to 8 GB (INT8 with block swap), 12 GB (NF4), 16 GB (INT8) and 24 GB and up (bf16). If you have Qwen Image 2.1 or Klein / Flux 3, you only download the main model. It is under Ideogram's non-commercial licence: accept it on Hugging Face and add your token in Preferences.

**Also:** All blocks + / − in Studio (@DarkAlchy), a choice of Krea 2 block swap ring (@knoic), each optimizer keeps its own args (@DanPli), and .avif pictures in every prep tool.

[Fizgig v9.9.4 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.4)

## 4 Dec 2026: Faster masked training, and Prodigy + Schedule-Free

**Send less of the background.** With masked training, a new row sends only half or a quarter of the background through the model each step, re-drawn every step, while your subject always goes through. Steps were up to 30% faster in our tests.

**Prodigy + Schedule-Free in Optimizer Type**, with a recipe from a year of use, thanks to @DanPli. Krea 2 gets two speed options from @knoic: Attention without padding, and Compile Blocks with Faster block swap.

**Also:** the Captions tab opens fast on big folders (@spaghettified26), Vimoo clip previews survive running out of memory (@Hell-Bent-Fox), Flux 3 trains on AMD cards (@PanosPetrou), and updates can skip other models' files (@Elzoz92).

[Fizgig v9.9.3 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.3)

## 2 Dec 2026: Anima Turbo previews and Anima 2.9B

**Anima LoRAs preview on Anima Turbo.** CircleStone Labs' new distilled model is where their card says to start generating, so your Base LoRA now previews there: 10 steps, no CFG. A tick on the Samples tab previews on Base instead.

**Anima 2.9B trains as its own model.** The community 40-block expansion of Anima takes LoRAs and full fine-tunes, with Anima's text encoder, VAE and presets. Thanks to @xiaofange-hash for asking.

**A seed for any sample prompt, and one caption for a regularisation set.** End a Samples line with `--seed 77` to fix its seed; give a regularisation folder one caption instead of a file per picture. Thanks to @NiceDragon8066. Pictures dropped on Image Prep or Captions now go into your training folder, thanks to @AlonDan.

[Fizgig v9.9.2 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.2)

## 30 Nov 2026: Compile Blocks with masked training works on pods

**Masked runs compile on pods again.** With masked training and "Outside the mask, keep the model's own picture" on, a compiled run on a pod stopped at its first step asking for a C++ compiler. It now trains, with every compiled step on the GPU. Thanks to @rsccooperinc and @CoreyCorza, whose log found it.

**A LoKR run's summary shows its LoKR factor** instead of the rank and alpha boxes it doesn't use. Thanks to @tommyjohn81.

[Fizgig v9.9.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.1)

## 28 Nov 2026: Style presets that learn the style, and CAME is back

**Style presets now learn the style.** Most models' Style preset trains on CAME at a fixed 5e-5. On an 8-picture papercut set, MOSS-Image's old Style preset learned no style in 50 epochs; CAME had it by epoch 20, and it learned the style on MOSS-Image, Anima, Qwen Image 2.1, Flux 3, Krea 2, Z-Image Turbo and both MiniMax H3 models. SDXL gets a Style preset of its own.

**CAME is back.** It's in Optimizer Type for every model, with Adafactor's small memory use, and Fizgig carries its own copy, so there's nothing extra to install. Thanks to @sam00778 for asking.

[Fizgig v9.9.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.0)

## 27 Nov 2026: The loss watch on the Captions tab, and Find duplicate pictures

**See what the loss watch thinks, where you edit captions.** Each caption card shows its picture's verdict (stuck, learning, easy...) as a small pill, a new filter shows one group at a time, and a caption you save during a run trains from the next epoch.

**Find duplicate pictures.** A new Image Prep card finds copies, resized versions and near-identical frames, so no picture trains twice as often as it should. You choose what goes; nothing is deleted.

**Thanks to @Murf-Code:** every saved LoRA now carries its training recipe in its metadata, Krea 2's text cache is about a quarter of the size, Fibo 2's block swap crash is fixed, and the sidebar's groups fold away.

[Fizgig v9.8.9 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.9)

## 26 Nov 2026: Auto-recaption corrects your caption, and Royale renders your starred epochs

**Auto-recaption keeps your words.** Its first try on a stuck picture now corrects the caption you wrote, changing only what the picture doesn't show, instead of starting over. Your old caption is kept and one click puts it back.

**Starred epochs and clip captions.** LoRA Royale renders the epochs you starred in the Samples gallery, in the crossfade and the comparison sheet. For clip models, Qwen3-VL can caption from 4 or 8 frames of each clip, so it sees what happens over it.

**Smaller Studio saves, and fixes.** An Epochs of this run mix saves at one file's rank instead of every file's added together (4.5 GB down to one LoRA's size). Continue picks up captions edited between runs, and each Studio pane says when it's rendering.

[Fizgig v9.8.8 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.8)

## 25 Nov 2026: LoRA Isolation without split backgrounds, and faster Krea 2 block swap

**LoRA Isolation keeps two subjects in one scene.** The side-by-side pictures it trains on no longer teach a background split down the middle: the stranger's half is masked and their captions say what they are. Nothing to set up; your side-by-sides rebuild on the next run.

**Faster Krea 2 block swap, and a new Preferences card.** Faster block swap (send-only) copies each swapped block to the card and never back: 1.5x on an RTX 5090 at the same VRAM, off by default. It lives in the new **Speed-ups for your graphics card**, with every per-card setting for NVIDIA or AMD in one place.

**AMD memory, drag and drop, and fixes.** On AMD, previews and caching take far less memory. Drop files on any box with an Upload button; block swap no longer slows down through a run; and when the app window can't start, Fizgig opens in the browser at once and says why.

[Fizgig v9.8.7 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.7)

## 23 Nov 2026: MiniMax H3 Image reference Strength and Speed boost

**More control over H3 Image.** Studio's reference Strength now works on MiniMax H3 Image, from 1 (the picture as it is) down to 0 (left out). Speed boost On renders the first steps at half size, on the Samples tab and in Studio.

**Edit references keep their shape, and a security update.** Studio and LoRA Royale use an edit model's reference picture whole, at the Reference MP, instead of cropping it to the render. Pillow 13.0.0 fixes a slow-PNG security issue, and the Captions tab opens PNG folders much faster.

[Fizgig v9.8.6 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.6)

## 22 Nov 2026: Studio swaps LoRAs for the queue and other tabs too

**Fewer reloads in Studio.** A queued job that differs only by its primary LoRA swaps it on the loaded model, and your next Render swaps yours back in a second or so. A second Studio tab that loads over the first now says so, and the first tab's Render loads its own setup again.

**Windows AMD fix.** Launch Fizgig AMD.bat points MIOpen at `_rocm_sdk_devel\bin` again, where the Windows ROCm wheels keep its database; 9.8.4 had left it unset. `FIZGIG_MIOPEN=0` turns MIOpen off for convolutions, for testing.

[Fizgig v9.8.5 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.5)

## 22 Nov 2026: Studio switches LoRAs in a second

**Another primary LoRA without a reload.** Choose another primary in Studio and press Render: it goes on the model already loaded in a second or so, where the whole model used to load again (minutes on a large model such as MOSS-Image).

**AMD and GGUF fixes.** Both AMD launchers now point MIOpen at its packaged kernel database, and a GGUF file in a model slot is refused from its first bytes instead of being read in full.

[Fizgig v9.8.4 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.4)

## 21 Nov 2026: Frankenstein mode: blend MiniMax H3 Image with H3 video

**Frankenstein mode, an experiment.** Studio's new Studio mode blends MiniMax H3 Image with H3 video block by block, to explore what H3 video's sense of motion does for H3 Image's stills. ✨Motion is a good starting point; there's a lot more to find, and it's here for now, not for good. A blend you like saves as a new H3 Image base file.

**H3 Image in Studio on 16 GB, and Flux 3 at bf16 on 16 GB.** Studio streams H3 Image from system RAM when it can't fit, and a text encoder's memory is now freed as soon as it's unloaded. Also block swap fixes, AMD previews for five models (#383), and queueing several runs in a row (#386).

[Fizgig v9.8.3 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.3)

## 19 Nov 2026: MiniMax H3 Image fine-tuning, and Studio as a generator

**MiniMax H3 Image fine-tunes.** Fine-tune is now a kind of training for MiniMax H3 Image, with a built-in 5e-5 preset: the whole model trains, with Fizgig's training adapter on, and saves a full H3 Image file that Studio and ComfyUI load as the base. It trains on cards down to 24 GB.

**Studio without a LoRA.** Leave the primary empty and Studio renders the base model on its own, any model, with the queue and Save as usual; Unload primary takes a LoRA out without reloading. On H3 Image, Studio's sizes now go up to 12288, ultrawide 7680-wide renders included.

[Fizgig v9.8.2 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.2)

## 19 Nov 2026: Studio's own queue and outputs folder

**Studio has its own queue.** While a render is going, **Add to queue** lines up the next exactly as Studio is set (another model or LoRA too), and each job is saved when it finishes; the queue bar above the preview keeps the finished ones with links to their files. Leaving Studio or starting a training run pauses it, and a training run never cuts a Studio render short: it waits and starts when the render is done.

**Studio saves into a folder, and renders only what you look at.** Save original / Save tweaked write straight into `Studio_Outputs` (images, videos, songs) with no Save window, and **Save every render** saves each one by itself. The arrows between Baseline and Tweaked hide either pane, and a hidden pane isn't rendered, which halves an H3 clip's render.

**First and Last frame for H3 previews.** The Samples tab takes a picture for each clip preview to start and end on, so an image-to-video LoRA's previews show what it does. On the Reference base the same rows are the previews' reference pictures, `<Picture 1>` and `<Picture 2>`. A previews helper now sends back whole clips with sound, not their middle frame.

**Leaner Krea 2 on AMD.** INT8 fast inference is off by default on AMD cards, where the stored fp8 file is about twice as fast, and Krea 2's text encoder frees its memory without a 5 GB copy into RAM on every card.

[Fizgig v9.8.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.1)

## 19 Nov 2026: MiniMax H3 Turbo previews keep their steps

**A fix for MiniMax H3 previews.** Changing a Samples-tab setting while an H3 run trained sent the plain Steps box (20) to the run instead of the Turbo preview steps, so its Turbo previews came out with artefacts. They now keep your Turbo steps and strength, and Resume takes them too.

[Fizgig v9.8.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.0)

## 18 Nov 2026: MiniMax H3 Studio twice as fast, long clips in pieces, Continue and Loop back

**Faster H3 Studio.** On the int8 base, Studio renders through the int8 kernel ComfyUI uses, with each LoRA added in one pass: a 5-second 512 × 512 clip's six steps went from 24.9 s to 11.2 s on a 5090. The int8 video VAE now works and is the default download.

**Longer clips.** In pieces makes a clip of any length as 5.2-second pieces that carry on from each other, in one piece's memory, and a prompt line starting with a time changes the prompt from there. Continue adds a new clip on the end of the one you rendered; Loop back adds one that comes back round to its first frame.

**Also:** Cancel in Studio, an Aspect list and a Width/Height swap, the big caption view edited a line at a time with Join lines, and a fix for LoRAs that failed in Studio with a dtype error.

[Fizgig v9.7.9 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.9)

## 18 Nov 2026: Download a dataset onto a pod, caption jobs in the queue, and every preview setting in one place

**Download a training folder onto a pod.** On a pod, the Start tab downloads a dataset straight from a Hugging Face, Google Drive or zip link, checks the disk first, unpacks it and carries on after a stop, so a big dataset no longer goes up from your home connection.

**Caption jobs in the queue.** The Captions tab's Add to queue lines up an AI caption job before the run that trains on the captions, and the job pill shows its settings to change and save, like a queued run. The Samples gallery lists every setting the previews render with, ready to copy into ComfyUI.

**AMD.** Krea 2 previews fit 16 and 24 GB AMD cards at high resolutions, and expandable memory segments, which corrupt memory on Radeon cards with current ROCm, now stay off there.

[Fizgig v9.7.8 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.8)

## 17 Nov 2026: Repeats from folder names, and several captions per picture

**Repeats from folder names.** With Also train on its sub-folders ticked, **Repeats from folder names** reads `10_Laffey_base` as ten times an epoch, the naming kohya's sd-scripts and OneTrainer use, with a table of each folder's share and the Max Epochs that keeps the run as long.

**Several captions per picture.** A caption file can hold several captions, one per line, and each time a picture trains one is picked at random. The Captions tab shows them a line at a time, and Add as another line builds tag-plus-sentence files.

**Fixes.** Resume at a new size works with Enable Cache unticked, and a helper on a 16 GB card renders MiniMax H3 previews instead of running out of memory.

[Fizgig v9.7.7 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.7)

## 17 Nov 2026: LoRA Isolation learns on MiniMax H3 video, Royale renders part of a run, and Gizmo's crop box follows the mouse

**LoRA Isolation with Automagic.** Fizgig LoRA Isolation and Leave the rest of the model alone learned nothing with Automagic (every MiniMax H3 and H3 Image preset). Such a run now trains with AdamW, at the Learning Rate box's rate or Adaptive LR's.

**LoRA Royale renders part of a run.** **Epochs from ... to ...** renders the stretch around an epoch you liked, and a finished run's folder lists its epochs again.

**Gizmo's crop box follows the mouse.** It is drawn from the corner you press, moved by dragging inside it and resized by its corners and sides. Whole frame keeps the full picture of a video with non-square pixels.

**Smaller things.** Photos with a colour profile train as they look, captioning models can be stopped while they load, Krea 2 decodes with about 2 GB less VRAM, and Leave the rest of the model alone can be told what your subject is.

[Fizgig v9.7.6 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.6)

## 16 Nov 2026: MiniMax H3 at int8 on any pruned file, and H3 Image on 12 GB cards

**int8 on any pruned H3 file.** A pruned bf16 or fp8 MiniMax H3 or H3 Image file, Comfy-Org's or a fine-tune or merge saved that way, is converted to int8 as it loads, so Auto trains it at int8 instead of stopping at load. H3's pruned bf16 file converts to Comfy-Org's int8 file value for value. The full unpruned checkpoint stays 4-bit.

**H3 Image on 12 GB cards.** Auto swaps blocks for H3 Image's 4-bit base on a small card (15 at 0.25 MP on 12 GB), instead of a plan that spilled into system memory on Windows at about 40 s a step.

**AMD and more.** The Linux AMD installer finds libnuma on Arch and CachyOS, the Training tab no longer loads optimizer libraries to list them, and the pod guide shows how to download a very big dataset straight onto the pod.

[Fizgig v9.7.5 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.5)

## 15 Nov 2026: Gizmo's crop box reworked, AMD fixes, and Automagic v4's real rate

**Gizmo's crop box.** Drag from any corner in any direction; a locked shape grows smoothly instead of jumping; the box reaches every edge of the frame. Move it by dragging inside, type its position and size, place it with the arrows or **Largest**, and keep **Saved boxes**.

**AMD.** A PC with built-in graphics as well as an AMD card now trains on the card (it stopped with "invalid kernel file" before), and `Launch Fizgig AMD.bat check` gives a diagnostic to paste into an issue. Krea 2 LoKR runs at 0.5 MP fit 16 GB AMD cards better: on Linux through expandable memory segments, and on Windows a run that only just fits warns to turn EMA off.

**Automagic v4's real rate.** The run card, the loss chart and the log show the rate Automagic v4 really moves the weights at, not its flat 2.5e-4 cap.

**Smaller things.** Resume Training catches a folder mix-up before the run starts, Image Prep skips face close-ups when the face is under 400 px wide, and Continue on a finished run says it keeps your checkpoints.

[Fizgig v9.7.4 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.4)

## 15 Nov 2026: cleaner H3 Image pictures with LCM, and Stop for a paused run

**H3 Image renders with LCM.** MiniMax H3 Image has a **Sampler** choice on the Samples tab and, separately, in Studio. The new default, **LCM, noise 1.1 → 0.9**, gives much cleaner skin, hands and faces than Euler on text-to-image, the epoch 0 previews included, in the same 6 steps. Euler is still there, and the ⓘ beside it gives the ComfyUI settings for each, so your LoRA renders the same way there. The recipe comes from u/Obvious-Bad7548 on r/StableDiffusion.

**Bigger pictures and a clearer schedule.** H3 Image previews go up to 3072 and 4096, Studio starts at 1280, and Likeness optimization has an ⓘ explaining its schedule, with rows worded like MOSS-Image's Clean-end share.

**Stop a paused run.** While a run is paused, **Stop paused run** ends the pause so the queue can start; **Continue** on its card carries it on later.

[Fizgig v9.7.3 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.3)

## 15 Nov 2026: a regularisation set for LoRAs, AMD fixes, and Gizmo prepares a whole folder

**Train a LoRA against a regularisation dataset.** The Subjects card has a new fold: a folder of captioned pictures of the class you're training, so the LoRA bleeds less into everything else. In our testing DOP and Fizgig LoRA Isolation still do better for most people, so start there; a regularisation set is for the cases that need it.

**Gizmo prepares a whole folder of videos.** **Prepare a folder…** on the video tab makes every video in a folder trainable in one go, into a new folder: 24 fps at real speed, a size and length H3 takes, 32 kHz sound, captions brought along. **Longest clip** keeps clips to what your card trains (56 frames on 16 GB). Clips with 48 kHz or mono sound now train as they are.

**AMD:** Krea 2 renders above 512 px and LoKR training are fixed, a PC with built-in graphics trains on the graphics card, the Linux installer works again, and RX 9070 cards can try SageAttention for Krea 2. **ACE-Step** caches long songs without running out of memory, a helper GPU renders MOSS-Image's SFT previews, and Runs & outputs can purge old runs in one go.

[Fizgig v9.7.2 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.2)

## 14 Nov 2026: every job keeps its own view

**Switch between the run that's training, the runs in your queue and what you're setting up, without losing your place.** A pill at the top right (bottom right on a phone) always says what the tabs are showing: a job's name, or **not yet queued**. Press it and pick another, and the Start, Image Prep, Captions, Samples and Training tabs all change to that job's training folder, captions, masks, sample prompts, settings and previews. The run training now is there to look at, with its Samples tab still changeable; a queued run can be changed and saved back; a paused run takes what you change before Resume. **Set up a new run with these settings** copies the job on show into a new setup named with `_2`, and **Back to the normal view** gives you a clean start.

**Likeness and Style scores belong to the run**: pick your three reference photos once per training folder, and each run keeps its own scores over its own previews. **Star the previews you like**, and the matching checkpoint gets a star too. **A run cut off when Fizgig closed** is offered again at the next start: carry it on, start the next in the queue, or start fresh. And a LoRA name can only be used once per output folder, so two runs never write over each other.

[Fizgig v9.7.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.1)

## 12 Nov 2026: top-end likeness for MiniMax H3 Image

**MiniMax H3 Image now trains likeness at the very top end.** On our hardest test dataset, the best previews look more like the person than all but two of their own 45 photos do, and that held on two more datasets, one harder still. Load **✨ MiniMax H3 Image Standard** (0.25 MP) and train with its settings as they are: a new Likeness optimization schedule (its controls under Advanced), Automagic v4 starting at 2.5e-4 (the most any weight can move, as it steps each one down from there: not comparable to an AdamW rate), and 30 epochs. The presets are back at 0.25 MP: the schedule and the optimizer were what held likeness back, not the picture size.

**Likeness scores now come from AdaFace ViT instead of ArcFace**: its best epochs matched the ones we picked by eye every time. The Samples gallery also shows **your photos**: your own training photos scored against the same reference photos, as a green band on the likeness chart, the realistic top (real photos never score 100%). **Element boost** now needs Target Megapixels 0.75 or more.

[Fizgig v9.7.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.0)

## 11 Nov 2026: Likeness optimization for MiniMax H3 Image

**MiniMax H3 Image has a new Likeness optimization**, and in our tests it improves likeness dramatically. It weights training toward the nearly finished picture, where skin, eyes and fine detail are made, while pose and layout keep up. It's on in the Standard preset (load **✨ MiniMax H3 Image Standard**) and replaces H3 Image's Clean-end share box. It will be updated over the coming days with more ways to customise it.

[Fizgig v9.6.4 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.4)

## 11 Nov 2026: training suddenly slow on Windows? Turn off Sysmem Fallback

If training on Windows with an NVIDIA card is suddenly several times slower, especially after a driver or Windows update, the driver is probably spilling part of the run into system RAM. Open NVIDIA Control Panel → Manage 3D settings → **Global Settings**, set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**, Apply, and restart Fizgig. Use Global Settings, not Program Settings. A few people went from 10–15 s/it back to about 2.5 s/it. Fizgig now shows these steps when it starts, until you tick Don't show this again.

[Install guide](https://github.com/shootthesound/Fizgig/blob/master/docs/INSTALL.md#training-suddenly-several-times-slower-windows-shared-gpu-memory) · [Fizgig v9.6.3 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.3)

## 11 Nov 2026: MiniMax H3 Image presets start at 2.8e-4

**MiniMax H3 Image's presets now start Automagic v3 at 2.8e-4**, up from 2e-4, based on early user feedback: it gave better previews at the presets' 0.5 MP. Automagic mostly keeps the level it starts from, so the start matters. It worked at 1 MP too in a test run. Load a ✨ preset to pick it up.

**Element boost** works best on pictures of 1 MP or more where the boosted part is small in the frame; on small pictures it can teach the LoRA pixelation, unless the boosted part is large in the frame.

[Fizgig v9.6.2 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.2)

## 11 Nov 2026: MiniMax H3 Image presets, and Element boost to try

**MiniMax H3 Image's presets now train at 0.5 MP and start Automagic v3 at 2e-4.** The model seems to prefer 0.5 MP or more. Started at 1e-4, Automagic climbed to about 1.8e-4 straight away, so the presets now start it near where it was heading. Load a ✨ preset to pick these up.

**Element boost is on MiniMax H3 Image**, under Training Parameters, off in every preset: tick **On** to try it. Also, 2048 is a preview size in Studio and the Samples tab for every model.

[Fizgig v9.6.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.1)

## 11 Nov 2026: MiniMax H3 Image, and out-of-memory recovery

**A new model: MiniMax H3 Image**, MiniMax's picture model from the H3 family: text-to-image and edits with up to 16 reference pictures, in 6 steps with no CFG. Train LoRAs, LoKRs, edit LoRAs from before/after pairs and slider LoRAs from photo pairs. Fizgig's training adapter is on by default: without it people came out as caricatures, with it the same dataset gave photographic skin and a clear likeness. The presets train on Automagic v3 with 40% of training on the nearly finished picture (Clean-end share). It runs in about 23 GB with int8, 13 GB in 4-bit. Press **Download models for me** in Preferences.

**Out-of-memory recovery, for every model.** A run that runs out of GPU memory or system RAM carries on by itself where it can, up to three times: from its newest save, then a step lighter. A failed run no longer holds the queue; the next one starts. Thanks to @Murf-Code.

**AMD installs use AMD's stable PyTorch** (torch 2.14.0 for ROCm 10.1) instead of the nightlies. Thanks @scryptio (#319).

Update Fizgig on your computers; your pods follow. [MiniMax H3 Image guide](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_IMAGE.md) · [Fizgig v9.6.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.0)

## 10 Nov 2026: Element boost, and new MOSS-Image settings

**Element boost (experimental), for MOSS-Image, under Training Parameters.** Early in a run, one part of each picture counts much more than the rest, so it's learned sooner. By default it's the face and hair, which brings likeness in faster, most of all when faces are small in the frame. It runs three boosted stretches then one normal for the first 12 epochs or 600 steps, then the run trains as normal. It works with or without masks. **What it boosts** can also be the face only, or one of the Make masks choices: the clothes, the body, the background and so on. It's on in MOSS-Image's Fast, Standard and Turbo Train presets.

**MOSS-Image's Clean-end share now defaults to `11:7:40:8:3`:** 11% until epoch 7, then 40%, with every 3rd epoch back at 11% at half the learning rate. Muon trains differently from AdamW, so the sweet spot moved; starting at 11 lets composition settle and kept the hair from darkening late in a run. It was tuned with Element boost on. Load a ✨ preset to pick it up.

Update Fizgig on your computers; your pods follow. [Element boost guide](https://github.com/shootthesound/Fizgig/blob/master/docs/TRAINING.md#element-boost-one-part-of-each-picture-learns-faster) · [Fizgig v9.5.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.5.1)

## 10 Nov 2026: JoyCaption and booru tags on the Captions tab

**Two new captioners.** **JoyCaption Beta One** is an 8B model made for writing training captions: good with people (it tells men from women and isn't fooled by mirrors) and with every style. It follows the same instructions as Qwen3-VL, and offers its own caption types (Descriptive, Straightforward, Stable Diffusion prompt and more) with a Length, extra options to tick (lighting, camera angle, shot type…), and a box for your own instructions. The **WD EVA02 tagger** writes booru tags (1girl, long hair, smile…) for anime and illustration, which is what Anima and anime SDXL models were trained on (thanks @mart-hill, #313, and @axymeus, #315).

**Preferences has a Captioning models card:** the main model (Krea 2's text encoder), the optional Qwen3-VL 8B, and the other captioners, each with a Download button. Each also downloads itself the first time you use it, and works offline afterwards. **Auto-recaption still uses Qwen3-VL**, and the new captioners never load in a training run, so training is unchanged.

Update Fizgig on your computers; your pods follow. [Fizgig v9.5.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.5.0)

## 9 Nov 2026: Maps in Studio, for any LoRA

**Studio draws heatmaps over its preview, for any LoRA it can load,** including ones you didn't train. Pick a map under the preview: **Where the LoRA acts** (as you've set it, against no LoRA), **What your tweaks change** (move a slider and see where it acts), **Trigger word** (where its attention goes, which on a made-up word often includes any lettering in the picture), and **Blocks** (where each group of the LoRA's blocks acts: on MOSS-Image the Identity group lights up the face, the last blocks edges and texture everywhere). It turns the Profiler's numbers into a picture, and shows which slider to pull down when a LoRA reaches into the background or clothes.

**Two new themes** from @Murf-Code: Cosmic Pigeon and Deep Space, under Preferences → Theme.

Update Fizgig on your computers; your pods follow. [Studio guide: Maps](https://github.com/shootthesound/Fizgig/blob/master/docs/STUDIO.md#maps) · [Fizgig v9.4.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.4.0)

## 9 Nov 2026: Training maps, and a much faster compile warm-up

**See what training does to your pictures, epoch by epoch.** Tick **Training maps** under Training Parameters, and three of your training pictures are checked before training and after every epoch, for a few seconds an epoch. The **Training maps** button on the run card shows each with a heatmap over it: **Learned since the start** (green where the model now gets it right, magenta where it got worse), **Not learned yet**, and **Where the LoRA acts**: for a person it should gather on the face and body, and spreading over clothes or the background means the LoRA is learning those too. On every still-picture model except SDXL (since 9.3.2), a fourth map, **Trigger word**, shows how much of each area's attention goes to your trigger word inside the model. It works on every still-picture model.

**Compiled runs warm up much faster.** The compiler now builds each block for any picture size and caption length from the start. With **Leave the rest of the model alone** or **Fizgig LoRA Isolation**, a MOSS-Image test with 25 picture sizes went from about 19 s a step at the start to a whole 2-epoch run in 84 s. Speed once warmed up is unchanged.

**Full fine-tunes train with the optimizer you pick:** Adafactor by default, or AdamW8bit, AdamW, AdEMAMix8bit or Lion8bit (thanks @RitschRatsch666, #312).

Update Fizgig on your computers; your pods follow. [Training maps guide](https://github.com/shootthesound/Fizgig/blob/master/docs/TRAINING_MAPS.md) · [Fizgig v9.3.0 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.3.0)

## 8 Nov 2026: Faster MOSS-Image training and previews, faster training on every model, and a faster Studio

**Training is much faster, uses far less memory, and likeness is unchanged.** On an RTX 5090, a MOSS-Image LoRA at batch 1 (94 pictures, Muon, 70 epochs) takes about 20 minutes instead of 49. At batch 3, MOSS-Image now matches OneTrainer's speed on the same card in less memory (1.07 s a step in 6.9 GB, against 1.07 s in 7.4 GB). Thanks to @tsk5cb-cmyk, whose logs in #221 showed where the time was going.

**Quick MOSS-Image previews that still look right.** Previews now render on the Base with the Turbo LoRA at 0.6, 8 steps, CFG 2 and the SFT look LoRA: much quicker than full-quality previews, and a good read of how the LoRA looks. Both LoRAs download with the models. Untick Use the Turbo LoRA for full-quality previews.

**A faster Studio.** Studio, LoRA Royale and the Profiler follow the Samples tab, so on MOSS-Image they render with the same quick recipe. On MiniMax H3, Show early's mid-render look takes a third of a second instead of a second and a half.

**What makes training faster.** PyTorch 2.15 keeps far less in memory with gradient checkpointing on (Krea 2 22.9 → 14.9 GB). Muon's step handles a LoRA's matrices together: 12× faster, same results. Batches with captions of different lengths no longer slow attention down. LoKR runs 4–6× faster on every model, including as a Context LoRA (thanks @Nessa2026691, #307).

**Also:** onnxruntime's and Hugging Face's telemetry is off, and Adaptive LR learns a ceiling.

**Your NVIDIA driver must support CUDA 13** (version 580 or newer). The update downloads PyTorch 2.15 (about 3 GB); if Fizgig won't start afterwards, run the updater again and press R to rebuild its Python environment. Fizgig now needs Python 3.11 or newer: the release notes say what to do if yours is on 3.10. AMD installs keep their own PyTorch. Restart your pods to pick up 9.2. [Fizgig v9.2.1 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.2.1)

## 6 Nov 2026: Muon for every picture model

**Improved likeness and training performance across most of the models, thanks to the Muon optimizer.** Every picture model's built-in presets now train on Muon: Klein 9B, Flux 3 Image Klein, Fibo 2.0, Krea 2, Qwen Image 2.1, MOSS-Image, Z-Image Turbo and Base, SDXL, Anima and Vimoo 1.0 Lite.

**Why it helps.** Muon steps each weight matrix as a whole and evens out the update across all its directions, so fine detail (skin texture, hair, fabric) learns as fast as the broad shapes instead of waiting behind them.

**Nothing else to change.** Fizgig scales Muon's step to match AdamW's, so the presets keep their learning rates. It also uses less memory than AdamW. Load a preset again to get it: the Training form and your saved presets keep the optimizer they had. AdamW8bit and AdamW are still in the Optimizer Type row. Full fine-tunes keep Adafactor, and MiniMax H3 and ACE-Step keep their own optimizers. Thanks to @Murf-Code, who brought Muon to Fizgig.

Update Fizgig on your computers, and restart your pods. [Fizgig v9.0.8 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.8)

## 6 Nov 2026: Vimoo 1.0 Lite

**Fizgig trains Vimoo-AI's 9.5B video model**, released under Apache 2.0: one checkpoint for text-to-video and image-to-video at 720p and 24 fps. In our tests its quality and performance sit closer to Wan 2.2 5B than to the newer video models; it's a young model and may improve with later releases.

**Why Lite, and not the full Vimoo 1.0.** If your hardware can run the full Vimoo 1.0, there are probably better video models you can run instead. The full model is two ≈11.7B checkpoints, one per task, working on four times as many tokens per clip. Lite's reason to exist is that it's light, and it trains on a 16 GB card.

**What you get:** LoRA and LoKR from photos and clips, slider LoRAs, full fine-tunes, masked training, and an image-to-video share that trains part of each clip from its own first frame. Training previews render as clips in 12 steps with Vimoo's distilled LoRA; Studio, the Profiler and LoRA Royale work with it, and Studio can start a clip from a picture. **Download models for me** on Preferences fetches the files (about 40 GB), and LoRAs load in ComfyUI with Vimoo's own nodes.

Update Fizgig on your computers, and restart your pods. [Vimoo guide](https://github.com/shootthesound/Fizgig/blob/master/docs/VIMOO.md) · [Fizgig v9.0.7 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.7)

## 25 Oct 2026: Masks from words with SAM 3.1

**Make masks of anything by naming it.** On the Image Prep tab's masks card, choose **SAM 3.1: from words** and type what the masks show ("person", "hair", "the dog", "red dress"), and optionally what to leave out ("glasses"). Meta's Segment Anything model finds it, with much sharper edges than the person finder, around hair especially.

Download it once from the card (1.75 GB), press **Preview on 2 random pictures** to check, then **Make masks**. It runs on the GPU, so make masks when nothing is training. Update Fizgig on your computers, and restart your pods. [Masked training guide](https://github.com/shootthesound/Fizgig/blob/master/docs/MASKED_TRAINING.md) · [Fizgig v8.9.9 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.9)

## 25 Oct 2026: Masked training

**Train on the part of each picture that matters: the person, not the room around them.** A black-and-white mask beside a picture says which part counts. White is trained fully, grey partly, and black only as much as you choose. The picture itself still trains whole, so the LoRA sees your subject in their scene; it just stops copying the scene.

**In our tests of character LoRAs, masks significantly raised both the best likeness a run reached, by eye and in likeness scores, and how quickly it got there, on every recent model. It seems especially effective on MOSS-Image with its default Clean-end share, Slide.** It works for Klein, Krea 2, Qwen Image 2.1, Flux 3, MOSS-Image, Z-Image, SDXL and Anima.

**Make masks in one click** on the Image Prep tab: the person, the person without their clothes, just the face and hair, the body and clothes without the face, the body's skin only, just the clothes, everything but the faces, or just the background (for a place or scene LoRA). With several people in a picture, it can keep just your subject. Or paint your own, or bring masks from another trainer that uses the same naming.

**Prior preservation outside the mask** came in 8.9.7: with **Outside the mask, keep the model's own picture (prior preservation)** on, outside the mask the LoRA learns to draw what the model itself would there, so backgrounds and the model's look stay the model's own. [Fizgig v8.9.7 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.7)

Tick **Train on the parts your masks show** on the Training tab. Update Fizgig on your computers, and restart your pods. [Masked training guide](https://github.com/shootthesound/Fizgig/blob/master/docs/MASKED_TRAINING.md) · [Fizgig v8.9.6 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.6)

## 24 Oct 2026: Faster training on 40 GB+ cards

**Training is faster on cards with 40 GB or more**, which is most pods: A100, A40, A6000, L40S, H100, RTX PRO 6000. Gradient checkpointing saves memory by working parts of each step out twice; a big card doesn't need the saving, so Auto now turns it off when the run fits with room to spare. That's 13–27 % faster per step, measured on Krea 2, Qwen Image 2.1, MOSS-Image, Z-Image and MiniMax H3 (stills and clips).

**Where it doesn't all fit**, at bigger sizes, the last blocks go without it instead: 2–21 % faster.

**Previews keep at least 4 GB free** either way. The figures behind it were measured on A100 80 GB, A40 48 GB (and one capped to 40 GB) and RTX PRO 6000 cards, from 0.25 to 2 MP. Cards of 32 GB and under, rank above 32, LoKR, fine-tunes and sliders keep checkpointing on, as before.

Restart your pods to get it. [Fizgig v8.9.5 release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.5)

## 22 Oct 2026: Your other GPUs, at home or in the cloud, speeding up your run

**▶ [Watch: Your other GPUs speeding up your run](https://www.youtube.com/watch?v=7Ao0gE2b2qw)** (2 minutes)

**A helper is another computer running Fizgig:** a second PC or laptop on your network, a second GPU in this computer, a RunPod pod or a Vast.ai instance. Add one on the new **Helpers** tab: the computers on your network and your running pods are listed for you.

**Previews that never stop training.** Switch **Previews** on, on a helper's tile, and it renders your previews while your GPU keeps training. Click a preview to see which computer rendered it.

**Move a run.** Need your computer back? **Move to…** on the run card pauses the run here and carries it on on the helper. **Bring it back** when you want it; if the other computer goes away, **Carry on here** takes the run back from your last save.

**Train on two GPUs** (experimental). Switch **Training share** on and the helper trains a share of each epoch alongside your GPU. Each GPU trains its own copy of the LoRA on its part of the images, both starting from the same point; at every combine their changes are added into one LoRA, and both carry on from that. So you still get one LoRA that has learned from every image: on a Krea 2 test, combining every 3 epochs, its likeness matched a one-GPU run from the 9th epoch on. Every 3 epochs is the default; **on a fast network** (two GPUs in one computer, or your home network) **combine every epoch** for the closest result to one GPU, at very little time cost. The run waits for the helper before its first epoch so both start together, and the helper's tile says round by round whether the share is saving time. It pays most on long runs, where the time saved adds up.

**A second GPU in this computer:** **Use it as a helper** beside **This computer's other GPU** starts a second Fizgig on that card.

**Your home GPU helping a pod:** **Help another Fizgig with this GPU** renders a pod's previews or trains a share of its run. Tick **Bring its checkpoints home as they're saved**, and the pod can delete itself once they're all home and checked.

**Renting a GPU:** the **Pods** tab lists the RunPod cards free right now, cheapest per run first, with one card or two. On RunPod's page, add a 300 GB **Volume disk** before you deploy ([how](https://github.com/shootthesound/Fizgig/blob/master/docker/README.md#give-it-a-disk-on-runpods-deploy-page)). Fizgig runs on [Vast.ai](VAST.md) too.

Both computers need this version: update Fizgig on your computers, and restart your pods. [Helpers guide](HELPERS.md) · [Training share](TRAINING_SHARE.md)

## 20 Oct 2026: MOSS-Image likeness sooner, and Base previews with the SFT look

**▶ [Watch: Training MOSS-Image LoRAs in Fizgig 8.8.1](https://www.youtube.com/watch?v=UCoCtM8yrBk)** (2 minutes)

**A new Clean-end share default for MOSS-Image: Slide.** It puts 60% of training steps on nearly clean images, where faces and fine detail are learned, until epoch 7, eases down to 30% by epoch 15, and then sends every 2nd epoch back to 60% so likeness doesn't fade. Likeness comes in early, then composition. On the dataset that had given us the most trouble, it was the best of eight settings we tried: around 70% ArcFace likeness from epoch 20 to epoch 60, a very high score (different real photos of the same person often score lower). It's tuned on datasets of up to about 55 images; with many more, a steady 40% with **Single** may suit better. Every MOSS-Image preset uses Slide. A saved form keeps its old value: pick a preset, or pick **Slide** on the Clean-end share control.

**Give Base previews the SFT look** (Samples tab): with **Use the SFT model for samples** off, Fizgig's SFT look LoRA gives your Base previews much of MOSS-Image SFT's look, with no model swap, so previews are much quicker. It's not as good as SFT itself, but a good guide. It downloads itself the first time you tick it (about 2.1 GB). **We still recommend not using the Turbo LoRA for previews.**

**Each enlarged preview says how it was made:** SFT, the Base with the SFT look LoRA, or the Base alone, and whether the Turbo LoRA was on.

**Update ComfyUI.** Many people tell us their Fizgig LoRAs work better since ComfyUI's update this week.

## 20 Oct 2026: MOSS-Image Turbo previews: fast, but don't judge likeness on them

**The MOSS-Image Turbo LoRAs aren't mature yet: they can reduce likeness a lot in previews.** Several people judged a run's likeness on Turbo previews and thought it wasn't learning. Use the Turbo LoRA to check quickly that a run is on track, and judge likeness on full-quality previews: set **Turbo LoRA strength** to 0 on the Samples tab, and Steps and CFG go back with it. With **Change the previews of the run going now** ticked, that applies from the run's next preview. The gallery's amber Turbo line now says this too.

**New for every model: How often to preview and How often to save.** Each is one control: **Every** N epochs, and, switched on, **then from epoch** Y, **every** Z epochs. Switching it on fills in every 5, then from epoch 10 every 1: few previews or checkpoints early, every epoch once the run gets close. The last epoch is always saved, and a fine-tune keeps saving at whole rotations.

## 20 Oct 2026: Kromoss out as a preview model, the Turbo LoRA stays

**Kromoss is no longer offered as the MOSS-Image preview model.** It's too different from MOSS-Image Base for reliable previews of a LoRA trained on Base: side-by-side renders of the same LoRA, prompt and seed on SFT, Kromoss and Base showed it. Previews render on **MOSS-Image SFT** again, and the Preferences row is back to **MOSS-Image SFT DiT (previews)**.

**If you set Kromoss on a MOSS-Image row** (the preview model in place of SFT, or the Base DiT in place of Base), go to Preferences → MOSS-Image and press **Download models for me**: it points each row back to SFT and MOSS-Image Base, downloading whichever you don't have. Your Kromoss files stay on disk.

**Train on MOSS-Image Base, not on Kromoss:** in our test, a LoRA trained on Kromoss began to overbake after about 750 steps (epoch 12 on a 62-image dataset), where the same training on Base held up.

**The Turbo LoRA stays.** lodestones' 8-step Turbo LoRA, distilled from MOSS-Image Base, gives fast previews of your Base: **Download** on the Turbo LoRA row in Preferences, untick **Use the SFT model for samples** on the Samples tab, and set **Turbo LoRA strength** to 1. Steps move to 12 (much better than its card's 8) and CFG to 1. You can turn it on mid-run too: it joins from the next preview. Previews on SFT never take it.

## 19 Oct 2026: MOSS-Image training, fixed

**MOSS-Image LoRAs now learn likeness much sooner, and the picture holds its composition from epoch to epoch.** There's nothing to set: update Fizgig and it's the default.

**What was wrong.** A diffusion model trains at every noise level, from nearly clean pictures to pure noise. The clean end is where faces and fine detail are learned; the noisy end is layout and composition. MOSS-Image's own training schedule puts only about 11% of steps at the clean end. That's why MOSS LoRAs were slow to pick up likeness, and why the picture jumped about between epochs.

**What Fizgig does now.** A new Training-tab setting, **Clean-end share**, puts 30% of training steps at the clean end, close to where Krea 2 and Qwen Image sit, the models that pick up likeness fastest in my own training. It changes training only; how MOSS-Image generates pictures is unchanged.

ArcFace likeness against 3 reference photos, same dataset:

| Epoch | 3 | 6 | 9 | 12 | 15 | 20 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Before (the model's own schedule) | 40% | 44% | 52% | 58% | 63% | 60% |
| Now (Clean-end 30%) | 42% | 59% | 63% | 66% | 69% | 69% |

The old settings peaked at 67% after 30 epochs. On the Standard preset (rank 32, 1 MP) a second dataset reached 72% by epoch 32, above the 71% that the dataset's own photos score against the same reference photos.

**By eye the difference is bigger still: the pictures are far sharper and more accurate, with no body horror, and the composition holds steady instead of hopping between epochs.**

**Fine-tunes too.** A MOSS-Image fine-tune uses the same Clean-end share, and it fits a 16 GB card, the whole model at once: a full Base fine-tune peaked at 12.6 GB at 1 MP.

30 is still a figure to explore; share what you find in the [Reddit discussion](https://www.reddit.com/r/StableDiffusion/comments/1x9khtm/a_potential_fix_for_moss_training_issues/). Empty the box for the model's own schedule.

