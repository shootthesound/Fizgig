<h1 align="center">Fizgig — LoRA & Fine-tune Studio for Klein 9B, Flux 3 Image Klein, Fibo 2.0, Krea 2, MiniMax H3, Vimoo 1.0 Lite, Qwen Image 2.1, MOSS-Image, Ideogram 4.6, SenseNova U1.6, Z-Image Turbo &amp; Base, SDXL &amp; Anima</h1>

<p align="center">
  <strong>Fine-tune base models on consumer GPUs — down to 8 GB. Fix broken LoRAs without retraining. Find the best epoch by eye.</strong><br>
  A train · fine-tune · repair · explore workbench built end-to-end for <strong>Flux 2 Klein 9B</strong>, <strong>Flux 3 Image Klein</strong>, <strong>Fibo 2.0</strong>, <strong>Krea 2</strong>, <strong>MiniMax H3</strong>, <strong>Vimoo 1.0 Lite</strong>, <strong>Qwen Image 2.1</strong>, <strong>MOSS-Image</strong>, <strong>Ideogram 4.6</strong>, <strong>SenseNova U1.6</strong>, <strong>Z-Image Turbo &amp; Base</strong>, <strong>SDXL</strong> and <strong>Anima</strong> — training on photos, video, sound and voices, from quick LoRAs to the full base model.
</p>

<p align="center">
  <a href="https://console.runpod.io/deploy?type=GPU&gpu=RTX+5090&count=1&template=bdrdew7hxw&ref=vkb387ep"><img src="https://img.shields.io/badge/New%20to%20RunPod%3F-Sign%20up%20with%20Google%20to%20support%20Fizgig-4285F4?style=flat&logo=google&logoColor=white" alt="New to RunPod? Sign up with Google to support Fizgig"></a>
</p>
<p align="center">
  <a href="#install"><img src="https://img.shields.io/badge/⬇%20Install%20Fizgig-2EA043?style=for-the-badge&logoColor=white" alt="Jump to the install instructions"></a>
  <a href="https://console.runpod.io/deploy?type=GPU&gpu=RTX+5090&count=1&template=bdrdew7hxw&ref=vkb387ep"><img src="https://img.shields.io/badge/⚡%20Deploy%20on%20RunPod-673AB7?style=for-the-badge&logoColor=white" alt="Deploy Fizgig on RunPod"></a>
  <a href="https://buymeacoffee.com/lorasandlenses"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee"></a>
  <a href="https://github.com/sponsors/shootthesound"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor on GitHub"></a>
</p>
<p align="center">
  <sub>No GPU, or want a bigger one? Fizgig runs on rented hardware — one click, nothing to install.<br>
  On RunPod's page, <b>add a 300 GB Volume disk before Deploy Pod</b> (<a href="docker/README.md#give-it-a-disk-on-runpods-deploy-page">how</a>).<br>
  Deploying through that link supports Fizgig's development at no extra cost to you.</sub>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=yrz0l6URGGk"><img src="docs/assets/fizgig_v8.jpg" alt="Fizgig LoRA & Fine-tune Studio v8.0 — watch the full video tutorial" width="700"></a>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=yrz0l6URGGk"><img src="https://img.shields.io/badge/▶%20Watch%20the%20full%20video%20tutorial-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch the full video tutorial on YouTube"></a><br>
  <sub>Start-to-finish walkthrough — install, prep, caption, train, and the workbench tools</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/models-Klein%209B%20%2B%20Flux%203%20Image%20Klein%20%2B%20Fibo%202.0%20%2B%20Krea%202%20%2B%20MiniMax%20H3%20%2B%20MiniMax%20H3%20Image%20%2B%20Vimoo%201.0%20Lite%20%2B%20Qwen%20Image%202.1%20%2B%20MOSS--Image%20%2B%20Ideogram%204.6%20%2B%20SenseNova%20U1.6%20%2B%20Z--Image%20Turbo%20%26%20Base%20%2B%20SDXL%20%2B%20Anima%20%2B%20ACE--Step%201.5%20XL-blue?style=for-the-badge" alt="Klein 9B + Flux 3 Image Klein + Fibo 2.0 + Krea 2 + MiniMax H3 + MiniMax H3 Image + Vimoo 1.0 Lite + Qwen Image 2.1 + MOSS-Image + Ideogram 4.6 + SenseNova U1.6 + Z-Image Turbo &amp; Base + SDXL + Anima + ACE-Step 1.5 XL">
</p>

> ### 📰 Latest news
> - **Fizgig 10.0.2 — Krea 2 Fast Identity Mode, and a test set for LoRA Isolation.** Train a person on Krea 2 about 1.5x faster a step, with the same likeness in our tests. One button makes a two-person test set for LoRA Isolation, which now trains video clips on the video models. Also SDXL V-Pred checkpoints such as NoobAI V-Pred (@kisuka). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.2)
> - **Fizgig 10.0.1 — New AMD installs work again.** The AMD installer had stopped with an `amdclang++` error since 17 December, on Linux and Windows. Also the fixes made since Fizgig 10, for captions changed during a run, LoRA Isolation previews and pod downloads. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.1)
> - **Fizgig 10 — your Stream Deck, a spare screen or your phone as Fizgig's controls.** Watch a run, steer it and work Studio's sliders from any of them, and choose what every key and card does in Fizgig's own editors. Other hardware takes one Python file. Also SenseNova U1.6 fixes and quicker presets. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v10.0.0)
> - **Fizgig 9.9.9 — SenseNova U1.6.** SenseNova's 8B image model trains in Fizgig: LoRA, LoKR, sliders, edit LoRAs and masked training, with Studio, LoRA Royale, the Profiler and Extract, from a 12 GB card with about 11 GB free (@spaghettified26). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.9)
> - **Fizgig 9.9.8 — Saved caption instructions, and Revise for captions you already have.** Keep a caption task's instructions under names of your own, and tick Revise to have the captioner correct each file's existing caption against the picture. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.8)
> - **Fizgig 9.9.7 — An Ideogram training crash fixed, and one set of sample prompts for a whole queue.** Ideogram 4.6 trains again from ComfyUI's int8 file on cards that need block swap. Write `{trigger}` in a sample prompt and each run in a queue puts its own trigger word there. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.7)
> - **Fizgig 9.9.6 — A better Ideogram training adapter, and Krea 2 fine-tuning on a B300.** Ideogram 4.6 gets a smaller, better training adapter, and the updater switches you over. A full fine-tune of Krea 2 took 49 minutes on a B300 and 7.7 hours on an RTX 5090, and cost less: [the write-up](docs/B300_FINETUNE.md) has the pictures, times and settings. Also a Krea 2 Fine-tune preset and the B300 in the Pods tab. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.6)
> - **Fizgig 9.9.5 — Ideogram 4.6 training adapter.** Following last night's Ideogram 4.6 support, its LoRAs and fine-tunes now train with Fizgig's own training adapter: skin keeps its real texture and likeness arrives sooner. It downloads with the other Ideogram files. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.5)
> - **Fizgig 9.9.4 — Ideogram 4.6.** Ideogram's 9.3B text-to-image and editing model trains in Fizgig: LoRA, LoKR, sliders, edit LoRAs and fine-tunes, with Studio's full block controls. Auto fits it from 8 GB cards up. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.4)
> - **Fizgig 9.9.3 — Faster masked training, and Prodigy + Schedule-Free.** With masked training you can now send only half or a quarter of the background through the model each step, for steps up to 30% faster, while your subject always goes through. Also Prodigy + Schedule-Free in Optimizer Type (@DanPli), two Krea 2 speed options (@knoic) and a Captions tab that opens fast on big folders (@spaghettified26). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.3)
> - **Fizgig 9.9.2 — Anima Turbo previews and Anima 2.9B.** Anima LoRAs now preview on the official Anima Turbo, and the community 40-block Anima 2.9B trains and fine-tunes as its own model, thanks to @xiaofange-hash. Also a seed for any sample prompt and one caption for a regularisation set (@NiceDragon8066), pictures dropped on Image Prep or Captions going into your training folder (@AlonDan), and Studio sizes every 64 pixels. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.2)
> - **Fizgig 9.9.1 — Compile Blocks with masked training works on pods.** A compiled run with masked training and "Outside the mask, keep the model's own picture" no longer stops at its first step on a pod asking for a C++ compiler, thanks to @rsccooperinc and @CoreyCorza. Also a LoKR run's summary shows its factor, thanks to @tommyjohn81. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.1)
> - **Fizgig 9.9.0 — Style presets that learn the style, and CAME is back.** Most models' Style preset now trains on CAME at a fixed 5e-5, which learned a papercut style by epoch 20 where MOSS-Image's old preset learned none in 50; SDXL gets a Style preset too. CAME is back in Optimizer Type for every model, thanks to @sam00778. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.9.0)
> - **Fizgig 9.8.9 — The loss watch on the Captions tab, and Find duplicate pictures.** Each caption card shows its picture's loss-watch verdict with a filter, and a caption saved during a run trains from the next epoch; Image Prep finds duplicate pictures. Also every LoRA's training recipe in its metadata, a quarter-size Krea 2 text cache and a Fibo 2 block swap fix, thanks to @Murf-Code. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.9)
> - **Fizgig 9.8.8 — Auto-recaption corrects your caption, and Royale renders your starred epochs.** Auto-recaption's first try keeps your words and fixes only what the picture doesn't show, and LoRA Royale renders the epochs you starred in the Samples gallery. Also clip captions from several frames, smaller Studio mix saves and edited captions picked up on Continue. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.8)
> - **Fizgig 9.8.7 — LoRA Isolation without split backgrounds, and faster Krea 2 block swap.** Two subjects in one picture stay in one scene, and Krea 2's Faster block swap runs 1.5x faster on an RTX 5090 at the same VRAM. Also a Speed-ups for your graphics card card in Preferences, far less memory on AMD, and drag and drop. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.7)
> - **Fizgig 9.8.6 — MiniMax H3 Image reference Strength and Speed boost.** Studio's reference Strength works on H3 Image, and Speed boost renders its first steps at half size. Also edit references kept in their own shape, a Pillow security update and faster Captions on PNGs. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.6)
> - **Fizgig 9.8.5 — Studio swaps LoRAs for the queue and other tabs too.** A queued job that differs only by its LoRA swaps it on the loaded model, and your next Render swaps yours back; a second Studio tab that loads over the first now says so. Also the Windows AMD launcher's MIOpen path restored. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.5)
> - **Fizgig 9.8.4 — Studio switches LoRAs in a second.** Choosing another primary LoRA in Studio swaps it on the loaded model instead of loading the whole model again. Also AMD's MIOpen kernel database found on Linux and Windows, and GGUF files refused at once. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.4)
> - **Fizgig 9.8.3 — Frankenstein mode: blend MiniMax H3 Image with H3 video.** An experiment in Studio: blend H3 video's blocks into H3 Image to bring some of its sense of motion to stills, starting from the ✨Motion preset, and save a blend as a new base. Also H3 Image in Studio and Flux 3 at bf16 on 16 GB cards, and block swap fixes. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.3)
> - **Fizgig 9.8.2 — MiniMax H3 Image fine-tuning, and Studio as a generator.** MiniMax H3 Image can now be fully fine-tuned, with a built-in preset and the training adapter on, on cards down to 24 GB. Studio renders any base model on its own when no LoRA is loaded, and H3 Image's Studio sizes go up to 12288. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.2)
> - **Fizgig 9.8.1 — Studio's own queue and outputs folder.** Studio queues renders while one is going and saves each job, Save writes straight into `Studio_Outputs` (with Save every render), and the arrows between Baseline and Tweaked hide a pane so it isn't rendered. MiniMax H3 previews can start and end on a picture, and Delete run can keep your newest epochs. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.1)
> - **Fizgig 9.8.0 — MiniMax H3 Turbo previews keep their steps.** Changing a Samples-tab setting during an H3 run no longer sends its Turbo previews to 20 steps (artefacts); they keep your Turbo steps and strength, and Resume takes them too. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.0)
> - **Fizgig 9.7.9 — MiniMax H3 Studio twice as fast, long clips in pieces, Continue and Loop back.** On the int8 base, H3 Studio renders through the int8 kernel ComfyUI uses, so a 5-second clip takes about half the time, and the int8 video VAE works. In pieces makes clips of any length, Continue adds a clip on the end of yours, and Loop back adds one that returns to its first frame. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.9)
> - **Fizgig 9.7.8 — download a dataset onto a pod, caption jobs in the queue, and every preview setting in one place.** On a pod, the Start tab downloads a training folder straight from a Hugging Face, Google Drive or zip link; the Captions tab queues an AI caption job before the run that uses it; the Samples gallery lists every setting the previews render with, ready for ComfyUI. Plus Krea 2 previews on 16 and 24 GB AMD cards, and no more memory corruption from expandable segments on Radeon cards. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.8)
> - **Fizgig 9.7.7 — repeats from folder names, and several captions per picture.** Sub-folders named like `10_name` train that many times an epoch, as in kohya's sd-scripts and OneTrainer, and caption files can hold several captions, one per line, picked at random each time a picture trains and shown a line at a time on the Captions tab. Plus a resume fix and MiniMax H3 helper previews on 16 GB cards. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.7)
> - **Fizgig 9.7.6 — LoRA Isolation learns on MiniMax H3 video, Royale renders part of a run, and Gizmo's crop box follows the mouse.** Fizgig LoRA Isolation and Leave the rest of the model alone learn when Automagic is picked, by switching to AdamW; LoRA Royale renders just the epochs around one you liked; Gizmo's crop box is drawn, moved and resized as you drag; photos with a colour profile train as they look. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.6)
> - **Fizgig 9.7.5 — MiniMax H3 at int8 on any pruned file, and H3 Image on 12 GB cards.** A pruned bf16 or fp8 H3 or H3 Image file converts to int8 as it loads, so Auto trains it at int8 instead of stopping at load. H3 Image's Auto swaps blocks on 12 GB cards instead of spilling into system memory, and the Linux AMD installer works on Arch and CachyOS. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.5)
> - **Fizgig 9.7.4 — Gizmo's crop box reworked, AMD fixes, and Automagic v4's real rate.** Gizmo's crop box drags from any corner, keeps its shape smoothly and reaches every edge, with saved boxes. AMD PCs with built-in graphics train on the graphics card, Krea 2 LoKR fits 16 GB AMD cards better, and Automagic v4 shows the rate it really uses. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.4)
> - **Fizgig 9.7.3 — cleaner H3 Image pictures with LCM.** MiniMax H3 Image renders with LCM by default, in training previews and Studio: much cleaner skin, hands and faces than Euler on text-to-image, with the ComfyUI settings to match. Previews up to 4096 px, and a paused run no longer holds the queue. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.3)
> - **Fizgig 9.7.2 — a regularisation set for LoRAs, AMD fixes, and Gizmo prepares a whole folder.** Train against a regularisation dataset from the Subjects card; Gizmo makes a whole folder of videos trainable, with a Longest clip choice for 16 GB cards; 48 kHz clips train as they are. Krea 2 on AMD fixed above 512 px, the Linux AMD installer works again, and ACE-Step caches long songs on 16 GB cards. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.2)
> - **Fizgig 9.7.1 — every job keeps its own view.** A pill switches the tabs between the run training now, your queued runs and a clean start, each with its own folder, captions, prompts, settings and previews. Likeness and Style scores per run, starred previews, and a run cut off when Fizgig closed is offered again at the next start. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.1)
> - **Fizgig 9.7.0 — top-end likeness for MiniMax H3 Image.** The best previews look more like the person than all but two of their own 45 photos, on our hardest dataset and two more. Load the Standard preset (0.25 MP) and train with it as it is. Likeness now scored by AdaFace ViT, with your own photos' range on the chart. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.0)
> - **Fizgig 9.6.4 — Likeness optimization for MiniMax H3 Image.** In our tests it improves likeness dramatically; on in the Standard preset, in place of the Clean-end share box. More ways to customise it over the coming days. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.4)
> - **Fizgig 9.6.3 — training suddenly slow on Windows?** Turn off NVIDIA's CUDA Sysmem Fallback (Global Settings → Prefer No Sysmem Fallback): a run spilling into system RAM trains several times slower. Fizgig now shows the steps when it starts. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.3)
> - **Fizgig 9.6.2 — MiniMax H3 Image presets start at 2.8e-4.** Based on early user feedback: better previews at the presets' 0.5 MP. Element boost's hint now says it works best on pictures of 1 MP or more where the boosted part is small in the frame. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.2)
> - **Fizgig 9.6.1 — MiniMax H3 Image presets, and Element boost to try.** H3 Image's presets now train at 0.5 MP and start Automagic v3 at 2e-4; Element boost is on H3 Image's Training tab, off in every preset; 2048 previews for every model. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.1)
> - **Fizgig 9.6 — MiniMax H3 Image.** MiniMax's new picture model trains in Fizgig: LoRAs, LoKRs, edit LoRAs and slider LoRAs from photo pairs, with Fizgig's training adapter on by default for photographic skin and likeness, and every workbench tool. Also for every model: runs that run out of memory carry on by themselves where they can, the queue moves on past a failed run, and AMD installs use AMD's stable PyTorch (thanks @scryptio, #319). Out-of-memory recovery thanks to @Murf-Code. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.6.0) · [MiniMax H3 Image guide](docs/MINIMAX_IMAGE.md)
> - **Fizgig 9.5.1 — Element boost, and new MOSS-Image settings.** On MOSS-Image, early in a run, the face and hair (or another part you pick) count much more than the rest, so likeness comes in faster, with or without masks; on in MOSS-Image's Fast, Standard and Turbo Train presets. MOSS-Image's Clean-end share now starts at 11 (`11:7:40:8:3`): with Muon the sweet spot moved, and it pairs with Element boost. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.5.1) · [Element boost guide](docs/TRAINING.md#element-boost-one-part-of-each-picture-learns-faster)
> - **Fizgig 9.5 — JoyCaption and booru tags.** Two new captioners on the Captions tab: JoyCaption Beta One for detailed training captions (good with people, mirrors and every style, with its own caption types and extra options), and the WD EVA02 tagger for booru tags, for anime and illustration models like Anima. Download them from Preferences' new Captioning models card, or they download themselves on first use. Auto-recaption and training are unchanged. Thanks @mart-hill (#313) and @axymeus (#315). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.5.0)
> - **Fizgig 9.4 — Maps in Studio.** Heatmaps over Studio's preview for any LoRA, one you didn't train included: where it acts, what your slider changes do, where the trigger word's attention goes, and where each group of its blocks acts. Plus two new themes, Cosmic Pigeon and Deep Space (thanks @Murf-Code). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.4.0) · [Studio guide](docs/STUDIO.md#maps)
> - **Fizgig 9.3 — Training maps.** See what training does to your pictures, epoch by epoch: heatmaps over three of your own pictures show what the LoRA has learned, what it hasn't yet, and where it's changing things it shouldn't, on every still-picture model, with a trigger-word attention map on every still-picture model except SDXL (9.3.2). Compiled runs warm up much faster, above all with Leave the rest of the model alone and Fizgig LoRA Isolation, and full fine-tunes train with the optimizer you pick (thanks @RitschRatsch666, #312). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.3.0) · [Training maps guide](docs/TRAINING_MAPS.md)
> - **Fizgig 9.2 — faster training on PyTorch 2.15, with less memory.** A MOSS-Image LoRA at batch 1 on an RTX 5090 takes 20 minutes instead of 49, batch training matches OneTrainer's speed with less memory, and likeness is unchanged. Muon is 12× faster, LoKR 4–6× faster, and telemetry is off. Needs an NVIDIA driver with CUDA 13 (580+). Thanks @tsk5cb-cmyk (#221) and @Nessa2026691 (#307). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.2.1)
> - **Fizgig 9.0.8 — Muon for every picture model.** Improved likeness and training performance across most of the models: every picture model's built-in presets now train on the Muon optimizer, at their existing learning rates (thanks @Murf-Code). Load a preset again to get it. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.8)
> - **Fizgig 9.0.7 — Vimoo 1.0 Lite.** Vimoo-AI's 9.5B Apache 2.0 video model trains in Fizgig from photos and clips: LoRAs, LoKR, sliders, full fine-tunes and masked training, with clip previews in 12 steps and image-to-video in Studio, on a 16 GB card. In our tests it sits closer to Wan 2.2 5B than to newer video models; we support Lite because it's light. Also Batch size Auto on 40 GB+ cards, and Studio waits for Update. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.7)
> - **Fizgig 9.0.6 — Identity mode for Extract.** Tick Identity mode and a character's identity blocks keep 4× the rank, so a fine-tune extracted as a LoRA keeps its likeness at a small size (MOSS-Image and Qwen Image 2.1; MOSS also gets Fast Identity Mode and Studio's identity presets). Full fine-tunes can train in batches, and the per-image loss watch now works at any Batch size (thanks @Murf-Code). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.6)
> - **Fizgig 9.0.5 — Batch size.** Train up to 8 pictures a step on every model except ACE-Step (thanks @Murf-Code and @tsk5cb-cmyk). It pays most with block swap (Qwen Image 2.1 2.7× faster at batch 3) and on smaller models (Anima 2.6×, SDXL 2.3× on a 4090), and the Training tab says what the batch needs on your card. Move to… can batch a run on a bigger pod and bring it back at your own size. Also fixed: Flux 3 Image Klein's download, and Klein's VAE sharing a name with Z-Image's. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.5)
> - **Fizgig 9.0.4 — Fibo 2.0.** BRIA's 8.2B model for text-to-image and editing trains in Fizgig: LoRAs, edit LoRAs, slider LoRAs and full fine-tunes from a 12 GB card, 4-step Turbo previews, masked training, and every workbench tool. Everything it saves loads in ComfyUI. Brought to Fizgig by @spaghettified26. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.4) · [Fibo 2.0 guide](docs/FIBO2.md)
> - **Fizgig 9.0.1–9.0.3 — transparent pictures, new optimizers, H3 masks.** **Transparent PNGs** train with their transparency on Qwen Image 2.1, and the previews keep it (thanks @CognitiveDiffusion); on every other model they're laid on white, as the captioner sees them, instead of on the colour hidden behind them. Three new optimizers, **Prodigy, Muon and Automagic v4** (thanks @Murf-Code), **masked training for MiniMax H3 stills** (thanks @spaghettified26), Studio settings kept inside a downloaded picture, a right-click menu in the app window, the Pods tab on RunPod's new API, and Start downloads the model if it's missing. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.3)
> - **Fizgig 9 — refinements, and Detail crops for styles.** The 63 releases since 8.0 brought together: an app that explains itself, runs that survive things going wrong, and pods that work like your own computer. New in 9, **Detail crops** train each picture as a square crop at its own scale too, so brushwork, grain and texture train pixel for pixel, and a **Style score** in the Samples gallery gives a style LoRA a number to watch epoch by epoch (thanks @Murf-Code). Caption tasks now cover people, characters, objects, products, styles and concepts, and Adaptive LR judges plateaus on a 3-epoch average. FIBO 2.0 is on its way (#250, @spaghettified26). [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v9.0.0)
> - **Fizgig 8.9.7–8.9.98 — Z-Image Base, masks from words, and more.** **Z-Image Base** trains as its own model, with previews on Turbo (8.9.95, thanks @girzai), and a bigger 8B captioning model can be picked in Preferences (thanks @Dwuuds). **SAM 3.1** makes masks of anything you name, and **Edit masks** fixes them by hand (8.9.9, 8.9.91). Train on **sub-folders** (8.9.92), eight **themes** (8.9.93), **Start at a smaller size**, **caption dropout** and a **Run summary** (8.9.98), and your pods log you in by themselves (8.9.97). [All releases](https://github.com/shootthesound/Fizgig/releases)
> - **Fizgig 8.9.6 — masked training.** Train on the part of each picture that matters: the person, not the room around them. A black-and-white mask beside a picture says which part counts, and Image Prep makes them for a whole folder in one click (the person, just the face and hair, the body without the face, and more). In our tests of character LoRAs, masks significantly raised both the best likeness a run reached, by eye and in likeness scores, and how quickly it got there, on every recent model. It seems especially effective on MOSS-Image with its default Clean-end share, Slide. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.6) · [Masked training guide](docs/MASKED_TRAINING.md)
> - **Fizgig 8.9.5 — faster training on 40 GB+ cards.** On most pods (A100, A40, A6000, L40S, H100, RTX PRO 6000) Auto now turns gradient checkpointing off when the run fits with room to spare: 13–27 % faster per step on Krea 2, Qwen Image 2.1, MOSS-Image, Z-Image and MiniMax H3. Where it doesn't all fit, the last blocks go without it: 2–21 % faster. Previews keep at least 4 GB free, and cards of 32 GB and under train as before. [Release notes](https://github.com/shootthesound/Fizgig/releases/tag/v8.9.5)
> - **Fizgig 8.9.0 — your other GPUs, at home or in the cloud, speeding up your run.** A helper is another computer running Fizgig: a second PC or laptop, a second GPU in this computer, or a RunPod or Vast.ai pod. It renders your previews so training never stops for them, takes over a run while you need your computer, or trains a share of each epoch alongside your GPU. In a share, each GPU trains its own copy of the LoRA on its part of the images and the copies' changes are added into one LoRA at every combine: in testing its likeness matched a one-GPU run. On a fast network, combine every epoch for the closest result. It pays most on long runs. Training on a pod? Your home GPU can help it, and its checkpoints come home as they're saved. [Release notes](docs/RELEASE_NOTES_v8.9.0.md) · [▶ Watch the video](https://www.youtube.com/watch?v=7Ao0gE2b2qw) · [Helpers guide](docs/HELPERS.md)
> - **Fizgig 8.8.1 — MOSS-Image likeness sooner, and previews with the SFT look.** A new Clean-end share default, **Slide**, brings likeness in early and keeps it: on our most difficult dataset, the best of eight settings we tried, around 70% likeness from epoch 20 to epoch 60. Base previews can take on much of MOSS-Image SFT's look with no model swap, every enlarged preview says how it was made, and Krea 2's Auto precision no longer picks a slow setup on 16 GB cards. 8.8.2 stops the web UI freezing when you open it during a long run. [Release notes](docs/RELEASE_NOTES_v8.8.1.md) · [8.8.2](docs/RELEASE_NOTES_v8.8.2.md) · [▶ Watch the video](https://www.youtube.com/watch?v=UCoCtM8yrBk) · [MOSS-Image guide](docs/MOSS_IMAGE.md)
> - **Fizgig 8.5 — MOSS-Image.** OpenMOSS's new 5B open image model trains in Fizgig: LoRAs, LoKRs, sliders, full fine-tuning, Multi Concept and Fizgig LoRA Isolation, with previews on MOSS-Image SFT, the model most people generate with, and every workbench tool. Brought to Fizgig by @Murf-Code. 8.5.1 fixes the GPU readout on AMD cards (thanks @scryptio); 8.5.3 fixes Linux launching; 8.5.4 makes MOSS-Image previews render as ComfyUI does; 8.5.5 trains MOSS-Image at 1 MP; 8.5.8 fixes MOSS-Image training with block swap; 8.5.9 makes MOSS-Image Studio renders faster; 8.6.0 improves MOSS-Image likeness and adds an option for training on SFT; 8.6.1 fixes noisy Qwen Image 2.1 previews; 8.7 brings MOSS-Image likeness much sooner with a new Clean-end share option, 30% by default since 8.7.1, fine-tunes included in 8.7.2, since 8.7.3 a fine-tune fits a 16 GB card, and 8.7.4 adds an 8-step Turbo LoRA for fast previews on Base, 8.7.5 lets MOSS-Image train on computers with 16 GB of RAM, 8.7.6 fixes the cache on a resume and for a refilled folder, 8.7.7 drops Kromoss, 8.7.8 adds preview and save schedules, 8.7.9 is a maintenance release, and 8.8.0 fixes resuming a run on Python 3.10. [Release notes](docs/RELEASE_NOTES_v8.8.0.md) · [MOSS-Image guide](docs/MOSS_IMAGE.md)
> - **Fizgig 8.4 — Fizgig LoRA Isolation.** Train two people into one LoRA and every stranger keeps their own face: with a normal LoRA 48 of 50 strangers came out looking like the trained person, with LoRA Isolation 0 of 50, at the same likeness. DOP from @ostris's AI-Toolkit at its base, with Fizgig's own techniques on top, set up on the Training tab's new Subjects card, on every model except ACE-Step. 8.4.2 adds a trigger word checker on the same card. [Demo](https://youtu.be/CNh4sN5vN_8) · [How to set it up](https://youtu.be/8uW5NdL5b20) · [Release notes](docs/RELEASE_NOTES_v8.4.0.md)
> - **Fizgig 8.1 — Flux 3 Image Klein, from day one.** Black Forest Labs' new 5.6B text-to-image and edit model trains in Fizgig the day it came out: LoRAs, LoKRs, edit LoRAs from before/after pairs, slider LoRAs and full fine-tuning, from an 8 GB card, with every workbench tool, prompt travel and edit chains in LoRA Royale included. [Release notes](docs/RELEASE_NOTES_v8.1.0.md) · [Flux 3 guide](docs/FLUX3.md)
> - **Fizgig 8 — the new app (yes, the web UI).** Fizgig opens in its own window or your browser, and your phone can watch a run. One **Pods** tab opens your other computers' GPUs, found on your network by themselves, and RunPod pods, logged in for you. What's training and what's up next sit in the sidebar on every tab, and **Runs & outputs** keeps every run. Updating keeps your settings, presets, folders and queued runs; a welcome tour on the first start shows where everything went. [Release notes](docs/RELEASE_NOTES_v8.0.0.md) · [The app](docs/WEB_UI.md)
>
> [All releases →](https://github.com/shootthesound/Fizgig/releases)

---

## What Fizgig is

A trainer and workbench for image, video and music models, in its own window on your computer, in your browser, or on a rented GPU — and you can watch a run from your phone. Every trainer makes LoRAs; Fizgig is also built around what you do with them afterwards:

- **Fix** a LoRA block by block without retraining: drag a slider per block, save a new `.safetensors`.
- **Explore** variations: 🎲 I'm feeling lucky in Studio rolls new block strengths within your limits; keep the ones you like.
- **Find** the best epoch by eye: LoRA Royale renders every epoch on one seed with a crossfade, and exports shareable loops.
- **Profile** which blocks carry identity, style and detail before you touch anything.
- **See** where training and a LoRA act: [training maps](docs/TRAINING_MAPS.md) draw heatmaps over your own pictures each epoch (what's learned, what isn't yet, where the LoRA acts, where the trigger word's attention goes), and Studio's Maps draw the same over any LoRA's render, block group by block group.
- **Train beyond LoRAs:** LoKR, or the full base model itself: Anima on an 8 GB card, the larger models on 16 GB. A LoRA extracted from a fine-tune came out better than one trained directly at the same rank.

Memory plans itself: precision, block swap and previews size to your free VRAM, and if a preview can't fit, training keeps going. Fizgig loads kohya, PEFT, OneTrainer, AI-Toolkit and LyCORIS LoRAs, and saves `.safetensors` that drop straight into ComfyUI. Free and open source.


https://github.com/user-attachments/assets/2db82d0d-e7ed-4f60-a79c-d2ac1f4984ac

<p align="center"><sub>The Fizgig 8 tour · <a href="https://youtu.be/F8F-vuiZd88">watch it on YouTube</a></sub></p>

## Supported models

| Model | Trains on | LoRA | LoKR | Slider / Edit LoRA | Full fine-tune | Smallest card | Guide |
|---|---|---|---|---|---|---|---|
| **Flux 2 Klein 9B** | photos | ✅ | ✅ | ✅ slider + edit | ✅ experimental | 10 GB | [Klein 9B](docs/KLEIN.md) |
| **Flux 3 Image Klein** (5.6B), experimental | photos | ✅ | ✅ | ✅ slider + edit | ✅ experimental | 8 GB | [Flux 3 Image Klein](docs/FLUX3.md) |
| **Fibo 2.0** (8.2B), experimental | photos | ✅ | — | ✅ slider + edit | ✅ experimental | 12 GB | [Fibo 2.0](docs/FIBO2.md) |
| **Krea 2** (12.9B) | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 8 GB | [Krea 2](docs/KREA2.md) |
| **MiniMax H3** (33B) | photos, video clips, sound, voice | ✅ | ✅ | ✅ slider | ✅ experimental | 16 GB | [MiniMax H3](docs/MINIMAX_H3.md) |
| **MiniMax H3 Image** (33B), experimental | photos | ✅ | ✅ | ✅ slider + edit | — | 12 GB | [MiniMax H3 Image](docs/MINIMAX_IMAGE.md) |
| **Vimoo 1.0 Lite** (9.5B), experimental | photos, video clips | ✅ | ✅ | ✅ slider | ✅ experimental | 16 GB | [Vimoo 1.0 Lite](docs/VIMOO.md) |
| **Qwen Image 2.1** | photos | ✅ | ✅ | ✅ slider + edit | ✅ experimental | 10 GB | [Qwen Image 2.1](docs/QWEN_IMAGE.md) |
| **MOSS-Image** (5B), experimental | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 12 GB | [MOSS-Image](docs/MOSS_IMAGE.md) |
| **Ideogram 4.6** (9.3B) | photos | ✅ | ✅ | ✅ slider + edit | ✅ experimental | 8 GB | [Ideogram 4.6](docs/IDEOGRAM46.md) |
| **Z-Image Turbo** (6B), experimental | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 12 GB | [Z-Image Turbo](docs/ZIMAGE.md) |
| **SDXL** (any checkpoint), experimental | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 8 GB | [SDXL](docs/SDXL.md) |
| **Anima** (2B), experimental | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 8 GB | [Anima](docs/ANIMA.md) |
| **Anima 2.9B** (community), experimental | photos | ✅ | ✅ | ✅ slider | ✅ experimental | 8 GB | [Anima](docs/ANIMA.md#anima-29b) |
| **ACE-Step 1.5 XL** (4B), experimental | songs | ✅ | — | ✅ slider | ✅ experimental | 16 GB | [ACE-Step](docs/ACESTEP.md) |
| **SenseNova U1.6** (8B MoT), experimental | photos | ✅ | ✅ | ✅ slider + edit | — | 12 GB | [SenseNova U1.6](docs/SENSENOVA_U16.md) |

Every image and video model gets all four workbench tools; ACE-Step has Studio and Extract. Qwen Image 2.1 trains on the base model and previews on Qwen's own Turbo (8 steps, CFG 1); your LoRAs work on both. MOSS-Image trains on Base and previews on MOSS-Image SFT, the model most people generate with. MiniMax H3 also makes **RefMods**, tuned against H3 itself rather than a plain encode ([how do I…?](docs/REFMOD_HOWDOI.md)). Fizgig's training adapters for [Qwen Image 2.1](https://huggingface.co/ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter) and [Z-Image Turbo](https://huggingface.co/ShootTheSound/Fizgig-Z-Image-Turbo-Training-Adapter) and [MiniMax H3 Image](https://huggingface.co/ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter) are free on Hugging Face for any trainer. Ideogram 4.6 trains and previews on its one checkpoint, 12 steps with no CFG, and edits from reference pictures. Full fine-tuning has [its own guide](docs/FINETUNE.md).

## The workbench

Each tool works on your own runs **or any LoRA you've downloaded**, and they hand off to each other. [More detail](docs/TRAINING.md).

- **Studio** (was Repair Studio) — a live slider per block with a side-by-side preview, donor-LoRA blending, **🎲 I'm feeling lucky** for random variations within your limits, and an exact baked save. On H3 the previews are clips with sound, with a background block library and first/last-frame pinning. [Guide](docs/STUDIO.md)
- **LoRA Royale** — every epoch on one seed, an optional likeness score, and MP4/GIF exports: epoch morphs, seed/prompt/strength travels, comparison sheets.
- **Profiler** — a colour-coded per-block report that Studio reads inline.
- **Extract** — shrink any LoRA to a lower rank.

<p align="center"><img src="docs/assets/screenshots/studio.png" alt="Studio: a LoRA's blocks beside the baseline and tweaked previews" width="800"></p>

## Training features

- **Presets per model**: pick a ✨ preset on the Training tab and go.
- **Slider LoRAs** (Klein 9B, Flux 3 Image Klein, Fibo 2.0, Krea 2, MiniMax H3, Vimoo 1.0 Lite, Qwen Image 2.1, MOSS-Image, Ideogram 4.6, SenseNova U1.6, Z-Image Turbo, SDXL, Anima): a LoRA whose strength is a dial between two looks, from photo pairs or three prompts, and a slider from prompts can be steered while it trains (change its ends, it trains on toward them). Krea 2's **Ultra mode** trains the composition blocks only, so the dial holds up at much higher strengths. It works best for sliders trained from prompts, and with photo pairs when the change is compositional.
- **Edit LoRAs** (Klein 9B, Flux 3 Image Klein, Fibo 2.0, Qwen Image 2.1, Ideogram 4.6, SenseNova U1.6): teach an edit from pairs of original and edited photos, then apply it to any photo.
- **Fizgig LoRA Isolation, on the Subjects card** (every model except ACE-Step): up to four people in one LoRA, each from their own folder. Fizgig's own techniques combined with DOP keep your subjects to their trigger words: leave the trigger out and you get the model's own people, and in a group picture your subjects, strangers and people the model already knows each keep their own face. [See it in action](https://youtu.be/CNh4sN5vN_8) · [How it works](docs/LORA_ISOLATION.md) · [How to set it up (video)](https://youtu.be/8uW5NdL5b20) · [How to caption for it](docs/MULTI_PERSON.md).
- **Masked training** (every image model): train on the part of each picture that matters, the person and not the room around them. Image Prep makes the masks for a whole folder in one click, or you paint your own. In our tests of character LoRAs it significantly raised both the best likeness and how quickly runs got there. Sending only part of the background through the model each step makes steps up to 30% faster. [How it works](docs/MASKED_TRAINING.md)
- **Element boost** (MOSS-Image, MiniMax H3 Image and Ideogram 4.6, under Training Parameters): early in a run, the face and hair, or another part you pick, count much more than the rest, so likeness comes in faster. With or without masks. [How it works](docs/TRAINING.md#element-boost-one-part-of-each-picture-learns-faster)
- **Adaptive LR**: a plateau tracker that raises or lowers the rate within your Min/Max, with rollback on instability.
- **Weight averaging (EMA)**, on by default where it's measured to help.
- **Context LoRA**: train on top of a frozen, active LoRA so the two coexist (a face on a style, an outfit on a character). No other trainer does this.
- **Pause and resume** with full state, plus a **training queue** for back-to-back runs.
- **The trainer curates your dataset while it trains** (every model except MiniMax H3). Every image starts as useful training data; the watch follows each one's loss, and only when an image stops teaching the model does it step in: throttle it, recaption it, and as a last resort set it aside. It also tells you when the whole run has plateaued. No other trainer does this.
- **Fast previews** in a few steps on a turbo or distilled model where one exists: Klein's and Flux 3 Image Klein's distilled models, Anima Turbo, the Turbo LoRAs for Fibo 2.0, Krea 2, MiniMax H3, Qwen Image 2.1 and Anima, Vimoo's distilled LoRA, and Qwen Image 2.1's Turbo model.
- **A sample gallery that scores likeness** live, and a run visualiser to scrub epochs.
- **Dataset prep**: AI captions with Qwen3-VL, JoyCaption or Florence-2, booru tags with the WD EVA02 tagger, bilingual captions, face crops, and a Look Consistency Filter. Sub-folders train with kohya-style repeats (`10_name`), and a caption file can hold several captions, one per line.
- **Face backends for every kind of character**: face crops, the Look Filter and likeness scores work on anime, furry and fursuit characters as well as people (see the section below).
- **Gizmo** (MiniMax H3): cut clips with scene detection, crop to the subject, and record or segment a voice dataset with Whisper transcription.

Full list: [docs/TRAINING.md](docs/TRAINING.md). Everything also runs headless: [docs/CLI.md](docs/CLI.md).

## One app, wherever you are

- **In its own window** (`Launch Fizgig.bat`), or **in your browser** (`Launch Fizgig in browser.bat`) — the same app either way.
- **The queue in sight**: what's training and what's queued sit in the sidebar on every tab; a held queue says why, with Start queue right there. **Continue** on any run in Runs & outputs picks it up again from its last save, so you can pause one project, train another and come back.
- **On your phone or another computer**: set a password in Preferences and open it over your network, or scan the Start tab's **Open on your phone** QR code and you're straight in; add it to your phone's home screen and it opens like an app.
- **On a Stream Deck, a spare monitor or your phone as a deck**: the run's progress, previews and buttons, and Studio's sliders, with an editor to choose what every key and card does ([how](docs/WEB_UI.md#stream-deck)). Hardware Fizgig doesn't know takes [one Python file](docs/HARDWARE_LAYER.md).
- **On your other computer's GPU**: train on your desktop's card from your laptop. Fizgig finds your other computers running it, and the **Pods** tab opens one as it does a pod ([how](docs/WEB_UI.md#your-other-computers-use-ones-gpu-from-another)).
- **On a rented GPU**: the **Pods** tab finds the card that's cheapest per run among those RunPod has free right now (one card or two), deploys it, opens the pod in the same window (logged in for you), and sends a training folder from your computer straight to it. Prefer Vast.ai? Fizgig has a template there too, with https addresses and a stop when the run finishes ([Vast.ai](docs/VAST.md)).
- **Your other GPUs helping**: a second computer, a second GPU in this one, or a pod renders your previews so training never stops for them, trains a share of each epoch alongside yours, or takes over a run while you game or someone else needs the computer, then hands it back. A pod's checkpoints can come home as they're saved, and the pod can be deleted once they're all here ([Helpers](docs/HELPERS.md)).
- **Runs & outputs** keeps every run with its loss graph, notes, previews and checkpoints, and starts any of them again with the same settings.

<p align="center">
  <img src="docs/assets/screenshots/pods.png" alt="The Pods tab: a laptop found on the network, and a RunPod pod" width="640">
  <img src="docs/assets/screenshots/phone.png" alt="A run on a phone: progress, loss, time left and what's up next" width="150">
</p>

<p align="center"><img src="docs/assets/hardware/deck_pages.png" alt="Fizgig on a 15-key Stream Deck: Home, Training, Samples and Studio" width="800"></p>

More: [docs/WEB_UI.md](docs/WEB_UI.md).

## Face backends

Face crops, the Look Consistency Filter and every likeness score can work on anime, furry and drawn characters and fursuits too, not just people.

**The defaults are InsightFace (face finder) and AdaFace ViT (look match).** People's sets need nothing changed. Everything else is opt-in: open **Image Prep → Anime/furry/drawn characters** and pick:

- **Face finder**: **Anime/furry/drawn (YOLO model)** for characters, or **Both** for a set with people and characters in it.
- **Look match**: **Anime/furry/drawn** for characters, or **Auto (Decide for each set)**. Each look match has its own thresholds, and saved scores record which one made them.

Setup (which face model to use and how to get it), numbers and limitations are in [docs/FACE_BACKENDS.md](docs/FACE_BACKENDS.md).

## Install

Needs an NVIDIA RTX 30/40/50-series or an AMD Radeon with ROCm, Windows 10/11 or Linux, Python 3.11–3.13, and 32 GB of system RAM recommended. Full requirements, AMD ROCm and model downloads: [docs/INSTALL.md](docs/INSTALL.md).

Clone the repo rather than downloading the ZIP (the updater pulls with git):

```bash
git clone https://github.com/shootthesound/Fizgig.git
cd Fizgig
```

- **Windows (NVIDIA):** double-click `install_fizgig.bat`, then launch with `Launch Fizgig.bat` (its own window) or `Launch Fizgig in browser.bat` (in your web browser); update with `update_fizgig.bat`.
- **Linux (NVIDIA):** `python install_fizgig.py`, then `./launch_fizgig.sh` or `./launch_fizgig_browser.sh`; update with `./update_fizgig.sh`.
- **AMD ROCm:** see [docs/INSTALL.md](docs/INSTALL.md).

Model files download from the **Preferences** tab: one **Download models for me** button per model.

### No GPU? Rent one

**Nothing to install on your computer:** the whole app runs on the pod, in your browser.

1. **[⚡ Deploy on RunPod](https://console.runpod.io/deploy?type=GPU&gpu=RTX+5090&count=1&template=bdrdew7hxw&ref=vkb387ep)**, and add a **300 GB Volume disk** before **Deploy Pod**: RunPod doesn't add one for you ([how](docker/README.md#give-it-a-disk-on-runpods-deploy-page)).
2. Wait for **Ready** in the pod's **Logs** tab; the password is printed under it.
3. **Connect → HTTP port 8081**, and log in with that password. (Opened from Fizgig on your own computer, with your RunPod API key on its Pods tab, the pod logs you in by itself.)
4. **Preferences → Download models for me**, upload your training folder on the **Start** tab, and press **Start** on the **Training** tab.

Prefer Vast.ai? The same image runs there: **[Fizgig on Vast.ai](https://cloud.vast.ai/?ref_id=757773&creator_id=757773&name=Fizgig%20LoRa%20Training%20and%20Fine-tuning)** ([guide](docs/VAST.md)).

Step by step: [Quick start](docker/README.md#quick-start-nothing-installed-on-your-computer). The pod also has a drag-and-drop file manager for big datasets and fine-tunes (the **File manager** button in the sidebar), one-click model downloads and an optional auto-stop when training finishes. Opened from your own Fizgig, a pod runs the same version as your computer ([which Fizgig a pod runs](docker/README.md#which-fizgig-a-pod-runs)). [The full pod guide](docker/README.md).

Mid-job on the old pod with the remote desktop? It stays available as **[Fizgig Classic v7.x](https://console.runpod.io/deploy?type=GPU&gpu=RTX+5090&count=1&template=faoq8ed6um&ref=vkb387ep)**, and pods you already have keep running as they are.

## Getting started

Work down through the numbered tabs:

1. **Start** — set your training image folder.
2. **Image Prep** (optional) — resize, face-crop, and filter out images that don't match the look.
3. **Captions** — trigger-word or AI captions.
4. **Samples** — the preview prompts that render during training.
5. **Training** — pick a model and a preset, click **Start Training**.

<p align="center"><img src="docs/assets/screenshots/training_run.png" alt="The Training tab: a run going, with its progress, Pause, Stop and Add to queue" width="800"></p>

**Tip: give one sample prompt something your dataset doesn't have,** such as a specific pose, angle or setting that none of your photos show (for example "looking over her shoulder from a low angle" when your photos are all straight-on portraits). Early epochs follow it. When a LoRA starts to overtrain, that is the first thing to fail: the previews drift back to your dataset's framing even though the prompt asks for something else. The last epoch that still follows it is a good one to keep.

The unnumbered tabs are Runs & outputs, the workbench (Profiler, Studio, LoRA Royale, RefMod Toolkit, Extract, Metadata), Preferences, and Pods. The [video tutorial](https://www.youtube.com/watch?v=yrz0l6URGGk) walks through all of it.

### Updating from Fizgig 7

Run `update_fizgig.bat` as always. Fizgig 7's desktop app is replaced by the new one: start it with **Launch Fizgig.bat** from now on (`run_fizgig.bat` is gone, so point a shortcut at the new file). Everything of yours moves into one `user_data` folder: your settings, presets, models, cache and queued runs come across, Fizgig opens on the model you last trained, and the welcome on the first start shows where everything went.

<p align="center"><img src="docs/assets/screenshots/welcome.png" alt="The welcome on the first start: a short tour beside what's the same and what's new" width="720"></p>

**Community translation:** [Korean (한국어)](https://github.com/ssain3d-lgtm/Fizgig-Korean-Translated-Ver) by @ssain3d-lgtm, an unofficial add-on that translates the UI at runtime without touching Fizgig's files and uninstalls with one script. If you hit a bug with it installed, uninstall and reproduce before reporting here; translation issues go to its repo.

---

## Support the project

Fizgig is free. If it saves you time or makes your LoRAs better, a coffee or a GitHub sponsorship keeps it going:

<a href="https://buymeacoffee.com/lorasandlenses"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee"></a> <a href="https://github.com/sponsors/shootthesound"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor on GitHub"></a>

Renting through the [RunPod link](https://console.runpod.io/deploy?type=GPU&gpu=RTX+5090&count=1&template=bdrdew7hxw&ref=vkb387ep) supports development too, at no extra cost to you. **Add a 300 GB Volume disk on RunPod's page before Deploy Pod** ([how](docker/README.md#give-it-a-disk-on-runpods-deploy-page)).

---

## Documentation

| Guide | What's in it |
|---|---|
| [Install and requirements](docs/INSTALL.md) | Hardware, system RAM, AMD ROCm, model downloads, VRAM tables |
| [Klein 9B](docs/KLEIN.md) · [Flux 3 Image Klein](docs/FLUX3.md) · [Fibo 2.0](docs/FIBO2.md) · [Krea 2](docs/KREA2.md) · [MiniMax H3](docs/MINIMAX_H3.md) · [MiniMax H3 Image](docs/MINIMAX_IMAGE.md) · [Qwen Image 2.1](docs/QWEN_IMAGE.md) · [MOSS-Image](docs/MOSS_IMAGE.md) · [Ideogram 4.6](docs/IDEOGRAM46.md) · [SenseNova U1.6](docs/SENSENOVA_U16.md) · [Z-Image Turbo](docs/ZIMAGE.md) · [SDXL](docs/SDXL.md) · [Anima](docs/ANIMA.md) · [ACE-Step](docs/ACESTEP.md) | Each model: presets, features, memory |
| [Training and the workbench](docs/TRAINING.md) | The shared features and tools in detail |
| [Face backends](docs/FACE_BACKENDS.md) | Face finder (InsightFace / YOLO) and look match (AdaFace / DINOv2) for people, anime and furry |
| [Full fine-tuning](docs/FINETUNE.md) · [How do I…?](docs/FINETUNE_HOWDOI.md) | Training the base model itself |
| [RefMods](docs/REFMOD_HOWDOI.md) | RefMods for MiniMax H3 |
| [Command line](docs/CLI.md) | Every trainer, headless |
| [Fizgig LoRA Isolation](docs/LORA_ISOLATION.md) | How it works, the recipe and the results |
| [Masked training](docs/MASKED_TRAINING.md) | Train on the part of each picture that matters; making masks, or painting your own |
| [The app](docs/WEB_UI.md) | Starting Fizgig, its window and browser, your phone, your other computers, the port and password, pods |
| [Helpers](docs/HELPERS.md) · [Previews on a helper](docs/HELPER_PREVIEWS.md) · [Training share](docs/TRAINING_SHARE.md) · [Move a run](docs/MOVE_RUN.md) | Another computer or a pod renders your previews, trains a share of each epoch, or takes over a run while you use your computer |
| [RunPod](docker/README.md) · [Vast.ai](docs/VAST.md) | The cloud image, on RunPod and on Vast.ai |

## License

Fizgig is open source under the **[Apache License 2.0](LICENSE)** — free to use, modify, and redistribute, including commercially, with attribution and no warranty. Third-party components under compatible permissive licenses (and other terms where noted) are listed in **[THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)**.

The **Automagic v3 and v4 optimizers**, the Krea 2 **MMDiT backbone and flow-matching sampler**, and Ostris's MiniMax H3 **training adapter** all come from **[@ostris](https://github.com/ostris)** — the first two from [AI-Toolkit](https://github.com/ostris/ai-toolkit) under the MIT licence, the adapter downloaded as a model rather than bundled. Anima's model code is adapted from kohya-ss's [sd-scripts](https://github.com/kohya-ss/sd-scripts) under the Apache licence, Z-Image's from Tongyi-MAI's [reference implementation](https://github.com/Tongyi-MAI/Z-Image), and Flux 3 Image Klein's from Black Forest Labs' [reference implementation](https://github.com/black-forest-labs/flux-3-image-klein), both Apache too. The **Prodigy** optimizer is Konstantin Mishchenko's [prodigy](https://github.com/konstmish/prodigy) (MIT), and **Muon** is PyTorch's `torch.optim.Muon` (BSD).

A few features came from looking at other trainers: starting a run at a smaller size, the run summary, the sidebar's disk and job meters and the captions table were inspired by [ZenTrainer](https://github.com/Nynxz/ZenTrainer) by @Nynxz.

Copyright © 2026 Peter Neill.

Model weights are **not** covered by this license — each model carries its own terms from its publisher (see the Download links in Preferences).

---

## Working with me

I'm available for consulting on local AI training pipelines, custom workflow tooling, and
private model work — the same engineering that's in Fizgig, applied to your studio's
hardware and IP. Get in touch: **peter@shootthesound.com**.
