"""The Start tab's News card: newest first. Each item is a date, a title, a body (plain text, paragraphs split on a
blank line) and optional links ({"text", "href"}). The card shows the newest few; the full articles are docs/NEWS.md.
An item with "keep_until" (YYYY-MM-DD) stays on the card until that day, however many newer items arrive."""
import datetime

_ARTICLE = "https://github.com/shootthesound/Fizgig/blob/master/docs/NEWS.md"

NEWS = [
    {
        "date": "1 Jan 2027",
        "title": "Krea 2 Fast Identity Mode",
        "body": (
            "Train a person on Krea 2 about 1.5x faster a step. Fast Identity Mode trains only the blocks that hold the "
            "likeness, which matched training every block in our tests on three people. Pick its preset, or tick it under "
            "Training Parameters.\n\n"
            "Also: a ready-made test set for LoRA Isolation on the Subjects card, Isolation trains video clips on the "
            "video models, and SDXL V-Pred checkpoints such as NoobAI V-Pred train and preview."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#1-jan-2027-krea-2-fast-identity-mode"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v10.0.2"}],
    },
    {
        "date": "29 Dec 2026",
        "title": "New AMD installs work again",
        "body": (
            "The AMD installer finishes again on Linux and Windows. Since 17 December it stopped with an error about "
            "amdclang++. An AMD install that already works isn't affected.\n\n"
            "Also: captions changed during a run work on MiniMax H3 with a 16 GB card and on edit LoRAs, LoRA Isolation "
            "keeps its trigger words when you change the previews, and training folder downloads on a pod carry on after "
            "a stop."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#29-dec-2026-new-amd-installs-work-again"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v10.0.1"}],
    },
    {
        "date": "24 Dec 2026",
        "title": "Fizgig 10",
        "body": (
            "Your Stream Deck, a spare screen or your phone as Fizgig's controls: watch a run, steer it and work Studio's "
            "sliders from any of them. Choose what every key and card does in Fizgig's own editors. Switch them on in "
            "Preferences, under Stream Deck and Status screen.\n\n"
            "Also: SenseNova U1.6 trains past its first preview on cards under 20 GB, with quicker presets and previews up "
            "to 4096 a side."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#24-dec-2026-fizgig-10"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v10.0.0"}],
    },
    {
        "date": "23 Dec 2026",
        "title": "SenseNova U1.6",
        "body": (
            "SenseNova's 8B image model trains in Fizgig: LoRA, LoKR, sliders, edit LoRAs and masked training, from a "
            "12 GB card with about 11 GB free. Download it in Preferences.\n\n"
            "Studio, LoRA Royale, the Profiler and Extract all work with it, with previews in 8 steps on its Turbo LoRA. "
            "Also: Krea 2's memory plan allows for very long captions, and a round of smaller fixes."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#23-dec-2026-sensenova-u16"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.9"}],
    },
    {
        "date": "19 Dec 2026",
        "title": "Saved caption instructions, and Revise for captions you already have",
        "body": (
            "The Captions tab keeps an AI caption task's instructions under names of your own, to load into any "
            "task later.\n\n"
            "A new tick, Revise each file's existing caption, hands the captioner the caption a file already has to "
            "correct against the picture. Also: a double-click in the picture viewer zooms again, and the per-image "
            "loss window shows clips as videos."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#19-dec-2026-saved-caption-instructions-and-revise-for-captions-you-already-have"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.8"}],
    },
    {
        "date": "16 Dec 2026",
        "title": "An Ideogram training crash fixed, and one set of sample prompts for a whole queue",
        "body": (
            "Ideogram 4.6 trains again from the smaller download: a run from ComfyUI's int8 file on a card that "
            "needs block swap stopped at its first step.\n\n"
            "Write {trigger} in a Samples prompt and each run puts its own trigger word there, so one set of "
            "prompts serves a whole queue. Also: switching models keeps your preset, and Studio remembers which "
            "model it renders with."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#16-dec-2026-an-ideogram-training-crash-fixed-and-one-set-of-sample-prompts-for-a-whole-queue"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.7"}],
    },
    {
        "date": "11 Dec 2026",
        "keep_until": "2027-01-01",
        "title": "A better Ideogram training adapter, and Krea 2 fine-tuning on a B300",
        "body": (
            "Ideogram 4.6 gets a smaller, better training adapter: better likeness, more real skin texture and "
            "lighting that follows the prompt. The updater switches you over.\n\n"
            "A full fine-tune of Krea 2 took 49 minutes on a B300 and 7.7 hours on an RTX 5090, and cost less; for a "
            "LoRA, a 5090 is the better buy. Also a Krea 2 Fine-tune preset and the B300 in the Pods tab."
        ),
        "links": [{"text": "Read the write-up",
                   "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/B300_FINETUNE.md"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.6"}],
    },
    {
        "date": "10 Dec 2026",
        "title": "Ideogram 4.6 training adapter",
        "body": (
            "Following last night's Ideogram 4.6 support, its LoRAs and fine-tunes now train with Fizgig's own training "
            "adapter: skin keeps its real texture through training, and likeness arrives sooner.\n\n"
            "It downloads with the other Ideogram files, and the updater adds it if you already have Ideogram 4.6."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#10-dec-2026-ideogram-46-training-adapter"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.5"}],
    },
    {
        "date": "9 Dec 2026",
        "title": "Ideogram 4.6",
        "body": (
            "Ideogram's 9.3B text-to-image and editing model trains in Fizgig: LoRA, LoKR, sliders, edit LoRAs and "
            "fine-tunes, with Studio's full block controls. It renders in 12 steps without CFG.\n\n"
            "Auto fits it from 8 GB cards up. It is under Ideogram's non-commercial licence: accept it on Hugging Face "
            "and add your token in Preferences."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#9-dec-2026-ideogram-46"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.4"}],
    },
    {
        "date": "4 Dec 2026",
        "title": "Faster masked training, and Prodigy + Schedule-Free",
        "body": (
            "With masked training, a new row sends only half or a quarter of the background through the model each "
            "step while your subject always goes through: steps up to 30% faster in our tests.\n\n"
            "Prodigy + Schedule-Free in Optimizer Type, thanks to @DanPli; two Krea 2 speed options from @knoic; and "
            "a Captions tab that opens fast on big folders, thanks to @spaghettified26."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#4-dec-2026-faster-masked-training-and-prodigy--schedule-free"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.3"}],
    },
    {
        "date": "2 Dec 2026",
        "title": "Anima Turbo previews and Anima 2.9B",
        "body": (
            "Anima LoRAs now preview on the official Anima Turbo: 10 steps, no CFG. Anima 2.9B, the community "
            "40-block expansion, trains LoRAs and full fine-tunes as its own model, thanks to @xiaofange-hash.\n\n"
            "A seed for any sample prompt and one caption for a regularisation set, thanks to @NiceDragon8066; "
            "pictures dropped on Image Prep or Captions go into your training folder, thanks to @AlonDan."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#2-dec-2026-anima-turbo-previews-and-anima-29b"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.2"}],
    },
    {
        "date": "30 Nov 2026",
        "title": "Compile Blocks with masked training works on pods",
        "body": (
            "A compiled run with masked training and \"Outside the mask, keep the model's own picture\" stopped at its "
            "first step on a pod, asking for a C++ compiler. It now trains, thanks to @rsccooperinc and @CoreyCorza.\n\n"
            "A LoKR run's summary shows its LoKR factor, thanks to @tommyjohn81."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#30-nov-2026-compile-blocks-with-masked-training-works-on-pods"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.1"}],
    },
    {
        "date": "28 Nov 2026",
        "title": "Style presets that learn the style, and CAME is back",
        "body": (
            "Most models' Style preset now trains on CAME at a fixed 5e-5: on a papercut set, MOSS-Image's old Style "
            "preset learned no style in 50 epochs, and CAME had it by epoch 20. SDXL gets a Style preset too.\n\n"
            "CAME is back in Optimizer Type for every model, thanks to @sam00778 for asking."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#28-nov-2026-style-presets-that-learn-the-style-and-came-is-back"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.9.0"}],
    },
    {
        "date": "27 Nov 2026",
        "title": "The loss watch on the Captions tab, and Find duplicate pictures",
        "body": (
            "Each caption card shows its picture's loss-watch verdict, a new filter shows one group at a time, and a "
            "caption you save during a run trains from the next epoch. Image Prep finds duplicate pictures.\n\n"
            "Thanks to @Murf-Code: every saved LoRA carries its training recipe, Krea 2's text cache is "
            "about a quarter of the size, and Fibo 2's block swap crash is fixed."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#27-nov-2026-the-loss-watch-on-the-captions-tab-and-find-duplicate-pictures"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.9"}],
    },
    {
        "date": "26 Nov 2026",
        "title": "Auto-recaption corrects your caption, and Royale renders your starred epochs",
        "body": (
            "Auto-recaption's first try on a stuck picture now corrects the caption you wrote instead of starting "
            "over, and your old caption is kept. LoRA Royale renders the epochs you starred in the Samples gallery.\n\n"
            "Qwen3-VL can caption clips from 4 or 8 frames, a Studio Epochs of this run mix saves at one file's rank "
            "(not 4.5 GB), and Continue picks up captions edited between runs."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#26-nov-2026-auto-recaption-corrects-your-caption-and-royale-renders-your-starred-epochs"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.8"}],
    },
    {
        "date": "25 Nov 2026",
        "title": "LoRA Isolation without split backgrounds, and faster Krea 2 block swap",
        "body": (
            "LoRA Isolation's side-by-side pictures no longer teach a background split down the middle: the "
            "stranger's half is masked and their captions say what they are. Your side-by-sides rebuild on the next run.\n\n"
            "Faster block swap (send-only) for Krea 2 LoRAs, 1.5x on an RTX 5090 at the same VRAM, sits in the new "
            "Preferences card Speed-ups for your graphics card. Also far less memory on AMD, drag and drop, and fixes."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#25-nov-2026-lora-isolation-without-split-backgrounds-and-faster-krea-2-block-swap"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.7"}],
    },
    {
        "date": "23 Nov 2026",
        "title": "MiniMax H3 Image reference Strength and Speed boost",
        "body": (
            "Studio's reference Strength now works on MiniMax H3 Image, from 1 (the picture as it is) down to 0 (left "
            "out), and Speed boost On renders the first steps at half size, on the Samples tab and in Studio.\n\n"
            "Edit models' reference pictures are used whole at the Reference MP instead of cropped to the render. "
            "Pillow 13.0.0 fixes a slow-PNG security issue, and the Captions tab opens PNG folders much faster."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#23-nov-2026-minimax-h3-image-reference-strength-and-speed-boost"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.6"}],
    },
    {
        "date": "22 Nov 2026",
        "title": "Studio swaps LoRAs for the queue and other tabs too",
        "body": (
            "A queued Studio job that differs only by its primary LoRA swaps it on the loaded model, and your next "
            "Render swaps yours back in a second or so. A second Studio tab that loads over the first now says so.\n\n"
            "Launch Fizgig AMD.bat points MIOpen at its database in _rocm_sdk_devel\\bin again (9.8.4 left it unset), "
            "and FIZGIG_MIOPEN=0 turns MIOpen off for convolutions, for testing."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#22-nov-2026-studio-swaps-loras-for-the-queue-and-other-tabs-too"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.5"}],
    },
    {
        "date": "22 Nov 2026",
        "title": "Studio switches LoRAs in a second",
        "body": (
            "Choose another primary LoRA in Studio and press Render: it goes on the model already loaded in a second "
            "or so, where the whole model used to load again (minutes on a large model such as MOSS-Image).\n\n"
            "Both AMD launchers now point MIOpen at its packaged kernel database, and a GGUF file in a model slot is "
            "refused at once instead of being read in full."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#22-nov-2026-studio-switches-loras-in-a-second"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.4"}],
    },
    {
        "date": "21 Nov 2026",
        "title": "Frankenstein mode: blend MiniMax H3 Image with H3 video",
        "body": (
            "An experiment: Studio's new Studio mode blends MiniMax H3 Image with H3 video block by block, to see what "
            "H3 video's sense of motion does for H3 Image's stills. ✨Motion is a good start; it's here for now.\n\n"
            "H3 Image now runs in Studio on a 16 GB card, Flux 3 trains at bf16 on one, and block swap, AMD previews "
            "and the training queue get fixes."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#21-nov-2026-frankenstein-mode-blend-minimax-h3-image-with-h3-video"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.3"}],
    },
    {
        "date": "19 Nov 2026",
        "title": "MiniMax H3 Image fine-tuning, and Studio as a generator",
        "body": (
            "Fine-tune is now a kind of training for MiniMax H3 Image, with a built-in 5e-5 preset and the training "
            "adapter on: it saves a full H3 Image file that Studio and ComfyUI load as the base, on cards down to 24 GB.\n\n"
            "Leave Studio's primary empty and it renders the base model on its own, any model; Unload primary takes "
            "a LoRA out without reloading. On H3 Image, Studio's sizes go up to 12288."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#19-nov-2026-minimax-h3-image-fine-tuning-and-studio-as-a-generator"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.2"}],
    },
    {
        "date": "19 Nov 2026",
        "title": "Studio's own queue and outputs folder",
        "body": (
            "Studio has its own queue: while a render is going, Add to queue lines up the next (another model or LoRA "
            "too), each job is saved, and a training run waits for a Studio render instead of cutting it short.\n\n"
            "Save writes straight into Studio_Outputs, Save every render saves each one, and the arrows between "
            "Baseline and Tweaked hide a pane, which then isn't rendered. MiniMax H3 previews can start and end on "
            "a picture."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#19-nov-2026-studios-own-queue-and-outputs-folder"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.1"}],
    },
    {
        "date": "19 Nov 2026",
        "title": "MiniMax H3 Turbo previews keep their steps",
        "body": (
            "Changing a Samples-tab setting while a MiniMax H3 run trained sent the plain Steps box (20) to the run "
            "instead of the Turbo preview steps, so its Turbo previews came out with artefacts.\n\n"
            "They now keep your Turbo steps and strength, and Resume takes them too."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#19-nov-2026-minimax-h3-turbo-previews-keep-their-steps"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.8.0"}],
    },
    {
        "date": "18 Nov 2026",
        "title": "MiniMax H3 Studio twice as fast, long clips in pieces, Continue and Loop back",
        "body": (
            "On the int8 base, MiniMax H3 Studio renders through the int8 kernel ComfyUI uses: a 5-second clip's "
            "six steps take about half the time, and the int8 video VAE works.\n\n"
            "In pieces makes clips of any length, Continue adds a clip on the end of the one you rendered, and Loop "
            "back adds one that returns to its first frame. Plus Cancel in Studio and the big caption view a line "
            "at a time."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#18-nov-2026-minimax-h3-studio-twice-as-fast-long-clips-in-pieces-continue-and-loop-back"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.9"}],
    },
    {
        "date": "18 Nov 2026",
        "title": "Download a dataset onto a pod, caption jobs in the queue, and every preview setting in one place",
        "body": (
            "On a pod, the Start tab downloads a training folder straight from a Hugging Face, Google Drive or zip "
            "link, so a big dataset no longer goes up from your home connection.\n\n"
            "The Captions tab's Add to queue captions a folder before the run you queue after it, and the Samples "
            "gallery lists every setting the previews use, with Copy. Krea 2 previews fit 16 and 24 GB AMD cards."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#18-nov-2026-download-a-dataset-onto-a-pod-caption-jobs-in-the-queue-and-every-preview-setting-in-one-place"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.8"}],
    },
    {
        "date": "17 Nov 2026",
        "title": "Repeats from folder names, and several captions per picture",
        "body": (
            "Sub-folders named like 10_Laffey_base train that many times an epoch (Repeats from folder names, under "
            "Also train on its sub-folders), the naming kohya's sd-scripts and OneTrainer use.\n\n"
            "Caption files can hold several captions, one per line, picked at random each time a picture trains "
            "(Several captions per picture), and the Captions tab shows them a line at a time."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#17-nov-2026-repeats-from-folder-names-and-several-captions-per-picture"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.7"}],
    },
    {
        "date": "17 Nov 2026",
        "title": "LoRA Isolation learns on MiniMax H3 video, Royale renders part of a run, and Gizmo's crop box follows the mouse",
        "body": (
            "Fizgig LoRA Isolation and Leave the rest of the model alone learned nothing with Automagic (every MiniMax "
            "H3 and H3 Image preset); such a run now trains with AdamW, at the Learning Rate box's rate or Adaptive "
            "LR's.\n\n"
            "LoRA Royale renders part of a run (Epochs from ... to ...), and Gizmo's crop box is drawn, moved and "
            "resized as you drag."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#17-nov-2026-lora-isolation-learns-on-minimax-h3-video-royale-renders-part-of-a-run-and-gizmos-crop-box-follows-the-mouse"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.6"}],
    },
    {
        "date": "16 Nov 2026",
        "title": "MiniMax H3 at int8 on any pruned file, and H3 Image on 12 GB cards",
        "body": (
            "A pruned bf16 or fp8 MiniMax H3 or H3 Image file is converted to int8 as it loads, so Auto trains it at "
            "int8 instead of stopping at load. The full unpruned checkpoint stays 4-bit.\n\n"
            "H3 Image's Auto swaps blocks for its 4-bit base on 12 GB cards instead of spilling into system memory, "
            "and the Linux AMD installer works on Arch and CachyOS."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#16-nov-2026-minimax-h3-at-int8-on-any-pruned-file-and-h3-image-on-12-gb-cards"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.5"}],
    },
    {
        "date": "15 Nov 2026",
        "title": "Gizmo's crop box reworked, AMD fixes, and Automagic v4's real rate",
        "body": (
            "Gizmo's crop box drags from any corner, keeps a locked shape smoothly, reaches every edge of the frame "
            "and can be moved, typed, placed and saved.\n\n"
            "An AMD PC with built-in graphics now trains on its graphics card, and Krea 2 LoKR fits 16 GB AMD cards "
            "better. Automagic v4 shows the rate it really moves the weights at, on the run card, the chart and the log."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#15-nov-2026-gizmos-crop-box-reworked-amd-fixes-and-automagic-v4s-real-rate"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.4"}],
    },
    {
        "date": "15 Nov 2026",
        "title": "Cleaner H3 Image pictures with LCM, and Stop for a paused run",
        "body": (
            "MiniMax H3 Image now renders with LCM by default, on the Samples tab and in Studio: much cleaner skin, "
            "hands and faces on text-to-image, the epoch 0 previews included, in the same 6 steps. Euler is still "
            "there, and the info button gives the ComfyUI settings for each.\n\n"
            "H3 Image previews go up to 4096 px, and Studio starts at 1280. A paused run no longer holds the queue: "
            "Stop paused run ends the pause, and Continue carries it on later."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#15-nov-2026-cleaner-h3-image-pictures-with-lcm-and-stop-for-a-paused-run"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.3"}],
    },
    {
        "date": "15 Nov 2026",
        "title": "A regularisation set for LoRAs, AMD fixes, and Gizmo prepares a whole folder",
        "body": (
            "Train a LoRA against a regularisation dataset from the Subjects card, for the cases that need it: in our "
            "testing DOP and Fizgig LoRA Isolation still do better for most people.\n\n"
            "Gizmo's Prepare a folder makes a whole folder of videos trainable in one go, into a new folder, with a "
            "Longest clip choice for 16 GB cards, and clips with 48 kHz sound now train as they are. On AMD, Krea 2 "
            "renders above 512 px and LoKR training are fixed, and the Linux installer works again. ACE-Step caches "
            "long songs on 16 GB cards."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#15-nov-2026-a-regularisation-set-for-loras-amd-fixes-and-gizmo-prepares-a-whole-folder"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.2"}],
    },
    {
        "date": "14 Nov 2026",
        "title": "Every job keeps its own view",
        "body": (
            "A pill at the top right (bottom right on a phone) says what the tabs are showing. Press it to switch "
            "between the run training now, the runs in your queue and a clean start: the Start, Image Prep, Captions, "
            "Samples and Training tabs all change to that job's folder, captions, prompts, settings and previews.\n\n"
            "Likeness and Style scores now belong to each run, with your three reference photos remembered per training "
            "folder. You can star the previews you like, and a run cut off when Fizgig closed is offered again at the "
            "next start."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#14-nov-2026-every-job-keeps-its-own-view"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.1"}],
    },
    {
        "date": "12 Nov 2026",
        "title": "Top-end likeness for MiniMax H3 Image",
        "body": (
            "MiniMax H3 Image now trains likeness at the very top end: on our hardest test dataset the best previews "
            "look more like the person than all but two of their own 45 photos, and that held on two more datasets. "
            "Load the Standard preset (0.25 MP) and train with its settings as they are.\n\n"
            "Likeness scores now come from AdaFace ViT instead of ArcFace, and the Samples gallery's chart shows your "
            "own photos' range: the realistic top, since real photos never score 100%."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#12-nov-2026-top-end-likeness-for-minimax-h3-image"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.7.0"}],
    },
    {
        "date": "11 Nov 2026",
        "title": "Likeness optimization for MiniMax H3 Image",
        "body": (
            "MiniMax H3 Image has a new Likeness optimization, and in our tests it improves likeness dramatically. It's on "
            "in the Standard preset: load it to pick it up. It replaces H3 Image's Clean-end share box.\n\n"
            "It will be updated over the coming days with more ways to customise it."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#11-nov-2026-likeness-optimization-for-minimax-h3-image"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.6.4"}],
    },
    {
        "date": "11 Nov 2026",
        "title": "Training suddenly slow on Windows? Turn off Sysmem Fallback",
        "body": (
            "If training is suddenly several times slower, especially after a driver or Windows update, NVIDIA's driver "
            "is probably spilling part of the run into system RAM.\n\n"
            "NVIDIA Control Panel > Manage 3D settings > Global Settings: set CUDA - Sysmem Fallback Policy to Prefer No "
            "Sysmem Fallback, Apply, and restart Fizgig. Use Global Settings, not Program Settings."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#11-nov-2026-training-suddenly-slow-on-windows-turn-off-sysmem-fallback"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.6.3"}],
    },
    {
        "date": "11 Nov 2026",
        "title": "MiniMax H3 Image presets start at 2.8e-4",
        "body": (
            "Based on early user feedback, MiniMax H3 Image's presets now start Automagic v3 at 2.8e-4 (was 2e-4): better "
            "previews at the presets' 0.5 MP. Load a preset to pick it up.\n\n"
            "Element boost works best on pictures of 1 MP or more where the boosted part is small in the frame; on small "
            "pictures it can teach the LoRA pixelation."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#11-nov-2026-minimax-h3-image-presets-start-at-28e-4"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.6.2"}],
    },
    {
        "date": "11 Nov 2026",
        "title": "MiniMax H3 Image presets, and Element boost to try",
        "body": (
            "MiniMax H3 Image's presets now train at 0.5 MP and start Automagic v3 at 2e-4: the model seems to prefer "
            "0.5 MP or more, and Automagic was climbing to about 1.8e-4 from a 1e-4 start anyway. Load a preset to pick "
            "these up.\n\n"
            "Element boost is on H3 Image too, under Training Parameters, off in every preset: tick On to try it."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#11-nov-2026-minimax-h3-image-presets-and-element-boost-to-try"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.6.1"}],
    },
    {
        "date": "11 Nov 2026",
        "title": "MiniMax H3 Image, and out-of-memory recovery",
        "body": (
            "A new model, MiniMax H3 Image: train LoRAs, LoKRs, edit LoRAs and slider LoRAs from photo pairs, with "
            "Fizgig's training adapter on by default for photographic skin and likeness. Press Download models for me "
            "in Preferences.\n\n"
            "For every model: a run that runs out of memory carries on by itself where it can, and a failed run no "
            "longer holds the queue (thanks @Murf-Code). AMD installs use AMD's stable PyTorch "
            "(thanks @scryptio)."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#11-nov-2026-minimax-h3-image-and-out-of-memory-recovery"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.6.0"}],
    },
    {
        "date": "10 Nov 2026",
        "title": "Element boost, and new MOSS-Image settings",
        "body": (
            "Element boost for MOSS-Image, under Training Parameters: early in a run, the face and hair (or another part you pick) "
            "count much more than the rest, so likeness comes in faster. It works with or without masks, and it's on "
            "in MOSS-Image's Fast, Standard and Turbo Train presets.\n\n"
            "MOSS-Image's Clean-end share now starts at 11 (11:7:40:8:3): with Muon the sweet spot moved, and it was "
            "tuned with Element boost on. Load a preset to pick it up."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#10-nov-2026-element-boost-and-new-moss-image-settings"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.5.1"}],
    },
    {
        "date": "10 Nov 2026",
        "title": "JoyCaption and booru tags on the Captions tab",
        "body": (
            "Two new captioners. JoyCaption Beta One writes detailed training captions, is good with people, mirrors "
            "and every style, and follows the same instructions as Qwen3-VL, plus its own caption types and extra "
            "options to tick. The WD EVA02 tagger writes booru tags for anime and illustration, as Anima and anime "
            "SDXL models were trained on.\n\n"
            "Each downloads itself the first time you use it, or ahead from Preferences' new Captioning models card. "
            "Auto-recaption still uses Qwen3-VL, and training is unchanged."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#10-nov-2026-joycaption-and-booru-tags-on-the-captions-tab"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.5.0"}],
    },
    {
        "date": "9 Nov 2026",
        "title": "Maps in Studio, for any LoRA",
        "body": (
            "Studio can now draw heatmaps over its preview for any LoRA, one you didn't train included: where the LoRA "
            "acts, what your slider changes do, where the trigger word's attention goes, and where each group of its "
            "blocks acts. Pick a map under the preview.\n\n"
            "Also two new themes from @Murf-Code, Cosmic Pigeon and Deep Space, under Preferences."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#9-nov-2026-maps-in-studio-for-any-lora"},
                  {"text": "Studio guide", "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/STUDIO.md#maps"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.4.0"}],
    },
    {
        "date": "9 Nov 2026",
        "title": "Training maps, and a much faster compile warm-up",
        "body": (
            "See what training does to your pictures, epoch by epoch. Tick Training maps under Training Parameters, "
            "and the Training maps button on the run card shows three of your pictures with a heatmap over each: "
            "what the LoRA has learned, what it hasn't yet, and where it's changing things it shouldn't, like the "
            "background or clothes. On every still-picture model except SDXL, a fourth map shows where your trigger "
            "word's attention goes.\n\n"
            "Compiled runs reach full speed much sooner, most of all with Leave the rest of the model alone or Fizgig "
            "LoRA Isolation. Full fine-tunes now train with the optimizer you pick, Adafactor by default."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#9-nov-2026-training-maps-and-a-much-faster-compile-warm-up"},
                  {"text": "Training maps guide", "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/TRAINING_MAPS.md"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.3.0"}],
    },
    {
        "date": "8 Nov 2026",
        "title": "Faster MOSS-Image training and previews, faster training on every model, and a faster Studio",
        "body": (
            "Training is much faster on every model, uses far less memory, and likeness is unchanged. On an RTX 5090, "
            "a MOSS-Image LoRA at batch 1 takes about 20 minutes instead of 49, and at batch 3 Fizgig matches "
            "OneTrainer's speed in less memory. Muon is 12\u00d7 faster and LoKR 4-6\u00d7 faster.\n\n"
            "MOSS-Image previews now use the Turbo LoRA at 0.6, 8 steps, CFG 2, with the SFT look LoRA: much quicker, "
            "and still a good read of your LoRA. Studio follows the Samples tab, so it renders that quickly too.\n\n"
            "Fizgig 9.2 needs an NVIDIA driver with CUDA 13 (580 or newer) and Python 3.11 or newer."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#8-nov-2026-faster-moss-image-training-and-previews-faster-training-on-every-model-and-a-faster-studio"},
                  {"text": "Release notes", "href": "https://github.com/shootthesound/Fizgig/releases/tag/v9.2.1"}],
    },
    {
        "date": "6 Nov 2026",
        "title": "Muon for every picture model",
        "body": (
            "Improved likeness and training performance across most of the models, thanks to the Muon optimizer. "
            "Every picture model's built-in presets now train on it, from Klein and Krea 2 to MOSS-Image, Z-Image, "
            "SDXL and Vimoo.\n\n"
            "Muon evens out each update, so fine detail (skin texture, hair, fabric) learns as fast as the broad "
            "shapes. The presets keep their learning rates, and it uses less memory than AdamW. Load a preset again "
            "to get it: your saved presets keep the optimizer they had."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#6-nov-2026-muon-for-every-picture-model"}],
    },
    {
        "date": "6 Nov 2026",
        "title": "Vimoo 1.0 Lite",
        "body": (
            "Fizgig trains Vimoo-AI's 9.5B Apache 2.0 video model from photos and clips: LoRAs, LoKR, sliders, full "
            "fine-tunes and masked training, with 12-step clip previews and image-to-video in Studio, on a 16 GB card. "
            "In our tests it sits closer to Wan 2.2 5B than to the newer video models.\n\n"
            "We support Lite because it's light: if your card can run the full Vimoo 1.0, there are probably better "
            "video models for it."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#6-nov-2026-vimoo-10-lite"},
                  {"text": "The guide", "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/VIMOO.md"}],
    },
    {
        "date": "25 Oct 2026",
        "title": "Masks from words with SAM 3.1",
        "body": (
            "Make masks of anything by naming it: on the Image Prep tab's masks card, choose SAM 3.1 and type what "
            "the masks show (person, hair, the dog) and what to leave out (glasses). Meta's Segment Anything finds "
            "it, with much sharper edges than the person finder.\n\n"
            "Download it once from the card (1.75 GB), preview it on two random pictures, then make masks."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#25-oct-2026-masks-from-words-with-sam-31"},
                  {"text": "The guide", "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/MASKED_TRAINING.md"}],
    },
    {
        "date": "25 Oct 2026",
        "title": "Masked training",
        "body": (
            "Train on the part of each picture that matters: your subject, not the room around it. A "
            "black-and-white mask beside a picture says which part counts; the picture still trains whole, so "
            "the LoRA sees your subject in their scene but stops copying the scene. " + 'In our tests of character LoRAs, masks significantly raised both the best likeness a run reached, by eye and in likeness scores, and how quickly it got there, on every recent model. It seems especially effective on MOSS-Image with its default Clean-end share, Slide.'
            + "\n\nTick it on the Training tab (Masked training card), and make masks for a whole folder on the "
            "Image Prep tab, or paint your own. Since 8.9.7 it also has prior preservation outside the mask, so "
            "backgrounds and the model's look stay the model's own."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#25-oct-2026-masked-training"},
                  {"text": "The guide", "href": "https://github.com/shootthesound/Fizgig/blob/master/docs/MASKED_TRAINING.md"}],
    },
    {
        "date": "24 Oct 2026",
        "title": "Faster training on 40 GB+ cards",
        "body": (
            "On cards with 40 GB or more, which is most pods (A100, A40, A6000, L40S, H100, RTX PRO 6000), Auto now "
            "turns gradient checkpointing off when the run fits with room to spare: 13-27 % faster per step on "
            "Krea 2, Qwen Image 2.1, MOSS-Image, Z-Image and MiniMax H3. Where it doesn't all fit, the last blocks "
            "go without it: 2-21 % faster.\n\n"
            "Previews keep at least 4 GB free either way, and cards of 32 GB and under train as before. Restart "
            "your pods to get it."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#24-oct-2026-faster-training-on-40-gb-cards"}],
    },
    {
        "date": "22 Oct 2026",
        "title": "Your other GPUs, at home or in the cloud, speeding up your run",
        "body": (
            "A helper is another computer running Fizgig: a second PC or laptop, a second GPU in this computer, or a "
            "RunPod or Vast.ai pod. Add one on the Helpers tab, and it renders your previews so training never stops "
            "for them, takes over a run while you need your computer (Move to... on the run card), or trains a share "
            "of each epoch alongside your GPU.\n\n"
            "In a share, each GPU trains its own copy of the LoRA on its part of the images, and the copies' changes "
            "are added into one LoRA at every combine: in testing its likeness matched a one-GPU run. On a fast "
            "network, combine every epoch for the closest result. It pays most on long runs. Training on a pod? Your "
            "home GPU can help it, and its checkpoints come home as they're saved."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#22-oct-2026-your-other-gpus-at-home-or-in-the-cloud-speeding-up-your-run"},
                  {"text": "Watch the video", "href": "https://www.youtube.com/watch?v=7Ao0gE2b2qw"}],
    },
    {
        "date": "20 Oct 2026",
        "title": "MOSS-Image likeness sooner, and Base previews with the SFT look",
        "body": (
            "A new Clean-end share default for MOSS-Image, Slide, brings likeness in early and keeps it: on our most "
            "difficult dataset it was the best of eight settings we tried.\n\n"
            "Give Base previews the SFT look (Samples tab) gives your Base previews much of SFT's look with no model "
            "swap. We still recommend leaving the Turbo LoRA off for previews. And update ComfyUI: many people's "
            "Fizgig LoRAs work better since its latest update."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#20-oct-2026-moss-image-likeness-sooner-and-base-previews-with-the-sft-look"},
                  {"text": "Watch the video", "href": "https://www.youtube.com/watch?v=UCoCtM8yrBk"}],
    },
    {
        "date": "20 Oct 2026",
        "title": "MOSS-Image Turbo previews: fast, but don't judge likeness on them",
        "body": (
            "The MOSS-Image Turbo LoRAs aren't mature yet: they can reduce likeness a lot in previews. Use them to "
            "check a run is on track quickly, then judge likeness on full-quality previews: set Turbo LoRA strength to "
            "0 on the Samples tab (Steps and CFG go back with it). The gallery's Turbo line now says this too.\n\n"
            "New for every model: How often to preview and How often to save. Preview every 5 epochs, say, then from "
            "epoch 10 every epoch."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#20-oct-2026-moss-image-turbo-previews-fast-but-dont-judge-likeness-on-them"}],
    },
    {
        "date": "20 Oct 2026",
        "title": "Kromoss out as a preview model",
        "body": (
            "Kromoss is no longer offered as the MOSS-Image preview model: it's too different from MOSS-Image Base for "
            "reliable previews of a LoRA trained on Base, and as a base to train on it overcooks. If you set Kromoss on "
            "the preview model or Base DiT row, press Download models for me in Preferences: it points both back to "
            "SFT and MOSS-Image Base.\n\n"
            "The 8-step Turbo LoRA stays, for fast previews of your Base: untick Use the SFT model for samples and set "
            "Turbo LoRA strength to 1 (12 steps)."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#20-oct-2026-kromoss-out-as-a-preview-model-the-turbo-lora-stays"}],
    },
    {
        "date": "19 Oct 2026",
        "title": "MOSS-Image training, fixed",
        "body": (
            "MOSS-Image LoRAs now learn likeness much sooner, and the picture holds its composition from epoch to "
            "epoch. MOSS's own schedule put only about 11% of training steps where faces and detail are learned; "
            "Fizgig's new Clean-end share puts 30% there. By eye the pictures are far sharper and more accurate, with "
            "no body horror. It's the default: there's nothing to set."
        ),
        "links": [{"text": "Read more", "href": _ARTICLE + "#19-oct-2026-moss-image-training-fixed"}],
    },
]


def shown(today=None, count=3):
    """The items the card shows: the newest `count`, with any older item still inside its keep_until taking the last
    places, so a kept item is never pushed off by newer ones."""
    today = today or datetime.date.today().isoformat()
    kept = [n for n in NEWS[count:] if n.get("keep_until", "") > today][:count]
    return NEWS[:count - len(kept)] + kept
