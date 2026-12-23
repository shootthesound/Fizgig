# Fizgig web UI

Fizgig is a web page: in its own app window on your computer, in your browser, on a pod, on a machine with no screen, or on your phone or another computer to set up and watch training.

The sidebar lists the tabs in two groups, **TRAIN** (Start to Training, in the order you use them) and **AFTER** (the tools for a trained LoRA). Click a group's heading to fold its tabs away, and again to bring them back; each group remembers how you left it.

## Speed-ups for your graphics card

**Preferences → Speed-ups for your graphics card** holds the settings that help on some cards and not others. It names your card and shows only the group for it. NVIDIA cards get INT8 fast inference, pinned RAM and Faster block swap for Krea 2's block swap, and on Windows the steps to stop the driver moving training into system RAM. AMD cards get INT8 fast inference, Force SageAttention where it's installed, Split large convolutions and MIOpen. Each run reads these when it starts. `FIZGIG_PIN_SWAP`, `FIZGIG_ROCM_BANDS` and `FIZGIG_MIOPEN` (0 or 1) still win over the ticks.

**How to tell if a setting helps:** each training epoch ends with a line in the log like `epoch 3/20  avr_loss=0.0578  step=159  2.17s/step  lr=2.828e-04  peak VRAM 11.2 GB`. Train the same thing once with the setting on and once off, and compare `s/step` (lower is faster) and `peak VRAM`. Give each run a few epochs: the first is usually slower.

### INT8 fast inference

Makes pictures faster: training previews, Studio, LoRA Royale and the Profiler. It doesn't change training.

- **NVIDIA:** on by default, and best left on. The pictures are near-identical to the model's own file. Turn it off only to compare against that file, or if previews look wrong.
- **AMD:** off by default, because on AMD the model's own file is quicker and needs far less memory (Krea 2 at 2048 x 2048 on an RX 9070 XT: about twice as fast, with a quarter of the RAM). Turn it on only to try it on your card.

### Keep swapped blocks in pinned RAM

For Krea 2 training with **Blocks Swap** on (NVIDIA). Off by default.

With Blocks Swap, part of the model waits in your computer's RAM and is copied to the graphics card as it's needed. This setting reserves that part of RAM for the card, so the copies go faster. It needs plenty of spare RAM, and on some machines it's slower, not faster:

| Machine | Result |
|---|---|
| RTX 5090, 128 GB RAM | 1.5x faster (3.06 to 2.01 s/step, Krea 2, 16 blocks swapped) |
| Laptop RTX 4090, 32 GB RAM | about 4% faster, but almost no RAM left free |
| RTX 4070 Ti, 64 GB RAM | 5.5% slower |

**Try it** if you have a lot of RAM (64 GB or more) and train Krea 2 with Blocks Swap. **Check it worked:** near the start of the run the log says `[block swap] 16 blocks (7.0 GB) in pinned RAM`. If it says `in ordinary RAM`, there wasn't enough free RAM (it needs the swapped part plus 4 GB), so it stayed off. Then compare `s/step` with a run without it. If your computer gets sluggish or other apps run short of memory, turn it off.

### Faster block swap (send-only)

For Krea 2 **LoRA** training with **Blocks Swap** on (NVIDIA). Off by default.

Normally Blocks Swap copies each part of the model to the graphics card and back again. While a LoRA trains, the model itself never changes, so the copy back isn't needed: this setting skips it. It uses the same graphics card memory and gives the same LoRA.

| Machine | Result (Krea 2, 16 blocks swapped) |
|---|---|
| RTX 5090 | 1.5x faster (3.28 to 2.17 s/step) |
| Laptop RTX 4090, 16 GB | about the same speed (6.72 to 6.67 s/step), 0.7 GB less graphics memory |

**Try it** for any Krea 2 LoRA with Blocks Swap on; it can be used with pinned RAM or without. **Check it worked:** the log says `[block swap] 16 blocks' worth swapped, send-only` near the start. It stays off, and the log says why (`send-only off: ...`), for fine-tunes, for NF4, and when fewer than 4 blocks are swapped. If `s/step` isn't better on your machine, there's no harm leaving it off.

### Split large convolutions

For AMD cards: caching your pictures, and turning previews into pictures. On by default.

The step that turns a preview into a picture can, on AMD, try to grab memory the size of the whole picture at once. On a 16 GB card a large preview could fill the card and freeze Windows. This setting does that step in strips instead, which needs about a third of the memory and gives exactly the same picture.

**Leave it on.** Turn it off only if previews or caching go wrong with it on (and tell us on GitHub). `FIZGIG_ROCM_BANDS=0` turns it off too.

### Use AMD's MIOpen for convolutions

For AMD cards: caching and previews. On by default.

MIOpen is AMD's own library for the image-processing steps in caching and previews. Each time it meets a new picture size it searches for the fastest way to run it, and on some cards that search can hang: caching or previews freeze, or get slower and slower, picture after picture.

**Turn it off if** caching or previews freeze or slow down like that. Fizgig then uses PyTorch's own version of those steps, as ComfyUI does on newer Radeon cards, and the log says `[AMD-ROCm] MIOpen off`. If nothing like that happens, leave it on. `FIZGIG_MIOPEN=0` does the same.

### Force SageAttention and the Windows system RAM setting

Force SageAttention (AMD) is described under [Krea 2 generation on ROCm](#krea-2-generation-on-rocm). The NVIDIA setting that stops Windows moving training into system RAM lives in the NVIDIA Control Panel, not in Fizgig: see [Training suddenly several times slower?](INSTALL.md#training-suddenly-several-times-slower-windows-shared-gpu-memory) (the card's **Show how** opens the same steps).

## Krea 2 generation on ROCm

In **Preferences → Speed-ups for your graphics card** (AMD), **Force SageAttention for Krea 2 image generation**
uses SageAttention for Krea 2's denoiser, including training previews, Studio, Royale and Profiler.
It takes effect on the next generated image; training steps keep their existing backend.
This can avoid PyTorch's high-memory math attention fallback on ROCm. It does not change
model weight precision, block swapping or VAE decoding.

Install a SageAttention build compatible with your GPU and PyTorch/ROCm in Fizgig's own
`venv` first (the working build in another app's environment is not automatically available).
The toggle is shown on AMD launches or when SageAttention is installed, and defaults to off.
When forced, a missing or failing kernel stops generation rather
than silently falling back to PyTorch; disable it to restore the default backend. Other model
families are unaffected. RX 9070 XT memory usage and maximum resolution need validation on
that hardware; this setting does not guarantee a model and its generation fit in VRAM.

## On a RunPod pod

The pod starts Fizgig by itself. In the pod's **Connect** menu, open **HTTP port 8081** and log in with the pod's password: the `FIZGIG_PASSWORD` you set in the template, or, if you didn't set one, the password printed in the pod's logs (generated on its first start and kept after that). There's no user name. On a pod from the Classic template it's the same page and the same `VNC_PASSWORD` as the remote desktop on port 6080. [The pod guide](../docker/README.md) has both.

From there everything works in the browser: download the models (Preferences), upload your training data (Start tab), train, watch the previews and download the results.

## Pods: a rented GPU from your own Fizgig

The **Pods** tab in Fizgig on your own computer opens your RunPod pods. Add a pod by pasting its ID (the code under its name on RunPod's Pods page) or its address; the address of a Fizgig on another computer on your network works too. Each pod shows whether it's ready, still starting, or stopped. **Open** takes the Fizgig window to the pod (in a browser, it opens a tab): it's the same app, running on the pod's GPU, with "You're on <pod>" and a **Switch to this computer** button at the top of the window to come back (the pod keeps running). Close the window on a pod and it opens on that pod next time, if the pod is still running.

<p align="center"><img src="assets/screenshots/pods.png" alt="The Pods tab: a laptop found on the network, and a RunPod pod" width="800"></p>

With your RunPod API key (RunPod > Settings > API Keys, pasted into the tab), your Fizgig pods are listed without adding them, and **Start and open** / **Stop** work from the tab: a stopped pod starts and opens by itself once its Fizgig answers. **Delete pod** deletes it on RunPod after a second press in its row: the pod and its volume disk (`/workspace`) go for good, a network volume is kept; with a run training there, use **Bring back** on its run card first to keep its checkpoints. A pod can take a few minutes to start; if it isn't ready after that, check it on RunPod (its Logs show what it's doing). The key is saved on your computer only. In the app window, your pods open already logged in. The window reads the pod's password from its settings on RunPod (`FIZGIG_PASSWORD`); when there isn't one there (the pod made up its own, or it's a RunPod secret), it reads it from the log the pod printed when it started. It does this each time and never saves the password. If it can't find one, or the one it finds doesn't work, the login box asks as usual. Adding a pod as a helper works the same way: leave the password box empty. A pod on an older Fizgig than your computer's still opens, with a note to restart it once its run is done (a pod takes the newest Fizgig every time it starts), so updating your own copy never cuts you off from a long run. A pod on a newer one shows what to update, with **Open anyway**. No pod yet? The tab's **Rent a pod** card lists the cards RunPod has free right now (with your key), cheapest per run first, with each one's price and roughly what a run costs on it; **Deploy** opens RunPod's page with that card and Fizgig's template chosen; there, add a 300 GB **Volume disk** (**Add volume** > **Volume disk**: it opens on Global volume, which doesn't work) and press **Deploy Pod** ([see an explanation with screenshots](../docker/README.md#give-it-a-disk-on-runpods-deploy-page)). It counts only hosts whose driver runs Fizgig's image, so a card shown free deploys, and its **GPUs** choice lists two-card pods (use the second card as a helper on the pod's Helpers tab). A pod you deleted on RunPod shows as deleted, with **Forget** to take it off the list.

**Vast.ai** works too: rent from [Fizgig's Vast.ai template](VAST.md), then paste the instance's address into **Add a pod**. Its run card, helpers and moves work as with a pod; Vast.ai's own card in Preferences can stop the instance when a run finishes.

<p align="center"><img src="assets/screenshots/rent_a_pod.png" alt="Rent a pod: RunPod's free cards, cheapest per run first, each with Deploy" width="800"></p>

On a pod in the Fizgig window, the Start tab's **From this computer** card lists the training folders on your own computer: **Send to this pod** uploads one, captions and all, and makes it the training folder (its sub-folders go too when **Also train on its sub-folders** is ticked). A dropped connection carries on where it stopped, and sending it again only sends what isn't there yet. (In a browser tab the card isn't there: use Upload a folder.)

For a big dataset, the Start tab's **Download a training folder to this pod** card (on a pod only, window or browser) downloads it straight onto the pod instead: paste a Hugging Face dataset link (or one of its folders), a Google Drive share link to a zip, or a direct zip or tar link, and press **Download**. It checks the disk first, unpacks an archive, carries on where it stopped if you Download again, and offers **Train on this folder** when it's done. Sub-folders stay as they are: pick one with **Choose…** (it opens at the downloaded folder), or tick **Also train on its sub-folders** to train them all. More in the [pod guide](../docker/README.md#getting-files-in-and-out).

On a pod, the sidebar's **File manager** button opens the pod's file manager (port 8080) in a new tab: drag folders in, take big files out, anywhere in `/workspace`. Log in as `admin` with the pod's password; if it refused that password as too common, the button's tooltip says what to use instead. The Start tab's upload card and Runs & outputs link to it too.

Logging in on a pod, tick **Keep me logged in on this device** and it remembers you for 30 days, through pod restarts.

A run on a pod keeps training with the window closed or your computer off: open the pod again to see it. Stopping the pod itself mid-run loses what it trained since its last save, so press **Pause** first.

## Your other computers: use one's GPU from another

The Pods tab isn't only for RunPod. Fizgig finds every computer running it on your network, so with a desktop with an RTX 5090 and a laptop with a smaller card, say, Fizgig on the laptop can open Fizgig on the desktop and train on its GPU, the same way it opens a pod. Three or four machines all show up the same way.

On the computer with the GPU you want to use (the desktop):

1. Install Fizgig as usual, set its models up in Preferences, and run its updater so it's on the same version as the other computer.
2. In **Preferences → Web UI**, set a **Password** (8 characters or more). Without one, Fizgig only answers on that computer itself.
3. Press **Restart Fizgig now** beside the password. Fizgig starts again and now listens on your network.
4. On Windows, **Preferences → Web UI** now shows a **Network** row. Press **Allow on my network** and say yes when Windows asks for an administrator's OK: it lets Fizgig through Windows Firewall on private networks only. If the row says Windows calls your network **Public**, make it Private first (Settings → Network & internet → your Wi-Fi or Ethernet → Network profile type → Private), or Windows lets no other device in. Once Fizgig is let in, the row says **✓ Allowed on your network**.

<p align="center"><img src="assets/screenshots/prefs_webui.png" alt="Preferences, Web UI: the password, the address other devices open, and Allowed on your network" width="800"></p>

On the other computer (the laptop):

1. Open the **Pods** tab. The desktop is already there, with its name and GPU, marked "On your network". Fizgig finds the other computers running it by itself. While the desktop trains, its row says what it's training and how many runs are queued after it.
2. Press **Open** and log in with the desktop's password. You're now using the desktop's Fizgig on the desktop's GPU, with "You're on" and its name at the top of the window and **Switch to this computer** to come back.
3. In the Fizgig window, the Start tab's **From this computer** card sends a training folder from the laptop to the desktop, as it does for a pod.

<p align="center"><img src="assets/screenshots/other_computer.png" alt="The laptop's Fizgig opened from the desktop: You're on TROGDOR, and Switch to this computer" width="800"></p>

If the desktop doesn't appear, add it by hand: under **Add a pod**, paste its address and port (on the desktop, `ipconfig` shows its **IPv4 Address**, for example `192.168.0.20`, and Preferences → Web UI shows the port), so `192.168.0.20:8081`. Some networks keep their devices from finding each other (a guest Wi-Fi often does); an address added by hand still works there. If the row says **Found, but it doesn't let this computer in yet**, press Allow on my network on the desktop. Antivirus software with its own firewall (Norton, Bitdefender, ESET and others) needs Fizgig's port and UDP port 47810 allowed in its own settings too.

Fizgig only asks the network while the **Helpers** or **Pods** tab is open (a broadcast every 15 seconds or so there; nothing on other tabs or from a page left in the background). **Preferences → Network** switches it off: **Find Fizgig on my other computers** off means this computer neither asks nor answers (pods, RunPod and computers added by their address still work), and **Check for new releases** off skips the release check Fizgig makes once at start-up (the About box's **Check for updates** still asks when you press it).

Keep Fizgig running on the desktop: if you started it with **Launch Fizgig.bat**, closing its window stops it. Training runs on the desktop, so you can close the laptop's window, or switch the laptop off, and open it again later to check in. Keep both computers on the same version of Fizgig. If the desktop's is older, it still opens, with a note naming it, so a run on it isn't interrupted: update it when it's free. If yours is the older one, the window says to update this computer, with **Open anyway** if you'd rather carry on.

This is for your own network. To reach the desktop from outside your home, use a VPN such as Tailscale (then use the address Tailscale gives the desktop), not a port forwarded on your router: see [The password](#the-password).

## Helpers: previews and training on another GPU

A second computer can also work *alongside* this one rather than instead of it: on the **Helpers** tab, add it as a helper and it renders this computer's previews (training never stops for them) or trains a share of each epoch's images, and a run can move to it while you need this computer. A second GPU in this computer can be a helper too (**Use it as a helper**), and your home GPU can do the same for a run on a pod, bringing its checkpoints home as they're saved. See [Helpers](HELPERS.md).

## On your own computer

Double-click **Launch Fizgig.bat** for Fizgig in its own window (below), or **Launch Fizgig in browser.bat** (`./launch_fizgig_browser.sh` on Linux): it starts the web UI and opens your browser on it once it's up (with Fizgig already running, it just opens the browser). Or open a terminal in the Fizgig folder and run:

```
venv\Scripts\python fizgig.py --web      (Windows)
venv/bin/python fizgig.py --web          (Linux)
```

That copy keeps running until you close its terminal. It needs no screen and no Tkinter, so it runs on a headless server too (see [On a server](#on-a-server)).

## In its own window

**Launch Fizgig.bat** on Windows, `launch_fizgig.sh` on Linux (or `python fizgig.py`) opens the web UI in its own window, with no browser around it. It uses the web UI that is already running if there is one; otherwise it starts one on this computer and stops it when the window closes. With a web password set, this window logs itself in (the password guards the network, not your own screen). The window remembers its size and place. It runs on pywebview: WebView2 on Windows (built into Windows 11), GTK/WebKit or Qt on Linux. A Linux machine without either gets the web UI in its browser instead, with a note on installing one (your distro's WebKitGTK, or `pip install pywebview[qt]` in Fizgig's venv).

<p align="center"><img src="assets/screenshots/start.png" alt="Fizgig in its own window: the Start tab" width="800"></p>

## On your phone's home screen

**The quickest way in:** the Start tab's **Open on your phone** card. Press **Show QR code** and scan it with your phone's camera: it opens this Fizgig (a pod's public address, or your computer's on your network) already logged in, and the phone stays logged in for 30 days. The code shows for 30 seconds and each one works once, so a screenshot of it is no use to anyone. It needs a password set (Preferences → Web UI), and at home on Windows, Fizgig allowed on your network; the card says so if either is missing. **Log out everywhere** logs the phone out too.

Open Fizgig in your phone's browser (your computer's address, or a pod's) and use **Add to Home Screen** (Safari's Share menu) or **Install app** (Chrome's menu): it then opens from its own icon, full-screen, without the browser's bars. It is the same page, so it needs Fizgig running and logs in as the browser does.

<p align="center"><img src="assets/screenshots/phone.png" alt="A run on a phone" width="260"></p>

## Themes

**Preferences → Theme** changes how Fizgig looks: Fizgig (dark blue, the default), Light n’ Orange, Seventies, Synthwave, Cosmic Pigeon (space navy, nebula purple, pigeon-neck green), Deep Space (near-black, a sparing nebula violet), Graphite, and three for eyes: **Colour-blind safe** (red-green colour blindness: good, bad and middling are blue, vermilion and yellow, never red against green), **High contrast** (low vision: black, white text, a yellow accent, underlined links) and **Dim** (light sensitivity or migraine: low glare, soft warm greys, no white). Each device keeps its own: a phone can use a different theme from the computer. Your pictures, masks and previews look the same in every theme.

<p align="center"><img src="assets/screenshots/theme_seventies.png" alt="Preferences, Theme: a tile per theme, here Seventies" width="800"></p>

## The queue

**A run that was cut off.** If Fizgig closes while a run trains (you quit and accepted the warning, or it was stopped or crashed), the next start asks what to do before anything runs: **Carry on with** that run from its last saved state (it says which epoch; what it trained after that save is gone, and the queue follows after it), **Start the next in the queue** (the cut-off run stays on Runs & outputs, where Continue still carries it on later), or **Clear the queue and start fresh**. A run that had saved nothing can't be carried on, so that choice is left out. ✕ decides later: nothing starts and the queue stays held. A run you stopped yourself with Stop is never asked about.

**One name, one run.** Start, Add to queue and Check settings refuse a LoRA name that already has files in the same output folder (its LoRAs, saved states or previews), and say which name is free: two runs sharing a name would write over each other's files, and deleting one would take the other's. To train a run further, use **Continue** on Runs & outputs (or the Resume Training box); a run that failed before saving anything leaves its name free to use again.

**Tidying runs.** **Delete run…** on a run's card says what it would delete (its LoRAs, saved states and previews; never your training folder) before it does. Beside its **Delete**, **Delete, keep the newest 5 epochs** deletes the run as Delete does, except its newest five epochs (all of them, when there are fewer) stay on disk: their LoRA files and previews, with the finished LoRA, any Save now checkpoints and the previews from before training. Older epochs' checkpoints and previews and every saved state go, and the run leaves the list. **Delete, keep all epochs** does the same keeping every epoch's LoRA file and preview: only the saved states go. **Clear out runs that ended more than … days ago**, in its box at the top of the list, does the first for many runs at once, after showing which.

**The job the tabs show.** While a run trains or runs wait in the queue, a pill at the top right (bottom right on a phone) says what the Start, Image Prep, Captions, Samples and Training tabs are showing, always as **Viewing:** a job's name with what it is doing (training, paused, queued 2, finished), or **not yet queued** when the form is no job yet (with what is training meanwhile beside it). Press it for the list: **Training now** (the run going) and each **Queued** run or caption job (a caption job opens on the Captions tab, with its settings: see [Captions](#captions)). While a run trains, the list on the Training tab also has **Set up a new run with these settings**: the job on show becomes your own setup with the same training folder, named with `_2` after its name (the next number not already used by a run, a queued run or anything in the output folder), so another run of the same thing takes one press. **Back to the normal view** leaves the job for a clean start: the Start tab with no training folder picked, and the Training tab at the model's default settings with no LoRA name (your sample prompts and preview settings stay). Pick one and those tabs show that job's training folder, captions, masks, sample prompts, settings and previews, and the view stays with you from tab to tab; a line at the top of each tab says whose content it is. The run training now can be looked at, not changed, except its Samples tab: its prompts and preview settings stay changeable there, and a change goes to its next previews. A paused run is still that job (the pill reads **Paused**), and nothing of it is locked: what Resume takes from the form (the previews, the size, block swap, the save schedule, the learning rate) is changed on its own settings; a queued run can be changed, and **Save to queue** keeps it (**Cancel edit** leaves it as it was and goes back to your own setup). After **Add to queue** the form stays your own setup, so the next run is a training folder and a name away; to change a queued run, open it from the pill or **Edit** in the queue (**Cancel edit** goes back to your own setup). While you look at a job, your own setup is kept aside and comes back exactly as you left it. When the job on show finishes, the pill says so and pulses (in the theme's `--pulse` colour): the tab you are on keeps showing it, the list gains **Switch this tab to** the run that started next, and the next change of tab moves on to that run, or back to your own setup when nothing followed it. On a wide window the pill can be dragged wherever suits you (a double-click puts it back); on a phone it stays bottom right, and the list comes up from the bottom as a sheet. Finished runs are on Runs & outputs.

**Start Training while Studio renders.** A render going in Studio (or LoRA Royale, or the Profiler) is never cut short: the run goes first in the queue and starts as soon as that render is done, and Studio's own queue pauses so nothing follows it. **Resume**, **Continue** and the other ways a run starts wait the same way and start by themselves; while a run waits, Studio starts no new render.

**Add to queue** (beside Start Training) checks the settings as Start does, then lines the run up: it starts when the runs before it finish, so you can set up several from your phone and leave them. The sidebar's **Queue** box, on every tab, shows what's lined up (or that nothing is); click it, or **Manage the queue**, for the Queue card at the top of **Runs & outputs**, where you move one earlier or later, or remove it. The queue moves on when a run finishes or fails: a failed run is named in the Queue box and the next one starts, so one failure doesn't stall a night's queue. A stopped run holds the queue (it says why) until you press **Start queue**, and so does restarting the web UI - nothing launches by surprise. A paused run is waited for: **Resume** it and the queue carries on after it finishes. To train on at another size, pause, change **Target Megapixels** (or a clip family's clip size) and press Resume: it offers the new size, makes the cache again at that size first (whatever already fits is kept) and carries on from where it paused, so a run can start small and finish at a higher resolution. The Resume button is still there after a restart, and a fine-tune resumes from its last checkpoint for the rotations it has left. Two queued runs can't save into the same files: give each its own LoRA name. The LoRA name follows the training folder: pick a folder and the name you last used with it comes back (one never named takes the folder's own name); a name you typed yourself is left alone. **Edit** on a queued run loads its settings into the form, and the Samples gallery shows that run's previews and likeness scores (**Back to the run training now** returns to the live run). A pill at the top right names the job the tabs show and switches it (see **The job the tabs show** below); change what you like and **Save to queue** puts them back in its place (**Cancel edit** leaves it as it was): both sit in a bar along the bottom of the window while you edit, on every tab. A queued Continue edits the same way, keeping its LoRA name and folder.

**Regularisation dataset** (the fold at the bottom of the Subjects card, still-picture models): a second folder of ordinary pictures of the same kind of thing as your subject, trained alongside at its own share of the learning rate, so the LoRA changes less besides its subject. It sets the rest of the Subjects card aside for the run. See [Regularisation dataset](TRAINING.md#regularisation-dataset).

**When a run runs out of memory** (GPU or system RAM, which the log names), Fizgig tries to carry it on by itself, up to three times. With a save, it continues from the newest one, and runs out again at about the same point go one step lighter: more block swap, then a lower precision, the precision only when it was on Auto. With nothing saved yet it starts again once, lighter. Each try is in the log and on the run's record; after the last, the log sums up what was tried and what to change.

<p align="center"><img src="assets/screenshots/training_run.png" alt="The Training tab: a run going, Up next in the sidebar" width="800"></p>

## While a run trains

The run card shows the run's progress, time left and log, and a **loss graph** that fills in as it trains: every step's loss (faint) with a smoothed line over it, the epochs marked, the lowest point, and the learning rate when Adaptive LR moves it. On an Automagic v4 run the run summary's Learning section also has **Weights braked**: the share of weights the optimizer is slowing right now because they are more sensitive than its reference (the log's epoch lines give each group's reference). Drag **Smoothing**, tick **Log scale** or **Clip outliers** (one spike no longer flattens the rest), and point at the graph for a step's figures; the settings are remembered. **Sample now** makes the previews after the current step instead of waiting for the epoch to end (they show with the others, under the epoch in progress), and **Save now** saves the LoRA as it is, as `<name>-stepNNNNNNN.safetensors` beside its checkpoints. A fine-tune saves and previews at whole rotations only, so it doesn't offer them.

**Sub-folders, repeats and several captions** (Training Parameters): **Also train on its sub-folders** trains every sub-folder too; under it, **Repeats from folder names** reads a folder named `10_name` as ten times an epoch, with a table of each folder's share. **Several captions per picture** shows when caption files have more than one line: ticked, each line is its own caption, one picked at random each time a picture trains. See [Training](TRAINING.md#several-captions-per-picture).

**Element boost** (MOSS-Image and MiniMax H3 Image; on the Training tab, under Training Parameters): tick **On** and, early in the run, one part of each picture counts much more than the rest. **What it boosts** is the face and hair by default, the face only, or one of the Make masks choices. It's for sets where the boosted part (the face, the clothes and so on) is small in the frame, and needs Target Megapixels 0.75 or more: below that the tick is greyed out, since a small face is too few pixels and boosting it teaches the LoRA pixelation. More in the [training guide](TRAINING.md#element-boost-one-part-of-each-picture-learns-faster).

**Training maps** (tick it on the Training tab, under Training Parameters) open what training does to your pictures. Three of them, spread through the training folder, are checked before training and after every epoch at three noise levels, always with the same noise, so only the LoRA changes between epochs. The run card's **Training maps** button (and the same button in Runs & outputs) shows each picture with a heatmap over it; pick the picture and the noise level, then scrub or play through the epochs. **All levels** (the default) puts the three noise levels together, each on its own scale so each counts the same; Low, Mid and High show one level at a time:
- **Learned since the start**: where the error has fallen since before training (green) or risen (magenta); no colour means little change. The picture's own texture cancels out, so this is the one to read first.
- **Not learned yet**: training covers your picture in noise and asks the model to recover it; this shows where its attempt still misses your picture, from red (misses most) through yellow to blue, with no colour where it's nearly right. Fine detail (hair, edges, fabric) always shows warmer, so compare an area with itself across epochs.
- **Where the LoRA acts**: where the LoRA changes the model's prediction, on the same scale (red = most, then yellow, then blue). On a person LoRA it should gather on the face and body; when it spreads over clothes and background, the LoRA is learning those too.
- **Trigger word** (every still-picture model except SDXL, when the run has a trigger word and it's in the picture's caption): how much of each area's attention goes to the trigger word inside the model. For a person it should settle on the face and body; on a hat, a jacket or the background, the trigger is tied to those too. With several subjects (Multi Concept, Fizgig LoRA Isolation), each subject gets a map picture, an Isolation run adds one of its pictures of your subject beside a stranger (the trigger should stay off the stranger), and a caption with more than one trigger shows each on its own too.

The picture is shown as it trained: cropped to its bucket, so the map lines up with it exactly. A line under the map buttons says what the chosen map shows. The photo is shown in grey under the map and the map in a few clear colour bands; Smooth and Colour picture switch either back, Map opacity makes the map fainter or stronger (double-click: 100%), and the viewer remembers your choices. While the run trains, **Auto-refresh** (on by default) brings in each new epoch as it lands, and follows it if you're on the newest. Click the picture to see it full-window: the arrow keys step through the epochs, and a click or Esc closes it. Each map keeps one colour scale across all the epochs, so a fading colour really is the error falling. It costs a few seconds an epoch. It's for still-picture models; clip and song models don't have it yet. More in the [Training maps guide](TRAINING_MAPS.md).

Each run's log is also saved as a file in `user_data/logs` in your Fizgig folder, named with the date, time and LoRA name, so an error is still there after a restart. The newest 20 are kept. When a run fails, the last line of its log names the file.

## The password

Without a password the web UI only opens on the machine it runs on. With one (8 characters or more; a pod's own VNC password works at any length), it listens on every address and asks for it, so a phone, tablet or another computer on your network can open it.

- **Web UI:** Preferences → Web UI → Password. Leave it empty to keep the web UI on this machine only.
- **By hand:** set `"web_password"` in `prefs.json` (see the example below).
- **For one launch:** the `FIZGIG_PASSWORD` environment variable, or `--password` (an environment variable keeps it out of the process list).

When more than one is set, `--password` wins, then `FIZGIG_PASSWORD`, then on a pod its `VNC_PASSWORD` (the Classic template's), then the one in Preferences.

**Whoever has the password can use Fizgig and open files on that machine**, so treat it like a remote-desktop password: use one you don't use anywhere else (it is saved in `user_data/prefs.json` as plain text). The web UI speaks plain HTTP, which is fine on your home network but not across the internet: to reach it from outside, use a VPN such as Tailscale, or a pod (its proxy adds HTTPS), rather than forwarding the port on your router.

## The port

The web UI uses port **8081** unless that port is taken. When another program already uses it, Fizgig takes the nearest free port above (8082, 8083, …) and saves it, so every later launch uses that same port.

To change the port:

- **Web UI:** Preferences → Web UI → Port. The new port is used the next time the web UI starts.
- **By hand:** set `"web_port"` in `prefs.json` (see the example below), then start the web UI again.
- **For one launch:** `--port 8090`. This uses that port only, stops with a message if it is taken, and does not change the saved one.

On a RunPod pod the web UI always uses 8081, the port the pod's proxy forwards.

## Model downloads

Preferences lists each model's files. **⬇ Download models for me** at the foot of a model's section downloads every file it needs, plus the Captions tab's Qwen3-VL captioner and the small face and captioning models, and fills in the paths when they land. A progress bar shows each file; Cancel stops it, and downloading again resumes where it left off. Files go into the `models` folder in Fizgig (on a pod, `/workspace/models` on the volume). Where a row offers two builds, pick one beside the button. A row that already points at a file of your own keeps it, and the download log says so.

Some models are gated: their makers require each user to accept the licence on Hugging Face. Their section shows the licence pages and a token box: accept each licence, create a read token, and paste it in. The token is used for that download only and never saved. On a machine or pod with `HF_TOKEN` set, leave the token box empty.

## Uploading training data

The training folder on the Start tab is a folder on the machine running Fizgig. When your training data is on the computer you're browsing from, use **Upload a training folder** on the Start tab: drop your folder onto it (or click **Upload a folder…**), and it uploads everything inside, subfolders included, into a new folder with the same name. The files of its subfolders all go into that one folder, unless **Also train on its sub-folders** is ticked on the Training tab: then the subfolders are kept as they are. You can also drop or choose single files, after typing a name for the new folder. When the upload finishes, the new folder becomes the training folder.

To add pictures to the training folder you already have, drop them (or a folder of them) anywhere on the **Image Prep** or **Captions** tab: they go into the training folder picked on Start, with their caption files, and the tab shows them. A file whose name is already in the folder is left out and named, never replaced; rename it to add it.

It takes pictures, `.mp4` clips, songs (`.wav`, `.mp3`, `.flac`, `.m4a`), caption `.txt` files, ACE-Step's `.json` song details, and `.zip` files, which are unpacked as they arrive. Anything else is left out and listed. Convert other video formats (`.mov`, `.webm`) to `.mp4` first.

Uploads go into the Preferences → Training data folder, in a folder with the name you typed. On a pod that is `/workspace/datasets`, on the volume. When it isn't set, they go into `training_data` inside the Fizgig folder. Uploading again with the same name adds to that folder. Files go up in 8 MB pieces: a dropped connection carries on where it stopped, and uploading the same folder again skips the files already there (same name and size), so only what's missing is sent. The progress line shows the file and the whole batch. For a big dataset, uploading the files themselves is still gentler than one huge zip, which has to arrive in full before it is unpacked.

### Other files and folders

Every file and folder box has **Choose…**. It opens Fizgig's own picker, which picks from what is already on the machine running Fizgig: a LoRA you trained earlier, data you uploaded before or copied over another way. Its shortcuts jump to the training data folder, your trained LoRAs, uploaded files and the Fizgig folder. To use your system's own Open or Choose folder window instead (starting in the folder already in the box), tick **Use this computer's own Open window** under **Preferences → Choose… buttons**: off by default on Windows, on elsewhere. A pod, a phone or another computer always gets Fizgig's picker.

Boxes that take a file or folder from your own data also have **Upload** beside it: the context LoRA, an edit run's test photo and edited-photos folder, a slider's second-look folder, and a fine-tune's regularisation images. **Upload…** sends one file from the device you're using into the `uploads` folder inside Fizgig; **Upload a folder…** sends a whole folder into the training data folder, as above. Either way the box is filled in for you. On the computer running Fizgig itself there's no need to upload: Choose… reaches the same files.

## MiniMax H3 RefMod

RefMod is in the web UI's model list, right after MiniMax H3, with its RefMod card: Grid, References (with the token readout), Steps, Target MP, Clips, Description, Concept, the clip token cap and Audio support, its five presets, and H3's Training Base (Reference when its DiT is set). It runs on MiniMax H3's files. A RefMod makes no previews and can't pause: it is made in one go. Judge a mod in the desktop app's RefMod Studio.

## Image Prep

The Image Prep tab: resize and convert to PNG, face close-ups, the What will happen summary, Test face detection on one photo, Find duplicate pictures (copies, resized or re-saved versions and near-identical frames, grouped by how alike they are; all but the largest of each group start marked, a click marks or unmarks one, and the marked ones move to `excluded_duplicates`), the Look Consistency Filter (pick 3 baselines from the folder's pictures, scan, Auto-Suggest, mark, move the marked ones to `excluded_by_look`), and Make masks for [masked training](MASKED_TRAINING.md). It all runs on the Fizgig machine, on its CPU. Face tools need insightface there (`install_fizgig.py` adds it). Gizmo, for cutting video clips and voice segments, opens in its own window, so it stays in the desktop app.

## Captions

The Captions tab's captioning tools run on the machine running Fizgig:

- **Caption All (AI)** with Qwen3-VL (the Krea 2 text encoder from Preferences, or your secondary captioning model), Florence-2, **JoyCaption Beta One** (an 8B captioner made for training captions, good with people, mirrors and every style; it follows the same instructions as Qwen3-VL, downloads 16 GB the first time, and runs in 4-bit on cards under about 19 GB free), or the **WD EVA02 tagger** for booru tags (1girl, long hair, smile…), which anime and illustration models such as Anima were trained on. Choose a task, trigger word, length and Overwrite. With JoyCaption the task menu also has JoyCaption's own caption types (Descriptive, Straightforward, Stable Diffusion prompt, MidJourney prompt, Art critic) with a **Length**, and **extra options** to tick (lighting, camera angle, shot type…) that are added to whichever instruction you pick. Anything else you want it told, including the options left out of the list, goes in the box under the ticks, written as plain sentences ("Mention the colour of her eyes."); they go straight after the main instruction, before the ticked ones. The line under the box shows exactly what it's told. **Edit as Custom…** copies one of its types into Custom… to change it; for the tagger, **Keep tags scoring** (0.35 by default: higher keeps only the tags it's sure of), **Leave out** (tags never to write, like watermark) and whether to keep underscores. Florence-2, JoyCaption and the tagger download themselves the first time, or ahead of time from Preferences (the Captioning models card's Other captioning models, a Download button each), to have them ready or to caption without internet. **Secondary captioning model** (Preferences, the Captioning model card) is optional and takes only a Qwen3-VL file: set it to Qwen3-VL 8B, the bigger model of the same family (Qwen Image 2.1's text encoder), for more detailed captions. The card links the two builds Fizgig reads, fp8 (10.6 GB, about 10.5 GB of VRAM) and bf16 (17.5 GB, about 17 GB); download one and choose it. While it's set it takes the Krea 2 text encoder's place wherever Qwen3-VL captions, the Captions tab's Qwen3-VL and the trainer's auto-recaption (which always uses Qwen3-VL, whatever the Captions tab is set to); empty it to go back to the Krea 2 text encoder. On a card with less VRAM than it needs, it keeps what fits and streams the rest from system RAM, more slowly. **Edit instructions…** changes what the captioner is told for a task: one text for every captioner that follows instructions (Qwen3-VL and JoyCaption), shared with the trainer's auto-recaption. **Static Caption All** gives every file just the trigger word. **Add as another line** (under Overwrite) keeps each file's caption and adds the new one on a line of its own, for [several captions per picture](TRAINING.md#several-captions-per-picture). For a model that trains on clips (MiniMax H3), **Frames per clip** (Qwen3-VL only) hands the captioner 4 or 8 frames from through each clip, in order, so the caption says what happens in it (the movement, the actions, what changes), not only how one moment looks; 1 is the middle frame, as before. Pictures are captioned as before. More frames take longer and a little more memory.
- **Saved instructions** (under **Edit instructions…**): keep a captioner's instructions under names of your own. **Save as…** stores the text in the box, **Load** puts a saved one back in the box (then **Save instructions** makes it that task's), and **Rename…** and **Delete** act on the one chosen. They're shared by every task and every captioner that follows instructions.
- **Revise each file's existing caption** (a tick under Overwrite, for captioners that follow instructions: Qwen3-VL and JoyCaption): the captioner is shown each file's caption as well as its picture and corrects it. What's false for the picture is changed; what's true stays in the same words, names and style words included. Use it when the old captions name things the captioner can't tell apart by itself. A file with no caption yet is captioned from scratch. It replaces the existing caption, and it isn't used while **Add as another line** is ticked.
- **Add to queue** (beside Caption All) lines up an AI caption job for the training folder with the tab's settings, in the same queue as runs: queue it, then queue the run that trains on the captions, and the run waits until the captions are done. It starts at once if nothing is training. Stop holds the queue, as for a run, and a caption job that fails counts as failed. In the queue it reads **AI captions · folder**. Pick it in the pill (or **Edit** on its queue row) and the Captions tab shows its folder and settings: change them and **Save to queue** keeps them, in its place. Meanwhile the other tabs show its folder and the Training tab can't be changed or started; your own Captions tab settings are kept aside and come back when you switch away.
- The model stays loaded between batches, so **Re-caption** on a single file is quick; **Unload Model** frees its memory, and it unloads itself before any run starts.
- **Caption every song** (ACE-Step), **Bilingual** (adds a Chinese translation to each caption) and **Find & Replace** with a preview.
- The captions below can be searched and sorted, a page at a time (Per page, or Go to page); edit any of them and press Save. **Captions: Without a caption** shows only the files that still need one. Each caption box is as tall as its caption, so the whole caption shows, and grows as you type. Click a picture to open it big with its caption: on a wide window the caption sits beside it at full height, otherwise under it, with the picture shrinking to give the caption room. There the caption is edited a line at a time, like the cards; empty lines are dropped, and **Join lines** (shown with two lines or more) makes it one line, its lines joined with spaces. **⬇ Folder (.zip)** downloads the training folder - its pictures, clips and songs with their captions - and **⬇ Captions only** just the captions: the easy way to take a captioned dataset home from a pod.

With a run training, captioning only starts if the card has room for it beside the run.

<p align="center"><img src="assets/screenshots/captions.png" alt="Captions: every picture with its caption, to read and edit" width="800"></p>

## Stream Deck

Fizgig can run an Elgato Stream Deck plugged into the computer it runs on, with no Elgato software. In **Preferences > Stream Deck**, switch your deck on. Fizgig takes over the whole deck while it's on; switch it off to give the deck back. Several decks can be on at once, each with its own setup.

While the Elgato Stream Deck app is running, Fizgig leaves the deck to it and Preferences says so. Quit Elgato's app (its tray icon > Quit) and Fizgig takes the deck within a few seconds.

It has been tried on the 15-key Stream Deck. The MK.2, XL, +, Neo and Mini are written from their documented protocol and not yet tried on real ones; Preferences says so beside one of these.

<p align="center"><img src="assets/hardware/prefs.png" alt="Preferences: the Stream Deck and Status screen cards" width="760"></p>

### Choosing what your keys do

**Shows** picks a setup. **Fizgig's own** has pages for Training, Samples and Studio and keys for Fizgig's tabs, and fits itself to any size of deck. **Just training** keeps to the run: its numbers, buttons and previews on a single page (more on a small deck), whichever tab you're on.

**Customise** opens the editor. Your deck shows each change as you make it, and pressing a key on the deck picks that key in the editor.

<p align="center"><img src="assets/hardware/deck_editor.png" alt="Customise your deck: the pages, the keys, and what the picked key does" width="800"></p>

- **Click a key**, then choose what it does from the list, or search it. Give it your own label, icon and colour, or make it need a hold.
- **Drag** one key onto another to swap them; hold Ctrl to copy. Delete clears a key. Ctrl+Z undoes.
- **Pages** are on the left: add, copy, rename, reorder or delete them, and choose a Fizgig tab for a page to open with. If no key leads to a page, the editor says so, and offers to add one when the first page has room.
- A deck with dials shows them under the keys, set the same way. A page has the same dials as the first page until you change one on it.
- **Try it** runs the setup on screen with a made-up run, so nothing real happens.
- Changes save as you go, and Done tells you if the last one couldn't be saved. Changing one of Fizgig's own makes your own copy and leaves the original alone. **Export** and **Import** share a setup as a file. A setup made for another size of deck is offered refitted to yours.

### Fizgig's own setup

<p align="center"><img src="assets/hardware/deck_pages.png" alt="Fizgig's own setup on a 15-key deck: Home, Training, Samples and Studio" width="800"></p>

- **It follows the page:** switch tabs with the mouse and the deck goes to that tab's page (Training, Samples or Studio), or Home for a tab without one. A setup of your own can turn this off.
- **Home:** keys for Fizgig's tabs (all of them on a 32-key deck), the run's status as a progress ring, the newest preview and the GPU's temperature and memory.
- **Training:** the epoch, loss with a small chart, time left and speed; Start (or Resume), Pause, Stop, Sample now and Save now; the newest preview, the GPU, the queue (press to start the next run), and keys to Samples and Runs. **Stop is hold-to-stop**: a ring fills while you hold it, and a tap does nothing. That holds in every setup.
- **Samples:** the newest preview of each prompt (tap one to put it on the bottom-left key), Sample now, and keys to step back and forward through this run's previews.
- **Studio:** works the Studio tab on screen. The bottom-left key is the picture: tap it to switch between Baseline and Tweaked; it flashes when a new render lands. The middle row is one slider group at a time: − and + move it by 0.05 (hold to keep going), the key between shows its value, tap it to turn the group off or on, and hold it to put it back to 1. The arrows step between groups. The rest are Undo, Redo, Lucky, Freeze, Groups / Blocks (single blocks, and a donor's sliders when one is loaded), and Reset and Save, which both need a hold. The 32-key layout shows seven sliders at once.
- **Hold a picture key** to see it across the whole deck; let go to come back. While you hold it, other keys move the picture and zoom in and out. In Studio, the top-left key swaps between Baseline and Tweaked at the same zoom and place.
- When a run finishes, a green wave crosses the deck and its last preview fills it for a few seconds. A failed run turns the status key red.
- After ten quiet minutes the deck dims and your first press only wakes it. The brightness and the time are in Preferences.

On Linux, the deck needs a udev rule allowing your user to open it (the Stream Deck's USB vendor is `0fd9`).

### A phone or tablet as a deck

**Use a phone or tablet** in Preferences > Stream Deck shows a code to scan. The phone needs to reach this Fizgig over your network, the same as opening Fizgig itself on it. Pick the setup and the number of keys at the bottom of its screen; **Full screen** hides the browser. It keeps its own choice, runs alongside a real deck, and works with no deck at all.

<p align="center"><img src="assets/hardware/phone_deck.png" alt="The Training page on a phone" width="600"></p>

## Status screen

On Windows, a spare monitor can show the run by itself: progress, loss, previews and the GPU, with buttons to tap on a touchscreen or click. In **Preferences > Status screen**, switch a monitor on. Fizgig covers the whole of it until you switch it off.

<p align="center"><img src="assets/hardware/status_screen.png" alt="The Status layout on a wide screen" width="800"></p>

- **Shows** picks a layout: Status (wide or tall), Previews, or Studio, with Baseline and Tweaked side by side and sliders you drag.
- **Customise** opens the editor. Drag a card to move it and its corner to size it; add cards, or keys as on a deck (all but the ones that turn a deck's own pages and brightness), from the list. Give them a title and a colour (a picture keeps its own), and use a finer grid for more precise places. The monitor changes as you do, if it's switched on.
- **Hold a picture** to fill the screen with it. Stop needs a hold here too.
- Saving, sharing and Fizgig's own layouts work as they do for a deck.

<p align="center"><img src="assets/hardware/screen_editor.png" alt="Customise your status screen: drag the cards, or add more from the list" width="800"></p>

To add hardware Fizgig doesn't know, or write a setup by hand, see [Fizgig's hardware layer](HARDWARE_LAYER.md).

## Edit LoRA previews

An Edit LoRA's previews come from the Training tab's Edit pairs card: each round applies your **Edit instruction** to the **Test photo**. Set a test photo the LoRA never trains on to see whether it learned the edit itself; with none set, the previews use your first original. To preview several instructions, for a LoRA trained on more than one kind of edit, put one per line in the **Edit instruction** box: each renders on the test photo every round. **Write captions** saves only the first line as the photos' caption. While a run trains, instructions typed in the Samples tab's **Prompts** with **Change the previews of the run going now** ticked replace its previews from the next one.

## Runs & outputs

**Runs** lists every training run, newest first (runs from the old desktop app too): how it ended (finished, failed, stopped, paused), the model and training folder, when it ran and for how long, and its last figures. **Continue** trains the run on from its newest save, with its own settings, into the same entry: pause one project, start another, and come back to the first whenever you like. It shows only while that save is still on disk, says which epoch it's at, and for a run that has trained all its epochs it asks how many to train to first (a fine-tune: how many rotations). Pressed while another run trains, it lines the run up on the queue instead. A stopped run continues from its last saved epoch. **Previews & checkpoints** opens that run's results; **Start again with these settings** loads its model, training folder and settings into the form, with `_2` after its name (or the next number not already in use) so the new run doesn't write over that one (nothing starts until you press Start). **Loss graph** shows the run's loss at every step (as on the run card), and **Notes** keeps your own notes on the run, saved as you type. The history lives in `user_data/runs.json` in the Fizgig folder.

Below that, **Saved files** lists every LoRA and fine-tune saved in Fizgig's output folders (the ones set per model, plus `output_loras`), grouped by run, newest first. Each run shows its final file with the earlier checkpoints folded under it, a **Download** button on each, and **Download the previews** as one zip. Search by name or folder, or show only what was saved in the last 24 hours, 7 or 30 days, or between two dates. Only Fizgig's own outputs show at first; untick **Only Fizgig's outputs** to see the other LoRAs kept in the same folders too.

<p align="center"><img src="assets/screenshots/outputs.png" alt="Runs & outputs: every run, with its previews, checkpoints and settings" width="800"></p>

## Choosing the GPU

On a machine with more than one card, the web UI's Preferences has a **GPU** card: the card runs started from the web UI train on, and the one its memory meter shows. It is saved as `cuda_device` in `prefs.json`. A `CUDA_VISIBLE_DEVICES` set where Fizgig starts wins over it.

## On a server

On a headless machine, run the web UI as a service so it survives logging out. A systemd example (adjust the paths and user):

```ini
# /etc/systemd/system/fizgig-web.service
[Unit]
Description=Fizgig web UI
After=network-online.target

[Service]
User=fizgig
WorkingDirectory=/opt/Fizgig
EnvironmentFile=/opt/Fizgig/fizgig-web.env
ExecStart=/opt/Fizgig/venv/bin/python fizgig.py --web --port 8090
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

with `/opt/Fizgig/fizgig-web.env` holding `FIZGIG_PASSWORD=your-password` (readable only by that user; it wins over a `web_password` in `prefs.json`, so a service needs only this one). Then `sudo systemctl enable --now fizgig-web`. A fixed `--port` suits a service: it never moves to another port, and the web UI's Preferences show it as set by `--port`.

**Stopping the service stops any run it started, without saving**: everything since the run's last saved epoch is lost. Before `systemctl stop`, a restart or a reboot, press **Pause** in the web UI and wait for the run to save and stop; **Resume** carries on from there.

## Behind nginx or Caddy

A reverse proxy in front adds HTTPS and a proper domain name (`https://fizgig.example.com`). Two things matter:

- **Set a password.** Without one the web UI only answers requests addressed to `localhost`, so a proxy's request for your domain is refused ("bad host"). With one it answers any address and asks for the password. Keep Fizgig itself off the network with `--host 127.0.0.1`: it then listens only for the proxy on the same machine.
- **Don't buffer the log.** The live log is a stream (server-sent events), so tell the proxy not to hold it back.

nginx:

```nginx
server {
    listen 443 ssl;
    server_name fizgig.example.com;
    # ssl_certificate / ssl_certificate_key as usual
    client_max_body_size 64m;              # upload pieces are 8 MB
    location / {
        proxy_pass http://127.0.0.1:8090;
        proxy_set_header Host $host;
        proxy_buffering off;               # the live log
        proxy_read_timeout 1h;
    }
}
```

Caddy (it fetches the certificate itself):

```
fizgig.example.com {
    reverse_proxy 127.0.0.1:8090 {
        flush_interval -1
    }
}
```

with Fizgig started as `fizgig.py --web --host 127.0.0.1 --port 8090` and its password in `FIZGIG_PASSWORD`. Behind your own proxy every visitor reaches Fizgig from the proxy's address, so the wrong-password lockout counts them together (on a RunPod pod it tells visitors apart).

## Logging out

With a password set, Preferences → Web UI has **Log out** (this device) and **Log out everywhere** (every device's login ends, this one too: a phone left logged in, say). Each device then asks for the password again. If someone else knows the password, change it too, or they can simply log in again. Restarting the web UI also logs everyone out.

## prefs.json

All of these settings live in `user_data/prefs.json` in the Fizgig folder. Fizgig writes it; on a machine without it, create it yourself. A minimal example:

```json
{
  "web_port": "8090",
  "web_password": "a long password",
  "cuda_device": "1",
  "input_dataset_dir": "/data/fizgig/datasets"
}
```

- `web_port`: the web UI's port.
- `web_password`: its password (8 characters or more); leave it out to keep the web UI on this machine only.
- `cuda_device`: the GPU, by its number in `nvidia-smi` (`"0"`, `"1"`, …) or its UUID (`"GPU-…"`, what the GPU pickers save, which never changes meaning); leave it out for the machine's default.
- `input_dataset_dir`: where uploads go.

Model paths are added by the downloads in Preferences, so you don't need to type them.
