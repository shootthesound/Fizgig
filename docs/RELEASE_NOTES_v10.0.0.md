# Fizgig 10: Your Stream Deck, a spare screen or your phone as Fizgig's controls

Fizgig 10 moves onto hardware. Watch a run, steer it and work Studio's sliders from a Stream Deck, a spare monitor or your phone, and choose what every key and card does. It's all in **Preferences**, and all off until you switch it on.

![A run on a status screen: its newest preview, progress, loss, GPU and buttons](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/assets/hardware/status_screen.png)

## Stream Deck

**Plug one in, switch it on.** In **Preferences > Stream Deck**, tick your deck. Fizgig runs it directly, with no Elgato software, and leaves it alone while Elgato's own app is open.

![Fizgig's own setup on a 15-key deck: Home, Training, Samples and Studio](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/assets/hardware/deck_pages.png)

- **It follows you.** Open Training, Samples or Studio and the deck goes to that tab's page.
- **Training:** the epoch, loss, time left and speed, with Start, Pause, Stop, Sample now and Save now. Stop always needs a hold, so a knock never ends a run.
- **Samples:** every prompt's newest preview. Hold the picture key to see it across the whole deck, and zoom in with the other keys.
- **Studio:** move a group of blocks up or down, compare Baseline and Tweaked, undo, try a Lucky roll, and save the repaired LoRA.

**Put anything on any key.** **Customise** opens an editor with your deck in it. Click a key and choose what it does, with your own label, icon and colour; drag keys to swap them; add pages; and use **Try it** to press the keys on screen with a made-up run. Your deck changes as you edit. Export a setup to share it, and one made for another size of deck refits to yours.

![Customise your deck: the pages, the keys, and what the picked key does](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/assets/hardware/deck_editor.png)

## No Stream Deck? Use your phone

**Use a phone or tablet**, on the same card, shows a code to scan, and your phone or tablet becomes the deck, with the same pages and your own setups. It works beside a real deck too. The phone needs to reach Fizgig over your network, as it does to open Fizgig itself.

![The Training page on a phone](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/assets/hardware/phone_deck.png)

## Status screen

**Give a spare monitor to the run.** In **Preferences > Status screen** (Windows), tick a monitor and Fizgig fills it with the run's progress, loss, previews and GPU, with buttons to click, or tap on a touchscreen. There are layouts for wide and tall screens, for previews, and for Studio, with sliders you drag.

**Lay it out your way.** **Customise** lets you drag the cards about, size them from the corner, and add more cards or any key a deck can have.

![Customise your status screen: drag the cards, or add more from the list](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/assets/hardware/screen_editor.png)

## Tell us about your hardware

We've used the 15-key Stream Deck, and a monitor with a mouse. The Stream Deck MK.2, XL, +, Neo and Mini are written from their published protocol and we haven't had one to try, and touchscreens haven't been tried either. If you have one, please [open an issue](https://github.com/shootthesound/Fizgig/issues) and say how it went, even if it just worked.

**Adding other hardware takes one Python file.** Write a driver that says how to draw on the device and read its keys, and the pages, editors and actions work with it. [The hardware guide](https://github.com/shootthesound/Fizgig/blob/master/docs/HARDWARE_LAYER.md) has an example to start from.

## Also in 10

**SenseNova U1.6**
- **Training no longer stops after the first preview** on cards under 20 GB.
- **Quicker presets.** A new default, **Fast** (rank 8), and higher learning rates on the rank 16 and Edit presets, which learned too slowly in 9.9.9. All of them train at 0.5 MP. Load a preset again to get it.
- **Bigger previews.** 2048 x 2048 by default, and up to 4096 a side on the Samples tab and in Studio.
- **Reduce the background sent through the model** works with masked training. It helps at large sizes only: at 4.2 MP on an RTX 4090 a step went from 2.2 to 1.0 seconds, and at 1 MP or below there was no difference.

**Find the pictures with no caption.** On the Captions tab, set the **Captions** filter to **Without a caption** to see only the files that still need one. (#475, thanks @mart-hill)

**Trigger word corrections stay with their folder.** A word typed under **Correct a trigger word** was kept when you picked a different training folder, so a new person could train under the last one's word. (#476, thanks @mart-hill)

**Downloads on pods.** Hugging Face downloads work on a pod image that turns on fast transfers without the package they need.

**Adaptive LR:** 1.5e-4 is now a choice for Min LR, on every model that has Adaptive LR.

**To update:** run the updater as usual.
