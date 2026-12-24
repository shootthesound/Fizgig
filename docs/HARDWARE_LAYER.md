# Fizgig's hardware layer

Fizgig can show itself on hardware and be driven from it: a Stream Deck's keys and dials, a spare monitor as a status screen, a phone or tablet as a deck. All of it goes through one layer, `src/fizgig/hal/`. A new piece of hardware needs only a driver; what its keys do and what a screen shows are chosen in Fizgig's own editors, with no code.

To use it, see [Stream Deck](WEB_UI.md#stream-deck) and [Status screen](WEB_UI.md#status-screen) in the web UI guide. This page is for adding hardware, writing setups by hand, and adding new things for keys to do.

## The parts

| Part | Where | What it is |
|---|---|---|
| Device | `hal/device.py` | A set of **surfaces** to draw on and **inputs** to read. Fizgig draws pictures on surfaces and gets events back. |
| Driver | `hal/drivers/<name>.py`, or yours in `user_data/hal_drivers/` | One kind of hardware: which of its devices are connected, and how to open one. |
| Actions | `hal/keys.py` | Everything a key or a dial can show and do. Fizgig owns this list. |
| Setup | `hal/setups.py`, yours in `user_data/hal_decks/` | A deck's pages: which action is on which key. A JSON file. |
| Cards | `hal/controls.py` | The bigger things a screen can show: the progress ring, the loss chart, previews, Studio's sliders. |
| Layout | `hal/layouts/`, yours in `user_data/hal_layouts/` | Where a screen's cards and keys sit. A JSON file. |
| Feed | `hal/feed.py` | What Fizgig is doing, and its actions (Start, Pause, Stop, previews now), for every device. `DemoFeed` is a made-up run, which the editors draw with. |
| Deck controller | `web/deck/controller.py` | Runs a setup on any device with a grid of keys. |
| Panel | `hal/panel.py` | Runs a layout on any device with a screen. |
| Manager | `web/deck/manager.py` | Starts and stops every device that is switched on, one thread each, and picks a device up again when it is plugged back in. Settings are in `user_data/hardware.json`. |

## Hardware Fizgig knows

| Hardware | Tried on the real thing |
|---|---|
| Stream Deck, 15 keys (Original V2) | Yes |
| Stream Deck MK.2 (15 keys), XL (32 keys) | No: written from the documented protocol |
| Stream Deck + (8 keys, 4 dials, a touch strip) | No: written from the documented protocol |
| Stream Deck Neo (8 keys, an info strip), Mini (6 keys) | No: written from the documented protocol. The Neo's two touch points aren't read |
| A monitor, with touch or a mouse | Yes with a mouse, on Windows. Windows only |
| A phone, tablet or browser window as a deck | In Chrome |

If you have one of the untried decks, please [open an issue](https://github.com/shootthesound/Fizgig/issues) and say how it went.

## A device

- A **surface** has an id, a size in pixels and a kind: `key` (a small square with a key under it), `screen` (a display) or `strip` (a long thin display beside keys or dials).
- An **input** has an id and a kind: `key`, `dial` or `touch`.
- An **event** is one thing the user did: a key went down or up; a dial turned by some steps or was pressed; a finger (or the mouse) went down, moved or came up at x, y on a surface.
- A device with a grid of picture keys also sets `grid` (columns, rows, key pixels). Its keys' surface and input ids count from 0 at the top left, row by row.

## Adding a driver

Put one `.py` file in `user_data/hal_drivers/` in your Fizgig folder and restart Fizgig. Updates never touch that folder. If the file has a mistake, Preferences names it and says what went wrong, and everything else keeps working. The file runs as part of Fizgig, so only use drivers from people you trust.

It needs a `Device` subclass and a `Driver` subclass with `@register`:

```python
import time

from fizgig.hal.device import DIAL, KEY, Device, Driver, Event, Input, KeyGrid, Surface, register


class MyDeck(Device):
    def __init__(self, info):
        self.name = info["name"]
        self.grid = KeyGrid(4, 3, 90)                       # 4 x 3 picture keys of 90 pixels
        self.surfaces = tuple(Surface(k, 90, 90, KEY, k % 4, k // 4) for k in range(12))
        self.inputs = tuple(Input(k, KEY, k) for k in range(12)) + (Input(0, DIAL), Input(1, DIAL))

    def draw(self, surface, image): ...                    # show a PIL image on surface `surface`
    def poll(self, timeout_ms=100):                        # wait up to timeout_ms for something to happen
        time.sleep(timeout_ms / 1000)
        return []                                          # [Event(KEY, id=3, down=True), Event(DIAL, id=0, steps=1), ...]
    def brightness(self, percent): ...
    def reset(self): ...                                   # back to the device's own idle look
    def close(self): ...


@register
class MyDeckDriver(Driver):
    key = "mydeck"                                         # kept in the settings: don't change it later
    label = "My Deck"

    def available(self): return ""                         # or why it can't run here, in plain words
    def busy(self): return ""                              # or why to keep off it now (its maker's app is running)
    def find(self): return [{"id": "SERIAL", "name": "My Deck", "cols": 4, "rows": 3, "px": 90, "dials": 2}]
    def open(self, info): return MyDeck(info)
```

That is all a deck needs: it appears in **Preferences > Stream Deck** with its own switch, Fizgig's setup fits itself to its grid, and the editor draws it at its real shape.

- `find()` returns a dict for each connected device. `id` must stay the same for one physical device (a serial number). `cols`, `rows` and `px` make it a key deck; `width` and `height` make it a status screen, which appears under **Preferences > Status screen**. Its device has one `screen` surface, `self.surfaces = (Surface(0, width, height, SCREEN),)`, and a touch is `Event(TOUCH, surface=0, x=10, y=20, phase="down", down=True)`, then `"move"` and `"up"`.
- `dials` is how many dials it has. A turn is `Event(DIAL, id=n, steps=+1)` (minus for the other way) and a press is `Event(DIAL, id=n, down=True)`.
- A `strip` surface shows what each dial does, or the run's progress on a device with no dials. A touch on the strip above a dial counts as pressing it.
- One thread owns a device. `poll()` waits up to `timeout_ms` for something to happen, and never longer: returning at once would keep a processor core busy, and waiting longer would make a hold's ring stutter. If the device goes away, raise: Fizgig looks for it every two seconds and opens it again.
- Keep the maker's protocol inside the driver. Nothing else in Fizgig should know a USB report or a window message.
- If the hardware needs a Python package, `available()` says so when it isn't installed. Don't let the import fail.

**To ship a driver with Fizgig**, put the same file in `src/fizgig/hal/drivers/` and add checks to `checks/test_hardware_layer.py` that run with no hardware: fake the transport, as the Stream Deck's checks do. Say in the pull request which device you tried it on.

## A deck's setup

The editor writes these. They can also be written or shared by hand: put the file in `user_data/hal_decks/` and pick it in Preferences.

```json
{
  "name": "Two pages",
  "grid": [5, 3],
  "follow": true,
  "pages": [
    {"id": "home", "name": "Home", "keys": {
      "0,0": {"do": "status"},
      "1,0": {"do": "tab", "to": "samples", "label": "Pictures", "colour": "purple"},
      "2,0": {"do": "prompt", "n": 1},
      "4,2": {"do": "page", "to": "run"}}},
    {"id": "run", "name": "The run", "tab": "training", "keys": {
      "0,0": {"do": "home"},
      "3,2": {"do": "pause", "hold": true},
      "4,2": {"do": "stop"}},
     "dials": [{"do": "group"}, {"do": "brightness"}]}
  ]
}
```

- A key's place is `"column,row"` from the top left. The first page is Home.
- `tab` opens the page along with that Fizgig tab. `follow: false` stops the deck changing page as you change tab.
- Any key can have its own `label`, `icon` and `colour` (a name such as `"teal"`, or `"#rrggbb"`), and `"hold": true` to need a hold.
- On a deck of another size the keys keep their order and spill onto **More** pages.
- One key with a mistake shows as **Not here** and the rest still work. A file that can't be read at all isn't used, and Preferences says why.

**Stop, Reset every slider and Save the repaired LoRA always need a hold.** That belongs to the action, so no setup can turn one into a tap.

### What a key can do

**Training**

| `do` | Name in the editor | What it does |
|---|---|---|
| `status` | Run progress | A ring with the epoch and percent while a run trains, then Finished, Paused or Failed. Press: the Training tab. |
| `start` | Start / Resume | Starts training with the Training tab's settings, or resumes a paused run. |
| `pause` | Pause | Pauses the run at the end of this epoch. |
| `start_pause` | Start and Pause in one | One key: Start when nothing is training, Pause while it is, Resume when it's paused. |
| `stop` | Stop | Stops the run. It always needs a hold, so a knock never ends one. |
| `sample_now` | Previews now | Makes a set of previews at the next step. |
| `save_now` | Save now | Saves the LoRA as it is now. |
| `queue` | Queue | How many runs are waiting. Press: start the next one. |

**Numbers**

| `do` | Name in the editor | What it does |
|---|---|---|
| `loss` | Loss | The loss, with a small chart of the last steps. |
| `time_left` | Time left | How long the run has to go. |
| `speed` | Speed | Seconds a step. |
| `step` | Step | The step the run is on, out of how many. |
| `lora_name` | LoRA's name | The name of the LoRA being trained. |
| `gpu` | GPU temperature | The card's temperature, with its memory under it. Red from 83°. |
| `gpu_memory` | GPU memory | How much of the card's memory is in use. |
| `gpu_busy` | GPU busy | How hard the card is working. |
| `clock` | Clock | The time and date. |

**Pictures**

| `do` | Name in the editor | What it does |
|---|---|---|
| `preview` | Newest preview | The newest preview, or the prompt picked with a Prompt key. Hold it to see it across the whole deck. |
| `prompt` | One prompt's preview | The newest preview of one of your prompts. Press: show it on the Newest preview key. `n`: which prompt. |
| `older` | Older preview | Steps back through the previews: one prompt's, when a Prompt key has picked one. Hold to keep going. |
| `newer` | Newer preview | Steps the preview forward again, up to the newest. |

**Go to**

| `do` | Name in the editor | What it does |
|---|---|---|
| `tab` | Open a Fizgig tab | Fizgig switches to that tab, and the deck to its page for it if it has one. `to`: which tab. |
| `page` | Open a deck page | Shows another of this deck's pages. `to`: which page. |
| `home` | Home | Back to the deck's first page. |
| `back` | Back | The page the deck showed before this one. |
| `next_page` | Next page | The next of the deck's pages, round to the first. |
| `prev_page` | Previous page | The page before this one. |

**Studio**

| `do` | Name in the editor | What it does |
|---|---|---|
| `studio_picture` | Studio's picture | The tweaked render. Tap: Baseline or Tweaked. Hold it to see it across the whole deck, with an A/B key. |
| `studio_baseline` | Studio's baseline | The render without your tweaks. Press: show it on the Studio's picture key. |
| `studio_start` | Start Studio | Loads the model and your LoRA, as Studio's own Start does. |
| `undo` | Undo | Takes back the last slider change. |
| `redo` | Redo | Puts it back. |
| `lucky` | I'm feeling lucky | Rolls the sliders at random. |
| `freeze` | Freeze tweaked | Keeps the sliders you have moved as they are. Again: lets them go. |
| `studio_reset` | Reset every slider | Every slider back to 1. It needs a hold. |
| `studio_save` | Save the repaired LoRA | Saves under the name in Studio's box. It needs a hold. |

**Studio sliders**

| `do` | Name in the editor | What it does |
|---|---|---|
| `group` | Picked group's value | The slider group the - and + keys move, and its value. Tap: on or off. Hold: back to 1. Before Studio has started, it opens or starts it. |
| `group_down` | Picked group - | Turns the picked group down by 0.05. Hold to keep going. |
| `group_up` | Picked group + | Turns the picked group up by 0.05. Hold to keep going. |
| `group_prev` | Previous group | Picks the group before this one. |
| `group_next` | Next group | Picks the next group. |
| `slider` | A slider's value | One slider group of its own: its value. Tap: on or off. Hold: back to 1. `n`: which slider. |
| `slider_up` | A slider + | Turns that slider up by 0.05. Hold to keep going. `n`: which slider. |
| `slider_down` | A slider - | Turns that slider down by 0.05. Hold to keep going. `n`: which slider. |
| `more_sliders` | More sliders | The next sliders on the A slider keys, when the model has more than the deck shows. `n`: sliders at a time. |
| `slider_mode` | Groups / Blocks | What the sliders move: groups or single blocks, of the primary LoRA or the donor. |

**This deck**

| `do` | Name in the editor | What it does |
|---|---|---|
| `text` | Just a label | Your own words and icon. It does nothing when pressed. |
| `brighter` | Brighter | Turns the deck's light up. |
| `dimmer` | Dimmer | Turns the deck's light down. |
| `sleep` | Dim now | Dims the deck until you press a key. |

### What a dial can do

| `do` | Name in the editor | What it does |
|---|---|---|
| `slider` | A Studio slider | Turn: that slider up or down. Press: back to 1. |
| `group` | The picked group | Turn: the picked group's slider. Press: back to 1. |
| `group_pick` | Pick a group | Turn: which group is picked. Press: groups or blocks. |
| `history` | Older / newer previews | Turn: step through the epochs' previews. Press: the newest. |
| `pages` | The deck's pages | Turn: the next or previous page. Press: Home. |
| `brightness` | Brightness | Turn: the deck's light. Press: dim it now. |
| `progress` | Run progress | Shows the epoch and percent. Press: the Training tab. |

## A screen's layout

A grid laid over the whole screen and, for each thing on it, the cells it covers as `[column, row, width, height]`. One layout fits any resolution of its shape. An item is a card (`control`) or any of a deck's keys (`do`), other than the ones that turn a deck's pages or change its light.

```json
{
  "name": "Preview and buttons",
  "for": "A small touchscreen: the latest preview with three buttons under it.",
  "grid": [6, 4],
  "controls": [
    {"control": "preview", "at": [0, 0, 6, 3]},
    {"do": "start",        "at": [0, 3, 2, 1]},
    {"do": "pause",        "at": [2, 3, 2, 1], "label": "Take a break"},
    {"do": "stop",         "at": [4, 3, 2, 1]}
  ]
}
```

A layout with a mistake (a card that doesn't exist, something off the grid, two things on the same cells) isn't used, and Preferences says what is wrong.

### The cards

| `control` | Name in the editor | What it shows |
|---|---|---|
| `title` | Fizgig and the run's name | What is training, and its name. |
| `progress` | Progress ring: epoch and percent | A ring with the epoch and percent, then Finished, Paused or Failed. |
| `loss` | Loss, with its recent chart | The loss, with a chart of its last steps. |
| `time_left` | Time left | How long the run has to go. |
| `speed` | Speed (seconds a step) | Seconds a step. |
| `gpu` | GPU: temperature and memory | Its temperature, memory and how busy it is. Red from 83°. |
| `preview` | The newest preview | The newest preview (or the one an Older or Newer key stepped to). Hold it to fill the screen. |
| `previews` | Every prompt's newest preview | The newest preview of each of your prompts, side by side. |
| `studio_pair` | Studio: Baseline and Tweaked | Studio's two renders, side by side. Hold it to see the tweaked one fill the screen. |
| `studio_sliders` | Studio's sliders | Studio's slider groups. Drag one with a finger or the mouse. With more than 16, tap a name for the next ones. |
| `words` | Your own words | A heading or a note: type it in its Title box. |
| `clock` | The time | The time and date. |

## Adding an action or a card

An action is one function in `hal/keys.py`. It is given the device it is on, the key's number, the run, and the key's record from the setup, and returns what the key looks like now and what it does:

```python
@action("skip_epoch", "Skip this epoch", "Training", "next", R.WARNING, "Goes straight on to the next epoch")
def _skip(h, k, r, e):
    return h.tile(e, "next", "Skip epoch", R.WARNING, dim=not r.get("running"), press=lambda: h.say(k, h.feed.skip()))
```

It then appears in both editors, on every deck and on every screen. `h.tile` and `h.stat` apply the user's own label, icon and colour. Something that ends or replaces work passes `hold=` in place of `press=`, and `holds=` on the action tells the editor why. Dials are the same with `@dial`. A card is a `Control` subclass in `hal/controls.py`. What an action shows comes from the Feed, so give `DemoFeed` a made-up answer for anything new: the editors draw with it, and **Try it** must never do anything real.

## Not built

- **The status screen on Linux and macOS.** Its driver is Windows only. A browser window in full screen at `/deck` works anywhere.
- **A monitor taken off the Windows desktop** (`Windows.Devices.Display.Core`), so that windows can't open on it. It would be a second screen driver with the same layouts.
- **Your own actions** in `user_data/`: actions are Fizgig's own list for now.
