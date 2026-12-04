# Fizgig's hardware layer

Fizgig can show itself on hardware and be driven from it: a Stream Deck's keys, a spare monitor as a status screen, a touchscreen with Start / Pause / Stop on it. All of it goes through one layer, `src/fizgig/hal/`, so a new piece of hardware needs only a driver, and a new arrangement of a screen needs only a layout file.

## The parts

| Part | Where | What it is |
|---|---|---|
| Device | `hal/device.py` | A set of **surfaces** to draw on and **inputs** to read. Fizgig draws pictures on surfaces and gets events back. |
| Driver | `hal/drivers/<name>.py` | One kind of hardware: which of its devices are connected, and how to open one. |
| Controls | `hal/controls.py` | What Fizgig can show and do on a screen: the latest preview, the progress ring, the loss chart, Pause, Stop. Fizgig owns this list. |
| Layout | `hal/layouts/*.json` | Where a screen's controls sit. A file, no code. |
| Panel | `hal/panel.py` | Runs a layout on a screen: draws what changed, turns touches into taps and holds. |
| Feed | `hal/feed.py` | What Fizgig is doing (the run, the losses, the newest preview, the GPU) and its actions (Start, Pause, Stop, previews now), for every device. |
| Key deck pages | `web/deck/controller.py` | The pages of a grid of picture keys (Home, Training, Samples, Studio). They work on any device with a key grid. |

Drivers today: **Elgato Stream Deck** (`drivers/streamdeck.py`: the 15-key Original V2 / MK.2 and the 32-key XL, over USB) and **a monitor** (`drivers/screen.py`, Windows: Fizgig's own borderless window over the whole monitor, touch or mouse as its input).

## A device

- A **surface** has an id, a size in pixels and a kind: `key` (a small square with a key under it), `screen` (a display) or `strip` (a long thin display beside keys or dials).
- An **input** has an id and a kind: `key`, `dial` or `touch`.
- An **event** is one thing the user did: a key went down or up; a dial turned by some steps or was pressed; a finger (or the mouse) went down, moved or came up at x, y on a surface.
- A device with a grid of picture keys also sets `grid` (columns, rows, key pixels). The key deck pages use any device that has one.

## Adding a driver

Add one module to `hal/drivers/`. It needs a `Device` subclass and a `Driver` subclass with `@register`:

```python
from fizgig.hal.device import KEY, Device, Driver, Event, Input, KeyGrid, Surface, register


class MyDeck(Device):
    def __init__(self, info):
        self.name = info["name"]
        self.grid = KeyGrid(4, 3, 90)                       # only if it has a grid of picture keys
        self.surfaces = tuple(Surface(k, 90, 90, KEY, k % 4, k // 4) for k in range(12))
        self.inputs = tuple(Input(k, KEY, k) for k in range(12))

    def draw(self, surface, image): ...                    # a PIL image onto surface `surface`
    def poll(self, timeout_ms=100): ...                    # -> [Event(KEY, id=3, down=True), ...]
    def brightness(self, percent): ...
    def reset(self): ...                                   # back to the device's own idle look
    def close(self): ...


@register
class MyDeckDriver(Driver):
    key = "mydeck"                                         # kept in prefs
    label = "My Deck"                                      # shown in Preferences

    def available(self): return ""                         # or why it can't run here, in plain words
    def busy(self): return ""                              # or why to keep off it now (its maker's app is running)
    def find(self): return [{"id": "SERIAL", "name": "My Deck", "cols": 4, "rows": 3, "px": 90}]
    def open(self, info): return MyDeck(info)
```

- `find()` returns a dict per connected device. `id` must stay the same for one physical device (a serial number). A device with picture keys includes `cols`, `rows` and `px`.
- Keep vendor protocol out of everything but the driver. Nothing else in Fizgig should know a USB report or a window message.
- A device with **dials** reports `Event(DIAL, id=n, steps=+1)` for a turn and `Event(DIAL, id=n, down=True)` for a press. A device with its own **screen** adds a `screen` or `strip` surface. (The key deck pages don't use dials or strips yet; see What's next.)
- If the hardware needs a Python package, the driver's `available()` says so when it isn't installed; it must not fail at import.
- Checks go in `checks/` and run with no hardware: fake the transport, as `checks/test_hardware_layer.py` does for the Stream Deck.

## Adding a layout

A layout places controls on a screen. It is a JSON file: a grid laid over the whole screen, and for each control the cells it covers as `[column, row, width, height]`. One layout fits any resolution of its shape.

```json
{
  "name": "Preview and buttons",
  "for": "A small touchscreen: the latest preview with three buttons under it.",
  "grid": [6, 4],
  "controls": [
    {"control": "preview",  "at": [0, 0, 6, 3]},
    {"control": "start",    "at": [0, 3, 2, 1]},
    {"control": "pause",    "at": [2, 3, 2, 1]},
    {"control": "stop",     "at": [4, 3, 2, 1]}
  ]
}
```

- Fizgig's own layouts are in `src/fizgig/hal/layouts/`. Yours go in `user_data/hal_layouts/`; a file with the same name as one of Fizgig's replaces it.
- Pick it in **Preferences > Status screen > Layout**. With none picked, Fizgig uses `status_wide` on a landscape screen and `status_tall` on a portrait one.
- A layout with a mistake (a control that doesn't exist, a rectangle off the grid, two controls on the same cells) isn't used, and Preferences says what is wrong.

The controls a layout can place:

| Control | Shows / does |
|---|---|
| `title` | Fizgig, the run's state and the LoRA's name |
| `progress` | The progress ring: epoch and percent (Finished / Failed / Paused when it isn't training) |
| `loss` | The loss, with a chart of the recent steps |
| `preview` | The latest preview picture |
| `gpu` | GPU temperature, memory and how busy it is |
| `time_left`, `speed`, `clock` | Time left, seconds a step, the time |
| `start` | Start, or Resume a paused run |
| `pause` | Pause at the end of this epoch |
| `stop` | Stop. It only fires after being held for 1.2 seconds, whatever the layout: a tap never ends a run |
| `sample_now`, `save_now` | Previews now, a checkpoint now |

A control decides what it does and whether it needs a hold; a layout can't change that.

## What's next (not built)

- **A monitor taken off the Windows desktop.** Windows 11 Pro and Enterprise can remove a display from the desktop so one app drives it directly (`Windows.Devices.Display.Core`). It would be a second screen driver beside `drivers/screen.py`, with the same surface and the same layouts. Open question: whether Windows still delivers touch for a display it no longer treats as part of the desktop; if not, that driver reads the touch panel's USB device itself.
- **Dials and strips on the key deck pages**, for a Loupedeck or a Stream Deck +: Studio's slider groups on dials, the preview on the device's own screen.
- **More controls**: Studio's Baseline / Tweaked pair and slider groups, the Samples prompt picker, the queue.
- **Several devices at once**: one key deck and one status screen run together today; two of the same kind don't.
- **Linux and macOS** for the monitor driver.
