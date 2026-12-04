"""The hardware layer (fizgig/hal): a device is surfaces and inputs, a layout places Fizgig's controls on a screen,
and a panel turns touches into taps and holds. No hardware here: a made-up device and a made-up run.

What these guard: a layout file can't name a control Fizgig doesn't have or put two on the same cells; a layout
fills its screen exactly at any resolution; a tap fires a button once; Stop fires only after its hold (a tap never
stops a run); a dimmed control does nothing; and the Stream Deck's driver reports its keys as the layer's events."""
import json
import os

from fizgig.hal import device as hal, layouts
from fizgig.hal.controls import CONTROLS
from fizgig.hal.device import KEY, SCREEN, TOUCH, Device, Event, Input, Surface
from fizgig.hal.panel import Panel


class FakeScreen(Device):
    def __init__(self, w=800, h=450):
        self.surfaces = (Surface(0, w, h, SCREEN),)
        self.inputs = (Input(0, TOUCH, 0),)
        self.frames, self.queue = 0, []

    def draw(self, surface, image):
        assert image.size == (self.surfaces[0].width, self.surfaces[0].height)
        self.frames += 1

    def poll(self, timeout_ms=100):
        out, self.queue = self.queue, []
        return out


class FakeFeed:
    def __init__(self, running=True):
        self.running, self.did = running, []
        self.losses, self.preview, self.preview_new_until = [0.3, 0.2, 0.1], ("", 0.0), 0.0

    def run(self):
        return {"state": "running" if self.running else "idle", "running": self.running, "lora": "x",
                "progress": {"percent": 50, "epoch": 2, "total_epochs": 4, "loss": "0.1"}}

    def newest_preview(self, r, force=False):
        return ""

    def gpu(self):
        return {}

    def start(self):
        self.did.append("start")
        return True, "Starting"

    def pause(self):
        self.did.append("pause")
        return True, "Pauses at epoch end"

    def stop(self):
        self.did.append("stop")
        return True, "Stopped"

    def now(self, what):
        self.did.append(what)
        return True, "ok"


def _panel(running=True, w=800, h=450):
    dev, feed = FakeScreen(w, h), FakeFeed(running)
    _stem, lay = layouts.pick(w, h)
    return Panel(dev, lay, feed), dev, feed


def _centre(p, name):
    return next((x + w // 2, y + h // 2) for n, x, y, w, h in p.rects if n == name)


def _touch(p, dev, name, phase):
    x, y = _centre(p, name)
    dev.queue.append(Event(TOUCH, surface=0, x=x, y=y, phase=phase, down=phase != "up"))


def test_built_in_layouts_are_valid_and_fill_the_screen():
    lays = layouts.available()
    assert {"status_wide", "status_tall"} <= set(lays)
    for stem, lay in lays.items():
        assert layouts.problems(lay, CONTROLS) == [], stem
        for w, h in ((1024, 600), (2560, 1440), (600, 1024)):
            rs = layouts.rects(lay, w, h)
            assert all(x >= 0 and y >= 0 and x + rw <= w and y + rh <= h and rw > 0 and rh > 0
                       for _n, x, y, rw, rh in rs)
            cols, rows = lay["grid"]
            cells = sum(c["at"][2] * c["at"][3] for c in lay["controls"])
            if cells == cols * rows:                       # a layout with no gaps covers every pixel
                assert sum(rw * rh for _n, _x, _y, rw, rh in rs) == w * h
    assert layouts.pick(1920, 1080)[0] == "status_wide" and layouts.pick(1080, 1920)[0] == "status_tall"


def test_a_bad_layout_is_named_not_used():
    ok = {"grid": [4, 2], "controls": [{"control": "preview", "at": [0, 0, 2, 2]}]}
    assert layouts.problems(ok, CONTROLS) == []
    assert layouts.problems({"grid": [0, 2]}, CONTROLS)
    assert "no control" in layouts.problems({"grid": [4, 2], "controls": [{"control": "nuke", "at": [0, 0, 1, 1]}]},
                                            CONTROLS)[0]
    assert "doesn't fit" in layouts.problems({"grid": [4, 2], "controls": [{"control": "preview", "at": [3, 0, 2, 1]}]},
                                             CONTROLS)[0]
    two = {"grid": [4, 2], "controls": [{"control": "preview", "at": [0, 0, 2, 2]}, {"control": "loss", "at": [1, 1, 2, 1]}]}
    assert "overlaps" in layouts.problems(two, CONTROLS)[0]


def test_a_users_layout_wins_over_fizgigs(tmp_path):
    mine = {"name": "Mine", "grid": [1, 1], "controls": [{"control": "preview", "at": [0, 0, 1, 1]}]}
    (tmp_path / "status_wide.json").write_text(json.dumps(mine), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    lays = layouts.available(str(tmp_path))
    assert lays["status_wide"]["name"] == "Mine" and "broken" not in lays and "status_tall" in lays


def test_a_tap_fires_a_button_once_and_draws_only_what_changed():
    p, dev, feed = _panel()
    p.tick(0)
    assert dev.frames == 1
    p.tick(0)
    assert dev.frames == 1                                  # nothing changed: nothing sent to the screen
    _touch(p, dev, "pause", "down")
    p.tick(0)
    _touch(p, dev, "pause", "up")
    p.tick(0)
    assert feed.did == ["pause"]


def test_stop_needs_its_hold(monkeypatch):
    import fizgig.hal.panel as panel_mod
    now = [1000.0]
    monkeypatch.setattr(panel_mod.time, "time", lambda: now[0])
    p, dev, feed = _panel()
    _touch(p, dev, "stop", "down")
    p.tick(0)
    now[0] += 0.3
    _touch(p, dev, "stop", "up")                            # a tap: nothing stops
    p.tick(0)
    assert feed.did == []
    _touch(p, dev, "stop", "down")
    p.tick(0)
    now[0] += CONTROLS["stop"].hold_s + 0.05                # held long enough: it fires, once
    p.tick(0)
    p.tick(0)
    _touch(p, dev, "stop", "up")
    p.tick(0)
    assert feed.did == ["stop"]


def test_a_dimmed_control_and_a_slid_off_finger_do_nothing():
    p, dev, feed = _panel(running=False)
    _touch(p, dev, "pause", "down")                         # nothing is training: Pause is dimmed
    p.tick(0)
    _touch(p, dev, "pause", "up")
    p.tick(0)
    assert feed.did == []
    _touch(p, dev, "start", "down")                         # pressed on Start, let go over Pause
    p.tick(0)
    _touch(p, dev, "pause", "up")
    p.tick(0)
    assert feed.did == []
    _touch(p, dev, "start", "down")
    p.tick(0)
    _touch(p, dev, "start", "up")
    p.tick(0)
    assert feed.did == ["start"]


def test_every_control_draws_at_any_size():
    p, _dev, _feed = _panel()
    p.ctx.run = p.ctx.feed.run()
    for name, c in CONTROLS.items():
        for w, h in ((90, 60), (300, 300), (1200, 400)):
            assert c.draw(w, h, p.ctx).size == (w, h), name


def test_the_stream_deck_driver_speaks_the_layers_language(monkeypatch):
    from fizgig.hal.drivers import streamdeck

    class FakeDeck:
        cols, rows, px, count = 5, 3, 72, 15

        def __init__(self, info):
            self.drawn = []

        def jpeg(self, im):
            return b"jpeg"

        def set_key(self, k, data):
            self.drawn.append((k, data))

        def read_keys(self, timeout_ms=100):
            return [(3, True), (3, False)]

    monkeypatch.setattr(streamdeck, "Deck", FakeDeck)
    dev = streamdeck.StreamDeckDevice({"name": "Stream Deck"})
    assert (dev.grid.cols, dev.grid.rows, dev.grid.px, dev.grid.count) == (5, 3, 72, 15)
    assert len(dev.surfaces) == 15 and dev.surfaces[7].col == 2 and dev.surfaces[7].row == 1
    assert dev.poll() == [Event(KEY, id=3, down=True), Event(KEY, id=3, down=False)]
    dev.draw(4, object())
    assert dev._deck.drawn == [(4, b"jpeg")]
    assert {"streamdeck", "screen"} <= set(hal.drivers())


def test_layout_files_ship_with_fizgig():
    assert os.path.isdir(layouts.BUILT_IN) and len(os.listdir(layouts.BUILT_IN)) >= 2
