"""The hardware layer (fizgig/hal) and what runs on it: key decks, status screens, their setups and layouts, the
editors' API and the decks drawn in a browser. No hardware here: made-up devices and a made-up run.

What these guard: every setup Fizgig ships works on every size of deck; a user's file can't name something Fizgig
doesn't have, reach outside its folder, or turn Stop into a tap; a file with a mistake is named and Fizgig's own is used;
a tap fires once and Stop only after its hold, on a deck, a screen and a phone (even when the phone's let-go is lost);
the editor never presses anything real; two devices run together; the Stream Deck's packets are as documented."""
import json
import os
import time

import pytest

from fizgig.hal import device as hal, keys as K, layouts, setups
from fizgig.hal.controls import CONTROLS
from fizgig.hal.device import DECK, DIAL, KEY, SCREEN, STATUS, TOUCH, Device, Driver, Event, Input, KeyGrid, Surface
from fizgig.hal.feed import DemoFeed
from fizgig.hal.panel import Panel
from fizgig.web import hardware
from fizgig.web.deck import controller as deck_mod, manager as man
from fizgig.web.deck.controller import DeckController

GRIDS = [(5, 3), (8, 4), (4, 3), (3, 2), (4, 2), (9, 4), (6, 2), (2, 1), (1, 1), (3, 5), (4, 8), (16, 16)]


# ---- made-up devices and a made-up run -------------------------------------------------------------------------------
class FakeFeed(DemoFeed):
    """The editors' made-up run, writing down what it was asked to do."""

    def __init__(self, running=True):
        super().__init__()
        self.did, self.running, self.sent = [], running, []

    def run(self):
        r = super().run()
        return r if self.running else {**r, "state": "idle", "running": False}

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

    def show_tab(self, tab):
        self.did.append("tab:" + tab)

    def studio_send(self, **cmd):
        self.sent.append(cmd)
        super().studio_send(**cmd)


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


class FakeDeck(Device):
    def __init__(self, cols=5, rows=3, px=48, dials=0):
        self.grid = KeyGrid(cols, rows, px)
        self.surfaces = tuple(Surface(k, px, px, KEY, k % cols, k // cols) for k in range(cols * rows))
        self.inputs = tuple(Input(k, KEY, k) for k in range(cols * rows)) + tuple(Input(i, DIAL) for i in range(dials))
        self.drawn, self.queue, self.light, self.gone = {}, [], None, []

    def draw(self, surface, image):
        self.drawn[surface] = image

    def poll(self, timeout_ms=100):
        time.sleep(min(timeout_ms, 5) / 1000)
        out, self.queue = self.queue, []
        return out

    def brightness(self, percent):
        self.light = percent

    def reset(self):
        self.gone.append("reset")

    def close(self):
        self.gone.append("close")


@pytest.fixture
def clock(monkeypatch):
    """time.time() moved by hand: a hold takes no real time."""
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


def _deck(setup=None, feed=None, **kw):
    dev, feed = FakeDeck(**kw), feed or FakeFeed()
    s = setup or setups.fizgig(dev.grid.cols, dev.grid.rows)
    return DeckController(dev, lambda c, r: (s, ""), feed=feed, follow=False, hello=False), dev, feed


def _one(entry, **page):
    return {"name": "t", "grid": [5, 3], "pages": [{"id": "home", "name": "Home", "keys": {"0,0": entry}, **page}]}


def _press(c, dev, k, clock, held=0.05):
    dev.queue.append(Event(KEY, id=k, down=True))
    c.tick(0)
    clock[0] += held
    c.tick(0)
    dev.queue.append(Event(KEY, id=k, down=False))
    c.tick(0)
    clock[0] += 0.05


# ---- setups ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("key", list(setups.BUILT_IN))
def test_fizgigs_setups_work_on_every_size_of_deck(key, grid):
    s = setups.BUILT_IN[key](*grid)
    assert setups.problems(s) == [] and s["pages"][0]["id"] == "home"
    ids = [p["id"] for p in s["pages"]]
    if grid[0] * grid[1] >= 6:                              # every page can be left again, and reached
        for p in s["pages"][1:]:
            assert any(e["do"] == "home" for e in p["keys"].values()), p["id"]
        led = {e["to"] for p in s["pages"] for e in p["keys"].values() if e["do"] == "page"}
        led |= {p["id"] for p in s["pages"] if p["tab"]}
        assert set(ids[1:]) <= led


def test_every_page_of_fizgigs_setups_draws():
    for grid in ((5, 3), (8, 4), (3, 2)):
        for make in setups.BUILT_IN.values():
            s = make(*grid)
            for p in s["pages"]:
                ims = deck_mod.draw_page(s, p["id"], *grid, 48, DemoFeed())
                assert len(ims) == len(p["keys"]) and all(im.size == (48, 48) for im in ims.values())


def test_a_users_setup_fits_another_deck_and_loses_no_key():
    mine = setups.clean(setups.fizgig(8, 4))
    for grid in ((5, 3), (3, 2), (9, 5)):
        s = setups.fit(mine, *grid)
        assert setups.problems(s) == []
        for p in mine["pages"]:
            want = sorted(e["do"] for e in p["keys"].values() if e["do"] != "home")
            pages = [q for q in s["pages"] if q["id"] == p["id"] or q["id"].startswith(p["id"] + "-")]
            have = [e["do"] for q in pages for e in q["keys"].values() if e["do"] != "home"]
            for do in set(want):
                assert have.count(do) >= want.count(do), (grid, p["id"], do)


@pytest.mark.parametrize("bad, words", [
    ([], "isn't a deck setup"), ({"grid": [5]}, "grid"), ({"grid": [5, 3]}, "no pages"),
    ({"grid": [5, 3], "pages": [{"id": "../x", "keys": {}}]}, "needs an id"),
    ({"grid": [5, 3], "pages": [{"id": "a", "keys": {}}, {"id": "a", "keys": {}}]}, "two pages"),
    ({"grid": [5, 3], "pages": [{"id": "a", "keys": {"x": {"do": "stop"}}}]}, "column,row"),
    (_one({"do": "format_disk"}), "no action called"), (_one({"do": "tab", "to": "nowhere"}), "no tab called"),
    (_one({"do": "page", "to": "nowhere"}), "no page"), (_one({"do": "stop", "icon": "skull"}), "no icon"),
    (_one({"do": "stop", "colour": "blurple"}), "isn't a colour")])
def test_a_setup_with_a_mistake_says_what_it_is(bad, words):
    assert words in setups.problems(bad)[0]


def test_a_missing_or_broken_file_gives_fizgigs_own_and_says_why(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "odd.json").write_text(json.dumps(_one({"do": "nonsense"})), encoding="utf-8")
    own = setups.fizgig(5, 3)
    for key, words in (("broken", "can't be read"), ("gone", "isn't there any more")):
        s, why = setups.get(key, 5, 3, str(tmp_path))
        assert s == own and words in why
    s, why = setups.get("odd", 5, 3, str(tmp_path))          # one bad key: the rest still works, and it is named
    assert s["pages"][0]["keys"]["0,0"]["do"] == "nonsense" and "no action called" in why
    c, dev, _f = _deck(s)
    c.tick(0)
    assert len(dev.drawn) == 15


# ---- actions -------------------------------------------------------------------------------------------------------------
def test_every_action_has_what_the_editor_shows_and_draws_with_anything_missing():
    class Nothing(FakeFeed):
        run = lambda self: {"state": None, "running": False, "progress": None, "output_dir": None}
        gpu = lambda self: {}
        queue = lambda self: 0
        previews = lambda self, r, force=False: []
        studio_state = lambda self: {}
        studio_status = lambda self: {}
        studio_image = lambda self, which: ""
    for feed in (FakeFeed(), FakeFeed(False), Nothing()):
        c, _dev, _f = _deck(feed=feed, dials=4)
        r = feed.run()
        for key, a in K.ACTIONS.items():
            assert a.group in K.GROUPS and a.icon in K.ICONS and a.hint and a.label, key
            made = K.build(c, 0, r, {"do": key})
            assert made.sig[0] != "bad", (key, made.sig)
            assert made.draw().size == (48, 48), key
        for key, a in K.DIALS.items():
            assert K.build_dial(c, r, {"do": key}) is not None and a.hint, key


def test_stop_reset_and_save_need_a_hold_whatever_the_setup_says(clock):
    for do in ("stop", "studio_reset", "studio_save"):
        assert K.ACTIONS[do].holds
        made = K.build(_deck()[0], 0, FakeFeed().run(), {"do": do, "hold": False, "label": "Tap me"})
        assert made.press is None and made.tap is None and made.hold_s >= 1.0, do
    c, dev, feed = _deck(_one({"do": "stop", "hold": False}))
    _press(c, dev, 0, clock, held=0.6)
    assert feed.did == []
    _press(c, dev, 0, clock, held=K.HOLD_STOP_S + .05)
    assert feed.did == ["stop"]


def test_a_key_can_be_made_to_need_a_hold(clock):
    c, dev, feed = _deck(_one({"do": "pause", "hold": True}))
    _press(c, dev, 0, clock)
    assert feed.did == []
    _press(c, dev, 0, clock, held=K.HOLD_S + .05)
    assert feed.did == ["pause"]


# ---- a deck ----------------------------------------------------------------------------------------------------------------
def test_a_deck_draws_its_page_acts_once_and_draws_only_what_changed(clock):
    c, dev, feed = _deck()
    c.tick(0)
    assert len(dev.drawn) == 15
    dev.drawn.clear()
    c.tick(0)
    assert dev.drawn == {}
    _press(c, dev, 5, clock)                                # Home's Training key: the tab, and the deck's page for it
    assert feed.did == ["tab:training"] and c.page == "training"
    _press(c, dev, 6, clock)
    assert feed.did == ["tab:training", "pause"]


def test_an_edit_to_the_setup_shows_while_the_deck_runs(clock):
    now = [_one({"do": "clock"})]
    dev = FakeDeck()
    c = DeckController(dev, lambda *_a: (now[0], ""), feed=FakeFeed(), follow=False, hello=False)
    c.tick(0)
    dev.drawn.clear()
    now[0] = _one({"do": "stop"})
    clock[0] += 1.1
    c.tick(0)
    assert 0 in dev.drawn and c.keys()[0].hold


def test_the_editor_shows_its_page_on_the_deck_and_a_press_picks_a_key(clock):
    c, dev, feed = _deck()
    assert c.editing("training", 7) == [0, -1]
    c.tick(0)
    assert c.page == "training"
    _press(c, dev, 7, clock, held=2.0)                      # Stop, held: it only picks the key in the editor
    assert feed.did == [] and c.editing("training", 7) == [1, 7]
    clock[0] += deck_mod.EDIT_FOR_S + .1                    # the editor closed: the key works again
    c.tick(0)
    _press(c, dev, 7, clock, held=2.0)
    assert feed.did == ["stop"]


def test_the_first_press_on_a_dimmed_deck_only_wakes_it(clock):
    c, dev, feed = _deck(_one({"do": "pause"}), feed=FakeFeed())
    c.sleep()
    assert dev.light == deck_mod.DIM_LEVEL
    _press(c, dev, 0, clock)
    assert feed.did == [] and dev.light == 70
    _press(c, dev, 0, clock)
    assert feed.did == ["pause"]


def test_a_held_picture_fills_a_deck_of_any_size(clock):
    for grid in GRIDS:
        c, dev, _f = _deck(cols=grid[0], rows=grid[1])
        k = next((k for k, s in c.keys().items() if s.wall and not s.hold), None)
        if k is None:
            continue
        dev.queue.append(Event(KEY, id=k, down=True))
        c.tick(0)
        clock[0] += .5
        dev.drawn.clear()
        c.tick(0)
        assert c._view and len(dev.drawn) == dev.grid.count and k not in c._view["controls"], grid
        dev.queue.append(Event(KEY, id=k, down=False))
        c.tick(0)
        assert c._view is None


def test_dials_turn_studios_sliders_and_the_brightness(clock):
    s = _one({"do": "status"}, dials=[{"do": "slider", "n": 2}, {"do": "brightness"}])
    c, dev, feed = _deck(s, dials=4)
    dev.queue.append(Event(DIAL, id=0, steps=3))
    c.tick(0)
    assert [x["op"] for x in feed.sent] == ["nudge"] and abs(feed.sent[0]["delta"] - 3 * K.STEP) < 1e-6
    dev.queue += [Event(DIAL, id=1, steps=-1), Event(DIAL, id=3, steps=1)]      # the last one has nothing on it
    c.tick(0)
    assert dev.light < 70


# ---- status screens ----------------------------------------------------------------------------------------------------------
def _panel(name="status_wide", running=True, w=800, h=450):
    dev, feed = FakeScreen(w, h), FakeFeed(running)
    return Panel(dev, layouts.built_in()[name], feed), dev, feed


def _touch(p, dev, name, phase):
    x, y = next((x + w // 2, y + h // 2) for c, x, y, w, h in p.rects if name in (c.get("do"), c.get("control")))
    dev.queue.append(Event(TOUCH, surface=0, x=x, y=y, phase=phase, down=phase != "up"))
    p.tick(0)


def test_built_in_layouts_are_valid_and_stay_on_the_screen():
    lays = layouts.built_in()
    assert {"status_wide", "status_tall", "studio_wide", "previews_wide"} <= set(lays)
    for stem, lay in lays.items():
        assert layouts.problems(lay) == [], stem
        for w, h in ((1024, 600), (2560, 1440), (600, 1024)):
            assert all(x >= 0 and y >= 0 and rw > 0 and rh > 0 and x + rw <= w and y + rh <= h
                       for _c, x, y, rw, rh in layouts.rects(lay, w, h))
        dev = FakeScreen(640, 360)
        Panel(dev, lay, FakeFeed()).tick(0)
        assert dev.frames == 1
    assert layouts.shape_default(1920, 1080) == "status_wide" and layouts.shape_default(1080, 1920) == "status_tall"


def test_a_bad_layout_is_named_not_used(tmp_path):
    def why(*items, grid=(4, 2)):
        return (layouts.problems({"grid": list(grid), "controls": list(items)}) or [""])[0]
    assert why({"control": "preview", "at": [0, 0, 2, 2]}, {"do": "stop", "at": [2, 0, 1, 1]}) == ""
    assert "grid" in why(grid=(0, 2))
    assert "no control" in why({"control": "nuke", "at": [0, 0, 1, 1]})
    assert "no action" in why({"do": "home", "at": [0, 0, 1, 1]})                  # a deck's pages: not on a screen
    assert "doesn't fit" in why({"control": "preview", "at": [3, 0, 2, 1]})
    assert "overlaps" in why({"control": "preview", "at": [0, 0, 2, 2]}, {"control": "loss", "at": [1, 1, 2, 1]})
    (tmp_path / "bad.json").write_text(json.dumps({"name": "Bad", "grid": [2, 2], "controls": [
        {"control": "nuke", "at": [0, 0, 1, 1]}]}), encoding="utf-8")
    lay, words = layouts.get("bad", 800, 450, str(tmp_path))
    assert lay == layouts.built_in()["status_wide"] and "no control" in words


def test_a_screens_tap_fires_once_and_it_draws_only_what_changed(clock):
    p, dev, feed = _panel()
    p.tick(0)
    n = dev.frames
    p.tick(0)
    assert dev.frames == n
    _touch(p, dev, "pause", "down")
    _touch(p, dev, "pause", "up")
    assert feed.did == ["pause"]
    _touch(p, dev, "pause", "down")                         # pressed here, let go somewhere else
    _touch(p, dev, "save_now", "up")
    assert feed.did == ["pause"]


def test_a_screens_stop_needs_its_hold(clock):
    p, dev, feed = _panel()
    _touch(p, dev, "stop", "down")
    clock[0] += 0.4
    _touch(p, dev, "stop", "up")
    assert feed.did == []
    _touch(p, dev, "stop", "down")
    clock[0] += K.HOLD_STOP_S + 0.05
    p.tick(0)
    p.tick(0)
    _touch(p, dev, "stop", "up")
    assert feed.did == ["stop"]


def test_a_finger_drags_a_studio_slider_on_a_screen(clock):
    p, dev, feed = _panel("studio_wide", w=1280, h=720)
    p.tick(0)
    i = next(i for i, r in enumerate(p.rects) if r[0].get("control") == "studio_sliders")
    _c, x, y, w, h = p.rects[i]
    for phase, at in (("down", .5), ("move", .8), ("up", .8)):
        dev.queue.append(Event(TOUCH, surface=0, x=x + int(w * at), y=y + h // 3, phase=phase, down=phase != "up"))
        p.tick(0)
    assert feed.sent and all(c["op"] == "set" and -3 <= c["value"] <= 3 for c in feed.sent)


def test_every_card_draws_at_any_size():
    p, _dev, feed = _panel()
    p.ctx.run = feed.run()
    for name, c in CONTROLS.items():
        assert c.label and c.hint, name
        for w, h in ((90, 60), (300, 300), (1200, 400)):
            assert c.draw(w, h, p.ctx).size == (w, h), name


# ---- switched on: the manager, with drivers of one's own ------------------------------------------------------------------
@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A manager with two decks and a screen plugged in, and folders of its own."""
    monkeypatch.setattr(man, "folder", lambda what: str(tmp_path / what))
    monkeypatch.setattr(hardware, "folder", lambda what: str(tmp_path / what))
    opened = {}

    class Fake(Driver):
        key, label, why, there = "fake", "Fake", "", ["a", "b", "tv"]

        def busy(self):
            return self.why

        def find(self):
            return [{"id": i, "name": i, **({"width": 320, "height": 180} if i == "tv" else {"cols": 3, "rows": 2, "px": 48})}
                    for i in self.there]

        def open(self, info):
            opened[info["id"]] = FakeScreen(320, 180) if info["id"] == "tv" else FakeDeck(3, 2)
            return opened[info["id"]]
    drv = Fake()
    monkeypatch.setattr(hal, "DRIVERS", {"fake": drv})
    monkeypatch.setattr(hal, "_scanned", [True])
    monkeypatch.setattr(man, "FEED", FakeFeed())
    m = man.Manager()
    m.settings = man.Settings(str(tmp_path / "hardware.json"))
    monkeypatch.setattr(m, "start", lambda: None)            # checked by hand here, not by its thread
    monkeypatch.setattr(hardware, "MANAGER", m)
    yield m, drv, opened, tmp_path
    for r in list(m.running.values()):
        r.stop()


def _until(ok, secs=8.0):
    t0 = time.monotonic()
    while not ok():
        assert time.monotonic() - t0 < secs, "it took too long"
        time.sleep(.02)


def test_two_decks_and_a_screen_run_together_and_let_go(desk):
    m, drv, opened, _tmp = desk
    assert [hal.kind_of(i) for _k, _d, i in hal.find_all()] == [DECK, DECK, STATUS]
    for what, key in (("decks", "fake:a"), ("decks", "fake:b"), ("screens", "fake:tv")):
        m.set(what, key, on=True)
    m.check()
    _until(lambda: len(opened) == 3 and all(m.status(k, True) == "Connected" for k in m.running))
    _until(lambda: opened["a"].drawn and opened["b"].drawn and opened["tv"].frames)
    m.set("decks", "fake:a", on=False)
    m.check()
    assert set(m.running) == {"fake:b", "fake:tv"} and opened["a"].gone == ["reset", "close"]
    drv.why = "Its own app is running"                      # the maker's app opens: hands off, no reset over its keys
    m.check()
    assert not m.running and opened["b"].gone == ["close"] and m.status("fake:b", True) == drv.why
    drv.why, drv.there = "", ["b"]
    m.check()
    assert set(m.running) == {"fake:b"} and m.status("fake:tv", True) == "Not connected"


def test_your_own_driver_is_found_and_a_broken_one_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(hal, "DRIVERS", {})
    monkeypatch.setattr(hal, "ERRORS", {})
    (tmp_path / "mine.py").write_text(
        "from fizgig.hal.device import Driver, register\n@register\nclass M(Driver):\n    key = 'mine'\n"
        "    def find(self):\n        return [{'id': '1', 'name': 'Mine', 'cols': 2, 'rows': 2, 'px': 40}]\n", encoding="utf-8")
    (tmp_path / "broken.py").write_text("raise ValueError('oops')", encoding="utf-8")
    hal.load_user_drivers(str(tmp_path))
    assert list(hal.DRIVERS) == ["mine"] and "oops" in hal.ERRORS["broken.py"]


# ---- the editors' API ---------------------------------------------------------------------------------------------------------
def test_saving_makes_a_file_of_its_own_and_never_leaves_the_folder(desk):
    m, _drv, _opened, tmp = desk
    post = lambda path, **b: hardware.post("/api/hardware/" + path, b)
    s = {**setups.fizgig(3, 2), "name": "../../My: Deck!", "extra": "x" * 50}
    d, code = post("save", what="deck", key="", data=s)     # an edit of Fizgig's own is a copy
    assert code == 200 and d["key"] == "my_deck" and os.listdir(tmp / "deck") == ["my_deck.json"]
    assert "extra" not in json.loads((tmp / "deck" / "my_deck.json").read_text(encoding="utf-8"))
    assert post("save", what="deck", key="", data=s)[0]["key"] == "my_deck_2"
    for key in ("../my_deck", "..\\my_deck", str(tmp / "deck" / "my_deck"), "gone"):
        assert post("save", what="deck", key=key, data=s)[1] == 400
        assert post("delete", what="deck", key=key)[1] == 400
    assert post("save", what="deck", key="", data={"pages": []})[1] == 400
    assert post("save", what="screen", key="", data={"grid": [2, 2], "controls": [{"control": "nuke", "at": [0, 0, 1, 1]}]})[1] == 400
    m.set("decks", "fake:a", setup="my_deck")
    assert post("delete", what="deck", key="my_deck")[1] == 200
    assert m.settings.get("decks", "fake:a")["setup"] == "" and os.listdir(tmp / "deck") == ["my_deck_2.json"]


def test_the_editors_get_everything_they_draw(desk):
    cat = hardware.get("/api/hardware/catalogue", {})[0]
    assert {a["key"] for a in cat["actions"]} == set(K.ACTIONS) and {c["key"] for c in cat["cards"]} == set(CONTROLS)
    json.dumps(cat)
    st = hardware.get("/api/hardware", {"fresh": ["1"]})[0]
    assert [d["key"] for d in st["decks"]] == ["fake:a", "fake:b"] and st["screens"][0]["width"] == 320
    json.dumps(st)
    d = hardware.post("/api/hardware/draw", {"what": "deck", "setup": setups.fizgig(3, 2), "page": "home", "cols": 3, "rows": 2})[0]
    assert len(d["keys"]) == 6
    d = hardware.post("/api/hardware/draw", {"what": "screen", "layout": layouts.built_in()["status_wide"], "width": 640, "height": 360})[0]
    assert len(d["items"]) == len(layouts.built_in()["status_wide"]["controls"])


# ---- decks in a browser ------------------------------------------------------------------------------------------------------------
def test_try_it_never_does_anything_real(desk, monkeypatch):
    real = FakeFeed()
    monkeypatch.setattr("fizgig.hal.feed.FEED", real)
    sid = hardware.post("/api/hardware/web", {"op": "open", "try": True, "cols": 5, "rows": 3, "setup": setups.clean(_one({"do": "pause"}))})[0]["sid"]
    try:
        dev, ctl, _at = man.WEB.get(sid)
        assert type(ctl.feed) is DemoFeed and not ctl.follow
        _until(lambda: hardware.get("/api/hardware/web", {"sid": [sid], "v": ["0"]})[0]["keys"])
        for down in (True, False):
            hardware.post("/api/hardware/web", {"op": "press", "sid": sid, "k": 0, "down": down})
        _until(lambda: 0 in ctl._msg)                       # it says what the real one would
        assert real.did == [] and man.FEED.did == []
    finally:
        hardware.post("/api/hardware/web", {"op": "close", "sid": sid})
    assert hardware.get("/api/hardware/web", {"sid": [sid]})[1] == 410


def test_a_phone_whose_let_go_is_lost_never_holds_stop(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(man.time, "monotonic", lambda: now[0])
    dev = man.WebDeck(5, 3, 48)
    dev.press(0, True)
    dev.press(0, True)
    assert dev.poll(0) == [Event(KEY, id=0, down=True)]
    for _ in range(10):                                     # still held: the page keeps saying so
        now[0] += .2
        dev.held(0)
        assert dev.poll(0) == []
    now[0] += dev.HELD_S + .01                              # not a word: let go, well before Stop's hold is up
    assert dev.poll(0) == [Event(KEY, id=0, down=False)] and dev.HELD_S < K.HOLD_STOP_S
    dev.held(0)
    dev.press(0, False)                                     # the late ones change nothing
    assert dev.poll(0) == []


# ---- the Stream Deck's packets -----------------------------------------------------------------------------------------------------
class FakeHid:
    def __init__(self):
        self.written, self.features, self.reads = [], [], []

    def open_path(self, p):
        pass

    def write(self, data):
        self.written.append(bytes(data))

    def send_feature_report(self, data):
        self.features.append(bytes(data))

    def read(self, size, timeout_ms):
        return self.reads.pop(0) if self.reads else []

    def close(self):
        pass


def _stream_deck(monkeypatch, pid):
    from fizgig.hal.drivers import streamdeck as sd
    raw = FakeHid()
    module = type("hid", (), {"device": staticmethod(lambda: raw), "enumerate": staticmethod(
        lambda vendor: [{"path": b"x", "product_id": pid, "serial_number": "S1"}])})
    monkeypatch.setattr(sd, "hid_module", lambda: module)
    drv = sd.StreamDeckDriver()
    return drv.open(drv.find()[0]), raw, sd


@pytest.mark.parametrize("pid", [0x006D, 0x0080, 0x006C, 0x0084, 0x009A, 0x0063])
def test_every_stream_deck_draws_and_reads_its_keys(monkeypatch, pid):
    from PIL import Image
    dev, raw, sd = _stream_deck(monkeypatch, pid)
    _name, cols, rows, px, kind = sd.MODELS[pid]
    assert (dev.grid.cols, dev.grid.rows, dev.grid.px) == (cols, rows, px)
    dev.draw(1, Image.effect_noise((px, px), 90).convert("RGB"))
    assert raw.written and all(len(p) == 1024 for p in raw.written)
    head = 16 if kind == "mini" else 8
    if kind == "mini":
        assert all(p[:2] == b"\x02\x01" and p[5] == 2 for p in raw.written) and raw.written[0][head:head + 2] == b"BM"
        last = [p[4] for p in raw.written]
    else:
        assert all(p[:3] == b"\x02\x07\x01" for p in raw.written) and raw.written[0][head:head + 2] == b"\xff\xd8"
        assert [p[6] | p[7] << 8 for p in raw.written] == list(range(len(raw.written)))
        last = [p[3] for p in raw.written]
    assert last == [0] * (len(last) - 1) + [1]              # only the final packet says it is
    keys = [0] * (cols * rows)
    keys[3 % len(keys)] = 1
    lead = [1] if kind == "mini" else [1, 0, len(keys), 0]
    raw.reads += [lead + keys, lead + [0] * len(keys)]
    k = 3 % len(keys)
    assert dev.poll(0) == [Event(KEY, id=k, down=True)] and dev.poll(0) == [Event(KEY, id=k, down=False)]
    dev.brightness(50)
    dev.reset()
    assert [len(f) for f in raw.features] == [17 if kind == "mini" else 32] * 2


def test_the_stream_deck_plus_has_its_dials_and_strip(monkeypatch):
    from PIL import Image
    dev, raw, sd = _stream_deck(monkeypatch, 0x0084)
    raw.reads += [[1, 3, 5, 0, 1, 2, 0, 0, 255, 0], [1, 3, 5, 0, 0, 0, 1, 0, 0, 0], [1, 2, 14, 0, 1, 0, 0x2C, 1, 20, 0, 0, 0]]
    assert dev.poll(0) == [Event(DIAL, id=0, steps=2), Event(DIAL, id=3, steps=-1)]
    assert dev.poll(0) == [Event(DIAL, id=1, down=True)]
    tap = dev.poll(0)
    assert [(e.kind, e.x, e.y, e.phase) for e in tap] == [(TOUCH, 300, 20, "down"), (TOUCH, 300, 20, "up")]
    dev.draw(sd.STRIP, Image.new("RGB", (800, 100)))
    assert raw.written[0][:2] == b"\x02\x0c" and raw.written[0][6:10] == bytes([0x20, 3, 100, 0])
    c = DeckController(dev, lambda cols, rows: (setups.fizgig(cols, rows), ""), feed=FakeFeed(), follow=False, hello=False)
    raw.written.clear()
    c.tick(0)
    assert any(p[:2] == b"\x02\x0c" for p in raw.written) and c.dial_count == 4


# ---- found by going over it all again (24 Dec 2026) ---------------------------------------------------------------------
def _at(c, do, **kw):
    return next(k for k, e in c._keymap[c.page].items() if e["do"] == do and all(e.get(a) == b for a, b in kw.items()))


def test_a_held_key_never_becomes_the_key_that_took_its_place(clock):
    """Another key changes the page, or the editor opens, under a held finger: what is there now isn't pressed or held."""
    c, dev, feed = _deck()
    c.go_page("training")
    stop = _at(c, "stop")
    c.go_page("home")
    dev.queue.append(Event(KEY, id=stop, down=True))
    c.tick(0)
    c.go_page("training")
    clock[0] += 3
    c.tick(0)
    dev.queue.append(Event(KEY, id=stop, down=False))
    c.tick(0)
    assert feed.did == []
    dev.queue.append(Event(KEY, id=stop, down=True))
    c.tick(0)
    c.editing("training", -1)                                   # half way through a hold on Stop itself
    clock[0] += 3
    c.tick(0)
    assert feed.did == []
    c._edit = None
    dev.queue.append(Event(KEY, id=stop, down=False))
    c.tick(0)
    _press(c, dev, stop, clock, held=2)                         # and Stop still works after all that
    assert feed.did == ["stop"]


def test_letting_go_of_a_dial_does_nothing(clock):
    s = {**_one({"do": "status"}), "grid": [4, 2]}
    s["pages"][0]["dials"] = [{"do": "brightness"}]
    c, dev, _f = _deck(s, cols=4, rows=2, dials=1)
    c.tick(0)
    dev.queue.append(Event(DIAL, id=0, down=True))
    c.tick(0)
    dimmed = dev.light
    dev.queue.append(Event(DIAL, id=0, down=False))
    c.tick(0)
    assert dev.light == dimmed == deck_mod.DIM_LEVEL


def test_sliding_off_stop_on_a_screen_cancels_it(clock):
    dev, feed = FakeScreen(1600, 900), FakeFeed()
    p = Panel(dev, layouts.get("status_wide", 1600, 900)[0], feed)
    _c, x, y, w, h = next(r for r in p.rects if r[0].get("do") == "stop")
    dev.queue.append(Event(TOUCH, surface=0, x=x + w // 2, y=y + h // 2, phase="down", down=True))
    p.tick(0)
    clock[0] += .5
    dev.queue.append(Event(TOUCH, surface=0, x=x + w // 2 + 2, y=y + h // 2, phase="move", down=True))
    p.tick(0)
    assert p._down is not None                                  # a finger that wobbles on the key still holds it
    dev.queue.append(Event(TOUCH, surface=0, x=2, y=2, phase="move", down=True))
    p.tick(0)
    clock[0] += 3
    p.tick(0)
    assert feed.did == []


@pytest.mark.parametrize("frm,to", [((4, 2), (3, 2)), ((8, 4), (3, 2)), ((3, 2), (2, 2)), ((5, 3), (2, 2))])
def test_a_setup_that_has_more_pages_already_can_be_refitted_and_saved(frm, to):
    s = setups.fizgig(*frm)
    out = setups.fit(s, *to)
    ids = [p["id"] for p in out["pages"]]
    assert len(set(ids)) == len(ids) and setups.problems(out) == []
    led = {e["to"] for p in out["pages"] for e in p["keys"].values() if e["do"] == "page"} | {"home"}
    led |= {p["id"] for p in out["pages"] if p.get("tab")}      # Fizgig's tab opens these
    assert set(ids) <= led
    do = lambda x: {(e["do"], e.get("n"), e.get("to")) for p in x["pages"] for e in p["keys"].values() if e["do"] != "page"}
    assert do(s) <= do(out)


@pytest.mark.parametrize("entry", [{"do": "pause", "label": 7}, {"do": "clock", "label": "Two\nlines"}, {"do": ["stop"]},
                                   {"do": "tab", "to": ["x"]}, {"do": "page", "to": ["x"]}, {"do": "pause", "icon": ["x"]},
                                   {"do": "pause", "colour": 5}, {"do": "prompt", "n": "many"}])
def test_a_wrong_kind_of_value_in_a_file_costs_one_key_at_most(entry, clock):
    raw = _one(entry)
    raw["pages"][0]["keys"]["1,0"] = {"do": "stop"}
    setups.problems(raw)
    c, dev, feed = _deck(setups.clean(raw))
    c.tick(0)
    _press(c, dev, 1, clock, held=2)
    assert feed.did == ["stop"] and len(dev.drawn) == 15
    lay = {"name": "x", "grid": [4, 2], "controls": [{**entry, "at": [0, 0, 1, 1]}, {"control": "title", "title": "A\nB", "at": [1, 0, 2, 1]}]}
    if not layouts.problems(lay):
        Panel(FakeScreen(), layouts.clean(lay), FakeFeed()).tick(0)


def test_a_decks_file_is_not_a_screens_layout():
    assert "no controls" in layouts.problems({"name": "x", "grid": [5, 3], "pages": []})[0]
    assert layouts.problems({"name": "x", "grid": [16, 9], "controls": []}) == []      # a cleared screen is one


def test_a_device_that_cant_be_opened_says_why_until_it_can(tmp_path, monkeypatch):
    class Held(Driver):
        key = "held"

        def find(self):
            return [{"id": "1", "name": "d", "cols": 5, "rows": 3, "px": 48}]

        def open(self, info):
            raise RuntimeError("another program has it")
    monkeypatch.setattr(hal, "_scanned", [True])
    monkeypatch.setattr(hal, "DRIVERS", {"held": Held()})
    m = man.Manager()
    m.settings = man.Settings(str(tmp_path / "hardware.json"))
    m.settings.set("decks", "held:1", on=True)
    m.check()
    said = []
    for _ in range(6):
        time.sleep(.03)
        m.check()
        said.append(m.status("held:1", True))
    assert set(said) == {"Another program has it"}


def test_settings_are_read_whole_while_they_are_written(tmp_path):
    import threading
    s = man.Settings(str(tmp_path / "hardware.json"))
    s.set("decks", "a", on=True)
    bad, stop = [], threading.Event()

    def look():
        while not stop.is_set():
            if not s.get("decks", "a")["on"]:
                bad.append(1)
    ts = [threading.Thread(target=look) for _ in range(3)]
    [t.start() for t in ts]
    try:
        for n in range(150):
            s.set("decks", "a", brightness=n)
    finally:
        stop.set()
        [t.join() for t in ts]
    assert not bad


def test_only_a_deck_switched_on_here_is_reset_when_the_window_closes(tmp_path, monkeypatch):
    reset = []

    class Two(Driver):
        key = "two"

        def find(self):
            return [{"id": i, "name": i, "cols": 5, "rows": 3, "px": 48} for i in ("on", "off")]

        def open(self, info):
            d = FakeDeck()
            d.reset = lambda: reset.append(info["id"])
            return d
    monkeypatch.setattr(hal, "_scanned", [True])
    monkeypatch.setattr(hal, "DRIVERS", {"two": Two()})
    s = man.Settings(str(tmp_path / "hardware.json"))
    man.reset_decks(s)
    assert reset == []
    s.set("decks", "two:on", on=True)
    man.reset_decks(s)
    assert reset == ["on"]


@pytest.fixture
def srv(monkeypatch):
    from fizgig.web import server
    monkeypatch.setattr(server, "_run", {**server._run, "proc": None, "state": "idle", "lora": "", "output_dir": "", "pause": False})
    monkeypatch.setattr(server, "_deck_studio", {"cmds": [], "next": 0, "taken": 0, "state": {}, "at": 0.0})
    monkeypatch.setattr(server, "_page_tab", {"tab": "", "at": 0.0})
    monkeypatch.setattr(server, "_deck_tab", {"tab": "", "at": 0.0})
    monkeypatch.setattr(server, "load_state", lambda: {})
    return server


def test_the_previews_are_the_runs_own(tmp_path, srv, monkeypatch):
    """Every LoRA's previews go in the same folder; a LoRA's name can hold another's."""
    from fizgig.hal.feed import Feed
    (tmp_path / "sample").mkdir()
    n = 0
    for name, epoch, prompts in (("old", 2, 8), ("new_e000009_00", 1, 1), ("new", 1, 3), ("new", 2, 3)):
        for p in range(prompts):
            f = tmp_path / "sample" / f"{name}_e{epoch:06d}_{p:02d}_1_2.png"
            f.write_bytes(b"")
            n += 1
            os.utime(f, (1e9 + n, 1e9 + n))
    f, r = Feed(), {"output_dir": str(tmp_path), "lora": "new"}
    assert sorted(f.prompts(r)) == ["00", "01", "02"]
    assert [os.path.basename(p)[:12] for p in f.history(r, "00")] == ["new_e000001_", "new_e000002_"]
    assert f.newest_preview({**r, "lora": "clips"}) == ""       # a run with no pictures shows no other run's
    # nothing has run since Fizgig started: the last run's
    monkeypatch.setattr(srv, "load_state", lambda: {"last_run": {"values": {"LORA_NAME": "old", "LORA_OUTPUT_DIR": str(tmp_path)}}})
    assert len(Feed().prompts({"output_dir": "", "lora": ""})) == 8


def test_a_pause_asked_for_shows_until_it_happens(srv):
    from fizgig.hal.feed import Feed

    class Live:
        def poll(self):
            return None
    srv._run.update(proc=Live(), state="running", pause=False)
    f = Feed()
    assert f.run()["state"] == "running"
    srv._run["pause"] = True
    assert f.run()["state"] == "pausing"
    srv._run.update(proc=None, state="paused")
    assert f.run()["state"] == "paused"


def test_studios_keys_are_live_only_with_the_model_loaded_and_open_studio_when_pressed(srv, monkeypatch):
    from fizgig.hal.feed import Feed
    f = Feed()
    srv._deck_studio["state"] = {"ready": True, "zones": [], "blocks": [{"id": "a"}]}
    monkeypatch.setitem(srv.studio._S, "state", "ready")
    assert f.studio_state()["ready"]
    monkeypatch.setitem(srv.studio._S, "state", "idle")         # the model unloaded after Studio's page last reported
    assert not f.studio_state()["ready"] and f.studio_state()["blocks"]
    srv._page_tab["tab"] = "studio"
    f.studio_send(op="undo")
    assert srv._deck_tab["tab"] == ""
    srv._page_tab["tab"] = "training"
    f.studio_send(op="undo")
    assert srv._deck_tab["tab"] == "studio" and len(srv._deck_studio["cmds"]) == 2


def test_a_phones_deck_opens_on_the_page_for_the_tab_fizgig_is_on(srv, monkeypatch):
    srv._page_tab["tab"] = "studio"
    sid = hardware._open_web({"cols": 5, "rows": 3, "px": 60, "key": "", "follow": True})["sid"]
    try:
        assert man.WEB.get(sid)[1].page == "studio"
    finally:
        man.WEB.shut(sid)


def test_the_studio_card_shows_every_block():
    """A model with more blocks than fit: a tap on a name shows the next ones, and a drag still moves the one under it."""
    class Many(FakeFeed):
        def studio_state(self):
            ids = [f"b{i}" for i in range(40)]
            return {**super().studio_state(), "blocks": [{"id": i, "label": i, "color": ""} for i in ids], "primary": ids,
                    "vals": {i: [True, 1.0, False, 1.0] for i in ids}}
    feed, dev = Many(), FakeScreen(1600, 900)
    p = Panel(dev, layouts.get("studio_wide", 1600, 900)[0], feed)
    p.ctx.st["mode"] = "blocks"
    card, (_c, x, y, w, h) = CONTROLS["studio_sliders"], next(r for r in p.rects if r[0].get("control") == "studio_sliders")
    seen, tops = set(), []
    for _ in range(3):
        rows = card._rows(p.ctx)
        seen |= {t[3][0] for t in rows}
        p.tick(0)
        feed.sent.clear()
        for ph in ("down", "up"):                               # the first slider of these
            dev.queue.append(Event(TOUCH, surface=0, x=x + int(w * .7), y=y + 8, phase=ph, down=ph == "down"))
        p.tick(0)
        assert feed.sent and feed.sent[0]["block"] == rows[0][3][0]
        tops.append(rows[0][3][0])
        for ph in ("down", "up"):                               # its name
            dev.queue.append(Event(TOUCH, surface=0, x=x + int(w * .1), y=y + 8, phase=ph, down=ph == "down"))
        p.tick(0)
    assert len(seen) == 40 and tops == ["b0", "b16", "b32"] and card._rows(p.ctx)[0][3][0] == "b0"


@pytest.mark.skipif(os.name != "nt", reason="a monitor as a device is Windows only")
def test_a_monitor_that_goes_away_or_changes_ends_its_window(monkeypatch):
    from fizgig.hal.drivers import screen
    info = {"id": "D9", "name": "s", "x": 0, "y": 0, "width": 800, "height": 480}
    now = [[dict(info)]]
    monkeypatch.setattr(screen, "_monitors", lambda: now[0])
    monkeypatch.setattr(screen.ScreenDevice, "_window", lambda self: (setattr(self, "_hwnd", 1), self._ready.set()))
    d = screen.ScreenDevice(info)
    d._looked -= 5
    assert d.poll(0) == []
    for gone in ([], [{**info, "width": 1024}]):
        now[0] = gone
        d._looked -= 5
        with pytest.raises(RuntimeError):
            d.poll(0)


def test_the_guides_example_driver_works_as_written(tmp_path, monkeypatch):
    """docs/HARDWARE_LAYER.md: its example is found, runs, and waits in poll() (it once kept a core busy)."""
    import re
    guide = open(os.path.join(os.path.dirname(__file__), "..", "docs", "HARDWARE_LAYER.md"), encoding="utf-8").read()
    code = next(c for c in re.findall(r"```python\n(.*?)```", guide, re.S) if "class MyDeckDriver" in c)
    monkeypatch.setattr(hal, "DRIVERS", {})
    ns = {}
    exec(code, ns)
    drv = hal.DRIVERS["mydeck"]
    dev = drv.open(drv.find()[0])
    t = time.monotonic()
    assert dev.poll(60) == [] and time.monotonic() - t > .04
    c = DeckController(dev, lambda a, b: (setups.fizgig(a, b), ""), feed=FakeFeed(), follow=False, hello=False)
    c.tick(0)
    assert c.grid.count == 12 and c.dial_count == 2
