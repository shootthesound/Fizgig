"""The decks and status screens this computer runs: which are on, with which setup, kept in user_data/hardware.json; a
thread for each one that is switched on and plugged in, started again when it comes back. Also the decks drawn in a
browser: the editor's Try it, and a phone or tablet used as a deck (/deck)."""
import base64
import io
import json
import queue
import threading
import time

from fizgig.hal import device as hal, layouts, setups
from fizgig.hal.device import DECK, DIAL, KEY, STATUS, Device, Event, Input, KeyGrid, Surface
from fizgig.hal.feed import FEED

DEFAULT_DECK = {"on": False, "setup": "", "brightness": 70, "dim": 10}
DEFAULT_SCREEN = {"on": False, "layout": ""}


def folder(what):
    from fizgig import user_data
    return user_data.user_file({"deck": "hal_decks", "screen": "hal_layouts"}[what])


class Settings:
    """user_data/hardware.json: {"decks": {device key: {...}}, "screens": {...}}."""

    def __init__(self, path=None):
        self._path, self._lock = path, threading.RLock()

    @property
    def path(self):
        if self._path is None:
            from fizgig import user_data
            self._path = user_data.user_file("hardware.json")
        return self._path

    def read(self):
        try:
            with self._lock, open(self.path, encoding="utf-8") as f:      # Windows can't replace a file being read
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def get(self, what, key):
        base = DEFAULT_DECK if what == "decks" else DEFAULT_SCREEN
        return {**base, **((self.read().get(what) or {}).get(key) or {})}

    def set(self, what, key, **changes):
        import os
        with self._lock:
            d = self.read()
            one = {**(d.setdefault(what, {}).get(key) or {}), **changes}
            d[what][key] = one
            with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2)
            os.replace(self.path + ".tmp", self.path)

    def any_on(self, what):
        return any(v.get("on") for v in (self.read().get(what) or {}).values() if isinstance(v, dict))


class Runner:
    """One deck or status screen that is switched on: its thread, and how it is doing."""

    def __init__(self, key, drv, info, make):
        self.key, self.drv, self.info = key, drv, info
        self.status, self.ctl, self.device, self.done = "Connecting", None, None, False
        self._quit, self._make = threading.Event(), make
        self.thread = threading.Thread(target=self._run, name=f"hal-{key}", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.device = self.drv.open(self.info)
            self.ctl = self._make(self.device, self)
            if self._quit.is_set():
                return
            self.status = "Connected"
            self.status = self.ctl.run() or "Off"
        except Exception as e:
            s = str(e) or type(e).__name__
            self.status = s[0].upper() + s[1:]
        finally:
            self._let_go()
            self.done = True

    def _let_go(self):
        d, self.device = self.device, None
        if d is not None:
            try:
                if not self.drv.busy():                  # its maker's app has it now: leave that app's keys alone
                    d.reset()
            except Exception:
                pass
            try:
                d.close()
            except Exception:
                pass

    def stop(self, wait=2.0):
        self._quit.set()
        if self.ctl:
            self.ctl.stop()
        if threading.current_thread() is not self.thread:
            self.thread.join(wait)


class Manager:
    def __init__(self):
        self.settings = Settings()
        self.running = {}                        # device key -> Runner
        self.seen = {}                           # device key -> (driver, info) at the last look
        self.notes = {}                          # device key -> why it isn't running
        self._poke, self._stop = threading.Event(), threading.Event()
        self._thread, self._lock = None, threading.RLock()

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            if not getattr(self, "_atexit", False):    # Fizgig closing: each deck back to its own logo, not a frozen page
                import atexit
                atexit.register(self.close)
                self._atexit = True
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="hal-manager", daemon=True)
            self._thread.start()
        self._poke.set()

    def close(self):
        self._stop.set()
        self._poke.set()
        with self._lock:
            rs = list(self.running.values())
            self.running.clear()
        for r in rs:
            r.stop()
        WEB.close()

    def studio_on(self):
        """Is anything connected that may work Studio's sliders?"""
        return WEB.live() or any(r.ctl is not None and not r.done for r in list(self.running.values()))

    def _loop(self):
        while not self._stop.is_set():
            self._poke.clear()
            try:
                self.check()
            except Exception as e:
                hal.ERRORS["devices"] = f"{type(e).__name__}: {e}"[:200]
            self._poke.wait(2.0)

    def look(self):
        """What is plugged in now."""
        self.seen = {k: (d, i) for k, d, i in hal.find_all()}
        return self.seen

    def check(self):
        """Start what is switched on and plugged in, stop what is switched off."""
        with self._lock:
            for k, r in list(self.running.items()):
                on = self.settings.get("decks" if hal.kind_of(r.info) == DECK else "screens", k)["on"]
                if on and not r.done and r.drv.busy():            # the maker's app was opened: leave the device to it
                    self.notes[k] = r.drv.busy()
                    r.stop()
                if r.done:
                    self.notes[k] = r.status
                    self.running.pop(k)
                elif not on:
                    self.running.pop(k)
                    r.stop()
            d = self.settings.read()
            want = {k: w for w in ("decks", "screens") for k, v in (d.get(w) or {}).items() if isinstance(v, dict) and v.get("on")}
            for k in list(self.notes):
                if k not in want:
                    self.notes.pop(k)
            if not (set(want) - set(self.running)):
                return
            seen = self.look()
            for k, w in want.items():
                if k in self.running:
                    continue
                if k not in seen:
                    self.notes[k] = "Not connected"
                    continue
                drv, info = seen[k]
                busy = drv.busy()
                if busy:
                    self.notes[k] = busy
                    continue
                self.running[k] = Runner(k, drv, info, self._deck if hal.kind_of(info) == DECK else self._screen)

    def _deck(self, dev, runner):
        from fizgig.web import server
        from fizgig.web.deck.controller import DeckController
        key = runner.key
        conf = self.settings.get("decks", key)

        def source(cols, rows):
            return setups.get(self.settings.get("decks", key)["setup"], cols, rows, folder("deck"))
        return DeckController(dev, source, level=conf["brightness"], dim_after=conf["dim"] * 60,
                              tab=str(server.load_state().get("tab") or ""),
                              on_level=lambda v: self.settings.set("decks", key, brightness=v))

    def _screen(self, dev, runner):
        from fizgig.hal.panel import PanelController
        key = runner.key
        return PanelController(dev, lambda w, h: layouts.get(self.settings.get("screens", key)["layout"], w, h, folder("screen")), FEED)

    def set(self, what, key, **changes):
        self.settings.set(what, key, **changes)
        r = self.running.get(key)
        if r and r.ctl and what == "decks":
            if "brightness" in changes:
                r.ctl.set_level(changes["brightness"])
            if "dim" in changes:
                r.ctl.dim_after = changes["dim"] * 60
        self.start()

    def status(self, key, on):
        r = self.running.get(key)
        if not on:
            return "Off"
        if r and not r.done and r.status != "Connecting":
            return getattr(r.ctl, "warning", "") or r.status
        return self.notes.get(key) or "Connecting"        # tried again every 2 s: why it didn't work stays readable

    def editing(self, key, setup, page, sel):
        """The editor is open on `setup`: every deck running it shows the page; the last key pressed on one of them."""
        out = {"decks": 0, "pressed": None}
        for k, r in list(self.running.items()):
            if hal.kind_of(r.info) != DECK or r.ctl is None or r.done or (key and k != key):
                continue
            if self.settings.get("decks", k)["setup"] == setup:
                out["decks"] += 1
                seq, pressed = r.ctl.editing(page, sel)
                if seq and (out["pressed"] is None or seq > out["pressed"][0]):
                    out["pressed"] = [seq, pressed]
        return out


# ---- decks drawn in a browser ----------------------------------------------------------------------------------------
class WebDeck(Device):
    """A deck whose keys are pictures on a page (deck.js): draw() keeps each key's latest picture for the page to fetch,
    and the page's presses come back as events. The page keeps saying a key is still held (held()): when it stops, the
    key counts as let go, so a tap whose let-go is lost on the way never turns into a hold."""
    HELD_S = 0.6

    def __init__(self, cols, rows, px, dials=0):
        self.name = "Browser deck"
        self.grid = KeyGrid(cols, rows, px)
        self.surfaces = tuple(Surface(k, px, px, KEY, k % cols, k // cols) for k in range(cols * rows))
        self.inputs = tuple(Input(k, KEY, k) for k in range(cols * rows))
        self.dials = dials
        self._q = queue.Queue()
        self._cv = threading.Condition()
        self._held, self._hl = {}, threading.Lock()          # key -> when the page last said it is held
        self.frames, self.version, self.light = {}, 0, 100

    def draw(self, surface, image):
        b = io.BytesIO()
        image.convert("RGB").save(b, "JPEG", quality=88, subsampling=0)
        with self._cv:
            self.version += 1
            self.frames[surface] = (self.version, b.getvalue())
            self._cv.notify_all()

    def poll(self, timeout_ms=100):
        out = []
        with self._hl:
            for k in [k for k, at in self._held.items() if time.monotonic() - at > self.HELD_S]:
                del self._held[k]
                self._q.put(Event(KEY, id=k, down=False))
        try:
            out.append(self._q.get(timeout=max(0.0, timeout_ms / 1000.0)))
            while len(out) < 40:
                out.append(self._q.get_nowait())
        except queue.Empty:
            pass
        return out

    def brightness(self, percent):
        with self._cv:
            self.light = percent
            self.version += 1
            self._cv.notify_all()

    def press(self, k, down):
        with self._hl:
            if down == (k in self._held):                    # said twice, or already counted as let go
                return
            if down:
                self._held[k] = time.monotonic()
            else:
                del self._held[k]
            self._q.put(Event(KEY, id=k, down=down))

    def held(self, k):
        with self._hl:
            if k in self._held:
                self._held[k] = time.monotonic()

    def turn(self, i, steps):
        self._q.put(Event(DIAL, id=i, steps=steps))

    def since(self, version, wait=1.5):
        with self._cv:
            self._cv.wait_for(lambda: self.version > version, timeout=wait)
            return {"v": self.version, "light": self.light,
                    "keys": {k: "data:image/jpeg;base64," + base64.b64encode(d).decode()
                             for k, (v, d) in self.frames.items() if v > version}}


class WebDecks:
    """The browser decks open now. One a page stops asking about for a while is closed."""
    IDLE_S, MOST = 12.0, 8

    def __init__(self):
        self._all, self._lock, self._n = {}, threading.RLock(), 0

    def open(self, cols, rows, px, source, follow, feed=FEED, page="", tab=""):
        from fizgig.web.deck.controller import DeckController
        dev = WebDeck(cols, rows, px)
        ctl = DeckController(dev, source, feed=feed, level=100, dim_after=0, tab=tab, follow=follow, hello=False)
        ctl.go_page(page)
        with self._lock:
            self._sweep()
            if len(self._all) >= self.MOST:                       # the one looked at longest ago goes
                self._end(min(self._all, key=lambda i: self._all[i][2]))
            self._n += 1
            sid = f"{self._n}-{id(dev):x}"
            t = threading.Thread(target=ctl.run, name=f"web-deck-{sid}", daemon=True)
            self._all[sid] = [dev, ctl, time.time()]
        t.start()
        threading.Thread(target=self._watch, args=(sid,), daemon=True).start()
        return sid

    def _watch(self, sid):
        while True:
            time.sleep(2.0)
            with self._lock:
                self._sweep()
                if sid not in self._all:
                    return

    def _sweep(self):
        for sid, (_d, _c, at) in list(self._all.items()):
            if time.time() - at > self.IDLE_S:
                self._end(sid)

    def _end(self, sid):
        one = self._all.pop(sid, None)
        if one:
            one[1].stop()

    def get(self, sid):
        with self._lock:
            one = self._all.get(sid)
            if one:
                one[2] = time.time()
            return one

    def shut(self, sid):
        with self._lock:
            self._end(sid)

    def live(self):
        return bool(self._all)

    def close(self):
        with self._lock:
            for sid in list(self._all):
                self._end(sid)


WEB = WebDecks()
MANAGER = Manager()


def reset_decks(settings=None):
    """Every deck switched on in Fizgig back to its own idle look: for the app window, whose stop of the server
    (TerminateProcess on Windows) skips the server's own reset at exit."""
    s = settings or Settings()
    if not s.any_on("decks"):
        return
    for key, drv, info in hal.find_all(DECK):
        try:
            if not s.get("decks", key)["on"] or drv.busy():        # another program's deck: left alone
                continue
            dev = drv.open(info)
            try:
                dev.reset()
            finally:
                dev.close()
        except Exception:
            pass
