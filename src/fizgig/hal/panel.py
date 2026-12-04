"""A screen showing a layout of controls (hal/layouts.py, hal/controls.py): Panel draws them on a device's SCREEN
surface and turns its touches into taps and holds; PanelController is the background thread that keeps the screen
chosen in Preferences (prefs hal_screen = the monitor's id, hal_screen_layout = a layout's file name) showing it."""
import threading
import time

from PIL import Image

from fizgig.hal import layouts
from fizgig.hal.controls import CONTROLS, dimmed, panel, square, text
from fizgig.hal.device import SCREEN, TOUCH
from fizgig.web.deck import render as R

MESSAGE_S = 1.8


class Ctx:
    def __init__(self, feed):
        self.feed = feed
        self.run = {}
        self.now = 0.0


class Panel:
    def __init__(self, device, layout, feed, surface=None):
        self.device = device
        self.surface = surface or next(s for s in device.surfaces if s.kind == SCREEN)
        self.rects = layouts.rects(layout, self.surface.width, self.surface.height)
        self.ctx = Ctx(feed)
        self._drawn = {}                       # control index -> the sig it was last drawn with
        self._frame = Image.new("RGB", (self.surface.width, self.surface.height), R.BG)
        self._down = None                      # (index, time pressed) while a finger is on a control
        self._fired = False                    # the held control already fired
        self._msg = {}                         # index -> (words, colour, until)
        self._first = True

    def _at(self, x, y):
        for i, (_n, rx, ry, rw, rh) in enumerate(self.rects):
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return i
        return None

    def _say(self, i, res):
        if res:
            ok, words = res
            self._msg[i] = (words, R.SUCCESS if ok else R.WARNING, time.time() + MESSAGE_S)

    def handle(self, ev):
        if ev.kind != TOUCH or ev.surface != self.surface.id:
            return
        if ev.phase == "down":
            i = self._at(ev.x, ev.y)
            self._down, self._fired = ((i, time.time()) if i is not None else None), False
        elif ev.phase == "up" and self._down:
            i, _t0 = self._down
            self._down = None
            c = CONTROLS[self.rects[i][0]]
            if self._fired or self._at(ev.x, ev.y) != i or not c.enabled(self.ctx):
                return                         # a hold that fired, a finger that slid off, or a dimmed control
            if c.hold_s:
                self._msg[i] = ("Hold it", R.WARNING, time.time() + MESSAGE_S)
            else:
                try:
                    self._say(i, c.tap(self.ctx))
                except Exception as e:
                    self._msg[i] = (str(e)[:28] or "Didn't work", R.DANGER, time.time() + MESSAGE_S)

    def tick(self, timeout_ms=60):
        """One round: read the touches, fire a completed hold, redraw what changed."""
        self.ctx.run = self.ctx.feed.run()
        self.ctx.now = now = time.time()
        for ev in self.device.poll(timeout_ms):
            self.handle(ev)
        if self._down and not self._fired:
            i, t0 = self._down
            c = CONTROLS[self.rects[i][0]]
            if c.hold_s and c.enabled(self.ctx) and now - t0 >= c.hold_s:
                self._fired = True
                try:
                    self._say(i, c.tap(self.ctx))
                except Exception as e:
                    self._msg[i] = (str(e)[:28] or "Didn't work", R.DANGER, now + MESSAGE_S)
        changed = False
        for i, (name, x, y, w, h) in enumerate(self.rects):
            c = CONTROLS[name]
            held = self._down[1] if self._down and self._down[0] == i and not self._fired else None
            msg = self._msg.get(i)
            if msg and msg[2] <= now:
                self._msg.pop(i)
                msg = None
            on = c.enabled(self.ctx)
            ring = round(min(1.0, (now - held) / c.hold_s), 2) if (held and c.hold_s and on and now - held > .15) else None
            sig = (("msg", msg[0]) if msg else ("ring", ring) if ring is not None else
                   (c.sig(self.ctx), on, held is not None))
            if self._drawn.get(i) == sig:
                continue
            if msg:
                im, d, u = panel(w, h, msg[1], .45)
                text(d, (w // 2, h // 2), msg[0], u * 1.1, R.TEXT, "semi", max_w=w * .86)
            elif ring is not None:
                im = square(w, h, lambda px: R.hold_ring(px, ring, "Hold to stop", R.DANGER, "stop"))
            else:
                im = c.draw(w, h, self.ctx)
                if not on:
                    im = dimmed(im)
                elif held is not None:
                    im = Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), .22)
            self._frame.paste(im, (x, y))
            self._drawn[i] = sig
            changed = True
        if changed or self._first:
            self._first = False
            self.device.draw(self.surface.id, self._frame)
        return changed


class PanelController:
    """Keeps the screen chosen in Preferences showing its layout (a background thread, like the Stream Deck's)."""

    def __init__(self):
        self.status = "Off"
        self.device = None
        self._panel = None
        self._key = None                       # (screen id, layout) the open panel was made for
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not getattr(self, "_atexit", False):
            import atexit
            atexit.register(lambda: self._close("Off"))
            self._atexit = True
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="hal-panel", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _prefs(self):
        from fizgig.web import server
        p = server.load_prefs()
        return str(p.get("hal_screen") or ""), str(p.get("hal_screen_layout") or "")

    def _close(self, status):
        if self.device is not None:
            try:
                self.device.close()
            except Exception:
                pass
        self.device = self._panel = self._key = None
        self.status = status

    def _open(self, want, layout):
        from fizgig import user_data
        from fizgig.hal import device as hal
        from fizgig.hal.feed import FEED
        drv = hal.drivers().get("screen")
        na = drv.available() if drv else "Screens aren't supported here"
        if na:
            self.status = na
            return
        info = next((m for m in drv.find() if m["id"] == want), None)
        if info is None:
            self.status = "That screen isn't connected"
            return
        udir = user_data.user_file("hal_layouts") if hasattr(user_data, "user_file") else None
        stem, lay = layouts.pick(info["width"], info["height"], layout, udir)
        bad = layouts.problems(lay, CONTROLS)
        if bad:
            self.status = f"The layout {stem} can't be used: {bad[0]}"
            return
        try:
            self.device = drv.open(info)
        except RuntimeError as e:
            self.status = str(e)[0].upper() + str(e)[1:]
            return
        self._panel = Panel(self.device, lay, FEED)
        self._key = (want, layout)
        self.status = f"Showing {lay.get('name') or stem} on {info['name']}"

    def _loop(self):
        look = 0.0
        while not self._stop.is_set():
            want, layout = self._prefs()
            if not want:
                self._close("Off")
                time.sleep(1.0)
                continue
            if self._key != (want, layout):
                self._close("Off")
                if time.time() < look:
                    time.sleep(0.25)
                    continue
                look = time.time() + 3.0
                self._open(want, layout)
                if self._panel is None:
                    continue
            try:
                self._panel.tick()
            except Exception as e:
                self._close(f"Stopped ({type(e).__name__}: {e})")
                look = time.time() + 3.0
        self._close("Off")


PANEL = PanelController()
