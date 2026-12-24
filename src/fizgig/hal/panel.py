"""A status screen showing a layout (hal/layouts.py): Panel draws its cards (hal/controls.py) and keys (hal/keys.py) on
a device's SCREEN surface and turns its touches into taps, holds and drags; PanelController runs one on a screen that is
switched on in Preferences, and shows a changed layout within a second."""
import threading
import time

from PIL import Image

from fizgig.hal import keys as K, layouts
from fizgig.hal.controls import CONTROLS, panel, square, text
from fizgig.hal.device import SCREEN, TOUCH
from fizgig.web.deck import render as R

MESSAGE_S = 1.8
FULL_HOLD_S = 0.35            # a picture held this long fills the screen
TAP_MAX_PX = 480              # a key is drawn at most this big, then enlarged


class Ctx(K.KeyHost):
    """What a card or key on this screen reads and acts through: a KeyHost, plus the tick's run and time."""

    def __init__(self, feed, say=None):
        super().__init__(feed, 120)
        self.run, self.now, self.opts, self._say = {}, 0.0, {}, say

    def message(self, k, text_, col=R.ACCENT, secs=MESSAGE_S):
        if self._say:
            self._say(k, text_, col, secs)

    def title(self, default):
        return self.opts.get("title") or default

    def colour(self, default):
        return K.colour(self.opts.get("colour"), default)


class Panel:
    def __init__(self, device, layout, feed, surface=None, ctx=None):
        self.device = device
        self.surface = surface or next(s for s in device.surfaces if s.kind == SCREEN)
        self.layout = layout
        self.rects = layouts.rects(layout, self.surface.width, self.surface.height)
        self.ctx = ctx or Ctx(feed)
        self.ctx._say = self._message
        self._drawn = {}                       # item index -> the sig it was last drawn with
        self._frame = Image.new("RGB", (self.surface.width, self.surface.height), R.BG)
        self._down = None                      # (index, time pressed) while a finger is on an item
        self._fired = False                    # the held item already fired
        self._drag = False                     # the finger is moving a control of a card (a slider)
        self._msg = {}                         # index -> (words, colour, until)
        self._full = None                      # the picture filling the screen while its item is held
        self._first = True

    # ---- one item, card or key ----------------------------------------------------------------------------------
    def _message(self, i, words, col, secs=MESSAGE_S):
        self._msg[i] = (words, col, time.time() + secs)

    def _say(self, i, res):
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], str):
            self._message(i, res[1], R.SUCCESS if res[0] else R.WARNING)

    def _px(self, i):
        _c, _x, _y, w, h = self.rects[i]
        return max(24, min(TAP_MAX_PX, int(min(w, h) * .92)))

    def _look(self, i):
        """The item now: a dict of sig, draw(w, h), tap, hold, hold_s, full, and a hold ring's look."""
        item, _x, _y, w, h = self.rects[i]
        ctx = self.ctx
        if item.get("do"):
            ctx.px = px = self._px(i)
            key = K.build(ctx, i, ctx.run, item)
            fill = self._full_square(w, h, px, key.draw)
            return {"sig": key.sig, "draw": fill, "tap": key.tap or (key.press if not key.hold else None), "hold": key.hold,
                    "hold_s": key.hold_s, "full": key.wall if not key.hold else None, "ring": key, "repeat": key.repeat}
        c = CONTROLS[item["control"]]
        ctx.opts = item

        def draw():
            ctx.opts = item
            return c.draw(w, h, ctx)
        return {"sig": c.sig(ctx), "draw": draw, "tap": (lambda: self._say(i, c.tap(ctx))) if c.can_tap else None,
                "hold": None, "hold_s": 0, "full": c.full(ctx), "ring": None, "repeat": False}

    @staticmethod
    def _full_square(w, h, px, draw):
        def made(size):
            im = draw()
            return im if im.size == (size, size) else im.resize((size, size), Image.LANCZOS)
        return lambda: square(w, h, made)

    def _at(self, x, y):
        for i, (_c, rx, ry, rw, rh) in enumerate(self.rects):
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return i
        return None

    def _do(self, i, what):
        try:
            self._say(i, what())
        except Exception as e:
            self._message(i, str(e)[:28] or "Didn't work", R.DANGER)

    def _touch_card(self, i, x, y, phase):
        """A card that follows the finger (the Studio sliders): True when it took this touch."""
        item, rx, ry, rw, rh = self.rects[i]
        c = CONTROLS.get(item.get("control"))
        if c is None or not c.drags:
            return False
        self.ctx.opts = item
        try:
            return bool(c.drag(self.ctx, x - rx, y - ry, rw, rh, phase))
        except Exception as e:
            self._message(i, str(e)[:28] or "Didn't work", R.DANGER)
            return True

    def handle(self, ev):
        if ev.kind != TOUCH or ev.surface != self.surface.id:
            return
        if ev.phase == "down":
            i = self._at(ev.x, ev.y)
            self._down, self._fired, self._drag = ((i, time.time()) if i is not None else None), False, False
            if i is None:
                return
            self._drag = self._touch_card(i, ev.x, ev.y, "down")
            look = None if self._drag else self._look(i)
            if look and look["repeat"] and look["tap"]:        # - / +: at once, then again while held
                self._fired = True
                self._do(i, look["tap"])
                self._again = time.time() + .4
        elif ev.phase == "move" and self._down and self._drag:
            self._touch_card(self._down[0], ev.x, ev.y, "move")
        elif ev.phase == "move" and self._down and self._full is None and self._at(ev.x, ev.y) != self._down[0]:
            self._down = None                                  # slid off it: a change of mind, so a hold stops here
        elif ev.phase == "up" and self._down:
            i, _t0 = self._down
            self._down = None
            if self._full is not None:
                self._full, self._first = None, True           # let go: back to the layout
                self._drawn.clear()
                return
            if self._drag:
                self._touch_card(i, ev.x, ev.y, "up")
                return
            if self._fired or self._at(ev.x, ev.y) != i:
                return                         # a hold that fired, or a finger that slid off
            look = self._look(i)
            if look["tap"]:
                self._do(i, look["tap"])
            elif look["hold"]:
                self._message(i, "Hold it", R.WARNING)

    def tick(self, timeout_ms=60):
        """One round: read the touches, fire a completed hold, redraw what changed."""
        self.ctx.run = self.ctx.feed.run()
        self.ctx.now = time.time()
        K.watch_save(self.ctx)
        for ev in self.device.poll(timeout_ms):
            self.handle(ev)
        now = self.ctx.now = time.time()
        if self._down and not self._drag:
            i, t0 = self._down
            look = self._look(i)
            if self._fired:
                if look["repeat"] and look["tap"] and now >= self._again and self._full is None:
                    self._again = now + .09
                    self._do(i, look["tap"])
            elif look["hold"] and now - t0 >= look["hold_s"]:
                self._fired = True
                self._do(i, look["hold"])
            elif look["full"] and not look["hold"] and now - t0 >= FULL_HOLD_S:
                self._fired = True
                self._show_full(look["full"])
        if self._full is not None:
            return True
        changed = False
        for i, (_c, x, y, w, h) in enumerate(self.rects):
            look = self._look(i)
            held = self._down[1] if self._down and self._down[0] == i and not self._fired and not self._drag else None
            msg = self._msg.get(i)
            if msg and msg[2] <= now:
                self._msg.pop(i)
                msg = None
            ring = round(min(1.0, (now - held) / look["hold_s"]), 2) if held and look["hold"] and now - held > .15 else None
            sig = (("msg", msg[0]) if msg else ("ring", ring) if ring is not None else (look["sig"], held is not None))
            if self._drawn.get(i) == sig:
                continue
            if msg:
                im, d, u = panel(w, h, msg[1], .45)
                text(d, (w // 2, h // 2), msg[0], u * 1.1, R.TEXT, "semi", max_w=w * .86)
            elif ring is not None:
                k = look["ring"]
                im = square(w, h, lambda px, k=k: R.hold_ring(px, ring, k.ring, k.ring_col or R.DANGER, k.ring_icon))
            else:
                im = look["draw"]()
                if held is not None and (look["tap"] or look["hold"] or look["full"]):
                    im = R.pressed(im)
            self._frame.paste(im, (x, y))
            self._drawn[i] = sig
            changed = True
        if changed or self._first:
            self._first = False
            self.device.draw(self.surface.id, self._frame)
        return changed

    def _show_full(self, path):
        """The picture as big as the screen allows, until the finger lets go."""
        W, H = self.surface.width, self.surface.height
        try:
            with Image.open(path) as src:
                pic = src.convert("RGB")
        except Exception:
            return
        k = min(W / pic.width, H / pic.height)
        pic = pic.resize((max(1, int(pic.width * k)), max(1, int(pic.height * k))), Image.LANCZOS)
        self._full = Image.new("RGB", (W, H), R.BG)
        self._full.paste(pic, ((W - pic.width) // 2, (H - pic.height) // 2))
        self.device.draw(self.surface.id, self._full)


class PanelController:
    """One status screen. source(width, height) -> (layout, a warning or ""), read again every second."""

    def __init__(self, device, source, feed):
        self.device, self.source, self.feed = device, source, feed
        self.surface = next(s for s in device.surfaces if s.kind == SCREEN)
        self.warning, self.panel = "", None
        self._stop, self._at = threading.Event(), 0.0

    def stop(self):
        self._stop.set()

    def _load(self):
        if time.time() - self._at < 1.0:
            return
        self._at = time.time()
        lay, self.warning = self.source(self.surface.width, self.surface.height)
        if self.panel is None or lay != self.panel.layout:
            self.panel = Panel(self.device, lay, self.feed, self.surface, self.panel and self.panel.ctx)

    def run(self):
        while not self._stop.is_set():
            self._load()
            try:
                self.panel.tick()
            except Exception as e:
                return f"Stopped ({type(e).__name__}: {e})"[:160]
        return ""


def draw_items(layout, width, height, feed):
    """[PIL image] of each of a layout's items at this screen size, as the editor shows them."""
    from fizgig.hal.device import Device, Surface
    dev = Device()
    dev.surfaces = (Surface(0, width, height, SCREEN),)
    p = Panel(dev, layout, feed)
    p.ctx.run, p.ctx.now = feed.run(), time.time()
    return [p._look(i)["draw"]() for i in range(len(p.rects))]
