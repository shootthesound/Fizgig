"""The cards a status screen can show: what a layout places beside a deck's keys (hal/layouts.py, hal/panel.py). A card
draws itself at whatever size its rectangle is and says when it needs drawing again (sig); one can take a tap or a
finger dragged over it. The buttons (Start, Stop, ...) are keys (hal/keys.py), the same on a screen as on a deck.

ctx (the panel's context for one tick): ctx.run (the feed's run dict), ctx.feed (hal/feed.py), ctx.now, and
ctx.title(default) / ctx.colour(default): the layout's own title and colour for this card."""
import os
import time

from PIL import Image, ImageDraw

from fizgig.hal.keys import epoch_name, prompt_name, slider_value, speed_words, targets
from fizgig.web.deck import render as R

CONTROLS = {}


def control(cls):
    CONTROLS[cls.key] = cls()
    return cls


class Control:
    key = ""
    label = ""               # its name in the editor
    hint = ""                # what it shows, in a sentence
    size = (4, 2)            # the cells it takes on a 16 x 9 grid when it is first put down
    plain = False            # it is all picture: no colour of its own to choose
    can_tap = False          # tap() does something
    drags = False            # drag() follows a finger

    def sig(self, ctx):
        """Anything hashable that changes when the control's picture should."""
        return ()

    def draw(self, w, h, ctx):
        return panel(w, h)[0]

    def tap(self, ctx):
        """What a tap does: None, or (ok, a few words to show on the card)."""
        return None

    def full(self, ctx):
        """The picture that fills the screen while the card is held ("" = none)."""
        return ""

    def drag(self, ctx, x, y, w, h, phase):
        """A finger at x, y of the card's w x h: "down", "move" or "up". True on "down" takes it over."""
        return False


# ---- drawing helpers: a rounded card on the deep background, text sized to the card -----------------------------------
def panel(w, h, col=None, glow=.16):
    """(image, draw, unit): a rounded card w x h with a soft glow of `col` at its top. unit: a text size step that
    follows the card's smaller side, so the same control reads at 200 px and at 1400."""
    im = Image.new("RGB", (w, h), R.BG)
    d = ImageDraw.Draw(im, "RGBA")
    top = R.mix(R.SURFACE, col, glow) if col else R.SURFACE
    pad = max(4, min(w, h) // 40)
    rad = max(8, min(w, h) // 14)
    steps = 24
    for i in range(steps):                                # the glow: bands fading down the card
        y0 = pad + (h - 2 * pad) * i // steps
        y1 = pad + (h - 2 * pad) * (i + 1) // steps
        d.rectangle([pad, y0, w - pad, y1], fill=R.mix(top, R.SURFACE, i / (steps - 1)))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, w - pad - 1, h - pad - 1], rad, fill=255)
    out = Image.new("RGB", (w, h), R.BG)
    out.paste(im, (0, 0), mask)
    return out, ImageDraw.Draw(out, "RGBA"), max(10, min(w, h) // 10)


def text(d, xy, s, size, col=R.TEXT, kind="semi", anchor="mm", max_w=None):
    f = R.font(kind, max(8, int(size)))
    if max_w:
        while d.textlength(s, font=f) > max_w and size > 9:
            size -= 1
            f = R.font(kind, int(size))
        while d.textlength(s, font=f) > max_w and len(s) > 3:
            s = s[:-2] + "…"
    d.text(xy, s, font=f, fill=col, anchor=anchor)


def square(w, h, tile):
    """A square key picture (web/deck/render.py's tiles) centred in the rectangle with rounded corners: tile(px) ->
    image. The tile brings its own background, so there is no card behind it."""
    out = Image.new("RGB", (w, h), R.BG)
    px = max(24, int(min(w, h) * 0.92))
    mask = Image.new("L", (px, px), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, px - 1, px - 1], max(6, px // 9), fill=255)
    out.paste(tile(px), ((w - px) // 2, (h - px) // 2), mask)
    return out


def _running(ctx):
    return bool(ctx.run.get("running"))


# ---- what a screen can show ------------------------------------------------------------------------------------
@control
class Title(Control):
    key, label = "title", "Fizgig and the run's name"
    hint, size = "What is training, and its name", (12, 1)

    def sig(self, ctx):
        return (ctx.run.get("state"), ctx.run.get("lora"), ctx.run.get("stage"), ctx.run.get("family"))

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, ctx.colour(R.ACCENT), .22)
        r = ctx.run
        state = {"running": r.get("stage") or "Training", "pausing": "Pausing at the end of this epoch",
                 "paused": "Paused", "completed": "Finished", "failed": "Failed", "stopped": "Stopped",
                 "starting": "Starting"}.get(r.get("state") or "", "Nothing training")
        x = h // 2
        text(d, (x, int(h * .38)), ctx.title("Fizgig"), h * .34, R.TEXT, "bold", "lm")
        text(d, (x, int(h * .72)), state + (f"  ·  {r['lora']}" if r.get("lora") else ""), h * .2, R.ACCENT_TEXT,
             "semi", "lm", max_w=w - 2 * x)
        return im


@control
class Progress(Control):
    key, label = "progress", "Progress ring: epoch and percent"
    hint, size = "A ring with the epoch and percent, then Finished, Paused or Failed", (4, 3)

    def sig(self, ctx):
        p = ctx.run.get("progress") or {}
        return (ctx.run.get("state"), round(p.get("percent") or 0, 1), p.get("epoch"), p.get("total_epochs"))

    def draw(self, w, h, ctx):
        r, p = ctx.run, ctx.run.get("progress") or {}
        st = r.get("state") or "idle"
        if _running(ctx) and st in ("running", "pausing", "starting"):
            frac = (p.get("percent") or 0) / 100.0
            ep = f"{p.get('epoch') or 0}/{p.get('total_epochs') or '?'}"
            return square(w, h, lambda px: R.ring(px, frac, ep, f"{frac * 100:.0f}%", ctx.colour(R.ACCENT), title=ctx.title("Epoch")))
        look = {"completed": ("check", "Finished", R.SUCCESS), "failed": ("cross", "Failed", R.DANGER),
                "stopped": ("stop", "Stopped", R.MUTED), "paused": ("pause", "Paused", R.WARNING)}.get(
            st, ("logo", "Fizgig", R.ACCENT))
        return square(w, h, lambda px: R.tile(px, look[0], look[1], look[2]))


@control
class Loss(Control):
    key, label = "loss", "Loss, with its recent chart"
    hint, size = "The loss, with a chart of its last steps", (8, 3)

    def sig(self, ctx):
        return ((ctx.run.get("progress") or {}).get("loss"), len(ctx.feed.losses))

    def draw(self, w, h, ctx):
        col = ctx.colour(R.ACCENT)
        im, d, u = panel(w, h, col)
        loss = (ctx.run.get("progress") or {}).get("loss") or "–"
        pad = max(10, min(w, h) // 9)
        text(d, (pad, pad + u * .5), ctx.title("Loss"), u * .8, R.SECOND, "semi", "lm")
        text(d, (w - pad, pad + u * .6), str(loss), u * 1.5, R.TEXT, "bold", "rm")
        pts = [v for v in ctx.feed.losses if v is not None]
        x0, x1, y0, y1 = pad, w - pad, h - pad, pad + u * 2
        if len(pts) >= 2 and y0 - y1 > 12:
            lo, hi = min(pts), max(pts)
            span = (hi - lo) or 1e-9
            xy = [(x0 + (x1 - x0) * i / (len(pts) - 1), y0 - (y0 - y1) * (v - lo) / span) for i, v in enumerate(pts)]
            d.line(xy, fill=col, width=max(2, min(w, h) // 60), joint="curve")
        else:
            text(d, ((x0 + x1) // 2, (y0 + y1) // 2), "The chart starts with the run", u * .7, R.MUTED)
        return im


class _Stat(Control):
    title, col = "", R.ACCENT

    def value(self, ctx):
        return "–", ""

    def sig(self, ctx):
        return self.value(ctx)

    def draw(self, w, h, ctx):
        col = ctx.colour(self.col)
        im, d, u = panel(w, h, col)
        v, sub = self.value(ctx)
        text(d, (w // 2, int(h * .22)), ctx.title(self.title), u * .8, R.SECOND, max_w=w * .86)
        text(d, (w // 2, int(h * .53)), v, u * 2.2, R.TEXT, "bold", max_w=w * .86)
        if sub:
            text(d, (w // 2, int(h * .82)), sub, u * .8, R.mix(col, (255, 255, 255), .3), max_w=w * .86)
        return im


@control
class TimeLeft(_Stat):
    key, label, title = "time_left", "Time left", "Time left"
    hint, size = "How long the run has to go", (3, 2)

    def value(self, ctx):
        return (ctx.run.get("progress") or {}).get("eta") or "–", ""


@control
class Speed(_Stat):
    key, label, title, col = "speed", "Speed (seconds a step)", "Speed", R.TEAL
    hint, size = "Seconds a step", (3, 2)

    def value(self, ctx):
        return speed_words(ctx.run)


@control
class Gpu(_Stat):
    key, label, title, col = "gpu", "GPU: temperature and memory", "GPU", R.TEAL
    hint, size = "Its temperature, memory and how busy it is. Red from 83°", (4, 2)

    def value(self, ctx):
        g = ctx.feed.gpu()
        temp = f"{g['temp']:.0f}°" if isinstance(g.get("temp"), (int, float)) else "–"
        used = f"{g['used'] / 2 ** 30:.0f} / {g['total'] / 2 ** 30:.0f} GB" if g.get("total") else ""
        util = f"{g['util']:.0f}% busy" if isinstance(g.get("util"), (int, float)) else ""
        return temp, "  ·  ".join(x for x in (used, util) if x)

    def draw(self, w, h, ctx):
        t = ctx.feed.gpu().get("temp")
        if isinstance(t, (int, float)) and t >= 83:              # hot: red, whatever colour it was given
            ctx.opts = {**ctx.opts, "colour": "red"}
        return super().draw(w, h, ctx)


def _picture(path, w, h, flash=False):
    """The file's picture fitted into w x h, or None."""
    try:
        with Image.open(path) as src:
            pic = src.convert("RGB")
    except Exception:
        return None
    k = min(w / pic.width, h / pic.height)
    pic = pic.resize((max(1, int(pic.width * k)), max(1, int(pic.height * k))), Image.LANCZOS)
    return Image.blend(pic, Image.new("RGB", pic.size, (255, 255, 255)), .35) if flash else pic


def _mtime(path):
    try:
        return os.path.getmtime(path) if path else 0
    except OSError:
        return 0


@control
class Preview(Control):
    key, label, size = "preview", "The newest preview", (8, 6)
    plain = True
    hint = "The newest preview (or the one an Older or Newer key stepped to). Hold it to fill the screen"

    def _file(self, ctx):
        from fizgig.hal.keys import current_picture
        return current_picture(ctx, ctx.run)[0]

    def sig(self, ctx):
        pv = self._file(ctx)
        return (pv, _mtime(pv), not ctx.at and ctx.now < ctx.feed.preview_new_until, ctx.opts.get("title"))

    def full(self, ctx):
        return self._file(ctx)

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h)
        pv = self._file(ctx)
        pad = max(8, min(w, h) // 28)
        cap = max(14, int(u * .7))
        room = h - 2 * pad - cap - pad
        pic = _picture(pv, w - 2 * pad, room, not ctx.at and ctx.now < ctx.feed.preview_new_until) if room > 20 else None
        if pic is None:
            text(d, (w // 2, h // 2), "No previews yet", u, R.MUTED, max_w=w * .86)
            return im
        im.paste(pic, ((w - pic.width) // 2, pad + (room - pic.height) // 2))
        from fizgig.hal.feed import preview_parts
        words = ctx.opts.get("title") or " · ".join(x for x in (epoch_name(pv), prompt_name(preview_parts(pv)[1])) if x)
        text(d, (w // 2, h - pad - cap // 2), words, cap * .8, R.SECOND, max_w=w - 2 * pad)
        return im


@control
class Previews(Control):
    key, label, size = "previews", "Every prompt's newest preview", (8, 5)
    plain = True
    hint = "The newest preview of each of your prompts, side by side"

    def sig(self, ctx):
        return tuple((k, f, _mtime(f)) for k, f in sorted(ctx.feed.prompts(ctx.run).items()))

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h)
        files = [f for _k, f in sorted(ctx.feed.prompts(ctx.run).items())]
        if not files:
            text(d, (w // 2, h // 2), "No previews yet", u, R.MUTED, max_w=w * .86)
            return im
        pad, gap = max(8, min(w, h) // 28), max(4, min(w, h) // 60)
        W, H, n = w - 2 * pad, h - 2 * pad, len(files)
        cols = max(range(1, n + 1), key=lambda c: min((W - gap * (c - 1)) / c, (H - gap * (-(-n // c) - 1)) / -(-n // c)))
        rows = -(-n // cols)
        cw, ch = (W - gap * (cols - 1)) // cols, (H - gap * (rows - 1)) // rows
        for i, f in enumerate(files):
            pic = _picture(f, cw, ch) if min(cw, ch) > 8 else None
            if pic:
                im.paste(pic, (pad + (i % cols) * (cw + gap) + (cw - pic.width) // 2,
                               pad + (i // cols) * (ch + gap) + (ch - pic.height) // 2))
        return im


@control
class StudioPair(Control):
    key, label, size = "studio_pair", "Studio: Baseline and Tweaked", (10, 5)
    plain = True
    hint = "Studio's two renders, side by side. Hold it to see the tweaked one fill the screen"

    def _files(self, ctx):
        return ctx.feed.studio_image("baseline"), ctx.feed.studio_image("tweaked")

    def sig(self, ctx):
        s = ctx.feed.studio_status()
        return (*self._files(ctx), s.get("shown"), bool(s.get("rendering") or s.get("pending")))

    def full(self, ctx):
        return self._files(ctx)[1]

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, R.SPECIAL)
        pad = max(8, min(w, h) // 28)
        cap = max(14, int(u * .8))
        s = ctx.feed.studio_status()
        busy = bool(s.get("rendering") or s.get("pending"))
        half = (w - 3 * pad) // 2
        for i, (f, word) in enumerate(zip(self._files(ctx), ("Baseline", "Rendering" if busy else "Tweaked"))):
            x, room = pad + i * (half + pad), h - 3 * pad - cap
            pic = _picture(f, half, room) if f and room > 20 else None
            if pic:
                im.paste(pic, (x + (half - pic.width) // 2, pad + (room - pic.height) // 2))
            else:
                text(d, (x + half // 2, pad + room // 2), "Open Studio", u * .8, R.MUTED, max_w=half * .9)
            text(d, (x + half // 2, h - pad - cap // 2), word, cap * .85, R.SECOND, max_w=half)
        return im


@control
class StudioSliders(Control):
    key, label, size, drags = "studio_sliders", "Studio's sliders", (6, 5), True
    plain = can_tap = True
    hint = "Studio's slider groups. Drag one with a finger or the mouse. With more than 16, tap a name for the next ones"
    LOW, HIGH, MOST = -1.0, 3.0, 16

    def _all(self, ctx):
        ctx.st["mode"] = ctx.st.get("mode") or "groups"
        return targets(ctx) if ctx.feed.studio_state().get("ready") else []

    def _rows(self, ctx):
        every = self._all(ctx)
        if ctx.st["first"] >= len(every):
            ctx.st["first"] = 0
        return every[ctx.st["first"]:ctx.st["first"] + self.MOST]

    def _foot(self, ctx, h):
        """The height kept at the bottom for which sliders these are, when there are more than fit."""
        return h * .06 if len(self._all(ctx)) > self.MOST else 0

    def tap(self, ctx):
        n = len(self._all(ctx))
        if n > self.MOST:
            ctx.st["first"] = ctx.st["first"] + self.MOST if ctx.st["first"] + self.MOST < n else 0

    def sig(self, ctx):
        return tuple((t[0], t[1], *(round(v, 2) if i == 0 else v for i, v in enumerate(slider_value(ctx, t[3]))))
                     for t in self._rows(ctx)) + (ctx.st["side"], len(self._all(ctx)))

    @staticmethod
    def _track(w):
        return w * .36, w * .82                                  # the bar between the name and the value

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, R.SPECIAL)
        rows = self._rows(ctx)
        if not rows:
            text(d, (w // 2, h // 2), "Start Studio to use its sliders", u * .8, R.MUTED, max_w=w * .86)
            return im
        foot, first = self._foot(ctx, h), ctx.st["first"]
        if foot:
            text(d, (w // 2, h - foot * .6), f"{first + 1}–{first + len(rows)} of {len(self._all(ctx))}: tap a name for more",
                 foot * .5, R.SECOND, max_w=w * .9)
        rh, (a, b), pad = (h - foot) / len(rows), self._track(w), max(10, w // 16)
        size = min(rh * .4, w * .05)
        for i, t in enumerate(rows):
            y, (val, on) = rh * (i + .5), slider_value(ctx, t[3])
            col = (t[2] or R.SPECIAL) if on else R.MUTED
            text(d, (pad, y), t[1], size, R.TEXT if on else R.MUTED, "semi", "lm", max_w=a - pad * 1.6)
            text(d, (w - pad, y), f"{val:.2f}" if on else "Off", size, R.TEXT if on else R.MUTED, "bold", "rm")
            f = lambda v: a + (b - a) * (max(self.LOW, min(self.HIGH, v)) - self.LOW) / (self.HIGH - self.LOW)
            th = max(2, int(min(rh * .06, 6)))
            d.rounded_rectangle([a, y - th, b, y + th], th, fill=R.mix(R.SURFACE, R.TEXT, .16))
            d.line([(f(1), y - th * 2.6), (f(1), y + th * 2.6)], fill=R.mix(R.SURFACE, R.TEXT, .45), width=max(1, th // 2))
            d.rounded_rectangle([min(f(0), f(val)), y - th, max(f(0), f(val)), y + th], th, fill=col)
            k = max(5, min(rh * .2, w * .022))
            d.ellipse([f(val) - k, y - k, f(val) + k, y + k], fill=R.mix(col, (255, 255, 255), .35))
        return im

    def drag(self, ctx, x, y, w, h, phase):
        rows, (a, b) = self._rows(ctx), self._track(w)
        if phase == "down":
            high = h - self._foot(ctx, h)
            if not rows or x < a - w * .04 or x > b + w * .04 or y > high:
                return False
            ctx.st["held"] = max(0, min(len(rows) - 1, int(y / (high / len(rows)))))
            ctx.st["sent"] = None
        i = ctx.st.get("held", 0)
        if i >= len(rows):
            return False
        t = rows[i]
        val = self.LOW + (self.HIGH - self.LOW) * max(0.0, min(1.0, (x - a) / (b - a)))
        val = 1.0 if abs(val - 1) < .04 else round(val * 20) / 20       # steps of 0.05, and 1 is easy to hit
        if val != ctx.st.get("sent"):
            ctx.st["sent"] = val
            ctx.feed.studio_send(op="set", side=ctx.st["side"], value=val,
                                 **({"zone": t[0]} if t[0][:2] != "b:" else {"block": t[0][2:]}))
        return True


@control
class Words(Control):
    key, label, size = "words", "Your own words", (6, 1)
    hint = "A heading or a note: type it in its Title box"

    def sig(self, ctx):
        return (ctx.opts.get("title"), ctx.opts.get("colour"))

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, ctx.colour(R.ACCENT), .22)
        text(d, (w // 2, h // 2), ctx.title("Your words"), h * .42, R.TEXT, "bold", max_w=w * .9)
        return im


@control
class Clock(_Stat):
    key, label, title = "clock", "The time", "Now"
    hint, size = "The time and date", (4, 2)

    def value(self, ctx):
        return time.strftime("%H:%M"), time.strftime("%a %d %b")
