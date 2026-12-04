"""What Fizgig can show and do on a screen: the controls a layout places (hal/layouts.py, hal/panel.py). A control
draws itself at whatever size its rectangle is, says when it needs drawing again (sig), and says what a tap does.
Fizgig owns this list; a layout only picks from it and places them, so no layout can make Stop a one-tap accident
(hold_s is the control's, not the layout's).

ctx (the panel's context for one tick): ctx.run (the feed's run dict), ctx.feed (hal/feed.py), ctx.now."""
import os
import time

from PIL import Image, ImageDraw

from fizgig.web.deck import render as R

CONTROLS = {}


def control(cls):
    CONTROLS[cls.key] = cls()
    return cls


class Control:
    key = ""
    label = ""               # its name in a layout editor
    hold_s = 0.0             # above 0: it fires only after being held this long (its ring fills meanwhile)

    def sig(self, ctx):
        """Anything hashable that changes when the control's picture should."""
        return ()

    def draw(self, w, h, ctx):
        return panel(w, h)[0]

    def enabled(self, ctx):
        """False: drawn dimmed, and a tap does nothing."""
        return True

    def tap(self, ctx):
        """What a tap (or a completed hold) does: None, or (ok, a few words to show on the control)."""
        return None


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


def dimmed(im):
    return Image.blend(im, Image.new("RGB", im.size, R.BG), 0.55)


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

    def sig(self, ctx):
        return (ctx.run.get("state"), ctx.run.get("lora"), ctx.run.get("stage"), ctx.run.get("family"))

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, R.ACCENT, .22)
        r = ctx.run
        state = {"running": r.get("stage") or "Training", "pausing": "Pausing at the end of this epoch",
                 "paused": "Paused", "completed": "Finished", "failed": "Failed", "stopped": "Stopped",
                 "starting": "Starting"}.get(r.get("state") or "", "Nothing training")
        x = h // 2
        text(d, (x, int(h * .38)), "Fizgig", h * .34, R.TEXT, "bold", "lm")
        text(d, (x, int(h * .72)), state + (f"  ·  {r['lora']}" if r.get("lora") else ""), h * .2, R.ACCENT_TEXT,
             "semi", "lm", max_w=w - 2 * x)
        return im


@control
class Progress(Control):
    key, label = "progress", "Progress ring: epoch and percent"

    def sig(self, ctx):
        p = ctx.run.get("progress") or {}
        return (ctx.run.get("state"), round(p.get("percent") or 0, 1), p.get("epoch"), p.get("total_epochs"))

    def draw(self, w, h, ctx):
        r, p = ctx.run, ctx.run.get("progress") or {}
        st = r.get("state") or "idle"
        if _running(ctx) and st in ("running", "pausing", "starting"):
            frac = (p.get("percent") or 0) / 100.0
            ep = f"{p.get('epoch') or 0}/{p.get('total_epochs') or '?'}"
            return square(w, h, lambda px: R.ring(px, frac, ep, f"{frac * 100:.0f}%", R.ACCENT, title="Epoch"))
        look = {"completed": ("check", "Finished", R.SUCCESS), "failed": ("cross", "Failed", R.DANGER),
                "stopped": ("stop", "Stopped", R.MUTED), "paused": ("pause", "Paused", R.WARNING)}.get(
            st, ("logo", "Fizgig", R.ACCENT))
        return square(w, h, lambda px: R.tile(px, look[0], look[1], look[2]))


@control
class Loss(Control):
    key, label = "loss", "Loss, with its recent chart"

    def sig(self, ctx):
        return ((ctx.run.get("progress") or {}).get("loss"), len(ctx.feed.losses))

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h, R.ACCENT)
        loss = (ctx.run.get("progress") or {}).get("loss") or "–"
        pad = max(10, min(w, h) // 9)
        text(d, (pad, pad + u * .5), "Loss", u * .8, R.SECOND, "semi", "lm")
        text(d, (w - pad, pad + u * .6), str(loss), u * 1.5, R.TEXT, "bold", "rm")
        pts = [v for v in ctx.feed.losses if v is not None]
        x0, x1, y0, y1 = pad, w - pad, h - pad, pad + u * 2
        if len(pts) >= 2 and y0 - y1 > 12:
            lo, hi = min(pts), max(pts)
            span = (hi - lo) or 1e-9
            xy = [(x0 + (x1 - x0) * i / (len(pts) - 1), y0 - (y0 - y1) * (v - lo) / span) for i, v in enumerate(pts)]
            d.line(xy, fill=R.ACCENT, width=max(2, min(w, h) // 60), joint="curve")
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
        im, d, u = panel(w, h, self.col)
        v, sub = self.value(ctx)
        text(d, (w // 2, int(h * .22)), self.title, u * .8, R.SECOND)
        text(d, (w // 2, int(h * .53)), v, u * 2.2, R.TEXT, "bold", max_w=w * .86)
        if sub:
            text(d, (w // 2, int(h * .82)), sub, u * .8, R.mix(self.col, (255, 255, 255), .3), max_w=w * .86)
        return im


@control
class TimeLeft(_Stat):
    key, label, title = "time_left", "Time left", "Time left"

    def value(self, ctx):
        return (ctx.run.get("progress") or {}).get("eta") or "–", ""


@control
class Speed(_Stat):
    key, label, title, col = "speed", "Speed (seconds a step)", "Speed", R.TEAL

    def value(self, ctx):
        sp = ((ctx.run.get("progress") or {}).get("speed") or "–").replace(" ", "")
        return (sp.replace("s/it", "").replace("s/step", "").replace("it/s", "") or "–",
                "s/step" if "s/" in sp else ("it/s" if "it/s" in sp else ""))


@control
class Gpu(_Stat):
    key, label, title, col = "gpu", "GPU: temperature and memory", "GPU", R.TEAL

    def value(self, ctx):
        g = ctx.feed.gpu()
        temp = f"{g['temp']:.0f}°" if isinstance(g.get("temp"), (int, float)) else "–"
        used = f"{g['used'] / 2 ** 30:.0f} / {g['total'] / 2 ** 30:.0f} GB" if g.get("total") else ""
        util = f"{g['util']:.0f}% busy" if isinstance(g.get("util"), (int, float)) else ""
        return temp, "  ·  ".join(x for x in (used, util) if x)

    def draw(self, w, h, ctx):
        g = ctx.feed.gpu()
        self.col = R.DANGER if isinstance(g.get("temp"), (int, float)) and g["temp"] >= 83 else R.TEAL
        return super().draw(w, h, ctx)


@control
class Preview(Control):
    key, label = "preview", "The latest preview"

    def sig(self, ctx):
        pv = ctx.feed.newest_preview(ctx.run)
        return (pv, ctx.feed.preview[1], ctx.now < ctx.feed.preview_new_until)

    def draw(self, w, h, ctx):
        im, d, u = panel(w, h)
        pv = ctx.feed.newest_preview(ctx.run)
        pad = max(8, min(w, h) // 28)
        try:
            with Image.open(pv) as src:
                pic = src.convert("RGB")
        except Exception:
            text(d, (w // 2, h // 2), "No previews yet", u, R.MUTED)
            return im
        cap = max(14, int(u * .7))
        pic.thumbnail((w - 2 * pad, h - 2 * pad - cap - pad), Image.LANCZOS)
        if ctx.now < ctx.feed.preview_new_until:                 # a new one flashes
            pic = Image.blend(pic, Image.new("RGB", pic.size, (255, 255, 255)), .35)
        im.paste(pic, ((w - pic.width) // 2, pad + (h - 2 * pad - cap - pad - pic.height) // 2))
        text(d, (w // 2, h - pad - cap // 2), os.path.basename(pv), cap * .8, R.SECOND, max_w=w - 2 * pad)
        return im


# ---- what a screen can do ----------------------------------------------------------------------------------------
class _Button(Control):
    icon, col, words = "play", R.ACCENT, ""

    def name(self, ctx):
        return self.words

    def sig(self, ctx):
        return (self.name(ctx), self.enabled(ctx))

    def draw(self, w, h, ctx):
        on = self.enabled(ctx)
        return square(w, h, lambda px: R.tile(px, self.icon, self.name(ctx), self.col, dim=not on))


@control
class Start(_Button):
    key, label, icon, col = "start", "Start, or Resume a paused run", "play", R.SUCCESS

    def name(self, ctx):
        return "Resume" if ctx.run.get("state") == "paused" else "Start"

    def enabled(self, ctx):
        return not _running(ctx)

    def tap(self, ctx):
        return ctx.feed.start()


@control
class Pause(_Button):
    key, label, icon, col, words = "pause", "Pause at the end of this epoch", "pause", R.WARNING, "Pause"

    def enabled(self, ctx):
        return _running(ctx)

    def tap(self, ctx):
        return ctx.feed.pause()


@control
class Stop(_Button):
    key, label, icon, col, words = "stop", "Stop (hold)", "stop", R.DANGER, "Hold to stop"
    hold_s = 1.2

    def enabled(self, ctx):
        return _running(ctx)

    def tap(self, ctx):
        return ctx.feed.stop()


@control
class SampleNow(_Button):
    key, label, icon, col, words = "sample_now", "Previews now", "camera", R.SPECIAL, "Sample now"

    def enabled(self, ctx):
        return _running(ctx)

    def tap(self, ctx):
        return ctx.feed.now("sample")


@control
class SaveNow(_Button):
    key, label, icon, col, words = "save_now", "Save a checkpoint now", "save", R.ACCENT, "Save now"

    def enabled(self, ctx):
        return _running(ctx)

    def tap(self, ctx):
        return ctx.feed.now("save")


@control
class Clock(_Stat):
    key, label, title = "clock", "The time", "Now"

    def value(self, ctx):
        return time.strftime("%H:%M"), time.strftime("%a %d %b")
