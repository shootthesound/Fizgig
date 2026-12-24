"""Stream Deck key pictures, in Fizgig's palette (static/style.css): a tile with an icon and a label, live numbers, a
progress ring, a loss sparkline, a preview thumbnail, and a picture cut across the whole deck. Icons are drawn as
shapes, so they look the same on every OS (no icon font). Everything is drawn at 4x and scaled down, for clean edges."""
import math
import os

from PIL import Image, ImageDraw, ImageFont, ImageFilter

S = 4                                  # supersampling
BG = (18, 22, 29)                      # --bg-deep
SURFACE = (26, 32, 41)                 # --bg-surface
RAISED = (33, 40, 52)                  # --bg-raised
TEXT = (240, 244, 248)                 # --text-primary
SECOND = (147, 163, 181)               # --text-secondary
MUTED = (102, 119, 138)                # --text-muted
ACCENT = (59, 130, 246)                # --accent
ACCENT_TEXT = (147, 197, 253)          # --accent-text
SUCCESS = (16, 185, 129)
WARNING = (245, 158, 11)
DANGER = (239, 68, 68)
SPECIAL = (139, 92, 246)
TEAL = (20, 184, 166)

_FONT_FILES = {
    "bold": ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"),
    "semi": ("seguisb.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"),
    "regular": ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"),
}
_fonts = {}


def font(kind, size):
    key = (kind, size)
    if key not in _fonts:
        f = None
        for name in _FONT_FILES[kind]:
            for base in ("", r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu"):
                try:
                    f = ImageFont.truetype(os.path.join(base, name) if base else name, size)
                    break
                except OSError:
                    continue
            if f:
                break
        _fonts[key] = f or ImageFont.load_default()
    return _fonts[key]


def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def canvas(px, top=None, bottom=None):
    """A key's background: a soft vertical gradient (the colour's glow at the top fading to the deep background)."""
    W = px * S
    im = Image.new("RGB", (W, W), BG)
    top = top or SURFACE
    bottom = bottom or BG
    d = ImageDraw.Draw(im)
    for y in range(W):
        d.line([(0, y), (W, y)], fill=mix(top, bottom, y / (W - 1)))
    return im, d


def finish(im, px):
    return im.resize((px, px), Image.LANCZOS)


def label(d, px, text, colour=SECOND, y=None, size=11, kind="semi"):
    W = px * S
    f = font(kind, size * S * px // 72)
    t = text
    while d.textlength(t, font=f) > W - 6 * S and len(t) > 2:
        t = t[:-2] + "…"
    d.text((W // 2, y if y is not None else W - 9 * S * px // 72), t, font=f, fill=colour, anchor="mm")


def big(d, px, text, colour=TEXT, y=None, size=22, kind="bold"):
    W = px * S
    s = size
    f = font(kind, s * S * px // 72)
    while d.textlength(text, font=f) > W - 8 * S and s > 9:
        s -= 1
        f = font(kind, s * S * px // 72)
    d.text((W // 2, y if y is not None else W // 2 - 4 * S), text, font=f, fill=colour, anchor="mm")


# ---- icons: drawn in a box centred at (cx, cy) of half-size r (all in supersampled pixels) ----------------------
def icon(d, name, cx, cy, r, col):
    w = max(2, int(r * 0.16))
    if name == "play":
        d.polygon([(cx - r * .55, cy - r * .75), (cx - r * .55, cy + r * .75), (cx + r * .8, cy)], fill=col)
    elif name == "pause":
        d.rounded_rectangle([cx - r * .6, cy - r * .7, cx - r * .15, cy + r * .7], r * .12, fill=col)
        d.rounded_rectangle([cx + r * .15, cy - r * .7, cx + r * .6, cy + r * .7], r * .12, fill=col)
    elif name == "stop":
        d.rounded_rectangle([cx - r * .62, cy - r * .62, cx + r * .62, cy + r * .62], r * .18, fill=col)
    elif name == "camera":                        # Sample now
        d.rounded_rectangle([cx - r * .85, cy - r * .5, cx + r * .85, cy + r * .65], r * .18, outline=col, width=w)
        d.rectangle([cx - r * .3, cy - r * .72, cx + r * .3, cy - r * .5], fill=col)
        d.ellipse([cx - r * .35, cy - r * .25, cx + r * .35, cy + r * .45], outline=col, width=w)
    elif name == "save":                          # a disk
        d.rounded_rectangle([cx - r * .75, cy - r * .75, cx + r * .75, cy + r * .75], r * .14, outline=col, width=w)
        d.rectangle([cx - r * .45, cy - r * .75, cx + r * .35, cy - r * .25], fill=col)
        d.rounded_rectangle([cx - r * .45, cy + r * .1, cx + r * .45, cy + r * .75], r * .08, outline=col, width=w)
    elif name == "home":
        d.polygon([(cx, cy - r * .8), (cx - r * .85, cy - r * .05), (cx + r * .85, cy - r * .05)], fill=col)
        d.rectangle([cx - r * .55, cy - r * .1, cx + r * .55, cy + r * .75], fill=col)
        d.rectangle([cx - r * .15, cy + r * .25, cx + r * .15, cy + r * .75], fill=BG)
    elif name == "folder":                        # Start
        d.polygon([(cx - r * .85, cy - r * .55), (cx - r * .25, cy - r * .55), (cx - r * .1, cy - r * .35),
                   (cx + r * .85, cy - r * .35), (cx + r * .85, cy + r * .65), (cx - r * .85, cy + r * .65)], fill=col)
    elif name == "crop":                          # Image Prep
        d.line([(cx - r * .45, cy - r * .85), (cx - r * .45, cy + r * .45), (cx + r * .85, cy + r * .45)], fill=col, width=w)
        d.line([(cx - r * .85, cy - r * .45), (cx + r * .45, cy - r * .45), (cx + r * .45, cy + r * .85)], fill=col, width=w)
    elif name == "lines":                         # Captions
        for i, f in enumerate((1, .8, .95, .55)):
            y = cy - r * .6 + i * r * .4
            d.rounded_rectangle([cx - r * .8, y - w * .5, cx - r * .8 + r * 1.6 * f, y + w * .5], w * .5, fill=col)
    elif name == "spark":                         # Samples
        for (sx, sy, sr) in ((0, 0, 1), (.55, -.5, .45), (-.55, .55, .35)):
            x, y, rr = cx + sx * r, cy + sy * r, r * .55 * sr
            d.polygon([(x, y - rr), (x + rr * .28, y - rr * .28), (x + rr, y), (x + rr * .28, y + rr * .28),
                       (x, y + rr), (x - rr * .28, y + rr * .28), (x - rr, y), (x - rr * .28, y - rr * .28)], fill=col)
    elif name == "bolt":                          # Training
        d.polygon([(cx + r * .15, cy - r * .9), (cx - r * .55, cy + r * .1), (cx - r * .05, cy + r * .1),
                   (cx - r * .2, cy + r * .9), (cx + r * .55, cy - r * .15), (cx + r * .05, cy - r * .15)], fill=col)
    elif name == "list":                          # Runs
        for i in range(3):
            y = cy - r * .55 + i * r * .55
            d.ellipse([cx - r * .85, y - w, cx - r * .85 + 2 * w, y + w], fill=col)
            d.rounded_rectangle([cx - r * .45, y - w * .5, cx + r * .85, y + w * .5], w * .5, fill=col)
    elif name == "bars":                          # Profiler
        for i, h in enumerate((.5, 1, .7, .35)):
            x = cx - r * .8 + i * r * .45
            d.rounded_rectangle([x, cy + r * .75 - r * 1.5 * h, x + r * .3, cy + r * .75], r * .06, fill=col)
    elif name == "sliders":                       # Studio
        for i, k in enumerate((.3, -.4, .55)):
            x = cx - r * .6 + i * r * .6
            d.line([(x, cy - r * .8), (x, cy + r * .8)], fill=col, width=max(1, w // 2))
            d.ellipse([x - r * .2, cy + k * r - r * .2, x + r * .2, cy + k * r + r * .2], fill=col)
    elif name == "crown":                         # Royale
        d.polygon([(cx - r * .85, cy + r * .55), (cx - r * .85, cy - r * .45), (cx - r * .4, cy),
                   (cx, cy - r * .7), (cx + r * .4, cy), (cx + r * .85, cy - r * .45), (cx + r * .85, cy + r * .55)],
                  fill=col)
    elif name == "funnel":                        # Extract
        d.polygon([(cx - r * .85, cy - r * .7), (cx + r * .85, cy - r * .7), (cx + r * .15, cy + r * .1),
                   (cx + r * .15, cy + r * .8), (cx - r * .15, cy + r * .65), (cx - r * .15, cy + r * .1)], fill=col)
    elif name == "cloud":                         # Pods
        d.ellipse([cx - r * .85, cy - r * .1, cx - r * .15, cy + r * .6], fill=col)
        d.ellipse([cx - r * .45, cy - r * .6, cx + r * .4, cy + r * .4], fill=col)
        d.ellipse([cx + r * .05, cy - r * .2, cx + r * .85, cy + r * .6], fill=col)
        d.rectangle([cx - r * .5, cy + r * .2, cx + r * .5, cy + r * .6], fill=col)
    elif name == "helpers":                       # two screens
        for dx in (-.35, .35):
            d.rounded_rectangle([cx + dx * r - r * .45, cy - r * .55, cx + dx * r + r * .45, cy + r * .2], r * .08,
                                outline=col, width=w)
        d.line([(cx - r * .55, cy + r * .6), (cx + r * .55, cy + r * .6)], fill=col, width=w)
    elif name == "chip":                          # GPU
        d.rounded_rectangle([cx - r * .55, cy - r * .55, cx + r * .55, cy + r * .55], r * .12, outline=col, width=w)
        for i in (-.3, 0, .3):
            for (a, b) in (((cx + i * r, cy - r * .55), (cx + i * r, cy - r * .85)),
                           ((cx + i * r, cy + r * .55), (cx + i * r, cy + r * .85)),
                           ((cx - r * .55, cy + i * r), (cx - r * .85, cy + i * r)),
                           ((cx + r * .55, cy + i * r), (cx + r * .85, cy + i * r))):
                d.line([a, b], fill=col, width=max(1, w // 2))
    elif name == "grid":                          # gallery
        for gx in (-1, 1):
            for gy in (-1, 1):
                d.rounded_rectangle([cx + gx * r * .45 - r * .35, cy + gy * r * .45 - r * .35,
                                     cx + gx * r * .45 + r * .35, cy + gy * r * .45 + r * .35], r * .08, fill=col)
    elif name == "queue":
        for i in range(3):
            y = cy - r * .5 + i * r * .5
            d.rounded_rectangle([cx - r * .85, y - w * .55, cx + r * .4, y + w * .55], w * .5, fill=col)
        d.polygon([(cx + r * .5, cy - r * .3), (cx + r * .5, cy + r * .3), (cx + r * .9, cy)], fill=col)
    elif name == "flag":
        d.line([(cx - r * .55, cy - r * .85), (cx - r * .55, cy + r * .85)], fill=col, width=w)
        d.polygon([(cx - r * .5, cy - r * .8), (cx + r * .75, cy - r * .5), (cx - r * .5, cy - r * .1)], fill=col)
    elif name == "check":
        d.line([(cx - r * .65, cy), (cx - r * .15, cy + r * .5), (cx + r * .7, cy - r * .5)], fill=col, width=w * 2,
               joint="curve")
    elif name == "cross":
        d.line([(cx - r * .55, cy - r * .55), (cx + r * .55, cy + r * .55)], fill=col, width=w * 2)
        d.line([(cx - r * .55, cy + r * .55), (cx + r * .55, cy - r * .55)], fill=col, width=w * 2)
    elif name == "logo":                          # Fizgig's spark: a four-point star in a ring
        d.ellipse([cx - r * .95, cy - r * .95, cx + r * .95, cy + r * .95], outline=col, width=w)
        icon(d, "spark4", cx, cy, r * .75, col)
    elif name in ("undo", "redo"):                # a curved arrow, back or forward
        sgn = -1 if name == "undo" else 1
        box = [cx - r * .7, cy - r * .45, cx + r * .7, cy + r * .85]
        d.arc(box, 180, 360, fill=col, width=w)
        tx, ty = cx + sgn * r * .7, cy + r * .2
        d.polygon([(tx - r * .32, ty - r * .1), (tx + r * .32, ty - r * .1), (tx, ty + r * .4)], fill=col)
    elif name == "dice":                          # I'm feeling lucky
        d.rounded_rectangle([cx - r * .72, cy - r * .72, cx + r * .72, cy + r * .72], r * .2, outline=col, width=w)
        for (px_, py_) in ((-.35, -.35), (.35, .35), (0, 0), (.35, -.35), (-.35, .35)):
            rr = r * .12
            d.ellipse([cx + px_ * r - rr, cy + py_ * r - rr, cx + px_ * r + rr, cy + py_ * r + rr], fill=col)
    elif name in ("minus", "plus"):
        d.rounded_rectangle([cx - r * .75, cy - w * .8, cx + r * .75, cy + w * .8], w * .8, fill=col)
        if name == "plus":
            d.rounded_rectangle([cx - w * .8, cy - r * .75, cx + w * .8, cy + r * .75], w * .8, fill=col)
    elif name in ("prev", "next"):                # a chevron
        s = -1 if name == "prev" else 1
        d.line([(cx - s * r * .3, cy - r * .7), (cx + s * r * .35, cy), (cx - s * r * .3, cy + r * .7)], fill=col,
               width=w * 2, joint="curve")
    elif name in ("lock", "unlock"):
        d.rounded_rectangle([cx - r * .65, cy - r * .1, cx + r * .65, cy + r * .8], r * .14, fill=col)
        sh = [cx - r * .4, cy - r * .75, cx + r * .4, cy + r * .1]
        d.arc(sh, 180, 360 if name == "lock" else 300, fill=col, width=w)
        d.line([(cx - r * .4, cy - r * .32), (cx - r * .4, cy - r * .1)], fill=col, width=w)
        if name == "lock":
            d.line([(cx + r * .4, cy - r * .32), (cx + r * .4, cy - r * .1)], fill=col, width=w)
    elif name == "reset":                         # a circle arrow
        d.arc([cx - r * .7, cy - r * .7, cx + r * .7, cy + r * .7], 40, 330, fill=col, width=w)
        d.polygon([(cx + r * .62, cy - r * .62), (cx + r * .85, cy - r * .05), (cx + r * .2, cy - r * .25)], fill=col)
    elif name == "layers":                        # groups / single blocks
        for i in range(3):
            y = cy - r * .5 + i * r * .45
            d.polygon([(cx, y - r * .3), (cx + r * .8, y), (cx, y + r * .3), (cx - r * .8, y)],
                      outline=col, fill=mix(col, BG, .55) if i == 0 else None, width=max(1, w // 2))
    elif name == "clock":
        d.ellipse([cx - r * .8, cy - r * .8, cx + r * .8, cy + r * .8], outline=col, width=w)
        d.line([(cx, cy - r * .48), (cx, cy), (cx + r * .36, cy + r * .2)], fill=col, width=w, joint="curve")
    elif name in ("gear", "sun"):                 # a ring with teeth, or rays
        n, a0, a1 = (8, .55, .92) if name == "gear" else (8, .72, 1.0)
        for i in range(n):
            t = math.tau * i / n
            d.line([(cx + math.cos(t) * r * a0, cy + math.sin(t) * r * a0), (cx + math.cos(t) * r * a1, cy + math.sin(t) * r * a1)],
                   fill=col, width=int(w * (2.0 if name == "gear" else 1.0)))
        if name == "gear":
            d.ellipse([cx - r * .62, cy - r * .62, cx + r * .62, cy + r * .62], outline=col, width=int(w * 1.7))
        else:
            d.ellipse([cx - r * .46, cy - r * .46, cx + r * .46, cy + r * .46], fill=col)
    elif name == "moon":                          # a crescent, as one shape
        out = [(cx + r * .8 * math.cos(t), cy + r * .8 * math.sin(t)) for t in (math.radians(a) for a in range(40, 311, 6))]
        inner = [(cx + r * .42 + r * .66 * math.cos(t), cy + r * .66 * math.sin(t)) for t in (math.radians(a) for a in range(262, 97, -6))]
        d.polygon(out + inner, fill=col)
    elif name == "tag":
        d.polygon([(cx - r * .8, cy - r * .5), (cx + r * .2, cy - r * .5), (cx + r * .85, cy), (cx + r * .2, cy + r * .5),
                   (cx - r * .8, cy + r * .5)], fill=col)
        d.ellipse([cx + r * .16, cy - r * .13, cx + r * .42, cy + r * .13], fill=BG)
    elif name == "wrench":
        d.line([(cx - r * .55, cy + r * .6), (cx + r * .25, cy - r * .2)], fill=col, width=w * 2)
        d.ellipse([cx - r * .75, cy + r * .4, cx - r * .35, cy + r * .8], fill=col)
        d.arc([cx - r * .1, cy - r * .85, cx + r * .85, cy + r * .1], 0, 270, fill=col, width=int(w * 1.7))
    elif name == "spark4":
        d.polygon([(cx, cy - r), (cx + r * .22, cy - r * .22), (cx + r, cy), (cx + r * .22, cy + r * .22),
                   (cx, cy + r), (cx - r * .22, cy + r * .22), (cx - r, cy), (cx - r * .22, cy - r * .22)], fill=col)


def tile(px, icon_name, text, col=ACCENT, glow=None, badge=None, dim=False, pressed=False):
    """A plain action or tab key: an icon over a label, the icon's colour glowing at the top."""
    top = mix(BG, col, 0.28 if not dim else 0.1)
    if pressed:
        top = mix(top, (255, 255, 255), 0.35)
    im, d = canvas(px, top=top)
    W = px * S
    icon(d, icon_name, W // 2, int(W * .42), int(W * .26), mix(col, (255, 255, 255), .15) if not dim else mix(col, BG, .5))
    label(d, px, text, TEXT if not dim else MUTED)
    if badge:                                     # a small dot, top right: something to see
        bcol = {"live": SUCCESS, "warn": WARNING, "bad": DANGER, "info": ACCENT}.get(badge, ACCENT)
        rr = W * .09
        d.ellipse([W - rr * 2.6, rr * .6, W - rr * .6, rr * 2.6], fill=bcol)
    return finish(im, px)


def ring(px, frac, centre, sub, col=ACCENT, title="", pulse=0.0):
    """A progress ring (frac 0-1) round a big number, with a small line under it."""
    im, d = canvas(px, top=mix(BG, col, .18 + .12 * pulse))
    W = px * S
    m = int(W * .1)
    box = [m, m, W - m, W - m]
    d.arc(box, 0, 360, fill=mix(BG, (255, 255, 255), .12), width=int(W * .06))
    if frac > 0:
        d.arc(box, -90, -90 + 360 * max(0.0, min(1.0, frac)), fill=col, width=int(W * .06))
    if title:
        label(d, px, title, SECOND, y=int(W * .3), size=9)
    big(d, px, centre, TEXT, y=int(W * .5), size=19)
    label(d, px, sub, ACCENT_TEXT if col == ACCENT else col, y=int(W * .7), size=10)
    return finish(im, px)


def stat(px, title, value, sub="", col=ACCENT):
    """A live number: a title, the value big, a small line under it."""
    im, d = canvas(px, top=mix(BG, col, .16))
    W = px * S
    label(d, px, title, SECOND, y=int(W * .2), size=10)
    big(d, px, value, TEXT, y=int(W * .52), size=20)
    if sub:
        label(d, px, sub, mix(col, (255, 255, 255), .3), y=int(W * .82), size=10)
    return finish(im, px)


def sparkline(px, title, value, series, col=ACCENT):
    """The loss: its value and a sparkline of the recent steps."""
    im, d = canvas(px, top=mix(BG, col, .16))
    W = px * S
    label(d, px, title, SECOND, y=int(W * .16), size=10)
    big(d, px, value, TEXT, y=int(W * .38), size=17)
    pts = [v for v in series if v is not None][-40:]
    if len(pts) >= 2:
        lo, hi = min(pts), max(pts)
        span = (hi - lo) or 1e-9
        x0, x1, y0, y1 = W * .1, W * .9, W * .88, W * .58
        xy = [(x0 + (x1 - x0) * i / (len(pts) - 1), y0 + (y1 - y0) * (v - lo) / span) for i, v in enumerate(pts)]
        d.line(xy, fill=col, width=max(2, int(W * .025)), joint="curve")
        d.ellipse([xy[-1][0] - W * .03, xy[-1][1] - W * .03, xy[-1][0] + W * .03, xy[-1][1] + W * .03], fill=TEXT)
    return finish(im, px)


def zone(px, name, value, on=True, col=ACCENT, sub=""):
    """A Studio slider group (or one block) on a key: its name, its value big, and a bar from -3 to 3 with marks at 0
    and 1 (the LoRA as trained); a group that's off shows Off, dimmed."""
    im, d = canvas(px, top=mix(BG, col, .3 if on else .08))
    W = px * S
    label(d, px, name, mix(col, TEXT, .45) if on else MUTED, y=int(W * .17), size=10, kind="bold")
    big(d, px, f"{value:+.2f}".replace("+", "") if on else "Off", TEXT if on else MUTED, y=int(W * .47), size=21)
    x0, x1, y = W * .12, W * .88, W * .72
    at = lambda v: x0 + (x1 - x0) * (max(-3.0, min(3.0, v)) + 3) / 6
    h = max(2, int(W * .035))
    d.rounded_rectangle([x0, y - h, x1, y + h], h, fill=mix(BG, TEXT, .12))
    if on:
        a, b = sorted((at(0), at(value)))
        d.rounded_rectangle([a, y - h, max(b, a + h), y + h], h, fill=col)
    for v, c in ((0, SECOND), (1, TEXT)):
        d.line([(at(v), y - h * 2.2), (at(v), y + h * 2.2)], fill=c, width=max(1, h // 2))
    if sub:
        label(d, px, sub, SECOND, y=int(W * .89), size=8)
    return finish(im, px)


def nav(px, which, name, col=ACCENT, dim=False):
    """The previous / next group key: a chevron and the group it goes to."""
    im, d = canvas(px, top=mix(BG, col, .14 if not dim else .05))
    W = px * S
    icon(d, which, W // 2, int(W * .4), int(W * .22), mix(col, TEXT, .3) if not dim else MUTED)
    label(d, px, name, TEXT if not dim else MUTED, size=10)
    return finish(im, px)


def spinner(im, t, frac=None):
    """A rendering mark over a key: an arc going round (t: seconds), or filling to frac when the steps are known."""
    px = im.size[0]
    big_im = im.resize((px * S, px * S), Image.LANCZOS)
    d = ImageDraw.Draw(big_im, "RGBA")
    W = px * S
    w = max(3, int(W * .05))
    box = [int(W * .18), int(W * .05), int(W * .82), int(W * .69)]     # above the caption strip
    d.arc(box, 0, 360, fill=(0, 0, 0, 120), width=w)
    if frac is not None:
        d.arc(box, -90, -90 + 360 * max(.03, min(1.0, frac)), fill=ACCENT_TEXT, width=w)
    else:
        a = (t * 300) % 360
        d.arc(box, a, a + 90, fill=ACCENT_TEXT, width=w)
    return finish(big_im, px)


def thumb(px, path, text="", flash=0.0):
    """A preview picture on a key (square crop), with an optional caption strip; flash brightens a new one."""
    try:
        with Image.open(path) as src:
            im = src.convert("RGB")
    except Exception:
        return tile(px, "spark", text or "No preview yet", col=SPECIAL, dim=True)
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((px, px), Image.LANCZOS)
    if flash > 0:
        im = Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), min(.6, flash))
    if text:
        big_im = im.resize((px * S, px * S), Image.LANCZOS)
        d = ImageDraw.Draw(big_im, "RGBA")
        W = px * S
        d.rectangle([0, W - 17 * S * px // 72, W, W], fill=(0, 0, 0, 150))
        label(d, px, text, TEXT, size=10)
        im = finish(big_im, px)
    return im


def wall(path, cols, rows, px, gap=0, zoom=1.0, cx=0.5, cy=0.5):
    """A picture cut across the whole deck: {key: image}. The deck's bezel between keys is left out of the picture by
    cutting `gap` pixels between keys. zoom (1 = the deck's shape filled) and the centre (cx, cy, 0-1 of the picture)
    choose what part shows; the window is kept inside the picture. Returns ({key: image}, (cx, cy)) - the centre
    after keeping it inside."""
    W, H = cols * px + (cols - 1) * gap, rows * px + (rows - 1) * gap
    try:
        with Image.open(path) as src:
            im = src.convert("RGB")
    except Exception:
        return {}, (cx, cy)
    w, h = im.size
    if w / h > W / H:                       # the biggest deck-shaped window in the picture, then zoomed
        ww, wh = h * W / H, h
    else:
        ww, wh = w, w * H / W
    ww, wh = ww / max(1.0, zoom), wh / max(1.0, zoom)
    x0 = min(max(cx * w - ww / 2, 0), w - ww)
    y0 = min(max(cy * h - wh / 2, 0), h - wh)
    im = im.crop((int(x0), int(y0), int(x0 + ww), int(y0 + wh))).resize((W, H), Image.LANCZOS)
    out = {}
    for r in range(rows):
        for c in range(cols):
            x, y = c * (px + gap), r * (px + gap)
            out[r * cols + c] = im.crop((x, y, x + px, y + px))
    return out, ((x0 + ww / 2) / w, (y0 + wh / 2) / h)


def control_mark(im, kind, text=""):
    """A faint control glyph over a picture key (the preview viewer's arrows and zoom): left / right / up / down /
    in / out, in a soft dark disc so it reads on any picture."""
    px = im.size[0]
    big_im = im.resize((px * S, px * S), Image.LANCZOS).convert("RGBA")
    layer = Image.new("RGBA", big_im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    W = px * S
    cx, cy, r = W // 2, W // 2, int(W * .2)
    d.ellipse([cx - r * 1.55, cy - r * 1.55, cx + r * 1.55, cy + r * 1.55], fill=(0, 0, 0, 105))
    col = (255, 255, 255, 215)
    if kind == "swap":                            # Baseline <-> Tweaked: two opposing arrows
        w = int(r * .22)
        for sgn, y in ((1, cy - r * .35), (-1, cy + r * .35)):
            d.line([(cx - r * .8, y), (cx + r * .8, y)], fill=col, width=w)
            tip = cx + sgn * r * .95
            d.polygon([(tip, y), (tip - sgn * r * .45, y - r * .32), (tip - sgn * r * .45, y + r * .32)], fill=col)
    elif kind in ("in", "out"):
        w = int(r * .32)
        d.rounded_rectangle([cx - r, cy - w // 2, cx + r, cy + w // 2], w // 2, fill=col)
        if kind == "in":
            d.rounded_rectangle([cx - w // 2, cy - r, cx + w // 2, cy + r], w // 2, fill=col)
    else:
        rot = {"right": 0, "down": 90, "left": 180, "up": 270}[kind]
        pts = [(r * .85, 0), (-r * .55, -r * .8), (-r * .2, 0), (-r * .55, r * .8)]
        a = math.radians(rot)
        d.polygon([(cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)) for x, y in pts],
                  fill=col)
    if text:                                      # what the swap key is showing now (Baseline / Tweaked)
        d.rectangle([0, W - 17 * S * px // 72, W, W], fill=(0, 0, 0, 150))
        label(d, px, text, TEXT, size=10)
    return Image.alpha_composite(big_im, layer).convert("RGB").resize((px, px), Image.LANCZOS)


def colour_wave(cols, rows, px, t, col=ACCENT):
    """The hello animation: a soft band of colour sweeping across the keys (t 0-1)."""
    out = {}
    for r in range(rows):
        for c in range(cols):
            pos = (c + r * .35) / (cols + rows * .35)
            k = max(0.0, 1 - abs(t * 1.6 - .3 - pos) * 3.2)
            im = Image.new("RGB", (px, px), mix(BG, col, k))
            if k > .55:
                d = ImageDraw.Draw(im)
                icon(d, "spark4", px // 2, px // 2, int(px * .18 * k), mix(col, (255, 255, 255), .6))
            out[r * cols + c] = im
    return out


def hold_ring(px, frac, text="Hold to stop", col=DANGER, icon_name="stop"):
    """A hold-to key held down: a ring filling round its icon until it fires."""
    im, d = canvas(px, top=mix(BG, col, .35))
    W = px * S
    box = [int(W * .22), int(W * .07), int(W * .78), int(W * .63)]      # round the icon, clear of the label
    d.arc(box, 0, 360, fill=mix(col, BG, .35), width=int(W * .06))
    d.arc(box, -90, -90 + 360 * frac, fill=TEXT, width=int(W * .06))
    icon(d, icon_name, W // 2, int(W * .35), int(W * .13), TEXT)
    label(d, px, text, TEXT, size=9)
    return finish(im, px)


def pressed(im):
    """A key's picture while its press flashes."""
    return Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), 0.28)


def message(px, text, col):
    """A few words over a key, on up to three short lines."""
    im, dr = canvas(px, top=mix(BG, col, .45))
    lines = [""]
    for w in text.split():
        if len(lines[-1]) + len(w) > 10 and lines[-1]:
            lines.append(w)
        else:
            lines[-1] = (lines[-1] + " " + w).strip()
    W, lines = px * S, lines[:3]
    for i, ln in enumerate(lines):
        label(dr, px, ln, TEXT, y=int(W * (.5 + (i - (len(lines) - 1) / 2) * .22)), size=11, kind="bold")
    return finish(im, px)


def dial_strip(w, h, dials):
    """The strip above a deck's dials: for each, its name, its value and a bar (a dial with nothing on it is left
    dark)."""
    W, H, n = w * 2, h * 2, max(1, len(dials))
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for i, one in enumerate(dials):
        x0, x1 = W * i // n, W * (i + 1) // n
        if i:
            d.line([(x0, H * .18), (x0, H * .82)], fill=mix(BG, TEXT, .14), width=2)
        if one is None:
            continue
        cx, room = (x0 + x1) // 2, (x1 - x0) * .86
        for text, y, size, col, kind in ((one.name, .22, .2, mix(one.colour, TEXT, .4), "semi"), (one.value, .54, .34, TEXT, "bold")):
            size = int(H * size)
            f = font(kind, size)
            while d.textlength(text, font=f) > room and size > 12:
                size -= 2
                f = font(kind, size)
            while d.textlength(text, font=f) > room and len(text) > 2:
                text = text[:-2] + "\u2026"
            d.text((cx, H * y), text, font=f, fill=col, anchor="mm")
        if one.frac is not None:
            a, b, y, t = x0 + (x1 - x0) * .12, x1 - (x1 - x0) * .12, H * .85, max(3, H // 34)
            d.rounded_rectangle([a, y - t, b, y + t], t, fill=mix(BG, TEXT, .14))
            d.rounded_rectangle([a, y - t, max(a + 2 * t, a + (b - a) * max(0.0, min(1.0, one.frac))), y + t], t, fill=one.colour)
    return im.resize((w, h), Image.LANCZOS)
