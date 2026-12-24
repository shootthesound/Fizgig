"""What a key can do: every ACTION a user can put on a key of a deck, on a dial, or on a square of a status screen.
Fizgig owns this list; a setup (hal/setups.py) only says which action sits where and how it looks, so no setup can make
Stop a one-tap accident (its hold belongs to the action).

An action is a function (host, k, run, entry) -> Key, registered with @action. host (KeyHost) is the device it is on:
its key size, what Fizgig is doing (host.feed), and what a press may do (switch page, show a few words on the key).
entry is the key's own record from the setup: {"do": "<action>", ...its options, "label", "icon", "colour", "hold"}.

A DIAL action is a function (host, run, entry) -> Dial: what turning and pressing it do, and what the strip above it
shows."""
import json
import os
import time
from dataclasses import dataclass, field

from fizgig.web.deck import render as R

HOLD_STOP_S = 1.2            # a key that ends or replaces something fires after this long held
HOLD_S = 0.7                 # a key that taps one thing and holds another, or that the user asked to need a hold
STEP = 0.05                  # one - / + press, or one click of a dial, on a Studio group or block

COLOURS = {"blue": R.ACCENT, "teal": R.TEAL, "purple": R.SPECIAL, "green": R.SUCCESS, "amber": R.WARNING,
           "red": R.DANGER, "grey": R.MUTED, "pink": (236, 72, 153), "gold": (241, 196, 15)}
ICONS = ("play", "pause", "stop", "camera", "save", "home", "folder", "crop", "lines", "spark", "bolt", "list", "bars",
         "sliders", "crown", "funnel", "cloud", "helpers", "chip", "grid", "queue", "flag", "check", "cross", "logo",
         "undo", "redo", "dice", "minus", "plus", "prev", "next", "lock", "unlock", "reset", "layers", "spark4",
         "clock", "gear", "tag", "sun", "moon", "wrench")

# Fizgig's tabs (index.html data-tab): the icon and colour of each
TABS = [("start", "Start", "folder", R.ACCENT), ("prep", "Image Prep", "crop", R.TEAL),
        ("captions", "Captions", "lines", R.TEAL), ("samples", "Samples", "spark", R.SPECIAL),
        ("training", "Training", "bolt", R.ACCENT), ("outputs", "Runs", "list", R.ACCENT),
        ("profiler", "Profiler", "bars", R.WARNING), ("studio", "Studio", "sliders", R.SPECIAL),
        ("royale", "Royale", "crown", R.WARNING), ("refmod", "RefMod", "wrench", R.TEAL),
        ("extract", "Extract", "funnel", R.TEAL), ("metadata", "Metadata", "tag", R.TEAL),
        ("pods", "Pods", "cloud", R.ACCENT), ("helpers", "Helpers", "helpers", R.ACCENT),
        ("prefs", "Preferences", "gear", R.MUTED)]
TAB = {t[0]: t for t in TABS}


class Key:
    """One key as it is now: draw() -> PIL image (drawn again only when sig changes), what a press / a hold does."""

    def __init__(self, sig, draw, press=None, hold=None, hold_s=0.0, wall=None, alt=None, repeat=False, tap=None,
                 ring="Hold", ring_col=None, ring_icon="check", labels=None):
        self.sig, self.draw, self.press, self.hold, self.hold_s, self.wall = sig, draw, press, hold, hold_s, wall
        self.alt = alt                 # wall: the other picture, the viewer's A/B key swaps to it
        self.repeat = repeat           # press fires on the way down and repeats while held
        self.tap = tap                 # a hold key let go early does this (else it says Hold it)
        self.ring, self.ring_col, self.ring_icon = ring, ring_col, ring_icon   # a hold key's ring
        self.labels = labels or {}     # wall / alt: {path: its name in the viewer}


@dataclass
class Dial:
    """A dial as it is now. turn(steps), press(); name / value: the strip above it; frac: its bar, 0 to 1 (None: no
    bar)."""
    name: str = ""
    value: str = ""
    colour: tuple = R.ACCENT
    turn: object = None
    press: object = None
    frac: object = None


@dataclass(frozen=True)
class Option:
    """One thing to choose for an action (which tab, which prompt). choices: [(value, words)], or "pages" (the setup's
    own pages), or a (low, high) range of whole numbers."""
    key: str
    label: str
    choices: object
    default: object = None


@dataclass(frozen=True)
class Action:
    key: str
    label: str
    group: str
    icon: str
    colour: tuple
    hint: str
    make: object
    options: tuple = ()
    screen: bool = True          # it can sit on a status screen too (an action that turns a deck's pages can't)
    holds: str = ""              # its hold is spoken for (Stop always needs one): why, in a few words


ACTIONS, DIALS = {}, {}
GROUPS = ["Training", "Numbers", "Pictures", "Go to", "Studio", "Studio sliders", "This deck"]


def action(key, label, group, icon, colour, hint, options=(), screen=True, holds=""):
    def add(fn):
        ACTIONS[key] = Action(key, label, group, icon, colour, hint, fn, tuple(options), screen, holds)
        return fn
    return add


def dial(key, label, hint, options=()):
    def add(fn):
        DIALS[key] = Action(key, label, "Dials", "sliders", R.ACCENT, hint, fn, tuple(options))
        return fn
    return add


def colour(c, default):
    """A setup's colour (a name from COLOURS, or #rrggbb) as a tuple, else the default."""
    c = str(c or "").strip().lower()
    if c in COLOURS:
        return COLOURS[c]
    if len(c) == 7 and c[0] == "#":
        try:
            return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            pass
    return default


class KeyHost:
    """The device an action's key is on. A deck (web/deck/controller.py) and a status screen (hal/panel.py) are both
    one; what a screen can't do (pages, brightness) does nothing here."""

    def __init__(self, feed, px=72):
        self.feed, self.px = feed, px
        self.st = {"mode": "groups", "side": "p", "zone": 0, "first": 0, "shown": 0, "new_until": 0.0, "save_msg": "",
                   "saving": 0.0, "save_key": None, "show": "tweaked"}      # Studio: what these keys are pointed at
        self.pick = ""                 # the prompt picked with a prompt key ("" = any), shown on the picture key
        self.at = ""                   # an older preview stepped to ("" = the newest)
        self.pages = []                # [(id, name, icon)] of a deck's pages

    def message(self, k, text, col=R.ACCENT, secs=1.6):
        """A few words on the key for a moment."""

    def celebrate(self, col):
        """A short wave of colour."""

    def go(self, tab):
        """Fizgig's page shows this tab (and a deck its page for it)."""
        self.feed.show_tab(tab)

    def go_page(self, page):
        pass

    def back(self):
        pass

    def step_page(self, n):
        pass

    def step_brightness(self, n):
        pass

    def level(self):
        return 100

    def sleep(self):
        pass

    # ---- helpers for the actions --------------------------------------------------------------------------------
    def say(self, k, res, good=R.SUCCESS, bad=R.WARNING, secs=2.0):
        if res:
            self.message(k, res[1], good if res[0] else bad, secs)

    def tile(self, e, icon, text, col, dim=False, badge=None, **kw):
        """A key with an icon and a word; the setup's own name, icon and colour win over the action's."""
        ic, tx, c = e.get("icon") or icon, e.get("label") or text, colour(e.get("colour"), col)
        return Key(("tile", ic, tx, c, dim, badge, self.px), lambda: R.tile(self.px, ic, tx, c, badge=badge, dim=dim), **kw)

    def stat(self, e, title, value, sub="", col=R.ACCENT, **kw):
        t, c = e.get("label") or title, colour(e.get("colour"), col)
        return Key(("stat", t, value, sub, c, self.px), lambda: R.stat(self.px, t, value, sub, c), **kw)


def build(host, k, run, entry):
    """The Key for a setup's entry (None for an empty place). An action that fails draws a red key, never a dead
    deck."""
    if not isinstance(entry, dict) or not entry.get("do"):
        return None
    a = ACTIONS.get(entry["do"])
    if a is None:
        return host.tile({}, "cross", "Not here", R.MUTED, dim=True)
    try:
        key = a.make(host, k, run, entry)
    except Exception as e:
        words = type(e).__name__
        return Key(("bad", words), lambda: R.tile(host.px, "cross", words, R.DANGER))
    if key is not None and entry.get("hold") and key.press and not key.hold:      # the user wants a hold on this key
        c = colour(entry.get("colour"), a.colour)
        key.hold, key.press, key.repeat, key.hold_s = key.press, None, False, HOLD_S
        key.ring, key.ring_col, key.ring_icon = "Hold", c, entry.get("icon") or a.icon
    return key


def build_dial(host, run, entry):
    if not isinstance(entry, dict) or entry.get("do") not in DIALS:
        return None
    try:
        d = DIALS[entry["do"]].make(host, run, entry)
    except Exception:
        return None
    if entry.get("label"):
        d.name = entry["label"]
    d.colour = colour(entry.get("colour"), d.colour)
    return d


def _n(e, name="n", default=1):
    try:
        return max(1, int(e.get(name) or default))
    except (TypeError, ValueError):
        return default


# ======== Training ================================================================================================
@action("status", "Run progress", "Training", "logo", R.ACCENT,
        "A ring with the epoch and percent while a run trains, then Finished, Paused or Failed. Press: the Training tab")
def _status(h, k, r, e):
    st, p, px = r.get("state") or "idle", r.get("progress") or {}, h.px
    press = lambda: h.go("training")
    if r.get("running") and st in ("running", "pausing", "starting"):
        frac = (p.get("percent") or 0) / 100.0
        ep = f"{p.get('epoch') or 0}/{p.get('total_epochs') or '?'}"
        c = colour(e.get("colour"), R.ACCENT)
        title = "Pausing" if st == "pausing" else (e.get("label") or "Epoch")
        return Key(("status", round(frac, 3), ep, title, c, px),
                   lambda: R.ring(px, frac, ep, f"{frac * 100:.0f}%", c, title=title), press=press)
    look = {"completed": ("check", "Finished", R.SUCCESS), "failed": ("cross", "Failed", R.DANGER),
            "stopped": ("stop", "Stopped", R.MUTED), "paused": ("pause", "Paused", R.WARNING)}.get(st)
    if look:                                             # a state's own picture, whatever the key is called
        return h.tile({}, *look, press=press)
    return h.tile(e, "logo", "Fizgig", R.ACCENT, press=press)


@action("start", "Start / Resume", "Training", "play", R.SUCCESS,
        "Starts training with the Training tab's settings, or resumes a paused run")
def _start(h, k, r, e):
    paused, on = r.get("state") == "paused", bool(r.get("running"))
    return h.tile(e, "play", "Resume" if paused else "Start", R.SUCCESS, dim=on, press=lambda: h.say(k, h.feed.start()))


@action("pause", "Pause", "Training", "pause", R.WARNING, "Pauses the run at the end of this epoch")
def _pause(h, k, r, e):
    return h.tile(e, "pause", "Pause", R.WARNING, dim=not r.get("running"),
                  press=lambda: h.say(k, h.feed.pause(), R.WARNING, R.DANGER))


@action("start_pause", "Start and Pause in one", "Training", "play", R.SUCCESS,
        "One key: Start when nothing is training, Pause while it is, Resume when it's paused")
def _start_pause(h, k, r, e):
    return (_pause if r.get("running") else _start)(h, k, r, e)


@action("stop", "Stop", "Training", "stop", R.DANGER, "Stops the run. It always needs a hold, so a knock never ends one",
        holds="Stop always needs a hold")
def _stop(h, k, r, e):
    on = bool(r.get("running"))
    return h.tile(e, "stop", "Hold to stop", R.DANGER, dim=not on, hold=(lambda: h.say(k, h.feed.stop(), R.DANGER, R.MUTED)),
                  hold_s=HOLD_STOP_S, ring="Hold to stop", ring_col=R.DANGER, ring_icon="stop")


@action("sample_now", "Previews now", "Training", "camera", R.SPECIAL, "Makes a set of previews at the next step")
def _sample_now(h, k, r, e):
    return h.tile(e, "camera", "Sample now", R.SPECIAL, dim=not r.get("running"),
                  press=lambda: h.say(k, h.feed.now("sample"), bad=R.DANGER))


@action("save_now", "Save now", "Training", "save", R.ACCENT, "Saves the LoRA as it is now")
def _save_now(h, k, r, e):
    return h.tile(e, "save", "Save now", R.ACCENT, dim=not r.get("running"),
                  press=lambda: h.say(k, h.feed.now("save"), bad=R.DANGER))


@action("queue", "Queue", "Training", "queue", R.ACCENT, "How many runs are waiting. Press: start the next one")
def _queue(h, k, r, e):
    n = h.feed.queue()
    return h.tile(e, "queue", f"Queue: {n}" if n else "Queue empty", R.ACCENT, dim=not n,
                  press=(lambda: h.say(k, h.feed.queue_next())) if n else None)


# ======== Numbers =================================================================================================
@action("loss", "Loss", "Numbers", "bars", R.ACCENT, "The loss, with a small chart of the last steps")
def _loss(h, k, r, e):
    loss, t, c = (r.get("progress") or {}).get("loss") or "–", e.get("label") or "Loss", colour(e.get("colour"), R.ACCENT)
    pts = list(h.feed.losses)
    return Key(("loss", loss, len(pts), pts[-1:], t, c, h.px), lambda: R.sparkline(h.px, t, loss, pts, c))


@action("time_left", "Time left", "Numbers", "clock", R.ACCENT, "How long the run has to go")
def _time_left(h, k, r, e):
    return h.stat(e, "Time left", (r.get("progress") or {}).get("eta") or "–")


def speed_words(r):
    sp = ((r.get("progress") or {}).get("speed") or "–").replace(" ", "")
    return (sp.replace("s/it", "").replace("s/step", "").replace("it/s", "") or "–",
            "s/step" if "s/" in sp else ("it/s" if "it/s" in sp else ""))


@action("speed", "Speed", "Numbers", "bolt", R.TEAL, "Seconds a step")
def _speed(h, k, r, e):
    return h.stat(e, "Speed", *speed_words(r), R.TEAL)


@action("step", "Step", "Numbers", "bars", R.ACCENT, "The step the run is on, out of how many")
def _step(h, k, r, e):
    p = r.get("progress") or {}
    total = p.get("total_steps")
    return h.stat(e, "Step", str(p.get("step") or "–"), f"of {total}" if total else "")


@action("lora_name", "LoRA's name", "Numbers", "tag", R.ACCENT, "The name of the LoRA being trained")
def _lora_name(h, k, r, e):
    return h.stat(e, "LoRA", str(r.get("lora") or "–"), r.get("family") or "")


@action("gpu", "GPU temperature", "Numbers", "chip", R.TEAL, "The card's temperature, with its memory under it. Red from 83°")
def _gpu(h, k, r, e):
    g = h.feed.gpu()
    t = g.get("temp")
    num = isinstance(t, (int, float))
    used = f"{g['used'] / 2 ** 30:.0f}/{g['total'] / 2 ** 30:.0f} GB" if g.get("total") else ""
    hot = num and t >= 83
    return h.stat({**e, "colour": ""} if hot else e, "GPU", f"{t:.0f}°" if num else "–", used, R.DANGER if hot else R.TEAL)


@action("gpu_memory", "GPU memory", "Numbers", "chip", R.TEAL, "How much of the card's memory is in use")
def _gpu_memory(h, k, r, e):
    g = h.feed.gpu()
    total = g.get("total") or 0
    frac = (g.get("used") or 0) / total if total else 0.0
    c, t = colour(e.get("colour"), R.TEAL), e.get("label") or "VRAM"
    v, pc = (f"{(g.get('used') or 0) / 2 ** 30:.0f} GB", f"{frac * 100:.0f}%") if total else ("", "–")
    return Key(("vram", round(frac, 2), v, t, c, h.px), lambda: R.ring(h.px, frac, pc, v, c, title=t))


@action("gpu_busy", "GPU busy", "Numbers", "chip", R.TEAL, "How hard the card is working")
def _gpu_busy(h, k, r, e):
    u = h.feed.gpu().get("util")
    num = isinstance(u, (int, float))
    c, t = colour(e.get("colour"), R.TEAL), e.get("label") or "Busy"
    return Key(("busy", u, t, c, h.px),
               lambda: R.ring(h.px, u / 100.0 if num else 0, f"{u:.0f}%" if num else "–", "", c, title=t))


@action("clock", "Clock", "Numbers", "clock", R.ACCENT, "The time and date")
def _clock(h, k, r, e):
    return h.stat(e, time.strftime("%a %d %b"), time.strftime("%H:%M"))


# ======== Pictures ================================================================================================
def prompt_name(i):
    return f"Prompt {int(i) + 1}" if str(i).isdigit() else "Preview"


def epoch_name(path):
    from fizgig.hal.feed import preview_parts
    ep = preview_parts(path)[0]
    return f"Epoch {ep}" if ep is not None else ""


def current_picture(h, r):
    """(the picture on the picture key, its caption): the newest preview, of the picked prompt if one is, or an older
    one stepped to."""
    files = h.feed.history(r, h.pick)
    if h.at and h.at not in files:
        h.at = ""
    f = h.at or (files[-1] if files else (h.feed.newest_preview(r) if not h.pick else ""))
    words = (epoch_name(f) if h.at else "") or (f"{prompt_name(h.pick)}: hold" if h.pick else "Hold: big")
    return f, words


@action("preview", "Newest preview", "Pictures", "spark", R.SPECIAL,
        "The newest preview, or the prompt picked with a Prompt key. Hold it to see it across the whole deck")
def _preview(h, k, r, e):
    f, words = current_picture(h, r)
    new = not h.at and time.time() < h.feed.preview_new_until
    if not f:
        return h.tile(e, "spark", "No previews", R.SPECIAL, dim=True, press=lambda: h.go("samples"))

    def press():
        if h.pick or h.at:
            h.pick = h.at = ""
        else:
            h.go("samples")
    words = e.get("label") or words
    return Key(("pv", f, _mtime(f), new, words, h.px), lambda: R.thumb(h.px, f, words, 0.35 if new else 0), press=press,
               wall=f)


def _mtime(f):
    try:
        return os.path.getmtime(f)
    except OSError:
        return 0


@action("prompt", "One prompt's preview", "Pictures", "grid", R.SPECIAL,
        "The newest preview of one of your prompts. Press: show it on the Newest preview key",
        [Option("n", "Which prompt", (1, 24), 1)])
def _prompt(h, k, r, e):
    latest, n = h.feed.prompts(r), _n(e)
    ids = sorted(latest)
    if n > len(ids):
        return h.tile(e, "grid", "No previews yet" if not ids and n == 1 else f"Prompt {n}", R.MUTED, dim=True)
    i = ids[n - 1]
    f, on = latest[i], h.pick == i
    words = ("● " if on else "") + (e.get("label") or prompt_name(i))

    def press():
        h.pick, h.at = ("" if on else i), ""
    return Key(("sp", f, _mtime(f), on, words, h.px), lambda: R.thumb(h.px, f, words, 0.25 if on else 0), press=press)


def step_preview(h, r, n):
    files = h.feed.history(r, h.pick)
    if not files:
        return
    i = files.index(h.at) if h.at in files else len(files) - 1
    i = max(0, min(len(files) - 1, i + n))
    h.at = "" if i == len(files) - 1 else files[i]


@action("older", "Older preview", "Pictures", "prev", R.SPECIAL,
        "Steps back through the previews: one prompt's, when a Prompt key has picked one. Hold to keep going")
def _older(h, k, r, e):
    files = h.feed.history(r, h.pick)
    first = bool(files) and h.at == files[0]
    return h.tile(e, "prev", "Older", R.SPECIAL, dim=len(files) < 2 or first, press=lambda: step_preview(h, r, -1), repeat=True)


@action("newer", "Newer preview", "Pictures", "next", R.SPECIAL, "Steps the preview forward again, up to the newest")
def _newer(h, k, r, e):
    return h.tile(e, "next", "Newer", R.SPECIAL, dim=not h.at, press=lambda: step_preview(h, r, 1), repeat=True)


# ======== Go to ===================================================================================================
@action("tab", "Open a Fizgig tab", "Go to", "folder", R.ACCENT,
        "Fizgig switches to that tab, and the deck to its page for it if it has one",
        [Option("to", "Which tab", [(t[0], t[1]) for t in TABS], "training")])
def _tab(h, k, r, e):
    t = TAB.get(e.get("to")) or TAB["training"]
    badge = None
    if t[0] == "training":
        badge = "live" if r.get("running") else ("bad" if r.get("state") == "failed" else None)
    return h.tile(e, t[2], t[1], t[3], badge=badge, press=lambda: h.go(t[0]))


@action("page", "Open a deck page", "Go to", "grid", R.ACCENT, "Shows another of this deck's pages",
        [Option("to", "Which page", "pages")], screen=False)
def _page(h, k, r, e):
    p = next((p for p in h.pages if p[0] == e.get("to")), None)
    if p is None:
        return h.tile(e, "grid", "Pick a page", R.MUTED, dim=True)
    return h.tile(e, p[2] or "grid", p[1], R.ACCENT, press=lambda: h.go_page(p[0]))


@action("home", "Home", "Go to", "home", R.MUTED, "Back to the deck's first page", screen=False)
def _home(h, k, r, e):
    return h.tile(e, "home", "Home", R.MUTED, press=lambda: h.go_page(h.pages[0][0] if h.pages else ""))


@action("back", "Back", "Go to", "prev", R.MUTED, "The page the deck showed before this one", screen=False)
def _back(h, k, r, e):
    return h.tile(e, "prev", "Back", R.MUTED, press=h.back)


@action("next_page", "Next page", "Go to", "next", R.ACCENT, "The next of the deck's pages, round to the first", screen=False)
def _next_page(h, k, r, e):
    return h.tile(e, "next", "Next page", R.ACCENT, press=lambda: h.step_page(1))


@action("prev_page", "Previous page", "Go to", "prev", R.ACCENT, "The page before this one", screen=False)
def _prev_page(h, k, r, e):
    return h.tile(e, "prev", "Previous", R.ACCENT, press=lambda: h.step_page(-1))


# ======== Studio: the open page holds the sliders; these keys send it presses and draw what it reports ================
def rgb(c):
    """The page's colour ("rgb(1, 2, 3)" / "rgba(...)" / "#rrggbb") as a tuple, or None."""
    import re
    c = (c or "").strip()
    m = re.match(r"rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)", c)
    if m:
        return tuple(int(float(x)) for x in m.groups())
    if re.match(r"^#[0-9a-fA-F]{6}$", c):
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    return None


def targets(h):
    """What the slider keys move in the mode: [(key, label, colour, block ids)] - the groups, or each block the LoRA
    has."""
    st = h.feed.studio_state()
    if h.st["side"] == "d" and not st.get("donor"):          # the donor went: back to the primary
        h.st.update(side="p", zone=0, first=0)
    has = set(st.get("primary" if h.st["side"] == "p" else "donorBlocks") or [])
    if h.st["mode"] == "groups":
        out = [(z["key"], z["label"], rgb(z.get("color")), z["ids"]) for z in st.get("zones") or []]
        return [t for t in out if not has or has.intersection(t[3])]
    return [("b:" + b["id"], b["label"], rgb(b.get("color")), [b["id"]]) for b in st.get("blocks") or []
            if not has or b["id"] in has]


def slider_value(h, ids):
    """A group's value (its blocks' mean, on that side) and whether any of its blocks is on."""
    vals, i = h.feed.studio_state().get("vals") or {}, (0, 1) if h.st["side"] == "p" else (2, 3)
    vs = [vals[x] for x in ids if x in vals]
    if not vs:
        return 1.0, True
    return sum(v[i[1]] for v in vs) / len(vs), any(v[i[0]] for v in vs)


def _ready(h):
    return bool(h.feed.studio_state().get("ready"))


def _cmd(t):
    return {"zone": t[0]} if t[0][:2] != "b:" else {"block": t[0][2:]}


def _slider_colour(h, t):
    return t[2] or (R.SPECIAL if h.st["side"] == "d" else R.ACCENT)


def _picked(h):
    tg = targets(h)
    if not tg:
        return None, []
    h.st["zone"] %= len(tg)
    return tg[h.st["zone"]], tg


def _nth(h, e):
    tg, i = targets(h), h.st["first"] + _n(e) - 1
    if h.st["first"] and h.st["first"] >= len(tg):
        h.st["first"], i = 0, _n(e) - 1
    return tg[i] if i < len(tg) else None


def _nudge_key(h, e, t, up):
    if t is None or not _ready(h):
        return h.tile(e, "plus" if up else "minus", "", R.MUTED, dim=True)
    col = _slider_colour(h, t)
    return h.tile(e, "plus" if up else "minus", f"{'+' if up else '-'}{STEP:g}", col, repeat=True,
                  press=lambda: h.feed.studio_send(op="nudge", side=h.st["side"], delta=STEP if up else -STEP, **_cmd(t)))


def _value_key(h, k, e, t):
    if t is None or not _ready(h):
        return h.tile(e, "sliders", "", R.MUTED, dim=True)
    col, side = colour(e.get("colour"), _slider_colour(h, t)), h.st["side"]
    val, on = slider_value(h, t[3])
    sub, name = ("Donor: " if side == "d" else "") + "tap on/off, hold 1", e.get("label") or t[1]
    return Key(("st-z", t[0], side, name, round(val, 3), on, col, h.px), lambda: R.zone(h.px, name, val, on, col, sub),
               tap=lambda: h.feed.studio_send(op="toggle", side=side, **_cmd(t)),
               hold=lambda: (h.feed.studio_send(op="one", side=side, **_cmd(t)), h.message(k, "Back to 1", col)),
               hold_s=HOLD_S, ring="Back to 1", ring_col=col, ring_icon="check")


@action("group", "Picked group's value", "Studio sliders", "sliders", R.SPECIAL,
        "The slider group the - and + keys move, and its value. Tap: on or off. Hold: back to 1. Before Studio has "
        "started, it opens or starts it", holds="Holding it already puts it back to 1")
def _group(h, k, r, e):
    st, sst = h.feed.studio_state(), h.feed.studio_status()
    if not st.get("zones") and not st.get("blocks"):
        return h.tile(e, "sliders", "Open Studio", R.SPECIAL, press=lambda: h.go("studio"))
    if not st.get("ready"):
        return _studio_start(h, k, r, e)
    t, _all = _picked(h)
    return _value_key(h, k, e, t) if t else h.tile(e, "sliders", "No blocks", R.MUTED, dim=True)


@action("group_down", "Picked group -", "Studio sliders", "minus", R.SPECIAL, "Turns the picked group down by 0.05. Hold to keep going")
def _group_down(h, k, r, e):
    return _nudge_key(h, e, _picked(h)[0], False)


@action("group_up", "Picked group +", "Studio sliders", "plus", R.SPECIAL, "Turns the picked group up by 0.05. Hold to keep going")
def _group_up(h, k, r, e):
    return _nudge_key(h, e, _picked(h)[0], True)


def _group_step(h, e, n):
    t, tg = _picked(h)
    if not t or not _ready(h):
        return h.tile(e, "prev" if n < 0 else "next", "", R.MUTED, dim=True)
    many, name = len(tg) > 1, tg[(h.st["zone"] + n) % len(tg)][1]
    col, words = colour(e.get("colour"), _slider_colour(h, t)), e.get("label") or (name if len(tg) > 1 else "")

    def press():
        h.st["zone"] += n
    return Key(("st-nav", n, words, col, h.px), lambda: R.nav(h.px, "prev" if n < 0 else "next", words, col, dim=not many),
               press=press, repeat=True)


@action("group_prev", "Previous group", "Studio sliders", "prev", R.SPECIAL, "Picks the group before this one")
def _group_prev(h, k, r, e):
    return _group_step(h, e, -1)


@action("group_next", "Next group", "Studio sliders", "next", R.SPECIAL, "Picks the next group")
def _group_next(h, k, r, e):
    return _group_step(h, e, 1)


_N = [Option("n", "Which slider", (1, 32), 1)]


@action("slider", "A slider's value", "Studio sliders", "sliders", R.SPECIAL,
        "One slider group of its own: its value. Tap: on or off. Hold: back to 1", _N, holds="Holding it already puts it back to 1")
def _slider(h, k, r, e):
    return _value_key(h, k, e, _nth(h, e))


@action("slider_up", "A slider +", "Studio sliders", "plus", R.SPECIAL, "Turns that slider up by 0.05. Hold to keep going", _N)
def _slider_up(h, k, r, e):
    return _nudge_key(h, e, _nth(h, e), True)


@action("slider_down", "A slider -", "Studio sliders", "minus", R.SPECIAL, "Turns that slider down by 0.05. Hold to keep going", _N)
def _slider_down(h, k, r, e):
    return _nudge_key(h, e, _nth(h, e), False)


@action("more_sliders", "More sliders", "Studio sliders", "next", R.SPECIAL,
        "The next sliders on the A slider keys, when the model has more than the deck shows",
        [Option("n", "Sliders at a time", (1, 16), 7)])
def _more_sliders(h, k, r, e):
    n, total = _n(e, default=7), len(targets(h))
    many = _ready(h) and total > n
    a = h.st["first"]

    def press():
        h.st["first"] = a + n if a + n < total else 0
    return h.tile(e, "next", f"{a + 1}-{min(total, a + n)} of {total}" if many else "Sliders", R.SPECIAL, dim=not many,
                  press=press if many else None)


@action("slider_mode", "Groups / Blocks", "Studio sliders", "layers", R.ACCENT,
        "What the sliders move: groups or single blocks, of the primary LoRA or the donor")
def _slider_mode(h, k, r, e):
    donor = h.st["side"] == "d"
    words = ("Groups" if h.st["mode"] == "groups" else "Blocks") + (": donor" if donor else "")
    if not _ready(h):
        return h.tile(e, "layers", words, R.MUTED, dim=True)

    def press():
        modes = [("groups", "p"), ("blocks", "p")]
        if h.feed.studio_state().get("donor"):
            modes += [("groups", "d"), ("blocks", "d")]
        cur = (h.st["mode"], h.st["side"])
        nxt = modes[(modes.index(cur) + 1) % len(modes)] if cur in modes else modes[0]
        h.st.update(mode=nxt[0], side=nxt[1], zone=0, first=0)
    e = {**e, "label": ""}                               # its word says which mode it is in
    return h.tile(e, "layers", words, R.SPECIAL if donor else R.ACCENT, press=press)


def studio_pictures(h):
    """(baseline, tweaked, busy, frac, new): Studio's pair and how its render is going."""
    f, sst = h.feed, h.feed.studio_status()
    shown, now = sst.get("shown") or 0, time.time()
    if shown != h.st["shown"]:
        if h.st["shown"]:
            h.st["new_until"] = now + 1.2                 # a new render: it flashes
        h.st["shown"] = shown
    busy = sst.get("state") == "loading" or bool(sst.get("rendering")) or bool(sst.get("pending"))
    prog = sst.get("progress")
    frac = prog[0] / prog[1] if prog and prog[1] else None
    return f.studio_image("baseline"), f.studio_image("tweaked"), busy, frac, now < h.st["new_until"]


def _flip(h):
    h.st["show"] = "tweaked" if h.st["show"] == "baseline" else "baseline"


@action("studio_picture", "Studio's picture", "Studio", "spark", R.SPECIAL,
        "The tweaked render. Tap: Baseline or Tweaked. Hold it to see it across the whole deck, with an A/B key")
def _studio_picture(h, k, r, e):
    base, tw, busy, frac, new = studio_pictures(h)
    show_b = h.st["show"] == "baseline" and bool(base)
    pic, other, word = (base, tw, "Baseline") if show_b else (tw, base, "Tweaked")
    now = time.time()
    spin = (round(now * 6) if frac is None else round(frac, 2)) if busy else None

    def draw():
        im = R.thumb(h.px, pic, f"{word}: hold", 0.35 if new and not show_b else 0) if pic else \
            R.tile(h.px, "spark", word, R.SPECIAL, dim=True)
        return R.spinner(im, now, frac) if busy else im
    return Key(("st-pic", pic, h.st["shown"], spin, new, word, h.px), draw, wall=pic or None, alt=other or None,
               press=(lambda: _flip(h)) if base else None, labels={base: "Baseline", tw: "Tweaked"})


@action("studio_baseline", "Studio's baseline", "Studio", "spark", R.SPECIAL,
        "The render without your tweaks. Press: show it on the Studio's picture key")
def _studio_baseline(h, k, r, e):
    base = studio_pictures(h)[0]
    on = h.st["show"] == "baseline" and bool(base)
    if not base:
        return h.tile(e, "spark", "Baseline", R.SPECIAL, dim=True)
    word = ("● " if on else "") + (e.get("label") or "Baseline")
    return Key(("st-b", base, h.st["shown"], word, h.px), lambda: R.thumb(h.px, base, word, 0.25 if on else 0),
               press=lambda: _flip(h))


@action("studio_start", "Start Studio", "Studio", "play", R.SUCCESS, "Loads the model and your LoRA, as Studio's own Start does")
def _studio_start(h, k, r, e):
    sst = h.feed.studio_status()
    now = time.time()
    if sst.get("state") == "loading":
        return Key(("st-load", round(now * 6), h.px), lambda: R.spinner(R.tile(h.px, "sliders", "Loading", R.SPECIAL), now))
    if _ready(h):
        return h.tile(e, "play", "Started", R.MUTED, dim=True)
    if not h.feed.studio_state().get("blocks"):
        return h.tile(e, "sliders", "Open Studio", R.SPECIAL, press=lambda: h.go("studio"))
    return h.tile(e, "play", "Start", R.SUCCESS,
                  press=lambda: (h.feed.studio_send(op="start"), h.message(k, "Starting", R.SUCCESS)))


def _count_key(op, word, none):
    def make(h, k, r, e):
        n = (h.feed.studio_state().get(op) or 0) if _ready(h) else 0
        return h.tile(e, op, f"{word} {n}" if n else word, R.ACCENT, dim=not n,
                      press=lambda: h.feed.studio_send(op=op) if n else h.message(k, none, R.MUTED))
    return make


action("undo", "Undo", "Studio", "undo", R.ACCENT, "Takes back the last slider change")(_count_key("undo", "Undo", "Nothing to undo"))
action("redo", "Redo", "Studio", "redo", R.ACCENT, "Puts it back")(_count_key("redo", "Redo", "Nothing to redo"))


@action("lucky", "I'm feeling lucky", "Studio", "dice", R.SPECIAL, "Rolls the sliders at random")
def _lucky(h, k, r, e):
    ok = _ready(h)
    return h.tile(e, "dice", "Lucky", R.SPECIAL, dim=not ok,
                  press=(lambda: (h.feed.studio_send(op="lucky"), h.message(k, "Rolled", R.SPECIAL, 0.8))) if ok else None)


@action("freeze", "Freeze tweaked", "Studio", "lock", R.TEAL, "Keeps the sliders you have moved as they are. Again: lets them go")
def _freeze(h, k, r, e):
    st = h.feed.studio_state() if _ready(h) else {}
    fresh, frozen = st.get("fresh") or 0, st.get("frozen") or 0
    if fresh:
        return h.tile(e, "lock", f"Freeze {fresh}", R.TEAL, press=lambda: h.feed.studio_send(op="freeze", on=True))
    if frozen:
        return h.tile(e, "unlock", f"Unfreeze {frozen}", R.TEAL, press=lambda: h.feed.studio_send(op="freeze", on=False))
    return h.tile(e, "lock", "Freeze", R.TEAL, dim=True)


@action("studio_reset", "Reset every slider", "Studio", "reset", R.WARNING, "Every slider back to 1. It needs a hold",
        holds="Reset always needs a hold")
def _studio_reset(h, k, r, e):
    ok = _ready(h)
    return h.tile(e, "reset", "Hold: reset", R.WARNING, dim=not ok, hold=(
        lambda: ok and (h.feed.studio_send(op="reset"), h.message(k, "All back to 1", R.WARNING))),
        hold_s=HOLD_STOP_S, ring="Reset all", ring_col=R.WARNING, ring_icon="reset")


@action("studio_save", "Save the repaired LoRA", "Studio", "save", R.SUCCESS,
        "Saves under the name in Studio's box. It needs a hold", holds="Saving always needs a hold")
def _studio_save(h, k, r, e):
    ok = _ready(h)

    def save():
        if not ok:
            return
        h.st.update(saving=time.time(), save_msg=h.feed.studio_state().get("saveMsg") or "", save_key=k)
        h.feed.studio_send(op="save")
        h.message(k, "Saving", R.SUCCESS, 3.0)
    return h.tile(e, "save", "Hold: save", R.SUCCESS, dim=not ok, hold=save, hold_s=HOLD_STOP_S, ring="Save LoRA",
                  ring_col=R.SUCCESS, ring_icon="save")


def watch_save(h):
    """After Hold: save - the page's answer: saved (a green wave), or a file of that name is there already."""
    if not h.st["saving"]:
        return
    msg, k = h.feed.studio_state().get("saveMsg") or "", h.st["save_key"]
    if msg == h.st["save_msg"]:
        if time.time() - h.st["saving"] > 120:
            h.st["saving"] = 0.0
        return
    h.st["save_msg"] = msg
    if msg.startswith("Saved"):
        h.st["saving"] = 0.0
        h.celebrate(R.SUCCESS)
        h.message(k, "Saved", R.SUCCESS, 2.5)
    elif "already" in msg:
        h.st["saving"] = 0.0
        h.go("studio")
        h.message(k, "Name taken: see screen", R.WARNING, 3.0)


# ======== This deck ===============================================================================================
@action("text", "Just a label", "This deck", "tag", R.MUTED, "Your own words and icon. It does nothing when pressed")
def _text(h, k, r, e):
    return h.tile(e, "tag", "Label", R.MUTED)


@action("brighter", "Brighter", "This deck", "sun", R.WARNING, "Turns the deck's light up", screen=False)
def _brighter(h, k, r, e):
    return h.tile(e, "sun", f"{h.level()}%", R.WARNING, press=lambda: h.step_brightness(10), repeat=True)


@action("dimmer", "Dimmer", "This deck", "moon", R.WARNING, "Turns the deck's light down", screen=False)
def _dimmer(h, k, r, e):
    return h.tile(e, "moon", f"{h.level()}%", R.WARNING, press=lambda: h.step_brightness(-10), repeat=True)


@action("sleep", "Dim now", "This deck", "moon", R.MUTED, "Dims the deck until you press a key", screen=False)
def _sleep(h, k, r, e):
    return h.tile(e, "moon", "Sleep", R.MUTED, press=h.sleep)


# ======== Dials ===================================================================================================
def _slider_dial(h, t):
    if t is None or not _ready(h):
        return Dial("Studio", "–", R.MUTED)
    val, on = slider_value(h, t[3])
    side = h.st["side"]
    return Dial(t[1], f"{val:.2f}" if on else "Off", _slider_colour(h, t),
                turn=lambda n: h.feed.studio_send(op="nudge", side=side, delta=round(STEP * n, 2), **_cmd(t)),
                press=lambda: h.feed.studio_send(op="one", side=side, **_cmd(t)), frac=(max(-3, min(3, val)) + 3) / 6)


@dial("slider", "A Studio slider", "Turn: that slider up or down. Press: back to 1", _N)
def _d_slider(h, r, e):
    return _slider_dial(h, _nth(h, e))


@dial("group", "The picked group", "Turn: the picked group's slider. Press: back to 1")
def _d_group(h, r, e):
    return _slider_dial(h, _picked(h)[0])


@dial("group_pick", "Pick a group", "Turn: which group is picked. Press: groups or blocks")
def _d_group_pick(h, r, e):
    t, tg = _picked(h)
    if not t or not _ready(h):
        return Dial("Group", "–", R.MUTED)

    def turn(n):
        h.st["zone"] += n
    return Dial("Group", t[1], _slider_colour(h, t), turn=turn, press=_slider_mode(h, 0, r, {}).press,
                frac=(h.st["zone"] + 1) / len(tg))


@dial("history", "Older / newer previews", "Turn: step through the epochs' previews. Press: the newest")
def _d_history(h, r, e):
    files = h.feed.history(r, h.pick)
    i = files.index(h.at) if h.at in files else len(files) - 1

    def press():
        h.at = h.pick = ""
    f = files[i] if files else ""
    return Dial("Previews", (epoch_name(f) or "Newest") if h.at else ("Newest" if files else "–"), R.SPECIAL,
                turn=lambda n: step_preview(h, r, n), press=press, frac=(i + 1) / len(files) if files else None)


@dial("pages", "The deck's pages", "Turn: the next or previous page. Press: Home")
def _d_pages(h, r, e):
    cur = next((p[1] for p in h.pages if p[0] == getattr(h, "page", "")), "")
    return Dial("Page", cur, R.ACCENT, turn=lambda n: h.step_page(1 if n > 0 else -1),
                press=lambda: h.go_page(h.pages[0][0] if h.pages else ""))


@dial("brightness", "Brightness", "Turn: the deck's light. Press: dim it now")
def _d_brightness(h, r, e):
    return Dial("Light", f"{h.level()}%", R.WARNING, turn=lambda n: h.step_brightness(5 * n), press=h.sleep, frac=h.level() / 100)


@dial("progress", "Run progress", "Shows the epoch and percent. Press: the Training tab")
def _d_progress(h, r, e):
    p = r.get("progress") or {}
    on = r.get("running")
    return Dial("Epoch", f"{p.get('epoch') or 0}/{p.get('total_epochs') or '?'}" if on else "Not training", R.ACCENT,
                press=lambda: h.go("training"), frac=(p.get("percent") or 0) / 100 if on else None)


def sig(entry):
    """An entry as something hashable."""
    return json.dumps(entry, sort_keys=True)
