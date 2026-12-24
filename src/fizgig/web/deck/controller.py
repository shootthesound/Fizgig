"""Fizgig on a key deck: a background thread for each deck switched on in Preferences, which draws the pages of its
setup (hal/setups.py) and acts on its keys (hal/keys.py). Every action goes through Fizgig's own API on this computer
(the same checks the page makes). Studio's sliders live in the open page, so its keys go to the page
(server.deck_studio_send) and the deck draws what the page reports.

The touches: a colour wave says hello when the deck connects; a picture key held fills the whole deck; Stop is
hold-to-stop (a ring fills, nothing fires on a tap); a run's end gets a green wave and its last preview across the deck;
the deck dims after some quiet minutes and the first press only wakes it. While the editor is open on a deck's setup,
the deck shows the page being edited and a press picks that key in the editor instead of acting."""
import threading
import time

from fizgig.hal import keys as K, setups
from fizgig.hal.device import DIAL, KEY, STRIP, TOUCH
from fizgig.hal.feed import FEED
from fizgig.hal.keys import HOLD_S, HOLD_STOP_S, STEP, Key, KeyHost           # noqa: F401 (their home is hal/keys.py)
from fizgig.web.deck import render as R

WALL_HOLD_S = 0.35           # a picture key held this long shows the picture across the deck
DIM_LEVEL = 12
REPEAT_AFTER_S, REPEAT_EVERY_S = 0.4, 0.09  # a held - / + repeats
EDIT_FOR_S = 4.0             # the editor says it is still open every second or so; without a word this long, it isn't


class DeckController(KeyHost):
    """One deck. source(cols, rows) -> (setup, a warning or ""): read again every second, so an edit shows at once."""

    def __init__(self, device, source, feed=FEED, level=70, dim_after=600, tab="", follow=True, hello=True, on_level=None):
        super().__init__(feed, device.grid.px)
        self.deck, self.source = device, source
        self.grid = device.grid
        self._level, self.dim_after, self.on_level = level, dim_after, on_level
        self.status, self.warning = "", ""
        self.follow, self._hello_first = follow, hello
        self.setup, self._setup_at = None, 0.0
        self.page, self._was = "", []
        self._stop = threading.Event()
        self._sent = {}                        # key -> sig last drawn
        self._down = {}                        # key -> press time (held keys)
        self._fired = set()                    # held keys whose hold already fired
        self._flash = {}                       # key -> until (a press's highlight)
        self._msg = {}                         # key -> (text, colour, until): a short message on a key
        self._last_press = time.time()
        self._dim = False
        self._overlay = None                   # (until, {key: image}): the preview wall over a page
        self._view = None                      # the preview viewer while a picture key is held: picture, zoom, centre
        self._rep = {}                         # key -> next repeat time (a held - / +)
        self._ends = feed.ends
        self._page_seen = 0.0                  # the page's last tab switch the deck has followed
        self._start_tab = tab
        self._edit = None                      # {"until", "page", "sel", "seq", "pressed"} while the editor is open
        self._strips = [s for s in device.surfaces if s.kind == STRIP]
        self.dial_count = sum(1 for i in device.inputs if i.kind == DIAL)
        self._load(force=True)
        self.page = self._page_for(tab) or self.pages[0][0]

    # ---- the setup ----------------------------------------------------------------------------------------------
    def _load(self, force=False):
        now = time.time()
        if not force and now - self._setup_at < 1.0:
            return
        self._setup_at = now
        s, self.warning = self.source(self.grid.cols, self.grid.rows)
        if s == self.setup:
            return
        self.setup = s
        self._forget_held()
        self._pages = {p["id"]: p for p in s["pages"]}
        self.pages = [(p["id"], p["name"], (K.TAB[p["tab"]][2] if p.get("tab") in K.TAB else
                                            "home" if i == 0 else "grid")) for i, p in enumerate(s["pages"])]
        self._keymap = {pid: {int(c) + int(r) * self.grid.cols: e for pos, e in p["keys"].items()
                              for c, r in [pos.split(",")] if int(c) < self.grid.cols and int(r) < self.grid.rows}
                        for pid, p in self._pages.items()}
        if self.page not in self._pages:
            self.page = self.pages[0][0]

    def _page_for(self, tab):
        return next((p["id"] for p in self.setup["pages"] if tab and p.get("tab") == tab), "")

    def _show(self, page):
        if page != self.page:
            self.page = page
            self._forget_held()

    def _forget_held(self):
        """The keys under a held finger changed: it does nothing more until it lets go (it could be on Stop now)."""
        self._fired.update(self._down)
        self._rep.clear()

    # ---- what a key may do to the deck (KeyHost) ------------------------------------------------------------------
    def message(self, k, text, col=R.ACCENT, secs=1.6):
        self._msg[k] = (text, col, time.time() + secs)

    def celebrate(self, col):
        self._hello(col, 0.9)

    def go(self, tab):
        self.feed.show_tab(tab)
        page = self._page_for(tab)
        if page:
            self.go_page(page)

    def go_page(self, page):
        if page in self._pages and page != self.page:
            self._was = (self._was + [self.page])[-20:]
            self._show(page)

    def back(self):
        while self._was:
            p = self._was.pop()
            if p in self._pages and p != self.page:
                return self._show(p)
        self._show(self.pages[0][0])

    def step_page(self, n):
        ids = [p[0] for p in self.pages]
        self.go_page(ids[(ids.index(self.page) + n) % len(ids)])

    def level(self):
        return self._level

    def set_level(self, v, say=False):
        self._level = max(10, min(100, int(v)))
        if not self._dim:
            self.deck.brightness(self._level)
        if say and self.on_level:
            self.on_level(self._level)

    def step_brightness(self, n):
        self.set_level(self._level + n, say=True)

    def sleep(self):
        self._last_press = 0.0
        self._dim = True
        self.deck.brightness(DIM_LEVEL)

    # ---- the editor's side ----------------------------------------------------------------------------------------
    def editing(self, page, sel):
        """The editor is open on this deck's setup: show `page` with key `sel` outlined. Returns the last key pressed
        on the deck as [count, key], for the editor to pick."""
        now = time.time()
        if self._edit is None or self._edit["until"] < now:
            self._edit = {"seq": 0, "pressed": -1}
            self._view = self._overlay = None
        self._edit.update(until=now + EDIT_FOR_S, page=page, sel=sel)
        self._last_press = now                          # awake while it is being worked on
        return [self._edit["seq"], self._edit["pressed"]]

    def _editing(self):
        e = self._edit
        if e and e["until"] < time.time():
            self._edit = e = None
            self._sent.clear()
        return e

    # ---- life ---------------------------------------------------------------------------------------------------
    def run(self):
        """Until stop() or the deck goes away. Returns why it ended ("" = it was asked to)."""
        why, d = "", self.deck
        try:
            d.brightness(self._level)
            self._page_seen = self._tab_now().get("at", 0)
            if self._hello_first:
                self._hello()
            while not self._stop.is_set():
                self.tick()
        except Exception as e:                          # unplugged, or another program took it
            why = f"Disconnected ({type(e).__name__}): plug it in again"
        return why

    def stop(self):
        self._stop.set()

    def _tab_now(self):
        if not self.follow:
            return {}
        from fizgig.web import server
        return server._page_tab

    def _follow_page(self):
        """Fizgig's page switched tab (a mouse click, the keyboard, or a deck key's own switch): the deck shows its page
        for that tab, or Home for a tab without one. Not while a key is held or the viewer is up."""
        pt = self._tab_now()
        if pt.get("at", 0) <= self._page_seen or self._down or self._view is not None:
            return
        self._page_seen = pt["at"]
        if self.setup.get("follow", True):
            self.go_page(self._page_for(pt.get("tab")) or self.pages[0][0])

    def tick(self, timeout_ms=40):
        self._load()
        ed = self._editing()
        if ed:
            self._page_seen = self._tab_now().get("at", 0)
            self._forget_held()                         # a hold under way when the editor opened doesn't finish
            if ed["page"] in self._pages:
                self._show(ed["page"])
        else:
            self._follow_page()
        r = self.feed.run()
        self._watch_run(r)
        K.watch_save(self)
        for ev in self.deck.poll(timeout_ms):
            self._on_event(ev)
        now, keys = time.time(), None
        for k, at in list(self._rep.items()):       # a held - / +: again, every so often
            if k in self._down and now >= at:
                spec = (keys := keys or self.keys(r)).get(k)
                if spec and spec.repeat and spec.press:
                    self._do(k, spec.press)
                self._rep[k] = now + REPEAT_EVERY_S
        for k, t0 in list(self._down.items()):     # holds in progress: their rings, and firing when long enough
            if k in self._fired:
                continue
            spec = (keys := keys or self.keys(r)).get(k)
            if spec and spec.hold and now - t0 >= spec.hold_s:
                self._fired.add(k)
                self._do(k, spec.hold)
            elif spec and spec.wall and not spec.hold and now - t0 >= WALL_HOLD_S:
                self._fired.add(k)
                self._open_view(spec.wall, k, spec.alt, spec.labels)
        quiet = self.dim_after and now - self._last_press > self.dim_after and not r.get("running")
        if self._last_press and bool(quiet) != self._dim:
            self._dim = bool(quiet)
            self.deck.brightness(DIM_LEVEL if quiet else self._level)
        self._draw(r)

    def keys(self, r=None):
        """{key: Key} of the page on show."""
        r = r or self.feed.run()
        out = {}
        for k, e in self._keymap.get(self.page, {}).items():
            spec = K.build(self, k, r, e)
            if spec is not None:
                out[k] = spec
        return out

    def dials(self, r):
        page = self._pages.get(self.page) or {}
        ds = page.get("dials") or []
        if not any(ds):                                 # a page without its own: Home's
            ds = self.setup["pages"][0].get("dials") or []
        return [K.build_dial(self, r, ds[i]) if i < len(ds) else None for i in range(self.dial_count)]

    def _do(self, k, what):
        try:
            what()
        except Exception as e:
            self.message(k, str(e)[:22] or "Didn't work", R.DANGER)

    # ---- presses ------------------------------------------------------------------------------------------------
    def _on_event(self, ev):
        if ev.kind == KEY and 0 <= ev.id < self.grid.count:
            (self._on_down if ev.down else self._on_up)(ev.id)
        elif ev.kind == DIAL and not ev.steps and not ev.down:
            return                                      # a dial let go: its press was the thing
        elif ev.kind == DIAL or (ev.kind == TOUCH and ev.phase == "down" and self.dial_count):
            i = ev.id
            if ev.kind == TOUCH:                        # the strip above a dial: the same as pressing it
                s = self.deck.surface(ev.surface)
                i = ev.x * self.dial_count // s.width if s else 0
            if self._wake() or self._edit:
                return
            ds = self.dials(self.feed.run())
            d = ds[i] if 0 <= i < len(ds) else None
            if d and ev.steps and d.turn:
                self._do(-1, lambda: d.turn(ev.steps))
            elif d and (ev.down or ev.kind == TOUCH) and d.press:
                self._do(-1, d.press)

    def _wake(self):
        """The first press or turn on a dimmed deck only wakes it."""
        self._last_press = time.time()
        if self._dim:
            self._dim = False
            self.deck.brightness(self._level)
            return True
        return False

    def _on_down(self, k):
        woke = self._wake()
        self._down[k] = time.time()
        ed = self._editing()
        if ed:                                   # the editor is open: the press picks the key there
            self._fired.add(k)
            self._flash[k] = time.time() + 0.12
            ed["seq"] += 1
            ed["pressed"] = k
            return
        if woke:
            self._fired.add(k)
            return
        if self._view is not None and k != self._view["held"]:     # the viewer open: its controls, nothing else
            self._fired.add(k)
            act = self._view["controls"].get(k)
            if act:
                self._view_move(act)
            return
        self._fired.discard(k)
        self._flash[k] = time.time() + 0.12
        spec = self.keys().get(k)
        if spec and spec.repeat and spec.press:  # - / +: at once, then again while held
            self._fired.add(k)
            self._rep[k] = time.time() + REPEAT_AFTER_S
            self._do(k, spec.press)

    def _on_up(self, k):
        t0 = self._down.pop(k, None)
        self._rep.pop(k, None)
        if self._view is not None and k == self._view["held"]:     # the held preview let go: back to the page
            self._view = None
            self._overlay = None
        if k in self._fired:
            self._fired.discard(k)
            return
        if t0 is None or self._editing():
            return
        spec = self.keys().get(k)
        if spec is None:
            return
        if spec.hold:                            # a hold-to key let go early: its tap, or nothing fires
            if spec.tap:
                self._do(k, spec.tap)
            else:
                self.message(k, "Hold it", R.WARNING)
        elif spec.press:
            self._do(k, spec.press)

    # ---- drawing ------------------------------------------------------------------------------------------------
    def _draw(self, r):
        d, px = self.deck, self.grid.px
        now = time.time()
        if self._strips:
            self._draw_strip(r)
        if self._overlay:
            until, imgs = self._overlay
            if until != "held" and now > until:
                self._overlay = None
            else:
                for k, im in imgs.items():
                    if self._sent.get(k) != ("ov", id(im)):
                        d.draw(k, im)
                        self._sent[k] = ("ov", id(im))
                return
        keys = self.keys(r)
        sel = self._edit["sel"] if self._edit else None
        for k in range(self.grid.count):
            sig, draw = self.key_look(k, keys.get(k), now)
            if self._sent.get(k) != (sig, sel == k):
                im = draw()
                d.draw(k, outlined(im) if sel == k else im)
                self._sent[k] = (sig, sel == k)

    def key_look(self, k, spec, now):
        """(sig, draw) of a key as it is this moment: its picture, a hold's ring, a message, a press's highlight."""
        px = self.grid.px
        if spec is None:
            return ("blank",), lambda: R.finish(R.canvas(px, top=R.BG)[0], px)
        held = self._down.get(k)
        # a hold key's ring fills while it's held (from a moment in, so a tap doesn't flash it)
        ring = (now - held) / spec.hold_s if (spec.hold and held and k not in self._fired and now - held > 0.15) else None
        msg = self._msg.get(k)
        if ring is not None:
            ring = min(1.0, ring)
            return ("ring", spec.ring, round(ring, 2)), lambda: R.hold_ring(px, ring, spec.ring, spec.ring_col or R.DANGER, spec.ring_icon)
        if msg and msg[2] > now:
            return ("msg", msg[0]), lambda: R.message(px, msg[0], msg[1])
        pressed = self._flash.get(k, 0) > now
        return (spec.sig, pressed), lambda: R.pressed(spec.draw()) if pressed else spec.draw()

    def _draw_strip(self, r):
        for s in self._strips:
            if self.dial_count:
                ds = self.dials(r)
                sig = tuple((d.name, d.value, d.colour, None if d.frac is None else round(d.frac, 2)) if d else None for d in ds)
                if self._sent.get(("strip", s.id)) != sig:
                    self.deck.draw(s.id, R.dial_strip(s.width, s.height, ds))
                    self._sent[("strip", s.id)] = sig
            else:                                       # a small screen with no dials under it: the run, in a line
                d = K.DIALS["progress"].make(self, r, {})
                name = str(r.get("lora") or "Fizgig") if r.get("running") else "Fizgig"
                sig = (name, d.value, None if d.frac is None else round(d.frac, 2))
                if self._sent.get(("strip", s.id)) != sig:
                    d.name = name
                    self.deck.draw(s.id, R.dial_strip(s.width, s.height, [d]))
                    self._sent[("strip", s.id)] = sig

    # ---- animations ---------------------------------------------------------------------------------------------
    def _hello(self, col=R.ACCENT, secs=1.1):
        g, t0 = self.grid, time.time()
        while time.time() - t0 < secs and not self._stop.is_set():
            for k, im in R.colour_wave(g.cols, g.rows, g.px, (time.time() - t0) / secs, col).items():
                self.deck.draw(k, im)
        self._sent.clear()

    def _show_wall(self, path, secs=4.0):
        """The picture across the deck for a few seconds (a run's end)."""
        g = self.grid
        imgs, _c = R.wall(path, g.cols, g.rows, g.px, gap=g.px // 4)   # the bezels
        if imgs:
            self._overlay = (time.time() + secs, imgs)

    def _watch_run(self, r):
        """A run's end: the celebration (a failed run turns the status key red by itself)."""
        if self.feed.ends == self._ends:
            return
        self._ends = self.feed.ends
        if self.feed.ended == "completed" and not self._edit:
            self._hello(R.SUCCESS, 1.3)
            pv = self.feed.newest_preview(r, force=True)
            if pv:
                self._show_wall(pv, secs=5.0)

    # the picture viewer: while a picture key is held, the picture fills the deck; four other keys move it (to see what a
    # bezel hides), two zoom, and one swaps to the other picture of a pair (A/B)
    def view_controls(self, held, alt):
        g = self.grid
        free = [k for k in range((g.rows - 1) * g.cols, g.count) if k != held][-4:]      # the bottom row's right-hand four
        zoom = [k for k in (g.cols - 1, 2 * g.cols - 1) if k < g.count and k != held and k not in free]
        rest = [k for k in range(g.count) if k != held and k not in free and k not in zoom and k != 0]
        acts = {}
        for act in ("left", "right", "up", "down"):
            pool = free or rest
            if pool:
                acts[pool.pop(0)] = act
        for act in ("in", "out"):
            pool = zoom or rest
            if pool:
                acts[pool.pop(0)] = act
        if alt and held != 0:
            acts[0] = "swap"
        return acts

    def _open_view(self, path, held, alt=None, labels=None):
        self._view = {"path": path, "held": held, "zoom": 1.0, "cx": 0.5, "cy": 0.5, "alt": alt, "labels": labels or {},
                      "controls": self.view_controls(held, alt)}
        self._render_view()

    def _view_move(self, act):
        v = self._view
        step = 0.12 / v["zoom"]
        if act in ("left", "right"):
            v["cx"] += step if act == "right" else -step
        elif act in ("up", "down"):
            v["cy"] += step if act == "down" else -step
        elif act == "in":
            v["zoom"] = min(6.0, v["zoom"] * 1.4)
        elif act == "out":
            v["zoom"] = max(1.0, v["zoom"] / 1.4)
        elif act == "swap" and v["alt"]:
            v["path"], v["alt"] = v["alt"], v["path"]
        self._render_view()

    def _render_view(self):
        v, g = self._view, self.grid
        imgs, (v["cx"], v["cy"]) = R.wall(v["path"], g.cols, g.rows, g.px, gap=g.px // 4, zoom=v["zoom"], cx=v["cx"], cy=v["cy"])
        if not imgs:
            self._view = None
            return
        for k, act in v["controls"].items():
            imgs[k] = R.control_mark(imgs[k], act, v["labels"].get(v["path"], "") if act == "swap" else "")
        self._overlay = ("held", imgs)


def outlined(im):
    """The key picked in the editor: a bright border."""
    from PIL import ImageDraw
    im = im.copy()
    w = max(2, im.width // 18)
    ImageDraw.Draw(im).rectangle([0, 0, im.width - 1, im.height - 1], outline=(255, 255, 255), width=w)
    return im


def draw_page(setup, page, cols, rows, px, feed):
    """{key: PIL image} of one of a setup's pages, as the editor shows it."""
    from fizgig.hal.device import Device, KeyGrid
    dev = Device()
    dev.grid = KeyGrid(cols, rows, px)
    c = DeckController(dev, lambda *_a: (setup, ""), feed=feed, follow=False)
    if page in c._pages:
        c.page = page
    r, now = feed.run(), time.time()
    keys = c.keys(r)
    return {k: c.key_look(k, keys.get(k), now)[1]() for k in range(cols * rows) if k in keys}
