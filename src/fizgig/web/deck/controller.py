"""Fizgig on a Stream Deck: a background thread that owns the deck (Preferences > Stream Deck), draws the pages and
acts on the keys. Every action goes through Fizgig's own API on this computer (the same checks the page makes);
the run's state is read from the server directly. Pages: Home (a key per tab, live status, the latest preview, the
GPU), Training, Samples and Studio; the other tabs' keys switch the open page to that tab. Studio's sliders live in
the open page, so its keys go to the page (server.deck_studio_send) and the deck draws what the page reports.

The touches: a colour wave says hello when the deck connects; the latest preview fills the whole deck while its key
is held; Stop is hold-to-stop (a ring fills, nothing fires on a tap); a run's end gets a green wave and its last
preview across the deck (a failed run turns the status key red); the deck dims after ten quiet minutes and the
first press only wakes it."""
import glob
import json
import os
import threading
import time
import urllib.request

from fizgig.web.deck import render as R
from fizgig.hal import device as hal
from fizgig.hal.device import KEY

HOLD_STOP_S = 1.2            # Stop fires after this long held
WALL_HOLD_S = 0.35           # a preview key held this long shows the picture across the deck
DIM_AFTER_S = 600            # quiet (no run, no press) this long: the deck dims
DIM_LEVEL = 12

# the page's tabs (index.html data-tab) with the deck's icon and colour for each
TABS = [("start", "Start", "folder", R.ACCENT), ("prep", "Image Prep", "crop", R.TEAL),
        ("captions", "Captions", "lines", R.TEAL), ("samples", "Samples", "spark", R.SPECIAL),
        ("training", "Training", "bolt", R.ACCENT), ("outputs", "Runs", "list", R.ACCENT),
        ("profiler", "Profiler", "bars", R.WARNING), ("studio", "Studio", "sliders", R.SPECIAL),
        ("royale", "Royale", "crown", R.WARNING), ("extract", "Extract", "funnel", R.TEAL),
        ("pods", "Pods", "cloud", R.ACCENT), ("helpers", "Helpers", "helpers", R.ACCENT)]
DECK_PAGES = {"training", "samples", "studio"}     # tabs with their own deck page
REPEAT_AFTER_S, REPEAT_EVERY_S = 0.4, 0.09  # a held - / + repeats
STEP = 0.05                                  # one - / + press on a Studio group or block
HOLD_S = 0.7                                 # a key that taps one thing and holds another (Studio's group key)


def _srv():
    from fizgig.web import server
    return server


class Key:
    """One key on a page: draw() -> PIL image (drawn again only when sig changes), what a press / a hold does."""

    def __init__(self, sig, draw, press=None, hold=None, hold_s=0.0, wall=None, alt=None, repeat=False, tap=None,
                 ring="Hold to stop", ring_col=None, ring_icon="stop"):
        self.sig, self.draw, self.press, self.hold, self.hold_s, self.wall = sig, draw, press, hold, hold_s, wall
        self.alt = alt                 # wall: the other picture, the viewer's A/B key swaps to it
        self.repeat = repeat           # press fires on the way down and repeats while held
        self.tap = tap                 # a hold key let go early does this (else it says Hold it)
        self.ring, self.ring_col, self.ring_icon = ring, ring_col, ring_icon   # a hold key's ring


class DeckController:
    def __init__(self):
        self.status = "Off"                    # what Preferences shows
        self.deck = None
        self.page = "home"
        self._stop = threading.Event()
        self._thread = None
        self._sent = {}                        # key -> sig last drawn
        self._down = {}                        # key -> press time (held keys)
        self._fired = set()                    # held keys whose hold already fired
        self._flash = {}                       # key -> until (a press's highlight / a message)
        self._msg = {}                         # key -> (text, colour, until): a short message on a key
        self._last_press = time.time()
        self._dim = False
        self._overlay = None                   # (until, {key: image}): an animation or the preview wall over a page
        self._view = None                      # the preview viewer while a preview key is held: picture, zoom, centre
        self._losses = []
        self._last_loss = None
        self._run_state = None
        self._gpu = {}
        self._gpu_at = 0.0
        self._nvml = None
        self._preview = ("", 0.0)              # (path, mtime) of the newest preview
        self._preview_at = 0.0
        self._preview_new_until = 0.0
        self._rep = {}                         # key -> next repeat time (a held - / +)
        self._st = {"mode": "groups", "side": "p", "zone": 0, "shown": 0, "new_until": 0.0, "save_msg": "",
                    "saving": 0.0, "show": "tweaked"}
        self._pick = ""                        # Samples: the prompt picture tapped, shown on the bottom-left key
        self._page_seen = 0.0                  # the page's last tab switch the deck has followed

    # ---- life ---------------------------------------------------------------------------------------------------
    def start(self):
        if not getattr(self, "_atexit", False):    # Fizgig closing: the deck back to its own logo, not a frozen page
            import atexit
            atexit.register(lambda: self._close("Off"))
            self._atexit = True
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="stream-deck", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def enabled(self):
        return str(_srv().load_prefs().get("stream_deck") or "") == "1"

    def brightness(self):
        try:
            return max(10, min(100, int(_srv().load_prefs().get("stream_deck_brightness") or 70)))
        except ValueError:
            return 70

    def _loop(self):
        next_look = 0.0
        while not self._stop.is_set():
            if not self.enabled():
                self._close("Off")
                time.sleep(1.0)
                continue
            busy = self._busy()                  # the maker's own app has the deck: leave it be (let go if we had it)
            if busy:
                self._close(busy, reset=False)
                time.sleep(1.0)
                continue
            if self.deck is None:
                if time.time() < next_look:
                    time.sleep(0.25)
                    continue
                next_look = time.time() + 3.0
                drv, info, why = self._find()
                if drv is None:
                    self.status = why
                    continue
                try:
                    self.deck = drv.open(info)
                except RuntimeError as e:
                    self.status = str(e)[0].upper() + str(e)[1:]
                    continue
                self._driver = drv
                self.status = f"Connected: {self.deck.name} ({self.deck.grid.count} keys)"
                self._sent.clear()
                tab = str(_srv().load_state().get("tab") or "")       # the page's tab as it is now
                self.page = tab if tab in DECK_PAGES else "home"
                self._page_seen = _srv()._page_tab.get("at", 0)
                self.deck.brightness(self.brightness())
                self._hello()
            try:
                self._tick()
            except Exception as e:                # unplugged, or another program took it
                self._close(f"Disconnected ({type(e).__name__}): plug it in again")
                time.sleep(1.0)
        self._close("Off")

    def _find(self):
        """(driver, info, "") for the first connected device with a grid of picture keys, else (None, None, why)."""
        why = "No Stream Deck found: plug it in by USB"
        for drv in hal.drivers().values():
            na = drv.available()
            if na:
                why = na
                continue
            for info in drv.find():
                if info.get("cols"):                  # a key deck (a screen has no grid: hal/panel.py shows those)
                    return drv, info, ""
        return None, None, why

    def _busy(self):
        """Why to keep off the deck now (its maker's app is running), or ""."""
        for drv in ([self._driver] if getattr(self, "_driver", None) else
                    [d for d in hal.drivers().values() if not d.available()]):
            b = drv.busy()
            if b:
                return b
        return ""

    def _close(self, status, reset=True):
        if self.deck is not None:
            try:
                if reset and not self._busy():       # the maker's app's keys stay as they are
                    self.deck.reset()
            except Exception:
                pass
            self.deck.close()
            self.deck = None
        self.status = status

    # ---- the loop's work ----------------------------------------------------------------------------------------
    def _follow_page(self):
        """The page switched tab (a mouse click, the keyboard, or a deck key's own switch): the deck shows that tab's
        page, or Home (where that tab's key is) for a tab without one. Not while a key is held or the viewer is up."""
        pt = _srv()._page_tab
        if pt.get("at", 0) <= self._page_seen or self._down or self._view is not None:
            return
        self._page_seen = pt["at"]
        want = pt.get("tab") if pt.get("tab") in DECK_PAGES else "home"
        if want != self.page:
            self.page = want
            self._sent.clear()

    def _tick(self):
        self._follow_page()
        for ev in self.deck.poll(40):
            if ev.kind == KEY:
                (self._on_down if ev.down else self._on_up)(ev.id)
        now = time.time()
        for k, at in list(self._rep.items()):       # a held - / +: again, every so often
            if k in self._down and now >= at:
                spec = self._keys().get(k)
                if spec and spec.repeat and spec.press:
                    spec.press()
                self._rep[k] = now + REPEAT_EVERY_S
        for k, t0 in list(self._down.items()):     # holds in progress: their rings, and firing when long enough
            spec = self._keys().get(k)
            if spec and spec.hold and k not in self._fired and now - t0 >= spec.hold_s:
                self._fired.add(k)
                spec.hold()
            elif spec and spec.wall and k == self._hold_key() and k not in self._fired and now - t0 >= WALL_HOLD_S:
                self._fired.add(k)
                self._open_view(spec.wall, k, spec.alt)
        quiet = now - self._last_press > DIM_AFTER_S and not self._running()
        if quiet != self._dim:
            self._dim = quiet
            self.deck.brightness(DIM_LEVEL if quiet else self.brightness())
        self._draw()

    def _on_down(self, k):
        self._last_press = time.time()
        if self._dim:                            # the first press only wakes it
            self._dim = False
            self.deck.brightness(self.brightness())
            self._fired.add(k)
            self._down[k] = time.time()
            return
        self._down[k] = time.time()
        if self._view is not None and k != self._view["held"]:     # the viewer open: its controls, nothing else
            self._fired.add(k)
            act = self._view["controls"].get(k)
            if act:
                self._view_move(act)
            return
        self._fired.discard(k)
        self._flash[k] = time.time() + 0.12
        spec = self._keys().get(k)
        if spec and spec.repeat and spec.press:  # - / +: at once, then again while held
            self._fired.add(k)
            self._rep[k] = time.time() + REPEAT_AFTER_S
            try:
                spec.press()
            except Exception as e:
                self._message(k, str(e)[:22] or "Didn't work", R.DANGER)

    def _on_up(self, k):
        t0 = self._down.pop(k, None)
        self._rep.pop(k, None)
        if self._view is not None and k == self._view["held"]:     # the held preview let go: back to the page
            self._view = None
            self._overlay = None
            self._sent.clear()
        if k in self._fired:
            self._fired.discard(k)
            return
        spec = self._keys().get(k)
        if spec is None or t0 is None:
            return
        if spec.hold:                            # a hold-to key let go early: its tap, or nothing fires
            if spec.tap:
                spec.tap()
            else:
                self._message(k, "Hold it", R.WARNING)
            return
        if spec.press:
            try:
                spec.press()
            except Exception as e:
                self._message(k, str(e)[:22] or "Didn't work", R.DANGER)

    # ---- drawing ------------------------------------------------------------------------------------------------
    def _draw(self):
        d = self.deck
        if self._overlay:
            until, frames = self._overlay[0], self._overlay[1]
            if until != "held" and time.time() > until:
                self._overlay = None
                self._sent.clear()
            else:
                imgs = frames() if callable(frames) else frames
                for k, im in imgs.items():
                    sig = ("ov", id(frames), getattr(im, "_fz_sig", None) or id(im))
                    if self._sent.get(k) != sig:
                        d.draw(k, im)
                        self._sent[k] = sig
                return
        keys = self._keys()
        now = time.time()
        for k in range(d.grid.count):
            spec = keys.get(k)
            if spec is None:
                sig, draw = ("blank",), (lambda: R.canvas(d.grid.px)[0].resize((d.grid.px, d.grid.px)))
            else:
                held = self._down.get(k)
                # a hold key's ring fills while it's held (from a moment in, so a tap doesn't flash it)
                ring = (now - held) / spec.hold_s if (spec.hold and held and k not in self._fired and
                                                      now - held > 0.15) else None
                msg = self._msg.get(k) if self._msg.get(k) and self._msg[k][2] > now else None
                pressed = self._flash.get(k, 0) > now
                if ring is not None:
                    sig, draw = ("ring", spec.ring, round(min(1, ring), 2)), (
                        lambda r=min(1.0, ring), sp=spec: R.hold_ring(d.grid.px, r, sp.ring, sp.ring_col or R.DANGER, sp.ring_icon))
                elif msg:
                    sig, draw = ("msg", msg[0]), (lambda m=msg: self._msg_tile(m[0], m[1]))
                else:
                    sig, draw = (spec.sig, pressed), (lambda s=spec, p=pressed: self._pressed(s.draw(), p))
            if self._sent.get(k) != sig:
                d.draw(k, draw())
                self._sent[k] = sig

    def _pressed(self, im, on):
        if not on:
            return im
        from PIL import Image
        return Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), 0.28)

    def _msg_tile(self, text, col):
        im, dr = R.canvas(self.deck.grid.px, top=R.mix(R.BG, col, .45))
        words, lines = text.split(), [""]
        for w in words:                          # two short lines at most
            if len(lines[-1]) + len(w) > 10 and lines[-1]:
                lines.append(w)
            else:
                lines[-1] = (lines[-1] + " " + w).strip()
        W = self.deck.grid.px * R.S
        for i, ln in enumerate(lines[:3]):
            R.label(dr, self.deck.grid.px, ln, R.TEXT, y=int(W * (.5 + (i - (len(lines[:3]) - 1) / 2) * .22)), size=11,
                    kind="bold")
        return R.finish(im, self.deck.grid.px)

    def _message(self, k, text, col=R.ACCENT, secs=1.6):
        self._msg[k] = (text, col, time.time() + secs)

    # ---- animations ---------------------------------------------------------------------------------------------
    def _hello(self, col=R.ACCENT, secs=1.1):
        d = self.deck
        t0 = time.time()
        while time.time() - t0 < secs:
            for k, im in R.colour_wave(d.grid.cols, d.grid.rows, d.grid.px, (time.time() - t0) / secs, col).items():
                d.draw(k, im)
        self._sent.clear()

    def _show_wall(self, path, secs=4.0):
        """The picture across the deck for a few seconds (a run's end)."""
        imgs, _c = R.wall(path, self.deck.grid.cols, self.deck.grid.rows, self.deck.grid.px, gap=self.deck.grid.px // 4)   # the bezels
        if imgs:
            self._overlay = (time.time() + secs, imgs)

    # the preview viewer: while a preview key is held, the picture fills the deck; the bottom row's other keys move it
    # (left, right, up, down - to see what a bezel hides), top right zooms in and the key under it zooms out
    def _hold_key(self):
        """The one key that holds a picture across the deck, on every page: bottom left."""
        return (self.deck.grid.rows - 1) * self.deck.grid.cols

    def _open_view(self, path, held, alt=None):
        d = self.deck
        # the bottom row's right-hand four (bottom-left is where a preview is held on Training): the held key itself
        # is never one, so holding one in that row, the other four take its place
        bottom = [k for k in range((d.grid.rows - 1) * d.grid.cols, d.grid.rows * d.grid.cols) if k != held][-4:]
        controls = dict(zip(bottom, ("left", "right", "up", "down")))
        for k, act in ((d.grid.cols - 1, "in"), (2 * d.grid.cols - 1, "out")):
            if k != held and k not in controls:
                controls[k] = act
        if alt and held != 0:                   # top left: swap to the other picture at the same zoom (A/B)
            controls[0] = "swap"
        self._view = {"path": path, "held": held, "zoom": 1.0, "cx": 0.5, "cy": 0.5, "controls": controls,
                      "alt": alt, "labels": dict(self._st.get("labels") or {})}
        self._render_view()

    def _view_move(self, act):
        v = self._view
        step = 0.12 / v["zoom"]
        if act == "left":
            v["cx"] -= step
        elif act == "right":
            v["cx"] += step
        elif act == "up":
            v["cy"] -= step
        elif act == "down":
            v["cy"] += step
        elif act == "in":
            v["zoom"] = min(6.0, v["zoom"] * 1.4)
        elif act == "out":
            v["zoom"] = max(1.0, v["zoom"] / 1.4)
        elif act == "swap" and v.get("alt"):
            v["path"], v["alt"] = v["alt"], v["path"]
        self._render_view()

    def _render_view(self):
        v, d = self._view, self.deck
        imgs, (v["cx"], v["cy"]) = R.wall(v["path"], d.grid.cols, d.grid.rows, d.grid.px, gap=d.grid.px // 4, zoom=v["zoom"],
                                          cx=v["cx"], cy=v["cy"])
        if not imgs:
            self._view = None
            return
        for k, act in v["controls"].items():
            imgs[k] = R.control_mark(imgs[k], act, v.get("labels", {}).get(v["path"], "") if act == "swap" else "")
        self._overlay = ("held", imgs)

    # ---- the run, read from the server --------------------------------------------------------------------------
    def _run(self):
        s = _srv()
        with s._lock:
            r = {k: s._run.get(k) for k in ("state", "stage", "progress", "output_dir", "lora", "family", "pause")}
            r["running"] = s._run["proc"] is not None and s._run["proc"].poll() is None
        return r

    def _running(self):
        return self._run().get("running")

    def _watch_run(self, r):
        """Losses for the sparkline; a run's end: the celebration (or the status key turning red)."""
        p = r.get("progress") or {}
        try:
            lv = float(p.get("loss") or "nan")
        except ValueError:
            lv = float("nan")
        if lv == lv and lv != self._last_loss:
            self._last_loss = lv
            self._losses = (self._losses + [lv])[-60:]
        st = r.get("state")
        if self._run_state in ("running", "pausing") and st == "completed":
            self._hello(R.SUCCESS, 1.3)
            pv = self._newest_preview(r, force=True)
            if pv:
                self._show_wall(pv, secs=5.0)
        if st == "running" and self._run_state not in ("running", "pausing"):
            self._losses = []
        self._run_state = st

    def _newest_preview(self, r, force=False):
        now = time.time()
        if not force and now - self._preview_at < 2.0:
            return self._preview[0]
        self._preview_at = now
        out = r.get("output_dir") or ""
        files = [f for f in glob.glob(os.path.join(out, "sample", "*.png")) if not os.path.basename(f).startswith(".")] \
            if out else []
        if not files:
            files = []
            try:                                  # between runs: the newest preview of the last run on record
                last = (_srv().load_state().get("last_run") or {})
                d = last.get("output_dir") if isinstance(last, dict) else ""
                files = glob.glob(os.path.join(d, "sample", "*.png")) if d else []
            except Exception:
                pass
        if not files:
            return self._preview[0]
        newest = max(files, key=os.path.getmtime)
        mt = os.path.getmtime(newest)
        if (newest, mt) != self._preview:
            if self._preview[0]:
                self._preview_new_until = now + 2.5        # a new one: it flashes
            self._preview = (newest, mt)
        return newest

    def _gpu_info(self):
        now = time.time()
        if now - self._gpu_at < 2.0:
            return self._gpu
        self._gpu_at = now
        s = _srv()
        st = dict(s._stats)
        g = {"used": st.get("vram", [0, 0])[0], "total": st.get("vram", [0, 0])[1], "temp": st.get("temp"),
             "util": st.get("util")}
        try:
            if self._nvml is None:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
            h = self._nvml.nvmlDeviceGetHandleByIndex(0)
            g["temp"] = self._nvml.nvmlDeviceGetTemperature(h, 0)
            g["util"] = self._nvml.nvmlDeviceGetUtilizationRates(h).gpu
        except Exception:
            pass
        self._gpu = g
        return g

    # ---- actions: Fizgig's API on this computer -----------------------------------------------------------------
    def _api(self, path, body=None):
        s = _srv()
        port = s._SRV[0].server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if body is not None else "GET",
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", "X-Fizgig-Token": s.TOKEN,
                                              "X-Fizgig-Deck": s._DECK_KEY})
        try:
            with urllib.request.urlopen(req, timeout=60) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            try:
                return json.load(e)
            except Exception:
                return {"error": f"Fizgig said {e.code}"}

    def _show_tab(self, tab):
        """The open Fizgig page switches to this tab (it reads it with the run's state, within a second)."""
        _srv()._deck_tab.update(tab=tab, at=time.time())

    def _go(self, tab):
        self._show_tab(tab)
        if tab in DECK_PAGES:
            self.page = tab
            self._sent.clear()

    def _home(self):
        self.page = "home"
        self._sent.clear()

    def _start(self, k):
        r = self._run()
        if r.get("state") == "paused":
            res = self._api("/api/resume", {})
        elif r.get("running"):
            return self._message(k, "Already training", R.ACCENT)
        else:
            st = _srv().load_state()
            fam = st.get("family") or ""
            res = self._api("/api/start", {"family": fam, "values": (st.get("values") or {}).get(fam) or {},
                                           "image_folder": st.get("image_folder") or ""})
        if res.get("warnings") or res.get("problems") or res.get("error"):
            self._show_tab("training")
            return self._message(k, "Check the screen", R.WARNING, 2.5)
        self._message(k, "Starting", R.SUCCESS)

    def _pause(self, k):
        res = self._api("/api/pause", {})
        self._message(k, res.get("error", "Pauses at epoch end")[:30] if res.get("error") else "Pauses at epoch end",
                      R.DANGER if res.get("error") else R.WARNING, 2.2)

    def _stop_run(self, k):
        res = self._api("/api/stop", {})
        self._message(k, "Stopped" if res.get("ok") else "Nothing running", R.DANGER if res.get("ok") else R.MUTED)

    def _now(self, k, what):
        res = self._api("/api/run/now", {"what": what})
        self._message(k, res.get("error", "")[:30] if res.get("error") else
                      ("Previews soon" if what == "sample" else "Saving now"), R.DANGER if res.get("error") else R.SUCCESS,
                      2.0)

    def _queue_next(self, k):
        res = self._api("/api/queue/start", {})
        self._message(k, res.get("error", "")[:30] if res.get("error") else "Next run soon",
                      R.WARNING if res.get("error") else R.SUCCESS, 2.2)

    # ---- pages --------------------------------------------------------------------------------------------------
    def _keys(self):
        r = self._run()
        self._watch_run(r)
        return {"home": self._page_home, "training": self._page_training, "samples": self._page_samples,
                "studio": self._page_studio}.get(self.page, self._page_home)(r)

    def _status_key(self, r):
        px, st, p = self.deck.grid.px, r.get("state") or "idle", r.get("progress") or {}
        if r.get("running") and st in ("running", "pausing", "starting"):
            frac = (p.get("percent") or 0) / 100.0
            ep = f"{p.get('epoch') or 0}/{p.get('total_epochs') or '?'}"
            title = "Pausing" if st == "pausing" or r.get("pause") else (r.get("stage") or "Training")
            sig = ("status", round(frac, 3), ep, title)
            return Key(sig, lambda: R.ring(px, frac, ep, f"{frac * 100:.0f}%", R.ACCENT, title="Epoch"),
                       press=lambda: self._go("training"))
        look = {"completed": ("check", "Finished", R.SUCCESS), "failed": ("cross", "Failed", R.DANGER),
                "stopped": ("stop", "Stopped", R.MUTED), "paused": ("pause", "Paused", R.WARNING)}.get(
            st, ("logo", "Fizgig", R.ACCENT))
        return Key(("status", st), lambda: R.tile(px, look[0], look[1], look[2]), press=lambda: self._go("training"))

    def _preview_key(self, r, text=""):
        px, pv = self.deck.grid.px, self._newest_preview(r)
        new = time.time() < self._preview_new_until
        if not pv:
            return Key(("pv", None), lambda: R.tile(px, "spark", "No previews", R.SPECIAL, dim=True))
        return Key(("pv", pv, self._preview[1], new), lambda: R.thumb(px, pv, text or "Hold: big", 0.35 if new else 0),
                   press=lambda: self._go("samples"), wall=pv)

    def _gpu_key(self):
        px, g = self.deck.grid.px, self._gpu_info()
        temp = f"{g['temp']:.0f}°" if isinstance(g.get("temp"), (int, float)) else "–"
        used = f"{g['used'] / 2 ** 30:.0f}/{g['total'] / 2 ** 30:.0f} GB" if g.get("total") else ""
        hot = isinstance(g.get("temp"), (int, float)) and g["temp"] >= 83
        return Key(("gpu", temp, used), lambda: R.stat(px, "GPU", temp, used, R.DANGER if hot else R.TEAL))

    def _page_home(self, r):
        px = self.deck.grid.px
        keys = {0: self._status_key(r)}
        slots = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13]       # bottom left is the preview
        for slot, (tab, name, ic, col) in zip(slots, TABS):
            badge = None
            if tab == "training" and r.get("running"):
                badge = "live"
            elif tab == "training" and r.get("state") == "failed":
                badge = "bad"
            keys[slot] = Key(("tab", tab, badge), lambda n=name, i=ic, c=col, b=badge: R.tile(px, i, n, c, badge=b),
                             press=lambda t=tab: self._go(t))
        keys[10] = self._preview_key(r)
        keys[14] = self._gpu_key()
        return keys

    def _page_training(self, r):
        px, p = self.deck.grid.px, r.get("progress") or {}
        st, running = r.get("state"), r.get("running")
        paused = st == "paused"
        keys = {0: Key(("home",), lambda: R.tile(px, "home", "Home", R.MUTED), press=self._home),
                1: self._status_key(r)}
        loss = p.get("loss") or "–"
        keys[2] = Key(("loss", loss, len(self._losses)), lambda: R.sparkline(px, "Loss", loss, self._losses))
        keys[3] = Key(("eta", p.get("eta")), lambda: R.stat(px, "Time left", p.get("eta") or "–", "", R.ACCENT))
        sp = (p.get("speed") or "–").replace(" ", "")
        keys[4] = Key(("speed", sp), lambda: R.stat(px, "Speed", sp.replace("s/it", "").replace("s/step", "") or "–",
                                                    "s/step" if "s/" in sp else ("it/s" if "it/s" in sp else ""),
                                                    R.TEAL))
        keys[5] = Key(("start", paused, running),
                      lambda: R.tile(px, "play", "Resume" if paused else "Start", R.SUCCESS, dim=bool(running)),
                      press=lambda: self._start(5))
        keys[6] = Key(("pause", running), lambda: R.tile(px, "pause", "Pause", R.WARNING, dim=not running),
                      press=lambda: self._pause(6))
        keys[7] = Key(("stop", running), lambda: R.tile(px, "stop", "Hold to stop", R.DANGER, dim=not running),
                      hold=lambda: self._stop_run(7), hold_s=HOLD_STOP_S)
        keys[8] = Key(("sample", running), lambda: R.tile(px, "camera", "Sample now", R.SPECIAL, dim=not running),
                      press=lambda: self._now(8, "sample"))
        keys[9] = Key(("savenow", running), lambda: R.tile(px, "save", "Save now", R.ACCENT, dim=not running),
                      press=lambda: self._now(9, "save"))
        keys[10] = self._preview_key(r)
        keys[11] = self._gpu_key()
        q = _srv().webqueue.status()
        n = len(q.get("items") or [])
        keys[12] = Key(("queue", n), lambda: R.tile(px, "queue", f"Queue: {n}" if n else "Queue empty", R.ACCENT,
                                                    dim=not n), press=lambda: self._queue_next(12) if n else None)
        keys[13] = Key(("gallery",), lambda: R.tile(px, "grid", "Samples", R.SPECIAL), press=lambda: self._go("samples"))
        keys[14] = Key(("runs",), lambda: R.tile(px, "list", "Runs", R.ACCENT), press=lambda: self._go("outputs"))
        return keys

    def _page_samples(self, r):
        px = self.deck.grid.px
        keys = {0: Key(("home",), lambda: R.tile(px, "home", "Home", R.MUTED), press=self._home),
                1: self._status_key(r)}
        out = r.get("output_dir") or ""
        files = sorted((f for f in glob.glob(os.path.join(out, "sample", "*.png"))
                        if not os.path.basename(f).startswith(".")), key=os.path.getmtime, reverse=True) if out else []
        latest = {}                               # the newest preview of each prompt: <name>_e<epoch>_<NN>_...png
        for f in files:
            parts = os.path.basename(f).split("_")
            idx = next((parts[i + 1] for i, x in enumerate(parts[:-1]) if x.startswith("e") and x[1:].isdigit()), "00")
            latest.setdefault(idx, f)
        name = lambda i: f"Prompt {int(i) + 1}" if i.isdigit() else ""
        if self._pick not in latest.values():
            self._pick = ""
        for slot, (idx, f) in zip([2, 3, 4, 7, 8, 9, 12, 13], sorted(latest.items())):
            on = f == self._pick
            keys[slot] = Key(("sp", f, os.path.getmtime(f), on),
                             lambda f=f, i=idx, on=on: R.thumb(px, f, ("● " if on else "") + name(i), 0.25 if on else 0),
                             press=lambda f=f: setattr(self, "_pick", "" if self._pick == f else f))
        running = r.get("running")
        keys[5] = Key(("sample", running), lambda: R.tile(px, "camera", "Sample now", R.SPECIAL, dim=not running),
                      press=lambda: self._now(5, "sample"))
        keys[6] = Key(("train",), lambda: R.tile(px, "bolt", "Training", R.ACCENT), press=lambda: self._go("training"))
        if self._pick:                            # the tapped prompt's picture: hold it here
            f = self._pick
            i = next(i for i, x in latest.items() if x == f)
            keys[10] = Key(("sp-pick", f, os.path.getmtime(f)), lambda: R.thumb(px, f, f"{name(i)}: hold"), wall=f,
                           press=lambda: setattr(self, "_pick", ""))
        else:
            keys[10] = self._preview_key(r, "Newest: hold")
        keys[11] = self._gpu_key()
        if not latest:
            keys[2] = Key(("nosp",), lambda: R.tile(px, "spark", "No previews yet", R.SPECIAL, dim=True))
        return keys


    # ---- Studio: the open page holds the sliders; these keys send it presses and draw what it reports ----------
    # 0 Home   1 Baseline (tap: bottom left shows it)   2 Undo   3 Redo   4 Lucky
    # 5 -      6 the group  7 +         8 < group  9 group >
    # 10 the picture (Tweaked, or Baseline; hold it across the deck)   11 Freeze   12 Groups / Blocks
    # 13 Hold: reset   14 Hold: save the LoRA
    def _studio_send(self, **cmd):
        _srv().deck_studio_send(cmd)

    def _studio_targets(self, st):
        """What - / + move in the mode: [(key, label, colour, ids)] - the groups, or each block the LoRA has."""
        side_has = set(st.get("primary" if self._st["side"] == "p" else "donorBlocks") or [])
        if self._st["mode"] == "groups":
            out = [(z["key"], z["label"], _rgb(z.get("color")), z["ids"]) for z in st.get("zones") or []]
            return [t for t in out if not side_has or side_has.intersection(t[3])]
        return [("b:" + b["id"], b["label"], _rgb(b.get("color")), [b["id"]]) for b in st.get("blocks") or []
                if not side_has or b["id"] in side_has]

    def _studio_value(self, st, ids):
        """A group's value (its blocks' mean, on that side) and whether any of its blocks is on."""
        vals, i = st.get("vals") or {}, (0, 1) if self._st["side"] == "p" else (2, 3)
        vs = [vals[x] for x in ids if x in vals]
        if not vs:
            return 1.0, True
        return sum(v[i[1]] for v in vs) / len(vs), any(v[i[0]] for v in vs)

    def _studio_mode(self, st):
        modes = [("groups", "p"), ("blocks", "p")] + ([("groups", "d"), ("blocks", "d")] if st.get("donor") else [])
        cur = (self._st["mode"], self._st["side"])
        nxt = modes[(modes.index(cur) + 1) % len(modes)] if cur in modes else modes[0]
        self._st.update(mode=nxt[0], side=nxt[1], zone=0)

    def _page_studio(self, r):
        px, s = self.deck.grid.px, _srv()
        st = s._deck_studio.get("state") or {}
        sst = s.studio.status()
        keys = {0: Key(("home",), lambda: R.tile(px, "home", "Home", R.MUTED), press=self._home)}
        if not st.get("zones") and not st.get("blocks"):
            keys[6] = Key(("st-open",), lambda: R.tile(px, "sliders", "Open Studio", R.SPECIAL),
                          press=lambda: self._show_tab("studio"))
            return keys
        if not st.get("donor") and self._st["side"] == "d":     # the donor went: back to the primary
            self._st.update(side="p", zone=0)
        # the pair: Baseline and Tweaked (hold either: across the deck, top left swaps to the other)
        base, tw = s.studio.image("baseline", ""), s.studio.image("tweaked", "")
        self._st["labels"] = {base: "Baseline", tw: "Tweaked"}
        shown, now = sst.get("shown") or 0, time.time()
        if shown != self._st["shown"]:
            if self._st["shown"]:
                self._st["new_until"] = now + 1.2       # a new render: it flashes
            self._st["shown"] = shown
        busy = sst.get("state") == "loading" or bool(sst.get("rendering")) or bool(sst.get("pending"))
        prog = sst.get("progress")
        frac = prog[0] / prog[1] if prog and prog[1] else None
        new = now < self._st["new_until"]
        spin = (round(now * 6) if frac is None else round(frac, 2)) if busy else None
        show_b = self._st["show"] == "baseline" and bool(base)
        flip = lambda: self._st.update(show="tweaked" if self._st["show"] == "baseline" else "baseline")
        if base:
            keys[1] = Key(("st-b", base, shown, show_b),
                          lambda: R.thumb(px, base, "● Baseline" if show_b else "Baseline", 0.25 if show_b else 0),
                          press=flip)
        else:
            keys[1] = Key(("st-b0",), lambda: R.tile(px, "spark", "Baseline", R.SPECIAL, dim=True))
        pic, other, word = (base, tw, "Baseline") if show_b else (tw, base, "Tweaked")

        def picture():                                 # bottom left: the picture held across the deck (A/B inside)
            im = R.thumb(px, pic, f"{word}: hold", 0.35 if new and not show_b else 0) if pic else \
                R.tile(px, "spark", word, R.SPECIAL, dim=True)
            return R.spinner(im, now, frac) if busy else im
        keys[10] = Key(("st-pic", pic, shown, spin, new, word), picture, wall=pic or None, alt=other or None,
                       press=flip if base else None)
        if not st.get("ready"):                       # nothing loaded: Start (the page's Start button)
            loading = sst.get("state") == "loading"
            keys[6] = Key(("st-start", loading, spin),
                          lambda: (R.spinner(R.tile(px, "sliders", "Loading", R.SPECIAL), now, frac) if loading else
                                   R.tile(px, "play", "Start", R.SUCCESS)),
                          press=None if loading else self._studio_start)
            return keys
        nu, nr = st.get("undo") or 0, st.get("redo") or 0
        keys[2] = Key(("st-u", nu), lambda: R.tile(px, "undo", f"Undo {nu}" if nu else "Undo", R.ACCENT, dim=not nu),
                      press=lambda: self._studio_send(op="undo") if nu else self._message(2, "Nothing to undo", R.MUTED))
        keys[3] = Key(("st-r", nr), lambda: R.tile(px, "redo", f"Redo {nr}" if nr else "Redo", R.ACCENT, dim=not nr),
                      press=lambda: self._studio_send(op="redo") if nr else self._message(3, "Nothing to redo", R.MUTED))
        # the group (or block) - / + move, with the ones either side of it
        tg = self._studio_targets(st)
        side, donor = self._st["side"], self._st["side"] == "d"
        if tg:
            zi = self._st["zone"] = self._st["zone"] % len(tg)
            key, name, col, ids = tg[zi]
            col = col or (R.SPECIAL if donor else R.ACCENT)
            val, on = self._studio_value(st, ids)
            cmd = {"zone": key} if key[:2] != "b:" else {"block": key[2:]}
            keys[5] = Key(("st-m", key, side), lambda: R.tile(px, "minus", f"-{STEP:g}", col), repeat=True,
                          press=lambda: self._studio_send(op="nudge", side=side, delta=-STEP, **cmd))
            keys[7] = Key(("st-p", key, side), lambda: R.tile(px, "plus", f"+{STEP:g}", col), repeat=True,
                          press=lambda: self._studio_send(op="nudge", side=side, delta=STEP, **cmd))
            sub = ("Donor: " if donor else "") + "tap on/off, hold 1"
            keys[6] = Key(("st-z", key, side, round(val, 3), on), lambda: R.zone(px, name, val, on, col, sub),
                          tap=lambda: self._studio_send(op="toggle", side=side, **cmd),
                          hold=lambda: (self._studio_send(op="one", side=side, **cmd),
                                        self._message(6, "Back to 1", col)),
                          hold_s=HOLD_S, ring="Back to 1", ring_col=col, ring_icon="check")
            many = len(tg) > 1
            prev_n = tg[(zi - 1) % len(tg)][1] if many else ""
            next_n = tg[(zi + 1) % len(tg)][1] if many else ""
            keys[8] = Key(("st-prev", prev_n), lambda: R.nav(px, "prev", prev_n, col, dim=not many),
                          press=lambda: self._studio_zone(-1), repeat=True)
            keys[9] = Key(("st-next", next_n), lambda: R.nav(px, "next", next_n, col, dim=not many),
                          press=lambda: self._studio_zone(1), repeat=True)
        else:
            keys[6] = Key(("st-none",), lambda: R.tile(px, "sliders", "No blocks", R.MUTED, dim=True))
        keys[4] = Key(("st-lucky",), lambda: R.tile(px, "dice", "Lucky", R.SPECIAL),
                      press=lambda: (self._studio_send(op="lucky"), self._message(4, "Rolled", R.SPECIAL, 0.8)))
        fresh, frozen = st.get("fresh") or 0, st.get("frozen") or 0
        if fresh:
            keys[11] = Key(("st-fr", fresh), lambda: R.tile(px, "lock", f"Freeze {fresh}", R.TEAL),
                           press=lambda: self._studio_send(op="freeze", on=True))
        elif frozen:
            keys[11] = Key(("st-uf", frozen), lambda: R.tile(px, "unlock", f"Unfreeze {frozen}", R.TEAL),
                           press=lambda: self._studio_send(op="freeze", on=False))
        else:
            keys[11] = Key(("st-fr0",), lambda: R.tile(px, "lock", "Freeze", R.TEAL, dim=True))
        mode = ("Groups" if self._st["mode"] == "groups" else "Blocks") + (": donor" if donor else "")
        keys[12] = Key(("st-mode", mode), lambda: R.tile(px, "layers", mode, R.SPECIAL if donor else R.ACCENT),
                       press=lambda: self._studio_mode(st))
        keys[13] = Key(("st-reset",), lambda: R.tile(px, "reset", "Hold: reset", R.WARNING),
                       hold=lambda: (self._studio_send(op="reset"), self._message(13, "All back to 1", R.WARNING)),
                       hold_s=HOLD_STOP_S, ring="Reset all", ring_col=R.WARNING, ring_icon="reset")
        keys[14] = Key(("st-save",), lambda: R.tile(px, "save", "Hold: save", R.SUCCESS),
                       hold=self._studio_save, hold_s=HOLD_STOP_S, ring="Save LoRA", ring_col=R.SUCCESS, ring_icon="save")
        self._studio_saved(st)
        return keys

    def _studio_start(self):
        self._studio_send(op="start")
        self._message(6, "Starting", R.SUCCESS)

    def _studio_zone(self, step):
        self._st["zone"] += step

    def _studio_save(self):
        self._st["saving"] = time.time()
        self._st["save_msg"] = (_srv()._deck_studio.get("state") or {}).get("saveMsg") or ""
        self._studio_send(op="save")
        self._message(14, "Saving", R.SUCCESS, 3.0)

    def _studio_saved(self, st):
        """After Hold: save - the page's answer: saved (a green wave), or a file of that name is there already."""
        msg = st.get("saveMsg") or ""
        if not self._st["saving"] or msg == self._st["save_msg"]:
            if self._st["saving"] and time.time() - self._st["saving"] > 120:
                self._st["saving"] = 0.0
            return
        self._st["save_msg"] = msg
        if msg.startswith("Saved"):
            self._st["saving"] = 0.0
            self._hello(R.SUCCESS, 0.9)
            self._message(14, "Saved", R.SUCCESS, 2.5)
        elif "already" in msg:
            self._st["saving"] = 0.0
            self._show_tab("studio")
            self._message(14, "Name taken: see screen", R.WARNING, 3.0)


def _rgb(c):
    """The page's colour ("rgb(1, 2, 3)" / "rgba(...)" / "#rrggbb") as a tuple, or None."""
    import re
    c = (c or "").strip()
    m = re.match(r"rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)", c)
    if m:
        return tuple(int(float(x)) for x in m.groups())
    if re.match(r"^#[0-9a-fA-F]{6}$", c):
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    return None


CONTROLLER = DeckController()
