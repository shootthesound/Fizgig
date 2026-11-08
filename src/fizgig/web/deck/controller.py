"""Fizgig on a Stream Deck: a background thread that owns the deck (Preferences > Stream Deck), draws the pages and
acts on the keys. Every action goes through Fizgig's own API on this computer (the same checks the page makes);
the run's state is read from the server directly. Pages: Home (a key per tab, live status, the latest preview, the
GPU), Training and Samples; the other tabs' keys switch the open page to that tab.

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
from fizgig.web.deck.device import ELGATO_BUSY, Deck, elgato_running, find, hid_module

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
DECK_PAGES = {"training", "samples"}        # tabs with their own deck page (phase 1)


def _srv():
    from fizgig.web import server
    return server


class Key:
    """One key on a page: draw() -> PIL image (drawn again only when sig changes), what a press / a hold does."""

    def __init__(self, sig, draw, press=None, hold=None, hold_s=0.0, wall=None):
        self.sig, self.draw, self.press, self.hold, self.hold_s, self.wall = sig, draw, press, hold, hold_s, wall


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
            if elgato_running():                 # Elgato's app has the deck: leave it be (and let go if we had it)
                self._close(ELGATO_BUSY, reset=False)
                time.sleep(1.0)
                continue
            if self.deck is None:
                if hid_module() is None:
                    self.status = "The Stream Deck support isn't installed (run the updater)"
                    time.sleep(3.0)
                    continue
                if time.time() < next_look:
                    time.sleep(0.25)
                    continue
                next_look = time.time() + 3.0
                found = find()
                if not found:
                    self.status = "No Stream Deck found: plug it in by USB"
                    continue
                try:
                    self.deck = Deck(found[0])
                except RuntimeError as e:
                    self.status = str(e)[0].upper() + str(e)[1:]
                    continue
                self.status = f"Connected: {found[0]['name']} ({self.deck.count} keys)"
                self._sent.clear()
                self.page = "home"
                self.deck.brightness(self.brightness())
                self._hello()
            try:
                self._tick()
            except Exception as e:                # unplugged, or another program took it
                self._close(f"Disconnected ({type(e).__name__}): plug it in again")
                time.sleep(1.0)
        self._close("Off")

    def _close(self, status, reset=True):
        if self.deck is not None:
            try:
                if reset and not elgato_running():   # the Elgato app's keys stay as they are
                    self.deck.reset()
            except Exception:
                pass
            self.deck.close()
            self.deck = None
        self.status = status

    # ---- the loop's work ----------------------------------------------------------------------------------------
    def _tick(self):
        for k, down in self.deck.read_keys(40):
            (self._on_down if down else self._on_up)(k)
        now = time.time()
        for k, t0 in list(self._down.items()):     # holds in progress: their rings, and firing when long enough
            spec = self._keys().get(k)
            if spec and spec.hold and k not in self._fired and now - t0 >= spec.hold_s:
                self._fired.add(k)
                spec.hold()
            elif spec and spec.wall and k not in self._fired and now - t0 >= WALL_HOLD_S:
                self._fired.add(k)
                self._open_view(spec.wall, k)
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

    def _on_up(self, k):
        t0 = self._down.pop(k, None)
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
        if spec.hold:                            # a hold-to key let go early: nothing fires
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
                        d.set_key(k, d.jpeg(im))
                        self._sent[k] = sig
                return
        keys = self._keys()
        now = time.time()
        for k in range(d.count):
            spec = keys.get(k)
            if spec is None:
                sig, draw = ("blank",), (lambda: R.canvas(d.px)[0].resize((d.px, d.px)))
            else:
                held = self._down.get(k)
                ring = (now - held) / spec.hold_s if (spec.hold and held and k not in self._fired) else None
                msg = self._msg.get(k) if self._msg.get(k) and self._msg[k][2] > now else None
                pressed = self._flash.get(k, 0) > now
                if ring is not None:
                    sig, draw = ("ring", round(min(1, ring), 2)), (lambda r=min(1.0, ring): R.hold_ring(d.px, r))
                elif msg:
                    sig, draw = ("msg", msg[0]), (lambda m=msg: self._msg_tile(m[0], m[1]))
                else:
                    sig, draw = (spec.sig, pressed), (lambda s=spec, p=pressed: self._pressed(s.draw(), p))
            if self._sent.get(k) != sig:
                d.set_key(k, d.jpeg(draw()))
                self._sent[k] = sig

    def _pressed(self, im, on):
        if not on:
            return im
        from PIL import Image
        return Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), 0.28)

    def _msg_tile(self, text, col):
        im, dr = R.canvas(self.deck.px, top=R.mix(R.BG, col, .45))
        words, lines = text.split(), [""]
        for w in words:                          # two short lines at most
            if len(lines[-1]) + len(w) > 10 and lines[-1]:
                lines.append(w)
            else:
                lines[-1] = (lines[-1] + " " + w).strip()
        W = self.deck.px * R.S
        for i, ln in enumerate(lines[:3]):
            R.label(dr, self.deck.px, ln, R.TEXT, y=int(W * (.5 + (i - (len(lines[:3]) - 1) / 2) * .22)), size=11,
                    kind="bold")
        return R.finish(im, self.deck.px)

    def _message(self, k, text, col=R.ACCENT, secs=1.6):
        self._msg[k] = (text, col, time.time() + secs)

    # ---- animations ---------------------------------------------------------------------------------------------
    def _hello(self, col=R.ACCENT, secs=1.1):
        d = self.deck
        t0 = time.time()
        while time.time() - t0 < secs:
            for k, im in R.colour_wave(d.cols, d.rows, d.px, (time.time() - t0) / secs, col).items():
                d.set_key(k, d.jpeg(im))
        self._sent.clear()

    def _show_wall(self, path, secs=4.0):
        """The picture across the deck for a few seconds (a run's end)."""
        imgs, _c = R.wall(path, self.deck.cols, self.deck.rows, self.deck.px, gap=self.deck.px // 4)   # the bezels
        if imgs:
            self._overlay = (time.time() + secs, imgs)

    # the preview viewer: while a preview key is held, the picture fills the deck; the bottom row's other keys move it
    # (left, right, up, down - to see what a bezel hides), top right zooms in and the key under it zooms out
    def _open_view(self, path, held):
        d = self.deck
        bottom = [k for k in range((d.rows - 1) * d.cols, d.rows * d.cols) if k != held][:4]
        controls = dict(zip(bottom, ("left", "right", "up", "down")))
        for k, act in ((d.cols - 1, "in"), (2 * d.cols - 1, "out")):
            if k != held and k not in controls:
                controls[k] = act
        self._view = {"path": path, "held": held, "zoom": 1.0, "cx": 0.5, "cy": 0.5, "controls": controls}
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
        self._render_view()

    def _render_view(self):
        v, d = self._view, self.deck
        imgs, (v["cx"], v["cy"]) = R.wall(v["path"], d.cols, d.rows, d.px, gap=d.px // 4, zoom=v["zoom"],
                                          cx=v["cx"], cy=v["cy"])
        if not imgs:
            self._view = None
            return
        for k, act in v["controls"].items():
            imgs[k] = R.control_mark(imgs[k], act)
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
        return {"home": self._page_home, "training": self._page_training,
                "samples": self._page_samples}.get(self.page, self._page_home)(r)

    def _status_key(self, r):
        px, st, p = self.deck.px, r.get("state") or "idle", r.get("progress") or {}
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
        px, pv = self.deck.px, self._newest_preview(r)
        new = time.time() < self._preview_new_until
        if not pv:
            return Key(("pv", None), lambda: R.tile(px, "spark", "No previews", R.SPECIAL, dim=True))
        return Key(("pv", pv, self._preview[1], new), lambda: R.thumb(px, pv, text or "Hold: big", 0.35 if new else 0),
                   press=lambda: self._go("samples"), wall=pv)

    def _gpu_key(self):
        px, g = self.deck.px, self._gpu_info()
        temp = f"{g['temp']:.0f}°" if isinstance(g.get("temp"), (int, float)) else "–"
        used = f"{g['used'] / 2 ** 30:.0f}/{g['total'] / 2 ** 30:.0f} GB" if g.get("total") else ""
        hot = isinstance(g.get("temp"), (int, float)) and g["temp"] >= 83
        return Key(("gpu", temp, used), lambda: R.stat(px, "GPU", temp, used, R.DANGER if hot else R.TEAL))

    def _page_home(self, r):
        px = self.deck.px
        keys = {0: self._status_key(r)}
        slots = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        for slot, (tab, name, ic, col) in zip(slots, TABS):
            badge = None
            if tab == "training" and r.get("running"):
                badge = "live"
            elif tab == "training" and r.get("state") == "failed":
                badge = "bad"
            keys[slot] = Key(("tab", tab, badge), lambda n=name, i=ic, c=col, b=badge: R.tile(px, i, n, c, badge=b),
                             press=lambda t=tab: self._go(t))
        keys[13] = self._preview_key(r)
        keys[14] = self._gpu_key()
        return keys

    def _page_training(self, r):
        px, p = self.deck.px, r.get("progress") or {}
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
        px = self.deck.px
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
        for slot, (idx, f) in zip([2, 3, 4, 7, 8, 9, 12, 13], sorted(latest.items())):
            keys[slot] = Key(("sp", f, os.path.getmtime(f)),
                             lambda f=f, i=idx: R.thumb(px, f, f"Prompt {int(i) + 1}" if i.isdigit() else ""),
                             wall=f)
        running = r.get("running")
        keys[5] = Key(("sample", running), lambda: R.tile(px, "camera", "Sample now", R.SPECIAL, dim=not running),
                      press=lambda: self._now(5, "sample"))
        keys[6] = Key(("train",), lambda: R.tile(px, "bolt", "Training", R.ACCENT), press=lambda: self._go("training"))
        keys[10] = self._preview_key(r, "Newest")
        keys[11] = self._gpu_key()
        if not latest:
            keys[2] = Key(("nosp",), lambda: R.tile(px, "spark", "No previews yet", R.SPECIAL, dim=True))
        return keys


CONTROLLER = DeckController()
