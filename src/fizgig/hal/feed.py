"""What Fizgig is doing, for anything in the hardware layer to show, and Fizgig's own actions for it to press: the
run's state and progress, the recent losses, the previews, the GPU, the queue, Studio; Start / Pause / Stop / previews
now through Fizgig's API on this computer (the same checks the page makes). One Feed serves every device.

DemoFeed is the same thing made up: what the editors draw a setup with, so every key shows what it will look like when
nothing is training."""
import functools
import glob
import json
import math
import os
import re
import tempfile
import threading
import time
import urllib.request


def _srv():
    from fizgig.web import server
    return server


@functools.lru_cache(maxsize=20000)
def preview_parts(path):
    """(epoch, prompt) of a preview's file name - <name>_e<epoch>_<NN>_<time>_<seed>.png - as (12, "00"); (None, "00")
    when it isn't one."""
    m = None
    for m in re.finditer(r"_e(\d+)_(\d+)(?=_|\.)", os.path.basename(path or "")):
        pass                                       # the last one: a LoRA's own name may hold the pattern too
    return (int(m.group(1)), m.group(2)) if m else (None, "00")


def _preview_of(path):
    """The LoRA a preview's file name says it is of (server._run_samples reads it the same way)."""
    m = re.match(r"^(.*)_e\d+_", os.path.basename(path))
    return m.group(1) if m else ""


class Feed:
    def __init__(self):
        self.losses = []                       # the run's recent losses (60 at most)
        self.ends = 0                          # how many runs have ended since Fizgig started ...
        self.ended = ""                        # ... and how the last one did (each device keeps its own count)
        self.preview_new_until = 0.0           # a new preview flashes until then
        self.preview = ("", 0.0)               # (path, mtime) of the newest preview
        self._last_loss = None
        self._run_state = None
        self._gpu = {}
        self._gpu_at = 0.0
        self._nvml = None
        self._files = (None, 0.0, [])          # ((output folder, LoRA), read at, its previews oldest first)
        self._lock = threading.RLock()         # several devices read it at once

    # ---- reading ------------------------------------------------------------------------------------------------
    def run(self):
        """The run as the server has it, with the losses and the end-of-run mark kept up to date."""
        s = _srv()
        with s._lock:
            r = {k: s._run.get(k) for k in ("state", "stage", "progress", "output_dir", "lora", "family", "pause")}
            r["running"] = s._run["proc"] is not None and s._run["proc"].poll() is None
        if r["running"] and r["pause"] and r["state"] == "running":
            r["state"] = "pausing"                     # asked to pause: it does at the end of the epoch
        with self._lock:
            self._watch(r)
        return r

    def _watch(self, r):
        p = r.get("progress") or {}
        try:
            lv = float(p.get("loss") or "nan")
        except ValueError:
            lv = float("nan")
        if lv == lv and lv != self._last_loss:
            self._last_loss = lv
            self.losses = (self.losses + [lv])[-60:]
        st = r.get("state")
        if self._run_state in ("running", "pausing") and st in ("completed", "failed"):
            self.ended, self.ends = st, self.ends + 1
        if st == "running" and self._run_state not in ("running", "pausing"):
            self.losses = []
        self._run_state = st

    def previews(self, r, force=False):
        """The run's own preview pictures, oldest first (before any run since Fizgig started: the last run's). Other
        LoRAs' previews share the folder, so the file names say which are its."""
        which = (r.get("output_dir") or "", r.get("lora") or "")
        now = time.time()
        with self._lock:
            if not force and self._files[0] == which and now - self._files[1] < 1.5:
                return self._files[2]
            files = self._find(*(which if which[0] else self._last_run()))
            self._files = (which, now, files)
            if files:
                newest = (files[-1], os.path.getmtime(files[-1]) if os.path.exists(files[-1]) else 0.0)
                if newest != self.preview:
                    if self.preview[0]:
                        self.preview_new_until = now + 2.5        # a new one: it flashes
                    self.preview = newest
            return files

    @staticmethod
    def _last_run():
        """(output folder, LoRA) of the last run on record."""
        try:
            v = (_srv().load_state().get("last_run") or {}).get("values") or {}
            name = str(v.get("LORA_NAME") or "").strip()
            return (str(v.get("LORA_OUTPUT_DIR") or "").strip() or _srv().default_output_dir(), name) if name else ("", "")
        except Exception:
            return "", ""

    @staticmethod
    def _find(folder, lora):
        if not folder:
            return []
        out = []
        for f in glob.glob(os.path.join(glob.escape(folder), "sample", "*.png")):
            if not os.path.basename(f).startswith(".") and (not lora or _preview_of(f) == lora):
                try:
                    out.append((os.path.getmtime(f), f))
                except OSError:
                    pass
        return [f for _t, f in sorted(out)]

    def newest_preview(self, r, force=False):
        files = self.previews(r, force)
        return files[-1] if files else ""

    def prompts(self, r):
        """{prompt number as in the file name: its newest preview}."""
        return {preview_parts(f)[1]: f for f in self.previews(r)}

    def history(self, r, prompt=""):
        """One prompt's previews (or all of them), oldest first."""
        return [f for f in self.previews(r) if not prompt or preview_parts(f)[1] == prompt]

    def gpu(self):
        now = time.time()
        with self._lock:
            if now - self._gpu_at < 2.0:
                return self._gpu
            self._gpu_at = now
        st = dict(_srv()._stats)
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

    def queue(self):
        """How many runs are waiting."""
        return len(_srv().webqueue.status().get("items") or [])

    # ---- Studio: its sliders live in the open page (server.deck_studio_*) ------------------------------------------
    def studio_state(self):
        """What the open Studio page last said. It says nothing once another tab is open, so whether the model is still
        loaded comes from Studio itself."""
        st = _srv()._deck_studio.get("state") or {}
        return {**st, "ready": False} if st.get("ready") and _srv().studio._S["state"] != "ready" else st

    def studio_status(self):
        return _srv().studio.status()

    def studio_image(self, which):
        return _srv().studio.image(which, "") or ""

    def studio_send(self, **cmd):
        if _srv()._page_tab["tab"] != "studio":        # the sliders are in Studio's page: open it, and it takes this press
            self.show_tab("studio")
        _srv().deck_studio_send(cmd)

    # ---- acting: Fizgig's API on this computer --------------------------------------------------------------------
    def api(self, path, body=None):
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

    def show_tab(self, tab):
        """The open Fizgig page switches to this tab (it reads it with the run's state, within a second)."""
        _srv()._deck_tab.update(tab=tab, at=time.time())

    def start(self):
        """Start (or resume) as the Training tab would. Returns (ok, a few words to show)."""
        r = self.run()
        if r.get("state") == "paused":
            res = self.api("/api/resume", {})
        elif r.get("running"):
            return False, "Already training"
        else:
            st = _srv().load_state()
            fam = st.get("family") or ""
            res = self.api("/api/start", {"family": fam, "values": (st.get("values") or {}).get(fam) or {},
                                          "image_folder": st.get("image_folder") or ""})
        if res.get("warnings") or res.get("problems") or res.get("error"):
            self.show_tab("training")
            return False, "Check the screen"
        return True, "Starting"

    def pause(self):
        res = self.api("/api/pause", {})
        return (False, res["error"][:30]) if res.get("error") else (True, "Pauses at epoch end")

    def stop(self):
        res = self.api("/api/stop", {})
        return (True, "Stopped") if res.get("ok") else (False, "Nothing running")

    def now(self, what):
        """what: "sample" (previews now) or "save" (a checkpoint now)."""
        res = self.api("/api/run/now", {"what": what})
        return (False, res["error"][:30]) if res.get("error") else (
            True, "Previews soon" if what == "sample" else "Saving now")

    def queue_next(self):
        res = self.api("/api/queue/start", {})
        return (False, res["error"][:30]) if res.get("error") else (True, "Next run soon")


# ---- the made-up one, for the editors ------------------------------------------------------------------------------
_SKIES = [((250, 170, 90), (120, 60, 140)), ((120, 190, 240), (40, 70, 130)), ((240, 130, 150), (70, 50, 110)),
          ((160, 220, 190), (30, 90, 100)), ((250, 210, 130), (190, 80, 70)), ((180, 160, 240), (40, 40, 90))]


def example_picture(n):
    """A small drawn landscape, made once in the temp folder: stands in for a preview in the editors."""
    path = os.path.join(tempfile.gettempdir(), f"fizgig_example_v1_e{n // 6 + 1:06d}_{n % 6:02d}_0_0.png")
    if os.path.isfile(path):
        return path
    from PIL import Image, ImageDraw
    top, bottom = _SKIES[n % len(_SKIES)]
    W = H = 512
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    mix = lambda a, b, t: tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
    for y in range(H):
        d.line([(0, y), (W, y)], fill=mix(bottom, top, min(1.0, y / (H * .7))))
    sx = 120 + (n * 97) % 280
    d.ellipse([sx - 46, 190, sx + 46, 282], fill=mix(top, (255, 255, 255), .6))
    for j, base in enumerate((300, 350, 410)):
        pts = [(x, base + 40 * math.sin(x / (70 + 25 * j) + n * 1.7 + j) + 14 * math.sin(x / 23 + j)) for x in range(0, W + 8, 8)]
        d.polygon(pts + [(W, H), (0, H)], fill=mix(bottom, (8, 12, 20), .3 + .28 * j))
    im.save(path + ".tmp", "PNG")
    os.replace(path + ".tmp", path)
    return path


class DemoFeed(Feed):
    """A run half way, a queue, Studio with six groups. Nothing it is asked to do does anything."""

    def __init__(self):
        super().__init__()
        self._vals = {f"b{i}": [True, g[2], False, 1.0] for i, g in enumerate(self._GROUPS)}
        self.losses = [.42 - .16 * (1 - math.exp(-i / 14)) + .022 * math.sin(i * 1.9) * math.exp(-i / 60) for i in range(44)]

    def run(self):
        return {"state": "running", "running": True, "stage": "Training", "lora": "my_lora", "family": "krea2",
                "output_dir": "", "pause": None,
                "progress": {"epoch": 7, "total_epochs": 12, "percent": 58.0, "step": 812, "total_steps": 1400,
                             "loss": "0.271", "eta": "14:20", "speed": "1.42 s/it"}}

    def previews(self, r, force=False):
        return [example_picture(n) for n in range(12)]

    def gpu(self):
        return {"used": 19 * 2 ** 30, "total": 32 * 2 ** 30, "temp": 64, "util": 97}

    def queue(self):
        return 2

    _GROUPS = [("Style", "#5B9BD5", 1.0), ("Identity", "#70AD47", 1.15), ("Details", "#ED7D31", .8), ("Early", "#5BB3A6", 1.0),
               ("Middle", "#B8A547", 1.3), ("Late", "#A78BFA", .55), ("Text", "#93C5FD", 1.0), ("Output", "#F59E0B", 1.0)]

    def studio_state(self):
        ids = [f"b{i}" for i in range(len(self._GROUPS))]
        return {"ready": True, "zones": [{"key": f"c:{i}", "label": g[0], "color": g[1], "ids": [ids[i]]}
                                         for i, g in enumerate(self._GROUPS)],
                "blocks": [{"id": ids[i], "label": f"Block {i}", "color": g[1]} for i, g in enumerate(self._GROUPS)],
                "vals": self._vals,
                "primary": ids, "donorBlocks": [], "undo": 3, "redo": 1, "fresh": 4, "frozen": 0}

    def studio_status(self):
        return {"state": "ready", "shown": 1}

    def studio_image(self, which):
        return example_picture(0 if which == "baseline" else 4)

    def studio_send(self, **cmd):
        """The made-up sliders move, so Try it feels like the real thing."""
        op, v = cmd.get("op"), self._vals.get("b" + str(cmd.get("zone") or cmd.get("block") or "")[2:].lstrip("b"))
        if op == "reset":
            for x in self._vals.values():
                x[:2] = [True, 1.0]
        elif op == "lucky":
            import random
            for x in self._vals.values():
                x[1] = round(random.uniform(.4, 1.5), 2)
        elif v is not None and op == "nudge":
            v[:2] = [True, round(max(-3, min(3, v[1] + cmd["delta"])), 2)]
        elif v is not None and op == "set":
            v[:2] = [True, cmd["value"]]
        elif v is not None and op == "toggle":
            v[0] = not v[0]
        elif v is not None and op == "one":
            v[:2] = [True, 1.0]

    def show_tab(self, tab):
        pass

    def start(self):
        return True, "Starting"

    def pause(self):
        return True, "Pauses at epoch end"

    def stop(self):
        return True, "Stopped"

    def now(self, what):
        return True, "Previews soon" if what == "sample" else "Saving now"

    def queue_next(self):
        return True, "Next run soon"


FEED = Feed()
