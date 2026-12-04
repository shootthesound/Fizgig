"""What Fizgig is doing, for anything in the hardware layer to show, and Fizgig's own actions for it to press: the
run's state and progress, the recent losses, the newest preview, the GPU; Start / Pause / Stop / previews now through
Fizgig's API on this computer (the same checks the page makes). One Feed serves every device."""
import glob
import json
import os
import time
import urllib.request


def _srv():
    from fizgig.web import server
    return server


class Feed:
    def __init__(self):
        self.losses = []                       # the run's recent losses (60 at most)
        self.ended = None                      # set to the state a run just ended in, until taken with take_ended()
        self.preview_new_until = 0.0           # a new preview flashes until then
        self.preview = ("", 0.0)               # (path, mtime) of the newest preview
        self._last_loss = None
        self._run_state = None
        self._gpu = {}
        self._gpu_at = 0.0
        self._nvml = None
        self._preview_at = 0.0

    # ---- reading ------------------------------------------------------------------------------------------------
    def run(self):
        """The run as the server has it, with the losses and the end-of-run mark kept up to date."""
        s = _srv()
        with s._lock:
            r = {k: s._run.get(k) for k in ("state", "stage", "progress", "output_dir", "lora", "family", "pause")}
            r["running"] = s._run["proc"] is not None and s._run["proc"].poll() is None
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
            self.ended = st
        if st == "running" and self._run_state not in ("running", "pausing"):
            self.losses = []
        self._run_state = st

    def take_ended(self):
        e, self.ended = self.ended, None
        return e

    def newest_preview(self, r, force=False):
        now = time.time()
        if not force and now - self._preview_at < 2.0:
            return self.preview[0]
        self._preview_at = now
        out = r.get("output_dir") or ""
        files = [f for f in glob.glob(os.path.join(glob.escape(out), "sample", "*.png")) if not os.path.basename(f).startswith(".")] \
            if out else []
        if not files:
            files = []
            try:                                  # between runs: the newest preview of the last run on record
                last = (_srv().load_state().get("last_run") or {})
                d = last.get("output_dir") if isinstance(last, dict) else ""
                files = glob.glob(os.path.join(glob.escape(d), "sample", "*.png")) if d else []
            except Exception:
                pass
        if not files:
            return self.preview[0]
        newest = max(files, key=os.path.getmtime)
        mt = os.path.getmtime(newest)
        if (newest, mt) != self.preview:
            if self.preview[0]:
                self.preview_new_until = now + 2.5        # a new one: it flashes
            self.preview = (newest, mt)
        return newest

    def gpu(self):
        now = time.time()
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


FEED = Feed()
