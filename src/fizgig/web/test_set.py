"""The Subjects card's ready-made test set for Fizgig LoRA Isolation: scripts/isolation_test_set.py run as its own
process (Stop ends it, a second try carries on), and the Training and Samples tabs filled in to train it."""
import os
import subprocess
import sys
import threading

from fizgig import user_data
from fizgig.scripts import isolation_test_set as its

FOLDER = os.path.join(user_data.USER_DATA, "isolation_test_set")
_lock = threading.Lock()
_job = {"proc": None, "state": "idle", "message": ""}


def _log_path():
    return os.path.join(FOLDER, "log.txt")


def start(family):
    from fizgig.dataset import automask
    if family not in its.offered():
        raise ValueError("This model doesn't train with LoRA Isolation and masks.")
    if not automask.available():
        raise ValueError("Making masks needs the ai-edge-litert package: run the updater (update_fizgig) to add it.")
    with _lock:
        if _job["proc"] is not None and _job["proc"].poll() is None:
            raise ValueError("The test set is already being made.")
        os.makedirs(FOLDER, exist_ok=True)
        with open(_log_path(), "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, os.path.abspath(its.__file__), FOLDER, "--model", family],
                                    stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                                    **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
        _job.update(proc=proc, state="running", message="")
    return status()


def status():
    with _lock:
        p = _job["proc"]
        if _job["state"] == "running" and p.poll() is not None:
            _job["state"] = "done" if p.returncode == 0 else "failed"
            if p.returncode:
                try:
                    with open(_log_path(), encoding="utf-8", errors="replace") as f:
                        lines = [ln.strip() for ln in f if ln.strip()]
                except OSError:
                    lines = []
                _job["message"] = lines[-1] if lines else "it stopped without saying why"
        state, message = _job["state"], _job["message"]
    photos, total = its.photos_made(FOLDER)
    return {"state": state, "message": message, "photos": photos, "total": total, "made": its.is_made(FOLDER)}


def stop():
    with _lock:
        p = _job["proc"]
        if _job["state"] == "running" and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
            _job.update(state="stopped", message="")
    return status()


def setup(desc, values):
    """The form filled in to train the set: this model's starting settings with the test set's preset, prompts and
    preview size. Kept from the form: the model card, the output folder, and the Memory card (not a resume path)."""
    from fizgig.families import form
    out = dict(values)
    for sec in form.form(desc)["sections"]:
        if sec["tab"] == "training" and sec["id"] not in ("model", "output", "memory"):
            for r in sec["rows"]:
                if r and r["kind"] not in ("note", "shown"):
                    out[r["key"]] = r["default"]
                    out.update({p["key"]: p["default"] for p in r.get("parts") or []})
    rows = {r["key"]: r for sec in form.form(desc)["sections"] for r in sec["rows"] if r}
    out = form.apply_preset(desc, out, its.preset(desc, os.path.join(FOLDER, "thrisk")))
    out.update({"LORA_NAME": f"isolation_test_{desc.key}", "RESUME_TRAINING": "", "SAMPLE_ENABLED": True,
                "SAMPLE_PROMPT": "\n".join(its.PROMPTS), "__preset": its.NAME})
    out.update({k: "" for k in ("SAMPLE_REFERENCE", "SAMPLE_FIRST_FRAME", "SAMPLE_LAST_FRAME") if k in rows})
    out.update({k: rows[k]["default"] for k in ("SAMPLE_WIDTH", "SAMPLE_HEIGHT") if k in rows})
    out["SAMPLE_EVERY_N_EPOCHS"] = str(its.every(desc))                        # a preview per save
    if desc.key == "minimax":                         # as the guide's run: room for three people
        out.update({"SAMPLE_WIDTH": "1024", "SAMPLE_HEIGHT": "768"})
    return out


def use(family, values):
    """What the page loads: the model, its settings and the training folder. The preset and prompts are saved too."""
    from fizgig.families.registry import get
    if family not in its.offered():
        raise ValueError("This model doesn't train with LoRA Isolation and masks.")
    if not its.is_made(FOLDER):
        raise ValueError("The test set isn't finished: press Make the test set.")
    desc = get(family)
    its.save_settings(desc, FOLDER, user_data.PRESETS_DIR)
    return {"family": family, "values": setup(desc, values), "image_folder": os.path.join(FOLDER, "vorlk")}
