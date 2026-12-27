"""The web UI's Captions tab: the desktop Captions tab's tools, run on the machine training.

AI captions use the captioners in fizgig/captioners/ (each a description + a small class, in Fizgig's language), run
by the worker (fizgig.scripts.batch_caption --serve): one process that keeps its model
loaded between batches, so a single re-caption is quick, until Unload, a model change, or a run needs the GPU (it
quits before any run starts, on either side). Static captions, song captions and Find & Replace are file operations
here. Bilingual translation runs fizgig.scripts.translate_captions. One job at a time; status() is what the page
polls.

The instruction task menu is fizgig.krea2.caption_text.CAPTION_TASKS, for any captioner that follows an instruction;
edits are kept in Preferences (caption_qwen_instructions), which auto-recaption reads too.
"""
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

from fizgig.user_data import user_file  # noqa: E402  (Fizgig's own files: user_data/)
from fizgig.dataset.masks import is_mask_file  # noqa: E402
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
JOB_DIR = user_file("caption_jobs")

def read_text(path) -> str:
    """A caption file's words, whatever wrote it: UTF-8 (a BOM dropped), UTF-16 with its BOM, else Windows-1252 (older
    Windows tools save that) - so one such file never empties a folder's caption list (#225). OSError if it isn't
    there."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


from fizgig import captioners as _captioners  # noqa: E402  (descriptions only: no torch, no model code)

QWEN_KEY = "qwen3vl"          # the captioner whose file is Preferences' "captioner" (captioner_for)
# the secondary captioning model (#270): Preferences' optional row. Set, it captions everything (the Captions tab and
# auto-recaption); empty, the Krea 2 text encoder (Qwen3-VL-4B) does. Comfy-Org's Qwen3-VL-8B builds the loader reads
SECONDARY_PREF = "captioner_secondary"
SECONDARY_LINKS = (("fp8 (10.6 GB, about 10.5 GB of VRAM)", "Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_fp8_scaled.safetensors"),
                   ("bf16 (17.5 GB, about 17 GB of VRAM)", "Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_bf16.safetensors"))


# ---- Preferences' Other captioning models: each one's download, from the registry ---------------------------
_dl = {}                      # key -> {"state": "downloading" / "failed", "error"}
_dl_lock = threading.Lock()


def _repo_dir(repo):
    from huggingface_hub.constants import HF_HUB_CACHE
    return os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))


def _downloaded(desc) -> bool:
    """Its pinned snapshot is in the Hugging Face cache with its weights (a first use's download counts too)."""
    try:
        from huggingface_hub import snapshot_download
        snap = snapshot_download(desc.files.repo, revision=desc.files.revision, local_files_only=True)
    except Exception:
        return False
    return any(n.endswith((".safetensors", ".bin")) for n in os.listdir(snap)) if os.path.isdir(snap) else False


def _cached_gb(repo) -> float:
    """What of the repo is on disk so far (finished and partial files), for a download's progress."""
    total = 0
    for root, _dirs, names in os.walk(os.path.join(_repo_dir(repo), "blobs")):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))
            except OSError:
                pass
    return total / 2 ** 30


def other_captioners():
    """[{key, label, blurb, size_gb, downloaded, state, done_gb, error}] for every captioner that downloads itself."""
    out = []
    for d in _captioners.CAPTIONERS:
        if not isinstance(d.files, _captioners.HFRepo):
            continue
        with _dl_lock:
            job = dict(_dl.get(d.key) or {})
        busy = job.get("state") == "downloading"
        out.append({"key": d.key, "label": d.label, "blurb": d.blurb, "size_gb": d.size_gb,
                    "downloaded": False if busy else _downloaded(d), "state": job.get("state", ""),
                    "done_gb": round(_cached_gb(d.files.repo), 2) if busy else 0.0, "error": job.get("error", "")})
    return out


def download_captioner(key, prefs=None):
    """Fetch one captioner now (its first use would otherwise), in the background: the worker's --fetch, which runs
    the captioner's own fetch() - its pinned files, and whatever else its first use caches - in its own process."""
    d = _captioners.get(key)
    if d is None or not isinstance(d.files, _captioners.HFRepo):
        raise ValueError("Unknown captioning model.")
    with _dl_lock:
        if (_dl.get(key) or {}).get("state") == "downloading":
            return {"ok": True}
        _dl[key] = {"state": "downloading"}

    def run():
        try:
            proc = _popen([sys.executable, "-m", "fizgig.scripts.batch_caption", "--fetch", d.key], prefs or {})
            last = ""
            for line in proc.stdout:
                if line.strip():
                    last = line.strip()
            proc.wait()
            if proc.returncode or last != "DONE":
                raise RuntimeError(last[len("FAIL: "):] if last.startswith("FAIL: ") else last or "it stopped")
            with _dl_lock:
                _dl.pop(key, None)
            _log(f"Downloaded {d.label}")
        except Exception as e:
            with _dl_lock:
                _dl[key] = {"state": "failed", "error": str(e)[:300]}
    threading.Thread(target=run, daemon=True).start()
    return {"ok": True}


def captioner_problem(path) -> str:
    """Why a file can't be the captioner, from its safetensors header alone ("" = it can): a Qwen3-VL 4B or 8B in a
    build the loader reads (bf16 or fp8 scaled). ComfyUI's int8 ConvRot / w4a8 builds (int8 / uint8 weights) don't load.
    Only a .safetensors file is opened at all: a Q4_K_M GGUF quant set as the secondary captioner made /api/prefs take
    15 s at every page load, because its first eight bytes are its magic and version and read as a header length of
    14,064,895,815 - the read then slurped 14.06 GB of weights (6.76 s) before the parse died on them (6.61 s more),
    on a 19.8 GB file. Naming is the rule: a .safetensors file that isn't one is met by the header check below."""
    import struct
    if not str(path).lower().endswith(".safetensors"):
        return "it isn't a safetensors file"
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
    except (OSError, ValueError, struct.error):
        return "the file can't be read"
    if not any(k.startswith(("visual.", "model.visual.")) for k in head):
        return "it isn't a Qwen3-VL file (no vision tower)"
    if not any(k.endswith("embed_tokens.weight") and isinstance(v, dict) and v.get("shape", [0])[-1] in (2560, 4096)
               for k, v in head.items()):
        return "it isn't a Qwen3-VL 4B or 8B"
    if any(isinstance(v, dict) and k.endswith(".weight") and v.get("dtype") in ("I8", "U8") for k, v in head.items()):
        return "this build (int8 / w4a8) can't be read - use the bf16 or fp8 file"
    return ""


CUSTOM_TASK = "Custom…"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}   # the picture formats training reads, and no others


def caption_ext(ext) -> str:
    """The caption files' extension (Training > Caption Extension): .txt unless a plain one like .caption is set."""
    ext = str(ext or "").strip()
    if ext and not ext.startswith("."):
        ext = "." + ext
    return ext if re.fullmatch(r"\.[A-Za-z0-9_]{1,12}", ext) else ".txt"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a"}

_lock = threading.Lock()
_st = {"state": "idle", "job": "", "done": 0, "total": 0, "ok": 0, "fail": 0, "log": [], "model": "",
       "proc": None, "key": None, "ready": None, "job_proc": None}


def _log(line):
    with _lock:
        _st["log"].append(line)
        del _st["log"][:-400]


def status():
    with _lock:
        out = {k: _st[k] for k in ("state", "job", "done", "total", "ok", "fail", "model")}
        out["phase"] = _st.get("phase") or "loading"      # while state is "loading": "downloading" or "loading"
        out["log"] = _st["log"][-200:]
        out["loaded"] = _st["proc"] is not None and _st["proc"].poll() is None
    return out


def _busy():
    with _lock:
        return _st["state"] not in ("idle", "loaded")


# ---- what the page offers ------------------------------------------------------------------------------------
def _tasks():
    from fizgig.krea2.caption_text import CAPTION_TASKS, DEFAULT_CAPTION_TASK   # text only: no torch to load
    return CAPTION_TASKS, DEFAULT_CAPTION_TASK


def _overrides(prefs):
    raw = prefs.get("caption_qwen_instructions")
    out = dict(raw) if isinstance(raw, dict) else {}
    legacy = str(prefs.get("caption_qwen_instruction", "") or "").strip()
    if legacy and "custom" not in out:
        out["custom"] = legacy
    return out


def _offered(captioner):
    """The registry's captioners the Captions tab can use now: one whose file Preferences holds needs it set."""
    return [d for d in _captioners.CAPTIONERS
            if not (isinstance(d.files, _captioners.PrefFile) and d.files.pref == "captioner" and not captioner)]


def options(prefs, captioner, secondary=""):
    """The captioners (label, kind, tasks, whether each follows an instruction), the default (Qwen3-VL when its file is
    set), and each instruction task's text (the edited one if there is one), its shipped text and its suggested
    length. secondary: the secondary captioning model's file when it is the one captioning."""
    tasks, default = _tasks()
    ovr = _overrides(prefs)
    qwen = []
    for key, (label, text, tokens) in tasks.items():
        qwen.append({"key": key, "label": label, "tokens": tokens, "builtin": text,
                     "instruction": str(ovr.get(key) or "").strip() or text, "edited": bool(ovr.get(key))})
    custom_builtin = tasks[default][1]
    qwen.append({"key": "custom", "label": CUSTOM_TASK, "tokens": tasks[default][2], "builtin": custom_builtin,
                 "instruction": str(ovr.get("custom") or "").strip() or custom_builtin, "edited": bool(ovr.get("custom"))})
    offered = _offered(captioner)
    qwen_label = _captioners.get(QWEN_KEY).label
    return {"models": [d.label for d in offered],
            "captioners": [{"label": d.label, "key": d.key, "kind": d.kind, "instruction": d.instruction,
                            "frames": d.frames,
                            "tasks": list(d.tasks), "default_task": d.default_task, "hint": d.hint,
                            "size_gb": d.size_gb, "licence": d.licence,
                            "prompt_types": [list(t) for t in d.prompt_types], "prompt_lengths": list(d.prompt_lengths),
                            "default_length": d.default_length,
                            "prompt_extras": [{"label": l, "text": t, "on": on} for l, t, on in d.prompt_extras]}
                           for d in offered],
            "default_model": qwen_label if captioner else offered[0].label,
            "instruction_tasks": qwen, "default_instruction_task": tasks[default][0],
            "qwen_available": bool(captioner), "secondary": os.path.basename(secondary) if secondary else ""}


def instruction_override(prefs, key, text):
    """The new caption_qwen_instructions value with `key` set to `text` (dropped when it is the shipped text)."""
    tasks, default = _tasks()
    builtin = tasks[key][1] if key in tasks else tasks[default][1]
    ovr = _overrides(prefs)
    text = str(text or "").strip()
    if not text or text == builtin.strip():
        ovr.pop(key, None)
    else:
        ovr[key] = text
    return ovr


# ---- the files a job works on --------------------------------------------------------------------------------
def media_files(folder, clips, photos=True, audio=False):
    """The files a family captions: pictures (unless it trains on no pictures - a song folder's waveform previews
    are not training data), .mp4 clips when it trains on clips, and recordings when asked (Static captions)."""
    exts = (IMAGE_EXTS if photos else set()) | ({".mp4"} if clips else set()) | (AUDIO_EXTS if audio else set())
    try:
        return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                      if os.path.splitext(n)[1].lower() in exts and os.path.isfile(os.path.join(folder, n))
                      and not is_mask_file(n))
    except OSError:
        return []


def with_crops(folder):
    """[the folder] and, when it trains detail crops, its largest crop folder (what the Captions tab shows)."""
    from fizgig.dataset import detail_crops
    big = detail_crops.largest(folder)
    return [folder] + ([big] if big else [])


def static_captions(folder, trigger, overwrite, clips, photos=True, voice=False, ext=".txt"):
    """The trigger word as every file's caption (only files without one unless overwrite); a family that trains on
    recordings gets them too, and so do the folder's detail crops."""
    if not trigger.strip():
        raise ValueError("Type a trigger word first.")
    made = skipped = 0
    for p in [p for f in with_crops(folder) for p in media_files(f, clips, photos, audio=voice)]:
        cap = os.path.splitext(p)[0] + ext
        if os.path.exists(cap) and not overwrite:
            skipped += 1
            continue
        with open(cap, "w", encoding="utf-8") as f:
            f.write(trigger.strip())
        made += 1
    _mirror_crops([folder], ext)
    _log(f"Static captions: {made} written, {skipped} kept (they had one)")
    return {"written": made, "skipped": skipped}


def song_captions(folder, trigger, words, overwrite, ext=".txt"):
    """"<trigger>, <common words>" beside every song (as the desktop's Caption every song)."""
    caption = ", ".join(p for p in (trigger.strip().rstrip(","), " ".join(words.split()).strip(", ")) if p)
    if not caption:
        raise ValueError("Type a trigger word or the words every song shares first.")
    try:
        songs = sorted(n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in AUDIO_EXTS)
    except OSError:
        songs = []
    if not songs:
        raise ValueError("No songs (wav, mp3, flac, m4a) in the training folder.")
    made = skipped = 0
    for n in songs:
        cap = os.path.join(folder, os.path.splitext(n)[0] + ext)
        if os.path.exists(cap) and not overwrite:
            skipped += 1
            continue
        with open(cap, "w", encoding="utf-8") as f:
            f.write(caption)
        made += 1
    _log(f"Song captions: {made} written ({caption}), {skipped} kept (they had one)")
    return {"written": made, "skipped": skipped, "caption": caption}


def _caption_files(folder, ext):
    """The folder's caption files, then its largest detail crops' (the ones the Captions tab shows)."""
    return [fp for f in with_crops(folder) for fp in sorted(glob.glob(os.path.join(glob.escape(f), "*" + ext)))]


def _caption_name(folder, fp):
    """A caption's name in a change list: a detail crop's says so."""
    n = os.path.basename(fp)
    return n if os.path.dirname(fp) == folder else f"{n} (detail crop)"


def find_replace(folder, find, replace, apply, ext=".txt"):
    """Case-insensitive find & replace across the folder's .txt captions: the changes, and (apply) written."""
    if not find:
        raise ValueError("Type the text to find first.")
    pat = re.compile(re.escape(find), re.IGNORECASE)
    changes = []
    for fp in _caption_files(folder, ext):
        if fp.lower().endswith(".lyrics.txt"):          # a song's lyrics are the words sung, not a caption
            continue
        try:
            old = read_text(fp)
        except OSError:
            continue
        if not pat.search(old):
            continue
        new = pat.sub(lambda _m: replace, old)
        changes.append({"name": _caption_name(folder, fp), "old": old[:300], "new": new[:300]})
        if apply:
            # newline="": the text keeps its own line ends. Written as text, a file saved by a Windows editor
            # (CR LF) came back with CR CR LF, an empty line between its captions in that editor
            with open(fp, "w", encoding="utf-8", newline="") as f:
                f.write(new)
    if apply:
        _mirror_crops([folder], ext)
        _log(f"Find & Replace: '{find}' -> '{replace}' in {len(changes)} captions")
    return {"changes": changes, "applied": bool(apply)}


def add_text(folder, start, end, trigger, apply, ext=".txt", each_line=False):
    """Text added to the start and/or end of every .txt caption (not songs' lyrics): the changes, and (apply)
    written. The start goes after the trigger word when a caption opens with it, so captions stay trigger-first; a
    caption that already has the text is left as it is. each_line: a file of several captions (one a line) has each
    line done on its own."""
    start, end, trigger = (str(x or "").strip().strip(",").strip() for x in (start, end, trigger))
    if not (start or end):
        raise ValueError("Type what to add to the start or the end first.")
    has = lambda cap, t: re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", cap, re.IGNORECASE)
    changes = []
    for fp in _caption_files(folder, ext):
        if fp.lower().endswith(".lyrics.txt"):
            continue
        try:
            old = read_text(fp)
        except OSError:
            continue
        def one(new):
            if start and not has(new, start):
                m = re.match(r"\s*" + re.escape(trigger) + r"(?!\w)\s*,?\s*", new, re.IGNORECASE) if trigger else None
                new = (new[:m.end()].rstrip(" ,") + ", " + start + (", " + new[m.end():] if new[m.end():] else "")
                       if m else start + (", " + new if new else ""))
            if end and not has(new, end):
                new = (new.rstrip(" .,") + ", " if new else "") + end
            return new
        lines = [ln.strip() for ln in old.splitlines() if ln.strip()]
        multi = each_line and len(lines) > 1
        new = "\n".join(one(ln) for ln in lines) if multi else one(old.strip())
        if new == ("\n".join(lines) if multi else old.strip()):
            continue
        changes.append({"name": _caption_name(folder, fp), "old": old[:300], "new": new[:300]})
        if apply:
            with open(fp, "w", encoding="utf-8", newline="") as f:     # its own line ends, as Find & Replace
                f.write(new)
    if apply:
        _mirror_crops([folder], ext)
        _log(f"Added to {len(changes)} captions" + (f": '{start}' at the start" if start else "")
             + (f"{' and' if start else ':'} '{end}' at the end" if end else ""))
    return {"changes": changes, "applied": bool(apply)}


# ---- the AI worker -------------------------------------------------------------------------------------------
def need_gb(model) -> float:
    """What a captioner needs on the card (its description), for the check beside a running run."""
    d = _captioners.get(model)
    return d.vram_gb if d else 8.0


def _files(desc, captioner):
    """The worker's files for a captioner whose file Preferences holds; one that downloads itself needs none here."""
    return {"path": captioner} if isinstance(desc.files, _captioners.PrefFile) else {}


def _worker_config(desc, captioner, clips):
    return {"captioner": desc.key, "files": _files(desc, captioner), "include_video": bool(clips)}


def _crop_images(images, overwrite, ext):
    """(the files to caption, the training folders whose detail crops then mirror their captions): a detail crop is
    captioned at the largest size it has, and that caption is copied over its other sizes (detail_crops.share_captions);
    without overwrite, one with a caption at its largest size is left out."""
    from fizgig.dataset import detail_crops
    out, roots = [], []
    for p in images:
        d = os.path.dirname(p)
        if not detail_crops.is_crop_dir(d):
            out.append(p)
            continue
        root = detail_crops.root_of(d)
        if root not in roots:
            roots.append(root)
        name = os.path.basename(p)
        big = next((os.path.join(o, name) for _l, o in detail_crops.sizes(root)[::-1]
                     if os.path.isfile(os.path.join(o, name))), p)
        if (overwrite or not os.path.isfile(os.path.splitext(big)[0] + ext)) and big not in out:
            out.append(big)
    return out, roots


def _mirror_crops(roots, ext):
    from fizgig.dataset import detail_crops
    n = sum(detail_crops.share_captions(r, ext) for r in roots)
    if n:
        _log(f"Copied {n} caption(s) to the same detail crops at their other sizes")
    return n


_on_end = [None]          # a queued caption job's callback: fn("finished" | "stopped" | "failed"), called once


def when_done(fn):
    """Call fn once with how the caption job just started ends (the queue moves on after it)."""
    _on_end[0] = fn


def _ended(result):
    fn, _on_end[0] = _on_end[0], None
    if fn is not None:
        try:
            fn(result)
        except Exception:
            pass


def _reader(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        with _lock:
            if line == "READY":
                _st["ready"].set()
                if _st["state"] == "loading":
                    _st["state"] = "running" if _st["job"] else "loaded"     # a queued job goes straight on
                continue
            if line.startswith("INFO: Downloading "):     # loading in two steps the first time (#366)
                _st["phase"] = "downloading"
            elif line.startswith("INFO: Loading "):
                _st["phase"] = "loading"
            m = re.match(r"PROGRESS: (\d+) (\d+)", line)
            if m:
                _st["done"], _st["total"] = int(m.group(1)), int(m.group(2))
                continue
            if line.startswith("OK: "):
                _st["ok"] += 1
            elif line.startswith("FAIL: "):
                _st["fail"] += 1
            roots = ()
            if line in ("DONE", "STOPPED"):
                _st["state"] = "loaded"
                _st["job"] = ""
                roots, _st["crop_roots"] = _st.get("crop_roots") or (), []
                ext = _st.get("crop_ext") or ".txt"
        _log(line)
        if roots:                                 # detail crops: the new captions over their other sizes
            _mirror_crops(roots, ext)
        if line in ("DONE", "STOPPED"):
            _ended("finished" if line == "DONE" else "stopped")
    with _lock:
        died = _st["proc"] is proc and bool(_st["job"])
        if _st["proc"] is proc:
            _st.update(proc=None, key=None, state="idle", job="", model="")
            if _st["ready"] is not None:
                _st["ready"].set()                # a worker that died loading wakes its waiter
    if died:                                      # the worker died part way through a job
        _ended("failed")


def _env(prefs):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYTHONPATH=os.path.join(BASE_DIR, "src"))
    from fizgig.web.server import gpu_env
    return gpu_env(env, prefs)                       # the same card as training


def _popen(cmd, prefs, stdin=False):
    kw = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
           | subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {"start_new_session": True})
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.PIPE if stdin else None, text=True, bufsize=1, encoding="utf-8",
                            errors="replace", env=_env(prefs), cwd=BASE_DIR, **kw)


def ai_captions(prefs, captioner, folder, model, task_label, instruction, max_tokens, trigger, overwrite, clips,
                only=None, photos=True, ext=".txt", threshold=0.35, leave_out="", underscores=False, add_line=False,
                first_line=False, clip_frames=1, revise=False):
    """Caption the folder's pictures (and clips) with a captioner from the registry (`model` is its label or key), or
    just `only` (a re-caption). The worker loads once and stays loaded for the next batch. A tagger keeps the tags
    scoring `threshold` or more, minus `leave_out` (comma-separated), underscores as spaces unless `underscores`.
    add_line: every file, each keeping its caption and getting the new one on a line of its own (Several captions per
    picture, #300). first_line: a re-caption of a file with several lines writes its first line and keeps the rest.
    revise (#466): a captioner that follows instructions is handed each file's caption to correct against the picture,
    so every file is captioned whatever overwrite says (one with no caption yet, from scratch); not with add_line."""
    revise = bool(revise) and not add_line and bool(getattr(_captioners.get(model), "instruction", None))
    overwrite = bool(overwrite) or revise
    if _busy():
        raise ValueError("A captioning job is already running. Stop it first.")
    desc = _captioners.get(model)
    if desc is None:
        raise ValueError(f"Unknown caption model: {model}")
    if isinstance(desc.files, _captioners.PrefFile) and not captioner:
        raise ValueError("Qwen3-VL needs the Krea 2 text encoder set in Preferences.")
    model = desc.label
    images = [p for p in (only or [p for f in with_crops(folder) for p in media_files(f, clips, photos)])
              if os.path.isfile(p)]
    if not images and not only:
        raise ValueError("Nothing here for the AI to caption: this model trains on recordings. Use Static Caption All "
                         "or Caption every song." if not photos and not clips else
                         "No pictures or clips in the training folder.")
    if not only and not overwrite and not add_line:
        images = [p for p in images if not os.path.exists(os.path.splitext(p)[0] + ext)]
    images, roots = _crop_images(images, overwrite or add_line or bool(only), ext)    # detail crops: at their largest size
    if not images:
        raise ValueError("Every file already has a caption. Tick Overwrite to caption them again."
                         if not only else "That file isn't there any more.")
    os.makedirs(JOB_DIR, exist_ok=True)
    key = (desc.key, json.dumps(_files(desc, captioner)), bool(clips))
    with _lock:
        alive = _st["proc"] is not None and _st["proc"].poll() is None
        same = alive and _st["key"] == key
    if alive and not same:
        unload()
    with _lock:
        alive = _st["proc"] is not None and _st["proc"].poll() is None
    if not alive:
        cfg_path = os.path.join(JOB_DIR, "worker_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(_worker_config(desc, captioner, clips), f)
        proc = _popen([sys.executable, "-m", "fizgig.scripts.batch_caption", "--serve", "--config", cfg_path], prefs,
                      stdin=True)
        with _lock:
            _st.update(proc=proc, key=key, state="loading", model=model, ready=threading.Event(), phase="loading")
        _log(f"Loading {model}…")
        threading.Thread(target=_reader, args=(proc,), daemon=True).start()
    list_file, stop_file = os.path.join(JOB_DIR, "images.txt"), os.path.join(JOB_DIR, "stop")
    with open(list_file, "w", encoding="utf-8") as f:
        f.write("\n".join(images) + "\n")
    try:
        os.remove(stop_file)
    except OSError:
        pass
    job = {"list_file": list_file, "max_new_tokens": int(max_tokens or 120), "trigger": trigger.strip(),
           "stop_file": stop_file, "caption_ext": ext, **({"add_line": True} if add_line else {}),
           **({"first_line": True} if first_line and not add_line else {})}
    if revise:
        job["revise"] = True
    if clips and desc.frames > 1 and int(clip_frames or 1) > 1:     # #351: a clip seen as several frames
        job["clip_frames"] = min(int(clip_frames), desc.frames)
    if desc.instruction:
        instr = os.path.join(JOB_DIR, "instruction.txt")
        with open(instr, "w", encoding="utf-8") as f:
            f.write(instruction.strip())
        job["instruction_file"] = instr
    if desc.tasks:
        job["task"] = task_label if task_label in desc.tasks else desc.default_task
    if desc.kind == "tags":
        job.update(threshold=min(max(float(threshold or 0.35), 0.01), 0.99), underscores=bool(underscores),
                   leave_out=[t.strip() for t in str(leave_out or "").split(",") if t.strip()])
    job_path = os.path.join(JOB_DIR, "job.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f)
    with _lock:
        _st.update(job="re-caption" if only else "captions", done=0, total=len(images), ok=0, fail=0,
                   crop_roots=roots, crop_ext=ext)
        if _st["state"] == "loaded":
            _st["state"] = "running"                  # busy from now: a second job waits for this one
        ready, proc = _st["ready"], _st["proc"]

    def send():
        while not ready.wait(5):                  # the model loads first (minutes the first time: a download)
            if proc is None or proc.poll() is not None:
                return
        with _lock:
            if proc is None or proc.poll() is not None or _st["proc"] is not proc:
                return
            _st["state"] = "running"
        try:
            proc.stdin.write(f"RUN {job_path}\n")
            proc.stdin.flush()
        except OSError:
            pass
    threading.Thread(target=send, daemon=True).start()
    _log(f"Captioning {len(images)} file{'s' if len(images) != 1 else ''} with {model}")
    return {"files": len(images)}


def translate(prefs, folder, skip_existing, ext=".txt"):
    """Add a Chinese translation to every caption (fizgig.scripts.translate_captions, its own process)."""
    if _busy():
        raise ValueError("A captioning job is already running. Stop it first.")
    os.makedirs(JOB_DIR, exist_ok=True)
    stop_file = os.path.join(JOB_DIR, "stop")
    try:
        os.remove(stop_file)
    except OSError:
        pass
    cmd = [sys.executable, "-m", "fizgig.scripts.translate_captions", folder, "--stop_file", stop_file, "--ext", ext]
    if skip_existing:
        cmd.append("--skip_existing")
    proc = _popen(cmd, prefs)
    with _lock:
        _st.update(state="translating", job="translation", done=0, total=0, ok=0, fail=0, job_proc=proc)

    def read():
        for line in proc.stdout:
            line = line.rstrip()
            m = re.match(r"PROGRESS: (\d+) (\d+)", line)
            with _lock:
                if m:
                    _st["done"], _st["total"] = int(m.group(1)), int(m.group(2))
                    continue
                if line.startswith("OK: "):
                    _st["ok"] += 1
                elif line.startswith("FAIL"):
                    _st["fail"] += 1
            if line:
                _log(line)
        proc.wait()
        with _lock:
            _st.update(job_proc=None, job="",
                       state="loaded" if _st["proc"] is not None and _st["proc"].poll() is None else "idle")
    threading.Thread(target=read, daemon=True).start()
    return {"ok": True}


def stop():
    """Stop the running job after the file it is on (the model stays loaded). While the model is still downloading
    or loading there is no file yet: Stop cancels the load and frees its memory (#366: it couldn't be stopped)."""
    with _lock:
        loading = _st["state"] == "loading"
    if loading:
        unload()
        return True
    os.makedirs(JOB_DIR, exist_ok=True)
    open(os.path.join(JOB_DIR, "stop"), "w").close()
    _log("Stopping after the current file…")
    return True


def unload():
    """Quit the worker: its GPU memory is freed. Called before any training run starts."""
    with _lock:
        proc, loading = _st["proc"], _st["state"] == "loading"
    if proc is None or proc.poll() is not None:
        return False
    cut = None
    try:
        if loading:              # downloading or loading: it reads no command until READY, so it's ended
            raise RuntimeError("still loading")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=20)
    except Exception:
        cut, _on_end[0] = _on_end[0], None       # a queued caption job ended here was stopped, and the queue is told so
        try:
            proc.kill()
        except Exception:
            pass
    with _lock:
        if _st["proc"] is proc:
            _st.update(proc=None, key=None, state="idle", job="", model="")
    if cut is not None:
        cut("stopped")
    _log("Caption model unloaded.")
    return True


def model_loaded():
    with _lock:
        return _st["proc"] is not None and _st["proc"].poll() is None
