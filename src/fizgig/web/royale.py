"""The web UI's LoRA Royale (the desktop tab's): render every epoch of a run on one seed, crossfade between them, score
their likeness to the subject, export the morph, promote the winner. The renders run on the GPU worker
(fizgig.web.studio royale_render); everything here is CPU work in the server - scanning, picking the epochs, likeness
(AdaFace), the clips (fizgig.lora_royale.export), copies."""

import os
import re
import shutil
import threading

from fizgig.lora_royale.scan import run_name_for_folder, scan_checkpoints
from fizgig.utils.image import flatten
from fizgig.utils.upright import upright

_lock = threading.Lock()
_like = {"gen": 0, "scores": {}, "ref": "", "best": None}          # the last scoring, for its render generation


def families():
    from fizgig.families.registry import training_families
    return [d for d in training_families() if "royale" in (d.workbench or ()) and d.training_ready]


def scan(folder):
    """{items: [[label, path]], summary} - a run's epochs, or any LoRAs in the folder compared by file name."""
    cps = scan_checkpoints(folder)
    if not cps:
        return {"items": [], "summary": "No .safetensors checkpoints found in this folder.", "run": ""}
    labels = [e for e, _ in cps]
    epochs = [x for x in labels if str(x).isdigit()]          # Save now snapshots are labelled, not numbered
    n_ep = len(epochs)
    if n_ep == len(labels):
        summary = f"{len(cps)} checkpoints found (epochs {labels[0]}–{labels[-1]})."
    elif n_ep:
        snaps = sum(1 for x in labels if str(x).startswith("step "))
        lasts = sum(1 for x in labels if x == "last")
        extra = []
        if snaps:
            extra.append(f"{snaps} Save now snapshot{'' if snaps == 1 else 's'}")
        if lasts:
            extra.append(f"{lasts} last checkpoint{'' if lasts == 1 else 's'}")
        # snapshots sit between the epochs they were taken in, so the range is the epochs' own first and last
        summary = (f"{len(cps)} checkpoints found (epochs {epochs[0]}–{epochs[-1]}, "
                   f"plus {' and '.join(extra)}).")
    else:
        summary = f"{len(cps)} LoRAs found — compared by filename."
    return {"items": [[e, p] for e, p in cps], "summary": summary, "run": run_name_for_folder(folder)}


def is_starred(spec):
    """The Epochs box or Max renders asks for the starred epochs (#401): "starred" (or "favourites")."""
    return str(spec or "").strip().lower() in ("starred", "favourites", "favorites", "★")


def starred_items(folder, items, sample_info):
    """The checkpoints among items (a scan's [[label, path]]) whose epoch's preview you starred in the Samples gallery
    (#401), in run order: the checkpoint saved with a starred preview of its run and epoch (web/stars)."""
    from fizgig.web import stars
    entries = []
    for _label, p in items:
        try:
            entries.append({"name": os.path.basename(p), "time": os.path.getmtime(p)})
        except OSError:
            pass
    names = stars.starred_checkpoints(folder, entries, sample_info)
    return [[label, p] for label, p in items if os.path.basename(p) in names]


def starred_or_say(folder, items, sample_info):
    """starred_items, or a plain message when there are none."""
    got = starred_items(folder, items, sample_info)
    if not got:
        from fizgig.web import stars
        marks = sorted({(i["run"], i.get("epoch")) for i in map(sample_info, stars.read(os.path.join(folder, "sample")))
                        if i and i.get("run")}, key=lambda m: (m[0], m[1] or 0))
        if marks:                      # starred, but their checkpoints aren't here (not saved that epoch, or deleted)
            names = ", ".join(f"{r} epoch {e}" for r, e in marks[:6]) + ("..." if len(marks) > 6 else "")
            raise ValueError(f"The starred previews ({names}) have no checkpoint left in this folder: that epoch "
                             "wasn't saved, or its file has gone. Star previews of epochs whose checkpoint is here.")
        raise ValueError("No starred epochs in this run: star the previews you like in the Samples gallery (the ☆ "
                         "on each picture), then come back. A star counts when that epoch's checkpoint was saved.")
    return got


def _epoch_box(value, which):
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        raise ValueError(f"Epochs: the {which} epoch must be a number (got '{text}').") from None


def epoch_range(items, first=None, last=None):
    """The part of a run from epoch `first` to epoch `last` (#318: render around a good epoch), either empty for that
    end of the run; the Save now snapshots taken in those epochs come along. A folder of unrelated LoRAs has no
    epochs, so it is all of it."""
    lo, hi = _epoch_box(first, "first"), _epoch_box(last, "last")
    nums = [i for i, (label, _p) in enumerate(items) if str(label).isdigit()]
    if (lo is None and hi is None) or not nums:
        return items
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    inside = [i for i in nums if (lo is None or int(items[i][0]) >= lo) and (hi is None or int(items[i][0]) <= hi)]
    if not inside:
        raise ValueError(f"Epochs: this run has no epochs from {lo if lo is not None else 'its start'} to "
                         f"{hi if hi is not None else 'its end'} (it has {items[nums[0]][0]} to {items[nums[-1]][0]}).")
    before = [i for i in nums if i < inside[0]]
    return items[(before[-1] + 1 if before else 0):inside[-1] + 1]   # a snapshot sits before the epoch it was taken in


def pick(items, max_renders, first=None, last=None):
    """Max renders: that many, evenly spread across the run (or the part of it from epoch `first` to `last`), the first
    and last always in (the desktop's rule)."""
    items = epoch_range(items, first, last)
    if str(max_renders).lower() == "all":
        return items
    n = int(max_renders)
    if len(items) <= n:
        return items
    idx = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)})
    return [items[i] for i in idx]


def family_of(paths, candidates):
    """The one model these LoRAs are for (its key), None when unknown; raises on a mix (issue #62)."""
    from fizgig.families.registry import family_of_lora
    seen = []
    for p in paths:
        try:
            d = family_of_lora(p)
        except Exception:
            d = None
        if d is not None and d.key in candidates:
            seen.append((p, d))
    if not seen:
        return None
    first = seen[0][1]
    for p, d in seen[1:]:
        if d.key != first.key:
            raise ValueError(f"{os.path.basename(p)} was trained for {d.display_name}, but this selection also has "
                             f"{first.display_name} files (e.g. {os.path.basename(seen[0][0])}). Pick LoRAs of one model.")
    return first.key


def _images(rendered):
    from PIL import Image
    out = []
    for label, _path, png in rendered:
        with Image.open(png) as im:
            out.append((label, flatten(im)))
    return out


def score(gen, rendered, refs):
    """Each render's face against up to 3 photos of the subject, the mean of its similarities (Image Prep's look
    match - with Auto, AdaFace for a person and DINOv2 for a furry / anime face - on the CPU, as the Samples gallery
    scores against its 3 baselines): {label: score or None (no face)}, and the best."""
    from fizgig.lora_royale import likeness
    if not likeness.available():
        raise ValueError("Likeness scoring needs the face tools - run install_fizgig.py to enable it.")
    refs = [str(r).strip() for r in ([refs] if isinstance(refs, str) else refs or []) if str(r).strip()][:3]
    if not refs:
        raise ValueError("Choose up to 3 photos of your subject to score likeness against.")
    gone = [os.path.basename(r) for r in refs if not os.path.isfile(r)]
    if gone:
        raise ValueError(f"{', '.join(gone)} isn't there any more - choose the photos again.")
    scored = likeness.score_renders(refs, _images(rendered))
    scores = {str(label): (None if sc != sc else float(sc)) for label, sc in scored}
    valid = [(lbl, sc) for lbl, sc in scores.items() if sc is not None]
    best = max(valid, key=lambda t: t[1])[0] if valid else None
    with _lock:
        _like.update(gen=gen, scores=scores, ref=refs[0], best=best)     # the clip shows the first photo
    return {"scores": scores, "best": best, "no_face": len(scores) - len(valid), "embedder": likeness.last_embedder_label}


def export(rendered, out_dir, run, fmt="MP4", speed="Normal", pingpong=True, show_epoch=True, brand=True,
           likeness_clip=False, gen=0):
    """The morph (or, likeness_clip, the subject beside each epoch with its score) as an MP4 or GIF in out_dir; its
    path and frame count. MP4 at the render's size, GIF capped at 768 (file size) - the desktop's rule."""
    from PIL import Image
    from fizgig.lora_royale import export as rexport
    fmt = "GIF" if str(fmt).upper() == "GIF" else "MP4"
    ext = ".gif" if fmt == "GIF" else ".mp4"
    images = _images(rendered)
    if not images:
        raise ValueError("Render some epochs first.")
    max_size = None if fmt == "MP4" else 768
    if likeness_clip:
        with _lock:
            like = dict(_like)
        if like["gen"] != gen or not like["scores"]:
            raise ValueError("Score likeness first - the clip shows each epoch's score beside your subject image.")
        with Image.open(like["ref"]) as ri:
            ref_img = flatten(upright(ri))       # a phone photo lies on its side with a flag saying so
        scores = {lbl: (float("nan") if like["scores"].get(str(lbl)) is None else like["scores"][str(lbl)])
                  for lbl, _ in images}
        frames = rexport.build_likeness_frames(ref_img, images, scores, speed=speed, pingpong=pingpong, brand=brand,
                                               max_size=max_size)
        name = f"{run or 'lora'}-likeness{ext}"
    else:
        frames = rexport.build_frames(images, speed=speed, pingpong=pingpong, brand=brand, show_epoch=show_epoch,
                                      max_size=max_size)
        name = f"{run or 'lora'}-royale{ext}"
    if not frames:
        raise ValueError("No frames were produced.")
    os.makedirs(out_dir, exist_ok=True)
    out = _free(os.path.join(out_dir, name))
    (rexport.write_mp4 if fmt == "MP4" else rexport.write_gif)(frames, out, speed=speed)
    return {"path": out, "frames": len(frames)}


def save_stills(rendered, folder, run):
    """Every epoch's still as a full-size PNG, named so they sort in order (epochs zero-padded)."""
    os.makedirs(folder, exist_ok=True)
    saved, used = [], set()
    for label, _path, png in rendered:
        stem = (f"{run}-epoch{int(label):04d}" if str(label).isdigit()
                else f"{run}-{re.sub(r'[^\w-]', '_', str(label))}")     # letters of any alphabet stay
        name, n = stem, 1
        while name.casefold() in used:               # two LoRAs whose names come out the same: a file each
            n += 1
            name = f"{stem}_{n}"
        used.add(name.casefold())
        dest = os.path.join(folder, name + ".png")
        shutil.copyfile(png, dest)
        saved.append(dest)
    return saved


def promote(path, label, run, out_dir, name=""):
    """A copy of the chosen epoch's LoRA to drop into ComfyUI (never over a file)."""
    if not path or not os.path.isfile(path):
        raise ValueError("Render epochs first, then slide to the one you want to promote.")
    # a run's snapshot ("step 4064") or last checkpoint keeps the run's name, as its epochs do; a label that is
    # already a file's own name (a folder of unrelated LoRAs) is used as it is
    in_run = str(label).startswith("step ") or str(label) == "last"
    name = (name or "").strip() or (f"{run or 'lora'}-epoch{label}-pick.safetensors" if str(label).isdigit() else
                                    f"{run or 'lora'}-{str(label).replace(' ', '')}-pick.safetensors" if in_run else
                                    f"{label}-pick.safetensors")
    if not name.lower().endswith(".safetensors"):
        name += ".safetensors"
    os.makedirs(out_dir, exist_ok=True)
    out = _free(os.path.join(out_dir, os.path.basename(name)))
    shutil.copy2(path, out)
    return out


def pick_columns(cols, spec):
    """The comparison sheet's epoch columns by the Epochs box: blank = all, "every N" / "/N" = every Nth with the last
    kept, "4,8,12" = those (the desktop's _royale_pick_epoch_columns)."""
    spec = (spec or "").strip().lower()
    if not spec or not cols:
        return cols
    m = re.fullmatch(r"(?:every\s*|/)(\d+)", spec)
    if m:
        n = max(1, int(m.group(1)))
        picked = cols[n - 1::n]
        if cols[-1] not in picked:
            picked.append(cols[-1])
        return picked or [cols[-1]]
    wanted = listed_epochs(spec)
    return [(lbl, p) for lbl, p in cols
            if any(str(lbl) == w or (str(lbl).isdigit() and w.isdigit() and int(lbl) == int(w)) for w in wanted)]


def listed_epochs(spec):
    """The Epochs box as a list ("5,11,22,38" or "5 11 22"), or [] when it's blank or an "every N"."""
    spec = (spec or "").strip().lower()
    if not spec or re.fullmatch(r"(?:every\s*|/)(\d+)", spec):
        return []
    return [t.strip() for t in spec.replace(" ", ",").split(",") if t.strip()]


def sheet_columns(rendered, run_items, spec):
    """The comparison sheet's columns in Every epoch mode (#401). Epochs listed in the box come from the training
    folder's own checkpoints (run_items), so "5,11,22,38" works without rendering those epochs at the top first; an
    epoch the run doesn't have is named, never silently replaced by every column. Blank or "every N" picks from the
    epochs rendered at the top, else from the whole run."""
    wanted = listed_epochs(spec)
    if wanted:
        base = run_items or rendered
        if not base:
            raise ValueError("Pick the training folder at the top of this tab: the sheet takes the epochs you list "
                             "from its checkpoints.")
        cols = pick_columns(base, spec)
        found = {str(int(lbl)) if str(lbl).isdigit() else str(lbl) for lbl, _p in cols}
        missing = [w for w in wanted if (str(int(w)) if w.isdigit() else w) not in found]
        if missing:
            nums = [str(lbl) for lbl, _p in base if str(lbl).isdigit()]
            have = f" (it has epochs {nums[0]}-{nums[-1]})" if nums else ""
            raise ValueError(f"Epochs: this run has no {', '.join(missing)}{have}.")
        return cols
    base = rendered or run_items
    if not base:
        raise ValueError('"Every epoch" needs a training run: pick the training folder at the top of this tab (or '
                         'use "Without / with LoRA", which needs no epochs).')
    return pick_columns(base, spec) or base


def save_travel(frames, out_dir, run, prefix, fmt="MP4", speed="Normal", pingpong=True, brand=True, badge=True,
                deflicker="None"):
    """A travel mode's frames as a clip, the options applied now (the desktop's _royale_sc_save: render once, save in
    either format with any options, no re-render)."""
    from PIL import Image
    from fizgig.lora_royale import export as rexport
    fmt = "GIF" if str(fmt).upper() == "GIF" else "MP4"
    imgs = []
    for png, _label in frames:
        with Image.open(png) as im:
            imgs.append(flatten(im))
    if not imgs:
        raise ValueError("Render the frames first.")
    if deflicker and deflicker != "None":
        imgs = rexport.deflicker_frames(imgs, sigma=(len(imgs) / 3.0) if deflicker == "Strong" else None)
    clip = rexport.frames_from_sequence(imgs, pingpong=pingpong, brand=brand,
                                        labels=[l for _p, l in frames] if badge else None,
                                        max_size=None if fmt == "MP4" else 768)
    os.makedirs(out_dir, exist_ok=True)
    out = _free(os.path.join(out_dir, f"{run or 'lora'}-{prefix}{'.mp4' if fmt == 'MP4' else '.gif'}"))
    (rexport.write_mp4 if fmt == "MP4" else rexport.write_gif)(clip, out, speed=speed)
    return {"path": out, "frames": len(clip)}


def copy_png(src, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    out = _free(os.path.join(out_dir, name))
    shutil.copyfile(src, out)
    return out


def _free(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{stem}_{n}{ext}"):
        n += 1
    return f"{stem}_{n}{ext}"
