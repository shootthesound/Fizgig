"""Detail crops, for a style LoRA: one square crop of each training picture at the picture's own scale, so brushwork,
canvas grain and texture train 1:1 instead of being shrunk away with the whole picture. They live in the training
folder's fizgig_detail_crops/<size>mp/ folder (one per Target Megapixels that has trained), each crop named as its
picture (its caption and its cropped mask beside it), and train alongside the pictures themselves, which keep the
composition. Switched on per training folder (fizgig_detail_crops.json, written by Image Prep's Detail crops); made at
Start for the size the run trains at (families/launch.py's Detail crops stage), so changing Target Megapixels or
Start at a smaller size never trains a crop shrunk.

The spot is random but fixed per picture (seeded from its name), so every size of one picture's crop shares a centre,
and a re-run makes the same crops (their captions and caches are kept). A spot that falls on a nearly flat area (a plain
sky) moves to the picture's most detailed one. A crop you delete stays deleted (deleted(): recorded in
fizgig_detail_crops/.deleted.json), at every size, while its full picture keeps training. No torch: Pillow and numpy
only."""

import hashlib
import json
import os
import random

DIR = "fizgig_detail_crops"            # the folder in a training folder; Fizgig's own, so sub-folders skip it
SETTINGS = "fizgig_detail_crops.json"   # its switch, in the training folder (fizgig_*.json travels with a move)
MANIFEST = ".crops.json"               # per size folder: each crop's source picture and box
DELETED = ".deleted.json"               # in DIR: the crops you deleted, {picture stem: the size folder it went from}
REMOVED = "removed"                     # in a size folder: crops taken out (the Captions tab's Remove; never deleted)
MASTERS = "detail_masters"              # Train on the crops only: the full pictures, kept here and not trained
PICS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")
RULE = 4                                # the spot rule's version: a crop made by an older one is made again
                                        # (4: a see-through picture's crops keep its alpha; the spot is unchanged)
FLAT = 0.4                              # a spot with under 40% of the detail of the picture's busiest spot counts as flat


def is_on(folder) -> bool:
    try:
        with open(os.path.join(folder, SETTINGS), encoding="utf-8") as f:
            return bool(json.load(f).get("on"))
    except (OSError, ValueError):
        return False


def switch(folder, on=True):
    with open(os.path.join(folder, SETTINGS), "w", encoding="utf-8") as f:
        json.dump({"on": bool(on)}, f)


def side(mp) -> int:
    """The crop's side at a Target Megapixels: the dataset TOML's resolution (a square of that area on the 16 grid)."""
    return int((float(mp) * 1_000_000) ** 0.5) // 16 * 16


def size_name(mp) -> str:
    return f"{float(mp):g}mp"


def size_dir(folder, mp) -> str:
    return os.path.join(folder, DIR, size_name(mp))


def sizes(folder):
    """[(label, path)] of the crop sizes made so far, smallest first."""
    root = os.path.join(folder, DIR)
    try:
        names = [n for n in os.listdir(root) if n.endswith("mp") and os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []
    def mp(n):
        try:
            return float(n[:-2])
        except ValueError:
            return 0.0
    return [(f"{mp(n):g} MP", os.path.join(root, n)) for n in sorted(names, key=mp) if mp(n) > 0]


def _pics_in(d):
    from fizgig.dataset.masks import is_mask_file
    try:
        return [n for n in os.listdir(d) if n.lower().endswith(PICS) and not is_mask_file(n)
                and os.path.isfile(os.path.join(d, n))]
    except OSError:
        return []


def pictures(folder):
    """The pictures the crops are cut from: the training folder's, and its detail_masters/ (Train on the crops only)."""
    return sorted(set(_pics_in(folder)) | set(_pics_in(os.path.join(folder, MASTERS))))


def picture_dir(folder, name):
    """Where a picture is: the training folder, or its detail_masters/."""
    return folder if os.path.isfile(os.path.join(folder, name)) else os.path.join(folder, MASTERS)


def archive(folder, on, log=print):
    """Train on the crops only (on): the training folder's pictures, with their captions and masks, moved into its
    detail_masters/ folder, which is never trained (families/launch.py OWN_SUBFOLDERS); off: moved back. Nothing is
    deleted, and a file that would land on one of the same name stays where it is. Returns how many moved."""
    import shutil
    m = os.path.join(folder, MASTERS)
    src, dst = (folder, m) if on else (m, folder)
    stems = {os.path.splitext(n)[0] for n in _pics_in(src)}
    if not stems:
        return 0
    os.makedirs(dst, exist_ok=True)
    moved = 0
    for n in sorted(os.listdir(src)):
        stem = os.path.splitext(n)[0]
        if stem.endswith("-masklabel"):
            stem = stem[:-len("-masklabel")]
        if stem not in stems or not os.path.isfile(os.path.join(src, n)):
            continue
        if os.path.exists(os.path.join(dst, n)):
            log(f"[detail crops] {n}: one of that name is already in {os.path.basename(dst) or dst} - left where it is")
            continue
        shutil.move(os.path.join(src, n), os.path.join(dst, n))
        moved += 1
    if not on:
        try:
            os.rmdir(m)                             # empty now: gone
        except OSError:
            pass
    return moved


def source(folder, name):
    """The picture to crop from: its full-size original when Image Prep kept one (originals/, originals_2/... - the
    biggest), else the training picture itself."""
    stem = os.path.splitext(name)[0].lower()
    best, area = os.path.join(picture_dir(folder, name), name), -1
    try:
        dirs = [d for d in os.listdir(folder) if d.lower() == "originals" or d.lower().startswith("originals_")]
    except OSError:
        dirs = []
    for d in dirs:
        try:
            for f in os.listdir(os.path.join(folder, d)):
                if os.path.splitext(f)[0].lower() == stem and f.lower().endswith(PICS):
                    from PIL import Image
                    with Image.open(os.path.join(folder, d, f)) as im:
                        a = im.size[0] * im.size[1]
                    if a > area:
                        best, area = os.path.join(folder, d, f), a
        except OSError:
            continue
    return best


def _detail(gray):
    """A detail map: the gradient size of a small grey copy (texture, strokes, edges are high; a flat sky low)."""
    import numpy as np
    g = np.asarray(gray, dtype=np.float32)
    return np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]


def centre(name, w, h, gray=None):
    """The crop's centre in a picture of w x h, the same for every crop size: random, seeded from the file name; a
    nearly flat spot (judged in a window the size of the smallest crop) moves to the most detailed one (gray: the
    picture's grey copy, for that test)."""
    rnd = random.Random(int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:12], 16))
    cx, cy = rnd.random() * w, rnd.random() * h
    if gray is None:
        return cx, cy
    k = gray.width / w                                     # the grey copy's scale
    d = _detail(gray)
    r = min(side(0.25), w, h)                              # the window the test looks through
    win = max(2, int(r * k))

    def at(x, y):                                          # the detail in the window around (x, y)
        a = int(min(max(0, y - r / 2), h - r) * k)
        b = int(min(max(0, x - r / 2), w - r) * k)
        return float(d[a:a + win, b:b + win].mean()) or 1e-6
    best, bx, by = -1.0, cx, cy
    for i in range(7):                                     # the most detailed of a 7 x 7 grid of spots
        for j in range(7):
            x, y = r / 2 + i / 6 * (w - r), r / 2 + j / 6 * (h - r)
            v = at(x, y)
            if v > best:
                best, bx, by = v, x, y
    # flat next to the picture's busiest part (not its average: a dark background can be most of a portrait)
    return (cx, cy) if at(cx, cy) >= FLAT * best else (bx, by)


def spot(cx, cy, w, h, s):
    """The top-left corner of a crop of side s around (cx, cy); near an edge it slides in to fit."""
    return min(max(0, round(cx - s / 2)), w - s), min(max(0, round(cy - s / 2)), h - s)


def uncaptioned(d, ext=".txt"):
    """The crops in one size folder with no caption yet."""
    from fizgig.dataset.masks import is_mask_file
    try:
        names = os.listdir(d)
    except OSError:
        return []
    have = {os.path.splitext(n)[0] for n in names if n.endswith(ext)}
    return [os.path.join(d, n) for n in sorted(names) if n.lower().endswith(".png") and not is_mask_file(n)
            and os.path.splitext(n)[0] not in have]


def share_captions(folder, ext=".txt"):
    """Each picture's crop caption, from the largest size that has one, written over the same crop at every other
    size: every size is cut around the same spot, so one caption fits them all, and the largest is the one the
    Captions tab shows and edits. Returns how many caption files changed."""
    dirs = [d for _label, d in sizes(folder)][::-1]       # largest first
    stems = set()
    for d in dirs:
        stems |= {os.path.splitext(n)[0] for n in os.listdir(d) if n.endswith(ext)}
    n = 0
    for stem in stems:
        src = next((os.path.join(d, stem + ext) for d in dirs if os.path.isfile(os.path.join(d, stem + ext))), "")
        with open(src, "rb") as f:
            text = f.read()
        for d in dirs:
            dst = os.path.join(d, stem + ext)
            if dst == src or not os.path.isfile(os.path.join(d, stem + ".png")):
                continue
            try:
                with open(dst, "rb") as f:
                    if f.read() == text:
                        continue
            except OSError:
                pass
            with open(dst, "wb") as f:
                f.write(text)
            n += 1
    return n


def largest(folder):
    """The training folder's largest detail crop folder, the one the Captions tab shows, or "" (none, or off)."""
    if not is_on(folder):
        return ""
    s = sizes(folder)
    return s[-1][1] if s else ""


def is_crop_dir(d):
    """A detail crop size folder (<training folder>/fizgig_detail_crops/<size>mp)?"""
    return os.path.basename(os.path.dirname(os.path.normpath(d or ""))) == DIR


def root_of(d):
    """The training folder a detail crop size folder belongs to."""
    return os.path.dirname(os.path.dirname(os.path.normpath(d)))


def to_caption(folder, ext=".txt"):
    """The crops a captioner should write after share_captions: each picture with no caption at any size, once, at
    the largest size it has a crop (share_captions then copies it to the rest)."""
    out, seen = [], set()
    for _label, d in sizes(folder)[::-1]:                 # largest first
        for c in uncaptioned(d, ext):
            stem = os.path.splitext(os.path.basename(c))[0]
            if stem not in seen:
                seen.add(stem)
                out.append(c)
    return out


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path, v):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(v, f)


def _take_out(d, stem, ext):
    """A crop (its caption and mask too) moved into its size folder's removed/ - never deleted, never over a file
    there. Returns how many files moved."""
    dest, moved = os.path.join(d, REMOVED), 0
    for n in (stem + ".png", stem + ext, stem + "-masklabel.png"):
        if not os.path.isfile(os.path.join(d, n)):
            continue
        os.makedirs(dest, exist_ok=True)
        target, k = os.path.join(dest, n), 2
        while os.path.exists(target):
            a, b = os.path.splitext(n)
            target, k = os.path.join(dest, f"{a} ({k}){b}"), k + 1
        os.replace(os.path.join(d, n), target)
        moved += 1
    return moved


def deleted(folder, log=print, ext=".txt", apply=True):
    """The pictures whose detail crop you deleted, kept deleted: Start never makes them again, at any size, while the
    full pictures keep training. A crop made (it is in its size folder's manifest) and now gone from that folder
    (deleted, or the Captions tab's Remove) counts as deleted; its crops at the other sizes are taken out too (into
    their removed/ folders). Put back in the folder it went from (Undo), it counts again and the other sizes are
    made afresh. Returns the set of picture stems. apply=False: only the answer (a check before Start), nothing
    moved or written."""
    root = os.path.join(folder, DIR)
    dpath = os.path.join(root, DELETED)
    gone = _load(dpath)
    dirs = {os.path.basename(d): d for _label, d in sizes(folder)}
    changed = False
    for stem, sz in list(gone.items()):            # put back where it went from: a crop again
        if sz in dirs and os.path.isfile(os.path.join(dirs[sz], stem + ".png")):
            gone.pop(stem)
            changed = True
            if apply:
                log(f"[detail crops] {stem}: its crop is back in {sz}, so it trains again")
    mans = {sz: _load(os.path.join(d, MANIFEST)) for sz, d in dirs.items()}
    for sz, d in dirs.items():                     # made, and gone from its folder since: deleted
        for stem, rec in mans[sz].items():
            if stem not in gone and isinstance(rec, dict) and rec.get("box") \
                    and not os.path.isfile(os.path.join(d, stem + ".png")):
                gone[stem] = sz
                changed = True
                if apply:
                    log(f"[detail crops] {stem}: its crop was deleted, so it stays deleted (the full picture "
                        "still trains)")
    if not apply:
        return set(gone)
    for sz, d in dirs.items():                     # the same crop at the other sizes: taken out too
        man, edit = mans[sz], False
        for stem, was in gone.items():
            if sz == was:
                continue
            if _take_out(d, stem, ext):
                log(f"[detail crops] {stem}: its {sz} crop moved to {sz}/{REMOVED} (deleted at {was})")
            if stem in man:
                man.pop(stem)                      # not "deleted here": it comes back if the crop is put back
                edit = True
        if edit:
            _save(os.path.join(d, MANIFEST), man)
    if changed:
        os.makedirs(root, exist_ok=True)
        _save(dpath, gone)
    return set(gone)


def make(folder, mp, log=print, ext=".txt"):
    """The crops for one size, made where missing or out of date (the picture or its mask changed, or the mask was
    added or deleted). A picture smaller than the crop has none (it trains whole), and an old crop of it goes with its
    mask crop and caption. A crop whose picture left the folder goes, with its caption. Returns the crops with no
    caption yet."""
    from PIL import Image
    from fizgig.dataset.masks import mask_for_stem
    from fizgig.utils.image import flatten
    from fizgig.utils.upright import open_upright
    s = side(mp)
    out = size_dir(folder, mp)
    os.makedirs(out, exist_ok=True)
    gone = deleted(folder, log, ext)                       # crops you deleted: never made again
    mpath = os.path.join(out, MANIFEST)
    try:
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        man = {}
    pics = pictures(folder)
    stems = {os.path.splitext(n)[0] for n in pics}
    for stem in [k for k in man if k not in stems]:        # its picture is gone: so is its crop
        for n in os.listdir(out):
            if os.path.splitext(n)[0] in (stem, stem + "-masklabel"):
                try:
                    os.remove(os.path.join(out, n))
                except OSError:
                    pass
        man.pop(stem, None)
    made = skipped = 0
    for n in pics:
        stem = os.path.splitext(n)[0]
        if stem in gone:
            continue
        src = source(folder, n)                            # its full-size original when Image Prep kept one
        mt = os.path.getmtime(src)
        dst = os.path.join(out, stem + ".png")
        mk = mask_for_stem(picture_dir(folder, n), stem)
        try:
            mk_mt = os.path.getmtime(mk) if mk else None   # the mask counts too: edited, added or deleted
        except OSError:
            mk, mk_mt = None, None
        old = man.get(stem, {})
        if old.get("mtime") == mt and old.get("mask", "?") == mk_mt and old.get("rule") == RULE and os.path.isfile(dst):
            continue
        try:
            im = open_upright(src)
            im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else \
                im.convert("RGB")
        except Exception as e:
            log(f"[detail crops] {n}: can't read it ({e})")
            continue
        w, h = im.size
        if min(w, h) < s:                                  # smaller than the crop: it trains whole, no crop
            skipped += 1
            man.pop(stem, None)
            for stale in (dst, os.path.join(out, stem + "-masklabel.png"), os.path.join(out, stem + ext)):
                try:                                       # an older, bigger picture's crop must not train
                    os.remove(stale)
                except OSError:
                    pass
            continue
        gray = flatten(im).convert("L")         # a see-through picture as seen on white
        gray.thumbnail((256, 256))
        x, y = spot(*centre(stem, w, h, gray), w, h, s)
        im.crop((x, y, x + s, y + s)).save(dst)
        if not mk:                                         # no mask now: an old mask crop goes
            try:
                os.remove(os.path.join(out, stem + "-masklabel.png"))
            except OSError:
                pass
        if mk:                                             # masked training: the mask cut at the same spot
            try:
                m = Image.open(mk)
                if m.size != (w, h):
                    m = m.resize((w, h))
                m.crop((x, y, x + s, y + s)).save(os.path.join(out, stem + "-masklabel.png"))
            except Exception:
                pass
        if man.get(stem) and man[stem].get("box") != [x, y, s]:   # a new crop: its old caption no longer fits
            try:
                os.remove(os.path.join(out, stem + ext))
            except OSError:
                pass
        man[stem] = {"mtime": mt, "mask": mk_mt, "box": [x, y, s], "source": n, "rule": RULE}
        made += 1
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(man, f)
    if made or skipped:
        log(f"[detail crops] {size_name(mp)}: {made} made" + (f", {skipped} picture(s) smaller than "
            f"{s}x{s} train whole" if skipped else ""))
    return [os.path.join(out, stem + ".png") for stem in sorted(man)
            if stem not in gone and not os.path.isfile(os.path.join(out, stem + ext))]
