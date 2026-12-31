"""Multi-person mode: a LoRA of one or more people where everyone else in a picture stays themselves.

Four parts, all model-agnostic (measured on Krea 2, 15 Oct 2026; branch experiment/dop):
- DOP every second step at twice the weight (the trainer's --dop): no subject in a prompt that doesn't name one.
- 16 side-by-side composites per subject - a training photo beside one of 32 fixed base-model strangers - trained at
  twice the LR on their own steps (--lr_boost): inside one picture, the other person stays a stranger.
- The composite captions name the stranger before the trigger: the text encoders are causal, so words after a
  trigger carry it; the stranger's described first are clean.
- Fused triggers: "zwxem, a woman" is read as "zwxemwoman" (the dataset's caption_replace, the user's .txt files
  untouched), so the subject never shares the generic " woman" token every other woman uses.

The strangers are a fixed, pinned set on Hugging Face, downloaded once into user_data on first use, each with a person
mask. Each side-by-side gets a mask from it: the stranger's half is their mask (the person white, the background
black), the subject's half all white (it trains whole, as before). The trainer weights it at floor 0 whether or not
the run trains masked, so the stranger's background teaches nothing (#407).
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
from fizgig.utils.image import flatten
from fizgig.utils.upright import open_upright

from fizgig.dataset.caption_file import read_caption
from fizgig.dataset.masks import MASK_SUFFIX, is_mask_file

REPO = "ShootTheSound/fizgig-multi-person-strangers"
REVISION = "7efbfaaaecc0698d6c340d51c3ffbf349e982f5a"      # pinned: a run's composites never change underneath it
PREFIX = "fizgig_mp_"                                       # the composites' file names (the trainer's --lr_boost)
PER_SUBJECT = 16
LR_BOOST = 2.0
PANEL = 512                                                 # each half of a 1024 x 512 composite
# the side-by-sides' last words: what they are (two separate portraits joined), in words a prompt with two subjects
# together doesn't use - "two people side by side" did, and the subjects borrowed each other's looks more (#407)
TAIL = "a split-screen diptych of two separate close-up portraits"
# what a subject can be, read from the captions when the folder's "replace it with" box is empty
CLASS_WORDS = ("woman", "man", "girl", "boy", "lady", "guy", "person", "child", "kid", "baby", "teenager", "dog", "cat",
               "puppy", "kitten", "horse")
# the class words that are people: only they get the side-by-side pictures with strangers (people portraits)
PEOPLE_WORDS = ("woman", "man", "girl", "boy", "lady", "guy", "person", "child", "kid", "baby", "teenager")
# the Subjects card's "Subject N is": what a subject is decides what the recipe gives it
KINDS = ("From its captions", "A person", "An animal or thing", "A style or look")
_KIND_KEYS = {"A person": "person", "An animal or thing": "thing", "A style or look": "style"}


def kind_key(label):
    """The card's choice as "person" / "thing" / "style", or "auto" (from its captions)."""
    return _KIND_KEYS.get(str(label or "").strip(), "auto")


def _style(trigger):
    """A style or look: its trigger kept as written (nothing joined) and dropped from the trigger-free caption, so
    the look stays off unless its word is used; no side-by-side pictures."""
    return {"trigger": trigger, "phrase": "", "fused": trigger, "rules": [], "kind": "style"}


def _kind(kind, noun):
    return kind if kind in ("person", "thing") else ("person" if noun.lower() in PEOPLE_WORDS else "thing")


def class_phrase(word):
    """What a subject is, as DOP puts it in the trigger word's place: "man" -> "a man", "old man" -> "an old man"; a
    phrase that already starts with a / an / the, or nothing, as it is."""
    w = str(word or "").strip()
    if not w or re.match(r"^(a|an|the)\s", w, re.I):
        return w
    return ("an " if w[0].lower() in "aeiou" else "a ") + w


def dop_caption(caption, pairs):
    """DOP's caption (the trainer's): every trigger in it swapped for its class word (dropped when that is empty, or
    when the caption already says it right after the trigger - "slcp, a man walking" is "a man walking", never "a man,
    a man walking"), or None when the caption has none of the triggers - that image has nothing to keep apart."""
    if not caption:
        return None
    out, hit = caption, False
    for trigger, cls in pairs:
        pat = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
        if pat.search(out):
            hit = True
            noun = cls.split()[-1] if cls.strip() else ""
            said = re.compile(r"\s*,?\s*(?:(?:a|an|the)\s+)?(?:[\w'-]+\s+){0,2}?" + re.escape(noun) + r"(?!\w)",
                              re.I) if noun else None
            src = out
            out = pat.sub(lambda m, c=cls: "" if said and said.match(src, m.end()) else c, src)
    if not hit:
        return None
    out = re.sub(r"\s*,\s*(?:,\s*)+", ", ", out)            # a dropped trigger leaves ", ," or a stray comma behind
    out = re.sub(r"^\s*,\s*|\s*,\s*$", "", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def fuse(text, rules):
    """A caption or prompt read with a subject's fused trigger (the dataset's caption_replace, in order)."""
    for a, b in rules or ():
        if str(a):
            text = re.sub(r"(?<!\w)" + re.escape(str(a)) + r"(?!\w)", lambda _m, t=str(b): t, text, flags=re.I)
    return text


def caption_trigger(folder, ext=".txt"):
    """The trigger word the folder's captions open with: the word before the first comma that at least half of them
    start with ("zwxem, a woman smiling ..." -> "zwxem"), or "" when there is none."""
    caps = _captions(folder, ext)
    firsts = collections.Counter(m.group(1).lower() for c in caps
                                 if (m := re.match(r"^\s*([A-Za-z0-9_-]+)\s*,", c)))
    if not firsts:
        return ""
    word, n = firsts.most_common(1)[0]
    return word if n * 2 >= len(caps) else ""


def sample_caption(folder, trigger, ext=".txt", multi=False):
    """The folder's first caption (by file name) that holds the trigger, for the Subjects card's preview. multi
    (Several captions per picture): a file's lines are captions of their own, so one line, not the whole file."""
    try:
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(ext.lower()) and not n.startswith(PREFIX))
    except OSError:
        return ""
    pat = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I) if trigger else None
    first = ""
    for n in names:
        try:
            c = read_caption(os.path.join(folder, n)).strip()      # as training reads it
        except OSError:
            continue
        for c in ([ln.strip() for ln in c.splitlines() if ln.strip()] or [""]) if multi else [c]:
            first = first or c
            if pat is None or pat.search(c):
                return c
    return first


def stranger_example():
    """One stranger's description for the composite caption preview, when the set is already downloaded (the
    preview never downloads)."""
    from fizgig.user_data import user_file
    try:
        with open(os.path.join(user_file("multi_person_strangers"), "strangers.json"), encoding="utf-8") as f:
            return json.load(f)[0]["description"]
    except (OSError, ValueError, KeyError, IndexError):
        return ""


REVISION_FILE = "fizgig_revision.txt"                     # beside the strangers: the REVISION they were fetched at


def _strangers_dir():
    from fizgig.user_data import user_file
    return user_file("multi_person_strangers")


def _local_strangers(d):
    """[(path, description), ...] when the copy in d is complete AND the pinned REVISION (its marker file), else
    None - a set changed on Hugging Face (REVISION bumped) is fetched again, never used stale."""
    try:
        with open(os.path.join(d, REVISION_FILE), encoding="utf-8") as f:
            if f.read().strip() != REVISION:
                return None
        with open(os.path.join(d, "strangers.json"), encoding="utf-8") as f:
            rows = json.load(f)
        if rows and all(os.path.isfile(os.path.join(d, r["file"])) for r in rows):
            return [(os.path.join(d, r["file"]), r["description"]) for r in rows]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def strangers():
    """[(path, description), ...] - the 32 strangers: the copy on disk when it is this REVISION's (no network, so a
    rate limit or no internet never stops a run), else downloaded (about 21 MB) and its revision recorded."""
    d = _strangers_dir()
    got = _local_strangers(d)
    if got:
        return got
    from fizgig.utils import hf_public
    d = hf_public.snapshot(repo_id=REPO, repo_type="dataset", revision=REVISION, local_dir=d)
    with open(os.path.join(d, REVISION_FILE), "w", encoding="utf-8") as f:
        f.write(REVISION + "\n")
    got = _local_strangers(d)
    if not got:
        raise RuntimeError(f"the strangers download from {REPO} is incomplete")
    return got


def download_strangers(log=print):
    """The model downloaders' step (scripts/fetch_models, every family's list): the pinned strangers into
    user_data, so no run has to fetch them at its start. True when they're there afterwards."""
    d = _strangers_dir()
    got = _local_strangers(d)
    if got:
        log(f"  [ok]   multi-person strangers ({len(got)}) - already here: {d}")
        return True
    try:
        n = len(strangers())
        log(f"  [done] multi-person strangers ({n}) -> {d}")
        return True
    except Exception as e:
        log(f"  [fail] multi-person strangers: {e}")
        return False


def _captions(folder, ext):
    try:
        names = [n for n in os.listdir(folder) if n.lower().endswith(ext.lower())
                 and not n.startswith(PREFIX)]   # Fizgig's side-by-sides in the folder aren't the subject's captions
    except OSError:
        return []
    out = []
    for n in names:
        try:
            out.append(read_caption(os.path.join(folder, n)).strip())
        except OSError:
            pass
    return out


def subject(folder, trigger, cls="", ext=".txt", kind="auto"):
    """One subject's fused trigger: {"trigger", "phrase" ("a woman"), "fused" ("zwxemwoman"), "rules" (the dataset's
    caption_replace), "kind" ("person" / "thing" / "style")}, or a reason it can't be made. The class comes from `cls`
    (the folder's DOP "replace it with") when given, else from the captions' most common "<trigger>, a <word>". kind
    (kind_key): "style" keeps the trigger as written; "auto" is a person when the class is one (PEOPLE_WORDS)."""
    trigger = str(trigger or "").strip()
    if not trigger:
        return None, "no trigger word"
    if kind == "style":
        return _style(trigger), ""
    phrase = str(cls or "").strip()
    if not phrase:
        # the trigger, then "a" / "an", up to three describing words, then a known class word: "zwxem, a young woman"
        # gives "a woman" (never "a young")
        pat = re.compile(r"^\s*" + re.escape(trigger) + r"\s*,?\s*(?:an?)\s+(?:[A-Za-z'-]+\s+){0,3}?(" +
                         "|".join(CLASS_WORDS) + r")\b", re.I)
        caps = _captions(folder, ext)
        # the class word's own article: "an old man" is "a man"
        found = collections.Counter(class_phrase(m.group(1).lower()) for c in caps if (m := pat.match(c)))
        if not found:        # no "<trigger>, a woman" opening: the class word the trigger's captions use most
            anywhere = re.compile(r"(?<!\w)(" + "|".join(CLASS_WORDS) + r")(?!\w)", re.I)
            trig = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
            words = collections.Counter(w.lower() for c in caps if trig.search(c) for w in anywhere.findall(c))
            found = collections.Counter({("an " if w[0] in "aeiou" else "a ") + w: n for w, n in words.items()})
        if not found:
            return None, (f"its captions never say what {trigger} is (woman, man, girl, dog...) - tick Correct a "
                          "trigger word on the Subjects card and type it in that subject's \"what it is\" box, e.g. "
                          "woman. For a style, choose A style or look in that subject's \"Subject ... is\" box.")
        phrase = found.most_common(1)[0][0]
    if not re.match(r"^an?\s", phrase, re.I):
        phrase = ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase
    noun = phrase.split()[-1]
    fused = re.sub(r"\s+", "", trigger) + noun.lower()
    return {"trigger": trigger, "phrase": phrase, "fused": fused, "kind": _kind(kind, noun),
            "rules": [[f"{trigger}, {phrase}", fused], [f"{trigger} {phrase}", fused], [trigger, fused]]}, ""


def subject_as_written(trigger, cls="", kind="auto"):
    """A subject whose captions already hold its joined word (zwxemwoman), used as written - nothing in the captions
    is rewritten. What it is (for the trigger-free caption) comes from `cls`, else from a class word the trigger ends
    with ("zwxemwoman" -> "a woman")."""
    trigger = str(trigger or "").strip()
    if not trigger:
        return None, "no trigger word"
    if kind == "style":
        return _style(trigger), ""
    phrase = str(cls or "").strip()
    if not phrase:
        end = next((w for w in sorted(CLASS_WORDS, key=len, reverse=True)
                    if trigger.lower().endswith(w) and len(trigger) > len(w)), "")
        if not end:
            return None, (f"say what {trigger} is - tick Correct a trigger word on the Subjects card and type it in "
                          "that subject's \"what it is\" box, e.g. woman. For a style, choose A style or "
                          "look in that subject's \"Subject ... is\" box.")
        phrase = end
    if not re.match(r"^an?\s", phrase, re.I):
        phrase = ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase
    return {"trigger": trigger, "phrase": phrase, "fused": trigger, "rules": [],
            "kind": _kind(kind, phrase.split()[-1])}, ""


def _square(im, size=PANEL, center=None):
    """The largest square, no zoom: centred on `center` (x, y) as far as the picture's edges allow, else the middle."""
    from PIL import Image
    w, h = im.size
    m = min(w, h)
    cx, cy = center or (w / 2, h / 2)
    left = int(min(max(cx - m / 2, 0), w - m))
    top = int(min(max(cy - m / 2, 0), h - m))
    return im.crop((left, top, left + m, top + m)).resize((size, size), Image.LANCZOS)


FACECROP = "FaceCrop_"          # Image Prep's face crops (dataset/prep.py): already framed on the face, never re-cropped


def _stranger_mask(path, size=PANEL):
    """A stranger's half of a side-by-side's mask: their mask from the set (the person white, the background black),
    or all white when the set has none."""
    from PIL import Image
    from fizgig.dataset.masks import mask_for, read_mask
    m = mask_for(path)
    return _square(read_mask(m), size) if m else Image.new("L", (size, size), 255)


class _Faces:
    """The largest face's centre in an upright picture, from Image Prep's own detector (CPU), or None when there is no
    face or no detector - then the picture is centre-cropped as before."""

    def __init__(self, log):
        self.log, self.det, self.broken = log, None, False

    def center(self, im):
        f = self.largest(im)
        return f.center if f else None

    def usable(self):
        return not self.broken

    def largest(self, im):
        if self.broken:
            return None
        try:
            if self.det is None:
                from fizgig.face_utils import FaceDetector
                self.det = FaceDetector()
                if not self.det.available:
                    raise RuntimeError("no face detector installed")
            return self.det.get_largest(self.det.detect_from_pil(im))
        except Exception as e:      # no detector: centre crops, as before
            self.broken = True
            self.log(f"[multi-person] face detection unavailable ({e}) - side-by-sides use centre crops")
            return None


CLIP_SHOTS = 8               # frames looked at in each clip, spread through it
CLIPS_MAX = 24               # clips looked at: enough for a different one behind every side-by-side
FRONT_ON = 0.6               # front_on() at or above this: the face looks at the camera (0.5 is about 35 degrees)


def front_on(kps):
    """How front-on a face is, 0-1, from its eyes and nose: the nose sits on the line down from the middle of the eyes
    when the face looks at the camera, and slides towards one eye as it turns. None without the points."""
    if not kps or len(kps) < 3:
        return None
    (lx, ly), (rx, ry), (nx, ny) = kps[:3]
    ex, ey = rx - lx, ry - ly
    d2 = ex * ex + ey * ey
    if d2 <= 0:
        return 0.0
    along = ((nx - (lx + rx) / 2) * ex + (ny - (ly + ry) / 2) * ey) / d2      # measured along the eyes: a tilt is fine
    return max(0.0, 1.0 - 2.0 * abs(along))


def _sharpness(im):
    """How much fine detail a face holds, at one size so a big soft face doesn't win over a smaller sharp one."""
    import numpy as np
    a = np.asarray(im.convert("L").resize((128, 128)), dtype=np.float32)
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def _clip_shots(path, n=CLIP_SHOTS, short=1080):
    """`n` frames spread through a clip, upright, the short side at most `short` pixels."""
    from fizgig.utils import video_in
    i = video_in.info(path)
    w, h, secs = i["width"], i["height"], i["seconds"]
    k = min(1.0, short / max(1, min(w, h)))
    return video_in.read(path, secs / (2 * n), n, (0, 0, w, h), max(2, round(w * k)), max(2, round(h * k)),
                         n / secs if secs > 0 else 1.0)[0]


def clip_frames(clips, rng, faces, want, face_first=True, log=print, shots=None):
    """Up to `want` (picture, face centre) from a subject's clips for their side-by-sides: sharp, front-on frames with
    a good-sized face, one from each clip before a second from any. face_first: framed on the face, as Image Prep's
    face crops are; off: the whole frame. A clip with no front-on frame gives its best one, after the others'."""
    shots = shots or _clip_shots
    order = list(clips)
    rng.shuffle(order)
    ranked = []                                  # per clip: [(front-on?, score, picture, centre)], best first
    for path in order[:CLIPS_MAX]:
        try:
            frames = shots(path)
        except Exception as e:                   # one unreadable clip never stops the run
            log(f"[multi-person] {os.path.basename(path)}: no frame could be read ({e})")
            continue
        seen = []
        for im in frames:
            f = faces.largest(im)
            if f is None:
                continue
            x0, y0, x1, y1 = f.bbox
            face = im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
            if min(face.size) < 48:              # too small to show who it is
                continue
            front = front_on(f.kps)
            seen.append((front, _sharpness(face), min(1.0, min(face.size) / 256.0), im, f))
        top = max((s[1] for s in seen), default=0.0) or 1.0
        best = []
        for front, sharp, size, im, f in seen:
            fr = 0.5 if front is None else front       # a face finder without the points: judged on the rest
            pic, centre = im, f.center
            if face_first:
                from fizgig.face_utils import crop_to_face
                pic, centre = crop_to_face(im, f, 60.0), None
            best.append((fr >= FRONT_ON, (0.1 + fr) * size * (sharp / top) ** 0.5, pic, centre))
        if not best and frames and not faces.usable():       # no face finder installed: the middle frame, as it is
            best = [(False, 0.0, frames[len(frames) // 2], None)]
        if best:
            ranked.append(sorted(best, key=lambda b: (b[0], b[1]), reverse=True))
    fronts = [[b for b in r if b[0]] for r in ranked]
    out = [(r[k][2], r[k][3]) for k in range(max((len(r) for r in fronts), default=0)) for r in fronts if k < len(r)]
    out += [(r[0][2], r[0][3]) for r, f in zip(ranked, fronts) if not f]
    return out[:want]


def _picks(photos, rng, face_first, faces, load, frames=None):
    """PER_SUBJECT (photo, face centre) picks, no photo twice until every usable one is used. face_first: Image Prep's
    face crops first, then photos with a face found, photos without one only if nothing else is left; off: every
    photo in one random order. A face crop is never cropped further (only trimmed square); others centre on the face.
    frames(n): up to n (picture, face centre) from the subject's clips, asked for when the photos don't fill them."""
    crops = [n for n in photos if n.startswith(FACECROP)]
    rest = [n for n in photos if not n.startswith(FACECROP)]
    rng.shuffle(crops)
    rng.shuffle(rest)
    out, faceless = [(n, None) for n in crops] if face_first else [], []
    for n in (rest if face_first else rng.sample(photos, len(photos))):
        if len(out) >= PER_SUBJECT:     # enough: the rest are never opened (detection only on what is used)
            break
        if n.startswith(FACECROP):
            out.append((n, None))
            continue
        c = faces.center(load(n))
        (out if c or not face_first else faceless).append((n, c))
    if frames is not None and len(out) < PER_SUBJECT:
        out += frames(PER_SUBJECT - len(out))
    out += faceless                     # face_first: photos without a face only as a last resort
    return [out[k % len(out)] for k in range(PER_SUBJECT)]


def build(subjects, ext=".txt", seed=42, log=print, face_first=True, clips=False):
    """Each subject's composites: {"folder", "fused", "out", "index"} -> PER_SUBJECT side-by-sides in `out` (a
    training photo next to a stranger, side at random, the caption stranger-first with the fused trigger). The
    training photo's half: see _picks. clips (a model that trains them): frames from the folder's clips fill what its
    photos don't. Rebuilt only when what it was built from changes."""
    from PIL import Image
    from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    pics = tuple(e.lower() for e in IMAGE_EXTENSIONS)      # every type training reads, AVIF too
    people = strangers()
    faces = _Faces(log)
    for s in subjects:
        photos = sorted(n for n in os.listdir(s["folder"]) if n.lower().endswith(pics) and not is_mask_file(n))
        vids = []
        if clips:
            vids = sorted(n for n in os.listdir(s["folder"])
                          if os.path.splitext(n)[1].lower() in {e.lower() for e in VIDEO_EXTENSIONS})
        if not photos and not vids:
            raise ValueError(f"no photos{' or clips' if clips else ''} in {s['folder']}")
        stamps = []                              # a photo edited or replaced under the same name rebuilds them
        for n in photos + vids:
            st = os.stat(os.path.join(s["folder"], n))
            stamps.append([n, int(st.st_mtime), st.st_size])
        sig = {"photos": stamps, "fused": s["fused"], "n": PER_SUBJECT, "seed": seed, "index": s["index"],
               "revision": REVISION, "ext": ext, "face_first": bool(face_first), "picking": 2, "masks": 1,
               "tail": TAIL}
        mark = os.path.join(s["out"], "fizgig_mp_built.json")
        try:
            with open(mark, encoding="utf-8") as f:
                if json.load(f) == sig:
                    log(f"[multi-person] {s['fused']}: composites already built - {s['out']}")
                    continue
        except (OSError, ValueError):
            pass
        os.makedirs(s["out"], exist_ok=True)
        for n in os.listdir(s["out"]):
            if n.startswith(PREFIX):
                os.remove(os.path.join(s["out"], n))
        rng = random.Random(seed * 1000 + s["index"])
        order = list(range(len(people)))
        rng.shuffle(order)
        # a pick is a photo's name, or a frame from a clip (the picture itself)
        load = lambda n: flatten(open_upright(os.path.join(s["folder"], n))) if isinstance(n, str) else n.convert("RGB")
        paths = [os.path.join(s["folder"], n) for n in vids]
        picks = _picks(photos, rng, face_first, faces, load,
                       (lambda want: clip_frames(paths, rng, faces, want, face_first, log)) if vids else None)
        if not picks:
            raise ValueError(f"no face found in the clips in {s['folder']}: add a few photos of this person")
        n_frames = sum(1 for n, _c in picks if not isinstance(n, str))
        n_crops = sum(1 for n, _c in picks if isinstance(n, str) and n.startswith(FACECROP))
        log(f"[multi-person] {s['fused']}: side-by-sides from {n_crops} face crop(s) and "
            f"{PER_SUBJECT - n_crops - n_frames} other photo(s)" +
            (f" and {n_frames} frame(s) from clips" if vids else "") +
            ("" if face_first else " (face crops not put first)"))
        for k in range(PER_SUBJECT):
            path, desc = people[order[k % len(order)]]
            mine, center = picks[k]
            left = rng.random() < 0.5
            a = _square(load(mine), center=center)
            b = _square(flatten(open_upright(path)))
            sheet = Image.new("RGB", (2 * PANEL, PANEL))
            sheet.paste(a if left else b, (0, 0))
            sheet.paste(b if left else a, (PANEL, 0))
            msheet = Image.new("L", (2 * PANEL, PANEL), 255)        # the subject's half: whole
            msheet.paste(_stranger_mask(path), (PANEL, 0) if left else (0, 0))
            name = f"{PREFIX}{k:02d}"
            sheet.save(os.path.join(s["out"], name + ".png"))
            msheet.save(os.path.join(s["out"], name + MASK_SUFFIX + ".png"))
            me, them = ("left", "right") if left else ("right", "left")
            with open(os.path.join(s["out"], name + ext), "w", encoding="utf-8") as f:
                f.write(f"{desc} on the {them}, and {s['fused']} on the {me}, {TAIL}")
        with open(mark, "w", encoding="utf-8") as f:
            json.dump(sig, f)
        log(f"[multi-person] {s['fused']}: {PER_SUBJECT} composites -> {s['out']}")
