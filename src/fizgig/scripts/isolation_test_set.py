"""Make a ready-to-train test set for Fizgig LoRA Isolation: two women, with photos, masks and captions.
    python src/fizgig/scripts/isolation_test_set.py FOLDER [--model krea2] [--clips]

Fizgig doesn't ship the pictures. They're cut from 24 clips of the RAVDESS set (Livingstone & Russo, 2018), downloaded
from its own page on Zenodo: only those clips are read out of the two archives, about 100 MB instead of 1.1 GB. The set
is CC BY-NC-SA 4.0: free for non-commercial use, with credit. CREDITS.txt in the folder says so.

Each person's folder gets 24 photos, each with a caption and a mask of the person (dataset/automask.py). --clips adds
12 short clips for a model that trains video. The Training tab gets a preset with two subjects, LoRA Isolation and
masked training on, and the Samples tab a set of prompts, both called "Isolation test set".
Guide: docs/ISOLATION_TEST_SET.md."""
import argparse
import http.client
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

if __name__ == "__main__":                   # run as a file: Fizgig's own code comes from src, not this folder
    sys.path[0] = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

ARCHIVE = "https://zenodo.org/api/records/1188976/files/Video_Speech_Actor_{actor:02d}.zip/content"
CREDITS = """The pictures and clips in these folders are cut from RAVDESS:

Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic,
multimodal set of facial and vocal expressions in North American English. PLoS ONE 13(5): e0196391.
https://doi.org/10.1371/journal.pone.0196391
Downloaded from https://zenodo.org/records/1188976

Licence: Creative Commons BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). Non-commercial use only,
with the credit above, and anything made from them is shared under the same licence. Changed here: cropped, cut to
single frames and short clips without sound, with captions and masks added.

These are real people. Use this set to test training. Don't publish pictures or LoRAs of them.
"""
NAME = "Isolation test set"
# trigger word -> the RAVDESS actor, and what she wears. The two words share no piece or first letter.
PEOPLE = {"vorlk": (6, "wearing a black headband and a black top"), "thrisk": (18, "wearing a black top")}
# emotion, intensity, sentence, repetition (the clip's file name) -> what the face does
CLIPS = (("01", "01", "01", "01", "with a neutral expression"), ("01", "01", "02", "02", "with a relaxed face"),
         ("02", "01", "01", "01", "with a calm look"), ("02", "02", "02", "01", "relaxed and calm"),
         ("03", "01", "01", "01", "with a cheerful smile"), ("03", "02", "02", "01", "with a big happy smile"),
         ("04", "01", "01", "01", "with a sad expression"), ("05", "01", "02", "01", "with an annoyed frown"),
         ("06", "01", "01", "02", "with a worried look"), ("07", "01", "02", "01", "with a disgusted grimace"),
         ("08", "01", "01", "01", "with raised eyebrows, surprised"), ("03", "01", "02", "02", "smiling happily"))
# width, height (cut from the 1280x720 clip around the face) and how the caption says it
FRAMES = ((704, 704, "head and shoulders close-up"), (1200, 704, "head and shoulders, centred in a wide shot"),
          (560, 704, "tall head and shoulders portrait"))
SCENE = "facing the camera, plain white background, bright even studio light"
VORLK, THRISK = "vorlkwoman with blonde hair pulled back", "thriskwoman with dark hair tied back"
PROMPTS = (f"{VORLK}, and {THRISK}, standing together in a park, talking and smiling, upper body, daytime",
           f"{THRISK}, on the left, and {VORLK}, on the right, two people talking side by side in a cafe",
           f"a red-haired man in his 40s with a beard on the left, {VORLK}, in the middle, and {THRISK}, on the "
           "right, talking at a table in a kitchen",
           "a woman talking in a cafe, upper body, daytime")          # no trigger: should be neither of them


class WebFile(io.RawIOBase):
    """A file on a web server that zipfile can read parts of."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        total = self._get("0-0", lambda r: r.headers.get("Content-Range", "").rpartition("/")[2])
        if not total.isdigit():
            raise OSError(f"{url} can't be read in parts right now. Try again later.")
        self.size = int(total)

    def _get(self, span, read):
        """read(answer) for these bytes. A dropped connection or a busy site gets four more tries."""
        for wait in (1, 3, 8, 20, None):
            try:
                with urllib.request.urlopen(
                        urllib.request.Request(self.url, headers={"Range": "bytes=" + span}), timeout=60) as r:
                    return read(r)
            except (OSError, http.client.HTTPException) as e:
                if wait is None:
                    raise OSError("The download from zenodo.org keeps failing "
                                  f"({type(e).__name__}: {e}). Try again later: it carries on from here.") from e
                time.sleep(wait)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._get(f"{self.pos}-{self.pos + n - 1}", lambda r: r.read(n))
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def caption(trigger, does, wears, framing):
    """Isolation's form: the trigger, a comma, what they are, then everything that isn't the person."""
    return f"{trigger}, a woman {does}, {wears}, {framing}, {SCENE}"


def around(size, face, width, height):
    """The width x height box around a face (its centre a little above the middle), inside a picture of this size."""
    cx, cy = face or (size[0] / 2, size[1] / 2)
    width, height = min(width, size[0]), min(height, size[1])
    x = min(max(0, round(cx - width / 2)), size[0] - width)
    y = min(max(0, round(cy - height * 0.45)), size[1] - height)
    return x, y, x + width, y + height


def pick(frames, faces):
    """The best (frame, face centre) of the clip's first half and of its second: front-on and sharp."""
    from fizgig.families.multi_person import _sharpness, front_on
    scored = []
    for im in frames:
        f = faces.largest(im)
        if f is not None:
            front = front_on(f.kps)
            scored.append(((0.5 if front is None else front) * _sharpness(im.crop(tuple(map(int, f.bbox)))) ** 0.5,
                           im, f.center))
        else:
            scored.append((-1.0, im, None))
    half = len(scored) // 2
    return [max(part, key=lambda s: s[0])[1:] for part in (scored[:half], scored[half:]) if part]


def make_person(folder, trigger, clips, faces, log):
    """One person's photos and captions (and clips). A picture already there is kept."""
    from fizgig.families.multi_person import _clip_shots
    actor, wears = PEOPLE[trigger]
    os.makedirs(folder, exist_ok=True)
    archive = None
    for k, (emotion, intensity, sentence, take, does) in enumerate(CLIPS):
        photos = [os.path.join(folder, f"{trigger}_{2 * k + n:02d}") for n in (1, 2)]
        clip = os.path.join(folder, f"{trigger}_clip_{k + 1:02d}")
        if all(os.path.isfile(p + ".png") and os.path.isfile(p + ".txt") for p in photos) and (
                not clips or (os.path.isfile(clip + ".mp4") and os.path.isfile(clip + ".txt"))):
            continue
        if archive is None:
            archive = zipfile.ZipFile(io.BufferedReader(WebFile(ARCHIVE.format(actor=actor)), 1 << 20))
        name = f"02-01-{emotion}-{intensity}-{sentence}-{take}-{actor:02d}.mp4"             # 02: picture only
        raw = os.path.join(folder, "_download.tmp")
        try:
            with open(raw, "wb") as f:
                f.write(archive.read(next(n for n in archive.namelist() if n.endswith(name))))  # checked by its CRC
            for n, (path, (im, face)) in enumerate(zip(photos, pick(_clip_shots(raw, 16), faces))):
                w, h, framing = FRAMES[(2 * k + n) % len(FRAMES)]
                im.crop(around(im.size, face, w, h)).save(path + ".png")
                with open(path + ".txt", "w", encoding="utf-8") as f:
                    f.write(caption(trigger, does, wears, framing))
            if clips:
                make_clip(raw, clip, caption(trigger, "speaking " + does, wears, FRAMES[k % 2][2]), FRAMES[k % 2])
        finally:
            if os.path.exists(raw):
                os.remove(raw)
        log(f"{trigger}: clip {k + 1} of {len(CLIPS)}")


def make_clip(raw, path, text, frame):
    """39 frames at 24 fps from one second in, without sound."""
    from fizgig.utils.video_in import _ffmpeg
    w, h = frame[0] // 32 * 32, frame[1]
    subprocess.run([_ffmpeg(), "-v", "error", "-y", "-ss", "1.0", "-i", raw, "-vf", f"fps=24,crop={w}:{h}",
                    "-frames:v", "39", "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path + ".mp4"],
                   check=True)
    with open(path + ".txt", "w", encoding="utf-8") as f:
        f.write(text)


def preset(desc, second_folder):
    """The model's first built-in preset with two subjects, LoRA Isolation and masked training on."""
    from fizgig.families import form
    v = dict((desc.presets or (("", {}),))[0][1])
    v.update({"FAMILY_SUBJECTS": form.SUBJECT_COUNTS[1], "FAMILY_MULTICONCEPT": True,
              "FAMILY_CONCEPT_COUNT": form.CONCEPT_COUNTS[0], "FAMILY_CONCEPT_DIR": second_folder,
              "FAMILY_PEOPLE_MODE": form.PEOPLE_MODES[2], "FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True,
              "MASKED_TRAINING": True})
    # two women need about 1.6 times the epochs (docs/LORA_ISOLATION.md), and the earlier ones kept to compare
    rows = {r["key"]: r.get("default") for s in form.form(desc)["sections"] for r in s["rows"] if r}
    epochs = int(v.get("MAX_TRAIN_EPOCHS") or rows["MAX_TRAIN_EPOCHS"])
    epochs = 5 * round(epochs * 1.6 / 5)
    if "clip" not in desc.media:      # Krea 2 and MOSS-Image both had the two women by epoch 10-15 on this set
        epochs = min(epochs, 30)
    v.update({"MAX_TRAIN_EPOCHS": epochs, "SAVE_EVERY_N_EPOCHS": every(desc)})
    return v


def every(desc):
    """Epochs between the saves, and the previews: a video model's take longer to make."""
    return 10 if "clip" in desc.media else 5


def offered():
    """The models that train with LoRA Isolation and masks."""
    from fizgig.families.registry import training_families
    return [d.key for d in training_families() if d.subject_isolation and d.multi_concept and d.masked_training]


def _photos(folder):
    return [os.path.join(folder, t, f"{t}_{n:02d}") for t in PEOPLE for n in range(1, 2 * len(CLIPS) + 1)]


def photos_made(folder):
    """(photos with their caption, photos in the whole set)."""
    stems = _photos(folder)
    return sum(os.path.isfile(p + ".png") and os.path.isfile(p + ".txt") for p in stems), len(stems)


def is_made(folder):
    """Every photo is there with its caption and its mask."""
    from fizgig.dataset.masks import mask_for
    done, total = photos_made(folder)
    return done == total and all(mask_for(p + ".png") for p in _photos(folder))


def save_settings(desc, folder, presets_dir):
    """The Training preset and the Samples prompts, where the page keeps the ones you save."""
    d = os.path.join(presets_dir, desc.gui_label)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, NAME + ".json"), "w", encoding="utf-8") as f:
        json.dump(preset(desc, os.path.join(folder, "thrisk")), f, indent=2)
    d = os.path.join(presets_dir, "sample_prompts")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, NAME + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(PROMPTS) + "\n")


def main(argv=None):
    from fizgig import user_data
    from fizgig.families.registry import get
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="a new folder for the set: it gets a sub-folder per person")
    ap.add_argument("--model", choices=offered(), default="krea2", help="the model to save the Training preset for")
    ap.add_argument("--clips", action="store_true", help="add 12 short clips per person (a model that trains video)")
    a = ap.parse_args(argv)
    desc, folder = get(a.model), os.path.abspath(a.folder)
    if a.clips and "clip" not in desc.media:
        ap.error(f"{desc.gui_label} doesn't train on clips: leave out --clips")
    from fizgig.dataset import automask
    from fizgig.families.multi_person import _Faces
    if not automask.available():
        sys.exit("The mask maker isn't installed here: run the updater, then try again.")
    log = lambda s: print(str(s).rstrip(), flush=True)     # noqa: E731
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write(CREDITS)
    faces = _Faces(log)
    for trigger in PEOPLE:
        make_person(os.path.join(folder, trigger), trigger, a.clips, faces, log)
        c = automask.make_folder(os.path.join(folder, trigger), "person", user_data.MODELS_DIR, log=lambda s: None)
        log(f"{trigger}: {c['made']} masks made, {c['kept']} already there"
            + (f", {c['no_person'] + c['skipped']} pictures without one" if c["no_person"] + c["skipped"] else ""))
    save_settings(desc, folder, user_data.PRESETS_DIR)
    log(f"\nDone. In Fizgig:\n  1. Start: choose {os.path.join(folder, 'vorlk')}\n"
        f"  2. Training: pick {desc.gui_label}, then the preset \"{NAME}\"\n"
        f"  3. Samples: load the prompt set \"{NAME}\"\n"
        "The set is CC BY-NC-SA 4.0, non-commercial use only: see CREDITS.txt.")


if __name__ == "__main__":
    main()
