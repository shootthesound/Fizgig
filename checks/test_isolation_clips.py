"""Fizgig LoRA Isolation on a model that trains clips (#481). A subject's clips were left out of the run without a word
on the page: people trained from clips learned from whatever photos sat beside them, and a folder of only clips was
refused. The clips train now, sharp front-on frames of them fill the side-by-sides that the photos don't, and the
preservation step takes a clip. Voice recordings still stay out."""
import random
import subprocess
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from fizgig.families import form, launch
from fizgig.families import multi_person as mp
from fizgig.families.registry import get

FRONT = ((40, 50), (80, 50), (60, 75), (45, 100), (75, 100))          # the nose under the middle of the eyes
TURNED = ((40, 50), (80, 50), (82, 75), (60, 100), (80, 100))         # the nose out past one eye


def _subject(folder, trigger, photos=0, clips=0, voices=0):
    folder.mkdir()
    for kind, n, ext in (("photo", photos, ".png"), ("clip", clips, ".mp4"), ("voice", voices, ".wav")):
        for i in range(n):
            f = folder / f"{kind}{i}{ext}"
            if ext == ".png":
                Image.new("RGB", (512, 512), (90, 90, 90)).save(f)
            else:
                f.write_bytes(b"0")
            f.with_suffix(".txt").write_text(f"{trigger}, a woman smiling", encoding="utf-8")
    return str(folder)


def _plan(tmp_path, fam="minimax", **files):
    desc, models = get(fam), {}
    for mf in desc.model_files:
        f = tmp_path / f"{mf.pref_key}.safetensors"
        f.write_bytes(b"0")
        models[mf.pref_key] = str(f)
    a, b = _subject(tmp_path / "a", "dlor", **files), _subject(tmp_path / "b", "zwxem", **files)
    v = {**form.DEFAULTS, **desc.presets[0][1], "LORA_NAME": "t", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
         "DATASET_CONFIG": str(tmp_path / "d.toml"), "DOP_FOLDER_TRIGGER": "dlor", "DOP_FOLDER_TRIGGER2": "zwxem",
         "FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True, "FAMILY_MULTICONCEPT": True, "FAMILY_CONCEPT_COUNT": "2",
         "FAMILY_CONCEPT_DIR": b}
    return launch.plan(desc, form.inputs(desc, v, models=models, python=sys.executable, repo_dir=str(tmp_path),
                                         image_folder=a, cache_root=str(tmp_path / "c"),
                                         samples_dir=str(tmp_path / "s")))


def test_a_folder_of_only_clips_trains(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "clip_problems", lambda desc, folder: [])       # these stand-in files hold no video
    p = _plan(tmp_path, clips=2)
    assert not p.problems, p.problems
    assert "photos_only" not in p.dataset_toml and p.dataset_toml.count("no_voice = true") == 2
    assert "--clips" in next(s.cmd for s in p.stages if s.name == "Multi-person composites")


def test_a_folder_of_only_voice_is_refused(tmp_path):
    p = _plan(tmp_path, voices=2)
    assert sum("no photos or clips" in x for x in p.problems) == 2


def test_a_picture_model_is_as_before(tmp_path):
    p = _plan(tmp_path, fam="krea2", photos=2)
    assert not p.problems and "no_voice" not in p.dataset_toml
    assert "--clips" not in next(s.cmd for s in p.stages if s.name == "Multi-person composites")


def test_the_dataset_reads_clips_and_leaves_voice_out(tmp_path):
    from fizgig.dataset.image_dataset import ImageDataset
    folder = _subject(tmp_path / "a", "zwxem", photos=1, clips=1, voices=1)
    kw = dict(resolution=(512, 512), caption_extension=".txt", batch_size=1, num_repeats=1, enable_bucket=True,
              bucket_no_upscale=False, image_directory=folder, cache_directory=str(tmp_path / "c"),
              architecture=get("minimax").arch_id)
    got = lambda **more: sorted({p.replace("\\", "/").rsplit("/", 1)[-1]
                                 for p in ImageDataset(**kw, **more).datasource.image_paths})
    assert got() == ["clip0.mp4", "photo0.png", "voice0.wav"]
    assert got(no_voice=True) == ["clip0.mp4", "photo0.png"]
    assert got(photos_only=True) == ["photo0.png"]


def test_front_on():
    assert mp.front_on(FRONT) > 0.95 and mp.front_on(TURNED) < 0.1
    a = np.deg2rad(25)                                                 # a tilted head still looks at the camera
    rot = [(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)) for x, y in FRONT]
    assert mp.front_on(rot) > 0.95
    assert mp.front_on(None) is None


class _Finder:
    """Reads each made-up frame's corner pixel: what the face in it is doing."""

    def largest(self, im):
        r = im.getpixel((0, 0))[0]
        if r == 0:
            return None
        return types.SimpleNamespace(bbox=(20, 20, 220, 260), center=(120, 140), kps=TURNED if r == 1 else FRONT)

    def center(self, im):
        f = self.largest(im)
        return f.center if f else None

    def usable(self):
        return True


def _frame(kind, tag, sharp=True):
    a = np.full((400, 300, 3), 128, dtype=np.uint8)
    if sharp:
        a[::4] = 40
    a[0, 0] = (kind, 0, 0)
    a[390:, 290:] = tag                                                # which frame this is, away from the face crop
    return Image.fromarray(a)


def _tags(picks):
    return [p.getpixel((p.width - 1, p.height - 1))[0] for p, _c in picks]


def test_front_on_sharp_frames_first_one_from_each_clip():
    clips = {"a": [_frame(1, 10), _frame(2, 11), _frame(2, 12, sharp=False)], "b": [_frame(0, 20), _frame(2, 21)],
             "c": [_frame(1, 30)], "d": [_frame(0, 40)]}
    got = _tags(mp.clip_frames(list(clips), random.Random(1), _Finder(), 16, face_first=False, shots=clips.get))
    assert sorted(got[:2]) == [11, 21]          # the sharp front-on frame of each clip that has one
    assert got[2:] == [12, 30]                  # then the soft front-on one, then a clip with only a turned face
    #                                             (never clip a's turned frame, nor a frame without a face)


def test_an_unreadable_clip_is_skipped():
    def shots(p):
        if p == "bad.mp4":
            raise ValueError("no video")
        return [_frame(2, 7)]
    logs = []
    got = mp.clip_frames(["bad.mp4", "ok.mp4"], random.Random(1), _Finder(), 4, False, logs.append, shots)
    assert _tags(got) == [7] and any("bad.mp4" in m for m in logs)


@pytest.fixture
def strangers(tmp_path, monkeypatch):
    p = tmp_path / "stranger.png"
    Image.new("RGB", (768, 768), (0, 0, 200)).save(p)
    monkeypatch.setattr(mp, "strangers", lambda: [(str(p), "a stranger")])
    monkeypatch.setattr(mp, "_Faces", lambda log: _Finder())


def test_side_by_sides_from_clips_alone(tmp_path, monkeypatch, strangers):
    monkeypatch.setattr(mp, "_clip_shots", lambda p: [_frame(2, 9)])
    folder, logs = _subject(tmp_path / "a", "zwxem", clips=3), []
    s = {"folder": folder, "fused": "zwxemwoman", "out": str(tmp_path / "out"), "index": 0}
    mp.build([s], log=logs.append, clips=True)
    assert len(list((tmp_path / "out").glob("fizgig_mp_??.png"))) == mp.PER_SUBJECT
    assert any("16 frame(s) from clips" in m for m in logs)
    with pytest.raises(ValueError, match="no photos"):                 # a model that doesn't train clips
        mp.build([{**s, "out": str(tmp_path / "out2")}], log=logs.append)


def test_photos_come_first(tmp_path, monkeypatch, strangers):
    opened = []
    monkeypatch.setattr(mp, "_clip_shots", lambda p: opened.append(p) or [_frame(2, 9)])
    monkeypatch.setattr(_Finder, "center", lambda self, im: (256, 256))
    enough, few = _subject(tmp_path / "a", "zwxem", photos=16, clips=2), _subject(tmp_path / "b", "dlor", photos=5, clips=2)
    logs = []
    mp.build([{"folder": enough, "fused": "x", "out": str(tmp_path / "o1"), "index": 0}], log=logs.append, clips=True)
    assert not opened and any("16 other photo(s) and 0 frame(s)" in m for m in logs)
    mp.build([{"folder": few, "fused": "y", "out": str(tmp_path / "o2"), "index": 1}], log=logs.append, clips=True)
    assert len(opened) == 2


def test_frames_are_read_from_a_real_clip(tmp_path):
    from fizgig.lora_royale.export import _find_ffmpeg
    exe = _find_ffmpeg()
    if not exe:
        pytest.skip("no ffmpeg here")
    clip = tmp_path / "c.mp4"
    subprocess.run([exe, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24:duration=2", str(clip)],
                   check=True)
    got = mp._clip_shots(str(clip))
    assert len(got) == mp.CLIP_SHOTS and got[0].size == (320, 240)
    assert np.abs(np.asarray(got[0], int) - np.asarray(got[-1], int)).mean() > 1       # spread through it, not one moment


def test_the_preservation_step_takes_a_clip_with_sound(monkeypatch):
    from fizgig.families.train import _dop_step
    from fizgig.minimax import driver as HD
    from fizgig.minimax.model import MiniMaxH3Config, MiniMaxH3DiT
    monkeypatch.setattr(HD, "DTYPE", torch.float32)
    torch.manual_seed(0)
    dit = MiniMaxH3DiT(MiniMaxH3Config(hidden_size=128, num_layers=2, token_refiner_num_layers=1, num_attention_heads=1,
                                       attention_head_dim=128, ffn_hidden_size=128, text_dim=24,
                                       time_embed_hidden_size=64, time_embed_dim=32)).float().requires_grad_(False)
    lin = dit.condition_proj                                           # a stand-in LoRA: one weight, on or off
    w, on = torch.nn.Parameter(torch.full((1,), 0.1)), [1.0]
    lin.forward = lambda x, f=lin.forward: f(x) * (1 + on[0] * w)
    net = types.SimpleNamespace(set_trainable_multiplier=lambda m: on.__setitem__(0, m))
    cond = {"hidden_states": torch.randn(1, 5, 24), "audio_latent": torch.randn(1, 12, 32)}
    loss = _dop_step(get("minimax").load_driver(), dit, net, torch.randn(1, 24, 6, 8, 6), cond,
                     torch.Generator().manual_seed(1), weight=2.0, min_t=0.0, max_t=1.0, accum=1)
    assert loss > 0 and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0 and on[0] == 1.0
