"""The LoRA Isolation test set (scripts/isolation_test_set.py): no download here, the clips are stood in for."""
import io
import os
import sys
import zipfile

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch, multi_person  # noqa: E402
from fizgig.families.registry import get, training_families  # noqa: E402
from fizgig.scripts import isolation_test_set as its  # noqa: E402


class _Face:
    kps, bbox, center = ((40, 40), (60, 40), (50, 55)), (30, 20, 80, 90), (640, 300)


class _FakeFaces:
    def largest(self, im):
        return _Face()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """The set made from stand-in clips, and what was read out of the archives."""
    reads = []

    def archive(url):
        buf = io.BytesIO()
        actor = int(url.split("Actor_")[1][:2])
        with zipfile.ZipFile(buf, "w") as z:
            for e, i, s, r, _does in its.CLIPS:
                for channel in ("01", "02"):
                    z.writestr(f"Actor_{actor:02d}/{channel}-01-{e}-{i}-{s}-{r}-{actor:02d}.mp4", channel)
        buf.seek(0)
        return buf

    def shots(path, n):
        reads.append(open(path).read())
        return [Image.new("RGB", (1280, 720), (k * 9, 90, 90)) for k in range(n)]
    monkeypatch.setattr(its, "WebFile", archive)
    monkeypatch.setattr(multi_person, "_clip_shots", shots)
    for t in its.PEOPLE:
        its.make_person(str(tmp_path / t), t, False, _FakeFaces(), lambda s: None)
    return tmp_path, reads


def test_photos_captions_and_a_second_run(made):
    folder, reads = made
    assert reads == ["02"] * 24                                    # the picture-only clips, once each
    for t in its.PEOPLE:
        names = sorted(os.listdir(folder / t))
        assert len([n for n in names if n.endswith(".png")]) == len([n for n in names if n.endswith(".txt")]) == 24
        assert "_download.tmp" not in names
        assert multi_person.caption_trigger(str(folder / t)) == t
        its.make_person(str(folder / t), t, False, _FakeFaces(), lambda s: None)
    assert len(reads) == 24                                        # nothing downloaded again
    sizes = {Image.open(folder / "vorlk" / n).size for n in os.listdir(folder / "vorlk") if n.endswith(".png")}
    assert sizes == {(w, h) for w, h, _ in its.FRAMES}


def test_the_crop_stays_inside_the_picture():
    for face in (None, (0, 0), (1279, 719), (640, 300)):
        for w, h, _ in its.FRAMES:
            x0, y0, x1, y1 = its.around((1280, 720), face, w, h)
            assert 0 <= x0 and 0 <= y0 and x1 <= 1280 and y1 <= 720 and (x1 - x0, y1 - y0) == (w, h)


@pytest.mark.parametrize("key", [d.key for d in training_families()
                                 if d.subject_isolation and d.multi_concept and d.masked_training])
def test_the_preset_trains_both_people_isolated_and_masked(key, made, tmp_path):
    folder, _ = made
    desc = get(key)
    rows = {r["key"]: r.get("default") for s in form.form(desc)["sections"] for r in s["rows"] if r}
    v = form.apply_preset(desc, {**form.DEFAULTS, **{k: d for k, d in rows.items() if d is not None}},
                          its.preset(desc, str(folder / "thrisk")))
    v.update(DOP_FOLDER_TRIGGER="vorlk", DOP_FOLDER_TRIGGER2="thrisk")       # as the server reads them
    inp = form.inputs(desc, v, models={}, python="py", repo_dir=str(tmp_path), image_folder=str(folder / "vorlk"),
                      cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "s"))
    assert launch.multi_person_on(desc, inp) and launch.dop_on(desc, inp)
    assert inp["extra_folders"] == [str(folder / "thrisk")] and v["MASKED_TRAINING"] is True
    assert int(v["MAX_TRAIN_EPOCHS"]) <= 30 or "clip" in desc.media          # a picture model has both by 10-15
    assert not launch.multi_person_problems(desc, inp) and not launch.dop_problems(desc, inp)


def test_saved_where_the_page_looks(tmp_path):
    its.save_settings(get("krea2"), str(tmp_path / "set"), str(tmp_path / "presets"))
    assert (tmp_path / "presets" / "Krea 2" / (its.NAME + ".json")).is_file()
    lines = (tmp_path / "presets" / "sample_prompts" / (its.NAME + ".txt")).read_text(encoding="utf-8").splitlines()
    assert lines == list(its.PROMPTS)


def test_a_dropped_download_is_tried_again_and_says_so_when_it_keeps_failing(monkeypatch):
    import http.client
    import io
    data, fails = bytes(range(256)) * 40, [http.client.IncompleteRead(b"x"), ConnectionResetError("gone")]

    class Answer(io.BytesIO):
        headers = {"Content-Range": f"bytes 0-0/{len(data)}"}

    def urlopen(req, timeout):
        a, b = map(int, req.get_header("Range")[6:].split("-"))
        if b and fails:
            raise fails.pop()
        return Answer(data[a:b + 1])
    monkeypatch.setattr(its.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(its.time, "sleep", lambda s: None)
    f = its.WebFile("https://zenodo.org/x")
    f.seek(100)
    assert f.read(500) == data[100:600] and not fails
    fails.extend([http.client.IncompleteRead(b"x")] * 9)
    with pytest.raises(OSError, match="keeps failing"):
        f.read(10)
