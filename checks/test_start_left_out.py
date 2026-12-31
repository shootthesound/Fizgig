"""Start's warnings say which pictures the dataset leaves out: one without a caption file, in any folder the run
trains, and a second subject's folder with nothing the model reads."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset.image_dataset import ImageDirectoryDatasource  # noqa: E402
from fizgig.families import form, launch  # noqa: E402
from fizgig.families.registry import get  # noqa: E402


def _put(folder, name, caption=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"x")
    if caption is not None:
        (folder / (os.path.splitext(name)[0] + ".txt")).write_text(caption, encoding="utf-8")


def _warnings(key, a, b=None, **values):
    desc = get(key)
    v = {**form.DEFAULTS, **{r["key"]: r["default"] for s in form.form(desc)["sections"] for r in s["rows"]
                             if r and r.get("default") is not None}, **values}
    if b is not None:
        v.update({"FAMILY_SUBJECTS": form.SUBJECT_COUNTS[1], "FAMILY_MULTICONCEPT": True,
                  "FAMILY_CONCEPT_COUNT": form.CONCEPT_COUNTS[0], "FAMILY_CONCEPT_DIR": str(b)})
    inp = form.inputs(desc, v, models={}, python="py", repo_dir=str(a), image_folder=str(a),
                      cache_root=str(a.parent / "cache"), samples_dir=str(a.parent / "s"))
    return launch.start_checks(desc, inp, str(a))


def test_a_picture_without_a_caption_file_is_said_to_be_left_out_as_it_is(tmp_path):
    a = tmp_path / "a"
    _put(a, "1.png", "vorlk, a woman")
    _put(a, "2.png")
    _put(a, "3.png", "")
    assert [os.path.basename(p) for p in ImageDirectoryDatasource(str(a), ".txt").image_paths] == ["1.png", "3.png"]
    got = " ".join(_warnings("krea2", a))
    assert "1 of 3 pictures has no caption file (2.png): it is left out" in got
    assert "1 of 3 pictures has an empty caption file (3.png): it trains without words" in got


def test_the_other_subjects_and_the_sub_folders_are_looked_at_too(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _put(a, "1.png", "vorlk, a woman")
    _put(a / "more", "2.png", "vorlk, a woman")
    _put(a / "more", "3.png")
    _put(b, "4.png", "thrisk, a woman")
    _put(b, "5.png")
    got = " ".join(_warnings("krea2", a, b, TRAIN_SUBFOLDERS=True))
    assert "in subject 2's folder has no caption file (5.png)" in got
    got = " ".join(_warnings("krea2", a, TRAIN_SUBFOLDERS=True))
    assert "in more has no caption file (3.png)" in got
    assert "3.png" not in " ".join(_warnings("krea2", a))              # not trained on: nothing to say


@pytest.mark.parametrize("key,said", [("krea2", True), ("minimax", False)])
def test_a_subject_with_only_clips_on_a_picture_model(key, said, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _put(a, "1.png", "vorlk, a woman")
    _put(b, "4.mp4", "thrisk, a woman")
    assert ("trains without that subject" in " ".join(_warnings(key, a, b))) is said
