"""The Subjects card's ready-made test set (web/test_set.py): made as its own process, then the form filled in."""
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch  # noqa: E402
from fizgig.families.registry import get  # noqa: E402
from fizgig.scripts import isolation_test_set as its  # noqa: E402
from fizgig.web import test_set  # noqa: E402


@pytest.fixture
def folder(tmp_path, monkeypatch):
    f = tmp_path / "set"
    monkeypatch.setattr(test_set, "FOLDER", str(f))
    monkeypatch.setattr(test_set.user_data, "PRESETS_DIR", str(tmp_path / "presets"))
    monkeypatch.setattr(test_set, "_job", {"proc": None, "state": "idle", "message": ""})
    return f


def _fill(folder):
    for stem in its._photos(str(folder)):
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        t = os.path.basename(stem).split("_")[0]
        Image.new("RGB", (64, 64), (90, 90, 90)).save(stem + ".png")
        Image.new("L", (64, 64), 255).save(stem + "-masklabel.png")
        with open(stem + ".txt", "w", encoding="utf-8") as f:
            f.write(f"{t}, a woman smiling, wearing a black top")


def test_nothing_loads_until_every_photo_has_a_caption_and_a_mask(folder):
    assert test_set.status()["made"] is False
    with pytest.raises(ValueError):
        test_set.use("krea2", {})
    _fill(folder)
    assert test_set.status() == {"state": "idle", "message": "", "photos": 48, "total": 48, "made": True}
    os.remove(folder / "thrisk" / "thrisk_07-masklabel.png")
    assert test_set.status()["photos"] == 48 and test_set.status()["made"] is False


@pytest.mark.parametrize("key", its.offered())
def test_the_form_it_loads_starts_isolated_and_masked_whatever_was_there(key, folder, tmp_path):
    _fill(folder)
    desc = get(key)
    rows = {r["key"]: r for s in form.form(desc)["sections"] for r in s["rows"] if r}
    mine = {**form.DEFAULTS, **{k: r["default"] for k, r in rows.items() if r.get("default") is not None},
            "CONTEXT_LORA_PATH": "D:/style.safetensors", "TRAIN_SUBFOLDERS": True, "BATCH_SIZE": "4",
            "FAMILY_DOP_TRIGGER": "someone", "FAMILY_CONCEPT_DIR3": "D:/third", "RESUME_TRAINING": "D:/state",
            "LORA_OUTPUT_DIR": str(tmp_path / "loras"), "SAMPLE_PROMPT": "a dog", "SAMPLE_FIRST_FRAME": "D:/a.png"}
    got = test_set.use(key, dict(mine))
    v = got["values"]
    assert got["image_folder"] == str(folder / "vorlk") and v["SAMPLE_PROMPT"].splitlines() == list(its.PROMPTS)
    assert v["LORA_OUTPUT_DIR"] == mine["LORA_OUTPUT_DIR"]                  # where your LoRAs go stays
    assert not v["CONTEXT_LORA_PATH"] and not v["RESUME_TRAINING"] and not v["TRAIN_SUBFOLDERS"]
    assert not v["FAMILY_DOP_TRIGGER"] and not v["FAMILY_CONCEPT_DIR3"]
    if "SAMPLE_FIRST_FRAME" in rows:
        assert not v["SAMPLE_FIRST_FRAME"]
    v = {**v, "DOP_FOLDER_TRIGGER": "vorlk", "DOP_FOLDER_TRIGGER2": "thrisk"}    # as the server reads them
    inp = form.inputs(desc, v, models={}, python="py", repo_dir=str(tmp_path), image_folder=got["image_folder"],
                      cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "s"))
    assert launch.multi_person_on(desc, inp) and launch.dop_on(desc, inp) and v["MASKED_TRAINING"] is True
    assert inp["extra_folders"] == [str(folder / "thrisk")]
    assert not launch.multi_person_problems(desc, inp) and not launch.dop_problems(desc, inp)


@pytest.mark.parametrize("key,epochs,every", [("krea2", 50, 5), ("moss_image", 110, 5), ("klein", 90, 5),
                                              ("minimax", 80, 10)])
def test_it_trains_long_enough_for_two_women_and_keeps_the_earlier_epochs(key, epochs, every, folder):
    v = test_set.setup(get(key), {})
    assert (int(v["MAX_TRAIN_EPOCHS"]), int(v["SAVE_EVERY_N_EPOCHS"])) == (epochs, every)
    assert int(v["SAMPLE_EVERY_N_EPOCHS"]) == every


def test_a_failed_try_says_why_and_a_model_without_isolation_is_refused(folder, tmp_path, monkeypatch):
    from fizgig.dataset import automask
    monkeypatch.setattr(automask, "available", lambda: True)
    script = tmp_path / "broken.py"
    script.write_text("import sys\nsys.exit('No connection to zenodo.org')\n")
    monkeypatch.setattr(its, "__file__", str(script))
    assert test_set.start("krea2")["state"] in ("running", "failed")
    test_set._job["proc"].wait(30)
    st = test_set.status()
    assert (st["state"], st["message"]) == ("failed", "No connection to zenodo.org")
    with pytest.raises(ValueError):
        test_set.start("acestep15xl")
