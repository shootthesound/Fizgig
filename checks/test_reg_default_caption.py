"""A regularisation set's one caption for its pictures without a caption file (#420): "a woman" for 200 photos instead of
captioning each. Start stops asking for captions when it's set, the dataset block carries it, the pictures without a
caption file (or with an empty one) train with it and the others keep their own; a trigger word in it is warned about.
Empty, everything is as before."""
import os

from PIL import Image

from fizgig.dataset.image_dataset import ImageDirectoryDatasource
from fizgig.families import form, launch
from fizgig.families.registry import get as get_family


def _pic(path, caption=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (32, 32)).save(path)
    if caption is not None:
        with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(caption)


def _setup(tmp_path):
    train, reg = tmp_path / "train", tmp_path / "reg"
    for i in range(4):
        _pic(str(train / f"t{i}.png"), "zwxem, a woman")
    _pic(str(reg / "own.png"), "a woman on a bench")
    _pic(str(reg / "empty.png"), "")
    _pic(str(reg / "bare.png"))
    return train, reg


def _st(desc, tmp_path, train, reg, cap):
    v = {**form.DEFAULTS, "LORA_NAME": "mine", "FAMILY_REG_ON": True, "FAMILY_REG_DIR": str(reg),
         "FAMILY_REG_CAPTION": cap, "CAPTION_TRIGGER_WORD": "zwxem"}
    st = form.inputs(desc, v, models={}, python="python", repo_dir=".", image_folder=str(train),
                     cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))
    st.update(DATASET_CONFIG=str(tmp_path / "d.toml"), LORA_OUTPUT_DIR=str(tmp_path / "out"))
    return st


def test_start_and_the_dataset_block(tmp_path):
    desc = get_family("anima")
    train, reg = _setup(tmp_path)
    st = _st(desc, tmp_path, train, reg, "")
    assert any("have no caption" in p for p in launch.lora_reg_problems(desc, st))           # as before
    assert "default_caption" not in launch.dataset_toml(desc, st)
    st = _st(desc, tmp_path, train, reg, 'a woman, "real" photo')
    assert launch.lora_reg_problems(desc, st) == []
    assert 'default_caption = "a woman, \\"real\\" photo"' in launch.dataset_toml(desc, st)
    st = _st(desc, tmp_path, train, reg, "zwxem, a woman")
    assert any("caption \"zwxem, a woman\" uses your trigger" in w for w in launch.lora_reg_warnings(desc, st))
    assert "FAMILY_REG_CAPTION" in {r["key"] for s in form.form(desc)["sections"] for r in s["rows"]}


def test_the_pictures_read_it(tmp_path):
    _train, reg = _setup(tmp_path)
    plain = ImageDirectoryDatasource(str(reg), ".txt")
    assert sorted(os.path.basename(p) for p in plain.image_paths) == ["empty.png", "own.png"]     # as before
    ds = ImageDirectoryDatasource(str(reg), ".txt", default_caption="a woman")
    caps = {os.path.basename(p): ds.get_caption(i)[1] for i, p in enumerate(ds.image_paths)}
    assert caps == {"own.png": "a woman on a bench", "empty.png": "a woman", "bare.png": "a woman"}
