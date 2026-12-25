"""A caption fixed during a run is encoded as the dataset reads it. Fizgig LoRA Isolation trains "zwxem, a woman" as
the joined word "zwxemwoman" (the dataset block's caption_replace; the .txt files stay as written). An edit saved
while the run trained was re-encoded as typed, so from the next epoch that picture taught the plain trigger word."""
import json
import os
import types

import pytest

pytest.importorskip("torch")
from PIL import Image

from fizgig.dataset.image_dataset import ImageDirectoryDatasource
from fizgig.families import loss_watch

RULES = [["zwxem, a woman", "zwxemwoman"], ["zwxem", "zwxemwoman"]]


def _dataset(folder, prefix="", rules=None, multi=False):
    os.makedirs(folder, exist_ok=True)
    Image.new("RGB", (8, 8)).save(os.path.join(folder, "a.png"))
    with open(os.path.join(folder, "a.txt"), "w", encoding="utf-8") as f:
        f.write("zwxem, a woman smiling")
    src = ImageDirectoryDatasource(str(folder), ".txt", caption_replace=rules, multi_caption=multi)
    item = types.SimpleNamespace(item_key=prefix + "a", caption=src.get_caption(0)[1],
                                 text_encoder_output_cache_path=os.path.join(folder, "a_te.safetensors"))
    return types.SimpleNamespace(is_reg=False, item_prefix=prefix, image_directory=str(folder), multi_caption=multi,
                                 datasource=src, batch_manager=types.SimpleNamespace(buckets={"b": [item]}))


def _edit(tmp_path, datasets, updates, monkeypatch):
    """Queue the edits, run the epoch boundary's caption work, and return the texts the encoder was given."""
    seen = []
    driver = types.SimpleNamespace(
        description=types.SimpleNamespace(key="klein"), load_text_encoder=lambda *a: "te",
        unload_text_encoder=lambda te: None, save_text_cache=lambda item, cond: None,
        encode_text=lambda te, texts: seen.extend(texts) or [None] * len(texts))
    from fizgig.families import cache
    monkeypatch.setattr(cache, "save_cond_file", lambda *a, **k: None)
    out = tmp_path / "run"
    w = loss_watch.Watch(str(out), types.SimpleNamespace(datasets=datasets), {}, driver, te_path="te.safetensors")
    os.makedirs(out / "loss_log", exist_ok=True)
    with open(out / "loss_log" / "caption_updates.json", "w", encoding="utf-8") as f:
        json.dump(updates, f)
    w.boundary(1, None, "cpu", parkable=False)
    applied = json.load(open(out / "loss_log" / "caption_updates_applied.json", encoding="utf-8"))
    return seen, applied


def test_an_edit_during_an_isolation_run_trains_the_joined_word(tmp_path, monkeypatch):
    ds = _dataset(str(tmp_path / "anna"), rules=RULES)
    item = ds.batch_manager.buckets["b"][0]
    assert item.caption == "zwxemwoman smiling"                     # how the run cached it at the start
    seen, applied = _edit(tmp_path, [ds], {"a": "zwxem, a woman from behind"}, monkeypatch)
    assert seen == ["zwxemwoman from behind"] and item.caption == "zwxemwoman from behind"
    assert "zwxem, a woman from behind" in json.dumps(applied)      # the page still shows your own words


def test_each_folder_uses_its_own_words(tmp_path, monkeypatch):
    one = _dataset(str(tmp_path / "anna"), rules=RULES)
    two = _dataset(str(tmp_path / "beth"), prefix="s2:", rules=[["bkth, a woman", "bkthwoman"]])
    plain = _dataset(str(tmp_path / "plain"), prefix="s3:")
    seen, _ = _edit(tmp_path, [one, two, plain], {"a": "zwxem, a woman", "s2:a": "bkth, a woman",
                                                  "s3:a": "zwxem, a woman"}, monkeypatch)
    assert seen == ["zwxemwoman", "bkthwoman", "zwxem, a woman"]    # no joined word set: exactly as typed


def test_every_line_of_a_picture_with_several_captions(tmp_path, monkeypatch):
    ds = _dataset(str(tmp_path / "anna"), rules=RULES, multi=True)
    seen, _ = _edit(tmp_path, [ds], {"a": "zwxem, a woman\n\nzwxem in a park"}, monkeypatch)
    assert seen == ["zwxemwoman", "zwxemwoman in a park"]
