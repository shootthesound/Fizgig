"""A caption changed during an edit run is encoded with its before-pictures, as the text stage does it. It was
encoded as text alone: Qwen Image then stopped at that pair's next step ("reference size mismatch ... 0 image
tokens"), and a model whose picture reaches it only through the conditioning (SenseNova) trained that pair without
ever seeing the picture it edits."""
import json
import os
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from fizgig.dataset.image_dataset import ImageDirectoryDatasource
from fizgig.families import cache, loss_watch

DESC = types.SimpleNamespace(key="qwen_image21", arch_id="qwen_image21")


class Driver:
    """The text side of an edit driver: with references the conditioning marks one token per 32 x 32 of them."""
    description = DESC

    def __init__(self):
        self.loaded, self.seen = [], []

    def load_text_encoder(self, *a):
        self.loaded.append("text")
        return "te"

    def load_reference_text_encoder(self, *a):
        self.loaded.append("reference")
        return "te"

    def unload_text_encoder(self, te):
        pass

    def encode_text(self, te, captions):
        self.seen += [(c, None) for c in captions]
        return [{"hidden_states": torch.zeros(4, 8)} for _ in captions]

    def encode_text_with_references(self, te, captions, references):
        self.seen += [(c, [r.shape[:2] for r in refs]) for c, refs in zip(captions, references)]
        return [{"hidden_states": torch.zeros(4, 8),
                 "ref_mask": torch.ones(sum(r.shape[0] * r.shape[1] for r in refs) // 1024, dtype=torch.bool)}
                for refs in references]

    def save_text_cache(self, item, cond):
        cache.save_cond(self.description, item, cond)


def _pairs(tmp_path, *, sizes="64x96"):
    """Two edit pairs (after/, before/) with the text caches the run started from."""
    after, before = tmp_path / "after", tmp_path / "before"
    after.mkdir(), before.mkdir()
    items = []
    for n in ("a", "b"):
        Image.new("RGB", (200, 300)).save(after / f"{n}.png")
        Image.new("RGB", (200, 300), (255, 0, 0) if n == "a" else (0, 0, 255)).save(before / f"{n}.png")
        (after / f"{n}.txt").write_text("make it night", encoding="utf-8")
        it = types.SimpleNamespace(item_key=n, caption="make it night", control_content=None,
                                   text_encoder_output_cache_path=str(tmp_path / f"{n}_te.safetensors"))
        cache.save_cond(DESC, it, {"hidden_states": torch.zeros(4, 8)}, sizes)
        items.append(it)
    src = ImageDirectoryDatasource(str(after), ".txt", control_directory=str(before))
    assert src.has_control
    return types.SimpleNamespace(is_reg=False, item_prefix="", image_directory=str(after), multi_caption=False,
                                 datasource=src, batch_manager=types.SimpleNamespace(buckets={"b": items})), items


def _boundary(tmp_path, ds, updates, driver):
    out = tmp_path / "run"
    w = loss_watch.Watch(str(out), types.SimpleNamespace(datasets=[ds]), {}, driver, te_path="te.safetensors")
    os.makedirs(out / "loss_log", exist_ok=True)
    (out / "loss_log" / "caption_updates.json").write_text(json.dumps(updates), encoding="utf-8")
    w.boundary(1, None, "cpu", parkable=False)
    return out / "loss_log"


def _cached(item):
    from safetensors import safe_open
    with safe_open(item.text_encoder_output_cache_path, framework="pt") as f:
        return f.metadata(), set(f.keys())


def test_an_edit_pairs_new_caption_is_encoded_with_its_before_picture(tmp_path):
    ds, (a, b) = _pairs(tmp_path)
    d = Driver()
    log = _boundary(tmp_path, ds, {"a": "make it a rainy night"}, d)
    assert d.loaded == ["reference"] and d.seen == [("make it a rainy night", [(96, 64)])]    # the cached size, w x h
    md, keys = _cached(a)
    assert "cond__ref_mask" in keys and md["caption1"] == a.caption == "make it a rainy night"
    assert cache._cached_matches(a.text_encoder_output_cache_path, "make it a rainy night", "64x96")    # still fits
    assert _cached(b)[0]["caption1"] == "make it night"
    assert (log / "caption_updates_applied.json").exists() and not (log / "caption_updates.json").exists()
    _boundary(tmp_path, ds, {"a": "make it a foggy night"}, d)                  # and again: the sizes were kept
    assert d.seen[-1] == ("make it a foggy night", [(96, 64)])


def test_the_right_before_picture_goes_with_each_caption(tmp_path):
    ds, items = _pairs(tmp_path)
    got = loss_watch._before_pictures(types.SimpleNamespace(datasets=[ds]), {i.item_key: i for i in items})
    assert np.asarray(got["a"][0][0])[0, 0].tolist() == [255, 0, 0]
    assert np.asarray(got["b"][0][0])[0, 0].tolist() == [0, 0, 255]


def test_a_before_picture_gone_mid_run_keeps_the_first_caption(tmp_path):
    ds, (a, _b) = _pairs(tmp_path)
    os.remove(tmp_path / "before" / "a.png")
    d = Driver()
    _boundary(tmp_path, ds, {"a": "make it a rainy night"}, d)
    assert d.seen == [] and _cached(a)[0]["caption1"] == "make it night"


def test_a_slider_pairs_caption_is_encoded_on_its_own(tmp_path):
    ds, (a, _b) = _pairs(tmp_path, sizes="")             # a slider's text stage records no reference sizes
    d = Driver()
    _boundary(tmp_path, ds, {"a": "a street"}, d)
    assert d.loaded == ["text"] and d.seen == [("a street", None)]
