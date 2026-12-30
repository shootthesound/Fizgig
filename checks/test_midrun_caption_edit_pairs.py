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
from fizgig.families import cache, loss_watch, quant
from fizgig.families.driver import FamilyDriver

DESC = types.SimpleNamespace(key="qwen_image21", arch_id="qwen_image21")


class Driver(FamilyDriver):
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


def _watch(tmp_path, ds, updates, driver):
    out = tmp_path / "run"
    w = loss_watch.Watch(str(out), types.SimpleNamespace(datasets=[ds]), {}, driver, te_path="te.safetensors")
    os.makedirs(out / "loss_log", exist_ok=True)
    (out / "loss_log" / "caption_updates.json").write_text(json.dumps(updates), encoding="utf-8")
    return w, out / "loss_log"


def _boundary(tmp_path, ds, updates, driver, dit=None, parkable=False):
    w, log = _watch(tmp_path, ds, updates, driver)
    w.boundary(1, dit, "cpu", parkable=parkable)
    return log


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


# ---- the training model while a caption is encoded -------------------------------------------------------------------
class H3Like(Driver):
    """A family that parks its own model (H3) and whose encoder waits in system memory when the card is short."""
    def __init__(self, short="", fail=0):
        super().__init__()
        self.short, self.fail, self.moves = short, fail, []

    def park_for(self, dit, device, need_gb, purpose):
        self.moves.append(("park", need_gb))
        return True

    def unpark(self, dit, device, token):
        self.moves.append("unpark")

    def encoder_room_gb(self, path, references=False):
        return 28.0 if references else 16.0

    def encoder_ram_short(self, path, device, references=False):
        return self.short

    def encode_text_with_references(self, te, captions, references):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("CUDA out of memory")
        return super().encode_text_with_references(te, captions, references)


def test_the_familys_own_park_makes_the_room(tmp_path, monkeypatch):
    monkeypatch.setattr(quant, "move", lambda *a: pytest.fail("the plain move frees almost nothing on H3"))
    ds, (a, _b) = _pairs(tmp_path)
    for parkable in (True, False):               # a block-swapped model too: the encoder has to see the picture
        d = H3Like()
        _boundary(tmp_path, ds, {"a": f"night, {parkable}"}, d, parkable=parkable)
        assert d.moves == [("park", 28.0), "unpark"] and _cached(a)[0]["caption1"] == f"night, {parkable}"


def test_a_family_without_its_own_park_moves_the_model_as_before(tmp_path, monkeypatch):
    moves = []
    monkeypatch.setattr(quant, "move", lambda dit, device: moves.append(str(device)))
    ds, _ = _pairs(tmp_path)
    _boundary(tmp_path, ds, {"a": "make it a rainy night"}, Driver(), parkable=True)
    assert moves == ["cpu", "cpu"]                                    # aside, then back to the run's device


def test_too_little_system_memory_keeps_the_caption_and_the_run_goes_on(tmp_path):
    ds, (a, _b) = _pairs(tmp_path)
    d = H3Like(short="the text encoder needs about 22 GB")
    log = _boundary(tmp_path, ds, {"a": "make it a rainy night"}, d, parkable=True)
    assert d.loaded == [] and d.moves[-1] == "unpark" and _cached(a)[0]["caption1"] == "make it night"
    assert not list(log.glob("caption_updates.json*"))                # not shown as waiting for ever


def test_a_failed_encode_puts_the_model_back_and_is_tried_once_more(tmp_path):
    ds, (a, _b) = _pairs(tmp_path)
    d = H3Like(fail=1)
    w, log = _watch(tmp_path, ds, {"a": "make it a rainy night"}, d)
    w.boundary(1, None, "cpu")
    assert d.moves == [("park", 28.0), "unpark"] and a.caption == "make it night"
    assert json.loads((log / "caption_updates.json").read_text(encoding="utf-8")) == {"a": "make it a rainy night"}
    w.boundary(2, None, "cpu")
    assert _cached(a)[0]["caption1"] == "make it a rainy night" and not list(log.glob("caption_updates.json*"))
    d.fail = 5
    (log / "caption_updates.json").write_text(json.dumps({"a": "fog"}), encoding="utf-8")
    for epoch in (3, 4, 5):
        w.boundary(epoch, None, "cpu")
    assert d.fail == 3 and not list(log.glob("caption_updates.json*"))         # twice, then the run leaves it


def test_a_failed_encode_lets_go_of_the_encoder_before_the_model_comes_back(tmp_path):
    """The error's traceback held the encoder on the card, so the model had no room to come back and the run died."""
    import weakref

    class Encoder:
        pass

    class D(H3Like):
        def load_reference_text_encoder(self, *a):
            te = Encoder()
            self.te = weakref.ref(te)
            return te

        def encode_text_with_references(self, te, captions, references):
            raise RuntimeError("CUDA out of memory")

        def unpark(self, dit, device, token):
            self.gone = self.te() is None

    ds, _ = _pairs(tmp_path)
    d = D()
    _boundary(tmp_path, ds, {"a": "x"}, d, parkable=True)
    assert d.gone


@pytest.mark.parametrize("free,ram,packed,short", [(14.4, 18, True, True), (14.4, 40, True, False),
                                                    (28.5, 18, True, False), (14.4, 18, False, False)])
def test_h3_reads_the_room_its_encoder_needs(tmp_path, monkeypatch, free, ram, packed, short):
    import psutil
    from safetensors.torch import save_file
    from fizgig.families.registry import get
    from fizgig.utils import device as dev
    f = tmp_path / "te.safetensors"
    save_file({"model.w" + (".comfy_quant" if packed else ""): torch.zeros(1)}, str(f))
    monkeypatch.delenv("FIZGIG_TE_RAM_OK", raising=False)
    monkeypatch.delenv("FIZGIG_NO_TE_H2D", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dev, "plannable_free_vram", lambda *a: free)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=ram * 1e9, total=64e9))
    for key in ("minimax_image", "minimax"):
        drv = get(key).load_driver()
        assert bool(drv.encoder_ram_short(str(f), "cuda", references=True)) is short
        assert drv.encoder_ram_short(str(f), "cuda") == ""            # text only falls back to the card by itself
