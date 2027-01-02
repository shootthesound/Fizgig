"""MiniMax H3's text encoder on a 16 GB card: it loads whole only where its measured peak fits, and H3 Image encodes
fewer captions at a time when little is left beside it."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.minimax import embedder  # noqa: E402

GIB = 1024 ** 3
CARD_16 = 16376 * 1024 ** 2                      # what a 16 GB card reports
PEAK = (12.78 + 1.87) * GIB                      # measured: the encoder, and a batch of 16 short captions


@pytest.mark.parametrize("in_use", [0.0, 0.5, 1.0, 1.3, 1.5, 1.75, 2.0, 2.5, 4.0])
def test_loaded_whole_only_where_the_peak_fits(in_use):
    free = CARD_16 - in_use * GIB
    plan = embedder.plan_text_te_build(free / 1e9, avail_ram_gb=50.0)      # GB as plannable_free_vram counts them
    assert plan == "stream" or free >= PEAK


def test_bigger_cards_still_load_it_whole():
    assert embedder.plan_text_te_build(22.0, avail_ram_gb=50.0) == "resident"


def test_a_run_asks_for_at_least_the_room_it_loads_whole_in():
    room = embedder.mid_run_room_gb(False)
    assert embedder.plan_text_te_build(room, avail_ram_gb=50.0) == "resident"


class _Encoder:
    def __init__(self):
        self.forwards = []

    def encode_batch(self, captions, batch_size=8):
        self.forwards.append(len(captions))
        return [torch.full((1, 3, 4), float(len(c))) for c in captions]


@pytest.mark.parametrize("room, sizes", [(16, [8]), (2, [2, 2, 2, 2]), (1, [1] * 8)])
def test_h3_image_encodes_fewer_captions_when_tight(monkeypatch, room, sizes):
    from fizgig.minimax_image.driver import MiniMaxH3ImageDriver
    from fizgig.scripts import minimax_cache_text
    te = _Encoder()
    monkeypatch.setattr(embedder, "load_minimax_h3_te_planned", lambda *a, **k: te)
    monkeypatch.setattr(minimax_cache_text, "_report_headroom", lambda device, batch_size, **k: min(room, batch_size))
    driver = MiniMaxH3ImageDriver.__new__(MiniMaxH3ImageDriver)
    got = driver.encode_text(driver.load_text_encoder("x", "cpu"), ["a" * (i + 1) for i in range(8)])
    assert te.forwards == sizes
    assert [int(g["hidden_states"][0, 0]) for g in got] == list(range(1, 9))       # each caption its own, in order
