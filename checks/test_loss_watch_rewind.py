"""A run stopped after its last saved state and continued trains the epochs since that state again. The per-image loss
log kept their first records, so the next resume counted those epochs twice and judged pictures differently from the run
itself; and a caption fixed after the saved state was forgotten, its picture judged on the old caption's losses."""
import json
import os
import random
import types

import pytest

pytest.importorskip("torch")
from fizgig.families import loss_watch  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402

KEYS = [f"p{i:02d}" for i in range(20)]


def _watch(out, data, resume_at=0):
    items = [types.SimpleNamespace(item_key=k) for k in KEYS]
    ds = types.SimpleNamespace(image_directory=str(data), batch_manager=types.SimpleNamespace(buckets={0: items}))
    return loss_watch.Watch(str(out), types.SimpleNamespace(datasets=[ds]), {"image_directory": str(data)},
                            types.SimpleNamespace(description=get_family("krea2")), log=True, per_image_lr=True,
                            resume=resume_at > 0, start_epoch=resume_at)


def _train(w, epochs, seed=0, stop_at=None):
    """Epochs of made-up losses: two pictures stay hard, a few learn. stop_at: Stop, that many steps into the last."""
    for ep in epochs:
        r = random.Random(f"{seed}-{ep}")
        order = KEYS * 2
        r.shuffle(order)
        for i, k in enumerate(order):
            if ep == epochs[-1] and i == stop_at:
                return
            t, n = r.random(), int(k[1:])
            hard = 0.35 if n < 2 else 0.25 * max(0.0, 1 - ep / 12) if n < 6 else 0.0
            if not w.excluded({"item_keys": [k]}):
                w.observe(ep, ep * 100 + i, {"item_keys": [k]}, t, 0.3 + 0.4 * t + r.gauss(0, 0.03) + hard)
        w.watch.epoch_boundary(ep)


def _judged(w):
    return {k: (w.watch.verdicts.get(k), round(w.multiplier({"item_keys": [k]}), 4)) for k in KEYS}


def _epochs(out):
    with open(os.path.join(out, "loss_log", "per_image_loss.jsonl"), encoding="utf-8") as f:
        eps = [json.loads(line)["epoch"] for line in f]
    return {e: eps.count(e) for e in sorted(set(eps))}


@pytest.mark.parametrize("stopped", [(10, 7), (12, None)])        # in the epoch after the save; three epochs after it
def test_a_continued_runs_epochs_count_once(tmp_path, stopped):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    last, at = stopped
    w = _watch(out, data)
    _train(w, range(1, 10))                               # the state saved here, at epoch 9
    _train(w, range(10, last + 1), seed=1, stop_at=at)
    w.watch.close()
    w = _watch(out, data, resume_at=9)
    assert _epochs(out) == {e: 40 for e in range(1, 10)}
    _train(w, range(10, 15))
    judged = _judged(w)
    w.watch.close()
    assert _epochs(out) == {e: 40 for e in range(1, 15)}
    again = _watch(out, data, resume_at=14)
    assert _judged(again) == judged
    again.watch.close()


def test_a_resume_from_the_newest_epoch_leaves_the_log_alone(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    w = _watch(out, data)
    _train(w, range(1, 6))
    w.watch.close()
    log = out / "loss_log" / "per_image_loss.jsonl"
    before = log.read_bytes()
    _watch(out, data, resume_at=5).watch.close()
    assert log.read_bytes() == before


def test_a_caption_fixed_after_the_saved_state_starts_its_picture_afresh(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    w = _watch(out, data)
    _train(w, range(1, 11))                               # the state saved here, at epoch 10
    assert w.watch.verdicts["p00"] == "stuck"
    _train(w, range(11, 13), seed=1)
    w.watch.reset_key("p00")                              # its caption fixed at epoch 12, as Watch._captions does
    loss_watch._ack(str(out), [("p00", None, "a new caption", 0)], 12)
    w.watch.close()
    w = _watch(out, data, resume_at=10)
    assert w.multiplier({"item_keys": ["p00"]}) == 1.0 and not [r for r in w.watch._records if r[0] == "p00"]
    assert w.watch.verdicts["p01"] == "stuck"             # a picture whose caption nobody touched
    w.watch.close()
