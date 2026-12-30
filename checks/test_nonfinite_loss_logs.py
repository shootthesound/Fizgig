"""One training step whose loss isn't a finite number costs that step alone: the loss graph and the per-image charts
still reach the page (a bare NaN isn't valid JSON, so a browser refuses the whole reply), and the per-image watch
judges every picture as if that step hadn't been logged."""
import json
import math
import random

import pytest

from fizgig.training import step_log
from fizgig.training.loss_logger import PerImageLossWatch
from fizgig.training.train_utils import LossRecorder
from fizgig.web import image_loss

NAN = float("nan")


def _browser(data):
    """What a browser's JSON.parse accepts: no NaN or Infinity."""
    def refuse(c):
        raise ValueError(f"bare {c}")
    return json.loads(json.dumps(data), parse_constant=refuse)


def _log(folder, losses, per_epoch=20):
    log = step_log.StepLog(str(folder), "x")
    for i, v in enumerate(losses):
        log.add(i + 1, i // per_epoch + 1, v, 1e-4 if i % 20 == 0 else None)
    log.flush()
    return step_log.read(log.path)


@pytest.mark.parametrize("bad", [NAN, float("inf"), float("-inf")])
@pytest.mark.parametrize("at", [0, 7, 24, 59])
def test_the_loss_graph_survives_a_bad_step(tmp_path, bad, at):
    rng = random.Random(1)
    losses = [0.3 + rng.random() * 0.1 for _ in range(60)]
    losses[at] = bad
    got = _browser(_log(tmp_path, losses))
    assert got["steps"] == 60 and [e[0] for e in got["epochs"]] == [1, 2, 3]
    assert [p[0] for p in got["points"]] == [s for s in range(1, 61) if s != at + 1]
    assert len(got["epoch_mean"]) == 3
    # the running average is the run card's own number at every other step
    rec, want = LossRecorder(), {}
    for i, v in enumerate(losses):
        rec.add(epoch=i // 20, step=i % 20, loss=v)
        want[i + 1] = rec.moving_average
    assert [a[0] for a in got["running_avg"]] == [p[0] for p in got["points"]]
    assert all(abs(avg - want[step]) < 2e-6 for step, avg in got["running_avg"])


def test_a_run_with_no_finite_loss_has_an_empty_graph(tmp_path):
    got = _browser(_log(tmp_path, [NAN] * 30))
    assert got["points"] == [] and got["running_avg"] == [] and got["epoch_mean"] == []


def _watch(folder, bad_at=None):
    folder.mkdir()
    watch = PerImageLossWatch(str(folder), write_jsonl=True, apply_lr=True)
    rng = random.Random(3)
    step = 0
    for epoch in range(1, 11):
        for i in range(12):
            step += 1
            t, loss = rng.random(), 0.3 + 0.05 * i / 12 + rng.random() * 0.02
            if step == bad_at:
                watch.observe(epoch=epoch, step=step, item_keys=["p0"], timestep=0.5, loss=NAN)
            watch.observe(epoch=epoch, step=step, item_keys=[f"p{i}"], timestep=t, loss=loss)
        watch.epoch_boundary(epoch)
    return watch


def test_the_watch_judges_as_if_the_bad_step_was_not_there(tmp_path):
    clean, hit = _watch(tmp_path / "clean"), _watch(tmp_path / "hit", bad_at=30)
    assert all(math.isfinite(v) for v in hit._bsum)
    assert hit.verdicts == clean.verdicts and hit._mult == clean._mult
    report = json.loads((tmp_path / "hit" / "loss_log" / "problem_images.json").read_text(encoding="utf-8"))
    _browser(report)
    assert report == json.loads((tmp_path / "clean" / "loss_log" / "problem_images.json").read_text(encoding="utf-8"))


def test_the_charts_of_a_run_logged_before_this_still_open(tmp_path):
    _watch(tmp_path / "run")
    path = tmp_path / "run" / "loss_log" / "per_image_loss.jsonl"
    before = image_loss.residuals(str(tmp_path / "run"))
    image_loss._cache.clear()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"epoch": 4, "step": 40, "key": "p0", "t": 0.5, "loss": NAN}) + "\n")
    after = _browser(image_loss.residuals(str(tmp_path / "run")))
    assert after["images"] == json.loads(json.dumps(before["images"]))
