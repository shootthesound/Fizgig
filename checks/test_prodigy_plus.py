"""Prodigy + Schedule-Free (#429): built from Optimizer Type with its recipe, owns its rate like Prodigy, and every save,
preview and training map uses its averaged weights (training/eval_weights.py) while training steps on its own."""
import os
import re
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.training import optimizers as O  # noqa: E402
from fizgig.training.eval_weights import EvalWeights, eval_weights, schedule_free  # noqa: E402

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig")


def _trained(steps=6):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(48, 40))
    opt, label = O.create_optimizer("prodigyplus", [p], 1.0, O.PRODIGY_PLUS_DEFAULT_ARGS)
    for _ in range(steps):
        p.grad = torch.randn_like(p)
        opt.step()
    return p, opt, label


def test_built_with_its_recipe_and_owns_its_rate():
    p, opt, label = _trained()
    g = opt.param_groups[0]
    assert type(opt).__name__ == "ProdigyPlusScheduleFree" and "prodigyplus" in O.available_optimizers()
    assert g["d0"] == 1e-5 and g["eps"] is None and g["use_orthograd"]
    assert not g["use_bias_correction"]                       # held the rate at d0 on a short run (4 Dec 2026)
    assert g["use_schedulefree"] and g["factored"] and not g["use_stableadamw"]     # atan2 turns StableAdamW off
    assert O.owns_its_rate(opt) and schedule_free(opt) and "prodigyplus" in O.NEW_OPTIMIZERS
    assert O.optimizer_lr(opt) == pytest.approx(g["lr"] * g["d"])


def test_other_optimizers_are_not_schedule_free():
    p = torch.nn.Parameter(torch.randn(8, 8))
    for name in ("prodigy", "adamw", "muon"):
        opt, _ = O.create_optimizer(name, [p], 1.0 if name == "prodigy" else 1e-4)
        assert not schedule_free(opt), name
    assert not schedule_free(None) and eval_weights(None, None) is None


def test_leftover_args_of_another_optimizer_are_dropped():
    p = torch.nn.Parameter(torch.randn(8, 8))
    opt, _ = O.create_optimizer("adamw", [p], 1e-4, O.PRODIGY_PLUS_DEFAULT_ARGS)
    assert type(opt).__name__ == "AdamW"                         # built, not a fall-back with a warning
    opt, _ = O.create_optimizer("prodigyplus", [p], 1.0, O.MUON_DEFAULT_ARGS)
    assert type(opt).__name__ == "ProdigyPlusScheduleFree"


def test_saves_get_the_average_and_training_gets_its_weights_back():
    p, opt, _ = _trained()
    y = p.detach().clone()
    z = opt.state[p]["z"].float()
    beta1 = opt.param_groups[0]["betas"][0]
    ev = eval_weights(opt, None)
    ev.swap_in()
    x = p.detach().clone()
    assert torch.allclose(x, y + (z - y) * (1 - 1 / beta1), atol=1e-6)     # Schedule-Free's x from y and z
    assert not torch.allclose(x, y)
    ev.swap_out()
    assert torch.allclose(p.detach(), y, atol=1e-5)
    p.grad = torch.randn_like(p)
    opt.step()                                                   # still in train mode: no "Not in train mode!"


def test_ema_goes_on_top_and_comes_off_first():
    calls = []
    ema = types.SimpleNamespace(swap_in=lambda: calls.append("ema in"), swap_out=lambda: calls.append("ema out"))
    p, opt, _ = _trained()
    real_eval, real_train = opt.eval, opt.train
    opt.eval = lambda: (calls.append("sf in"), real_eval())
    opt.train = lambda: (calls.append("sf out"), real_train())
    ev = EvalWeights(opt, ema)
    ev.swap_in()
    ev.swap_out()
    ev.swap_out()                                                # a second swap_out does nothing
    assert calls == ["sf in", "ema in", "ema out", "sf out"]


def test_every_save_and_preview_in_the_trainer_uses_the_eval_weights():
    src = open(os.path.join(SRC, "families", "train.py"), encoding="utf-8").read()
    body = src[src.index("    evw = eval_weights(optimizer, ema)"):]
    assert "ema.swap_in()" not in body and "ema.swap_out()" not in body         # all through evw
    assert "seed=sd, ema=evw," in body and "ckpt_previews.render(dit, net, evw," in body
    assert body.count("swapped=bool(swapped), ema=evw)") == 2                   # training maps, start and epochs
    saves = [m.start() for m in re.finditer(r"net\.save\(", body)]
    for i in saves:
        before = body[max(0, i - 400):i]
        assert "evw.swap_in()" in before or "start.safetensors" in body[i:i + 80], body[i:i + 80]
    assert "and not schedule_free(optimizer))" in src                            # no helper training share


def test_training_tab_locks_the_rate_and_turns_ema_off():
    from fizgig.families import form, launch
    from fizgig.families.registry import get
    desc = get("krea2")
    vals = {**form.DEFAULTS, "OPTIMIZER_TYPE": "prodigyplus", "OPTIMIZER_ARGS": O.MUON_DEFAULT_ARGS,
            "LEARNING_RATE": "1e-4", "ADAPTIVE_LR": True, "FAMILY_EMA": "0.98 (recommended)"}
    st = form.state(desc, vals)
    assert st["force"].get("OPTIMIZER_ARGS") == O.PRODIGY_PLUS_DEFAULT_ARGS
    assert st["force"].get("LEARNING_RATE") == "1.0" and st["force"].get("ADAPTIVE_LR") is False
    assert "FAMILY_EMA" in st["disabled"] and "EMA is off" in st["notes"]["OPTIMIZER_TYPE"]
    assert launch.prodigy({"OPTIMIZER_TYPE": "prodigyplus"})
    back = form.state(desc, {**vals, "OPTIMIZER_TYPE": "adamw8bit", "OPTIMIZER_ARGS": O.PRODIGY_PLUS_DEFAULT_ARGS})
    assert back["force"].get("OPTIMIZER_ARGS") == ""                             # its args don't follow to AdamW
