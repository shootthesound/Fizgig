"""SenseNova prompt travel: pad the prefix for blending, then remove tokens with no weight.

The DiT concatenates its own keys after the prefix and has no key mask. Padding without removing
zero-weight tokens would therefore attend to the padding and change the picture. These checks pin
the driver side of that contract with a capturing DiT; they do not need the resident int8 model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from fizgig.families.workbench import WorkbenchEngine  # noqa: E402
from fizgig.sensenova.driver import SenseNovaU16Driver  # noqa: E402


def _cond(length):
    keys = torch.arange(1, length + 1, dtype=torch.float32).reshape(1, 1, 1, length, 1).repeat(2, 1, 1, 1, 1)
    return {"prefix_keys": keys, "prefix_values": keys * 10,
            "prefix_time": torch.tensor(length, dtype=torch.long)}


class _CaptureDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.kwargs = None

    def forward(self, xt, timesteps, **kwargs):
        self.kwargs = kwargs
        return xt


def test_prompt_travel_pads_every_prefix_layer_and_marks_real_tokens():
    drv = SenseNovaU16Driver()
    short, long = _cond(2), _cond(4)
    padded = drv.pad_conditioning([short, long])

    assert padded[0]["prefix_keys"].shape == (2, 1, 1, 4, 1)
    assert padded[0]["prefix_values"].shape == (2, 1, 1, 4, 1)
    assert torch.equal(padded[0]["prefix_mask"], torch.tensor([[True, True, False, False]]))
    assert torch.equal(padded[1]["prefix_mask"], torch.tensor([[True, True, True, True]]))
    assert torch.equal(padded[0]["prefix_keys"][..., 2:, :], torch.zeros(2, 1, 1, 2, 1))
    assert float(padded[0]["prefix_time"]) == 2       # padding does not move the picture's RoPE


def test_prompt_travel_endpoints_drop_padding_before_the_dit_forward():
    drv = SenseNovaU16Driver()
    padded = drv.pad_conditioning([_cond(2), _cond(4)])

    for t, expected_length, expected_time in ((0.0, 2, 2), (1.0, 4, 4)):
        blended = WorkbenchEngine.interp_waypoints(padded, t)
        dit = _CaptureDiT()
        drv._velocity(dit, torch.zeros(1, 3, 2, 2), 0.5, blended)
        assert dit.kwargs is not None
        assert dit.kwargs["prefix_keys"].shape[-2] == expected_length
        assert dit.kwargs["prefix_values"].shape[-2] == expected_length
        assert "prefix_mask" not in dit.kwargs
        assert float(dit.kwargs["prefix_time"]) == expected_time
        assert torch.equal(dit.kwargs["prefix_keys"][0, 0, 0, :, 0],
                           torch.arange(1, expected_length + 1, dtype=torch.float32))


def test_masked_padded_prefixes_are_not_batch_stacked():
    padded = SenseNovaU16Driver().pad_conditioning([_cond(2), _cond(4)])
    assert SenseNovaU16Driver().stack_conds(padded) is None


class _DummyDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))


def _run_generate(drv, cond):
    return drv.generate(_DummyDiT(), cond, 2, 2, steps=2, seed=1,
                        noise=torch.zeros(1, 3, 2, 2), sigmas=[1.0, 0.5, 0.0])


def test_prompt_travel_blends_valid_predictions():
    drv = SenseNovaU16Driver()
    drv._home_speed_lora = lambda dit, device: None

    def fake_velocity(dit, xt, t, cond):
        return torch.full_like(xt, cond["value"])

    drv._velocity = fake_velocity
    a = {"value": 1.0}
    b = {"value": 3.0}
    avg = {"value": 2.0}

    def travel_cond(t):
        return {"_travel_waypoints": [a, b], "_travel_t": t}

    assert torch.equal(_run_generate(drv, travel_cond(0.0)), _run_generate(drv, a))
    assert torch.equal(_run_generate(drv, travel_cond(1.0)), _run_generate(drv, b))
    assert torch.equal(_run_generate(drv, travel_cond(0.5)), _run_generate(drv, avg))
