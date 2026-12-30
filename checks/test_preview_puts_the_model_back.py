"""A preview on a card under 20 GB parks the training model in system memory for the decode, then puts it back on the
card. It asked the model's FIRST parameter where that is. On a base whose int8 codes aren't parameters (SenseNova U1.6's
own file) the first parameter is the speed LoRA's, which waits in system memory between previews: the model was "put
back" there and the next training step failed ("Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should
be the same", a SenseNova run on a simulated 16 GB card, 24 Dec 2026)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "checks")]

import simgpu  # noqa: E402
from fizgig.families import train as T  # noqa: E402
from fizgig.families.lora import LoRALinear  # noqa: E402
from fizgig.minimax.convrot import ConvRotInt8Linear  # noqa: E402


class _Dit(nn.Module):
    def __init__(self, int8):
        super().__init__()
        self.block = LoRALinear(ConvRotInt8Linear(256, 256) if int8 else nn.Linear(256, 256, bias=False))
        self.head = nn.Linear(256, 8, bias=False)

    def forward(self, x):
        return self.head(self.block.base(x).float())


class _Net:
    """The two calls a preview makes on the adapter set, on the real wrapper."""
    def __init__(self, dit):
        self.w = dit.block
        self.w.add(T.SPEED, 4, 4, False, torch.zeros(4, 256), torch.zeros(256, 4))     # added before the trained one
        self.w.add("lora", 4, 4, True)
        self.w.scales[T.SPEED] = 0.0

    def set_enabled(self, name, on):
        if name == T.SPEED:
            self.w.scales[name] = 1.0 if on else 0.0

    def move_adapter(self, name, device):
        self.w.adapters[name].to(device)


class _Driver:
    def generate(self, dit, cond, width, height, **kw):
        with torch.no_grad():
            return dit(torch.zeros(1, 256).to("cuda"))

    def park_for(self, *a):
        return None

    def decode(self, vae, lat, width, height):
        return lat

    def save_preview(self, image, path):
        return [path]


@pytest.mark.parametrize("lowmem", [True, False])
@pytest.mark.parametrize("int8", [True, False])
def test_the_model_is_back_on_the_card_after_a_preview(tmp_path, monkeypatch, int8, lowmem):
    from fizgig.minimax import convrot
    monkeypatch.setattr(convrot, "_hadamard_cache", {})
    with simgpu.simulated_gpu():
        dit = _Dit(int8).to("cuda")
        net = _Net(dit)
        net.move_adapter(T.SPEED, "cpu")
        T._render_previews(_Driver(), dit, net, None, [{}], str(tmp_path), 0, output_name="t", steps=1, cfg=1.0,
                           neg=None, width=64, height=64, seed=1, lowmem=lowmem,
                           speed=SimpleNamespace(cfg=1.0, sigmas=None, options=None))
        there = {n: simgpu.on_card(t) for n, t in [*dit.named_parameters(), *dit.named_buffers()]}
        parked = {n for n in there if T.SPEED in n}
        assert parked and not any(there[n] for n in parked)               # the speed LoRA waits in system memory
        assert all(on for n, on in there.items() if n not in parked), there
        dit(torch.zeros(1, 256).to("cuda"))                               # the next training step
