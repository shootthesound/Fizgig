"""A ComfyUI int8 ConvRot base loaded with blocks streamed keeps them for the backward pass in a training run.

The driver's own load for that file set block swap up for rendering only, so the first training step failed with
"mat2 is on cpu": gradient checkpointing runs a block again in the backward pass, after it had been sent back to
system memory (#453)."""
import pytest
import torch

from fizgig.families import quant
from fizgig.families.registry import get


@pytest.mark.parametrize("family,module,loader", [("ideogram46", "fizgig.ideogram46.model", "load_ideogram46_dit"),
                                                 ("qwen_image21", "fizgig.qwen_image21.model", "load_qwen21_dit")])
@pytest.mark.parametrize("backward", [True, False])
def test_streamed_convrot_base_follows_the_run(monkeypatch, family, module, loader, backward):
    import importlib
    mod = importlib.import_module(module)
    driver = get(family).load_driver()
    seen = []
    monkeypatch.setattr(mod, "is_convrot", lambda path: True)
    monkeypatch.setattr(mod, loader, lambda path, **kw: torch.nn.Linear(2, 2))
    monkeypatch.setattr(quant, "quantize", lambda *a, **k: None)
    monkeypatch.setattr(type(driver), "max_blocks_to_swap", lambda self, dit=None: 32)
    monkeypatch.setattr(type(driver), "enable_block_swap",
                        lambda self, dit, n, device, supports_backward=True, **kw: seen.append(supports_backward))
    dit, swapped = quant.load_base(driver, "base_int8_convrot.safetensors", "cpu", "int8", 8, supports_backward=backward)
    assert swapped == 8 and seen == [backward]
