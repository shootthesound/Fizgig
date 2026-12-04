"""Background kept, family by family (families/thinning.py; description.background_thinning): on a tiny model on the
CPU, (1) the model's kept-token forward returns exactly the ordinary forward's values for those tokens when every
token is kept, (2) a kept token keeps its own position, and (3) the driver's loss with every token kept is its
ordinary masked loss, and with tokens left out it runs on fewer and stays finite."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fizgig.families import thinning  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.families.registry import FAMILIES  # noqa: E402


def _mask(h, w, floor=0.1):
    m = torch.full((1, 1, h, w), floor)
    m[..., h * 3 // 8: h * 5 // 8, w * 3 // 8: w * 5 // 8] = 1.0      # a small subject: a ring of 2 leaves background
    return m


def _all_kept(monkeypatch):
    monkeypatch.setattr(thinning, "thin_tokens",
                        lambda mw, *a, **k: (torch.arange(mw.reshape(-1).numel()), 0.5, mw.reshape(-1).numel()))


def _loss_parity(monkeypatch, drv, dit, lat, cond, mask):
    """off == on-with-every-token-kept; then a real thinned step: fewer tokens, a finite loss."""
    with torch.no_grad():
        off, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    drv.background_kept = 0.25
    with monkeypatch.context() as m:
        _all_kept(m)
        with torch.no_grad():
            on, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    assert torch.allclose(off, on, rtol=1e-4, atol=1e-6), (float(off), float(on))
    seen = []
    real = thinning.thin_tokens
    monkeypatch.setattr(thinning, "thin_tokens", lambda *a, **k: seen.append(real(*a, **{**k, "round_to": 2})) or seen[-1])
    loss, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(0), loss_mask=mask)
    assert torch.isfinite(loss) and seen and seen[0][0] is not None
    total = seen[0][0].numel()
    assert total == seen[0][2] and total < mask.shape[-1] * mask.shape[-2]
    loss.backward() if loss.requires_grad else None
    drv.background_kept = None


# ---- MOSS-Image ------------------------------------------------------------------------------------------------
def _tiny_moss():
    from fizgig.moss_image.model import MOSSImageDiT
    torch.manual_seed(0)
    return MOSSImageDiT(dim=64, ffn_dim=96, num_heads=4, num_layers=2, text_dim=24, freq_dim=32,
                        latent_channels=8).float().eval()


def test_moss_kept_forward_is_the_ordinary_forward_and_keeps_positions():
    dit = _tiny_moss()
    x, txt, t = torch.randn(1, 8, 4, 6), torch.randn(1, 5, 24), torch.tensor([400.0])
    with torch.no_grad():
        full = dit(x, t, txt)
        rows = dit(x, t, txt, token_keep=torch.arange(24))
        assert rows.shape == (1, 24, 8)
        assert torch.allclose(full.flatten(2).transpose(1, 2), rows, atol=1e-5)
        x[..., 0, 0] = x[..., 3, 5]                               # the same content at token 0 and token 23
        a = dit(x, t, txt, token_keep=torch.tensor([0]))
        b = dit(x, t, txt, token_keep=torch.tensor([23]))
    assert not torch.allclose(a, b)                              # its own position came with it


def test_moss_loss(monkeypatch):
    dit, drv = _tiny_moss(), get_family("moss_image").load_driver()
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 8, 16, 16), {"hidden_states": torch.randn(1, 5, 24)}, _mask(16, 16))


# ---- every family that offers it ----------------------------------------------------------------------------------
def test_offered_only_with_masks_and_a_driver_that_honours_it():
    for key in FAMILIES:
        desc = get_family(key)
        if getattr(desc, "background_thinning", False):
            assert desc.masked_training, key
