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


def _loss_parity(monkeypatch, drv, dit, lat, cond, mask, autocast=None, rtol=1e-4):
    """off == on-with-every-token-kept; then a real thinned step: fewer tokens, a finite loss."""
    if autocast is not None:                      # a family whose driver feeds bf16 (the trainer runs it in autocast)
        with torch.autocast("cpu", dtype=autocast):
            return _loss_parity(monkeypatch, drv, dit, lat, cond, mask, rtol=rtol)
    with torch.no_grad():
        off, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    drv.background_kept = 0.25
    with monkeypatch.context() as m:
        _all_kept(m)
        with torch.no_grad():
            on, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    assert torch.allclose(off.float(), on.float(), rtol=rtol, atol=1e-6), (float(off), float(on))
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


# ---- Krea 2 (the driver gathers the tokens: its DiT takes them already patchified, with their positions) ----------
def _tiny_krea(monkeypatch):
    from fizgig.krea2 import driver as D
    from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    torch.manual_seed(0)
    cfg = SingleMMDiTConfig(features=64, tdim=32, txtdim=24, heads=4, kvheads=2, multiplier=2, layers=2, patch=2,
                            channels=4, txtheads=2, txtkvheads=2, txtlayers=4)
    return SingleStreamDiT(cfg).float().eval()


def _krea_cond(n=6, dim=24, layers=None):
    return {"hidden_states": torch.randn(1, n, dim) if layers is None else torch.randn(1, n, layers, dim),
            "attention_mask": torch.ones(1, n, dtype=torch.bool)}


def test_krea2_kept_forward_and_loss(monkeypatch):
    dit = _tiny_krea(monkeypatch)
    drv = get_family("krea2").load_driver()
    cond = _krea_cond(layers=4)                                  # the encoder's stacked hidden layers, as cached
    x, t = torch.randn(1, 4, 8, 12), torch.tensor([0.4])
    with torch.no_grad():
        full = drv._forward(dit, x, t, cond)
        rows = drv._forward(dit, x, t, cond, keep=torch.arange(24))
        assert torch.allclose(full, rows, atol=1e-5)
        some = drv._forward(dit, x, t, cond, keep=torch.tensor([3, 17]))
        assert some.shape[1] == 2
        x[..., 0:2, 0:2] = x[..., 6:8, 10:12]                    # the same content at token 0 and token 23
        a = drv._forward(dit, x, t, cond, keep=torch.tensor([0]))
        b = drv._forward(dit, x, t, cond, keep=torch.tensor([23]))
    assert not torch.allclose(a, b)
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 4, 32, 32), cond, _mask(32, 32))


# ---- Klein and Flux 3 (their drivers gather the tokens with their position ids) --------------------------------------
def test_klein_kept_forward_and_loss(monkeypatch):
    from fizgig.klein import driver as D
    from fizgig.klein.model import Flux2Params, KleinDiT
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    torch.manual_seed(0)
    dit = KleinDiT(Flux2Params(in_channels=16, context_in_dim=24, hidden_size=64, num_heads=4, depth=1,
                               depth_single_blocks=2, axes_dim=[4, 4, 4, 4]), attn_mode="torch").float().eval()
    drv = get_family("klein").load_driver()
    cond = {"ctx_vec": torch.randn(1, 5, 24)}
    x, t = torch.randn(1, 16, 4, 6), torch.tensor([0.4])
    with torch.no_grad():
        full = drv._forward(dit, x, t, cond)
        rows = drv._forward(dit, x, t, cond, keep=torch.arange(24))
        assert torch.allclose(full.flatten(2).transpose(1, 2), rows, atol=1e-5)
        x[..., 0, 0] = x[..., 3, 5]
        a = drv._forward(dit, x, t, cond, keep=torch.tensor([0]))
        b = drv._forward(dit, x, t, cond, keep=torch.tensor([23]))
    assert not torch.allclose(a, b)
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 16, 16, 16), cond, _mask(16, 16))


def test_flux3_kept_forward_and_loss(monkeypatch):
    from fizgig.flux3 import model as M
    from fizgig.flux3 import sampling as S
    for k, v in (("HIDDEN", 64), ("HEADS", 4), ("DEPTH", 1), ("DEPTH_SINGLE", 2), ("AXES_DIM", (4, 4, 4, 4))):
        monkeypatch.setattr(M, k, v)
    monkeypatch.setitem(M.IN_CHANNELS, "text", 24)
    torch.manual_seed(0)
    dit = M.Flux3DiT().float().eval()
    drv = get_family("flux3").load_driver()
    cond = {"tokens": torch.randn(1, 5, 24)}
    x = S.to_tokens(torch.randn(1, 128, 4, 6))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        full = drv._forward(dit, x, 0.4, cond, 4, 6)
        rows = drv._forward(dit, x, 0.4, cond, 4, 6, keep=torch.arange(24))
        assert torch.allclose(full.float(), rows.float(), atol=2e-2)       # bf16 arithmetic
        x[0] = x[23]
        a = drv._forward(dit, x, 0.4, cond, 4, 6, keep=torch.tensor([0]))
        b = drv._forward(dit, x, 0.4, cond, 4, 6, keep=torch.tensor([23]))
    assert not torch.allclose(a.float(), b.float())
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 128, 16, 16), cond, _mask(16, 16), autocast=torch.bfloat16,
                 rtol=2e-2)


# ---- Qwen Image (the model leaves target tokens out of its joint sequence; the prefix is untouched) -----------------
def test_qwen_kept_forward_and_loss():
    from fizgig.qwen_image21.model import QwenImage21DiT
    torch.manual_seed(0)
    dit = QwenImage21DiT(num_layers=2, attention_head_dim=16, num_attention_heads=2, context_in_dim=24,
                         axes_dims_rope=(4, 6, 6)).float().eval()
    h, w, L = 4, 4, 5
    n = h * w
    x, c, t = torch.randn(1, n, 64), torch.randn(1, L, 24), torch.tensor([0.4])
    img_mask = torch.cat([torch.zeros(L, dtype=torch.bool), torch.ones(n // 4, dtype=torch.bool)])[None]
    ok = torch.ones(1, L, dtype=torch.bool)
    with torch.no_grad():
        full = dit(x, c, t, [[(1, h, w)]], img_mask, ok)[:, -n:]
        rows = dit(x, c, t, [[(1, h, w)]], img_mask, ok, token_keep=torch.arange(n))[:, -n:]
        assert torch.allclose(full, rows, atol=1e-5)
        x[:, 0] = x[:, n - 1]
        a = dit(x, c, t, [[(1, h, w)]], img_mask, ok, token_keep=torch.tensor([0]))[:, -1:]
        b = dit(x, c, t, [[(1, h, w)]], img_mask, ok, token_keep=torch.tensor([n - 1]))[:, -1:]
    assert not torch.allclose(a, b)


def test_qwen_loss(monkeypatch):
    from fizgig.qwen_image21.model import QwenImage21DiT
    torch.manual_seed(0)
    dit = QwenImage21DiT(num_layers=2, attention_head_dim=16, num_attention_heads=2, context_in_dim=24,
                         axes_dims_rope=(4, 6, 6)).to(torch.bfloat16).eval()        # the driver feeds it bf16
    drv = get_family("qwen_image21").load_driver()
    cond = {"hidden_states": torch.randn(1, 5, 24)}
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 64, 16, 16), cond, _mask(16, 16), rtol=2e-2)


# ---- Z-Image (Turbo and Base share the DiT: tokens are left out before its noise refiner) ---------------------------
def _tiny_zimage(dtype=torch.float32):
    from fizgig.zimage.model import ZImageTransformer2DModel
    torch.manual_seed(0)
    dit = ZImageTransformer2DModel(in_channels=16, dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, n_kv_heads=4,
                                   cap_feat_dim=24, axes_dims=(8, 4, 4), axes_lens=(64, 32, 32))
    for prm in dit.parameters():                         # its pad tokens are torch.empty until a checkpoint loads
        torch.nn.init.normal_(prm, std=0.05)
    return dit.to(dtype).eval()


def test_zimage_kept_forward_and_loss(monkeypatch):
    from fizgig.zimage import driver as D
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    dit = _tiny_zimage()
    drv = get_family("zimage").load_driver()
    x, cap, t = torch.randn(16, 1, 16, 16), torch.randn(5, 24), torch.tensor([0.6])
    with torch.no_grad():
        full = dit([x], t, [cap])[0]                              # (C, 1, H, W)
        rows = dit([x], t, [cap], token_keep=torch.arange(64))    # 64 tokens: already a multiple of 32, no re-pad
        assert torch.allclose(drv._rows(full.transpose(0, 1)), rows.reshape(64, 4, 16), atol=1e-5)
        x[:, :, 0:2, 0:2] = x[:, :, 14:16, 14:16]
        a = dit([x], t, [cap], token_keep=torch.tensor([0]))
        b = dit([x], t, [cap], token_keep=torch.tensor([63]))
    assert not torch.allclose(a, b)
    for key in ("zimage", "zimage_base"):
        assert get_family(key).background_thinning
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 16, 32, 32), {"cap": torch.randn(1, 5, 24)}, _mask(32, 32))


# ---- Anima and Anima 2.9B (the kept tokens run as a 1 x 1 x k grid; the blocks flatten the grid anyway) ---------------
def test_anima_kept_forward_and_loss(monkeypatch):
    from fizgig.anima import driver as D
    from fizgig.anima.model import Anima
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    torch.manual_seed(0)
    dit = Anima(**{**D.DIT_CONFIG, "max_img_h": 64, "max_img_w": 64, "max_frames": 4, "model_channels": 64,
                   "crossattn_emb_channels": 24, "adaln_lora_dim": 16, "num_blocks": 2, "num_heads": 4,
                   "use_llm_adapter": False}).float().eval()
    for prm in dit.parameters():                          # its final layer starts at zero: every output would match
        if prm.dim() > 1 and float(prm.abs().sum()) == 0:
            torch.nn.init.normal_(prm, std=0.05)
    drv = get_family("anima").load_driver()
    ctx = torch.randn(1, 7, 24)
    monkeypatch.setattr(type(drv), "_context", staticmethod(lambda dit, cond, device: ctx))
    x, t = torch.randn(1, 16, 1, 16, 16), torch.tensor([0.4])
    pad = torch.zeros(1, 1, 16, 16)
    with torch.no_grad():
        full = dit.forward_mini_train_dit(x, t[:, None], ctx, padding_mask=pad)
        rows = dit.forward_mini_train_dit(x, t[:, None], ctx, padding_mask=pad, token_keep=torch.arange(64))
        assert torch.allclose(drv._rows(full, 2), rows.reshape(64, 4, 16), atol=1e-5)
        # Anima's picture tokens carry positions among themselves only (the text is cross-attended), so a lone token
        # can't show its place: the same content at token 5 and token 63, each beside token 0
        x[..., 0:2, 10:12] = x[..., 14:16, 14:16]
        a = dit.forward_mini_train_dit(x, t[:, None], ctx, padding_mask=pad, token_keep=torch.tensor([0, 5]))
        b = dit.forward_mini_train_dit(x, t[:, None], ctx, padding_mask=pad, token_keep=torch.tensor([0, 63]))
    assert not torch.allclose(a[0], b[0])
    assert get_family("anima").background_thinning and get_family("anima_29b").background_thinning
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 16, 32, 32), {}, _mask(32, 32))


# ---- Fibo 2 (tokens left out before its noise refiner; the text is cross-attended, so only gist tokens stay) ---------
def test_fibo2_kept_forward_and_loss(monkeypatch):
    from fizgig.fibo2.model import Fibo2DiT
    torch.manual_seed(0)
    dit = Fibo2DiT(dim=64, n_layers=2, n_refiner_layers=1, n_heads=4, cap_feat_dim=24, injection_layer_ids=(0, 1),
                   perceiver_num_layers=1, min_num_gist_tokens=4, max_num_gist_tokens=8, gist_step=2,
                   gist_min_text_len=2, gist_max_text_len=12, axes_dims=(4, 6, 6), axes_lens=(64, 32, 32)).float().eval()
    for prm in dit.parameters():                          # a final layer that starts at zero would match anything
        if prm.dim() > 1 and float(prm.abs().sum()) == 0:
            torch.nn.init.normal_(prm, std=0.05)
    drv = get_family("fibo2").load_driver()
    cond = {"tokens": torch.randn(1, 1, 3, 6, 24), "mask": torch.ones(1, 1, 6, dtype=torch.bool)}
    x, t = torch.randn(1, 32, 16, 16), torch.tensor([0.4])
    enc, m = cond["tokens"].squeeze(1), cond["mask"].squeeze(1)
    with torch.no_grad():
        full = dit(x, t, enc, m)
        rows = dit(x, t, enc, m, token_keep=torch.arange(64))
        want = full[0].view(32, 8, 2, 8, 2).permute(1, 3, 0, 2, 4).reshape(64, -1)
        assert torch.allclose(want, rows, atol=1e-5)
        x[..., 0:2, 0:2] = x[..., 14:16, 14:16]
        a = dit(x, t, enc, m, token_keep=torch.tensor([0]))
        b = dit(x, t, enc, m, token_keep=torch.tensor([63]))
    assert not torch.allclose(a, b)
    _loss_parity(monkeypatch, drv, dit, torch.randn(1, 32, 32, 32), cond, _mask(32, 32))
