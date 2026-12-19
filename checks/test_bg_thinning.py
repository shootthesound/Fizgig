"""Background kept (masked training; families/thinning.py, train.py --background_kept): the token picker, H3's
token_keep forward, H3 Image's thinned loss (the ordinary masked loss when every token is kept) and the Training-tab
row -> launch flag. CPU only, a tiny H3 model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fizgig.families import form, launch, thinning  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402


def _tiny_h3():
    from fizgig.minimax.model import MiniMaxH3Config, MiniMaxH3DiT
    torch.manual_seed(0)
    dit = MiniMaxH3DiT(MiniMaxH3Config(hidden_size=128, num_layers=2, token_refiner_num_layers=1, num_attention_heads=1,
                                       attention_head_dim=128, ffn_hidden_size=128, text_dim=24,
                                       time_embed_hidden_size=64, time_embed_dim=32)).float().eval()
    dit.pack_audio_rows = False                 # H3 Image's layout: no silence rows
    return dit


def _mask(h=40, w=40, floor=0.1, box=(10, 30, 12, 28)):
    mw = torch.full((1, h, w), floor)
    mw[0, box[0]:box[1], box[2]:box[3]] = 1.0
    return mw


def test_thin_keeps_subject_ring_and_rounds():
    mw = _mask()
    keep, share, n = thinning.thin_tokens(mw, 40, torch.Generator().manual_seed(1), 0.25)
    subj = (mw[0] > 0.55).flatten().nonzero().flatten()
    assert set(subj.tolist()) <= set(keep.tolist())
    assert (10 - 2) * 40 + 15 in set(keep.tolist())              # a token 2 above the subject's edge: the ring
    assert (n + 40) % 64 == 0
    assert abs(share - 320 / 1600) < 1e-6
    assert torch.equal(keep, keep.sort().values) and keep.unique().numel() == keep.numel()


def test_thin_nothing_to_leave_out_and_band():
    keep, _, n = thinning.thin_tokens(torch.ones(1, 20, 20), 30, torch.Generator().manual_seed(0), 0.5)
    assert keep is None and n == 400
    mw = _mask(32, 34, box=(4, 28, 6, 28))
    for frac in (0.0, 0.3, 0.6, 0.9):
        keep, _, n = thinning.thin_tokens(mw, 60, torch.Generator().manual_seed(0), frac, avoid=(1024, 1100))
        assert keep is None or not 1024 < n + 60 <= 1100


def test_keep_share():
    assert thinning.keep_share(None) is None and thinning.keep_share(1.0) is None and thinning.keep_share("x") is None
    assert thinning.keep_share(0.25) == 0.25


def test_h3_keeping_every_token_is_the_ordinary_forward():
    from fizgig.minimax.model import patchify_video
    dit = _tiny_h3()
    x = torch.randn(1, 24, 1, 8, 6)
    txt = torch.randn(1, 5, 24)
    with torch.no_grad():
        full = dit(x, torch.tensor([0.4]), txt)
        rows = dit(x, torch.tensor([0.4]), txt, token_keep=torch.arange(12))
    assert rows.shape == (12, 96)
    assert torch.allclose(patchify_video(full, (1, 2, 2)), rows, atol=1e-5)


def test_h3_kept_tokens_keep_their_positions():
    dit = _tiny_h3()
    x = torch.randn(1, 24, 1, 8, 6)
    x[..., 0:2, 0:2] = x[..., 6:8, 4:6]                          # the same content at token 0 and token 11
    txt = torch.randn(1, 5, 24)
    with torch.no_grad():
        a = dit(x, torch.tensor([0.4]), txt, token_keep=torch.tensor([0]))
        b = dit(x, torch.tensor([0.4]), txt, token_keep=torch.tensor([11]))
    assert not torch.allclose(a, b)                              # RoPE gathered with the token, not renumbered


def test_h3_image_thinned_loss_is_the_masked_loss_when_all_kept(monkeypatch):
    from fizgig.minimax_image import driver as D
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    dit = _tiny_h3()
    drv = get_family("minimax_image").load_driver()
    lat = torch.randn(1, 24, 8, 6)
    cond = {"hidden_states": torch.randn(1, 5, 24)}
    mask = torch.full((1, 1, 8, 6), 0.1)
    mask[..., 2:6, 1:5] = 1.0
    with torch.no_grad():
        off, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    drv.background_kept = 0.25
    monkeypatch.setattr(thinning, "thin_tokens", lambda mw, *a, **k: (torch.arange(mw[0].numel()), 0.5,
                                                                         mw[0].numel()))
    with torch.no_grad():
        on, _ = drv.training_loss(dit, lat, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    assert torch.allclose(off, on, rtol=1e-5), (float(off), float(on))


def test_h3_image_thinned_loss_runs_on_fewer_tokens(monkeypatch):
    from fizgig.minimax_image import driver as D
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    monkeypatch.setattr(thinning, "ROUND", 4)
    dit = _tiny_h3()
    drv = get_family("minimax_image").load_driver()
    drv.background_kept = 0.25
    lat = torch.randn(1, 24, 16, 16)
    mask = torch.full((1, 1, 16, 16), 0.1)
    mask[..., 6:10, 6:10] = 1.0
    seen = []
    real = thinning.thin_tokens
    monkeypatch.setattr(thinning, "thin_tokens", lambda *a, **k: seen.append(real(*a, round_to=4)) or seen[-1])
    loss, _ = drv.training_loss(dit, lat, {"hidden_states": torch.randn(1, 4, 24)}, torch.Generator().manual_seed(0),
                                loss_mask=mask)
    assert torch.isfinite(loss) and seen[0][0] is not None and seen[0][2] < 64


def test_off_by_default_and_flag_only_with_masks():
    desc = get_family("minimax_image")
    assert desc.background_thinning and desc.masked_training
    assert form.DEFAULTS["BACKGROUND_KEPT"].startswith("Auto") and launch.BACKGROUND_KEPT[0].startswith("Auto")
    assert launch.background_kept(desc, {"MASKED_TRAINING": True, "image_folder": ""}) == "auto"
    st = {"MASKED_TRAINING": True, "BACKGROUND_KEPT": "To a quarter (fastest)", "image_folder": ""}
    assert launch.background_kept(desc, st) == "0.25"
    assert launch.background_kept(desc, {**st, "BACKGROUND_KEPT": "To half"}) == "0.5"
    assert launch.background_kept(desc, {**st, "BACKGROUND_KEPT": "Off (send all of it)"}) == "1"
    assert launch.background_kept(desc, {**st, "MASKED_TRAINING": False}) == "1"
    assert launch.background_kept(get_family("sdxl"), st) == "1"               # a family that doesn't offer it


def test_trainer_wiring():
    src = (Path(__file__).resolve().parents[1] / "src" / "fizgig" / "families" / "train.py").read_text(encoding="utf-8")
    assert 'p.add_argument("--background_kept", default="1"' in src and "background_kept=a.background_kept" in src
    assert "driver.background_kept = bg_kept" in src and 'md["ss_background_kept"]' in src
    from fizgig.utils import gpu_backend as g
    assert g.background_kept("auto", "minimax_image", arch="") == 1.0             # NVIDIA: all until measured
    assert g.background_kept("0.25", "minimax_image") == 0.25 and g.background_kept("2", "x") == 1.0


def test_small_pictures_round_finely_enough_to_thin():
    # H3 Image at 0.25 MP: ~240 tokens and a 40-60 token caption - a 64 step rounded every token back in
    mw = torch.full((1, 17, 14), 0.1)
    mw[0, 3:14, 4:10] = 1.0
    keep, _, n = thinning.thin_tokens(mw, 47, torch.Generator().manual_seed(0), 0.25)
    assert keep is not None and n < 238 and (n + 47) % thinning.ROUND_SMALL == 0
    big = _mask()                                                   # 1600 tokens: the 64 step, as MOSS measured
    keep, _, n = thinning.thin_tokens(big, 40, torch.Generator().manual_seed(0), 0.25)
    assert (n + 40) % thinning.ROUND == 0
