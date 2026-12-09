"""Ideogram 4.6 (CPU, tiny random weights): the driver's own guarantees, without the model files."""
import torch

from fizgig.families import registry
from fizgig.ideogram46 import sampling as S
from fizgig.ideogram46.driver import Ideogram46Driver
from fizgig.ideogram46.model import Ideogram46Config, Ideogram46DiT

KW = dict(emb_dim=96, num_layers=3, num_heads=2, intermediate_size=128, adanln_dim=32, llm_features_dim=64,
          mrope_section=(8, 8, 8))


def _setup():
    torch.manual_seed(0)
    dit = Ideogram46DiT(Ideogram46Config(**KW)).float().eval()
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.05)
    d = Ideogram46Driver()
    d.description = registry.get("ideogram46")
    return dit, d


def test_block_map_without_a_model():
    d = Ideogram46Driver()
    d.description = registry.get("ideogram46")
    groups = d.block_map()
    assert [len(g.blocks) for g in groups] == [34, 1]
    assert groups[0].blocks[33].modules[0] == "layers.33.attention.qkv"
    assert all(not m.startswith("layers.") for m in groups[1].blocks[0].modules)


def test_latents_round_trip():
    lat = torch.randn(1, 128, 3, 5)
    assert torch.allclose(S.pack(S.unpack(lat)), lat, atol=1e-5)
    tok, grid = S.ref_tokens(torch.randn(128, 4, 6))
    assert tok.shape == (6, 512) and grid == (2, 3)


def test_padded_caption_renders_as_unpadded():
    dit, d = _setup()
    llm = torch.randn(1, 5, 64)
    x = torch.randn(1, 12, 128)
    with torch.no_grad():
        a = d._forward(dit, x, 0.4, {"llm": llm}, 3, 4)
        padded = d.pad_conditioning([{"llm": llm[0]}, {"llm": torch.randn(9, 64)}])[0]
        b = d._forward(dit, x, 0.4, {"llm": padded["llm"][None], "mask": padded["mask"][None]}, 3, 4)
    assert (a - b).abs().max() < 1e-5


def test_batched_loss_is_each_pictures_own():
    dit, d = _setup()
    lat = torch.randn(2, 128, 3, 4)
    conds = [{"llm": torch.randn(1, 5, 64)}, {"llm": torch.randn(1, 8, 64)}]
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        one = [d.training_loss(dit, lat[i:i + 1], conds[i], g)[0] for i in range(2)]
        g = torch.Generator().manual_seed(3)
        loss, info = d.training_loss_batch(dit, lat, d.stack_conds(conds), g)
    assert torch.allclose(info["per"], torch.stack(one), atol=1e-5)
    assert torch.allclose(loss, torch.stack(one).mean(), atol=1e-5)


def test_official_split_qkv_lora_fuses_exactly():
    """The diffusers trainer's LoRA (to_q / to_k / to_v, own alphas) gives the same qkv delta once fused."""
    d = Ideogram46Driver()
    d.description = registry.get("ideogram46")
    torch.manual_seed(1)
    r, dim = 4, 12
    sd, want = {}, []
    for part, alpha in (("to_q", 4.0), ("to_k", 2.0), ("to_v", 8.0)):
        a, b = torch.randn(r, dim), torch.randn(dim, r)
        sd[f"transformer.layers.0.attention.{part}.lora_A.weight"] = a
        sd[f"transformer.layers.0.attention.{part}.lora_B.weight"] = b
        sd[f"transformer.layers.0.attention.{part}.alpha"] = torch.tensor(alpha)
        want.append(b @ a * (alpha / r))
    sd["transformer.layers.0.attention.to_out.0.lora_A.weight"] = torch.randn(r, dim)
    sd["transformer.layers.0.attention.to_out.0.lora_B.weight"] = torch.randn(dim, r)
    out = d.convert_lora_state_dict(sd)
    down = out["lora_unet_layers_0_attention_qkv.lora_down.weight"]
    up = out["lora_unet_layers_0_attention_qkv.lora_up.weight"]
    alpha = float(out["lora_unet_layers_0_attention_qkv.alpha"])
    assert torch.allclose(up @ down * (alpha / down.shape[0]), torch.cat(want), atol=1e-5)
    assert "lora_unet_layers_0_attention_o.lora_down.weight" in out


def test_schedule_runs_noise_to_clean():
    ts = S.schedule(1024, 1024)
    assert len(ts) == 13 and ts[0] < 1e-3 and ts[-1] > 0.999
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_clean_end_share():
    """The official recipe's timesteps (logit-normal mean 1, std 1): about 16% of steps below noise level 0.5."""
    g = torch.Generator().manual_seed(0)
    s = torch.sigmoid(1.0 + torch.randn(100_000, generator=g))
    assert 0.15 < float((s < 0.5).float().mean()) < 0.17
