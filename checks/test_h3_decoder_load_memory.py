"""H3's clip decoder is filled straight from its file. It was first made at full size in fp32 (9 GB of random numbers in
system RAM), then cast and overwritten."""
import json

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fizgig.minimax import convrot, vae


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)
        self.scale = nn.Parameter(torch.empty(8))
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("table", torch.arange(4, dtype=torch.float32) / 3, persistent=False)


@pytest.fixture
def made(monkeypatch):
    """The devices the decoder's Linears were filled with random numbers on."""
    seen = []
    real = nn.init.kaiming_uniform_
    monkeypatch.setattr(nn.init, "kaiming_uniform_", lambda t, *a, **k: (seen.append(t.device.type), real(t, *a, **k))[1])
    monkeypatch.setattr(vae, "MiniMaxH3VideoVAEDecoder", Tiny)
    return seen


def _file(path, int8=False):
    sd = {k: torch.randn(s, dtype=torch.float16) for k, s in
          (("a.weight", (8, 8)), ("a.bias", (8,)), ("b.weight", (8, 8)), ("b.bias", (8,)), ("scale", (8,)), ("mean", (3,)))}
    if int8:
        conf = json.dumps({"format": "int8_tensorwise"}).encode()
        sd["b.weight"] = torch.randint(-127, 127, (8, 8), dtype=torch.int8)
        sd["b.weight_scale"] = torch.rand(8, 1) + 0.1
        sd["b.comfy_quant"] = torch.tensor(list(conf), dtype=torch.uint8)
    sd["encoder.weight"] = torch.zeros(2)                     # the file's other half stays on disk
    save_file(sd, str(path))
    return sd


def _all_real(dec):
    return not any(t.is_meta for t in [*dec.parameters(), *dec.buffers()])


def test_the_weights_come_from_the_file_and_are_never_made_first(tmp_path, made):
    sd = _file(tmp_path / "v.safetensors")
    dec = vae.load_video_decoder(str(tmp_path / "v.safetensors"))
    assert made and set(made) == {"meta"}
    assert _all_real(dec) and not dec.training and not any(p.requires_grad for p in dec.parameters())
    for k, v in dec.state_dict().items():
        assert v.dtype == torch.float16 and torch.equal(v, sd[k]), k
    assert torch.equal(dec.table, (torch.arange(4, dtype=torch.float32) / 3).half())     # a table it computes itself


@pytest.mark.parametrize("gemm", [False, True])
def test_the_int8_file_loads_dense_and_as_int8(tmp_path, made, monkeypatch, gemm):
    sd = _file(tmp_path / "v.safetensors", int8=True)
    monkeypatch.setattr(vae, "int8_gemm_usable", lambda: gemm)
    dec = vae.load_video_decoder(str(tmp_path / "v.safetensors"))
    assert set(made) <= {"meta", "cpu"} and _all_real(dec)
    assert torch.equal(dec.a.weight, sd["a.weight"]) and torch.equal(dec.b.bias, sd["b.bias"])
    if gemm:
        assert torch.equal(dec.b.qdata, sd["b.weight"]) and dec.b.wscale.dtype == torch.float32
    else:
        want = convrot.dequantize_int8_convrot(sd["b.weight"], sd["b.weight_scale"], {"format": "int8_tensorwise"}, torch.float16)
        assert torch.equal(dec.b.weight, want)
