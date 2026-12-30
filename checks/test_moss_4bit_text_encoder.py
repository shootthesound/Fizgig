"""MOSS-Image reads ComfyUI's 4-bit text encoder file (qwen3.5_9b_w4a8_gptq) without the comfy-kitchen package, which
AMD installs leave out (#485), to exactly the weights the package decodes."""
import json
import sys

import pytest
import torch
from safetensors.torch import save_file

BASE = "model.language_model.layers.0.mlp.up_proj"


def _codes(rows=96, width=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(-128, 128, (rows, width // 2), generator=g, dtype=torch.int8)
    s_rel = (torch.rand(rows, width // 16, generator=g) * 120 + 8).to(torch.float8_e4m3fn)
    s_ch = torch.rand(rows, generator=g) * 1e-3 + 1e-4
    book = torch.sort(torch.rand(16, generator=g) * 2 - 1).values
    return q, s_rel, s_ch, book


def _file(path, q, s_rel, s_ch, book):
    conf = json.dumps({"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}).encode()
    sd = {f"{BASE}.weight": q, f"{BASE}.weight_s_rel": s_rel.view(torch.uint8), f"{BASE}.weight_s_channel": s_ch,
          f"{BASE}.comfy_quant": torch.tensor(list(conf), dtype=torch.uint8)}
    if book is not None:
        sd[f"{BASE}.weight_codebook"] = book
    save_file(sd, str(path))
    return str(path)


def _read(path, dtype):
    from fizgig.moss_image.embedder import read_text_state_dict
    (w,) = read_text_state_dict(path, dtype).values()
    return w


def test_loads_without_comfy_kitchen(tmp_path, monkeypatch):
    for name in [m for m in sys.modules if m.split(".")[0] == "comfy_kitchen"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "comfy_kitchen", None)
    w = _read(_file(tmp_path / "te.safetensors", *_codes()), torch.bfloat16)
    assert w.shape == (96, 512) and w.dtype == torch.bfloat16 and bool(w.any())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_codebook", [True, False])
@pytest.mark.parametrize("rows", [96, 4100])          # 4100: more than one piece of rows
def test_same_weights_as_the_package(tmp_path, dtype, with_codebook, rows):
    ck = pytest.importorskip("comfy_kitchen.backends.eager.w4a8_int8")
    q, s_rel, s_ch, book = _codes(rows)
    book = book if with_codebook else None
    want = ck.dequantize_w4a8_int8_weight(q, s_rel, s_ch, codebook=book, group_size=16, convrot_groupsize=256,
                                          output_dtype=dtype)
    assert torch.equal(_read(_file(tmp_path / "te.safetensors", q, s_rel, s_ch, book), dtype), want)
