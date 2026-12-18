"""Keeping SenseNova U1.6's int8 ConvRot codes resident must be the same function as decoding them.

The published file stores its Linears and its token embedding as int8 codes in the rotated basis with
one fp32 scale per output row. Decoding them to bf16 cost 17.45 GiB and then the shared INT8 precision
re-quantised the decode with a fresh absmax, 0.90-8.62% away from the file's own codes. The resident
path folds the Hadamard onto the activation instead (it is symmetric and orthogonal, so
(x R)(W_rot)^T = x W^T) and leaves the embedding as a scaled row gather, because a gather has no
matmul to fold into. These checks prove the identity and the placement on tiny tensors; the 8.75 GiB
figure itself is arithmetic on the real file, not something a check may allocate.
"""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from fizgig.families.quant import _quantize_one  # noqa: E402
from fizgig.families.registry import get  # noqa: E402
from fizgig.minimax.convrot import (ConvRotInt8Linear, dequantize_int8_convrot,  # noqa: E402
                                    quantize_int8_convrot)
from fizgig.sensenova import loader, text_model  # noqa: E402
from fizgig.sensenova.driver import fill_understanding  # noqa: E402
from fizgig.sensenova.int8_resident import ConvRotInt8Embedding, keep_convrot  # noqa: E402

WIDTH, ROT = 32, 16          # regular_hadamard needs a power of 4, and 16 divides the tiny width


def _conf(rot=ROT):
    return {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": rot}


def _encode(module_prefix: str, w: torch.Tensor, rot=ROT):
    """The three entries a ConvRot Linear or embedding has in the published file."""
    q, s = quantize_int8_convrot(w, rot=rot)
    marker = torch.tensor(list(json.dumps(_conf(rot)).encode()), dtype=torch.uint8)
    return {f"{module_prefix}.weight": q, f"{module_prefix}.weight_scale": s,
            f"{module_prefix}.comfy_quant": marker}


def _tiny_branch():
    saved = text_model.PAD_TOKEN_ID
    text_model.PAD_TOKEN_ID = 3
    try:
        torch.manual_seed(0)
        return text_model.SenseNovaUnderstandingModel(vocab_size=96, hidden_size=WIDTH,
                                                     intermediate_size=2 * WIDTH, num_layers=2)
    finally:
        text_model.PAD_TOKEN_ID = saved


def _save(tmp_path, name, tensors):
    path = os.path.join(str(tmp_path), name)
    save_file(tensors, path)
    return path


def _state_dict(shapes):
    """A branch as the published file holds it: ConvRot codes for the token table and for every
    projection, dense bf16 for the rest. Seeded inside, because no check may depend on the draw."""
    torch.manual_seed(0)
    d = {}
    for name, shape in shapes.items():
        w = torch.randn(*shape, dtype=torch.float32)
        if name.endswith("embed_tokens.weight") or name.endswith((
                "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                "gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            assert shape[-1] % ROT == 0
            d.update(_encode(name[: -len(".weight")], w))
        else:
            d[name] = w.to(torch.bfloat16)
    return d


def test_fill_understanding_keeps_the_codes_in_place(tmp_path):
    """A resident fill places the whole branch with no meta left and no decoded bf16 weight arrays."""
    branch = _tiny_branch()
    shapes = {n: tuple(p.shape) for n, p in branch.named_parameters()}

    assert fill_understanding(branch, _save(tmp_path, "resident.safetensors", _state_dict(shapes)),
                              int8_resident=True) == len(shapes)
    assert not any(p.is_meta for _, p in branch.named_parameters())
    assert not any(p.requires_grad for _, p in branch.named_parameters())
    assert isinstance(branch.get_submodule("language_model.model.embed_tokens"), ConvRotInt8Embedding)
    linears = [m for m in branch.modules() if isinstance(m, ConvRotInt8Linear)]
    assert len(linears) == 14                      # 7 in each of the two blocks
    assert all(m.qdata.dtype == torch.int8 and m.wscale.dtype == torch.float32 for m in linears)
    # The weights that moved out of `named_parameters` are the ones no longer held as bf16 arrays.
    assert sum(p.numel() for _, p in branch.named_parameters()) < sum(
        math.prod(s) for s in shapes.values()) // 2


def test_resident_branch_produces_the_same_prefix_as_the_dense_decode(tmp_path):
    """The conditioning the cache writes is the same stream whether codes stay resident or decode."""
    shapes = {n: tuple(p.shape) for n, p in _tiny_branch().named_parameters()}
    path = _save(tmp_path, "both.safetensors", _state_dict(shapes))

    dense, resident = _tiny_branch(), _tiny_branch()
    fill_understanding(dense, path)
    fill_understanding(resident, path, int8_resident=True)
    for branch in (dense, resident):
        branch.eval().requires_grad_(False)
    torch.manual_seed(3)
    ids = torch.randint(0, 90, (1, 6))
    dk, dv, dt = dense.preprocess_prefix(ids)
    rk, rv, rt = resident.preprocess_prefix(ids)
    assert torch.equal(dt, rt)
    for want, got in ((dk, rk), (dv, rv)):
        assert len(want) == len(got)
        for a, b in zip(want, got):
            assert (a.float() - b.float()).norm() / a.float().norm() < 0.04


def test_convrot_linear_rotates_the_activation_not_the_weight():
    """The stored codes under a rotation of x are the true weight applied to x."""
    torch.manual_seed(1)
    w = torch.randn(8, WIDTH, dtype=torch.float32)
    q, s = quantize_int8_convrot(w, rot=ROT)
    line = keep_convrot(nn.Linear(WIDTH, 8, bias=False), q, s, _conf(), torch.bfloat16)
    assert line is not None
    dense = dequantize_int8_convrot(q, s, _conf(), out_dtype=torch.bfloat16)
    assert torch.equal(line.weight, dense)

    x = torch.randn(5, WIDTH).to(torch.bfloat16)
    got, want = line(x).float(), F.linear(x, dense).float()
    assert (got - want).norm() / want.norm() < 0.02
    # Without the rotation the comparison above is off by tens of percent, not by rounding.
    unrotated = (q.float() * s.reshape(-1, 1)).to(torch.bfloat16)
    wrong = F.linear(x, unrotated).float()
    assert (got - wrong).norm() / want.norm() > 0.3


def test_convrot_embedding_is_a_scaled_row_gather():
    """Gathering out of the codes gives the row the dense decode would have placed."""
    torch.manual_seed(2)
    table = torch.randn(96, WIDTH, dtype=torch.float32)
    q, s = quantize_int8_convrot(table, rot=ROT)
    emb = keep_convrot(nn.Embedding(96, WIDTH), q, s, _conf(), torch.bfloat16)
    dense = dequantize_int8_convrot(q, s, _conf(), out_dtype=torch.bfloat16)
    assert torch.equal(emb.weight, dense)          # the on-demand decode is the table the fill places
    ids = torch.tensor([[3, 7, 11], [5, 1, 95]])
    assert torch.equal(emb(ids), dense[ids])
    assert emb.qdata.dtype == torch.int8 and emb.wscale.dtype == torch.float32


def test_fill_dit_keeps_convrot_codes(tmp_path):
    """The generation side uses the same placement as the branch: one raw name, one resident Linear."""
    torch.manual_seed(4)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(WIDTH, 8, bias=False)

    class _TinyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Block()])

    with torch.device("meta"):
        dit = _TinyDiT()
    w = torch.randn(8, WIDTH, dtype=torch.float32)
    raw = "language_model.model.layers.0.self_attn.q_proj_mot_gen"
    d = _encode(raw, w)
    assert loader.fill_dit(dit, _save(tmp_path, "dit.safetensors", d), int8_resident=True) == 1
    line = dit.layers[0].self_attn.q_proj
    assert isinstance(line, ConvRotInt8Linear)
    assert torch.equal(line.weight, dequantize_int8_convrot(
        d[raw + ".weight"], d[raw + ".weight_scale"], _conf(), out_dtype=torch.bfloat16))


def test_a_swapped_request_keeps_the_files_own_codes():
    """A 4-bit base takes the shared decode-then-quantise path; a swapped int8 one does not — the
    mover streams the file's own codes (`krea2/offloading.py:LoRAStreamOffloader._swap_entry`), so
    the resident form and a swap are no longer mutually exclusive. The decoded fallback still
    quantises."""
    torch.manual_seed(5)
    driver = get("sensenova_u16").load_driver()
    assert driver.load_planned("no-such-file.safetensors", "cpu", "nf4", 0) is None
    # The swapped request is no longer short-circuited to the shared path: it reaches the loader,
    # which wants a file — so it is refused no more, and the resident build is the one it takes.
    with pytest.raises(FileNotFoundError):
        driver.load_planned("no-such-file.safetensors", "cpu", "int8", 2)
    plain = nn.Linear(WIDTH, 8, bias=False)
    _quantize_one(plain, driver, "int8", "cpu")
    assert plain._is_int8 is True
