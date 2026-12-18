"""The published U1.6 INT8 file, read as published: header arithmetic, one block's ConvRot decode, and the
failures a file can carry.

`sensenova_u1.6_8b_mot_int8_convrot.safetensors` (17,628,895,236 B, 2296 tensor names) is the whole
Mixture-of-Transformers model in one file: 1151 generation-side names — the DiT `model.py` builds — and 1145
understanding-side ones. Of the generation side, 294 weights are int8 ConvRot (each a `<module>.weight` of
int8 codes beside a `<module>.weight_scale` of [out, 1] float32 and a `<module>.comfy_quant` marker of its
JSON config), 269 are dense bf16, and the 563 together are the DiT's 8,166,871,744 parameters —
16,333,743,488 bytes, 16.33 GB, once decoded. That decoded number is what the driver reports as `dit_gb`; the
file itself is 17.63 GB of codes, scales and markers, and the base `FamilyDriver.dit_gb` would report that.

No check here loads the model — the decoded weights of the whole file are ~35 GB, and the DiT's share is
16.33 GB — so the real-file half reads the header (590 marker payloads, 108 bytes at most each, and no weight
byte, which `test_the_index_reads_markers_only` pins by intercepting every tensor read) and one block at a
time. The synthetic half builds its own one-block int8 files in a temp dir and runs anywhere. It is the
mechanism under test either way: `loader.decode_tensors` calls the same
`fizgig.minimax.convrot.dequantize_int8_convrot` the rest of the repo decodes ConvRot with, so the values have
to be identical, not merely close.

The real-file half reads the box's model library — `$FIZGIG_U16_INT8`, default
`/four/models/diffusion_models/sensenova_u1.6_8b_mot_int8_convrot.safetensors` — and skips where the file is
not present, the way the simulated card's checks do (checks/AGENTS.md: header reads, skip cleanly where the
artifact isn't there). On this box it is present, and the numbers below are the ones the pull request records.
"""
import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen  # noqa: E402
from fizgig.minimax.convrot import dequantize_int8_convrot  # noqa: E402
from fizgig.sensenova import branches, loader  # noqa: E402
from fizgig.sensenova.model import SenseNovaGenTransformer2DModel as M  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FILE = os.environ.get("FIZGIG_U16_INT8",
                      "/four/models/diffusion_models/sensenova_u1.6_8b_mot_int8_convrot.safetensors")
# Every raw name in the released header, one per line, so the name universe is available without
# opening the file.
ALL_NAMES = [n for n in (REPO / "checks/sensenova_u16_dit_names.txt").read_text().splitlines() if n]
UND_NAMES = {n for n in ALL_NAMES if branches.key_branch(n) == "understanding"}

CONF = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
FPMM_CONF = dict(CONF, full_precision_matrix_mult=True)
Q_PROJ = "language_model.model.layers.0.self_attn.q_proj_mot_gen"
DOWN = "language_model.model.layers.0.mlp_mot_gen.down_proj"
EMBEDDING = "language_model.model.embed_tokens.weight"

needs_file = pytest.mark.skipif(not os.path.exists(FILE), reason=(
    "the released U1.6 INT8 file (17.6 GB, Comfy-Org's, never in the repo) is read from the box's model "
    "library: $FIZGIG_U16_INT8, default /four/models/diffusion_models/"
    "sensenova_u1.6_8b_mot_int8_convrot.safetensors. The synthetic half of this check runs everywhere."))


def _convrot_tensors(module, out, inn, conf, seed, with_scale=True, with_marker=True):
    """The vendor's three names for one quantised weight, with seeded codes so nothing here is nondeterministic."""
    g = torch.Generator().manual_seed(seed)
    tensors = {f"{module}.weight": torch.randint(-128, 127, (out, inn), generator=g, dtype=torch.int8)}
    if with_scale:
        tensors[f"{module}.weight_scale"] = torch.rand((out, 1), generator=g) * 0.01 + 1e-4
    if with_marker:
        tensors[f"{module}.comfy_quant"] = torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
    return tensors


def _write(tmp_path, tensors, name="u16_synthetic_int8.safetensors"):
    path = tmp_path / name
    save_file(tensors, str(path))
    return str(path)


# --- the decode, on synthetic files (runs everywhere) -----------------------------------------------------

def test_the_decode_is_convrot_applied_the_same_way(tmp_path):
    """Every int8 weight this loader returns is `dequantize_int8_convrot` on the same codes, scale and config:
    identical bits, not merely close values. Dense weights pass through in the compute dtype."""
    shapes = {Q_PROJ: (4096, 4096), DOWN: (4096, 12288),
              "language_model.model.layers.7.self_attn.k_proj_mot_gen": (1024, 4096)}
    tensors = {}
    for i, (module, (out, inn)) in enumerate(shapes.items()):
        tensors.update(_convrot_tensors(module, out, inn, CONF, seed=i))
    tensors["fm_modules.timestep_embedder.mlp.0.weight"] = torch.zeros((4096, 256), dtype=torch.bfloat16)
    path = _write(tmp_path, tensors)

    got = loader.decode_tensors(path, [f"{m}.weight" for m in shapes] +
                                ["fm_modules.timestep_embedder.mlp.0.weight"])
    with MemoryEfficientSafeOpen(path) as f:
        for module, (out, inn) in shapes.items():
            want = dequantize_int8_convrot(f.get_tensor(f"{module}.weight"),
                                           f.get_tensor(f"{module}.weight_scale"), CONF,
                                           out_dtype=torch.bfloat16)
            assert got[f"{module}.weight"].shape == want.shape == (out, inn)
            assert got[f"{module}.weight"].dtype == torch.bfloat16
            assert torch.equal(got[f"{module}.weight"], want)
        dense = "fm_modules.timestep_embedder.mlp.0.weight"
        assert torch.equal(got[dense], f.get_tensor(dense, dtype=torch.bfloat16))


def test_the_row_chunked_decode_is_the_direct_decode():
    """The row-chunked path — the one a 151936 x 4096 embedding takes — is bit-identical to decoding the whole
    tensor at once, for a chunk size that divides the rows and one that doesn't."""
    g = torch.Generator().manual_seed(9)
    codes = torch.randint(-128, 127, (8192, 4096), generator=g, dtype=torch.int8)
    scale = torch.rand((8192, 1), generator=g) * 0.01 + 1e-4
    direct = dequantize_int8_convrot(codes, scale, CONF, out_dtype=torch.bfloat16)
    assert torch.equal(loader.decode_int8(codes, scale, CONF, rows=1024), direct)
    assert torch.equal(loader.decode_int8(codes, scale, CONF, rows=3000), direct)
    assert torch.equal(loader.decode_int8(codes, scale, CONF), direct)       # under the trigger: direct


def test_the_chunk_trigger_sits_between_the_dit_and_the_embedding():
    """2^26 elements: above the DiT's largest weight (the MLP's gate/up/down at 12288 x 4096) and below the
    151936 x 4096 embedding, so the DiT decodes directly and a future text-side load chunks. Arithmetic on the
    published shapes, not a measurement."""
    assert loader.CHUNK_TRIGGER_ELEMS > 12288 * 4096
    assert loader.CHUNK_TRIGGER_ELEMS < 151936 * 4096
    assert 151936 * 4096 * 4 == 2_489_319_424                                 # the fp32 copy chunking avoids


def test_a_weight_with_no_scale_entry_raises(tmp_path):
    """A name in the header whose scale companion is missing fails at the index, before any weight is read —
    it does not pass through as a weight with no scale."""
    path = _write(tmp_path, _convrot_tensors(Q_PROJ, 4096, 4096, CONF, seed=1, with_scale=False))
    with pytest.raises(ValueError, match=r"no .*\.weight_scale beside it"):
        loader.generation_tensors(path)
    with pytest.raises(ValueError, match=r"no .*\.weight_scale beside it"):
        loader.decode_tensors(path, [f"{Q_PROJ}.weight"])
    with pytest.raises(ValueError, match=r"no .*\.comfy_quant beside it"):
        loader.generation_tensors(_write(tmp_path, _convrot_tensors(Q_PROJ, 4096, 4096, CONF, seed=1,
                                                                    with_marker=False),
                                         name="u16_no_marker.safetensors"))


@pytest.mark.parametrize("blob", [b'{"format": "int8_tensorwi', b"[1, 2, 3]", b"convrot", b""],
                         ids=["truncated", "not-an-object", "not-json", "empty"])
def test_a_malformed_marker_raises(tmp_path, blob):
    """A `.comfy_quant` that is not a JSON object raises ValueError — `json.JSONDecodeError` for broken
    syntax, the loader's own message for a JSON value that isn't an object. Never a silent `{}` config."""
    tensors = _convrot_tensors(Q_PROJ, 4096, 4096, CONF, seed=2)
    tensors[f"{Q_PROJ}.comfy_quant"] = torch.tensor(list(blob), dtype=torch.uint8)
    with pytest.raises(ValueError):
        loader.generation_tensors(_write(tmp_path, tensors))


def test_a_malformed_understanding_side_marker_raises_too(tmp_path):
    """The file's one `full_precision_matrix_mult` payload is understanding-side, so the index parses markers
    from both branches to know which names carry it. A broken marker on the other side means the flag set
    can't be known, and guessing at it is how the wrong expert's weights reach the DiT."""
    other = "language_model.model.layers.0.mlp.down_proj"
    tensors = _convrot_tensors(Q_PROJ, 4096, 4096, CONF, seed=7)
    tensors.update(_convrot_tensors(other, 4096, 4096, CONF, seed=8))
    tensors[f"{other}.comfy_quant"] = torch.tensor(list(b'{"format": "int8'), dtype=torch.uint8)
    with pytest.raises(ValueError):
        loader.generation_tensors(_write(tmp_path, tensors))


@pytest.mark.parametrize("companion", ["comfy_quant", "weight_scale"])
def test_a_quantisation_companion_beside_a_dense_weight_raises(tmp_path, companion):
    """Only int8 storage is decoded. A marker or a scale beside a bf16 weight means a quantisation this port
    doesn't have (Comfy-Org also ships fp8_scaled builds, marked the same way), and loading the weight dense
    would land every value at the wrong scale — silently. Refused instead of guessed at."""
    tensors = {f"{Q_PROJ}.weight": torch.zeros((4096, 4096), dtype=torch.bfloat16),
               f"{Q_PROJ}.{companion}": (torch.tensor(list(json.dumps(CONF).encode()), dtype=torch.uint8)
                                         if companion == "comfy_quant"
                                         else torch.zeros((4096, 1), dtype=torch.float32))}
    with pytest.raises(ValueError, match="sits beside a BF16 weight"):
        loader.generation_tensors(_write(tmp_path, tensors))


def test_a_file_with_no_fpmm_marker_yields_an_empty_name_set(tmp_path):
    """No `full_precision_matrix_mult` anywhere: the index walks every marker without raising, and no
    weight carries the flag."""
    path = _write(tmp_path, _convrot_tensors("language_model.model.layers.0.self_attn.v_proj_mot_gen",
                                             1024, 4096, CONF, seed=3))
    assert not any(e.full_precision_matrix_mult for e in loader.generation_tensors(path).values())


def test_a_full_precision_matrix_mult_weight_is_honoured(tmp_path):
    """The flag is a per-module instruction to dequantise for the multiply in the compute dtype, which is what
    the house decoder already returns: the weight carries the flag and decodes to the same dense bf16."""
    path = _write(tmp_path, _convrot_tensors(DOWN, 4096, 12288, FPMM_CONF, seed=4))
    entry = loader.generation_tensors(path)[branches.dit_name(f"{DOWN}.weight")]
    assert entry.full_precision_matrix_mult is True
    got = loader.decode_tensors(path, [f"{DOWN}.weight"])[f"{DOWN}.weight"]
    with MemoryEfficientSafeOpen(path) as f:
        want = dequantize_int8_convrot(f.get_tensor(f"{DOWN}.weight"), f.get_tensor(f"{DOWN}.weight_scale"),
                                       FPMM_CONF, out_dtype=torch.bfloat16)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)


def test_understanding_side_names_are_rejected(tmp_path):
    """The two experts are the same shape, so binding an understanding-side weight where the DiT expects its
    `_mot_gen` twin is silent — and the run finishes with a wrong picture. Names the branch rule puts on the
    other side, and the decode's own companions, raise instead."""
    path = _write(tmp_path, _convrot_tensors(Q_PROJ, 4096, 4096, CONF, seed=5))
    assert {t.raw for t in loader.generation_tensors(path).values()} == {f"{Q_PROJ}.weight"}
    for name in (EMBEDDING,                                        # the 1.5 GB embedding
                 "language_model.model.layers.0.mlp.down_proj.weight",   # the released file's fpmm module
                 "language_model.lm_head.weight",
                 "vision_model.blocks.0.attn.q_proj.weight",
                 f"{Q_PROJ}.comfy_quant", f"{Q_PROJ}.weight_scale",
                 "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight_scale_scale"):
        with pytest.raises(ValueError, match="is not one of the"):
            loader.decode_tensors(path, [name])
    with torch.device("meta"):
        dit = M()                                    # never off-meta: that is 16.33 GB of parameters
    with pytest.raises(ValueError, match="are not generation-side weights"):
        loader.fill_dit(dit, path, [EMBEDDING])


def test_the_architecture_is_8_166_871_744_parameters():
    """The DiT's own parameter count, on the meta device — no allocation. The number the decoded size is
    derived from, so it is measured off a built tree rather than taken from anywhere."""
    with torch.device("meta"):
        dit = M()
    assert sum(p.numel() for p in dit.parameters()) == 8_166_871_744


# --- the released file (header only, plus one block) ------------------------------------------------------

@needs_file
def test_the_header_is_the_released_surface():
    index = loader.generation_tensors(FILE)
    assert len(index) == 563
    assert sum(e.dtype == "I8" for e in index.values()) == 294
    assert sum(e.dtype == "BF16" for e in index.values()) == 269
    assert max(math.prod(e.shape) for e in index.values()) == 12288 * 4096
    for e in index.values():
        if e.dtype == "I8":
            assert e.scale == e.raw[: -len(".weight")] + ".weight_scale"
            assert e.quant == CONF
        else:
            assert e.scale is None and e.quant is None
        assert e.full_precision_matrix_mult is False
    with torch.device("meta"):
        dit = M()
    assert set(index) == {n for n, _ in dit.named_parameters()}


@needs_file
def test_no_understanding_side_name_is_in_the_released_index():
    assert len(UND_NAMES) == 1145
    raws = {t.raw for t in loader.generation_tensors(FILE).values()}
    assert len(raws) == 563
    assert not raws & UND_NAMES
    assert all(branches.key_branch(n) == "generation" for n in raws)
    assert EMBEDDING in UND_NAMES                       # the 1.5 GB embedding is not this loader's to read


@needs_file
def test_the_one_full_precision_matrix_mult_payload_is_understanding_side():
    """The file's single 108-byte marker — the only place the flag is written down, since the safetensors
    header carries no metadata — is on `language_model.model.layers.0.mlp.down_proj`, which the branch rule
    puts on the understanding side. The generation branch's fpmm set is therefore empty, and the loader
    decodes the weight it marks exactly as it decodes every other int8 weight."""
    payload = "language_model.model.layers.0.mlp.down_proj"
    assert branches.key_branch(payload) == "understanding"
    assert not any(e.full_precision_matrix_mult for e in loader.generation_tensors(FILE).values())
    with MemoryEfficientSafeOpen(FILE) as f:
        marker = f.get_tensor("language_model.model.layers.0.mlp.down_proj.comfy_quant")
    assert marker.shape == (108,)
    assert json.loads(bytes(marker.cpu().numpy().tobytes()))["full_precision_matrix_mult"] is True


@needs_file
def test_the_index_reads_markers_only(monkeypatch):
    """`generation_tensors` is a header read: every tensor it asks the reader for is a `.comfy_quant` marker.
    Intercept the only path to tensor bytes, so "no other tensor data is loaded" is an assertion rather than
    a claim — the released file's 590 markers, 72 or 108 bytes each, and no weight."""
    seen = []
    real = MemoryEfficientSafeOpen.get_tensor

    def spy(self, key, device=None, dtype=None):
        seen.append(key)
        return real(self, key, device=device, dtype=dtype)

    monkeypatch.setattr(MemoryEfficientSafeOpen, "get_tensor", spy)
    assert len(loader.generation_tensors(FILE)) == 563
    assert len(seen) == 590
    assert all(k.endswith(".comfy_quant") for k in seen)


@needs_file
def test_one_block_dequantises_bit_identically_with_convrot():
    """Block 0 of the released file, through the loader and through `fizgig.minimax.convrot` applied the same
    way: identical bits on all 7 int8 linears, and the 6 dense norms passed through unchanged."""
    index = loader.generation_tensors(FILE)
    block = {d: e for d, e in index.items() if d.startswith("layers.0.")}
    assert len(block) == 13 and sum(e.dtype == "I8" for e in block.values()) == 7
    got = loader.decode_tensors(FILE, [e.raw for e in block.values()])
    with MemoryEfficientSafeOpen(FILE) as f:
        for name, e in block.items():
            if e.quant is None:
                want = f.get_tensor(e.raw, dtype=torch.bfloat16)
            else:
                want = dequantize_int8_convrot(f.get_tensor(e.raw), f.get_tensor(e.scale), e.quant,
                                               out_dtype=torch.bfloat16)
            assert got[e.raw].dtype == torch.bfloat16
            assert torch.equal(got[e.raw], want), name


@needs_file
def test_the_block_lands_on_the_names_the_module_has():
    """Filling is by the name `branches.dit_name` produced and nothing else: block 12 of the released file
    onto a meta-built module, with no parameter added, the other 550 left exactly as they were, and every
    placed tensor bit-identical to the decode."""
    index = loader.generation_tensors(FILE)
    block = {d: e for d, e in index.items() if d.startswith("layers.12.")}
    assert len(block) == 13
    with torch.device("meta"):
        dit = M()
    before = {n for n, _ in dit.named_parameters()}
    assert loader.fill_dit(dit, FILE, [e.raw for e in block.values()]) == len(block)
    assert {n for n, _ in dit.named_parameters()} == before
    assert sum(1 for _, p in dit.named_parameters() if p.is_meta) == 563 - len(block)
    decoded = loader.decode_tensors(FILE, [e.raw for e in block.values()])
    for name, e in block.items():
        parent, _, leaf = name.rpartition(".")
        placed = getattr(dit.get_submodule(parent), leaf)
        assert isinstance(placed, torch.nn.Parameter) and not placed.requires_grad
        assert torch.equal(placed, decoded[e.raw]), name


@needs_file
def test_the_decoded_size_is_the_header_arithmetic():
    """What the driver reports as `dit_gb`: sum(numel) x 2 over the header's shapes — 16,333,743,488 bytes,
    16.33 GB — for the 17.63 GB file whose int8 codes hold the same 8,166,871,744 parameters. Arithmetic, and
    the same number as the module's own parameter list."""
    size = loader.decoded_size_bytes(FILE)
    assert size == 16_333_743_488
    assert round(size / 1e9, 2) == 16.33
    with torch.device("meta"):
        dit = M()
    assert size == 2 * sum(p.numel() for p in dit.parameters())
    assert size < os.path.getsize(FILE)
