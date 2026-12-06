"""The INT8 build of SenseNova U1.6's DiT, read as Comfy-Org publishes it.

``sensenova_u1.6_8b_mot_int8_convrot.safetensors`` (17,628,895,236 B, 2296 tensor names) is one file holding
both experts of the Mixture-of-Transformers model: 1151 generation-side names — the DiT ``model.py`` builds —
and 1145 understanding-side ones. Every quantised weight is a ``<module>.weight`` of int8 storage beside a
``<module>.weight_scale`` of [out, 1] float32 and a ``<module>.comfy_quant`` marker holding its JSON config (72
bytes, or 108 for the single build that also carries ``full_precision_matrix_mult``). The header itself carries
no metadata, so the marker is the only place the rotation and the groupsize are written down: 294 of the
generation weights are int8 ConvRot, 269 are dense bf16, and together the 563 are the DiT's 8,166,871,744
parameters — 16.33 GB once decoded.

Two decisions the rest of the family is built on, and why:

*The reader.* The plan names ``safetensors.safe_open(..., framework="pt")``; the load path here uses
``fizgig.krea2.safetensors_utils.MemoryEfficientSafeOpen`` instead — the reader every other large-model loader
in the repo uses, because ``safe_open``'s mmap tensor slicing hard-crashes (access violation, 0xC0000005) on
Windows when a 48-66 GB file is streamed through it (minimax/loader.py:24-27, minimax/embedder.py:23-28), and
because branches.py's marker reader already opens this file with it. Either way the file is read exactly as published:
no ``comfy.checkpoint_convert.convert_sensenova``, no GGUF, no FP8, no re-export, nothing written to disk. The
header facts this module needs — names, dtypes, shapes — come from the header, and
``checks/test_sensenova_int8_load.py`` pins that no weight byte is read with them.

*Two ways to carry the int8 weights.* ComfyUI's reference keeps the codes and dequantises inside the matmul:
``comfy/ops.py:1374-1379`` reads ``full_precision_matrix_mult`` off the module and dequantises the weight for
the multiply in the compute dtype, so the flag is a per-module instruction about the multiply and nothing more.
The house decoder returns a dense weight first: ``fizgig.minimax.convrot.dequantize_int8_convrot`` undoes the
Hadamard rotation and applies the per-row scale, once, at load. This port does either, and the split is by
caller. The driver's unswapped int8 ``load_planned`` asks for the resident form — the codes stay int8 and the
rotation folds across the matmul on ``minimax/convrot.py:ConvRotInt8Linear``, the module H3 and Qwen Image 2.1
already train against — and every other caller takes the house decode. Dense stays the default for two reasons:
the DiT ``model.py`` builds plain bf16 ``nn.Linear``s, so a resident weight is a substitution the loader
performs (``sensenova/int8_resident.py``) rather than something the module was built to hold; and a swapped run
cannot take the resident form at all, because the classic mover pairs a block by ``weight.data`` and a resident
ConvRot Linear has no weight parameter to pair. A dense weight in the compute dtype is what
``full_precision_matrix_mult`` asks for either way, so honouring it needs no special handling. The two forms
cost different amounts, which is why ``decoded_size_bytes`` exists: 16.33 GB (15.22 GiB) of bf16 decoded against
7.67 GiB of codes resident, on a file of 17.63 GB of codes, scales and markers — and the driver reports the
decoded size as ``dit_gb``.

``embed_tokens`` — the 151936 x 4096 embedding — is ``language_model.model.embed_tokens.weight``, an
understanding-side name, so this loader never reads it. It is still why the decode below is row-chunkable: a
weight that size spikes a full fp32 copy of itself (2.49 GB) plus the rotation's output on top of the 622 MB of
codes, where chunking holds the peak to one chunk's fp32 copy. Nothing on the generation side is close (the
largest, the MLP's gate/up/down at 12288 x 4096, is 50.3 M elements), so the trigger sits above every DiT
weight and below the embedding; the text side (``text_model.py``) decodes the embedding through the
same ``dequantize_int8_convrot`` calls this module does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Union

import torch
import torch.nn as nn

from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen
from fizgig.minimax.convrot import dequantize_int8_convrot, parse_comfy_quant
from fizgig.sensenova import branches
from fizgig.sensenova.int8_resident import keep_convrot
from fizgig.sensenova.model import SenseNovaGenTransformer2DModel

# The vendor's own suffixes: a quantised weight is `<module>.weight` beside `<module>.weight_scale` and
# `<module>.comfy_quant`. All 590 markers in the released file sit on an int8 `<module>.weight` whose scale is
# there too, so all three names are derived from the weight name instead of searched for.
QUANT_SUFFIX = ".comfy_quant"
SCALE_SUFFIX = ".weight_scale"
WEIGHT_SUFFIX = ".weight"

# int8 storage in this build means ConvRot, and the file is read as published, so a marker that says otherwise
# is refused rather than decoded the wrong way. (krea2 defaults a missing marker for ComfyUI's INT8-Fast
# exports; those carry no rotation, and an unrotated U1.6 weight decodes to values that are quietly wrong.)
INT8_FORMAT = "int8_tensorwise"

# A weight with more elements than this is decoded a row-chunk at a time, so nothing holds a full fp32 copy of
# it. 2^26 = 67.1 M elements = 268 MB fp32: above the DiT's largest tensor (50.3 M), below the 151936 x 4096
# embedding (622.4 M). Chunked and direct decodes are bit-identical — the rotation mixes columns within a row
# and the scale is per-row, so no row depends on another.
CHUNK_TRIGGER_ELEMS = 1 << 26
CHUNK_ROWS = 8192


@dataclass(frozen=True)
class GenerationTensor:
    """One generation-side weight as the published file holds it — header facts only, nothing read off disk."""
    raw: str
    dit: str
    dtype: str
    shape: tuple[int, ...]
    scale: Optional[str]
    quant: Optional[dict[str, object]]
    full_precision_matrix_mult: bool


def generation_tensors(path: str) -> dict[str, GenerationTensor]:
    """The file's generation-side weights, keyed by the name the DiT module holds them under.

    Header only: the tensor names, their dtypes and shapes, and the bytes of every ``.comfy_quant`` marker in
    the file (72 bytes each on the released build, 108 for the one that also carries
    ``full_precision_matrix_mult``). No weight is read, so this is safe in a process that only wants to know
    what a file is — the identification pass, ``decoded_size_bytes`` and the checks' header assertions all run
    on it. The markers are read because the flag lives there: the released file's single
    ``full_precision_matrix_mult`` payload is on ``language_model.model.layers.0.mlp.down_proj``, an
    understanding-side module, and honouring it means knowing which names carry it.

    Every name the branch rule calls understanding-side is dropped here, and with it the ``.comfy_quant``
    markers and ``.weight_scale`` companions: the scales are consumed by the decode, and a companion reaching
    the DiT as a weight would be a silent extra parameter.

    Raises ValueError for a file this loader can't read honestly: an int8 weight with no marker or no scale, a
    marker that is not a JSON object or not ``int8_tensorwise``, a marker or a scale beside a non-int8 weight,
    an int8 weight that isn't a ``<module>.weight``, or two vendor names mapping onto one DiT parameter. A marker that isn't JSON at all raises
    ``json.JSONDecodeError``, which is a ValueError.
    """
    with MemoryEfficientSafeOpen(path) as f:
        header = f.header
        names = f.keys()
        markers = {n for n in names if n.endswith(QUANT_SUFFIX)}
        # Every marker is parsed exactly once, from its own bytes: 590 reads of at most 108 of them, and no weight.
        confs = {n: _marker(f, n) for n in markers}
        fpmm = {n[: -len(QUANT_SUFFIX)] for n, c in confs.items() if c.get("full_precision_matrix_mult")}
        out: dict[str, GenerationTensor] = {}
        for raw in names:
            if raw in markers or raw.endswith(SCALE_SUFFIX) or branches.key_branch(raw) != "generation":
                continue
            stored = header[raw]["dtype"]
            shape = tuple(header[raw]["shape"])
            module = raw[: -len(WEIGHT_SUFFIX)] if raw.endswith(WEIGHT_SUFFIX) else None
            if stored != "I8":
                if module is not None:
                    for companion in (module + QUANT_SUFFIX, module + SCALE_SUFFIX):
                        if companion in header:
                            raise ValueError(f"{path}: {companion} sits beside a {stored} weight — this build "
                                             f"decodes int8 ConvRot only, and a dense weight with a quantisation "
                                             f"companion would load at the wrong scale")
                entry = GenerationTensor(raw, branches.dit_name(raw), stored, shape, None, None, False)
            elif module is None:
                raise ValueError(f"{path}: {raw} is an int8 weight that isn't a `<module>.weight` — its scale "
                                 f"and marker are derived from the weight name, so there is nothing to decode")
            else:
                marker, scale = module + QUANT_SUFFIX, module + SCALE_SUFFIX
                if marker not in header or scale not in header:
                    absent = marker if marker not in header else scale
                    raise ValueError(f"{path}: {raw} is an int8 weight with no {absent} beside it — this loader "
                                     f"reads the published ConvRot file and will not guess at a rotation or a scale")
                conf = confs[marker]
                if conf.get("format") != INT8_FORMAT:
                    raise ValueError(f"{path}: {marker} is not a {INT8_FORMAT} marker "
                                     f"(got {conf.get('format')!r})")
                entry = GenerationTensor(raw, branches.dit_name(raw), stored, shape,
                                         scale, conf, module in fpmm)
            taken = out.get(entry.dit)
            if taken is not None and taken.raw != entry.raw:
                raise ValueError(f"{path}: {entry.raw} and {taken.raw} both map to the DiT's {entry.dit}")
            out[entry.dit] = entry
        return out


def decoded_size_bytes(path: str) -> int:
    """What the generation branch occupies once loaded, in bytes — arithmetic on the header's shapes, never a
    measurement: sum(numel) x 2 for the bf16 the DiT is built in. The released file: 563 weights,
    8,166,871,744 parameters, 16,333,743,488 bytes = 16.33 GB.

    The base ``FamilyDriver.dit_gb`` reports ``os.path.getsize``, which is a different number for the same
    model (17.63 GB of int8 codes, scales and markers here), so the driver overrides it with this.
    """
    return sum(math.prod(t.shape) * 2 for t in generation_tensors(path).values())


def decode_tensors(path: str, raw_names: Iterable[str], *, dtype=torch.bfloat16,
                   device: Optional[torch.device] = None) -> dict[str, torch.Tensor]:
    """Decode the named generation-side weights — the file's own names — into `dtype` tensors.

    The subset entry point: one block at a time, for a check or for a loader that fills a module
    incrementally. A name outside the file's generation branch raises ValueError, understanding-side names
    included: the two experts are the same shape, so binding ``language_model.model.layers.0.mlp.down_proj.weight``
    where the DiT expects its ``_mot_gen`` twin is silent — the run finishes and the picture is wrong.
    """
    index = generation_tensors(path)
    by_raw = {t.raw: t for t in index.values()}
    wanted = list(raw_names)
    for raw in wanted:
        if raw not in by_raw:
            raise ValueError(f"{path}: {raw} is not one of the {len(index)} generation-side weights "
                             f"(its branch: {branches.key_branch(raw)}; markers and scale companions are consumed "
                             f"by the decode, never decoded themselves)")
    with MemoryEfficientSafeOpen(path) as f:
        return {raw: _decode(f, by_raw[raw], dtype, device) for raw in wanted}


def decode_int8(qweight: torch.Tensor, scale: torch.Tensor, conf: dict[str, object], *,
                out_dtype=torch.bfloat16, rows: Optional[int] = None) -> torch.Tensor:
    """int8 codes + per-row scale + the marker's config -> the dense weight, row-chunked past
    ``CHUNK_TRIGGER_ELEMS`` elements (``rows`` overrides the chunk size).

    The row chunk is the point: the rotation mixes columns inside a row and the scale is per-row, so a row
    decodes on its own and the peak stays one chunk's fp32 copy instead of a full one. Bit-identical to
    calling ``dequantize_int8_convrot`` on the whole tensor, which is exactly what the small-tensor path does.
    """
    if rows is None and qweight.numel() <= CHUNK_TRIGGER_ELEMS:
        return dequantize_int8_convrot(qweight, scale, conf, out_dtype=out_dtype)
    step = rows or CHUNK_ROWS
    out = torch.empty(qweight.shape, dtype=out_dtype, device=qweight.device)
    for lo in range(0, qweight.shape[0], step):
        hi = min(lo + step, qweight.shape[0])
        out[lo:hi] = dequantize_int8_convrot(qweight[lo:hi], scale[lo:hi], conf, out_dtype=out_dtype)
    return out


def fill_dit(dit: nn.Module, path: str, raw_names: Optional[Iterable[str]] = None, *,
             dtype=torch.bfloat16, device: Union[str, torch.device, None] = None,
             int8_resident: bool = False) -> int:
    """Decode the named generation weights (default: every one of them) and place them on `dit` under the
    DiT's own names, frozen. Returns how many were placed.

    Placement is by the name ``branches.dit_name`` produced — never by position and never by a second name map:
    the vendor's layout and the module's ``layers.N`` layout are reconciled once, in that function. A weight
    the module doesn't have would land as a brand-new attribute and a module weight the file lacks would keep
    whatever it was built with, so both directions are refused rather than allowed.

    ``int8_resident`` keeps ConvRot-marked Linears in the file's int8 storage instead of decoding
    them; the placement and the rotation identity live in ``sensenova/int8_resident.py``. The
    default decodes — the driver's unswapped int8 ``load_planned`` is the one caller that asks for the
    resident form, and the checks and the understanding branch all take the default.
    """
    # ``quant.load_base`` names the staging device as the string ``"cpu"`` for every quantised precision
    # (families/quant.py:186), and the reader this file uses asks a device for its ``.type`` in three places
    # (krea2/safetensors_utils.py:272, 278, 280). A string reaching ``_decode`` therefore raised
    # ``AttributeError: 'str' object has no attribute 'type'`` before a single weight landed — which is how the
    # first real-card SenseNova run died on 4 Dec 2026 (int8, and nf4 would have gone the
    # same way, since int8 and nf4 are all this family offers). Convert once at the family's entry the way
    # Klein's loader does (klein/model_utils.py:221-222): the shared layer keeps its string, and both
    # ``_decode`` branches — the plain read and the ConvRot decode — see one kind of object.
    device = torch.device(device) if device is not None else None

    index = generation_tensors(path)
    wanted = None if raw_names is None else set(raw_names)
    if wanted is not None:
        unknown = wanted - {t.raw for t in index.values()}
        if unknown:
            raise ValueError(f"{path}: {sorted(unknown)} are not generation-side weights of this file")
    with MemoryEfficientSafeOpen(path) as f:
        placed = 0
        for entry in index.values():
            if wanted is not None and entry.raw not in wanted:
                continue
            parent, _, leaf = entry.dit.rpartition(".")
            owner = dit.get_submodule(parent)
            if not hasattr(owner, leaf):
                raise ValueError(f"{path}: the module has no {entry.dit} for {entry.raw} — the name map and the "
                                 f"module tree disagree, and placing it would add a parameter")
            if int8_resident and leaf == "weight" and entry.quant is not None and entry.scale is not None:
                resident = keep_convrot(owner, f.get_tensor(entry.raw, device=device),
                                        f.get_tensor(entry.scale, device=device), entry.quant, dtype)
                if resident is not None:
                    dit.set_submodule(parent, resident)
                    placed += 1
                    continue
            setattr(owner, leaf, nn.Parameter(_decode(f, entry, dtype, device), requires_grad=False))
            placed += 1
    return placed


def load_dit(path: str, device: Union[str, torch.device, None] = None,
             dtype=torch.bfloat16, int8_resident: bool = False) -> SenseNovaGenTransformer2DModel:
    """The generation DiT with the published file's weights in it, frozen and in eval().

    Built on the meta device first, so the module exists before any weight does and the fill replaces each
    parameter one at a time — the peak is one decoded weight, not a state dict plus a module. With
    ``int8_resident`` no weight is decoded at all: 7.67 GiB of codes stay resident where the default
    holds 15.22 GiB of bf16, and that is the form the driver's int8 ``load_planned`` asks for. Never call
    this from a check: the default is 16.33 GB of bf16 by arithmetic (``decoded_size_bytes``), and no
    check of this family may allocate the model.
    """
    with torch.device("meta"):
        dit = SenseNovaGenTransformer2DModel()
    fill_dit(dit, path, dtype=dtype, device=device, int8_resident=int8_resident)
    left = [n for n, p in dit.named_parameters() if p.is_meta]
    if left:
        raise ValueError(f"{path}: the module wants {len(left)} weights the file doesn't have, e.g. {left[:4]}")
    return dit.eval()


def _marker(f, name: str) -> dict[str, object]:
    """The JSON a ``.comfy_quant`` marker holds. A marker that isn't a JSON object raises ValueError with the
    same wording branches.py uses, so a broken marker fails the same way whoever reads it."""
    conf = parse_comfy_quant(f.get_tensor(name))
    if not isinstance(conf, dict):
        raise ValueError(f"{name} is not a comfy_quant JSON object (got {type(conf).__name__})")
    return conf


def _decode(f, entry: GenerationTensor, dtype: torch.dtype,
            device: Optional[torch.device]) -> torch.Tensor:
    """One weight, from the file's storage to a `dtype` tensor on `device`."""
    if entry.quant is None:
        return f.get_tensor(entry.raw, device=device, dtype=dtype)
    # Placed on the card before the decode, not after it: the codes and the scale are 7.55 GB of the
    # 7.61 GB this run reads, so decoding on the host and pushing the result over meant every DiT layer
    # paid a CPU Hadamard decode and a pageable H2D copy. The decode itself is device-agnostic —
    # ``convrot.rotate`` builds its Hadamard on ``x.device`` (convrot.py:60) — so the only thing the old
    # ``.to(device)`` was buying was the slowness. With ``device=None`` this is the same CPU read it was.
    dense = decode_int8(f.get_tensor(entry.raw, device=device),
                        f.get_tensor(entry.scale, device=device), entry.quant, out_dtype=dtype)
    return dense
