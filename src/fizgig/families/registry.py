"""The families described through FamilyDescription - every family Fizgig trains. Their order is the Base Model
dropdown's and the workbench tabs' radio order.
"""
from typing import Optional

from fizgig.families.description import FamilyDescription
from fizgig.families.klein import KLEIN
from fizgig.families.krea2 import KREA2
from fizgig.families.minimax import MINIMAX
from fizgig.families.minimax_image import MINIMAX_IMAGE
from fizgig.families.qwen_image import QWEN_IMAGE_21
from fizgig.families.sdxl import SDXL
from fizgig.families.anima import ANIMA, ANIMA_29B
from fizgig.families.zimage import ZIMAGE, ZIMAGE_BASE
from fizgig.families.acestep import ACESTEP15
from fizgig.families.flux3 import FLUX3
from fizgig.families.moss_image import MOSS_IMAGE
from fizgig.families.fibo2 import FIBO2
from fizgig.families.vimoo import VIMOO
from fizgig.families.ideogram46 import IDEOGRAM46
from fizgig.families.sensenova_u16 import SENSENOVA_U16

FAMILIES = {d.key: d for d in (KLEIN, MINIMAX, MINIMAX_IMAGE, KREA2, QWEN_IMAGE_21, SDXL, ANIMA, ANIMA_29B, ZIMAGE, ZIMAGE_BASE, ACESTEP15, FLUX3, MOSS_IMAGE, FIBO2, VIMOO, IDEOGRAM46, SENSENOVA_U16)}

def _ft_presets_on_adafactor(d):
    """A built-in Fine-tune preset trains with Adafactor (#312): the family's LoRA presets are on Muon, a LoRA
    optimizer a fine-tune can't use."""
    if not d.presets:
        return
    fixed = tuple((n, ({**v, "OPTIMIZER_TYPE": "adafactor", "OPTIMIZER_ARGS": ""} if v.get("FAMILY_FT") else v))
                  for n, v in d.presets)
    object.__setattr__(d, "presets", fixed)


for _d in FAMILIES.values():
    _ft_presets_on_adafactor(_d)
    _problems = _d.validate()
    if _problems:
        raise ValueError(f"family description {_d.key!r} is inconsistent: {'; '.join(_problems)}")


def get(key: str) -> Optional[FamilyDescription]:
    return FAMILIES.get(key)


def by_gui_label(label: str) -> Optional[FamilyDescription]:
    """The description behind a Base Model selector entry, or None."""
    for d in FAMILIES.values():
        if label == d.gui_label or label in d.aliases:
            return d
    return None


def by_arch_id(arch_id: str) -> Optional[FamilyDescription]:
    """The description whose architecture id (cache filenames, metadata) is arch_id, or None.
    Shared code (metadata, dataset buckets) asks this instead of carrying per-family entries."""
    for d in FAMILIES.values():
        if d.arch_id == arch_id:
            return d
    return None


def training_families() -> list:
    """Descriptions whose training entry points exist (shown in the Base Model selector)."""
    return [d for d in FAMILIES.values() if d.training_ready and not d.hidden]


def workbench_families(tool: str) -> list:
    """Descriptions whose driver is built and whose description enables this workbench tool ("repair", ...)."""
    return [d for d in FAMILIES.values() if d.training_ready and not d.hidden and tool in d.workbench]


def family_of_lora(path: str) -> Optional[FamilyDescription]:
    """The described family a LoRA file was written for, from its header alone (key names, no tensor data), or
    None: the family whose block map takes the largest share of the file's modules, when that share is at least half
    (every naming the readers accept: own keys, kohya-flattened, another trainer's via alias_flat, fused tensors)."""
    try:
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            keys = list(f.keys())
            meta = f.metadata() or {}
    except Exception:
        return None
    # Fizgig's own LoRAs name their model (ss_architecture = the family's arch_id): that settles it, as two families
    # can share a block map exactly (MiniMax H3 and MiniMax H3 Image), where the key share below is a tie
    named = by_arch_id(str(meta.get("ss_architecture") or ""))
    if named is not None and named in training_families():
        return named
    import re
    from fizgig.families.lorafile import loha_modules, lokr_modules, lora_pairs
    stem_of = re.compile(r"(.+)\.(?:lora_A|lora_down|lora\.down)\.weight$|(.+)\.(?:lokr_w1(?:_a)?|hada_w1_a)$")
    # a LoRA's text-encoder parts (kohya lora_te1_ / lora_te2_, diffusers text_encoder.) aren't the diffusion model's
    stems = {m.group(1) or m.group(2) for m in map(stem_of.match, keys) if m}
    stems = {s for s in stems if not s.startswith(("lora_te", "text_encoder", "te1.", "te2.", "te."))}
    if not stems:
        return None
    # the family placing the largest share of the file's modules inside its block map: several can place some
    # (Krea 2 maps other trainers' transformer_blocks names, so a Qwen file half-fits it too)
    best, best_share = None, 0.0
    for d in training_families():
        try:
            found = [(m, stem_of.match(down).group(1)) for m, down, *_ in lora_pairs(d, keys)]
        except ValueError:
            continue
        found += lokr_modules(d, keys) + loha_modules(d, keys)
        drv = d.load_driver()
        share = len({s for m, s in found if m is not None and drv.block_of(m) is not None}) / len(stems)
        if share > best_share:
            best, best_share = d, share
    return best if best_share >= 0.5 else None
