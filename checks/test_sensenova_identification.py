"""A LoRA file's family is the block map that takes its keys — and a SenseNova U1.6 adapter, whole-model or
attention-only, in either key naming, must come back as ``sensenova_u16``.

The symptom this guards: U1.6 and ACE-Step 1.5 XL share a naming shape — ``layers.<N>.self_attn.<q,k,v,o>_proj``
under a prefix the reader strips — and ACE-Step was registered first. Its 32-block map places 128 of the 504-key
attention-only adapter's 168 modules (0.762), which clears the half ``registry.family_of_lora`` requires, so that
file resolved to ``acestep15xl`` — measured on the card. A user who trained a U1.6 LoRA and handed it to the
Profiler, Extract, the gallery or RefMod got ACE-Step's block names, labels and slider panel for it.

That reading no longer holds, and the mechanism is worth naming because it is not obvious: ``lorafile.lora_pairs``
ranks a family by the modules in *that family's driver's* block map (its ``known`` set), and
``src/fizgig/sensenova/driver.py`` did not exist when it was taken — with no driver there was no block map, so
``sensenova_u16`` scored nothing and ACE-Step won the share loop. Re-measured 2026-12-04 with the driver present:
the attention-only layout resolves to ``sensenova_u16`` — 168/168 = 1.0 against ACE-Step's 0.762 — and so does the
whole-model one, 294/294 against 0.435. This check asserts that live outcome, not the recorded one.

Everything runs on synthetic files: tiny tensors written with ``safetensors.torch.save_file`` into pytest's
``tmp_path``, so the header semantics ``family_of_lora`` actually reads — key names, and the metadata it short-circuits
on — are the real thing. The key names come from the committed oracle ``sensenova_u16_adapter_keys.txt`` (the released
adapter's 882 tensor names) and the block maps from the two descriptions, never from anyone's memory of either.
"""
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from fizgig.families.lorafile import lora_pairs
from fizgig.families.registry import family_of_lora, get

# While the family is hidden (out of the model picker until Studio works with it), the tools that identify a LoRA
# file do not list it, so there is nothing here to assert. These run again the day `hidden` comes off.
pytestmark = pytest.mark.skipif(get("sensenova_u16").hidden,
                                reason="SenseNova U1.6 is hidden: a hidden family's LoRA files are not identified")

HERE = os.path.dirname(os.path.abspath(__file__))

U16 = get("sensenova_u16")
ACE = get("acestep15xl")

# The released adapter's names, through the same read the naming oracle uses: 882 keys over 294 block Linears,
# three keys each (lora_down, lora_up, alpha). 504 of them are the 42 layers' four self-attention projections.
ADAPTER_KEYS = [l.strip() for l in open(os.path.join(HERE, "sensenova_u16_adapter_keys.txt")) if l.strip()]
WHOLE_STEMS = sorted({k[: -len(".lora_down.weight")] for k in ADAPTER_KEYS if k.endswith(".lora_down.weight")})
ATTN_STEMS = [s for s in WHOLE_STEMS if ".self_attn." in s]
assert len(ADAPTER_KEYS) == 882 and len(WHOLE_STEMS) == 294 and len(ATTN_STEMS) == 168

# ACE-Step's own layout, and one running a block past U16's map, both spelled from the descriptions.
ACE_STEMS = [f"{ACE.lora.file_prefix}{ACE.block_prefix}.{i}.{m}" for i in range(ACE.n_blocks)
             for m in ACE.lora.block_modules]
PAST_THE_MAP = [f"{U16.lora.file_prefix}{U16.block_prefix}.{i}.{m}" for i in range(U16.n_blocks + 1)
                for m in U16.lora.block_modules]


def _write(tmp_path, name, stems, down="lora_down", up="lora_up", metadata=None):
    """A real .safetensors file: one tiny down/up pair and an alpha per stem, no metadata unless named."""
    tensors = {}
    for stem in stems:
        tensors[f"{stem}.{down}.weight"] = torch.zeros(4, 8)
        tensors[f"{stem}.{up}.weight"] = torch.zeros(8, 4)
        tensors[f"{stem}.alpha"] = torch.tensor(16.0)
    path = str(tmp_path / name)
    save_file(tensors, path, metadata=metadata)
    return path


def _keys(path):
    with safe_open(path, "pt") as f:
        return list(f.keys())


def _resolved(path):
    """The family key ``family_of_lora`` gives a file, or None. Read through this so a failure names what the
    file actually resolved to; ``family_of_lora(path).key`` dies on an attribute of None before pytest can
    print the comparison, which is the difference between a report and a mystery."""
    got = family_of_lora(path)
    return got.key if got is not None else None


def _share(desc, keys, n_stems):
    """The share of the file's LoRA modules `desc`'s block map takes — the quantity family_of_lora ranks on."""
    drv = desc.load_driver()
    return sum(1 for m, *_ in lora_pairs(desc, keys) if m is not None and drv.block_of(m) is not None) / n_stems


def test_the_family_declares_the_naming_the_released_adapter_carries():
    """The precondition for every case below: they hand ``family_of_lora`` a file in the released adapter's
    naming, taken from the committed oracle, so the description must declare that same naming — prefix, block
    prefix, block count and modules both. If the two ever drift apart the cases stop resolving, and this is
    the failure that says why instead of a bare ``None`` in six places."""
    declared = {f"{U16.lora.file_prefix}{U16.block_prefix}.{i}.{m}" for i in range(U16.n_blocks)
                for m in U16.lora.block_modules}
    assert declared == set(WHOLE_STEMS)


def test_the_released_adapter_layout_resolves_to_u16(tmp_path):
    """(a) 882 keys over U16's 42 blocks: its map takes every one of them, and ACE-Step's does not clear the floor."""
    path = _write(tmp_path, "whole.safetensors", WHOLE_STEMS)
    assert _resolved(path) == "sensenova_u16"
    keys, n = _keys(path), len(WHOLE_STEMS)
    assert _share(U16, keys, n) == 1.0
    assert _share(ACE, keys, n) < 0.5                        # 128/294 — its map stops at block 31 and has no mlp


def test_the_attention_only_layout_resolves_to_u16(tmp_path):
    """(b) 504 keys over the 42 layers' self-attention: U16 wins the share loop against a rival that clears the
    floor — the case recorded as ``acestep15xl``, which predated this family's driver (see the module docstring)."""
    path = _write(tmp_path, "attention_only.safetensors", ATTN_STEMS)
    assert _resolved(path) == "sensenova_u16"
    keys, n = _keys(path), len(ATTN_STEMS)
    assert _share(U16, keys, n) == 1.0
    assert _share(ACE, keys, n) > 0.5                        # 128/168 = 0.762: over the half, and still second


@pytest.mark.parametrize("stems", [WHOLE_STEMS, ATTN_STEMS], ids=["whole-model", "attention-only"])
def test_both_layouts_resolve_to_u16_in_lora_ab_form(tmp_path, stems):
    """(c) the same files under the kohya/PEFT ``lora_A``/``lora_B`` naming: the reader pairs on either suffix
    whatever the family's own ``LoRAFormat`` says, so the resolution must not depend on which one a trainer wrote."""
    path = _write(tmp_path, "lora_ab.safetensors", stems, down="lora_A", up="lora_B")
    assert _resolved(path) == "sensenova_u16"
    assert _share(U16, _keys(path), len(stems)) == 1.0       # the pairs were found and mapped, not skipped


def test_ace_steps_own_layout_still_resolves_to_ace_step(tmp_path):
    """(d) the no-regression case: 32 blocks under ``base_model.model.`` with both attentions stays ACE-Step's."""
    path = _write(tmp_path, "acestep.safetensors", ACE_STEMS, down="lora_A", up="lora_B")
    assert _resolved(path) == "acestep15xl"
    keys, n = _keys(path), len(ACE_STEMS)
    assert _share(ACE, keys, n) == 1.0
    # Its four self_attn projections over 32 blocks are exactly half the file — U16 clears the floor and loses.
    assert _share(U16, keys, n) == 0.5


def test_a_layout_no_block_map_matches_resolves_to_nothing(tmp_path):
    """(e) a prefix the reader strips onto modules no family has: no share, no family, ``None``."""
    path = _write(tmp_path, "unmapped.safetensors", [f"unet.blocks.{i}.attn.wobble_proj" for i in range(8)])
    assert _resolved(path) is None
    keys = _keys(path)
    assert _share(U16, keys, 8) == _share(ACE, keys, 8) == 0.0


def test_one_block_past_the_map_resolves_on_the_documented_share(tmp_path):
    """A layout spanning 43 blocks — one past U16's map — drops its share below 1.0, and the documented rule
    (largest share, at or above the half) still decides. The assertion is the rule, not a perfect match:
    7 of the 301 modules sit outside the map, so 0.9767 is the most U16 can take, and it is still the most
    of anyone's."""
    path = _write(tmp_path, "past_the_map.safetensors", PAST_THE_MAP)
    assert _resolved(path) == "sensenova_u16"
    keys, n = _keys(path), len(PAST_THE_MAP)
    assert n == 43 * len(U16.lora.block_modules)
    share = _share(U16, keys, n)
    assert share == U16.n_blocks * len(U16.lora.block_modules) / n
    assert 0.5 <= share < 1.0                                # below 1.0 by construction, over the floor by the rule
    assert _share(ACE, keys, n) < 0.5


def test_metadata_naming_another_family_short_circuits_the_share_loop(tmp_path):
    """The ``ss_architecture`` the readers write settles it before any key is counted: the same 882 names, one with
    another family's metadata on them, resolve to that family — so the short-circuit is exercised, not bypassed."""
    named = _write(tmp_path, "named.safetensors", WHOLE_STEMS, metadata={"ss_architecture": "acestep15xl"})
    plain = _write(tmp_path, "plain.safetensors", WHOLE_STEMS)
    assert _resolved(named) == "acestep15xl"
    assert _resolved(plain) == "sensenova_u16"                # the keys alone would have said U16
