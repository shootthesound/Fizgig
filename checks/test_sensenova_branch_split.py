"""The SenseNova U1.6 naming oracle — the released adapter's 882 key names, as committed text.

U1.6 is one 42-layer transformer carrying two experts per layer, and the two experts are the same
shape, so a LoRA bound to the wrong half is silent: the run finishes, every step succeeds, the
picture is wrong. The released 8-step adapter is the only outside evidence of what the right
half is called — 882 tensors, `diffusion_model.layers.<N>.<module>.<part>`, which ComfyUI loads with
no `lora key not loaded` line. This check replays every one of those names against the predicate and
the name maps in `src/fizgig/sensenova/branches.py`, so a map that drifts — a `_mot_gen` dropped from
the middle of an MLP path, the final norm routed to the text side — fails a pull request instead of
finishing a training run with a dead LoRA.

Both fixtures are committed text read from the released files' safetensors headers
(`safe_open(...).keys()` — header only, no tensor data), so the check needs no model file:

* `sensenova_u16_dit_names.txt` — the 2296 raw names of
  `sensenova_u1.6_8b_mot_int8_convrot.safetensors` (17,628,895,236 B);
* `sensenova_u16_adapter_keys.txt` — the 882 names of
  `sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors` (814,855,596 B, rank 128).

Regenerating either from the same file is byte-identical — each was hashed twice when it was
written — so the text cannot quietly go stale, and no expected name here comes
from anything written down: it comes out of the header through the reference's own rules.
"""
import os
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from fizgig.families.description import LoRAFormat
from fizgig.families.lorafile import family_keys
from fizgig.networks.lora import LoRAInfModule
from fizgig.sensenova.branches import dit_name, key_branch, text_encoder_name

HERE = os.path.dirname(os.path.abspath(__file__))
DIT_NAMES = os.path.join(HERE, "sensenova_u16_dit_names.txt")
ADAPTER_KEYS = os.path.join(HERE, "sensenova_u16_adapter_keys.txt")

# The family's LoRA file format, restated inline rather than imported from the description: an oracle
# that only ever reads the thing it is checking cannot notice it drifting, so this file states the
# values to be proved, declared in the shape families/zimage.py:85-96 sets for a dotted non-kohya
# family. checks/test_sensenova_lora_save.py proves the same names on real saved files — this is the
# oracle that says what that path has to write.
LORA_FORMAT = LoRAFormat(
    key_template="diffusion_model.layers.{block}.{module}.{ab}.weight",  # documentation only
    down="lora_down",
    up="lora_up",
    block_modules=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
    alpha_key="{prefix}.alpha",
    kohya=False,
    file_prefix="diffusion_model.",
)


class _FileFormat:
    """The smallest thing `family_keys` reads — one attribute, `.lora`."""
    lora = LORA_FORMAT


N_BLOCKS = 42             # the description's n_blocks; the adapter's block ids run 0..41
BLOCK_PREFIX = "layers"   # the description's block_prefix
_MODULE_RE = re.compile(rf"^{re.escape(BLOCK_PREFIX)}\.([0-9]+)\.(.+)\.weight$")

# The five names ComfyUI's `convert_checkpoint` looks for before it runs the conversion
# (comfy/checkpoint_convert.py:20-31 at 84cae5763). Detection-only — three of them classify
# generation-side and two understanding-side, which is the predicate doing its job.
SENSANOVA_KEYS = (
    "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight",
    "fm_modules.fm_head.conv1.weight",
    "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight",
    "language_model.model.embed_tokens.weight",
    "language_model.model.norm.weight",
)


def _fixture(path):
    """A committed fixture as names: one per line, sorted, no blank line, no duplicate, no padding,
    exactly one trailing newline. Every one of those is refused rather than worked around — a fixture
    someone has trimmed or hand-edited is not the header it claims to be, and the whole value of this
    file is that it *is* the header."""
    with open(path, newline="") as f:
        text = f.read()
    if not text.endswith("\n") or text.endswith("\n\n"):
        raise ValueError(f"{path}: must end with exactly one newline")
    names = text.splitlines()
    for i, name in enumerate(names, 1):
        if not name:
            raise ValueError(f"{path}:{i}: blank line")
        if name != name.strip():
            raise ValueError(f"{path}:{i}: leading or trailing whitespace in {name!r}")
    if dups := sorted({n for n, c in Counter(names).items() if c > 1}):
        raise ValueError(f"{path}: {len(dups)} duplicated name(s), e.g. {dups[:3]}")
    if names != sorted(names):
        out = next(i for i in range(1, len(names)) if names[i] < names[i - 1])
        raise ValueError(f"{path}:{out}: not sorted ({names[out - 1]!r} before {names[out]!r})")
    return names


def _reference_converted(raw):
    """`comfy/checkpoint_convert.py`'s `convert_sensenova` name rule, restated (its `:4-17` at
    ComfyUI 84cae5763) — only the tensor value and the `vae.pixel_space_vae` sentinel are dropped,
    since this asserts names. This is the one place the rule appears outside `branches.py`, and it is
    restated deliberately: an oracle that only ever calls the module under test cannot notice it
    drifting."""
    if raw.startswith("vision_model.") or (raw.startswith("language_model.") and "_mot_gen" not in raw):
        return "text_encoders." + raw.replace("vision_model.embeddings.", "vision_model.", 1)
    name = raw.removeprefix("language_model.model.").removeprefix("fm_modules.")
    name = name.replace("vision_model_mot_gen.embeddings.", "patch_embed.").replace("fm_head.", "head.")
    return "model.diffusion_model." + name.replace("_mot_gen", "")


def _block_module_names(dit):
    """{DiT module path: raw name} for the generation-side tensors the file holds under a block
    module's name. Derived from the header, not written down: a raw name qualifies when `dit_name()`
    puts it at `layers.<N>.<module>.weight` and `<module>` is one of the format's block modules. Any
    other generation tensor — a norm, an embedding, a head — is not a LoRA target and stays out."""
    found, seen = {}, set()
    for raw in dit:
        if key_branch(raw) != "generation":
            continue
        mapped = dit_name(raw)
        m = _MODULE_RE.match(mapped)
        if m and m.group(2) in LORA_FORMAT.block_modules:
            found[mapped[: -len(".weight")]] = raw
            seen.add((int(m.group(1)), m.group(2)))
    want = {(b, mod) for b in range(N_BLOCKS) for mod in LORA_FORMAT.block_modules}
    if seen != want:
        raise AssertionError(f"{len(want - seen)} of {len(want)} (block, module) pairs are missing from "
                            f"the file and {len(seen - want)} are in it that the format does not name "
                            f"(missing {sorted(want - seen)[:4]}, extra {sorted(seen - want)[:4]}): the "
                            f"checkpoint no longer has the block layout the format describes")
    return found


def _compare(expected, actual, label):
    """Set equality that names the offending keys instead of dumping 882 of them."""
    if expected == actual:
        return
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    raise AssertionError(
        f"{label}: {len(missing)} name(s) the checkpoint's modules imply but the file does not have "
        f"and {len(extra)} it has that nothing implies.\n  missing: {missing[:5]}\n  extra:   {extra[:5]}")


# ---- the checkpoint header ------------------------------------------------------------------------------

def test_dit_fixture_is_the_released_header():
    dit = _fixture(DIT_NAMES)
    assert len(dit) == 2296
    # The file's own shape: one prefix carries it, and every quantised
    # Linear ships .weight + .weight_scale + .comfy_quant
    assert Counter(".".join(n.split(".")[:2]) for n in dit) == {
        "language_model.model": 2273, "language_model.lm_head": 3, "vision_model.embeddings": 4,
        "fm_modules.fm_head": 4, "fm_modules.noise_scale_embedder": 4,
        "fm_modules.timestep_embedder": 4, "fm_modules.vision_model_mot_gen": 4}
    assert Counter(n.rsplit(".", 1)[-1] for n in dit) == {
        "weight": 1106, "weight_scale": 590, "comfy_quant": 590, "bias": 10}
    assert all(key in dit for key in SENSANOVA_KEYS)


def test_branch_split_of_the_released_header():
    dit = _fixture(DIT_NAMES)
    assert Counter(key_branch(n) for n in dit) == {"generation": 1151, "understanding": 1145}
    # the predicate's negative test: nothing the text side claims carries the generation marker
    assert not [n for n in dit if key_branch(n) == "understanding" and "_mot_gen" in n]


def test_the_reference_maps_every_raw_name_exactly_once():
    dit = _fixture(DIT_NAMES)
    reference = [_reference_converted(n) for n in dit]
    via_branches = [text_encoder_name(n) if key_branch(n) == "understanding"
                    else "model.diffusion_model." + dit_name(n) for n in dit]
    drift = [(n, a, b) for n, a, b in zip(dit, via_branches, reference) if a != b]
    assert not drift, f"branches.py's maps no longer reproduce convert_sensenova: {drift[:5]}"
    # 2296 in, 2296 distinct out: nothing collapses onto another name and nothing is dropped
    assert len(set(reference)) == len(dit) == 2296
    # a marker sitting one segment too late lands on the same DiT name as the real tensor, and the
    # guard catches it: the namespace does not grow even though the file gained a tensor
    late = "language_model.model.layers.0.mlp.down_proj_mot_gen.weight"
    assert _reference_converted(late) == _reference_converted(
        "language_model.model.layers.0.mlp_mot_gen.down_proj.weight")
    assert len(set(reference + [_reference_converted(late)])) == 2296


def test_the_substring_rule_is_live_in_the_released_names():
    """382 of the 2296 carry `_mot_gen` somewhere other than the last segment before the extension:
    378 are the MLP (42 blocks x gate/up/down x weight, weight_scale and comfy_quant, all written
    `layers.<N>.mlp_mot_gen.<proj>`) and 4 are `fm_modules.vision_model_mot_gen.embeddings.*`. An
    `endswith("_mot_gen")` implementation classifies every one of them wrong, which is why the
    predicate tests the substring (H-9)."""
    dit = _fixture(DIT_NAMES)
    mid = [n for n in dit if "_mot_gen" in n and not n.rsplit(".", 1)[0].endswith("_mot_gen")]
    assert len(mid) == 382
    assert sum(1 for n in mid if ".mlp_mot_gen." in n) == 378
    for raw in mid:
        assert key_branch(raw) == "generation"
        assert "_mot_gen" not in dit_name(raw)
    # the MLP path is the one that has to survive: block 0's gate_proj
    assert dit_name("language_model.model.layers.0.mlp_mot_gen.gate_proj.weight") == "layers.0.mlp.gate_proj.weight"


def test_the_final_norm_is_generation_side():
    """`language_model.model.norm_mot_gen.weight` is the one generation name outside
    `language_model.model.layers.` — narrowing the predicate to that prefix loses the DiT's final
    norm, which loads at mean 0.1145 and so is not a constant that could be skipped."""
    dit = _fixture(DIT_NAMES)
    outside = [n for n in dit if n.startswith("language_model.")
               and not n.startswith("language_model.model.layers.")
               and key_branch(n) == "generation"]
    assert outside == ["language_model.model.norm_mot_gen.weight"]
    assert dit_name(outside[0]) == "norm.weight"


# ---- the adapter: the naming oracle ---------------------------------------------------------------------

def test_the_adapter_covers_every_block_module_exactly_once():
    """The 882 released names, one-for-one from the checkpoint's own block modules: 42 blocks x 7
    Linears x (down, up, alpha). Nothing about the expected set is hand-typed — the modules come out
    of the DiT header through `dit_name`, the three parts out of the file format."""
    modules = _block_module_names(_fixture(DIT_NAMES))
    assert len(modules) == N_BLOCKS * len(LORA_FORMAT.block_modules) == 294
    expected = {k for mod in modules for k in family_keys(_FileFormat, mod)}
    assert len(expected) == 882, "the format's three keys are not distinct per module"
    _compare(expected, set(_fixture(ADAPTER_KEYS)), "the released adapter")
    # and the format reads its own file back: every down-key resolves to the module it names
    assert {LORA_FORMAT.module_of(k) for k in expected if k.endswith(f".{LORA_FORMAT.down}.weight")} \
        == set(modules)


def test_lora_inf_module_names_the_three_parts():
    """`LoRAInfModule` holds its own tensors under `lora_down` / `lora_up` (networks/lora.py:75-76)
    plus the `alpha` buffer it registers — the three names the file format gives, and the reason a
    saved adapter carries exactly 3 tensors per module."""
    module = "layers.0.self_attn.q_proj"
    stem = f"{LORA_FORMAT.file_prefix}{module}"
    inf = LoRAInfModule(stem, torch.nn.Linear(4, 4), lora_dim=2)
    assert {n for n, _ in inf.named_children() if n != "org_module"} == {LORA_FORMAT.down, LORA_FORMAT.up}
    own = {f"{stem}.{k}" for k in inf.state_dict() if not k.startswith("org_module.")}
    assert own == set(family_keys(_FileFormat, module))


def test_a_name_under_no_prefix_is_still_generation_side():
    """The reference claims the text side by prefix and sends everything else to
    `model.diffusion_model.` unchanged (checkpoint_convert.py:12) — a name under none of the prefixes
    is mapped to itself, not dropped."""
    assert key_branch("some.other.weight") == "generation"
    assert dit_name("some.other.weight") == "some.other.weight"
    assert _reference_converted("some.other.weight") == "model.diffusion_model.some.other.weight"


# ---- the guards that keep this oracle honest ------------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    pytest.param(lambda t: t.replace("\n", "\n\n", 1), id="blank-line"),
    pytest.param(lambda t: t + t.splitlines()[-1] + "\n", id="duplicate"),
    pytest.param(lambda t: "\n".join(reversed(t.splitlines())) + "\n", id="unsorted"),
    pytest.param(lambda t: " " + t, id="padded"),
    pytest.param(lambda t: t.rstrip("\n"), id="no-trailing-newline"),
])
def test_a_malformed_fixture_is_refused(tmp_path, mutate):
    """An empty line, a duplicate, a re-sorted or a padded fixture is refused loudly — a check that
    re-split those lines would quietly test something other than the released header."""
    bad = tmp_path / "sensenova_u16_dit_names.txt"
    bad.write_text(mutate(Path(DIT_NAMES).read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ValueError):
        _fixture(str(bad))


def test_a_mutated_adapter_name_is_reported_by_name():
    """The failure scenario, driven through an injected fault: one expected key renamed
    (`lora_down` -> `lora_A`) fails the comparison, and the report names it. Without this the 882-name
    equality could be vacuous."""
    keys = set(_fixture(ADAPTER_KEYS))
    victim = next(k for k in sorted(keys) if k.endswith(f".{LORA_FORMAT.down}.weight"))
    mutated = (keys - {victim}) | {victim.replace(f".{LORA_FORMAT.down}.", ".lora_A.")}
    with pytest.raises(AssertionError) as report:
        _compare(keys, mutated, "the released adapter")
    assert victim in str(report.value)
    assert victim.replace(f".{LORA_FORMAT.down}.", ".lora_A.") in str(report.value)


def test_a_phantom_dit_name_breaks_the_block_grid():
    """A name in the DiT fixture that the file does not contain is not absorbed silently: a 43rd
    block's module disagrees with the 42 x 7 grid the format describes."""
    dit = _fixture(DIT_NAMES) + ["language_model.model.layers.42.self_attn.q_proj_mot_gen.weight"]
    with pytest.raises(AssertionError, match="block layout"):
        _block_module_names(dit)
