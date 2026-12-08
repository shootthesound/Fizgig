# noqa: SIZE_OK - one file per behavior (checks/ convention): every test here owns "what a save
# writes for U1.6", and the 287 measured lines are mostly this file's spec docstrings, not code.
"""What the standard save path writes for U1.6: the released adapter's 882 key names, and the
metadata the readers resolve the file back through.

The bar this family is judged on is a LoRA trained in Fizgig's harness loading
in ComfyUI with no `lora key not loaded` line. What the names ARE is pinned by
`checks/test_sensenova_branch_split.py`: 882 names off the released adapter's header, replayed against
the branch predicate and the two name maps. This check is the other half - not what the names are,
but what a save WRITES. It runs the save a run runs (`add_trainable` -> `state_dict` -> `save`,
families/lora.py:357, :694, :711) over the real generation DiT class, and reads the result back with
`safetensors.safe_open`, so the comparison is against a real .safetensors header rather than a dict.

Two properties, both of which a run can lose silently:

* Every key of a full-rank save is one the released adapter has, and there are exactly 294 down/up
  pairs (42 blocks x 7 modules x 3 keys = 882). Containment alone would pass a save that dropped a
  module: the tree is walked through `driver.lora_target_names` (families/driver.py:486) and a block
  module the tree doesn't have as a Linear costs one pair and reports nothing. The exact count is
  what makes the drop loud, and `test_a_save_that_silently_lost_a_module_is_caught` proves it.
* The file's metadata carries `modelspec.architecture` = "SenseNova-U1.6/lora",
  `modelspec.implementation` = the U1.6 repo URL, and `ss_architecture` = "sensenovau16". The two
  SAI fields come from the description for a described family (training/metadata.py:134-145, reached
  through `registry.by_arch_id`), and `ss_architecture` is written from `arch = desc.arch_id`
  (families/train.py:1230, :2250). Those are what the Profiler, Extract, the gallery and RefMod
  resolve a file back with (`registry.family_of_lora`: the header short-circuit at :82-86) and what
  a user's reader shows them.

The metadata is composed here the way the run composes it - `build_metadata` for the modelspec block,
then the `ss_` fields - because `metadata(epoch)` is a closure inside `train.py`'s `run()` and cannot
be called on its own; both halves are the real functions, cited at each line. What a run layers on top
of that (author, licence, tags, a thumbnail, the slider and masked-training blocks) is either None or
an ability this family declines, so its absence here is the family's real position, not a shortcut.

Deliberately NOT here, to keep one owner per fact: the 882 names against the branch predicate and the
name maps (test_sensenova_branch_split.py), `family_of_lora`'s resolution of a U1.6 file beside the
ACE-Step look-alike (test_sensenova_identification.py), and `LoRAInfModule`'s three part names
(branch_split's `test_lora_inf_module_names_the_three_parts`). Nothing in this file needs the 17.6 GB
checkpoint, a tokenizer, a card, or prefs: the tree is 42 blocks at 32 wide (~0.8 MB) and the
constants it shrinks through are restored before the DiT is handed back.
"""
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from fizgig.families.lora import FamilyLoRA
from fizgig.families.registry import get
from fizgig.sensenova import model as dit_tree
from fizgig.training.metadata import build_metadata

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER_KEYS = os.path.join(HERE, "sensenova_u16_adapter_keys.txt")

U16 = get("sensenova_u16")
MODULES = U16.lora.block_modules
PREFIX = U16.lora.file_prefix
ALL_MODULES = [f"{U16.block_prefix}.{i}.{m}" for i in range(U16.n_blocks) for m in MODULES]
PAIRS = U16.n_blocks * len(MODULES)                        # 294 down/up pairs in a full-rank save

RANK, ALPHA = 32, 16.0                                     # what the fixture run asks the save for

# The whole run is small and fixed: 32 wide, 64 across the FFN, and head counts that keep the q/k/v/o
# Linears square at 32. NUM_LAYERS is re-stated rather than trusted, so a leaked patch from another
# file cannot turn this into a 2-block tree that still passes on counts of its own making.
_SHRUNK = ("HIDDEN_SIZE", "INTERMEDIATE_SIZE", "NUM_HEADS", "NUM_KV_HEADS", "HEAD_DIM", "NUM_LAYERS")
_TINY = (32, 64, 2, 1, 16, U16.n_blocks)


def _adapter_keys():
    """The 882 names, read as text. Shape-checked only: validating them against the adapter's header
    and the predicate is `test_sensenova_branch_split.py`'s job, and this file is judged against the
    same fixture so the two cannot drift apart."""
    with open(ADAPTER_KEYS, newline="") as f:
        names = f.read().splitlines()
    assert len(names) == 882 and names == sorted(names) and len(set(names)) == 882, \
        "the committed adapter fixture changed shape - fix test_sensenova_branch_split.py first"
    return names


def _tiny_dit():
    """The real generation DiT, at 32 wide over its own 42 blocks, constants restored afterwards.

    The save path cares about the tree's names, and these are the names the checkpoint carries
    (`test_sensenova_parity.py` holds the tree against the reference module-for-module), so the
    shrink is the cheapest way to walk a real 294-module block map instead of a hand-drawn stand-in.
    """
    saved = {k: getattr(dit_tree, k) for k in _SHRUNK}
    for k, v in zip(_SHRUNK, _TINY):
        setattr(dit_tree, k, v)
    try:
        torch.manual_seed(0)                                # the Linears' default init
        dit = dit_tree.SenseNovaGenTransformer2DModel()
    finally:
        for k, v in saved.items():
            setattr(dit_tree, k, v)
    # TimestepEmbedder() is called with no arguments, so both embedders bind the checkpoint's 4096
    # whatever the constants say, and the head's convs are hard-coded at 1024. None of the three is a
    # LoRA target, so all of them come down to test size (same replacement as test_sensenova_driver.py).
    dit.timestep_embedder = dit_tree.TimestepEmbedder(32)
    dit.noise_scale_embedder = dit_tree.TimestepEmbedder(32)
    dit.head = _PixelHead()
    return dit


class _PixelHead(nn.Module):
    """The merged-patch pixel head at test size: a Conv2d where the real head has Conv2ds, so the tree
    keeps the kinds of member it has in the checkpoint - and no LoRA target among them."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32, 3, 1)

    def forward(self, hidden_states):
        return self.conv1(hidden_states)


def _run_metadata(epoch=1):
    """The header a save carries, composed the way the run composes it: `build_metadata` for the SAI
    modelspec block (train.py:2239) then the `ss_` block (train.py:2250), with arch = desc.arch_id
    (train.py:1230). Timestamp 0 rather than now(), so the whole file is byte-for-byte repeatable."""
    arch = U16.arch_id
    md = build_metadata(None, arch, 0.0)
    md.update({"ss_network_module": f"fizgig.families ({U16.key}, lora)",
               "ss_network_dim": str(RANK), "ss_network_alpha": str(ALPHA),
               "ss_architecture": arch, "ss_epoch": str(epoch),
               "ss_optimizer": "AdamW", "ss_learning_rate": "0.0001",
               "ss_training_adapter": "none"})
    return md


def _read(path):
    """The file as a reader sees it: its key names and its header, off the .safetensors itself."""
    with safe_open(path, "pt") as f:
        return list(f.keys()), dict(f.metadata() or {})


def _write(tmp_path, name, tensors):
    path = str(tmp_path / name)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)
    return path


def _assert_adapter_naming(keys, label="a full-rank save"):
    """Every key is one of the released adapter's 882 and there are exactly 294 down/up pairs. Named
    offenders on failure: a count alone says 'short', the names say WHICH module the run lost."""
    expected, got = set(_adapter_keys()), set(keys)
    downs = [k for k in keys if k.endswith(f".{U16.lora.down}.weight")]
    ups = [k for k in keys if k.endswith(f".{U16.lora.up}.weight")]
    problems = []
    missing = sorted(expected - got)
    if missing:
        problems.append(f"{len(missing)} adapter name(s) {label} never writes "
                        f"(first: {', '.join(missing[:3])})")
    extra = sorted(got - expected)
    if extra:
        problems.append(f"{len(extra)} key(s) {label} writes that no adapter key has "
                        f"(first: {', '.join(extra[:3])})")
    if len(downs) != PAIRS or len(ups) != PAIRS:
        problems.append(f"{len(downs)} down / {len(ups)} up keys, not {PAIRS} pairs "
                        f"({U16.n_blocks} blocks x {len(MODULES)} modules)")
    if problems:
        raise AssertionError(f"{label} is not the released adapter's naming: " + "; ".join(problems))


def _assert_reader_metadata(meta, desc=U16):
    """The three fields the readers resolve a file by, each pinned to the family rather than to being present: a file
    that carries another family's modelspec resolves to that family in the readers."""
    want = f"{desc.modelspec_arch}/lora"
    problems = []
    if meta.get("modelspec.architecture") != want:
        problems.append(f"modelspec.architecture is {meta.get('modelspec.architecture')!r}, not {want!r}")
    if meta.get("modelspec.implementation") != desc.implementation:
        problems.append(f"modelspec.implementation is {meta.get('modelspec.implementation')!r}, "
                        f"not {desc.implementation!r}")
    if meta.get("ss_architecture") != desc.arch_id:
        problems.append(f"ss_architecture is {meta.get('ss_architecture')!r}, not {desc.arch_id!r}")
    if problems:
        raise AssertionError("the saved file's metadata is not this family's: " + "; ".join(problems))


@pytest.fixture()
def net():
    """The family's adapter machinery over the real DiT tree at test size, with a trainable rank-32
    adapter on every block module - the state a run is in at its first save."""
    n = FamilyLoRA(_tiny_dit(), U16.load_driver())
    torch.manual_seed(0)                                    # the factors' kaiming init
    n.add_trainable(RANK, ALPHA)
    return n


# ---- the proof -----------------------------------------------------------------------------------

def test_the_tree_holds_every_module_the_save_walks(net):
    """Precondition for everything below: the DiT the save walks does have all 42 x 7 Linears the
    block map names, so a 882-key file is a fact about the save path and not about a stub tree."""
    assert len(MODULES) == 7 and U16.n_blocks == 42
    assert len(net.targets) == PAIRS == len(ALL_MODULES)
    assert set(net.targets) == set(ALL_MODULES)
    assert len(net.wrapped) == PAIRS, "a target the tree has no Linear for is wrapped as nothing"


def test_a_full_rank_save_writes_the_released_adapters_names(net, tmp_path):
    """The headline: a rank-32 adapter over all 42 blocks, saved by the standard path, is the released
    adapter's file name-for-name - 882 keys, 294 down/up pairs, 294 alphas."""
    sd = net.state_dict()
    path = str(tmp_path / "u16-r32.safetensors")
    net.save(path, _run_metadata())
    keys, _meta = _read(path)

    assert set(sd) == set(keys), "the state dict the save wrote is not what landed in the file"
    _assert_adapter_naming(keys)
    assert len(keys) == 882 == len(set(keys))
    assert sum(k.endswith(f".{U16.lora.down}.weight") for k in keys) == PAIRS
    assert sum(k.endswith(f".{U16.lora.up}.weight") for k in keys) == PAIRS
    assert sum(k.endswith(".alpha") for k in keys) == PAIRS

    with safe_open(path, "pt") as f:
        for full in ("layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.mlp.gate_proj",
                     "layers.41.mlp.down_proj"):
            base = net.wrapped[full].base
            down = f"{PREFIX}{full}.{U16.lora.down}.weight"
            up = f"{PREFIX}{full}.{U16.lora.up}.weight"
            # down = (rank, in), up = (out, rank) - the shape ComfyUI's loader pairs on, and the
            # reason an over-complete factorisation is kept (networks/lora.py:57-67)
            assert tuple(f.get_tensor(down).shape) == (RANK, base.in_features), down
            assert tuple(f.get_tensor(up).shape) == (base.out_features, RANK), up
            assert f.get_tensor(down).dtype is torch.bfloat16, down
            assert float(f.get_tensor(f"{PREFIX}{full}.alpha")) == ALPHA
    # The alpha scalar is written float32 (families/lora.py:708) where the vendor file carries BF16
    # 8.0; the value is all any reader takes from it, and the save's own dtype is not the naming this
    # family is judged on, so the difference is recorded here and left to the shared layer.


def test_the_saved_file_carries_the_metadata_the_readers_use(net, tmp_path):
    """modelspec.architecture / modelspec.implementation / ss_architecture, read back off the file:
    the header the Profiler, Extract, the gallery and RefMod resolve a LoRA back with."""
    path = str(tmp_path / "u16-meta.safetensors")
    net.save(path, _run_metadata())
    _, meta = _read(path)

    _assert_reader_metadata(meta)
    assert meta["modelspec.architecture"] == "SenseNova-U1.6/lora"
    assert meta["modelspec.implementation"] == "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT"
    assert meta["ss_architecture"] == "sensenovau16"
    # the fields a run writes in the same breath, so the header the reader sees is the whole one
    assert meta["modelspec.sai_model_spec"] == "1.0.0"
    assert meta["ss_network_module"] == f"fizgig.families ({U16.key}, lora)"
    assert meta["ss_network_dim"] == str(RANK) and meta["ss_network_alpha"] == str(ALPHA)
    assert meta["ss_epoch"] == "1"


def test_the_format_the_save_writes_is_the_adapters_own():
    """The MUST-NOT of the todo, pinned on the description rather than assumed: the save is unconverted
    and unfused, so nothing stands between the block map and the 882 names."""
    f = U16.lora
    assert f.save_fused is False, "a fused export would rewrite the adapter's per-module keys"
    assert f.kohya is False, "the lora_unet_ convention is not this adapter's naming"
    assert f.file_prefix == "diffusion_model."
    assert (f.down, f.up, f.alpha_key) == ("lora_down", "lora_up", "{prefix}.alpha")
    assert len(f.block_modules) == 7 and all("self_attn." in m or "mlp." in m for m in f.block_modules)
    drv = U16.load_driver()
    assert drv.export_lora_state_dict({"k": 1}) == {"k": 1}      # base identity: nothing fused out
    assert drv.convert_lora_state_dict({"k": 1}) == {"k": 1}     # ... and nothing fused back in


# ---- what the proof is sensitive to ---------------------------------------------------------------

def test_a_save_that_silently_lost_a_module_is_caught(tmp_path):
    """A tree the block map has no Linear for costs one pair and reports nothing at save time, so the
    exact count is the only thing that would ever tell the user. 879 keys is not 882, and the failure
    names the module that went missing."""
    dit = _tiny_dit()
    dit.layers[U16.n_blocks - 1].mlp.down_proj = nn.Identity()   # a block module that is no Linear
    n = FamilyLoRA(dit, U16.load_driver())
    torch.manual_seed(0)
    n.add_trainable(RANK, ALPHA)
    assert len(n.wrapped) == PAIRS - 1
    path = str(tmp_path / "short.safetensors")
    n.save(path, _run_metadata())
    keys, _ = _read(path)
    assert len(keys) == 879, "the short save is short in the file, not just in the assertion"
    with pytest.raises(AssertionError, match="layers.41.mlp.down_proj"):
        _assert_adapter_naming(keys, "the short save")


def test_a_module_outside_the_block_map_is_reported_not_dropped(net, tmp_path):
    """A file that reaches past the block map (the speed-LoRA shape: the timestep embedder's Linears)
    is resolved and counted rather than skipped - and it cannot widen what a trainable save writes."""
    outside = "timestep_embedder.mlp.0"
    assert outside in net.linears and outside not in net.targets
    out_base = net.dit.get_submodule(outside)
    in_base = net.wrapped["layers.3.mlp.up_proj"].base
    r = 4
    stems = {outside: out_base, "layers.3.mlp.up_proj": in_base}
    tensors = {}
    for full, base in stems.items():
        stem = f"{PREFIX}{full}"
        tensors |= {f"{stem}.{U16.lora.down}.weight": torch.zeros(r, base.in_features),
                    f"{stem}.{U16.lora.up}.weight": torch.zeros(base.out_features, r),
                    f"{stem}.alpha": torch.tensor(float(r))}
    path = _write(tmp_path, "past-the-map.safetensors", tensors)

    assert len(net.read_file(path)) == 2, "one of the two modules was dropped instead of reported"
    assert net.add_file(path, "speed") == 2
    assert net.adapter_blocks("speed") == {"block_3"}, "the outside module has no block, the in-map one does"
    # and the trainable save is untouched by it: still exactly the adapter's 882
    after = str(tmp_path / "after.safetensors")
    net.save(after, _run_metadata())
    _assert_adapter_naming(_read(after)[0], "the save beside a past-the-map file")


def test_a_file_prefix_off_the_adapters_naming_is_caught(tmp_path):
    """The naming is the family's contract, not a detail a prefix can restate: a description that
    reached for another prefix - the 'compensate in file_prefix' move - writes a file ComfyUI reads
    as nothing, and containment catches it by name."""
    shifted = replace(U16, lora=replace(U16.lora, file_prefix="model.diffusion_model."))
    drv = U16.load_driver()
    drv.description = shifted
    n = FamilyLoRA(_tiny_dit(), drv)
    torch.manual_seed(0)
    n.add_trainable(RANK, ALPHA)
    path = str(tmp_path / "shifted.safetensors")
    n.save(path, _run_metadata())
    keys, _ = _read(path)
    assert all(k.startswith("model.diffusion_model.") for k in keys)
    with pytest.raises(AssertionError, match="no adapter key has"):
        _assert_adapter_naming(keys, "the shifted-prefix save")


def test_metadata_without_ss_architecture_fails_the_readers_half(net, tmp_path):
    """The failure case, on the file rather than on a dict: strip ss_architecture from the
    header a run would write, and the metadata half of the assertion fails on the missing field."""
    md = _run_metadata()
    del md["ss_architecture"]
    path = str(tmp_path / "unnamed.safetensors")
    net.save(path, md)
    _, meta = _read(path)
    assert "ss_architecture" not in meta
    with pytest.raises(AssertionError, match="ss_architecture"):
        _assert_reader_metadata(meta)


def test_a_modelspec_naming_another_family_fails_the_readers_half():
    """Presence is not the assertion: build_metadata resolves the SAI names through the registry
    (training/metadata.py:134-145), so both directions of a wrong pairing fail - another family's
    modelspec with this family's arch_id, and this family's modelspec under another arch_id."""
    other = build_metadata(None, "krea2", 0.0)
    other["ss_architecture"] = U16.arch_id
    assert other["modelspec.architecture"] == "Krea-2/lora"
    with pytest.raises(AssertionError, match="modelspec.architecture"):
        _assert_reader_metadata(other)

    renamed = _run_metadata()
    renamed["ss_architecture"] = "acestep15xl"
    with pytest.raises(AssertionError, match="ss_architecture"):
        _assert_reader_metadata(renamed)
