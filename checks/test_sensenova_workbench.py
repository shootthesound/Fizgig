"""SenseNova U1.6 joins the four workbench tools, and the only gate on each one is the description tuple.

`registry.workbench_families(tool)` (:67) is the whole gate, and `FamilyDescription.validate()`
(description.py:986) checks identity fields, pref keys, block layout, LoRA format, sampling, bucket
steps, speed LoRAs, the driver path and the model-file roles while saying nothing about `workbench`.
A token spelled `"profile"` instead of `"profiler"` — the Profiler's *job* kind is "profile"
(web/tools.py:24) while its *workbench* token is "profiler" — is therefore a family that simply
never appears, with no failure anywhere to point at it. So this file calls the four tab functions
themselves rather than reading the tuple back.

The block panel is the second silent contract. The Studio's 42 sliders, their greying, its presets
and the bake mapping all come from the ABC's default `block_map()` (driver.py:456), built from
`n_blocks`, `block_prefix` and `lora.block_modules` and filtered to the modules that actually exist
in the model — a prefix off by one word yields an empty panel, not an error. It is checked against
the real DiT tree built on the meta device, which allocates nothing (the 16.33 GB build stays
unallocated, as everywhere in this family's checks).

Extract and the Profiler's weights half are the two tools that never load a model —
`families/extract.py` writes "exact weight SVD straight from the file, no model loaded, in the
family's own key format", and `families/block_profile.py`'s first instrument is the same reading.
They are therefore fully provable here: a toy LoRA in U1.6's own key format goes down a rank and
comes back readable, and the same file produces the weights report and its Repair Studio sidecar.
What is deliberately not here: any render. The engine's `generate`/`decode` path on the resident
int8 build, Royale's epoch renders and the Profiler's rendered half are card measurements, written
up in the pull request rather than faked with a toy DiT.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from fizgig.families.block_profile import weight_stats, write_report  # noqa: E402
from fizgig.families.extract import extract_weight_only  # noqa: E402
from fizgig.families.lorafile import family_keys, lora_pairs  # noqa: E402
from fizgig.families.registry import get  # noqa: E402
from fizgig.families.workbench import WorkbenchEngine  # noqa: E402

KEY = "sensenova_u16"
IN, OUT, SRC_RANK = 16, 32, 4
MODULES = ("layers.3.self_attn.q_proj", "layers.3.mlp.gate_proj",
           "layers.40.self_attn.o_proj", "layers.41.mlp.down_proj")


@pytest.fixture(scope="module")
def desc():
    return get(KEY)


@pytest.fixture(scope="module")
def toy_lora(tmp_path_factory):
    """A rank-4 U1.6 LoRA whose delta is rank 2, so an extract to rank 2 keeps every bit of it."""
    torch.manual_seed(0)
    d = get(KEY)
    sd = {}
    for mod in MODULES:
        kd, ku, ka = family_keys(d, mod)
        base = torch.randn(2, IN)
        sd[kd] = torch.cat([base, base * 0.5])       # [4, IN] — rows 2..3 are multiples of 0..1
        sd[ku] = torch.randn(OUT, 4)
        sd[ka] = torch.tensor(float(SRC_RANK))
    path = tmp_path_factory.mktemp("wb") / "u16_rank4.safetensors"
    save_file(sd, str(path), metadata={"ss_network_dim": str(SRC_RANK),
                                       "ss_network_alpha": str(float(SRC_RANK))})
    return str(path)


def test_the_four_workbench_tabs_offer_the_family():
    """The tabs' own family lists, not the tuple: a token nothing reads is invisible, not wrong. While the family is
    hidden the tabs leave it out, as the model picker does, so then the check is that they do - and that the four
    tokens are declared for the day `hidden` comes off."""
    from fizgig.web import royale, studio, tools

    hidden = get(KEY).hidden
    assert set(get(KEY).workbench) == {"repair", "profiler", "extract", "royale"}
    for name, fams in (("Repair Studio", studio.families()),
                       ("Royale", royale.families()),
                       ("Extract", tools.families()),
                       ("Profiler", tools.families("profiler"))):
        listed = KEY in [d.key for d in fams]
        assert listed is not hidden, f"{name} {'offers a hidden' if hidden else 'does not offer'} {KEY}"


def test_the_family_is_not_in_the_tools_it_declines():
    """RefMod is H3's, and a token spelled for the job kind would join nothing."""
    from fizgig.web import refmod_studio
    from fizgig.families.registry import workbench_families

    d = get(KEY)
    assert KEY not in [x.key for x in refmod_studio.families()]
    assert KEY not in [x.key for x in workbench_families("refmod")]
    assert "profile" not in d.workbench and "refmod" not in d.workbench


def test_the_engine_is_the_shared_one_with_its_own_prompt_travel(desc):
    """The shared WorkbenchEngine with one change: prompt travel hands both prompts on, for the sampler to
    blend their predictions."""
    from fizgig.sensenova.workbench import SenseNovaWorkbenchEngine
    assert desc.workbench_engine_class() is SenseNovaWorkbenchEngine
    assert issubclass(SenseNovaWorkbenchEngine, WorkbenchEngine)
    own = {k for k in vars(SenseNovaWorkbenchEngine) if not k.startswith("__")}
    assert own == {"interp_waypoints"}


def test_the_workbench_follows_the_samples_tab(desc):
    """The field is only honest once the tabs exist: a CFG family's previews take the Samples tab's
    steps, CFG and negative (workbench.py:169), seeded from this family's own preview values."""
    assert desc.workbench_follows_samples is True
    assert desc.preview_steps and desc.preview_cfg


def test_the_block_panel_covers_the_model_it_ships(desc):
    """42 blocks over the seven LoRA modules each, every one a module the real DiT tree has.

    Built on the meta device: the module tree exists, no weight does, and `block_map(dit)` filters
    to the names it finds there — so a 294 that survives the filter is the proof, not a count from
    the description.
    """
    from fizgig.sensenova.model import SenseNovaGenTransformer2DModel

    with torch.device("meta"):
        dit = SenseNovaGenTransformer2DModel()
    groups = desc.load_driver().block_map(dit)
    blocks = [b for g in groups for b in g.blocks]
    names = {n for n, _ in dit.named_modules()}

    assert len(blocks) == desc.n_blocks == 42
    assert [b.id for b in blocks] == [f"block_{i}" for i in range(42)]
    assert sum(len(b.modules) for b in blocks) == 294          # 42 x the seven block_modules
    for b in blocks:
        assert len(b.modules) == 7, b.id
        for m in b.modules:
            assert m in names, m
    assert blocks[0].modules[0] == "layers.0.self_attn.q_proj"


def test_block_of_names_the_block_and_its_none_outside(desc):
    """The Extract tab's --blocks and --identity both resolve through this, and a wrong id silently
    keeps nothing."""
    drv = desc.load_driver()
    assert drv.block_of("layers.7.self_attn.q_proj") == "block_7"
    assert drv.block_of("layers.41.mlp.down_proj") == "block_41"
    assert drv.block_of("patch_embed.proj") is None


def test_extract_reduces_a_u16_lora_exactly(desc, toy_lora, tmp_path):
    """The delta is rank 2 written at rank 4, so rank 2 must keep 100% of it and nothing may be lost
    along the way."""
    out = str(tmp_path / "u16_rank2.safetensors")
    r = extract_weight_only(desc, toy_lora, out, 2)

    assert r["layers"] == len(MODULES)
    assert r["skipped"] == 0 and r["dropped"] == 0
    assert r["energy"] == pytest.approx(1.0, abs=1e-6)
    assert r["params"] == (2 * IN + OUT * 2) * len(MODULES)     # (rank x in) + (out x rank), per module


def test_the_reduced_file_reads_back_as_this_family(desc, toy_lora, tmp_path):
    """Same key format on the way out as on the way in — the round trip is the contract the Studio's
    Extract tab and the trainer both depend on."""
    out = str(tmp_path / "u16_rank2.safetensors")
    extract_weight_only(desc, toy_lora, out, 2)

    with safe_open(out, "pt") as f:
        pairs = lora_pairs(desc, f.keys())
        assert sorted(p[0] for p in pairs) == sorted(MODULES)
        for _mod, dk, uk, ak in pairs:
            assert f.get_tensor(dk).shape == (2, IN)
            assert f.get_tensor(uk).shape == (OUT, 2)
            assert ak and int(f.get_tensor(ak).item()) == 2
        meta = f.metadata() or {}
    assert meta["ss_network_dim"] == "2"
    assert "ss_fizgig_extract" in meta


def test_extract_can_keep_one_block_group(desc, toy_lora, tmp_path):
    """--blocks picks blocks by id; the rest are dropped, not zeroed."""
    out = str(tmp_path / "u16_block3.safetensors")
    r = extract_weight_only(desc, toy_lora, out, 2, blocks={"block_3": 1.0})

    assert r["layers"] == 2 and r["dropped"] == 2
    with safe_open(out, "pt") as f:
        assert sorted(p[0] for p in lora_pairs(desc, f.keys())) == ["layers.3.mlp.gate_proj",
                                                                    "layers.3.self_attn.q_proj"]


def test_the_weights_profile_reads_the_same_file(desc, toy_lora):
    """Block ids follow the family's block map, so the report's rows are the Studio's sliders."""
    stats = weight_stats(desc, toy_lora)

    assert stats["max_rank"] == SRC_RANK
    assert stats["modules"] == len(MODULES)
    assert sorted(stats["blocks"]) == ["block_3", "block_40", "block_41"]
    assert stats["retained"][2] == pytest.approx(1.0, abs=1e-6)   # rank 2 holds the whole rank-2 delta
    assert stats["rank_for"][0.95] == 2


def test_the_report_and_its_sidecar_are_written(desc, toy_lora, tmp_path):
    """The `<name>.json` sidecar is what the Repair Studio cross-link reads (hash + top_active_blocks)."""
    stats = weight_stats(desc, toy_lora)
    labels = {b.id: b.label for g in desc.load_driver().block_map() for b in g.blocks}
    html, sidecar = write_report(desc, toy_lora, stats, None, str(tmp_path / "prof.html"), labels)

    assert os.path.isfile(html) and os.path.getsize(html) > 1000
    assert os.path.isfile(sidecar) and sidecar.endswith(".json")
    assert labels["block_40"] == "Block 40"
