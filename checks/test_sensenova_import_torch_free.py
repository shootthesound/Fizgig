"""A family description is data and must load in a process that has no model and no torch:
with a `sys.meta_path` finder refusing `torch` and every `torch.*` submodule, importing
`fizgig.families.sensenova_u16` must still give a description that validates, with a readable LoRA
format, both sampling arms and all three role prefs.

The import runs in a fresh interpreter, not in pytest's process, and that is the whole point: by the time
pytest reaches this file another check has already imported torch (`test_families.py`'s H3 clip test loads
`fizgig.minimax.driver`), so an in-process finder would find `torch` sitting in `sys.modules` where
`import torch` resolves from the cache without ever consulting it — a block that silently skips. A new
process has no torch to skip.

Two things this file deliberately does not try. It does not import `fizgig.families.registry` with torch
blocked, because that cannot pass today and the reason is not this family's: `klein.py:7` reaches
`fizgig.training.optimizers`, which does `import torch` at line 30. Registering the family makes the
registry 15 descriptions, not torch-free. And it does not import `fizgig.sensenova.driver` — the model
it builds needs torch — or `fizgig.sensenova.branches`, which since the marker reader moved into the
loader is pure name rules with no imports of its own.
"""
import subprocess
import sys
from pathlib import Path

from fizgig.families import registry

REPO = Path(__file__).resolve().parents[1]

# The probe interpreter's entire program. It installs the block before anything else can import torch,
# then does what its mode asks. `%`-formatting throughout: this is a string, and f-string braces would
# fight the description's own `{prefix}.alpha`.
_PROBE = """
import sys


class BlockTorch:
    # Refuses `torch` and every `torch.*` submodule by name, with a message that cannot be mistaken for a
    # missing package: "No module named torch" would let a box that never had torch pass for a blocked one.
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch is blocked by the test finder (name=%r)" % name)
        return None


mode, src = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)                # ahead of the '' entry -c puts cwd in: repo root has fizgig.py (#379)
sys.meta_path.insert(0, BlockTorch())
if "torch" in sys.modules:
    raise SystemExit("PROBE INVALID: site imported torch before the finder could go in")

if mode == "description":
    from fizgig.families.sensenova_u16 import SENSENOVA_U16 as d

    assert d.validate() == [], d.validate()
    # the LoRA format is readable, not merely present: key() and module_of() are what the writers read
    assert (d.lora.down, d.lora.up) == ("lora_down", "lora_up"), d.lora
    assert d.lora.file_prefix == "diffusion_model.", d.lora.file_prefix
    assert d.lora.kohya is False, d.lora.kohya
    assert d.lora.alpha_key == "{prefix}.alpha", d.lora.alpha_key
    assert len(d.lora.block_modules) == 7, d.lora.block_modules
    assert d.lora.key(3, "self_attn.q_proj", "down") == (
        "diffusion_model.layers.3.self_attn.q_proj.lora_down.weight"), d.lora.key_template
    assert d.lora.module_of("diffusion_model.layers.7.self_attn.q_proj.lora_down.weight") == (
        "layers.7.self_attn.q_proj")
    assert d.lora.module_of("diffusion_model.layers.7.self_attn.q_proj.lora_up.weight") is None
    # both sampling arms, readable: 50 steps at CFG 4, and the 8-step adapter at CFG 1, both euler/simple
    assert len(d.sampling) == 2, [s.name for s in d.sampling]
    assert [(s.steps, s.cfg, s.sampler, s.scheduler) for s in d.sampling] == [
        (50, 4.0, "euler", "simple"), (8, 1.0, "euler", "simple")], [(s.name, s.steps, s.cfg) for s in d.sampling]
    # the three role prefs resolve, and the two parts that ship inside the checkpoint fall through to it
    assert (d.pref_for("dit"), d.pref_for("vae"), d.pref_for("text_encoder")) == (
        "sensenova_u16_dit", "sensenova_u16_vae", "sensenova_u16_text_encoder")
    def look(key):
        return "/m/one.safetensors" if key == "sensenova_u16_dit" else ""
    for role in ("dit", "vae", "text_encoder"):
        assert d.model_path(role, look) == "/m/one.safetensors", role
    # a second import hands back the same description, not a second copy of it
    import fizgig.families.sensenova_u16 as again
    assert again.SENSENOVA_U16 is d
    assert "torch" not in sys.modules, sorted(k for k in sys.modules if k.startswith("torch"))
    print("TORCH_FREE_OK")

elif mode == "scratch":
    # a description-shaped module that reaches for torch at its top level must be refused, and named
    sys.path.insert(0, sys.argv[3])
    try:
        __import__(sys.argv[4])
    except ImportError as exc:
        print("REJECTED %s: %s" % (sys.argv[4], exc))
    else:
        print("IMPORTED-ANYWAY %s" % sys.argv[4])
    assert "torch" not in sys.modules
    print("STILL_BLOCKED")

elif mode == "submodule":
    # the `torch.*` branch, tested where refusing bare torch cannot reach it: pretend torch itself is
    # already loaded, so the only lookup left to the finder is the submodule's. The stand-in needs a
    # __path__ to count as a package — without one Python answers "'torch' is not a package" itself and
    # never consults the finder, which is a pass that proves nothing.
    import types
    stand_in = types.ModuleType("torch")
    stand_in.__path__ = []
    sys.modules["torch"] = stand_in
    for name in ("torch.nn", "torch._C"):
        try:
            __import__(name)
        except ImportError as exc:
            print("BLOCKED %s: %s" % (name, exc))
        else:
            print("IMPORTED-ANYWAY %s" % name)
    try:
        from torch import nn
    except ImportError as exc:
        print("BLOCKED from-torch: %s" % exc)
    else:
        print("IMPORTED-ANYWAY from-torch")
    assert "torch" not in sys.modules or sys.modules["torch"] is stand_in
"""


def _probe(mode, *extra):
    """The probe in a fresh interpreter: (returncode, everything it printed)."""
    r = subprocess.run([sys.executable, "-c", _PROBE, mode, str(REPO / "src"), *extra],
                       capture_output=True, text=True, timeout=180, cwd=str(REPO))
    return r.returncode, r.stdout + r.stderr


def test_description_imports_with_torch_blocked():
    code, out = _probe("description")
    assert code == 0, out
    assert "TORCH_FREE_OK" in out, out


def test_the_finder_blocks_a_description_that_imports_torch(tmp_path):
    """The failure half of the proof: a module that does `import torch` at top level is refused with the
    module named, so the finder is shown to block rather than to be bypassed by the sys.modules cache."""
    # tmp_path is a fresh per-test directory, so the scratch module is temporary by construction:
    # never in checks/ or src/fizgig/families/, and no cleanup needed.
    scratch = tmp_path / "sensenova_scratch_torchy.py"
    scratch.write_text(
        "import torch  # at the top level, exactly as a description must not\n"
        "from fizgig.families.description import FamilyDescription\n"
        "SENSENOVA_SCRATCH = FamilyDescription(key='sensenova_scratch', arch_id='sensenova_scratch',\n"
        "                                      display_name='Scratch', gui_label='Scratch')\n")
    code, out = _probe("scratch", str(tmp_path), "sensenova_scratch_torchy")
    assert code == 0, out
    assert "REJECTED sensenova_scratch_torchy:" in out, out
    assert "blocked by the test finder" in out, out      # the finder raised, not a missing package
    assert "IMPORTED-ANYWAY" not in out, out
    assert "STILL_BLOCKED" in out, out


def test_the_finder_blocks_torch_submodules_not_just_bare_torch():
    """`torch.*` is refused, not just bare `torch` — and by the finder: each refusal carries its own
    message, so Python's "'torch' is not a package" shortcut cannot stand in for it."""
    code, out = _probe("submodule")
    assert code == 0, out
    assert out.count("BLOCKED ") == 3, out               # torch.nn, torch._C, and `from torch import nn`
    assert "blocked by the test finder (name='torch.nn')" in out, out
    assert "blocked by the test finder (name='torch._C')" in out, out
    assert "IMPORTED-ANYWAY" not in out, out
    assert "not a package" not in out, out


def test_torch_is_importable_when_no_finder_is_installed():
    """The control: this box does have torch, so every block above is the finder's doing. Without it, all
    three assertions would hold just as well on a box that never had torch, and prove nothing."""
    r = subprocess.run([sys.executable, "-c", "import torch; print('TORCH_PRESENT', torch.__version__)"],
                       capture_output=True, text=True, timeout=180, cwd=str(REPO))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TORCH_PRESENT" in r.stdout, r.stdout + r.stderr


# ---- the registry side: the family is live, once, and reachable by both of its names ------------------

def test_the_family_is_in_training_families():
    keys = [d.key for d in registry.training_families()]
    hidden = registry.get("sensenova_u16").hidden  # hidden: registered and trainable, not in the Base Model list
    assert keys.count("sensenova_u16") == (0 if hidden else 1)   # a list: a double registration would show
    assert list(registry.FAMILIES).count("sensenova_u16") == 1


def test_the_arch_id_resolves_through_by_arch_id():
    d = registry.by_arch_id("sensenovau16")
    assert d is not None and d.key == "sensenova_u16"
    assert registry.get("sensenova_u16") is d     # the two lookups find the one description
