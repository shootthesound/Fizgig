"""H3 video's Studio save over the LoRA it has loaded (or its donor), which the page offers as a replace: the saver kept
that file mapped while writing it, so on Windows the save failed ("a user-mapped section open")."""
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from fizgig.repair_studio.bake import save_repaired_lora  # noqa: E402
from fizgig.repair_studio.state import BlockState, SliderState  # noqa: E402


def _lora(path):
    sd = {}
    for b in range(3):
        m = f"lora_unet_blocks_{b}_attn_wq"
        sd.update({f"{m}.lora_down.weight": torch.randn(4, 48), f"{m}.lora_up.weight": torch.randn(32, 4),
                   f"{m}.alpha": torch.tensor(4.0)})
    save_file(sd, str(path), metadata={"ss_output_name": path.stem})
    return str(path)


@pytest.mark.parametrize("over", ["primary", "donor"])
def test_saving_over_a_loaded_lora_replaces_it(tmp_path, over):
    p, d = _lora(tmp_path / "primary.safetensors"), _lora(tmp_path / "donor.safetensors")
    state = SliderState(blocks={f"h3blk_{b}": BlockState(b != 1, 0.5, b == 2, 1.0) for b in range(3)})
    elsewhere = str(tmp_path / "new.safetensors")
    save_repaired_lora(p, state, elsewhere, d)
    want = {k: v.clone() for k, v in load_file(elsewhere).items()}
    out = {"primary": p, "donor": d}[over]
    save_repaired_lora(p, state, out, d)
    got = load_file(out)
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
