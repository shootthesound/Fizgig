"""Anima 2.9B (#410) and Anima Turbo previews: the Anima driver reads its block count from the file, refuses the other
family's file by name, and a LoRA's family follows its blocks (a 28-block file stays Anima, a 40-block one is 2.9B)."""
import pytest
import torch
from safetensors.torch import save_file

from fizgig.anima.driver import block_count
from fizgig.families.registry import family_of_lora, get


def test_block_count_from_the_weight_names():
    assert block_count([f"blocks.{i}.mlp.layer1.weight" for i in range(40)] + ["llm_adapter.x"]) == 40
    assert block_count([f"blocks.{i}.self_attn.q_proj.weight" for i in range(28)]) == 28
    assert block_count(["llm_adapter.x"]) == 0


def _dit_file(tmp_path, n):
    p = tmp_path / f"dit{n}.safetensors"
    save_file({f"net.blocks.{i}.mlp.layer2.weight": torch.zeros(1) for i in range(n)}, str(p))
    return str(p)


@pytest.mark.parametrize("key,n,other", [("anima", 40, "Anima 2.9B"), ("anima_29b", 28, "Anima")])
def test_the_other_familys_file_is_named(tmp_path, key, n, other):
    drv = get(key).load_driver()
    with pytest.raises(RuntimeError, match=f"pick {other} on the Training tab"):
        drv.load_dit(_dit_file(tmp_path, n), "cpu")


def _lora(tmp_path, n):
    p = tmp_path / f"lora{n}.safetensors"
    sd = {}
    for i in range(n):
        for m in ("self_attn_q_proj", "mlp_layer1"):
            sd[f"lora_unet_blocks_{i}_{m}.lora_down.weight"] = torch.zeros(2, 4)
            sd[f"lora_unet_blocks_{i}_{m}.lora_up.weight"] = torch.zeros(4, 2)
    save_file(sd, str(p))
    return str(p)


def test_a_loras_family_follows_its_blocks(tmp_path):
    assert family_of_lora(_lora(tmp_path, 28)).key == "anima"
    assert family_of_lora(_lora(tmp_path, 40)).key == "anima_29b"


def test_previews():
    anima, big = get("anima"), get("anima_29b")
    ck = anima.preview_checkpoint()
    assert ck is not None and ck[0].path.endswith("anima-turbo-v1.2.safetensors") and ck[1].cfg == 1.0
    assert anima.train_preview_checkpoint and anima.preview_speed() is not None
    # the Turbo checkpoint and LoRA are 28-block files: 2.9B previews on itself
    assert big.preview_checkpoint() is None and big.preview_speed() is None and not big.train_preview_checkpoint
    assert [m.same_as for m in big.model_files if m.role in ("vae", "text_encoder")] == ["anima_vae",
                                                                                      "anima_text_encoder"]
