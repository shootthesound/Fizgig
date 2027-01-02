"""Extract, From a fine-tune, reads an fp8 checkpoint that keeps a scale beside each weight (Klein's own fp8 base): the
LoRA is the change the fine-tune made. Its numbers used to be taken as the weights, and the LoRA came out thousands of
times too strong and unrelated to the change, with no error."""
import pytest
import torch
from safetensors.torch import load_file, save_file

from fizgig.extraction.model_diff import extract_diff_loras

K = "double_blocks.0.img_attn.proj"


def _files(tmp_path, suffix, rows=False, tuned_fp8=False):
    """(base, tuned, the real change): a low-rank change on a weight, the base stored as scaled fp8."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 48, generator=g) * 0.05
    d = torch.randn(64, 4, generator=g) @ torch.randn(4, 48, generator=g) * 0.01

    def fp8(x):
        s = (x.abs().amax(1, keepdim=True) if rows else x.abs().max()) / 448.0
        return {f"{K}.weight": (x / s).to(torch.float8_e4m3fn), f"{K}.{suffix}": s.contiguous().clone()}
    save_file(fp8(w), tmp_path / "base.safetensors")
    save_file(fp8(w + d) if tuned_fp8 else {f"{K}.weight": (w + d).to(torch.bfloat16)}, tmp_path / "tuned.safetensors")
    return tmp_path / "base.safetensors", tmp_path / "tuned.safetensors", d


@pytest.mark.parametrize("suffix, rows, tuned_fp8", [("weight_scale", False, False), ("scale_weight", False, False),
                                                     ("weight_scale", True, False), ("weight_scale", False, True)])
def test_the_lora_is_the_change(tmp_path, suffix, rows, tuned_fp8):
    base, tuned, d = _files(tmp_path, suffix, rows, tuned_fp8)
    out = extract_diff_loras(str(base), str(tuned), str(tmp_path / "out"), [8], device="cpu")
    sd = load_file(out[0])
    got = sd["lora_unet_double_blocks_0_img_attn_proj.lora_up.weight"].float() @ \
        sd["lora_unet_double_blocks_0_img_attn_proj.lora_down.weight"].float()
    assert float((got - d).norm() / d.norm()) < 0.1


def test_a_scale_it_cannot_read_is_an_error(tmp_path):
    base, tuned, _d = _files(tmp_path, "weight_scale")
    sd = load_file(base)
    sd[f"{K}.weight_scale"] = torch.ones(64, 2, 1)
    save_file(sd, tmp_path / "b2.safetensors")
    with pytest.raises(RuntimeError, match="fp8 scale"):
        extract_diff_loras(str(tmp_path / "b2.safetensors"), str(tuned), str(tmp_path / "out"), [8], device="cpu")
