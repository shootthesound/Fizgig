"""Checks for Krea 2 native GQA FlashAttention (unmasked exact trim, no KV repeat, no 256-pad)."""
import os
import sys
import types
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch  # noqa: E402
from fizgig.families.compile import find_host_compiler  # noqa: E402
from fizgig.families.lora import FamilyLoRA  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.krea2 import attention as ka  # noqa: E402
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT  # noqa: E402
from fizgig.krea2.offloading import BlockSwapConfig  # noqa: E402
from fizgig.krea2.sampling import gather_valid_text  # noqa: E402


class TestNativeGQA(unittest.TestCase):
    def test_form_default_off_and_launch_flag(self):
        self.assertFalse(form.DEFAULTS["NATIVE_GQA"])
        desc = get_family("krea2")
        plan = types.SimpleNamespace(
            precision="bf16", blocks_to_swap=26, dirs=[], files=[],
            compiled=True, checkpoints=False, preview_checkpoint_cache=False, preview_int8=False,
        )
        base = {**form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t"}
        models = {"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"}

        st_off = form.inputs(desc, base, models=models, python="py", repo_dir=".", image_folder="d",
                             cache_root="c", samples_dir="s")
        st_off["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--native_gqa", launch.train_command(desc, st_off, plan))

        st_on = form.inputs(desc, {**base, "NATIVE_GQA": True}, models=models, python="py",
                            repo_dir=".", image_folder="d", cache_root="c", samples_dir="s")
        st_on["DATASET_CONFIG"] = "ds.toml"
        self.assertIn("--native_gqa", launch.train_command(desc, st_on, plan))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for native GQA compile parity")
    def test_cuda_native_gqa_varying_caption_lengths_parity(self):
        find_host_compiler()
        dev = torch.device("cuda")
        drv = get_family("krea2").load_driver()
        cfg = SingleMMDiTConfig(
            features=256, tdim=64, txtdim=128, heads=8, kvheads=2,
            multiplier=4, layers=4, patch=2, channels=16,
            txtheads=4, txtkvheads=4, txtlayers=4,
        )

        torch.manual_seed(7)
        dit_ref = SingleStreamDiT(cfg).to(dev, torch.bfloat16)
        base_sd = {k: v.cpu().clone() for k, v in dit_ref.state_dict().items()}
        for p in dit_ref.parameters():
            p.requires_grad_(False)
        net_ref = FamilyLoRA(dit_ref, drv, device=dev)
        net_ref.add_trainable(8, 8.0)
        for p in net_ref.parameters():
            if p.shape[0] != 8:
                nn.init.normal_(p, std=0.02)

        dit_test = SingleStreamDiT(cfg).to("cpu", torch.bfloat16)
        dit_test.load_state_dict(base_sd, strict=True)
        for p in dit_test.parameters():
            p.requires_grad_(False)
        dit_test.enable_block_swap(
            2, BlockSwapConfig(dev, supports_backward=True, h2d_only=True, ring_size=2, use_pinned_memory=True)
        )
        dit_test.move_to_device_except_swap_blocks(dev)
        dit_test.switch_block_swap_for_training()
        dit_test.enable_gradient_checkpointing(True)
        net_test = FamilyLoRA(dit_test, drv, device=dev)
        net_test.add_trainable(8, 8.0)
        for p_dst, p_src in zip(net_test.parameters(), net_ref.parameters()):
            p_dst.data.copy_(p_src.data)

        old_gqa, old_cb = ka.NATIVE_GQA, ka.COMPILED_BLOCKS
        try:
            ka.NATIVE_GQA = False
            ka.COMPILED_BLOCKS = False

            # Compile dit_test with NATIVE_GQA enabled
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            drv.enable_native_gqa(dit_test, True)
            drv.compile_blocks(dit_test, boundary="outside", blocks_to_swap=2)

            for img_len, valid_txt in ((64, 13), (64, 16), (64, 20), (64, 37), (96, 41), (96, 48)):
                img = torch.randn(1, img_len, 64, device=dev, dtype=torch.bfloat16)
                raw_ctx = torch.randn(1, 64, 4, 128, device=dev, dtype=torch.bfloat16)
                raw_m = torch.zeros(1, 64, device=dev, dtype=torch.bool)
                raw_m[:, :valid_txt] = True
                ctx, txtm = gather_valid_text(raw_ctx, raw_m)
                t = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
                pos = torch.zeros(1, img_len + ctx.shape[1], 3, device=dev, dtype=torch.float32)
                mask = torch.cat([torch.ones(1, img_len, device=dev, dtype=torch.bool), txtm], dim=1)

                # Reference with NATIVE_GQA=False
                ka.NATIVE_GQA = False
                ka.COMPILED_BLOCKS = False
                for p in net_ref.parameters():
                    if p.grad is not None:
                        p.grad = None
                out_ref = dit_ref(img, ctx, t, pos, mask)
                out_ref.float().pow(2).mean().backward()

                # Compiled with NATIVE_GQA=True
                ka.NATIVE_GQA = True
                ka.COMPILED_BLOCKS = True
                for p in net_test.parameters():
                    if p.grad is not None:
                        p.grad = None
                out_t = dit_test(img, ctx, t, pos, mask)
                out_t.float().pow(2).mean().backward()

                cos_out = torch.nn.functional.cosine_similarity(
                    out_t.float().flatten(), out_ref.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_out, 0.9999)
                max_g = max(
                    (p1.grad - p0.grad).abs().max().item()
                    for p1, p0 in zip(net_test.parameters(), net_ref.parameters())
                )
                self.assertLess(max_g, 5e-3)

            # 4 blocks across 6 distinct (img_len, valid_txt) shapes should compile at most 2 graphs per block
            # (8-aligned vs unaligned), never recompiling per caption length.
            self.assertLessEqual(torch._dynamo.utils.counters["frames"]["ok"], 8)
        finally:
            ka.NATIVE_GQA = old_gqa
            ka.COMPILED_BLOCKS = old_cb


if __name__ == "__main__":
    unittest.main()
