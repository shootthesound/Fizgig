"""Checks for experimental Krea 2 outer-loop block microbatch accumulation (--block_outer_accum)."""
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
from fizgig.families.registry import get as get_family, training_families  # noqa: E402
from fizgig.krea2 import attention as ka  # noqa: E402
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT  # noqa: E402
from fizgig.krea2.offloading import BlockSwapConfig  # noqa: E402
from fizgig.krea2.sampling import gather_valid_text  # noqa: E402


class _FakePrior:
    def __init__(self, net, weight=0.5):
        self.net = net
        self.weight = weight

    def base(self, forward):
        try:
            self.net.set_trainable_multiplier(0.0)
            with torch.no_grad():
                return forward().detach().float()
        finally:
            self.net.set_trainable_multiplier(1.0)


class TestBlockOuterAccum(unittest.TestCase):
    def test_form_default_off_krea2_only_and_launch_flag(self):
        self.assertFalse(form.DEFAULTS["BLOCK_OUTER_ACCUM"])
        for desc in training_families():
            keys = {r["key"] for s in form.form(desc)["sections"] for r in s["rows"]}
            if desc.key == "krea2":
                self.assertIn("BLOCK_OUTER_ACCUM", keys)
            else:
                self.assertNotIn("BLOCK_OUTER_ACCUM", keys)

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
        self.assertNotIn("--block_outer_accum", launch.train_command(desc, st_off, plan))

        st_on = form.inputs(desc, {**base, "BLOCK_OUTER_ACCUM": True}, models=models, python="py",
                            repo_dir=".", image_folder="d", cache_root="c", samples_dir="s")
        st_on["DATASET_CONFIG"] = "ds.toml"
        self.assertIn("--block_outer_accum", launch.train_command(desc, st_on, plan))

    def test_train_cli_parser_block_outer_accum_flag(self):
        from fizgig.families import train as train_mod

        parser = train_mod.setup_parser()
        base_args = [
            "--family", "krea2",
            "--dit", "d.safetensors",
            "--dataset_config", "ds.toml",
            "--output_dir", "out",
            "--output_name", "t",
        ]
        self.assertFalse(parser.parse_args(base_args).block_outer_accum)
        self.assertTrue(parser.parse_args([*base_args, "--block_outer_accum"]).block_outer_accum)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for outer-loop block accum parity")
    def test_cuda_outer_accum_stream_swap_compile_and_prior_parity(self):
        find_host_compiler()
        dev = torch.device("cuda")
        drv = get_family("krea2").load_driver()
        cfg = SingleMMDiTConfig(
            features=256, tdim=64, txtdim=128, heads=8, kvheads=2,
            multiplier=4, layers=4, patch=2, channels=16,
            txtheads=4, txtkvheads=4, txtlayers=4,
        )

        torch.manual_seed(17)
        dit_ref = SingleStreamDiT(cfg).to(dev, torch.bfloat16)
        base_sd = {k: v.cpu().clone() for k, v in dit_ref.state_dict().items()}
        for p in dit_ref.parameters():
            p.requires_grad_(False)
        dit_ref.enable_gradient_checkpointing(True)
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
            torch._dynamo.reset()
            drv.enable_native_gqa(dit_test, True)
            drv.compile_blocks(dit_test, boundary="outside", blocks_to_swap=2)

            specs = ((16, 16, 13), (16, 20, 29), (20, 16, 41))
            micros = []
            for h, w, vtxt in specs:
                lat = torch.randn(1, 16, h, w, dtype=torch.bfloat16)
                raw_ctx = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16)
                raw_m = torch.zeros(1, 64, dtype=torch.bool)
                raw_m[:, :vtxt] = True
                ctx, txtm = gather_valid_text(raw_ctx, raw_m)
                lm = torch.rand(1, 1, h, w, dtype=torch.float32) * 0.9 + 0.1
                micros.append((lat, {"hidden_states": ctx[0], "attention_mask": txtm[0]}, lm))

            accum = len(micros)
            prior_ref = _FakePrior(net_ref, weight=0.5)
            prior_test = _FakePrior(net_test, weight=0.5)

            # Reference: standard step-by-step accumulation
            ka.NATIVE_GQA = True
            for p in net_ref.parameters():
                p.grad = None
            gen_ref = torch.Generator().manual_seed(99)
            ref_losses = []
            for idx, (lat, cond, lm) in enumerate(micros):
                l_ref, _ = drv.training_loss(
                    dit_ref, lat.to(dev), {k: v[None].to(dev) for k, v in cond.items()}, gen_ref,
                    loss_mask=lm.to(dev), prior=(prior_ref if idx != 1 else None),
                )
                (l_ref * (0.8 / accum)).backward()
                ref_losses.append(float(l_ref.detach()))

            # Experimental: outer-loop over blocks, inner-loop over micro-batches
            for p in net_test.parameters():
                p.grad = None
            gen_test = torch.Generator().manual_seed(99)
            items = [
                {
                    "latents": lat,
                    "cond": {k: v[None] for k, v in cond.items()},
                    "loss_mask": lm.to(dev),
                    "prior": (prior_test if idx != 1 else None),
                    "loss_weight": 0.8 / accum,
                }
                for idx, (lat, cond, lm) in enumerate(micros)
            ]
            outs = drv.training_loss_outer_accum(dit_test, items, device=dev, generator=gen_test, accum=accum)
            test_losses = [float(l_v) for l_v, _ in outs]

            for r_l, t_l in zip(ref_losses, test_losses):
                self.assertAlmostEqual(t_l, r_l, delta=2e-3)

            ref_grads = torch.cat([p.grad.float().flatten().cpu() for p in net_ref.parameters()])
            test_grads = torch.cat([p.grad.float().flatten().cpu() for p in net_test.parameters()])
            cos = torch.nn.functional.cosine_similarity(test_grads, ref_grads, dim=0).item()
            max_diff = (test_grads - ref_grads).abs().max().item()
            self.assertGreater(cos, 0.9999)
            self.assertLess(max_diff, 5e-3)
            self.assertFalse(dit_test.offloader._manual_backward)

            # Standard forward still works cleanly afterwards
            l_after, _ = drv.training_loss(
                dit_test, micros[0][0].to(dev), {k: v[None].to(dev) for k, v in micros[0][1].items()}, gen_test
            )
            self.assertTrue(torch.isfinite(l_after).item())
        finally:
            ka.NATIVE_GQA = old_gqa
            ka.COMPILED_BLOCKS = old_cb


if __name__ == "__main__":
    unittest.main()
