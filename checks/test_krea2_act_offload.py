"""Checks for Krea 2 hybrid activation offloading, dynamic planner, async unpack, and toggle wiring."""
import copy
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fizgig import user_data  # noqa: E402
from fizgig.families.krea2 import KREA2  # noqa: E402
from fizgig.families.lora import FamilyLoRA  # noqa: E402
from fizgig.krea2 import act_offloading as aoff  # noqa: E402
from fizgig.krea2 import attention as krea_attn  # noqa: E402
from fizgig.krea2.driver import Krea2Driver  # noqa: E402
from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT  # noqa: E402
from fizgig.krea2.offloading import BlockSwapConfig, LoRAStreamOffloader  # noqa: E402


def _tiny_dit():
    cfg = SingleMMDiTConfig(
        features=256,
        tdim=64,
        txtdim=128,
        heads=4,
        multiplier=4,
        layers=6,
        patch=2,
        channels=16,
        bias=False,
        theta=1e3,
        kvheads=2,
        txtlayers=4,
        txtheads=4,
        txtkvheads=4,
    )
    dit = SingleStreamDiT(cfg, attn_mode="torch", split_attn=False).to(torch.bfloat16)
    dit.eval().requires_grad_(False)
    return dit


class TestKrea2ActOffloadPlannerAndWiring(unittest.TestCase):
    def test_dynamic_planner_adapts_to_vram_ram_and_resolution(self):
        # 16 GB RTX 4080 Windows @ 1 MP (max_seq_len=4099), 9.5 GiB free VRAM after load, 70 GiB RAM, 2.62 GiB upcoming:
        # Pure offload-only keeps k_gpu=0 so VRAM stays flat (~0.79 GiB fixed ring)
        p_off_only = aoff.plan_hybrid_blocks(
            28, 4099, batch_size=1, free_vram_gb=9.5, avail_ram_gb=70.0,
            upcoming_vram_gb=2.62, spec="offload", platform="win32",
        )
        self.assertEqual((p_off_only.n_ckpt, p_off_only.n_offload, p_off_only.k_gpu), (0, 28, 0))
        self.assertEqual(p_off_only.mode_for(0), "swiglu_offload")
        self.assertEqual(p_off_only.mode_for(27), "swiglu_offload")

        # Auto on 16 GB Windows @ 1 MP stays conservative so 16 GB WDDM VRAM never overflows
        p16 = aoff.plan_hybrid_blocks(
            28, 4099, batch_size=1, free_vram_gb=9.5, avail_ram_gb=70.0,
            upcoming_vram_gb=2.62, spec="auto", platform="win32",
        )
        self.assertTrue(p16.active)
        self.assertLessEqual(p16.k_gpu, 1)
        self.assertEqual(p16.n_ckpt + p16.n_offload + p16.k_gpu, 28)

        # Same card at 0.5 MP (max_seq_len=2048): more tail blocks fit in GPU VRAM
        p16_half = aoff.plan_hybrid_blocks(
            28, 2048, batch_size=1, free_vram_gb=9.5, avail_ram_gb=70.0,
            upcoming_vram_gb=2.62, spec="auto", platform="win32",
        )
        self.assertGreater(p16_half.k_gpu, p16.k_gpu)
        self.assertEqual(p16_half.mode_for(27), "full_gpu")

        # Big 48 GB card: all 28 blocks fit uncheckpointed in VRAM, 0 offloaded
        p48 = aoff.plan_hybrid_blocks(
            28, 3840, batch_size=1, free_vram_gb=38.0, avail_ram_gb=70.0,
            upcoming_vram_gb=1.75, spec="auto", platform="linux",
        )
        self.assertEqual(p48.k_gpu, 28)
        self.assertEqual(p48.n_offload, 0)

        # Tight host RAM (12 GiB avail): caps n_offload safely so remaining prefix stays full_ckpt
        p_lowram = aoff.plan_hybrid_blocks(
            28, 3840, batch_size=1, free_vram_gb=9.5, avail_ram_gb=12.0,
            upcoming_vram_gb=2.62, spec="offload", platform="win32",
        )
        self.assertLess(p_lowram.n_offload, 10)
        self.assertGreater(p_lowram.n_ckpt, 0)
        self.assertEqual(p_lowram.k_gpu, 0)

        # gpu-only mode: zero PCIe activation offload
        p_gpu = aoff.plan_hybrid_blocks(
            28, 3840, batch_size=1, free_vram_gb=11.0, avail_ram_gb=70.0,
            upcoming_vram_gb=2.62, spec="gpu", platform="win32",
        )
        self.assertEqual(p_gpu.n_offload, 0)
        self.assertGreater(p_gpu.k_gpu, 0)

        # Decoupled explicit tail + auto offload ('offload:auto,gpu:2')
        p_comb = aoff.plan_hybrid_blocks(
            28, 3840, free_vram_gb=9.5, avail_ram_gb=70.0, spec="offload:auto,gpu:2",
        )
        self.assertEqual((p_comb.n_ckpt, p_comb.n_offload, p_comb.k_gpu), (0, 26, 2))

        # Decoupled explicit tail only ('gpu:3')
        p_tail3 = aoff.plan_hybrid_blocks(
            28, 3840, free_vram_gb=9.5, avail_ram_gb=70.0, spec="gpu:3",
        )
        self.assertEqual((p_tail3.n_ckpt, p_tail3.n_offload, p_tail3.k_gpu), (25, 0, 3))

        # Manual override
        p_man = aoff.plan_hybrid_blocks(
            28, 3840, free_vram_gb=9.5, avail_ram_gb=70.0, spec="offload:20,gpu:5",
        )
        self.assertEqual((p_man.n_ckpt, p_man.n_offload, p_man.k_gpu), (3, 20, 5))

        # Off
        p_off = aoff.plan_hybrid_blocks(28, 3840, free_vram_gb=9.5, avail_ram_gb=70.0, spec="off")
        self.assertFalse(p_off.active)

    def test_decoupled_ui_launch_and_env_wiring(self):
        from fizgig.families import form as fam_form, launch as fam_launch
        from fizgig.web import server

        # Old global Preferences key should be gone (controls live in Memory & Precision now)
        self.assertNotIn("krea2_act_offload", server.PREF_DEFAULTS)
        self.assertNotIn("krea2_act_offload", server.SETTING_PREFS)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src", "fizgig", "web", "static", "app.js"), encoding="utf-8") as f:
            js = f.read()
        self.assertNotIn('tick("krea2_act_offload"', js)

        # Krea 2 Memory & Precision form exposes both decoupled controls right beside NATIVE_GQA
        self.assertTrue(KREA2.swiglu_act_offload)
        spec_form = fam_form.form(KREA2)
        mem = next(s for s in spec_form["sections"] if s["id"] == "memory")
        row_keys = [r["key"] for r in mem["rows"]]
        self.assertIn("SWIGLU_ACT_OFFLOAD", row_keys)
        self.assertIn("UNCKPT_TAIL_BLOCKS", row_keys)
        self.assertEqual(row_keys.index("SWIGLU_ACT_OFFLOAD"), row_keys.index("NATIVE_GQA") + 1)
        self.assertEqual(row_keys.index("ACT_OFFLOAD_4BIT"), row_keys.index("NATIVE_GQA") + 2)
        self.assertEqual(row_keys.index("UNCKPT_TAIL_BLOCKS"), row_keys.index("NATIVE_GQA") + 3)

        # Both controls hide automatically when send_only_swap is off (matching SWAP_RING_SIZE)
        r_off = fam_form.state(KREA2, {}, send_only=False)
        self.assertIn("SWIGLU_ACT_OFFLOAD", r_off["hidden"])
        self.assertIn("UNCKPT_TAIL_BLOCKS", r_off["hidden"])
        r_on = fam_form.state(KREA2, {}, send_only=True)
        self.assertNotIn("SWIGLU_ACT_OFFLOAD", r_on["hidden"])
        self.assertNotIn("UNCKPT_TAIL_BLOCKS", r_on["hidden"])

        # Resolver covers all 4 decoupled combinations + env var override
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FIZGIG_KREA2_ACT_OFFLOAD", None)
            self.assertEqual(aoff.resolve_act_offload_spec(), "off")
            self.assertEqual(aoff.resolve_act_offload_spec(swiglu_act_offload=True), "offload")
            self.assertEqual(aoff.resolve_act_offload_spec(unckpt_tail_blocks="Auto"), "gpu")
            self.assertEqual(aoff.resolve_act_offload_spec(unckpt_tail_blocks="3"), "gpu:3")
            self.assertEqual(
                aoff.resolve_act_offload_spec(swiglu_act_offload=True, unckpt_tail_blocks="Auto"),
                "auto",
            )
            self.assertEqual(
                aoff.resolve_act_offload_spec(swiglu_act_offload=True, unckpt_tail_blocks="2"),
                "offload:auto,gpu:2",
            )
            os.environ["FIZGIG_KREA2_ACT_OFFLOAD"] = "0"
            self.assertEqual(
                aoff.resolve_act_offload_spec(swiglu_act_offload=True, unckpt_tail_blocks="3"),
                "off",
            )
            os.environ["FIZGIG_KREA2_ACT_OFFLOAD"] = "offload:20,gpu:6"
            self.assertEqual(aoff.resolve_act_offload_spec(), "offload:20,gpu:6")

        # Launch helper normalization
        self.assertEqual(fam_launch._unckpt_tail_blocks("Off (0)"), "0")
        self.assertEqual(fam_launch._unckpt_tail_blocks("Auto"), "auto")
        self.assertEqual(fam_launch._unckpt_tail_blocks("4"), "4")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for real stream offload test")
class TestKrea2HybridActOffloadCUDA(unittest.TestCase):
    def _run_e2e(self, compiled: bool, spec: str = "offload:4,gpu:2", expected_plan=(0, 4, 2)):
        torch.manual_seed(42)
        device = torch.device("cuda")
        krea_attn.NATIVE_GQA = True
        driver = Krea2Driver()
        driver.description = KREA2

        # Reference unswapped, standard gradient-checkpointed DiT
        ref_dit = _tiny_dit().to(device)
        ref_dit.enable_gradient_checkpointing()
        ref_net = FamilyLoRA(ref_dit, driver, device=device)
        ref_net.add_trainable(rank=8, alpha=8)
        with torch.no_grad():
            for p in ref_net.parameters():
                p.normal_(0, 0.02)
        ref_dit.train()

        # Test DiT: exact weight copy + LoRAStreamOffloader (compressed) + decoupled Act Offload
        base_cpu = _tiny_dit()
        base_cpu.load_state_dict({
            k.replace(".base.", "."): v.cpu()
            for k, v in ref_dit.state_dict().items()
            if ".adapters." not in k
        })
        if compiled:
            driver.compile_blocks(ref_dit, boundary="outside", blocks_to_swap=0)
        base_cpu.enable_gradient_checkpointing()
        base_cpu.enable_block_swap(
            4,
            BlockSwapConfig(device, supports_backward=True, h2d_only=True, ring_size=3,
                            use_pinned_memory=True, bf16_compress=True, debug=True),
        )
        base_cpu.move_to_device_except_swap_blocks(device)
        base_cpu.switch_block_swap_for_training()
        hyb_net = FamilyLoRA(base_cpu, driver, device=device)
        hyb_net.add_trainable(rank=8, alpha=8)
        with torch.no_grad():
            for p_dst, p_src in zip(hyb_net.parameters(), ref_net.parameters()):
                p_dst.copy_(p_src)
        base_cpu.train()

        # Force low threshold so tiny test tensors ARE actually offloaded through pinned RAM + GPU ring!
        with mock.patch.object(aoff, "_MIN_OFFLOAD_BYTES", 1024):
            if compiled:
                from fizgig.families.compile import ready_to_compile
                self.assertTrue(ready_to_compile(4, False, allow_stream_swap=True))
            plan = aoff.apply_krea2_hybrid_act_offload(
                base_cpu,
                max_seq_len=256,
                batch_size=1,
                compiled=compiled,
                fullgraph=True,
                spec=spec,
            )
            self.assertIsNotNone(plan)
            self.assertEqual((plan.n_ckpt, plan.n_offload, plan.k_gpu), expected_plan)
            self.assertIsNotNone(base_cpu._act_offloader)
            base_cpu._act_offloader.min_bytes = 1024

        # Run 3 steps with VARYING sequence lengths (dynamic L) and check output + LoRA grad match!
        for step, (h_lat, w_lat, txt_len) in enumerate([(16, 16, 20), (20, 16, 36), (12, 16, 12)]):
            img_lat = torch.randn(1, 16, h_lat, w_lat, device=device, dtype=torch.bfloat16)
            t = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
            h_txt = torch.randn(1, txt_len, 4, 128, device=device, dtype=torch.bfloat16)
            m_txt = torch.ones(1, txt_len, device=device, dtype=torch.bool)
            cond = {"hidden_states": h_txt, "attention_mask": m_txt}

            # Reference
            for p in ref_net.parameters():
                p.grad = None
            out_ref = driver._forward(ref_dit, img_lat, t, cond)
            out_ref.float().pow(2).mean().backward()
            ref_grads = [p.grad.detach().clone() for p in ref_net.parameters()]

            # Hybrid
            for p in hyb_net.parameters():
                p.grad = None
            out_hyb = driver._forward(base_cpu, img_lat, t, cond)
            out_hyb.float().pow(2).mean().backward()
            torch.cuda.synchronize()
            hyb_grads = [p.grad.detach().clone() for p in hyb_net.parameters()]

            out_rel = float((out_ref.detach().float() - out_hyb.detach().float()).norm()
                            / out_ref.detach().float().norm().clamp_min(1e-8))
            self.assertLess(out_rel, 1e-2, f"compiled={compiled} step={step} out rel_err={out_rel}")

            max_grad_rel = 0.0
            min_cos = 1.0
            for g_r, g_h in zip(ref_grads, hyb_grads):
                denom = float(g_r.float().norm())
                if denom > 1e-5:
                    rel = float((g_r.float() - g_h.float()).norm() / denom)
                    cos = float(torch.nn.functional.cosine_similarity(
                        g_r.float().flatten(), g_h.float().flatten(), dim=0))
                    max_grad_rel = max(max_grad_rel, rel)
                    min_cos = min(min_cos, cos)
            self.assertLess(max_grad_rel, 2.5e-2, f"compiled={compiled} step={step} max_grad_rel={max_grad_rel}")
            self.assertGreater(min_cos, 0.9995, f"compiled={compiled} step={step} min_cos={min_cos}")

            # Verify zero backward self-heals on LoRAStreamOffloader!
            self.assertEqual(base_cpu.offloader._cur["bwd"]["self_heal"], 0)
            # Verify activation offloader cleaned up all per-step records after backward!
            self.assertEqual(len(base_cpu._act_offloader._records), 0)

        # Simulate preview mode switch (no_grad inference -> back to training -> 1 more step)
        base_cpu.eval()
        driver.block_swap_mode(base_cpu, inference=True)
        with torch.no_grad():
            y_prev = driver._forward(base_cpu, img_lat, t, cond)
            self.assertEqual(tuple(y_prev.shape), tuple(out_ref.shape))
        driver.block_swap_mode(base_cpu, inference=False)
        base_cpu.train()
        for p in hyb_net.parameters():
            p.grad = None
        y_post = driver._forward(base_cpu, img_lat, t, cond)
        y_post.float().pow(2).mean().backward()
        torch.cuda.synchronize()
        self.assertEqual(len(base_cpu._act_offloader._records), 0)

        base_cpu._act_offloader.release()
        base_cpu.offloader.release()

    def test_hybrid_act_offload_eager_cuda(self):
        self._run_e2e(compiled=False, spec="offload:4,gpu:2", expected_plan=(0, 4, 2))

    def test_pure_offload_zero_tail_gpu_eager_cuda(self):
        # Pure full-duplex SwiGLU offload (k_gpu=0): exercises ring-staged D2H + zero-H2D tail ring hit
        self._run_e2e(compiled=False, spec="offload", expected_plan=(0, 6, 0))

    def test_hybrid_act_offload_compiled_cuda(self):
        self._run_e2e(compiled=True, spec="offload:4,gpu:2", expected_plan=(0, 4, 2))

    def test_pure_offload_zero_tail_gpu_compiled_cuda(self):
        self._run_e2e(compiled=True, spec="offload", expected_plan=(0, 6, 0))

    def test_4bit_compressed_act_and_selective_attn_eager_and_compiled_cuda(self):
        """End-to-end 6-block Krea 2 parity with Per-Tile 4-bit activation compression,
        async unpack_stream, and interleaved Pruned Attention offload (tail=0, eager & compiled)."""
        from fizgig.krea2.bf16_codec import pack_bf16_pertile, pertile_packed_layout, unpack_bf16_pertile_inplace
        from fizgig.families import form, launch

        # 1. Verify UI/CLI toggle wiring for ACT_OFFLOAD_4BIT
        self.assertFalse(form.DEFAULTS["ACT_OFFLOAD_4BIT"])
        base_vals = {**form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t", "ACT_OFFLOAD_4BIT": True}
        models = {"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"}
        plan_stub = type("P", (), {"precision": "bf16", "blocks_to_swap": 26, "dirs": [], "files": [],
                                   "compiled": True, "checkpoints": False, "preview_checkpoint_cache": False, "preview_int8": False})()
        st_on = form.inputs(KREA2, base_vals, models=models, python="py", repo_dir=".", image_folder="d",
                            cache_root="c", samples_dir="s", send_only_swap=True)
        st_on["DATASET_CONFIG"] = "ds.toml"
        cmd = launch.train_command(KREA2, st_on, plan_stub)
        self.assertIn("--act_offload_4bit", cmd)

        # 2. Verify bit-exact Per-Tile 4-bit pack/unpack round-trip (incl. +-0.0, outliers, remainder)
        dev = torch.device("cuda")
        x = torch.randn((1, 130, 256), device=dev, dtype=torch.bfloat16) * 0.5
        x.reshape(-1)[::200] = 0.0
        x.reshape(-1)[::201] = -0.0
        x.reshape(-1)[::1000] = 512.0
        lay = pertile_packed_layout(x.numel(), esc_frac=0.012)
        self.assertIsNotNone(lay)
        ring = torch.empty(lay.raw_nbytes + 256, dtype=torch.uint8, device=dev)
        sc = torch.empty(lay.scratch_nbytes, dtype=torch.uint8, device=dev)
        pack_bf16_pertile(x.view(torch.uint8).reshape(-1), ring[: lay.packed_nbytes], lay)
        unpack_bf16_pertile_inplace(ring, 0, 256, lay, sc)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ring[256 : 256 + lay.raw_nbytes], x.view(torch.uint8).reshape(-1)))

        # 3. Full 6-block compiled + eager training parity with 4-bit compressed SwiGLU + 3 interleaved Attn blocks
        for compiled in (False, True):
            with mock.patch.dict(os.environ, {"FIZGIG_ATTN_OFFLOAD_BLOCKS": "3"}):
                torch._dynamo.reset()
                torch.manual_seed(17)
                driver = Krea2Driver()
                driver.description = KREA2
                base_cpu = _tiny_dit()
                ref_dit = copy.deepcopy(base_cpu).to(dev)
                ref_dit.enable_gradient_checkpointing()
                ref_net = FamilyLoRA(ref_dit, driver, device=dev)
                ref_net.add_trainable(rank=8, alpha=8)
                for p in ref_net.parameters():
                    if p.shape[0] != 8:
                        nn.init.normal_(p, std=0.02)

                base_cpu.enable_gradient_checkpointing()
                base_cpu.enable_block_swap(
                    4,
                    BlockSwapConfig(dev, supports_backward=True, h2d_only=True, ring_size=3, use_pinned_memory=True, bf16_compress=True),
                )
                base_cpu.move_to_device_except_swap_blocks(dev)
                base_cpu.switch_block_swap_for_training()
                hyb_net = FamilyLoRA(base_cpu, driver, device=dev)
                hyb_net.add_trainable(rank=8, alpha=8)
                for p_dst, p_src in zip(hyb_net.parameters(), ref_net.parameters()):
                    p_dst.data.copy_(p_src.data)

                plan = aoff.apply_krea2_hybrid_act_offload(
                    base_cpu, max_seq_len=256, batch_size=1, compiled=compiled,
                    swiglu_act_offload=True, unckpt_tail_blocks="0", act_offload_4bit=True,
                )
                self.assertIsNotNone(plan)
                self.assertTrue(base_cpu._act_offloader.compress_4bit)
                n_full_4bit = sum(1 for b in base_cpu.blocks if getattr(b, "mode", None) == "full_4bit_offload")
                self.assertEqual(n_full_4bit, 3)
                # Force min_bytes low so tiny 256-dim tensors actually go through 4-bit pack/D2H/H2D/unpack!
                base_cpu._act_offloader.min_bytes = 8192

                ref_dit.train()
                base_cpu.train()
                for step in range(2):
                    img_lat = torch.randn(1, 16, 16, 16, device=dev, dtype=torch.bfloat16)
                    txt_h = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16)
                    txt_m = torch.ones(1, 64, dtype=torch.bool)
                    cond = {"hidden_states": txt_h, "attention_mask": txt_m}
                    t = torch.tensor([0.35 + 0.1 * step], device=dev, dtype=torch.bfloat16)

                    for p in ref_net.parameters():
                        p.grad = None
                    out_ref = driver._forward(ref_dit, img_lat, t, cond)
                    out_ref.float().pow(2).mean().backward()
                    ref_grads = [p.grad.detach().clone() for p in ref_net.parameters()]

                    for p in hyb_net.parameters():
                        p.grad = None
                    out_hyb = driver._forward(base_cpu, img_lat, t, cond)
                    out_hyb.float().pow(2).mean().backward()
                    torch.cuda.synchronize()
                    hyb_grads = [p.grad.detach().clone() for p in hyb_net.parameters()]

                    out_rel = float((out_ref.detach().float() - out_hyb.detach().float()).norm()
                                    / out_ref.detach().float().norm().clamp_min(1e-8))
                    self.assertLess(out_rel, 1e-2, f"4bit compiled={compiled} step={step} out_rel={out_rel}")
                    min_cos = 1.0
                    min_blk_cos = 1.0
                    ref_named = [(n, p.grad.detach().clone()) for n, p in ref_dit.named_parameters() if p.requires_grad]
                    hyb_named = [(n, p.grad.detach().clone()) for n, p in base_cpu.named_parameters() if p.requires_grad]
                    self.assertEqual(len(ref_named), len(hyb_named))
                    for (n_r, g_r), (_n_h, g_h) in zip(ref_named, hyb_named):
                        if float(g_r.float().norm()) > 1e-5:
                            c = float(torch.nn.functional.cosine_similarity(
                                g_r.float().flatten(), g_h.float().flatten(), dim=0))
                            min_cos = min(min_cos, c)
                            if n_r.startswith("blocks."):
                                min_blk_cos = min(min_blk_cos, c)
                    self.assertGreater(min_cos, 0.998, f"4bit compiled={compiled} step={step} min_cos={min_cos}")
                    self.assertGreater(min_blk_cos, 0.9998, f"4bit compiled={compiled} step={step} min_blk_cos={min_blk_cos}")
                    self.assertEqual(len(base_cpu._act_offloader._raw_fallback_blocks), 0)
                    self.assertEqual(len(base_cpu._act_offloader._records), 0)

                base_cpu._act_offloader.release()
                base_cpu.offloader.release()


if __name__ == "__main__":
    unittest.main()
