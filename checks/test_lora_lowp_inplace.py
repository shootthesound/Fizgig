"""Checks for low-rank-scaled _LoraLowp (compiled) and true in-place _LoraAddmmInplace (eager)."""
import os
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import lora as fl  # noqa: E402
from fizgig.families.compile import CheckpointedBlock, _seq_dynamic  # noqa: E402
from fizgig.krea2.model import AttentionParams, SingleStreamBlock  # noqa: E402


def _wrap_block(blk: SingleStreamBlock, *, rank: int, alpha: float) -> None:
    targets = [
        (blk.attn, "wq"), (blk.attn, "wk"), (blk.attn, "wv"), (blk.attn, "gate"), (blk.attn, "wo"),
        (blk.mlp, "gate"), (blk.mlp, "up"), (blk.mlp, "down"),
    ]
    for parent, name in targets:
        wrapped = fl.LoRALinear(getattr(parent, name))
        wrapped.add("lora", rank=rank, alpha=alpha, trainable=True, trainable_dtype=torch.float32)
        with torch.no_grad():
            wrapped.adapters["lora"][1].weight.normal_(0.0, 0.02)
        setattr(parent, name, wrapped)


class TestLoRALowpAndInplaceAddmm(unittest.TestCase):
    def test_parity_across_scales_dims_and_bias(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for shape in ((8, 64), (2, 16, 64), (2, 3, 4, 64)):
            for bias in (False, True):
                for alpha in (16.0, 8.0, -16.0):
                    torch.manual_seed(17)
                    base = nn.Linear(64, 96, bias=bias, device=dev, dtype=torch.bfloat16)
                    base.weight.requires_grad_(False)
                    if bias:
                        base.bias.requires_grad_(False)
                    wrapped = fl.LoRALinear(base)
                    wrapped.add("lora", rank=16, alpha=alpha, trainable=True, trainable_dtype=torch.float32)
                    with torch.no_grad():
                        wrapped.adapters["lora"][1].weight.normal_(0.0, 0.05)

                    wd = wrapped.adapters["lora"][0].weight
                    wu = wrapped.adapters["lora"][1].weight
                    s = alpha / 16.0

                    x0 = torch.randn(*shape, device=dev, dtype=torch.bfloat16)
                    grad = torch.randn(*shape[:-1], 96, device=dev, dtype=torch.bfloat16) * 0.1

                    # Reference: classic base + ((x @ wd^T) @ wu^T) * s
                    x_ref = x0.clone().requires_grad_(True)
                    wd_ref = wd.detach().clone().requires_grad_(True)
                    wu_ref = wu.detach().clone().requires_grad_(True)
                    y_ref = base(x_ref) + F.linear(F.linear(x_ref, wd_ref.to(x_ref.dtype)), wu_ref.to(x_ref.dtype)) * s
                    y_ref.backward(grad)

                    # Eager LoRALinear (uses _LoraAddmmInplace)
                    x_e = x0.clone().requires_grad_(True)
                    wd.grad = wu.grad = None
                    y_e = wrapped(x_e)
                    y_e.backward(grad)

                    self.assertTrue(
                        torch.allclose(y_e.float(), y_ref.float(), atol=5e-2, rtol=2e-2),
                        f"shape={shape} bias={bias} alpha={alpha} dy={(y_e.float() - y_ref.float()).abs().max()}",
                    )
                    self.assertTrue(
                        torch.allclose(x_e.grad.float(), x_ref.grad.float(), atol=5e-2, rtol=2e-2),
                        f"shape={shape} bias={bias} alpha={alpha} dx={(x_e.grad.float() - x_ref.grad.float()).abs().max()}",
                    )
                    self.assertEqual(wd.grad.dtype, torch.float32)
                    self.assertEqual(wu.grad.dtype, torch.float32)
                    self.assertTrue(
                        torch.allclose(wd.grad, wd_ref.grad, atol=5e-2, rtol=2e-2),
                        f"dwd diff={(wd.grad - wd_ref.grad).abs().max()}",
                    )
                    self.assertTrue(
                        torch.allclose(wu.grad, wu_ref.grad, atol=5e-2, rtol=2e-2),
                        f"dwu diff={(wu.grad - wu_ref.grad).abs().max()}",
                    )

                    # Direct _LoraLowp (compiled path)
                    x_c = x0.clone().requires_grad_(True)
                    wd.grad = wu.grad = None
                    y_c = base(x_c) + fl._LoraLowp.apply(x_c, wd, wu, s)
                    y_c.backward(grad)
                    self.assertTrue(torch.allclose(y_c.float(), y_ref.float(), atol=5e-2, rtol=2e-2))
                    self.assertTrue(torch.allclose(x_c.grad.float(), x_ref.grad.float(), atol=5e-2, rtol=2e-2))
                    self.assertTrue(torch.allclose(wd.grad, wd_ref.grad, atol=5e-2, rtol=2e-2))
                    self.assertTrue(torch.allclose(wu.grad, wu_ref.grad, atol=5e-2, rtol=2e-2))

    def test_eager_true_inplace_data_ptr(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        captured = {}

        class SpyLinear(nn.Linear):
            def forward(self, x):
                o = super().forward(x)
                captured["ptr"] = o.data_ptr()
                return o

        base = SpyLinear(32, 64, bias=False, device=dev, dtype=torch.bfloat16)
        base.weight.requires_grad_(False)
        wrapped = fl.LoRALinear(base)
        wrapped.add("lora", rank=8, alpha=4.0, trainable=True, trainable_dtype=torch.float32)
        with torch.no_grad():
            wrapped.adapters["lora"][1].weight.normal_(0.0, 0.05)

        x = torch.randn(2, 12, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = wrapped(x)
        self.assertEqual(y.data_ptr(), captured["ptr"])
        F.silu(y).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(wrapped.adapters["lora"][0].weight.grad)
        self.assertIsNotNone(wrapped.adapters["lora"][1].weight.grad)

    def test_autograd_and_fallback_edge_cases(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        base = nn.Linear(32, 64, bias=True, device=dev, dtype=torch.bfloat16)
        base.weight.requires_grad_(False)
        base.bias.requires_grad_(False)
        wrapped = fl.LoRALinear(base)
        wrapped.add("lora", rank=8, alpha=4.0, trainable=True, trainable_dtype=torch.float32)
        with torch.no_grad():
            wrapped.adapters["lora"][1].weight.normal_(0.0, 0.05)

        # 1. x.requires_grad=False (first layer img_in/txt_in leaf out)
        x_ng = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16, requires_grad=False)
        y_ng = wrapped(x_ng)
        F.silu(y_ng).sum().backward()
        self.assertIsNotNone(wrapped.adapters["lora"][0].weight.grad)

        # 2. checkpoint(use_reentrant=False) + downstream SiLU (saves y)
        wrapped.zero_grad(set_to_none=True)
        x_ck = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y_ck = checkpoint(lambda inp: F.silu(wrapped(inp)), x_ck, use_reentrant=False)
        y_ck.sum().backward()
        self.assertIsNotNone(x_ck.grad)
        self.assertIsNotNone(wrapped.adapters["lora"][0].weight.grad)

        # 3. trainable base + LoRA
        base.weight.requires_grad_(True)
        wrapped.zero_grad(set_to_none=True)
        x_tb = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        F.silu(wrapped(x_tb)).sum().backward()
        self.assertIsNotNone(base.weight.grad)
        self.assertIsNotNone(x_tb.grad)
        base.weight.requires_grad_(False)

        # 4. no_grad and inference_mode
        with torch.no_grad():
            self.assertEqual(wrapped(x_ng).shape, (2, 10, 64))
        with torch.inference_mode():
            x_inf = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16)
            self.assertEqual(wrapped(x_inf).shape, (2, 10, 64))

        # 5. M=0 empty sequence
        x_empty = torch.randn(1, 0, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y_empty = wrapped(x_empty)
        self.assertEqual(y_empty.shape, (1, 0, 64))
        y_empty.sum().backward()

        # 6. Multi-adapter (frozen speed LoRA active alongside trainable LoRA) + BlockMeter
        wrapped.add("speed", rank=8, alpha=8.0, trainable=False, strength=0.7)
        wrapped.zero_grad(set_to_none=True)
        x_ma = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        F.silu(wrapped(x_ma)).sum().backward()
        self.assertIsNotNone(x_ma.grad)

        meter = fl.BlockMeter(skip=("speed",))
        wrapped._meter_block = 0
        fl.METER.on = meter
        try:
            with torch.no_grad():
                _ = wrapped(x_ng)
            self.assertIn(0, meter.result())
        finally:
            fl.METER.on = None
            wrapped._meter_block = None
        wrapped.scales["speed"] = 0.0

        # 7. Scale == 0 (DOP) skips trainable LoRA cleanly
        wrapped.scales["lora"] = 0.0
        with torch.no_grad():
            self.assertTrue(torch.equal(wrapped(x_ng), base(x_ng)))

        # 8. Pathological leaf-param mock base falls back without RuntimeError
        class LeafBase(nn.Module):
            in_features = 32
            out_features = 64

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(2, 10, 64, device=dev, dtype=torch.bfloat16))

            def forward(self, _x):
                return self.weight

        leaf_w = fl.LoRALinear(LeafBase())
        leaf_w.add("lora", rank=8, alpha=4.0, trainable=True, trainable_dtype=torch.float32)
        leaf_w(x_ng).sum().backward()
        self.assertIsNotNone(leaf_w.base.weight.grad)

        # 9. Custom autograd.Function base returning a view (e.g. INT8 quantized Linear) falls back cleanly
        class _CustomViewFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, weight):
                ctx.save_for_backward(weight)
                return (inp.reshape(-1, inp.shape[-1]) @ weight.t()).reshape(*inp.shape[:-1], weight.shape[0])

            @staticmethod
            def backward(ctx, grad_out):
                (weight,) = ctx.saved_tensors
                return grad_out @ weight, None

        class CustomViewBase(nn.Module):
            in_features = 32
            out_features = 64

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(64, 32, device=dev, dtype=torch.bfloat16), requires_grad=False)

            def forward(self, inp):
                return _CustomViewFn.apply(inp, self.weight)

        cv_w = fl.LoRALinear(CustomViewBase())
        cv_w.add("lora", rank=8, alpha=4.0, trainable=True, trainable_dtype=torch.float32)
        x_cv = torch.randn(2, 10, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        F.silu(cv_w(x_cv)).sum().backward()
        self.assertIsNotNone(x_cv.grad)
        self.assertIsNotNone(cv_w.adapters["lora"][0].weight.grad)

    def test_compile_fullgraph_uses_lowp_with_low_rank_scale(self):
        from torch._functorch.aot_autograd import aot_module_simplified

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(5)
        for alpha in (16.0, 8.0):
            torch._dynamo.reset()
            blk = SingleStreamBlock(features=128, heads=4, multiplier=2, bias=False, kvheads=2).to(dev, torch.bfloat16)
            for p in blk.parameters():
                p.requires_grad_(False)
            _wrap_block(blk, rank=16, alpha=alpha)

            graphs = []

            def inspect_backend(gm, example_inputs):
                def fw(fw_gm, _):
                    graphs.append(("fw", fw_gm))
                    return fw_gm

                def bw(bw_gm, _):
                    graphs.append(("bw", bw_gm))
                    return bw_gm

                return aot_module_simplified(gm, example_inputs, fw_compiler=fw, bw_compiler=bw)

            compiled = torch.compile(blk, backend=inspect_backend, fullgraph=True)
            compiled.register_forward_pre_hook(_seq_dynamic)
            mod = CheckpointedBlock(compiled, True)
            vec = torch.randn(1, 1, 6 * 128, device=dev, dtype=torch.bfloat16)
            ap = AttentionParams(attn_mode="torch", split_attn=False)

            for seq in (24, 32):
                x = torch.randn(1, seq, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
                freqs = torch.randn(1, seq, 16, 2, 2, device=dev, dtype=torch.float32)
                g = torch.randn(1, seq, 128, device=dev, dtype=torch.bfloat16) * 0.05
                y = mod(x, vec, freqs, ap)
                y.backward(g)
                self.assertEqual(y.shape, (1, seq, 128))
                self.assertIsNotNone(x.grad)
                blk.zero_grad(set_to_none=True)

            # Single dynamic graph compiled cleanly with fullgraph=True (1 fw + 1 bw)
            self.assertEqual(len(graphs), 2)
            # Verify no out-of-place addmm in compiled graph and scale mul only hits rank-16 (not 128/256)
            for _, gm in graphs:
                for node in gm.graph.nodes:
                    if node.op == "call_function":
                        self.assertNotIn("addmm", str(node.target))
                        if "aten.mul.Tensor" in str(node.target):
                            val = node.meta.get("val")
                            if hasattr(val, "shape") and any(isinstance(a, (int, float)) for a in node.args):
                                self.assertEqual(val.shape[-1], 16)
            if alpha == 16.0:
                for _, gm in graphs:
                    scalar_muls = [
                        n for n in gm.graph.nodes
                        if n.op == "call_function"
                        and "aten.mul.Tensor" in str(n.target)
                        and any(isinstance(a, float) for a in n.args)
                        and hasattr(n.meta.get("val"), "shape")
                        and n.meta["val"].shape[-1] == 16
                    ]
                    self.assertEqual(len(scalar_muls), 0)
            else:
                for kind, gm in graphs:
                    rank_muls = [
                        n for n in gm.graph.nodes
                        if n.op == "call_function"
                        and "aten.mul.Tensor" in str(n.target)
                        and any(isinstance(a, float) for a in n.args)
                        and hasattr(n.meta.get("val"), "shape")
                        and n.meta["val"].shape[-1] == 16
                    ]
                    self.assertEqual(len(rank_muls), 8, f"{kind} expected 8 rank-16 muls, got {len(rank_muls)}")

    def test_bf16_trainable_lora_eager_inplace(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        captured = {}

        class SpyLinear(nn.Linear):
            def forward(self, inp):
                o = super().forward(inp)
                captured["ptr"] = o.data_ptr()
                return o

        torch.manual_seed(11)
        base = SpyLinear(32, 64, bias=False, device=dev, dtype=torch.bfloat16)
        base.weight.requires_grad_(False)
        wrapped = fl.LoRALinear(base)
        wrapped.add("lora", rank=8, alpha=4.0, trainable=True, trainable_dtype=torch.bfloat16)
        with torch.no_grad():
            wrapped.adapters["lora"][1].weight.normal_(0.0, 0.05)

        x = torch.randn(2, 8, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = wrapped(x)
        self.assertEqual(y.data_ptr(), captured["ptr"])
        F.silu(y).sum().backward()
        self.assertEqual(wrapped.adapters["lora"][0].weight.grad.dtype, torch.bfloat16)
        self.assertIsNotNone(x.grad)

    def test_frozen_bf16_lora_inplace_no_grad_and_inference_mode(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        captured = {}

        class SpyLinear(nn.Linear):
            def forward(self, inp):
                o = super().forward(inp)
                captured["ptr"] = o.data_ptr()
                return o

        torch.manual_seed(3)
        base = SpyLinear(32, 64, bias=False, device=dev, dtype=torch.bfloat16)
        base.weight.requires_grad_(False)
        wrapped = fl.LoRALinear(base)
        wrapped.add("speed", rank=8, alpha=8.0, trainable=False, strength=0.75)
        with torch.no_grad():
            wrapped.adapters["speed"][1].weight.normal_(0.0, 0.05)

        x = torch.randn(2, 8, 32, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = torch.add(base(x), wrapped.adapters["speed"](x), alpha=0.75)
            y_ng = wrapped(x)
            self.assertEqual(y_ng.data_ptr(), captured["ptr"])
            self.assertTrue(torch.allclose(y_ng.float(), ref.float(), atol=2e-2, rtol=1e-2))
        with torch.inference_mode():
            x_inf = x.clone()
            y_inf = wrapped(x_inf)
            self.assertEqual(y_inf.data_ptr(), captured["ptr"])
            self.assertTrue(torch.allclose(y_inf.float(), ref.float(), atol=2e-2, rtol=1e-2))


if __name__ == "__main__":
    unittest.main()
