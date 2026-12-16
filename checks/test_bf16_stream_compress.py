"""Checks for bit-exact lossless BF16 streaming compression in LoRAStreamOffloader."""
import copy
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fizgig import user_data  # noqa: E402
from fizgig.krea2 import bf16_codec  # noqa: E402
from fizgig.krea2.offloading import (  # noqa: E402
    LoRAStreamOffloader,
    _CompressedDirectCopier,
    _CompressedStagedCopier,
    _DirectCopier,
    bf16_stream_compress_enabled,
)
from simgpu import simulated_gpu  # noqa: E402


class _BF16LoRABlock(nn.Module):
    def __init__(self, width=64, rank=4):
        super().__init__()
        self.base1 = nn.Linear(width, width, bias=False)
        self.base2 = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            self.base1.weight.copy_(torch.randn(width, width) * 0.02)
            self.base2.weight.copy_(torch.randn(width, width) * 0.02)
        self.base1.to(torch.bfloat16).weight.requires_grad_(False)
        self.base2.to(torch.bfloat16).weight.requires_grad_(False)
        self.down = nn.Parameter(torch.randn(rank, width, dtype=torch.float32) * 0.05)
        self.up = nn.Parameter(torch.randn(width, rank, dtype=torch.float32) * 0.05)

    def forward(self, x):
        h = torch.tanh(self.base1(x))
        lora = (x @ self.down.to(x.dtype).t()) @ self.up.to(x.dtype).t()
        return x + self.base2(h) + lora


def _run_model(blocks, offloader, x):
    for i, blk in enumerate(blocks):
        if offloader is not None:
            offloader.wait_for_block(i)

        def _fn(inp, _b=blk):
            return _b(inp)

        x = checkpoint(_fn, x, use_reentrant=False, preserve_rng_state=False)
        if offloader is not None:
            offloader.submit_move_blocks_forward(blocks, i)
    return x


class TestBF16StreamCompress(unittest.TestCase):
    def test_codec_bit_exact_with_special_values(self):
        torch.manual_seed(123)
        # Cover <1 tile, exact 1 tile, non-multiple-of-8 byte length (1026 elems = 2052B), multi-tile + rem.
        for n_elems in (6, 64, 100, 1024, 1026, 2500, 4096, 65536, 65538):
            w = (torch.randn(n_elems, dtype=torch.float32) * 0.02).to(torch.bfloat16)
            raw_i16 = w.view(torch.int16).clone()
            # Special IEEE-754 BF16 bit patterns: +0, -0, subnormals, +/-inf, +/-NaN, max/min finite
            specials = [0x0000, -0x8000, 0x0001, -0x7FFF, 0x7F80, -0x80, 0x7FC0, -0x40, 0x7F7F, -0x81]
            for idx, val in enumerate(specials):
                if idx * 97 < n_elems:
                    raw_i16[idx * 97] = val
            orig_u8 = raw_i16.view(torch.uint8).contiguous()

            comp = bf16_codec.compress_bf16_flat(orig_u8)
            self.assertEqual(comp.raw_nbytes, orig_u8.numel())
            if n_elems >= 4096:
                self.assertLess(comp.compressed_nbytes, comp.raw_nbytes * 0.80)

            out_u8 = bf16_codec.decompress_block_to_cpu(comp)
            self.assertTrue(torch.equal(out_u8, orig_u8), f"cpu decompress mismatch for n_elems={n_elems}")

            if comp.compressed_nbytes <= orig_u8.numel():
                # Force multi-wave right-to-left tiled unpack when n_tiles > 4 by capping _TAIL_BUDGET_BYTES.
                with mock.patch.object(bf16_codec, "_TAIL_BUDGET_BYTES", 4 * bf16_codec.TILE_IN_BYTES):
                    scratch = torch.empty(comp.scratch_nbytes, dtype=torch.uint8)
                    dst = torch.empty_like(orig_u8)
                    self.assertTrue(
                        bf16_codec.verify_block_roundtrip(comp, orig_u8, scratch, dst),
                        f"inplace cpu mismatch for n_elems={n_elems}",
                    )
                    if torch.cuda.is_available() and bf16_codec.triton_unpack_available():
                        scratch_g = torch.empty(comp.scratch_nbytes, dtype=torch.uint8, device="cuda")
                        dst_g = torch.empty_like(orig_u8, device="cuda")
                        self.assertTrue(
                            bf16_codec.verify_block_roundtrip(comp, orig_u8.cuda(), scratch_g, dst_g),
                            f"inplace cuda triton mismatch for n_elems={n_elems}",
                        )

        # Zero-escape case (all weights share one exponent)
        ones = torch.ones(10_242, dtype=torch.bfloat16).view(torch.uint8).contiguous()
        comp_zero = bf16_codec.compress_bf16_flat(ones)
        self.assertEqual(comp_zero.n_esc, 0)
        self.assertTrue(torch.equal(bf16_codec.decompress_block_to_cpu(comp_zero), ones))
        with mock.patch.object(bf16_codec, "_TAIL_BUDGET_BYTES", 4 * bf16_codec.TILE_IN_BYTES):
            self.assertTrue(
                bf16_codec.verify_block_roundtrip(
                    comp_zero,
                    ones,
                    torch.empty(comp_zero.scratch_nbytes, dtype=torch.uint8),
                    torch.empty_like(ones),
                )
            )
            if torch.cuda.is_available() and bf16_codec.triton_unpack_available():
                self.assertTrue(
                    bf16_codec.verify_block_roundtrip(
                        comp_zero,
                        ones.cuda(),
                        torch.empty(comp_zero.scratch_nbytes, dtype=torch.uint8, device="cuda"),
                        torch.empty_like(ones, device="cuda"),
                    )
                )

    def test_huff8_codec_bit_exact_and_fallback(self):
        if not (torch.cuda.is_available() and bf16_codec.triton_unpack_available()):
            self.skipTest("CUDA + Triton required for huff8 codec test")
        torch.manual_seed(42)
        chunk = bf16_codec.HUFF_CHUNK_ELEMS
        specials = [0x0000, -0x8000, 0x0001, -0x7FFF, 0x7F80, -0x80, 0x7FC0, -0x40, 0x7F7F, -0x81]

        # Test multi-wave in-place GPU unpack + CPU decompress on both exact-chunk and remainder sizes.
        for n_elems in (12 * chunk, 14 * chunk + 778):
            w = (torch.randn(n_elems, dtype=torch.float32) * 0.02).to(torch.bfloat16)
            raw_i16 = w.view(torch.int16).clone()
            for idx, val in enumerate(specials):
                raw_i16[idx * 4099] = val
                raw_i16[n_elems - 1 - idx] = val
            orig_cpu = raw_i16.view(torch.uint8).contiguous()
            orig_gpu = orig_cpu.cuda()

            # Force multi-wave unpack by capping _TAIL_BUDGET_BYTES to ~4 chunks (tail_chunks ~ 5 < n_tiles).
            with mock.patch.object(bf16_codec, "_TAIL_BUDGET_BYTES", 4 * bf16_codec.HUFF_CHUNK_OUT_BYTES):
                with mock.patch.dict(os.environ, {"FIZGIG_BF16_WEIGHT_CODEC": "huff"}):
                    comp = bf16_codec.compress_bf16_flat(orig_gpu)
                self.assertEqual(comp.codec, "huff8")
                self.assertLess(comp.compressed_nbytes, comp.raw_nbytes * 0.72)
                self.assertLess(comp.tail_chunks, comp.n_tiles)

                # GPU in-place wave unpack
                scratch_g = torch.empty(comp.scratch_nbytes, dtype=torch.uint8, device="cuda")
                dst_g = torch.empty_like(orig_gpu)
                self.assertTrue(
                    bf16_codec.verify_block_roundtrip(comp, orig_gpu, scratch_g, dst_g),
                    f"huff8 GPU roundtrip mismatch for n_elems={n_elems}",
                )

                # CPU NumPy decompress (used by offloader.release())
                out_cpu = bf16_codec.decompress_block_to_cpu(comp)
                self.assertTrue(
                    torch.equal(out_cpu, orig_cpu),
                    f"huff8 CPU decompress mismatch for n_elems={n_elems}",
                )

        # Single-exponent corner case (1-bit codes -> minimum words/lane, tests w_idx < max_w guard).
        ones_gpu = torch.ones(10 * chunk + 12, dtype=torch.bfloat16, device="cuda").view(torch.uint8).contiguous()
        with mock.patch.object(bf16_codec, "_TAIL_BUDGET_BYTES", 4 * bf16_codec.HUFF_CHUNK_OUT_BYTES):
            with mock.patch.dict(os.environ, {"FIZGIG_BF16_WEIGHT_CODEC": "huff"}):
                comp_ones = bf16_codec.compress_bf16_flat(ones_gpu)
            self.assertEqual(comp_ones.codec, "huff8")
            self.assertTrue(
                bf16_codec.verify_block_roundtrip(
                    comp_ones,
                    ones_gpu,
                    torch.empty(comp_ones.scratch_nbytes, dtype=torch.uint8, device="cuda"),
                    torch.empty_like(ones_gpu),
                )
            )
            self.assertTrue(torch.equal(bf16_codec.decompress_block_to_cpu(comp_ones), ones_gpu.cpu()))

        # Explicit 4bit override must select 4bit codec cleanly.
        with mock.patch.dict(os.environ, {"FIZGIG_BF16_WEIGHT_CODEC": "4bit"}):
            comp_4b = bf16_codec.compress_bf16_flat(ones_gpu)
        self.assertEqual(comp_4b.codec, "4bit")
        self.assertTrue(torch.equal(bf16_codec.decompress_block_to_cpu(comp_4b), ones_gpu.cpu()))

    def test_act_huff8_bit_exact_and_overflow_safety(self):
        chunk = bf16_codec.HUFF_CHUNK_ELEMS
        torch.manual_seed(123)

        def _make_bf16_act(n_elems: int) -> torch.Tensor:
            t = (torch.randn(n_elems, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            v = t.view(torch.int16)
            # Inject exact special bit patterns: +0, -0, subnormals, tiny, huge, +inf, -inf, NaN
            v[0] = 0x0000
            v[1] = -32768  # -0.0 (0x8000)
            v[2] = 0x0001  # smallest subnormal
            v[3] = 0x007F  # largest subnormal
            v[4] = 0x7F80  # +inf
            v[5] = -128    # -inf (0xFF80)
            v[6] = 0x7FC1  # qNaN
            v[chunk + 17] = 0x0100  # tiny normal -> escape
            v[chunk + 19] = 0x7F00  # huge normal -> escape
            return t

        # 1. CPU/NumPy reference path (always runs even without CUDA)
        x_cpu = _make_bf16_act(6 * chunk + 778)
        src_cpu = x_cpu.view(torch.uint8).contiguous()
        layout = bf16_codec.perchunk_huff8_layout(x_cpu.numel(), avg_words_cap=52, esc_frac=0.004)
        self.assertIsNotNone(layout)
        self.assertLess(layout.packed_nbytes, int(layout.raw_nbytes * 0.725))
        packed_cpu = torch.empty(layout.packed_nbytes, dtype=torch.uint8)
        dst_cpu = torch.empty_like(src_cpu)
        bf16_codec.pack_bf16_act_huff8(src_cpu, packed_cpu, layout)
        hdr_cpu = packed_cpu[layout.off_hdr : layout.off_hdr + 16].view(torch.int32)
        self.assertEqual(int(hdr_cpu[1].item()), 0, "unexpected act_huff8 CPU overflow")
        bf16_codec.unpack_bf16_act_huff8_outofplace(packed_cpu, dst_cpu, layout)
        self.assertTrue(torch.equal(dst_cpu, src_cpu), "act_huff8 CPU roundtrip mismatch")

        # 2. Real CUDA Triton path (bit-exact + cross-device CPU unpack + overflow OOB safety)
        if torch.cuda.is_available() and bf16_codec._HAS_TRITON:
            for n_elems in (8 * chunk, 8 * chunk + 778):
                x_g = _make_bf16_act(n_elems).cuda()
                src_g = x_g.view(torch.uint8).contiguous()
                lay = bf16_codec.perchunk_huff8_layout(n_elems, avg_words_cap=52, esc_frac=0.004)
                self.assertIsNotNone(lay)
                packed_g = torch.empty(lay.packed_nbytes, dtype=torch.uint8, device="cuda")
                work_g = torch.empty(lay.work_nbytes, dtype=torch.uint8, device="cuda")
                dst_g = torch.empty_like(src_g)
                bf16_codec.pack_bf16_act_huff8(src_g, packed_g, lay, work_u8=work_g)
                hdr_g = packed_g[lay.off_hdr : lay.off_hdr + 16].view(torch.int32).cpu()
                self.assertEqual(int(hdr_g[1].item()), 0, f"unexpected act_huff8 GPU overflow n={n_elems}")
                bf16_codec.unpack_bf16_act_huff8_outofplace(packed_g, dst_g, lay)
                self.assertTrue(torch.equal(dst_g, src_g), f"act_huff8 GPU roundtrip mismatch n={n_elems}")
                # Cross-check: GPU-packed bytes unpack bit-exactly on CPU too.
                dst_x = torch.empty(src_g.numel(), dtype=torch.uint8)
                bf16_codec.unpack_bf16_act_huff8_outofplace(packed_g.cpu(), dst_x, lay)
                self.assertTrue(torch.equal(dst_x, src_g.cpu()), f"act_huff8 GPU->CPU mismatch n={n_elems}")

            # Tight bit-word cap overflow safety: must flag hdr[1]==1 and unpack without CUDA OOB.
            x_ov = _make_bf16_act(6 * chunk).cuda()
            src_ov = x_ov.view(torch.uint8).contiguous()
            lay_ov = bf16_codec.perchunk_huff8_layout(x_ov.numel(), avg_words_cap=10, esc_frac=0.004)
            self.assertIsNotNone(lay_ov)
            packed_ov = torch.empty(lay_ov.packed_nbytes, dtype=torch.uint8, device="cuda")
            dst_ov = torch.empty_like(src_ov)
            bf16_codec.pack_bf16_act_huff8(src_ov, packed_ov, lay_ov)
            hdr_ov = packed_ov[lay_ov.off_hdr : lay_ov.off_hdr + 16].view(torch.int32).cpu()
            self.assertEqual(int(hdr_ov[1].item()), 1, "tight avg_words_cap must set overflow flag")
            bf16_codec.unpack_bf16_act_huff8_outofplace(packed_ov, dst_ov, lay_ov)
            torch.cuda.synchronize()

    def test_stream_offloader_compressed_bit_exact_and_release(self):
        for ring_size in (2, 3):
            for pinned in (False, True):
                torch.manual_seed(7)
                ref_blocks = nn.ModuleList(_BF16LoRABlock(width=64, rank=4) for _ in range(6))
                swap_blocks = copy.deepcopy(ref_blocks)
                xs = [torch.randn(2, 64, dtype=torch.bfloat16) for _ in range(3)]

                ref_out = []
                for x in xs:
                    y = _run_model(ref_blocks, None, x.clone().requires_grad_(True))
                    y.float().sum().backward()
                    grads = [p.grad.detach().clone() for p in ref_blocks.parameters() if p.requires_grad]
                    ref_blocks.zero_grad(set_to_none=True)
                    ref_out.append((y.detach().clone(), grads))

                with simulated_gpu():
                    for b in swap_blocks:
                        b.down.data = b.down.data.to("cuda")
                        b.up.data = b.up.data.to("cuda")
                    off = LoRAStreamOffloader(
                        "single",
                        list(swap_blocks),
                        6,
                        6,
                        True,
                        torch.device("cuda"),
                        ring_size=ring_size,
                        use_pinned_memory=pinned,
                        bf16_compress=True,
                    )
                    off.prepare_block_devices_before_forward(list(swap_blocks))
                    self.assertTrue(off._compressed)
                    self.assertIsInstance(
                        off.copier, _CompressedDirectCopier if pinned else _CompressedStagedCopier
                    )
                    self.assertEqual(len(off.cpu_flat), 0)
                    self.assertEqual(len(off.cpu_compressed), 6)

                    for step, x in enumerate(xs):
                        y = _run_model(swap_blocks, off, x.to("cuda").requires_grad_(True))
                        y.float().sum().backward()
                        got_y = y.detach().to("cpu")
                        got_grads = [
                            p.grad.detach().to("cpu").clone() for p in swap_blocks.parameters() if p.requires_grad
                        ]
                        swap_blocks.zero_grad(set_to_none=True)

                        want_y, want_grads = ref_out[step]
                        self.assertTrue(torch.equal(got_y, want_y), f"fwd mismatch ring={ring_size} pinned={pinned} step={step}")
                        for gi, (gg, wg) in enumerate(zip(got_grads, want_grads)):
                            self.assertTrue(
                                torch.equal(gg, wg), f"grad {gi} mismatch ring={ring_size} pinned={pinned} step={step}"
                            )

                    # Simulate in-training preview switch (inference -> forward -> back to training -> fwd+bwd)
                    off.set_forward_only(True)
                    off.prepare_block_devices_before_forward(list(swap_blocks))
                    with torch.no_grad():
                        y_inf = _run_model(swap_blocks, off, xs[0].to("cuda")).detach().to("cpu")
                    self.assertTrue(torch.equal(y_inf, ref_out[0][0]))
                    off.set_forward_only(False)
                    off.prepare_block_devices_before_forward(list(swap_blocks))
                    y_post = _run_model(swap_blocks, off, xs[0].to("cuda").requires_grad_(True))
                    y_post.float().sum().backward()
                    self.assertTrue(torch.equal(y_post.detach().to("cpu"), ref_out[0][0]))
                    swap_blocks.zero_grad(set_to_none=True)

                    # Release must decompress back into genuine bit-exact CPU weights
                    off.release()
                    self.assertFalse(off._compressed)
                    for sb, rb in zip(swap_blocks, ref_blocks):
                        self.assertEqual(sb.base1.weight.device.type, "cpu")
                        self.assertEqual(sb.base2.weight.device.type, "cpu")
                        self.assertTrue(torch.equal(sb.base1.weight.data, rb.base1.weight.data))
                        self.assertTrue(torch.equal(sb.base2.weight.data, rb.base2.weight.data))

    def test_non_bf16_base_skips_compression_cleanly(self):
        torch.manual_seed(0)
        with simulated_gpu():
            blocks = nn.ModuleList(nn.Sequential(nn.Linear(32, 32, bias=False)) for _ in range(4))
            for b in blocks:
                b[0].weight.requires_grad_(False)  # float32 (non-bf16)
            off = LoRAStreamOffloader(
                "single",
                list(blocks),
                4,
                4,
                False,
                torch.device("cuda"),
                ring_size=2,
                use_pinned_memory=True,
                bf16_compress=True,
            )
            off.prepare_block_devices_before_forward(list(blocks))
            self.assertFalse(off._compressed)
            self.assertIsInstance(off.copier, _DirectCopier)

    def test_bf16_stream_compress_toggle_pref_env_and_web_wiring(self):
        import re
        from fizgig.web import server

        self.assertEqual(server.PREF_DEFAULTS["bf16_stream_compress"], "0")
        self.assertIn("bf16_stream_compress", server.SETTING_PREFS)

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "src", "fizgig", "web", "static", "app.js"), encoding="utf-8") as f:
            js = f.read()
        card = js[js.index("function cardSpeedupsCard()"):]
        card = card[:card.index("\nfunction ", 1)]
        keys = set(re.findall(r'tick\("([a-z0-9_]+)"', card))
        self.assertIn("bf16_stream_compress", keys)

        with open(os.path.join(root, "src", "fizgig", "web", "server.py"), encoding="utf-8") as f:
            py = f.read()
        start = py.index('for k in ("lan_discovery", "update_check"')
        block = py[start:py.index("*(k for k in ch if k in autosave_keys)", start)]
        self.assertIn('"bf16_stream_compress"', block)

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "prefs.json")
            with mock.patch.object(user_data, "PREFS_FILE", p), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FIZGIG_BF16_STREAM_COMPRESS", None)
                self.assertFalse(bf16_stream_compress_enabled())
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({"bf16_stream_compress": "1"}, f)
                self.assertTrue(bf16_stream_compress_enabled())
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({"bf16_stream_compress": "0"}, f)
                self.assertFalse(bf16_stream_compress_enabled())
                os.environ["FIZGIG_BF16_STREAM_COMPRESS"] = "1"
                self.assertTrue(bf16_stream_compress_enabled())
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({"bf16_stream_compress": "1"}, f)
                os.environ["FIZGIG_BF16_STREAM_COMPRESS"] = "0"
                self.assertFalse(bf16_stream_compress_enabled())


if __name__ == "__main__":
    unittest.main()
