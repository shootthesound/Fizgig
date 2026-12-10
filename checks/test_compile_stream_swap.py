"""Checks for allowing torch.compile (checkpoint outside) under LoRAStreamOffloader."""
import os
import sys
import unittest
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import compile as fcompile  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.krea2.offloading import LoRAStreamOffloader  # noqa: E402


class TestCompileStreamSwap(unittest.TestCase):
    def test_classic_block_swap_still_refused(self):
        self.assertFalse(fcompile.ready_to_compile(blocks_to_swap=4, allow_stream_swap=False))

    def test_stream_swap_forces_outside_boundary(self):
        class DummyDiT(nn.Module):
            def __init__(self):
                super().__init__()
                self.gradient_checkpointing = True
                self.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])
                self.offloader = None

        dit = DummyDiT()
        with mock.patch("fizgig.families.compile.ready_to_compile", return_value=True), \
             mock.patch("torch.compile", side_effect=lambda m, **kw: m):
            fcompile.compile_blocks(dit, dit.blocks, blocks_to_swap=2, boundary="inside", allow_stream_swap=True)
        for blk in dit.blocks:
            self.assertIsInstance(blk, fcompile.CheckpointedBlock)
            self.assertTrue(blk.checkpointing)

    def test_krea2_driver_enables_stream_swap_compile_only_for_stream_offloader(self):
        drv = get_family("krea2").load_driver()

        class DummyDiT(nn.Module):
            def __init__(self, offloader):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(8, 8)])
                self.offloader = offloader

        stream_off = object.__new__(LoRAStreamOffloader)
        dit_stream = DummyDiT(stream_off)
        dit_classic = DummyDiT(object())

        with mock.patch("fizgig.families.compile.compile_blocks") as m_compile:
            drv.compile_blocks(dit_stream, boundary="inside", blocks_to_swap=26)
            self.assertEqual(m_compile.call_args.kwargs["boundary"], "outside")
            self.assertTrue(m_compile.call_args.kwargs["allow_stream_swap"])

        with mock.patch("fizgig.families.compile.compile_blocks") as m_compile:
            drv.compile_blocks(dit_classic, boundary="inside", blocks_to_swap=26)
            self.assertEqual(m_compile.call_args.kwargs["boundary"], "inside")
            self.assertFalse(m_compile.call_args.kwargs["allow_stream_swap"])

    def test_moss_driver_enables_stream_swap_compile_only_for_stream_offloader(self):
        desc = get_family("moss_image")
        self.assertTrue(desc.swap_ring_size)
        self.assertFalse(desc.native_gqa)
        drv = desc.load_driver()
        self.assertTrue(drv.send_only_block_swap)

        class DummyDiT(nn.Module):
            def __init__(self, offloader):
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(8, 8)])
                self.offloader = offloader

        stream_off = object.__new__(LoRAStreamOffloader)
        dit_stream = DummyDiT(stream_off)
        dit_classic = DummyDiT(object())

        with mock.patch("fizgig.families.compile.compile_blocks") as m_compile:
            drv.compile_blocks(dit_stream, boundary="inside", blocks_to_swap=20)
            self.assertEqual(m_compile.call_args.kwargs["boundary"], "outside")
            self.assertTrue(m_compile.call_args.kwargs["allow_stream_swap"])

        with mock.patch("fizgig.families.compile.compile_blocks") as m_compile:
            drv.compile_blocks(dit_classic, boundary="inside", blocks_to_swap=20)
            self.assertEqual(m_compile.call_args.kwargs["boundary"], "inside")
            self.assertFalse(m_compile.call_args.kwargs["allow_stream_swap"])

    def test_moss_park_preserves_swap_opts_and_recompute_hook(self):
        from fizgig.moss_image import model as moss_model

        desc = get_family("moss_image")
        drv = desc.load_driver()
        dit = moss_model.MOSSImageDiT(dim=32, ffn_dim=48, num_heads=4, num_layers=6,
                                      text_dim=16, freq_dim=16, latent_channels=8)
        dit.requires_grad_(False)

        # Simulate an attached trainable LoRA factor alongside frozen base Linear weights.
        class _FakeLoRA(nn.Module):
            def __init__(self):
                super().__init__()
                self.down = nn.Parameter(torch.ones(2, 32))

        dit.layers[0].lora = _FakeLoRA()
        calls = []

        def fake_enable(num_blocks, device, supports_backward=True, **kw):
            calls.append((num_blocks, kw))
            dit.blocks_to_swap = num_blocks

        with mock.patch.object(dit, "enable_block_swap", side_effect=fake_enable), \
             mock.patch.object(dit, "move_to_device_except_swap_blocks"), \
             mock.patch.object(dit, "prepare_block_swap_before_forward"), \
             mock.patch.object(dit, "switch_block_swap_for_training"):
            drv.enable_block_swap(dit, 4, "cpu", send_only=True, ring_size=3, use_pinned_memory=False)
            self.assertEqual(calls[-1], (4, {"send_only": True, "ring_size": 3, "use_pinned_memory": False}))
            token = drv.park_for_preview(dit, "cpu")
            self.assertIsInstance(token, tuple)
            drv.unpark_after_preview(dit, "cpu", token)
            self.assertEqual(calls[-1], (4, {"send_only": True, "ring_size": 3, "use_pinned_memory": False}))

        # Verify compiled CheckpointedBlock recompute hook calls ensure_block_resident.
        seen_idx = []
        dit.gradient_checkpointing = True
        dit.offloader = type("_Off", (), {"ensure_block_resident": lambda _, i: seen_idx.append(i)})()
        blk = nn.Linear(8, 8)
        blocks = nn.ModuleList([blk])
        with mock.patch("fizgig.families.compile.ready_to_compile", return_value=True), \
             mock.patch("torch.compile", side_effect=lambda m, **kw: m):
            fcompile.compile_blocks(dit, blocks, blocks_to_swap=1, boundary="outside", allow_stream_swap=True)
        x = torch.randn(1, 4, 8, requires_grad=True)
        blocks[0](x).sum().backward()
        self.assertEqual(seen_idx, [0, 0])


if __name__ == "__main__":
    unittest.main()
