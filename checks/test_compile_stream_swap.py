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


if __name__ == "__main__":
    unittest.main()
