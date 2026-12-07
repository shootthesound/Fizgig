"""CPU checks for --block_swap_ring_size (SWAP_RING_SIZE): UI, launch flags, and memory planner/estimate."""

import os
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch, quant, train  # noqa: E402
from fizgig.families.registry import get  # noqa: E402


class _FakeDriver:
    send_only_block_swap = True

    def __init__(self, cap=26):
        self._cap = cap

    def max_blocks_to_swap(self):
        return self._cap

    def precision_problem(self, *a, **k):
        return ""


class TestSwapRingSize(unittest.TestCase):
    def test_form_and_launch_command(self):
        desc = get("krea2")
        self.assertEqual(form.DEFAULTS["SWAP_RING_SIZE"], "2 (default)")
        mem = [s for s in form.form(desc)["sections"] if s["id"] == "memory"]
        self.assertEqual(len(mem), 1)
        row = next(r for r in mem[0]["rows"] if r["key"] == "SWAP_RING_SIZE")
        self.assertEqual(row["label"], "Faster block swap: blocks held on the card")

        plan = types.SimpleNamespace(
            precision="bf16", blocks_to_swap=20, dirs=[], files=[],
            compiled=False, checkpoints=False, preview_checkpoint_cache=False, preview_int8=False,
        )
        models = {mf.pref_key: "m.safetensors" for mf in desc.model_files}
        base_vals = {
            **form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t", "BLOCKS_SWAP": "20",
        }
        st2 = form.inputs(desc, base_vals, models=models, python="py", repo_dir=".", image_folder="d",
                          cache_root="c", samples_dir="s", send_only_swap=True)
        st2["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--block_swap_ring_size", launch.train_command(desc, st2, plan))

        st3 = form.inputs(desc, {**base_vals, "SWAP_RING_SIZE": "3"}, models=models, python="py", repo_dir=".",
                          image_folder="d", cache_root="c", samples_dir="s", send_only_swap=True)
        st3["DATASET_CONFIG"] = "ds.toml"
        cmd3 = launch.train_command(desc, st3, plan)
        idx = cmd3.index("--block_swap_ring_size")
        self.assertEqual(cmd3[idx + 1], "3")

        # Classic swap (send_only_swap=False) must not pass --block_swap_ring_size.
        st_classic = form.inputs(desc, {**base_vals, "SWAP_RING_SIZE": "3"}, models=models, python="py", repo_dir=".",
                                 image_folder="d", cache_root="c", samples_dir="s", send_only_swap=False)
        st_classic["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--block_swap_ring_size", launch.train_command(desc, st_classic, plan))

    def test_train_parser_default_and_override(self):
        p = train.setup_parser()
        a0 = p.parse_args(["--family", "krea2", "--dit", "x", "--output_dir", "o", "--output_name", "n"])
        self.assertEqual(a0.block_swap_ring_size, 2)
        a3 = p.parse_args([
            "--family", "krea2", "--dit", "x", "--output_dir", "o", "--output_name", "n",
            "--block_swap_ring_size", "3",
        ])
        self.assertEqual(a3.block_swap_ring_size, 3)

    def test_ring_two_leaves_plans_and_estimates_unchanged(self):
        desc, drv = get("krea2"), _FakeDriver(cap=26)
        for free in (11.2, 14.5, 16.0, 21.0, 25.0):
            for prec in ("auto", "int8", "bf16"):
                for mp in (0.25, 1.0):
                    p_def = quant.plan(desc, drv, prec, -1, free_gb=free, megapixels=mp)
                    p_r2 = quant.plan(desc, drv, prec, -1, free_gb=free, megapixels=mp, ring_size=2)
                    self.assertEqual(p_def[:2], p_r2[:2], (free, prec, mp))
        self.assertEqual(quant.swap_saved_gb(desc, 0.84, 26), quant.swap_saved_gb(desc, 0.84, 26, ring_size=2))
        self.assertEqual(quant.swap_blocks_for(desc, 0.84, 5.0), quant.swap_blocks_for(desc, 0.84, 5.0, ring_size=2))
        self.assertEqual(
            quant.fits(desc, "bf16", 26, 9.0, 1.0),
            quant.fits(desc, "bf16", 26, 9.0, 1.0, ring_size=2),
        )
        self.assertEqual(
            quant.share_shortfall(desc, drv, "bf16", 26, 1.0, free_gb=7.5),
            quant.share_shortfall(desc, drv, "bf16", 26, 1.0, free_gb=7.5, ring_size=2),
        )

    def test_ring_above_two_counts_extra_blocks_on_card(self):
        desc, drv = get("krea2"), _FakeDriver(cap=26)
        # Each ring slot above 2 holds 1 more block on the card; 0 swapped holds nothing.
        self.assertEqual(quant.swap_saved_gb(desc, 0.84, 0, ring_size=3), 0.0)
        self.assertAlmostEqual(quant.swap_saved_gb(desc, 0.84, 26, ring_size=2) - quant.swap_saved_gb(desc, 0.84, 26, ring_size=3), 0.84)
        self.assertAlmostEqual(quant.swap_saved_gb(desc, 0.84, 26, ring_size=2) - quant.swap_saved_gb(desc, 0.84, 26, ring_size=4), 1.68)

        # Auto swap: needs 1 more swapped block for ring=3, 2 more for ring=4.
        p2 = quant.plan(desc, drv, "bf16", -1, free_gb=15.0, megapixels=1.0, ring_size=2)
        p3 = quant.plan(desc, drv, "bf16", -1, free_gb=15.0, megapixels=1.0, ring_size=3)
        p4 = quant.plan(desc, drv, "bf16", -1, free_gb=15.0, megapixels=1.0, ring_size=4)
        self.assertEqual(p3[1], p2[1] + 1)
        self.assertEqual(p4[1], p2[1] + 2)

        # Tight 12 GB card: int8 with 26 swapped at 1 MP (19.1 - 26*0.42 = 8.18 GB) fits 9.7 GB free at ring=2,
        # but ring=3 leaves only 25*0.42 freed (8.60 GB > 8.20 GB budget), so Auto drops to nf4 instead of OOMing.
        auto2 = quant.plan(desc, drv, "auto", -1, free_gb=9.7, megapixels=1.0, ring_size=2)
        auto3 = quant.plan(desc, drv, "auto", -1, free_gb=9.7, megapixels=1.0, ring_size=3)
        self.assertEqual(auto2[:2], ("int8", 26))
        self.assertEqual(auto3[0], "nf4")

        # Memory estimates (fits & share_shortfall) allow for the extra slot(s).
        self.assertTrue(quant.fits(desc, "int8", 26, free_gb=9.7, megapixels=1.0, ring_size=2))
        self.assertFalse(quant.fits(desc, "int8", 26, free_gb=9.7, megapixels=1.0, ring_size=3))
        self.assertEqual(quant.share_shortfall(desc, drv, "bf16", 26, 1.0, free_gb=7.6, ring_size=2), "")
        self.assertIn("needs ~", quant.share_shortfall(desc, drv, "bf16", 26, 1.0, free_gb=7.6, ring_size=3))

    def test_small_plans_swap_classically_with_no_ring_slots(self):
        # Below quant.SEND_ONLY_MIN_BLOCKS swapped the run swaps the classic way, so a bigger ring holds nothing there
        desc, per = get("krea2"), 0.84
        self.assertEqual(quant.SEND_ONLY_MIN_BLOCKS, 4)
        for short, ring2, ring3, ring4 in ((0.5, 1, 1, 1), (1.5, 2, 2, 4), (2.4, 3, 4, 5), (3.0, 4, 5, 6)):
            self.assertEqual([quant.swap_blocks_for(desc, per, short, ring_size=r) for r in (2, 3, 4)],
                             [ring2, ring3, ring4], short)
            for r in (2, 3, 4):                      # whatever it plans frees the shortfall
                n = quant.swap_blocks_for(desc, per, short, ring_size=r)
                self.assertGreaterEqual(quant.swap_saved_gb(desc, per, n, ring_size=r) + 1e-9, short, (short, r))
        self.assertEqual(quant.swap_saved_gb(desc, per, 3, ring_size=4), quant.swap_saved_gb(desc, per, 3))

    def test_row_shows_only_with_faster_block_swap_on(self):
        desc = get("krea2")
        self.assertIn("SWAP_RING_SIZE", form.state(desc, dict(form.DEFAULTS))["hidden"])
        self.assertNotIn("SWAP_RING_SIZE", form.state(desc, dict(form.DEFAULTS), send_only=True)["hidden"])

    def test_quant_load_base_forwards_ring_size_only_when_supported(self):
        seen = []

        class StreamDriver:
            send_only_block_swap = True

            def max_blocks_to_swap(self):
                return 26

            def load_planned(self, *a):
                return None

            def load_dit(self, path, device):
                return types.SimpleNamespace(
                    offloader=types.SimpleNamespace(copier=object(), S=28, B=3)
                )

            def enable_block_swap(self, dit, swap, device, supports_backward, send_only=False, ring_size=2):
                seen.append((swap, send_only, ring_size))

        class LegacyDriver:
            send_only_block_swap = True

            def max_blocks_to_swap(self):
                return 26

            def load_planned(self, *a):
                return None

            def load_dit(self, path, device):
                return types.SimpleNamespace()

            def enable_block_swap(self, dit, swap, device, supports_backward, send_only=False):
                seen.append((swap, send_only, "no-arg"))

        with patch("fizgig.families.quant.quantize"):
            quant.load_base(StreamDriver(), "x.safetensors", "cuda", "bf16", 20, send_only=True, ring_size=3)
            quant.load_base(LegacyDriver(), "x.safetensors", "cuda", "bf16", 20, send_only=True, ring_size=3)
        self.assertEqual(seen, [(20, True, 3), (20, True, "no-arg")])


if __name__ == "__main__":
    unittest.main()
