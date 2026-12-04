"""Checks for parameterizing block_swap_ring_size across form, launch, train, and quant."""
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch, quant, train  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402


class TestSwapRingSize(unittest.TestCase):
    def test_form_and_launch_command(self):
        self.assertEqual(form.DEFAULTS["SWAP_RING_SIZE"], "2 (default)")
        desc = get_family("krea2")
        plan = types.SimpleNamespace(
            precision="bf16", blocks_to_swap=26, dirs=[], files=[],
            compiled=True, checkpoints=False, preview_checkpoint_cache=False, preview_int8=False,
        )
        base = {**form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t", "BLOCKS_SWAP": "26"}
        models = {"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"}

        st_def = form.inputs(desc, base, models=models, python="py", repo_dir=".", image_folder="d",
                             cache_root="c", samples_dir="s", send_only_swap=True)
        st_def["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--block_swap_ring_size", launch.train_command(desc, st_def, plan))

        st_3 = form.inputs(desc, {**base, "SWAP_RING_SIZE": "3"}, models=models, python="py", repo_dir=".",
                           image_folder="d", cache_root="c", samples_dir="s", send_only_swap=True)
        st_3["DATASET_CONFIG"] = "ds.toml"
        cmd_3 = launch.train_command(desc, st_3, plan)
        idx = cmd_3.index("--block_swap_ring_size")
        self.assertEqual(cmd_3[idx + 1], "3")

        # Without send_only_swap or with blocks_swap=0, flag is omitted
        st_nosend = form.inputs(desc, {**base, "SWAP_RING_SIZE": "3"}, models=models, python="py", repo_dir=".",
                                image_folder="d", cache_root="c", samples_dir="s", send_only_swap=False)
        st_nosend["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--block_swap_ring_size", launch.train_command(desc, st_nosend, plan))

        st_noswap = form.inputs(desc, {**base, "BLOCKS_SWAP": "0", "SWAP_RING_SIZE": "3"}, models=models,
                                python="py", repo_dir=".", image_folder="d", cache_root="c", samples_dir="s",
                                send_only_swap=True)
        st_noswap["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--block_swap_ring_size", launch.train_command(desc, st_noswap, plan))

    def test_train_parser_default_and_override(self):
        p = train.setup_parser()
        a_def = p.parse_args(["--family", "krea2", "--dit", "d", "--dataset_config", "c", "--output_dir", "o", "--output_name", "n"])
        self.assertEqual(a_def.block_swap_ring_size, 2)
        a_3 = p.parse_args(["--family", "krea2", "--dit", "d", "--dataset_config", "c", "--output_dir", "o", "--output_name", "n",
                            "--block_swap_ring_size", "3"])
        self.assertEqual(a_3.block_swap_ring_size, 3)

    def test_quant_load_base_forwards_ring_size_only_when_supported(self):
        class RingDriver:
            send_only_block_swap = True
            loads_quantized = False
            calls = []

            def load_planned(self, *a):
                return None

            def max_blocks_to_swap(self):
                return 26

            def load_dit(self, path, device):
                return types.SimpleNamespace(offloader=types.SimpleNamespace(copier=True, S=28, B=3))

            def enable_block_swap(self, dit, num_blocks, device, supports_backward=True, send_only=False, ring_size=2):
                self.calls.append((num_blocks, send_only, ring_size))

        drv = RingDriver()
        with mock.patch("fizgig.families.quant.quantize"):
            quant.load_base(drv, "d.safetensors", "cuda", "bf16", blocks_to_swap=20, send_only=True, ring_size=3)
        self.assertEqual(drv.calls, [(20, True, 3)])

        class LegacyDriver(RingDriver):
            calls = []

            def enable_block_swap(self, dit, num_blocks, device, supports_backward=True, send_only=False):
                self.calls.append((num_blocks, send_only))

        ldrv = LegacyDriver()
        with mock.patch("fizgig.families.quant.quantize"):
            quant.load_base(ldrv, "d.safetensors", "cuda", "bf16", blocks_to_swap=20, send_only=True, ring_size=3)
        self.assertEqual(ldrv.calls, [(20, True)])


if __name__ == "__main__":
    unittest.main()
