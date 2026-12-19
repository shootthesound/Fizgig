"""A model's own speed settings are family abilities: their rows sit in the Memory card of a family that declares
them and nowhere else, and a family without them never gets their flags."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch  # noqa: E402
from fizgig.families.registry import get, training_families  # noqa: E402

KEYS = {"NATIVE_GQA", "SWAP_RING_SIZE"}


def _where(desc):
    return {r["key"]: s["id"] for s in form.form(desc)["sections"] for r in s["rows"] if r["key"] in KEYS}


class TestFamilyOnlyRows(unittest.TestCase):
    def test_rows_only_where_declared(self):
        for desc in training_families():
            want = ({"NATIVE_GQA"} if desc.native_gqa else set()) | (
                {"SWAP_RING_SIZE"} if desc.swap_ring_size else set()
            )
            got = _where(desc)
            self.assertEqual(set(got), want, desc.key)
            self.assertTrue(all(sid == "memory" for sid in got.values()), desc.key)
            self.assertNotIn("experimental", [s["id"] for s in form.form(desc)["sections"]], desc.key)
        self.assertEqual(set(_where(get("krea2"))), KEYS)

    def test_no_flags_for_a_family_without_them(self):
        desc = get("klein")
        plan = types.SimpleNamespace(precision="bf16", blocks_to_swap=12, dirs=[], files=[], compiled=False,
                                     checkpoints=False, preview_checkpoint_cache=False, preview_int8=False)
        models = {mf.pref_key: "m.safetensors" for mf in desc.model_files}
        st = form.inputs(desc, {**form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t", "BLOCKS_SWAP": "12",
                                "NATIVE_GQA": True, "SWAP_RING_SIZE": "3"}, models=models, python="py", repo_dir=".",
                         image_folder="d", cache_root="c", samples_dir="s", send_only_swap=True)
        st["DATASET_CONFIG"] = "ds.toml"
        cmd = launch.train_command(desc, st, plan)
        self.assertNotIn("--native_gqa", cmd)
        self.assertNotIn("--block_swap_ring_size", cmd)


if __name__ == "__main__":
    unittest.main()
