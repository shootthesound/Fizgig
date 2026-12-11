"""Krea 2's built-in Fine-tune preset launches the fine-tune that was measured on a B300 and an RTX 5090 (8-9 Dec
2026): loading it gives the same training command as picking Fine-tune on the default form at 1 MP with 10 rotations.
And the Pods picker lists the B300, with its note."""
import os
import tempfile
import unittest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.web import pods


def _flags(cmd):
    out = {}
    for i, a in enumerate(cmd):
        if a.startswith("--"):
            out[a] = cmd[i + 1] if i + 1 < len(cmd) and not cmd[i + 1].startswith("--") else True
    return out


class Krea2FineTunePreset(unittest.TestCase):
    def _cmd(self, desc, values, tmp):
        models = {mf.pref_key: os.path.join(tmp, mf.pref_key + ".safetensors") for mf in desc.model_files}
        for p in models.values():
            open(p, "wb").close()
        folder = os.path.join(tmp, "pics")
        os.makedirs(folder, exist_ok=True)
        from PIL import Image
        Image.new("RGB", (64, 64)).save(os.path.join(folder, "a.png"))
        with open(os.path.join(folder, "a.txt"), "w", encoding="utf-8") as f:
            f.write("a picture")
        v = {**values, "LORA_NAME": "x", "LORA_OUTPUT_DIR": tmp, "DATASET_CONFIG": os.path.join(tmp, "d.toml"),
             "SAMPLE_PROMPT": "x"}
        inp = form.inputs(desc, v, models=models, python="python", repo_dir=".", image_folder=folder,
                          cache_root=os.path.join(tmp, "c"), samples_dir=os.path.join(tmp, "s"))
        plan = launch.plan(desc, inp)
        self.assertEqual(plan.problems, [])
        return _flags(plan.stages[-1].cmd)

    def test_preset_is_the_measured_fine_tune(self):
        desc = get("krea2")
        name, preset = next(p for p in desc.presets if "Fine-tune" in p[0])
        self.assertEqual(name, "✨ Krea 2 Fine-tune (1e-5)")
        rows = {r["key"]: r.get("default") for s in form.form(desc)["sections"] for r in s["rows"] if r}
        base = {**form.DEFAULTS, **{k: d for k, d in rows.items() if d is not None}}
        picked = dict(base)
        picked.update(form.kind_sets(desc, "finetune"))
        picked["FAMILY_KIND"] = dict(form.kinds(desc))["finetune"]
        picked.update(FAMILY_FT_ROTATIONS="10", FAMILY_FT_SAVE_EVERY="1", DATASET_MEGAPIXELS="1.0")
        with tempfile.TemporaryDirectory() as tmp:
            a = self._cmd(desc, picked, tmp)
            b = self._cmd(desc, form.apply_preset(desc, dict(base), preset), tmp)
        self.assertEqual(a, b)
        self.assertIs(b.get("--finetune"), True)
        self.assertEqual(b["--optimizer_type"], "adafactor")
        self.assertEqual(float(b["--learning_rate"]), 1e-5)
        self.assertEqual(b["--ft_rotations"], "10")

    def test_pods_picker_lists_the_b300(self):
        gpus = {g["gpu"]: g for g in pods.offers("")["gpus"]}
        self.assertIn("B300", gpus)
        self.assertIn("full fine-tunes", gpus["B300"]["note"])
        self.assertIn("gpu=B300", gpus["B300"]["url"])
        self.assertIn("template=" + pods.TEMPLATE, gpus["B300"]["url"])
        self.assertEqual(gpus["RTX 5090"]["note"], "")


if __name__ == "__main__":
    unittest.main()
