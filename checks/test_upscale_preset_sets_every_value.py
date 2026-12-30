"""Picking an Upscale preset (Studio, MiniMax H3) fills Steps, the section length and the step weighting as well as
Denoise. A comment placed in the middle of the line had taken those three with it."""
import json
import os
import re
import shutil
import subprocess

import pytest

APP = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static", "app.js")


def test_a_preset_fills_every_box():
    node = shutil.which("node")
    if not node:
        pytest.skip("needs Node")
    with open(APP, encoding="utf-8") as f:
        js = f.read().replace("\r\n", "\n")
    presets = re.search(r"^const UP_PRESETS = \{.*?^\};", js, re.S | re.M).group(0)
    handler = re.search(r'^  \$\("stUpPreset"\)\.addEventListener\("change", (async \(\) => \{.*?^  \})\);', js, re.S | re.M).group(1)
    code = """const boxes = {}, $ = (id) => boxes[id] = boxes[id] || {value: "as it was"}, S = {st: {}};
const studioUpSummary = () => {}, studioH3Remember = () => {}, studioPending = () => {};
""" + presets + "\nconst picked = " + handler + """;
(async () => {
  $("stUpPreset").value = "creative3";
  await picked();
  console.log(JSON.stringify(["stUpDen", "stUpSteps", "stUpSec", "stUpBias"].map((id) => $(id).value)));
})();"""
    out = subprocess.run([node, "-"], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [0.98, 4, "2.33", -0.4]
