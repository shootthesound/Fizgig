"""Studio's All blocks + / − (stNudge in app.js, #441): each click moves every block that isn't locked by 0.05 on
the primary, on the sliders' 0.05 grid and within -3..3. Locked blocks and blocks the LoRA has nothing in stay as
they are; a block switched off moves too. Runs the real function under node; skipped when node is missing."""
import json
import pathlib
import shutil
import subprocess

import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js"
HTML = pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/index.html"


def _nudge_source():
    s = APP.read_text(encoding="utf-8")
    a = s.index("function stNudge(")
    return s[a:s.index("\nfunction ", a + 1)]


HARNESS = r"""
%s
const blocks = () => ({
  a: {pe: true, ps: 1}, b: {pe: true, ps: 0.5}, locked: {pe: true, ps: 1}, off: {pe: false, ps: 1},
  grey: {pe: true, ps: 1}, top: {pe: true, ps: 2.98}, low: {pe: true, ps: -2.98}, neg: {pe: true, ps: -0.05},
});
const locks = new Set(["locked"]);
const touched = new Set(["a", "b", "locked", "off", "top", "low", "neg"]);
const up = blocks(); stNudge(up, locks, touched, 0.05);
const down = blocks(); stNudge(down, locks, touched, -0.05);
const many = blocks(); for (let i = 0; i < 7; i++) stNudge(many, locks, touched, 0.05);
const noLora = blocks(); stNudge(noLora, locks, null, 0.05);       // before the LoRA's blocks are known: all of them
const ps = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v.ps]));
console.log(JSON.stringify({up: ps(up), down: ps(down), many: ps(many), noLora: ps(noLora),
  enabled: Object.fromEntries(Object.entries(up).map(([k, v]) => [k, v.pe]))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_all_blocks_step():
    r = json.loads(subprocess.run(["node", "-e", HARNESS % _nudge_source()], capture_output=True, text=True,
                                  check=True).stdout)
    assert r["up"] == {"a": 1.05, "b": 0.55, "locked": 1, "off": 1.05, "grey": 1, "top": 3, "low": -2.95, "neg": 0}
    assert r["down"] == {"a": 0.95, "b": 0.45, "locked": 1, "off": 0.95, "grey": 1, "top": 2.95, "low": -3, "neg": -0.1}
    assert r["many"]["a"] == 1.35 and r["many"]["b"] == 0.85            # no drift off the 0.05 grid
    assert r["noLora"]["grey"] == 1.05
    assert r["enabled"]["off"] is False                                 # on / off is left alone
    assert json.dumps(r["up"]["neg"]) == "0"                            # exactly 0, never -0


def test_buttons_sit_beside_invert():
    s = HTML.read_text(encoding="utf-8")
    i = s.index('data-bulk="invert"')
    assert s.index('data-bulk="up"') > i and s.index('data-bulk="down"') > i
    assert 'data-bulk="up"' in s[i:i + 400] and 'data-bulk="down"' in s[i:i + 400]
