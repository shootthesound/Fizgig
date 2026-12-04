"""A caption line shrinks as soon as text is deleted from it (Captions tab, app.js).

The page-wide input listener sizes a fit-text box with `grow` set, which only ever makes it taller. Each caption
line also has its own input listener that fits it without `grow`, so deleting half a long line brings the box back
down at once rather than at the next render. This runs the real `fitText` under node against a stand-in box and
checks the line has its own listener. Skipped when node is missing.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js"


def _src():
    return APP.read_text(encoding="utf-8")


def _fit_text_block(s):
    a = s.index("const fitFrame = (ta) =>")
    e = s.index("function fitText(", a)
    return s[a:s.index("\n}\n", e) + 3]


HARNESS = r"""
class Box {
  constructor() { this.isConnected = true; this.offsetParent = {}; this.scroll = 120; this.h = 122;
    const self = this; this.style = { set height(v) { self.h = v === "" ? 22 : parseInt(v); }, get height() { return self.h; } }; }
  get offsetHeight() { return this.h; }
  get clientHeight() { return this.h - 2; }
  get scrollHeight() { return Math.max(this.scroll, this.h - 2); }
  closest() { return {}; }
}
const innerHeight = 900;
const capHlPaint = () => {};
const capHlPlace = () => {};
%s
const b = new Box();
b.scroll = 40;                       // half the text deleted
fitText(b, true);                    // the page-wide listener: grow only
const afterGrow = b.h;
fitText(b);                          // the line's own listener
console.log(JSON.stringify({afterGrow, afterOwn: b.h}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_deleting_text_shrinks_the_line():
    out = subprocess.run(["node", "-e", HARNESS % _fit_text_block(_src())], capture_output=True, text=True,
                         check=True).stdout
    r = json.loads(out)
    assert r["afterGrow"] == 122          # grow alone keeps the old height
    assert r["afterOwn"] == 42            # the line's own fit brings it down to its text


def test_caption_line_has_its_own_input_listener():
    s = _src()
    a = s.index("function captionLines(")
    body = s[a:s.index("\nfunction ", a + 10)]
    assert 'box.addEventListener("input", () => fitText(box))' in body
