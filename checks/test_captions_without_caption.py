"""The Captions tab's Captions filter (#475): only the files that still need a caption - no caption file, or an empty
one - with their count; greyed out and back on All files when there are none. The page's own functions run in node."""
import json
import os
import re
import shutil
import subprocess

import pytest

STATIC = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static")
JS = open(os.path.join(STATIC, "app.js"), encoding="utf-8").read()


def _between(start, end):
    i = JS.index(start)
    return JS[i:JS.index(end, i)]


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the page's code")
def test_the_filter_shows_the_files_still_to_caption():
    fill = _between("const capBlank = ", "// a card's loss-watch tag")
    fill = fill[:fill.index("\n}\n") + 3]
    pick = _between("  let items = q ? all.filter", '  const lf = $("capLossFilter")')
    script = """
const S = {cap: {items: []}}, q = "";
const sel = {value: "blank", disabled: false, options: [{}, {}]}, $ = () => sel;
%s
const show = (items) => { S.cap.items = items; capBlankFilterFill(); const all = items;
  %s
  return {names: items_.map((i) => i.name), text: sel.options[1].textContent, off: sel.disabled, value: sel.value}; };
const some = [{name: "none", caption: null}, {name: "empty", caption: ""}, {name: "spaces", caption: " \\n"},
  {name: "done", caption: "a dog"}];
const out = [show(some)]; sel.value = "blank"; out.push(show(some.slice(3)));
console.log(JSON.stringify(out));
""" % (fill, re.sub(r"\bitems\b(?!\s*:)", "items_", pick))
    r = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    some, none = json.loads(r.stdout)
    assert some == {"names": ["none", "empty", "spaces"], "text": "Without a caption (3)", "off": False, "value": "blank"}
    assert none == {"names": ["done"], "text": "Without a caption (0)", "off": True, "value": ""}


def test_it_is_wired_and_never_hides_a_picture_opened_from_a_run():
    html = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()
    assert html.index('id="capSort"') < html.index('id="capBlankFilter"') < html.index('id="capLossFilter"')
    assert '$("capBlankFilter").addEventListener("change"' in JS
    assert '$("capBlankFilter").value = $("capLossFilter").value = "";' in _between("function imageLossToCaptions(", "\n}\n")
