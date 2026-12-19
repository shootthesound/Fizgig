"""#442: picking another model and coming back keeps the settings (and the preset) you chose for the first one. The
page took the model's first preset again on every switch, so MiniMax H3's rank 16 / 60 epochs silently became Fast
(rank 8 / 50 epochs) and trained that. A model's own saved values now come back; only a first visit takes its first
preset. 'Back to the normal view' still starts clean, and says so beside the preset box."""
import os
import re

APP = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static", "app.js")


def _choose_family():
    s = open(APP, encoding="utf-8").read()
    m = re.search(r"async function chooseFamily\(key, fresh = false\) \{(.*?)\n\}\n", s, re.S)
    assert m, "chooseFamily not found"
    return s, m.group(1)


def test_a_switch_restores_the_models_own_values():
    _, body = _choose_family()
    assert "} else if (S.all[key]) {" in body
    assert "S.all[key] && !fresh" not in body          # the old rule: a switch dropped them for the first preset


def test_the_normal_view_says_the_preset_went_back():
    s, _ = _choose_family()
    assert "S.presetBack = first && S.values.__preset && S.values.__preset !== first.name ? first.name : \"\";" in s
    assert "your settings are back to this preset" in s
