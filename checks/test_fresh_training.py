"""A different training folder starts the Subjects card and the regularisation sets over for every model: one subject,
an ordinary LoRA, no other subject folders, no regularisation set. A run trained two old subject folders, with Isolation, from a closed card (4 Dec 2026)."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch  # noqa: E402
from fizgig.families.registry import get  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig")


def _js_keys():
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    body = re.search(r"const FOLDER_KEYS = \[(.*?)\];", js, re.S).group(1)
    return tuple(re.findall(r'"([A-Z0-9_]+)"', body))


def test_the_page_and_the_server_reset_the_same_settings():
    assert _js_keys() == form.FOLDER_KEYS
    assert all(k in form.DEFAULTS for k in form.FOLDER_KEYS)
    for keep in ("FAMILY_DOP_TRIGGER", "FAMILY_DOP_CLASS", "FAMILY_SUBJECT_KIND", "LEARNING_RATE"):
        assert keep not in form.FOLDER_KEYS                     # subject 1 and everything else stay


def test_the_saved_settings_come_back_as_one_subject_and_off():
    saved = {"krea2": {**form.DEFAULTS, "FAMILY_MULTICONCEPT": True, "FAMILY_CONCEPT_COUNT": "4 subjects",
                       "FAMILY_SUBJECTS": "4 subjects", "FAMILY_CONCEPT_DIR": "S:/a", "FAMILY_CONCEPT_DIR3": "S:/b",
                       "FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True, "FAMILY_PEOPLE_MODE": form.PEOPLE_MODES[2],
                       "FAMILY_DOP_TRIGGER": "zwxem", "LEARNING_RATE": "3e-4", "FAMILY_REG_ON": True,
                       "FAMILY_REG_DIR": "S:/reg", "FAMILY_FT_REG_DIR": "S:/ftreg"},
             "klein": {"FAMILY_CONCEPT_DIR": "S:/c", "NETWORK_DIM": 16}, "note": "kept"}
    fresh = form.fresh_training(saved)
    assert saved["krea2"]["FAMILY_CONCEPT_DIR"] == "S:/a"              # a new dict, the saved one untouched
    assert fresh["note"] == "kept" and fresh["klein"] == {"NETWORK_DIM": 16}
    k = fresh["krea2"]
    assert k["FAMILY_DOP_TRIGGER"] == "zwxem" and k["LEARNING_RATE"] == "3e-4"
    desc = get("krea2")
    values = {**form.DEFAULTS, **k, "MASKED_TRAINING": False}
    st = {**values, "image_folder": "", "multiconcept": bool(values.get("FAMILY_MULTICONCEPT")),
          "extra_folders": [values.get("FAMILY_CONCEPT_DIR"), values.get("FAMILY_CONCEPT_DIR3")]}
    assert not launch.multi_person_on(desc, st) and not values["FAMILY_MULTICONCEPT"]
    assert not values["FAMILY_REG_ON"] and values["FAMILY_REG_DIR"] == "" and values["FAMILY_FT_REG_DIR"] == ""
    assert values["FAMILY_SUBJECTS"] == form.SUBJECT_COUNTS[0] and values["FAMILY_PEOPLE_MODE"] == form.PEOPLE_MODES[0]


def test_the_server_and_the_folder_box_call_it():
    srv = open(os.path.join(ROOT, "web", "server.py"), encoding="utf-8").read()
    assert 'if b.get("fresh_training"):' in srv and "fresh_training(st[\"values\"])" in srv
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    i = js.index("const setFolder = () => {")
    assert "trainingFresh();" in js[i:i + 300]
    assert "fresh_training: true" in js
