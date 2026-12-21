"""H3 Studio on a small-RAM machine unloads the base for the text encoder and loads it again after: the LoRAs wired onto
the new base get the sliders that were in force (a donor is wired switched off and a primary at 1.0, so without this a
two-LoRA render ran with the primary alone at full strength)."""
from fizgig.repair_studio.h3_engine import H3RepairEngine as E


def _engine(calls):
    e = object.__new__(E)
    e.device, e.dit, e.primary_path, e.donor_path = "cpu", None, "his.safetensors", "orbit.safetensors"
    e._status = lambda *a, **k: None
    e._load_dit_and_turbo = lambda: calls.append("base")
    e._wire_primary = lambda p: calls.append("primary")
    e._wire_donor = lambda p: calls.append("donor")
    e.apply_state = lambda st: calls.append(("sliders", st))
    return e


def test_reload_after_the_text_encoder_applies_the_sliders_again():
    calls, state = [], object()
    e = _engine(calls)
    e._last_state = state
    e._dit_restore("unload")
    assert calls == ["base", "primary", "donor", ("sliders", state)]


def test_reload_with_no_sliders_set_only_wires():
    calls = []
    e = _engine(calls)
    e._last_state = None
    e._dit_restore("unload")
    assert calls == ["base", "primary", "donor"]
