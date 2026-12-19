"""RefMod's token readout (#435): a neutral note while the estimate is under the node pack's 5,120 default, a warning
(the page's "⚠" mark) only when it is over."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form  # noqa: E402
from fizgig.families import refmod as rm  # noqa: E402


def _row():
    from fizgig.families import registry
    rows = [r for s in form.refmod_form(registry.get("minimax"))["sections"] for r in s["rows"]]
    return next(r for r in rows if r["key"] == "REFMOD_TOKENS")


def test_the_readout_is_an_informing_note():
    assert _row().get("note_info") is True


def test_the_warning_mark_only_when_over_the_cap():
    under = form.refmod_state({"MINIMAX_REFMOD_GRID": rm.REFMOD_GRID_OPTIONS[2], "MINIMAX_REFMOD_REFS": "8",
                               "DATASET_MEGAPIXELS": "0.25"})["notes"]["REFMOD_TOKENS"]
    over = form.refmod_state({"MINIMAX_REFMOD_GRID": rm.REFMOD_GRID_OPTIONS[0], "MINIMAX_REFMOD_REFS": "8",
                              "DATASET_MEGAPIXELS": "1.0"})["notes"]["REFMOD_TOKENS"]
    assert "under" in under and not under.startswith("⚠")
    assert "above" in over and over.startswith("⚠")
