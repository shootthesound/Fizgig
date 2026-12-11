"""#449: an Edit LoRA run previews on the Edit pairs card's Test photo, never the Samples tab's Reference. With both
rows showing, people filled in both and couldn't tell which did what. The Samples Reference row hides while Edit LoRA
is the kind of training; every other kind keeps it."""
from fizgig.families import form
from fizgig.families.registry import get


def test_the_samples_reference_hides_for_an_edit_run_only():
    desc = get("klein")
    kinds = dict(form.kinds(desc))
    assert desc.edit_training and desc.reference_kind
    v = dict(form.DEFAULTS)
    edit = form.state(desc, {**v, "FAMILY_KIND": kinds["edit"]})["hidden"]
    assert "SAMPLE_REFERENCE" in edit and "_edit_samples_note" not in edit
    std = form.state(desc, {**v, "FAMILY_KIND": kinds["standard"]})["hidden"]
    assert "SAMPLE_REFERENCE" not in std and "_edit_samples_note" in std
