"""A saved preset is settings, not a run: it doesn't carry the LoRA's name.

Saving a preset kept LORA_NAME, and loading it into the next job replaced that job's own name (the training
folder's) with the earlier run's, so a queue of jobs from one preset all asked for the same name (#455). The
trigger word was already left out for the same reason. A run's own record still carries its name: Start again with
these settings loads the whole record."""
from fizgig.families import form
from fizgig.families.registry import get


def test_a_preset_neither_saves_nor_loads_the_name():
    desc = get("krea2")
    saved = form.to_preset(desc, {**form.DEFAULTS, "LORA_NAME": "old_dataset", "NETWORK_DIM": "32"})
    assert "LORA_NAME" not in saved and str(saved["NETWORK_DIM"]) == "32"
    job = form.apply_preset(desc, {**form.DEFAULTS, "LORA_NAME": "new_dataset"}, saved)
    assert job["LORA_NAME"] == "new_dataset" and str(job["NETWORK_DIM"]) == "32"


def test_a_preset_saved_before_this_doesnt_rename_the_job():
    desc = get("krea2")
    old_file = {"LORA_NAME": "old_dataset", "NETWORK_DIM": "32"}             # as presets were written until now
    job = form.apply_preset(desc, {**form.DEFAULTS, "LORA_NAME": "new_dataset"}, old_file)
    assert job["LORA_NAME"] == "new_dataset" and str(job["NETWORK_DIM"]) == "32"


def test_a_runs_own_record_keeps_its_name():
    desc = get("krea2")
    job = form.apply_preset(desc, {**form.DEFAULTS, "LORA_NAME": "something"}, {"LORA_NAME": "that_run"}, whole=True)
    assert job["LORA_NAME"] == "that_run"
