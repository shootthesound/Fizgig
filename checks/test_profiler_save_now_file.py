"""The Profiler fills in the run's own prompt and likeness photos for a Save now file (<run>-step0001234) as it does
for an epoch's."""
import pytest

from fizgig.web import gallery_likeness, history, tools


@pytest.mark.parametrize("name", ["mine", "mine-000004", "mine-step0001234"])
def test_a_runs_files_are_known_as_its_own(monkeypatch, tmp_path, name):
    monkeypatch.setattr(history, "runs", lambda *a, **k: [
        {"lora": "mine", "output_dir": str(tmp_path), "family": "krea2",
         "values": {"SAMPLE_PROMPT": "trigword, a red car in the rain", "CAPTION_TRIGGER_WORD": "trigword"}}])
    monkeypatch.setattr(history, "image_folder_of", lambda lora, out: str(tmp_path) if lora == "mine" else "")
    monkeypatch.setattr(gallery_likeness, "dataset_pick", lambda d: ["a.png", "b.png"])
    monkeypatch.setattr("fizgig.utils.st_meta.read_metadata", lambda p: {"ss_trigger_word": "trigword"})
    got = tools.profile_prefill(str(tmp_path / f"{name}.safetensors"))
    assert "a red car in the rain" in got["prompt"]
    assert [b.replace("\\", "/").rsplit("/", 1)[-1] for b in got["baselines"]] == ["a.png", "b.png"]
