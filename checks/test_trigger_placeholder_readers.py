"""A run whose Samples prompts use {trigger} (#455): everything that reads the run's recorded prompts afterwards
sees them with the run's trigger word in, as its previews were rendered.

The record keeps the prompts as typed. The Profiler's default prompt looked for the trigger word in the first one,
found only the placeholder and fell back to a stock portrait; the gallery's prompt labels showed the placeholder."""
from fizgig.web import history, server, tools


def _runs(tmp_path):
    return [{"lora": "mine", "output_dir": str(tmp_path), "family": "anima", "image_folder": "",
             "values": {"SAMPLE_PROMPT": "{trigger}, a woman in a garden\na harbour, {trigger} at dusk\na woman",
                        "CAPTION_TRIGGER_WORD": "zwxem"}}]


def test_the_profilers_prompt_is_the_runs_own(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "runs", lambda: _runs(tmp_path))
    prompt, bare = tools._run_sample_prompt(str(tmp_path / "mine-000004.safetensors"), "zwxem")
    assert prompt == "zwxem, a woman in a garden" and bare == "a woman in a garden"


def test_the_gallerys_prompts_have_the_word_in(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "runs", lambda: _runs(tmp_path))
    assert server.run_prompts(str(tmp_path), "mine") == ["zwxem, a woman in a garden", "a harbour, zwxem at dusk",
                                                         "a woman"]
