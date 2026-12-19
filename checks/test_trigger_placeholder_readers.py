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


def test_a_folder_with_no_saved_trigger_uses_the_word_its_captions_open_with(tmp_path):
    """A folder captioned elsewhere and never opened on the Captions tab has no saved trigger word. {trigger} then
    takes the word its captions open with (what the server already finds for DOP), not nothing."""
    from fizgig.families import form, launch
    from fizgig.families.registry import get as get_family

    class Plan:
        files, console, dirs = [], [], []
    desc = get_family("anima")
    for saved, found, want in (("", "ohwx", "ohwx, a woman\n"), ("zwxem", "ohwx", "zwxem, a woman\n"), ("", "", "a woman\n")):
        v = {**form.DEFAULTS, "LORA_NAME": "mine", "SAMPLE_ENABLED": True, "SAMPLE_PROMPT": "{trigger}, a woman",
             "CAPTION_TRIGGER_WORD": saved, "DOP_FOLDER_TRIGGER": found}
        st = form.inputs(desc, v, models={}, python="python", repo_dir=".", image_folder=str(tmp_path),
                         cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))
        st.update(DATASET_CONFIG=str(tmp_path / "d.toml"), LORA_OUTPUT_DIR=str(tmp_path / "out"))
        plan = Plan()
        plan.files, plan.dirs = [], []
        launch.train_command(desc, st, plan)
        assert next(body for p, body in plan.files if p.endswith("_prompts.txt")) == want, (saved, found)
