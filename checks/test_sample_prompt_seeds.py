"""A preview prompt's own seed (#420): a Samples-tab line ending --seed N (or kohya's --d N) renders on that seed every
round, so prompts in pairs - with and without the trigger word - share one; the others count up from the Seed box as
before. The flag never reaches the text encoder, in the prompt file or a live change of the previews."""
import json

from fizgig.families import form, launch
from fizgig.families.registry import get as get_family
from fizgig.families.sample_prompts import round_seeds, seed_at, split_line
from fizgig.families.train import _read_sample_override


def test_a_line_and_its_seed():
    assert split_line("zwxem, a woman --seed 77") == ("zwxem, a woman", 77)
    assert split_line("a woman --d 5 --w 512") == ("a woman", 5)
    assert split_line("a woman --w 512") == ("a woman", None)
    assert split_line("a woman, mid-century--modern chair") == ("a woman, mid-century--modern chair", None)


def test_the_rounds_seeds():
    assert round_seeds(1234, None, 3) == 1234 and seed_at(1234, 2) == 1236            # as before
    seeds = round_seeds(1234, [77, 77, None, 9], 4)
    assert seeds == [77, 77, 1236, 9] and [seed_at(seeds, i) for i in range(4)] == seeds


class _Plan:
    files, console, dirs = [], [], []


def _flags(tmp_path, prompts):
    desc = get_family("anima")
    v = {**form.DEFAULTS, "LORA_NAME": "mine", "SAMPLE_ENABLED": True, "SAMPLE_PROMPT": prompts, "SAMPLE_SEED": "1234"}
    st = form.inputs(desc, v, models={}, python="python", repo_dir=".", image_folder=str(tmp_path),
                     cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))
    st.update(DATASET_CONFIG=str(tmp_path / "d.toml"), LORA_OUTPUT_DIR=str(tmp_path / "out"))
    plan = _Plan()
    plan.files, plan.dirs = [], []
    cmd = launch.train_command(desc, st, plan)
    text = next((body for p, body in plan.files if p.endswith("_prompts.txt")), None)
    return cmd, text


def test_the_launch_passes_each_prompts_seed(tmp_path):
    cmd, text = _flags(tmp_path, "zwxem, a woman --seed 77\na woman --seed 77\n# note\nzwxem at dusk")
    assert text == "zwxem, a woman\na woman\nzwxem at dusk\n"
    assert cmd[cmd.index("--sample_prompt_seeds") + 1] == "77,77,"
    cmd, _t = _flags(tmp_path, "zwxem, a woman\na woman")
    assert "--sample_prompt_seeds" not in cmd                                       # unchanged without one


def test_a_live_change_reads_them(tmp_path):
    (tmp_path / ".sample_override.json").write_text(json.dumps(
        {"prompts": ["zwxem, a woman --seed 5", "a woman --seed 5", "zwxem smiling"], "seed": 1234}), encoding="utf-8")
    ov = _read_sample_override(str(tmp_path))
    assert ov["prompts"] == ["zwxem, a woman", "a woman", "zwxem smiling"] and ov["seeds"] == [5, 5, None]
    (tmp_path / ".sample_override.json").write_text(json.dumps({"prompts": ["a woman"], "seed": 3}), encoding="utf-8")
    assert _read_sample_override(str(tmp_path))["seeds"] is None
