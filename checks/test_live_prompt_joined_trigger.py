"""Preview settings changed on the Samples tab during a Fizgig LoRA Isolation run. Any change there (a prompt, the size,
the seed) sends the tab's prompts to the run as typed, "zwxem, a woman ..."; the run trains "zwxemwoman" and previews
that from its start, so from the change on its previews asked for a word the LoRA never saw. The trainer now reads a
live prompt with the run's own joined words, as Start does."""
import ast
import inspect
import json
import types

import pytest

pytest.importorskip("torch")
from PIL import Image

from fizgig.dataset.image_dataset import ImageDirectoryDatasource
from fizgig.families import multi_person as mp
from fizgig.families import train


def _dataset(folder, caption, rules=None):
    folder.mkdir()
    Image.new("RGB", (8, 8)).save(folder / "a.png")
    (folder / "a.txt").write_text(caption, encoding="utf-8")
    return types.SimpleNamespace(datasource=ImageDirectoryDatasource(str(folder), ".txt", caption_replace=rules))


@pytest.fixture
def isolation(tmp_path):
    out = []
    for trig in ("zwxem", "bkth"):
        d = tmp_path / trig
        ds = _dataset(d, f"{trig}, a woman smiling")
        sub, _ = mp.subject(str(d), trig)
        ds.datasource = ImageDirectoryDatasource(str(d), ".txt", caption_replace=sub["rules"])
        out.append(ds)
    out.append(_dataset(tmp_path / "side_by_sides", "a man on the left, and zwxemwoman on the right"))
    return types.SimpleNamespace(datasets=out), out[0].datasource.caption_replace and [
        r for t in ("zwxem", "bkth") for r in mp.subject(str(tmp_path / t), t)[0]["rules"]]


def _live(tmp_path, group, prompts, **more):
    (tmp_path / ".sample_override.json").write_text(json.dumps({"prompts": prompts, **more}), encoding="utf-8")
    return train._read_sample_override(str(tmp_path), train._joined_words(group))


def test_a_live_prompt_reads_as_the_same_prompt_at_start(tmp_path, isolation):
    group, rules = isolation
    typed = ["zwxem, a woman with blonde hair, and bkth, a woman with black hair, in a cafe", "Bkth in a park",
             "a woman in a park", "zwxemwoman in a park"]
    got = _live(tmp_path, group, typed, width=1024, height=768)
    assert got["prompts"] == [mp.fuse(p, rules) for p in typed] == [
        "zwxemwoman with blonde hair, and bkthwoman with black hair, in a cafe", "bkthwoman in a park",
        "a woman in a park", "zwxemwoman in a park"]
    assert got["prompt"] == got["prompts"][0] and (got["width"], got["height"]) == (1024, 768)


def test_a_prompts_own_seed_is_kept(tmp_path, isolation):
    got = _live(tmp_path, isolation[0], ["zwxem, a woman in a park --seed 7"])
    assert got["prompts"] == ["zwxemwoman in a park"] and got["seeds"] == [7]


def test_a_run_without_joined_words_takes_the_prompt_as_typed(tmp_path):
    group = types.SimpleNamespace(datasets=[_dataset(tmp_path / "plain", "zwxem, a woman smiling"),
                                            types.SimpleNamespace()])
    assert _live(tmp_path, group, ["zwxem, a woman in a park"])["prompts"] == ["zwxem, a woman in a park"]


def test_the_previews_read_live_prompts_that_way():
    """The round itself passes the words on (the cadence check beside it reads no prompt)."""
    fn = next(n for n in ast.walk(ast.parse(inspect.getsource(train.train_family)))
              if isinstance(n, ast.FunctionDef) and n.name == "_previews")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_read_sample_override"]
    assert calls and all(len(c.args) == 2 for c in calls)
