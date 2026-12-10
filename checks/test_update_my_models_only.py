"""The updater's FIZGIG_UPDATE_MY_MODELS_ONLY switch (#430): unset, every default file is fetched as always; set,
only the files of models set up in Preferences."""
import json

import pytest


@pytest.fixture
def updater(tmp_path, monkeypatch):
    from fizgig.scripts import fetch_turbo_lora as U
    repo = tmp_path / "fizgig"
    (repo / "user_data").mkdir(parents=True)
    monkeypatch.delenv("FIZGIG_USER_DATA", raising=False)
    monkeypatch.delenv(U.MY_MODELS_ONLY_ENV, raising=False)
    asked = []
    monkeypatch.setattr(U, "ensure_lora", lambda key, *a, **kw: asked.append(key) or key)

    def run(prefs):
        (repo / "user_data" / "prefs.json").write_text(json.dumps(prefs))
        asked.clear()
        lines = []
        U.ensure_all(repo_dir=str(repo), log=lines.append)
        return list(asked), lines
    return U, run


def test_every_file_has_its_model(updater):
    U, _ = updater
    assert {e[0] for e in U.LORAS} == set(U.LORA_MODEL)


def test_unset_fetches_everything(updater):
    U, run = updater
    asked, lines = run({})
    assert asked == [e[0] for e in U.LORAS if e[0] not in U.ONLY_WITH] and lines == []


@pytest.mark.parametrize("value", ["0", "", "no"])
def test_off_values_fetch_everything(updater, monkeypatch, value):
    U, run = updater
    monkeypatch.setenv(U.MY_MODELS_ONLY_ENV, value)
    assert run({})[0] == [e[0] for e in U.LORAS if e[0] not in U.ONLY_WITH]


def test_set_fetches_only_the_models_set_up(updater, monkeypatch):
    U, run = updater
    monkeypatch.setenv(U.MY_MODELS_ONLY_ENV, "1")
    asked, lines = run({"moss_image_dit": "moss.safetensors"})
    assert asked == [] and len(lines) == len(U.LORAS) and all("not downloaded" in ln for ln in lines)
    asked, lines = run({"krea2_dit": "krea.safetensors", "qwen21_dit": "  "})
    assert asked == ["krea2_turbo_lora"] and len(lines) == len(U.LORAS) - 1
    asked, _ = run({"minimax_dit": "h3.safetensors", "qwen21_dit": "q.safetensors"})
    assert asked == ["minimax_training_adapter", "minimax_ref_training_adapter", "qwen21_turbo_lora",
                     "qwen21_training_adapter"]


def test_ideogram_adapter_only_with_ideogram(updater):
    """An install with Ideogram 4.6 set up and no adapter gets it on update; one without Ideogram doesn't."""
    U, run = updater
    assert "ideogram46_training_adapter" not in run({})[0]
    assert "ideogram46_training_adapter" in run({"ideogram46_dit": "ig.safetensors"})[0]


def test_ideogram_adapter_v1_moves_to_v2(updater):
    """An install on the first Ideogram adapter (rank 16) moves to v2 (rank 4); the old file is kept on disk."""
    U, _ = updater
    e = next(x for x in U.LORAS if x[0] == "ideogram46_training_adapter")
    assert e[1] == "fizgig_ideogram_4.6_training_adapter_v2.safetensors" and e[1] in e[2]
    assert "fizgig_ideogram_4.6_training_adapter.safetensors" in e[6]
