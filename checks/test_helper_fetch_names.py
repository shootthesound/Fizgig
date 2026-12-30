"""Checkpoints fetched from another computer's run (Helpers tab, "Get them and open LoRA Royale"): a LoRA with a space
or brackets in its name was skipped without a word and the fetch still said it was done, so Royale opened an empty
folder. Any name a LoRA may have now comes across, from Windows or Linux; a path or another file never does. A file that
arrives short (the connection dropped) says so and isn't kept as a LoRA."""
import os
import sys
import time as clock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families.checks import tidy_name  # noqa: E402
from fizgig.web import helpers  # noqa: E402


class There:
    """The other computer: every file it's asked for arrives."""
    sends = b"lora"

    def download(self, path, dest, progress):
        with open(dest, "wb") as f:
            f.write(self.sends)
        progress(4)


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(helpers, "_dir", lambda *p: str(tmp_path.joinpath(*p)))
    monkeypatch.setattr(helpers, "_client_for", lambda url: (url, There()))
    monkeypatch.setattr(helpers, "_light_text_encoder", lambda family: None)
    monkeypatch.setattr(helpers, "_remote", {"state": ""})

    def go(paths, run, time=1000.0):
        items = [{"path": p, "size": 4, "time": time} for p in paths]
        folder = helpers.remote_get("http://there", items, run=run)["folder"]
        end = clock.time() + 10
        while helpers._remote["state"] == "running" and clock.time() < end:
            clock.sleep(0.01)
        assert helpers._remote["state"] == "done", helpers._remote.get("error")
        return sorted(os.listdir(folder))
    return go


@pytest.mark.parametrize("run", ["my_lora", "my lora", "gwelt (v2) 0.5 MP", "caf\u00e9", "\u732b"])
@pytest.mark.parametrize("out", ["/workspace/out/", "C:\\Fizgig\\output_loras\\"])
def test_any_lora_name_comes_across(fetch, run, out):
    assert tidy_name(run) == (run, None)              # a name Start takes
    names = [f"{run}-000002.safetensors", f"{run}.safetensors"]
    assert fetch([out + n for n in names], run) == sorted(names)


def test_a_file_that_arrives_short_is_not_kept(fetch, monkeypatch, tmp_path):
    monkeypatch.setattr(There, "sends", b"lo")
    with pytest.raises(AssertionError, match="didn't arrive whole"):
        fetch(["/workspace/out/my_lora.safetensors"], "my_lora")
    assert helpers._remote["state"] == "failed"
    assert not [f for _d, _s, names in os.walk(tmp_path) for f in names]


def test_a_run_trained_again_under_the_same_name_comes_again(fetch, monkeypatch, tmp_path):
    """The same settings make a LoRA of exactly the same size, so its size alone kept the old one."""
    asked = []
    get = There.download
    monkeypatch.setattr(There, "download", lambda self, path, *a: (asked.append(path), get(self, path, *a))[1])
    p = "/workspace/out/my_lora.safetensors"
    fetch([p], "my_lora", time=1000.0)
    fetch([p], "my_lora", time=1000.0)
    assert len(asked) == 1                            # what's here already is kept
    monkeypatch.setattr(There, "sends", b"new!")
    fetch([p], "my_lora", time=5000.0)
    here = [os.path.join(d, n) for d, _s, names in os.walk(tmp_path) for n in names]
    assert [open(f, "rb").read() for f in here] == [b"new!"]


def test_a_path_or_another_file_never_does(fetch):
    assert fetch(["/workspace/out/..", "/workspace/out/a:b.safetensors", "/workspace/out/notes.txt", ""], "x") == []
