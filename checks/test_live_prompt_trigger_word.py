"""{trigger} in a preview prompt changed on the Samples tab while a run trains (#455). Start fills in the folder's trigger
word, or the word its captions open with when none was saved on the Captions tab. A live change only knew the form's
own box: empty there, the placeholder was dropped and the previews lost the trigger word."""
import http.server
import json
import threading
import types
import urllib.request

import pytest

from fizgig.web import server


@pytest.fixture
def change(tmp_path, monkeypatch):
    """change(form's trigger word, the folder's saved word, caption) -> the prompts sent to the run."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    folder, out = tmp_path / "set", tmp_path / "out"
    folder.mkdir()
    out.mkdir()

    def go(typed, saved, caption, prompts="{trigger}, a woman in a park\na woman in a park"):
        for n in "abc":
            (folder / f"{n}.txt").write_text(caption, encoding="utf-8")
        monkeypatch.setattr(server, "load_last_used", lambda: {"folder_triggers": {server._trigger_key(str(folder)): saved}})
        monkeypatch.setattr(server, "_run", {**server._run, "proc": types.SimpleNamespace(poll=lambda: None),
                                             "output_dir": str(out), "family": "anima", "image_folder": str(folder),
                                             "values": {"CAPTION_TRIGGER_WORD": typed}})
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/run/sample_override",
                                     json.dumps({"on": True, "prompts": prompts}).encode(),
                                     {"Content-Type": "application/json", "X-Fizgig-Token": server.TOKEN})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert json.loads(r.read())["on"] is True
        return json.loads((out / ".sample_override.json").read_text(encoding="utf-8"))["prompts"]
    yield go
    srv.shutdown()


def test_the_word_the_captions_open_with(change):
    assert change("", "", "zwxem, a woman smiling") == ["zwxem, a woman in a park", "a woman in a park"]
    assert change("trigger_word", "", "zwxem, a woman smiling")[0] == "zwxem, a woman in a park"


def test_the_folders_own_word_comes_first(change):
    assert change("", "bkth,", "zwxem, a woman smiling")[0] == "bkth, a woman in a park"
    assert change("other", "bkth", "zwxem, a woman smiling")[0] == "bkth, a woman in a park"      # as Start reads it


def test_the_forms_word_and_no_word_are_as_before(change):
    assert change("mine", "", "zwxem, a woman smiling")[0] == "mine, a woman in a park"
    assert change("", "", "A woman smiling in a garden")[0] == "a woman in a park"
