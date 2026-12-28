"""A run's result is kept when the page reads the run history at the moment it is written. Windows refuses to replace a
file that is open, and the refusal was passed over: the run stayed "running", or a new run was never listed."""
import builtins
import json
import os

import pytest

from fizgig.web import history


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "runs.json"))
    history._write([{"id": "a", "lora": "a", "result": "running", "started_at": 1}])
    return tmp_path / "runs.json"


def _busy(monkeypatch, times):
    """The next `times` replaces find the file open, as Windows reports it."""
    left, real = [times], os.replace

    def replace(src, dst):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(src, dst)
    monkeypatch.setattr(history.os, "replace", replace)
    return left


def test_a_result_written_while_the_file_is_read_is_kept(runs, monkeypatch):
    _busy(monkeypatch, 3)
    history.end("a", "finished", {"epoch": "9"})
    assert json.loads(runs.read_text(encoding="utf-8"))[0]["result"] == "finished"
    _busy(monkeypatch, 3)
    new = history.start("web", "klein", "b", "out", "pics", {})
    assert [r["id"] for r in json.loads(runs.read_text(encoding="utf-8"))] == ["a", new]


def test_a_file_that_stays_open_is_left_as_it_was(runs, monkeypatch):
    monkeypatch.setattr(history.time, "sleep", lambda s: None)
    _busy(monkeypatch, 1000)
    history.end("a", "finished")                       # no error reaches the run
    assert json.loads(runs.read_text(encoding="utf-8"))[0]["result"] == "running"


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_windows_really_refuses(runs):
    import threading
    f = builtins.open(runs, encoding="utf-8")
    threading.Timer(0.15, f.close).start()
    history.end("a", "finished")
    assert json.loads(runs.read_text(encoding="utf-8"))[0]["result"] == "finished"
