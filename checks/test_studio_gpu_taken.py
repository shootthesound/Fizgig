"""A training run (or the Profiler) takes the GPU from a loaded Studio: its model is gone, so Studio says so. It stayed
"ready" with no worker, the next render never ended, and every training run after that waited for it."""
import copy

import pytest

from fizgig.web import studio


class Worker:
    """A live worker that quits when it's told to."""
    gone = False

    def poll(self):
        return 0 if self.gone else None

    def wait(self, timeout=None):
        self.gone = True
        return 0


@pytest.fixture
def worker(monkeypatch):
    for name in ("_S", "_R", "_M", "_T"):
        monkeypatch.setattr(studio, name, copy.deepcopy({k: v for k, v in getattr(studio, name).items()
                                                         if k not in ("proc", "sock")}))
    w = Worker()
    studio._S.update(proc=w, sock=None, state="ready", family="klein", primary="a.safetensors", load_key="a", page_key="a")
    monkeypatch.setattr(studio, "_send", lambda cmd: None)
    return w


def test_a_loaded_studio_is_unloaded_and_the_next_render_doesnt_stick(worker):
    studio.stop_worker()
    assert worker.gone and studio._S["state"] == "idle" and studio._S["primary"] == ""
    assert studio.render({}) == {"error": "Load a LoRA first."}
    assert not studio.generating()


@pytest.mark.parametrize("busy", [{"rendering": True, "pending": ({}, None)}, {"state": "loading"}])
def test_a_render_or_a_load_it_cut_short_doesnt_go_on_for_ever(worker, busy):
    studio._S.update(**busy)
    assert studio.generating()
    studio.stop_worker()
    assert not studio.generating() and studio._S["pending"] is None


def test_a_load_of_another_model_stays_loading_while_the_old_worker_quits(worker, monkeypatch):
    seen = []
    monkeypatch.setattr(worker, "wait", lambda timeout=None: seen.append((studio._S["state"], studio._S["family"])), raising=False)
    monkeypatch.setattr(studio, "_ensure_worker", lambda: seen.append((studio._S["state"], studio._S["family"])))
    monkeypatch.setattr(studio.threading, "Thread", lambda target, daemon=None: type("T", (), {"start": lambda self: target()})())

    class Desc:
        key = "krea2"
    studio.load(Desc, "", "", {}, {}, "Loading...", False)
    assert seen == [("loading", "krea2")] * 2 and studio._S["state"] == "loading"


def test_royales_own_message_stays_when_it_takes_the_worker(worker):
    studio._S.update(state="idle", status="LoRA Royale took the GPU worker - press Start to load Studio again.")
    studio.stop_worker()
    assert studio._S["status"].startswith("LoRA Royale took")
