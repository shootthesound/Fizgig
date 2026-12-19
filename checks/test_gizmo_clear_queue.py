"""Gizmo's Clear queue (#439): it empties the list, rows already written included (their files stay on disk). It kept
the written rows, so after an export it looked as if it did nothing."""
import os
import sys

import pytest

pytest.importorskip("tkinter")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "gizmo"))
import gizmo as G  # noqa: E402


class _Box:
    def __init__(self):
        self.calls = 0


def _app():
    app = G.Gizmo.__new__(G.Gizmo)            # no window: only the queue methods run
    app._busy = False
    app.queue = [{"done": True}, {"done": True}, {"done": False}]
    app._audio_kind = "voice"
    app._audio_queues = {"voice": [{"done": True}, {"done": False}]}
    app._refresh_queue_box = lambda: None
    app._refresh_planned_name = lambda: None
    app._audio_refresh_queue_box = lambda: None
    return app


def test_clear_queue_empties_written_rows_too():
    app = _app()
    app.clear_queue()
    assert app.queue == []


def test_clear_queue_waits_while_exporting():
    app = _app()
    app._busy = True
    app.clear_queue()
    assert len(app.queue) == 3


def test_the_audio_queue_clears_the_same_way():
    app = _app()
    app._audio_clear_queue()
    assert app.audio_queue == []
