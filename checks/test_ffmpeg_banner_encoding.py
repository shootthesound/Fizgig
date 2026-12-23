"""ffmpeg's banner repeats a file's name and title tag in UTF-8. Read in Windows' own encoding, some letters have no
meaning there ("Á" on a Western PC, most Chinese on a Chinese one): the read failed and the clip or song with it. The
readers must take the banner as UTF-8 on every PC, so the check plays an ordinary Western Windows on any machine."""
import os
import subprocess
import sys

import pytest

BANNER = ('Input #0, mov, from \'{name}\':\n  Metadata:\n    title           : Ángel “en vivo”\n'
          "  Duration: 00:00:05.00, start: 0.000000, bitrate: 900 kb/s\n"
          "  Stream #0:0[0x1](und): Video: h264 (High), yuv420p(progressive), 768x512, 800 kb/s, 24 fps, 24 tbr\n"
          "  Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, stereo, fltp, 128 kb/s\n"
          "frame=  121 fps=0.0 q=-1.0 Lsize=N/A time=00:00:05.00\n")
NAMES = ["plain", "Ángel", "舞蹈视频", "ダンス", "Прогулка"]


@pytest.fixture(params=["cp1252", "cp936"])
def windows(request, monkeypatch):
    """subprocess.run as such a PC decodes it: the bytes as they are, or text in the PC's own encoding when none is
    named. A read it can't decode gives no text, as the reader thread's failure does there."""
    def run(cmd, **kw):
        out = BANNER.format(name=os.path.basename(cmd[cmd.index("-i") + 1])).encode("utf-8")
        enc = kw.get("encoding") or (request.param if kw.get("text") else None)
        if enc:
            try:
                out = out.decode(enc, kw.get("errors") or "strict")
            except UnicodeDecodeError:
                out = None
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=out)
    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("name", NAMES)
def test_a_clip_is_read_whatever_its_name(windows, monkeypatch, name):
    from fizgig.families import clips
    monkeypatch.setattr(clips, "ffmpeg", lambda: "ffmpeg")
    got = clips.probe(name + ".mp4")
    assert (got["width"], got["height"], got["fps"], got["has_audio"]) == (768, 512, 24.0, True)


@pytest.mark.parametrize("name", NAMES)
def test_a_songs_length_is_read_whatever_its_name(windows, monkeypatch, name):
    from fizgig.acestep import driver
    from fizgig.families import clips
    monkeypatch.setattr(clips, "ffmpeg", lambda: "ffmpeg")
    assert driver.audio_seconds(name + ".mp3") == 5.0


@pytest.mark.parametrize("name", NAMES)
def test_gizmo_reads_a_video_whatever_its_name(windows, monkeypatch, name):
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(__file__), "..", "src", "gizmo"))
    pytest.importorskip("tkinter")
    gizmo = pytest.importorskip("gizmo")
    assert gizmo.probe_source("ffmpeg", name + ".mp4")["width"] == 768
    assert gizmo.count_frames("ffmpeg", name + ".mp4") == 121
