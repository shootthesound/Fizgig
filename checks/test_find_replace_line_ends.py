"""Find & Replace and Add text keep a caption file's own line ends. They read the file as bytes and wrote it back as text, so a
file of several captions saved by a Windows editor (CR LF) came back with CR CR LF on Windows: an empty line between
its captions in that editor."""
import os

from fizgig.web import captions


def _file(tmp_path, raw):
    (tmp_path / "a.png").write_bytes(b"x")
    p = tmp_path / "a.txt"
    p.write_bytes(raw)
    return p


def test_windows_line_ends_stay_as_they_were(tmp_path):
    p = _file(tmp_path, b"trg, a red car\r\ntrg, a car in the rain\r\n")
    got = captions.find_replace(str(tmp_path), "car", "van", True)
    assert len(got["changes"]) == 1 and got["applied"]
    assert p.read_bytes() == b"trg, a red van\r\ntrg, a van in the rain\r\n"


def test_unix_line_ends_stay_as_they_were(tmp_path):
    p = _file(tmp_path, b"trg, a red car\ntrg, a car in the rain\n")
    captions.find_replace(str(tmp_path), "car", "van", True)
    assert p.read_bytes() == b"trg, a red van\ntrg, a van in the rain\n"


def test_add_text_keeps_them_too(tmp_path):
    p = _file(tmp_path, b"trg, a red car\r\ntrg, a car in the rain\r\n")
    captions.add_text(str(tmp_path), "", "photo", "trg", True)
    assert p.read_bytes() == b"trg, a red car\r\ntrg, a car in the rain, photo"
