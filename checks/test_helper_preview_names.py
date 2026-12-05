"""Helper previews for a LoRA whose name has a space (#436): the pictures are named after the LoRA, and the helper
route took only letters, numbers, _ - and . so it dropped them without a word. Any name a LoRA may have now passes;
a path never does."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.web import helpers  # noqa: E402

NAME = "gweltman-jkcphdwoman 0.5 MP -Krea 2-V1_2 (b)_e000003_00_20261205120000_42"


def test_a_lora_name_with_spaces_passes():
    for ext in (".png", ".mp4", ".wav"):
        assert helpers.preview_file(NAME + ext)
    assert helpers.file_path("abc123", NAME + ".png").endswith(NAME + ".png")


def test_a_path_or_other_file_never_does():
    for bad in ("../x.png", "a/b.png", r"a\b.png", "c:x.png", "..", "x.json", "", "a?.png"):
        assert not helpers.preview_file(bad)
    with pytest.raises(ValueError):
        helpers.file_path("abc123", "../x.png")
    with pytest.raises(ValueError):
        helpers.file_path("../j", NAME + ".png")


def test_the_lead_takes_a_delivered_picture_with_spaces(tmp_path, monkeypatch):
    rd = tmp_path / "round"
    rd.mkdir()
    monkeypatch.setattr(helpers, "_round_dir", lambda name: (str(tmp_path), str(rd)))
    helpers.deliver("r1", NAME + ".png", b"png")
    assert (tmp_path / "sample" / (NAME + ".png")).read_bytes() == b"png"
    with pytest.raises(ValueError):
        helpers.deliver("r1", "../x.png", b"png")
