"""Image Prep's Detail crops on a folder with no still pictures (#432): it says so, and changes nothing - no switch,
no empty size folders."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset import detail_crops  # noqa: E402
from fizgig.dataset.prep import Prep  # noqa: E402


def test_a_folder_of_clips_is_left_alone(tmp_path):
    for n in ("a.mp4", "b.mp4", "a.txt"):
        (tmp_path / n).write_bytes(b"x")
    lines = []
    Prep(lines.append).run("Detail Crops (Style)", str(tmp_path), 1.0)
    said = "".join(lines)
    assert "has none (2 clips)" in said and "MiniMax H3" in said
    assert not detail_crops.is_on(str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["a.mp4", "a.txt", "b.mp4"]


def test_an_empty_folder_says_so(tmp_path):
    lines = []
    Prep(lines.append).run("Detail Crops (Style)", str(tmp_path), 1.0)
    assert "".join(lines) == "Detail crops cuts still pictures, and this folder has none.\n"
    assert os.listdir(tmp_path) == []
