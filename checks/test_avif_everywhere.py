"""AVIF photos train, so the parts of the app that look at a training folder see them too: an edit's or a slider's
pairs, Write captions, the Look Filter and Image Prep's size suggestion each had a list without them."""
import os
import sys

import pytest
from PIL import Image, features

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset import prep  # noqa: E402
from fizgig.dataset.image_dataset import ImageDirectoryDatasource  # noqa: E402
from fizgig.families import launch  # noqa: E402

pytestmark = pytest.mark.skipif(not features.check("avif"), reason="this Pillow can't write AVIF")


@pytest.fixture
def pair(tmp_path):
    after, before = tmp_path / "after", tmp_path / "before"
    after.mkdir(), before.mkdir()
    Image.new("RGB", (640, 640), (200, 40, 40)).save(after / "a.png")
    Image.new("RGB", (640, 640), (40, 40, 200)).save(before / "a.avif")
    (after / "a.txt").write_text("make it red", encoding="utf-8")
    return after, before


def test_a_before_photo_in_avif_pairs_as_it_trains(pair):
    after, before = map(str, pair)
    ImageDirectoryDatasource(after, ".txt", control_directory=before)          # the run pairs them
    missing, multiple, first = launch.pairs(after, before)
    assert not missing and not multiple and first.endswith("a.avif")


def test_write_captions_and_the_look_filter_and_the_size_see_them(pair):
    from fizgig.web import server
    _after, before = pair
    assert server.write_all_captions("make it red", str(before), ".txt")
    assert (before / "a.txt").read_text(encoding="utf-8").strip() == "make it red"
    assert [os.path.basename(p) for p in prep.look_files(str(before))] == ["a.avif"]
    assert prep.source_stats(str(before)) == (1, 640 * 640, (640, 640))
