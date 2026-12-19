"""Detail crops are cut from .avif pictures too: training reads .avif, so a crop size left them out without a word."""
import os

from PIL import Image

from fizgig.dataset import detail_crops


def test_detail_crops_take_avif_pictures(tmp_path):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "a.avif")
    Image.new("RGB", (64, 48), (10, 200, 10)).save(tmp_path / "b.png")
    (tmp_path / "a-masklabel.png").write_bytes(b"")
    assert sorted(detail_crops.pictures(str(tmp_path))) == ["a.avif", "b.png"]
