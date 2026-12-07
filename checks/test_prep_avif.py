"""Image Prep's Resize / Convert takes .avif pictures: training reads .avif, so the tool skipped them without a word."""
import os

from PIL import Image

from fizgig.dataset import prep


def test_resize_lists_and_reads_avif(tmp_path):
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "a.avif")
    files = prep.image_files(str(tmp_path))
    assert [os.path.basename(f) for f in files] == ["a.avif"]
    assert prep.load_image(files[0]).size == (64, 48)
