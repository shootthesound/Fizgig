"""The Captions tab lists, and its captioners caption, exactly the picture formats training reads. .avif trains, but
the Captions tab once left it out, so a folder of .avif pictures showed nothing to caption while Start asked for
captions. And .tif / .gif don't train, but were listed and captioned: captions written for pictures no run uses."""
import os

from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS
from fizgig.scripts import batch_caption
from fizgig.web import captions, server


def test_captions_cover_training_formats_and_no_others(tmp_path):
    trains = {e.lower() for e in IMAGE_EXTENSIONS} - {".jxl"}     # JPEG XL only with an optional plugin installed
    assert captions.IMAGE_EXTS == trains
    assert batch_caption.IMAGE_EXTENSIONS == trains
    for n in ("a.avif", "b.JPG", "c.png", "c-masklabel.png", "d.txt", "e.tif", "f.tiff", "g.gif"):
        (tmp_path / n).write_bytes(b"x")
    listed = [p.replace("\\", "/").rsplit("/", 1)[-1] for p in captions.media_files(str(tmp_path), clips=False)]
    assert listed == ["a.avif", "b.JPG", "c.png"]


def test_the_tab_lists_no_format_training_skips(tmp_path):
    names = ["a.png", "b.gif", "c.webm", "d.mp4", "e.tif"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    items = server.Handler._caption_items(None, str(tmp_path), names, ".txt", "")
    shown = sorted(os.path.basename(i["path"]) for i in items)
    assert shown == ["a.png", "d.mp4"]
