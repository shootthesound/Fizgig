"""Make masks (both kinds) lists every picture format training reads, so no picture that trains is left without a
mask; masks themselves are never listed."""
import os

from fizgig.dataset.automask import pictures
from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS


def test_make_masks_lists_every_training_format(tmp_path):
    exts = sorted({e.lower() for e in IMAGE_EXTENSIONS})
    for i, e in enumerate(exts):
        (tmp_path / f"p{i}{e}").write_bytes(b"")
    (tmp_path / "p0-masklabel.png").write_bytes(b"")
    (tmp_path / "p0.txt").write_bytes(b"")
    got = {os.path.basename(p) for p in pictures(str(tmp_path))}
    assert got == {f"p{i}{e}" for i, e in enumerate(exts)}
