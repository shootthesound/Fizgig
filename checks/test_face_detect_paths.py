"""The face finder opens a photo whose path holds letters outside Windows' own code page (an accent, Chinese): OpenCV's
imread can't there, so Element boost's faces trained without their boost and Test face detection failed."""
import os
import sys

import numpy as np
import pytest
from PIL import Image, features

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

cv2 = pytest.importorskip("cv2")
from fizgig import face_utils  # noqa: E402


@pytest.fixture
def seen(monkeypatch):
    """A detector that hands back the pixels it was given, and an imread that opens only plain paths, as on a Windows
    PC with code page 1252."""
    real, got = cv2.imread, []
    monkeypatch.setattr(cv2, "imread", lambda p, *a: real(p, *a) if str(p).isascii() else None)
    d = face_utils.FaceDetector.__new__(face_utils.FaceDetector)
    d.backend_name = "insightface"
    monkeypatch.setattr(face_utils.FaceDetector, "settings_key", "test", raising=False)
    d.detect_bgr = lambda bgr: got.append(bgr) or []
    return d, got, real


def _photo(path, **kw):
    a = np.zeros((48, 64, 3), np.uint8)
    a[:, :32] = (200, 40, 40)
    Image.fromarray(a).save(path, **kw)
    return str(path)


@pytest.mark.parametrize("name", ["café.png", "写真.jpg"])
def test_a_photo_with_letters_outside_the_code_page(seen, tmp_path, name):
    d, got, _real = seen
    d.detect_all(_photo(tmp_path / name))
    assert got[0].shape == (48, 64, 3)


def test_the_pixels_are_the_ones_imread_gave(seen, tmp_path):
    d, got, real = seen
    exif = Image.Exif()
    exif[0x0112] = 6                                     # taken sideways: read upright
    p = _photo(tmp_path / "a.jpg", exif=exif)
    d.detect_all(p)
    assert got[0].shape == (64, 48, 3) and np.array_equal(got[0], real(p))


@pytest.mark.skipif(not features.check("avif"), reason="this Pillow can't write AVIF")
def test_an_avif(seen, tmp_path):
    d, got, _real = seen
    d.detect_all(_photo(tmp_path / "a.avif"))
    assert got[0].shape == (48, 64, 3)


def test_a_file_that_is_no_picture_says_so(seen, tmp_path):
    (tmp_path / "a.png").write_bytes(b"not a picture")
    with pytest.raises(ValueError, match="Could not load image"):
        seen[0].detect_all(str(tmp_path / "a.png"))
