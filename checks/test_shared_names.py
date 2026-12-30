"""Two pictures with one name (photo.jpg beside photo.png) share one caption and one mask. Taking one of them out (the
duplicates card, the Look Filter, the Captions tab's Remove) took the caption and the mask too, so the one kept trained
with neither; Image Prep, saving the first as photo_2.png, gave it the other's mask and no caption."""
import os
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from fizgig.dataset import masks, prep  # noqa: E402

MASK = "photo-masklabel.png"


def _folder(tmp_path, *names, size=1600, mask=MASK):
    half = np.zeros((size, size), np.uint8)
    half[:, size // 2:] = 255                                       # white on the right
    for n in names:
        Image.new("RGB", (size, size), (90, 120, 60)).save(tmp_path / n)
    Image.fromarray(half).save(tmp_path / mask)
    (tmp_path / "photo.txt").write_text("zwxem, a photo", encoding="utf-8")
    return str(tmp_path)


def _files(d):
    return sorted(n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n)))


def test_moving_one_out_leaves_the_others_caption_and_mask(tmp_path):
    d = _folder(tmp_path, "photo.jpg", "photo.png", size=64)
    moved, errors = prep.move_out(d, [os.path.join(d, "photo.png")])
    assert len(moved) == 1 and not errors
    assert _files(d) == [MASK, "photo.jpg", "photo.txt"]
    assert _files(os.path.join(d, "excluded_by_look")) == ["photo.png"]
    prep.move_out(d, [os.path.join(d, "photo.jpg")])                # the last one takes them
    assert _files(d) == []
    assert _files(os.path.join(d, "excluded_by_look")) == [MASK, "photo.jpg", "photo.png", "photo.txt"]


def test_remove_and_undo(tmp_path):
    from fizgig.web import server
    d = _folder(tmp_path, "photo.jpg", "photo.png", size=64)
    all_ = _files(d)
    moved = server.remove_from_dataset(d, "photo.png", ".txt")
    assert [m[0] for m in moved] == ["photo.png"] and _files(d) == [MASK, "photo.jpg", "photo.txt"]
    server.restore_to_dataset(d, moved)
    assert _files(d) == all_


def test_a_songs_waveform_is_not_a_second_song(tmp_path):
    from fizgig.web import server
    for n in ("song.mp3", "song.png", "song.txt"):
        (tmp_path / n).write_bytes(b"x")
    server.remove_from_dataset(str(tmp_path), "song.mp3", ".txt")
    assert _files(str(tmp_path)) == []


def test_only_files_that_train_share_a_name(tmp_path):
    d = _folder(tmp_path, "photo.png", size=64)
    (tmp_path / "photo.psd").write_bytes(b"x")
    assert not masks.name_shared(os.path.join(d, "photo.png"))


class _Faces:
    backend_name = "insightface"

    def __init__(self, *found):
        self.found = list(found)

    def detect_from_pil(self, _im):
        return [SimpleNamespace(bbox=(900, 400, 1500, 1000), gender="male", area=1)] if self.found.pop(0) else []

    def get_largest(self, faces):
        return faces[0]


def _cover(d, name):
    return float(np.asarray(Image.open(os.path.join(d, name)).convert("L"), np.float32).mean()) / 255


@pytest.mark.parametrize("second", ["photo.png", "photo.webp"])
@pytest.mark.parametrize("found", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("replace", [False, True])
def test_prep_gives_each_its_own(tmp_path, second, found, replace):
    d = _folder(tmp_path, "photo.jpg", second)
    prep.Prep(lambda _t: None, _Faces(*found)).run("Face Crop Only", d, 1.0, face_padding=0.0, replace=replace)
    assert _files(d) == [MASK, "photo.png", "photo.txt", "photo_2-masklabel.png", "photo_2.png", "photo_2.txt"]
    # beside a .png the .jpg is the one renamed; beside a .webp the .jpg takes photo.png and the .webp is
    first, other = ("photo_2-masklabel.png", MASK) if second == "photo.png" else (MASK, "photo_2-masklabel.png")
    for name, face in zip((first, other), found):                   # a face crop is all on the white side
        assert _cover(d, name) == pytest.approx(1.0 if face else 0.5, abs=0.01), name


@pytest.mark.parametrize("mask", [MASK, "photo-masklabel.jpg"])
def test_a_picture_alone_is_unchanged(tmp_path, mask):
    d = _folder(tmp_path, "photo.jpg", mask=mask)
    prep.Prep(lambda _t: None, _Faces(True)).run("Face Crop Only", d, 1.0, face_padding=0.0)
    assert _files(d) == [MASK, "photo.png", "photo.txt"]
    assert _cover(d, MASK) == pytest.approx(1.0, abs=0.01)
    assert _cover(os.path.join(d, "originals"), mask) == pytest.approx(0.5, abs=0.01)
