"""Pictures dropped on Image Prep or Captions join the training folder (#392): an upload may go into the training folder
picked on Start and nowhere else, takes pictures, clips, songs and captions (never a zip), and never replaces a file
already there - a different file of the same name is refused; the same file again counts as done."""
import io

import pytest

from fizgig.web import server


@pytest.fixture
def folder(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    (train / "old.png").write_bytes(b"x" * 10)
    monkeypatch.setattr(server, "training_folder_now", lambda: str(train))
    return train


def _send(train, name, data, into=None):
    return server.save_chunk("", name, io.BytesIO(data), len(data), 0, len(data), into=str(into or train))


def test_a_picture_joins_the_training_folder(folder):
    d = _send(folder, "new.png", b"abc")
    assert d["saved"] == ["new.png"] and (folder / "new.png").read_bytes() == b"abc"
    _send(folder, "new.txt", b"zwxem, a woman")
    assert (folder / "new.txt").exists()


def test_only_the_training_folder(folder, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="training folder picked on Start"):
        _send(folder, "a.png", b"abc", into=other)
    with pytest.raises(ValueError, match="only pictures"):
        _send(folder, "a.zip", b"PK")
    with pytest.raises(ValueError):
        _send(folder, "../escape.png", b"abc")


def test_never_replaces(folder):
    with pytest.raises(ValueError, match="already has a file of that name"):
        _send(folder, "old.png", b"different")
    assert (folder / "old.png").read_bytes() == b"x" * 10
    with pytest.raises(ValueError, match="already has a file of that name"):
        server.upload_status("", "old.png", False, 3, None, into=str(folder))
