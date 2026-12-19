"""The Captions tab's saved instructions (#461): a captioner's instruction kept under a name of your own, loaded
into any task's instructions box, renamed and deleted. One text file each in presets/caption_instructions."""
import os

import pytest

from fizgig.web import server


@pytest.fixture
def sets(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CAPTION_SETS_DIR", str(tmp_path / "caption_instructions"))
    return tmp_path / "caption_instructions"


def test_save_load_rename_delete(sets):
    assert server.caption_sets() == []
    text = "Describe the picture in one sentence.\nName the lighting.  "
    assert server.caption_set("save", "Short", text=text) == {"ok": True, "sets": ["Short"]}
    assert server.caption_set("load", "Short") == {"text": "Describe the picture in one sentence.\nName the lighting."}
    server.caption_set("save", "anime tags", text="List tags.")
    assert server.caption_sets() == ["anime tags", "Short"]                       # by name, capitals ignored
    assert server.caption_set("rename", "Short", new="Short photo") == {"ok": True, "sets": ["anime tags", "Short photo"]}
    assert server.caption_set("load", "Short photo")["text"].startswith("Describe")
    assert server.caption_set("delete", "anime tags") == {"ok": True, "sets": ["Short photo"]}
    assert os.listdir(sets) == ["Short photo.txt"]


def test_a_taken_name_is_never_overwritten_unasked(sets):
    server.caption_set("save", "A", text="first")
    server.caption_set("save", "B", text="second")
    assert server.caption_set("save", "A", text="other") == {"exists": True}
    assert server.caption_set("rename", "B", new="A") == {"exists": True}
    assert server.caption_set("load", "A") == {"text": "first"} and server.caption_set("load", "B") == {"text": "second"}
    assert server.caption_set("save", "A", text="other", overwrite=True)["ok"]
    assert server.caption_set("load", "A") == {"text": "other"}
    assert server.caption_set("rename", "A", new="a")["sets"] == ["a", "B"]       # only its capitals change


def test_what_cant_be_done_says_why(sets):
    for bad in ("", "  ", "a/b", "x:y", ".hidden", 'q"q'):
        with pytest.raises(ValueError):
            server.caption_set("save", bad, text="x")
    with pytest.raises(ValueError, match="Type the instructions first"):
        server.caption_set("save", "empty", text="   ")
    with pytest.raises(ValueError, match="can't be read"):
        server.caption_set("load", "missing")
    with pytest.raises(ValueError, match="isn't there"):
        server.caption_set("rename", "missing", new="x")


def test_a_name_the_disk_wont_take_is_refused_in_words(sets):
    """A name far too long, or with a tab or line break pasted into it, is answered with a sentence for the page,
    not an unhandled error."""
    server.caption_set("save", "ok", text="x")
    for bad in ("a" * 300, "tab" + chr(9) + "name", "new" + chr(10) + "line"):
        with pytest.raises(ValueError, match="can't be used for a file"):
            server.caption_set("save", bad, text="x")
        with pytest.raises(ValueError, match="can't be used for a file"):
            server.caption_set("rename", "ok", new=bad)
    assert server.caption_sets() == ["ok"]
