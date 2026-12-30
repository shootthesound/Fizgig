"""Training-facing media counts follow the family's declared media, not every file in the folder."""
import os

from PIL import Image

from fizgig.dataset import image_dataset as ids
from fizgig.families import form, launch
from fizgig.families.registry import get as get_family


def _picture(path, caption):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (32, 32)).save(path)
    with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write(caption)


def _media_file(path, caption):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"media")
    with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write(caption)


def _state(folder, **kw):
    return {"image_folder": str(folder), "LORA_OUTPUT_DIR": str(folder / "out"), "megapixels": 0.25,
            "cache_root": str(folder.parent / "cache"), "subfolders": True, **kw}


def _tree(tmp_path):
    d = tmp_path / "data"
    _picture(str(d / "root_photo.png"), "root one\nroot two")
    _media_file(str(d / "root_clip.mp4"), "root clip")
    _picture(str(d / "2_images" / "a.png"), "a one\na two")
    _picture(str(d / "2_images" / "b.png"), "b one\nb two")
    _media_file(str(d / "videos" / "clip.mp4"), "video only")
    return d


def test_photo_only_training_counts_ignore_videos(tmp_path):
    d = _tree(tmp_path)
    desc = get_family("krea2")
    st = _state(d, subfolder_repeats=True)

    assert launch._training_items(desc, st) == 5
    assert [(label, n, r) for label, _f, n, r in launch.repeat_rows(desc, st)] == [
        ("the training folder", 1, 1), ("2_images", 2, 2)]
    note = form.state(desc, {"TRAIN_SUBFOLDERS": True, "TRAIN_SUBFOLDER_REPEATS": True},
                      str(d))["notes"]["TRAIN_SUBFOLDER_REPEATS"]
    assert note.startswith("Each epoch: 5 pictures, from 3 in the folders")
    assert "videos" not in note


def test_caption_counts_and_note_ignore_videos(tmp_path):
    d = _tree(tmp_path)
    desc = get_family("krea2")

    assert launch.caption_line_counts(str(d), desc=desc) == {"root_photo.txt": 2}
    assert launch.caption_line_counts(str(d / "videos"), desc=desc) == {}
    note = form.state(desc, {"TRAIN_SUBFOLDERS": True, "MULTI_CAPTION": True},
                      str(d))["notes"]["MULTI_CAPTION"]
    assert note.startswith("6 captions for 3 pictures (3 with 2 lines).")


def test_clip_family_and_photos_only_share_the_extension_rule(tmp_path):
    d = tmp_path / "media"
    _picture(str(d / "a.png"), "photo")
    _media_file(str(d / "b.mp4"), "clip")
    _media_file(str(d / "c.wav"), "voice")
    desc = get_family("minimax")

    assert ids.media_extensions(("photo",)) == tuple(ids.IMAGE_EXTENSIONS)
    assert ids.media_extensions(("photo", "clip", "voice")) == (
        tuple(ids.IMAGE_EXTENSIONS) + ids.VIDEO_EXTENSIONS + ids.AUDIO_EXTENSIONS)
    assert ids.media_extensions(("photo", "clip", "voice"), photos_only=True) == tuple(ids.IMAGE_EXTENSIONS)
    assert ids.media_extensions(("photo", "clip", "voice"), no_voice=True) == (
        tuple(ids.IMAGE_EXTENSIONS) + ids.VIDEO_EXTENSIONS)
    assert launch._media_count(str(d), desc) == 3
    assert launch._media_count(str(d), desc, no_voice=True) == 2      # LoRA Isolation: photos and clips, no voice
    assert launch._media_count(str(d)) == 3
