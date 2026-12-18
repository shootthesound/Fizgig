"""The per-image loss window finds a clip model's clips, not only pictures (#468).

A MiniMax H3 run that trains clips and pictures together: every clip's tile read "(not in the training folder now)",
because only picture files were looked for. The hard items of such a run are mostly its clips, so the ones worth
looking at were the ones missing."""
import os

from fizgig.web import image_loss


def test_clips_and_pictures_are_both_found(tmp_path):
    (tmp_path / "stills hi").mkdir()
    for name in ("clip_a.mp4", "CLIP_B.MP4", "pic_c.png", "both.mp4", "both.jpg", os.path.join("stills hi", "pic_d.jpg")):
        (tmp_path / name).write_bytes(b"x")
    run = {"image_folder": str(tmp_path), "values": {}}
    got = image_loss.image_paths(run, ["clip_a", "CLIP_B", "pic_c", "both", "stills hi/pic_d", "gone"])
    names = {k: os.path.basename(p) for k, p in got.items()}
    assert names == {"clip_a": "clip_a.mp4", "CLIP_B": "CLIP_B.MP4", "pic_c": "pic_c.png",
                     "both": "both.jpg",                       # a picture beside a clip of the same name is the tile
                     "stills hi/pic_d": "pic_d.jpg"}


def test_the_page_can_serve_what_it_is_given():
    from fizgig.web import server
    assert all(ext in server.MEDIA for ext in image_loss._CLIPS)             # /api/media streams a clip to the tile
