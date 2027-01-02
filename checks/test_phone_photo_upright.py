"""A phone photo (its pixels on their side, a flag saying how to turn them) is turned upright wherever a photo of the
subject is used: the likeness clip's source picture in LoRA Royale, and the Look Filter's baselines Make masks matches
your subject against."""
from PIL import Image

from fizgig.web import prep_jobs, royale


def _phone(path, flag=6):
    """A 40 x 80 upright picture, red at the top, stored as a phone stores it."""
    pic = Image.new("RGB", (40, 80), (0, 0, 255))
    pic.paste((255, 0, 0), (0, 0, 40, 40))
    ex = Image.Exif()
    ex[0x0112] = flag
    pic.transpose(Image.Transpose.ROTATE_90).save(path, exif=ex)
    return str(path)


def _upright(im):
    return im.size == (40, 80) and im.getpixel((20, 10))[0] > 200 and im.getpixel((20, 70))[2] > 200


def test_the_likeness_clip_shows_the_photo_upright(tmp_path, monkeypatch):
    from fizgig.lora_royale import export
    shown = {}
    monkeypatch.setattr(export, "build_likeness_frames", lambda ref, images, scores, **k: shown.update(ref=ref) or [ref])
    monkeypatch.setattr(export, "write_mp4", lambda *a, **k: None)
    Image.new("RGB", (64, 64)).save(tmp_path / "r.png")
    monkeypatch.setitem(royale._like, "gen", 3)
    monkeypatch.setitem(royale._like, "scores", {"5": 0.5})
    monkeypatch.setitem(royale._like, "ref", _phone(tmp_path / "me.png"))
    royale.export([(5, "x", str(tmp_path / "r.png"))], str(tmp_path), "run", likeness_clip=True, gen=3)
    assert _upright(shown["ref"])


def test_make_masks_reads_the_baselines_upright(tmp_path):
    assert _upright(prep_jobs._open_rgb(_phone(tmp_path / "me.png")))


def test_a_photo_without_the_flag_is_unchanged(tmp_path):
    Image.new("RGB", (30, 50), (1, 2, 3)).save(tmp_path / "a.png")
    assert prep_jobs._open_rgb(str(tmp_path / "a.png")).size == (30, 50)
