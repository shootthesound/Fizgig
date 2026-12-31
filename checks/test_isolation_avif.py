"""Fizgig LoRA Isolation builds its side-by-sides from every picture type training reads. AVIF photos were passed over:
a subject with only those stopped the run with "no photos in", and beside others they were never picked."""
import os
import sys

import pytest
from PIL import Image, features

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset.image_dataset import ImageDirectoryDatasource  # noqa: E402
from fizgig.families import multi_person as mp  # noqa: E402


@pytest.mark.skipif(not features.check("avif"), reason="this Pillow can't write AVIF")
def test_a_subject_with_only_avif_photos(tmp_path, monkeypatch):
    folder, out = tmp_path / "vorlk", tmp_path / "out"
    folder.mkdir()
    for i in range(3):
        Image.new("RGB", (640, 640), (200, 40 * i, 40)).save(folder / f"{i}.avif")
        (folder / f"{i}.txt").write_text("vorlk, a woman smiling", encoding="utf-8")
    assert len(ImageDirectoryDatasource(str(folder), ".txt").image_paths) == 3       # training reads them
    stranger = tmp_path / "stranger.png"
    Image.new("RGB", (640, 640), (20, 90, 200)).save(stranger)
    monkeypatch.setattr(mp, "strangers", lambda: [(str(stranger), "a red-haired man")])
    monkeypatch.setattr(mp._Faces, "largest", lambda self, im: None)
    mp.build([{"folder": str(folder), "fused": "vorlkwoman", "out": str(out), "index": 0}], log=lambda m: None)
    assert len([n for n in os.listdir(out) if n.endswith(".txt")]) == mp.PER_SUBJECT
