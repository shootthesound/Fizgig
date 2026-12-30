"""What a subject is, read from its captions, with the right a / an: "zwxem, an old man" is "a man", not "an man" -
the words DOP puts in the trigger's place, on the side-by-side pictures above all."""
import pytest

from fizgig.families import multi_person as mp


@pytest.mark.parametrize("caption, phrase, fused", [
    ("zwxem, an old man walking in a park", "a man", "zwxemman"),
    ("zwxem, an East Asian woman with black hair", "a woman", "zwxemwoman"),
    ("zwxem, a young woman smiling", "a woman", "zwxemwoman"),
    ("zwxem, a man in a hat", "a man", "zwxemman"),
])
def test_the_class_read_from_captions_has_its_own_article(tmp_path, caption, phrase, fused):
    for i in range(3):
        (tmp_path / f"{i}.txt").write_text(caption, encoding="utf-8")
    sub, why = mp.subject(str(tmp_path), "zwxem")
    assert not why and (sub["phrase"], sub["fused"]) == (phrase, fused)
    side = f"an Indian man in his 30s on the left, and {fused} on the right"
    assert mp.dop_caption(side, [(fused, sub["phrase"])]).endswith(f"and {phrase} on the right")


def test_a_folder_that_mixes_a_and_an_is_one_class(tmp_path):
    for i, c in enumerate(("zwxem, an old man", "zwxem, an elderly man", "zwxem, a man smiling")):
        (tmp_path / f"{i}.txt").write_text(c, encoding="utf-8")
    sub, _ = mp.subject(str(tmp_path), "zwxem")
    assert mp.fuse("zwxem, a man smiling", sub["rules"]) == "zwxemman smiling"
