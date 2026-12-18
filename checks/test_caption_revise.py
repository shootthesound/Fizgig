"""Captions tab, Revise (#466): a captioner that follows instructions is handed each file's existing caption and
corrects it against the picture, as auto-recaption's first try does (#244). A file with no caption is captioned from
scratch, the trigger word is taken off the caption handed over, and a tagger is told nothing new."""
from types import SimpleNamespace

from PIL import Image

from fizgig.captioners import CaptionRequest, CaptionResult
from fizgig.krea2.caption_text import REVISE_RULE
from fizgig.scripts import batch_caption as bc


class _Captioner:
    def __init__(self):
        self.told = []

    def caption(self, image, request):
        self.told.append(request.instruction)
        return CaptionResult(text="a red vase on a table")


def _state(instruction="Describe the picture."):
    cap = _Captioner()
    desc = SimpleNamespace(frames=1, instruction=instruction, kind="sentences")
    return SimpleNamespace(desc=desc, captioner=cap, include_video=False), cap


def _picture(tmp_path, name, caption=None):
    p = tmp_path / (name + ".png")
    Image.new("RGB", (32, 32), (120, 60, 30)).save(p)
    if caption is not None:
        (tmp_path / (name + ".txt")).write_text(caption, encoding="utf-8")
    return str(p)


def test_the_existing_caption_is_handed_over_without_its_trigger(tmp_path):
    state, cap = _state()
    req = CaptionRequest(task="caption", instruction="Describe the picture.")
    job = {"revise": True, "trigger": "zwxem", "caption_ext": ".txt"}
    out = bc.caption_file(state, _picture(tmp_path, "a", "zwxem, a blue Ming vase, studio light\nsecond caption"), req, job)
    told = cap.told[-1]
    assert told.startswith("Describe the picture.")
    assert REVISE_RULE.format(caption="a blue Ming vase, studio light") in told       # first line, trigger off
    assert "second caption" not in told and "zwxem" not in told
    assert out == "zwxem, a red vase on a table"                                      # the trigger goes back on


def test_no_caption_yet_means_from_scratch_and_revise_off_changes_nothing(tmp_path):
    state, cap = _state()
    req = CaptionRequest(task="caption", instruction="Describe the picture.")
    bc.caption_file(state, _picture(tmp_path, "b"), req, {"revise": True, "trigger": "zwxem"})
    assert cap.told[-1] == "Describe the picture."
    bc.caption_file(state, _picture(tmp_path, "c", "zwxem"), req, {"revise": True, "trigger": "zwxem"})
    assert cap.told[-1] == "Describe the picture."                                    # only the trigger: nothing to revise
    bc.caption_file(state, _picture(tmp_path, "d", "zwxem, an old caption"), req, {"trigger": "zwxem"})
    assert cap.told[-1] == "Describe the picture."                                    # the tick is off


def test_a_tagger_is_told_nothing(tmp_path):
    state, cap = _state(instruction="")
    req = CaptionRequest(task="tags", instruction="")
    bc.caption_file(state, _picture(tmp_path, "e", "zwxem, an old caption"), req, {"revise": True, "trigger": "zwxem"})
    assert cap.told[-1] == ""


def test_a_caption_file_in_a_windows_encoding_is_read(tmp_path):
    p = _picture(tmp_path, "f")
    (tmp_path / "f.txt").write_bytes("zwxem, café table".encode("utf-16"))
    assert bc.existing_caption(p, ".txt", "zwxem") == "café table"
