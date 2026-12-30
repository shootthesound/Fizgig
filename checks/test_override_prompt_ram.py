"""A preview prompt changed mid-run on an edit run: with too little system memory for the text encoder beside the parked
model, the encoder isn't loaded (a pod kills the run), the model is put back, and the caller gets the reason."""
import pytest

pytest.importorskip("torch")
from fizgig.families import train


class Driver:
    def __init__(self, short=""):
        self.short, self.did = short, []

    def park_for(self, dit, device, gb, what):
        self.did.append("park")
        return "tok"

    def unpark(self, dit, device, tok):
        self.did.append("unpark")

    def encoder_ram_short(self, path, device, references=False):
        self.did.append("ask")
        return self.short

    def load_reference_text_encoder(self, path, device):
        self.did.append("load")
        return object()

    def load_text_encoder(self, path, device):
        self.did.append("load")
        return object()

    def unload_text_encoder(self, te):
        self.did.append("unload")

    def encode_text(self, te, prompts):
        return ["text"] * len(prompts)

    def encode_text_with_references(self, te, prompts, refs):
        return ["refs"] * len(prompts)

    encode_text_with_ref_pictures = encode_text_with_references


@pytest.mark.parametrize("pictures", ["references", "ref_pictures"])
def test_too_little_memory_leaves_the_encoder_alone(pictures):
    d = Driver("the text encoder needs about 22 GB of free system memory, and 16 GB is free")
    with pytest.raises(Exception, match="22 GB of free system memory"):
        train._encode_override(d, "te", ["a"], None, "cpu", **{pictures: ["pic"]})
    assert d.did == ["park", "ask", "unpark"]


def test_enough_memory_encodes_as_before():
    d = Driver()
    assert train._encode_override(d, "te", ["a"], None, "cpu", references=["pic"]) == ["refs"]
    assert d.did == ["park", "ask", "load", "unload", "unpark"]


def test_a_prompt_without_pictures_is_not_asked_about():
    d = Driver("short")
    assert train._encode_override(d, "te", ["a"], None, "cpu") == ["text"]
    assert "ask" not in d.did
