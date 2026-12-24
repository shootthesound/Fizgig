"""MOSS-Image's previews put the SFT look LoRA on at strength 1 (Peter, 19 Dec 2026; it was 1.5). On a trained LoRA
of a person 1.5 gave a heavier brow and likeness fell on every seed (0.72 / 0.71 / 0.67 at 0.5 / 1.0 / 1.5); 1 keeps
the likeness with most of the detail. Training previews and Studio both read this one number."""
from fizgig.families.registry import get


def test_the_sft_look_lora_is_on_at_strength_one():
    d = get("moss_image")
    assert d.preview_look_strength == 1.0
    assert d.preview_look() is not None and d.preview_look_on is True
