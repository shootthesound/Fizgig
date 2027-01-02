"""LoRA Royale's stills: a file for every render. Comparing LoRAs by file name, letters outside A-Z became "_", so two
LoRAs named in Chinese (or "a b" beside "a_b") saved into one file and only the last was left."""
import os

from fizgig.web import royale


def _save(tmp_path, labels, run="lora"):
    rendered = []
    for i, label in enumerate(labels):
        p = tmp_path / f"r{i}.png"
        p.write_bytes(b"render %d" % i)
        rendered.append((label, "x", str(p)))
    saved = royale.save_stills(rendered, str(tmp_path / "out"), run)
    assert [open(s, "rb").read() for s in saved] == [b"render %d" % i for i in range(len(labels))]
    return [os.path.basename(s) for s in saved]


def test_every_render_gets_its_own_file(tmp_path):
    assert _save(tmp_path, ["\u5c0f\u660e", "\u5c0f\u7ea2"]) == ["lora-\u5c0f\u660e.png", "lora-\u5c0f\u7ea2.png"]


def test_names_that_come_out_the_same_are_numbered(tmp_path):
    assert _save(tmp_path, ["a b", "a_b", "A.b"]) == ["lora-a_b.png", "lora-a_b_2.png", "lora-A_b_3.png"]


def test_a_runs_epochs_are_named_as_before(tmp_path):
    assert _save(tmp_path, [5, 10, "step 4064", "last"], "me") == \
        ["me-epoch0005.png", "me-epoch0010.png", "me-step_4064.png", "me-last.png"]
