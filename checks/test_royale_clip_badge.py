"""The morph clip's corner badge: EPOCH 10 for an epoch, and the label alone for anything else. A Save now file read
"EPOCH step 4064", and a folder of different LoRAs "EPOCH my_style"."""
import numpy as np
import pytest
from PIL import Image

from fizgig.lora_royale import export as rexport


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("label, text", [(10, "EPOCH 10"), ("10", "EPOCH 10"), ("step 4064", "step 4064"),
                                         ("last", "last"), ("my_style", "my_style")])
def test_the_badge_says_epoch_only_for_an_epoch(label, text):
    im = Image.new("RGB", (512, 512), (90, 90, 90))
    assert _same(rexport._decorate(im, epoch_label=label), rexport._decorate(im, badge=text))


def test_no_label_no_badge():
    im = Image.new("RGB", (64, 64))
    assert _same(rexport._decorate(im, brand=False), im)
