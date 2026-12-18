"""The family's ring streams a resident ConvRot Linear's codes, and the pairing is the only thing that says so.

`sensenova/offloading.py` gives SenseNova U1.6 its own H2D mover so a swapped run streams the file's
own int8 codes rather than a dense decode: a module whose ``weight`` is an inspection-only property is
paired by its ``qdata``/``wscale``, every other module by its ``weight``. The simulated-card checks
exercise that rule from inside a full swapped run, where getting it wrong does not fail — the property
materialises a decode, the run still trains, the losses still match the unswapped arm's, and only the
footprint the int8 file exists to save is lost. These two assert the rule itself on two toy modules,
with no card and no weights; the streamed count (swap + ring) is the simulated card's to prove.
"""
import torch
from torch import nn

from fizgig.sensenova.offloading import SenseNovaStreamOffloader


class _ResidentConvRotLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("qdata", torch.zeros(4, 4, dtype=torch.uint8))
        self.register_buffer("wscale", torch.zeros(4, dtype=torch.float32))

    @property
    def weight(self):
        return torch.zeros(4, 4)


def test_a_resident_convrot_linear_is_paired_by_its_codes():
    assert SenseNovaStreamOffloader._swap_entry(_ResidentConvRotLinear()) == ("qdata", "wscale")


def test_an_ordinary_linear_is_paired_by_its_weight():
    assert SenseNovaStreamOffloader._swap_entry(nn.Linear(4, 4)) == ("weight",)