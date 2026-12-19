"""The simulated card caps the real one at a few MB while it runs, so nothing can land there by accident. The cap
came off only when the process ended, so in a full run every later check that used the real card ran out of memory
(test_native_gqa failed in full runs and passed alone). It now comes off when the simulation ends."""
import pytest
import torch

import memsim

pytestmark = pytest.mark.skipif(not memsim.CARD_PRESENT, reason="needs a real card for the limit to apply to")


def test_the_real_card_is_usable_after_a_simulation():
    with memsim.simulated_card(card_gb=16.0):
        pass
    t = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")      # 64 MB: far past the simulation's cap
    assert t.is_cuda
    del t
    torch.cuda.empty_cache()
