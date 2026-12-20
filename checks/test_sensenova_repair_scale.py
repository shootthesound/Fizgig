"""SenseNova repaired saves must bake the overall load scale."""
from fizgig.sensenova.workbench import SenseNovaWorkbenchEngine


class _State:
    def __init__(self, primary_scale=1.0, donor_scale=1.0):
        self.primary_scale = primary_scale
        self.donor_scale = donor_scale

    def copy(self):
        return _State(self.primary_scale, self.donor_scale)


def test_repair_flat_bakes_scale_and_uses_one():
    eng = SenseNovaWorkbenchEngine.__new__(SenseNovaWorkbenchEngine)
    flat, use_at = eng._repair_flat(_State(1.5, 1.0), False)
    assert flat.primary_scale == 1.5
    assert use_at == 1.0
