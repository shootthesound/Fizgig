"""A family with a quantised frozen base gets block streaming from the shared layer instead
of owning a copy of it: create_ring_offloader picks the ring by the module type of the base's
Linears, and register_ring_offloader teaches it a base the layer has never seen — one line in
the family, and the same dispatch, device derivation and refusal it gives MiniMax H3. The
three rings (int8 ConvRot #73, bnb NF4, HQQ 4-bit #102) keep one interface, so park_dit_partial,
restore_parked_dit and the VRAM planner's activation log run on whichever one is live."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest                                                        # noqa: E402
import torch.nn as nn                                                # noqa: E402

from fizgig.modules import offloading as O                           # noqa: E402

CONTRACT = ("kind", "staged_gb", "move_static_weights_to_gpu", "prepare", "wait_for_block",
            "submit_move_blocks_forward", "unbind_to_cpu", "release")


@pytest.fixture(autouse=True)
def _registry_restored():
    """A check that registers a fake base must not leave it for the next one — the picker
    walks the registry in order, and a leftover entry would shadow the real rings."""
    saved = dict(O._RING_BY_MODULE)
    yield
    O._RING_BY_MODULE.clear()
    O._RING_BY_MODULE.update(saved)


def _blocks(with_type, count=4):
    """`count` plain blocks, the last carrying a module whose class is named `with_type`."""
    cls = type(with_type, (nn.Module,), {})
    blocks = [nn.Module() for _ in range(count)]
    blocks[-1].add_module("streamed", cls())
    return blocks


def _sentinel(records):
    class _Ring:
        streamed_attr = None

        def __init__(self, blocks, swap_from, device, ring_size=2):
            records.append((swap_from, device, ring_size))
            self.device = device
    return _Ring


def test_the_three_rings_keep_one_interface():
    """The planner, the park/restore pair and the activation log all reach through this
    surface; a ring that drops a member is a runtime error in the middle of a run."""
    for ring in (O.Int8RingOffloader, O.NF4RingOffloader, O.HQQRingOffloader):
        missing = [m for m in CONTRACT if not hasattr(ring, m)]
        assert not missing, (ring.__name__, missing)
    assert (O.Int8RingOffloader.kind, O.NF4RingOffloader.kind, O.HQQRingOffloader.kind) \
        == ("int8", "nf4", "hqq")


def test_the_layer_knows_the_three_builtin_bases():
    assert O._RING_BY_MODULE == {"ConvRotInt8Linear": O.Int8RingOffloader,
                                 "Linear4bit": O.NF4RingOffloader,
                                 "HQQ4bitLinear": O.HQQRingOffloader}


@pytest.mark.parametrize("type_name", ["ConvRotInt8Linear", "Linear4bit", "HQQ4bitLinear"])
def test_a_base_is_dispatched_by_its_module_type(type_name):
    """Type, never residency: after a whole-model park every tensor is on the CPU, and the
    bare re-entry from restore_parked_dit must still find the ring class it left."""
    seen = []
    ring_cls = _sentinel(seen)
    O.register_ring_offloader(type_name, ring_cls)
    ring = O.create_ring_offloader(_blocks(type_name), 3, ring_size=3)
    assert isinstance(ring, ring_cls) and seen == [(3, ring.device, 3)]


def test_an_explicit_streamed_set_dispatches_like_a_tail():
    """The rotation fine-tune streams a head+tail set, not a tail — the picker takes either
    and hands the family's own set straight to the ring."""
    seen = []
    O.register_ring_offloader("Linear4bit", _sentinel(seen))
    O.create_ring_offloader(_blocks("Linear4bit"), [0, 1, 3], ring_size=1)
    assert seen == [([0, 1, 3], seen[0][1], 1)]


def test_a_family_can_register_a_base_the_layer_has_never_seen():
    """The open door: a new quantised Linear is one register_ring_offloader call away from
    the same entry point, the same device derivation and the same refusal."""
    seen = []
    ring_cls = _sentinel(seen)
    O.register_ring_offloader("MyQuantLinear", ring_cls)
    ring = O.create_ring_offloader(_blocks("MyQuantLinear"), 2)
    assert isinstance(ring, ring_cls) and seen[0][0] == 2


def test_a_one_shot_iterator_survives_the_dispatch():
    """The scan for module types walks `swap_from`; a ring handed the remains of a drained
    iterator streams nothing and raises from inside the wrong building."""
    seen = []
    ring_cls = _sentinel(seen)
    O.register_ring_offloader("ConvRotInt8Linear", ring_cls)
    O.create_ring_offloader(_blocks("ConvRotInt8Linear"), iter([0, 3]))
    assert seen[0][0] == [0, 3]


def test_a_base_no_ring_can_stream_is_refused_loudly():
    blocks = [nn.Module() for _ in range(3)]
    blocks[-1].add_module("lin", nn.Linear(4, 4))
    with pytest.raises(RuntimeError, match="no ring-streamable modules"):
        O.create_ring_offloader(blocks, 2)


def test_the_layer_never_pulls_bitsandbytes_in_at_import():
    """Every family imports this module, including the ones with no 4-bit path, and the CPU
    checks run without bitsandbytes installed — the 4-bit ring reaches for it lazily, inside
    the functions that re-wrap its tensors. A tidy-up that lifts those imports to the top of
    the file breaks every check in the folder, not just the 4-bit ones."""
    top_level = [line for line in pathlib.Path(O.__file__).read_text().splitlines()
                 if line.startswith(("from bitsandbytes", "import bitsandbytes"))]
    assert not top_level, top_level
