"""SenseNova U1.6's own H2D block mover: the shared ring, streaming a resident ConvRot Linear's codes.

The pairing rule lives here rather than in ``krea2/offloading.py`` because that file is shared with
Krea 2 and every other family that swaps: a family's change belongs to the family, so the ring learns
this Linear here and the shared mover stays as master has it. ``krea2`` still supplies the ring — the
copier, the slots, the backward hooks, the layout maths — and this file supplies only what a resident
ConvRot Linear changes about it.

``prepare_block_devices_before_forward`` below is a copy of the shared method rather than a call into
it: the shared one inlines the weight rule (``m.weight.data = view``), which a property-backed
``weight`` cannot take. If the shared ring changes shape, this method needs the same change.
"""
from __future__ import annotations

import torch
from torch import nn

from fizgig.krea2.offloading import (BlockSwapConfig, LoRAStreamOffloader, _clean_memory_on_device,
                                     _synchronize_device, create_offloader as create_shared_offloader,
                                     weighs_to_device)


class SenseNovaStreamOffloader(LoRAStreamOffloader):
    """The shared H2D ring, with a resident ConvRot Linear's own codes as what it streams.

    A ConvRot Linear's ``weight`` is an inspection-only property: every read materialises a fresh
    dense decode, so the shared ring's ``m.weight.data = view`` doubles the footprint (bf16 where the
    codes are int8) and leaves nothing bound. Pairing the module by ``qdata``/``wscale`` streams the
    file's own bytes instead — the footprint the int8 file buys, at the file's own precision, so a
    swapped run is the same build the unswapped one is. Everything else is the shared class.
    """

    @staticmethod
    def _swap_entry(m: nn.Module) -> tuple[str, ...]:
        """What one swap module streams: its movable ``weight``, or a resident ConvRot Linear's codes.

        The codes ride the flats as they are: the mover never decodes a weight, and a dense master
        would double the pinned RAM and the PCIe traffic for nothing — the trade the int8 file exists
        to avoid. H3's own ring has streamed these modules this way since #73; this is the same rule
        in this family's copy of the ring."""
        return ("qdata", "wscale") if isinstance(getattr(type(m), "weight", None), property) else ("weight",)

    def _pairs(self, block_idx: int) -> list[tuple[nn.Module, str]]:
        """The (module, attribute) pairs a block streams, in flat-buffer order."""
        return [(m, a) for m in self._modules(block_idx) for a in self._swap_entry(m)]

    def _bind(self, block_idx: int, params: list[torch.Tensor]):
        """Point the block's swap modules at ``params``, one per (module, attribute) pair: a weight
        pair takes its Parameter, a code pair is bound by attribute — the rebinding that keeps a
        whole-model park honest (a module's codes point either at their CPU copy or at ring memory
        holding their own data, never at a decode)."""
        for (m, a), t in zip(self._pairs(block_idx), params):
            setattr(m, a, t)

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]):
        if self.S == 0:
            return

        if self.debug:
            print(f"[{self.block_type}] Prepare block devices before forward (H2D-only)")

        first_time = not self.cpu_master  # device placement is only needed on the very first call
        cpu_device = torch.device("cpu")
        for i, b in enumerate(blocks):
            if not self.is_stream[i]:
                if first_time:
                    b.to(self.device)  # resident block: buffers + Linear weights on GPU permanently
                    weighs_to_device(b, self.device)
                continue

            if first_time:
                # move the whole block to device (buffers, norms, bias), then pull the swap weights back to
                # the CPU into one flat (pinned) buffer per block as the persistent masters
                b.to(self.device)
                pairs = self._pairs(i)
                weights = [getattr(m, a) for m, a in pairs]
                if self._layout is None:
                    self._layout = self._compute_layout(weights)  # first streaming block defines the shared layout
                flat = torch.empty(self._layout[1], dtype=torch.uint8, device=cpu_device)
                if self.use_pinned_memory:
                    flat = flat.pin_memory(device=self.device)
                master = []
                for (m, a), src, view in zip(pairs, weights, self._flat_views(flat, weights)):
                    view.copy_(src)  # one-time copy into the flat master, from wherever the source lives
                    if a == "weight":
                        m.weight.data = view
                        master.append(m.weight)  # keep the original Parameter object as the persistent master
                    else:
                        setattr(m, a, view)   # the module reads the flat master in place; keeping the
                        master.append(view)   # source bound beside it would hold a second copy, and the
                                              # footprint the codes buy is what the file is for
                self.cpu_flat[i] = flat
                self.cpu_master[i] = master
            else:
                # re-prepare (e.g. around in-training sampling): the non-swap parts are already on the device
                # and the CPU masters have stayed on the CPU throughout, so just repoint weights to the masters.
                # IMPORTANT: do NOT call b.to(device) here -- it would drag the CPU masters onto the GPU and
                # they would never be released (every swap block would end up resident).
                self._bind(i, self.cpu_master[i])

        # validate homogeneous streaming blocks (shared ring template)
        template = self.cpu_master[self.stream_idx[0]]
        for b in self.stream_idx[1:]:
            assert len(self.cpu_master[b]) == len(template), f"block {b} has a different number of swap weights"
            for p, t in zip(self.cpu_master[b], template):
                assert p.data.shape == t.data.shape and p.data.dtype == t.data.dtype, (
                    f"block {b} swap-weight shape/dtype differs from the streaming template"
                )

        # preallocate the GPU ring (once); copies happen into these flat buffers, never reallocated.
        # A weight pair keeps a Parameter per slot (as it always did); a code pair keeps the plain view —
        # the kinds mirror the masters, so every module is bound back the way it was taken.
        if self.ring_param is None:
            template_weights = [p.data for p in template]
            self.ring_flat = [torch.empty(self._layout[1], dtype=torch.uint8, device=self.device) for _ in range(self.B)]
            self.ring_param = [
                [(nn.Parameter(view, requires_grad=False) if isinstance(t, nn.Parameter) else view)
                 for view, t in zip(self._flat_views(flat, template_weights), template)]
                for flat in self.ring_flat
            ]

        # reset transfer state and preload the first B streaming blocks. in_slot deliberately survives:
        # after a completed backward pass the ring already holds ranks 0..B-1, so these loads become
        # no-op rebinds (see _load) instead of redundant cold-start transfers.
        self.free_event = [None] * self.B
        self.copier.reset()
        for k in range(self.B):
            self._load(k, k)
            blk = self.stream_idx[k]
            if self.copier.wait(blk) is None:
                if hasattr(self.copier, "_events"):
                    self.copier._events[blk] = self.copier.copy_stream.record_event()

        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)


def create_offloader(block_type: str, blocks: list[nn.Module], num_blocks: int, blocks_to_swap: int,
                     config: BlockSwapConfig):
    """This family's ring under the shared factory's own rule: the streaming count and the non-h2d
    fallback are the shared ones, and only the H2D class is this family's.

    ``streamed = blocks_to_swap + ring_size`` is why every swapped block counts against the peak — the
    ring's card buffers come out of the resident set, which is the layout the description's
    ``train_memory`` note prices its swapped measurement with."""
    if not config.h2d_only:
        return create_shared_offloader(block_type, blocks, num_blocks, blocks_to_swap, config)
    streamed = min(num_blocks, blocks_to_swap + config.ring_size)
    return SenseNovaStreamOffloader(
        block_type,
        blocks,
        num_blocks,
        streamed,
        config.supports_backward,
        config.device,
        ring_size=config.ring_size,
        use_pinned_memory=config.use_pinned_memory,
        debug=config.debug,
    )