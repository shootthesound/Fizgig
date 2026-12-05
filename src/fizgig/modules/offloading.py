"""
Fizgig offloading utilities.

Self-contained module for swapping model block weights between CPU and GPU
during forward/backward passes. No external framework imports at load
time — the 4-bit ring re-wraps bitsandbytes tensors, so it reaches for them
lazily, inside the functions that need them, and a check can import this
module on a machine without bitsandbytes installed.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import logging
import os
import time
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers (kept private to this module)
# ---------------------------------------------------------------------------

def _clean_memory_on_device(device: torch.device):
    """Clean memory on the specified device."""
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()
    if device.type == "xpu":
        torch.xpu.empty_cache()
    if device.type == "mps":
        torch.mps.empty_cache()


def _synchronize_device(device: torch.device):
    """Block until all pending work on *device* has completed."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Standalone weight-transfer helpers
# ---------------------------------------------------------------------------

def parked_ids(layer: nn.Module) -> set:
    """ids of every module inside a frozen adapter parked on the CPU (FamilyLoRA.move_adapter: the preview's speed and
    look LoRAs between previews). Block moves and swaps leave them where they are (#405)."""
    out = set()
    for m in layer.modules():
        if getattr(m, "_fizgig_parked", False):
            out.update(id(x) for x in m.modules())
    return out


def block_to(layer: nn.Module, device) -> nn.Module:
    """layer.to(device), except that a parked adapter stays on the CPU. A plain .to() on a block put back on the card
    (the training layout after a training-maps, DOP or masked-prior forward) carried the preview LoRAs parked inside
    its Linears along: MOSS-Image's Turbo and look LoRAs, ~2.3 GB on a 10 GB card with 14 of 42 blocks swapped (#405)."""
    skip = parked_ids(layer)
    if not skip:
        return layer.to(device)
    for m in layer.modules():
        if id(m) in skip:
            continue
        for p in m.parameters(recurse=False):
            p.data = p.data.to(device)
            if p.grad is not None:
                p.grad.data = p.grad.data.to(device)
        for k, b in m._buffers.items():
            if b is not None:
                m._buffers[k] = b.to(device)
    return layer


def _streamed_linears(layer: nn.Module):
    """{name: module} for the Linears a swap streams, keyed with LoRA wrappers' ".base" dropped, so a block whose
    Linears carry a LoRA pairs with one whose don't (#199). A parked adapter's factors are left out: they stay on the
    CPU wherever their block is (#405)."""
    out = {}
    skip = parked_ids(layer)
    for name, m in layer.named_modules():
        if id(m) in skip:
            continue
        if hasattr(m, "weight") and m.weight is not None and m.__class__.__name__.endswith("Linear"):
            out[name[:-5] if name.endswith(".base") else name] = m
    return out


def _swap_jobs(layer_to_cpu: nn.Module, layer_to_cuda: nn.Module, device: torch.device):
    """(jobs, unpaired_to_cpu) for one swap: a job per Linear both blocks hold at the same shape and dtype
    (to_cpu module, to_cuda module, its GPU tensor, the incoming CPU tensor); an incoming Linear with no partner goes to
    the device here, and the outgoing ones with none (an injection block's cross-attention leaving for a plain block)
    are returned to move off once the block's compute is done."""
    jobs, paired = [], set()
    modules_to_cpu = _streamed_linears(layer_to_cpu)
    for name, module_to_cuda in _streamed_linears(layer_to_cuda).items():
        module_to_cpu = modules_to_cpu.get(name, None)
        if (module_to_cpu is not None and module_to_cpu.weight.shape == module_to_cuda.weight.shape
                and module_to_cpu.weight.dtype == module_to_cuda.weight.dtype):
            jobs.append((module_to_cpu, module_to_cuda, module_to_cpu.weight.data, module_to_cuda.weight.data))
            paired.add(name)
        elif module_to_cuda.weight.data.device.type != device.type:
            module_to_cuda.weight.data = module_to_cuda.weight.data.to(device)
    unpaired = [m for n, m in modules_to_cpu.items() if n not in paired and m.weight.data.device.type == device.type]
    return jobs, unpaired


def swap_weight_devices_no_cuda(device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module):
    """
    Swap weights between two layers without CUDA streams (fallback path).
    """
    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs = []
    modules_to_cuda = _streamed_linears(layer_to_cuda)
    for name, module_to_cpu in _streamed_linears(layer_to_cpu).items():
        module_to_cuda = modules_to_cuda.get(name)
        if module_to_cuda is not None:
            weight_swap_jobs.append((module_to_cpu, module_to_cuda, module_to_cpu.weight.data, module_to_cuda.weight.data))

    # device -> cpu
    for module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view in weight_swap_jobs:
        module_to_cpu.weight.data = cuda_data_view.data.to("cpu", non_blocking=True)

    _synchronize_device(device)

    # cpu -> device
    for module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view in weight_swap_jobs:
        cuda_data_view.copy_(module_to_cuda.weight.data, non_blocking=True)
        module_to_cuda.weight.data = cuda_data_view

    _synchronize_device(device)


def weighs_to_device(layer: nn.Module, device: torch.device):
    """Move all Linear weights (and fp8 scale_weight buffers) in *layer* to *device*, parked adapters aside (#405)."""
    skip = parked_ids(layer)
    for module in layer.modules():
        if id(module) in skip:
            continue
        if hasattr(module, "weight") and module.weight is not None and module.__class__.__name__.endswith("Linear"):
            module.weight.data = module.weight.data.to(device, non_blocking=device.type != "cpu")
            if hasattr(module, "scale_weight"):
                module.scale_weight.data = module.scale_weight.data.to(device, non_blocking=device.type != "cpu")


# ---------------------------------------------------------------------------
# Offloader
# ---------------------------------------------------------------------------

class Offloader:
    """Common offloading class for swapping transformer blocks between CPU and GPU."""

    def __init__(
        self,
        block_type: str,
        num_blocks: int,
        blocks_to_swap: int,
        device: torch.device,
        use_pinned_memory: bool = False,
        debug: bool = False,
    ):
        self.block_type = block_type
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.device = device
        self.use_pinned_memory = use_pinned_memory

        # Check debug flag from environment variable
        if not debug:
            debug = os.getenv("FIZGIG_OFFLOADER_DEBUG", "0") == "1"

        self.debug = debug
        self.debug_block_count = 0

        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.futures = {}
        self.cuda_available = device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if self.cuda_available else None

        # Staging buffers for cuda offloading without large pinned memory.
        # Pinned memory buffers to speed up the transfer between CPU and GPU.
        # One staging buffer per transfer direction (A: GPU->CPU, B: CPU->GPU), kept per swap's set of weights
        # (_job_key): blocks of one model need not hold the same Linears - Fibo 2's injection blocks carry a
        # cross-attention the others don't - and buffers made for one pair, zipped against a longer pair's jobs,
        # silently skipped the extra weights, which stayed on the CPU ("mat2 is on cpu" in _int_mm, issue #2).
        self._staging = {}

        # Pinned buffer for cuda offloading with pinned memory (one per layer transfer), per set of weights too.
        self._pinned = {}

    @staticmethod
    def _job_key(weight_swap_jobs):
        """The shapes and dtypes a swap moves, in order: buffers made for one set fit only the same set."""
        return tuple((tuple(v.shape), v.dtype) for _, _, v, _ in weight_swap_jobs)

    def _staging_for(self, weight_swap_jobs, make):
        """(A, B) staging buffers for exactly these jobs, made once per _job_key with make(tensor) -> buffer."""
        k = self._job_key(weight_swap_jobs)
        if k not in self._staging:
            self._staging[k] = ([make(v) for _, _, v, _ in weight_swap_jobs],
                                [make(v) for _, _, v, _ in weight_swap_jobs])
        return self._staging[k]

    def swap_weight_devices_cuda(self, device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module):
        assert layer_to_cpu.__class__ == layer_to_cuda.__class__

        debug_print = False
        if self.debug:
            debug_print = self.debug_block_count % 10 == 0
            self.debug_block_count += 1

        class Timer:
            def __init__(self, enabled=False):
                self.enabled = enabled
                self.totals = defaultdict(float)
                self.start_time = time.perf_counter()

            @contextmanager
            def section(self, name):
                if not self.enabled:
                    yield
                    return
                t0 = time.perf_counter()
                try:
                    yield
                finally:
                    self.totals[name] += time.perf_counter() - t0

        T = Timer(enabled=debug_print)

        weight_swap_jobs = []

        with T.section("find modules"):
            weight_swap_jobs, unpaired_to_cpu = _swap_jobs(layer_to_cpu, layer_to_cuda, device)

        with T.section("synchronize before swap"):
            # Ensures the offloading layer's computation is done before we touch its buffers
            torch.cuda.current_stream().synchronize()
        for m in unpaired_to_cpu:
            m.weight.data = m.weight.data.to("cpu")

        if not self.use_pinned_memory:
            # Minimize pinned memory usage for lower shared GPU RAM consumption
            stream = self.stream
            with torch.cuda.stream(stream):
                staging_a, staging_b = self._staging_for(
                    weight_swap_jobs, lambda v: torch.empty_like(v, device="cpu").pin_memory(device=device))

                # Copy weights to staging buffers and record events
                event_b = None
                for sbuf_a, sbuf_b, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                    staging_a, staging_b, weight_swap_jobs
                ):
                    # CUDA to staging buffer A, non-blocking copy
                    event_a = torch.cuda.Event()
                    with T.section("cuda to staging A"):
                        sbuf_a.copy_(cuda_data_view.data, non_blocking=True)
                        event_a.record(stream)

                    # Wait for staging buffer B to be ready
                    if event_b is not None:
                        with T.section("wait staging B"):
                            event_b.synchronize()

                    # CPU to staging buffer B (synchronous copy, can overlap with CUDA->staging A)
                    with T.section("cpu to staging B"):
                        sbuf_b.copy_(module_to_cuda.weight.data)  # BOTTLENECK

                    # Wait for staging buffer A to be ready so cuda_data_view can be reused
                    with T.section("wait staging A"):
                        event_a.synchronize()

                    # Staging buffer B to CUDA, non-blocking copy
                    event_b = torch.cuda.Event()
                    with T.section("staging B to CUDA"):
                        cuda_data_view.copy_(sbuf_b, non_blocking=True)
                        event_b.record(stream)

                    # Staging buffer A to CPU (synchronous, can overlap with staging B->CUDA)
                    with T.section("staging A to CPU"):
                        cpu_data_view.copy_(sbuf_a)  # BOTTLENECK

            for sbuf_a, sbuf_b, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                staging_a, staging_b, weight_swap_jobs
            ):
                # Update references
                module_to_cuda.weight.data = cuda_data_view
                module_to_cpu.weight.data = cpu_data_view

            sync_event = event_b  # final sync event for CPU->CUDA copy

        else:
            # Use pinned memory for faster transfer (requires more memory)
            job_key = self._job_key(weight_swap_jobs)
            if job_key not in self._pinned:
                with torch.cuda.stream(self.stream):
                    self._pinned[job_key] = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]
                self.stream.synchronize()
            pinned_buffer = self._pinned[job_key]
            released_pinned_buffer = []

            events = [torch.cuda.Event() for _ in weight_swap_jobs]

            # Copy weights to CPU
            for event, module_pin_buf, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                events, pinned_buffer, weight_swap_jobs
            ):
                with torch.cuda.stream(self.stream):
                    with T.section("cuda to cpu"):
                        module_pin_buf.copy_(cuda_data_view, non_blocking=True)
                        event.record(self.stream)

            # CPU to CUDA
            for event, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(events, weight_swap_jobs):
                with torch.cuda.stream(self.stream):
                    with T.section("wait cpu"):
                        self.stream.wait_event(event)

                    with T.section("cpu to cuda"):
                        cuda_data_view.copy_(cpu_data_view, non_blocking=True)

            # Update references
            for module_pin_buf, (module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view) in zip(
                pinned_buffer, weight_swap_jobs
            ):
                module_to_cuda.weight.data = cuda_data_view
                module_to_cpu.weight.data = module_pin_buf
                released_pinned_buffer.append(cpu_data_view)

            # Reuse released pinned buffers
            if released_pinned_buffer and not released_pinned_buffer[0].is_pinned():
                # First time: offloaded weights are not yet pinned, so allocate new buffers
                with torch.cuda.stream(self.stream):
                    released_pinned_buffer = [
                        torch.empty_like(cuda_data_view, device="cpu").pin_memory(device=device)
                        for _, _, cuda_data_view, _ in weight_swap_jobs
                    ]
            self._pinned[job_key] = released_pinned_buffer

            sync_event = self.stream.record_event()

        if debug_print:
            print(f"[{self.block_type}] Weight swap timing at {self.debug_block_count - 1}:")
            for name, total in T.totals.items():
                print(f"  {name}: {total * 1000:.2f}ms")
            print(
                f"Overall time: {(time.perf_counter() - T.start_time) * 1000:.2f}ms, "
                f"total time in sections: {sum(T.totals.values()) * 1000:.2f}ms"
            )

        return sync_event

    def swap_weight_devices(self, block_to_cpu: nn.Module, block_to_cuda: nn.Module):
        if self.cuda_available:
            sync_event = self.swap_weight_devices_cuda(self.device, block_to_cpu, block_to_cuda)
        else:
            swap_weight_devices_no_cuda(self.device, block_to_cpu, block_to_cuda)
            sync_event = None
        return sync_event

    def _submit_move_blocks(self, blocks, block_idx_to_cpu, block_idx_to_cuda):
        def move_blocks(bidx_to_cpu, block_to_cpu, bidx_to_cuda, block_to_cuda):
            if self.debug:
                start_time = time.perf_counter()
                print(
                    f"[{self.block_type}] Move block {bidx_to_cpu} to CPU and block {bidx_to_cuda} "
                    f"to {'CUDA' if self.cuda_available else 'device'}"
                )

            dev = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_device(dev)

            sync_event = self.swap_weight_devices(block_to_cpu, block_to_cuda)

            if self.debug:
                print(
                    f"[{self.block_type}] Moved blocks {bidx_to_cpu} to CPU and {bidx_to_cuda} "
                    f"to {'CUDA' if self.cuda_available else 'device'} in {time.perf_counter() - start_time:.2f}s"
                )
            return bidx_to_cpu, bidx_to_cuda, sync_event

        block_to_cpu = blocks[block_idx_to_cpu]
        block_to_cuda = blocks[block_idx_to_cuda]

        self.futures[block_idx_to_cuda] = self.thread_pool.submit(
            move_blocks, block_idx_to_cpu, block_to_cpu, block_idx_to_cuda, block_to_cuda
        )

    def _wait_blocks_move(self, block_idx):
        if block_idx not in self.futures:
            return

        if self.debug:
            print(f"[{self.block_type}] Wait for block {block_idx}")
            start_time = time.perf_counter()

        future = self.futures.pop(block_idx)
        _, bidx_to_cuda, sync_event = future.result()

        assert block_idx == bidx_to_cuda, f"Block index mismatch: {block_idx} != {bidx_to_cuda}"

        if self.cuda_available and sync_event is not None:
            # Does not wait on the CPU side; the log below should be immediate when pinned memory is used
            torch.cuda.current_stream().wait_event(sync_event)

        if self.debug:
            print(f"[{self.block_type}] Waited for block {block_idx}: {time.perf_counter() - start_time:.2f}s")


# ---------------------------------------------------------------------------
# ModelOffloader  (supports forward + optional backward offloading)
# ---------------------------------------------------------------------------

class ModelOffloader(Offloader):
    """Offloader with forward (and optionally backward) block-swap support."""

    def __init__(
        self,
        block_type: str,
        blocks: list[nn.Module],
        num_blocks: int,
        blocks_to_swap: int,
        supports_backward: bool,
        device: torch.device,
        use_pinned_memory: bool = False,
        debug: bool = False,
    ):
        super().__init__(block_type, num_blocks, blocks_to_swap, device, use_pinned_memory, debug)

        self.supports_backward = supports_backward
        self.forward_only = not supports_backward  # can be toggled to True for inference

        self.remove_handles = []
        if self.supports_backward:
            for i, block in enumerate(blocks):
                hook = self.create_backward_hook(blocks, i)
                if hook is not None:
                    handle = block.register_full_backward_hook(hook)
                    self.remove_handles.append(handle)
        # a backward that stops early - a LoRA on some blocks only (Fast Identity Mode, a Model Area) leaves the blocks
        # before them without gradients, so their hooks never fire and the blocks they would bring back stay on the
        # CPU for the next forward ("mat2 is on cpu", #302). Counted here; the next forward puts every block back first.
        self._blocks = list(blocks)
        self._bw_expected = len(self.remove_handles)
        self._bw_fired = 0
        self._trained_forward = False
        self._said_restore = False
        # Several forwards, then one backward (Batch size above 1: a picture each, or a group per caption shape). The
        # swap is written for one forward and one backward: each later forward needs the blocks back where a forward
        # starts, and the backward unwinds the newest graph first, which leaves the last blocks on the CPU just when
        # the graph before it starts at them ("mat2 is on cpu", #335). Both are put right a pair at a time, the block
        # leaving the card first, so the card never holds more blocks than the swap allows
        self._graphs = 1
        if self.supports_backward and blocks_to_swap:
            self.remove_handles.append(blocks[-1].register_forward_pre_hook(self._before_last_block))

    @staticmethod
    def _on_card(block: nn.Module) -> bool:
        for m in _streamed_linears(block).values():
            return m.weight.device.type != "cpu"
        return True

    def _relayout(self, to_end: bool) -> int:
        """The blocks put where a forward starts (the first n-k on the card, the last k off it) or where it ends
        (to_end: the last n-k on the card, where a backward starts). Each block on the card that shouldn't be swaps
        with one off it that should be - the card always holds n-k, so they pair up exactly. Pairing by position
        (early block i with late block n-k+i) left blocks out of place once more than half were swapped: the pairs
        overlap there, and a batch above 1 then met "mat2 is on cpu" (found by the simulated-GPU checks). -> swaps."""
        for idx in list(self.futures.keys()):
            self._wait_blocks_move(idx)
        n, k, moved = self.num_blocks, int(self.blocks_to_swap or 0), 0
        want = set(range(k, n)) if to_end else set(range(n - k))
        on = [self._on_card(b) for b in self._blocks]
        leave = [i for i in range(n) if on[i] and i not in want]
        come = [i for i in range(n) if not on[i] and i in want]
        for i_cpu, i_card in zip(leave, come):
            to_cpu, to_card = self._blocks[i_cpu], self._blocks[i_card]
            event = self.swap_weight_devices(to_cpu, to_card)
            if self.cuda_available and event is not None:
                torch.cuda.current_stream().wait_event(event)
            moved += 1
        if moved:
            _synchronize_device(self.device)
        return moved

    def _before_last_block(self, _module, _args):
        """The last block is about to run. In a forward it was waited for, so it is on the card. Off the card, this
        is a backward recomputing it for an earlier graph of the step, after a later graph's backward sent it away:
        the blocks go back to where a backward starts."""
        if self.forward_only or not self.blocks_to_swap:
            return
        for idx in list(self.futures.keys()):
            self._wait_blocks_move(idx)
        if not self._on_card(self._blocks[-1]):
            self._relayout(to_end=True)

    def set_forward_only(self, forward_only: bool):
        # Switching must wait for all pending transfers
        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx)
        self.forward_only = forward_only

    def remove_hooks(self):
        """Detach this offloader's backward hooks. Idempotent.

        Must be called BEFORE a block's offloader is replaced (e.g. when block
        swap is re-enabled at a different level around sample generation). Relying
        on __del__ is unsafe — GC isn't prompt, so the old offloader's hooks linger
        and fire alongside the new ones, double-swapping blocks and leaving base
        weights stranded on CPU for the next backward ("mat2 is on cpu" crash /
        corrupted gradients)."""
        for handle in self.remove_handles:
            handle.remove()
        self.remove_handles = []

    def __del__(self):
        self.remove_hooks()

    def create_backward_hook(self, blocks: list[nn.Module], block_index: int) -> Optional[callable]:
        # -1 for 0-based index
        num_blocks_propagated = self.num_blocks - block_index - 1
        swapping = num_blocks_propagated > 0 and num_blocks_propagated <= self.blocks_to_swap
        waiting = block_index > 0 and block_index <= self.blocks_to_swap

        if not swapping and not waiting:
            return None

        block_idx_to_cpu = self.num_blocks - num_blocks_propagated
        block_idx_to_cuda = self.blocks_to_swap - num_blocks_propagated
        block_idx_to_wait = block_index - 1

        def backward_hook(module, grad_input, grad_output):
            if self.debug:
                print(f"Backward hook for block {block_index}")
            self._bw_fired += 1

            if swapping:
                self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            if waiting:
                self._wait_blocks_move(block_idx_to_wait)
            return None

        return backward_hook

    def prepare_block_devices_before_forward(self, blocks: list[nn.Module]):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self._trained_forward, self._bw_fired = False, 0
        self._graphs = 1

        if self.debug:
            print(f"[{self.block_type}] Prepare block devices before forward")

        for b in blocks[0 : self.num_blocks - self.blocks_to_swap]:
            block_to(b, self.device)
            weighs_to_device(b, self.device)  # ensure weights are on device

        cpu_device = torch.device("cpu")
        for b in blocks[self.num_blocks - self.blocks_to_swap :]:
            block_to(b, self.device)  # move block to device first (buffers/non-weights go to device)
            weighs_to_device(b, cpu_device)  # then move weights back to cpu

        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        if block_idx == 0 and not self.forward_only and self._trained_forward and self._bw_fired == 0:
            # another forward of the same step, no backward yet: the blocks back to where a forward starts
            self._relayout(to_end=False)
            self._graphs += 1
            self._trained_forward = False
        elif block_idx == 0 and not self.forward_only and self._trained_forward and self._graphs > 1:
            # the step before had several graphs and one backward: any pair it left out of place (a backward that
            # stops early leaves some) goes back; after a full backward there is nothing to move
            self._relayout(to_end=False)
            self._graphs = 1
            self._trained_forward, self._bw_fired = False, 0
        elif block_idx == 0 and not self.forward_only and self._trained_forward:
            if self._bw_fired < self._bw_expected:
                # the last backward stopped before reaching every hooked block: put each block where a fresh forward
                # expects it (the moves already queued first)
                for idx in list(self.futures.keys()):
                    self._wait_blocks_move(idx)
                if not self._said_restore:
                    self._said_restore = True
                    print(f"[{self.block_type}] block swap: the backward stops before the first blocks (a LoRA on some "
                          "blocks only) - their places are restored before each step", flush=True)
                self.prepare_block_devices_before_forward(self._blocks)
            self._trained_forward, self._bw_fired = False, 0
        self._wait_blocks_move(block_idx)

    def submit_move_blocks_forward(self, blocks: list[nn.Module], block_idx: int):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return

        if not self.forward_only:
            self._trained_forward = True
            # With backward enabled, do not swap beyond blocks_to_swap (those must stay on GPU)
            if block_idx >= self.blocks_to_swap:
                return
            block_idx_to_cpu = block_idx
            block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx
            block_idx_to_cuda = block_idx_to_cuda % self.num_blocks
            self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            return

        # Forward-only offloading uses two strategies:
        #
        # 1. blocks_to_swap < num_blocks // 2  -->  no wrap-around.
        #    Fewer swaps; good for small blocks_to_swap or lightweight models.
        #
        # 2. blocks_to_swap >= num_blocks // 2  -->  wrap-around.
        #    Transfers all blocks in a rotating manner; good for large blocks_to_swap
        #    or heavyweight models where transfer time is small vs. compute.

        block_idx_to_cpu = block_idx

        if self.blocks_to_swap < (self.num_blocks // 2):
            # Strategy 1: no wrap-around
            if self.blocks_to_swap <= block_idx < self.num_blocks - self.blocks_to_swap:
                return
            if block_idx < self.blocks_to_swap:
                block_idx_to_cuda = (self.num_blocks - self.blocks_to_swap + block_idx) % self.num_blocks
            else:
                block_idx_to_cuda = block_idx - (self.num_blocks - self.blocks_to_swap)
        else:
            # Strategy 2: wrap-around
            block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx
            block_idx_to_cuda = block_idx_to_cuda % self.num_blocks

        self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)


# ---------------------------------------------------------------------------
# Ring streaming — the shared layer for frozen quantised bases
# ---------------------------------------------------------------------------
#
# A family with a quantised frozen base doesn't own its block streamer: the three
# rings below live here and create_ring_offloader picks one by module type, with
# register_ring_offloader there to add a base the layer has never seen. Every ring
# keeps the same contract — kind, staged_gb, _pin_failed, move_static_weights_to_gpu,
# prepare, wait_for_block, submit_move_blocks_forward, unbind_to_cpu, release — so
# park_dit_partial, restore_parked_dit and the planner's activation log run on
# whichever is live without knowing which.


def _is_type(module, name):
    """Match a streamed Linear by class NAME. The shared layer must not import a
    family's quantised-Linear module to recognise one, and a ring never needs the
    type itself: each ring validates the tensors it is about to move while it
    collects them, and that is the boundary that matters."""
    return module.__class__.__name__ == name


# ---------------------------------------------------------------------------
# ConvRot int8 — rintic-13's ring (#73)
# ---------------------------------------------------------------------------

# Async H2D-only block streaming for the int8 ConvRot base — contributed by @rintic-13 (#73).
#
# The insight this is built on: the base is FROZEN during LoRA training, so the device-to-host
# half of every classic block-swap round trip writes back weights that cannot have changed —
# half the PCIe traffic was always waste. This offloader never copies device-to-host at all.
#
# How it works:
#
#   * Each swapped block's ConvRot tensors (`qdata` int8 + `wscale` f32 — 0.385 GB of the
#     block's 0.39 GB) are coalesced into ONE pinned, 256-aligned flat CPU buffer per block.
#     Everything else in a swapped block (norms, AdaLN, the LoRA adapters were never inside)
#     stays resident on GPU permanently.
#   * The GPU holds a small RING of identical flat buffers (2 slots). A dedicated copy stream
#     prefetches block N+ring while block N computes; events guard both directions (compute
#     waits for its block's copy; a slot is only overwritten after its previous owner's
#     compute has been recorded complete).
#   * Forward walks the ring forward; backward hooks prefetch in reverse. Under gradient
#     checkpointing the recompute calls `wait_for_block`, which self-heals if the slot has
#     rotated — blocks never physically move, so the non-reentrant-checkpoint early-stop that
#     shaped the classic swap's two-park-site design has nothing to skip here.
#
# Module attribute rebinding is what keeps a whole-model park safe: `_load` re-binds the
# PREVIOUS slot owner to its CPU view before overwriting the slot, so at any instant a module's
# `qdata`/`wscale` point either at its own CPU copy or at ring memory holding its own data —
# `dit.to("cpu")` therefore always copies the right bytes. After such a park the tensor handles
# this object caches ARE stale; `enable_block_swap` tears it down (`release()`) and builds a
# fresh one, and `prepare()` accepts sources on any device (its `copy_` pulls GPU-resident
# tensors into the pinned flats), which is what makes the rebuild correct.
#
# ConvRot-specific by design: it moves the two tensors a ConvRot Linear is made of. The NF4
# and HQQ rings below are separate classes, not variants of this one.

class Int8RingOffloader:
    """Streams a frozen base's int8 ConvRot tensors host→device through a ring buffer.

    `swap_from` is an int (stream the tail from that index) or an explicit iterable of
    block indices; either way the ring walks the streamed blocks by rank, so an
    arbitrary set prices and prefetches like a tail."""

    # The trainer's activation log reads these off whichever ring is live; the NF4 ring
    # defines both, and relying on getattr fallbacks here meant any future ring class
    # would silently report itself as int8 at 0.39 GB/block (audit, 25 Aug).
    kind = "int8"

    # The tensor create_ring_offloader reads a live card from (_ring_device).
    streamed_attr = "qdata"

    @property
    def staged_gb(self):
        return sum(x.numel() for x in self.cpu_flat.values()) / 1e9

    def __init__(self, blocks, swap_from, device: torch.device, ring_size: int = 2):
        self.blocks = blocks
        if isinstance(swap_from, int):
            self.swap_list = list(range(swap_from, len(blocks)))
        else:
            self.swap_list = sorted(int(b) for b in swap_from)
        self.device = device
        self.ring_size = max(1, int(ring_size))

        self.stream = torch.cuda.Stream(device=device)

        self.sources = {}                # block_idx -> [(module, attr, tensor), ...]
        self.cpu_flat = {}               # block_idx -> pinned flat uint8 buffer
        self.ring_flat = None            # [flat gpu buffer] * ring_size
        self.ring_views = None           # per-slot typed views into ring_flat
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done = {}              # block_idx -> event the compute stream must wait on
        self._layout = None              # (offsets, total_bytes), identical for every block
        # Page-locking every swapped block's CPU master wants n_swap x ~0.42 GB of pinned RAM
        # (31 blocks ≈ 13 GB on a 16 GB card's plan). Machines that can't lock that much get
        # "CUDA error: out of memory" out of cudaHostAlloc — host-side, before training ever
        # starts (field report: 16 GB 4090). Once one pin fails we stop trying and stage from
        # ordinary RAM: the async H2D copies quietly become synchronous — slower, not broken.
        self._pin_failed = False

        self._collect_sources()
        # Rank = walk order, taken from the blocks that actually HAVE sources: a block in
        # the requested set carrying no ConvRot Linear can never skew the arithmetic.
        self._ranked = [b for b in self.swap_list if b in self.sources]
        self._rank_of = {b: r for r, b in enumerate(self._ranked)}
        self.n_swap = len(self._ranked)
        if self.n_swap == 0:
            raise RuntimeError("Int8RingOffloader: no swapped ConvRot blocks found")
        # The NF4 / HQQ rings' guard (#175): when available RAM barely covers the stage, start
        # unpinned rather than asking the OS to page-lock ~n_swap x 0.42 GB from a nearly full
        # machine at every preview rebuild — on Windows ROCm that request failed with RAM at
        # 63.6 of 64 GB, and a HIP launch failure followed on the next host-to-device copy.
        try:
            import psutil
            _est = sum(t.numel() * t.element_size()
                       for _, _, t in self.sources[min(self.sources)]) * self.n_swap
            if psutil.virtual_memory().available < _est + max(4e9, 0.75 * _est):
                self._pin_failed = True
                logger.warning("[h2d] available RAM is tight for ~%.1f GB of pinned staging — "
                               "staging unpinned instead (copies synchronous, memory stays "
                               "pageable, steps a little slower).", _est / 1e9)
        except Exception:
            pass
        self.ring_size = min(self.ring_size, self.n_swap)
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size

        # Backward prefetch: as each swapped block's backward completes, start the H2D for
        # the block ring_size positions EARLIER (backward walks in reverse).
        self.remove_handles = []
        for i, block in enumerate(self.blocks):
            hook = self._create_backward_hook(i)
            if hook is not None:
                self.remove_handles.append(block.register_full_backward_hook(hook))

    # -- static weights -----------------------------------------------------------------------
    def move_static_weights_to_gpu(self):
        """Everything in a swapped block EXCEPT the streamed int8 tensors lives on GPU
        permanently — norms and AdaLN are ~1.7 MB a block, not worth a single PCIe trip."""
        for block_idx in self.swap_list:
            for module in self.blocks[block_idx].modules():
                # an int8 Linear's bias (a fine-tune may quantize the biased AdaLN) moves here too;
                # only its qdata/wscale ride the ring
                for param in module.parameters(recurse=False):
                    if param is not None:
                        param.data = param.data.to(self.device, non_blocking=True)
                for name, buf in module.named_buffers(recurse=False):
                    if buf is None or name in ("qdata", "wscale"):
                        continue
                    module._buffers[name] = buf.to(self.device, non_blocking=True)

    # -- source discovery ---------------------------------------------------------------------
    def _collect_sources(self):
        for block_idx in self.swap_list:
            entries = []
            for module in self.blocks[block_idx].modules():
                if not _is_type(module, "ConvRotInt8Linear"):
                    continue
                if not hasattr(module, "qdata") or not hasattr(module, "wscale"):
                    raise RuntimeError(
                        f"Block {block_idx}: ConvRotInt8Linear has no qdata/wscale")
                entries.append((module, "qdata", module.qdata))
                entries.append((module, "wscale", module.wscale))
            if entries:
                self.sources[block_idx] = entries

    # -- layout -------------------------------------------------------------------------------
    @staticmethod
    def _compute_layout(weights):
        """Byte offsets for each tensor in one flat buffer, 256-aligned so the typed views
        (int8 and f32 in the same flat) always start on a legal boundary."""
        align = 256
        offsets, total = [], 0
        for weight in weights:
            total = (total + align - 1) // align * align
            offsets.append(total)
            total += weight.numel() * weight.element_size()
        return offsets, total

    def _flat_views(self, flat, weights):
        offsets, _ = self._layout
        return [flat[offset: offset + w.numel() * w.element_size()]
                .view(w.dtype).view(w.shape)
                for offset, w in zip(offsets, weights)]

    # -- binding ------------------------------------------------------------------------------
    def _bind_cpu(self, block_idx):
        for module, attr, cpu_tensor in self.sources[block_idx]:
            setattr(module, attr, cpu_tensor)

    def _bind_gpu(self, block_idx, slot):
        for (module, attr, _), gpu_tensor in zip(self.sources[block_idx],
                                                 self.ring_views[slot]):
            setattr(module, attr, gpu_tensor)

    # -- load ---------------------------------------------------------------------------------
    def _ensure_cpu_flat(self, block_idx):
        """The block's pinned CPU master, built once. copy_ pulls from wherever the source
        tensors currently live (CPU after a fresh load, GPU after a whole-model unpark) —
        source-device-agnostic on purpose; it is what makes rebuild-after-restore correct."""
        entries = self.sources[block_idx]
        weights = [t for _, _, t in entries]
        if self._layout is None:
            self._layout = self._compute_layout(weights)
        if block_idx in self.cpu_flat:
            self._bind_cpu(block_idx)
            return
        flat = torch.empty(self._layout[1], dtype=torch.uint8, device="cpu")
        if not self._pin_failed:
            try:
                flat = flat.pin_memory(device=self.device)
            except Exception as e:
                self._pin_failed = True
                logger.warning(
                    "[h2d] could not page-lock the CPU staging buffers (%s: %s) — the OS "
                    "won't pin this much RAM. Continuing with ordinary (unpinned) staging: "
                    "H2D copies run synchronously, so steps are slower but the run works. "
                    "Freeing system RAM (or adding more) restores the fast path.",
                    type(e).__name__, e)
        cpu_views = self._flat_views(flat, weights)
        for (_, _, src), view in zip(entries, cpu_views):
            view.copy_(src)
        # The views become the canonical CPU tensors from here on.
        self.sources[block_idx] = [(m, a, v) for (m, a, _), v in zip(entries, cpu_views)]
        for module, attr, view in self.sources[block_idx]:
            setattr(module, attr, view)
        self.cpu_flat[block_idx] = flat

    def _ensure_ring(self):
        if self.ring_flat is not None:
            return
        self.ring_flat = [torch.empty(self._layout[1], dtype=torch.uint8, device=self.device)
                          for _ in range(self.ring_size)]
        template = [t for _, _, t in self.sources[min(self.sources)]]
        self.ring_views = [self._flat_views(flat, template) for flat in self.ring_flat]

    def _load(self, rank: int, slot: int):
        block_idx = self._ranked[rank]
        if self.loaded_block[slot] == block_idx:
            self._bind_gpu(block_idx, slot)
            return
        # The slot's previous owner goes back to its CPU view BEFORE the slot is overwritten —
        # the invariant that keeps a whole-model park copying the right bytes.
        previous = self.loaded_block[slot]
        if previous is not None:
            self._bind_cpu(previous)

        self._ensure_cpu_flat(block_idx)
        self._ensure_ring()

        gate = self.free_event[slot]
        with torch.cuda.stream(self.stream):
            if gate is not None:
                self.stream.wait_event(gate)          # never overwrite a slot still computing
            # async only from page-locked memory; an unpinned flat copies synchronously, as the
            # NF4 / HQQ rings do (a pageable non_blocking copy is not something to lean on under HIP)
            self.ring_flat[slot].copy_(self.cpu_flat[block_idx],
                                       non_blocking=self.cpu_flat[block_idx].is_pinned())
            done = self.stream.record_event()

        # The module points at ring memory immediately; actual compute waits on `done`
        # through wait_for_block().
        self._bind_gpu(block_idx, slot)
        self.loaded_block[slot] = block_idx
        self.copy_done[block_idx] = done

    # -- prepare ------------------------------------------------------------------------------
    def prepare(self):
        """Pin every block's CPU master, build the ring, preload the first ring_size blocks.
        Re-entrant: safe to call again after state was reset."""
        for block_idx in self.sources:
            self._ensure_cpu_flat(block_idx)
        self._ensure_ring()
        self.free_event = [None] * self.ring_size
        self.loaded_block = [None] * self.ring_size
        self.copy_done.clear()
        for rank in range(self.ring_size):
            self._load(rank, rank)
        event = self.stream.record_event()
        torch.cuda.current_stream().wait_event(event)

    # -- forward ------------------------------------------------------------------------------
    def wait_for_block(self, block_idx: int):
        """The compute stream holds until this block's bytes have landed. Self-healing: if
        the slot has rotated on (a checkpoint recompute arriving late), reload first."""
        rank = self._rank_of.get(block_idx)
        if rank is None:
            return
        slot = rank % self.ring_size
        if self.loaded_block[slot] != block_idx:
            self._load(rank, slot)
        event = self.copy_done.get(block_idx)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)

    def submit_move_blocks_forward(self, block_idx: int):
        """The block's forward is done: record its slot free and start the H2D for the block
        ring_size positions ahead — on the copy stream, overlapping the next computes."""
        rank = self._rank_of.get(block_idx)
        if rank is None:
            return
        slot = rank % self.ring_size
        self.free_event[slot] = torch.cuda.current_stream().record_event()
        next_rank = rank + self.ring_size
        if next_rank < self.n_swap:
            self._load(next_rank, next_rank % self.ring_size)

    # -- backward -----------------------------------------------------------------------------
    def _create_backward_hook(self, block_index):
        rank = self._rank_of.get(block_index)
        if rank is None:
            return None

        def backward_hook(_module, _grad_input, _grad_output):
            slot = rank % self.ring_size
            self.free_event[slot] = torch.cuda.current_stream().record_event()
            prev_rank = rank - self.ring_size
            if prev_rank >= 0:
                self._load(prev_rank, prev_rank % self.ring_size)
            return None

        return backward_hook

    # -- teardown -----------------------------------------------------------------------------
    def release(self):
        """Full teardown: copy stream drained, hooks removed, every module re-bound to its
        pinned CPU view, ring memory dropped. enable_block_swap calls this before building a
        fresh offloader after a whole-model park replaced the tensor storages this object
        caches — without it, hooks would accumulate one set per preview cycle."""
        try:
            self.stream.synchronize()
        except Exception:
            pass
        for handle in self.remove_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.remove_handles = []
        for block_idx in self.sources:
            self._bind_cpu(block_idx)
        self.loaded_block = [None] * self.ring_size
        self.copy_done.clear()
        self.ring_flat = None
        self.ring_views = None
        torch.cuda.empty_cache()

    def unbind_to_cpu(self):
        """Point every managed module back at its pinned CPU master, changing nothing else.

        park_dit_partial evicts CUDA buffers by resizing their storages to zero — correct
        for real weights, fatal for these bindings: after a forward, a swapped block's
        qdata/wscale still point at RING VIEWS, and every view of a slot shares ONE
        storage. Parking the first view resize_(0)s the whole slot, and the very next
        buffer copied from that storage dies with CUDA 'invalid argument' — a sticky
        context error that then kills the preview decode and the first training step
        (field: 24 GB card, auto plan swap 6, 56-frame clip preview at 4.9 GB free; run
        died at step 0/6900 in the rebuilt offloader's first ring copy). The swapped
        blocks' weights already live on CPU in the pinned flats, so re-binding lets the
        park's walk skip them exactly as its "already on CPU, skipped as not-cuda" rule
        assumes. Slot bookkeeping resets too, so a wait_for_block() that somehow runs
        before the next restore self-heals a reload instead of trusting stale bindings."""
        for block_idx in self.sources:
            self._bind_cpu(block_idx)
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()

    def __del__(self):
        try:
            for handle in getattr(self, "remove_handles", []):
                handle.remove()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# HQQ 4-bit — rintic-13's ring (#102)
# ---------------------------------------------------------------------------

# The four tensors an HQQ 4-bit Linear is made of; a block is bound to a ring slot by
# rebinding them by name, so the module's forward reads whichever storage is current.
_HQQ_NAMES = ("W_q", "scale", "zero", "qmeta")

# H2D-only streaming for a frozen HQQ 4-bit base — by rintic-13 (issue #102).
#
# The HQQ sibling of rintic-13's int8 ConvRot ring (#73) and @mabseyuk's NF4 ring: the packed
# 4-bit codes and their per-group scale/zero stay authoritative in CPU RAM; `ring_size` GPU
# slots are reused by every streamed block; the frozen base never writes back to the host.
# Slot buffers are allocated PER SLOT and reused — the first cut keyed them by
# (block_idx, slot) and grew a fresh GPU copy of every streamed block, a leak @mabseyuk caught
# in review; the per-slot layout here is rintic-13's fix.
#
# Each module contributes four tensors (W_q, scale, zero, qmeta — HQQ4bitLinear's buffers, see
# hqq4.py); binding a block to a slot rebinds all four by name, so the module's forward reads
# whichever storage it is currently bound to. FIZGIG_NO_NF4_H2D=1 is the kill-switch back to
# classic parking for both 4-bit rings.

class HQQRingOffloader:
    """Streams frozen blocks' HQQ tensors host-to-device through a ring.

    `swap_from` is an int (stream the tail from that index — the classic LoRA-mode swap) OR
    an explicit iterable of block indices, walked by RANK in ascending order exactly as the
    NF4 ring does."""

    kind = "hqq"

    # The tensor create_ring_offloader reads a live card from (_ring_device).
    streamed_attr = "W_q"

    def __init__(self, blocks, swap_from, device: torch.device, ring_size: int = 2):
        self.blocks = blocks
        if isinstance(swap_from, int):
            self.swap_list = list(range(swap_from, len(blocks)))
        else:
            self.swap_list = sorted(int(b) for b in swap_from)
        self.device = torch.device(device)
        self.ring_size = max(1, int(ring_size))
        self.stream = torch.cuda.Stream(device=self.device)
        self.specs = {}            # block_idx -> [HQQ4bitLinear, ...]
        self.cpu_data = {}         # block_idx -> [(W_q, scale, zero) on CPU, ...]
        self.gpu_data = None       # slot -> [(W_q, scale, zero) on GPU, ...]  (per SLOT)
        self.loaded_block = []
        self.free_event = []
        self.copy_done = {}
        self._pin_failed = False
        self.remove_handles = []

        self._collect_specs()
        self.n_swap = len(self.specs)
        if not self.n_swap:
            raise RuntimeError("HQQRingOffloader: no swapped HQQ4bitLinear blocks found")
        self._ranked = sorted(self.specs)
        self._rank_of = {b: r for r, b in enumerate(self._ranked)}
        # RAM-aware pinning, as the NF4 ring does it: the staged bytes must live in RAM
        # either way, but page-locking ~14 GB on a tight box starves Windows commit. When
        # available RAM barely covers the stage, start unpinned (copies synchronous) rather
        # than failing pin-by-pin.
        try:
            import psutil
            _est = sum(t.numel() * t.element_size()
                       for m in self.specs[min(self.specs)]
                       for t in self._tensors(m)) * self.n_swap
            if psutil.virtual_memory().available < _est + max(4e9, 0.75 * _est):
                self._pin_failed = True
                logger.warning("[hqq-h2d] available RAM is tight for ~%.1f GB of pinned "
                               "staging — staging unpinned instead (copies synchronous, "
                               "memory stays pageable).", _est / 1e9)
        except Exception:
            pass
        self.ring_size = min(self.ring_size, self.n_swap)
        self.gpu_data = [None] * self.ring_size
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        for i, block in enumerate(self.blocks):
            hook = self._create_backward_hook(i)
            if hook is not None:
                self.remove_handles.append(block.register_full_backward_hook(hook))

    def _collect_specs(self):
        for block_idx in self.swap_list:
            mods = []
            for module in self.blocks[block_idx].modules():
                if not _is_type(module, "HQQ4bitLinear"):
                    continue
                for n in _HQQ_NAMES:
                    t = getattr(module, n, None)
                    if not isinstance(t, torch.Tensor) or t.is_meta:
                        raise RuntimeError(f"Block {block_idx}: HQQ4bitLinear.{n} is not loaded")
                mods.append(module)
            if mods:
                self.specs[block_idx] = mods

    @staticmethod
    def _tensors(module):
        return tuple(getattr(module, n) for n in _HQQ_NAMES)

    @staticmethod
    def _bind_one(module, triple):
        for n, t in zip(_HQQ_NAMES, triple):
            setattr(module, n, t)           # registered buffer names → plain rebind

    def _copy_cpu_tensor(self, source):
        out = torch.empty_like(source, device="cpu")
        if not self._pin_failed:
            try:
                out = out.pin_memory()
            except Exception as exc:
                self._pin_failed = True
                logger.warning("[hqq-h2d] CPU pinning failed (%s: %s); copies will be "
                               "synchronous", type(exc).__name__, exc)
        out.copy_(source.detach())
        return out

    def _ensure_cpu_block(self, block_idx):
        if block_idx in self.cpu_data:
            return
        self.cpu_data[block_idx] = [tuple(self._copy_cpu_tensor(t) for t in self._tensors(m))
                                    for m in self.specs[block_idx]]

    def _ensure_ring_slot(self, slot, block_idx):
        if self.gpu_data[slot] is not None:
            return
        # Every streamed block has the same module layout (all H3 blocks are identical),
        # so a slot shaped from any one block serves them all.
        self.gpu_data[slot] = [tuple(torch.empty_like(t, device=self.device) for t in triple)
                               for triple in self.cpu_data[block_idx]]

    def _bind_cpu(self, block_idx):
        for module, triple in zip(self.specs[block_idx], self.cpu_data[block_idx]):
            self._bind_one(module, triple)

    def _bind_slot(self, block_idx, slot):
        for module, triple in zip(self.specs[block_idx], self.gpu_data[slot]):
            self._bind_one(module, triple)

    def move_static_weights_to_gpu(self):
        """Keep biases, norms, AdaLN and LoRA-side tensors resident; stream HQQ only."""
        for block_idx in self.swap_list:
            for module in self.blocks[block_idx].modules():
                if _is_type(module, "HQQ4bitLinear"):
                    if module.bias is not None:
                        module.bias.data = module.bias.data.to(self.device, non_blocking=True)
                    continue
                for param in module.parameters(recurse=False):
                    if param is not None:
                        param.data = param.data.to(self.device, non_blocking=True)
                for name, buf in module.named_buffers(recurse=False):
                    if buf is not None:
                        module._buffers[name] = buf.to(self.device, non_blocking=True)

    def _load(self, rank, slot):
        block_idx = self._ranked[rank]
        if self.loaded_block[slot] == block_idx:
            self._bind_slot(block_idx, slot)
            return
        previous = self.loaded_block[slot]
        if previous is not None:
            self._ensure_cpu_block(previous)
            self._bind_cpu(previous)        # evicted block points at its CPU masters again
        self._ensure_cpu_block(block_idx)
        self._ensure_ring_slot(slot, block_idx)
        gate = self.free_event[slot]
        with torch.cuda.stream(self.stream):
            if gate is not None:
                self.stream.wait_event(gate)
            for src, dst in zip(self.cpu_data[block_idx], self.gpu_data[slot]):
                for cpu_t, gpu_t in zip(src, dst):
                    gpu_t.copy_(cpu_t, non_blocking=not self._pin_failed)
            done = self.stream.record_event()
        self._bind_slot(block_idx, slot)
        self.loaded_block[slot] = block_idx
        self.copy_done[block_idx] = done

    def prepare(self):
        for block_idx in self.specs:
            self._ensure_cpu_block(block_idx)
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()
        for rank in range(self.ring_size):
            self._load(rank, rank)
        torch.cuda.current_stream().wait_event(self.stream.record_event())

    def wait_for_block(self, block_idx):
        if block_idx not in self.specs:
            return
        rank = self._rank_of[block_idx]
        slot = rank % self.ring_size
        if self.loaded_block[slot] != block_idx:
            self._load(rank, slot)
        event = self.copy_done.get(block_idx)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)

    def submit_move_blocks_forward(self, block_idx):
        if block_idx not in self.specs:
            return
        rank = self._rank_of[block_idx]
        slot = rank % self.ring_size
        self.free_event[slot] = torch.cuda.current_stream().record_event()
        next_rank = rank + self.ring_size
        if next_rank < self.n_swap:
            self._load(next_rank, next_rank % self.ring_size)

    def _create_backward_hook(self, block_idx):
        if block_idx not in self.specs:
            return None
        rank = self._rank_of[block_idx]

        def hook(_module, _grad_input, _grad_output):
            slot = rank % self.ring_size
            self.free_event[slot] = torch.cuda.current_stream().record_event()
            previous = rank - self.ring_size
            if previous >= 0:
                self._load(previous, previous % self.ring_size)
            return None
        return hook

    @property
    def staged_gb(self):
        return sum(t.numel() * t.element_size()
                   for triples in self.cpu_data.values()
                   for triple in triples for t in triple) / 1e9

    def unbind_to_cpu(self):
        for block_idx in self.specs:
            if block_idx in self.cpu_data:     # guarded: a park against a half-built ring
                self._bind_cpu(block_idx)
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()

    def release(self):
        try:
            self.stream.synchronize()
        except Exception:
            pass
        for handle in self.remove_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.remove_handles = []
        self.unbind_to_cpu()
        if self.gpu_data is not None:
            self.gpu_data = [None] * self.ring_size
        torch.cuda.empty_cache()

    def __del__(self):
        for handle in getattr(self, "remove_handles", []):
            try:
                handle.remove()
            except Exception:
                pass

# ---------------------------------------------------------------------------
# bnb NF4 — @mabseyuk's ring
# ---------------------------------------------------------------------------

# H2D-only streaming for a frozen NF4 base — by @mabseyuk.
#
# The NF4 sibling of rintic-13's int8 ring (#73): the packed bitsandbytes weight and its
# QuantState tensors remain authoritative in CPU RAM; two flat GPU ring slots are reused by
# every streamed block; the frozen base never writes weights back to the host. This is what
# retires the classic two-way parking swap for NF4 bases — the tier 12 GB cards land on —
# measured on a 5070: 12-14 s/step under parking became ~1 s/step streamed, 2,800 steps in
# 48 minutes, with the resulting LoRA validated in ComfyUI.
#
# There is no opt-in — like every VRAM decision, the planner owns it, and
# FIZGIG_NO_NF4_H2D=1 is the kill-switch back to classic parking.

def _state_tensors(state):
    out = [state.absmax, state.code]
    if state.nested:
        out.extend([state.offset, state.state2.absmax, state.state2.code])
    return out


def _state_from_views(source, views):
    from bitsandbytes.functional import QuantState  # lazy: a check imports this module on a machine without bitsandbytes
    it = iter(views)
    absmax, code = next(it), next(it)
    if source.nested:
        offset, nested_absmax, nested_code = next(it), next(it), next(it)
        state2 = QuantState(absmax=nested_absmax, shape=source.state2.shape,
                            code=nested_code, dtype=source.state2.dtype,
                            blocksize=source.state2.blocksize,
                            quant_type=source.state2.quant_type)
    else:
        offset = state2 = None
    return QuantState(absmax=absmax, shape=source.shape, code=code, dtype=source.dtype,
                      blocksize=source.blocksize, quant_type=source.quant_type,
                      offset=offset, state2=state2)


def _wrapped_weight(module, packed, state):
    from bitsandbytes.nn import Params4bit  # lazy: a check imports this module on a machine without bitsandbytes
    p = Params4bit(packed, requires_grad=False, quant_state=state,
                   blocksize=state.blocksize, compress_statistics=state.nested,
                   quant_type=state.quant_type, quant_storage=packed.dtype,
                   module=module, bnb_quantized=True)
    module.quant_state = state
    return p


def bind_block_packed_to(block, device):
    from bitsandbytes.nn import Linear4bit  # lazy: a check imports this module on a machine without bitsandbytes
    """Move one block's packed NF4 weights (+ quant-state tensors) to `device` WITHOUT
    the bnb re-quantize trap: Params4bit re-quantizes on a cpu->cuda move, so an
    already-packed weight .to(cuda) turns into garbage. The raw byte tensors are copied
    and re-wrapped instead. Non-quantized params and buffers move normally. Used by the
    rotation fine-tune when a previously-streamed block becomes resident."""
    dev = torch.device(device)
    for module in block.modules():
        if isinstance(module, Linear4bit):
            weight = module.weight
            state = (getattr(weight, "quant_state", None)
                     or getattr(module, "quant_state", None))
            if state is not None:
                packed = weight.data.to(dev)
                views = [t.to(dev) for t in _state_tensors(state)]
                module.weight = _wrapped_weight(module, packed,
                                                _state_from_views(state, views))
            if module.bias is not None:
                module.bias.data = module.bias.data.to(dev)
            continue
        for param in module.parameters(recurse=False):
            if param is not None:
                param.data = param.data.to(dev)
        for name, buf in module.named_buffers(recurse=False):
            if buf is not None:
                module._buffers[name] = buf.to(dev)


class NF4RingOffloader:
    """Streams frozen blocks' packed NF4 tensors host-to-device through a ring.

    `swap_from` is an int (stream the tail from that index — the classic LoRA-mode swap)
    OR an explicit iterable of block indices (an arbitrary streamed set — the rotation
    fine-tune's frozen out-of-window blocks, which form a head+tail around the active
    depth chunk). The forward visits streamed blocks in ascending order either way, so
    the ring walks by RANK — a block's position in the sorted streamed list — and the
    tail case is just the special ranking where rank == block_idx - swap_from."""

    kind = "nf4"

    # Nothing live to read a card off: the streamed weights ARE the packed bytes, and
    # they live in host RAM by design, so _ring_device falls back to the resident head.
    streamed_attr = None

    def __init__(self, blocks, swap_from, device: torch.device, ring_size: int = 2):
        self.blocks = blocks
        if isinstance(swap_from, int):
            self.swap_list = list(range(swap_from, len(blocks)))
        else:
            self.swap_list = sorted(int(b) for b in swap_from)
        self.device = torch.device(device)
        self.ring_size = max(1, int(ring_size))
        self.stream = torch.cuda.Stream(device=self.device)
        self.specs = {}
        self.cpu_flat = {}
        self.cpu_bindings = {}
        self.gpu_bindings = {}
        self.ring_flat = None
        self.ring_views = None
        self.loaded_block = []
        self.free_event = []
        self.copy_done = {}
        self._layout = None
        self._pin_failed = False
        self.remove_handles = []

        self._collect_specs()
        self.n_swap = len(self.specs)
        if not self.n_swap:
            raise RuntimeError("NF4RingOffloader: no swapped 4-bit blocks found")
        # Rank = walk order. Built from the blocks that actually HAVE specs, so a block
        # with no Linear4bit in the requested set can never skew the arithmetic.
        self._ranked = sorted(self.specs)
        self._rank_of = {b: r for r, b in enumerate(self._ranked)}
        # RAM-aware pinning (audit, 25 Aug): the staged bytes must live in RAM whether
        # they ring-stream or classic-park — but they don't have to be PAGE-LOCKED. On
        # a bf16-checkpoint plan (adaln streams too, ~333 MB/block, up to ~13 GB at the
        # 40-block cap) pinning that much on a tight box starves Windows commit. When
        # available RAM barely covers the staging, start unpinned instead of failing
        # pin-by-pin: copies go synchronous, everything stays pageable, the run lives.
        try:
            import psutil
            _est = sum(t.numel() * t.element_size()
                       for t in self._source_tensors(min(self.specs))) * self.n_swap
            # Margin scales with the stage (review 6): a flat +10 GB disarmed pinning
            # for a ~1.6 GB NF4 stage on any box under ~11.6 GB available, where
            # page-locking that little is trivially safe — and the ring's prefetch
            # overlap (its whole point) was silently lost. 0.75x + 4 GB floor keeps
            # ~23 GB at the 13 GB bf16 cap this guard was written for.
            if psutil.virtual_memory().available < _est + max(4e9, 0.75 * _est):
                self._pin_failed = True
                logger.warning("[nf4-h2d] available RAM is tight for ~%.1f GB of "
                               "pinned staging — staging unpinned instead (copies "
                               "synchronous, memory stays pageable).", _est / 1e9)
        except Exception:
            pass
        self.ring_size = min(self.ring_size, self.n_swap)
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        for i, block in enumerate(self.blocks):
            hook = self._create_backward_hook(i)
            if hook is not None:
                self.remove_handles.append(block.register_full_backward_hook(hook))

    def _collect_specs(self):
        from bitsandbytes.nn import Linear4bit  # lazy: a check imports this module on a machine without bitsandbytes
        for block_idx in self.swap_list:
            block_specs = []
            for module in self.blocks[block_idx].modules():
                if not isinstance(module, Linear4bit):
                    continue
                weight = module.weight
                state = getattr(weight, "quant_state", None) or getattr(module, "quant_state", None)
                if state is None or not getattr(weight, "bnb_quantized", False):
                    raise RuntimeError(f"Block {block_idx}: Linear4bit is not quantized")
                block_specs.append((module, state, 1 + len(_state_tensors(state))))
            if block_specs:
                self.specs[block_idx] = block_specs

    @staticmethod
    def _compute_layout(tensors):
        offsets, total, align = [], 0, 256
        for tensor in tensors:
            total = (total + align - 1) // align * align
            offsets.append(total)
            total += tensor.numel() * tensor.element_size()
        return offsets, total

    def _flat_views(self, flat, tensors):
        offsets, _ = self._layout
        return [flat[o:o + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
                for o, t in zip(offsets, tensors)]

    def _source_tensors(self, block_idx):
        out = []
        for module, state, _ in self.specs[block_idx]:
            out.append(module.weight.data)
            out.extend(_state_tensors(state))
        return out

    def _make_bindings(self, block_idx, views):
        bindings, pos = [], 0
        for module, source_state, count in self.specs[block_idx]:
            packed = views[pos]
            state = _state_from_views(source_state, views[pos + 1:pos + count])
            bindings.append((module, _wrapped_weight(module, packed, state)))
            pos += count
        return bindings

    @staticmethod
    def _bind(bindings):
        for module, weight in bindings:
            module.weight = weight
            module.quant_state = weight.quant_state

    def move_static_weights_to_gpu(self):
        """Keep biases, norms, AdaLN and LoRA-side tensors resident; stream NF4 only."""
        from bitsandbytes.nn import Linear4bit  # lazy: a check imports this module on a machine without bitsandbytes
        for block_idx in self.swap_list:
            for module in self.blocks[block_idx].modules():
                if isinstance(module, Linear4bit):
                    if module.bias is not None:
                        module.bias.data = module.bias.data.to(self.device, non_blocking=True)
                    continue
                for param in module.parameters(recurse=False):
                    if param is not None:
                        param.data = param.data.to(self.device, non_blocking=True)
                for name, buf in module.named_buffers(recurse=False):
                    if buf is not None:
                        module._buffers[name] = buf.to(self.device, non_blocking=True)

    def _ensure_cpu_flat(self, block_idx):
        if block_idx in self.cpu_flat:
            self._bind(self.cpu_bindings[block_idx])
            return
        tensors = self._source_tensors(block_idx)
        layout = self._compute_layout(tensors)
        if self._layout is None:
            self._layout = layout
        elif layout[1] != self._layout[1] or layout[0] != self._layout[0]:
            raise RuntimeError(f"Block {block_idx}: NF4 layout differs from the ring template")
        flat = torch.empty(self._layout[1], dtype=torch.uint8, device="cpu")
        if not self._pin_failed:
            try:
                flat = flat.pin_memory()
            except Exception as exc:
                self._pin_failed = True
                logger.warning("[nf4-h2d] CPU pinning failed (%s: %s); copies will be "
                               "synchronous", type(exc).__name__, exc)
        views = self._flat_views(flat, tensors)
        for view, source in zip(views, tensors):
            view.copy_(source)
        bindings = self._make_bindings(block_idx, views)
        self.cpu_flat[block_idx] = flat
        self.cpu_bindings[block_idx] = bindings
        self._bind(bindings)

    def _ensure_ring(self):
        if self.ring_flat is not None:
            return
        template = self._source_tensors(min(self.specs))
        self.ring_flat = [torch.empty(self._layout[1], dtype=torch.uint8,
                                      device=self.device) for _ in range(self.ring_size)]
        self.ring_views = [self._flat_views(flat, template) for flat in self.ring_flat]

    def _bindings_for_slot(self, block_idx, slot):
        key = (block_idx, slot)
        if key not in self.gpu_bindings:
            self.gpu_bindings[key] = self._make_bindings(block_idx, self.ring_views[slot])
        return self.gpu_bindings[key]

    def _load(self, rank, slot):
        block_idx = self._ranked[rank]
        if self.loaded_block[slot] == block_idx:
            self._bind(self._bindings_for_slot(block_idx, slot))
            return
        previous = self.loaded_block[slot]
        if previous is not None:
            self._bind(self.cpu_bindings[previous])
        self._ensure_cpu_flat(block_idx)
        self._ensure_ring()
        gate = self.free_event[slot]
        with torch.cuda.stream(self.stream):
            if gate is not None:
                self.stream.wait_event(gate)
            self.ring_flat[slot].copy_(self.cpu_flat[block_idx],
                                       non_blocking=not self._pin_failed)
            done = self.stream.record_event()
        self._bind(self._bindings_for_slot(block_idx, slot))
        self.loaded_block[slot] = block_idx
        self.copy_done[block_idx] = done

    def prepare(self):
        for block_idx in self.specs:
            self._ensure_cpu_flat(block_idx)
        self._ensure_ring()
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()
        for rank in range(self.ring_size):
            self._load(rank, rank)
        torch.cuda.current_stream().wait_event(self.stream.record_event())

    def wait_for_block(self, block_idx):
        if block_idx not in self.specs:
            return
        rank = self._rank_of[block_idx]
        slot = rank % self.ring_size
        if self.loaded_block[slot] != block_idx:
            self._load(rank, slot)
        event = self.copy_done.get(block_idx)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)

    def submit_move_blocks_forward(self, block_idx):
        if block_idx not in self.specs:
            return
        rank = self._rank_of[block_idx]
        slot = rank % self.ring_size
        self.free_event[slot] = torch.cuda.current_stream().record_event()
        next_rank = rank + self.ring_size
        if next_rank < self.n_swap:
            self._load(next_rank, next_rank % self.ring_size)

    def _create_backward_hook(self, block_idx):
        if block_idx not in self.specs:
            return None
        rank = self._rank_of[block_idx]

        def hook(_module, _grad_input, _grad_output):
            slot = rank % self.ring_size
            self.free_event[slot] = torch.cuda.current_stream().record_event()
            previous = rank - self.ring_size
            if previous >= 0:
                self._load(previous, previous % self.ring_size)
            return None
        return hook

    @property
    def staged_gb(self):
        return sum(x.numel() for x in self.cpu_flat.values()) / 1e9

    def unbind_to_cpu(self):
        for block_idx in self.specs:
            # Guarded like release(): a park against a partially-prepared offloader
            # (construction failed mid-way) must not KeyError (review, 25 Aug).
            if block_idx in self.cpu_bindings:
                self._bind(self.cpu_bindings[block_idx])
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()

    def release(self):
        try:
            self.stream.synchronize()
        except Exception:
            pass
        for handle in self.remove_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.remove_handles = []
        for block_idx in self.specs:
            if block_idx in self.cpu_bindings:
                self._bind(self.cpu_bindings[block_idx])
        self.gpu_bindings.clear()
        self.ring_flat = self.ring_views = None
        # Reset the slot state too (the int8 twin does): stale loaded_block entries let
        # a post-release wait_for_block take the fast path and return with CPU-bound
        # weights — a silent device mismatch instead of a reload (review, 25 Aug).
        self.loaded_block = [None] * self.ring_size
        self.free_event = [None] * self.ring_size
        self.copy_done.clear()
        torch.cuda.empty_cache()

    def __del__(self):
        # Belt-and-braces mirror of the int8 twin: if an owner drops the object without
        # release(), at least the backward hooks come off the modules.
        for handle in getattr(self, "remove_handles", []):
            try:
                handle.remove()
            except Exception:
                pass

# ---------------------------------------------------------------------------
# Picking a ring
# ---------------------------------------------------------------------------

# Module class name → the ring that can stream it. Insertion order IS the dispatch
# order, and it is the order enable_block_swap used while this lived in the family:
# ConvRot int8, then bnb NF4, then HQQ.
_RING_BY_MODULE = {
    "ConvRotInt8Linear": Int8RingOffloader,
    "Linear4bit": NF4RingOffloader,
    "HQQ4bitLinear": HQQRingOffloader,
}


def register_ring_offloader(module_type, ring_cls):
    """Teach the shared layer a quantised base it has never seen: the class NAME the
    family's frozen Linears carry, and the ring that can stream them. One line in the
    family and create_ring_offloader dispatches to it exactly as it does to the three
    built-in rings. Re-registering a name replaces it, so a family may point one at
    its own subclass."""
    _RING_BY_MODULE[module_type] = ring_cls


def _ring_device(ring_cls, module_type, blocks):
    """The card the ring's slots and copy stream belong on. A ring's own tensors are
    the authority — an int8 ConvRot's qdata, an HQQ module's W_q. Where the streamed
    A ring declaring no `streamed_attr` — the packed 4-bit ones, or a registered ring
    that doesn't need that scan — is read through the first block holding a CUDA
    parameter instead. Neither route assumes device 0: a multi-card box puts the model
    wherever the loader put it, and the ring has to follow it there."""
    attr = getattr(ring_cls, "streamed_attr", None)
    if attr is not None:
        for block in blocks:
            for module in block.modules():
                if _is_type(module, module_type):
                    tensor = getattr(module, attr, None)
                    if tensor is not None and tensor.is_cuda:
                        return tensor.device
        return torch.device("cuda")
    for block in blocks:
        for param in block.parameters():
            if param.is_cuda:
                return param.device
    return torch.device("cuda")


def create_ring_offloader(blocks, swap_from, *, device=None, ring_size=2):
    """Build the ring streamer for a frozen quantised base, chosen by the MODULE TYPE
    of its Linears against _RING_BY_MODULE above — ConvRot int8, bnb NF4 and HQQ 4-bit
    built in, anything else through register_ring_offloader.

    `swap_from` is an int (stream the tail from that index — the classic LoRA-mode
    swap) or an explicit iterable of block indices (an arbitrary streamed set — the
    rotation fine-tune's frozen out-of-window blocks). `device=None` reads the card
    off the model; see _ring_device.

    Dispatch is by type, never by residency: after a whole-model park every tensor is
    on the CPU, and a bare re-entry must still find the ring class it left. Raises
    RuntimeError when no streamed block carries a ring-streamable module — the caller
    decides whether that means classic parking, which is what MiniMax H3 does."""
    is_tail = isinstance(swap_from, int)
    streamed = (list(range(swap_from, len(blocks))) if is_tail
                else sorted(int(b) for b in swap_from))
    seen = {module.__class__.__name__ for i in streamed for module in blocks[i].modules()}
    for module_type, ring_cls in _RING_BY_MODULE.items():
        if module_type in seen:
            # The ring gets the materialised list, not the caller's object: the scan
            # above has already drained a one-shot iterator, and a ring built from what
            # is left streams nothing and raises "no swapped blocks found" — a
            # construction failure the caller writes off as an unusable base.
            return ring_cls(blocks, swap_from if is_tail else streamed,
                            device=device or _ring_device(ring_cls, module_type, blocks),
                            ring_size=ring_size)
    shown = sorted(seen)
    raise RuntimeError(f"no ring-streamable modules in the streamed blocks "
                       f"(saw {shown[:6]}{'...' if len(shown) > 6 else ''})")
