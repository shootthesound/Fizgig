"""Bit-exact lossless BF16 weight compression for H2D block streaming.

Every BF16 value is 16 bits: [sign (1) | exponent (8) | mantissa (7)].
In dense neural-network weights, the 8-bit exponent has ~2.7-3.0 bits of entropy
and a single contiguous 15-exponent window [e_base .. e_base + 14] covers >99.9%
of all Krea 2 BF16 block weights.

Encoding packs an entire flat BF16 block (N even elements = 2N bytes) into ONE
contiguous byte buffer (enabling a single async H2D DMA straight into
`ring_flat[slot]`), organized in cache-friendly 1024-element tiles:
  - tiles   : n_tiles * 1536 bytes, where each 1024-element tile stores:
                [1024B sm | 512B exp4] (512B-aligned; 128B coalesced loads)
              sm   = bit 7 sign | bits 6..0 mantissa (incompressible 8 bits)
              exp4 = two 4-bit codes per byte:
                     0..14 -> exp = code + e_base (integer add, zero LUT)
                     15    -> escaped element (patched verbatim below)
  - rem     : optional tail (<1024 elements) as [rem_sm | rem_exp4]
  - esc_idx : int32[E] — element indices of escaped weights (~0.03%-0.09%)
  - esc_val : int16[E] — verbatim raw 16-bit BF16 bits for each escaped weight

Unpacking runs in-place inside `ring_flat[slot]` on the compute stream right after
H2D DMA completes (decoupling PCIe Copy Engine 100% from SM execution):
  1. Rescue tiny trailing metadata (`rem + esc`, ~1.5 MiB for Krea 2) into scratch.
  2. Right-to-left disjoint tiled waves unpack `[lo .. hi)` -> `[2048*lo .. 2048*hi)`
     via a 128-bit coalesced Triton kernel (`4*lo >= 3*hi` guarantees zero overlap),
     eliminating the 208 MiB `exp4` D2D copy and shrinking scratch from 222 -> ~18 MiB.
  3. Copy the remaining small tile prefix (`<= 16 MiB`) into scratch and unpack it.
  4. Unpack any `<1024`-element remainder and patch all escaped weights bit-exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


TILE_LANES = 128                  # 128 lanes * 8 elems/lane = 1024 BF16 elements per tile
TILE_ELEMS = TILE_LANES * 8       # 1024 elements
TILE_IN_BYTES = TILE_LANES * 12   # 1536 bytes: [1024B sm | 512B exp4]
TILE_OUT_BYTES = TILE_ELEMS * 2   # 2048 bytes: 1024 BF16 outputs

_PACK_SLICE_ELEMS = 16_777_216    # 16384 tiles = 32 MiB BF16 per sub-slice (keeps setup VRAM <160 MiB)
_TAIL_BUDGET_BYTES = 16 * 1024 * 1024  # <= 16 MiB scratch for the final prefix tiles


if _HAS_TRITON:
    @triton.jit
    def _sm_copy_i64_kernel(src_ptr, dst_ptr, n_i64, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_i64
        vals = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, vals, mask=mask)


def sm_copy_u8(dst_u8: torch.Tensor, src_u8: torch.Tensor) -> None:
    """Copy a contiguous 1D uint8 CUDA tensor using compute SMs instead of ``cudaMemcpyAsync(DtoD)``.

    On NVIDIA GeForce GPUs (e.g. RTX 4080), contiguous ``Tensor.copy_()`` dispatches to the shared
    hardware Copy Engine and stalls behind in-flight PCIe H2D/D2H transfers. Launching a tiny
    64-bit vectorized Triton kernel keeps compute-stream staging 100% off the Copy Engine.
    """
    n = int(src_u8.numel())
    if n <= 0:
        return
    if _HAS_TRITON and _is_real_cuda_tensor(dst_u8) and _is_real_cuda_tensor(src_u8):
        n8 = n // 8
        if n8 > 0 and (dst_u8.data_ptr() % 8 == 0) and (src_u8.data_ptr() % 8 == 0):
            block = 1024
            _sm_copy_i64_kernel[(triton.cdiv(n8, block),)](
                src_u8[: n8 * 8].view(torch.int64),
                dst_u8[: n8 * 8].view(torch.int64),
                n8,
                BLOCK=block,
                num_warps=8,
            )
            rem = n - n8 * 8
            if rem > 0:
                dst_u8[n8 * 8 : n].copy_(src_u8[n8 * 8 : n])
            return
    dst_u8.copy_(src_u8)


def triton_unpack_available() -> bool:
    return _HAS_TRITON


def _is_real_cuda_tensor(t: torch.Tensor) -> bool:
    """True only for genuine CUDA storage (False for CPU and checks/simgpu.py simulated GPU tensors)."""
    return bool(t.is_cuda and t.untyped_storage().device.type == "cuda")


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _tail_limit_tiles(n_tiles: int) -> int:
    """Tile count at which right-to-left 3/4-waves stop and the small prefix is copied to scratch."""
    if n_tiles <= 0:
        return 0
    # Guarantee tail >= 4 (when n_tiles >= 4) so (3 * hi + 3) // 4 < hi strictly decreases every wave.
    return min(n_tiles, max(4, _TAIL_BUDGET_BYTES // TILE_IN_BYTES))


@dataclass
class CompressedBlock:
    """Single contiguous tiled compressed buffer for one streaming transformer block."""

    packed: torch.Tensor      # 1D contiguous uint8 (pinned or pageable CPU)
    raw_nbytes: int           # uncompressed flat byte length (2 * n_elems, multiple of 4)
    n_elems: int              # number of BF16 elements (even, >= 2)
    e_base: int               # base exponent of contiguous 15-code window [e_base .. e_base + 14]
    n_tiles: int              # number of full 1024-element tiles (n_elems // TILE_ELEMS)
    rem_elems: int            # trailing elements < TILE_ELEMS (even)
    off_rem_exp4: int         # byte offset of rem_exp4 in packed (when rem_elems > 0)
    off_idx: int              # byte offset of esc_idx (int32[n_esc]) in packed
    off_val: int              # byte offset of esc_val (int16[n_esc]) in packed
    n_esc: int                # number of escaped BF16 elements

    @property
    def compressed_nbytes(self) -> int:
        return int(self.packed.numel())

    @property
    def tiled_nbytes(self) -> int:
        return self.n_tiles * TILE_IN_BYTES

    @property
    def meta_nbytes(self) -> int:
        return self.compressed_nbytes - self.tiled_nbytes

    @property
    def scratch_nbytes(self) -> int:
        tail_bytes = _tail_limit_tiles(self.n_tiles) * TILE_IN_BYTES
        return _align16(self.meta_nbytes) + _align16(tail_bytes)


if _HAS_TRITON:

    @triton.jit
    def _unpack_bf16_4bit_tiled_kernel(
        buf_i64_ptr,              # int64 view of ring_flat[: n_tiles * TILE_OUT_BYTES]
        buf_i32_ptr,              # int32 view of ring_flat[: n_tiles * TILE_OUT_BYTES]
        sc_i64_ptr,               # int64 view of tail scratch (used when src_is_scratch=True)
        sc_i32_ptr,               # int32 view of tail scratch (used when src_is_scratch=True)
        e_base,                   # runtime int32: base exponent (compiles once for all blocks)
        lo_tile,                  # int32: first tile index in this wave
        n_tiles,                  # int32: number of tiles in this wave
        LANES: tl.constexpr,      # TILE_ELEMS // 8 (= 128)
        src_is_scratch: tl.constexpr,
    ):
        tid = tl.program_id(0)
        if tid >= n_tiles:
            return
        tile_idx = (lo_tile + tid).to(tl.int64)
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES)
        eb = e_base.to(tl.uint32)

        # Packed tile layout: [LANES * 8B sm | LANES * 4B exp4] = LANES * 12 bytes
        # In int64 units: (3 * LANES) // 2; in int32 units: 3 * LANES
        sm_stride_i64: tl.constexpr = (3 * LANES) // 2
        ep_stride_i32: tl.constexpr = 3 * LANES
        ep_off_i32: tl.constexpr = 2 * LANES

        if src_is_scratch:
            tid64 = tid.to(tl.int64)
            sm8 = tl.load(sc_i64_ptr + tid64 * sm_stride_i64 + lane, eviction_policy="evict_first").to(tl.uint64)
            ep8 = tl.load(
                sc_i32_ptr + tid64 * ep_stride_i32 + ep_off_i32 + lane, eviction_policy="evict_first"
            ).to(tl.uint32)
        else:
            sm8 = tl.load(buf_i64_ptr + tile_idx * sm_stride_i64 + lane, eviction_policy="evict_first").to(tl.uint64)
            ep8 = tl.load(
                buf_i32_ptr + tile_idx * ep_stride_i32 + ep_off_i32 + lane, eviction_policy="evict_first"
            ).to(tl.uint32)

        sm_lo = (sm8 & 0xFFFFFFFF).to(tl.uint32)
        sm_hi = (sm8 >> 32).to(tl.uint32)

        s0 = sm_lo & 0xFF
        s1 = (sm_lo >> 8) & 0xFF
        s2 = (sm_lo >> 16) & 0xFF
        s3 = (sm_lo >> 24) & 0xFF
        e0 = (ep8 & 0x0F) + eb
        e1 = ((ep8 >> 4) & 0x0F) + eb
        e2 = ((ep8 >> 8) & 0x0F) + eb
        e3 = ((ep8 >> 12) & 0x0F) + eb
        b0 = ((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F)
        b1 = ((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F)
        b2 = ((s2 & 0x80) << 8) | (e2 << 7) | (s2 & 0x7F)
        b3 = ((s3 & 0x80) << 8) | (e3 << 7) | (s3 & 0x7F)
        o0 = (
            b0.to(tl.uint64)
            | (b1.to(tl.uint64) << 16)
            | (b2.to(tl.uint64) << 32)
            | (b3.to(tl.uint64) << 48)
        ).to(tl.int64)

        s4 = sm_hi & 0xFF
        s5 = (sm_hi >> 8) & 0xFF
        s6 = (sm_hi >> 16) & 0xFF
        s7 = (sm_hi >> 24) & 0xFF
        e4 = ((ep8 >> 16) & 0x0F) + eb
        e5 = ((ep8 >> 20) & 0x0F) + eb
        e6 = ((ep8 >> 24) & 0x0F) + eb
        e7 = ((ep8 >> 28) & 0x0F) + eb
        b4 = ((s4 & 0x80) << 8) | (e4 << 7) | (s4 & 0x7F)
        b5 = ((s5 & 0x80) << 8) | (e5 << 7) | (s5 & 0x7F)
        b6 = ((s6 & 0x80) << 8) | (e6 << 7) | (s6 & 0x7F)
        b7 = ((s7 & 0x80) << 8) | (e7 << 7) | (s7 & 0x7F)
        o1 = (
            b4.to(tl.uint64)
            | (b5.to(tl.uint64) << 16)
            | (b6.to(tl.uint64) << 32)
            | (b7.to(tl.uint64) << 48)
        ).to(tl.int64)

        out_pair = tl.interleave(o0, o1)
        lane2 = tl.arange(0, 2 * LANES)
        lane2 = tl.max_contiguous(tl.multiple_of(lane2, 2 * LANES), 2 * LANES)
        tl.store(buf_i64_ptr + tile_idx * (2 * LANES) + lane2, out_pair, eviction_policy="evict_first")

    @triton.jit
    def _patch_escapes_kernel(
        out_i16_ptr,      # int16[N]: BF16 output viewed as int16
        esc_idx_ptr,      # int32[n_esc]
        esc_val_ptr,      # int16[n_esc]
        n_esc,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_esc
        idx = tl.load(esc_idx_ptr + offs, mask=mask, other=0)
        val = tl.load(esc_val_ptr + offs, mask=mask, other=0)
        tl.store(out_i16_ptr + idx, val, mask=mask)


@torch.no_grad()
def find_optimal_ebase(flat_u8: torch.Tensor, slice_elems: int = _PACK_SLICE_ELEMS) -> tuple[int, float]:
    """Find contiguous 15-exponent window [e_base .. e_base + 14] covering the most BF16 weights."""
    n_total = flat_u8.numel() // 2
    if n_total == 0:
        return 111, 1.0
    counts = torch.zeros(256, dtype=torch.int64, device=flat_u8.device)
    flat_i16 = flat_u8.view(torch.int16)
    step = max(2, slice_elems & ~1)
    for start in range(0, n_total, step):
        sub_i16 = flat_i16[start : min(n_total, start + step)]
        u16 = sub_i16.to(torch.int32) & 0xFFFF
        exp = (u16 >> 7) & 0xFF
        counts += torch.bincount(exp, minlength=256)
    counts_cpu = counts.cpu()
    cs = torch.cat((torch.zeros(1, dtype=torch.int64), counts_cpu.cumsum(0)))
    win = cs[15:] - cs[:-15]  # length 242 -> indices 0..241
    e_base = int(win.argmax().item())
    coverage = float(win[e_base].item()) / float(n_total)
    return e_base, coverage


def _alloc_cpu_u8(nbytes: int, pin_memory: bool, pin_device: Optional[torch.device]) -> torch.Tensor:
    if pin_memory:
        try:
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        except Exception:
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu").pin_memory()
    return torch.empty(nbytes, dtype=torch.uint8, device="cpu")


class PinnedSlabArena:
    """Packs multiple variable-size pinned uint8 allocations into power-of-2 slabs so PyTorch's
    CachingHostAllocator does not round every individual block up to the next power of 2
    (e.g. 28 x 652 MB -> 28 x 1 GiB = 28 GiB wastes ~10 GiB vs ~18 GiB packed)."""

    def __init__(
        self,
        est_block_bytes: int,
        total_blocks: int,
        *,
        align: int = 256,
        max_slab_bytes: Optional[int] = None,
    ):
        self.est_block_bytes = max(1, int(est_block_bytes))
        self.remaining_blocks = max(1, int(total_blocks))
        self.align = int(align)
        if max_slab_bytes is None:
            # 8 GiB slabs pack 13 x 622 MiB at 98.7% utilization on high-RAM hosts; fall back to 4 GiB if tight.
            max_slab_bytes = 1 << 33  # 8 GiB
            try:
                import psutil
                if psutil.virtual_memory().available < 32 * (1024 ** 3):
                    max_slab_bytes = 1 << 32  # 4 GiB
            except Exception:
                max_slab_bytes = 1 << 32
        self.max_slab_bytes = int(max_slab_bytes)
        self._slabs: list[torch.Tensor] = []
        self._cur: Optional[torch.Tensor] = None
        self._pos: int = 0

    def _align_up(self, n: int) -> int:
        return (n + self.align - 1) & ~(self.align - 1)

    def _new_slab(self, min_bytes: int):
        # Estimate total bytes still needed (with 1% safety slack for escape count variance).
        est_need = max(min_bytes, int(self.remaining_blocks * self.est_block_bytes * 1.01))
        min_pow2 = 1 << max(20, (min_bytes - 1).bit_length())
        cap = max(min_pow2, self.max_slab_bytes)
        # Largest power-of-2 <= min(cap, est_need) when est_need >= min_pow2, else min_pow2.
        slab_bytes = min_pow2
        while (slab_bytes << 1) <= cap and (slab_bytes << 1) <= est_need:
            slab_bytes <<= 1
        # If one extra doubling fits ALL remaining blocks cleanly without wasting >= half the slab,
        # avoid opening a tiny tail slab unless splitting saves memory.
        if slab_bytes < est_need and (slab_bytes << 1) <= cap:
            rem_after = est_need - slab_bytes
            tail_pow2 = 1 << max(20, (rem_after - 1).bit_length())
            if (slab_bytes << 1) <= slab_bytes + tail_pow2:
                slab_bytes <<= 1
        while True:
            try:
                slab = torch.empty(slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                break
            except RuntimeError:
                if slab_bytes <= min_pow2:
                    raise
                slab_bytes >>= 1
        self._slabs.append(slab)
        self._cur = slab
        self._pos = 0

    def alloc(self, nbytes: int) -> torch.Tensor:
        need = self._align_up(int(nbytes))
        if self._cur is None or self._pos + need > self._cur.numel():
            self._new_slab(need)
        view = self._cur[self._pos : self._pos + int(nbytes)]
        self._pos += need
        self.remaining_blocks = max(0, self.remaining_blocks - 1)
        return view

    @property
    def total_allocated_bytes(self) -> int:
        return sum(int(s.numel()) for s in self._slabs)

    def release(self):
        self._slabs.clear()
        self._cur = None
        self._pos = 0


@torch.no_grad()
def compress_bf16_flat(
    flat_u8: torch.Tensor,
    *,
    pin_memory: bool = False,
    pin_device: Optional[torch.device] = None,
    e_base: Optional[int] = None,
    allocator=None,
) -> CompressedBlock:
    """Compress a contiguous 1D uint8 view of BF16 weights into a single tiled CompressedBlock on CPU."""
    if flat_u8.dtype != torch.uint8 or flat_u8.ndim != 1 or not flat_u8.is_contiguous():
        raise ValueError("flat_u8 must be a contiguous 1D uint8 tensor")
    raw_nbytes = int(flat_u8.numel())
    if raw_nbytes == 0 or (raw_nbytes % 4) != 0:
        raise ValueError(f"flat_u8 length must be a positive multiple of 4 bytes, got {raw_nbytes}")

    if e_base is None:
        e_base, _ = find_optimal_ebase(flat_u8)
    e_base = max(0, min(241, int(e_base)))

    n_total = raw_nbytes // 2
    n_tiles = n_total // TILE_ELEMS
    tiled_elems = n_tiles * TILE_ELEMS
    rem_elems = n_total - tiled_elems

    flat_i16 = flat_u8.view(torch.int16)
    sub_step = max(TILE_ELEMS, (_PACK_SLICE_ELEMS // TILE_ELEMS) * TILE_ELEMS)

    tile_parts = []
    idx_parts = []
    val_parts = []

    for s in range(0, tiled_elems, sub_step):
        s_end = min(tiled_elems, s + sub_step)
        s_tiles = (s_end - s) // TILE_ELEMS
        sub_i16 = flat_i16[s:s_end]
        u16 = sub_i16.to(torch.int32) & 0xFFFF
        sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
        exp = (u16 >> 7) & 0xFF
        delta = exp - e_base
        in_win = (delta >= 0) & (delta < 15)
        code = torch.where(in_win, delta, 15).to(torch.uint8)
        exp4 = code[0::2] | (code[1::2] << 4)
        tile_chunk = torch.cat(
            (sm.view(s_tiles, TILE_ELEMS), exp4.view(s_tiles, TILE_ELEMS // 2)),
            dim=1,
        ).reshape(-1)
        tile_parts.append(tile_chunk.cpu())

        esc_local = torch.nonzero(~in_win, as_tuple=False).flatten()
        if esc_local.numel() > 0:
            idx_parts.append((esc_local.to(torch.int32) + s).cpu())
            val_parts.append(sub_i16.index_select(0, esc_local).cpu())
        del u16, sm, exp, delta, in_win, code, exp4, tile_chunk, esc_local

    rem_sm_cpu = None
    rem_exp4_cpu = None
    if rem_elems > 0:
        sub_i16 = flat_i16[tiled_elems:n_total]
        u16 = sub_i16.to(torch.int32) & 0xFFFF
        sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
        exp = (u16 >> 7) & 0xFF
        delta = exp - e_base
        in_win = (delta >= 0) & (delta < 15)
        code = torch.where(in_win, delta, 15).to(torch.uint8)
        exp4 = code[0::2] | (code[1::2] << 4)
        rem_sm_cpu = sm.cpu()
        rem_exp4_cpu = exp4.cpu()
        esc_local = torch.nonzero(~in_win, as_tuple=False).flatten()
        if esc_local.numel() > 0:
            idx_parts.append((esc_local.to(torch.int32) + tiled_elems).cpu())
            val_parts.append(sub_i16.index_select(0, esc_local).cpu())
        del u16, sm, exp, delta, in_win, code, exp4, esc_local

    n_esc = sum(int(p.numel()) for p in idx_parts)
    tiled_nbytes = n_tiles * TILE_IN_BYTES
    off_rem_sm = tiled_nbytes
    off_rem_exp4 = _align16(off_rem_sm + rem_elems)
    off_idx = _align16(off_rem_exp4 + (rem_elems // 2))
    off_val = _align16(off_idx + 4 * n_esc)
    packed_nbytes = _align16(off_val + 2 * n_esc)

    packed = (
        allocator(packed_nbytes)
        if allocator is not None
        else _alloc_cpu_u8(packed_nbytes, pin_memory=pin_memory, pin_device=pin_device)
    )
    pos = 0
    for p in tile_parts:
        n = int(p.numel())
        packed[pos : pos + n].copy_(p)
        pos += n
    if rem_elems > 0:
        packed[off_rem_sm : off_rem_sm + rem_elems].copy_(rem_sm_cpu)
        packed[off_rem_exp4 : off_rem_exp4 + (rem_elems // 2)].copy_(rem_exp4_cpu)
    if n_esc > 0:
        dst_idx = packed[off_idx : off_idx + 4 * n_esc].view(torch.int32)
        dst_val = packed[off_val : off_val + 2 * n_esc].view(torch.int16)
        pos = 0
        for ip, vp in zip(idx_parts, val_parts):
            n = int(ip.numel())
            dst_idx[pos : pos + n].copy_(ip)
            dst_val[pos : pos + n].copy_(vp)
            pos += n

    return CompressedBlock(
        packed=packed,
        raw_nbytes=raw_nbytes,
        n_elems=n_total,
        e_base=e_base,
        n_tiles=n_tiles,
        rem_elems=rem_elems,
        off_rem_exp4=off_rem_exp4,
        off_idx=off_idx,
        off_val=off_val,
        n_esc=n_esc,
    )


@torch.no_grad()
def _unpack_range_torch(
    sm_u8: torch.Tensor,
    exp4_u8: torch.Tensor,
    dst_u8: torch.Tensor,
    e_base: int,
) -> None:
    """Bit-exact PyTorch fallback unpacker for a disjoint [sm, exp4] -> dst slice."""
    m = int(sm_u8.numel())
    if m == 0:
        return
    sm = sm_u8.to(torch.int32)
    exp4 = exp4_u8.to(torch.int32)
    e0 = (exp4 & 0x0F) + e_base
    e1 = ((exp4 >> 4) & 0x0F) + e_base
    exp = torch.empty(m, dtype=torch.int32, device=sm_u8.device)
    exp[0::2] = e0
    exp[1::2] = e1
    u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    dst_u8.view(torch.int16).copy_(u16.to(torch.int16))


@torch.no_grad()
def _unpack_tiles_torch(
    src_tiles_u8: torch.Tensor,
    dst_tiles_u8: torch.Tensor,
    n_tiles: int,
    e_base: int,
) -> None:
    """Bit-exact PyTorch fallback unpacker for `n_tiles` disjoint packed tiles -> BF16 bytes."""
    if n_tiles <= 0:
        return
    rows = src_tiles_u8.view(n_tiles, TILE_IN_BYTES)
    sm = rows[:, :TILE_ELEMS].to(torch.int32)
    exp4 = rows[:, TILE_ELEMS:].to(torch.int32)
    e0 = (exp4 & 0x0F) + e_base
    e1 = ((exp4 >> 4) & 0x0F) + e_base
    exp = torch.empty((n_tiles, TILE_ELEMS), dtype=torch.int32, device=src_tiles_u8.device)
    exp[:, 0::2] = e0
    exp[:, 1::2] = e1
    u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    dst_tiles_u8.view(torch.int16).view(n_tiles, TILE_ELEMS).copy_(u16.to(torch.int16))


@torch.no_grad()
def unpack_block_inplace(
    ring_flat_u8: torch.Tensor,
    block: CompressedBlock,
    scratch_u8: torch.Tensor,
) -> None:
    """Unpack a CompressedBlock that was DMA'd into `ring_flat_u8[:block.compressed_nbytes]` in-place.

    Uses `scratch_u8` (length >= `block.scratch_nbytes`, ~18 MiB for Krea 2) to hold only the tiny
    trailing metadata (`rem + esc`, ~1.5 MiB) plus the final tile prefix (`<= 16 MiB`). All main
    tiles unpack right-to-left in strictly disjoint waves (`4 * lo >= 3 * hi`), avoiding the old
    208 MiB `exp4` D2D copy.
    """
    meta_len = block.meta_nbytes
    off_tail = _align16(meta_len)
    tail_tiles = _tail_limit_tiles(block.n_tiles)
    tail_bytes = tail_tiles * TILE_IN_BYTES
    if scratch_u8.numel() < off_tail + tail_bytes:
        raise ValueError(f"scratch_u8 too small: need {off_tail + tail_bytes}, got {scratch_u8.numel()}")

    # 1. Rescue trailing metadata (rem + esc_idx + esc_val) from ring_flat[tiled_nbytes:] into scratch.
    # Use sm_copy_u8 so compute-stream staging never contends with Copy-Engine H2D DMAs.
    tiled_nbytes = block.tiled_nbytes
    meta_dst = scratch_u8[:meta_len]
    if meta_len > 0:
        sm_copy_u8(meta_dst, ring_flat_u8[tiled_nbytes : block.compressed_nbytes])

    use_triton = _HAS_TRITON and _is_real_cuda_tensor(ring_flat_u8) and _is_real_cuda_tensor(scratch_u8)

    # 2. Unpack full 1024-element tiles right-to-left in strictly disjoint 3/4-waves.
    if block.n_tiles > 0:
        if use_triton:
            tiled_out_u8 = ring_flat_u8[: block.n_tiles * TILE_OUT_BYTES]
            buf_i64 = tiled_out_u8.view(torch.int64)
            buf_i32 = tiled_out_u8.view(torch.int32)
            tail_sc_u8 = scratch_u8[off_tail : off_tail + tail_bytes]
            sc_i64 = tail_sc_u8.view(torch.int64)
            sc_i32 = tail_sc_u8.view(torch.int32)

            hi = block.n_tiles
            while hi > tail_tiles:
                lo = max(tail_tiles, (3 * hi + 3) // 4)
                if lo >= hi:
                    break
                nt = hi - lo
                _unpack_bf16_4bit_tiled_kernel[(nt,)](
                    buf_i64,
                    buf_i32,
                    sc_i64,
                    sc_i32,
                    block.e_base,
                    lo,
                    nt,
                    LANES=TILE_LANES,
                    src_is_scratch=False,
                    num_warps=4,
                )
                hi = lo

            if hi > 0:
                hi_bytes = hi * TILE_IN_BYTES
                sm_copy_u8(tail_sc_u8[:hi_bytes], ring_flat_u8[:hi_bytes])
                _unpack_bf16_4bit_tiled_kernel[(hi,)](
                    buf_i64,
                    buf_i32,
                    sc_i64,
                    sc_i32,
                    block.e_base,
                    0,
                    hi,
                    LANES=TILE_LANES,
                    src_is_scratch=True,
                    num_warps=4,
                )
        else:
            hi = block.n_tiles
            while hi > tail_tiles:
                lo = max(tail_tiles, (3 * hi + 3) // 4)
                if lo >= hi:
                    break
                nt = hi - lo
                _unpack_tiles_torch(
                    ring_flat_u8[lo * TILE_IN_BYTES : hi * TILE_IN_BYTES],
                    ring_flat_u8[lo * TILE_OUT_BYTES : hi * TILE_OUT_BYTES],
                    nt,
                    block.e_base,
                )
                hi = lo

            if hi > 0:
                hi_bytes = hi * TILE_IN_BYTES
                tail_sc_u8 = scratch_u8[off_tail : off_tail + hi_bytes]
                tail_sc_u8.copy_(ring_flat_u8[:hi_bytes])
                _unpack_tiles_torch(
                    tail_sc_u8,
                    ring_flat_u8[: hi * TILE_OUT_BYTES],
                    hi,
                    block.e_base,
                )

    # 3. Unpack trailing <1024-element remainder (if any) from rescued metadata.
    if block.rem_elems > 0:
        r = block.rem_elems
        rel_rem_exp4 = block.off_rem_exp4 - tiled_nbytes
        rem_sm = meta_dst[:r]
        rem_exp4 = meta_dst[rel_rem_exp4 : rel_rem_exp4 + (r // 2)]
        dst_off = block.n_tiles * TILE_OUT_BYTES
        _unpack_range_torch(rem_sm, rem_exp4, ring_flat_u8[dst_off : dst_off + 2 * r], block.e_base)

    # 4. Patch all escaped weights in a single launch.
    if block.n_esc > 0:
        e = block.n_esc
        rel_idx = block.off_idx - tiled_nbytes
        rel_val = block.off_val - tiled_nbytes
        esc_idx = meta_dst[rel_idx : rel_idx + 4 * e].view(torch.int32)
        esc_val = meta_dst[rel_val : rel_val + 2 * e].view(torch.int16)
        out_i16 = ring_flat_u8[: block.raw_nbytes].view(torch.int16)
        if use_triton:
            block_esc = 1024
            _patch_escapes_kernel[(triton.cdiv(e, block_esc),)](
                out_i16,
                esc_idx,
                esc_val,
                e,
                BLOCK=block_esc,
                num_warps=4,
            )
        else:
            out_i16.index_copy_(0, esc_idx.to(torch.int64), esc_val)


@torch.no_grad()
def decompress_block_to_cpu(block: CompressedBlock) -> torch.Tensor:
    """Decompress a CompressedBlock back into a flat uncompressed uint8 tensor on CPU."""
    out = torch.empty(block.raw_nbytes, dtype=torch.uint8, device="cpu")
    if block.n_tiles > 0:
        step_tiles = max(1, _PACK_SLICE_ELEMS // TILE_ELEMS)
        for t0 in range(0, block.n_tiles, step_tiles):
            t1 = min(block.n_tiles, t0 + step_tiles)
            _unpack_tiles_torch(
                block.packed[t0 * TILE_IN_BYTES : t1 * TILE_IN_BYTES],
                out[t0 * TILE_OUT_BYTES : t1 * TILE_OUT_BYTES],
                t1 - t0,
                block.e_base,
            )
    if block.rem_elems > 0:
        r = block.rem_elems
        off_rem_sm = block.tiled_nbytes
        rem_sm = block.packed[off_rem_sm : off_rem_sm + r]
        rem_exp4 = block.packed[block.off_rem_exp4 : block.off_rem_exp4 + (r // 2)]
        dst_off = block.n_tiles * TILE_OUT_BYTES
        _unpack_range_torch(rem_sm, rem_exp4, out[dst_off : dst_off + 2 * r], block.e_base)
    if block.n_esc > 0:
        e = block.n_esc
        esc_idx = block.packed[block.off_idx : block.off_idx + 4 * e].view(torch.int32).to(torch.int64)
        esc_val = block.packed[block.off_val : block.off_val + 2 * e].view(torch.int16)
        out.view(torch.int16).index_copy_(0, esc_idx, esc_val)
    return out


@torch.no_grad()
def verify_block_roundtrip(
    comp: CompressedBlock,
    orig_flat_u8: torch.Tensor,
    scratch_buf: torch.Tensor,
    tmp_dst: torch.Tensor,
) -> bool:
    """Live round-trip self-check on the target device (exercises Triton on CUDA, PyTorch on CPU/simgpu)."""
    if comp.compressed_nbytes > tmp_dst.numel():
        return False
    tmp_dst[: comp.compressed_nbytes].copy_(comp.packed, non_blocking=False)
    unpack_block_inplace(tmp_dst, comp, scratch_buf)
    return bool(torch.equal(tmp_dst[: comp.raw_nbytes], orig_flat_u8))
