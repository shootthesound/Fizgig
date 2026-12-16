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

import heapq
import os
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

# Per-chunk 8-bit-capped canonical Huffman BF16 weight codec (~67.5-68.2% vs 75.1% for 4-bit)
HUFF_LANES = 128
HUFF_GPL = 128                                    # 128 groups * 4 elems = 512 elems/lane
HUFF_CHUNK_ELEMS = HUFF_LANES * HUFF_GPL * 4      # 65,536 BF16 elems per chunk
HUFF_CHUNK_SM_I32 = HUFF_CHUNK_ELEMS // 4         # 16,384 int32s (64 KiB sm per chunk)
HUFF_CHUNK_OUT_BYTES = HUFF_CHUNK_ELEMS * 2       # 131,072 bytes (128 KiB raw BF16 per chunk)
HUFF_MAX_WORDS = HUFF_GPL + 4                     # 132 uint32 words max per lane

_PACK_SLICE_ELEMS = 16_777_216    # 16384 tiles = 32 MiB BF16 per sub-slice (keeps setup VRAM <160 MiB)
_TAIL_BUDGET_BYTES = 16 * 1024 * 1024  # <= 16 MiB scratch for the final prefix tiles


def bf16_weight_huffman_enabled() -> bool:
    """True when 8-bit-capped canonical Huffman BF16 weight compression is enabled (default on CUDA+Triton)."""
    env = os.environ.get("FIZGIG_BF16_WEIGHT_CODEC", "").strip().lower()
    if env in ("4bit", "tiled", "0", "off", "false"):
        return False
    if env in ("huff", "huff8", "1", "on", "true"):
        return True
    return _HAS_TRITON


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
    """Single contiguous compressed buffer for one streaming transformer block (``4bit`` or ``huff8``)."""

    packed: torch.Tensor      # 1D contiguous uint8 (pinned or pageable CPU)
    raw_nbytes: int           # uncompressed flat byte length (2 * n_elems, multiple of 4)
    n_elems: int              # number of BF16 elements (even, >= 2)
    e_base: int               # base exponent of contiguous 15-code window (for 4bit codec)
    n_tiles: int              # number of full tiles (4bit) or full 64K-elem chunks (huff8)
    rem_elems: int            # trailing elements < tile/chunk size (even)
    off_rem_exp4: int         # byte offset of rem_exp4 (4bit) or rem_raw (huff8)
    off_idx: int              # byte offset of esc_idx (int32[n_esc]) in packed
    off_val: int              # byte offset of esc_val (int16[n_esc]) in packed
    n_esc: int                # number of escaped BF16 elements
    codec: str = "4bit"       # "4bit" (1024-elem fixed tiles) or "huff8" (64K-elem canonical Huffman)
    chunks_nbytes: int = 0    # (huff8) byte length of packed chunk stream before metadata
    off_lut: int = 0          # (huff8) byte offset of uint16[256] decode LUT
    off_coff: int = 0         # (huff8) byte offset of int32[n_tiles + 1] chunk u32 offsets
    tail_chunks: int = 0      # (huff8) prefix chunk count copied into scratch for final wave
    chunk_u32_off_cpu: Optional[list[int]] = None  # (huff8) CPU copy of chunk u32 offsets for zero-sync waves

    @property
    def compressed_nbytes(self) -> int:
        return int(self.packed.numel())

    @property
    def tiled_nbytes(self) -> int:
        if self.codec == "huff8":
            return self.chunks_nbytes
        return self.n_tiles * TILE_IN_BYTES

    @property
    def meta_nbytes(self) -> int:
        return self.compressed_nbytes - self.tiled_nbytes

    @property
    def scratch_nbytes(self) -> int:
        if self.codec == "huff8" and self.chunk_u32_off_cpu is not None:
            tail_bytes = self.chunk_u32_off_cpu[self.tail_chunks] * 4
            return _align16(self.meta_nbytes) + _align16(tail_bytes)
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

    @triton.jit
    def _pack_bf16_4bit_pertile_kernel(
        src_i64_ptr,      # int64 view of input BF16 [: n_tiles * 2048]
        dst_i64_ptr,      # int64 view of packed tiles [: n_tiles * 1536]
        dst_i32_ptr,      # int32 view of packed tiles [: n_tiles * 1536]
        ebase_u8_ptr,     # uint8[n_tiles]: per-tile base exponent
        hdr_i32_ptr,      # int32[4]: [0]=atomic n_esc, [1]=overflow_flag
        esc_idx_ptr,      # int32[max_esc]
        esc_val_ptr,      # int16[max_esc]
        n_tiles,
        max_esc,
        LANES: tl.constexpr,  # 128 (8 elems/lane = 1024 elems/tile)
    ):
        tid = tl.program_id(0)
        if tid >= n_tiles:
            return
        tile_idx = tid.to(tl.int64)
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES)
        lane2 = tl.arange(0, 2 * LANES)
        lane2 = tl.max_contiguous(tl.multiple_of(lane2, 2 * LANES), 2 * LANES)

        pair = tl.load(src_i64_ptr + tile_idx * (2 * LANES) + lane2, eviction_policy="evict_first")
        w0_s, w1_s = tl.split(tl.reshape(pair, (LANES, 2)))
        w0 = w0_s.to(tl.uint64)
        w1 = w1_s.to(tl.uint64)

        u0 = (w0 & 0xFFFF).to(tl.uint32)
        u1 = ((w0 >> 16) & 0xFFFF).to(tl.uint32)
        u2 = ((w0 >> 32) & 0xFFFF).to(tl.uint32)
        u3 = ((w0 >> 48) & 0xFFFF).to(tl.uint32)
        u4 = (w1 & 0xFFFF).to(tl.uint32)
        u5 = ((w1 >> 16) & 0xFFFF).to(tl.uint32)
        u6 = ((w1 >> 32) & 0xFFFF).to(tl.uint32)
        u7 = ((w1 >> 48) & 0xFFFF).to(tl.uint32)

        e0 = ((u0 >> 7) & 0xFF).to(tl.int32)
        e1 = ((u1 >> 7) & 0xFF).to(tl.int32)
        e2 = ((u2 >> 7) & 0xFF).to(tl.int32)
        e3 = ((u3 >> 7) & 0xFF).to(tl.int32)
        e4 = ((u4 >> 7) & 0xFF).to(tl.int32)
        e5 = ((u5 >> 7) & 0xFF).to(tl.int32)
        e6 = ((u6 >> 7) & 0xFF).to(tl.int32)
        e7 = ((u7 >> 7) & 0xFF).to(tl.int32)

        lmax = tl.maximum(
            tl.maximum(tl.maximum(e0, e1), tl.maximum(e2, e3)),
            tl.maximum(tl.maximum(e4, e5), tl.maximum(e6, e7)),
        )
        tmax = tl.max(lmax, axis=0)
        nz_cnt = (
            (e0 != 0).to(tl.int32) + (e1 != 0).to(tl.int32) + (e2 != 0).to(tl.int32) + (e3 != 0).to(tl.int32)
            + (e4 != 0).to(tl.int32) + (e5 != 0).to(tl.int32) + (e6 != 0).to(tl.int32) + (e7 != 0).to(tl.int32)
        )
        e_sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7
        tot_nz = tl.maximum(1, tl.sum(nz_cnt, axis=0))
        mean_e = (tl.sum(e_sum, axis=0) + (tot_nz // 2)) // tot_nz
        # 14 contiguous exponents [eb .. eb + 13], code 14 = exact exp 0 (+-0.0 / subnormal), code 15 = escape.
        # Capping by (mean_e - 6) keeps [mean_e - 6 .. mean_e + 7] (up to 128x above geometric mean)
        # while preventing a single huge outlier from shifting the whole tile's window upward.
        eb = tl.maximum(0, tl.minimum(242, tl.minimum(tmax - 13, mean_e - 6)))
        tl.store(ebase_u8_ptr + tile_idx, eb.to(tl.uint8))

        d0 = e0 - eb; z0 = e0 == 0; ok0 = (d0 >= 0) & (d0 < 14); m0 = (~z0) & (~ok0)
        d1 = e1 - eb; z1 = e1 == 0; ok1 = (d1 >= 0) & (d1 < 14); m1 = (~z1) & (~ok1)
        d2 = e2 - eb; z2 = e2 == 0; ok2 = (d2 >= 0) & (d2 < 14); m2 = (~z2) & (~ok2)
        d3 = e3 - eb; z3 = e3 == 0; ok3 = (d3 >= 0) & (d3 < 14); m3 = (~z3) & (~ok3)
        d4 = e4 - eb; z4 = e4 == 0; ok4 = (d4 >= 0) & (d4 < 14); m4 = (~z4) & (~ok4)
        d5 = e5 - eb; z5 = e5 == 0; ok5 = (d5 >= 0) & (d5 < 14); m5 = (~z5) & (~ok5)
        d6 = e6 - eb; z6 = e6 == 0; ok6 = (d6 >= 0) & (d6 < 14); m6 = (~z6) & (~ok6)
        d7 = e7 - eb; z7 = e7 == 0; ok7 = (d7 >= 0) & (d7 < 14); m7 = (~z7) & (~ok7)

        c0 = tl.where(z0, 14, tl.where(ok0, d0, 15)).to(tl.uint32)
        c1 = tl.where(z1, 14, tl.where(ok1, d1, 15)).to(tl.uint32)
        c2 = tl.where(z2, 14, tl.where(ok2, d2, 15)).to(tl.uint32)
        c3 = tl.where(z3, 14, tl.where(ok3, d3, 15)).to(tl.uint32)
        c4 = tl.where(z4, 14, tl.where(ok4, d4, 15)).to(tl.uint32)
        c5 = tl.where(z5, 14, tl.where(ok5, d5, 15)).to(tl.uint32)
        c6 = tl.where(z6, 14, tl.where(ok6, d6, 15)).to(tl.uint32)
        c7 = tl.where(z7, 14, tl.where(ok7, d7, 15)).to(tl.uint32)

        s0 = ((u0 >> 8) & 0x80) | (u0 & 0x7F)
        s1 = ((u1 >> 8) & 0x80) | (u1 & 0x7F)
        s2 = ((u2 >> 8) & 0x80) | (u2 & 0x7F)
        s3 = ((u3 >> 8) & 0x80) | (u3 & 0x7F)
        s4 = ((u4 >> 8) & 0x80) | (u4 & 0x7F)
        s5 = ((u5 >> 8) & 0x80) | (u5 & 0x7F)
        s6 = ((u6 >> 8) & 0x80) | (u6 & 0x7F)
        s7 = ((u7 >> 8) & 0x80) | (u7 & 0x7F)

        sm_lo = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)
        sm_hi = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24)
        sm8 = (sm_lo.to(tl.uint64) | (sm_hi.to(tl.uint64) << 32)).to(tl.int64)
        ep8 = (
            c0 | (c1 << 4) | (c2 << 8) | (c3 << 12)
            | (c4 << 16) | (c5 << 20) | (c6 << 24) | (c7 << 28)
        ).to(tl.int32)

        sm_stride_i64: tl.constexpr = (3 * LANES) // 2
        ep_stride_i32: tl.constexpr = 3 * LANES
        ep_off_i32: tl.constexpr = 2 * LANES
        tl.store(dst_i64_ptr + tile_idx * sm_stride_i64 + lane, sm8, eviction_policy="evict_first")
        tl.store(dst_i32_ptr + tile_idx * ep_stride_i32 + ep_off_i32 + lane, ep8, eviction_policy="evict_first")

        ec = (
            m0.to(tl.int32) + m1.to(tl.int32) + m2.to(tl.int32) + m3.to(tl.int32)
            + m4.to(tl.int32) + m5.to(tl.int32) + m6.to(tl.int32) + m7.to(tl.int32)
        )
        tile_esc = tl.sum(ec, axis=0)
        if tile_esc > 0:
            base = tl.atomic_add(hdr_i32_ptr, tile_esc)
            if base + tile_esc > max_esc:
                tl.store(hdr_i32_ptr + 1, 1)
            pos = base + tl.cumsum(ec, axis=0) - ec
            elem_base = (tile_idx * (LANES * 8) + lane * 8).to(tl.int32)

            p0 = pos; w_ok = m0 & (p0 < max_esc)
            tl.store(esc_idx_ptr + p0, elem_base + 0, mask=w_ok)
            tl.store(esc_val_ptr + p0, u0.to(tl.int16), mask=w_ok)
            pos = pos + m0.to(tl.int32)

            p1 = pos; w_ok = m1 & (p1 < max_esc)
            tl.store(esc_idx_ptr + p1, elem_base + 1, mask=w_ok)
            tl.store(esc_val_ptr + p1, u1.to(tl.int16), mask=w_ok)
            pos = pos + m1.to(tl.int32)

            p2 = pos; w_ok = m2 & (p2 < max_esc)
            tl.store(esc_idx_ptr + p2, elem_base + 2, mask=w_ok)
            tl.store(esc_val_ptr + p2, u2.to(tl.int16), mask=w_ok)
            pos = pos + m2.to(tl.int32)

            p3 = pos; w_ok = m3 & (p3 < max_esc)
            tl.store(esc_idx_ptr + p3, elem_base + 3, mask=w_ok)
            tl.store(esc_val_ptr + p3, u3.to(tl.int16), mask=w_ok)
            pos = pos + m3.to(tl.int32)

            p4 = pos; w_ok = m4 & (p4 < max_esc)
            tl.store(esc_idx_ptr + p4, elem_base + 4, mask=w_ok)
            tl.store(esc_val_ptr + p4, u4.to(tl.int16), mask=w_ok)
            pos = pos + m4.to(tl.int32)

            p5 = pos; w_ok = m5 & (p5 < max_esc)
            tl.store(esc_idx_ptr + p5, elem_base + 5, mask=w_ok)
            tl.store(esc_val_ptr + p5, u5.to(tl.int16), mask=w_ok)
            pos = pos + m5.to(tl.int32)

            p6 = pos; w_ok = m6 & (p6 < max_esc)
            tl.store(esc_idx_ptr + p6, elem_base + 6, mask=w_ok)
            tl.store(esc_val_ptr + p6, u6.to(tl.int16), mask=w_ok)
            pos = pos + m6.to(tl.int32)

            p7 = pos; w_ok = m7 & (p7 < max_esc)
            tl.store(esc_idx_ptr + p7, elem_base + 7, mask=w_ok)
            tl.store(esc_val_ptr + p7, u7.to(tl.int16), mask=w_ok)

    @triton.jit
    def _unpack_bf16_4bit_pertile_kernel(
        dst_i64_ptr,      # int64 view of output BF16 [: n_tiles * 2048]
        src_i64_ptr,      # int64 view of packed tiles (or scratch when src_is_scratch=True)
        src_i32_ptr,      # int32 view of packed tiles (or scratch when src_is_scratch=True)
        ebase_u8_ptr,     # uint8[n_tiles]: per-tile base exponent (rescued in scratch)
        lo_tile,          # int32: first tile index in this wave
        n_tiles,          # int32: number of tiles in this wave
        LANES: tl.constexpr,
        src_is_scratch: tl.constexpr,
    ):
        tid = tl.program_id(0)
        if tid >= n_tiles:
            return
        tile_idx = (lo_tile + tid).to(tl.int64)
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES)
        eb = tl.load(ebase_u8_ptr + tile_idx).to(tl.uint32)

        sm_stride_i64: tl.constexpr = (3 * LANES) // 2
        ep_stride_i32: tl.constexpr = 3 * LANES
        ep_off_i32: tl.constexpr = 2 * LANES

        src_tile = tid.to(tl.int64) if src_is_scratch else tile_idx
        sm8 = tl.load(src_i64_ptr + src_tile * sm_stride_i64 + lane, eviction_policy="evict_first").to(tl.uint64)
        ep8 = tl.load(
            src_i32_ptr + src_tile * ep_stride_i32 + ep_off_i32 + lane, eviction_policy="evict_first"
        ).to(tl.uint32)

        sm_lo = (sm8 & 0xFFFFFFFF).to(tl.uint32)
        sm_hi = (sm8 >> 32).to(tl.uint32)

        s0 = sm_lo & 0xFF; s1 = (sm_lo >> 8) & 0xFF; s2 = (sm_lo >> 16) & 0xFF; s3 = (sm_lo >> 24) & 0xFF
        c0 = ep8 & 0x0F; c1 = (ep8 >> 4) & 0x0F; c2 = (ep8 >> 8) & 0x0F; c3 = (ep8 >> 12) & 0x0F
        e0 = tl.where(c0 == 14, 0, c0 + eb)
        e1 = tl.where(c1 == 14, 0, c1 + eb)
        e2 = tl.where(c2 == 14, 0, c2 + eb)
        e3 = tl.where(c3 == 14, 0, c3 + eb)
        b0 = ((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F)
        b1 = ((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F)
        b2 = ((s2 & 0x80) << 8) | (e2 << 7) | (s2 & 0x7F)
        b3 = ((s3 & 0x80) << 8) | (e3 << 7) | (s3 & 0x7F)
        o0 = (
            b0.to(tl.uint64) | (b1.to(tl.uint64) << 16)
            | (b2.to(tl.uint64) << 32) | (b3.to(tl.uint64) << 48)
        ).to(tl.int64)

        s4 = sm_hi & 0xFF; s5 = (sm_hi >> 8) & 0xFF; s6 = (sm_hi >> 16) & 0xFF; s7 = (sm_hi >> 24) & 0xFF
        c4 = (ep8 >> 16) & 0x0F; c5 = (ep8 >> 20) & 0x0F; c6 = (ep8 >> 24) & 0x0F; c7 = (ep8 >> 28) & 0x0F
        e4 = tl.where(c4 == 14, 0, c4 + eb)
        e5 = tl.where(c5 == 14, 0, c5 + eb)
        e6 = tl.where(c6 == 14, 0, c6 + eb)
        e7 = tl.where(c7 == 14, 0, c7 + eb)
        b4 = ((s4 & 0x80) << 8) | (e4 << 7) | (s4 & 0x7F)
        b5 = ((s5 & 0x80) << 8) | (e5 << 7) | (s5 & 0x7F)
        b6 = ((s6 & 0x80) << 8) | (e6 << 7) | (s6 & 0x7F)
        b7 = ((s7 & 0x80) << 8) | (e7 << 7) | (s7 & 0x7F)
        o1 = (
            b4.to(tl.uint64) | (b5.to(tl.uint64) << 16)
            | (b6.to(tl.uint64) << 32) | (b7.to(tl.uint64) << 48)
        ).to(tl.int64)

        out_pair = tl.interleave(o0, o1)
        lane2 = tl.arange(0, 2 * LANES)
        lane2 = tl.max_contiguous(tl.multiple_of(lane2, 2 * LANES), 2 * LANES)
        tl.store(dst_i64_ptr + tile_idx * (2 * LANES) + lane2, out_pair, eviction_policy="evict_first")

    @triton.jit
    def _patch_escapes_dynamic_kernel(
        out_i16_ptr,      # int16[N]
        hdr_i32_ptr,      # int32[4]: [0] = runtime n_esc written by GPU pack kernel
        esc_idx_ptr,      # int32[max_esc]
        esc_val_ptr,      # int16[max_esc]
        max_esc,
        BLOCK: tl.constexpr,
    ):
        n_esc = tl.minimum(tl.load(hdr_i32_ptr), max_esc)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_esc
        idx = tl.load(esc_idx_ptr + offs, mask=mask, other=0)
        val = tl.load(esc_val_ptr + offs, mask=mask, other=0)
        tl.store(out_i16_ptr + idx, val, mask=mask)

    @triton.jit
    def _huff_encode_vec4_kernel(
        src_i64_ptr,            # int64[N // 4]: 4 BF16 elems per load
        sm_i32_ptr,             # int32[N // 4]: 4 sm bytes per store
        exp_to_sym_ptr,         # uint8[256]
        sym_code_ptr,           # uint16[16]
        sym_len_ptr,            # uint8[16]
        bit_out_ptr,            # uint32[n_chunks * LANES * MAX_WORDS]
        lane_words_ptr,         # uint16[n_chunks * LANES]
        n_chunks,
        LANES: tl.constexpr,
        GROUPS_PER_LANE: tl.constexpr,
        MAX_WORDS: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        if cid >= n_chunks:
            return
        lane = tl.arange(0, LANES).to(tl.int64)
        base_g = cid * (LANES * GROUPS_PER_LANE)
        out_word_base = (cid * LANES + lane) * MAX_WORDS

        bitbuf = tl.zeros((LANES,), dtype=tl.uint64)
        nbits = tl.zeros((LANES,), dtype=tl.int32)
        wpos = tl.zeros((LANES,), dtype=tl.int32)

        for g in range(GROUPS_PER_LANE):
            g_idx = base_g + g * LANES + lane
            w = tl.load(src_i64_ptr + g_idx).to(tl.uint64)
            u0 = (w & 0xFFFF).to(tl.uint32)
            u1 = ((w >> 16) & 0xFFFF).to(tl.uint32)
            u2 = ((w >> 32) & 0xFFFF).to(tl.uint32)
            u3 = ((w >> 48) & 0xFFFF).to(tl.uint32)

            s0 = ((u0 >> 8) & 0x80) | (u0 & 0x7F)
            s1 = ((u1 >> 8) & 0x80) | (u1 & 0x7F)
            s2 = ((u2 >> 8) & 0x80) | (u2 & 0x7F)
            s3 = ((u3 >> 8) & 0x80) | (u3 & 0x7F)
            sm4 = (s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)).to(tl.int32)
            tl.store(sm_i32_ptr + g_idx, sm4)

            sym0 = tl.load(exp_to_sym_ptr + ((u0 >> 7) & 0xFF).to(tl.int32)).to(tl.int32)
            bitbuf = bitbuf | (tl.load(sym_code_ptr + sym0).to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sym_len_ptr + sym0).to(tl.int32)

            sym1 = tl.load(exp_to_sym_ptr + ((u1 >> 7) & 0xFF).to(tl.int32)).to(tl.int32)
            bitbuf = bitbuf | (tl.load(sym_code_ptr + sym1).to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sym_len_ptr + sym1).to(tl.int32)

            sym2 = tl.load(exp_to_sym_ptr + ((u2 >> 7) & 0xFF).to(tl.int32)).to(tl.int32)
            bitbuf = bitbuf | (tl.load(sym_code_ptr + sym2).to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sym_len_ptr + sym2).to(tl.int32)

            sym3 = tl.load(exp_to_sym_ptr + ((u3 >> 7) & 0xFF).to(tl.int32)).to(tl.int32)
            bitbuf = bitbuf | (tl.load(sym_code_ptr + sym3).to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sym_len_ptr + sym3).to(tl.int32)

            flush = nbits >= 32
            tl.store(bit_out_ptr + out_word_base + wpos.to(tl.int64), (bitbuf & 0xFFFFFFFF).to(tl.uint32), mask=flush)
            bitbuf = tl.where(flush, bitbuf >> 32, bitbuf)
            nbits = tl.where(flush, nbits - 32, nbits)
            wpos = wpos + flush.to(tl.int32)

        has_rem = nbits > 0
        tl.store(bit_out_ptr + out_word_base + wpos.to(tl.int64), (bitbuf & 0xFFFFFFFF).to(tl.uint32), mask=has_rem)
        wpos = wpos + has_rem.to(tl.int32)
        tl.store(lane_words_ptr + cid * LANES + lane, wpos.to(tl.uint16))

    @triton.jit
    def _huff_pack_perchunk_kernel(
        sm_i32_ptr,             # int32[n_chunks * LANES * GROUPS_PER_LANE]
        bit_tmp_ptr,            # uint32[n_chunks * LANES * MAX_WORDS]
        lane_words_ptr,         # uint16[n_chunks * LANES]
        chunk_u32_off_ptr,      # int32[n_chunks + 1]: u32 offset of each chunk in packed_u32
        chunk_maxw_ptr,         # uint16[n_chunks]: max words (>= 2) per lane in this chunk
        packed_u32_ptr,         # uint32[total_chunk_u32s]
        n_chunks,
        LANES: tl.constexpr,
        GROUPS_PER_LANE: tl.constexpr,
        MAX_WORDS: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        if cid >= n_chunks:
            return
        lane = tl.arange(0, LANES).to(tl.int64)
        dst_base = tl.load(chunk_u32_off_ptr + cid).to(tl.int64)
        sm_base = cid * (LANES * GROUPS_PER_LANE)
        for g in range(GROUPS_PER_LANE):
            val = tl.load(sm_i32_ptr + sm_base + g * LANES + lane).to(tl.uint32)
            tl.store(packed_u32_ptr + dst_base + g * LANES + lane, val)
        bit_dst = dst_base + (LANES * GROUPS_PER_LANE)
        src_base = (cid * LANES + lane) * MAX_WORDS
        nw = tl.load(lane_words_ptr + cid * LANES + lane).to(tl.int32)
        max_w = tl.load(chunk_maxw_ptr + cid).to(tl.int32)
        for w in range(max_w):
            bval = tl.load(bit_tmp_ptr + src_base + w, mask=(w < nw), other=0)
            tl.store(packed_u32_ptr + bit_dst + w * LANES + lane, bval)

    @triton.jit
    def _huff_decode_wave_kernel(
        dst_i64_ptr,            # int64[n_chunks * LANES * GROUPS_PER_LANE] output BF16
        src_u32_ptr,            # uint32 view of ring_flat (or tail scratch when decoding prefix)
        chunk_u32_off_ptr,      # int32[n_chunks + 1] (rescued in scratch)
        lut_u16_ptr,            # uint16[256] (rescued in scratch): (clen << 8) | exp_byte
        lo_chunk,               # int32: first chunk index in this wave
        n_wave_chunks,          # int32: number of chunks in this wave
        LANES: tl.constexpr,
        GROUPS_PER_LANE: tl.constexpr,
    ):
        tid = tl.program_id(0)
        if tid >= n_wave_chunks:
            return
        cid = (lo_chunk + tid).to(tl.int64)
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES).to(tl.int64)
        base_g = cid * (LANES * GROUPS_PER_LANE)
        chunk_base = tl.load(chunk_u32_off_ptr + cid).to(tl.int64)
        chunk_end = tl.load(chunk_u32_off_ptr + cid + 1).to(tl.int64)
        max_w = (chunk_end - chunk_base - (LANES * GROUPS_PER_LANE)) // LANES
        sm_base = chunk_base
        bit_base = chunk_base + (LANES * GROUPS_PER_LANE) + lane

        w0 = tl.load(src_u32_ptr + bit_base, eviction_policy="evict_first").to(tl.uint64)
        w1 = tl.load(src_u32_ptr + bit_base + LANES, eviction_policy="evict_first").to(tl.uint64)
        bitbuf = w0 | (w1 << 32)
        nbits = tl.full((LANES,), 64, dtype=tl.int32)
        w_idx = tl.full((LANES,), 2, dtype=tl.int64)

        for g in range(GROUPS_PER_LANE):
            sm4 = tl.load(src_u32_ptr + sm_base + g * LANES + lane, eviction_policy="evict_first")

            t0 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            e0 = t0 & 0xFF; cl0 = (t0 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl0.to(tl.uint64); nbits = nbits - cl0

            t1 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            e1 = t1 & 0xFF; cl1 = (t1 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl1.to(tl.uint64); nbits = nbits - cl1

            t2 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            e2 = t2 & 0xFF; cl2 = (t2 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl2.to(tl.uint64); nbits = nbits - cl2

            t3 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            e3 = t3 & 0xFF; cl3 = (t3 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl3.to(tl.uint64); nbits = nbits - cl3

            if g < GROUPS_PER_LANE - 1:
                need = (nbits <= 32) & (w_idx < max_w)
                nxt = tl.load(
                    src_u32_ptr + bit_base + w_idx * LANES,
                    mask=need,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint64)
                bitbuf = tl.where(need, bitbuf | (nxt << nbits.to(tl.uint64)), bitbuf)
                nbits = tl.where(need, nbits + 32, nbits)
                w_idx = w_idx + need.to(tl.int64)

            s0 = sm4 & 0xFF; s1 = (sm4 >> 8) & 0xFF; s2 = (sm4 >> 16) & 0xFF; s3 = (sm4 >> 24) & 0xFF
            b0 = ((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F)
            b1 = ((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F)
            b2 = ((s2 & 0x80) << 8) | (e2 << 7) | (s2 & 0x7F)
            b3 = ((s3 & 0x80) << 8) | (e3 << 7) | (s3 & 0x7F)
            out64 = (
                b0.to(tl.uint64)
                | (b1.to(tl.uint64) << 16)
                | (b2.to(tl.uint64) << 32)
                | (b3.to(tl.uint64) << 48)
            ).to(tl.int64)
            tl.store(dst_i64_ptr + base_g + g * LANES + lane, out64, eviction_policy="evict_first")


def _build_length_limited_huffman(counts_16: list[int], max_bits: int = 8) -> tuple[list[int], list[int], list[int]]:
    """Build 8-bit-capped canonical Huffman codes for 16 symbols (top-15 exponents + 1 escape).

    Returns ``(codes_lsb[16], lens[16], lut_u16[256])`` where ``lut_u16[peek8] = (len << 8) | sym``.
    """
    n = len(counts_16)
    freqs = [(max(1, int(counts_16[i])), i) for i in range(n)]
    heap = [[w, [s]] for w, s in freqs]
    heapq.heapify(heap)
    lens = [0] * n
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for s in lo[1]:
            lens[s] += 1
        for s in hi[1]:
            lens[s] += 1
        heapq.heappush(heap, [lo[0] + hi[0], lo[1] + hi[1]])

    kraft_cap = 1 << max_bits
    if max(lens) > max_bits:
        lens = [min(l, max_bits) for l in lens]
        while sum(1 << (max_bits - l) for l in lens) > kraft_cap:
            best = min((i for i in range(n) if lens[i] < max_bits), key=lambda i: counts_16[i])
            lens[best] += 1
        while True:
            rem = kraft_cap - sum(1 << (max_bits - l) for l in lens)
            cands = [i for i in range(n) if lens[i] > 1 and (1 << (max_bits - lens[i])) <= rem]
            if not cands:
                break
            best = max(cands, key=lambda i: counts_16[i])
            lens[best] -= 1

    order = sorted(range(n), key=lambda i: (lens[i], i))
    codes_msb = [0] * n
    code = 0
    prev_l = 0
    for s in order:
        l = lens[s]
        code <<= l - prev_l
        codes_msb[s] = code
        code += 1
        prev_l = l

    codes_lsb = [0] * n
    for s in range(n):
        c, l = codes_msb[s], lens[s]
        r = 0
        for _ in range(l):
            r = (r << 1) | (c & 1)
            c >>= 1
        codes_lsb[s] = r

    lut = [0] * 256
    for s in range(n):
        l = lens[s]
        c = codes_lsb[s]
        step = 1 << l
        for hi in range(0, 256, step):
            lut[hi | c] = (l << 8) | s
    return codes_lsb, lens, lut


@torch.no_grad()
def _compress_bf16_huff8_gpu(
    flat_u8: torch.Tensor,
    *,
    pin_memory: bool = False,
    pin_device: Optional[torch.device] = None,
    allocator=None,
) -> Optional[CompressedBlock]:
    """Compress a GPU-resident BF16 weight block using per-chunk 8-bit canonical Huffman (~67.8-68.2%).

    Returns ``None`` if the block is too small, OOMs temporary workspace, or doesn't strictly beat
    4-bit tiled compression (allowing seamless fallback to ``4bit``).
    """
    if not (_HAS_TRITON and _is_real_cuda_tensor(flat_u8) and (flat_u8.data_ptr() % 8 == 0)):
        return None
    raw_nbytes = int(flat_u8.numel())
    n_total = raw_nbytes // 2
    n_chunks = n_total // HUFF_CHUNK_ELEMS
    if n_chunks < 4:
        return None
    chunked_elems = n_chunks * HUFF_CHUNK_ELEMS
    rem_elems = n_total - chunked_elems
    device = flat_u8.device

    try:
        flat_i16 = flat_u8.view(torch.int16)
        chunk_i16 = flat_i16[:chunked_elems]
        chunk_i64 = chunk_i16.view(torch.int64)

        # 1. Exponent histogram on GPU (sliced to keep temporary VRAM low).
        counts = torch.zeros(256, dtype=torch.int64, device=device)
        step = max(HUFF_CHUNK_ELEMS, (_PACK_SLICE_ELEMS // HUFF_CHUNK_ELEMS) * HUFF_CHUNK_ELEMS)
        for s in range(0, chunked_elems, step):
            sub = chunk_i16[s : min(chunked_elems, s + step)]
            exp_s = ((sub.to(torch.int32) & 0xFFFF) >> 7) & 0xFF
            counts += torch.bincount(exp_s, minlength=256)
        counts_cpu = counts.cpu()
        top15_vals, top15_idx = torch.topk(counts_cpu, 15)
        esc_cnt_est = int(chunked_elems - top15_vals.sum().item())
        counts_16 = [int(top15_vals[i]) for i in range(15)] + [max(1, esc_cnt_est)]
        codes_lsb, lens, lut_sym = _build_length_limited_huffman(counts_16, max_bits=8)

        sym_to_exp = [int(top15_idx[i]) for i in range(15)] + [0]
        lut_exp_list = [((v & 0xFF00) | sym_to_exp[v & 0xFF]) for v in lut_sym]
        exp_to_sym = [15] * 256
        for i in range(15):
            exp_to_sym[int(top15_idx[i])] = i

        e2s_gpu = torch.tensor(exp_to_sym, dtype=torch.uint8, device=device)
        sc_gpu = torch.tensor(codes_lsb, dtype=torch.uint16, device=device)
        sl_gpu = torch.tensor(lens, dtype=torch.uint8, device=device)
        lut_cpu = torch.tensor(lut_exp_list, dtype=torch.uint16, device="cpu")

        # 2. GPU Huffman encode all chunks + find exact per-chunk max words.
        sm_i32 = torch.empty(chunked_elems // 4, dtype=torch.int32, device=device)
        bit_tmp = torch.empty(n_chunks * HUFF_LANES * HUFF_MAX_WORDS, dtype=torch.uint32, device=device)
        lane_words = torch.empty(n_chunks * HUFF_LANES, dtype=torch.uint16, device=device)
        _huff_encode_vec4_kernel[(n_chunks,)](
            chunk_i64, sm_i32, e2s_gpu, sc_gpu, sl_gpu,
            bit_tmp, lane_words, n_chunks,
            LANES=HUFF_LANES, GROUPS_PER_LANE=HUFF_GPL, MAX_WORDS=HUFF_MAX_WORDS, num_warps=4,
        )

        # Guarantee >= 2 words/lane per chunk so 64-bit preload never reads past chunk boundary.
        chunk_maxw = lane_words.to(torch.int32).view(n_chunks, HUFF_LANES).max(dim=1).values.clamp_min(2)
        chunk_u32_lens = HUFF_CHUNK_SM_I32 + chunk_maxw * HUFF_LANES
        chunk_u32_off = torch.empty(n_chunks + 1, dtype=torch.int32, device=device)
        chunk_u32_off[0] = 0
        chunk_u32_off[1:] = chunk_u32_lens.cumsum(0)
        chunk_u32_off_cpu = chunk_u32_off.cpu().tolist()
        total_chunk_u32 = int(chunk_u32_off_cpu[-1])
        chunks_nbytes = total_chunk_u32 * 4

        # Verify strictly shrinking in-place wave invariant & genuine savings over 4-bit (~0.751).
        tail_chunks = 1
        for c in range(1, n_chunks + 1):
            if chunk_u32_off_cpu[c] * 4 <= _TAIL_BUDGET_BYTES:
                tail_chunks = c
            else:
                break
        if tail_chunks < n_chunks:
            for c in range(tail_chunks + 1, n_chunks + 1):
                if chunk_u32_off_cpu[c] * 4 > (c - 1) * HUFF_CHUNK_OUT_BYTES:
                    return None
        if chunks_nbytes >= int(chunked_elems * 2 * 0.735):
            return None

        # 3. Collect escaped indices & verbatim BF16 values (sliced).
        idx_parts = []
        val_parts = []
        for s in range(0, chunked_elems, step):
            s_end = min(chunked_elems, s + step)
            sub = chunk_i16[s:s_end]
            exp_s = ((sub.to(torch.int32) & 0xFFFF) >> 7) & 0xFF
            esc_local = torch.nonzero(e2s_gpu[exp_s] == 15, as_tuple=False).flatten()
            if esc_local.numel() > 0:
                idx_parts.append((esc_local.to(torch.int32) + s).cpu())
                val_parts.append(sub.index_select(0, esc_local).cpu())
        n_esc = sum(int(p.numel()) for p in idx_parts)

        # 4. Pack per-chunk [sm | interleaved compact_u32] into contiguous GPU buffer and copy to CPU.
        packed_chunks_u32 = torch.empty(total_chunk_u32, dtype=torch.uint32, device=device)
        _huff_pack_perchunk_kernel[(n_chunks,)](
            sm_i32, bit_tmp, lane_words, chunk_u32_off, chunk_maxw.to(torch.uint16),
            packed_chunks_u32, n_chunks,
            LANES=HUFF_LANES, GROUPS_PER_LANE=HUFF_GPL, MAX_WORDS=HUFF_MAX_WORDS, num_warps=4,
        )
        del sm_i32, bit_tmp, lane_words, chunk_maxw, chunk_u32_lens

        off_lut = chunks_nbytes
        off_coff = _align16(off_lut + 512)
        off_rem = _align16(off_coff + (n_chunks + 1) * 4)
        off_idx = _align16(off_rem + 2 * rem_elems)
        off_val = _align16(off_idx + 4 * n_esc)
        packed_nbytes = _align16(off_val + 2 * n_esc)

        packed = (
            allocator(packed_nbytes)
            if allocator is not None
            else _alloc_cpu_u8(packed_nbytes, pin_memory=pin_memory, pin_device=pin_device)
        )
        packed[:chunks_nbytes].copy_(packed_chunks_u32.view(torch.uint8))
        del packed_chunks_u32
        packed[off_lut : off_lut + 512].view(torch.uint16).copy_(lut_cpu)
        packed[off_coff : off_coff + (n_chunks + 1) * 4].view(torch.int32).copy_(chunk_u32_off.cpu())
        if rem_elems > 0:
            packed[off_rem : off_rem + 2 * rem_elems].copy_(flat_u8[chunked_elems * 2 : raw_nbytes].cpu())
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
            e_base=0,
            n_tiles=n_chunks,
            rem_elems=rem_elems,
            off_rem_exp4=off_rem,
            off_idx=off_idx,
            off_val=off_val,
            n_esc=n_esc,
            codec="huff8",
            chunks_nbytes=chunks_nbytes,
            off_lut=off_lut,
            off_coff=off_coff,
            tail_chunks=tail_chunks,
            chunk_u32_off_cpu=chunk_u32_off_cpu,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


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

    if e_base is None and bf16_weight_huffman_enabled():
        huff_blk = _compress_bf16_huff8_gpu(
            flat_u8,
            pin_memory=pin_memory,
            pin_device=pin_device,
            allocator=allocator,
        )
        if huff_blk is not None:
            return huff_blk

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
    if block.codec == "huff8":
        if block.chunk_u32_off_cpu is None:
            raise ValueError("huff8 CompressedBlock missing chunk_u32_off_cpu")
        tail_chunks = block.tail_chunks
        tail_bytes = block.chunk_u32_off_cpu[tail_chunks] * 4
        if scratch_u8.numel() < off_tail + tail_bytes:
            raise ValueError(f"scratch_u8 too small: need {off_tail + tail_bytes}, got {scratch_u8.numel()}")
        chunks_nbytes = block.chunks_nbytes
        meta_dst = scratch_u8[:meta_len]
        if meta_len > 0:
            sm_copy_u8(meta_dst, ring_flat_u8[chunks_nbytes : block.compressed_nbytes])

        rel_lut = block.off_lut - chunks_nbytes
        rel_coff = block.off_coff - chunks_nbytes
        lut_sc = meta_dst[rel_lut : rel_lut + 512].view(torch.uint16)
        coff_sc = meta_dst[rel_coff : rel_coff + (block.n_tiles + 1) * 4].view(torch.int32)

        use_triton = _HAS_TRITON and _is_real_cuda_tensor(ring_flat_u8) and _is_real_cuda_tensor(scratch_u8)
        if not use_triton:
            # Fallback via CPU decode if invoked on simgpu/CPU
            ring_flat_u8[: block.raw_nbytes].copy_(decompress_block_to_cpu(block).to(ring_flat_u8.device))
            return

        out_i64 = ring_flat_u8[: block.n_tiles * HUFF_CHUNK_OUT_BYTES].view(torch.int64)
        ring_u32 = ring_flat_u8[: block.raw_nbytes].view(torch.uint32)

        hi = block.n_tiles
        while hi > tail_chunks:
            lo = max(
                tail_chunks,
                (block.chunk_u32_off_cpu[hi] * 4 + HUFF_CHUNK_OUT_BYTES - 1) // HUFF_CHUNK_OUT_BYTES,
            )
            if lo >= hi:
                break
            nt = hi - lo
            _huff_decode_wave_kernel[(nt,)](
                out_i64,
                ring_u32,
                coff_sc,
                lut_sc,
                lo,
                nt,
                LANES=HUFF_LANES,
                GROUPS_PER_LANE=HUFF_GPL,
                num_warps=2,
            )
            hi = lo

        if hi > 0:
            hi_bytes = block.chunk_u32_off_cpu[hi] * 4
            tail_sc_u8 = scratch_u8[off_tail : off_tail + hi_bytes]
            sm_copy_u8(tail_sc_u8, ring_flat_u8[:hi_bytes])
            _huff_decode_wave_kernel[(hi,)](
                out_i64,
                tail_sc_u8.view(torch.uint32),
                coff_sc,
                lut_sc,
                0,
                hi,
                LANES=HUFF_LANES,
                GROUPS_PER_LANE=HUFF_GPL,
                num_warps=2,
            )

        if block.rem_elems > 0:
            rel_rem = block.off_rem_exp4 - chunks_nbytes
            rem_b = 2 * block.rem_elems
            dst_off = block.n_tiles * HUFF_CHUNK_OUT_BYTES
            sm_copy_u8(ring_flat_u8[dst_off : dst_off + rem_b], meta_dst[rel_rem : rel_rem + rem_b])

        if block.n_esc > 0:
            e = block.n_esc
            rel_idx = block.off_idx - chunks_nbytes
            rel_val = block.off_val - chunks_nbytes
            esc_idx = meta_dst[rel_idx : rel_idx + 4 * e].view(torch.int32)
            esc_val = meta_dst[rel_val : rel_val + 2 * e].view(torch.int16)
            out_i16 = ring_flat_u8[: block.raw_nbytes].view(torch.int16)
            block_esc = 1024
            _patch_escapes_kernel[(triton.cdiv(e, block_esc),)](
                out_i16, esc_idx, esc_val, e, BLOCK=block_esc, num_warps=4,
            )
        return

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
    if block.codec == "huff8":
        import numpy as np

        packed_u32 = block.packed[: block.chunks_nbytes].view(torch.uint32).numpy()
        lut = block.packed[block.off_lut : block.off_lut + 512].view(torch.uint16).numpy()
        coff = block.chunk_u32_off_cpu
        if coff is None:
            coff = block.packed[block.off_coff : block.off_coff + (block.n_tiles + 1) * 4].view(torch.int32).tolist()
        out_u16 = out[: block.n_tiles * HUFF_CHUNK_OUT_BYTES].view(torch.uint16).numpy().reshape(
            block.n_tiles, HUFF_GPL, HUFF_LANES, 4
        )
        lanes = np.arange(HUFF_LANES, dtype=np.int64)
        for cid in range(block.n_tiles):
            cbase = coff[cid]
            max_w = (coff[cid + 1] - cbase - HUFF_CHUNK_SM_I32) // HUFF_LANES
            sm_chunk = packed_u32[cbase : cbase + HUFF_CHUNK_SM_I32].reshape(HUFF_GPL, HUFF_LANES)
            bit_base = cbase + HUFF_CHUNK_SM_I32
            w0 = packed_u32[bit_base + lanes].astype(np.uint64)
            w1 = packed_u32[bit_base + HUFF_LANES + lanes].astype(np.uint64)
            bitbuf = w0 | (w1 << np.uint64(32))
            nbits = np.full(HUFF_LANES, 64, dtype=np.int32)
            w_idx = np.full(HUFF_LANES, 2, dtype=np.int64)
            for g in range(HUFF_GPL):
                sm4 = sm_chunk[g]
                for sub in range(4):
                    t = lut[bitbuf & np.uint64(0xFF)].astype(np.uint32)
                    exp = t & np.uint32(0xFF)
                    cl = (t >> np.uint32(8)).astype(np.int32)
                    bitbuf >>= cl.astype(np.uint64)
                    nbits -= cl
                    s = (sm4 >> np.uint32(8 * sub)) & np.uint32(0xFF)
                    out_u16[cid, g, :, sub] = (((s & np.uint32(0x80)) << np.uint32(8)) | (exp << np.uint32(7)) | (s & np.uint32(0x7F))).astype(np.uint16)
                if g < HUFF_GPL - 1:
                    need = (nbits <= 32) & (w_idx < max_w)
                    if np.any(need):
                        nxt = packed_u32[bit_base + w_idx[need] * HUFF_LANES + lanes[need]].astype(np.uint64)
                        bitbuf[need] |= nxt << nbits[need].astype(np.uint64)
                        nbits[need] += 32
                        w_idx[need] += 1
        if block.rem_elems > 0:
            rem_b = 2 * block.rem_elems
            dst_off = block.n_tiles * HUFF_CHUNK_OUT_BYTES
            out[dst_off : dst_off + rem_b].copy_(block.packed[block.off_rem_exp4 : block.off_rem_exp4 + rem_b])
        if block.n_esc > 0:
            e = block.n_esc
            esc_idx = block.packed[block.off_idx : block.off_idx + 4 * e].view(torch.int32).to(torch.int64)
            esc_val = block.packed[block.off_val : block.off_val + 2 * e].view(torch.int16)
            out.view(torch.int16).index_copy_(0, esc_idx, esc_val)
        return out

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


# ---------------------------------------------------------------------------
# Per-Tile 4-bit Lossless BF16 Activation Codec (zero host sync, GPU-resident)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PerTileLayout:
    """Fixed-size layout for one dynamically-packed BF16 activation tensor (zero host sync).

    Layout inside ``packed_u8[:packed_nbytes]``:
      [0 .. tiled_nbytes)            : n_tiles * 1536B ([1024B sm | 512B exp4] per 1024-elem tile)
      [off_ebase .. off_rem)         : uint8[n_tiles] per-tile e_base (16B-aligned)
      [off_rem .. off_hdr)           : raw BF16 bytes for trailing <1024 elements (16B-aligned)
      [off_hdr .. off_idx)           : int32[4] header ([0]=n_esc atomic counter, [1]=overflow flag)
      [off_idx .. off_val)           : int32[max_esc] escaped element indices (16B-aligned)
      [off_val .. packed_nbytes)     : int16[max_esc] raw BF16 escaped values (16B-aligned)
    """

    raw_nbytes: int
    n_elems: int
    n_tiles: int
    rem_elems: int
    max_esc: int
    tiled_nbytes: int
    off_ebase: int
    off_rem: int
    off_hdr: int
    off_idx: int
    off_val: int
    packed_nbytes: int

    @property
    def meta_nbytes(self) -> int:
        return self.packed_nbytes - self.tiled_nbytes

    @property
    def scratch_nbytes(self) -> int:
        tail_bytes = _tail_limit_tiles(self.n_tiles) * TILE_IN_BYTES
        return _align16(self.meta_nbytes) + _align16(tail_bytes)


def pertile_packed_layout(n_elems: int, esc_frac: float = 0.01) -> Optional[PerTileLayout]:
    """Return a fixed ``PerTileLayout`` if 4-bit packing strictly shrinks this BF16 tensor, else ``None``."""
    n_elems = int(n_elems)
    if n_elems < 4 * TILE_ELEMS:
        return None
    raw_nbytes = n_elems * 2
    n_tiles = n_elems // TILE_ELEMS
    rem_elems = n_elems - n_tiles * TILE_ELEMS
    tiled_nbytes = n_tiles * TILE_IN_BYTES
    off_ebase = tiled_nbytes
    off_rem = _align16(off_ebase + n_tiles)
    off_hdr = _align16(off_rem + 2 * rem_elems)
    off_idx = off_hdr + 16
    max_esc = max(256, int(n_elems * float(esc_frac)))
    off_val = _align16(off_idx + 4 * max_esc)
    packed_nbytes = _align16(off_val + 2 * max_esc)
    if packed_nbytes >= raw_nbytes:
        return None
    return PerTileLayout(
        raw_nbytes=raw_nbytes,
        n_elems=n_elems,
        n_tiles=n_tiles,
        rem_elems=rem_elems,
        max_esc=max_esc,
        tiled_nbytes=tiled_nbytes,
        off_ebase=off_ebase,
        off_rem=off_rem,
        off_hdr=off_hdr,
        off_idx=off_idx,
        off_val=off_val,
        packed_nbytes=packed_nbytes,
    )


@torch.no_grad()
def pack_bf16_pertile(src_u8: torch.Tensor, dst_u8: torch.Tensor, layout: PerTileLayout) -> None:
    """Pack a contiguous 1D uint8 view of BF16 activations into ``dst_u8[:layout.packed_nbytes]``.

    100% GPU-resident with zero host synchronization; writes ``[n_esc, overflow_flag]`` into
    ``dst_u8[layout.off_hdr : layout.off_hdr + 16]``.
    """
    hdr_i32 = dst_u8[layout.off_hdr : layout.off_hdr + 16].view(torch.int32)
    hdr_i32.zero_()
    ebase_u8 = dst_u8[layout.off_ebase : layout.off_ebase + layout.n_tiles]
    esc_idx = dst_u8[layout.off_idx : layout.off_idx + 4 * layout.max_esc].view(torch.int32)
    esc_val = dst_u8[layout.off_val : layout.off_val + 2 * layout.max_esc].view(torch.int16)

    use_triton = (
        _HAS_TRITON
        and _is_real_cuda_tensor(src_u8)
        and _is_real_cuda_tensor(dst_u8)
        and (src_u8.data_ptr() % 8 == 0)
        and (dst_u8.data_ptr() % 8 == 0)
    )
    if use_triton and layout.n_tiles > 0:
        tiled_raw = layout.n_tiles * TILE_OUT_BYTES
        _pack_bf16_4bit_pertile_kernel[(layout.n_tiles,)](
            src_u8[:tiled_raw].view(torch.int64),
            dst_u8[: layout.tiled_nbytes].view(torch.int64),
            dst_u8[: layout.tiled_nbytes].view(torch.int32),
            ebase_u8,
            hdr_i32,
            esc_idx,
            esc_val,
            layout.n_tiles,
            layout.max_esc,
            LANES=TILE_LANES,
            num_warps=4,
        )
    elif layout.n_tiles > 0:
        # Pure PyTorch fallback (CPU / simgpu / non-8B-aligned)
        tiled_elems = layout.n_tiles * TILE_ELEMS
        i16 = src_u8[: tiled_elems * 2].view(torch.int16).view(layout.n_tiles, TILE_ELEMS)
        u16 = i16.to(torch.int32) & 0xFFFF
        exp = (u16 >> 7) & 0xFF
        tmax = exp.max(dim=1, keepdim=True).values
        tot_nz = (exp != 0).sum(dim=1, keepdim=True).clamp_min(1)
        mean_e = (exp.sum(dim=1, keepdim=True) + (tot_nz // 2)) // tot_nz
        eb = torch.minimum(tmax - 13, mean_e - 6).clamp(0, 242)
        ebase_u8.copy_(eb.squeeze(1).to(torch.uint8))
        sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
        d = exp - eb
        is_zero = exp == 0
        in_win = (d >= 0) & (d < 14)
        is_esc = (~is_zero) & (~in_win)
        code = torch.where(is_zero, 14, torch.where(in_win, d, 15)).to(torch.uint8)
        exp4 = code[:, 0::2] | (code[:, 1::2] << 4)
        tiles = torch.cat((sm, exp4), dim=1).reshape(-1)
        dst_u8[: layout.tiled_nbytes].copy_(tiles)
        esc_pos = torch.nonzero(is_esc.reshape(-1), as_tuple=False).flatten()
        n_esc = int(esc_pos.numel())
        hdr_i32[0] = n_esc
        if n_esc > layout.max_esc:
            hdr_i32[1] = 1
            n_write = layout.max_esc
        else:
            n_write = n_esc
        if n_write > 0:
            esc_idx[:n_write].copy_(esc_pos[:n_write].to(torch.int32))
            esc_val[:n_write].copy_(i16.reshape(-1).index_select(0, esc_pos[:n_write]))

    if layout.rem_elems > 0:
        rem_b = 2 * layout.rem_elems
        sm_copy_u8(
            dst_u8[layout.off_rem : layout.off_rem + rem_b],
            src_u8[layout.n_tiles * TILE_OUT_BYTES : layout.raw_nbytes],
        )


@torch.no_grad()
def unpack_bf16_pertile_inplace(
    ring_u8: torch.Tensor,
    packed_off: int,
    raw_off: int,
    layout: PerTileLayout,
    scratch_u8: torch.Tensor,
) -> None:
    """Unpack ``ring_u8[packed_off : packed_off + layout.packed_nbytes]`` into
    ``ring_u8[raw_off : raw_off + layout.raw_nbytes]`` in-place with zero overlap.

    Requires ``packed_off <= raw_off`` (guaranteed by reverse tensor order in a coalesced ring).
    Zero host synchronization: reads runtime ``n_esc`` directly on GPU.
    """
    if packed_off > raw_off:
        raise ValueError(f"packed_off ({packed_off}) must be <= raw_off ({raw_off}) for in-place unpack")
    if scratch_u8.numel() < layout.scratch_nbytes:
        raise ValueError(f"scratch buffer too small ({scratch_u8.numel()} < {layout.scratch_nbytes})")

    tiled_nbytes = layout.tiled_nbytes
    meta_nbytes = layout.meta_nbytes
    disjoint = (packed_off + layout.packed_nbytes) <= raw_off
    if disjoint:
        # Fast path: packed source and raw destination do not overlap at all (true for almost
        # every tensor after index 0 in reverse order) -> 0 sm_copy + single unpack launch!
        meta_src = ring_u8[packed_off + tiled_nbytes : packed_off + layout.packed_nbytes]
    else:
        # Overlapping path: rescue metadata into scratch before writes touch its region.
        meta_src = scratch_u8[:meta_nbytes]
        sm_copy_u8(meta_src, ring_u8[packed_off + tiled_nbytes : packed_off + layout.packed_nbytes])

    ebase_sc = meta_src[: layout.n_tiles]
    off_tail = _align16(meta_nbytes)
    tail_tiles = _tail_limit_tiles(layout.n_tiles)

    src_tiles_u8 = ring_u8[packed_off : packed_off + tiled_nbytes]
    dst_tiles_u8 = ring_u8[raw_off : raw_off + layout.n_tiles * TILE_OUT_BYTES]

    use_triton = (
        _HAS_TRITON
        and _is_real_cuda_tensor(ring_u8)
        and (src_tiles_u8.data_ptr() % 8 == 0)
        and (dst_tiles_u8.data_ptr() % 8 == 0)
        and (disjoint or scratch_u8.data_ptr() % 8 == 0)
    )

    # 2. Unpack full 1024-element tiles (single launch if disjoint, else disjoint right-to-left 3/4-waves).
    if layout.n_tiles > 0:
        if use_triton:
            dst_i64 = dst_tiles_u8.view(torch.int64)
            src_i64 = src_tiles_u8.view(torch.int64)
            src_i32 = src_tiles_u8.view(torch.int32)
            if disjoint:
                _unpack_bf16_4bit_pertile_kernel[(layout.n_tiles,)](
                    dst_i64,
                    src_i64,
                    src_i32,
                    ebase_sc,
                    0,
                    layout.n_tiles,
                    LANES=TILE_LANES,
                    src_is_scratch=False,
                    num_warps=4,
                )
            else:
                tail_sc_u8 = scratch_u8[off_tail : off_tail + tail_tiles * TILE_IN_BYTES]
                sc_i64 = tail_sc_u8.view(torch.int64)
                sc_i32 = tail_sc_u8.view(torch.int32)

                hi = layout.n_tiles
                while hi > tail_tiles:
                    lo = max(tail_tiles, (3 * hi + 3) // 4)
                    if lo >= hi:
                        break
                    nt = hi - lo
                    _unpack_bf16_4bit_pertile_kernel[(nt,)](
                        dst_i64,
                        src_i64,
                        src_i32,
                        ebase_sc,
                        lo,
                        nt,
                        LANES=TILE_LANES,
                        src_is_scratch=False,
                        num_warps=4,
                    )
                    hi = lo

                if hi > 0:
                    hi_bytes = hi * TILE_IN_BYTES
                    sm_copy_u8(tail_sc_u8[:hi_bytes], src_tiles_u8[:hi_bytes])
                    _unpack_bf16_4bit_pertile_kernel[(hi,)](
                        dst_i64,
                        sc_i64,
                        sc_i32,
                        ebase_sc,
                        0,
                        hi,
                        LANES=TILE_LANES,
                        src_is_scratch=True,
                        num_warps=4,
                    )
        else:
            # Pure PyTorch fallback
            def _unpack_slice(s_u8: torch.Tensor, d_u8: torch.Tensor, eb_slice: torch.Tensor, nt: int):
                t = s_u8.view(nt, TILE_IN_BYTES)
                sm = t[:, :TILE_ELEMS].to(torch.int32)
                ep = t[:, TILE_ELEMS:].to(torch.int32)
                c = torch.empty((nt, TILE_ELEMS), dtype=torch.int32, device=s_u8.device)
                c[:, 0::2] = ep & 0x0F
                c[:, 1::2] = (ep >> 4) & 0x0F
                eb_col = eb_slice.to(torch.int32).unsqueeze(1)
                exp = torch.where(c == 14, 0, c + eb_col)
                u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
                d_u8.view(torch.int16).copy_(u16.to(torch.int16).reshape(-1))

            if disjoint:
                _unpack_slice(src_tiles_u8, dst_tiles_u8, ebase_sc, layout.n_tiles)
            else:
                hi = layout.n_tiles
                while hi > tail_tiles:
                    lo = max(tail_tiles, (3 * hi + 3) // 4)
                    if lo >= hi:
                        break
                    _unpack_slice(
                        src_tiles_u8[lo * TILE_IN_BYTES : hi * TILE_IN_BYTES],
                        dst_tiles_u8[lo * TILE_OUT_BYTES : hi * TILE_OUT_BYTES],
                        ebase_sc[lo:hi],
                        hi - lo,
                    )
                    hi = lo
                if hi > 0:
                    hi_bytes = hi * TILE_IN_BYTES
                    tail_sc_u8 = scratch_u8[off_tail : off_tail + hi_bytes]
                    tail_sc_u8.copy_(src_tiles_u8[:hi_bytes])
                    _unpack_slice(tail_sc_u8, dst_tiles_u8[: hi * TILE_OUT_BYTES], ebase_sc[:hi], hi)

    # 3. Restore trailing <1024-elem raw remainder (if any).
    if layout.rem_elems > 0:
        rel_rem = layout.off_rem - tiled_nbytes
        rem_b = 2 * layout.rem_elems
        sm_copy_u8(
            ring_u8[raw_off + layout.n_tiles * TILE_OUT_BYTES : raw_off + layout.raw_nbytes],
            meta_src[rel_rem : rel_rem + rem_b],
        )

    # 4. Patch all escaped elements on GPU (zero host sync).
    rel_hdr = layout.off_hdr - tiled_nbytes
    rel_idx = layout.off_idx - tiled_nbytes
    rel_val = layout.off_val - tiled_nbytes
    hdr_sc = meta_src[rel_hdr : rel_hdr + 16].view(torch.int32)
    idx_sc = meta_src[rel_idx : rel_idx + 4 * layout.max_esc].view(torch.int32)
    val_sc = meta_src[rel_val : rel_val + 2 * layout.max_esc].view(torch.int16)
    out_i16 = ring_u8[raw_off : raw_off + layout.raw_nbytes].view(torch.int16)
    if use_triton:
        block_esc = 1024
        _patch_escapes_dynamic_kernel[(triton.cdiv(layout.max_esc, block_esc),)](
            out_i16,
            hdr_sc,
            idx_sc,
            val_sc,
            layout.max_esc,
            BLOCK=block_esc,
            num_warps=4,
        )
    else:
        n_esc = min(int(hdr_sc[0].item()), layout.max_esc)
        if n_esc > 0:
            out_i16.index_copy_(0, idx_sc[:n_esc].to(torch.int64), val_sc[:n_esc])


@torch.no_grad()
def unpack_bf16_pertile_outofplace(
    packed_u8: torch.Tensor,
    dst_raw_u8: torch.Tensor,
    layout: PerTileLayout,
) -> None:
    """Unpack ``packed_u8[:layout.packed_nbytes]`` into a disjoint ``dst_raw_u8[:layout.raw_nbytes]``.

    Always 100% non-overlapping: zero ``sm_copy`` metadata/tail copies, zero multi-wave launches,
    zero scratch buffer — just 1 tile-unpack kernel + 1 dynamic escape-patch kernel.
    """
    tiled_nbytes = layout.tiled_nbytes
    src_tiles_u8 = packed_u8[:tiled_nbytes]
    dst_tiles_u8 = dst_raw_u8[: layout.n_tiles * TILE_OUT_BYTES]
    meta_src = packed_u8[tiled_nbytes : layout.packed_nbytes]
    ebase_u8 = meta_src[: layout.n_tiles]

    use_triton = (
        _HAS_TRITON
        and _is_real_cuda_tensor(packed_u8)
        and _is_real_cuda_tensor(dst_raw_u8)
        and (src_tiles_u8.data_ptr() % 8 == 0)
        and (dst_tiles_u8.data_ptr() % 8 == 0)
    )

    if layout.n_tiles > 0:
        if use_triton:
            _unpack_bf16_4bit_pertile_kernel[(layout.n_tiles,)](
                dst_tiles_u8.view(torch.int64),
                src_tiles_u8.view(torch.int64),
                src_tiles_u8.view(torch.int32),
                ebase_u8,
                0,
                layout.n_tiles,
                LANES=TILE_LANES,
                src_is_scratch=False,
                num_warps=4,
            )
        else:
            t = src_tiles_u8.view(layout.n_tiles, TILE_IN_BYTES)
            sm = t[:, :TILE_ELEMS].to(torch.int32)
            ep = t[:, TILE_ELEMS:].to(torch.int32)
            c = torch.empty((layout.n_tiles, TILE_ELEMS), dtype=torch.int32, device=packed_u8.device)
            c[:, 0::2] = ep & 0x0F
            c[:, 1::2] = (ep >> 4) & 0x0F
            eb_col = ebase_u8.to(torch.int32).unsqueeze(1)
            exp = torch.where(c == 14, 0, c + eb_col)
            u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
            dst_tiles_u8.view(torch.int16).copy_(u16.to(torch.int16).reshape(-1))

    if layout.rem_elems > 0:
        rel_rem = layout.off_rem - tiled_nbytes
        rem_b = 2 * layout.rem_elems
        sm_copy_u8(
            dst_raw_u8[layout.n_tiles * TILE_OUT_BYTES : layout.raw_nbytes],
            meta_src[rel_rem : rel_rem + rem_b],
        )

    rel_hdr = layout.off_hdr - tiled_nbytes
    rel_idx = layout.off_idx - tiled_nbytes
    rel_val = layout.off_val - tiled_nbytes
    hdr_sc = meta_src[rel_hdr : rel_hdr + 16].view(torch.int32)
    idx_sc = meta_src[rel_idx : rel_idx + 4 * layout.max_esc].view(torch.int32)
    val_sc = meta_src[rel_val : rel_val + 2 * layout.max_esc].view(torch.int16)
    out_i16 = dst_raw_u8[: layout.raw_nbytes].view(torch.int16)
    if use_triton:
        block_esc = 1024
        _patch_escapes_dynamic_kernel[(triton.cdiv(layout.max_esc, block_esc),)](
            out_i16,
            hdr_sc,
            idx_sc,
            val_sc,
            layout.max_esc,
            BLOCK=block_esc,
            num_warps=4,
        )
    else:
        n_esc = min(int(hdr_sc[0].item()), layout.max_esc)
        if n_esc > 0:
            out_i16.index_copy_(0, idx_sc[:n_esc].to(torch.int64), val_sc[:n_esc])


# ---------------------------------------------------------------------------
# Per-Chunk Zero-Sync 8-bit Canonical Huffman Activation Codec (act_huff8)
# ---------------------------------------------------------------------------
# Targets large, regular BF16 activations (e.g. Krea 2 fused SwiGLU `mgu`, >36M elems) where
# centered per-chunk relative exponents (`eb = mean_e - 9`, 14 window values + zero + escape)
# have ~2.7-2.8 bit entropy across all layers and compress to ~70-71% (vs ~76.2% for 4-bit)
# with zero host sync, zero extra VRAM (reuses idle `_raw_work_buf` during FWD), and a single
# disjoint out-of-place unpack launch during BWD.

_ACT_HUFF8_SHIFT = 9
# Calibrated on real Krea 2 Blocks 0/14/27 activations (Kraft sum = 1.0 exactly: 2x2b, 3x3b, 3x5b, 8x8b).
_ACT_HUFF8_PRIOR_COUNTS = [
    8, 16, 32, 63, 119, 223, 418, 786, 1451, 2487, 2803, 1267, 263, 45, 1, 19
]
_ACT_HUFF8_CODES_LSB, _ACT_HUFF8_LENS, _ACT_HUFF8_LUT_SYM = _build_length_limited_huffman(
    _ACT_HUFF8_PRIOR_COUNTS, max_bits=8
)
_ACT_HUFF8_DEV_TABLES: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def act_huff8_enabled() -> bool:
    """True when zero-sync 8-bit Huffman compression for large SwiGLU activations is enabled."""
    env = os.environ.get("FIZGIG_ACT_HUFF8", "").strip().lower()
    if env in ("0", "off", "false", "none"):
        return False
    if env in ("1", "on", "true"):
        return True
    return _HAS_TRITON


def _get_act_huff8_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tbl = _ACT_HUFF8_DEV_TABLES.get(device)
    if tbl is None:
        sc = torch.tensor(_ACT_HUFF8_CODES_LSB, dtype=torch.uint16, device=device)
        sl = torch.tensor(_ACT_HUFF8_LENS, dtype=torch.uint8, device=device)
        lut = torch.tensor(_ACT_HUFF8_LUT_SYM, dtype=torch.uint16, device=device)
        tbl = (sc, sl, lut)
        _ACT_HUFF8_DEV_TABLES[device] = tbl
    return tbl


@dataclass(frozen=True)
class PerChunkHuffLayout:
    """Fixed-size layout for one dynamically Huffman-packed BF16 activation tensor (zero host sync).

    Layout inside ``packed_u8[:packed_nbytes]``:
      [0 .. sm_nbytes)               : n_chunks * 65536B incompressible sign+mantissa (uint32)
      [off_bits .. off_ebase)        : max_bit_words * 512B interleaved Huffman bitstreams (uint32)
      [off_ebase .. off_cmeta)       : uint8[n_chunks] per-chunk base exponent (16B-aligned)
      [off_cmeta .. off_rem)         : int32[n_chunks * 2] per-chunk (bit_off, chunk_maxw) (16B-aligned)
      [off_rem .. off_hdr)           : raw BF16 bytes for trailing <65536 elements (16B-aligned)
      [off_hdr .. off_idx)           : int32[4] header ([0]=n_esc, [1]=overflow_flag, [2]=bit_words_used)
      [off_idx .. off_val)           : int32[max_esc] escaped element indices (16B-aligned)
      [off_val .. packed_nbytes)     : int16[max_esc] raw BF16 escaped values (16B-aligned)
    """

    raw_nbytes: int
    n_elems: int
    n_chunks: int
    rem_elems: int
    max_esc: int
    max_bit_words: int
    sm_nbytes: int
    off_bits: int
    off_ebase: int
    off_cmeta: int
    off_rem: int
    off_hdr: int
    off_idx: int
    off_val: int
    packed_nbytes: int

    @property
    def work_nbytes(self) -> int:
        bit_tmp = self.n_chunks * HUFF_LANES * HUFF_MAX_WORDS * 4
        lw_bytes = self.n_chunks * HUFF_LANES * 2
        return _align16(bit_tmp) + _align16(lw_bytes)


def perchunk_huff8_layout(
    n_elems: int,
    *,
    avg_words_cap: int = 51,
    esc_frac: float = 0.004,
) -> Optional[PerChunkHuffLayout]:
    """Return a fixed ``PerChunkHuffLayout`` if 8-bit Huffman strictly beats 4-bit (~76%), else ``None``."""
    n_elems = int(n_elems)
    if n_elems < 4 * HUFF_CHUNK_ELEMS:
        return None
    raw_nbytes = n_elems * 2
    n_chunks = n_elems // HUFF_CHUNK_ELEMS
    rem_elems = n_elems - n_chunks * HUFF_CHUNK_ELEMS
    sm_nbytes = n_chunks * HUFF_CHUNK_ELEMS
    max_bit_words = max(2 * n_chunks, n_chunks * int(avg_words_cap))
    off_bits = sm_nbytes
    off_ebase = _align16(off_bits + max_bit_words * HUFF_LANES * 4)
    off_cmeta = _align16(off_ebase + n_chunks)
    off_rem = _align16(off_cmeta + n_chunks * 8)
    off_hdr = _align16(off_rem + 2 * rem_elems)
    off_idx = off_hdr + 16
    max_esc = max(256, int(n_elems * float(esc_frac)))
    off_val = _align16(off_idx + 4 * max_esc)
    packed_nbytes = _align16(off_val + 2 * max_esc)
    if packed_nbytes >= int(raw_nbytes * 0.745):
        return None
    return PerChunkHuffLayout(
        raw_nbytes=raw_nbytes,
        n_elems=n_elems,
        n_chunks=n_chunks,
        rem_elems=rem_elems,
        max_esc=max_esc,
        max_bit_words=max_bit_words,
        sm_nbytes=sm_nbytes,
        off_bits=off_bits,
        off_ebase=off_ebase,
        off_cmeta=off_cmeta,
        off_rem=off_rem,
        off_hdr=off_hdr,
        off_idx=off_idx,
        off_val=off_val,
        packed_nbytes=packed_nbytes,
    )


if _HAS_TRITON:
    @triton.jit
    def _pack_act_huff8_encode_kernel(
        src_i64_ptr,            # int64[n_chunks * LANES * GPL]: 4 BF16 elems per load
        dst_sm_i32_ptr,         # int32[n_chunks * LANES * GPL]: 4 sm bytes per store
        ebase_u8_ptr,           # uint8[n_chunks]
        sc_ptr,                 # uint16[16]
        sl_ptr,                 # uint8[16]
        work_u32_ptr,           # uint32[n_chunks * LANES * MAX_WORDS]
        lane_words_ptr,         # uint16[n_chunks * LANES]
        hdr_i32_ptr,            # int32[4]: [0]=atomic n_esc, [1]=overflow_flag
        esc_idx_ptr,            # int32[max_esc]
        esc_val_ptr,            # int16[max_esc]
        n_chunks,
        max_esc,
        SHIFT: tl.constexpr,
        LANES: tl.constexpr,
        GROUPS_PER_LANE: tl.constexpr,
        MAX_WORDS: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        if cid >= n_chunks:
            return
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES).to(tl.int64)
        base_g = cid * (LANES * GROUPS_PER_LANE)
        work_chunk_base = cid * (MAX_WORDS * LANES)

        # Pass 1: sample 8 evenly spaced groups (4096 elems) to compute centered chunk base exponent.
        sum_e = tl.zeros((), dtype=tl.int32)
        cnt_nz = tl.zeros((), dtype=tl.int32)
        for gs in range(0, GROUPS_PER_LANE, 16):
            w = tl.load(src_i64_ptr + base_g + gs * LANES + lane).to(tl.uint64)
            e0 = ((w >> 7) & 0xFF).to(tl.int32)
            e1 = ((w >> 23) & 0xFF).to(tl.int32)
            e2 = ((w >> 39) & 0xFF).to(tl.int32)
            e3 = ((w >> 55) & 0xFF).to(tl.int32)
            sum_e += tl.sum(e0 + e1 + e2 + e3, axis=0)
            cnt_nz += tl.sum(
                (e0 != 0).to(tl.int32)
                + (e1 != 0).to(tl.int32)
                + (e2 != 0).to(tl.int32)
                + (e3 != 0).to(tl.int32),
                axis=0,
            )
        mean_e = (sum_e + (cnt_nz // 2)) // tl.maximum(cnt_nz, 1)
        eb = tl.minimum(tl.maximum(mean_e - SHIFT, 0), 242)
        tl.store(ebase_u8_ptr + cid, eb.to(tl.uint8))

        # Pass 2: stream all 128 groups -> write sm4 directly + Huffman-encode exponents into workspace.
        bitbuf = tl.zeros((LANES,), dtype=tl.uint64)
        nbits = tl.zeros((LANES,), dtype=tl.int32)
        wpos = tl.zeros((LANES,), dtype=tl.int32)

        for g in range(GROUPS_PER_LANE):
            g_idx = base_g + g * LANES + lane
            w = tl.load(src_i64_ptr + g_idx, eviction_policy="evict_first").to(tl.uint64)
            u0 = (w & 0xFFFF).to(tl.uint32)
            u1 = ((w >> 16) & 0xFFFF).to(tl.uint32)
            u2 = ((w >> 32) & 0xFFFF).to(tl.uint32)
            u3 = ((w >> 48) & 0xFFFF).to(tl.uint32)

            s0 = ((u0 >> 8) & 0x80) | (u0 & 0x7F)
            s1 = ((u1 >> 8) & 0x80) | (u1 & 0x7F)
            s2 = ((u2 >> 8) & 0x80) | (u2 & 0x7F)
            s3 = ((u3 >> 8) & 0x80) | (u3 & 0x7F)
            sm4 = (s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)).to(tl.int32)
            tl.store(dst_sm_i32_ptr + g_idx, sm4, eviction_policy="evict_first")

            e0 = ((u0 >> 7) & 0xFF).to(tl.int32); d0 = e0 - eb
            z0 = e0 == 0; ok0 = (d0 >= 0) & (d0 < 14); esc0 = (~z0) & (~ok0)
            c0 = tl.where(z0, 14, tl.where(ok0, d0, 15))
            bitbuf = bitbuf | (tl.load(sc_ptr + c0, eviction_policy="evict_last").to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sl_ptr + c0, eviction_policy="evict_last").to(tl.int32)

            e1 = ((u1 >> 7) & 0xFF).to(tl.int32); d1 = e1 - eb
            z1 = e1 == 0; ok1 = (d1 >= 0) & (d1 < 14); esc1 = (~z1) & (~ok1)
            c1 = tl.where(z1, 14, tl.where(ok1, d1, 15))
            bitbuf = bitbuf | (tl.load(sc_ptr + c1, eviction_policy="evict_last").to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sl_ptr + c1, eviction_policy="evict_last").to(tl.int32)

            e2 = ((u2 >> 7) & 0xFF).to(tl.int32); d2 = e2 - eb
            z2 = e2 == 0; ok2 = (d2 >= 0) & (d2 < 14); esc2 = (~z2) & (~ok2)
            c2 = tl.where(z2, 14, tl.where(ok2, d2, 15))
            bitbuf = bitbuf | (tl.load(sc_ptr + c2, eviction_policy="evict_last").to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sl_ptr + c2, eviction_policy="evict_last").to(tl.int32)

            e3 = ((u3 >> 7) & 0xFF).to(tl.int32); d3 = e3 - eb
            z3 = e3 == 0; ok3 = (d3 >= 0) & (d3 < 14); esc3 = (~z3) & (~ok3)
            c3 = tl.where(z3, 14, tl.where(ok3, d3, 15))
            bitbuf = bitbuf | (tl.load(sc_ptr + c3, eviction_policy="evict_last").to(tl.uint64) << nbits.to(tl.uint64))
            nbits = nbits + tl.load(sl_ptr + c3, eviction_policy="evict_last").to(tl.int32)

            flush = nbits >= 32
            tl.store(
                work_u32_ptr + work_chunk_base + wpos.to(tl.int64) * LANES + lane,
                (bitbuf & 0xFFFFFFFF).to(tl.uint32),
                mask=flush,
            )
            bitbuf = tl.where(flush, bitbuf >> 32, bitbuf)
            nbits = tl.where(flush, nbits - 32, nbits)
            wpos = wpos + flush.to(tl.int32)

            # Record rare escaped elements (~0.06% on mgu) with 1 scalar atomic + cumsum per group.
            ec = esc0.to(tl.int32) + esc1.to(tl.int32) + esc2.to(tl.int32) + esc3.to(tl.int32)
            grp_esc = tl.sum(ec, axis=0)
            if grp_esc > 0:
                base = tl.atomic_add(hdr_i32_ptr, grp_esc)
                if base + grp_esc > max_esc:
                    tl.store(hdr_i32_ptr + 1, 1)
                pos = base + tl.cumsum(ec, axis=0) - ec
                ebase_i = (g_idx * 4).to(tl.int32)
                tl.store(esc_idx_ptr + pos, ebase_i, mask=esc0 & (pos < max_esc))
                tl.store(esc_val_ptr + pos, u0.to(tl.int16), mask=esc0 & (pos < max_esc))
                pos = pos + esc0.to(tl.int32)
                tl.store(esc_idx_ptr + pos, ebase_i + 1, mask=esc1 & (pos < max_esc))
                tl.store(esc_val_ptr + pos, u1.to(tl.int16), mask=esc1 & (pos < max_esc))
                pos = pos + esc1.to(tl.int32)
                tl.store(esc_idx_ptr + pos, ebase_i + 2, mask=esc2 & (pos < max_esc))
                tl.store(esc_val_ptr + pos, u2.to(tl.int16), mask=esc2 & (pos < max_esc))
                pos = pos + esc2.to(tl.int32)
                tl.store(esc_idx_ptr + pos, ebase_i + 3, mask=esc3 & (pos < max_esc))
                tl.store(esc_val_ptr + pos, u3.to(tl.int16), mask=esc3 & (pos < max_esc))

        has_rem = nbits > 0
        tl.store(
            work_u32_ptr + work_chunk_base + wpos.to(tl.int64) * LANES + lane,
            (bitbuf & 0xFFFFFFFF).to(tl.uint32),
            mask=has_rem,
        )
        wpos = wpos + has_rem.to(tl.int32)
        tl.store(lane_words_ptr + cid * LANES + lane, wpos.to(tl.uint16))

    @triton.jit
    def _pack_act_huff8_compact_kernel(
        work_u32_ptr,           # uint32[n_chunks * LANES * MAX_WORDS]
        lane_words_ptr,         # uint16[n_chunks * LANES]
        dst_bits_u32_ptr,       # uint32[max_bit_words * LANES]
        cmeta_i32_ptr,          # int32[n_chunks * 2]: (bit_off, chunk_maxw)
        hdr_i32_ptr,            # int32[4]: [1]=overflow_flag, [2]=atomic bit_words_used
        n_chunks,
        max_bit_words,
        LANES: tl.constexpr,
        MAX_WORDS: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        if cid >= n_chunks:
            return
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES).to(tl.int64)
        nw = tl.load(lane_words_ptr + cid * LANES + lane).to(tl.int32)
        chunk_maxw = tl.maximum(tl.max(nw, axis=0), 2)
        bit_off = tl.atomic_add(hdr_i32_ptr + 2, chunk_maxw)
        if bit_off + chunk_maxw > max_bit_words:
            # Overflow: mark flag and write safe dummy (0, 2) metadata so unpack never reads OOB.
            tl.store(cmeta_i32_ptr + cid * 2, 0)
            tl.store(cmeta_i32_ptr + cid * 2 + 1, 2)
            tl.store(hdr_i32_ptr + 1, 1)
            return
        tl.store(cmeta_i32_ptr + cid * 2, bit_off)
        tl.store(cmeta_i32_ptr + cid * 2 + 1, chunk_maxw)
        src_base = cid * (MAX_WORDS * LANES) + lane
        dst_base = bit_off.to(tl.int64) * LANES + lane
        for w in range(chunk_maxw):
            bval = tl.load(work_u32_ptr + src_base + w * LANES, mask=(w < nw), other=0, eviction_policy="evict_first")
            tl.store(dst_bits_u32_ptr + dst_base + w * LANES, bval, eviction_policy="evict_first")

    @triton.jit
    def _unpack_act_huff8_outofplace_kernel(
        dst_i64_ptr,            # int64[n_chunks * LANES * GPL] output BF16
        src_sm_u32_ptr,         # uint32[n_chunks * LANES * GPL]
        src_bits_u32_ptr,       # uint32[max_bit_words * LANES]
        ebase_u8_ptr,           # uint8[n_chunks]
        cmeta_i32_ptr,          # int32[n_chunks * 2]: (bit_off, chunk_maxw)
        lut_u16_ptr,            # uint16[256]: (clen << 8) | sym
        n_chunks,
        LANES: tl.constexpr,
        GROUPS_PER_LANE: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        if cid >= n_chunks:
            return
        lane = tl.arange(0, LANES)
        lane = tl.max_contiguous(tl.multiple_of(lane, LANES), LANES).to(tl.int64)
        base_g = cid * (LANES * GROUPS_PER_LANE)
        eb = tl.load(ebase_u8_ptr + cid).to(tl.uint32)
        bit_off = tl.load(cmeta_i32_ptr + cid * 2).to(tl.int64)
        max_w = tl.load(cmeta_i32_ptr + cid * 2 + 1).to(tl.int64)
        bit_base = bit_off * LANES + lane

        w0 = tl.load(src_bits_u32_ptr + bit_base, eviction_policy="evict_first").to(tl.uint64)
        w1 = tl.load(src_bits_u32_ptr + bit_base + LANES, eviction_policy="evict_first").to(tl.uint64)
        bitbuf = w0 | (w1 << 32)
        nbits = tl.full((LANES,), 64, dtype=tl.int32)
        w_idx = tl.full((LANES,), 2, dtype=tl.int64)

        for g in range(GROUPS_PER_LANE):
            sm4 = tl.load(src_sm_u32_ptr + base_g + g * LANES + lane, eviction_policy="evict_first")

            t0 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            sym0 = t0 & 0xFF; cl0 = (t0 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl0.to(tl.uint64); nbits = nbits - cl0
            e0 = tl.where(sym0 == 14, 0, sym0 + eb)

            t1 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            sym1 = t1 & 0xFF; cl1 = (t1 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl1.to(tl.uint64); nbits = nbits - cl1
            e1 = tl.where(sym1 == 14, 0, sym1 + eb)

            t2 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            sym2 = t2 & 0xFF; cl2 = (t2 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl2.to(tl.uint64); nbits = nbits - cl2
            e2 = tl.where(sym2 == 14, 0, sym2 + eb)

            t3 = tl.load(lut_u16_ptr + (bitbuf & 0xFF).to(tl.int32), eviction_policy="evict_last").to(tl.uint32)
            sym3 = t3 & 0xFF; cl3 = (t3 >> 8).to(tl.int32)
            bitbuf = bitbuf >> cl3.to(tl.uint64); nbits = nbits - cl3
            e3 = tl.where(sym3 == 14, 0, sym3 + eb)

            if g < GROUPS_PER_LANE - 1:
                need = (nbits <= 32) & (w_idx < max_w)
                nxt = tl.load(
                    src_bits_u32_ptr + bit_base + w_idx * LANES,
                    mask=need,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint64)
                bitbuf = tl.where(need, bitbuf | (nxt << nbits.to(tl.uint64)), bitbuf)
                nbits = tl.where(need, nbits + 32, nbits)
                w_idx = w_idx + need.to(tl.int64)

            s0 = sm4 & 0xFF; s1 = (sm4 >> 8) & 0xFF; s2 = (sm4 >> 16) & 0xFF; s3 = (sm4 >> 24) & 0xFF
            b0 = ((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F)
            b1 = ((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F)
            b2 = ((s2 & 0x80) << 8) | (e2 << 7) | (s2 & 0x7F)
            b3 = ((s3 & 0x80) << 8) | (e3 << 7) | (s3 & 0x7F)
            out64 = (
                b0.to(tl.uint64)
                | (b1.to(tl.uint64) << 16)
                | (b2.to(tl.uint64) << 32)
                | (b3.to(tl.uint64) << 48)
            ).to(tl.int64)
            tl.store(dst_i64_ptr + base_g + g * LANES + lane, out64, eviction_policy="evict_first")


@torch.no_grad()
def pack_bf16_act_huff8(
    src_u8: torch.Tensor,
    dst_u8: torch.Tensor,
    layout: PerChunkHuffLayout,
    work_u8: Optional[torch.Tensor] = None,
) -> None:
    """Pack a contiguous 1D uint8 view of BF16 activations via zero-sync centered Huffman into
    ``dst_u8[:layout.packed_nbytes]``, reusing ``work_u8`` (e.g. idle ``_raw_work_buf``) for zero extra VRAM."""
    hdr_i32 = dst_u8[layout.off_hdr : layout.off_hdr + 16].view(torch.int32)
    hdr_i32.zero_()
    ebase_u8 = dst_u8[layout.off_ebase : layout.off_ebase + layout.n_chunks]
    cmeta_i32 = dst_u8[layout.off_cmeta : layout.off_cmeta + layout.n_chunks * 8].view(torch.int32)
    esc_idx = dst_u8[layout.off_idx : layout.off_idx + 4 * layout.max_esc].view(torch.int32)
    esc_val = dst_u8[layout.off_val : layout.off_val + 2 * layout.max_esc].view(torch.int16)
    dst_sm_i32 = dst_u8[: layout.sm_nbytes].view(torch.int32)
    dst_bits_u32 = dst_u8[layout.off_bits : layout.off_bits + layout.max_bit_words * HUFF_LANES * 4].view(torch.uint32)

    use_triton = (
        _HAS_TRITON
        and _is_real_cuda_tensor(src_u8)
        and _is_real_cuda_tensor(dst_u8)
        and (src_u8.data_ptr() % 8 == 0)
        and (dst_u8.data_ptr() % 8 == 0)
    )
    if use_triton and layout.n_chunks > 0:
        bit_tmp_bytes = _align16(layout.n_chunks * HUFF_LANES * HUFF_MAX_WORDS * 4)
        lw_bytes = layout.n_chunks * HUFF_LANES * 2
        if work_u8 is None or work_u8.numel() < layout.work_nbytes or (work_u8.data_ptr() % 8 != 0):
            work_u8 = torch.empty(layout.work_nbytes, dtype=torch.uint8, device=src_u8.device)
        work_u32 = work_u8[: layout.n_chunks * HUFF_LANES * HUFF_MAX_WORDS * 4].view(torch.uint32)
        lane_words = work_u8[bit_tmp_bytes : bit_tmp_bytes + lw_bytes].view(torch.uint16)
        sc_gpu, sl_gpu, _ = _get_act_huff8_tables(src_u8.device)
        chunked_raw = layout.n_chunks * HUFF_CHUNK_OUT_BYTES
        _pack_act_huff8_encode_kernel[(layout.n_chunks,)](
            src_u8[:chunked_raw].view(torch.int64),
            dst_sm_i32,
            ebase_u8,
            sc_gpu,
            sl_gpu,
            work_u32,
            lane_words,
            hdr_i32,
            esc_idx,
            esc_val,
            layout.n_chunks,
            layout.max_esc,
            SHIFT=_ACT_HUFF8_SHIFT,
            LANES=HUFF_LANES,
            GROUPS_PER_LANE=HUFF_GPL,
            MAX_WORDS=HUFF_MAX_WORDS,
            num_warps=4,
        )
        _pack_act_huff8_compact_kernel[(layout.n_chunks,)](
            work_u32,
            lane_words,
            dst_bits_u32,
            cmeta_i32,
            hdr_i32,
            layout.n_chunks,
            layout.max_bit_words,
            LANES=HUFF_LANES,
            MAX_WORDS=HUFF_MAX_WORDS,
            num_warps=4,
        )
    elif layout.n_chunks > 0:
        # Pure CPU/NumPy reference path (for simgpu / non-Triton environments).
        import numpy as np

        dev = src_u8.device
        src_u16 = src_u8[: layout.n_chunks * HUFF_CHUNK_OUT_BYTES].cpu().view(torch.uint16).numpy()
        src_4 = src_u16.reshape(layout.n_chunks, HUFF_GPL, HUFF_LANES, 4)
        sm_out = np.empty((layout.n_chunks, HUFF_GPL, HUFF_LANES), dtype=np.uint32)
        eb_out = np.empty(layout.n_chunks, dtype=np.uint8)
        cmeta_out = np.zeros((layout.n_chunks, 2), dtype=np.int32)
        bits_out = np.zeros((layout.max_bit_words, HUFF_LANES), dtype=np.uint32)
        sc_np = np.array(_ACT_HUFF8_CODES_LSB, dtype=np.uint64)
        sl_np = np.array(_ACT_HUFF8_LENS, dtype=np.int32)
        esc_i_list = []
        esc_v_list = []
        cur_bit_off = 0
        overflow = 0
        for cid in range(layout.n_chunks):
            c_u = src_4[cid].astype(np.uint32)
            sample_e = (c_u[0::16] >> 7) & 0xFF
            nz = int(np.count_nonzero(sample_e))
            mean_e = (int(sample_e.sum()) + nz // 2) // max(nz, 1)
            eb = min(max(mean_e - _ACT_HUFF8_SHIFT, 0), 242)
            eb_out[cid] = eb
            s = ((c_u >> 8) & 0x80) | (c_u & 0x7F)
            sm_out[cid] = s[..., 0] | (s[..., 1] << 8) | (s[..., 2] << 16) | (s[..., 3] << 24)
            bitbuf = np.zeros(HUFF_LANES, dtype=np.uint64)
            nbits = np.zeros(HUFF_LANES, dtype=np.int32)
            wpos = np.zeros(HUFF_LANES, dtype=np.int32)
            tmp_w = np.zeros((HUFF_MAX_WORDS, HUFF_LANES), dtype=np.uint32)
            lanes = np.arange(HUFF_LANES, dtype=np.int64)
            for g in range(HUFF_GPL):
                for sub in range(4):
                    u = c_u[g, :, sub]
                    e = ((u >> 7) & 0xFF).astype(np.int32)
                    d = e - eb
                    z = e == 0
                    ok = (d >= 0) & (d < 14)
                    esc = (~z) & (~ok)
                    code = np.where(z, 14, np.where(ok, d, 15))
                    bitbuf |= sc_np[code] << nbits.astype(np.uint64)
                    nbits += sl_np[code]
                    if np.any(esc):
                        for ln in np.nonzero(esc)[0]:
                            esc_i_list.append((cid * HUFF_GPL * HUFF_LANES + g * HUFF_LANES + int(ln)) * 4 + sub)
                            esc_v_list.append(int(np.int16(u[ln])))
                fl = nbits >= 32
                if np.any(fl):
                    tmp_w[wpos[fl], lanes[fl]] = (bitbuf[fl] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
                    bitbuf[fl] >>= np.uint64(32)
                    nbits[fl] -= 32
                    wpos[fl] += 1
            rem_b = nbits > 0
            if np.any(rem_b):
                tmp_w[wpos[rem_b], lanes[rem_b]] = (bitbuf[rem_b] & np.uint64(0xFFFFFFFF)).astype(np.uint32)
                wpos[rem_b] += 1
            maxw = max(2, int(wpos.max()))
            if cur_bit_off + maxw > layout.max_bit_words:
                cmeta_out[cid] = (0, 2)
                overflow = 1
            else:
                cmeta_out[cid] = (cur_bit_off, maxw)
                bits_out[cur_bit_off : cur_bit_off + maxw] = tmp_w[:maxw]
                cur_bit_off += maxw
        dst_sm_i32.copy_(torch.from_numpy(sm_out.reshape(-1).view(np.int32)).to(dev))
        dst_bits_u32.copy_(torch.from_numpy(bits_out.reshape(-1)).to(dev))
        ebase_u8.copy_(torch.from_numpy(eb_out).to(dev))
        cmeta_i32.copy_(torch.from_numpy(cmeta_out.reshape(-1)).to(dev))
        n_esc = len(esc_i_list)
        if n_esc > layout.max_esc:
            overflow = 1
            n_write = layout.max_esc
        else:
            n_write = n_esc
        hdr_i32[0] = n_esc
        hdr_i32[1] = overflow
        hdr_i32[2] = cur_bit_off
        if n_write > 0:
            esc_idx[:n_write].copy_(torch.tensor(esc_i_list[:n_write], dtype=torch.int32, device=dev))
            esc_val[:n_write].copy_(torch.tensor(esc_v_list[:n_write], dtype=torch.int16, device=dev))

    if layout.rem_elems > 0:
        rem_b = 2 * layout.rem_elems
        sm_copy_u8(
            dst_u8[layout.off_rem : layout.off_rem + rem_b],
            src_u8[layout.n_chunks * HUFF_CHUNK_OUT_BYTES : layout.raw_nbytes],
        )


@torch.no_grad()
def unpack_bf16_act_huff8_outofplace(
    packed_u8: torch.Tensor,
    dst_raw_u8: torch.Tensor,
    layout: PerChunkHuffLayout,
) -> None:
    """Unpack ``packed_u8[:layout.packed_nbytes]`` into disjoint ``dst_raw_u8[:layout.raw_nbytes]``
    in a single non-overlapping launch (+ dynamic escape patch), zero host sync."""
    src_sm_u32 = packed_u8[: layout.sm_nbytes].view(torch.uint32)
    src_bits_u32 = packed_u8[layout.off_bits : layout.off_bits + layout.max_bit_words * HUFF_LANES * 4].view(torch.uint32)
    ebase_u8 = packed_u8[layout.off_ebase : layout.off_ebase + layout.n_chunks]
    cmeta_i32 = packed_u8[layout.off_cmeta : layout.off_cmeta + layout.n_chunks * 8].view(torch.int32)
    hdr_i32 = packed_u8[layout.off_hdr : layout.off_hdr + 16].view(torch.int32)
    esc_idx = packed_u8[layout.off_idx : layout.off_idx + 4 * layout.max_esc].view(torch.int32)
    esc_val = packed_u8[layout.off_val : layout.off_val + 2 * layout.max_esc].view(torch.int16)

    use_triton = (
        _HAS_TRITON
        and _is_real_cuda_tensor(packed_u8)
        and _is_real_cuda_tensor(dst_raw_u8)
        and (packed_u8.data_ptr() % 8 == 0)
        and (dst_raw_u8.data_ptr() % 8 == 0)
    )
    if layout.n_chunks > 0:
        if use_triton:
            _, _, lut_gpu = _get_act_huff8_tables(packed_u8.device)
            _unpack_act_huff8_outofplace_kernel[(layout.n_chunks,)](
                dst_raw_u8[: layout.n_chunks * HUFF_CHUNK_OUT_BYTES].view(torch.int64),
                src_sm_u32,
                src_bits_u32,
                ebase_u8,
                cmeta_i32,
                lut_gpu,
                layout.n_chunks,
                LANES=HUFF_LANES,
                GROUPS_PER_LANE=HUFF_GPL,
                num_warps=2,
            )
        else:
            import numpy as np

            sm_np = src_sm_u32.cpu().numpy().reshape(layout.n_chunks, HUFF_GPL, HUFF_LANES)
            bits_np = src_bits_u32.cpu().numpy().reshape(layout.max_bit_words, HUFF_LANES)
            eb_np = ebase_u8.cpu().numpy().astype(np.uint32)
            cmeta_np = cmeta_i32.cpu().numpy().reshape(layout.n_chunks, 2)
            lut_np = np.array(_ACT_HUFF8_LUT_SYM, dtype=np.uint32)
            out_u16 = np.empty((layout.n_chunks, HUFF_GPL, HUFF_LANES, 4), dtype=np.uint16)
            lanes = np.arange(HUFF_LANES, dtype=np.int64)
            for cid in range(layout.n_chunks):
                bo, mw = int(cmeta_np[cid, 0]), int(cmeta_np[cid, 1])
                eb = eb_np[cid]
                bitbuf = bits_np[bo].astype(np.uint64) | (bits_np[bo + 1].astype(np.uint64) << np.uint64(32))
                nbits = np.full(HUFF_LANES, 64, dtype=np.int32)
                w_idx = np.full(HUFF_LANES, 2, dtype=np.int64)
                for g in range(HUFF_GPL):
                    sm4 = sm_np[cid, g]
                    for sub in range(4):
                        t = lut_np[bitbuf & np.uint64(0xFF)]
                        sym = t & np.uint32(0xFF)
                        cl = (t >> np.uint32(8)).astype(np.int32)
                        bitbuf >>= cl.astype(np.uint64)
                        nbits -= cl
                        exp = np.where(sym == 14, np.uint32(0), sym + eb)
                        s = (sm4 >> np.uint32(8 * sub)) & np.uint32(0xFF)
                        out_u16[cid, g, :, sub] = (((s & np.uint32(0x80)) << np.uint32(8)) | (exp << np.uint32(7)) | (s & np.uint32(0x7F))).astype(np.uint16)
                    if g < HUFF_GPL - 1:
                        need = (nbits <= 32) & (w_idx < mw)
                        if np.any(need):
                            nxt = bits_np[bo + w_idx[need], lanes[need]].astype(np.uint64)
                            bitbuf[need] |= nxt << nbits[need].astype(np.uint64)
                            nbits[need] += 32
                            w_idx[need] += 1
            dst_raw_u8[: layout.n_chunks * HUFF_CHUNK_OUT_BYTES].copy_(
                torch.from_numpy(out_u16.reshape(-1).view(np.uint8)).to(dst_raw_u8.device)
            )

    if layout.rem_elems > 0:
        rem_b = 2 * layout.rem_elems
        sm_copy_u8(
            dst_raw_u8[layout.n_chunks * HUFF_CHUNK_OUT_BYTES : layout.raw_nbytes],
            packed_u8[layout.off_rem : layout.off_rem + rem_b],
        )

    out_i16 = dst_raw_u8[: layout.raw_nbytes].view(torch.int16)
    if use_triton:
        block_esc = 1024
        _patch_escapes_dynamic_kernel[(triton.cdiv(layout.max_esc, block_esc),)](
            out_i16, hdr_i32, esc_idx, esc_val, layout.max_esc, BLOCK=block_esc, num_warps=4,
        )
    else:
        n_esc = min(int(hdr_i32[0].item()), layout.max_esc)
        if n_esc > 0:
            out_i16.index_copy_(0, esc_idx[:n_esc].to(torch.int64), esc_val[:n_esc])
