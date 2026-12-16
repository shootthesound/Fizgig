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

