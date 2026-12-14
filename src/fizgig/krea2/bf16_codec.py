"""Bit-exact lossless BF16 weight compression for H2D block streaming.

Every BF16 value is 16 bits: [sign (1) | exponent (8) | mantissa (7)].
In dense neural-network weights, the 8-bit exponent has ~2.7-3.0 bits of entropy
and a single contiguous 15-exponent window [e_base .. e_base + 14] covers >99.9%
of all Krea 2 BF16 block weights.

Encoding packs an entire flat BF16 block (N even elements = 2N bytes) into ONE
contiguous byte buffer (avoiding small-chunk allocator fragmentation and enabling
a single async H2D DMA straight into `ring_flat[slot]`):
  - sm      : uint8[N]       — bit 7 = sign, bits 6..0 = 7-bit mantissa (incompressible 8 bits)
  - exp4    : uint8[N // 2]  — two 4-bit codes per byte:
                               0..14 -> exp = code + e_base (single integer add, zero LUT!)
                               15    -> escaped element (patched verbatim by esc_idx/esc_val)
  - esc_idx : int32[E]       — element indices of escaped weights (~0.03%-0.09%)
  - esc_val : int16[E]       — verbatim raw 16-bit BF16 bit pattern for each escaped weight

Unpacking runs in-place inside `ring_flat[slot]` on the compute stream right after
H2D DMA completes (decoupling PCIe Copy Engine 100% from SM execution):
  1. D2D copy `exp4 + esc` (~208 MiB, ~0.32 ms at HBM speed) into a shared scratch buffer.
  2. Right-to-left disjoint waves unpack `sm[lo:hi]` -> `ring_flat[2*lo:2*hi]` with a
     vectorized 4-element-per-lane Triton kernel (`2*lo >= hi` guarantees zero overlap).
  3. Copy the tiny remaining tail `sm[0:tail]` (<= ~13 MiB) to scratch and unpack `[0:tail)`.
  4. Single sparse `_patch_escapes_kernel` restores all escaped weights bit-exactly.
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


_PACK_SLICE_ELEMS = 16_777_216  # 32 MiB of BF16 per sub-slice -> keeps setup temp VRAM <160 MiB


def triton_unpack_available() -> bool:
    return _HAS_TRITON


def _is_real_cuda_tensor(t: torch.Tensor) -> bool:
    """True only for genuine CUDA storage (False for CPU and checks/simgpu.py simulated GPU tensors)."""
    return bool(t.is_cuda and t.untyped_storage().device.type == "cuda")


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _tail_limit_elems(n_elems: int) -> int:
    """Element threshold where right-to-left halving stops and the tiny tail is copied to scratch."""
    if n_elems <= 64:
        return n_elems
    return min(n_elems, max(64, ((n_elems // 32) + 31) & ~31))


@dataclass
class CompressedBlock:
    """Single contiguous compressed buffer for one streaming transformer block."""

    packed: torch.Tensor      # 1D contiguous uint8 (pinned or pageable CPU)
    raw_nbytes: int           # uncompressed flat byte length (2 * n_elems, multiple of 4)
    n_elems: int              # number of BF16 elements (even, >= 2)
    e_base: int               # base exponent of contiguous 15-code window [e_base .. e_base + 14]
    off_exp4: int             # byte offset of exp4 in packed (= _align16(n_elems))
    off_idx: int              # byte offset of esc_idx (int32[n_esc]) in packed
    off_val: int              # byte offset of esc_val (int16[n_esc]) in packed
    n_esc: int                # number of escaped BF16 elements

    @property
    def compressed_nbytes(self) -> int:
        return int(self.packed.numel())

    @property
    def meta_nbytes(self) -> int:
        return self.compressed_nbytes - self.off_exp4

    @property
    def scratch_nbytes(self) -> int:
        return _align16(self.meta_nbytes) + _align16(_tail_limit_elems(self.n_elems))


if _HAS_TRITON:

    @triton.jit
    def _unpack_bf16_4bit_quad_kernel(
        sm_i32_ptr,       # int32[n_quads]: 4 sm bytes per load
        exp4_i16_ptr,     # int16[n_quads]: 2 exp4 bytes (4 nibbles) per load
        out_i64_ptr,      # int64[n_quads]: 4 BF16 outputs (8 bytes) per store
        e_base,           # runtime int32: base exponent (compiles once for all blocks)
        n_quads,          # int32: m // 4
        BLOCK_QUADS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_QUADS + tl.arange(0, BLOCK_QUADS)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_QUADS), BLOCK_QUADS)
        mask = offs < n_quads

        sm4 = tl.load(sm_i32_ptr + offs, mask=mask, other=0).to(tl.uint32)
        ep4 = tl.load(exp4_i16_ptr + offs, mask=mask, other=0).to(tl.uint32) & 0xFFFF
        eb = e_base.to(tl.uint32)

        sm0 = sm4 & 0xFF
        sm1 = (sm4 >> 8) & 0xFF
        sm2 = (sm4 >> 16) & 0xFF
        sm3 = (sm4 >> 24) & 0xFF

        e0 = (ep4 & 0x0F) + eb
        e1 = ((ep4 >> 4) & 0x0F) + eb
        e2 = ((ep4 >> 8) & 0x0F) + eb
        e3 = ((ep4 >> 12) & 0x0F) + eb

        u0 = ((sm0 & 0x80) << 8) | (e0 << 7) | (sm0 & 0x7F)
        u1 = ((sm1 & 0x80) << 8) | (e1 << 7) | (sm1 & 0x7F)
        u2 = ((sm2 & 0x80) << 8) | (e2 << 7) | (sm2 & 0x7F)
        u3 = ((sm3 & 0x80) << 8) | (e3 << 7) | (sm3 & 0x7F)

        lo = u0 | (u1 << 16)
        hi = u2 | (u3 << 16)
        out64 = (lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)).to(tl.int64)
        tl.store(out_i64_ptr + offs, out64, mask=mask)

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
    buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
    if pin_memory:
        try:
            buf = buf.pin_memory(device=pin_device) if pin_device is not None else buf.pin_memory()
        except TypeError:
            buf = buf.pin_memory()
    return buf


@torch.no_grad()
def compress_bf16_flat(
    flat_u8: torch.Tensor,
    *,
    pin_memory: bool = False,
    pin_device: Optional[torch.device] = None,
    e_base: Optional[int] = None,
) -> CompressedBlock:
    """Compress a contiguous 1D uint8 view of BF16 weights into a single CompressedBlock on CPU."""
    if flat_u8.dtype != torch.uint8 or flat_u8.ndim != 1 or not flat_u8.is_contiguous():
        raise ValueError("flat_u8 must be a contiguous 1D uint8 tensor")
    raw_nbytes = int(flat_u8.numel())
    if raw_nbytes == 0 or (raw_nbytes % 4) != 0:
        raise ValueError(f"flat_u8 length must be a positive multiple of 4 bytes, got {raw_nbytes}")

    if e_base is None:
        e_base, _ = find_optimal_ebase(flat_u8)
    e_base = max(0, min(241, int(e_base)))

    n_total = raw_nbytes // 2
    flat_i16 = flat_u8.view(torch.int16)
    sub_step = max(2, _PACK_SLICE_ELEMS & ~1)

    sm_parts = []
    exp4_parts = []
    idx_parts = []
    val_parts = []

    for s in range(0, n_total, sub_step):
        s_end = min(n_total, s + sub_step)
        sub_i16 = flat_i16[s:s_end]
        u16 = sub_i16.to(torch.int32) & 0xFFFF
        sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).to(torch.uint8)
        exp = (u16 >> 7) & 0xFF
        delta = exp - e_base
        in_win = (delta >= 0) & (delta < 15)
        code = torch.where(in_win, delta, 15).to(torch.uint8)
        exp4 = code[0::2] | (code[1::2] << 4)
        sm_parts.append(sm.cpu())
        exp4_parts.append(exp4.cpu())

        esc_local = torch.nonzero(~in_win, as_tuple=False).flatten()
        if esc_local.numel() > 0:
            idx_parts.append((esc_local.to(torch.int32) + s).cpu())
            val_parts.append(sub_i16.index_select(0, esc_local).cpu())
        del u16, sm, exp, delta, in_win, code, exp4, esc_local

    n_esc = sum(int(p.numel()) for p in idx_parts)
    off_exp4 = _align16(n_total)
    off_idx = _align16(off_exp4 + (n_total // 2))
    off_val = _align16(off_idx + 4 * n_esc)
    packed_nbytes = _align16(off_val + 2 * n_esc)

    packed = _alloc_cpu_u8(packed_nbytes, pin_memory=pin_memory, pin_device=pin_device)
    pos = 0
    for p in sm_parts:
        n = int(p.numel())
        packed[pos : pos + n].copy_(p)
        pos += n
    pos = off_exp4
    for p in exp4_parts:
        n = int(p.numel())
        packed[pos : pos + n].copy_(p)
        pos += n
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
        off_exp4=off_exp4,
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
def _unpack_range_disjoint(
    sm_u8: torch.Tensor,
    exp4_u8: torch.Tensor,
    dst_u8: torch.Tensor,
    e_base: int,
    use_triton: bool,
) -> None:
    """Unpack `m` (even) elements from disjoint `sm_u8` + `exp4_u8` into `dst_u8`."""
    m = int(sm_u8.numel())
    if m == 0:
        return
    if use_triton and m >= 4:
        n_quads = m // 4
        m_q = n_quads * 4
        sm_i32 = sm_u8[:m_q].view(torch.int32)
        exp4_i16 = exp4_u8[: m_q // 2].view(torch.int16)
        out_i64 = dst_u8[: 2 * m_q].view(torch.int64)
        block_quads = 1024
        grid = (triton.cdiv(n_quads, block_quads),)
        _unpack_bf16_4bit_quad_kernel[grid](
            sm_i32,
            exp4_i16,
            out_i64,
            e_base,
            n_quads,
            BLOCK_QUADS=block_quads,
            num_warps=8,
        )
        if m_q < m:
            _unpack_range_torch(sm_u8[m_q:m], exp4_u8[m_q // 2 : m // 2], dst_u8[2 * m_q : 2 * m], e_base)
        return
    _unpack_range_torch(sm_u8, exp4_u8, dst_u8, e_base)


@torch.no_grad()
def unpack_block_inplace(
    ring_flat_u8: torch.Tensor,
    block: CompressedBlock,
    scratch_u8: torch.Tensor,
) -> None:
    """Unpack a CompressedBlock that was DMA'd into `ring_flat_u8[:block.compressed_nbytes]` in-place.

    Uses `scratch_u8` (length >= `block.scratch_nbytes`) to hold `exp4 + esc` (~208 MiB) plus the
    final small tail of `sm` (<= ~13 MiB), then unpacks right-to-left in strictly disjoint waves
    (`2 * lo >= hi`) so reads and writes never overlap inside `ring_flat_u8`.
    """
    n = block.n_elems
    meta_len = block.meta_nbytes
    off_tail = _align16(meta_len)
    tail_lim = _tail_limit_elems(n)
    if scratch_u8.numel() < off_tail + tail_lim:
        raise ValueError(f"scratch_u8 too small: need {off_tail + tail_lim}, got {scratch_u8.numel()}")

    # 1. Rescue exp4 + esc_idx + esc_val from ring_flat[off_exp4 : compressed_nbytes] into scratch.
    meta_dst = scratch_u8[:meta_len]
    meta_dst.copy_(ring_flat_u8[block.off_exp4 : block.compressed_nbytes])
    exp4_all = meta_dst[: n // 2]

    use_triton = _HAS_TRITON and _is_real_cuda_tensor(ring_flat_u8) and _is_real_cuda_tensor(scratch_u8)

    # 2. Right-to-left disjoint waves: wave [lo, hi) reads sm[lo:hi] and writes out[2*lo:2*hi].
    #    Because lo >= ceil(hi / 2), 2 * lo >= hi -> strictly zero overlap in ring_flat_u8.
    hi = n
    while hi > tail_lim:
        lo = (((hi + 1) // 2) + 31) & ~31
        if lo >= hi:
            break
        _unpack_range_disjoint(
            ring_flat_u8[lo:hi],
            exp4_all[lo // 2 : hi // 2],
            ring_flat_u8[2 * lo : 2 * hi],
            block.e_base,
            use_triton=use_triton,
        )
        hi = lo

    # 3. Copy the remaining tiny sm[0:hi] tail into scratch and unpack [0:hi) cleanly.
    if hi > 0:
        sm_tail = scratch_u8[off_tail : off_tail + hi]
        sm_tail.copy_(ring_flat_u8[:hi])
        _unpack_range_disjoint(
            sm_tail,
            exp4_all[: hi // 2],
            ring_flat_u8[: 2 * hi],
            block.e_base,
            use_triton=use_triton,
        )

    # 4. Patch all escaped weights in a single launch.
    if block.n_esc > 0:
        e = block.n_esc
        rel_idx = block.off_idx - block.off_exp4
        rel_val = block.off_val - block.off_exp4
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
    n = block.n_elems
    sm = block.packed[:n]
    exp4 = block.packed[block.off_exp4 : block.off_exp4 + n // 2]
    _unpack_range_torch(sm, exp4, out, block.e_base)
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
