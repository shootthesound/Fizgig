"""Lossless hybrid activation management for Krea 2 BF16 LoRA training with send-only block swap.

When Krea 2 trains in BF16 with compressed H2D block streaming on PCIe 4.0 x16, backward is
heavily compute-bound (gradient checkpointing recomputation accounts for ~30% of step time)
while both GPU VRAM headroom and PCIe full-duplex bandwidth sit under-utilized.

Three lossless building blocks work together:
  1. ``_StreamedFrozenLinearFn`` — ring-safe frozen base ``nn.Linear`` autograd function that
     does NOT store the frozen base weight tensor in PyTorch's ``SavedVariable``, so ring-slot
     overwrites during forward never trigger autograd version-counter errors when gradient
     checkpointing is relaxed or disabled. At backward time, ``LoRAStreamOffloader`` has already
     streamed & unpacked the exact frozen BF16 weight back into the block's ring slot.
  2. ``_FusedSiluMulDown`` — computes ``mlp.down(F.silu(mg) * mu)`` without saving the 102 MiB
     intermediate ``act = silu(mg) * mu`` (recomputing it in ~0.5 ms from the already-saved
     ``(mg, mu)`` in backward with fp32 sigmoid precision). Cuts SwiGLU saved activations from
     ~426 MiB down to ~280 MiB per block (~34% less VRAM / PCIe traffic).
  3. Decoupled Activation Management (``plan_hybrid_blocks`` + ``SwiGLUActivationOffloader``):
       - **Async SwiGLU activation offload** (``swiglu_act_offload=True``): Attention stays
         checkpointed while Pruned SwiGLU (~280–340 MiB at 1 MP) is staged into a fixed 2-slot
         GPU ring on the compute stream (zero ``record_stream``, zero variable-length allocator
         fragmentation) and streamed in one coalesced D2H DMA to pinned RAM in forward, then
         prefetched 1 block ahead in backward into the same 2-slot GPU ring (with automatic
         zero-H2D cache hits for the last 2 offloaded blocks still resident in the ring).
       - **Uncheckpointed tail blocks in VRAM** (``unckpt_tail_blocks="auto"|"1".."8"``): last
         ``k_gpu`` blocks run fully uncheckpointed in GPU VRAM (zero recompute, zero PCIe/RAM).
       - Both controls work independently or combined; any remaining prefix blocks (e.g. if host
         RAM is tight) stay on standard full checkpointing.

Controls:
  - Training tab > Memory & Precision (Krea 2):
      ``SWIGLU_ACT_OFFLOAD`` (bool) and ``UNCKPT_TAIL_BLOCKS`` (``"Off (0)"`` / ``"Auto"`` / ``"1"``..``"8"``)
  - Env var override ``FIZGIG_KREA2_ACT_OFFLOAD``:
      ``0`` / ``off``            -> disabled
      ``1`` / ``auto``           -> hybrid auto (SwiGLU offload + auto tail GPU blocks)
      ``offload``                -> SwiGLU offload only (0 tail GPU blocks)
      ``gpu``                    -> GPU tail blocks only (auto, no PCIe activation offload)
      ``offload:M,gpu:K``        -> explicit manual split for A/B benchmarking
"""

from __future__ import annotations

import logging
import os
import sys
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fizgig.families.compile import CheckpointedBlock, _seq_dynamic
from fizgig.families.lora import LoRALinear, METER, TRAINABLE
from fizgig.krea2.bf16_codec import (
    PerChunkHuffLayout,
    PerTileLayout,
    _is_real_cuda_tensor,
    act_huff8_enabled,
    pack_bf16_act_huff8,
    pack_bf16_pertile,
    perchunk_huff8_layout,
    pertile_packed_layout,
    sm_copy_u8,
    unpack_bf16_act_huff8_outofplace,
    unpack_bf16_pertile_inplace,
    unpack_bf16_pertile_outofplace,
)
from fizgig.krea2.offloading import LoRAStreamOffloader, _wddm_pace_enabled

try:
    from fizgig.krea2.offloading import _cuda_copy_stream
except ImportError:
    def _cuda_copy_stream(device: torch.device) -> torch.cuda.Stream:
        return torch.cuda.Stream(device=device)

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 0. Persistent 1-pass Triton RMSNorm + AdaLN Modulation (fullgraph-safe)
# ---------------------------------------------------------------------------
# Under dynamic sequence length (_seq_dynamic), TorchInductor decomposes
# `F.rms_norm + modulation` backward into slow multi-pass `triton_red` kernels
# (~60-90 ms/step across 56 norm+mod calls on RTX 4080). A persistent single-pass
# Triton kernel (accumulating d_scale/d_shift over 64 rows per CTA in registers)
# runs 3.4x-4.3x faster (~0.12 ms vs ~0.41-0.53 ms per fwd+bwd) with zero graph breaks.

if _HAS_TRITON:
    @triton.jit
    def _rmsnorm_mod_fwd_kernel(
        x_ptr, w_ptr, sc_ptr, sh_ptr, y_ptr, inv_rms_ptr,
        stride_x, stride_y, L, D, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
        sc = tl.load(sc_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(inv_rms_ptr + row, inv)
        normed = (x * inv * w).to(tl.bfloat16).to(tl.float32)
        y = (1.0 + sc) * normed + sh
        tl.store(y_ptr + row * stride_y + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rmsnorm_mod_bwd_kernel(
        x_ptr, w_ptr, sc_ptr, dy_ptr, inv_rms_ptr,
        dx_ptr, part_dsc_ptr, part_dsh_ptr,
        stride_x, stride_dy, stride_dx,
        L, D,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        tile_r = tl.program_id(0)
        b = tl.program_id(1)
        n_tiles = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
        one_plus_sc = 1.0 + tl.load(sc_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dsc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r0 = tile_r * ROWS_PER_CTA
        base_row = b * L
        for r in range(ROWS_PER_CTA):
            lr = r0 + r
            if lr < L:
                row = base_row + lr
                x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
                inv = tl.load(inv_rms_ptr + row)
                x_hat = x * inv
                normed = (x_hat * w).to(tl.bfloat16).to(tl.float32)
                acc_dsh += dy
                acc_dsc += dy * normed
                gw = dy * one_plus_sc * w
                dot = tl.sum(gw * x_hat, axis=0) / D
                tl.store(dx_ptr + row * stride_dx + offs, (inv * (gw - x_hat * dot)).to(tl.bfloat16), mask=mask)
        out_slot = b * n_tiles + tile_r
        tl.store(part_dsc_ptr + out_slot * D + offs, acc_dsc, mask=mask)
        tl.store(part_dsh_ptr + out_slot * D + offs, acc_dsh, mask=mask)

    @torch.library.custom_op("fizgig::krea2_rmsnorm_mod_fwd", mutates_args=())
    def _rmsnorm_mod_fwd_op(
        x: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        inv_rms = torch.empty((B * L,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _rmsnorm_mod_fwd_kernel[(B * L,)](
            x_c, norm_scale.contiguous(), mod_scale.contiguous(), mod_shift.contiguous(),
            y, inv_rms, D, D, L, D, eps,
            BLOCK_D=block_d, num_warps=8,
        )
        return y, inv_rms

    @_rmsnorm_mod_fwd_op.register_fake
    def _(x, norm_scale, mod_scale, mod_shift, eps):
        B, L, D = x.shape
        return torch.empty_like(x), torch.empty((B * L,), device=x.device, dtype=torch.float32)

    # Distinct recompute alias invoked only inside _FusedPostNormGateUp.backward so AOTAutograd's
    # joint-graph CSE cannot merge forward `h` with backward `h` and silently save an extra
    # [B, L, D] tensor (~38-50 MB/block) across the SwiGLU PCIe offload boundary when compiled.
    @torch.library.custom_op("fizgig::krea2_rmsnorm_mod_recomp", mutates_args=())
    def _rmsnorm_mod_recomp_op(
        x: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        inv_rms = torch.empty((B * L,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _rmsnorm_mod_fwd_kernel[(B * L,)](
            x_c, norm_scale.contiguous(), mod_scale.contiguous(), mod_shift.contiguous(),
            y, inv_rms, D, D, L, D, eps,
            BLOCK_D=block_d, num_warps=8,
        )
        return y, inv_rms

    @_rmsnorm_mod_recomp_op.register_fake
    def _(x, norm_scale, mod_scale, mod_shift, eps):
        B, L, D = x.shape
        return torch.empty_like(x), torch.empty((B * L,), device=x.device, dtype=torch.float32)

    @triton.jit
    def _swiglu_fwd_kernel(mg_ptr, mu_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        mg = tl.load(mg_ptr + offs, mask=mask).to(tl.float32)
        mu = tl.load(mu_ptr + offs, mask=mask).to(tl.float32)
        act = (mg * tl.sigmoid(mg)) * mu
        tl.store(out_ptr + offs, act.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_bwd_fused_kernel(
        mg_ptr, mu_ptr, d_act_ptr,
        d_mg_ptr, d_mu_ptr, act_ptr,
        n_elements,
        WRITE_ACT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        mg = tl.load(mg_ptr + offs, mask=mask).to(tl.float32)
        mu = tl.load(mu_ptr + offs, mask=mask).to(tl.float32)
        da = tl.load(d_act_ptr + offs, mask=mask).to(tl.float32)
        sig = tl.sigmoid(mg)
        silu = mg * sig
        d_silu = sig * (1.0 + mg * (1.0 - sig))
        if WRITE_ACT:
            tl.store(act_ptr + offs, (silu * mu).to(tl.bfloat16), mask=mask)
        tl.store(d_mu_ptr + offs, (da * silu).to(tl.bfloat16), mask=mask)
        tl.store(d_mg_ptr + offs, (da * mu * d_silu).to(tl.bfloat16), mask=mask)

    @torch.library.custom_op("fizgig::krea2_swiglu_fwd", mutates_args=())
    def _swiglu_fwd_op(mg: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        mg_c = mg.contiguous()
        mu_c = mu.contiguous()
        out = torch.empty_like(mg_c)
        n = mg_c.numel()
        if n > 0:
            _swiglu_fwd_kernel[(triton.cdiv(n, 2048),)](mg_c, mu_c, out, n, BLOCK=2048, num_warps=8)
        return out

    @_swiglu_fwd_op.register_fake
    def _(mg, mu):
        return torch.empty_like(mg)

    @triton.jit
    def _swiglu_fwd_mgu_kernel(mgu_ptr, out_ptr, L_tot, H, BLOCK: tl.constexpr):
        tile_h = tl.program_id(0).to(tl.int64)
        row = tl.program_id(1).to(tl.int64)
        offs = tile_h * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        row_base = row * (2 * H) + offs
        mg = tl.load(mgu_ptr + row_base, mask=mask).to(tl.float32)
        mu = tl.load(mgu_ptr + row_base + H, mask=mask).to(tl.float32)
        act = (mg * tl.sigmoid(mg)) * mu
        tl.store(out_ptr + row * H + offs, act.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_bwd_mgu_kernel(
        mgu_ptr, d_act_ptr,
        d_mgu_ptr, act_ptr,
        L_tot, H,
        WRITE_ACT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile_h = tl.program_id(0).to(tl.int64)
        row = tl.program_id(1).to(tl.int64)
        offs = tile_h * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        row_base = row * (2 * H) + offs
        out_off = row * H + offs
        mg = tl.load(mgu_ptr + row_base, mask=mask).to(tl.float32)
        mu = tl.load(mgu_ptr + row_base + H, mask=mask).to(tl.float32)
        da = tl.load(d_act_ptr + out_off, mask=mask).to(tl.float32)
        sig = tl.sigmoid(mg)
        silu = mg * sig
        d_silu = sig * (1.0 + mg * (1.0 - sig))
        if WRITE_ACT:
            tl.store(act_ptr + out_off, (silu * mu).to(tl.bfloat16), mask=mask)
        tl.store(d_mgu_ptr + row_base, (da * mu * d_silu).to(tl.bfloat16), mask=mask)
        tl.store(d_mgu_ptr + row_base + H, (da * silu).to(tl.bfloat16), mask=mask)

    @torch.library.custom_op("fizgig::krea2_swiglu_fwd_mgu", mutates_args=())
    def _swiglu_fwd_mgu_op(mgu: torch.Tensor) -> torch.Tensor:
        mgu_c = mgu.contiguous()
        H = mgu_c.shape[-1] // 2
        L_tot = mgu_c.numel() // (2 * H)
        out = torch.empty((*mgu_c.shape[:-1], H), device=mgu_c.device, dtype=mgu_c.dtype)
        if L_tot > 0 and H > 0:
            block = 1024
            _swiglu_fwd_mgu_kernel[(triton.cdiv(H, block), L_tot)](
                mgu_c, out, L_tot, H, BLOCK=block, num_warps=8,
            )
        return out

    @_swiglu_fwd_mgu_op.register_fake
    def _(mgu):
        return torch.empty((*mgu.shape[:-1], mgu.shape[-1] // 2), device=mgu.device, dtype=mgu.dtype)

    @torch.library.custom_op("fizgig::krea2_swiglu_bwd_mgu", mutates_args=())
    def _swiglu_bwd_mgu_op(
        mgu: torch.Tensor,
        d_act: torch.Tensor,
        write_act: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mgu_c = mgu.contiguous()
        da_c = d_act.contiguous()
        H = mgu_c.shape[-1] // 2
        L_tot = mgu_c.numel() // (2 * H)
        d_mgu = torch.empty_like(mgu_c)
        act = torch.empty_like(da_c) if write_act else mgu_c.new_empty(0)
        if L_tot > 0 and H > 0:
            block = 1024
            _swiglu_bwd_mgu_kernel[(triton.cdiv(H, block), L_tot)](
                mgu_c, da_c, d_mgu, act if write_act else d_mgu,
                L_tot, H, WRITE_ACT=write_act, BLOCK=block, num_warps=8,
            )
        return d_mgu, act

    @_swiglu_bwd_mgu_op.register_fake
    def _(mgu, d_act, write_act):
        act = torch.empty_like(d_act) if write_act else mgu.new_empty(0)
        return torch.empty_like(mgu), act

    @torch.library.custom_op("fizgig::krea2_swiglu_bwd", mutates_args=())
    def _swiglu_bwd_op(
        mg: torch.Tensor,
        mu: torch.Tensor,
        d_act: torch.Tensor,
        write_act: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mg_c = mg.contiguous()
        mu_c = mu.contiguous()
        da_c = d_act.contiguous()
        d_mg = torch.empty_like(mg_c)
        d_mu = torch.empty_like(mu_c)
        act = torch.empty_like(mg_c) if write_act else mg_c.new_empty(0)
        n = mg_c.numel()
        if n > 0:
            _swiglu_bwd_fused_kernel[(triton.cdiv(n, 2048),)](
                mg_c, mu_c, da_c, d_mg, d_mu, act if write_act else d_mg,
                n, WRITE_ACT=write_act, BLOCK=2048, num_warps=8,
            )
        return d_mg, d_mu, act

    @_swiglu_bwd_op.register_fake
    def _(mg, mu, d_act, write_act):
        act = torch.empty_like(mg) if write_act else mg.new_empty(0)
        return torch.empty_like(mg), torch.empty_like(mu), act

    @torch.library.custom_op("fizgig::krea2_rmsnorm_mod_bwd", mutates_args=())
    def _rmsnorm_mod_bwd_op(
        x: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        dy: torch.Tensor,
        inv_rms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_c = x.contiguous()
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        rows_per_cta = 64
        n_tiles = triton.cdiv(L, rows_per_cta)
        part_dsc = torch.empty((B, n_tiles, D), device=x.device, dtype=torch.float32)
        part_dsh = torch.empty((B, n_tiles, D), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _rmsnorm_mod_bwd_kernel[(n_tiles, B)](
            x_c, norm_scale.contiguous(), mod_scale.contiguous(), dy_c, inv_rms.contiguous(),
            dx, part_dsc, part_dsh, D, D, D, L, D,
            BLOCK_D=block_d, ROWS_PER_CTA=rows_per_cta, num_warps=8,
        )
        dsc = part_dsc.sum(dim=1, keepdim=True).to(mod_scale.dtype)
        dsh = part_dsh.sum(dim=1, keepdim=True).to(mod_scale.dtype)
        return dx, dsc, dsh

    @_rmsnorm_mod_bwd_op.register_fake
    def _(x, norm_scale, mod_scale, dy, inv_rms):
        return torch.empty_like(x), torch.empty_like(mod_scale), torch.empty_like(mod_scale)

    def _rmsnorm_mod_setup_ctx(ctx, inputs, output):
        x, norm_scale, mod_scale, mod_shift, eps = inputs
        _, inv_rms = output
        ctx.save_for_backward(x, norm_scale, mod_scale, inv_rms)

    def _rmsnorm_mod_autograd_bwd(ctx, grad_y, grad_inv):
        x, norm_scale, mod_scale, inv_rms = ctx.saved_tensors
        dx, dsc, dsh = _rmsnorm_mod_bwd_op(x, norm_scale, mod_scale, grad_y, inv_rms)
        return dx, None, dsc, dsh, None

    _rmsnorm_mod_fwd_op.register_autograd(_rmsnorm_mod_autograd_bwd, setup_context=_rmsnorm_mod_setup_ctx)

    @triton.jit
    def _res_rmsnorm_mod_fwd_kernel(
        x_ptr, wo_ptr, pg_ptr, w_ptr, sc_ptr, sh_ptr, xmid_ptr, y_ptr, inv_rms_ptr,
        stride_x, stride_wo, stride_y, L, D, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        wo = tl.load(wo_ptr + row * stride_wo + offs, mask=mask, other=0.0).to(tl.float32)
        pg = tl.load(pg_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        xm_bf16 = (x + pg * wo).to(tl.bfloat16)
        tl.store(xmid_ptr + row * stride_y + offs, xm_bf16, mask=mask)
        xm = xm_bf16.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
        sc = tl.load(sc_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(xm * xm, axis=0) / D + eps)
        tl.store(inv_rms_ptr + row, inv)
        normed = (xm * inv * w).to(tl.bfloat16).to(tl.float32)
        y = (1.0 + sc) * normed + sh
        tl.store(y_ptr + row * stride_y + offs, y.to(tl.bfloat16), mask=mask)

    @torch.library.custom_op("fizgig::krea2_res_rmsnorm_mod_fwd", mutates_args=())
    def _res_rmsnorm_mod_fwd_op(
        x: torch.Tensor,
        pregate: torch.Tensor,
        wo_out: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_c = x.contiguous()
        wo_c = wo_out.contiguous()
        x_mid = torch.empty_like(x_c)
        y = torch.empty_like(x_c)
        inv_rms = torch.empty((B * L,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _res_rmsnorm_mod_fwd_kernel[(B * L,)](
            x_c, wo_c, pregate.contiguous(), norm_scale.contiguous(),
            mod_scale.contiguous(), mod_shift.contiguous(),
            x_mid, y, inv_rms, D, D, D, L, D, eps,
            BLOCK_D=block_d, num_warps=8,
        )
        return x_mid, y, inv_rms

    @_res_rmsnorm_mod_fwd_op.register_fake
    def _(x, pregate, wo_out, norm_scale, mod_scale, mod_shift, eps):
        B, L, D = x.shape
        return torch.empty_like(x), torch.empty_like(x), torch.empty((B * L,), device=x.device, dtype=torch.float32)

    @torch.library.custom_op("fizgig::krea2_res_rmsnorm_mod_recomp", mutates_args=())
    def _res_rmsnorm_mod_recomp_op(
        x: torch.Tensor,
        pregate: torch.Tensor,
        wo_out: torch.Tensor,
        norm_scale: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_c = x.contiguous()
        wo_c = wo_out.contiguous()
        x_mid = torch.empty_like(x_c)
        y = torch.empty_like(x_c)
        inv_rms = torch.empty((B * L,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _res_rmsnorm_mod_fwd_kernel[(B * L,)](
            x_c, wo_c, pregate.contiguous(), norm_scale.contiguous(),
            mod_scale.contiguous(), mod_shift.contiguous(),
            x_mid, y, inv_rms, D, D, D, L, D, eps,
            BLOCK_D=block_d, num_warps=8,
        )
        return x_mid, y, inv_rms

    @_res_rmsnorm_mod_recomp_op.register_fake
    def _(x, pregate, wo_out, norm_scale, mod_scale, mod_shift, eps):
        B, L, D = x.shape
        return torch.empty_like(x), torch.empty_like(x), torch.empty((B * L,), device=x.device, dtype=torch.float32)

    @triton.jit
    def _gate_mul_bhld_fwd_kernel(
        o_ptr, gate_ptr, out_ptr,
        s_ob, s_oh, s_ol,
        H, L, D_HEAD,
        BLOCK_HD: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        tile_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < D_HEAD
        D = H * D_HEAD
        l0 = tile_l * ROWS
        for r in range(ROWS):
            l = l0 + r
            if l < L:
                o_off = b * s_ob + h * s_oh + l * s_ol + d_offs
                g_off = (b * L + l) * D + h * D_HEAD + d_offs
                o_v = tl.load(o_ptr + o_off, mask=d_mask, other=0.0).to(tl.float32)
                g_v = tl.load(gate_ptr + g_off, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + g_off, (o_v * tl.sigmoid(g_v)).to(tl.bfloat16), mask=d_mask)

    @triton.jit
    def _gate_mul_bhld_bwd_kernel(
        o_ptr, gate_ptr, dgated_ptr, do_ptr, dgate_ptr,
        s_ob, s_oh, s_ol,
        s_dob, s_doh, s_dol,
        H, L, D_HEAD,
        BLOCK_HD: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        tile_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh - b * H
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < D_HEAD
        D = H * D_HEAD
        l0 = tile_l * ROWS
        for r in range(ROWS):
            l = l0 + r
            if l < L:
                o_off = b * s_ob + h * s_oh + l * s_ol + d_offs
                do_off = b * s_dob + h * s_doh + l * s_dol + d_offs
                g_off = (b * L + l) * D + h * D_HEAD + d_offs
                o_v = tl.load(o_ptr + o_off, mask=d_mask, other=0.0).to(tl.float32)
                g_v = tl.load(gate_ptr + g_off, mask=d_mask, other=0.0).to(tl.float32)
                dg_v = tl.load(dgated_ptr + g_off, mask=d_mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g_v)
                tl.store(do_ptr + do_off, (dg_v * sig).to(tl.bfloat16), mask=d_mask)
                tl.store(dgate_ptr + g_off, (dg_v * (o_v * sig) * (1.0 - sig)).to(tl.bfloat16), mask=d_mask)

    @triton.jit
    def _gate_mul_1d_fwd_kernel(o_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        o_v = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_v = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (o_v * tl.sigmoid(g_v)).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gate_mul_1d_bwd_kernel(o_ptr, gate_ptr, dgated_ptr, do_ptr, dgate_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        o_v = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_v = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dg_v = tl.load(dgated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g_v)
        tl.store(do_ptr + offs, (dg_v * sig).to(tl.bfloat16), mask=mask)
        tl.store(dgate_ptr + offs, (dg_v * (o_v * sig) * (1.0 - sig)).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _res_gate_bwd_kernel(
        dx_out_ptr, dx_mlp_ptr, pg_ptr, wo_ptr,
        dx_tot_ptr, dwo_ptr, part_dpg_ptr,
        L, D,
        ADD_TWO: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        # 2D grid (n_tiles_r, n_tiles_d * B) with BLOCK_D=1024 avoids 32KB register spilling on D=6144.
        tile_r = tl.program_id(0)
        db = tl.program_id(1)
        n_tiles_r = tl.num_programs(0)
        n_tiles_d = tl.cdiv(D, BLOCK_D)
        b = db // n_tiles_d
        tile_d = db - b * n_tiles_d
        offs = tile_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        pg = tl.load(pg_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dpg = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r0 = tile_r * ROWS_PER_CTA
        base_row = b * L
        for r in range(ROWS_PER_CTA):
            lr = r0 + r
            if lr < L:
                row = (base_row + lr).to(tl.int64)
                dx = tl.load(dx_out_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
                if ADD_TWO:
                    dx = (dx + tl.load(dx_mlp_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                    tl.store(dx_tot_ptr + row * D + offs, dx.to(tl.bfloat16), mask=mask)
                wo = tl.load(wo_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
                acc_dpg += dx * wo
                tl.store(dwo_ptr + row * D + offs, (dx * pg).to(tl.bfloat16), mask=mask)
        out_slot = b * n_tiles_r + tile_r
        tl.store(part_dpg_ptr + out_slot * D + offs, acc_dpg, mask=mask)

    @torch.library.custom_op("fizgig::krea2_res_gate_bwd", mutates_args=())
    def _res_gate_bwd_op(
        d_xmid_out: torch.Tensor,
        d_xmid_mlp: torch.Tensor,
        pregate: torch.Tensor,
        wo_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = d_xmid_out.shape
        dxo_c = d_xmid_out.contiguous()
        dxm_c = d_xmid_mlp.contiguous()
        wo_c = wo_out.contiguous()
        dx_tot = torch.empty_like(dxo_c)
        d_wo = torch.empty_like(wo_c)
        rows_per_cta = 64
        block_d = 1024
        n_tiles_r = triton.cdiv(L, rows_per_cta)
        n_tiles_d = triton.cdiv(D, block_d)
        part_dpg = torch.empty((B, n_tiles_r, D), device=dxo_c.device, dtype=torch.float32)
        _res_gate_bwd_kernel[(n_tiles_r, B * n_tiles_d)](
            dxo_c, dxm_c, pregate.contiguous(), wo_c,
            dx_tot, d_wo, part_dpg, L, D,
            ADD_TWO=True, BLOCK_D=block_d, ROWS_PER_CTA=rows_per_cta, num_warps=8,
        )
        d_pg = part_dpg.sum(dim=1, keepdim=True).to(pregate.dtype)
        return dx_tot, d_pg, d_wo

    @_res_gate_bwd_op.register_fake
    def _(d_xmid_out, d_xmid_mlp, pregate, wo_out):
        return torch.empty_like(d_xmid_out), torch.empty_like(pregate), torch.empty_like(wo_out)

    @torch.library.custom_op("fizgig::krea2_post_gate_bwd", mutates_args=())
    def _post_gate_bwd_op(
        d_out: torch.Tensor,
        postgate: torch.Tensor,
        mlp_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = d_out.shape
        do_c = d_out.contiguous()
        mo_c = mlp_out.contiguous()
        d_mo = torch.empty_like(mo_c)
        rows_per_cta = 64
        block_d = 1024
        n_tiles_r = triton.cdiv(L, rows_per_cta)
        n_tiles_d = triton.cdiv(D, block_d)
        part_dpg = torch.empty((B, n_tiles_r, D), device=do_c.device, dtype=torch.float32)
        _res_gate_bwd_kernel[(n_tiles_r, B * n_tiles_d)](
            do_c, do_c, postgate.contiguous(), mo_c,
            do_c, d_mo, part_dpg, L, D,
            ADD_TWO=False, BLOCK_D=block_d, ROWS_PER_CTA=rows_per_cta, num_warps=8,
        )
        d_pg = part_dpg.sum(dim=1, keepdim=True).to(postgate.dtype)
        return d_pg, d_mo

    @_post_gate_bwd_op.register_fake
    def _(d_out, postgate, mlp_out):
        return torch.empty_like(postgate), torch.empty_like(mlp_out)

    def _run_gate_mul_bhld_fwd(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if o.ndim == 4 and o.is_cuda and o.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and o.stride(-1) == 1 and _is_real_cuda_tensor(o):
            gate_c = gate.contiguous()
            out = torch.empty_like(gate_c)
            o_blhd = o.transpose(1, 2)
            if o_blhd.is_contiguous():
                # Fast flat 1D path when SDPA returns [B, L, H, D]-strided output (~650 GB/s).
                n = out.numel()
                if n > 0:
                    _gate_mul_1d_fwd_kernel[(triton.cdiv(n, 2048),)](o_blhd, gate_c, out, n, BLOCK=2048, num_warps=8)
                return out
            B, H, L, DH = o.shape
            rows = 4
            _gate_mul_bhld_fwd_kernel[(triton.cdiv(L, rows), B * H)](
                o, gate_c, out,
                o.stride(0), o.stride(1), o.stride(2),
                H, L, DH,
                BLOCK_HD=triton.next_power_of_2(DH), ROWS=rows, num_warps=4,
            )
            return out
        o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
        return o_bld * torch.sigmoid(gate)

    @torch.library.custom_op("fizgig::krea2_gate_mul_bhld_fwd", mutates_args=())
    def _gate_mul_bhld_fwd_op(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _run_gate_mul_bhld_fwd(o, gate)

    @_gate_mul_bhld_fwd_op.register_fake
    def _(o, gate):
        return torch.empty_like(gate)

    @torch.library.custom_op("fizgig::krea2_gate_mul_bhld_recomp", mutates_args=())
    def _gate_mul_bhld_recomp_op(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _run_gate_mul_bhld_fwd(o, gate)

    @_gate_mul_bhld_recomp_op.register_fake
    def _(o, gate):
        return torch.empty_like(gate)

    @torch.library.custom_op("fizgig::krea2_gate_mul_bhld_bwd", mutates_args=())
    def _gate_mul_bhld_bwd_op(o: torch.Tensor, gate: torch.Tensor, d_gated: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if o.ndim == 4 and o.is_cuda and o.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and o.stride(-1) == 1 and _is_real_cuda_tensor(o):
            B, H, L, DH = o.shape
            gate_c = gate.contiguous()
            dg_c = d_gated.contiguous()
            d_gate = torch.empty_like(gate_c)
            o_blhd = o.transpose(1, 2)
            if o_blhd.is_contiguous():
                # Fast flat 1D path preserving [B, L, H, D] strides on d_o (~650 GB/s, zero transpose).
                d_o_blhd = torch.empty_like(gate_c)
                n = gate_c.numel()
                if n > 0:
                    _gate_mul_1d_bwd_kernel[(triton.cdiv(n, 2048),)](
                        o_blhd, gate_c, dg_c, d_o_blhd, d_gate, n, BLOCK=2048, num_warps=8
                    )
                return d_o_blhd.view(B, L, H, DH).transpose(1, 2), d_gate
            d_o = torch.empty_like(o)
            rows = 4
            _gate_mul_bhld_bwd_kernel[(triton.cdiv(L, rows), B * H)](
                o, gate_c, dg_c, d_o, d_gate,
                o.stride(0), o.stride(1), o.stride(2),
                d_o.stride(0), d_o.stride(1), d_o.stride(2),
                H, L, DH,
                BLOCK_HD=triton.next_power_of_2(DH), ROWS=rows, num_warps=4,
            )
            return d_o, d_gate
        o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
        sig = torch.sigmoid(gate)
        sig_f = sig.float()
        d_o_bld = (d_gated * sig).to(o.dtype)
        d_o = d_o_bld.reshape(o.shape[0], o.shape[2], o.shape[1], o.shape[3]).transpose(1, 2) if o.ndim == 4 else d_o_bld
        d_gate = (d_gated.float() * (o_bld.float() * sig_f) * (1.0 - sig_f)).to(gate.dtype)
        return d_o, d_gate

    @_gate_mul_bhld_bwd_op.register_fake
    def _(o, gate, d_gated):
        return torch.empty_like(o), torch.empty_like(gate)
else:
    _rmsnorm_mod_fwd_op = None
    _rmsnorm_mod_recomp_op = None
    _rmsnorm_mod_bwd_op = None
    _res_rmsnorm_mod_fwd_op = None
    _res_rmsnorm_mod_recomp_op = None
    _res_gate_bwd_op = None
    _post_gate_bwd_op = None
    _gate_mul_bhld_fwd_op = None
    _gate_mul_bhld_recomp_op = None
    _gate_mul_bhld_bwd_op = None
    _swiglu_fwd_op = None
    _swiglu_bwd_op = None
    _swiglu_fwd_mgu_op = None
    _swiglu_bwd_mgu_op = None


def _zero_copy_fused_gate_up_weight(w_gate: torch.Tensor, w_up: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a zero-copy ``[2*H, D]`` view when ``w_gate`` and ``w_up`` are contiguous and
    back-to-back in the same underlying storage (true for all Krea 2 streamed blocks in ring_flat
    and fused resident blocks)."""
    if (
        w_gate.is_contiguous()
        and w_up.is_contiguous()
        and w_gate.shape == w_up.shape
        and w_gate.dtype == w_up.dtype
        and w_gate.device == w_up.device
        and w_up.data_ptr() == w_gate.data_ptr() + w_gate.numel() * w_gate.element_size()
        and w_gate.untyped_storage().data_ptr() == w_up.untyped_storage().data_ptr()
    ):
        H, D = w_gate.shape
        out = torch.empty(0, dtype=w_gate.dtype, device=w_gate.device)
        out.set_(w_gate.untyped_storage(), w_gate.storage_offset(), (2 * H, D), (D, 1))
        return out
    return None


@torch.library.custom_op("fizgig::krea2_gate_up_fwd_mgu", mutates_args=())
def _gate_up_fwd_mgu_op(
    h2: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    b_gate: Optional[torch.Tensor],
    b_up: Optional[torch.Tensor],
    g_xd2: Optional[torch.Tensor],
    g_wu_c: Optional[torch.Tensor],
    u_xd2: Optional[torch.Tensor],
    u_wu_c: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute fused ``[BL, 2*H]`` output of ``gate(h2) || up(h2)`` plus optional LoRA up terms
    in-place inside the custom_op so TorchInductor never functionalizes slice ``addmm_`` into
    200 MB clone/slice_scatter copies."""
    H = w_gate.shape[0]
    mgu2 = None
    if b_gate is None and b_up is None:
        w_gu = _zero_copy_fused_gate_up_weight(w_gate, w_up)
        if w_gu is not None:
            mgu2 = F.linear(h2, w_gu)
    if mgu2 is None:
        mgu2 = torch.empty((h2.shape[0], 2 * H), device=h2.device, dtype=h2.dtype)
        torch.mm(h2, w_gate.t(), out=mgu2[:, :H])
        torch.mm(h2, w_up.t(), out=mgu2[:, H:])
        if b_gate is not None:
            mgu2[:, :H].add_(b_gate)
        if b_up is not None:
            mgu2[:, H:].add_(b_up)
    if g_xd2 is not None and g_wu_c is not None:
        mgu2[:, :H].addmm_(g_xd2, g_wu_c.t())
    if u_xd2 is not None and u_wu_c is not None:
        mgu2[:, H:].addmm_(u_xd2, u_wu_c.t())
    return mgu2


@_gate_up_fwd_mgu_op.register_fake
def _(h2, w_gate, w_up, b_gate, b_up, g_xd2, g_wu_c, u_xd2, u_wu_c):
    return torch.empty((h2.shape[0], 2 * w_gate.shape[0]), device=h2.device, dtype=h2.dtype)


@torch.library.custom_op("fizgig::krea2_gate_up_bwd_dh_mgu", mutates_args=())
def _gate_up_bwd_dh_mgu_op(
    dmgu2: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    gxd2: Optional[torch.Tensor],
    g_wd: Optional[torch.Tensor],
    uxd2: Optional[torch.Tensor],
    u_wd: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute ``dmgu2 @ [w_gate; w_up] (+ LoRA d_h)`` via ONE zero-copy ``[BL, 2H] @ [2H, D]``
    GEMM (beats both NN and TT split-GEMMs across all sequence lengths, especially -54 ms at L=3949)."""
    w_gu = _zero_copy_fused_gate_up_weight(w_gate, w_up)
    if w_gu is not None:
        d_h = torch.mm(dmgu2, w_gu)
        if gxd2 is not None and g_wd is not None:
            d_h.addmm_(gxd2, g_wd)
        if uxd2 is not None and u_wd is not None:
            d_h.addmm_(uxd2, u_wd)
        return d_h
    H = w_gate.shape[0]
    return _gate_up_bwd_dh_op(
        dmgu2[:, :H].contiguous(), w_gate, dmgu2[:, H:].contiguous(), w_up,
        gxd2, g_wd, uxd2, u_wd,
    )


@_gate_up_bwd_dh_mgu_op.register_fake
def _(dmgu2, w_gate, w_up, gxd2, g_wd, uxd2, u_wd):
    return torch.empty((dmgu2.shape[0], w_gate.shape[1]), device=dmgu2.device, dtype=dmgu2.dtype)


@torch.library.custom_op("fizgig::krea2_gate_up_bwd_dh", mutates_args=())
def _gate_up_bwd_dh_op(
    d_mg2: torch.Tensor,
    w_gate: torch.Tensor,
    d_mu2: torch.Tensor,
    w_up: torch.Tensor,
    gxd2: Optional[torch.Tensor],
    g_wd: Optional[torch.Tensor],
    uxd2: Optional[torch.Tensor],
    u_wd: Optional[torch.Tensor],
) -> torch.Tensor:
    """Compute ``d_mg2 @ w_gate + d_mu2 @ w_up (+ optional LoRA d_h terms)`` with cuBLAS epilogue
    fusion (``addmm_``) and TT-layout bypass for Ampere/Ada's legacy 17%-occupancy ``s1688_nn``
    splitK fallback on 128-aligned sequence lengths (>= 2560, != 2688). Wrapped as a custom_op so
    the ``M % 128`` dispatch adds zero SymInt guards or recompiles under ``torch.compile``."""
    M, K = d_mg2.shape
    use_tt = (
        d_mg2.is_cuda
        and d_mg2.dtype == torch.bfloat16
        and w_gate.dtype == torch.bfloat16
        and M >= 2560
        and M != 2688
        and (M % 128) == 0
        and K >= 8192
    )
    if use_tt:
        d_h_t = torch.mm(w_gate.t(), d_mg2.t())
        d_h_t.addmm_(w_up.t(), d_mu2.t())
        if gxd2 is not None and g_wd is not None:
            d_h_t.addmm_(g_wd.t(), gxd2.t())
        if uxd2 is not None and u_wd is not None:
            d_h_t.addmm_(u_wd.t(), uxd2.t())
        return d_h_t.t().contiguous()
    d_h = torch.mm(d_mg2, w_gate)
    d_h.addmm_(d_mu2, w_up)
    if gxd2 is not None and g_wd is not None:
        d_h.addmm_(gxd2, g_wd)
    if uxd2 is not None and u_wd is not None:
        d_h.addmm_(uxd2, u_wd)
    return d_h


@_gate_up_bwd_dh_op.register_fake
def _(d_mg2, w_gate, d_mu2, w_up, gxd2, g_wd, uxd2, u_wd):
    return torch.empty((d_mg2.shape[0], w_gate.shape[1]), device=d_mg2.device, dtype=d_mg2.dtype)


@torch.library.custom_op("fizgig::krea2_qkvg_bwd_dh", mutates_args=())
def _qkvg_bwd_dh_op(
    dq2: torch.Tensor,
    wq: torch.Tensor,
    dk2: torch.Tensor,
    wk: torch.Tensor,
    dv2: torch.Tensor,
    wv: torch.Tensor,
    dg2: torch.Tensor,
    wg: torch.Tensor,
    qxd2: Optional[torch.Tensor],
    q_wd: Optional[torch.Tensor],
    kxd2: Optional[torch.Tensor],
    k_wd: Optional[torch.Tensor],
    vxd2: Optional[torch.Tensor],
    v_wd: Optional[torch.Tensor],
    gxd2: Optional[torch.Tensor],
    g_wd: Optional[torch.Tensor],
) -> torch.Tensor:
    """In-place 4-way ``addmm_`` accumulation of ``d_h1`` for Attention Q/K/V/Gate backward,
    eliminating three temporary ``[L, D]`` buffers (~113 MiB) and the 4-way addition kernel (~15 ms)."""
    d_h = torch.mm(dq2, wq)
    d_h.addmm_(dk2, wk)
    d_h.addmm_(dv2, wv)
    d_h.addmm_(dg2, wg)
    if qxd2 is not None and q_wd is not None:
        d_h.addmm_(qxd2, q_wd)
    if kxd2 is not None and k_wd is not None:
        d_h.addmm_(kxd2, k_wd)
    if vxd2 is not None and v_wd is not None:
        d_h.addmm_(vxd2, v_wd)
    if gxd2 is not None and g_wd is not None:
        d_h.addmm_(gxd2, g_wd)
    return d_h


@_qkvg_bwd_dh_op.register_fake
def _(dq2, wq, dk2, wk, dv2, wv, dg2, wg, qxd2, q_wd, kxd2, k_wd, vxd2, v_wd, gxd2, g_wd):
    return torch.empty((dq2.shape[0], wq.shape[1]), device=dq2.device, dtype=dq2.dtype)


# Distinct recompute op invoked only inside _FusedGateWoResidual.backward so AOTAutograd's
# joint-graph CSE cannot merge forward `o_bld * sigmoid(gate)` with backward and silently save
# an extra [B, L, D] tensor (~38-49 MB/block, which also has 4-28% 4-bit escape rates).
@torch.library.custom_op("fizgig::krea2_sigmoid_gate_recomp", mutates_args=())
def _sigmoid_gate_recomp_op(o_bld: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sig = torch.sigmoid(gate)
    return sig, o_bld * sig


@_sigmoid_gate_recomp_op.register_fake
def _(o_bld, gate):
    return torch.empty_like(gate), torch.empty_like(o_bld)


def _can_use_triton_swiglu(mg: torch.Tensor, mu: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and _swiglu_fwd_op is not None
        and _swiglu_bwd_op is not None
        and mg.is_cuda
        and (torch.compiler.is_compiling() or _is_real_cuda_tensor(mg))
        and mg.dtype == torch.bfloat16
        and mu.dtype == torch.bfloat16
    )


def _can_use_triton_rmsnorm_mod(x: torch.Tensor, norm_scale: torch.Tensor, mod_scale: torch.Tensor, mod_shift: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and _rmsnorm_mod_fwd_op is not None
        and x.is_cuda
        and (torch.compiler.is_compiling() or _is_real_cuda_tensor(x))
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[2] <= 8192
        and not norm_scale.requires_grad
        and mod_scale.ndim == 3
        and mod_scale.shape[0] == x.shape[0]
        and mod_scale.shape[1] == 1
        and mod_scale.shape[2] == x.shape[2]
        and mod_shift.shape == mod_scale.shape
    )


def fused_rmsnorm_mod(x: torch.Tensor, norm: nn.Module, mod_scale: torch.Tensor, mod_shift: torch.Tensor) -> torch.Tensor:
    """Compute ``(1 + mod_scale) * norm(x) + mod_shift`` via persistent Triton kernel when eligible."""
    scale = getattr(norm, "scale", None)
    eps = getattr(norm, "eps", None)
    if scale is not None and eps is not None and _can_use_triton_rmsnorm_mod(x, scale, mod_scale, mod_shift):
        y, _ = _rmsnorm_mod_fwd_op(x, scale, mod_scale, mod_shift, float(eps))
        return y
    return (1.0 + mod_scale) * norm(x) + mod_shift

# Only offload large activation tensors (>= 8 MiB); small LoRA rank intermediates stay on GPU
# to avoid launching dozens of tiny DMA transfers per block.
_MIN_OFFLOAD_BYTES = 8 * 1024 * 1024
_ALIGN = 256


def parse_tail_gpu_choice(val) -> str:
    """Normalize UI/CLI tail-block choice ('Off (0)', 'Auto', '2', 0, None) -> '0' | 'auto' | '<int>'."""
    if val is None or val is False:
        return "0"
    s = str(val).strip().lower()
    if s in ("", "0", "off", "off (0)", "false", "none"):
        return "0"
    if s == "auto":
        return "auto"
    head = s.split()[0]
    try:
        iv = max(0, int(head))
        return str(iv)
    except ValueError:
        return "0"


def act_offload_4bit_enabled(act_offload_4bit: bool = False) -> bool:
    """True when Per-Tile 4-bit lossless activation compression (+ selective Attention offload) is on."""
    env = os.environ.get("FIZGIG_ACT_OFFLOAD_4BIT", "").strip().lower()
    if env:
        return env not in ("0", "off", "false", "none")
    return bool(act_offload_4bit)


def act_async_unpack_enabled() -> bool:
    """Overlap 4-bit activation unpack on a separate ``unpack_stream`` when safe.

    Defaults to ``False`` on Windows (WDDM) because a second compute stream waiting on Copy-Engine
    ``h2d_stream`` triggers WDDM cross-stream GPU scheduling stalls (~37 ms/block on RTX 4080),
    whereas inline unpack on the compute stream takes only ~0.9-1.6 ms/block. Defaults to ``True``
    on Linux (TCC/bare-metal CUDA). Overridable via ``FIZGIG_ACT_ASYNC_UNPACK=0|1``.
    """
    env = os.environ.get("FIZGIG_ACT_ASYNC_UNPACK", "").strip().lower()
    if env:
        return env not in ("0", "off", "false", "none")
    return sys.platform != "win32"


def estimate_pruned_attn_bytes(
    max_seq_len: int,
    batch_size: int = 1,
    features: int = 6144,
    kv_features: int = 1536,
) -> int:
    """Estimated raw saved activation bytes per block for ``_PrunedAttnSubBlock``
    (``q_raw, k_raw, v, gate, o, wo_out`` with ``x_mid`` eliminated + tiny fp32 ``lse``)."""
    n = max(1, int(batch_size)) * max(1, int(max_seq_len))
    return n * (3 * int(features) + 2 * int(kv_features)) * 2 + n * 192


def select_interleaved_indices(indices: list[int], count: int) -> set[int]:
    """Select ``count`` evenly-interleaved indices from ``indices`` (midpoint formula) so
    heavy full-block (Attn + SwiGLU) offload blocks alternate with SwiGLU-only blocks."""
    n = len(indices)
    k = max(0, min(n, int(count)))
    if k <= 0:
        return set()
    if k >= n:
        return set(indices)
    return {indices[((2 * i + 1) * n) // (2 * k)] for i in range(k)}


def resolve_attn_offload_count(
    n_offload: int,
    *,
    max_seq_len: int,
    blocks_to_swap: int,
    avail_ram_gb: float,
    swiglu_packed_gb: float,
    attn_packed_gb: float,
    ram_reserve_gb: float = 10.0,
) -> int:
    """Pick how many offloaded blocks also offload Pruned Attention (4-bit compressed) to balance
    Backward Compute vs Backward DMA without overflowing host RAM.

    Overridable via ``FIZGIG_ATTN_OFFLOAD_BLOCKS=auto|0|<int>`` for clean A/B benchmarking.
    """
    if n_offload <= 0:
        return 0
    env = os.environ.get("FIZGIG_ATTN_OFFLOAD_BLOCKS", "").strip().lower()
    if env and env != "auto":
        if env in ("0", "off", "false", "none"):
            return 0
        try:
            req = max(0, min(n_offload, int(env)))
        except ValueError:
            req = 0
    else:
        # Equilibrium K(L, swap) calibrated via 28-block RTX 4080 PCIe 4.0 x16 CUPTI traces with
        # Huffman weight compression + fused GateUp mgu + out-of-place 4-bit activation unpack:
        # balances BWD SM active time against BWD H2D time (~97% GPU utilization, zero excess H2D wait).
        if blocks_to_swap <= 24:
            frac = 0.82 if max_seq_len >= 3400 else 0.75
        else:
            frac = 0.75 if max_seq_len >= 3400 else 0.50
        req = max(1, min(n_offload, int(round(n_offload * frac))))

    # Clamp to host RAM headroom (after accounting for all SwiGLU packed pools).
    rem_ram = max(0.0, float(avail_ram_gb) - float(ram_reserve_gb) - n_offload * swiglu_packed_gb * 1.05)
    max_by_ram = int(rem_ram // max(0.02, attn_packed_gb * 1.05))
    return max(0, min(req, max_by_ram))


def resolve_act_offload_spec(
    *,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
    act_offload_4bit: bool = False,
) -> str:
    """Resolve effective mode spec. Env var ``FIZGIG_KREA2_ACT_OFFLOAD`` overrides UI/CLI flags."""
    env = os.environ.get("FIZGIG_KREA2_ACT_OFFLOAD", "").strip().lower()
    if env:
        if env in ("0", "off", "false", "none"):
            return "off"
        if env in ("1", "on", "true", "auto"):
            return "auto"
        return env
    tail = parse_tail_gpu_choice(unckpt_tail_blocks)
    off_on = bool(swiglu_act_offload) or act_offload_4bit_enabled(act_offload_4bit)
    if not off_on and tail == "0":
        return "off"
    if off_on and tail == "0":
        return "offload"
    if not off_on and tail == "auto":
        return "gpu"
    if off_on and tail == "auto":
        return "auto"
    if not off_on:
        return f"gpu:{tail}"
    return f"offload:auto,gpu:{tail}"


def krea2_act_offload_spec(
    *,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
    act_offload_4bit: bool = False,
) -> str:
    """Backward-compatible alias for ``resolve_act_offload_spec``."""
    return resolve_act_offload_spec(
        swiglu_act_offload=swiglu_act_offload,
        unckpt_tail_blocks=unckpt_tail_blocks,
        act_offload_4bit=act_offload_4bit,
    )


def krea2_act_offload_enabled(
    *,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
    act_offload_4bit: bool = False,
) -> bool:
    return resolve_act_offload_spec(
        swiglu_act_offload=swiglu_act_offload,
        unckpt_tail_blocks=unckpt_tail_blocks,
        act_offload_4bit=act_offload_4bit,
    ) != "off"


def _parse_manual_spec(spec: str, n_blocks: int) -> Optional[tuple[Optional[int], Optional[int]]]:
    """Parse explicit overrides like 'offload:22,gpu:6', 'gpu:5', 'offload:20', or 'offload:auto,gpu:2'.

    Returns ``(n_off_or_auto_None, k_gpu_or_auto_None)`` where ``-1`` signals 'auto' for that axis,
    or ``None`` if ``spec`` is not a colon-delimited manual spec.
    """
    if ":" not in spec:
        return None
    k_gpu: Optional[int] = None
    n_off: Optional[int] = None
    for part in spec.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        key, val = part.split(":", 1)
        key, val = key.strip(), val.strip().lower()
        if val == "auto":
            iv = -1
        else:
            try:
                iv = max(0, int(val))
            except ValueError:
                continue
        if key in ("gpu", "keep", "k_gpu"):
            k_gpu = -1 if iv < 0 else min(n_blocks, iv)
        elif key in ("offload", "off", "mlp", "n_offload"):
            n_off = -1 if iv < 0 else min(n_blocks, iv)
    if k_gpu is None and n_off is None:
        return None
    if k_gpu is None:
        k_gpu = 0
    if n_off is None:
        n_off = 0
    return n_off, k_gpu


@dataclass
class HybridPlan:
    n_blocks: int
    n_offload: int  # blocks [n_ckpt .. n_ckpt + n_offload) use SwiGLU PCIe offload
    k_gpu: int      # last k_gpu blocks [n_blocks - k_gpu .. n_blocks) run full-GPU uncheckpointed
    max_seq_len: int
    est_full_gb: float
    est_mlp_gb: float
    reason: str

    @property
    def n_ckpt(self) -> int:
        return max(0, self.n_blocks - self.k_gpu - self.n_offload)

    def mode_for(self, block_idx: int) -> str:
        if block_idx >= self.n_blocks - self.k_gpu:
            return "full_gpu"
        if block_idx >= self.n_ckpt:
            return "swiglu_offload"
        return "full_ckpt"

    @property
    def active(self) -> bool:
        return self.k_gpu > 0 or self.n_offload > 0


def estimate_block_act_bytes(
    max_seq_len: int,
    batch_size: int = 1,
    features: int = 6144,
    mlp_dim: int = 16384,
) -> tuple[int, int]:
    """Return (full_gpu_bytes, swiglu_offload_bytes) for one Krea 2 SingleStreamBlock with
    pruned SwiGLU (102 MiB ``act`` omitted). Verified against L=3260 probe on RTX 4080."""
    tokens = max(256, int(max_seq_len)) * max(1, int(batch_size))
    token_vec = tokens * int(features) * 2  # bf16
    mlp_vec = tokens * int(mlp_dim) * 2     # bf16
    # SwiGLU saved >=8 MiB: mg (mlp_vec) + mu (mlp_vec) + h_mlp_in (token_vec) + mlp_out (token_vec)
    swiglu_bytes = 2 * mlp_vec + 2 * token_vec
    # Full block adds Attention saved tensors (~7.2 * token_vec: q, k, v, attn_out, gate, prenorm, x_mid)
    full_bytes = swiglu_bytes + int(7.5 * token_vec)
    return full_bytes, swiglu_bytes


def plan_hybrid_blocks(
    n_blocks: int,
    max_seq_len: int,
    *,
    batch_size: int = 1,
    features: int = 6144,
    mlp_dim: int = 16384,
    free_vram_gb: float,
    avail_ram_gb: float,
    upcoming_vram_gb: float = 0.0,
    spec: str = "auto",
    ram_reserve_gb: float = 10.0,
    platform: Optional[str] = None,
) -> HybridPlan:
    """Dynamically split ``n_blocks`` into (full_ckpt prefix, swiglu_offload middle, full_gpu tail)
    from live free VRAM and available host RAM — never hardcodes block counts."""
    full_b, mlp_b = estimate_block_act_bytes(max_seq_len, batch_size, features, mlp_dim)
    full_gb = full_b / (1024 ** 3)
    mlp_gb = mlp_b / (1024 ** 3)

    if spec == "off" or n_blocks <= 0:
        return HybridPlan(n_blocks, 0, 0, max_seq_len, full_gb, mlp_gb, "disabled")

    # Baseline dynamic VRAM delta during a checkpointed step (excluding upcoming grad/opt/ema),
    # calibrated on real 28-block Krea 2 BF16 with 28 variable-length buckets + masked background
    # thinning on RTX 4080 16 GB Windows (compile cubins + allocator fragmentation under variable L
    # without expandable_segments + WDDM desktop headroom).
    is_win = (platform or sys.platform) == "win32"
    token_vec_gb = (max(256, int(max_seq_len)) * max(1, int(batch_size)) * features * 2) / (1024 ** 3)
    step_overhead_gb = n_blocks * token_vec_gb + 2.2 + (2.4 if is_win else 0.9)
    usable_vram = max(0.0, float(free_vram_gb) - float(upcoming_vram_gb) - step_overhead_gb)
    # Fixed 2-slot GPU activation ring shared by forward staging (D2H) and backward prefetch (H2D).
    ring_vram_gb = 2.0 * mlp_gb * 1.15
    max_ram_blocks = max(0, int((float(avail_ram_gb) - float(ram_reserve_gb)) // max(0.05, mlp_gb * 1.05)))

    manual = _parse_manual_spec(spec, n_blocks)
    if manual is not None:
        n_off_req, k_gpu_req = manual
        if k_gpu_req < 0:
            avail_for_tail = max(0.0, usable_vram - (ring_vram_gb if n_off_req != 0 else 0.0))
            k_gpu = min(n_blocks, int(avail_for_tail // max(0.05, full_gb)))
        else:
            k_gpu = min(n_blocks, k_gpu_req)
        remain = max(0, n_blocks - k_gpu)
        if n_off_req < 0:
            n_off = min(remain, max_ram_blocks)
        else:
            n_off = min(remain, n_off_req)
        return HybridPlan(
            n_blocks, n_off, k_gpu, max_seq_len, full_gb, mlp_gb,
            f"custom ({spec}): {n_blocks - k_gpu - n_off} ckpt, {n_off} SwiGLU-offload "
            f"(~{n_off * mlp_gb:.1f} GiB RAM, {ring_vram_gb if n_off else 0.0:.2f} GiB ring), "
            f"{k_gpu} GPU-unckpt (~{k_gpu * full_gb:.1f} GiB VRAM)",
        )

    if spec == "offload":
        n_off = min(n_blocks, max_ram_blocks)
        if n_off == 0:
            return HybridPlan(
                n_blocks, 0, 0, max_seq_len, full_gb, mlp_gb,
                f"offload-only skipped (RAM short: {avail_ram_gb:.1f} GiB avail)",
            )
        return HybridPlan(
            n_blocks, n_off, 0, max_seq_len, full_gb, mlp_gb,
            f"offload-only: {n_blocks - n_off} ckpt, {n_off} SwiGLU-offload "
            f"(~{n_off * mlp_gb:.1f} GiB RAM, {ring_vram_gb:.2f} GiB fixed ring), 0 GPU-unckpt",
        )

    if spec == "gpu":
        k_gpu = min(n_blocks, int(usable_vram // max(0.05, full_gb)))
        return HybridPlan(
            n_blocks, 0, k_gpu, max_seq_len, full_gb, mlp_gb,
            f"gpu-only: {k_gpu} tail blocks in VRAM (~{k_gpu * full_gb:.2f} GiB of {usable_vram:.2f} GiB headroom)",
        )

    # Auto hybrid: first check if all n_blocks fit in GPU VRAM directly (no offload needed!)
    k_gpu_all = min(n_blocks, int(usable_vram // max(0.05, full_gb)))
    if k_gpu_all >= n_blocks:
        return HybridPlan(
            n_blocks, 0, n_blocks, max_seq_len, full_gb, mlp_gb,
            f"auto: all {n_blocks} blocks fit uncheckpointed in VRAM ({usable_vram:.2f} GiB headroom)",
        )

    usable_with_ring = max(0.0, usable_vram - ring_vram_gb)
    k_gpu = min(n_blocks, int(usable_with_ring // max(0.05, full_gb)))
    remain = n_blocks - k_gpu
    n_off = min(remain, max_ram_blocks)

    # If RAM cannot offload anything, reclaim ring_vram_gb back for GPU-only blocks.
    if n_off == 0:
        k_gpu = k_gpu_all
        return HybridPlan(
            n_blocks, 0, k_gpu, max_seq_len, full_gb, mlp_gb,
            f"auto (RAM short: {avail_ram_gb:.1f} GiB avail): {k_gpu} GPU-unckpt, 0 offloaded",
        )

    return HybridPlan(
        n_blocks, n_off, k_gpu, max_seq_len, full_gb, mlp_gb,
        f"auto: {n_blocks - k_gpu - n_off} ckpt, {n_off} SwiGLU-offload (~{n_off * mlp_gb:.1f} GiB RAM), "
        f"{k_gpu} GPU-unckpt (~{k_gpu * full_gb:.1f} GiB VRAM + {ring_vram_gb:.2f} GiB ring)",
    )


# ---------------------------------------------------------------------------
# 1. Ring-safe frozen Linear (never saves weight tensor in autograd SavedVariable)
# ---------------------------------------------------------------------------

class _StreamedFrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, linear_mod: nn.Linear):
        ctx.linear_mod = linear_mod
        return F.linear(x, linear_mod.weight, linear_mod.bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w = ctx.linear_mod.weight
        return torch.matmul(grad_out, w), None


def _streamed_frozen_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled() or not x.requires_grad:
        return F.linear(x, self.weight, self.bias)
    return _StreamedFrozenLinearFn.apply(x, self)


def patch_streamed_base_linears(blocks: list[nn.Module]) -> int:
    """Patch frozen BF16 base nn.Linears inside ``blocks`` so autograd never holds a versioned
    SavedVariable reference to ring-buffer weights. Safe under torch.compile(fullgraph=True)."""
    count = 0
    for blk in blocks:
        for m in blk.modules():
            base = m.base if isinstance(m, LoRALinear) else m
            if not isinstance(base, nn.Linear):
                continue
            if getattr(base, "_is_int8", False) or getattr(base, "_is_nf4", False):
                continue
            if base.weight is None or base.weight.requires_grad:
                continue
            if getattr(base, "_fizgig_streamed_linear_patched", False):
                continue
            base._fizgig_orig_forward = base.forward
            base.forward = _streamed_frozen_linear_forward.__get__(base, type(base))
            base._fizgig_streamed_linear_patched = True
            count += 1
    return count


def unpatch_streamed_base_linears(blocks: list[nn.Module]) -> int:
    count = 0
    for blk in blocks:
        for m in blk.modules():
            base = m.base if isinstance(m, LoRALinear) else m
            if getattr(base, "_fizgig_streamed_linear_patched", False):
                base.forward = base._fizgig_orig_forward
                delattr(base, "_fizgig_orig_forward")
                delattr(base, "_fizgig_streamed_linear_patched")
                count += 1
    return count


# ---------------------------------------------------------------------------
# 2. Pruned SwiGLU down-projection (omits 102 MiB intermediate `act = silu(mg) * mu`)
# ---------------------------------------------------------------------------

class _FusedSiluMulDown(torch.autograd.Function):
    """Computes ``down(F.silu(mg) * mu)`` (frozen base + optional single trainable LoRA) without
    saving ``act = F.silu(mg) * mu``. Uses vectorized bit-exact Triton SwiGLU kernels and cuBLAS
    ``addmm`` epilogue fusion for LoRA, cutting SwiGLU HBM traffic and peak VRAM (~400 MiB)."""

    @staticmethod
    def forward(ctx, mg: torch.Tensor, mu: torch.Tensor, down_base: nn.Linear, wd, wu, scale: float):
        act = _swiglu_fwd_op(mg, mu) if _can_use_triton_swiglu(mg, mu) else (F.silu(mg) * mu)
        x2 = act.reshape(-1, act.shape[-1])
        out2 = F.linear(x2, down_base.weight, down_base.bias)
        has_lora = wd is not None and wu is not None and scale != 0.0
        if has_lora:
            xd2 = torch.mm(x2, wd.to(act.dtype).t())
            if scale != 1.0:
                xd2 = xd2 * scale
            out2 = torch.addmm(out2, xd2, wu.to(act.dtype).t())
            ctx.save_for_backward(mg, mu, xd2, wd, wu)
        else:
            ctx.save_for_backward(mg, mu)
        out = out2.reshape(*act.shape[:-1], out2.shape[-1])
        ctx.down_base = down_base
        ctx.has_lora = has_lora
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            mg, mu, xd2, wd, wu = ctx.saved_tensors
        else:
            mg, mu = ctx.saved_tensors
            xd2 = wd = wu = None

        g2 = grad_out.to(mg.dtype).reshape(-1, grad_out.shape[-1])
        d_act2 = torch.mm(g2, ctx.down_base.weight)

        dwd = dwu = gxd2 = None
        if ctx.has_lora:
            gxd2 = torch.mm(g2, wu.to(mg.dtype))
            dwu = torch.mm(g2.t(), xd2).to(wu.dtype)
            if ctx.scale != 1.0:
                gxd2 = gxd2 * ctx.scale
            d_act2 = torch.addmm(d_act2, gxd2, wd.to(mg.dtype))
        d_act = d_act2.reshape(mg.shape)

        if _can_use_triton_swiglu(mg, mu):
            d_mg, d_mu, act = _swiglu_bwd_op(mg, mu, d_act, ctx.has_lora)
            if ctx.has_lora:
                dwd = torch.mm(gxd2.t(), act.reshape(-1, act.shape[-1])).to(wd.dtype)
            return d_mg, d_mu, None, dwd, dwu, None

        # Exact fp32 fallback for non-CUDA / non-bf16 / no-Triton environments.
        mg_f = mg.float()
        sig_f = torch.sigmoid(mg_f)
        silu_f = mg_f * sig_f
        d_silu_f = sig_f * (1.0 + mg_f * (1.0 - sig_f))
        if ctx.has_lora:
            act = (silu_f * mu.float()).to(mg.dtype)
            dwd = torch.mm(gxd2.t(), act.reshape(-1, act.shape[-1])).to(wd.dtype)
        d_act_f = d_act.float()
        d_mu = (d_act_f * silu_f).to(mu.dtype)
        d_mg = (d_act_f * mu.float() * d_silu_f).to(mg.dtype)
        return d_mg, d_mu, None, dwd, dwu, None


def _run_pruned_swiglu_down(down_mod: nn.Module, mg: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Use ``_FusedSiluMulDown`` when ``down_mod`` is a BF16 frozen base with at most one trainable
    standard LoRA adapter; otherwise fall back cleanly to ``down_mod(F.silu(mg) * mu)``."""
    if not torch.is_grad_enabled() or METER.on is not None:
        return down_mod(F.silu(mg) * mu)
    if isinstance(down_mod, LoRALinear):
        base = down_mod.base
        if (
            isinstance(base, nn.Linear)
            and not getattr(base, "_is_int8", False)
            and not getattr(base, "_is_nf4", False)
            and base.weight is not None
            and not base.weight.requires_grad
            and mg.dtype in (torch.bfloat16, torch.float16)
        ):
            active = [(n, ad, float(down_mod.scales.get(n, 0.0)))
                      for n, ad in down_mod.adapters.items() if down_mod.scales.get(n, 0.0)]
            if not active:
                return _FusedSiluMulDown.apply(mg, mu, base, None, None, 0.0)
            if len(active) == 1:
                n, ad, sc = active[0]
                if n == TRAINABLE and isinstance(ad, nn.Sequential) and len(ad) == 2:
                    wd, wu = ad[0].weight, ad[1].weight
                    if wd.requires_grad and wd.dtype in (torch.float32, mg.dtype):
                        return _FusedSiluMulDown.apply(mg, mu, base, wd, wu, sc)
    elif (
        isinstance(down_mod, nn.Linear)
        and not getattr(down_mod, "_is_int8", False)
        and not getattr(down_mod, "_is_nf4", False)
        and down_mod.weight is not None
        and not down_mod.weight.requires_grad
    ):
        return _FusedSiluMulDown.apply(mg, mu, down_mod, None, None, 0.0)
    return down_mod(F.silu(mg) * mu)


class _FusedSiluMulDownMGU(torch.autograd.Function):
    """Fused SwiGLU + down projection operating on a single contiguous ``mgu = [B, L, 2*H]``
    tensor (zero split copy in FWD, zero ``cat`` in BWD, 1 pack/unpack launch instead of 2)."""

    @staticmethod
    def forward(ctx, mgu: torch.Tensor, down_base: nn.Linear, wd, wu, scale: float):
        use_tri = (
            _HAS_TRITON
            and _swiglu_fwd_mgu_op is not None
            and _swiglu_bwd_mgu_op is not None
            and mgu.is_cuda
            and (torch.compiler.is_compiling() or _is_real_cuda_tensor(mgu))
            and mgu.dtype == torch.bfloat16
        )
        if use_tri:
            act = _swiglu_fwd_mgu_op(mgu)
        else:
            H = mgu.shape[-1] // 2
            act = F.silu(mgu[..., :H]) * mgu[..., H:]
        x2 = act.reshape(-1, act.shape[-1])
        out2 = F.linear(x2, down_base.weight, down_base.bias)
        has_lora = wd is not None and wu is not None and scale != 0.0
        if has_lora:
            xd2 = torch.mm(x2, wd.to(act.dtype).t())
            if scale != 1.0:
                xd2 = xd2 * scale
            out2.addmm_(xd2, wu.to(act.dtype).t())
            ctx.save_for_backward(mgu, xd2, wd, wu)
        else:
            ctx.save_for_backward(mgu)
        out = out2.reshape(*act.shape[:-1], out2.shape[-1])
        ctx.down_base = down_base
        ctx.has_lora = has_lora
        ctx.scale = scale
        ctx.use_tri = use_tri
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            mgu, xd2, wd, wu = ctx.saved_tensors
        else:
            (mgu,) = ctx.saved_tensors
            xd2 = wd = wu = None

        g2 = grad_out.to(mgu.dtype).reshape(-1, grad_out.shape[-1])
        d_act2 = torch.mm(g2, ctx.down_base.weight)
        dwd = dwu = gxd2 = None
        if ctx.has_lora:
            gxd2 = torch.mm(g2, wu.to(mgu.dtype))
            dwu = torch.mm(g2.t(), xd2).to(wu.dtype)
            if ctx.scale != 1.0:
                gxd2 = gxd2 * ctx.scale
            d_act2.addmm_(gxd2, wd.to(mgu.dtype))
        H = mgu.shape[-1] // 2
        d_act = d_act2.reshape(*mgu.shape[:-1], H)

        if ctx.use_tri:
            d_mgu, act = _swiglu_bwd_mgu_op(mgu, d_act, ctx.has_lora)
            if ctx.has_lora:
                dwd = torch.mm(gxd2.t(), act.reshape(-1, H)).to(wd.dtype)
            return d_mgu, None, dwd, dwu, None

        mg_f = mgu[..., :H].float()
        mu_f = mgu[..., H:].float()
        sig_f = torch.sigmoid(mg_f)
        silu_f = mg_f * sig_f
        d_silu_f = sig_f * (1.0 + mg_f * (1.0 - sig_f))
        if ctx.has_lora:
            act = (silu_f * mu_f).to(mgu.dtype)
            dwd = torch.mm(gxd2.t(), act.reshape(-1, H)).to(wd.dtype)
        da_f = d_act.float()
        d_mgu = torch.empty_like(mgu)
        d_mgu[..., :H] = (da_f * mu_f * d_silu_f).to(mgu.dtype)
        d_mgu[..., H:] = (da_f * silu_f).to(mgu.dtype)
        return d_mgu, None, dwd, dwu, None


def _run_pruned_swiglu_down_mgu(down_mod: nn.Module, mgu: torch.Tensor) -> torch.Tensor:
    info = _extract_single_lora(down_mod, mgu.dtype)
    if info is not None:
        return _FusedSiluMulDownMGU.apply(mgu, info[0], info[1], info[2], info[3])
    H = mgu.shape[-1] // 2
    return down_mod(F.silu(mgu[..., :H]) * mgu[..., H:])


class _FusedPostNormGateUpMGU(torch.autograd.Function):
    """Fused ``postnorm + affine + [mlp.gate; mlp.up]`` producing one contiguous ``mgu = [B, L, 2*H]``
    using zero-copy fused base GEMM in both FWD and BWD."""

    @staticmethod
    def forward(
        ctx,
        x_mid: torch.Tensor,
        postscale: torch.Tensor,
        postshift: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        gate_base: nn.Linear,
        up_base: nn.Linear,
        g_wd, g_wu, g_scale: float,
        u_wd, u_wu, u_scale: float,
    ):
        orig_dtype = x_mid.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x_mid, norm_scale, postscale, postshift)
        if use_triton_norm:
            h, _ = _rmsnorm_mod_fwd_op(x_mid, norm_scale, postscale, postshift, eps)
        else:
            w_f = norm_scale.float() + 1.0
            normed = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=w_f, eps=eps).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift

        h2 = h.reshape(-1, h.shape[-1])
        H = gate_base.weight.shape[0]

        has_g = g_wd is not None and g_wu is not None and g_scale != 0.0
        has_u = u_wd is not None and u_wu is not None and u_scale != 0.0
        g_xd2 = u_xd2 = g_wu_c = u_wu_c = None
        if has_g and has_u:
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            xd_cat = torch.mm(h2, wd_cat.t())
            g_xd2, u_xd2 = xd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=1)
            g_xd2 = g_xd2 * g_scale if g_scale != 1.0 else g_xd2.contiguous()
            u_xd2 = u_xd2 * u_scale if u_scale != 1.0 else u_xd2.contiguous()
            g_wu_c = g_wu.to(orig_dtype)
            u_wu_c = u_wu.to(orig_dtype)
        else:
            if has_g:
                g_xd2 = torch.mm(h2, g_wd.to(orig_dtype).t())
                if g_scale != 1.0:
                    g_xd2 = g_xd2 * g_scale
                g_wu_c = g_wu.to(orig_dtype)
            if has_u:
                u_xd2 = torch.mm(h2, u_wd.to(orig_dtype).t())
                if u_scale != 1.0:
                    u_xd2 = u_xd2 * u_scale
                u_wu_c = u_wu.to(orig_dtype)

        mgu2 = _gate_up_fwd_mgu_op(
            h2, gate_base.weight, up_base.weight, gate_base.bias, up_base.bias,
            g_xd2, g_wu_c, u_xd2, u_wu_c,
        )
        mgu = mgu2.reshape(*h.shape[:-1], 2 * H)
        ctx.save_for_backward(
            x_mid, postscale, postshift, norm_scale,
            *(t for t in (g_xd2, g_wd, g_wu, u_xd2, u_wd, u_wu) if t is not None),
        )
        ctx.eps = eps
        ctx.gate_base = gate_base
        ctx.up_base = up_base
        ctx.has_g = has_g
        ctx.has_u = has_u
        ctx.g_scale = g_scale
        ctx.u_scale = u_scale
        return mgu

    @staticmethod
    def backward(ctx, d_mgu: torch.Tensor):
        saved = ctx.saved_tensors
        x_mid, postscale, postshift, norm_scale = saved[0], saved[1], saved[2], saved[3]
        idx = 4
        g_xd2 = g_wd = g_wu = u_xd2 = u_wd = u_wu = None
        if ctx.has_g:
            g_xd2, g_wd, g_wu = saved[idx], saved[idx + 1], saved[idx + 2]
            idx += 3
        if ctx.has_u:
            u_xd2, u_wd, u_wu = saved[idx], saved[idx + 1], saved[idx + 2]

        orig_dtype = x_mid.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x_mid, norm_scale, postscale, postshift)
        if use_triton_norm:
            h, inv_rms_1d = _rmsnorm_mod_recomp_op(x_mid, norm_scale, postscale, postshift, ctx.eps)
        else:
            x_f = x_mid.float()
            w_f = norm_scale.float() + 1.0
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_hat = x_f * inv_rms
            normed = (x_hat * w_f).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift
        h2 = h.reshape(-1, h.shape[-1])

        dmgu2 = d_mgu.to(orig_dtype).reshape(-1, d_mgu.shape[-1])
        H = dmgu2.shape[-1] // 2
        g2 = dmgu2[:, :H]
        u2 = dmgu2[:, H:]

        dg_wd = dg_wu = du_wd = du_wu = None
        gxd2 = g_wd_c = uxd2 = u_wd_c = None
        if ctx.has_g and ctx.has_u:
            gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
            dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
            if ctx.g_scale != 1.0:
                gxd2 = gxd2 * ctx.g_scale
            uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
            du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
            if ctx.u_scale != 1.0:
                uxd2 = uxd2 * ctx.u_scale
            gxd_cat = torch.cat((gxd2, uxd2), dim=1)
            dwd_cat = torch.mm(gxd_cat.t(), h2)
            dg_wd_raw, du_wd_raw = dwd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=0)
            dg_wd = dg_wd_raw.to(g_wd.dtype)
            du_wd = du_wd_raw.to(u_wd.dtype)
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            gxd2, g_wd_c, uxd2, u_wd_c = gxd_cat, wd_cat, None, None
        else:
            if ctx.has_g:
                gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
                dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
                if ctx.g_scale != 1.0:
                    gxd2 = gxd2 * ctx.g_scale
                g_wd_c = g_wd.to(orig_dtype)
                dg_wd = torch.mm(gxd2.t(), h2).to(g_wd.dtype)
            if ctx.has_u:
                uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
                du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
                if ctx.u_scale != 1.0:
                    uxd2 = uxd2 * ctx.u_scale
                u_wd_c = u_wd.to(orig_dtype)
                du_wd = torch.mm(uxd2.t(), h2).to(u_wd.dtype)

        d_h = _gate_up_bwd_dh_mgu_op(
            dmgu2, ctx.gate_base.weight, ctx.up_base.weight,
            gxd2, g_wd_c, uxd2, u_wd_c,
        ).reshape(h.shape)

        if use_triton_norm:
            d_x, d_postscale, d_postshift = _rmsnorm_mod_bwd_op(x_mid, norm_scale, postscale, d_h, inv_rms_1d)
        else:
            d_postshift = d_h.sum(dim=1, keepdim=True).to(postshift.dtype)
            d_postscale = (d_h.float() * normed.float()).sum(dim=1, keepdim=True).to(postscale.dtype)
            d_normed_f = d_h.float() * (1.0 + postscale.float())
            gw = d_normed_f * w_f
            d_x = (inv_rms * (gw - x_hat * (gw * x_hat).mean(dim=-1, keepdim=True))).to(orig_dtype)
        return d_x, d_postscale, d_postshift, None, None, None, None, dg_wd, dg_wu, None, du_wd, du_wu, None


class _FusedResPostNormGateUpMGU(torch.autograd.Function):
    """Fused ``x_mid = x + pregate * wo_out`` + ``postnorm + affine + [mlp.gate; mlp.up]``
    returning ``(x_mid, mgu)`` with zero-copy fused base GEMM in both FWD and BWD."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        pregate: torch.Tensor,
        wo_out: torch.Tensor,
        postscale: torch.Tensor,
        postshift: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        gate_base: nn.Linear,
        up_base: nn.Linear,
        g_wd, g_wu, g_scale: float,
        u_wd, u_wu, u_scale: float,
    ):
        orig_dtype = x.dtype
        use_triton_norm = (
            _res_rmsnorm_mod_fwd_op is not None
            and _can_use_triton_rmsnorm_mod(x, norm_scale, postscale, postshift)
            and pregate.shape == postscale.shape
        )
        if use_triton_norm:
            x_mid, h, _ = _res_rmsnorm_mod_fwd_op(x, pregate, wo_out, norm_scale, postscale, postshift, eps)
        else:
            x_mid = x + pregate * wo_out
            w_f = norm_scale.float() + 1.0
            normed = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=w_f, eps=eps).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift

        h2 = h.reshape(-1, h.shape[-1])
        H = gate_base.weight.shape[0]
        has_g = g_wd is not None and g_wu is not None and g_scale != 0.0
        has_u = u_wd is not None and u_wu is not None and u_scale != 0.0
        g_xd2 = u_xd2 = g_wu_c = u_wu_c = None
        saved_extra = []
        if has_g and has_u:
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            xd_cat = torch.mm(h2, wd_cat.t())
            g_xd2, u_xd2 = xd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=1)
            g_xd2 = g_xd2 * g_scale if g_scale != 1.0 else g_xd2.contiguous()
            u_xd2 = u_xd2 * u_scale if u_scale != 1.0 else u_xd2.contiguous()
            g_wu_c = g_wu.to(orig_dtype)
            u_wu_c = u_wu.to(orig_dtype)
            saved_extra.extend((g_xd2, g_wd, g_wu, u_xd2, u_wd, u_wu))
        else:
            if has_g:
                g_xd2 = torch.mm(h2, g_wd.to(orig_dtype).t())
                if g_scale != 1.0:
                    g_xd2 = g_xd2 * g_scale
                g_wu_c = g_wu.to(orig_dtype)
                saved_extra.extend((g_xd2, g_wd, g_wu))
            if has_u:
                u_xd2 = torch.mm(h2, u_wd.to(orig_dtype).t())
                if u_scale != 1.0:
                    u_xd2 = u_xd2 * u_scale
                u_wu_c = u_wu.to(orig_dtype)
                saved_extra.extend((u_xd2, u_wd, u_wu))

        mgu2 = _gate_up_fwd_mgu_op(
            h2, gate_base.weight, up_base.weight, gate_base.bias, up_base.bias,
            g_xd2, g_wu_c, u_xd2, u_wu_c,
        )
        mgu = mgu2.reshape(*h.shape[:-1], 2 * H)
        ctx.save_for_backward(x, pregate, wo_out, postscale, postshift, norm_scale, *saved_extra)
        ctx.eps = eps
        ctx.gate_base = gate_base
        ctx.up_base = up_base
        ctx.has_g = has_g
        ctx.has_u = has_u
        ctx.g_scale = g_scale
        ctx.u_scale = u_scale
        return x_mid, mgu

    @staticmethod
    def backward(ctx, d_xmid_out: torch.Tensor, d_mgu: torch.Tensor):
        saved = ctx.saved_tensors
        x, pregate, wo_out, postscale, postshift, norm_scale = saved[:6]
        idx = 6
        g_xd2 = g_wd = g_wu = u_xd2 = u_wd = u_wu = None
        if ctx.has_g:
            g_xd2, g_wd, g_wu = saved[idx], saved[idx + 1], saved[idx + 2]
            idx += 3
        if ctx.has_u:
            u_xd2, u_wd, u_wu = saved[idx], saved[idx + 1], saved[idx + 2]

        orig_dtype = x.dtype
        use_triton_norm = (
            _res_rmsnorm_mod_recomp_op is not None
            and _can_use_triton_rmsnorm_mod(x, norm_scale, postscale, postshift)
            and pregate.shape == postscale.shape
        )
        if use_triton_norm:
            x_mid, h, inv_rms_1d = _res_rmsnorm_mod_recomp_op(
                x, pregate, wo_out, norm_scale, postscale, postshift, ctx.eps
            )
        else:
            x_mid = x + pregate * wo_out
            x_f = x_mid.float()
            w_f = norm_scale.float() + 1.0
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_hat = x_f * inv_rms
            normed = (x_hat * w_f).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift
        h2 = h.reshape(-1, h.shape[-1])

        dmgu2 = d_mgu.to(orig_dtype).reshape(-1, d_mgu.shape[-1])
        H = dmgu2.shape[-1] // 2
        g2 = dmgu2[:, :H]
        u2 = dmgu2[:, H:]

        dg_wd = dg_wu = du_wd = du_wu = None
        gxd2 = g_wd_c = uxd2 = u_wd_c = None
        if ctx.has_g and ctx.has_u:
            gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
            dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
            if ctx.g_scale != 1.0:
                gxd2 = gxd2 * ctx.g_scale
            uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
            du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
            if ctx.u_scale != 1.0:
                uxd2 = uxd2 * ctx.u_scale
            gxd_cat = torch.cat((gxd2, uxd2), dim=1)
            dwd_cat = torch.mm(gxd_cat.t(), h2)
            dg_wd_raw, du_wd_raw = dwd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=0)
            dg_wd = dg_wd_raw.to(g_wd.dtype)
            du_wd = du_wd_raw.to(u_wd.dtype)
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            gxd2, g_wd_c, uxd2, u_wd_c = gxd_cat, wd_cat, None, None
        else:
            if ctx.has_g:
                gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
                dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
                if ctx.g_scale != 1.0:
                    gxd2 = gxd2 * ctx.g_scale
                g_wd_c = g_wd.to(orig_dtype)
                dg_wd = torch.mm(gxd2.t(), h2).to(g_wd.dtype)
            if ctx.has_u:
                uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
                du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
                if ctx.u_scale != 1.0:
                    uxd2 = uxd2 * ctx.u_scale
                u_wd_c = u_wd.to(orig_dtype)
                du_wd = torch.mm(uxd2.t(), h2).to(u_wd.dtype)

        d_h = _gate_up_bwd_dh_mgu_op(
            dmgu2, ctx.gate_base.weight, ctx.up_base.weight,
            gxd2, g_wd_c, uxd2, u_wd_c,
        ).reshape(h.shape)

        if use_triton_norm:
            d_xmid_mlp, d_postscale, d_postshift = _rmsnorm_mod_bwd_op(x_mid, norm_scale, postscale, d_h, inv_rms_1d)
        else:
            d_postshift = d_h.sum(dim=1, keepdim=True).to(postshift.dtype)
            d_postscale = (d_h.float() * normed.float()).sum(dim=1, keepdim=True).to(postscale.dtype)
            d_normed_f = d_h.float() * (1.0 + postscale.float())
            gw = d_normed_f * w_f
            d_xmid_mlp = (inv_rms * (gw - x_hat * (gw * x_hat).mean(dim=-1, keepdim=True))).to(orig_dtype)

        if (
            _res_gate_bwd_op is not None
            and use_triton_norm
            and d_xmid_out.dtype == torch.bfloat16
            and d_xmid_mlp.dtype == torch.bfloat16
            and wo_out.dtype == torch.bfloat16
            and pregate.ndim == 3
            and pregate.shape[1] == 1
        ):
            d_xmid_tot, d_pregate, d_wo_out = _res_gate_bwd_op(d_xmid_out, d_xmid_mlp, pregate, wo_out)
            d_x = d_xmid_tot
        else:
            d_xmid_tot = d_xmid_out + d_xmid_mlp
            d_x = d_xmid_tot
            if pregate.ndim == 3:
                d_pregate = (d_xmid_tot.float() * wo_out.float()).sum(dim=1, keepdim=True).to(pregate.dtype)
            else:
                d_pregate = (d_xmid_tot.float() * wo_out.float()).sum(dim=1).to(pregate.dtype)
            d_wo_out = (d_xmid_tot * pregate).to(wo_out.dtype)
        return (
            d_x, d_pregate, d_wo_out, d_postscale, d_postshift,
            None, None, None, None, dg_wd, dg_wu, None, du_wd, du_wu, None,
        )


def _run_pruned_postnorm_gate_up_mgu(block: nn.Module, x_mid: torch.Tensor, postscale: torch.Tensor, postshift: torch.Tensor):
    if torch.is_grad_enabled() and METER.on is None:
        pn = getattr(block, "postnorm", None)
        if pn is not None and hasattr(pn, "scale") and hasattr(pn, "eps") and not pn.scale.requires_grad:
            g_info = _extract_single_lora(block.mlp.gate, x_mid.dtype)
            u_info = _extract_single_lora(block.mlp.up, x_mid.dtype)
            if g_info is not None and u_info is not None:
                return _FusedPostNormGateUpMGU.apply(
                    x_mid, postscale, postshift, pn.scale, float(pn.eps),
                    g_info[0], u_info[0],
                    g_info[1], g_info[2], g_info[3],
                    u_info[1], u_info[2], u_info[3],
                )
    return None


def _run_pruned_res_postnorm_gate_up_mgu(
    block: nn.Module,
    x: torch.Tensor,
    pregate: torch.Tensor,
    wo_out: torch.Tensor,
    postscale: torch.Tensor,
    postshift: torch.Tensor,
):
    if torch.is_grad_enabled() and METER.on is None:
        pn = getattr(block, "postnorm", None)
        if pn is not None and hasattr(pn, "scale") and hasattr(pn, "eps") and not pn.scale.requires_grad:
            g_info = _extract_single_lora(block.mlp.gate, x.dtype)
            u_info = _extract_single_lora(block.mlp.up, x.dtype)
            if g_info is not None and u_info is not None:
                return _FusedResPostNormGateUpMGU.apply(
                    x, pregate, wo_out, postscale, postshift, pn.scale, float(pn.eps),
                    g_info[0], u_info[0],
                    g_info[1], g_info[2], g_info[3],
                    u_info[1], u_info[2], u_info[3],
                )
    return None


class _FusedPostNormGateUp(torch.autograd.Function):
    """Computes ``h = (1 + postscale) * postnorm(x_mid) + postshift``, ``mg = gate(h)``, ``mu = up(h)``
    without saving ``h`` (~41 MiB at 1 MP). Backward recomputes ``h`` from the already-saved ``x_mid``
    (~0.18 ms fused RMSNorm), cutting SwiGLU offload traffic and pinned RAM by another ~12%."""

    @staticmethod
    def forward(
        ctx,
        x_mid: torch.Tensor,
        postscale: torch.Tensor,
        postshift: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        gate_base: nn.Linear,
        up_base: nn.Linear,
        g_wd, g_wu, g_scale: float,
        u_wd, u_wu, u_scale: float,
    ):
        orig_dtype = x_mid.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x_mid, norm_scale, postscale, postshift)
        if use_triton_norm:
            h, _ = _rmsnorm_mod_fwd_op(x_mid, norm_scale, postscale, postshift, eps)
        else:
            w_f = norm_scale.float() + 1.0
            normed = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=w_f, eps=eps).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift

        h2 = h.reshape(-1, h.shape[-1])
        mg2 = F.linear(h2, gate_base.weight, gate_base.bias)
        mu2 = F.linear(h2, up_base.weight, up_base.bias)

        has_g = g_wd is not None and g_wu is not None and g_scale != 0.0
        has_u = u_wd is not None and u_wu is not None and u_scale != 0.0
        g_xd2 = u_xd2 = None
        if has_g and has_u:
            # Fuse shared-input LoRA down projections: 1 mm reads h2 once instead of twice.
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            xd_cat = torch.mm(h2, wd_cat.t())
            rg, ru = g_wd.shape[0], u_wd.shape[0]
            g_xd2, u_xd2 = xd_cat.split((rg, ru), dim=1)
            g_xd2 = g_xd2 * g_scale if g_scale != 1.0 else g_xd2.contiguous()
            u_xd2 = u_xd2 * u_scale if u_scale != 1.0 else u_xd2.contiguous()
            mg2 = torch.addmm(mg2, g_xd2, g_wu.to(orig_dtype).t())
            mu2 = torch.addmm(mu2, u_xd2, u_wu.to(orig_dtype).t())
        else:
            if has_g:
                g_xd2 = torch.mm(h2, g_wd.to(orig_dtype).t())
                if g_scale != 1.0:
                    g_xd2 = g_xd2 * g_scale
                mg2 = torch.addmm(mg2, g_xd2, g_wu.to(orig_dtype).t())
            if has_u:
                u_xd2 = torch.mm(h2, u_wd.to(orig_dtype).t())
                if u_scale != 1.0:
                    u_xd2 = u_xd2 * u_scale
                mu2 = torch.addmm(mu2, u_xd2, u_wu.to(orig_dtype).t())
        mg = mg2.reshape(*h.shape[:-1], mg2.shape[-1])
        mu = mu2.reshape(*h.shape[:-1], mu2.shape[-1])

        ctx.save_for_backward(
            x_mid, postscale, postshift, norm_scale,
            *(t for t in (g_xd2, g_wd, g_wu, u_xd2, u_wd, u_wu) if t is not None),
        )
        ctx.eps = eps
        ctx.gate_base = gate_base
        ctx.up_base = up_base
        ctx.has_g = has_g
        ctx.has_u = has_u
        ctx.g_scale = g_scale
        ctx.u_scale = u_scale
        return mg, mu

    @staticmethod
    def backward(ctx, d_mg: torch.Tensor, d_mu: torch.Tensor):
        saved = ctx.saved_tensors
        x_mid, postscale, postshift, norm_scale = saved[0], saved[1], saved[2], saved[3]
        idx = 4
        g_xd2 = g_wd = g_wu = u_xd2 = u_wd = u_wu = None
        if ctx.has_g:
            g_xd2, g_wd, g_wu = saved[idx], saved[idx + 1], saved[idx + 2]
            idx += 3
        if ctx.has_u:
            u_xd2, u_wd, u_wu = saved[idx], saved[idx + 1], saved[idx + 2]

        orig_dtype = x_mid.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x_mid, norm_scale, postscale, postshift)
        if use_triton_norm:
            h, inv_rms_1d = _rmsnorm_mod_recomp_op(x_mid, norm_scale, postscale, postshift, ctx.eps)
        else:
            x_f = x_mid.float()
            w_f = norm_scale.float() + 1.0
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_hat = x_f * inv_rms
            normed = (x_hat * w_f).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift
        h2 = h.reshape(-1, h.shape[-1])

        g2 = d_mg.to(orig_dtype).reshape(-1, d_mg.shape[-1])
        u2 = d_mu.to(orig_dtype).reshape(-1, d_mu.shape[-1])

        dg_wd = dg_wu = du_wd = du_wu = None
        gxd2 = g_wd_c = uxd2 = u_wd_c = None
        if ctx.has_g and ctx.has_u:
            gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
            dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
            if ctx.g_scale != 1.0:
                gxd2 = gxd2 * ctx.g_scale
            uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
            du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
            if ctx.u_scale != 1.0:
                uxd2 = uxd2 * ctx.u_scale
            # Fuse d_wd (reads h2 once) and d_h LoRA addmm (writes d_h once, avoids s1688).
            gxd_cat = torch.cat((gxd2, uxd2), dim=1)
            dwd_cat = torch.mm(gxd_cat.t(), h2)
            dg_wd_raw, du_wd_raw = dwd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=0)
            dg_wd = dg_wd_raw.to(g_wd.dtype)
            du_wd = du_wd_raw.to(u_wd.dtype)
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            gxd2, g_wd_c, uxd2, u_wd_c = gxd_cat, wd_cat, None, None
        else:
            if ctx.has_g:
                gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
                dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
                if ctx.g_scale != 1.0:
                    gxd2 = gxd2 * ctx.g_scale
                g_wd_c = g_wd.to(orig_dtype)
                dg_wd = torch.mm(gxd2.t(), h2).to(g_wd.dtype)
            if ctx.has_u:
                uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
                du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
                if ctx.u_scale != 1.0:
                    uxd2 = uxd2 * ctx.u_scale
                u_wd_c = u_wd.to(orig_dtype)
                du_wd = torch.mm(uxd2.t(), h2).to(u_wd.dtype)

        d_h = _gate_up_bwd_dh_op(
            g2, ctx.gate_base.weight, u2, ctx.up_base.weight,
            gxd2, g_wd_c, uxd2, u_wd_c,
        ).reshape(h.shape)

        if use_triton_norm:
            d_x, d_postscale, d_postshift = _rmsnorm_mod_bwd_op(x_mid, norm_scale, postscale, d_h, inv_rms_1d)
        else:
            d_postshift = d_h.sum(dim=1, keepdim=True).to(postshift.dtype)
            d_postscale = (d_h.float() * normed.float()).sum(dim=1, keepdim=True).to(postscale.dtype)
            d_normed_f = d_h.float() * (1.0 + postscale.float())
            gw = d_normed_f * w_f
            d_x = (inv_rms * (gw - x_hat * (gw * x_hat).mean(dim=-1, keepdim=True))).to(orig_dtype)
        return d_x, d_postscale, d_postshift, None, None, None, None, dg_wd, dg_wu, None, du_wd, du_wu, None


def _extract_single_lora(mod: nn.Module, dtype: torch.dtype):
    """Return ``(base_linear, wd, wu, scale)`` if eligible for fused frozen-base+LoRA path, else ``None``."""
    if isinstance(mod, LoRALinear):
        base = mod.base
        if (
            isinstance(base, nn.Linear)
            and not getattr(base, "_is_int8", False)
            and not getattr(base, "_is_nf4", False)
            and base.weight is not None
            and not base.weight.requires_grad
            and dtype in (torch.bfloat16, torch.float16)
        ):
            active = [(n, ad, float(mod.scales.get(n, 0.0)))
                      for n, ad in mod.adapters.items() if mod.scales.get(n, 0.0)]
            if not active:
                return base, None, None, 0.0
            if len(active) == 1:
                n, ad, sc = active[0]
                if n == TRAINABLE and isinstance(ad, nn.Sequential) and len(ad) == 2:
                    wd, wu = ad[0].weight, ad[1].weight
                    if wd.requires_grad and wd.dtype in (torch.float32, dtype):
                        return base, wd, wu, sc
        return None
    if (
        isinstance(mod, nn.Linear)
        and not getattr(mod, "_is_int8", False)
        and not getattr(mod, "_is_nf4", False)
        and mod.weight is not None
        and not mod.weight.requires_grad
    ):
        return mod, None, None, 0.0
    return None


def _run_pruned_postnorm_gate_up(block: nn.Module, x_mid: torch.Tensor, postscale: torch.Tensor, postshift: torch.Tensor):
    """Run ``postnorm + affine + mlp.gate + mlp.up`` via ``_FusedPostNormGateUp`` when eligible."""
    if torch.is_grad_enabled() and METER.on is None:
        pn = getattr(block, "postnorm", None)
        if pn is not None and hasattr(pn, "scale") and hasattr(pn, "eps") and not pn.scale.requires_grad:
            g_info = _extract_single_lora(block.mlp.gate, x_mid.dtype)
            u_info = _extract_single_lora(block.mlp.up, x_mid.dtype)
            if g_info is not None and u_info is not None:
                return _FusedPostNormGateUp.apply(
                    x_mid, postscale, postshift, pn.scale, float(pn.eps),
                    g_info[0], u_info[0],
                    g_info[1], g_info[2], g_info[3],
                    u_info[1], u_info[2], u_info[3],
                )
    h = (1.0 + postscale) * block.postnorm(x_mid) + postshift
    return block.mlp.gate(h), block.mlp.up(h)


# ---------------------------------------------------------------------------
# 2b. Ring-Safe Pruned Attention Building Blocks (omits h1, q_rope/k_rope, gated)
# ---------------------------------------------------------------------------

class _FusedPreNormQKVGate(torch.autograd.Function):
    """Computes ``h1 = (1 + prescale) * prenorm(x) + preshift`` and ``q, k, v, gate`` without
    saving ``h1`` (~38-47 MiB at 1 MP), and accumulates ``d_h1`` in-place via ``addmm_``.
    100% ring-safe: stores module references, never saves frozen base weight tensors."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        prescale: torch.Tensor,
        preshift: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        wq_base: nn.Linear, wk_base: nn.Linear, wv_base: nn.Linear, wg_base: nn.Linear,
        q_wd, q_wu, q_scale: float,
        k_wd, k_wu, k_scale: float,
        v_wd, v_wu, v_scale: float,
        g_wd, g_wu, g_scale: float,
    ):
        orig_dtype = x.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x, norm_scale, prescale, preshift)
        if use_triton_norm:
            h1, _ = _rmsnorm_mod_fwd_op(x, norm_scale, prescale, preshift, eps)
        else:
            w_f = norm_scale.float() + 1.0
            normed = F.rms_norm(x.float(), (x.shape[-1],), weight=w_f, eps=eps).to(orig_dtype)
            h1 = (1.0 + prescale) * normed + preshift

        h2 = h1.reshape(-1, h1.shape[-1])
        specs = (
            (wq_base, q_wd, q_wu, q_scale),
            (wk_base, k_wd, k_wu, k_scale),
            (wv_base, v_wd, v_wu, v_scale),
            (wg_base, g_wd, g_wu, g_scale),
        )
        has_flags = [wd is not None and wu is not None and sc != 0.0 for _, wd, wu, sc in specs]
        active_idx = [j for j, h in enumerate(has_flags) if h]
        xd_by_idx: dict[int, torch.Tensor] = {}
        if len(active_idx) >= 2:
            # Fuse 4 shared-input LoRA down projections into 1 GEMM (reads h2 once, full 256-wide tile).
            wd_cat = torch.cat([specs[j][1].to(orig_dtype) for j in active_idx], dim=0)
            ranks = [specs[j][1].shape[0] for j in active_idx]
            xd_splits = torch.mm(h2, wd_cat.t()).split(ranks, dim=1)
            for j, xd2 in zip(active_idx, xd_splits):
                sc = specs[j][3]
                xd_by_idx[j] = xd2 * sc if sc != 1.0 else xd2.contiguous()
        elif len(active_idx) == 1:
            j = active_idx[0]
            _, wd, _wu, sc = specs[j]
            xd2 = torch.mm(h2, wd.to(orig_dtype).t())
            xd_by_idx[j] = xd2 * sc if sc != 1.0 else xd2

        outs = []
        lora_saved = []
        for j, (base, wd, wu, _sc) in enumerate(specs):
            y2 = F.linear(h2, base.weight, base.bias)
            if has_flags[j]:
                xd2 = xd_by_idx[j]
                y2 = torch.addmm(y2, xd2, wu.to(orig_dtype).t())
                lora_saved.extend((xd2, wd, wu))
            outs.append(y2.reshape(*h1.shape[:-1], y2.shape[-1]))

        ctx.save_for_backward(x, prescale, preshift, norm_scale, *lora_saved)
        ctx.eps = eps
        ctx.bases = (wq_base, wk_base, wv_base, wg_base)
        ctx.has_flags = tuple(has_flags)
        ctx.scales = (q_scale, k_scale, v_scale, g_scale)
        return outs[0], outs[1], outs[2], outs[3]

    @staticmethod
    def backward(ctx, d_q: torch.Tensor, d_k: torch.Tensor, d_v: torch.Tensor, d_g: torch.Tensor):
        saved = ctx.saved_tensors
        x, prescale, preshift, norm_scale = saved[0], saved[1], saved[2], saved[3]
        idx = 4
        lora_items = []
        for has_l in ctx.has_flags:
            if has_l:
                lora_items.append((saved[idx], saved[idx + 1], saved[idx + 2]))
                idx += 3
            else:
                lora_items.append((None, None, None))

        orig_dtype = x.dtype
        use_triton_norm = _can_use_triton_rmsnorm_mod(x, norm_scale, prescale, preshift)
        if use_triton_norm:
            h1, inv_rms_1d = _rmsnorm_mod_recomp_op(x, norm_scale, prescale, preshift, ctx.eps)
        else:
            x_f = x.float()
            w_f = norm_scale.float() + 1.0
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_hat = x_f * inv_rms
            normed = (x_hat * w_f).to(orig_dtype)
            h1 = (1.0 + prescale) * normed + preshift
        h2 = h1.reshape(-1, h1.shape[-1])

        douts2 = [
            d_q.to(orig_dtype).reshape(-1, d_q.shape[-1]),
            d_k.to(orig_dtype).reshape(-1, d_k.shape[-1]),
            d_v.to(orig_dtype).reshape(-1, d_v.shape[-1]),
            d_g.to(orig_dtype).reshape(-1, d_g.shape[-1]),
        ]
        dwu_list = [None, None, None, None]
        gxd_list = [None, None, None, None]
        wd_c_list = [None, None, None, None]
        active_idx = []
        for j, (dout2, (xd2, wd, wu), sc, has_l) in enumerate(zip(douts2, lora_items, ctx.scales, ctx.has_flags)):
            if has_l:
                gxd2 = torch.mm(dout2, wu.to(orig_dtype))
                dwu_list[j] = torch.mm(dout2.t(), xd2).to(wu.dtype)
                if sc != 1.0:
                    gxd2 = gxd2 * sc
                gxd_list[j] = gxd2
                wd_c_list[j] = wd.to(orig_dtype)
                active_idx.append(j)

        dwd_list = [None, None, None, None]
        if len(active_idx) >= 2:
            # Fuse 4 d_wd GEMMs into 1 (reads h2 once) and 4 d_h LoRA addmm into 1 (writes d_h once).
            gxd_cat = torch.cat([gxd_list[j] for j in active_idx], dim=1)
            wd_cat = torch.cat([wd_c_list[j] for j in active_idx], dim=0)
            ranks = [lora_items[j][1].shape[0] for j in active_idx]
            dwd_splits = torch.mm(gxd_cat.t(), h2).split(ranks, dim=0)
            for j, dwd_raw in zip(active_idx, dwd_splits):
                dwd_list[j] = dwd_raw.to(lora_items[j][1].dtype)
            dh_lora_args = (gxd_cat, wd_cat, None, None, None, None, None, None)
        elif len(active_idx) == 1:
            j = active_idx[0]
            dwd_list[j] = torch.mm(gxd_list[j].t(), h2).to(lora_items[j][1].dtype)
            dh_lora_args = (gxd_list[j], wd_c_list[j], None, None, None, None, None, None)
        else:
            dh_lora_args = (None, None, None, None, None, None, None, None)

        grads_lora = []
        for j in range(4):
            grads_lora.extend((dwd_list[j], dwu_list[j], None))

        wq_b, wk_b, wv_b, wg_b = ctx.bases
        d_h = _qkvg_bwd_dh_op(
            douts2[0], wq_b.weight, douts2[1], wk_b.weight,
            douts2[2], wv_b.weight, douts2[3], wg_b.weight,
            *dh_lora_args,
        ).reshape(h1.shape)

        if use_triton_norm:
            d_x, d_prescale, d_preshift = _rmsnorm_mod_bwd_op(x, norm_scale, prescale, d_h, inv_rms_1d)
        else:
            d_preshift = d_h.sum(dim=1, keepdim=True).to(preshift.dtype)
            d_prescale = (d_h.float() * normed.float()).sum(dim=1, keepdim=True).to(prescale.dtype)
            d_normed_f = d_h.float() * (1.0 + prescale.float())
            gw = d_normed_f * w_f
            d_x = (inv_rms * (gw - x_hat * (gw * x_hat).mean(dim=-1, keepdim=True))).to(orig_dtype)

        return (d_x, d_prescale, d_preshift, None, None, None, None, None, None, *grads_lora)


def _run_pruned_prenorm_qkv_gate(block: nn.Module, x: torch.Tensor, prescale: torch.Tensor, preshift: torch.Tensor):
    """Run ``prenorm + affine + attn.{wq,wk,wv,gate}`` via ``_FusedPreNormQKVGate`` when eligible."""
    if torch.is_grad_enabled() and METER.on is None:
        pn = getattr(block, "prenorm", None)
        attn = getattr(block, "attn", None)
        if pn is not None and attn is not None and hasattr(pn, "scale") and hasattr(pn, "eps") and not pn.scale.requires_grad:
            qi = _extract_single_lora(attn.wq, x.dtype)
            ki = _extract_single_lora(attn.wk, x.dtype)
            vi = _extract_single_lora(attn.wv, x.dtype)
            gi = _extract_single_lora(attn.gate, x.dtype)
            if qi is not None and ki is not None and vi is not None and gi is not None:
                return _FusedPreNormQKVGate.apply(
                    x, prescale, preshift, pn.scale, float(pn.eps),
                    qi[0], ki[0], vi[0], gi[0],
                    qi[1], qi[2], qi[3],
                    ki[1], ki[2], ki[3],
                    vi[1], vi[2], vi[3],
                    gi[1], gi[2], gi[3],
                )
    h1 = fused_rmsnorm_mod(x, block.prenorm, prescale, preshift)
    return block.attn.wq(h1), block.attn.wk(h1), block.attn.wv(h1), block.attn.gate(h1)


class _FusedGateWoResidual(torch.autograd.Function):
    """Computes ``x + pregate * wo(o * sigmoid(gate))`` without saving ``gated = o * sigmoid(gate)``
    (~38-47 MiB at 1 MP). Uses fused BHLD Triton kernels (zero transpose copies, zero CSE leaks).
    100% ring-safe."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, o: torch.Tensor, gate: torch.Tensor, pregate: torch.Tensor,
                wo_base: nn.Linear, wd, wu, scale: float):
        orig_dtype = o.dtype
        if _gate_mul_bhld_fwd_op is not None:
            gated = _gate_mul_bhld_fwd_op(o, gate)
        else:
            o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
            gated = o_bld * torch.sigmoid(gate)
        g2 = gated.reshape(-1, gated.shape[-1])
        wo2 = F.linear(g2, wo_base.weight, wo_base.bias)
        has_lora = wd is not None and wu is not None and scale != 0.0
        if has_lora:
            xd2 = torch.mm(g2, wd.to(orig_dtype).t())
            if scale != 1.0:
                xd2 = xd2 * scale
            wo2 = torch.addmm(wo2, xd2, wu.to(orig_dtype).t())
            wo_out = wo2.reshape(*gated.shape[:-1], wo2.shape[-1])
            ctx.save_for_backward(o, gate, pregate, wo_out, xd2, wd, wu)
        else:
            wo_out = wo2.reshape(*gated.shape[:-1], wo2.shape[-1])
            ctx.save_for_backward(o, gate, pregate, wo_out)
        ctx.wo_base = wo_base
        ctx.has_lora = has_lora
        ctx.scale = scale
        return x + pregate * wo_out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        if ctx.has_lora:
            o, gate, pregate, wo_out, xd2, wd, wu = ctx.saved_tensors
        else:
            o, gate, pregate, wo_out = ctx.saved_tensors
            xd2 = wd = wu = None

        orig_dtype = o.dtype
        d_x = d_out
        if pregate.ndim == 3:
            d_pregate = (d_out.float() * wo_out.float()).sum(dim=1, keepdim=True).to(pregate.dtype)
        else:
            d_pregate = (d_out.float() * wo_out.float()).sum(dim=1).to(pregate.dtype)

        d_wo = (d_out * pregate).to(orig_dtype)
        d_wo2 = d_wo.reshape(-1, d_wo.shape[-1])
        d_gated2 = torch.mm(d_wo2, ctx.wo_base.weight)
        dwd = dwu = None
        if ctx.has_lora:
            if _gate_mul_bhld_recomp_op is not None:
                gated = _gate_mul_bhld_recomp_op(o, gate)
            else:
                o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
                _, gated = _sigmoid_gate_recomp_op(o_bld, gate)
            gxd2 = torch.mm(d_wo2, wu.to(orig_dtype))
            dwu = torch.mm(d_wo2.t(), xd2).to(wu.dtype)
            if ctx.scale != 1.0:
                gxd2 = gxd2 * ctx.scale
            wd_c = wd.to(orig_dtype)
            dwd = torch.mm(gxd2.t(), gated.reshape(-1, gated.shape[-1])).to(wd.dtype)
            d_gated2 = torch.addmm(d_gated2, gxd2, wd_c)

        d_gated = d_gated2.reshape(gate.shape)
        if _gate_mul_bhld_bwd_op is not None:
            d_o, d_gate = _gate_mul_bhld_bwd_op(o, gate, d_gated)
        else:
            o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
            sig, gated_fb = _sigmoid_gate_recomp_op(o_bld, gate)
            d_o_bld = (d_gated * sig).to(o.dtype)
            d_o = d_o_bld.reshape(o.shape[0], o.shape[2], o.shape[1], o.shape[3]).transpose(1, 2) if o.ndim == 4 else d_o_bld
            sig_f = sig.float()
            d_gate = (d_gated.float() * gated_fb.float() * (1.0 - sig_f)).to(gate.dtype)
        return d_x, d_o, d_gate, d_pregate, None, dwd, dwu, None


class _FusedGateWoOnly(torch.autograd.Function):
    """Computes ``wo_out = wo(o * sigmoid(gate))`` without saving ``gated`` OR ``wo_out``
    (the residual ``x_mid = x + pregate * wo_out`` is folded into ``_FusedResPostNormGateUp``
    so ``x_mid`` is never saved — saving another 38-49 MiB raw / ~30-38 MiB packed per block)."""

    @staticmethod
    def forward(ctx, o: torch.Tensor, gate: torch.Tensor, wo_base: nn.Linear, wd, wu, scale: float):
        orig_dtype = o.dtype
        if _gate_mul_bhld_fwd_op is not None:
            gated = _gate_mul_bhld_fwd_op(o, gate)
        else:
            o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
            gated = o_bld * torch.sigmoid(gate)
        g2 = gated.reshape(-1, gated.shape[-1])
        wo2 = F.linear(g2, wo_base.weight, wo_base.bias)
        has_lora = wd is not None and wu is not None and scale != 0.0
        if has_lora:
            xd2 = torch.mm(g2, wd.to(orig_dtype).t())
            if scale != 1.0:
                xd2 = xd2 * scale
            wo2 = torch.addmm(wo2, xd2, wu.to(orig_dtype).t())
            ctx.save_for_backward(o, gate, xd2, wd, wu)
        else:
            ctx.save_for_backward(o, gate)
        ctx.wo_base = wo_base
        ctx.has_lora = has_lora
        ctx.scale = scale
        return wo2.reshape(*gated.shape[:-1], wo2.shape[-1])

    @staticmethod
    def backward(ctx, d_wo: torch.Tensor):
        if ctx.has_lora:
            o, gate, xd2, wd, wu = ctx.saved_tensors
        else:
            o, gate = ctx.saved_tensors
            xd2 = wd = wu = None

        orig_dtype = o.dtype
        d_wo2 = d_wo.to(orig_dtype).reshape(-1, d_wo.shape[-1])
        d_gated2 = torch.mm(d_wo2, ctx.wo_base.weight)
        dwd = dwu = None
        if ctx.has_lora:
            if _gate_mul_bhld_recomp_op is not None:
                gated = _gate_mul_bhld_recomp_op(o, gate)
            else:
                o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
                _, gated = _sigmoid_gate_recomp_op(o_bld, gate)
            gxd2 = torch.mm(d_wo2, wu.to(orig_dtype))
            dwu = torch.mm(d_wo2.t(), xd2).to(wu.dtype)
            if ctx.scale != 1.0:
                gxd2 = gxd2 * ctx.scale
            wd_c = wd.to(orig_dtype)
            dwd = torch.mm(gxd2.t(), gated.reshape(-1, gated.shape[-1])).to(wd.dtype)
            d_gated2 = torch.addmm(d_gated2, gxd2, wd_c)

        d_gated = d_gated2.reshape(gate.shape)
        if _gate_mul_bhld_bwd_op is not None:
            d_o, d_gate = _gate_mul_bhld_bwd_op(o, gate, d_gated)
        else:
            o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
            sig, gated_fb = _sigmoid_gate_recomp_op(o_bld, gate)
            d_o_bld = (d_gated * sig).to(o.dtype)
            d_o = d_o_bld.reshape(o.shape[0], o.shape[2], o.shape[1], o.shape[3]).transpose(1, 2) if o.ndim == 4 else d_o_bld
            sig_f = sig.float()
            d_gate = (d_gated.float() * gated_fb.float() * (1.0 - sig_f)).to(gate.dtype)
        return d_o, d_gate, None, dwd, dwu, None


class _FusedResPostNormGateUp(torch.autograd.Function):
    """Fuses ``x_mid = x + pregate * wo_out`` with ``postnorm + affine + mlp.gate + mlp.up`` so
    neither ``x_mid`` (~38-49 MiB) nor ``h`` (~38-49 MiB) is saved (``x`` is already saved by
    ``_FusedPreNormQKVGate`` and deduplicated by ``SwiGLUActivationOffloader``). 100% ring-safe."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        pregate: torch.Tensor,
        wo_out: torch.Tensor,
        postscale: torch.Tensor,
        postshift: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        gate_base: nn.Linear,
        up_base: nn.Linear,
        g_wd, g_wu, g_scale: float,
        u_wd, u_wu, u_scale: float,
    ):
        orig_dtype = x.dtype
        use_triton_norm = (
            _res_rmsnorm_mod_fwd_op is not None
            and _can_use_triton_rmsnorm_mod(x, norm_scale, postscale, postshift)
            and pregate.shape == postscale.shape
        )
        if use_triton_norm:
            x_mid, h, _ = _res_rmsnorm_mod_fwd_op(x, pregate, wo_out, norm_scale, postscale, postshift, eps)
        else:
            x_mid = x + pregate * wo_out
            w_f = norm_scale.float() + 1.0
            normed = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=w_f, eps=eps).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift

        h2 = h.reshape(-1, h.shape[-1])
        mg2 = F.linear(h2, gate_base.weight, gate_base.bias)
        mu2 = F.linear(h2, up_base.weight, up_base.bias)
        has_g = g_wd is not None and g_wu is not None and g_scale != 0.0
        has_u = u_wd is not None and u_wu is not None and u_scale != 0.0
        saved_extra = []
        if has_g and has_u:
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            xd_cat = torch.mm(h2, wd_cat.t())
            g_xd2, u_xd2 = xd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=1)
            g_xd2 = g_xd2 * g_scale if g_scale != 1.0 else g_xd2.contiguous()
            u_xd2 = u_xd2 * u_scale if u_scale != 1.0 else u_xd2.contiguous()
            mg2 = torch.addmm(mg2, g_xd2, g_wu.to(orig_dtype).t())
            mu2 = torch.addmm(mu2, u_xd2, u_wu.to(orig_dtype).t())
            saved_extra.extend((g_xd2, g_wd, g_wu, u_xd2, u_wd, u_wu))
        else:
            if has_g:
                g_xd2 = torch.mm(h2, g_wd.to(orig_dtype).t())
                if g_scale != 1.0:
                    g_xd2 = g_xd2 * g_scale
                mg2 = torch.addmm(mg2, g_xd2, g_wu.to(orig_dtype).t())
                saved_extra.extend((g_xd2, g_wd, g_wu))
            if has_u:
                u_xd2 = torch.mm(h2, u_wd.to(orig_dtype).t())
                if u_scale != 1.0:
                    u_xd2 = u_xd2 * u_scale
                mu2 = torch.addmm(mu2, u_xd2, u_wu.to(orig_dtype).t())
                saved_extra.extend((u_xd2, u_wd, u_wu))

        mg = mg2.reshape(*h.shape[:-1], mg2.shape[-1])
        mu = mu2.reshape(*h.shape[:-1], mu2.shape[-1])
        ctx.save_for_backward(x, pregate, wo_out, postscale, postshift, norm_scale, *saved_extra)
        ctx.eps = eps
        ctx.gate_base = gate_base
        ctx.up_base = up_base
        ctx.has_g = has_g
        ctx.has_u = has_u
        ctx.g_scale = g_scale
        ctx.u_scale = u_scale
        return x_mid, mg, mu

    @staticmethod
    def backward(ctx, d_xmid_out: torch.Tensor, d_mg: torch.Tensor, d_mu: torch.Tensor):
        saved = ctx.saved_tensors
        x, pregate, wo_out, postscale, postshift, norm_scale = saved[:6]
        idx = 6
        g_xd2 = g_wd = g_wu = u_xd2 = u_wd = u_wu = None
        if ctx.has_g:
            g_xd2, g_wd, g_wu = saved[idx], saved[idx + 1], saved[idx + 2]
            idx += 3
        if ctx.has_u:
            u_xd2, u_wd, u_wu = saved[idx], saved[idx + 1], saved[idx + 2]

        orig_dtype = x.dtype
        use_triton_norm = (
            _res_rmsnorm_mod_recomp_op is not None
            and _can_use_triton_rmsnorm_mod(x, norm_scale, postscale, postshift)
            and pregate.shape == postscale.shape
        )
        if use_triton_norm:
            x_mid, h, inv_rms_1d = _res_rmsnorm_mod_recomp_op(
                x, pregate, wo_out, norm_scale, postscale, postshift, ctx.eps
            )
        else:
            x_mid = x + pregate * wo_out
            x_f = x_mid.float()
            w_f = norm_scale.float() + 1.0
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_hat = x_f * inv_rms
            normed = (x_hat * w_f).to(orig_dtype)
            h = (1.0 + postscale) * normed + postshift
        h2 = h.reshape(-1, h.shape[-1])

        g2 = d_mg.to(orig_dtype).reshape(-1, d_mg.shape[-1])
        u2 = d_mu.to(orig_dtype).reshape(-1, d_mu.shape[-1])

        dg_wd = dg_wu = du_wd = du_wu = None
        gxd2 = g_wd_c = uxd2 = u_wd_c = None
        if ctx.has_g and ctx.has_u:
            gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
            dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
            if ctx.g_scale != 1.0:
                gxd2 = gxd2 * ctx.g_scale
            uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
            du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
            if ctx.u_scale != 1.0:
                uxd2 = uxd2 * ctx.u_scale
            # Fuse d_wd (reads h2 once) and d_h LoRA addmm (writes d_h once, avoids s1688).
            gxd_cat = torch.cat((gxd2, uxd2), dim=1)
            dwd_cat = torch.mm(gxd_cat.t(), h2)
            dg_wd_raw, du_wd_raw = dwd_cat.split((g_wd.shape[0], u_wd.shape[0]), dim=0)
            dg_wd = dg_wd_raw.to(g_wd.dtype)
            du_wd = du_wd_raw.to(u_wd.dtype)
            wd_cat = torch.cat((g_wd.to(orig_dtype), u_wd.to(orig_dtype)), dim=0)
            gxd2, g_wd_c, uxd2, u_wd_c = gxd_cat, wd_cat, None, None
        else:
            if ctx.has_g:
                gxd2 = torch.mm(g2, g_wu.to(orig_dtype))
                dg_wu = torch.mm(g2.t(), g_xd2).to(g_wu.dtype)
                if ctx.g_scale != 1.0:
                    gxd2 = gxd2 * ctx.g_scale
                g_wd_c = g_wd.to(orig_dtype)
                dg_wd = torch.mm(gxd2.t(), h2).to(g_wd.dtype)
            if ctx.has_u:
                uxd2 = torch.mm(u2, u_wu.to(orig_dtype))
                du_wu = torch.mm(u2.t(), u_xd2).to(u_wu.dtype)
                if ctx.u_scale != 1.0:
                    uxd2 = uxd2 * ctx.u_scale
                u_wd_c = u_wd.to(orig_dtype)
                du_wd = torch.mm(uxd2.t(), h2).to(u_wd.dtype)

        d_h = _gate_up_bwd_dh_op(
            g2, ctx.gate_base.weight, u2, ctx.up_base.weight,
            gxd2, g_wd_c, uxd2, u_wd_c,
        ).reshape(h.shape)

        if use_triton_norm:
            d_xmid_mlp, d_postscale, d_postshift = _rmsnorm_mod_bwd_op(x_mid, norm_scale, postscale, d_h, inv_rms_1d)
        else:
            d_postshift = d_h.sum(dim=1, keepdim=True).to(postshift.dtype)
            d_postscale = (d_h.float() * normed.float()).sum(dim=1, keepdim=True).to(postscale.dtype)
            d_normed_f = d_h.float() * (1.0 + postscale.float())
            gw = d_normed_f * w_f
            d_xmid_mlp = (inv_rms * (gw - x_hat * (gw * x_hat).mean(dim=-1, keepdim=True))).to(orig_dtype)

        if (
            _res_gate_bwd_op is not None
            and use_triton_norm
            and d_xmid_out.dtype == torch.bfloat16
            and d_xmid_mlp.dtype == torch.bfloat16
            and wo_out.dtype == torch.bfloat16
            and pregate.ndim == 3
            and pregate.shape[1] == 1
        ):
            d_xmid_tot, d_pregate, d_wo_out = _res_gate_bwd_op(d_xmid_out, d_xmid_mlp, pregate, wo_out)
            d_x = d_xmid_tot
        else:
            d_xmid_tot = d_xmid_out + d_xmid_mlp
            d_x = d_xmid_tot
            if pregate.ndim == 3:
                d_pregate = (d_xmid_tot.float() * wo_out.float()).sum(dim=1, keepdim=True).to(pregate.dtype)
            else:
                d_pregate = (d_xmid_tot.float() * wo_out.float()).sum(dim=1).to(pregate.dtype)
            d_wo_out = (d_xmid_tot * pregate).to(wo_out.dtype)
        return (
            d_x, d_pregate, d_wo_out, d_postscale, d_postshift,
            None, None, None, None, dg_wd, dg_wu, None, du_wd, du_wu, None,
        )


class _FusedPostGateResidual(torch.autograd.Function):
    """Computes ``x_mid + postgate * mlp_out`` with persistent single-pass Triton backward
    (replaces slow Inductor ``triton_red`` reduction for ``d_postgate`` at ~630 GB/s)."""

    @staticmethod
    def forward(ctx, x_mid: torch.Tensor, postgate: torch.Tensor, mlp_out: torch.Tensor):
        ctx.save_for_backward(postgate, mlp_out)
        return x_mid + postgate * mlp_out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        postgate, mlp_out = ctx.saved_tensors
        if (
            _post_gate_bwd_op is not None
            and d_out.is_cuda
            and (torch.compiler.is_compiling() or _is_real_cuda_tensor(d_out))
            and d_out.dtype == torch.bfloat16
            and mlp_out.dtype == torch.bfloat16
            and d_out.ndim == 3
            and d_out.shape[2] <= 8192
            and postgate.ndim == 3
            and postgate.shape[1] == 1
        ):
            d_postgate, d_mlp_out = _post_gate_bwd_op(d_out, postgate, mlp_out)
            return d_out, d_postgate, d_mlp_out
        if postgate.ndim == 3:
            d_postgate = (d_out.float() * mlp_out.float()).sum(dim=1, keepdim=True).to(postgate.dtype)
        else:
            d_postgate = (d_out.float() * mlp_out.float()).sum(dim=1).to(postgate.dtype)
        d_mlp_out = (d_out * postgate).to(mlp_out.dtype)
        return d_out, d_postgate, d_mlp_out


def _run_fused_postgate_residual(x_mid: torch.Tensor, postgate: torch.Tensor, mlp_out: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and _post_gate_bwd_op is not None:
        return _FusedPostGateResidual.apply(x_mid, postgate, mlp_out)
    return x_mid + postgate * mlp_out


def _run_pruned_gate_wo_residual(block: nn.Module, x: torch.Tensor, o: torch.Tensor, gate: torch.Tensor, pregate: torch.Tensor):
    if torch.is_grad_enabled() and METER.on is None:
        wi = _extract_single_lora(block.attn.wo, o.dtype)
        if wi is not None:
            return _FusedGateWoResidual.apply(x, o, gate, pregate, wi[0], wi[1], wi[2], wi[3])
    o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
    return x + pregate * block.attn.wo(o_bld * F.sigmoid(gate))


def _run_pruned_gate_wo_only(block: nn.Module, o: torch.Tensor, gate: torch.Tensor):
    if torch.is_grad_enabled() and METER.on is None:
        wi = _extract_single_lora(block.attn.wo, o.dtype)
        if wi is not None:
            return _FusedGateWoOnly.apply(o, gate, wi[0], wi[1], wi[2], wi[3])
    o_bld = o.transpose(1, 2).reshape(o.shape[0], o.shape[2], -1) if o.ndim == 4 else o
    return block.attn.wo(o_bld * F.sigmoid(gate))


def _run_pruned_res_postnorm_gate_up(
    block: nn.Module,
    x: torch.Tensor,
    pregate: torch.Tensor,
    wo_out: torch.Tensor,
    postscale: torch.Tensor,
    postshift: torch.Tensor,
):
    if torch.is_grad_enabled() and METER.on is None:
        pn = getattr(block, "postnorm", None)
        if pn is not None and hasattr(pn, "scale") and hasattr(pn, "eps") and not pn.scale.requires_grad:
            g_info = _extract_single_lora(block.mlp.gate, x.dtype)
            u_info = _extract_single_lora(block.mlp.up, x.dtype)
            if g_info is not None and u_info is not None:
                return _FusedResPostNormGateUp.apply(
                    x, pregate, wo_out, postscale, postshift, pn.scale, float(pn.eps),
                    g_info[0], u_info[0],
                    g_info[1], g_info[2], g_info[3],
                    u_info[1], u_info[2], u_info[3],
                )
    x_mid = x + pregate * wo_out
    h = (1.0 + postscale) * block.postnorm(x_mid) + postshift
    return x_mid, block.mlp.gate(h), block.mlp.up(h)


_SAC_SDPA_OPS = None


def _sdpa_sac_context():
    """Selective Activation Checkpointing policy for ``_QKNormRoPEAttnCore``: saves ONLY SDPA
    outputs ``(o, lse)`` so ``Flash_Fwd`` is NEVER recomputed in backward, while recomputing
    cheap ``QKNorm + RoPE`` (~0.35 ms) instead of saving duplicate ``q_rope / k_rope`` (~47-59 MiB)."""
    global _SAC_SDPA_OPS
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    if _SAC_SDPA_OPS is None:
        ops = set()
        for name in (
            "_scaled_dot_product_flash_attention",
            "_scaled_dot_product_cudnn_attention",
            "_scaled_dot_product_efficient_attention",
            "_scaled_dot_product_flash_attention_for_cpu",
        ):
            op = getattr(torch.ops.aten, name, None)
            if op is not None and hasattr(op, "default"):
                ops.add(op.default)
        _SAC_SDPA_OPS = frozenset(ops)

    def _policy(_ctx, op, *_args, **_kwargs):
        if op in _SAC_SDPA_OPS:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(_policy)


class _QKNormRoPEAttnCore(nn.Module):
    """Pure QKNorm + RoPE + common_attention core (wrapped with SAC inside ``_PrunedAttnSubBlock``)."""

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.attn = attn

    def forward(self, q, k, v, freqs, attn_params):
        from fizgig.krea2 import attention as ka
        from fizgig.modules import int8_attention as _int8_attention
        from fizgig.modules.sdpa import masked_ctx as _masked_ctx
        from fizgig.training import attn_probe

        # Keep [B, L, H, D] contiguous through QKNorm + RoPE (zero transpose copies in fwd & bwd);
        # FlashAttention / cuDNN SDPA natively consumes [B, H, L, D] views with [B, L, H, D] strides.
        B, L, _ = q.shape
        q = q.view(B, L, self.attn.heads, -1)
        k = k.view(B, L, self.attn.kvheads, -1)
        v = v.view(B, L, self.attn.kvheads, -1)
        q, k, v = self.attn.qknorm(q, k, v)
        if freqs is not None:
            f_bl = freqs[:, :, None, :, :, :]
            q_ = q.float().reshape(*q.shape[:-1], -1, 1, 2)
            k_ = k.float().reshape(*k.shape[:-1], -1, 1, 2)
            q = (f_bl[..., 0] * q_[..., 0] + f_bl[..., 1] * q_[..., 1]).reshape(q.shape).to(q.dtype)
            k = (f_bl[..., 0] * k_[..., 0] + f_bl[..., 1] * k_[..., 1]).reshape(k.shape).to(k.dtype)
        if attn_probe._ACTIVE is not None:
            attn_probe.see(q.transpose(1, 2), k.transpose(1, 2))

        # Fast unmasked torch SDPA path: pass [B, L, H, D]-strided views directly so the returned
        # SDPA output shares storage with SAC (zero duplicate copy) AND stays flat-contiguous for 1D GateWo.
        if (
            (attn_params is None or (
                attn_params.attn_mode == "torch"
                and not attn_params.split_attn
                and attn_params.attention_mask is None
                and attn_params.uniform_seqlen is None
            ))
            and (torch.is_grad_enabled() or not getattr(_int8_attention._STATE, "on", False))
        ):
            q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            enable_gqa = q_t.shape[1] != k_t.shape[1]
            use_native = bool(ka.NATIVE_GQA and enable_gqa)
            if enable_gqa and not use_native:
                g = q_t.shape[1] // k_t.shape[1]
                k_t = k_t.repeat_interleave(g, dim=1)
                v_t = v_t.repeat_interleave(g, dim=1)
            with _masked_ctx(None):
                return F.scaled_dot_product_attention(
                    q_t, k_t, v_t, dropout_p=0.0, **({"enable_gqa": True} if use_native else {})
                )

        return ka.attention([q, k, v], attn_params=attn_params)


class _PrunedQKVGateSub(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, prescale, preshift):
        return _run_pruned_prenorm_qkv_gate(self.block, x, prescale, preshift)


class _PrunedGateWoResSub(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, o, gate, pregate):
        return _run_pruned_gate_wo_residual(self.block, x, o, gate, pregate)


class _PrunedGateWoOnlySub(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, o, gate):
        return _run_pruned_gate_wo_only(self.block, o, gate)


class _PrunedAttnSubBlock(nn.Module):
    """Ring-safe Pruned Attention sub-block that saves only ``(q_raw, k_raw, v, gate, o, lse)``
    (omitting ``h1``, ``q_rope/k_rope``, ``gated``, and when ``return_wo_only=True``, ``x_mid``)
    and skips recomputing all 5 GEMMs + ``Flash_Fwd``."""

    def __init__(self, block: nn.Module, *, compiled: bool = False, fullgraph: bool = True, return_wo_only: bool = False):
        super().__init__()
        self.block = block
        self.return_wo_only = bool(return_wo_only)
        qkvg = _PrunedQKVGateSub(block)
        core = _QKNormRoPEAttnCore(block.attn)
        wo_sub = _PrunedGateWoOnlySub(block) if self.return_wo_only else _PrunedGateWoResSub(block)
        if compiled:
            qkvg = torch.compile(qkvg, fullgraph=fullgraph)
            qkvg.register_forward_pre_hook(_seq_dynamic)
            core = torch.compile(core, fullgraph=fullgraph)
            core.register_forward_pre_hook(_seq_dynamic)
            wo_sub = torch.compile(wo_sub, fullgraph=fullgraph)
            wo_sub.register_forward_pre_hook(_seq_dynamic)
        self._qkvg = qkvg
        self._core = core
        self._wo_res = wo_sub

    def forward(self, x, prescale, preshift, pregate, freqs, attn_params):
        q, k, v, gate = self._qkvg(x, prescale, preshift)
        if self.training and torch.is_grad_enabled():
            # Route SAC-saved SDPA outputs (o, lse) through outer saved_tensors_hooks so they
            # pack & stream via SwiGLUActivationOffloader alongside q_raw, k_raw, v, gate.
            try:
                o = torch.utils.checkpoint.checkpoint(
                    self._core, q, k, v, freqs, attn_params,
                    use_reentrant=False,
                    context_fn=_sdpa_sac_context,
                    respect_saved_tensors_hooks=True,
                )
            except TypeError:
                # Fallback for older PyTorch releases lacking respect_saved_tensors_hooks kwarg.
                o = self._core(q, k, v, freqs, attn_params)
        else:
            o = self._core(q, k, v, freqs, attn_params)
        if self.return_wo_only:
            return self._wo_res(o, gate)
        return self._wo_res(x, o, gate, pregate)


# ---------------------------------------------------------------------------
# 3. Full-Duplex Async SwiGLU Activation Offloader
# ---------------------------------------------------------------------------

def _align_up(n: int, align: int = _ALIGN) -> int:
    return (n + align - 1) // align * align


def _alloc_pinned_slabs(n_blocks: int, block_cap: int) -> list[torch.Tensor]:
    """Allocate ``n_blocks`` contiguous pinned CPU buffers of ``block_cap`` bytes each by slicing
    exact power-of-2 slabs. PyTorch's CachingHostAllocator rounds every standalone pinned allocation
    up to the next power of 2 (e.g. 28 x 425 MiB -> 28 x 512 MiB = 14 GiB); slab packing eliminates
    that ~3.5 GiB waste and avoids the extra unpinned copy from ``empty().pin_memory()``."""
    out: list[torch.Tensor] = []
    rem = n_blocks
    min_slab = 1 << max(20, (block_cap - 1).bit_length())
    max_slab = max(min_slab, 1 << 32)  # up to 4 GiB per slab
    while rem > 0:
        need = rem * block_cap
        # Pick the largest power-of-2 slab <= min(max_slab, need) when possible so we never
        # over-allocate half a slab (e.g. 6 x 366 MiB = 2.15 GiB -> 2 GiB + 512 MiB, not 4 GiB).
        slab_bytes = min_slab
        while (slab_bytes << 1) <= max_slab and (slab_bytes << 1) <= need:
            slab_bytes <<= 1
        per_slab = min(rem, slab_bytes // block_cap)
        slab = torch.empty(slab_bytes, dtype=torch.uint8, pin_memory=True)
        for j in range(per_slab):
            out.append(slab[j * block_cap : (j + 1) * block_cap])
        rem -= per_slab
    return out


class SwiGLUActivationOffloader:
    """Full-duplex PCIe async activation offloader for SwiGLU sub-blocks.

    - Forward: ``pack_hook`` packs large (>= 8 MiB) saved activations contiguously into the
      block's fixed 2-slot GPU ring buffer (``_gpu_ring[block_idx % 2]``) on the compute stream
      (zero ``record_stream`` calls, zero PyTorch caching-allocator fragmentation across variable
      sequence lengths). On scope exit, ``d2h_stream`` launches a single coalesced async D2H DMA
      to the per-block pinned CPU buffer, overlapping with compute and weight H2D on PCIe 4.0
      full-duplex lanes.
    - Backward: ``prefetch_block(i - 1)`` checks whether block ``i - 1`` is already resident in
      ``_gpu_ring[(i - 1) % 2]`` (zero-H2D hit for the last 2 offloaded blocks when ``k_gpu == 0``),
      otherwise enqueues a single coalesced async H2D copy on ``h2d_stream`` (shared with weight
      H2D for deterministic FIFO ordering, zero PCIe queue thrashing).
    - ``unpack_hook`` waits on the GPU event (if H2D was needed) and returns zero-copy views into
      the GPU ring slot.
    - ``release_block(i)`` records a compute-stream free event for slot ``i % 2`` after block
      ``i``'s backward finishes.
    """

    def __init__(
        self,
        device: torch.device,
        offload_blocks: list[int],
        *,
        h2d_stream: Optional[torch.cuda.Stream] = None,
        initial_block_bytes: int = 0,
        per_block_raw_bytes: Optional[dict[int, int]] = None,
        skip_ptrs: Optional[set[int]] = None,
        min_bytes: int = _MIN_OFFLOAD_BYTES,
        compress_4bit: bool = False,
        async_unpack: Optional[bool] = None,
        esc_frac: float = 0.012,
        ring_size: Optional[int] = None,
    ):
        self.device = torch.device(device)
        self.offload_blocks = set(offload_blocks)
        self.min_bytes = int(min_bytes)
        self.skip_ptrs = set(skip_ptrs or ())
        self._wddm_pace = _wddm_pace_enabled()
        self.compress_4bit = bool(compress_4bit)
        self.esc_frac = float(esc_frac)
        self.ring_size = max(2, int(ring_size if ring_size is not None else (3 if self.compress_4bit else 2)))
        self.async_unpack = bool(act_async_unpack_enabled() if async_unpack is None else async_unpack) if self.compress_4bit else False
        # Out-of-place unpack (packed ring slots + 1 shared raw work buffer): 100% disjoint, zero
        # sm_copy rescue/tail and zero multi-wave launches. Safe whenever unpack runs inline on the
        # compute stream (not async_unpack, where only one backward block owns _raw_work_buf).
        self._outofplace_unpack = bool(self.compress_4bit and not self.async_unpack)
        self._use_act_huff8 = bool(self._outofplace_unpack and act_huff8_enabled())
        self.d2h_stream = _cuda_copy_stream(self.device)
        self.h2d_stream = h2d_stream if h2d_stream is not None else _cuda_copy_stream(self.device)
        self.unpack_stream = torch.cuda.Stream(device=self.device) if self.async_unpack else None

        self._cpu_pools: dict[int, torch.Tensor] = {}
        self._gpu_ring: list[Optional[torch.Tensor]] = [None] * self.ring_size
        self._raw_work_buf: Optional[torch.Tensor] = None
        self._slot_free_ev: list[Optional[torch.cuda.Event]] = [None] * self.ring_size
        self._slot_d2h_ev: list[Optional[torch.cuda.Event]] = [None] * self.ring_size
        self._ring_resident_block: list[Optional[int]] = [None] * self.ring_size
        self._slot_is_packed: list[bool] = [False] * self.ring_size
        self._d2h_done_ev: dict[int, torch.cuda.Event] = {}
        self._h2d_done_ev: dict[int, torch.cuda.Event] = {}
        self._h2d_waited: set[int] = set()
        self._h2d_slot: dict[int, int] = {}
        self._pending_unpack: set[int] = set()
        self._prev_unpack_ev: Optional[torch.cuda.Event] = None
        self._unpack_scratch: Optional[torch.Tensor] = None
        self._raw_fallback_blocks: set[int] = set()
        self._huff8_fallback_blocks: set[int] = set()
        # block_idx -> list[(pack_off, raw_off, pack_nbytes, raw_nbytes, shape, dtype, PerTileLayout|PerChunkHuffLayout|None, transposed_12)]
        self._records: dict[int, list[tuple[int, int, int, int, tuple[int, ...], torch.dtype, Optional[PerTileLayout | PerChunkHuffLayout], bool]]] = {}
        self._block_total: dict[int, int] = {}
        self._block_raw_total: dict[int, int] = {}
        self._cur_off: dict[int, int] = {}
        self._cur_raw_off: dict[int, int] = {}
        # The last `ring_size` offloaded blocks stay resident in `_gpu_ring` across the forward->backward
        # turnaround whenever they occupy distinct slots: skipping their D2H + CPU pools saves ~1 GiB RAM,
        # ~40 ms FWD D2H, and lets Block (N-1) free its slot immediately after unpack for early H2D prefetch.
        _sorted_off = sorted(self.offload_blocks)
        _tail_cand = _sorted_off[-self.ring_size :] if len(_sorted_off) >= self.ring_size else _sorted_off
        if len({b % self.ring_size for b in _tail_cand}) == len(_tail_cand):
            self._tail_resident_blocks: set[int] = set(_tail_cand)
        else:
            self._tail_resident_blocks = set()

        if self.offload_blocks and (initial_block_bytes > 0 or per_block_raw_bytes):
            raw_map = {
                b: int((per_block_raw_bytes or {}).get(b, initial_block_bytes))
                for b in _sorted_off
            }
            pack_scale = max(0.79, 0.76 + 3.0 * self.esc_frac) if self.compress_4bit else 1.0
            # Group blocks by identical CPU pool cap so SwiGLU-only blocks don't over-allocate RAM
            # for blocks that also offload Pruned Attention (tail-resident blocks need no CPU pool).
            by_cap: dict[int, list[int]] = {}
            for b, rb in raw_map.items():
                if rb <= 0 or b in self._tail_resident_blocks:
                    continue
                cap = _align_up(int(rb * pack_scale * 1.04))
                by_cap.setdefault(cap, []).append(b)
            for cap, blks in by_cap.items():
                for b, view in zip(blks, _alloc_pinned_slabs(len(blks), cap)):
                    self._cpu_pools[b] = view
            # Size each GPU ring slot to packed bytes (out-of-place mode) or raw bytes (in-place mode).
            ring_scale = (pack_scale * 1.03) if self._outofplace_unpack else 1.05
            for slot in range(self.ring_size):
                slot_max = max((rb for b, rb in raw_map.items() if (b % self.ring_size) == slot), default=0)
                if slot_max > 0:
                    ring_cap = _align_up(int(slot_max * ring_scale))
                    self._gpu_ring[slot] = torch.empty(ring_cap, dtype=torch.uint8, device=self.device)
            if self._outofplace_unpack:
                max_raw = max(raw_map.values(), default=0)
                if max_raw > 0:
                    self._ensure_raw_work_buf(max_raw)
            elif self.compress_4bit:
                # Pre-allocate shared in-place unpack scratch (~20 MiB) once to avoid allocator churn.
                self._ensure_unpack_scratch(20 * 1024 * 1024)

    def _ensure_raw_work_buf(self, need_bytes: int) -> torch.Tensor:
        if self._raw_work_buf is None or self._raw_work_buf.numel() < need_bytes:
            cap = _align_up(int(need_bytes * 1.02))
            self._raw_work_buf = torch.empty(cap, dtype=torch.uint8, device=self.device)
        return self._raw_work_buf

    def _unpack_block_records_outofplace(self, slot: int, block_idx: int) -> None:
        """Unpack all 4-bit compressed records of ``block_idx`` directly from ``_gpu_ring[slot]``
        into the disjoint ``_raw_work_buf`` (zero sm_copy, zero waves, 1 tile kernel per tensor)."""
        recs = self._records.get(block_idx)
        if not recs:
            return
        raw_total = self._block_raw_total.get(block_idx, 0)
        work = self._ensure_raw_work_buf(raw_total)
        ring = self._gpu_ring[slot]
        for p_off, r_off, p_len, r_len, _shape, _dtype, layout, _t12 in recs:
            if isinstance(layout, PerChunkHuffLayout):
                unpack_bf16_act_huff8_outofplace(ring[p_off : p_off + p_len], work[r_off : r_off + r_len], layout)
            elif layout is not None:
                unpack_bf16_pertile_outofplace(ring[p_off : p_off + p_len], work[r_off : r_off + r_len], layout)

    def _ensure_unpack_scratch(self, need_bytes: int) -> torch.Tensor:
        if self._unpack_scratch is None or self._unpack_scratch.numel() < need_bytes:
            if self._prev_unpack_ev is not None:
                self._prev_unpack_ev.synchronize()
            cap = _align_up(int(need_bytes * 1.10))
            self._unpack_scratch = torch.empty(cap, dtype=torch.uint8, device=self.device)
        return self._unpack_scratch

    def _unpack_block_records_inplace(self, slot: int, block_idx: int) -> None:
        """Unpack all compressed records of ``block_idx`` in reverse order directly in-place
        inside ``_gpu_ring[slot]`` (guaranteed non-overlapping since ``pack_off <= raw_off``)."""
        recs = self._records.get(block_idx)
        if not recs:
            self._slot_is_packed[slot] = False
            return
        max_sc = max((r[6].scratch_nbytes for r in recs if r[6] is not None), default=0)
        scratch = self._ensure_unpack_scratch(max(max_sc, 1024 * 1024)) if max_sc > 0 else self._unpack_scratch
        ring = self._gpu_ring[slot]
        for p_off, r_off, p_len, r_len, _shape, _dtype, layout, _t12 in reversed(recs):
            if layout is not None:
                unpack_bf16_pertile_inplace(ring, p_off, r_off, layout, scratch)
            elif p_off != r_off:
                # Shift raw non-BF16 tensor rightward safely without overlap.
                if p_off + r_len <= r_off:
                    sm_copy_u8(ring[r_off : r_off + r_len], ring[p_off : p_off + r_len])
                else:
                    sc = self._ensure_unpack_scratch(min(r_len, 16 * 1024 * 1024))
                    chunk = int(sc.numel())
                    pos = r_len
                    while pos > 0:
                        step = min(chunk, pos)
                        pos -= step
                        sm_copy_u8(sc[:step], ring[p_off + pos : p_off + pos + step])
                        sm_copy_u8(ring[r_off + pos : r_off + pos + step], sc[:step])
        self._slot_is_packed[slot] = False

    def _check_cpu_overflow(self, block_idx: int) -> None:
        """Zero-sync post-D2H check on CPU: if any tensor's escape pool ever overflowed, mark
        this block for raw fallback on future steps so losslessness is never compromised."""
        pool = self._cpu_pools.get(block_idx)
        recs = self._records.get(block_idx)
        if pool is None or not recs:
            return
        for p_off, _r_off, _p_len, _r_len, shape, _dtype, layout, _t12 in recs:
            if layout is not None:
                ov = int(pool[p_off + layout.off_hdr + 4 : p_off + layout.off_hdr + 8].view(torch.int32).item())
                if ov != 0:
                    if isinstance(layout, PerChunkHuffLayout):
                        logger.warning(
                            "[act-offload] block %d tensor %s exceeded huff8 budget; "
                            "falling back to 4-bit offload for this block on subsequent steps.",
                            block_idx, shape,
                        )
                        self._huff8_fallback_blocks.add(block_idx)
                    else:
                        logger.warning(
                            "[act-offload] block %d tensor %s exceeded 4-bit escape pool (%.1f%%); "
                            "falling back to raw offload for this block on subsequent steps.",
                            block_idx, shape, self.esc_frac * 100.0,
                        )
                        self._raw_fallback_blocks.add(block_idx)
                    break

    def _ensure_cpu_pool(self, block_idx: int, need_bytes: int) -> torch.Tensor:
        buf = self._cpu_pools.get(block_idx)
        if buf is None or buf.numel() < need_bytes:
            prev_ev = self._d2h_done_ev.get(block_idx)
            if prev_ev is not None:
                prev_ev.synchronize()
            prev_h2d = self._h2d_done_ev.get(block_idx)
            if prev_h2d is not None:
                prev_h2d.synchronize()
            cap = _align_up(int(need_bytes * 1.10))
            buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
            self._cpu_pools[block_idx] = buf
        return buf

    def _ensure_gpu_slot(self, slot: int, need_bytes: int, preserve_bytes: int = 0) -> torch.Tensor:
        buf = self._gpu_ring[slot]
        if buf is None or buf.numel() < need_bytes:
            for ev in (self._slot_free_ev[slot], self._slot_d2h_ev[slot]):
                if ev is not None:
                    ev.synchronize()
            self.h2d_stream.synchronize()
            self.d2h_stream.synchronize()
            old = buf
            cap = _align_up(int(need_bytes * 1.15))
            new_buf = torch.empty(cap, dtype=torch.uint8, device=self.device)
            if old is not None and preserve_bytes > 0:
                new_buf[:preserve_bytes].copy_(old[:preserve_bytes])
            else:
                self._ring_resident_block[slot] = None
            self._gpu_ring[slot] = new_buf
            buf = new_buf
        return buf

    @contextmanager
    def scope(self, block_idx: int):
        """Wrap one block's SwiGLU forward to stage saved activations in the fixed 2-slot GPU
        ring (zero ``record_stream`` fragmentation) and stream one coalesced async D2H to RAM."""
        if (
            block_idx not in self.offload_blocks
            or not torch.is_grad_enabled()
            or block_idx in self._records  # nested / multi-graph forward (e.g. slider/DOP): stay on GPU safely
        ):
            yield
            return

        slot = block_idx % self.ring_size
        cur_stream = torch.cuda.current_stream()
        # Ensure previous forward D2H (block_idx - ring_size) and any prior backward compute on this ring
        # slot have completed before staging block_idx into _gpu_ring[slot]. On Windows WDDM, GPU-side
        # wait_event on an in-flight d2h_stream event stalls compute until the ENTIRE queued D2H tail
        # drains (+14-17 ms freeze when 2-block pacing queues ahead); host-side synchronize wakes on
        # THIS slot's D2H while the previous block keeps executing on GPU.
        d2h_ev = self._slot_d2h_ev[slot]
        if d2h_ev is not None:
            if self._wddm_pace and not d2h_ev.query():
                d2h_ev.synchronize()
            else:
                cur_stream.wait_event(d2h_ev)
        if self._slot_free_ev[slot] is not None:
            cur_stream.wait_event(self._slot_free_ev[slot])
        self._ring_resident_block[slot] = None
        self._slot_is_packed[slot] = False

        self._records[block_idx] = []
        self._cur_off[block_idx] = 0
        self._cur_raw_off[block_idx] = 0
        self._block_total[block_idx] = 0
        self._block_raw_total[block_idx] = 0
        use_4bit = self.compress_4bit and (block_idx not in self._raw_fallback_blocks)
        use_huff8 = self._use_act_huff8 and use_4bit and (block_idx not in self._huff8_fallback_blocks)
        # Dedup genuinely identical, still-alive tensors across subgraphs (e.g. SDPA SAC `o` and
        # `_FusedGateWoOnly` `o`). Weakref the underlying `UntypedStorage` rather than the Tensor
        # wrapper because SAC passes a temporary `.detach()` view whose Python wrapper is GC'd
        # immediately while the underlying storage stays alive in `o`.
        seen: dict[tuple, tuple[weakref.ref, int, int]] = {}

        def pack_hook(t: torch.Tensor):
            if (
                not torch.is_tensor(t)
                or not t.is_cuda
                or t.numel() * t.element_size() < self.min_bytes
                or t.data_ptr() in self.skip_ptrs
            ):
                return t
            st = t.untyped_storage()
            st_ptr = st.data_ptr()
            dedup_key = (t.data_ptr(), st_ptr, tuple(t.shape), tuple(t.stride()), t.dtype)
            existing = seen.get(dedup_key)
            if existing is not None:
                st_wref, ver, rec_idx = existing
                live_st = st_wref()
                if live_st is not None and live_st.data_ptr() == st_ptr and t._version == ver:
                    return ("__krea2_act_offload__", block_idx, rec_idx)
            transposed_12 = False
            if t.is_contiguous():
                t_c = t
            elif t.ndim == 4 and t.transpose(1, 2).is_contiguous():
                # Zero-copy fast path for [B, L, H, D]-strided SDPA outputs (avoids 38-49 MB copy).
                t_c = t.transpose(1, 2)
                transposed_12 = True
            else:
                t_c = t.contiguous()
            raw_nbytes = t_c.numel() * t_c.element_size()
            # Large SwiGLU gate/up activations (>36M elems) have <0.05% escapes (0.4% pool);
            # blocks 0-4 hidden tensors can reach ~2.6% (3.2% pool); blocks >=5 hidden tensors
            # stay <0.4% (1.0% pool) -> ~76.5-77.8% of raw with zero escape-pool overflows.
            if t_c.numel() > 36_000_000:
                t_esc = min(self.esc_frac, 0.004)
            elif block_idx <= 4:
                t_esc = max(self.esc_frac, 0.032)
            else:
                t_esc = min(self.esc_frac, 0.010)
            layout = None
            if use_4bit and t_c.dtype == torch.bfloat16:
                if use_huff8 and t_c.numel() > 36_000_000:
                    layout = perchunk_huff8_layout(t_c.numel(), avg_words_cap=51, esc_frac=t_esc)
                if layout is None:
                    layout = pertile_packed_layout(t_c.numel(), esc_frac=t_esc)
            pack_nbytes = layout.packed_nbytes if layout is not None else raw_nbytes
            p_off = _align_up(self._cur_off[block_idx])
            r_off = _align_up(self._cur_raw_off[block_idx])
            p_end = p_off + pack_nbytes
            r_end = r_off + raw_nbytes
            # Out-of-place mode only stores packed bytes in the ring; in-place mode needs raw size.
            need_slot = p_end if self._outofplace_unpack else r_end
            ring_buf = self._ensure_gpu_slot(slot, need_slot, preserve_bytes=self._cur_off[block_idx])
            if isinstance(layout, PerChunkHuffLayout):
                work_u8 = self._ensure_raw_work_buf(layout.work_nbytes)
                pack_bf16_act_huff8(t_c.view(torch.uint8).reshape(-1), ring_buf[p_off:p_end], layout, work_u8=work_u8)
            elif layout is not None:
                pack_bf16_pertile(t_c.view(torch.uint8).reshape(-1), ring_buf[p_off:p_end], layout)
            else:
                sm_copy_u8(ring_buf[p_off:p_end], t_c.view(torch.uint8).reshape(-1))

            rec_idx = len(self._records[block_idx])
            self._records[block_idx].append(
                (p_off, r_off, pack_nbytes, raw_nbytes, tuple(t_c.shape), t_c.dtype, layout, transposed_12)
            )
            self._cur_off[block_idx] = p_end
            self._cur_raw_off[block_idx] = r_end
            self._block_total[block_idx] = p_end
            self._block_raw_total[block_idx] = r_end
            try:
                seen[dedup_key] = (weakref.ref(st), t._version, rec_idx)
            except TypeError:
                pass
            return ("__krea2_act_offload__", block_idx, rec_idx)

        def unpack_hook(token):
            if not (isinstance(token, tuple) and len(token) == 3 and token[0] == "__krea2_act_offload__"):
                return token
            _, bidx, ridx = token
            if bidx not in self._h2d_slot:
                self.prefetch_block(bidx)
            if bidx not in self._h2d_waited:
                ev = self._h2d_done_ev.get(bidx)
                if ev is not None:
                    if self._wddm_pace and not ev.query():
                        # Avoid Windows WDDM stalling compute_stream until the entire queued
                        # tail on shared h2d_stream drains (+36 ms freeze on block N-3 backward).
                        ev.synchronize()
                    else:
                        torch.cuda.current_stream().wait_event(ev)
                if bidx in self._pending_unpack:
                    self._pending_unpack.discard(bidx)
                    if self._outofplace_unpack:
                        slot_u = self._h2d_slot[bidx]
                        self._unpack_block_records_outofplace(slot_u, bidx)
                        recs_u = self._records.get(bidx)
                        if recs_u and all(r[6] is not None for r in recs_u):
                            # All unpacked views live in _raw_work_buf -> _gpu_ring[slot_u] is now
                            # completely consumed! Free it immediately and prefetch (bidx - ring_size)
                            # so H2D overlaps this block's backward compute (fills Block N-1 H2D dead zone).
                            self._slot_free_ev[slot_u] = torch.cuda.current_stream().record_event()
                            if self._ring_resident_block[slot_u] == bidx:
                                self._ring_resident_block[slot_u] = None
                                self._slot_is_packed[slot_u] = False
                            next_blk = bidx - self.ring_size
                            if next_blk in self.offload_blocks:
                                self.prefetch_block(next_blk)
                    else:
                        self._unpack_block_records_inplace(self._h2d_slot[bidx], bidx)
                self._h2d_waited.add(bidx)
            slot_b = self._h2d_slot[bidx]
            p_off, r_off, _p_len, r_len, shape, dtype, layout, transposed_12 = self._records[bidx][ridx]
            if self._outofplace_unpack:
                if layout is not None:
                    out = self._raw_work_buf[r_off : r_off + r_len].view(dtype).view(shape)
                else:
                    out = self._gpu_ring[slot_b][p_off : p_off + r_len].view(dtype).view(shape)
            else:
                out = self._gpu_ring[slot_b][r_off : r_off + r_len].view(dtype).view(shape)
            return out.transpose(1, 2) if transposed_12 else out

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                yield
        except Exception:
            # Clean up partial record on forward failure so a retry never sees stale state.
            self._records.pop(block_idx, None)
            self._cur_off.pop(block_idx, None)
            self._cur_raw_off.pop(block_idx, None)
            self._block_total.pop(block_idx, None)
            self._block_raw_total.pop(block_idx, None)
            self._ring_resident_block[slot] = None
            self._slot_is_packed[slot] = False
            raise
        else:
            total = self._block_total.get(block_idx, 0)
            if total > 0:
                self._ring_resident_block[slot] = block_idx
                has_comp = any(r[6] is not None for r in self._records[block_idx])
                self._slot_is_packed[slot] = has_comp
                if block_idx in self._tail_resident_blocks:
                    # Stays resident in _gpu_ring[slot] until backward consumes it -> skip D2H completely.
                    self._d2h_done_ev.pop(block_idx, None)
                    self._slot_d2h_ev[slot] = None
                else:
                    pool = self._ensure_cpu_pool(block_idx, total)
                    ev_pack = torch.cuda.current_stream().record_event()
                    prev_h2d = self._h2d_done_ev.pop(block_idx, None)
                    with torch.cuda.stream(self.d2h_stream):
                        if prev_h2d is not None:
                            self.d2h_stream.wait_event(prev_h2d)
                        self.d2h_stream.wait_event(ev_pack)
                        pool[:total].copy_(self._gpu_ring[slot][:total], non_blocking=True)
                        ev_d2h = self.d2h_stream.record_event()
                        ev_d2h.query()  # flush WDDM command queue so coalesced D2H starts immediately
                    self._d2h_done_ev[block_idx] = ev_d2h
                    self._slot_d2h_ev[slot] = ev_d2h
            else:
                self._records.pop(block_idx, None)
                self._cur_off.pop(block_idx, None)
                self._cur_raw_off.pop(block_idx, None)
                self._block_total.pop(block_idx, None)
                self._block_raw_total.pop(block_idx, None)

    def prefetch_block(self, block_idx: int):
        """Ensure ``block_idx``'s offloaded activations are ready in slot ``block_idx % 2``.

        If ``block_idx`` is still resident in ``_gpu_ring[slot]`` from forward (e.g. the last 2
        offloaded blocks when ``k_gpu == 0``), reuses it in place with zero H2D transfer (still
        unpacking in-place when 4-bit compression is active, after its forward D2H finishes).
        """
        if block_idx not in self.offload_blocks or block_idx not in self._records:
            return
        if block_idx in self._h2d_slot:
            return
        total = self._block_total.get(block_idx, 0)
        raw_total = self._block_raw_total.get(block_idx, total)
        if total <= 0:
            return

        slot = block_idx % self.ring_size
        has_comp = any(r[6] is not None for r in self._records[block_idx])
        if self._ring_resident_block[slot] == block_idx and self._gpu_ring[slot] is not None:
            self._h2d_slot[block_idx] = slot
            if not (has_comp and self._slot_is_packed[slot]):
                self._h2d_waited.add(block_idx)
                return
            if self._outofplace_unpack:
                # Out-of-place unpack only reads _gpu_ring[slot] into _raw_work_buf: zero write
                # conflict with forward D2H reading _gpu_ring[slot], so no need to wait on d2h_ev.
                self._pending_unpack.add(block_idx)
                return
            # Ring hit with 4-bit packed data: wait for forward D2H to finish reading the packed
            # bytes before in-place unpack overwrites _gpu_ring[slot].
            d2h_ev = self._slot_d2h_ev[slot]
            if self.async_unpack and self.unpack_stream is not None:
                with torch.cuda.stream(self.unpack_stream):
                    if d2h_ev is not None:
                        self.unpack_stream.wait_event(d2h_ev)
                    if self._prev_unpack_ev is not None:
                        self.unpack_stream.wait_event(self._prev_unpack_ev)
                    self._unpack_block_records_inplace(slot, block_idx)
                    ev_done = self.unpack_stream.record_event()
                    ev_done.query()
                self._prev_unpack_ev = ev_done
                self._h2d_done_ev[block_idx] = ev_done
            else:
                if d2h_ev is not None:
                    self._h2d_done_ev[block_idx] = d2h_ev
                self._pending_unpack.add(block_idx)
            return

        dst = self._ensure_gpu_slot(slot, total if self._outofplace_unpack else raw_total)
        src = self._cpu_pools[block_idx][:total]
        d2h_ev = self._d2h_done_ev.get(block_idx)
        slot_d2h_ev = self._slot_d2h_ev[slot]
        free_ev = self._slot_free_ev[slot]

        if has_comp and d2h_ev is not None and d2h_ev.query():
            self._check_cpu_overflow(block_idx)

        with torch.cuda.stream(self.h2d_stream):
            if d2h_ev is not None:
                self.h2d_stream.wait_event(d2h_ev)
            if slot_d2h_ev is not None and slot_d2h_ev is not d2h_ev:
                self.h2d_stream.wait_event(slot_d2h_ev)
            if free_ev is not None:
                self.h2d_stream.wait_event(free_ev)
            dst[:total].copy_(src, non_blocking=True)
            ev_dma = self.h2d_stream.record_event()
            ev_dma.query()  # flush WDDM command queue so activation H2D starts immediately

        self._ring_resident_block[slot] = block_idx
        self._slot_is_packed[slot] = has_comp
        self._h2d_slot[block_idx] = slot
        if has_comp:
            if self.async_unpack and self.unpack_stream is not None:
                with torch.cuda.stream(self.unpack_stream):
                    self.unpack_stream.wait_event(ev_dma)
                    if self._prev_unpack_ev is not None:
                        self.unpack_stream.wait_event(self._prev_unpack_ev)
                    self._unpack_block_records_inplace(slot, block_idx)
                    ev_done = self.unpack_stream.record_event()
                    ev_done.query()
                self._prev_unpack_ev = ev_done
                self._h2d_done_ev[block_idx] = ev_done
            else:
                self._h2d_done_ev[block_idx] = ev_dma
                self._pending_unpack.add(block_idx)
        else:
            self._h2d_done_ev[block_idx] = ev_dma

    def release_block(self, block_idx: int):
        """Mark ``block_idx``'s GPU activation ring slot free after its backward completes."""
        slot = self._h2d_slot.pop(block_idx, None)
        if slot is not None and self._ring_resident_block[slot] == block_idx:
            self._slot_free_ev[slot] = torch.cuda.current_stream().record_event()
            self._ring_resident_block[slot] = None
            self._slot_is_packed[slot] = False
        self._h2d_done_ev.pop(block_idx, None)
        self._h2d_waited.discard(block_idx)
        self._pending_unpack.discard(block_idx)
        self._d2h_done_ev.pop(block_idx, None)
        self._records.pop(block_idx, None)
        self._cur_off.pop(block_idx, None)
        self._cur_raw_off.pop(block_idx, None)
        self._block_total.pop(block_idx, None)
        self._block_raw_total.pop(block_idx, None)

    def reset_step_state(self):
        """Clear any pending step state safely (e.g., before previews or after aborted backward)."""
        self.d2h_stream.synchronize()
        self.h2d_stream.synchronize()
        if self.unpack_stream is not None:
            self.unpack_stream.synchronize()
        self._d2h_done_ev.clear()
        self._h2d_done_ev.clear()
        self._h2d_waited.clear()
        self._h2d_slot.clear()
        self._pending_unpack.clear()
        self._prev_unpack_ev = None
        self._records.clear()
        self._cur_off.clear()
        self._cur_raw_off.clear()
        self._block_total.clear()
        self._block_raw_total.clear()
        self._slot_free_ev = [None] * self.ring_size
        self._slot_d2h_ev = [None] * self.ring_size
        self._ring_resident_block = [None] * self.ring_size
        self._slot_is_packed = [False] * self.ring_size

    def release(self):
        self.reset_step_state()
        self._cpu_pools.clear()
        self._gpu_ring = [None] * self.ring_size
        self._raw_work_buf = None
        self._unpack_scratch = None


# ---------------------------------------------------------------------------
# 4. Hybrid Block Wrappers (full_gpu / swiglu_offload / full_ckpt)
# ---------------------------------------------------------------------------

class _AttnSubBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, prescale, preshift, pregate, freqs, attn_params):
        return x + pregate * self.block.attn(fused_rmsnorm_mod(x, self.block.prenorm, prescale, preshift), freqs, attn_params)


class _PrunedMlpSubBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x_mid, postscale, postshift, postgate):
        mgu = _run_pruned_postnorm_gate_up_mgu(self.block, x_mid, postscale, postshift)
        if mgu is not None:
            mlp_out = _run_pruned_swiglu_down_mgu(self.block.mlp.down, mgu)
            return _run_fused_postgate_residual(x_mid, postgate, mlp_out)
        mg, mu = _run_pruned_postnorm_gate_up(self.block, x_mid, postscale, postshift)
        mlp_out = _run_pruned_swiglu_down(self.block.mlp.down, mg, mu)
        return _run_fused_postgate_residual(x_mid, postgate, mlp_out)


class _PrunedResMlpSubBlock(nn.Module):
    """Fused residual-add + pruned SwiGLU sub-block for ``full_4bit_offload`` (eliminates saved ``x_mid``)."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, pregate, wo_out, postscale, postshift, postgate):
        res_mgu = _run_pruned_res_postnorm_gate_up_mgu(self.block, x, pregate, wo_out, postscale, postshift)
        if res_mgu is not None:
            x_mid, mgu = res_mgu
            mlp_out = _run_pruned_swiglu_down_mgu(self.block.mlp.down, mgu)
            return _run_fused_postgate_residual(x_mid, postgate, mlp_out)
        x_mid, mg, mu = _run_pruned_res_postnorm_gate_up(self.block, x, pregate, wo_out, postscale, postshift)
        mlp_out = _run_pruned_swiglu_down(self.block.mlp.down, mg, mu)
        return _run_fused_postgate_residual(x_mid, postgate, mlp_out)


class _PrunedFullBlock(nn.Module):
    """Full SingleStreamBlock with pruned SwiGLU (omits ~102 MiB `act` and ~41 MiB `h`)."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, vec, freqs, attn_params):
        prescale, preshift, pregate, postscale, postshift, postgate = self.block.mod(vec)
        x = x + pregate * self.block.attn(fused_rmsnorm_mod(x, self.block.prenorm, prescale, preshift), freqs, attn_params)
        mgu = _run_pruned_postnorm_gate_up_mgu(self.block, x, postscale, postshift)
        if mgu is not None:
            mlp_out = _run_pruned_swiglu_down_mgu(self.block.mlp.down, mgu)
            return x + postgate * mlp_out
        mg, mu = _run_pruned_postnorm_gate_up(self.block, x, postscale, postshift)
        mlp_out = _run_pruned_swiglu_down(self.block.mlp.down, mg, mu)
        return x + postgate * mlp_out


class HybridSingleStreamBlock(nn.Module):
    """Replaces one ``dit.blocks[i]`` for Krea 2 hybrid activation management.

    Exposes ``_handles_checkpointing = True`` so ``SingleStreamDiT.forward`` invokes it directly.
    Exposes ``.block`` pointing to the underlying ``SingleStreamBlock`` for introspection.
    """

    _handles_checkpointing = True

    def __init__(
        self,
        block: nn.Module,
        block_idx: int,
        mode: str,
        *,
        compiled: bool = False,
        fullgraph: bool = True,
        act_offloader: Optional[SwiGLUActivationOffloader] = None,
        recompute_hook=None,
    ):
        super().__init__()
        self.block = block
        self.block_idx = int(block_idx)
        self.mode = mode
        self._act_offloader = act_offloader
        self._recompute_hook = recompute_hook

        if mode == "full_gpu":
            inner = _PrunedFullBlock(block)
            if compiled:
                inner = torch.compile(inner, fullgraph=fullgraph)
                inner.register_forward_pre_hook(_seq_dynamic)
            self._full = inner
            self._attn = None
            self._mlp = None
        elif mode == "swiglu_offload":
            attn_sub = _AttnSubBlock(block)
            mlp_sub = _PrunedMlpSubBlock(block)
            if compiled:
                attn_sub = torch.compile(attn_sub, fullgraph=fullgraph)
                attn_sub.register_forward_pre_hook(_seq_dynamic)
                mlp_sub = torch.compile(mlp_sub, fullgraph=fullgraph)
                mlp_sub.register_forward_pre_hook(_seq_dynamic)
            self._full = None
            self._attn = attn_sub
            self._mlp = mlp_sub
        elif mode == "full_4bit_offload":
            attn_sub = _PrunedAttnSubBlock(block, compiled=compiled, fullgraph=fullgraph, return_wo_only=True)
            mlp_sub = _PrunedResMlpSubBlock(block)
            if compiled:
                mlp_sub = torch.compile(mlp_sub, fullgraph=fullgraph)
                mlp_sub.register_forward_pre_hook(_seq_dynamic)
            self._full = None
            self._attn = attn_sub
            self._mlp = mlp_sub
        else:
            raise ValueError(f"Unsupported HybridSingleStreamBlock mode: {mode!r}")

    def forward(self, x, vec, freqs, attn_params):
        if self.mode == "full_gpu":
            return self._full(x, vec, freqs, attn_params)

        prescale, preshift, pregate, postscale, postshift, postgate = self.block.mod(vec)
        if self.training and torch.is_grad_enabled():
            if self.mode == "full_4bit_offload":
                if self._act_offloader is not None:
                    with self._act_offloader.scope(self.block_idx):
                        wo_out = self._attn(x, prescale, preshift, pregate, freqs, attn_params)
                        return self._mlp(x, pregate, wo_out, postscale, postshift, postgate)
                wo_out = self._attn(x, prescale, preshift, pregate, freqs, attn_params)
                return self._mlp(x, pregate, wo_out, postscale, postshift, postgate)

            if self._recompute_hook is not None:
                hook, fn = self._recompute_hook, self._attn
                x = torch.utils.checkpoint.checkpoint(
                    lambda *a, _h=hook, _f=fn: (_h(), _f(*a))[1],
                    x, prescale, preshift, pregate, freqs, attn_params,
                    use_reentrant=False,
                )
            else:
                x = torch.utils.checkpoint.checkpoint(
                    self._attn, x, prescale, preshift, pregate, freqs, attn_params,
                    use_reentrant=False,
                )
            if self._act_offloader is not None:
                with self._act_offloader.scope(self.block_idx):
                    return self._mlp(x, postscale, postshift, postgate)
            return self._mlp(x, postscale, postshift, postgate)

        # Inference / preview path (no_grad): no checkpointing, no offload hooks.
        if self.mode == "full_4bit_offload":
            wo_out = self._attn(x, prescale, preshift, pregate, freqs, attn_params)
            return self._mlp(x, pregate, wo_out, postscale, postshift, postgate)
        x = self._attn(x, prescale, preshift, pregate, freqs, attn_params)
        return self._mlp(x, postscale, postshift, postgate)


def apply_krea2_hybrid_act_offload(
    dit: nn.Module,
    *,
    max_seq_len: int,
    batch_size: int = 1,
    compiled: bool = False,
    fullgraph: bool = True,
    upcoming_vram_gb: float = 0.0,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
    act_offload_4bit: bool = False,
    spec: Optional[str] = None,
) -> Optional[HybridPlan]:
    """Apply Krea 2 decoupled activation management (ring-safe Linears + optional SwiGLU
    full-duplex PCIe offload + optional 4-bit lossless compression & selective Attention offload
    + optional uncheckpointed tail blocks in VRAM) in place on ``dit.blocks``.

    Must run AFTER ``enable_block_swap`` and ``FamilyLoRA`` (and takes over block compilation when
    ``compiled=True`` so blocks are compiled once in their final wrapped form).
    Returns the ``HybridPlan`` applied, or ``None`` if skipped/inactive.
    """
    use_4bit = act_offload_4bit_enabled(act_offload_4bit)
    spec = (
        resolve_act_offload_spec(
            swiglu_act_offload=swiglu_act_offload,
            unckpt_tail_blocks=unckpt_tail_blocks,
            act_offload_4bit=use_4bit,
        )
        if spec is None
        else spec
    )
    if spec == "off":
        return None
    offloader = getattr(dit, "offloader", None)
    if not isinstance(offloader, LoRAStreamOffloader):
        logger.info("[act-offload] skipped: requires Krea 2 send-only block swap (LoRAStreamOffloader)")
        return None
    if getattr(dit, "_int8_quantized", False) or getattr(dit, "_nf4_quantized", False):
        logger.info("[act-offload] skipped: BF16 base only (INT8/NF4 keep standard checkpointing)")
        return None
    if not getattr(dit, "gradient_checkpointing", False):
        logger.info("[act-offload] skipped: gradient checkpointing is already off")
        return None

    device = offloader.device
    n_blocks = len(dit.blocks)
    cfg = dit.config
    mlp_dim = int(2 * cfg.features / 3) * cfg.multiplier
    mlp_dim = 128 * ((mlp_dim + 127) // 128)
    kv_heads = getattr(cfg, "kvheads", None) or cfg.heads
    kv_features = (cfg.features // cfg.heads) * kv_heads

    if device.type == "cuda" and torch.cuda.is_available():
        free_vram_gb = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
    else:
        free_vram_gb = 0.0
    try:
        import psutil
        avail_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        avail_ram_gb = 0.0

    plan = plan_hybrid_blocks(
        n_blocks,
        max_seq_len,
        batch_size=batch_size,
        features=cfg.features,
        mlp_dim=mlp_dim,
        free_vram_gb=free_vram_gb,
        avail_ram_gb=avail_ram_gb,
        upcoming_vram_gb=upcoming_vram_gb,
        spec=spec,
    )
    if not plan.active:
        logger.info("[act-offload] inactive (%s)", plan.reason)
        return None

    # 1. Patch frozen BF16 base Linears so ring-buffer overwrites never trip autograd version checks.
    patched = patch_streamed_base_linears(list(dit.blocks))

    # 1b. Pack resident blocks' frozen (mlp.gate, mlp.up) back-to-back in one contiguous [2*H, D]
    # buffer (0 extra VRAM) so ALL 28 blocks (streamed + resident) hit the zero-copy fused GateUp GEMM.
    for i, blk in enumerate(dit.blocks):
        if offloader.is_stream[i]:
            continue
        mlp = getattr(blk, "mlp", None)
        if mlp is None:
            continue
        gb = mlp.gate.base if isinstance(mlp.gate, LoRALinear) else mlp.gate
        ub = mlp.up.base if isinstance(mlp.up, LoRALinear) else mlp.up
        if (
            isinstance(gb, nn.Linear)
            and isinstance(ub, nn.Linear)
            and gb.weight is not None
            and ub.weight is not None
            and not gb.weight.requires_grad
            and not ub.weight.requires_grad
            and gb.weight.is_cuda
            and gb.weight.shape == ub.weight.shape
            and gb.weight.dtype == ub.weight.dtype
            and _zero_copy_fused_gate_up_weight(gb.weight, ub.weight) is None
        ):
            H_w = gb.weight.shape[0]
            w_gu = torch.cat((gb.weight.data, ub.weight.data), dim=0).contiguous()
            gb.weight.data = w_gu[:H_w]
            ub.weight.data = w_gu[H_w:]

    # 2. Build SwiGLUActivationOffloader (optionally with 4-bit lossless compression + selective Pruned Attention).
    offload_indices = [i for i in range(n_blocks) if plan.mode_for(i) == "swiglu_offload"]
    attn_offload_set: set[int] = set()
    act_offloader: Optional[SwiGLUActivationOffloader] = None
    if offload_indices:
        # Collect parameter/buffer data_ptrs that must never be offloaded (LoRA weights, norms, etc.).
        skip_ptrs = {p.data_ptr() for p in dit.parameters() if p.is_cuda}
        skip_ptrs |= {b.data_ptr() for b in dit.buffers() if b.is_cuda}
        if offloader.ring_flat is not None:
            skip_ptrs |= {f.data_ptr() for f in offloader.ring_flat}
        _, swiglu_b = estimate_block_act_bytes(max_seq_len, batch_size, cfg.features, mlp_dim)
        attn_b = estimate_pruned_attn_bytes(max_seq_len, batch_size, cfg.features, kv_features)
        per_block_raw: Optional[dict[int, int]] = None
        if use_4bit:
            k_attn = resolve_attn_offload_count(
                len(offload_indices),
                max_seq_len=max_seq_len,
                blocks_to_swap=int(getattr(dit, "blocks_to_swap", offloader.S)),
                avail_ram_gb=avail_ram_gb,
                swiglu_packed_gb=(swiglu_b * 0.79) / (1024 ** 3),
                attn_packed_gb=(attn_b * 0.79) / (1024 ** 3),
            )
            # Prioritize GPU-resident weight blocks (0 ms weight H2D -> zero H2D spike when offloading
            # their Pruned Attention), then interleave the remaining quota evenly across streaming blocks.
            resident_off = [i for i in offload_indices if not offloader.is_stream[i]]
            stream_off = [i for i in offload_indices if offloader.is_stream[i]]
            pick_res = set(resident_off[:k_attn])
            rem_k = max(0, k_attn - len(pick_res))
            attn_offload_set = pick_res | select_interleaved_indices(stream_off, rem_k)
            per_block_raw = {
                i: (swiglu_b + attn_b if i in attn_offload_set else swiglu_b)
                for i in offload_indices
            }
        h2d_stream = getattr(offloader.copier, "copy_stream", None)
        # Use 3-slot activation ring (2-block lookahead) when 4-bit + Attention offload is active
        # and VRAM headroom safely covers the 3rd slot (~0.40 GiB packed) without risking WDDM spill.
        _ring_env = os.environ.get("FIZGIG_ACT_RING_SIZE", "").strip()
        if _ring_env.isdigit():
            act_ring_size = max(2, int(_ring_env))
        else:
            _ring3_floor = 4.6 if sys.platform == "win32" else 4.2
            act_ring_size = 3 if (use_4bit and attn_offload_set and (free_vram_gb - upcoming_vram_gb) >= _ring3_floor) else 2
        act_offloader = SwiGLUActivationOffloader(
            device,
            offload_indices,
            h2d_stream=h2d_stream,
            initial_block_bytes=swiglu_b,
            per_block_raw_bytes=per_block_raw,
            skip_ptrs=skip_ptrs,
            compress_4bit=use_4bit,
            ring_size=act_ring_size,
        )

    def _ensure_block_resident(off: LoRAStreamOffloader, blk_idx: int) -> None:
        if hasattr(off, "ensure_block_resident"):
            off.ensure_block_resident(blk_idx)
            return
        if off.S == 0 or not off.is_stream[blk_idx]:
            return
        slot = off.rank[blk_idx] % off.B
        if off.in_slot[slot] != blk_idx:
            prev_ctx = off._wait_ctx
            off._wait_ctx = "bwd"
            try:
                off.wait_for_block(blk_idx)
            finally:
                off._wait_ctx = prev_ctx

    # 3. Wrap each block according to plan (and compile if requested).
    for i, raw_block in enumerate(list(dit.blocks)):
        mode = plan.mode_for(i)
        if mode == "swiglu_offload" and i in attn_offload_set:
            mode = "full_4bit_offload"
        recomp_hook = (lambda _o=offloader, _i=i: _ensure_block_resident(_o, _i)) if offloader.is_stream[i] else None
        if mode in ("full_gpu", "swiglu_offload", "full_4bit_offload"):
            dit.blocks[i] = HybridSingleStreamBlock(
                raw_block,
                i,
                mode,
                compiled=compiled,
                fullgraph=fullgraph,
                act_offloader=act_offloader if mode in ("swiglu_offload", "full_4bit_offload") else None,
                recompute_hook=recomp_hook,
            )
        else:
            blk = raw_block
            if compiled:
                blk = torch.compile(blk, fullgraph=fullgraph)
                blk.register_forward_pre_hook(_seq_dynamic)
            try:
                dit.blocks[i] = CheckpointedBlock(blk, True, recompute_hook=recomp_hook)
            except TypeError:
                dit.blocks[i] = CheckpointedBlock(blk, True)

    # 4. Re-attach LoRAStreamOffloader backward hooks onto the outer blocks (with pre-hook residency
    # guarantee for uncheckpointed / SwiGLU-offloaded backward ops), and attach activation prefetch/release hooks.
    offloader.reattach_backward_hooks(list(dit.blocks), use_pre_hook=True)
    act_handles = []
    if act_offloader is not None:
        lookahead = act_offloader.ring_size - 1
        for i, block in enumerate(dit.blocks):
            targets = [i - d for d in range(1, lookahead + 1) if (i - d) in act_offloader.offload_blocks]
            curr_is_off = i in act_offloader.offload_blocks
            if targets:
                def _act_pre(_m, _go, _ao=act_offloader, _tgts=tuple(targets)):
                    for _t in _tgts:
                        _ao.prefetch_block(_t)
                    return None
                act_handles.append(block.register_full_backward_pre_hook(_act_pre))
            if curr_is_off:
                def _act_post(_m, _gi, _go, _ao=act_offloader, _curr=i):
                    _ao.release_block(_curr)
                    return None
                act_handles.append(block.register_full_backward_hook(_act_post))

    dit._act_offloader = act_offloader
    dit._act_offload_handles = act_handles
    dit._hybrid_act_plan = plan
    extra_4bit = (
        f", 4-bit lossless ON (async_unpack={act_offloader.async_unpack if act_offloader else False}, "
        f"huff8_mgu={act_offloader._use_act_huff8 if act_offloader else False}, "
        f"{len(attn_offload_set)} interleaved Attn+SwiGLU blocks)"
        if use_4bit
        else ""
    )
    logger.info(
        "[act-offload] ON (%s%s; %d base Linears ring-safe, compiled=%s, max_L=%d)",
        plan.reason, extra_4bit, patched, compiled, max_seq_len,
    )
    return plan
