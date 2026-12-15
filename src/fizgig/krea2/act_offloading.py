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
from fizgig.krea2.bf16_codec import _is_real_cuda_tensor, sm_copy_u8
from fizgig.krea2.offloading import LoRAStreamOffloader, _wddm_pace_enabled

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
else:
    _rmsnorm_mod_fwd_op = None
    _rmsnorm_mod_recomp_op = None
    _rmsnorm_mod_bwd_op = None
    _swiglu_fwd_op = None
    _swiglu_bwd_op = None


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


def resolve_act_offload_spec(
    *,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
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
    off_on = bool(swiglu_act_offload)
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
) -> str:
    """Backward-compatible alias for ``resolve_act_offload_spec``."""
    return resolve_act_offload_spec(
        swiglu_act_offload=swiglu_act_offload,
        unckpt_tail_blocks=unckpt_tail_blocks,
    )


def krea2_act_offload_enabled(
    *,
    swiglu_act_offload: bool = False,
    unckpt_tail_blocks: str = "0",
) -> bool:
    return resolve_act_offload_spec(
        swiglu_act_offload=swiglu_act_offload,
        unckpt_tail_blocks=unckpt_tail_blocks,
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
        skip_ptrs: Optional[set[int]] = None,
        min_bytes: int = _MIN_OFFLOAD_BYTES,
    ):
        self.device = torch.device(device)
        self.offload_blocks = set(offload_blocks)
        self.min_bytes = int(min_bytes)
        self.skip_ptrs = set(skip_ptrs or ())
        self._wddm_pace = _wddm_pace_enabled()
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self.h2d_stream = h2d_stream if h2d_stream is not None else torch.cuda.Stream(device=self.device)

        self._cpu_pools: dict[int, torch.Tensor] = {}
        self._gpu_ring: list[Optional[torch.Tensor]] = [None, None]
        self._slot_free_ev: list[Optional[torch.cuda.Event]] = [None, None]
        self._slot_d2h_ev: list[Optional[torch.cuda.Event]] = [None, None]
        self._ring_resident_block: list[Optional[int]] = [None, None]
        self._d2h_done_ev: dict[int, torch.cuda.Event] = {}
        self._h2d_done_ev: dict[int, torch.cuda.Event] = {}
        self._h2d_waited: set[int] = set()
        self._h2d_slot: dict[int, int] = {}
        # block_idx -> list[(offset, nbytes, shape, dtype)]
        self._records: dict[int, list[tuple[int, int, tuple[int, ...], torch.dtype]]] = {}
        self._block_total: dict[int, int] = {}
        self._cur_off: dict[int, int] = {}

        if initial_block_bytes > 0 and self.offload_blocks:
            cap = _align_up(int(initial_block_bytes * 1.04))
            sorted_blocks = sorted(self.offload_blocks)
            for b, view in zip(sorted_blocks, _alloc_pinned_slabs(len(sorted_blocks), cap)):
                self._cpu_pools[b] = view
            ring_cap = _align_up(int(initial_block_bytes * 1.10))
            self._gpu_ring = [
                torch.empty(ring_cap, dtype=torch.uint8, device=self.device),
                torch.empty(ring_cap, dtype=torch.uint8, device=self.device),
            ]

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

        slot = block_idx % 2
        cur_stream = torch.cuda.current_stream()
        # Ensure previous forward D2H (block_idx - 2) and any prior backward compute on this ring
        # slot have completed before staging block_idx into _gpu_ring[slot].
        if self._slot_d2h_ev[slot] is not None:
            cur_stream.wait_event(self._slot_d2h_ev[slot])
        if self._slot_free_ev[slot] is not None:
            cur_stream.wait_event(self._slot_free_ev[slot])
        self._ring_resident_block[slot] = None

        self._records[block_idx] = []
        self._cur_off[block_idx] = 0
        self._block_total[block_idx] = 0
        # Dedup only genuinely identical, still-alive tensors (weakref prevents aliasing a recycled data_ptr).
        seen: dict[tuple, tuple[weakref.ref, int, int]] = {}

        def pack_hook(t: torch.Tensor):
            if (
                not torch.is_tensor(t)
                or not t.is_cuda
                or t.numel() * t.element_size() < self.min_bytes
                or t.data_ptr() in self.skip_ptrs
            ):
                return t
            dedup_key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
            existing = seen.get(dedup_key)
            if existing is not None:
                wref, ver, rec_idx = existing
                live = wref()
                if live is not None and live is t and t._version == ver:
                    return ("__krea2_act_offload__", block_idx, rec_idx)
            t_c = t if t.is_contiguous() else t.contiguous()
            nbytes = t_c.numel() * t_c.element_size()
            off = _align_up(self._cur_off[block_idx])
            end = off + nbytes
            ring_buf = self._ensure_gpu_slot(slot, end, preserve_bytes=self._cur_off[block_idx])
            # Vectorized SM copy on the compute stream (~0.4 ms/block at 716 GB/s): avoids both
            # record_stream() allocator fragmentation AND Copy-Engine contention with W_H2D/A_D2H!
            sm_copy_u8(ring_buf[off:end], t_c.view(torch.uint8).reshape(-1))

            rec_idx = len(self._records[block_idx])
            self._records[block_idx].append((off, nbytes, tuple(t_c.shape), t_c.dtype))
            self._cur_off[block_idx] = end
            self._block_total[block_idx] = end
            try:
                seen[dedup_key] = (weakref.ref(t), t._version, rec_idx)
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
                self._h2d_waited.add(bidx)
            slot_b = self._h2d_slot[bidx]
            off, nbytes, shape, dtype = self._records[bidx][ridx]
            return self._gpu_ring[slot_b][off : off + nbytes].view(dtype).view(shape)

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                yield
        except Exception:
            # Clean up partial record on forward failure so a retry never sees stale state.
            self._records.pop(block_idx, None)
            self._cur_off.pop(block_idx, None)
            self._block_total.pop(block_idx, None)
            self._ring_resident_block[slot] = None
            raise
        else:
            total = self._block_total.get(block_idx, 0)
            if total > 0:
                self._ring_resident_block[slot] = block_idx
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
                self._block_total.pop(block_idx, None)

    def prefetch_block(self, block_idx: int):
        """Ensure ``block_idx``'s offloaded SwiGLU activations are ready in slot ``block_idx % 2``.

        If ``block_idx`` is still resident in ``_gpu_ring[slot]`` from forward (e.g. the last 2
        offloaded blocks when ``k_gpu == 0``), reuses it in place with zero H2D transfer.
        """
        if block_idx not in self.offload_blocks or block_idx not in self._records:
            return
        if block_idx in self._h2d_slot:
            return
        total = self._block_total.get(block_idx, 0)
        if total <= 0:
            return

        slot = block_idx % 2
        if self._ring_resident_block[slot] == block_idx and self._gpu_ring[slot] is not None:
            self._h2d_slot[block_idx] = slot
            self._h2d_waited.add(block_idx)
            return

        dst = self._ensure_gpu_slot(slot, total)
        src = self._cpu_pools[block_idx][:total]
        d2h_ev = self._d2h_done_ev.get(block_idx)
        slot_d2h_ev = self._slot_d2h_ev[slot]
        free_ev = self._slot_free_ev[slot]

        with torch.cuda.stream(self.h2d_stream):
            if d2h_ev is not None:
                self.h2d_stream.wait_event(d2h_ev)
            if slot_d2h_ev is not None and slot_d2h_ev is not d2h_ev:
                self.h2d_stream.wait_event(slot_d2h_ev)
            if free_ev is not None:
                self.h2d_stream.wait_event(free_ev)
            dst[:total].copy_(src, non_blocking=True)
            ev_done = self.h2d_stream.record_event()
            ev_done.query()  # flush WDDM command queue so activation H2D starts immediately

        self._ring_resident_block[slot] = block_idx
        self._h2d_done_ev[block_idx] = ev_done
        self._h2d_slot[block_idx] = slot

    def release_block(self, block_idx: int):
        """Mark ``block_idx``'s GPU activation ring slot free after its backward completes."""
        slot = self._h2d_slot.pop(block_idx, None)
        if slot is not None:
            self._slot_free_ev[slot] = torch.cuda.current_stream().record_event()
            if self._ring_resident_block[slot] == block_idx:
                self._ring_resident_block[slot] = None
        self._h2d_done_ev.pop(block_idx, None)
        self._h2d_waited.discard(block_idx)
        self._d2h_done_ev.pop(block_idx, None)
        self._records.pop(block_idx, None)
        self._cur_off.pop(block_idx, None)
        self._block_total.pop(block_idx, None)

    def reset_step_state(self):
        """Clear any pending step state safely (e.g., before previews or after aborted backward)."""
        self.d2h_stream.synchronize()
        self.h2d_stream.synchronize()
        self._d2h_done_ev.clear()
        self._h2d_done_ev.clear()
        self._h2d_waited.clear()
        self._h2d_slot.clear()
        self._records.clear()
        self._cur_off.clear()
        self._block_total.clear()
        self._slot_free_ev = [None, None]
        self._slot_d2h_ev = [None, None]
        self._ring_resident_block = [None, None]

    def release(self):
        self.reset_step_state()
        self._cpu_pools.clear()
        self._gpu_ring = [None, None]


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
        mg, mu = _run_pruned_postnorm_gate_up(self.block, x_mid, postscale, postshift)
        mlp_out = _run_pruned_swiglu_down(self.block.mlp.down, mg, mu)
        return x_mid + postgate * mlp_out


class _PrunedFullBlock(nn.Module):
    """Full SingleStreamBlock with pruned SwiGLU (omits ~102 MiB `act` and ~41 MiB `h`)."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, vec, freqs, attn_params):
        prescale, preshift, pregate, postscale, postshift, postgate = self.block.mod(vec)
        x = x + pregate * self.block.attn(fused_rmsnorm_mod(x, self.block.prenorm, prescale, preshift), freqs, attn_params)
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
        else:
            raise ValueError(f"Unsupported HybridSingleStreamBlock mode: {mode!r}")

    def forward(self, x, vec, freqs, attn_params):
        if self.mode == "full_gpu":
            return self._full(x, vec, freqs, attn_params)

        prescale, preshift, pregate, postscale, postshift, postgate = self.block.mod(vec)
        if self.training and torch.is_grad_enabled():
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
    spec: Optional[str] = None,
) -> Optional[HybridPlan]:
    """Apply Krea 2 decoupled activation management (ring-safe Linears + optional SwiGLU
    full-duplex PCIe offload + optional uncheckpointed tail blocks in VRAM) in place on ``dit.blocks``.

    Must run AFTER ``enable_block_swap`` and ``FamilyLoRA`` (and takes over block compilation when
    ``compiled=True`` so blocks are compiled once in their final wrapped form).
    Returns the ``HybridPlan`` applied, or ``None`` if skipped/inactive.
    """
    spec = (
        resolve_act_offload_spec(
            swiglu_act_offload=swiglu_act_offload,
            unckpt_tail_blocks=unckpt_tail_blocks,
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

    # 2. Build SwiGLUActivationOffloader for the offloaded prefix blocks.
    offload_indices = [i for i in range(n_blocks) if plan.mode_for(i) == "swiglu_offload"]
    act_offloader: Optional[SwiGLUActivationOffloader] = None
    if offload_indices:
        # Collect parameter/buffer data_ptrs that must never be offloaded (LoRA weights, norms, etc.).
        skip_ptrs = {p.data_ptr() for p in dit.parameters() if p.is_cuda}
        skip_ptrs |= {b.data_ptr() for b in dit.buffers() if b.is_cuda}
        if offloader.ring_flat is not None:
            skip_ptrs |= {f.data_ptr() for f in offloader.ring_flat}
        _, swiglu_b = estimate_block_act_bytes(max_seq_len, batch_size, cfg.features, mlp_dim)
        h2d_stream = getattr(offloader.copier, "copy_stream", None)
        act_offloader = SwiGLUActivationOffloader(
            device,
            offload_indices,
            h2d_stream=h2d_stream,
            initial_block_bytes=swiglu_b,
            skip_ptrs=skip_ptrs,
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
        recomp_hook = (lambda _o=offloader, _i=i: _ensure_block_resident(_o, _i)) if offloader.is_stream[i] else None
        if mode in ("full_gpu", "swiglu_offload"):
            dit.blocks[i] = HybridSingleStreamBlock(
                raw_block,
                i,
                mode,
                compiled=compiled,
                fullgraph=fullgraph,
                act_offloader=act_offloader if mode == "swiglu_offload" else None,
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
        for i, block in enumerate(dit.blocks):
            prev_is_off = (i - 1) in act_offloader.offload_blocks
            curr_is_off = i in act_offloader.offload_blocks
            if prev_is_off:
                def _act_pre(_m, _go, _ao=act_offloader, _prev=i - 1):
                    _ao.prefetch_block(_prev)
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
    logger.info(
        "[act-offload] ON (%s; %d base Linears ring-safe, compiled=%s, max_L=%d)",
        plan.reason, patched, compiled, max_seq_len,
    )
    return plan
