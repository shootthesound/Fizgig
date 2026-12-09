# Copyright Ideogram, Inc. Licensed under the Apache License, Version 2.0 (see LICENSE in this folder).
# Ported from the Ideogram 4.6 dev reference code (src/ideogram4/modeling_ideogram4_6.py). Fizgig's changes:
# the packed sequence is built from its parts here (each projection runs on its own tokens only, summed in the
# reference's order), an optional key mask in place of segment ids, block swap, gradient checkpointing, the INT8
# attention kernel for renders, the trigger-attention probe, and loaders for the ComfyUI single file (bf16 or int8
# ConvRot) and the diffusers shards.
"""Ideogram 4.6 dev transformer: a single-stream DiT over [text | references | image] tokens.

Time runs as in the reference: t = 0 is pure noise, t = 1 the clean picture; the output is the velocity
x0 - noise. The Fizgig driver flips t to Fizgig's convention (0 = clean) at its edges.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fizgig.training import attn_probe

# reference constants.py
IMAGE_POSITION_OFFSET = 65536
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


@dataclass
class Ideogram46Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adanln_dim: int = 512
    in_channels: int = 128              # 32 VAE channels x 2x2 patch
    ref_in_channels: int = 512          # 32 VAE channels x 4x4 reference patch
    llm_features_dim: int = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)
    rope_theta: int = 5_000_000
    mrope_section: tuple = (24, 20, 20)
    norm_eps: float = 1e-5


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class MRoPE(nn.Module):
    def __init__(self, head_dim, base, mrope_section):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = tuple(mrope_section)

    @torch.no_grad()
    def forward(self, position_ids):
        """position_ids (B, L, 3) -> cos, sin (B, L, head_dim) in float32 (the table must stay float32: image
        positions start at 65536, and a bf16 table gives them wrong angles - the reference's own note)."""
        b = position_ids.shape[0]
        pos = position_ids.permute(2, 0, 1).float()
        inv = self.inv_freq.float()[None, None, :, None].expand(3, b, -1, 1)
        freqs = (inv @ pos.unsqueeze(2)).transpose(2, 3)          # (3, B, L, head_dim/2)
        ft = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            idx = torch.arange(offset, self.mrope_section[axis] * 3, 3, device=ft.device)
            ft[..., idx] = freqs[axis][..., idx]
        emb = torch.cat((ft, ft), dim=-1)
        return emb.cos(), emb.sin()


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def _sdpa(q, k, v, mask):
    """[B, H, L, D]; mask None (every key) or a bool/float key mask broadcastable to [B, 1, 1, L]. Workbench
    renders take the INT8 kernel where nothing is masked (fizgig/modules/int8_attention)."""
    from fizgig.modules import int8_attention as _i8a
    out = _i8a.attend(q, k, v, mask)
    if out is None:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, eps=1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps=eps)
        self.norm_k = RMSNorm(self.head_dim, eps=eps)
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, cos, sin, key_mask):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q, k = self.norm_q(q).transpose(1, 2), self.norm_k(k).transpose(1, 2)
        v = v.transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q, k = q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s
        if attn_probe._ACTIVE is not None:
            attn_probe.see(q, k, key_mask)
        out = _sdpa(q, k, v, key_mask)
        return self.o(out.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_heads, norm_eps, adanln_dim):
        super().__init__()
        self.attention = Attention(hidden_size, num_heads, eps=1e-5)
        self.feed_forward = MLP(hidden_size, intermediate_size)
        self.attention_norm1 = RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(hidden_size, eps=norm_eps)
        self.adaln_modulation = nn.Linear(adanln_dim, 4 * hidden_size, bias=True)

    def forward(self, x, cos, sin, adaln_input, key_mask=None):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln_input).chunk(4, dim=-1)
        gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        a = self.attention(self.attention_norm1(x) * scale_msa, cos, sin, key_mask)
        x = x + gate_msa * self.attention_norm2(a)
        return x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))


def _sinusoidal(t, dim, scale=1e4):
    t = t.float()
    half = dim // 2
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -(math.log(scale) / (half - 1)))
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


class EmbedScalar(nn.Module):
    def __init__(self, dim, input_range):
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        scaled = 1e4 * (x.float() - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal(scaled, self.dim).to(x.dtype)     # x arrives in the model's dtype (forward)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, adanln_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

    def forward(self, x, c):
        return self.linear(self.norm_final(x) * (1.0 + self.adaln_modulation(F.silu(c))))


def image_positions(gh, gw, device=None):
    """(gh*gw, 3) (t, h, w) MRoPE positions of the output picture's tokens (reference _build_inputs)."""
    h = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
    w = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
    return torch.stack([torch.zeros_like(h), h, w], dim=1) + IMAGE_POSITION_OFFSET


def reference_positions(grids, start, device=None):
    """Positions of the reference tokens: Qwen-VL MRoPE over [vision_start, image] per reference, the first one
    landing on `start` (the caption's token count) - reference _reference_position_ids."""
    blocks, nxt = [], 0
    for gh, gw in grids:
        off = nxt + 1
        h = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
        w = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], dim=1) + off)
        nxt = off + max(gh, gw)
    p = torch.cat(blocks, dim=0)
    return p - int(p.min()) + start


class Ideogram46DiT(nn.Module):
    def __init__(self, config: Ideogram46Config | None = None):
        super().__init__()
        c = self.config = config or Ideogram46Config()
        self.input_proj = nn.Linear(c.in_channels, c.emb_dim, bias=True)
        self.ref_latent_proj = nn.Linear(c.ref_in_channels, c.emb_dim, bias=True)
        self.llm_cond_norm = RMSNorm(c.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = nn.Linear(c.llm_features_dim, c.emb_dim, bias=True)
        self.t_embedding = EmbedScalar(c.emb_dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(c.emb_dim, c.adanln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, c.emb_dim)
        self.reference_latent_indicator = nn.Embedding(2, c.emb_dim)
        self.rotary_emb = MRoPE(c.emb_dim // c.num_heads, c.rope_theta, c.mrope_section)
        self.layers = nn.ModuleList([TransformerBlock(c.emb_dim, c.intermediate_size, c.num_heads, c.norm_eps,
                                                      c.adanln_dim) for _ in range(c.num_layers)])
        self.final_layer = FinalLayer(c.emb_dim, c.in_channels, c.adanln_dim)
        self.gradient_checkpointing = False
        self.blocks_to_swap = 0
        self.offloader = None

    def enable_gradient_checkpointing(self, on=True):
        self.gradient_checkpointing = on

    # ---- block swap (the shared offloader, as Qwen Image 2.1 uses it) ---------------------------------------------
    def enable_block_swap(self, num_blocks, device, supports_backward=True):
        from fizgig.modules.offloading import ModelOffloader
        if self.offloader is not None:
            self.offloader.remove_hooks()
        n = len(self.layers)
        if not 0 < num_blocks <= n - 2:
            raise ValueError(f"block swap: 1..{n - 2} blocks, got {num_blocks}")
        self.blocks_to_swap = num_blocks
        self.offloader = ModelOffloader("ideogram46", list(self.layers), n, num_blocks, supports_backward,
                                        torch.device(device))

    def move_to_device_except_swap_blocks(self, device):
        layers = self.layers
        self.layers = nn.ModuleList()
        try:
            self.to(device)
        finally:
            self.layers = layers
        self.prepare_block_swap_before_forward()

    def prepare_block_swap_before_forward(self):
        if self.blocks_to_swap:
            self.offloader.prepare_block_devices_before_forward(list(self.layers))

    def disable_block_swap(self):
        if self.offloader is not None:
            self.offloader.remove_hooks()
        self.offloader = None
        self.blocks_to_swap = 0

    def switch_block_swap_for_inference(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    # ---- forward -----------------------------------------------------------------------------------------------
    def forward(self, x, llm, t, gh, gw, refs=None, ref_grids=(), text_valid=None, token_keep=None):
        """x (B, N, 128) noisy picture tokens (N = gh*gw, row-major); llm (B, L, 53248) the caption's features;
        t (B,) reference time (0 noise, 1 clean); refs (B, R, 512) reference tokens with their (gh, gw) grids, or
        None; text_valid (B, L) bool or float key weights (padded captions: False / 0 at the padding - those keys
        are never attended, so a padded caption renders as the unpadded one) or None.
        token_keep (training, one picture): a LongTensor of picture token indices to run; the rest are left out,
        each kept token at its own position. Returns (B, N or len(token_keep), 128) velocity in float32."""
        dt = self.llm_cond_norm.weight.dtype       # a parameter no LoRA or quantisation ever wraps
        b, n = x.shape[:2]
        L = llm.shape[1]
        dev = x.device
        e_img, e_ref = self.embed_image_indicator.weight, self.reference_latent_indicator.weight

        # per-type projections, summed in the reference's order (x + llm + ref, then the two indicator embeddings)
        txt = self.llm_cond_proj(self.llm_cond_norm(llm.to(dt))) + e_img[0] + e_ref[0]
        img = self.input_proj(x.to(dt)) + e_img[1] + e_ref[0]
        parts = [txt]
        pos = [torch.arange(L, device=dev).view(-1, 1).expand(L, 3)]
        R = 0
        if refs is not None and refs.shape[1]:
            R = refs.shape[1]
            parts.append(self.ref_latent_proj(refs.to(dt)) + e_img[0] + e_ref[1])
            pos.append(reference_positions(ref_grids, L, dev))
        ip = image_positions(gh, gw, dev)
        if token_keep is not None:
            keep = token_keep.to(dev)
            img, ip = img[:, keep], ip[keep]
        parts.append(img)
        pos.append(ip)
        h = torch.cat(parts, dim=1)
        position_ids = torch.cat(pos, dim=0)[None].expand(b, -1, -1)
        total = h.shape[1]

        key_mask = None
        if text_valid is not None:
            tv = text_valid.to(dev)
            if tv.dtype == torch.bool:
                if not bool(tv.all()):
                    km = torch.ones(b, total, dtype=torch.bool, device=dev)
                    km[:, :L] = tv
                    key_mask = km[:, None, None, :]
            else:                               # soft key weights (prompt travel): bias log(w)
                w = torch.ones(b, total, dtype=torch.float32, device=dev)
                w[:, :L] = tv.float()
                if not bool((w == 1).all()):
                    key_mask = torch.log(w).to(dt)[:, None, None, :]

        if attn_probe._ACTIVE is not None:
            # the picture's rows, the text from key 0; padded keys are excluded by key_mask in see()
            attn_probe.layout((L + R, total), 0, total)

        t_cond = self.t_embedding(t.to(dt))
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        cos, sin = self.rotary_emb(position_ids)
        cos, sin = cos.to(h.dtype), sin.to(h.dtype)

        layers = list(self.layers) if self.blocks_to_swap else None
        for i, layer in enumerate(self.layers):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(i)
            if getattr(layer, "_handles_checkpointing", False):
                h = layer(h, cos, sin, adaln_input, key_mask)
            elif torch.is_grad_enabled() and self.gradient_checkpointing:
                h = checkpoint(layer, h, cos, sin, adaln_input, key_mask, use_reentrant=False)
            else:
                h = layer(h, cos, sin, adaln_input, key_mask)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(layers, i)
        out = self.final_layer(h[:, L + R:], adaln_input)
        return out.float()


# ---- weights ---------------------------------------------------------------------------------------------------
def fuse_diffusers_keys(sd: dict) -> dict:
    """diffusers' split attention (to_q / to_k / to_v, to_out.0) -> this model's fused qkv / o (row order q; k; v),
    the reference's _fuse_diffusers_attention_keys. A ComfyUI / fused file passes through."""
    if not any(k.endswith(".attention.to_q.weight") for k in sd):
        return sd
    out, split = {}, {}
    for k, v in sd.items():
        for part in ("to_q", "to_k", "to_v"):
            suf = f".attention.{part}.weight"
            if k.endswith(suf):
                split.setdefault(k[: -len(suf)], {})[part] = v
                break
        else:
            out[k[: -len(".to_out.0.weight")] + ".o.weight" if k.endswith(".attention.to_out.0.weight") else k] = v
    for base, p in split.items():
        out[base + ".attention.qkv.weight"] = torch.cat([p["to_q"], p["to_k"], p["to_v"]], dim=0)
    return out


def is_convrot(path) -> bool:
    import os
    if not (isinstance(path, str) and os.path.isfile(path) and path.endswith(".safetensors")):
        return False
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return any(k.endswith(".comfy_quant") for k in f.keys())


def _files(path):
    import glob
    import os
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(glob.escape(path), "*.safetensors")))
    if path.endswith(".json"):
        return sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(path)), "*.safetensors")))
    return [path]


def load_ideogram46_dit(path, device="cuda", dtype=torch.bfloat16, keep_convrot=True) -> Ideogram46DiT:
    """The ComfyUI single file (bf16, or int8 ConvRot kept as ConvRotInt8Linear / decoded with keep_convrot=False),
    or the diffusers shards (a folder or its index.json). Strict key match."""
    from safetensors.torch import load_file

    from fizgig.minimax.convrot import ConvRotInt8Linear, dequantize_int8_convrot, parse_comfy_quant
    sd = {}
    for f in _files(path):
        sd.update(load_file(f, device="cpu"))
    sd = {(k[len("diffusion_model."):] if k.startswith("diffusion_model.") else k): v for k, v in sd.items()
          if not k.endswith(".comfy_attention.config")}
    rot = {}
    for k in [k for k in sd if k.endswith(".comfy_quant")]:
        base = k[: -len(".comfy_quant")]
        conf = parse_comfy_quant(sd.pop(k))
        if conf.get("format") != "int8_tensorwise":
            raise ValueError(f"{base}: unsupported comfy quant format {conf.get('format')!r}")
        r = int(conf.get("convrot_groupsize", 256)) if conf.get("convrot") else 1
        rot[base] = (sd.pop(base + ".weight"), sd.pop(base + ".weight_scale").float().reshape(-1, 1), r)
    sd = fuse_diffusers_keys(sd)
    sd = {k: v.to(dtype) for k, v in sd.items()}
    if rot and not keep_convrot:
        for name, (q, sc, r) in rot.items():
            sd[name + ".weight"] = dequantize_int8_convrot(q, sc, {"format": "int8_tensorwise", "convrot": r > 1,
                                                                  "convrot_groupsize": r}, out_dtype=dtype)
        rot = {}
    with torch.device("meta"):
        model = Ideogram46DiT()
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    for name, (q, sc, r) in rot.items():
        parent, attr = name.rsplit(".", 1)
        old = model.get_submodule(name)
        with torch.device("meta"):
            lin = ConvRotInt8Linear(old.in_features, old.out_features, bias=old.bias is not None, rot=r,
                                    compute_dtype=dtype)
        lin.qdata, lin.wscale = q.contiguous(), sc.contiguous()
        if old.bias is not None:
            lin.bias = nn.Parameter(sd[name + ".bias"], requires_grad=False)
        setattr(model.get_submodule(parent), attr, lin)
    missing = [k for k in missing if k.rsplit(".", 1)[0] not in rot]
    if missing or unexpected:
        raise ValueError(f"Ideogram 4.6 DiT keys mismatch: missing {missing[:8]} ({len(missing)}), "
                         f"unexpected {unexpected[:8]} ({len(unexpected)})")
    c = model.config
    model.rotary_emb = MRoPE(c.emb_dim // c.num_heads, c.rope_theta, c.mrope_section)    # float32, off meta
    return model.to(device)
