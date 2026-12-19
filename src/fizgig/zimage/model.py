# Adapted from the Z-Image reference implementation (https://github.com/Tongyi-MAI/Z-Image, src/zimage/transformer.py),
# Copyright 2025 Alibaba Z-Image Team, licensed under the Apache License, Version 2.0.
# Changes for Fizgig: constants inlined, PyTorch SDPA instead of the backend dispatcher, gradient checkpointing on the
# blocks, a loader for ComfyUI's single file (fused qkv split back into to_q / to_k / to_v).
"""Z-Image's S3-DiT: a 6B single-stream transformer (30 layers, width 3840, 30 heads of 128) with two image-only
"noise refiner" blocks and two text-only "context refiner" blocks before the joint stack; image tokens then caption
tokens; 3-axis RoPE (32 / 48 / 48, theta 256); AdaLN from the timestep only (scale and tanh gate, no shift).

Flow convention (the reference pipeline): x_sigma = (1 - sigma) x0 + sigma noise; the model is called at t = 1 - sigma
and returns x0 - noise (the negated velocity).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from fizgig.modules.int8_attention import attend
from fizgig.training import attn_probe


ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32
ROPE_THETA = 256.0
ROPE_AXES_DIMS = (32, 48, 48)
ROPE_AXES_LENS = (1536, 512, 512)
FREQUENCY_EMBEDDING_SIZE = 256
MAX_PERIOD = 10000


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size=None, frequency_embedding_size=FREQUENCY_EMBEDDING_SIZE):
        super().__init__()
        mid_size = mid_size or out_size
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, mid_size, bias=True), nn.SiLU(),
                                 nn.Linear(mid_size, out_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=MAX_PERIOD):
        with torch.amp.autocast("cuda", enabled=False):
            half = dim // 2
            freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
            args = t[:, None].float() * freqs[None]
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
            return emb

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        first = self.mlp[0]                   # a LoRA on it wraps the Linear (LoRALinear keeps it as .base)
        return self.mlp(t_freq.to(getattr(first, "base", first).weight.dtype))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def apply_rotary_emb(x_in, freqs_cis):
    with torch.amp.autocast("cuda", enabled=False):
        x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
        return torch.view_as_real(x * freqs_cis.unsqueeze(2)).flatten(3).type_as(x_in)


def _mask_or_none(mask):
    """None when every token is real (one item, or equal lengths): the attention then needs no mask."""
    return None if bool(mask.all()) else mask


_MASKED_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _pad_len(n):
    return n + (-n) % SEQ_MULTI_OF


def _travel_layout(weights):
    """A prompt-travel caption's weights (L,) - 1 on the tokens both waypoints have, the blend weight b on the tail only
    the longer one has, 0 after - laid out as the reference lays out a caption: real tokens, then cap_pad_token to the
    next multiple of 32. Each row is part real token, part pad token (`mix`, the pad share) at a key weight (`key`),
    and the image starts `shift` positions after the shorter prompt's padded end. At b = 1 or 0 (the waypoints
    themselves) this is exactly that prompt's own layout."""
    w = weights.float().cpu()
    n_lo, n_hi = int((w > 1 - 1e-6).sum()), int((w > 1e-6).sum())
    b = float(w[n_lo]) if n_hi > n_lo else 1.0
    p_lo, p_hi = _pad_len(n_lo), _pad_len(n_hi)
    rows = max(p_lo, p_hi)
    i = torch.arange(rows, dtype=torch.float32)
    real = torch.where(i < n_lo, torch.ones_like(i), torch.where(i < n_hi, torch.full_like(i, b), torch.zeros_like(i)))
    pad = torch.where(i < n_lo, torch.zeros_like(i),
                      b * ((i >= n_hi) & (i < p_hi)).float() + (1 - b) * (i < p_lo).float())
    key = real + pad
    return n_hi, rows, pad / key.clamp_min(1e-12), key, p_lo, b * (p_hi - p_lo)


class ZImageAttention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, qk_norm=True, eps=1e-5):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = dim // n_heads
        self.to_q = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.to_k = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.to_v = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(n_heads * self.head_dim, dim, bias=False)])
        self.norm_q = RMSNorm(self.head_dim, eps=eps) if qk_norm else None
        self.norm_k = RMSNorm(self.head_dim, eps=eps) if qk_norm else None

    def forward(self, hidden_states, attention_mask=None, freqs_cis=None):
        q = self.to_q(hidden_states).unflatten(-1, (self.n_heads, -1))
        k = self.to_k(hidden_states).unflatten(-1, (self.n_kv_heads, -1))
        v = self.to_v(hidden_states).unflatten(-1, (self.n_kv_heads, -1))
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)
        if freqs_cis is not None:
            q, k = apply_rotary_emb(q, freqs_cis), apply_rotary_emb(k, freqs_cis)
        if attn_probe._ACTIVE is not None:      # training maps: the trigger word's attention (training/attn_probe.py)
            attn_probe.see(q.transpose(1, 2), k.transpose(1, 2), attention_mask)
        dtype = q.dtype
        # (B, S) True = attend -> SDPA's boolean mask; None when nothing is padded (decided in the model's forward,
        # outside the compiled layers)
        # a float mask is an additive key bias (log weight): prompt travel's fractional caption tokens
        mask = attention_mask[:, None, None, :] if attention_mask is not None else None
        if mask is not None and mask.dtype != torch.bool:
            mask = mask.to(q.dtype)
        q, k, v = q.transpose(1, 2), k.to(dtype).transpose(1, 2), v.transpose(1, 2)
        out = attend(q, k, v) if mask is None else None       # workbench renders: INT8 attention when switched on
        if out is None and mask is not None:
            # a batch's padded captions: PyTorch's default choice falls back to its memory-efficient kernel with a mask,
            # and cuDNN takes one at almost no cost (#221, measured on MOSS-Image); a preference, falling back down the list
            with sdpa_kernel(_MASKED_BACKENDS, set_priority=True):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        elif out is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.to_out[0](out.transpose(1, 2).flatten(2, 3).to(dtype))


class ZImageTransformerBlock(nn.Module):
    def __init__(self, layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=True):
        super().__init__()
        self.dim, self.layer_id, self.modulation = dim, layer_id, modulation
        self.attention = ZImageAttention(dim, n_heads, n_kv_heads, qk_norm, norm_eps)
        self.feed_forward = FeedForward(dim=dim, hidden_dim=int(dim / 3 * 8))
        self.attention_norm1 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps)
        self.attention_norm2 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps)
        if modulation:
            self.adaLN_modulation = nn.ModuleList([nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True)])

    def forward(self, x, attn_mask, freqs_cis, adaln_input=None):
        if self.modulation:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation[0](adaln_input).unsqueeze(1).chunk(4, dim=2)
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
            attn_out = self.attention(self.attention_norm1(x) * scale_msa, attention_mask=attn_mask, freqs_cis=freqs_cis)
            x = x + gate_msa * self.attention_norm2(attn_out)
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        else:
            attn_out = self.attention(self.attention_norm1(x), attention_mask=attn_mask, freqs_cis=freqs_cis)
            x = x + self.attention_norm2(attn_out)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(min(hidden_size, ADALN_EMBED_DIM), hidden_size,
                                                                   bias=True))

    def forward(self, x, c):
        return self.linear(self.norm_final(x) * (1.0 + self.adaLN_modulation(c)).unsqueeze(1))


class RopeEmbedder:
    def __init__(self, theta=ROPE_THETA, axes_dims=ROPE_AXES_DIMS, axes_lens=ROPE_AXES_LENS):
        self.theta, self.axes_dims, self.axes_lens = theta, list(axes_dims), list(axes_lens)
        self.freqs_cis = None

    @staticmethod
    def precompute_freqs_cis(dim, end, theta=ROPE_THETA):
        out = []
        for d, e in zip(dim, end):
            freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
            freqs = torch.outer(torch.arange(e, dtype=torch.float64), freqs).float()
            out.append(torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64))
        return out

    def __call__(self, ids):
        if self.freqs_cis is None or self.freqs_cis[0].device != ids.device:
            self.freqs_cis = [f.to(ids.device) for f in self.precompute_freqs_cis(self.axes_dims, self.axes_lens,
                                                                                  self.theta)]
        return torch.cat([self.freqs_cis[i][ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)


class ZImageTransformer2DModel(nn.Module):
    def __init__(self, all_patch_size=(2,), all_f_patch_size=(1,), in_channels=16, dim=3840, n_layers=30,
                 n_refiner_layers=2, n_heads=30, n_kv_heads=30, norm_eps=1e-5, qk_norm=True, cap_feat_dim=2560,
                 rope_theta=ROPE_THETA, t_scale=1000.0, axes_dims=ROPE_AXES_DIMS, axes_lens=ROPE_AXES_LENS):
        super().__init__()
        self.in_channels = self.out_channels = in_channels
        self.all_patch_size, self.all_f_patch_size = all_patch_size, all_f_patch_size
        self.dim, self.n_heads, self.t_scale = dim, n_heads, t_scale
        self.all_x_embedder = nn.ModuleDict({
            f"{p}-{f}": nn.Linear(f * p * p * in_channels, dim, bias=True) for p, f in zip(all_patch_size, all_f_patch_size)})
        self.all_final_layer = nn.ModuleDict({
            f"{p}-{f}": FinalLayer(dim, p * p * f * in_channels) for p, f in zip(all_patch_size, all_f_patch_size)})
        self.noise_refiner = nn.ModuleList([ZImageTransformerBlock(1000 + i, dim, n_heads, n_kv_heads, norm_eps, qk_norm,
                                                                   modulation=True) for i in range(n_refiner_layers)])
        self.context_refiner = nn.ModuleList([ZImageTransformerBlock(i, dim, n_heads, n_kv_heads, norm_eps, qk_norm,
                                                                     modulation=False) for i in range(n_refiner_layers)])
        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), mid_size=1024)
        self.cap_embedder = nn.Sequential(RMSNorm(cap_feat_dim, eps=norm_eps), nn.Linear(cap_feat_dim, dim, bias=True))
        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.layers = nn.ModuleList([ZImageTransformerBlock(i, dim, n_heads, n_kv_heads, norm_eps, qk_norm)
                                     for i in range(n_layers)])
        assert dim // n_heads == sum(axes_dims)
        self.rope_embedder = RopeEmbedder(theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens)
        self.gradient_checkpointing = False
        self.blocks_to_swap = 0
        self.offloader = None

    def _run(self, layer, *args):
        if getattr(layer, "_handles_checkpointing", False):     # compiled: the wrapper checkpoints itself
            return layer(*args)
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    @staticmethod
    def _key_bias(travel, offsets, cap_lens, mask, length):
        """(B, S) additive key bias: the log of each caption token's travel weight (at `offset` in the sequence),
        -inf on padding; None when every weight is 1 and nothing is padded (the plain path)."""
        dev = next(tr[1].device for tr in travel if tr is not None)
        bias = torch.zeros(len(travel), length, device=dev)
        if mask is not None:
            bias = bias.masked_fill(~mask, float("-inf"))
        for i, (tr, off, n) in enumerate(zip(travel, offsets, cap_lens)):
            if tr is not None:
                bias[i, off:off + n] = bias[i, off:off + n] + tr[1].log()
        return bias if bool(bias.ne(0).any()) else None

    def _shift_frame(self, freqs, shift, n_real):
        """Turn the first n_real tokens' frame-axis rotation `shift` positions further (fractional allowed)."""
        d0 = self.rope_embedder.axes_dims[0] // 2
        inv = 1.0 / (self.rope_embedder.theta ** (torch.arange(0, 2 * d0, 2, dtype=torch.float64,
                                                               device=freqs.device) / (2 * d0)))
        rot = torch.polar(torch.ones_like(inv), inv * float(shift)).to(freqs.dtype)
        out = freqs.clone()
        out[:n_real, :d0] = out[:n_real, :d0] * rot
        return out

    # ---- block swap over the 30 main layers (Fizgig's shared offloader, as Qwen 2.1 uses it) ---------------------
    def enable_block_swap(self, num_blocks, device, supports_backward=True):
        from fizgig.modules.offloading import ModelOffloader
        if self.offloader is not None:
            self.offloader.remove_hooks()       # stale backward hooks double-swap blocks ("mat2 is on cpu")
        n = len(self.layers)
        if not 0 < num_blocks <= n - 2:
            raise ValueError(f"block swap: 1..{n - 2} blocks, got {num_blocks}")
        self.blocks_to_swap = num_blocks
        self.offloader = ModelOffloader("zimage", list(self.layers), n, num_blocks, supports_backward,
                                        torch.device(device))

    def disable_block_swap(self):
        if self.offloader is not None:
            self.offloader.remove_hooks()
        self.offloader = None
        self.blocks_to_swap = 0

    def move_to_device_except_swap_blocks(self, device):
        """Everything to `device` except the swapped layers' weights (the model is assumed to be on CPU)."""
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

    def switch_block_swap_for_inference(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self):
        if self.blocks_to_swap:
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        start = start or tuple(0 for _ in size)
        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        return torch.stack(torch.meshgrid(axes, indexing="ij"), dim=-1)

    def unpatchify(self, x, size, patch_size, f_patch_size):
        pH = pW = patch_size
        pF = f_patch_size
        for i in range(len(x)):
            Fr, H, W = size[i]
            n = (Fr // pF) * (H // pH) * (W // pW)
            x[i] = (x[i][:n].view(Fr // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                    .permute(6, 0, 3, 1, 4, 2, 5).reshape(self.out_channels, Fr, H, W))
        return x

    def patchify_and_embed(self, all_image, all_cap_feats, patch_size, f_patch_size, all_cap_weights=None):
        pH = pW = patch_size
        pF = f_patch_size
        device = all_image[0].device
        img_out, img_size, img_pos, img_pad, cap_pos, cap_pad, cap_out = [], [], [], [], [], [], []
        travel = []                                       # per item: None, or (pad share, key weight, shift, start)
        for k, (image, cap_feat) in enumerate(zip(all_image, all_cap_feats)):
            w = all_cap_weights[k] if all_cap_weights is not None else None
            if w is None:
                cl = len(cap_feat)
                cp = (-cl) % SEQ_MULTI_OF
                cap_pad.append(torch.cat([torch.zeros(cl, dtype=torch.bool, device=device),
                                          torch.ones(cp, dtype=torch.bool, device=device)]))
                travel.append(None)
            else:
                n_hi, rows, mix, key, p_lo, shift = _travel_layout(w)
                cap_feat = cap_feat[:max(n_hi, 1)]
                cl, cp = len(cap_feat), rows - len(cap_feat)
                cap_pad.append(torch.zeros(rows, dtype=torch.bool, device=device))
                travel.append((mix.to(device), key.to(device), shift, p_lo))
            cap_pos.append(self.create_coordinate_grid((cl + cp, 1, 1), (1, 0, 0), device).flatten(0, 2))
            cap_out.append(torch.cat([cap_feat, cap_feat[-1:].repeat(cp, 1)]) if cp else cap_feat)
            C, Fr, H, W = image.size()
            img_size.append((Fr, H, W))
            Ft, Ht, Wt = Fr // pF, H // pH, W // pW
            image = image.view(C, Ft, pF, Ht, pH, Wt, pW).permute(1, 3, 5, 2, 4, 6, 0).reshape(Ft * Ht * Wt, pF * pH * pW * C)
            il = len(image)
            ip = (-il) % SEQ_MULTI_OF
            start = cl + cp if travel[-1] is None else travel[-1][3]
            pos = self.create_coordinate_grid((Ft, Ht, Wt), (start + 1, 0, 0), device).flatten(0, 2)
            if ip:
                pos = torch.cat([pos, self.create_coordinate_grid((1, 1, 1), (0, 0, 0), device).flatten(0, 2).repeat(ip, 1)])
            img_pos.append(pos)
            img_pad.append(torch.cat([torch.zeros(il, dtype=torch.bool, device=device),
                                      torch.ones(ip, dtype=torch.bool, device=device)]))
            img_out.append(torch.cat([image, image[-1:].repeat(ip, 1)]) if ip else image)
        return img_out, cap_out, img_size, img_pos, cap_pos, img_pad, cap_pad, travel

    def forward(self, x, t, cap_feats, patch_size=2, f_patch_size=1, cap_weights=None, token_keep=None):
        """x: list of latents (C, F, H, W); t: (B,) at 1 - sigma; cap_feats: list of (L, 2560); cap_weights: None, or
        per item None / (L,) prompt-travel token weights (see _travel_layout). -> list of (C, F, H, W), the model's
        x0 - noise.

        token_keep (training, one picture; Background kept, families/thinning.py): a LongTensor of the picture's
        patch-token indices (row-major over the patch grid) to run; the others are left out from the start (the noise
        refiner too), each kept token with its own position. Returns those tokens' rows, (len(token_keep),
        patch * patch * C) in patchify_and_embed's layout."""
        bsz = len(x)
        device = x[0].device
        adaln = self.t_embedder(t * self.t_scale)
        x, cap_feats, x_size, x_pos, cap_pos, x_pad, cap_pad, travel = self.patchify_and_embed(
            x, cap_feats, patch_size, f_patch_size, cap_weights)
        if token_keep is not None:
            if bsz != 1 or travel[0] is not None:
                raise ValueError("token_keep is for one picture with a plain caption")
            keep = token_keep.to(device)
            real = int((~x_pad[0]).sum())                  # the picture's tokens, before its pad to a multiple of 32
            img, pos = x[0][:real][keep], x_pos[0][:real][keep]
            ip = (-len(img)) % SEQ_MULTI_OF
            if ip:
                img = torch.cat([img, img[-1:].repeat(ip, 1)])
                pos = torch.cat([pos, self.create_coordinate_grid((1, 1, 1), (0, 0, 0), device).flatten(0, 2)
                                 .repeat(ip, 1)])
            x, x_pos = [img], [pos]
            x_pad = [torch.cat([torch.zeros(len(keep), dtype=torch.bool, device=device),
                                torch.ones(ip, dtype=torch.bool, device=device)])]
        travelling = any(tr is not None for tr in travel)
        x_lens = [len(a) for a in x]
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](torch.cat(x))
        adaln = adaln.type_as(x)
        x = torch.where(torch.cat(x_pad)[:, None], self.x_pad_token.to(x), x)
        x = list(x.split(x_lens))
        x_freqs = list(self.rope_embedder(torch.cat(x_pos)).split([len(a) for a in x_pos]))
        for i, tr in enumerate(travel):                   # a blend's image sits a fraction further along the frame axis
            if tr is not None and tr[2]:
                x_freqs[i] = self._shift_frame(x_freqs[i], tr[2], len(x_freqs[i]) - int(x_pad[i].sum()))
        x = pad_sequence(x, batch_first=True)
        x_freqs = pad_sequence(x_freqs, batch_first=True)[:, :x.shape[1]]
        x_mask = torch.zeros((bsz, max(x_lens)), dtype=torch.bool, device=device)
        for i, n in enumerate(x_lens):
            x_mask[i, :n] = True
        x_mask = _mask_or_none(x_mask)
        for layer in self.noise_refiner:
            x = self._run(layer, x, x_mask, x_freqs, adaln)

        cap_lens = [len(a) for a in cap_feats]
        c = self.cap_embedder(torch.cat(cap_feats))
        c = torch.where(torch.cat(cap_pad)[:, None], self.cap_pad_token.to(c), c)
        if travelling:
            mix = torch.cat([tr[0] if tr is not None else torch.zeros(n, device=device)
                             for tr, n in zip(travel, cap_lens)])[:, None].to(c.dtype)
            c = c * (1 - mix) + self.cap_pad_token.to(c) * mix
        c = list(c.split(cap_lens))
        c_freqs = list(self.rope_embedder(torch.cat(cap_pos)).split([len(a) for a in cap_pos]))
        c = pad_sequence(c, batch_first=True)
        c_freqs = pad_sequence(c_freqs, batch_first=True)[:, :c.shape[1]]
        c_mask = torch.zeros((bsz, max(cap_lens)), dtype=torch.bool, device=device)
        for i, n in enumerate(cap_lens):
            c_mask[i, :n] = True
        c_mask = _mask_or_none(c_mask)
        if travelling:
            c_mask = self._key_bias(travel, [0] * bsz, cap_lens, c_mask, c.shape[1])
        for layer in self.context_refiner:
            c = self._run(layer, c, c_mask, c_freqs)

        u = [torch.cat([x[i][:x_lens[i]], c[i][:cap_lens[i]]]) for i in range(bsz)]
        u_freqs = [torch.cat([x_freqs[i][:x_lens[i]], c_freqs[i][:cap_lens[i]]]) for i in range(bsz)]
        u_lens = [len(a) for a in u]
        u = pad_sequence(u, batch_first=True)
        u_freqs = pad_sequence(u_freqs, batch_first=True)
        u_mask = torch.zeros((bsz, max(u_lens)), dtype=torch.bool, device=device)
        for i, n in enumerate(u_lens):
            u_mask[i, :n] = True
        u_mask = _mask_or_none(u_mask)
        if travelling:
            u_mask = self._key_bias(travel, x_lens, cap_lens, u_mask, u.shape[1])
        if attn_probe._ACTIVE is not None:      # the picture's real tokens (not its pad to 32), the caption after
            attn_probe.layout((0, x_lens[0] - int(x_pad[0].sum())), x_lens[0], u.shape[1])
        layers = list(self.layers) if self.blocks_to_swap else None
        for index, layer in enumerate(self.layers):
            if self.blocks_to_swap:
                self.offloader.wait_for_block(index)
            u = self._run(layer, u, u_mask, u_freqs, adaln)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(layers, index)
        u = self.all_final_layer[f"{patch_size}-{f_patch_size}"](u, adaln)
        if token_keep is not None:
            return u[0][:len(token_keep)]
        return self.unpatchify(list(u.unbind(0)), x_size, patch_size, f_patch_size)


# ---- ComfyUI's single file -> this module's names -----------------------------------------------------------------
_RENAMES = (("attention.out.", "attention.to_out.0."), ("attention.q_norm.", "attention.norm_q."),
            ("attention.k_norm.", "attention.norm_k."))


def convert_comfy_state_dict(sd):
    """ComfyUI's Z-Image file (fused qkv, `out`, q_norm / k_norm, x_embedder, final_layer; also with a
    `model.diffusion_model.` prefix) -> the reference module names. Already-reference keys pass through."""
    out = {}
    for k, v in sd.items():
        for p in ("model.diffusion_model.", "diffusion_model."):
            if k.startswith(p):
                k = k[len(p):]
        if k.endswith("attention.qkv.weight"):
            q, kk, vv = v.chunk(3, dim=0)
            base = k[:-len("qkv.weight")]
            out[base + "to_q.weight"], out[base + "to_k.weight"], out[base + "to_v.weight"] = q, kk, vv
            continue
        for a, b in _RENAMES:
            k = k.replace(a, b)
        if k.startswith("x_embedder."):
            k = "all_x_embedder.2-1." + k[len("x_embedder."):]
        elif k.startswith("final_layer."):
            k = "all_final_layer.2-1." + k[len("final_layer."):]
        out[k] = v
    return out


def load_zimage_dit(path, device="cpu", dtype=torch.bfloat16):
    """The DiT from a ComfyUI single file (or the reference names), frozen, in `dtype`."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    with init_empty_weights():
        dit = ZImageTransformer2DModel()
    sd = convert_comfy_state_dict({k: v.to(dtype) for k, v in load_file(path).items()})
    missing, unexpected = dit.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"not a Z-Image DiT file: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return dit.to(device).eval().requires_grad_(False)
