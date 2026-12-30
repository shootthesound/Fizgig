# This file is derived from ComfyUI (https://github.com/comfyanonymous/ComfyUI), Copyright (C) comfyanonymous and
# the ComfyUI contributors, which is licensed under the GNU General Public License v3.0. This file therefore stays
# under GPL-3.0 and is not covered by Fizgig's Apache-2.0 licence. See docs/THIRD_PARTY_NOTICES.md (ComfyUI).
"""SenseNova U1.6 — the generation-only DiT: 42 blocks, width 4096, 8,166,871,744 parameters.

The maths is ported from the ComfyUI reference's ``comfy/ldm/sensenova/model.py`` at ``84cae5763``
(``SenseNovaU15`` — the ``_mot_gen`` expert half of the MoT checkpoint), not paraphrased from a
summary of it. The naming is the **post-conversion** naming, i.e. what
``fizgig.sensenova.branches.dit_name`` produces from the raw vendor keys, so the loader walks the
563 generation-side tensors of ``sensenova_u1.6_8b_mot_int8_convrot.safetensors`` onto this tree
with nothing missing and nothing extra. Construction alone reproduces the checkpoint's key surface:
42 blocks x 13 tensors, plus ``norm``, the 4 patch-embed tensors, the 4 in each of the two
embedders and the 4 in ``head`` — 563 tensors in all, at 192,946,432 params per block.

What the port keeps, and why each is load-bearing:

* ``eps = 1e-6`` at every one of the seven normalisation sites (the four 64-wide Q/K norms per
  block, the two block norms, the final norm). The reference passes it explicitly at all eight of
  its sites (``model.py:198-201, 301-302, 359, 689``); diffusers' U1.6 pipeline uses 1e-5 and the
  previous attempt copied that. The failure is silent — different pictures, no error.
* Attention is **32 query heads over 8 key/value heads of ``head_dim`` 128** (GQA, each KV head
  serving four), with the temporal / vertical / horizontal RoPE split 64 / 32 / 32 across the head
  dimension and its own theta per axis (5e6 / 1e4 / 1e4). A single-head 128 attention was the
  previous attempt's defect: it loads against the checkpoint's shapes and paints garbage.
* The forward **pads to a multiple of 32** (``_pad_to_merged_patch``) and slices the prediction
  back to the sample's own size. 32 is the merged patch: the 16x16 pixel patch conv followed by
  the 2x2 strided dense conv, so one DiT token is a 32x32 pixel region and the token grid is what
  the 3-axis RoPE indexes. A sample whose size is not a multiple of 32 is padded, not rejected —
  ``pad_to_patch_size`` pads circularly, and a sample under 16 pixels is first replicated up to 16
  so the conv has something to see.
* The network is an **x0-predictor** and the module returns velocity:
  ``velocity = (x - head(x)) / (1 - t).clamp_min(0.02)`` (``model.py:773-777``). The sampler calls
  it at ``t' = 1 - sigma`` (``model_base.py:process_timestep``), so ``1 - t' = sigma`` — the same
  denominator the house target rule uses. The only divergence from the house default is the
  ``clamp_min(0.02)`` floor at ``sigma < 0.02``, which the driver's ``map_target`` reproduces.
* The resolution-dependent noise scale is a **model input**, not only a noise multiplier: every
  forward embeds ``resolution_noise_scale(height, width) / 16`` through ``noise_scale_embedder``
  and adds it to the timestep embedding (``model.py:733-735``). At 1024x1024 that is 4.0/16, at
  2048x1152 it is 6.0/16. A port that ignores it drifts at every resolution. ``noise_scale``
  itself is fixed at 1.0 — the value in the reference's ``sampling_settings``
  (``supported_models.py:1792-1803``); nothing here reads it from the caller.

What it deliberately does not carry, all of it dead in the shipped model (the bundle's round-1
record) or private to ComfyUI's runtime: any MoT / ``_mot_und`` path, ``share_modulation``,
``visual_token_layout``, ``patch_bias``, ``gen_index_step``, ``text_regend``,
``_text_gen_branch``; the ``_mot_gen`` name suffix itself (the port's names are post-conversion);
the ``CombinedLinear`` gate/up and qkv fusions (a ComfyUI inference optimisation — the checkpoint
stores seven separate matrices and the LoRA format binds them by name); the prefetch / malloc-graph
queue and the per-layer dynamic-VRAM streaming; the text-decode KV-cache path
(``forward_decode``); and the ``patcher_extension`` wrapper around ``forward``. The prefix K/V
conditioning is *received* here (``prefix_keys`` / ``prefix_values`` / ``prefix_time``) and
computed by the text side, which keeps the "compute the prefix once per caption" property the
family's memory model depends on.

Two substitutions, both noted for the reviewer:

* Attention first uses the shared opt-in INT8 kernel when a workbench render enables it, then falls
  back to ``F.scaled_dot_product_attention`` with ``enable_gqa=True`` — the house surface, and this
  repo installs ``gpu_backend.fix_rocm_sdpa_masks`` globally so a family's SDPA call is already the
  ROCm-safe one. The generation attention has no mask at all (the prefix is concatenated into K/V
  rather than padded), so the mask argument stays ``None``.
* ``comfy.utils.resize_to_batch_size`` is ported in (``_resize_to_batch_size``) rather than
  imported: it is the fallback for a prefix batch that does not divide the sample batch, and it is
  arithmetic, not infrastructure.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# The reference imports this same helper at model.py:17 and calls it at model.py:734, so the port
# keeps that direction too: the sampling module owns the rule, the DiT consumes it. A second copy
# here would be a numeric rule stated in two places — and ``noise_scale`` 1.0 (the value in the
# reference's ``sampling_settings``) is fixed there, not threaded in from a caller.
from fizgig.modules import int8_attention as _i8a
from fizgig.sensenova.sampling import resolution_noise_scale


HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 12288
NUM_LAYERS = 42
NUM_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128

# The patch conv is 16x16 pixels and the dense conv that follows it is 2x2 strided, so a DiT token
# covers 32x32 pixels and the token grid is the unit the RoPE and the noise scale are defined on.
PATCH_SIZE = 16
MERGED_PATCH_SIZE = 32

# Every normalisation site. See the module docstring: 1e-5 is the diffusers value and it is wrong
# for this model.
NORM_EPS = 1e-6

# Timestep / noise-scale sinusoidal embedding (comfy/ldm/modules/diffusionmodules/util.py:229).
FREQUENCY_EMBEDDING_SIZE = 256
MAX_PERIOD = 10000

# The x0 floor in the velocity conversion (model.py:776).
X0_FLOOR = 0.02

# RoPE: 64 of the 128-wide head is the temporal axis (theta 5e6), the other 64 is the spatial pair
# split vertically and horizontally (theta 1e4 each).
TEMPORAL_DIM = HEAD_DIM // 2
SPATIAL_DIM = HEAD_DIM // 4
TEMPORAL_THETA = 5_000_000.0
SPATIAL_THETA = 10_000.0
# The vision patch embed's own RoPE (model.py:145-152).
VISION_THETA = 10_000.0


def _pad_to_merged_patch(value):
    """Pad an image up to a multiple of 32 in each spatial dimension.

    Two steps, both the reference's (``model.py:39-49`` plus ``common_dit.pad_to_patch_size``): a
    sample smaller than one 16-pixel patch is first grown to 16 (replicated, or constant when the
    sample is degenerate), then everything is padded circularly to the next multiple of 32. The
    caller slices the prediction back to the original size, so the padding is invisible outside.

    The second pad is measured on the **grown** sample, which is where ``pad_to_patch_size`` measures
    it — the grow to 16 is what keeps the circular pad legal. torch refuses a wrap larger than the
    dimension it pads; after the grow every dimension is at least 16 and the pad is at most
    ``32 - 16 = 16``, so the rule always holds. Reading the original size instead — which is the
    obvious way to write it and the way this port first wrote it — asks for a wrap of 31 on a
    16-pixel dimension and dies with ``Padding value causes wrapping around more than once`` on any
    sample under 16 pixels. A 1x1 sample is the case that exposes it.
    """
    height, width = value.shape[-2:]
    height_pad = max(PATCH_SIZE - height, 0)
    width_pad = max(PATCH_SIZE - width, 0)
    if height_pad or width_pad:
        value = F.pad(value, (0, width_pad, 0, height_pad),
                      mode="replicate" if height > 0 and width > 0 else "constant")
    height, width = value.shape[-2:]
    pad = (0, (MERGED_PATCH_SIZE - width % MERGED_PATCH_SIZE) % MERGED_PATCH_SIZE,
           0, (MERGED_PATCH_SIZE - height % MERGED_PATCH_SIZE) % MERGED_PATCH_SIZE)
    if pad[1] or pad[3]:
        value = F.pad(value, pad, mode="circular")
    return value


def _generation_batch_size(total_batch, prefix_batch):
    """How many generated samples share one prefix copy. Raises rather than guessing (model.py:53-60):
    a generation batch that is not a whole multiple of the prefix batch has no defined conditioning,
    and the alternative — silently broadcasting — is what made batch training refuse to start."""
    if prefix_batch < 1 or total_batch < 1 or total_batch % prefix_batch != 0:
        raise ValueError(
            "SenseNova generation batch must be a positive multiple of the prefix batch "
            f"(generation={total_batch}, prefix={prefix_batch})"
        )
    return total_batch // prefix_batch


def _expand_prefix_batch(value, generation_batch):
    """Repeat each guidance branch's prefix K/V for the samples it conditions (model.py:63-71)."""
    if generation_batch == 1:
        return value
    prefix_batch = value.shape[0]
    return (
        value.unsqueeze(1)
        .expand(prefix_batch, generation_batch, *value.shape[1:])
        .reshape(prefix_batch * generation_batch, *value.shape[1:])
    )


def _resize_to_batch_size(tensor, batch_size):
    """Sample rows to an exact batch size (comfy/utils.py:937-955) — the fallback when the prefix
    batch does not divide the sample batch. Stride-based, so a 2->4 resize repeats rather than
    zero-pads, and a 4->2 resize takes every other row."""
    in_batch_size = tensor.shape[0]
    if in_batch_size == batch_size:
        return tensor
    if batch_size <= 1:
        return tensor[:batch_size]
    output = torch.empty([batch_size] + list(tensor.shape)[1:], dtype=tensor.dtype, device=tensor.device)
    if batch_size < in_batch_size:
        scale = (in_batch_size - 1) / (batch_size - 1)
        for i in range(batch_size):
            output[i] = tensor[min(round(i * scale), in_batch_size - 1)]
    else:
        scale = in_batch_size / batch_size
        for i in range(batch_size):
            output[i] = tensor[min(math.floor((i + 0.5) * scale), in_batch_size - 1)]
    return output


def _prepare_llm_rope(positions, dim, theta, device, dtype):
    """(cos, sin) for one RoPE axis: ``positions`` is a 1-D token axis or a (batch, token) pair,
    ``dim`` the slice of the head this axis owns (model.py:74-85)."""
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    positions = positions.to(device=device, dtype=torch.float32)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    angles = positions.unsqueeze(-1) * frequencies
    embedding = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def _prepare_mrope(indexes, device, dtype):
    """The three-axis rotation for a stack of (temporal, vertical, horizontal) index rows."""
    return (
        _prepare_llm_rope(indexes[0], TEMPORAL_DIM, TEMPORAL_THETA, device, dtype),
        _prepare_llm_rope(indexes[1], SPATIAL_DIM, SPATIAL_THETA, device, dtype),
        _prepare_llm_rope(indexes[2], SPATIAL_DIM, SPATIAL_THETA, device, dtype),
    )


def _apply_llm_rope(query, key, rope):
    """Split-half RoPE, on the reference's PyTorch formula (model.py:96-109). ComfyUI reaches for a
    fused kernel here and disables it on Blackwell, where it returns finite but wrong values; the
    port has no such kernel and no such failure mode."""
    cosine, sine = rope

    def rotate_half(value):
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return (
        query * cosine + rotate_half(query) * sine,
        key * cosine + rotate_half(key) * sine,
    )


def _apply_interleaved_rope(value, positions, theta):
    """Interleaved-pair RoPE for the vision patch embed (model.py:112-128 plus
    ``flux.math._apply_rope1``): consecutive pairs of channels rotate together, so the rotation is
    carried as the 2x2 matrix ``[[cos, -sin], [sin, cos]]`` stacked column-major and applied as
    ``out[..., i, 0] = cos_i x0 - sin_i x1`` / ``out[..., i, 1] = sin_i x0 + cos_i x1``.

    Computed in float32 and returned in the input's dtype, as the reference does."""
    dim = value.shape[-1]
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=value.device) / dim)
    angles = positions.to(device=value.device, dtype=torch.float32).unsqueeze(-1) * frequencies
    rotation = torch.stack((angles.cos(), -angles.sin(), angles.sin(), angles.cos()), dim=-1)
    rotation = rotation.reshape(1, 1, *angles.shape, 2, 2)
    x = value.float().unsqueeze(1)
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2)
    out = rotation[..., 0] * x_[..., 0]
    out.addcmul_(rotation[..., 1], x_[..., 1])
    return out.reshape(*x.shape).type_as(x).squeeze(1)


class RMSNorm(nn.RMSNorm):
    """``torch.nn.RMSNorm`` is the class the reference instantiates (``comfy/ops.py:764`` subclasses
    it), so this is that same module with ``eps`` pinned to ``NORM_EPS``.

    It subclasses rather than wraps, because the checkpoint's names are the site names — a wrapper
    would put the parameter at ``input_layernorm.norm.weight`` where the file has
    ``input_layernorm_mot_gen.weight``, and 253 of the 563 generation-side tensors would stop
    mapping. (Caught by construction, before any weights were read: the state dict of a freshly
    built model has to be 563 keys with these exact names.)
    """

    def __init__(self, dim, eps=NORM_EPS):
        super().__init__(dim, eps=eps)


class TimestepEmbedder(nn.Module):
    """Scalar -> 4096, through the 256-frequency sinusoid (mmdit ``TimestepEmbedder``).

    ``mlp.0`` / ``mlp.2`` are the names the checkpoint carries, so the Sequential index is part of
    the contract, not an implementation detail. Both Linears are the only ones in this file with a
    bias, and they are the only ones the vendor file quantises as biases.
    """

    def __init__(self, hidden_size=HIDDEN_SIZE, frequency_embedding_size=FREQUENCY_EMBEDDING_SIZE):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(timesteps, dim, max_period=MAX_PERIOD):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, timesteps, dtype):
        frequency = self.timestep_embedding(timesteps, self.frequency_embedding_size).to(dtype)
        return self.mlp(frequency)


class VisionEmbeddings(nn.Module):
    """The patch embed: 3-channel 16x16 conv to 1024, GELU, RoPE over the patch grid, then a 2x2
    strided conv to 4096. Two convs, so the token that comes out is a 32x32 pixel region.

    The RoPE split is not the block split: the first half of the 1024 channels rotates by the
    patch's x position and the second half by its y, each with theta 1e4 (model.py:131-152).
    """

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, 1024, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.dense_embedding = nn.Conv2d(1024, HIDDEN_SIZE, kernel_size=2, stride=2)
        self.gelu = nn.GELU()

    def forward(self, image):
        patches = self.gelu(self.patch_embedding(image))
        batch, channels, height, width = patches.shape
        patches = patches.flatten(2).transpose(1, 2)
        indexes = torch.arange(height * width, device=patches.device)
        x_positions = indexes % width
        y_positions = indexes // width
        first = _apply_interleaved_rope(patches[..., : channels // 2], x_positions, VISION_THETA)
        second = _apply_interleaved_rope(patches[..., channels // 2:], y_positions, VISION_THETA)
        patches = torch.cat((first, second), dim=-1).to(image.dtype)
        patches = patches.transpose(1, 2).reshape(batch, channels, height, width)
        patches = self.dense_embedding(patches)
        return patches.flatten(2).transpose(1, 2)


class MLP(nn.Module):
    """SwiGLU, hidden 12288. Bias-free, and the LoRA format binds all three matrices
    (``mlp.gate_proj`` / ``mlp.up_proj`` / ``mlp.down_proj``)."""

    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    def forward(self, hidden_states):
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Attention(nn.Module):
    """32 query heads over 8 KV heads of 128 (GQA), over four separate bias-free projections.

    The checkpoint stores ``q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj`` as four matrices and the
    released adapter adapts all four, so the qkv is *not* fused into one Linear here even though the
    reference can build a ``CombinedLinear`` over them at inference: a fused parameter would be a
    name no reader knows and a module no LoRA can bind.

    Each head's 128 channels are three RoPE axes — 64 temporal, 32 vertical, 32 horizontal — and
    each half is normalised separately before the rotation (``q_norm`` / ``q_norm_hw`` / ``k_norm``
    / ``k_norm_hw``, all 64 wide, all eps 1e-6).
    """

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)
        self.q_norm = RMSNorm(TEMPORAL_DIM)
        self.q_norm_hw = RMSNorm(TEMPORAL_DIM)
        self.k_norm = RMSNorm(TEMPORAL_DIM)
        self.k_norm_hw = RMSNorm(TEMPORAL_DIM)

    def _project(self, hidden_states, rope):
        """Q/K/V in (batch, heads, tokens, head) with the rotation applied and the value left
        unrotated. Q and K come back 128 wide (64 + 32 + 32); V is the raw 128."""
        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, NUM_HEADS, HEAD_DIM)
        key = self.k_proj(hidden_states).view(batch, length, NUM_KV_HEADS, HEAD_DIM)
        value = self.v_proj(hidden_states).view(batch, length, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        query_t, query_hw = query.chunk(2, dim=-1)
        key_t, key_hw = key.chunk(2, dim=-1)
        query_t = self.q_norm(query_t).transpose(1, 2)
        query_hw = self.q_norm_hw(query_hw).transpose(1, 2)
        key_t = self.k_norm(key_t).transpose(1, 2)
        key_hw = self.k_norm_hw(key_hw).transpose(1, 2)

        query_t, key_t = _apply_llm_rope(query_t, key_t, rope[0])
        query_h, query_w = query_hw.chunk(2, dim=-1)
        key_h, key_w = key_hw.chunk(2, dim=-1)
        query_h, key_h = _apply_llm_rope(query_h, key_h, rope[1])
        query_w, key_w = _apply_llm_rope(query_w, key_w, rope[2])
        return (
            torch.cat((query_t, query_h, query_w), dim=-1),
            torch.cat((key_t, key_h, key_w), dim=-1),
            value,
        )

    def forward_generation(self, hidden_states, rope, prefix_key, prefix_value):
        """One generation attention: the sample's own K/V concatenated after the prefix's, no mask.

        The prefix rides in K/V rather than in the conditioning sequence, which is why the
        attention needs no mask here — and why a batch of different-length captions cannot be
        stacked: each caption's prefix is its own length, so there is no token axis to concatenate
        along.
        """
        query, key, value = self._project(hidden_states, rope)
        key = torch.cat((prefix_key, key), dim=2)
        value = torch.cat((prefix_value, value), dim=2)
        output = _i8a.attend(query, key, value)
        if output is None:
            output = F.scaled_dot_product_attention(query, key, value, enable_gqa=True)
        batch, _, length, _ = output.shape
        return self.o_proj(output.transpose(1, 2).reshape(batch, length, NUM_HEADS * HEAD_DIM))


class DecoderLayer(nn.Module):
    """One pre-Ln block: attention residual, then the SwiGLU residual, each behind its own
    eps 1e-6 RMSNorm. There is no adaLN and no per-block modulation vector — the timestep and the
    resolution scale enter once, additively, as tokens (see the model's forward)."""

    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = RMSNorm(HIDDEN_SIZE)
        self.post_attention_layernorm = RMSNorm(HIDDEN_SIZE)

    def forward(self, image, image_rope, prefix_key, prefix_value):
        # Not optional: with the attention reading the raw stream the prediction drifts 5.827e-01 at
        # 64x64 and 9.068e-01 at 100x68 against a peak of 13.26, where the norm leaves 1.431e-06 and
        # 3.815e-06 — the SDPA-vs-attention_basic route alone.
        image = image + self.self_attn.forward_generation(
            self.input_layernorm(image), image_rope, prefix_key, prefix_value)
        return image + self.mlp(self.post_attention_layernorm(image))


class ConvDecoder(nn.Module):
    """The pixel head: 4096 per token out to 3-channel pixels, by way of three pixel shuffles
    (2, 2, 8 — 32x total, the merged patch) with a 3x3 conv after the first two.

    ``head.conv1`` / ``head.conv2`` are the names the checkpoint carries, and ``fm_head.`` is
    folded to ``head.`` by ``branches.dit_name``.
    """

    def __init__(self):
        super().__init__()
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.act1 = nn.GELU()
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(256, 192, kernel_size=3, padding=1)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, hidden_states):
        hidden_states = self.act1(self.conv1(self.ps1(hidden_states)))
        return self.ps3(self.conv2(self.ps2(hidden_states)))


def _run_sensenova_layer(layer, index, offloader, image, image_rope, prefix_key, prefix_value):
    """Run one generation block as a module, waiting for its weights if the offloader parked them.

    Module level so torch.utils.checkpoint re-runs the wait in the backward recompute (krea2/model.py:311)
    — but the wait is not what brings a parked block back. That is the offloader's full backward hook, and
    it only fires when the block is invoked as a module: calling ``layer.forward_generation(...)`` directly
    registers every hook and fires none of them, so no block is ever re-loaded and the first one the forward
    parked met 'mat2 is on cpu' with its activations on the card (5 Dec 2026). Hence ``layer(...)``.
    """
    if offloader is not None:
        offloader.wait_for_block(index)
    return layer(image, image_rope, prefix_key, prefix_value)


class SenseNovaGenTransformer2DModel(nn.Module):
    """The 42-block generation expert of SenseNova U1.6, in the post-conversion naming.

    Call it the way the house calls a DiT — ``dit(x, timesteps, context, **extra_conds)`` — with
    the prefix conditioning in ``prefix_keys`` / ``prefix_values`` / ``prefix_time``. ``x`` is a
    (batch, 3, H, W) pixel sample, ``timesteps`` the processed timestep ``(batch,)`` — that is,
    ``1 - sigma`` — and the return is the velocity at the sample's own size.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(NUM_LAYERS))
        self.norm = RMSNorm(HIDDEN_SIZE)
        self.patch_embed = VisionEmbeddings()
        self.timestep_embedder = TimestepEmbedder()
        self.head = ConvDecoder()
        self.noise_scale_embedder = TimestepEmbedder()
        # train.py:1903 turns this on through the driver; the attribute is the house surface for it
        # (moss_image, zimage, krea2, minimax all carry one), and compile.py:260 reads it.
        self.gradient_checkpointing = False
        # The driver's enable_block_swap fills both in when a run swaps (sensenova/driver.py:267);
        # the forward's guard reads them, so a run that never swaps is untouched by this machinery.
        self.blocks_to_swap = 0
        self.offloader = None

    def enable_gradient_checkpointing(self, on: bool = True) -> None:
        self.gradient_checkpointing = on

    def move_to_device_except_swap_blocks(self, device: torch.device):
        """Everything the offloader does not own goes to `device`; the DiT is assumed to be on CPU.

        The base contract (families/driver.py:145) puts this step on the driver, and krea2/model.py:412 is
        the shape: hold the whole block list back while `.to()` runs, then let the offloader place the
        blocks it owns. The try/finally matters — an OOM inside `.to()` must not leave a permanently empty
        placeholder list, which would turn every later forward into a model with no transformer blocks.
        Without the step the non-block parts (patch_embed, both timestep embedders, norm, head) stay on the
        host and step 0 meets a CPU Conv2d with a card-resident sample.
        """
        if not self.blocks_to_swap:
            self.to(device)
            return
        saved = self.layers
        self.layers = nn.ModuleList()
        try:
            self.to(device)
        finally:
            self.layers = saved
        self.prepare_block_swap_before_forward()

    def prepare_block_swap_before_forward(self):
        if not self.blocks_to_swap:
            return
        place = getattr(self.offloader, "prepare_block_devices_before_forward", None)
        if place is not None:
            place(list(self.layers))
        else:
            self.offloader.prepare()       # the 4-bit ring's entry point is bare `prepare` (krea2/offloading.py)

    def _run_layer(self, index, layer, image, image_rope, prefix_key, prefix_value):
        offloader = self.offloader if self.blocks_to_swap else None
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(_run_sensenova_layer, layer, index, offloader, image, image_rope,
                              prefix_key, prefix_value, use_reentrant=False)
        return _run_sensenova_layer(layer, index, offloader, image, image_rope, prefix_key, prefix_value)

    def forward(self, x, timesteps, context=None, transformer_options=None, **kwargs):
        del context, transformer_options  # the conditioning is the prefix K/V in kwargs
        return self._forward(x, timesteps, **kwargs)

    def _forward(self, x, timesteps, prefix_keys=None, prefix_values=None, prefix_time=None, token_keep=None,
                 **kwargs):
        if prefix_keys is None or prefix_values is None or prefix_time is None:
            raise ValueError("SenseNova-U1.6 requires text conditioning (the prefix K/V)")

        original_height, original_width = x.shape[-2:]
        x = _pad_to_merged_patch(x)
        batch, _, height, width = x.shape

        prefix_batch = prefix_keys[0].shape[0]
        if prefix_batch > 0 and batch % prefix_batch:
            prefix_keys = [_resize_to_batch_size(value, batch) for value in prefix_keys]
            prefix_values = [_resize_to_batch_size(value, batch) for value in prefix_values]
            prefix_time = _resize_to_batch_size(prefix_time, batch)
            prefix_batch = batch
        generation_batch = _generation_batch_size(batch, prefix_batch)
        token_height = height // MERGED_PATCH_SIZE
        token_width = width // MERGED_PATCH_SIZE
        image_length = token_height * token_width

        image = self.patch_embed(x)
        time_embedding = self.timestep_embedder(timesteps, image.dtype)
        noise_scale = resolution_noise_scale(height, width) / 16.0
        time_embedding = time_embedding + self.noise_scale_embedder(
            torch.full_like(timesteps, noise_scale), image.dtype)
        image = image + time_embedding[:, None, :]

        # The image tokens continue the caption's positions: temporal is where the prefix ended,
        # vertical and horizontal are the token grid.
        image_time = prefix_time.repeat_interleave(generation_batch)
        image_positions = torch.arange(image_length, dtype=torch.long, device=x.device)
        image_indexes = torch.stack((
            image_time[:, None].expand(batch, image_length),
            (image_positions // token_width)[None].expand(batch, image_length),
            (image_positions % token_width)[None].expand(batch, image_length),
        ))
        if token_keep is not None:
            # Background kept (masked training, families/thinning.py): only these picture tokens run, each with
            # its own position. The noise scale above stays the whole picture's.
            token_keep = token_keep.to(image.device)
            image, image_indexes = image[:, token_keep], image_indexes[:, :, token_keep]
        image_rope = _prepare_mrope(image_indexes, image.device, image.dtype)

        # The block loop is where the offloader the driver attached gets consulted: the wait sits
        # inside _run_layer so checkpoint's backward recompute waits again, and the hand-off after
        # each block prefetches the next one — the same choreography krea2/model.py:497 uses.
        layers = list(self.layers) if self.blocks_to_swap else None
        for index, layer in enumerate(self.layers):
            image = self._run_layer(
                index, layer, image, image_rope,
                _expand_prefix_batch(prefix_keys[index], generation_batch),
                _expand_prefix_batch(prefix_values[index], generation_batch),
            )
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks_forward(layers, index)

        image = self.norm(image)
        if token_keep is not None:
            # back on the whole grid for the pixel head, zeros where a token was left out. Its two 3x3 convs reach
            # into the next token, so only a token with all its neighbours kept comes out as in the whole picture
            # (thinning.whole_neighbours): the driver takes the loss there and nowhere else.
            image = image.new_zeros(batch, image_length, image.shape[-1]).index_copy(1, token_keep, image)
        image = image.view(batch, token_height, token_width, HIDDEN_SIZE).permute(0, 3, 1, 2)
        predicted = self.head(image)
        denominator = (1.0 - timesteps).clamp_min(X0_FLOOR).view(batch, 1, 1, 1)
        velocity = (x - predicted) / denominator
        return velocity[..., :original_height, :original_width]
