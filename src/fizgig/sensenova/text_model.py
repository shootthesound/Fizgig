# This file is derived from ComfyUI (https://github.com/comfyanonymous/ComfyUI), Copyright (C) comfyanonymous and
# the ComfyUI contributors, which is licensed under the GNU General Public License v3.0. This file therefore stays
# under GPL-3.0 and is not covered by Fizgig's Apache-2.0 licence. See docs/THIRD_PARTY_NOTICES.md (ComfyUI).
"""SenseNova U1.6 — the understanding branch: the 42 plain layers whose prefix K/V condition every DiT block.

Port source, at ComfyUI ``84cae5763``: ``comfy/ldm/sensenova/model.py``'s ``SenseNovaTextModel``
(:389) with its ``LanguageModel`` (:362) / ``LanguageBackbone`` (:351) / ``DecoderLayer`` (:296) /
``Attention`` (:186), and the prefix path they build — ``_prepare_prefix`` (:396),
``_preprocess_prefix_state`` (:459), ``preprocess_prefix`` (:502). The mask rule is
``comfy/ldm/sensenova/conditioning.py``'s ``block_causal_mask`` (:210-218). The prompt side of the
same reference lives next door in ``prompts.py``.

What the branch is: the same 42 layers as the DiT, at the same width, with every ``_mot_gen`` module
left out — the plain expert of the mixture, read out of the same file the DiT is read out of. Its one
job is the single pass that turns a prompt into the trio the DiT reads, ``prefix_keys`` /
``prefix_values`` / ``prefix_time``: one K and one V per block, each ``[batch, 8, tokens, 128]``
(``model.py:516-517`` index-aligns ``prefix_keys[index]`` with DiT block ``index``). That is why the
pass runs once per caption and the result is cached, and why the branch is never a training target —
the released 8-step adapter's 882 tensors are generation-side through and through, every name of
theirs carrying the ``_mot_gen`` marker, and a LoRA bound here would rewrite the conditioning the
whole memory model assumes is fixed while every step still reported success.

Names. The tree mirrors the reference exactly — ``language_model.model.{embed_tokens, layers.N.*}`` —
because that is the raw vendor naming, so for every tensor the branch loads::

    branches.text_encoder_name(raw) == "text_encoders." + <the name in this module's state dict>

``text_encoder_name`` carries ``checkpoint_convert.py:9-10``'s ``vision_model.embeddings.`` →
``vision_model.`` fold itself, and the single ``text_encoders.`` namespace prefix is what the loader
strips — the same thing ComfyUI's own ``load_state_dict_prefix`` does. Nothing else is rewritten, so
``driver.load_text_encoder`` walks the file's understanding-side names onto this tree the way
``loader.py`` walks the generation-side ones onto the DiT: by name, with nothing missing.

Three parts of the branch are not built, and the reason is identical for all three — encoding never
reads them:

* ``language_model.model.norm`` — the final RMSNorm. Its only reader is ``_next_text_token``
  (``model.py:525``), which belongs to the text-decode path.
* ``language_model.lm_head.*`` — 151936 × 4096, 622,391,296 parameters, int8 in the file with its own
  ``.weight_scale`` and ``.comfy_quant``. ComfyUI builds it when the file carries it
  (``text_encoders/sensenova.py:188``, ``has_lm_head``), because ComfyUI can generate text. PR 1
  cannot: the thinking pass is deferred, so the head has no caller here.
* ``vision_model.*`` — the reference-image tower, 4 tensors and 17,568,768 parameters. Edit
  conditioning is not in PR 1, and a tower with no input path is state-dict noise.

The load is therefore not strict, and the accounting is not a wish: ``checks/test_sensenova_text_side.py``
replays the committed 2,296-name header fixture of the released file and asserts this tree covers
every understanding-side name that is not one of those three.

The easy wrong guess, settled off the header rather than by inference: that these are the two
4096x4096 projections of the reference, cut to the 32 layers whose K/V prefix the DiT consumes.
The released file says ``k_proj`` and ``v_proj`` are ``[1024, 4096]`` — 8 KV heads of 128, not 32 —
and that all **42** layers emit a K/V pair. Cutting either would fail the by-name load or starve the
last ten blocks, so the branch is 42 layers of 8-head K/V, measured off the header.

Attention runs on ``F.scaled_dot_product_attention`` with ``enable_gqa=True``, the house surface, the
same substitution the DiT documents. This is the family's only *masked* attention, which makes it the
one place a query-broadcast key-padding mask could reach ROCm's fused kernel and be answered wrongly
(#341, #343 — 0.1–0.2 max error at 2560+ tokens on an MI350X against the math kernel, 6e-4 expanded
over the queries). The guard is installed globally by ``families/description.py:824`` before any
model attends; it is called again here so a process that reaches the branch without the driver still
cannot build one, and ``gpu_backend.fix_rocm_sdpa_masks`` is idempotent by its own ``_fizgig_rocm``
flag, so the two installs are one patch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fizgig.sensenova.model import (
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    RMSNorm,
    _apply_llm_rope,
    _prepare_mrope,
)
from fizgig.utils import gpu_backend

# 151643 + 293 = 151936: the vendor repo's added_tokens.json carries exactly the 293 ids between the
# last Qwen special and the embedding's row count, which is the arithmetic that makes that file
# provably the right tokenizer and rules out hand-injecting specials.
VOCAB_SIZE = 151936
PAD_TOKEN_ID = 151643         # the reference's Embedding padding_idx (model.py:354)

gpu_backend.fix_rocm_sdpa_masks()

# The widths every constructor below takes, so a check can build the same tree at 3 layers and width
# 32 while the model-side call stays `SenseNovaUnderstandingModel()` on the checkpoint's own numbers.
# A tiny branch keeps head_dim 128: the 64/32/32 rotation split is a model-level constant shared with
# the DiT, and the RoPE geometry is not what the checks need to vary.


class Attention(nn.Module):
    """The understanding half of the reference's single ``Attention`` class (:186) — the prefix path.

    ``_project`` is the same maths the DiT runs (four bias-free projections, the 64 + 32 + 32 rotation
    split, all four QK norms 64 wide with eps 1e-6), reached through the ``_prepare_mrope`` and
    ``_apply_llm_rope`` helpers the DiT module owns rather than restated here: the reference has one
    ``Attention`` serving both experts, and the port's DiT is generation-only, so this is the other
    half of that split with the shared primitives imported rather than copied.
    """

    def __init__(self, hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS,
                 head_dim=HEAD_DIM):
        super().__init__()
        self.heads = num_heads
        self.kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        # Two 64-wide norms per side, applied to the temporal half and to the still-joined
        # vertical+horizontal half before that half is split 32/32 for the two spatial axes
        # (model.py:198-201; the file's q_norm / q_norm_hw / k_norm / k_norm_hw are all [64]).
        self.q_norm = RMSNorm(head_dim // 2)
        self.q_norm_hw = RMSNorm(head_dim // 2)
        self.k_norm = RMSNorm(head_dim // 2)
        self.k_norm_hw = RMSNorm(head_dim // 2)

    def _project(self, hidden_states, rope):
        """Q/K/V as (batch, heads, tokens, head) with the rotation applied and the value unrotated."""
        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, self.heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, length, self.kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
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

    def forward_prefix(self, hidden_states, rope, attention_mask):
        """One prefix attention: the mask is additive, and K and V are returned for the DiT.

        ``skip_reshape=True`` in the reference (``model.py:234-250``) is what makes its output
        ``(batch, tokens, heads * head_dim)`` — the same shape ``output.transpose(1, 2).reshape(...)``
        gives here, which is why ``o_proj`` sees 4096 channels either way. The K/V come back exactly
        as projected — rotated, 8-headed, unmasked — because that is what the DiT concatenates.
        """
        query, key, value = self._project(hidden_states, rope)
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                enable_gqa=True)
        batch, _, length, _ = output.shape
        return (self.o_proj(output.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim)),
                key, value)


class MLP(nn.Module):
    """SwiGLU, bias-free — the same three matrices the reference builds for both experts (:161)."""

    def __init__(self, hidden_size=HIDDEN_SIZE, intermediate_size=INTERMEDIATE_SIZE):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class DecoderLayer(nn.Module):
    """One plain-expert block: pre-norm attention, pre-norm SwiGLU, both residuals bare
    (``model.py:304-313``)."""

    def __init__(self, hidden_size=HIDDEN_SIZE, intermediate_size=INTERMEDIATE_SIZE,
                 num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.self_attn = Attention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.mlp = MLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)

    def forward_prefix(self, prefix, prefix_rope, prefix_mask):
        """Returns (prefix, key, value) — the running stream plus this block's conditioning."""
        attention, key, value = self.self_attn.forward_prefix(
            self.input_layernorm(prefix), prefix_rope, prefix_mask)
        prefix = prefix + attention
        prefix = prefix + self.mlp(self.post_attention_layernorm(prefix))
        return prefix, key, value


class LanguageBackbone(nn.Module):
    """The embedding and the 42 blocks — no final norm (``model.py:351-359``; the reference's
    ``norm`` is only read by the text-decode path)."""

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                 intermediate_size=INTERMEDIATE_SIZE, num_layers=NUM_LAYERS,
                 num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, padding_idx=PAD_TOKEN_ID)
        self.layers = nn.ModuleList(
            DecoderLayer(hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim)
            for _ in range(num_layers)
        )


class LanguageModel(nn.Module):
    """The wrapper that puts ``model.`` in front of the backbone (``model.py:362-367``); its
    optional ``lm_head`` is the one thing here that PR 1 leaves unbuilt."""

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                 intermediate_size=INTERMEDIATE_SIZE, num_layers=NUM_LAYERS,
                 num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.model = LanguageBackbone(vocab_size, hidden_size, intermediate_size, num_layers,
                                      num_heads, num_kv_heads, head_dim)


class SenseNovaUnderstandingModel(nn.Module):
    """The whole understanding branch, named the way the checkpoint names it.

    Built frozen by contract rather than by code: the house puts ``@torch.no_grad()`` on every driver
    encode (``moss_image/driver.py:206, 217``), and ``driver.encode_text`` is where this pass is
    reached — a cached conditioning that carried a grad_fn would pin the whole 8B forward and never
    free it.
    """

    def __init__(self, vocab_size=VOCAB_SIZE, hidden_size=HIDDEN_SIZE,
                 intermediate_size=INTERMEDIATE_SIZE, num_layers=NUM_LAYERS,
                 num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM):
        super().__init__()
        self.language_model = LanguageModel(vocab_size, hidden_size, intermediate_size, num_layers,
                                            num_heads, num_kv_heads, head_dim)

    def preprocess_prefix(self, text_input_ids, compute_dtype=None):
        """(batch, tokens) prompt ids → the (keys, values, time) the DiT's ``_forward`` reads.

        ``model.py:502`` is the port source. The reference's ``reference_images``,
        ``prefix_indexes``, ``prefix_mask`` and ``text_suffix`` arguments are the edit and
        interleave paths and are not ported, which leaves the text-only branch of
        ``_prepare_prefix`` (:417-434): the (positions, 0, 0) stack that makes every token its own
        temporal index, the causal mask, and a ``prefix_time`` of ``L`` per item. The reference's
        per-K/V ``.clone()`` and ``prefix.copy_(output)`` are its malloc-graph bookkeeping
        (:487-492) — there is no graph pool here, so the stream is rebound instead of copied.
        """
        backbone = self.language_model.model
        # The ids come from the tokenizer, which has no idea where the branch was placed: on the card
        # they are CPU longs against CUDA weights and ``F.embedding`` refuses the mix (#341's shape of
        # problem — a device mismatch caught at the operator, not at the call site). Placed here,
        # because this method owns the branch and every caller — including the injected synthetic ones
        # in the checks — hands it plain ids.
        # The resident embedding exposes `weight` only as an on-demand decode: reading it here would
        # materialize 1.16 GiB per caption just to learn the device. Its int8 rows are a buffer, and
        # `to(device)` moves parameters and buffers together, so either answer names the same card.
        codes = next(backbone.embed_tokens.buffers(), None)      # a resident embedding's int8 rows
        device = codes.device if codes is not None else backbone.embed_tokens.weight.device
        if text_input_ids.device != device:
            text_input_ids = text_input_ids.to(device)
        prefix = backbone.embed_tokens(text_input_ids)
        if compute_dtype is not None:
            prefix = prefix.to(dtype=compute_dtype)
        length = text_input_ids.shape[1]
        positions = torch.arange(length, dtype=torch.long, device=prefix.device)
        zeros = torch.zeros_like(positions)
        indexes = torch.stack((positions, zeros, zeros))
        mask = block_causal_mask(indexes.unsqueeze(0), dtype=prefix.dtype)
        time = torch.full((text_input_ids.shape[0],), length, dtype=torch.long, device=prefix.device)
        rope = _prepare_mrope(indexes, prefix.device, prefix.dtype)
        keys, values = [], []
        for layer in backbone.layers:
            prefix, key, value = layer.forward_prefix(prefix, rope, mask)
            keys.append(key)
            values.append(value)
        return keys, values, time


def block_causal_mask(time_indexes, dtype=torch.float32):
    """The prefix's additive mask: ``-inf`` wherever a token may not attend
    (``conditioning.py:210-218``, reproduced term for term).

    ``time_indexes`` is the reference's ``thw_indexes`` stack — ``(1, 3, L)`` of (temporal, vertical,
    horizontal) per token — and only the temporal row decides causality. Two tokens share a block
    when their temporal index is equal, which is how an image's grid lets every token of one image
    see every other token of that image while still seeing nothing that comes later in the stream.
    The mask is additive (``sim.add_(mask)``, ``attention.py:298``), not boolean, so it is built in
    the dtype the prefix runs in.

    For a prompt with no reference images — every prompt PR 1 encodes — the temporal indices are
    distinct, ``same_block`` is the identity and the result is exactly the reference's text-only mask
    (``model.py:423-427``: ``full((L, L), -inf).triu(1)``), carried in the ``(1, 1, L, L)`` form SDPA
    broadcasts over batch and head. ``checks/test_sensenova_text_side.py`` asserts that equivalence
    against the reference's own construction instead of trusting the argument.
    """
    values = time_indexes[0, 0]                       # the temporal row of the (1, 3, L) stack
    length = values.shape[0]
    same_block = values[:, None] == values[None, :]
    positions = torch.arange(length, device=values.device)
    causal = positions[None, :] <= positions[:, None]
    allowed = same_block | causal
    mask = torch.zeros((1, 1, length, length), dtype=dtype, device=values.device)
    return mask.masked_fill_(~allowed[None, None], float("-inf"))
