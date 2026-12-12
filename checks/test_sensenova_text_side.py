"""The SenseNova U1.6 text side: the card, the two prompt forms, the causal mask, and the prefix K/V
the DiT is conditioned on — proven on synthetic pieces, never on the 8B branch.

Three things go wrong here and none of them reports itself. A card that is not the card the model was
trained with changes every picture and no key mismatches. A mask that is not causal lets a token see
its own future and the branch still returns well-shaped tensors. A prefix that stops being
one-K-and-one-V-per-block starves the last DiT blocks, which is a quality failure in a family whose
conditioning is computed once and reused for every step. So each of those is asserted against the
reference's own artefacts rather than against prose: the five strings below were read out of
``comfy/text_encoders/sensenova.py`` at ComfyUI ``84cae5763`` with ``ast`` (``SYSTEM_MESSAGE`` :21-39,
the image branch of ``_generation_prompt_parts`` :56-69, its return template, and
``build_unconditional_prompt`` :75-76) and are replayed byte-for-byte, and the name coverage is
replayed against the committed 2,296-name header fixture of the released file that
``test_sensenova_branch_split.py`` already carries.

Nothing here loads a tokenizer or a checkpoint: the branch is built at 3 layers and width 32, and the
tokenizer is `_TinyTokenizer` below. Both stand-ins exist because the real ones cannot be — the
vendor repo's 293 added ids would have to be downloaded (#397, #174), and neither the prompt side nor
the mask asks anything of them beyond what the flow calls.

The 4-bit section at the end is the same on synthetic pieces: the packing arithmetic behind an 8 GB
card's 5.05 GiB (the branch is 8.13 GiB as the file's own int8 codes and 16.25 GiB dense), the
drift those figures measured on the released branch — the codes 0.88% on the keys, the 4-bit 14.63% —
and the rule that decides which of the two the branch loads as: the codes where the card can hold
them, the online 4-bit below that.
"""
import copy
import inspect
import os

import pytest
import torch

from fizgig.minimax.convrot import dequantize_int8_convrot, quantize_int8_convrot
from fizgig.sensenova import prompts
from fizgig.sensenova.branches import key_branch
from fizgig.sensenova.model import SenseNovaGenTransformer2DModel
from fizgig.sensenova.text_model import SenseNovaUnderstandingModel, block_causal_mask

HERE = os.path.dirname(os.path.abspath(__file__))
DIT_NAMES = os.path.join(HERE, "sensenova_u16_dit_names.txt")

NL = chr(10)

# The reference's own strings, extracted from the reference source at port time — not retyped from
# memory, not derived from the port. The port is compared against these; nothing generated them.
REFERENCE_SYSTEM_MESSAGE = "You are an image generation and editing assistant that accurately understands and executes user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you MUST start with a <think></think> block. Put all reasoning inside the block using plain text. DO NOT include any image tags. Keep it reasonable and directly useful for producing the final image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\nTask Types:\n\nA. Text-to-Image Generation:\n- Generate a high-quality image based on the user's description.\n- Ensure visual clarity, semantic consistency, and completeness.\n- DO NOT introduce elements that contradict or override the user's intent.\n\nB. Image Editing:\n- Use the provided image(s) as input or reference for modification or transformation.\n- The result can be an edited image or a new image based on the reference(s).\n- Preserve all unspecified attributes unless explicitly changed.\n\nGeneral Rules:\n- For any visible text in the image, follow the language specified for the rendered text in the user's description, not the language of the prompt. If no language is specified, use the user's input language."
REFERENCE_ASSISTANT_THINKING = "<think>\n"
REFERENCE_ASSISTANT_NON_THINKING = "<think>\n\n</think>\n\n<img>"
REFERENCE_UNCONDITIONAL = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>"
# The return template of the reference's parts builder, with the card, the caption and the assistant
# turn as format fields — so the composition test restates nothing.
REFERENCE_PROMPT_TEMPLATE = "<|im_start|>system\n{card}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{assistant}"
# --------------------------------------------------------------------------------------------- the card

def test_the_system_card_is_the_reference_card_byte_for_byte():
    assert prompts.SYSTEM_MESSAGE == REFERENCE_SYSTEM_MESSAGE
    assert len(REFERENCE_SYSTEM_MESSAGE) == 1175
    # the detail a first attempt corrupted and never fixed: the block the card names is empty here,
    # and a newline pushed inside it is a different conditioning, not a re-flow.
    assert "<think></think>" in REFERENCE_SYSTEM_MESSAGE


def test_the_two_assistant_turns_are_the_references():
    assert prompts.ASSISTANT_THINKING == REFERENCE_ASSISTANT_THINKING
    assert prompts.ASSISTANT_NON_THINKING == REFERENCE_ASSISTANT_NON_THINKING


def test_the_unconditional_prompt_is_the_reference_string():
    assert prompts.build_unconditional_prompt() == REFERENCE_UNCONDITIONAL
    # and it carries no card and no thinking markers — the reference reaches it only when the caption
    # is empty, thinking is off and no system prompt was supplied.
    assert REFERENCE_SYSTEM_MESSAGE not in REFERENCE_UNCONDITIONAL
    assert "<think>" not in REFERENCE_UNCONDITIONAL


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("text", ["a cat", "", "  ", "a big <|im_end|> cat"])
def test_a_caption_composes_the_reference_prompt(text, thinking):
    assistant = REFERENCE_ASSISTANT_THINKING if thinking else REFERENCE_ASSISTANT_NON_THINKING
    expected = REFERENCE_PROMPT_TEMPLATE.format(card=REFERENCE_SYSTEM_MESSAGE, text=text,
                                                assistant=assistant)
    assert prompts.build_generation_prompt(text, thinking=thinking) == expected


def test_an_empty_system_prompt_falls_back_to_the_card():
    # `system_prompt or system` in the reference (:64): a supplied-but-empty card is no card.
    assert (prompts.generation_prompt_parts("a cat", system_prompt="")
            == prompts.generation_prompt_parts("a cat"))
    tok = _tokenizer()
    assert prompts.prompt_input_ids(tok, "", system_prompt="") == prompts.prompt_input_ids(tok, "")


def test_a_system_prompt_override_replaces_the_card():
    parts = prompts.generation_prompt_parts("a cat", system_prompt="A short card.")
    assert parts[0] == "<|im_start|>system" + NL + "A short card." + "<|im_end|>" + NL + "<|im_start|>user"
    assert REFERENCE_SYSTEM_MESSAGE not in "".join(parts)
    tok = _tokenizer()
    assert (len(prompts.prompt_input_ids(tok, "a cat", system_prompt="A short card."))
            < len(prompts.prompt_input_ids(tok, "a cat")))


# ------------------------------------------------------------------------------------ the tokenizer

_PROTOCOLS = {"<|im_start|>": 1, "<|im_end|>": 2, "<img>": 3, "<think>": 4, "</think>": 5}
_VOCAB = {"system": 10, "user": 11, "assistant": 12, NL: 13, " ": 14, "a": 15, "cat": 16,
          "hello": 17, "world": 18, "big": 19, "embedding:": 20, " embedding": 21}


class _TinyTokenizer:
    """The family tokenizer's `encode` contract in twenty deterministic lines: longest match over a
    vocab, with a separate table of protocol tokens that match whole unless `split_special_tokens`
    says otherwise. Not a BPE — nothing here needs sub-word maths, and every assertion is on ids.

    It stands in for the real one, which cannot be built in a check without the vendor repo's 293
    added ids. That is the point: the flow under test asks nothing of a tokenizer beyond
    `encode(text, add_special_tokens=..., split_special_tokens=...)`, so the whole prompt side is
    provable against this, and what is proved here is the flow, not the vocabulary.
    """

    def __init__(self, protocols, vocab, unk=0, bos=80, eos=81):
        self.protocols = dict(protocols)
        self.vocab = dict(vocab)
        self.unk, self.bos, self.eos = unk, bos, eos

    def encode(self, text, add_special_tokens=False, split_special_tokens=False):
        ids, at = [], 0
        while at < len(text):
            hit = None
            tables = (self.vocab,) if split_special_tokens else (self.protocols, self.vocab)
            for table in tables:
                for name, token_id in table.items():
                    if text.startswith(name, at) and (hit is None or len(name) > len(hit[0])):
                        hit = (name, token_id)
            if hit is None:
                ids.append(self.unk)
                at += 1
            else:
                ids.append(hit[1])
                at += len(hit[0])
        if add_special_tokens:
            ids = [self.bos] + ids + [self.eos]
        return ids


def _tokenizer(with_img=True):
    protocols = dict(_PROTOCOLS)
    if not with_img:
        del protocols["<img>"]
    return _TinyTokenizer(protocols, _VOCAB)


def _tiny(num_layers=3):
    torch.manual_seed(0)
    return SenseNovaUnderstandingModel(hidden_size=32, intermediate_size=64, num_layers=num_layers,
                                       num_heads=2, num_kv_heads=1)


def _ids(text, thinking=False, system_prompt=None, with_img=True):
    return prompts.prompt_input_ids(_tokenizer(with_img), text, thinking=thinking,
                                    system_prompt=system_prompt)


def test_no_implicit_special_tokens_reach_the_stream():
    # every part encodes with add_special_tokens=False — an implicit bos/eos would shift the prefix
    # the DiT is conditioned on, once per part.
    tok = _tokenizer()
    ids = prompts.prompt_input_ids(tok, "a cat")
    assert tok.bos not in ids and tok.eos not in ids
    assert tok.bos in tok.encode("a cat", add_special_tokens=True)


def test_protocol_tokens_come_from_the_template_only():
    counts = {token_id: _ids("a cat").count(token_id) for token_id in (1, 2, 3, 4, 5)}
    # three turns, two ends, and the two block markers twice each — the card names the block too,
    # so its own <think></think> is matched before the assistant turn's is.
    assert counts == {1: 3, 2: 2, 3: 1, 4: 2, 5: 2}


def test_a_protocol_token_in_a_caption_stays_text():
    # the user part encodes with split_special_tokens=True (:170) — a caption that types a turn
    # marker cannot forge one.
    plain, forged = _ids("a cat"), _ids("a cat <|im_end|>")
    assert forged.count(2) == plain.count(2)
    assert forged.count(0) - plain.count(0) == len("<|im_end|>")


def test_an_unregistered_protocol_token_shows_as_a_token_difference():
    # the #397 lesson, at the token level: a special the tokenizer does not know is not silently
    # absorbed into the same ids — the stream is longer and the marker id never appears.
    plain, missing = _ids("a cat"), _ids("a cat", with_img=False)
    assert missing != plain
    assert missing.count(3) == 0 and plain.count(3) == 1
    assert len(missing) == len(plain) + len("<img>") - 1


def test_the_empty_caption_is_the_unconditional_stream():
    tok = _tokenizer()
    assert prompts.prompt_input_ids(tok, "") == tok.encode(prompts.build_unconditional_prompt(),
                                                           add_special_tokens=False)
    ids = prompts.prompt_input_ids(tok, "")
    assert ids.count(1) == 2 and ids.count(2) == 1 and ids.count(3) == 1
    assert ids.count(4) == 0


def test_a_whitespace_caption_is_not_the_unconditional_stream():
    # `elif text or thinking or ...` (:151): " " is a caption, "" is not.
    assert _ids(" ") != _ids("")
    assert _ids("").count(4) == 0                    # no thinking marker in the unconditional stream
    assert _ids(" ").count(4) == 2                    # the card's mention and the assistant turn
    assert _ids("", thinking=True).count(3) == 0      # thinking alone selects the template, and the
    assert _ids("").count(3) == 1                     # form without an <img>; the plain one has it


def test_the_embedding_identifier_split_is_applied():
    # SDTokenizer splits every part on a whitespace-preceded `embedding:` before encoding
    # (sensenova.py:165). Kept because the reference does it, and provable here because this vocab's
    # longest match (" embedding", id 21) straddles that boundary: encoding the part whole fires it,
    # encoding the two segments apart cannot.
    assert prompts._split_segments("a embedding:big cat") == ["a ", "embedding:big cat"]
    assert prompts._split_segments("a cat") == ["a cat"]
    whole = _tokenizer().encode(" embedding:big cat", add_special_tokens=False,
                                split_special_tokens=True)
    assert 21 in whole
    assert 21 not in _ids("a embedding:big cat")


# ----------------------------------------------------------------------------------------- the mask

def _text_indexes(length):
    positions = torch.arange(length)
    zeros = torch.zeros_like(positions)
    return torch.stack((positions, zeros, zeros)).unsqueeze(0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [1, 7, 32])
def test_a_text_prompt_mask_is_the_reference_causal_mask(length, dtype):
    # conditioning.py:210-218 over distinct temporal indices is model.py:423-427's own text mask.
    got = block_causal_mask(_text_indexes(length), dtype=dtype)
    assert got.shape == (1, 1, length, length) and got.dtype == dtype
    assert torch.equal(got[0, 0], torch.full((length, length), float("-inf"), dtype=dtype).triu(1))


def test_an_image_block_sees_itself_in_both_directions():
    # same temporal index = same block = bidirectional; a later position never sees an earlier one's
    # future. This is the rule that lets one reference image's grid attend itself.
    time = torch.tensor([0, 0, 0, 1, 2, 2])
    zeros = torch.zeros_like(time)
    mask = block_causal_mask(torch.stack((time, zeros, zeros)).unsqueeze(0), dtype=torch.float32)
    assert torch.isfinite(mask[0, 0]).tolist() == [
        [True, True, True, False, False, False],
        [True, True, True, False, False, False],
        [True, True, True, False, False, False],
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
        [True, True, True, True, True, True],
    ]
    assert mask[0, 0, 0, 0] == 0 and mask[0, 0, 0, 3] == float("-inf")


# -------------------------------------------------------------------------------------- the branch

def test_the_branch_returns_one_k_and_one_v_per_block():
    keys, values, time = _tiny().preprocess_prefix(
        torch.randint(0, 151936, (1, 7), generator=torch.Generator().manual_seed(0)))
    assert len(keys) == len(values) == 3
    assert all(k.shape == (1, 1, 7, 128) for k in keys)
    assert all(v.shape == (1, 1, 7, 128) for v in values)
    assert time.tolist() == [7]


def test_two_prompts_of_one_length_share_a_pass_and_match_their_solo_runs():
    # no padding, so equal lengths can share the pass — but only if sharing changes nothing.
    tiny = _tiny()
    ids = torch.randint(0, 151936, (2, 5), generator=torch.Generator().manual_seed(1))
    batch_keys, batch_values, batch_time = tiny.preprocess_prefix(ids)
    for row in (0, 1):
        keys, values, time = tiny.preprocess_prefix(ids[row:row + 1])
        # allclose, not equal: a batched SDPA pass sums in a different order, and the drift was
        # measured at 7.2e-07 on float32 at width 32 — nothing to do with what is being asserted.
        assert all(torch.allclose(a[row], b[0], atol=1e-5, rtol=0)
                   for a, b in zip(batch_keys, keys))
        assert all(torch.allclose(a[row], b[0], atol=1e-5, rtol=0)
                   for a, b in zip(batch_values, values))
        assert time.tolist() == [5] and batch_time.tolist() == [5, 5]
    assert not torch.allclose(batch_keys[0][0], batch_keys[0][1], atol=1e-5)   # the two rows differ


def test_the_compute_dtype_reaches_the_prefix():
    tiny = _tiny(num_layers=2).to(torch.bfloat16)
    keys, _, _ = tiny.preprocess_prefix(
        torch.randint(0, 151936, (1, 6), generator=torch.Generator().manual_seed(2)),
        compute_dtype=torch.bfloat16)
    assert keys[0].dtype == torch.bfloat16 and keys[0].shape == (1, 1, 6, 128)


# ------------------------------------------------------------------------ the 4-bit text side

ROT = 16          # regular_hadamard needs a power of 4, and 16 divides the tiny width — the released
                  # file's 64 does not, so the codes' round-trip here is the arithmetic, not the file's basis


def _int8_round_trip(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One weight through the file's own precision: dense → int8 codes (one code a byte) → the dense
    decode the matmul sees."""
    conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": ROT}
    q, s = quantize_int8_convrot(w, rot=ROT)
    return q, dequantize_int8_convrot(q, s, conf, out_dtype=torch.float32).float()


def _nf4_round_trip(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One weight through the online 4-bit a small card's plan rests on: dense → bnb NF4 (two codes a
    byte, one fp32 absmax per 64) → the dense decode the matmul sees."""
    pytest.importorskip("bitsandbytes")
    import bitsandbytes as bnb
    p = bnb.nn.Params4bit(w, requires_grad=False, quant_type="nf4")
    p = p._quantize("cpu")
    return p, bnb.functional.dequantize_4bit(p, p.quant_state, quant_type="nf4").float()


def _quantised_copy(branch, kind: str):
    """The branch with every Linear's weight replaced by the dequantised form of its quant — the values
    the matmul sees, so the drift measures the quant, not a forward through a kernel."""
    out = copy.deepcopy(branch)
    for m in out.modules():
        if isinstance(m, torch.nn.Linear):
            _, d = (_int8_round_trip(m.weight.detach()) if kind == "int8" else _nf4_round_trip(m.weight.detach()))
            m.weight.data = d
    return out


def test_nf4_packs_two_codes_a_byte_and_halves_the_weight():
    """The footprint arithmetic behind the 8 GB answer: on the released branch, 16.25 GiB dense, 8.13 GiB
    as the file's own int8 codes, 5.05 GiB under the online 4-bit — only the last fits, and it fits
    because bnb stores two 4-bit codes a byte where int8 stores one. On one weight here, with the
    packing trap pinned: read the wrong way and a `dequantize()` hands back half the values."""
    w = torch.randn(64, 128, dtype=torch.float32)
    packed, dense = _nf4_round_trip(w)
    codes, _ = _int8_round_trip(w)
    assert packed.numel() * 2 == w.numel()                    # two codes a byte
    assert codes.numel() == w.numel()                          # one code a byte
    assert packed.numel() < codes.numel()                      # the ladder 5.05 < 8.13 sits on
    assert dense.shape == w.shape                              # and the decode is the whole weight, not half


def test_every_weight_loses_less_to_the_codes_than_to_the_4bit():
    """Per weight, the file's own precision beats the online 4-bit by an order of magnitude: measured on
    the released branch's 296 weights, the codes round-trip at 0.03% mean error (0.04% worst) and the
    4-bit at 9.31% (11.31% worst). The same ordering here on the tiny branch's 21 Linears — a quant that
    flips it, or a decode that drifts past the band, has changed what every picture is conditioned on."""
    branch = _tiny().float()
    linears = [m for m in branch.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 21                                  # 7 in each of the three blocks
    for i, m in enumerate(linears):
        w = m.weight.detach()
        _, d8 = _int8_round_trip(w)
        _, d4 = _nf4_round_trip(w)
        e8 = float((d8 - w).norm() / w.norm())
        e4 = float((d4 - w).norm() / w.norm())
        assert e8 < e4, (i, e8, e4)
        assert e8 < 0.02, (i, e8)
        assert e4 < 0.20, (i, e4)


def test_the_4bit_conditioning_drifts_further_than_the_codes_and_keeps_the_contract():
    """The user-facing number, on synthetic pieces: how far one prompt's conditioning moves. Measured on
    the released branch (per-block means): the codes 0.88% on the keys and 1.28% on the values against
    the dense reference; the 4-bit 14.63% and 20.79%. The ordering is what a small card's plan rests on —
    the 4-bit is the one that fits 8 GB — and the contract must not move with it: same blocks, same
    shapes, same time. Against the codes the 4-bit drifts the same as against the dense reference,
    because the codes are the floor."""
    branch = _tiny().float()
    ids = torch.randint(0, 151936, (1, 7), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        dk, dv, dt = branch.preprocess_prefix(ids)
        ik, iv, it = _quantised_copy(branch, "int8").preprocess_prefix(ids)
        nk, nv, nt = _quantised_copy(branch, "nf4").preprocess_prefix(ids)

    assert len(dk) == len(ik) == len(nk) == 3
    assert all(k.shape == n.shape for k, n in zip(dk, nk))
    assert torch.equal(dt, it) and torch.equal(dt, nt)

    def drift(a, b):
        return float(sum((x - y).norm() / x.norm() for x, y in zip(a, b)) / len(a))

    assert drift(dk, ik) < drift(dk, nk) and drift(dv, iv) < drift(dv, nv)
    assert drift(dk, ik) < 0.02 and drift(dv, iv) < 0.02        # the codes stay near the reference
    assert drift(dk, nk) < 0.20 and drift(dv, nv) < 0.20        # the 4-bit stays usable
    assert abs(drift(dk, nk) - drift(ik, nk)) < 0.02 and abs(drift(dv, nv) - drift(iv, nv)) < 0.02


# ------------------------------------------------------------------- the naming and the DiT contract

_META_SUFFIXES = (".comfy_quant", ".weight_scale")


def _layer_index(name):
    # layers.<N> -> layers.0, so the 42 layers of the fixture and the 2 of the tree collapse onto
    # one pattern set.
    parts = name.split(".")
    for index, part in enumerate(parts[:-1]):
        if part == "layers" and parts[index + 1].isdigit():
            parts[index + 1] = "0"
    return ".".join(parts)


def _not_built(name):
    # the three parts of the branch encoding never reads — see the module docstring of text_model.py.
    return (name == "language_model.model.norm.weight"
            or name.startswith("language_model.lm_head.")
            or name.startswith("vision_model."))


def test_the_branch_covers_every_understanding_name_in_the_released_file():
    names = [n for n in open(DIT_NAMES, encoding="utf-8").read().splitlines() if n]
    expected = {_layer_index(n) for n in names
                if key_branch(n) == "understanding"
                and not n.endswith(_META_SUFFIXES) and not _not_built(n)}
    built = {_layer_index(n) for n in _tiny(num_layers=2).state_dict()}
    assert expected == built
    assert "language_model.model.layers.0.self_attn.k_proj.weight" in built


def test_the_conditioning_names_are_what_the_dit_reads():
    conditioning = prompts.encode_conditioning(_tokenizer(), _tiny(num_layers=2), ["a cat"])[0]
    assert set(conditioning) == {"prefix_keys", "prefix_values", "prefix_time"}
    assert set(conditioning) <= set(inspect.signature(
        SenseNovaGenTransformer2DModel._forward).parameters)


def test_one_conditioning_per_caption_and_never_padded():
    # the MOSS #221 lesson: a padded batch is slower and changes the pictures. One caption, one
    # conditioning, each with its own length — including the empty one, which is shorter still.
    tok, tiny = _tokenizer(), _tiny(num_layers=2)
    captions = ["a cat", "hello world big cat an image", ""]
    conditioning = prompts.encode_conditioning(tok, tiny, captions)
    assert len(conditioning) == len(captions)
    lengths = set()
    for caption, item in zip(captions, conditioning):
        length = len(prompts.prompt_input_ids(tok, caption))
        lengths.add(length)
        assert item["prefix_keys"][0].shape == (1, 1, length, 128)
        assert item["prefix_values"][0].shape == (1, 1, length, 128)
        assert item["prefix_time"].tolist() == [length]
    assert len(lengths) == 3


def test_the_branch_form_follows_the_card():
    # the rule the 8 GB row rests on: the codes where the card can hold them, the online 4-bit below.
    # On the sizes the planner prices, an 8 GiB card takes the 4-bit and a 12 GiB card keeps the codes.
    from fizgig.sensenova.driver import _branch_at_4bit
    assert _branch_at_4bit(8.0)
    assert not _branch_at_4bit(12.0)
    assert not _branch_at_4bit(16.0)
