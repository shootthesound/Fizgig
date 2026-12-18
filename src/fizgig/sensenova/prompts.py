# This file is derived from ComfyUI (https://github.com/comfyanonymous/ComfyUI), Copyright (C) comfyanonymous and
# the ComfyUI contributors, which is licensed under the GNU General Public License v3.0. This file therefore stays
# under GPL-3.0 and is not covered by Fizgig's Apache-2.0 licence. See docs/THIRD_PARTY_NOTICES.md (ComfyUI).
"""SenseNova U1.6 — the prompt side: the card, the two prompt forms, and the token stream they become.

Port source, at ComfyUI ``84cae5763``: ``comfy/text_encoders/sensenova.py`` — ``SYSTEM_MESSAGE``
(:21-39), ``_generation_prompt_parts`` (:56-69), ``build_generation_prompt`` (:71-73),
``build_unconditional_prompt`` (:75-76) and ``SenseNovaTokenizer.tokenize_with_weights``
(:144-179), whose tokenisation rules the flow below reproduces part for part.

``SYSTEM_MESSAGE`` is copied byte-exact, and the copy is the risk this file carries. It is 1,175
characters of prose (measured on the copy below) that the model was trained with, it is the first few
hundred tokens of every conditioning the family produces, and the ``<think></think>`` it names carries
**no** newline inside it — the one detail a first attempt corrupted and never fixed. A paraphrase, a
re-wrapped line or a stray newline is not a style difference: it changes the prefix K/V, which changes
every picture, silently, with no key-mismatch to report. ``checks/test_sensenova_text_side.py``
therefore replays the card, both assistant turns and the unconditional prompt as golden literals that
were pulled out of the reference source with ``ast`` at port time — the check never retypes them, and
it never reads a path that exists only on the author's box.

The two forms (``_generation_prompt_parts``): the assistant turn is ``"<think>\\n"`` when thinking and
``"<think>\\n\\n</think>\\n\\n<img>"`` when not. The non-thinking form is the port's default, and it is
the one the released workflow renders with — the thinking *pass* is deferred, but the form
itself is just the prompt string, so both are here and neither is a stub.

What is deliberately not ported, all of it outside PR 1's scope:

* The interleave mode and ``INTERLEAVE_SYSTEM_MESSAGE`` (:41-53, the "Generate Text" card) — the
  ``mode`` argument of the reference's parts builder exists only to choose between the two cards, and
  nothing in this family reaches the second one.
* ``SenseNovaQwen2Tokenizer.from_pretrained``'s injection (:79-108) — 13 named extras plus 254
  ``<FAKE_PAD_n>`` added in code because ComfyUI's bundled ``qwen25_tokenizer`` has no
  ``added_tokens.json``. This family loads the vendor repo, whose 293 added ids run 151643 → 151936,
  exactly the embedding's row count. Injecting them by hand on top of a
  file that already carries them would either collide or duplicate.
* Prompt enhancement — the released template's second text encoder is a `text_encoder_builds`
  candidate, and whether this family's loader should accept that build at all is unjudged.
* Word ids and weights (``return_word_ids``) — the house ``encode_text`` contract takes a caption and
  returns conditioning, and nothing downstream reads a weight.

The tokenizer itself is not loaded here. It is the driver's job, through
``FamilyDriver.from_pretrained`` / ``helper_dir`` on the repo the description's ``helper_files`` names,
because a plain ``Qwen2Tokenizer.from_pretrained`` asks the Hub for an etag on every call and a cached
Qwen tokenizer still fails offline (#397, #174 — ``checks/test_offline_tokenizers.py`` is what keeps
that honest). Everything below takes a tokenizer as an argument for exactly that reason.
"""
import re

from fizgig.sensenova import text_model

# sd1_clip.SDTokenizer's own default (comfy/sd1_clip.py:545), which SenseNovaQwenTokenizer inherits
# (text_encoders/sensenova.py:114-133 sets no override). The reference splits every part on it before
# tokenising (sensenova.py:165) — see _split_segments.
_EMBEDDING_IDENTIFIER = "embedding:"

_SYSTEM_OPEN = "<|im_start|>system\n"
_USER_OPEN = "<|im_start|>user"
_ASSISTANT_OPEN = "<|im_start|>assistant\n"
_IM_END = "<|im_end|>\n"

# The two assistant turns — the two prompt forms, verbatim from the image branch of :56-66.
ASSISTANT_THINKING = "<think>\n"
ASSISTANT_NON_THINKING = "<think>\n\n</think>\n\n<img>"

SYSTEM_MESSAGE = (
    "You are an image generation and editing assistant that accurately understands and executes "
    "user intent.\n\nYou support two modes:\n\n1. Think Mode:\nIf the task requires reasoning, you "
    "MUST start with a <think></think> block. Put all reasoning inside the block using plain text. "
    "DO NOT include any image tags. Keep it reasonable and directly useful for producing the final "
    "image.\n\n2. Non-Think Mode:\nIf no reasoning is needed, directly produce the final image.\n\n"
    "Task Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n"
    "- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\n"
    "B. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n"
    "- Preserve all unspecified attributes unless explicitly changed.\n\n"
    "General Rules:\n"
    "- For any visible text in the image, follow the language specified for the rendered text in "
    "the user's description, not the language of the prompt. If no language is specified, use the "
    "user's input language."
)


def generation_prompt_parts(text, thinking=False, system_prompt=None):
    """The three parts of a generation prompt (``_generation_prompt_parts``'s image branch, :56-66).

    Joined in order they are the whole token stream: the system card between ``<|im_start|>system``
    and ``<|im_end|>``, the user turn after a bare newline, the assistant turn opening on
    ``<|im_start|>assistant\\n`` plus the form's marker. A caller-supplied ``system_prompt`` replaces
    the card — ``system_prompt or system``, so an empty one falls back to the reference card rather
    than encoding a prompt with no system message at all.
    """
    system = system_prompt or SYSTEM_MESSAGE
    assistant = ASSISTANT_THINKING if thinking else ASSISTANT_NON_THINKING
    return (
        f"{_SYSTEM_OPEN}{system}{_IM_END}{_USER_OPEN}",
        "\n" + text,
        f"{_IM_END}{_ASSISTANT_OPEN}{assistant}",
    )


def build_generation_prompt(text, thinking=False, system_prompt=None):
    """The whole prompt as one string — ``"".join(parts)``, as ``build_generation_prompt`` does (:71-73)."""
    return "".join(generation_prompt_parts(text, thinking=thinking, system_prompt=system_prompt))


def build_unconditional_prompt():
    """What the reference tokenises for an empty caption (:75-76) — and so what PR 1's CFG negative
    branch is, since the released template's negative ``CLIPTextEncode`` carries ``""``.

    Note what is *not* in it: no system card. The reference reaches this string only when the caption
    is empty, thinking is off and no system prompt was supplied — ``tokenize_with_weights``'s
    ``elif text or thinking or kwargs.get("system_prompt")`` (:151) — so an empty caption is not the
    same conditioning as a whitespace one.
    """
    return f"{_USER_OPEN}\n{_IM_END}{_ASSISTANT_OPEN}<img>"


def _escape_important(text):
    """``sd1_clip.escape_important`` (:372-375), reproduced rather than paraphrased."""
    text = text.replace("\\)", "\0\1")
    text = text.replace("\\(", "\0\2")
    return text


def _unescape_important(text):
    """``sd1_clip.unescape_important`` (:377-380). The pair is not the identity: a caption's literal
    ``\\(`` / ``\\)`` reaches the tokenizer as ``(`` / ``)``. That is the reference's behaviour for
    this family — ``tokenize_with_weights`` applies the pair to every part (:163) — so a port that
    skipped it would tokenise such a caption to different ids, and nothing downstream would know."""
    text = text.replace("\0\1", ")")
    text = text.replace("\0\2", "(")
    return text


def _split_segments(part):
    """SDTokenizer's segmentation, kept even though the port has no textual-inversion embeddings.

    A zero-width split at every whitespace-preceded ``embedding:`` — the reference's own comment at
    ``sensenova.py:164-165`` says exactly why it is there. It is not decoration: a caption containing
    ``" embedding:"`` is tokenised as two segments by the reference and as one by a port that omits
    it, and Qwen's byte-level BPE does not guarantee the two concatenate to the same ids.
    """
    return re.split(r"(?<=\s)(?={})".format(re.escape(_EMBEDDING_IDENTIFIER)), part)


def prompt_input_ids(tokenizer, text, thinking=False, system_prompt=None):
    """A caption as the reference tokenises it — the id stream whose prefix K/V the DiT is conditioned on.

    Three rules carried over from ``tokenize_with_weights`` (:144-172), each of them load-bearing:

    * every part encodes with ``add_special_tokens=False`` (:169-171), and the empty caption is the
      unconditional prompt rather than the template with an empty user turn (:149-159);
    * ``split_special_tokens`` is on for the user part only (``index == 1``, :170) — the template may
      introduce protocol ids, user text may not, so a caption that types ``<img>`` gets it tokenised
      as the characters it is written from, not as id 151670;
    * the parts go through ``unescape_important(escape_important(part))`` and the segment split above.

    An unregistered special is not silently absorbed: it tokenises to its constituent pieces, so the
    difference shows up in the ids, which is the failure mode the check asserts on (:169-171, under
    the reference's own comment at :168 — only the template may introduce protocol ids).
    """
    if text or thinking or system_prompt:
        parts = generation_prompt_parts(text, thinking=thinking, system_prompt=system_prompt)
    else:
        parts = (build_unconditional_prompt(),)
    ids = []
    for index, part in enumerate(parts):
        part = _unescape_important(_escape_important(part))
        for segment in _split_segments(part):
            ids.extend(tokenizer.encode(segment, add_special_tokens=False,
                                        split_special_tokens=index == 1))
    return ids


def encode_conditioning(tokenizer, model, captions, thinking=False, system_prompt=None,
                        compute_dtype=None, references=None):
    """Captions → one conditioning dict each: the prefix K/V the DiT reads.

    The flow in full — system card plus user text through the tokenizer, the ids through the
    understanding branch, the branch's per-block K/V handed over as the DiT's conditioning. The dict's
    keys are exactly the three named arguments ``SenseNovaGenTransformer2DModel._forward`` takes
    (``model.py:476``), so the conditioning can be splatted straight in; the check asserts that
    against the DiT's own signature rather than against this sentence.

    One caption, one dict — never a padded batch. The prefix is concatenated into the DiT's attention
    with no key mask, so padding would have every picture attend the padding, and the house has been
    through this with MOSS (#221): the run gets slower *and* the pictures change. Two captions of the
    same length can share a pass (``preprocess_prefix`` handles a batch), but that is an optimisation
    nobody has measured, so the flow is one caption at a time and each conditioning stands alone.

    ``model`` is any object whose ``preprocess_prefix`` takes what ``text_model.prefix_arguments``
    returns plus ``compute_dtype`` — in practice ``text_model.SenseNovaUnderstandingModel``, injected so
    a check can drive the flow with a synthetic tiny encoder instead of the 8B branch.

    ``references`` is the edit arm: one list of uint8 ``(H, W, 3)`` pictures per caption, each already
    at the size its latent uses (``families/driver.py:289``). Each caption's ids are expanded with one
    image block per picture and the pictures go through the branch's vision tower, so the conditioning
    is the same three names with the picture inside them — the flow in ``text_model.prefix_arguments``,
    which is the port's ``prepare_prefix_inputs``.
    """
    conditioning = []
    for index, caption in enumerate(captions):
        ids = prompt_input_ids(tokenizer, caption, thinking=thinking, system_prompt=system_prompt)
        arguments = text_model.prefix_arguments(ids, references[index] if references else None,
                                               compute_dtype)
        keys, values, time = model.preprocess_prefix(**arguments, compute_dtype=compute_dtype)
        conditioning.append({"prefix_keys": keys, "prefix_values": values, "prefix_time": time})
    return conditioning
