"""SenseNova U1.6 (fizgig/sensenova): the four parity points, each measured against the reference
implementation running in this process - token ids, one model prediction, the sigma schedule and the
resolution-dependent noise scale. CPU, synthetic inputs, no model files; the two token flows are also
replayed over the vendor's own vocabulary, read from the local Hugging Face cache where it is present
and never downloaded.

The rule this file exists to satisfy is the CHECKLIST's (docs/drivers/CHECKLIST.md:29 and :129):
"Compare stage by stage (text conditioning, one model prediction, the sigma schedule) from identical
inputs. If your model code isn't the reference's code, compare in fp32." Both sides here run in the
same process over the same tensors, and **every comparison in this file is float32** - including the
model prediction. Nothing here is a bf16 comparison and nothing here should be read as one: two
correct bf16 implementations can sit 1-2% apart per step, and this file would not notice.

The reference is the ComfyUI checkout at 84cae5763 - its `comfy/ldm/sensenova/`,
`comfy/text_encoders/sensenova.py` and `comfy/model_sampling.py`; where it lives is resolved by
`_reference_root` below. The port is `fizgig.sensenova`. Reference values are read from the reference
at run time - from its functions, its classes and its objects - never typed in from memory; the only
literals in this file are inputs (captions, sizes, seeds, tolerances) and the synthetic vocabulary the
token comparison runs on.

Measured 2026-12-04 on the tiny configuration `_tiny_models` builds (one block, float32, CPU, weights
seeded 3, inputs seeded 7): every stage the two implementations share - the interleaved rope helper,
the patch embedding, both time embedders, the 3-axis mRoPE, the Q/K/V projections, the MLP, both block
norms and the pixel head - matches the reference at 0.000e+00, and the attention matches at 2.682e-07
(the two sides take different routes to grouped-query attention). The composed prediction did not when
this port was written: the block handed its attention the raw residual stream instead of
`input_layernorm`'s output, and that one omission moved the prediction 5.827e-01 at 64x64 against a
peak of 13.26 and 9.068e-01 at 100x68 against 13.37. It is closed - src/fizgig/sensenova/model.py:415-420
applies the norm the way the reference wires it - and the prediction now matches at 1.431e-06 and
3.815e-06, which is the attention route's own drift; the counterfactual stays on the record in
`test_the_block_wired_with_its_input_layernorm_matches_the_reference_block`.

What this file does NOT settle, and why - everything parity-related that this box cannot close:

  * **The render.** Same noise, same prompt, same steps and CFG in both; the picture-level diff.
    Needs the card.

The vendor vocabulary is settled where the machine carries it: the last test in section 1 replays both
flows over the cached snapshot of the vendor repo (its 293 added ids run 151643-151936), which is the
step the synthetic tokenizer can only imitate. ComfyUI's bundled `qwen25_tokenizer` is not a
substitute - it carries no `added_tokens.json`, which is why the reference injects 13 named extras
and 254 fake pads in code (comfy/text_encoders/sensenova.py:87-110) while the vendor repo ships them
as vocabulary, and why the port loads the vendor repo. Where the cache is absent, that test skips.
"""

import os
import re
import sys
import types
from types import SimpleNamespace

import pytest
import torch

# ------------------------------------------------------------------------------------ the reference

def _reference_root():
    """Where the ComfyUI checkout this check compares against lives, skipping the module if there isn't one.

    It is pinned to /work/comfyui at 84cae5763. `FIZGIG_COMFYUI_REF` is authoritative when it is
    set - for anyone whose clone sits elsewhere - and a set-but-invalid value is an error rather than
    a silent fallback: comparing against some other tree would produce a green run that means nothing.
    With the variable unset the pinned path is used. Absent both the module skips, which is not a run
    that quietly proved nothing - every comparison in this file is the reference against the port, so
    there is no partial run that could pass, and a machine that has never carried the reference should
    get through the rest of the suite instead of dying here. The skip says in so many words how to
    make the file live.
    """
    configured = os.environ.get("FIZGIG_COMFYUI_REF")
    if configured is not None:
        if os.path.isdir(os.path.join(configured, "comfy", "ldm", "sensenova")):
            return configured
        raise RuntimeError(
            "FIZGIG_COMFYUI_REF={} is not a ComfyUI checkout carrying the SenseNova family "
            "(no comfy/ldm/sensenova beneath it)".format(configured))
    if os.path.isdir("/work/comfyui"):
        return "/work/comfyui"
    pytest.skip("no ComfyUI reference checkout (84cae5763) on this machine - set FIZGIG_COMFYUI_REF to "
                "its root, or have it at /work/comfyui, and the parity comparisons run",
                allow_module_level=True)


_COMFYUI = _reference_root()
if _COMFYUI not in sys.path:
    sys.path.insert(0, _COMFYUI)

# comfy.cli_args parses sys.argv the moment it is imported (comfy/cli_args.py:287-290) and under pytest
# that argv is pytest's own, so an unrelated "-q" would be read as a server flag. ComfyUI's own
# SenseNova test helper makes the same call, and then forces the CPU path with args.cpu = True
# (tests-unit/comfy_test/sensenova_test_utils.py:1-13) - which is also what keeps model_management's
# import-time VRAM probe (comfy/model_management.py:341) off the CUDA driver on a box where creating a
# context fails. Same two moves, in the same order, for the same reasons.
import comfy.options

comfy.options.args_parsing = False

# comfy_aimdo is ComfyUI's VRAM-streaming extension. The reference checkout builds it for its own
# interpreter (its venv is python 3.12; this repo's venv is 3.14), so it cannot be imported here - and
# every path that reaches into it is behind a CUDA device: model_prefetch.make_prefetch_queue returns
# None once model_management.is_device_cpu(device) is true (comfy/model_prefetch.py:29-33),
# malloc_graph_enabled requires is_device_cuda (comfy/model_prefetch.py:58-62), and each comfy_aimdo.*
# call sits inside one of those. Stubbing the package therefore removes nothing a CPU forward runs;
# the numeric path - attention, rope, norms, embedders, head - stays the reference's own code.
for _stub_name in ("comfy_aimdo", "comfy_aimdo.host_buffer", "comfy_aimdo.malloc_graph",
                   "comfy_aimdo.model_mmap", "comfy_aimdo.model_vbar", "comfy_aimdo.storage",
                   "comfy_aimdo.torch", "comfy_aimdo.vram_buffer"):
    if _stub_name in sys.modules:
        continue
    _stub = types.ModuleType(_stub_name)
    if _stub_name == "comfy_aimdo":
        _stub.__path__ = []          # so `import comfy_aimdo.<x>` finds the stubs above instead of disk
    sys.modules[_stub_name] = _stub

# comfy_kitchen.int8_decode is the int8 text-generation KV cache; comfy/text_encoders/llama.py:10
# imports it at the top of a module the DiT needs, and this repo's comfy-kitchen 0.2.31 predates it.
# Nothing in a DiT forward constructs one, so the stub only has to exist.
try:
    import comfy_kitchen.int8_decode    # noqa: F401
except ModuleNotFoundError:
    _int8_decode = types.ModuleType("comfy_kitchen.int8_decode")

    class _Int8DecodeCache:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("comfy_kitchen.int8_decode is stubbed for the CPU parity check")

    setattr(_int8_decode, "Int8DecodeCache", _Int8DecodeCache)
    sys.modules["comfy_kitchen.int8_decode"] = _int8_decode

from comfy.cli_args import args as _comfy_args

_comfy_args.cpu = True

import comfy.ops
import comfy.sd1_clip
import comfy.ldm.sensenova.model as ref_model
import comfy.ldm.sensenova.sampling as ref_sampling
import comfy.text_encoders.sensenova as ref_text
from fizgig.sensenova import model as port_model
from fizgig.sensenova import prompts
from fizgig.sensenova import sampling

# --------------------------------------------------------------------------------------- comparisons

def _first_mismatch(left, right, atol=0.0, rtol=0.0):
    """The first index where two sequences of numbers part company beyond `atol`/`rtol`, or None.

    Every equality assertion in this file names the offending index, because "these two differ" is
    not something a reader can act on and "entry 23 of 1051" is.
    """
    if len(left) != len(right):
        return min(len(left), len(right))
    for index, (a, b) in enumerate(zip(left, right)):
        if abs(a - b) > atol + rtol * abs(b):
            return index
    return None


def _first_mismatch_tensor(left, right, atol):
    """The same for two tensors: the flat index of the worst offender, or None."""
    if left.shape != right.shape:
        return "shape {} vs {}".format(tuple(left.shape), tuple(right.shape))
    gap = (left.float() - right.float()).abs()
    if bool((gap <= atol).all()):
        return None
    return int(gap.reshape(-1).argmax().item())


# ------------------------------------------------------------------ 1. the token ids, over one tokenizer

def _reference_embedding_identifier():
    """The reference's segmentation marker, read out of its own source rather than retyped.

    `sd1_clip.SDTokenizer.__init__`'s default (comfy/sd1_clip.py:545), which
    `SenseNovaQwenTokenizer` inherits untouched - its constructor
    (comfy/text_encoders/sensenova.py:114-133) passes no override - and which `tokenize_with_weights`
    then splits every part on (comfy/text_encoders/sensenova.py:164-168).
    """
    path = os.path.join(_COMFYUI, "comfy", "sd1_clip.py")
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = re.match(r"\s*self\.embedding_identifier\s*=\s*[\"']([^\"']+)[\"']", line)
            if match:
                return match.group(1)
    raise RuntimeError("no embedding_identifier default found in " + path)


class _SyntheticTokenizer:
    """A deterministic string-to-id tokenizer, shared by both flows.

    The token point can only be pinned over a tokenizer the check builds itself: the vendor's
    vocabulary is not on this box (see the module docstring). What is still genuinely
    compared is the thing the port had to reproduce - the calls. `prompts.prompt_input_ids` and
    `SenseNovaTokenizer.tokenize_with_weights` must pick the same parts, escape them the same way,
    segment them at the same place and pass the same `add_special_tokens` / `split_special_tokens`
    per part; a tokenizer whose ids depend on each of those turns any divergence into different ids.

    Three properties carry that weight, and each is asserted below:

    * Greedy longest-match over a fixed vocabulary, falling back to the byte-level id of a single
      character. `VOCAB` deliberately holds pieces that straddle the boundary the segment split falls
      on, so tokenising "a embedding:cat" whole and tokenising it split at that boundary produce
      different ids - which is what makes the segmentation assertion live rather than decorative.
    * A BOS id prepended only when `add_special_tokens` is true. Neither flow may pass true; the BOS
      is what would show up if one of them did.
    * The protocol strings in `SPECIALS` collapse to a single id only when `split_special_tokens` is
      true, and the reference turns that on for the user part alone (`index == 1`,
      comfy/text_encoders/sensenova.py:169). So a caption that types "<img>" and the template's own
      "<img>" must tokenise differently - in both flows, identically.
    """

    BOS = 0
    SPECIALS = (
        ("<|im_start|>", 151644),
        ("<|im_end|>", 151645),
        ("<|interleave|>", 151648),
        ("<img>", 151670),
        ("</img>", 151671),
        ("<think>", 151676),
        ("</think>", 151677),
    )
    VOCAB = {
        # single characters; anything not listed falls through to the byte-level ids below
        " ": 900, "\n": 901, "<": 902, ">": 903, "|": 904, "/": 905, ".": 906, ",": 907,
        "-": 908, ":": 909, "(": 910, ")": 911, "?": 912, "!": 913, "'": 914, "\"": 915,
        # multi-character pieces. Several straddle the boundary the segment split falls on
        # ("a embedding:" against "a " + "embedding:"), and several straddle whitespace, so which
        # ids a string gets depends on how it was segmented before it reached encode().
        "ing:": 920, " a": 921, "a ": 922, " embedding:": 923, "embedding:": 924,
        "a embedding:": 925, "the ": 926, "cat": 927, "a cat": 929, "on ": 930,
        "mat": 931, "ter": 932, "er": 933, "n ": 934, "in ": 935, "he ": 936, "at ": 937,
    }
    _BYTE_BASE = 1000          # characters not in VOCAB: 1000 + the character's code point

    def encode(self, text, add_special_tokens=False, split_special_tokens=False):
        ids = [self.BOS] if add_special_tokens else []
        if split_special_tokens:
            for piece, special in self._split_specials(text):
                if special is not None:
                    ids.append(special)
                else:
                    ids.extend(self._greedy(piece))
        else:
            ids.extend(self._greedy(text))
        return ids

    def _split_specials(self, text):
        """Leftmost special wins (longest on a tie); the runs between are returned for greedy."""
        pieces = []
        rest = text
        while rest:
            hit, hit_id, hit_at = "", None, -1
            for token, token_id in self.SPECIALS:
                at = rest.find(token)
                if at < 0:
                    continue
                if hit_at < 0 or at < hit_at or (at == hit_at and len(token) > len(hit)):
                    hit, hit_id, hit_at = token, token_id, at
            if hit_at < 0:
                pieces.append((rest, None))
                break
            if hit_at:
                pieces.append((rest[:hit_at], None))
            pieces.append((hit, hit_id))
            rest = rest[hit_at + len(hit):]
        return pieces

    def _greedy(self, text):
        ids = []
        position = 0
        while position < len(text):
            for size in range(self._longest, 1, -1):
                piece = text[position:position + size]
                if len(piece) == size and piece in self.VOCAB:
                    ids.append(self.VOCAB[piece])
                    position += size
                    break
            else:
                one = text[position]
                ids.append(self.VOCAB[one] if one in self.VOCAB else self._BYTE_BASE + ord(one))
                position += 1
        return ids

    @property
    def _longest(self):
        return max(len(piece) for piece in self.VOCAB)


def _reference_ids(tokenizer, caption, identifier):
    """The reference's ids for one caption, in its default flow: `mode` "image", `thinking` False,
    no `skip_template` - the flow `prompts.prompt_input_ids` claims to mirror.

    Only the object the method reads is stubbed (`self.sensenova_u15.tokenizer` and
    `self.sensenova_u15.embedding_identifier`, comfy/text_encoders/sensenova.py:135-173); building a
    real `SenseNovaTokenizer` would load a tokenizer off disk, which this box has none of. The
    method itself - parts, escape, segmentation, per-part kwargs - is the reference's own code.
    """
    stub = SimpleNamespace(sensenova_u15=SimpleNamespace(tokenizer=tokenizer,
                                                        embedding_identifier=identifier))
    tokens = ref_text.SenseNovaTokenizer.tokenize_with_weights(stub, caption)
    return [value[0] for value in tokens["sensenova_u15"][0]]


def test_both_flows_tokenise_a_plain_caption_to_the_same_ids():
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    for caption in ("a cat", "the cat on the mat", "a cat, a mat?", "plain"):
        port_ids = prompts.prompt_input_ids(tokenizer, caption)
        ref_ids = _reference_ids(tokenizer, caption, identifier)
        assert port_ids == ref_ids, (
            "prompt_input_ids({!r}) disagrees with the reference's tokenize_with_weights at index {}"
            .format(caption, _first_mismatch(port_ids, ref_ids)))
        assert len(port_ids) > 50 * len(tokenizer.encode(caption)), \
            "the card alone should dominate this stream"


def test_both_flows_tokenise_the_empty_caption_to_the_same_ids():
    """The empty caption is the unconditional prompt - one part, not three
    (comfy/text_encoders/sensenova.py:159-160, and prompts.build_unconditional_prompt)."""
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    port_ids = prompts.prompt_input_ids(tokenizer, "")
    ref_ids = _reference_ids(tokenizer, "", identifier)
    assert port_ids == ref_ids, (
        "the unconditional prompt tokenises differently from the reference's at index {}"
        .format(_first_mismatch(port_ids, ref_ids)))


def test_both_flows_tokenise_a_caption_that_types_a_protocol_tag():
    """`split_special_tokens` is on for the user part alone, so a caption that types "<img>" gets the
    protocol id while the template's own "<img>" (part 2) stays characters - and both flows must
    agree on which is which."""
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    caption = "a <img> cat"
    port_ids = prompts.prompt_input_ids(tokenizer, caption)
    ref_ids = _reference_ids(tokenizer, caption, identifier)
    assert port_ids == ref_ids, (
        "a caption that types a protocol tag tokenises differently from the reference at index {}"
        .format(_first_mismatch(port_ids, ref_ids)))
    tag = _SyntheticTokenizer.SPECIALS[3][1]          # <img>
    assert port_ids.count(tag) == 1, (
        "expected exactly one protocol id - the one the caption typed, not the template's")
    assert prompts.prompt_input_ids(tokenizer, "a cat").count(tag) == 0, (
        "without the typed tag there must be no protocol id at all")


def test_both_flows_tokenise_across_the_embedding_identifier_segmentation():
    """The reference splits every part at each whitespace-preceded `embedding:` and tokenises the
    segments separately (comfy/text_encoders/sensenova.py:164-168). The synthetic vocabulary holds
    pieces that straddle that boundary, so this only matches if the port splits in the same place."""
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    assert prompts._EMBEDDING_IDENTIFIER == identifier, (
        "the port segments on {!r} where the reference's tokenizer defaults to {!r}"
        .format(prompts._EMBEDDING_IDENTIFIER, identifier))
    for caption in ("a embedding:cat", "a embedding:cat and embedding:mat",
                    "embedding:cat", "no marker here"):
        port_ids = prompts.prompt_input_ids(tokenizer, caption)
        ref_ids = _reference_ids(tokenizer, caption, identifier)
        assert port_ids == ref_ids, (
            "the segmentation of {!r} differs from the reference's at index {}"
            .format(caption, _first_mismatch(port_ids, ref_ids)))
    # ... and the segmentation has to be observable through this tokenizer, or the loop above is
    # vacuous: the same text tokenised whole must NOT give the segmented ids.
    whole = tokenizer._greedy("a embedding:cat")
    segments = tokenizer._greedy("a ") + tokenizer._greedy("embedding:cat")
    assert whole != segments, (
        "the synthetic vocabulary does not make the segmentation observable: {!r} == {!r}"
        .format(whole, segments))


def test_neither_flow_adds_special_tokens_to_any_part():
    """Both flows must pass `add_special_tokens=False` everywhere. The synthetic tokenizer would
    prepend a BOS if either of them didn't, so the BOS is the tripwire - and this asserts the
    tripwire is live before trusting the absence."""
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    assert tokenizer.encode("a cat", add_special_tokens=True)[0] == tokenizer.BOS, (
        "the synthetic tokenizer's BOS is not live, so the check below proves nothing")
    for caption in ("", "a cat", "a embedding:cat"):
        port_ids = prompts.prompt_input_ids(tokenizer, caption)
        assert tokenizer.BOS not in port_ids, "the port added special tokens to {!r}".format(caption)
        assert tokenizer.BOS not in _reference_ids(tokenizer, caption, identifier), (
            "the reference added special tokens to {!r}".format(caption))


def test_the_important_token_escape_pair_is_the_reference_s():
    """`escape_important` / `unescape_important` run around every part, so a caption holding a
    literal "\\(" reaches the tokenizer as "(" on both sides (comfy/sd1_clip.py:372-380, and
    prompts._escape_important)."""
    for text in ("a (cat)", "a \\(cat\\)", "no parens", "\\(\\)\\)\\(", "embedding:(cat)"):
        assert prompts._escape_important(text) == comfy.sd1_clip.escape_important(text), text
    # The round trip is the identity only where nothing is escaped twice: a caption that already
    # carries "\\(" is escaped to "\\\\(" and comes back as "(" - the reference's pair behaves the
    # same way (comfy/sd1_clip.py:372-380), so this is the pair's contract, not a port quirk.
    for text in ("a (cat)", "no parens", "embedding:(cat)", "(a)(b)"):
        escaped = prompts._escape_important(text)
        assert prompts._unescape_important(escaped) == text, text
        assert comfy.sd1_clip.unescape_important(escaped) == text, text
    tokenizer = _SyntheticTokenizer()
    identifier = _reference_embedding_identifier()
    caption = "a \\(cat\\) on the mat"
    port_ids = prompts.prompt_input_ids(tokenizer, caption)
    ref_ids = _reference_ids(tokenizer, caption, identifier)
    assert port_ids == ref_ids, (
        "a caption with escaped parentheses tokenises differently from the reference at index {}"
        .format(_first_mismatch(port_ids, ref_ids)))


def _vendor_tokenizer():
    """The vendor tokenizer, read from the local Hugging Face cache - never from the Hub.

    The tests above pin the two flows over a synthetic vocabulary, so no id they produce is the
    vendor's; this is the step that closes that gap. The cached snapshot's own folder is used rather
    than the repo id: `from_pretrained(repo_id)` phones the Hub for an etag on every call, and since
    transformers 4.57 a large-vocabulary Qwen loader asks the Hub whether the repo is a Mistral model
    unless the source is a local directory - so a cached Qwen tokenizer still failed offline (#174).
    No check may download anything, so where the machine carries no such cache this skips, which is
    the `_reference_root` shape: the flows stay pinned synthetically rather than the file dying.
    """
    from fizgig.utils.hf_cache import cached_snapshot_dir
    from transformers import Qwen2Tokenizer
    folder = cached_snapshot_dir("sensenova/SenseNova-U1.6-8B-MoT")
    if folder is None:
        pytest.skip("no cached vendor tokenizer (sensenova/SenseNova-U1.6-8B-MoT) under the Hugging Face "
                    "cache - the two flows are pinned over the synthetic vocabulary above; this arm "
                    "replays them on the vendor's own")
    return Qwen2Tokenizer.from_pretrained(folder)


def test_the_vendor_tokenizer_maps_the_flows_to_the_same_ids():
    """The port's flow and the reference's, over the vocabulary the family actually conditions on.

    Four captions: a plain one, the empty caption (the unconditional prompt - one part, not three),
    one that types a protocol tag, and a long one that runs the card's BPE merges well past the first
    hundred tokens. Exact equality, as everywhere in this file - these ids are what every conditioning
    is built from.

    What the vendor vocabulary adds over the synthetic one is named here rather than pinned in an
    assertion, because a check's literals are inputs (checks/AGENTS.md): the per-call
    `split_special_tokens` splits specials into pieces, so a typed "<img>" in the user part reaches
    the model as BPE characters, while the card's own "<img>" - a part the reference never splits -
    stays a single added-token id. Both flows make the identical calls, so they agree either way;
    the measured numbers are written up in the pull request.
    """
    tokenizer = _vendor_tokenizer()
    identifier = _reference_embedding_identifier()
    plain = "a cat"
    long_caption = ("A portrait photograph of a weathered fisherman in a yellow raincoat, standing on "
                    "the bow of a small boat at dawn, gulls wheeling behind him, soft morning light.")
    for caption in (plain, "", "a <img> cat", long_caption):
        port_ids = prompts.prompt_input_ids(tokenizer, caption)
        ref_ids = _reference_ids(tokenizer, caption, identifier)
        assert port_ids == ref_ids, (
            "prompt_input_ids({!r}) disagrees with the reference's tokenize_with_weights at index {} "
            "over the vendor vocabulary".format(caption, _first_mismatch(port_ids, ref_ids)))
    # the card dominates the plain caption's stream, and a longer caption adds to it rather than
    # replacing it - so none of the equalities above is comparing three tokens.
    assert len(prompts.prompt_input_ids(tokenizer, plain)) > 50 * len(tokenizer.encode(plain))
    assert (len(prompts.prompt_input_ids(tokenizer, long_caption))
            > len(prompts.prompt_input_ids(tokenizer, plain)))


# --------------------------------------------------------------------------------- 2. one prediction

# Both DiTs are built from one tiny synthetic configuration. Neither model takes a config object -
# the constants below are module globals the classes read, in __init__ and again at call time - so
# the _tiny_family_constants fixture holds them over both modules for the length of this file and
# puts the real values back at teardown. The real configuration (42 blocks, hidden 4096, 8.17B)
# cannot be instantiated twice in fp32 on this box.
_TINY = dict(NUM_LAYERS=1, INTERMEDIATE_SIZE=256, NUM_HEADS=2, NUM_KV_HEADS=1)

# hidden 4096 is the one constant that has to stay: the pixel head's chain is
# 4096 -PixelShuffle(2)-> 1024 -conv-> 1024 -PixelShuffle(2)-> 256 -conv-> 192 -PixelShuffle(8)-> 3
# and only closes at 4096. head_dim stays 128 for the same kind of reason - the port fixes
# TEMPORAL_DIM / SPATIAL_DIM at import (64 / 32) where the reference recomputes HEAD_DIM // 2 and
# HEAD_DIM // 4 at call time, and both have to land on the same slices. The GQA ratio is 2:1 rather
# than the real 4:1 because what is under test is the port's grouped-query path, not the ratio.
_TINY_SEED_WEIGHTS = 3
_TINY_SEED_INPUTS = 7

_tiny = None


@pytest.fixture(autouse=True, scope="module")
def _tiny_family_constants():
    """Hold the tiny configuration over both modules for exactly as long as this file's tests run.

    Neither side can be handed the configuration - the classes read these names as module globals -
    and they read them at CALL time as well as in __init__: `Attention._project` reshapes with
    `view(batch, length, NUM_HEADS, HEAD_DIM)` (src/fizgig/sensenova/model.py:366), long after the
    modules were built. Restoring the real values after construction therefore leaves a one-block
    model that reshapes its projections for 32 heads and dies on the first forward, which is exactly
    what an earlier revision of this file did. They are restored at teardown, so no other check in
    the suite - which may build the real family in the same process - ever sees the tiny one.
    """
    saved = [(module, name, getattr(module, name))
             for module in (port_model, ref_model) for name in _TINY]
    for module in (port_model, ref_model):
        for name, value in _TINY.items():
            setattr(module, name, value)
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def _build_tiny_models():
    """Both DiTs, from one tiny configuration and one shared weight set.

    `comfy.ops.manual_cast` is the ops set ComfyUI picks for a manually cast model
    (comfy/model_base.py:189); its Linear / Conv2d / RMSNorm are torch.nn subclasses that only
    diverge when a weight hook or a cast is in play, which at fp32 on CPU they are not. The port's
    state dict then loads into the reference strictly, so both sides run the same numbers.
    """
    torch.manual_seed(_TINY_SEED_WEIGHTS)
    port = port_model.SenseNovaGenTransformer2DModel()
    ref = ref_model.SenseNovaU15(dtype=torch.float32, device=torch.device("cpu"),
                                 operations=comfy.ops.manual_cast)
    ref.load_state_dict(port.state_dict(), strict=True)
    return port, ref


def _tiny_models():
    global _tiny
    if _tiny is None:
        _tiny = _build_tiny_models()
    return _tiny


def _tiny_inputs(height=64, width=64, prefix_length=5):
    """Identical inputs for both sides: one 3-channel pixel batch, one timestep, and a text prefix
    carried as per-block K/V with the position the image starts at."""
    generator = torch.Generator().manual_seed(_TINY_SEED_INPUTS)
    x = torch.randn(1, 3, height, width, generator=generator)
    timesteps = torch.tensor([0.7])
    keys = [torch.randn(1, 1, prefix_length, port_model.HEAD_DIM, generator=generator)]
    values = [torch.randn(1, 1, prefix_length, port_model.HEAD_DIM, generator=generator)]
    prefix_time = torch.tensor([prefix_length], dtype=torch.long)
    return x, timesteps, dict(prefix_keys=keys, prefix_values=values, prefix_time=prefix_time)


def test_the_tiny_dit_and_the_reference_share_one_state_dict():
    port, ref = _tiny_models()
    port_keys, ref_keys = set(port.state_dict()), set(ref.state_dict())
    assert port_keys == ref_keys, (
        "the two state dicts differ: only in the port {}, only in the reference {}"
        .format(sorted(port_keys - ref_keys), sorted(ref_keys - port_keys)))
    for name, shape in (("patch_embed.patch_embedding.weight", (1024, 3, 16, 16)),
                        ("patch_embed.dense_embedding.weight", (4096, 1024, 2, 2)),
                        ("layers.0.self_attn.q_proj.weight", (256, 4096)),
                        ("layers.0.self_attn.k_proj.weight", (128, 4096)),
                        ("layers.0.self_attn.o_proj.weight", (4096, 256)),
                        ("layers.0.self_attn.q_norm.weight", (64,)),
                        ("layers.0.mlp.gate_proj.weight", (256, 4096)),
                        ("layers.0.mlp.down_proj.weight", (4096, 256)),
                        ("layers.0.input_layernorm.weight", (4096,)),
                        ("timestep_embedder.mlp.0.weight", (4096, 256)),
                        ("timestep_embedder.mlp.2.weight", (4096, 4096)),
                        ("head.conv1.weight", (1024, 1024, 3, 3)),
                        ("head.conv2.weight", (192, 256, 3, 3)),
                        ("norm.weight", (4096,))):
        assert tuple(port.state_dict()[name].shape) == shape, name
        assert tuple(ref.state_dict()[name].shape) == shape, name
    assert len(port_keys) == 30, len(port_keys)
    assert sum(p.numel() for p in port.parameters()) == 69421504


def test_the_patch_embedding_matches_the_reference_exactly():
    port, ref = _tiny_models()
    x, _, _ = _tiny_inputs()
    gap = _first_mismatch_tensor(port.patch_embed(x), ref.patch_embed(x), atol=0.0)
    assert gap is None, "the patch embedding differs from the reference at flat index {}".format(gap)


def test_the_time_and_noise_scale_embedders_match_the_reference_exactly():
    """The timestep and the resolution scale enter once, additively, as one vector - and the noise
    scale is resolution-dependent, so this pins both embedders and the /16 the model applies."""
    port, ref = _tiny_models()
    _, timesteps, _ = _tiny_inputs()
    port_scale = port_model.resolution_noise_scale(64, 64) / 16.0
    ref_scale = ref_model.resolution_noise_scale(64, 64) / 16.0
    assert port_scale == ref_scale, (port_scale, ref_scale)
    mine = (port.timestep_embedder(timesteps, torch.float32)
            + port.noise_scale_embedder(torch.full_like(timesteps, port_scale), torch.float32))
    theirs = (ref.timestep_embedder(timesteps, torch.float32)
              + ref.noise_scale_embedder(torch.full_like(timesteps, ref_scale), torch.float32))
    gap = _first_mismatch_tensor(mine, theirs, atol=0.0)
    assert gap is None, "the time conditioning differs from the reference at flat index {}".format(gap)


def test_the_multimodal_rope_matches_the_reference_exactly():
    """The 3-axis mRoPE: 64 wide on the time axis at theta 5e6, 32 on each spatial axis at 1e4, each
    half rotated by interleaved pairs - and the reference reaches the same numbers through
    comfy_kitchen's apply_rope1 while the port does the arithmetic itself."""
    port, ref = _tiny_models()
    indexes = torch.stack((
        torch.full((1, 4), 5, dtype=torch.long),
        torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        torch.tensor([[0, 1, 0, 1]], dtype=torch.long),
    ))
    mine = port_model._prepare_mrope(indexes, torch.device("cpu"), torch.float32)
    theirs = ref_model._prepare_mrope(indexes, torch.device("cpu"), torch.float32)
    for axis, (a, b) in enumerate(zip(mine, theirs)):
        for half, (u, v) in enumerate(zip(a, b)):
            gap = _first_mismatch_tensor(u, v, atol=0.0)
            assert gap is None, "mRoPE axis {} half {} differs at flat index {}".format(axis, half, gap)
    values = torch.randn(1, 4, 64, generator=torch.Generator().manual_seed(11))
    positions = torch.arange(4)
    gap = _first_mismatch_tensor(port_model._apply_interleaved_rope(values, positions, 10000.0),
                                 ref_model._apply_interleaved_rope(values, positions, 10000.0), atol=0.0)
    assert gap is None, "the interleaved rope helper differs at flat index {}".format(gap)


def test_the_q_k_v_projections_match_the_reference_exactly():
    port, ref = _tiny_models()
    x, _, _ = _tiny_inputs()
    image = port.patch_embed(x)[:, :4]
    rope = port_model._prepare_mrope(torch.zeros(3, 1, 4, dtype=torch.long),
                                     torch.device("cpu"), torch.float32)
    mine = port.layers[0].self_attn._project(image, rope)
    theirs = ref.layers[0].self_attn._project(image, rope)
    for name, a, b in zip(("query", "key", "value"), mine, theirs):
        gap = _first_mismatch_tensor(a, b, atol=0.0)
        assert gap is None, "the {} projection differs from the reference at flat index {}".format(name, gap)


def test_the_mlp_and_the_pixel_head_match_the_reference_exactly():
    port, ref = _tiny_models()
    x, _, _ = _tiny_inputs()
    image = port.patch_embed(x)
    gap = _first_mismatch_tensor(port.layers[0].mlp(image), ref.layers[0].mlp(image), atol=0.0)
    assert gap is None, "the SwiGLU MLP differs from the reference at flat index {}".format(gap)
    hidden = torch.randn(1, 4096, 2, 2, generator=torch.Generator().manual_seed(13))
    gap = _first_mismatch_tensor(port.head(hidden), ref.head(hidden), atol=0.0)
    assert gap is None, "the pixel head differs from the reference at flat index {}".format(gap)


def test_every_norm_uses_eps_1e_6():
    """Four 64-wide Q/K norms and two block norms per block, plus the final norm - all at eps 1e-6
    (comfy/ldm/sensenova/model.py:245-248 in the attention, :301-302 in the block, :690 for the
    final). At 1e-5 the render is subtly wrong and nothing else reports it."""
    port, ref = _tiny_models()
    sites = [(name, module) for name, module in port.named_modules()
             if isinstance(module, torch.nn.RMSNorm)]
    assert len(sites) == 7, "expected 4 Q/K norms + 2 block norms + the final norm, got {}".format(len(sites))
    for name, module in sites:
        assert module.eps == 1e-6, "{} has eps {}".format(name, module.eps)
    # ... and eps has to be observable at this width, or the loop above is vacuous: a small-magnitude
    # vector is where the eps term dominates the variance.
    vector = torch.randn(1, 64, generator=torch.Generator().manual_seed(17)) * 1e-3
    weight = torch.ones(64)
    tight = torch.nn.functional.rms_norm(vector, (64,), weight, 1e-6)
    loose = torch.nn.functional.rms_norm(vector, (64,), weight, 1e-5)
    assert not torch.allclose(tight, loose, atol=1e-6, rtol=0), (
        "eps 1e-5 and 1e-6 are indistinguishable here, so the assertion above proves nothing")
    assert torch.equal(port.layers[0].self_attn.q_norm(vector),
                       ref.layers[0].self_attn.q_norm(vector))


def test_one_model_prediction_matches_the_reference_forward():
    """The point the handoff says decides whether the port is right: one velocity prediction, both
    implementations, identical pixels, identical timestep, identical prefix K/V, identical weights,
    float32. At 100x68 as well as 64x64 so the pad-to-32 rule and the crop back are inside it.

    Tolerance: atol 1e-4, rtol 0. The two sides reach attention by different code - the port calls
    F.scaled_dot_product_attention with enable_gqa, the reference calls its own attention_basic /
    attention_sub_quad, which repeats the KV heads and sums the softmax in fp32
    (comfy/ldm/modules/attention.py:256-320) - and the drift that alone produces, measured with the
    block wired the way the reference wires it, is 1.431e-06 at 64x64 and 3.815e-06 at 100x68. The
    tolerance sits 26x above the larger of those and about 9000x below the 5.827e-01 a mis-wired
    block produces, so it is neither a rubber stamp nor a coin flip.
    """
    port, ref = _tiny_models()
    for height, width in ((64, 64), (100, 68)):
        x, timesteps, prefix = _tiny_inputs(height, width)
        mine = port(x, timesteps, None, **prefix)
        theirs = ref(x, timesteps, None, **prefix)
        gap = _first_mismatch_tensor(mine, theirs, atol=1e-4)
        assert gap is None, (
            "the prediction for {}x{} differs from the reference's at flat index {} "
            "(port {}, reference {}, |delta| {} > atol 1e-4)".format(
                height, width, gap,
                float(mine.detach().reshape(-1)[gap]), float(theirs.detach().reshape(-1)[gap]),
                float((mine.detach().reshape(-1)[gap] - theirs.detach().reshape(-1)[gap]).abs())))


def test_the_block_wired_with_its_input_layernorm_matches_the_reference_block():
    """The counterfactual behind the prediction point above: what one norm is worth.

    The shipped `DecoderLayer.forward` (src/fizgig/sensenova/model.py:418-424) hands the
    attention `self.input_layernorm(image)`, the way the reference wires it
    (comfy/ldm/sensenova/model.py:315-326, the norm built at :301). The port this test was written
    against handed over the raw residual stream instead - the module was there, its weight loaded
    from the checkpoint, and it was simply never applied - and that one omission moved the prediction
    5.827e-01 at 64x64 against a peak of 13.26 and 9.068e-01 at 100x68 against 13.37, where the
    shipped wiring leaves 1.431e-06 and 3.815e-06.

    This test re-runs the same prediction with the norm applied and asserts it then matches, which is
    what shows the divergence was that one omission and nothing else. `normalized_first` below
    restates the three lines the module now runs, so the test cannot itself fail if the norm were
    dropped again - the patch would put it back. What fails first in that case is
    `test_one_model_prediction_matches_the_reference_forward`, which runs the port as it is; this one
    is the record of why the line is there and of the figures closing it moved.
    """
    port, ref = _tiny_models()
    original = port_model.DecoderLayer.forward

    def normalized_first(self, image, image_rope, prefix_key, prefix_value):
        image = image + self.self_attn.forward_generation(
            self.input_layernorm(image), image_rope, prefix_key, prefix_value)
        return image + self.mlp(self.post_attention_layernorm(image))

    x, timesteps, prefix = _tiny_inputs(64, 64)
    theirs = ref(x, timesteps, None, **prefix)
    try:
        port_model.DecoderLayer.forward = normalized_first
        mine = port(x, timesteps, None, **prefix)
    finally:
        port_model.DecoderLayer.forward = original
    gap = _first_mismatch_tensor(mine, theirs, atol=1e-4)
    assert gap is None, (
        "with input_layernorm applied the prediction still differs at flat index {}".format(gap))


# ------------------------------------------------------------------------------- 3. the sigma schedule

def test_the_sigma_schedule_matches_the_reference_entry_for_entry():
    """The vendor's schedule: over `steps` + 1 points from 0 to 1, each sigma is the shift of
    1 - t, so the table runs 1.0 down to 0.0 and holds `steps` + 1 entries (the reference builds it
    the same way - upstream_sigmas is 1 - upstream_timesteps, comfy/ldm/sensenova/sampling.py:20-26).
    Compared at the step counts the family runs (the released template's 50 and 8, plus 20 and 51
    for shape coverage) and at three shifts, so the shift is live rather than baked."""
    for steps in (8, 20, 50, 51):
        for shift in (1.0, 2.0, 3.0):
            mine = sampling.upstream_sigmas(steps, shift)
            theirs = ref_sampling.upstream_sigmas(steps, shift)
            assert len(mine) == len(theirs) == steps + 1, (steps, shift, len(mine), len(theirs))
            index = _first_mismatch(mine.tolist(), theirs.tolist(), atol=1e-9, rtol=0)
            assert index is None, (
                "upstream_sigmas({}, {})[{}] = {} where the reference's is {}"
                .format(steps, shift, index, float(mine[index]), float(theirs[index])))
            # ... and the timestep table the same schedule is read from, which is what the training
            # maps draw their timesteps from (src/fizgig/sensenova/sampling.py:73-79).
            mine_t = sampling.upstream_timesteps(steps, shift)
            theirs_t = ref_sampling.upstream_timesteps(steps, shift)
            index = _first_mismatch(mine_t.tolist(), theirs_t.tolist(), atol=1e-9, rtol=0)
            assert index is None, (
                "upstream_timesteps({}, {})[{}] = {} where the reference's is {}"
                .format(steps, shift, index, float(mine_t[index]), float(theirs_t[index])))


def test_the_sigma_schedule_matches_the_reference_sampler_s_table():
    """A second, independent reading of the same schedule: the reference's own sampling object at
    the family's settings - shift 3.0, noise_scale 1.0 (comfy/supported_models.py:1796-1799) - whose
    `sigma()` is the entry point the KSampler actually uses. The port's module-level helpers have to
    reproduce it, its 1001-point table, its timestep scale and its percent mapping.

    The port's defaults are asserted to BE the family's settings first, so nothing below can pass
    against a shift the port invented. Two readings then carry a tolerance of 2.38e-07 - two float32
    units in the last place at sigma 1.0 - because `upstream_sigmas` maps `linspace(0, 1, steps + 1)`
    while the sampler maps `linspace(0, 1000, steps + 1) / 1000`, and those grids are themselves a
    rounding apart: measured max |delta| over 8, 20, 50 and 51 steps is 1.1920928955078125e-07,
    exactly one ULP (0.0 at 8 steps), and the 1001-point table compared on the sampler's own timestep
    grid is bit-identical. The reference's own unit test makes the first of these comparisons with
    torch.allclose's defaults (tests-unit/comfy_test/test_sensenova.py:104-110); 2.38e-07 is roughly
    forty times tighter and still twice the largest gap rounding alone can produce.
    """
    model_sampling = ref_sampling.SenseNovaModelSampling(
        SimpleNamespace(sampling_settings={"shift": 3.0, "noise_scale": 1.0}))
    assert sampling.SHIFT == model_sampling.shift, (sampling.SHIFT, model_sampling.shift)
    assert sampling.MULTIPLIER == model_sampling.multiplier, (sampling.MULTIPLIER,
                                                              model_sampling.multiplier)
    grid = torch.linspace(1000.0, 0.0, 1001)
    assert torch.equal(model_sampling.sigmas, sampling.model_sigma(grid)), (
        "the reference sampler's 1001-point sigma table is not the port's model_sigma of the same "
        "timesteps")
    for steps in (8, 20, 50, 51):
        mine = sampling.upstream_sigmas(steps, 3.0)
        theirs = model_sampling.sigma(torch.linspace(0.0, 1000.0, steps + 1))
        index = _first_mismatch(mine.tolist(), theirs.tolist(), atol=2.38e-07, rtol=0)
        assert index is None, (
            "upstream_sigmas({}, 3.0)[{}] = {} where the reference sampler's sigma(linspace) is {}"
            .format(steps, index, float(mine[index]), float(theirs[index])))
    for sigma in (0.0, 0.25, 0.75, 1.0):
        assert sampling.model_timestep(sigma) == model_sampling.timestep(sigma), sigma
        assert sampling.model_sigma(sigma * 1000.0) == model_sampling.sigma(sigma * 1000.0), sigma
    # the two primitives every reading above is built from, at both branches of the shift==1 fast path
    for shift in (1.0, 3.0):
        for value in (0.0, 0.25, 1.0, 4.0):
            assert sampling.time_snr_shift(shift, value) == ref_sampling.time_snr_shift(shift, value), (shift, value)
            left = sampling.inverse_time_snr_shift(shift, value)
            right = ref_sampling.inverse_time_snr_shift(shift, value)
            assert left == right, (shift, value, left, right)
            assert abs(ref_sampling.inverse_time_snr_shift(shift, ref_sampling.time_snr_shift(shift, value)) - value) < 1e-9


# ------------------------------------------------------------------- 4. the resolution-dependent noise scale

def test_the_resolution_noise_scale_matches_the_reference():
    """ceil(h / 32) x ceil(w / 32) tokens against a base of 64, square-rooted, capped at 16 - the
    scale the DiT also reads as a time-embedding input (comfy/ldm/sensenova/model.py:734). The two
    sizes the family is measured at (1024^2 and 2048^2), the ones that prove the floor and the cap
    are live, and the padded edges a 100x68 picture actually reaches the model with."""
    cases = (
        (256, 256, "the unit floor"),
        (1024, 1024, "the family's reference resolution"),
        (2048, 1152, "the released template's 6.0"),
        (2048, 2048, "the reference's own test pins 8.0"),
        (4096, 4096, "the reference's own test pins 16.0"),
        (8192, 8192, "past the cap"),
        (128, 96, "what 100x68 pads to"),
    )
    for height, width, why in cases:
        mine = sampling.resolution_noise_scale(height, width)
        theirs = ref_sampling.resolution_noise_scale(height, width)
        assert mine == theirs, (
            "resolution_noise_scale({}, {}) = {} where the reference's is {} ({})"
            .format(height, width, mine, theirs, why))
    assert sampling.resolution_noise_scale(2048, 1152) == 6.0
    assert sampling.resolution_noise_scale(2048, 2048) == 8.0
    assert sampling.resolution_noise_scale(4096, 4096) == 16.0


def test_the_noise_scaling_matches_the_reference_sampler():
    """The noising step at every sigma: sigma x (scale x noise) + (1 - sigma) x latent, with the
    sigma broadcast to the latent's rank (comfy/model_sampling.py:24-28).

    This is not the house formula with a multiplier bolted on: the reference's family class reads
    `scale` from the latent's own size too - `resolution_noise_scale(h, w, noise_scale=self.noise_scale)`
    (comfy/ldm/sensenova/sampling.py:62-69) - so the port's module-level function is the same
    computation rather than a reinterpretation of it, and the two are compared bit for bit at the
    family's setting (noise_scale 1.0). Measured: identical at 8x8, 64x64 and 256x256 at sigmas 0.0,
    0.6 and 1.0. The two closing blocks keep it honest - the reference's own pinned 0.5 figure
    (tests-unit/comfy_test/test_sensenova.py:116-121), and moving the multiplier, which must break
    the equality."""
    model_sampling = ref_sampling.SenseNovaModelSampling(
        SimpleNamespace(sampling_settings={"shift": 3.0, "noise_scale": 1.0}))
    generator = torch.Generator().manual_seed(23)
    for size in (8, 64, 256):
        noise = torch.randn(1, 3, size, size, generator=generator)
        latent = torch.randn(1, 3, size, size, generator=generator)
        for sigma in (torch.tensor([0.6]), torch.tensor([0.0]), torch.tensor([1.0])):
            mine = sampling.noise_scaling(sigma, noise, latent)
            theirs = model_sampling.noise_scaling(sigma, noise, latent)
            gap = _first_mismatch_tensor(mine, theirs, atol=0.0)
            assert gap is None, (
                "noise_scaling at sigma {} on a {}x{} latent differs from the reference at flat "
                "index {}".format(float(sigma), size, size, gap))
    # the figure the reference pins for itself: a 0.5 multiplier on a 256^2 latent at sigma 1 is 0.5,
    # because resolution_noise_scale(256, 256) is the unit 1.0 and 1 - sigma kills the latent.
    ones = torch.ones(1, 3, 256, 256)
    scaled = sampling.noise_scaling(torch.ones(1), ones, torch.zeros_like(ones), noise_scale=0.5)
    assert torch.equal(scaled, torch.full_like(ones, 0.5)), (
        "the port's noise_scaling does not reproduce the reference's 0.5 x noise figure")
    model_sampling.set_noise_scale(0.5)
    assert not torch.equal(sampling.noise_scaling(torch.tensor([0.6]), noise, latent),
                           model_sampling.noise_scaling(torch.tensor([0.6]), noise, latent)), (
        "the reference's noise multiplier is not live, so the comparison above proves nothing")
