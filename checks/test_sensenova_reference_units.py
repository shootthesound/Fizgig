"""The SenseNova U1.6 port measured against ComfyUI's own CPU unit tests.

The reference's own suite, `tests-unit/comfy_test/`, covers this model:
`test_sensenova_runtime.py` (566 lines, 14 tests), `test_sensenova.py` (854 lines, 29 tests) and
`test_sensenova_generation.py` (1045 lines, 36 tests), over the helper `sensenova_test_utils.py`.
They run against ComfyUI's runtime — its sampler, its checkpoint loader, its CLIP wrapper, its
attention backends, its generation nodes and the Rust `text_indexes` prefill/decode — so most of
them have no subject in this port. The rule that decides is a plain one: Rust-bound and CUDA-bound
assertions have no subject in the port. The accounting at the bottom of this
docstring walks every one of the 79 reference tests and says why it is not here; nothing is
dropped quietly.

What does have a subject is the round trip at `test_sensenova_runtime.py:290-362`: a LoRA key for
the text branch patches only the text encoder, a key for the
DiT patches only the DiT. Both of the port's experts build at test size with no checkpoint on
hand — `sensenova/model.py`'s 42-block generation expert and `sensenova/text_model.py`'s
understanding branch — and the port's LoRA reader (`families/lora.py`, `FamilyLoRA.read_file`)
resolves a file's stems against `driver.block_map()`: for this family 1 group x 42 blocks x 7
modules (`layers.N.self_attn.{q,k,v,o}_proj`, `layers.N.mlp.{gate,up,down}_proj`), 294 Linears,
proven in `checks/test_sensenova_driver.py:137` with no model loaded. So the same round trip
runs here: a file in the released adapter's naming goes in, and which modules it patched comes
out — measured on the tree, not assumed from the predicate.

Two facts already have an owner elsewhere and this file does not restate them: the 882-key naming
itself and the raw 1151/1145 branch split of the released header, both in
`checks/test_sensenova_branch_split.py`. What that file cannot say — it never builds a
model — is where those names LAND. So the accounting is ported here in the form only a build can
prove: of the 2296 raw names, the 1151 generation-side ones are exactly the DiT's own state-dict
surface, 563 of them (42 x 13 + 17) one for one against a real tree with nothing missing and
nothing extra, plus the 588 int8 companions of its 294 block Linears; and none of the 1145
understanding-side names reaches the DiT. The figures are re-derived here from the committed
header, which is the same list read off the real
checkpoint (`checks/sensenova_u16_dit_names.txt`).

The failure worth proving is the last section: an adapter deliberately wired from a K-named
key to the V module. The reference's assertion is exact-set equality
(`test_sensenova_runtime.py:352`), and driven with the module the key does not name it fails,
naming both sides — the same injected-fault shape as
`checks/test_sensenova_branch_split.py`'s `test_a_mutated_adapter_name_is_reported_by_name`.

Everything the tests build is CPU-only and tiny. The DiT is shrunk the way
`checks/test_sensenova_driver.py:105` shrinks it: `NUM_LAYERS` 2, `HIDDEN_SIZE` 32,
`INTERMEDIATE_SIZE` 64, the head counts left at the checkpoint's (32 query over 8 KV, 128 a
head) because the model reads them at call time, and the two `TimestepEmbedder`s rebuilt at the
test width because their widths are bound defaults (`model.py:392`, `:400`) that the patch does
not reach. The understanding branch keeps the real `vocab_size` 151936 — its embedding is built
with `padding_idx=151643`, so a smaller vocab is refused by torch. No check of this family
downloads anything, and none of these tests needs a tokenizer.

Ported, with the reference line each came from
----------------------------------------------
  :294  the two branches' state-dict surfaces share no key  ->  test 1
  :294-307  the raw vendor names re-key onto both trees, and the generation side of the released
      header is the DiT's own surface  ->  tests 2-4 (the accounting)
  :346-362  the LoRA round trip: keys in, patched modules out  ->  tests 5-7 (naming, coverage,
      and the alpha/rank delta the reference measures as `image_weight + 1` at :358)
  :353, :359  the text-branch half: a text key binds nothing in the DiT  ->  tests 8-9 (this port
      has no adapter path on the branch at all, so the honest form of "patches only the text
      encoder" is "binds nothing anywhere", measured on `text_model.py`'s prefix K/V)
  :289  the round trip's prefix parametrization  ->  test 8's three prefixes
  :352  exact-set equality on the patched modules  ->  `_assert_wiring`, and the mis-wiring case
      that drives it deliberately wrong  ->  tests 10-12

Deliberately not ported, with the reason
----------------------------------------
Reasons, in short: NO SUBJECT (the assertion is about a ComfyUI runtime piece, a Rust path or a
CUDA path this port does not have), DEFERRED (edit conditioning, the thinking pass, the
interleave mode and the task protocol — PR 1's scope, and `sensenova/prompts.py`'s docstring
names the omissions), OWNED (the same fact already has a closed check, named inline) or NO
INPUT (it needs the vendor tokenizer repo or a real checkpoint, neither of which is on this box
and nothing is downloaded).

`test_sensenova_runtime.py` (14 tests; the round trip is ported, the rest is not)
  :71  test_sensenova_sampler_prefix_uses_inference_dtype — NO SUBJECT: `comfy.samplers` choosing
       the prefix dtype over offloaded fp8/bf16 storage. This port has no sampler class; its
       schedule parity is `checks/test_sensenova_parity.py:666` and `:691`.
  :94  test_sensenova_generate_uses_inference_dtype — NO SUBJECT: ComfyUI's `GenerateNodes`.
  :143 test_sensenova_decode_attention_uses_configured_backend — NO SUBJECT: the
       `comfy.ldm.attention_backend` switch and the text-decode path behind it. This port has no
       backend selector and never decodes text.
  :229 test_sensenova_plain_cpu_fp8_uses_native_embedding_for_prefill_and_decode — NO SUBJECT:
       the Rust `text_indexes` prefill/decode over a CPU fp8 embedding.
  :251 test_sensenova_quantized_embedding_preserves_native_lookup — NO SUBJECT: the same Rust
       path with a convrot-quantized embedding. This port's INT8 reading of the published file
       is `checks/test_sensenova_int8_load.py`.
  :290 test_sensenova_checkpoint_and_clip_round_trip — PORTED in part. Not ported inside it: the
       `{"format": "sensenova-u1.5-mot"}` metadata round trip (:309, :313) and the save-then-
       reload of the converted state dict (:343-347), which are the save path's fact and owned by
       `checks/test_sensenova_lora_save.py`; `model.model_model is not model` (:319)
       and `clip.model_model is clip` (:324), ComfyUI's clone-on-write wrappers; `combined_qkv
       is None` (:326), ComfyUI's fused qkv Linear — this port deliberately keeps separate q/k/v
       Linears; `state == {}` (:333), the state dict left after `load_checkpoint_guess_config`,
       which this port has no equivalent of; and the no-shared-`data_ptr` check (:337-339),
       which needs both loaders running over one real file — placement into each tree's own
       parameters is `checks/test_sensenova_driver.py:296` and `:317`.
  :366 test_sensenova_partial_checkpoint_loading — NO SUBJECT: ComfyUI's `components` machinery
       over model/clip/vae/diffusion. This port's refusals of a file that is not the build are
       `checks/test_sensenova_driver.py:253` and `:281`.
  :396 test_sensenova_native_sampling_and_generation_node — NO SUBJECT: `nodes.py` sampling
       registration.
  :420 test_sensenova_text_progress_reaches_ui_and_console — NO SUBJECT: ComfyUI's progress hooks
       during text generation.
  :438 test_sensenova_clip_cancellation_releases_prefetch_and_can_retry — NO SUBJECT: ComfyUI's
       prefetch and cancellation around the CLIP encode.
  :473 test_sensenova_clip_uses_native_weight_hooks — NO SUBJECT: ComfyUI's native weight hooks.
  :493 test_sensenova_sampler_requires_reencoding_late_references — DEFERRED: late reference
       images re-encoded by the sampler (edit conditioning).
  :517 test_sensenova_clip_loader_preserves_quantized_weights — NO SUBJECT: ComfyUI's
       bundled-quantization CLIP loader. This port's own INT8 header handling is
       `checks/test_sensenova_int8_load.py:275`.
  :551 test_sensenova_image_conditioning_encodes_both_reference_branches — DEFERRED: reference
       images through the positive and negative conditioning.

`test_sensenova.py` (29 tests; none ported)
  :71  test_sensenova_packaged_checkpoint_detection, :85
       test_sensenova_detection_rejects_incompatible_dimensions and :94
       test_sensenova_detection_does_not_treat_u1_mlp_head_as_u15 — NO SUBJECT: ComfyUI's
       `model_config_from_unet` returning `{"image_model": "sensenova_u15"}` over converted
       names. This port's identification is LoRA-file-to-family, owned by
       `checks/test_sensenova_identification.py`, and its file-level refusal of a wrong build is
       `checks/test_sensenova_driver.py:253`.
  :104 test_sensenova_sampling_matches_upstream_schedule_and_resolution_scale — OWNED: the
       schedule and `resolution_noise_scale` are parity points already measured against the
       reference at `checks/test_sensenova_parity.py:666`, `:691`, `:738` and `:763`.
  :125 test_shared_reference_images_append_when_chained, :149
       test_shared_reference_images_use_numeric_socket_order, :171
       test_shared_reference_images_allow_empty_inputs_and_image_batches and :190
       test_hidream_o1_ignores_shared_negative_marker — NO SUBJECT: ComfyUI's shared-prefix
       conditioning containers (`SenseNovaSharedRegular` / `SenseNovaSharedList`).
  :231 test_sensenova_reference_preprocessing_preserves_size_and_splits_batches — DEFERRED:
       reference-image preprocessing.
  :245 test_standard_empty_latent_adapts_to_sensenova_pixel_format — OWNED: this port's VAE is
       the pixel identity and a picture round-trips through the latent path at
       `checks/test_sensenova_driver.py:178` and `:194`.
  :262 test_sensenova_sampling_and_reference_schema_limits — NO SUBJECT: ComfyUI node schemas.
  :279 test_sensenova_prefix_preprocessing_runs_each_prefix_layer_once — OWNED: one K and one V
       per block out of the branch is `checks/test_sensenova_text_side.py:257`.
  :355 test_sensenova_sampler_encodes_zero_sized_references — DEFERRED: reference images.
  :384 test_sensenova_empty_reference_batch_preserves_text_conditioning and :401
       test_sensenova_empty_reference_batch_rejects_expanded_image_tokens — DEFERRED: reference
       batches and their token validation.
  :416 test_sensenova_encoder_accepts_user_markers_as_text, :436
       test_sensenova_negative_prefix_rebuild_discards_literal_image_markers, :455
       test_sensenova_encoder_prefix_preserves_reference_blocks, :490
       test_sensenova_encoder_rejects_mismatched_interleave_image_tokens, :509
       test_sensenova_encoder_rejects_misaligned_interleave_image_blocks and :523
       test_sensenova_encoder_preserves_multiple_interleave_image_blocks — DEFERRED: the
       `<img>` / `<IMG_CONTEXT>` marker handling and the interleave image-token validation. This
       port composes its own prompt and has no interleave mode, which
       `sensenova/prompts.py`'s docstring states outright.
  :550 test_sensenova_image_model_consumes_clip_prefix — NO SUBJECT: ComfyUI's `model_base`
       feeding the CLIP prefix into the DiT. This port's side of that contract — the
       `(keys, values, time)` names the DiT reads — is
       `checks/test_sensenova_text_side.py:323`, and a prediction over it is
       `checks/test_sensenova_parity.py:604`.
  :639 test_sensenova_reference_tokens_and_indexes — NO SUBJECT: the Rust `text_indexes`
       construction.
  :650 test_sensenova_prefix_mask_matches_attention_dtype and :680
       test_sensenova_prefix_mask_is_created_in_the_model_dtype — OWNED: the mask's dtype and its
       causal form are `checks/test_sensenova_text_side.py:231` (parametrized over float32 and
       bfloat16) and `:238`.
  :699 test_sensenova_reference_tokens_allow_more_than_ten_images and :721
       test_sensenova_reference_tokens_tolerate_nonstandard_prompt_templates — NO INPUT and NO
       SUBJECT: both drive the tokenizer's chat template. This port does not use a chat template
       — it composes the prompt itself (`sensenova/prompts.py`), and the card, the two assistant
       turns and the unconditional string are `checks/test_sensenova_text_side.py:49`, `:57` and
       `:62`.
  :727 test_sensenova_interleave_negative_reference_waits_for_image_event and :744
       test_sensenova_interleave_replay_matches_continuous_decode — DEFERRED: the interleave mode.

`test_sensenova_generation.py` (36 tests; none ported)

  Every test in this file drives ComfyUI's SenseNova generation node, the understanding branch's
  text decode, or the interleave / task protocol around them. This port never decodes text: PR
  1's branch exists only to produce the prefix K/V that the DiT reads
  (`sensenova/text_model.py:10-12`). The ones that touch facts this port does carry are named
  with the check that owns them.

  :43  test_sensenova_text_returns_stop_without_decoding_suffix, :80
       test_sensenova_decode_shares_mask_and_updates_only_temporal_rope and :116
       test_sensenova_thinking_preserves_reference_stop_protocol — NO SUBJECT: the text decode
       loop, its shared mask and the thinking pass.
  :132 test_sensenova_interleave_references_do_not_add_editing_labels, :214
       test_sensenova_interleave_prompt_leaves_image_event_to_the_model, :347
       test_sensenova_interleave_reference_is_part_of_the_initial_prefix, :460
       test_sensenova_interleave_display_uses_thinking_history, :619
       test_sensenova_interleave_resume_preserves_generated_image_marker_text, :670
       test_sensenova_interleave_token_limit_can_resume_to_image, :695
       test_sensenova_interleave_negative_modes_preserve_generation_and_decode, :753
       test_sensenova_generate_interleave_ignores_empty_reference_batches and :968
       test_sensenova_image_thinking_can_start_interleave — DEFERRED: the interleave mode.
  :145 test_sensenova_tokenizer_control_token_ids, :160
       test_sensenova_tokenizer_preserves_ordinary_prompt_tokens, :186
       test_sensenova_tokenizer_treats_all_user_special_spellings_as_text, :204
       test_sensenova_tokenizer_preserves_word_ids and :323
       test_sensenova_self_correction_prompt_matches_checkpoint_protocol — NO INPUT: each builds
       the tokenizer from the vendor repo (`Qwen2Tokenizer.from_pretrained`), which is not on this
       box and is never downloaded. This port's own prompt facts — the card, the two assistant
       turns, the unconditional stream, the embedding-identifier split — are
       `checks/test_sensenova_text_side.py:49`, `:57`, `:62`, `:190` and `:208`, and both flows
       tokenising a caption to the same ids is `checks/test_sensenova_parity.py:300`.
  :231 test_sensenova_native_text_encode_is_ready_for_image_sampling, :239
       test_sensenova_encode_accepts_token_weights_without_prompt_metadata, :1033
       test_sensenova_generate_uses_clip_without_model and :1039
       test_sensenova_generate_requires_clip_for_text — NO SUBJECT: ComfyUI's `CLIPTextEncode` /
       `SDClipText` wrapper. This port's encoder is `SenseNovaPrefixEncoder`, whose surface is
       `checks/test_sensenova_driver.py:338` and `:362`.
  :256 test_sensenova_task_generation_uses_task_prompt_protocol — DEFERRED and NO INPUT: the task
       protocol (`self-correction`, `interleave`) over the vendor tokenizer.
  :312 test_sensenova_generate_requires_head_only_for_token_generation — NO SUBJECT: the node's
       head-only fast path for token generation.
  :377 test_sensenova_generate_returns_prefix_conditioning_and_text, :430
       test_sensenova_generate_returns_current_text_without_think_wrappers, :502
       test_sensenova_generated_image_markers_remain_text_for_sampler, :557
       test_sensenova_generate_rejects_mismatched_interleave_image_tokens, :577
       test_sensenova_user_markers_remain_text_through_generate_and_sampler and :1018
       test_sensenova_generate_noop_needs_no_model_or_clip — NO SUBJECT: the node's conditioning
       output and its token validation.
  :778 test_sensenova_decode_excludes_prompt_and_input_images, :811
       test_sensenova_decode_requires_samples_for_pending_image, :829
       test_sensenova_decode_includes_pending_image_once_without_mutating_history, :866
       test_sensenova_interleave_rejects_non_rgb_pixel_latents, :916
       test_sensenova_decode_text_only_and_ignores_stale_image, :941
       test_sensenova_decode_has_typed_inputs_and_image_list_output and :949
       test_sensenova_decode_clamps_images_without_changing_reference_history — DEFERRED and NO
       SUBJECT: the interleave decode node.

`comfy/text_encoders/sensenova.py:87-110` (the handoff's "13 extras + 254 fake pads")
  Not ported, for two independent reasons. This port deliberately does not inject them:
  `sensenova/prompts.py` records that the family loads the vendor repo, whose 293 added ids run
  151643 -> 151936, so ComfyUI's compensating `additional_special_tokens` (the 13 named markers
  plus `<FAKE_PAD_0>` .. `<FAKE_PAD_253>`) would be a second registration; and the tokenizer is
  loaded straight from the checkpoint folder with no wrapper (`sensenova/driver.py:284`). Second,
  the tokenizer files are not on this box, and nothing is downloaded to make the assertion
  runnable.
"""
import pytest
import torch
import torch.nn as nn
from pathlib import Path
from safetensors.torch import save_file

from fizgig.families.lora import FamilyLoRA
from fizgig.families.registry import get
from fizgig.sensenova import model as dit_tree
from fizgig.sensenova.branches import dit_name, key_branch
from fizgig.sensenova.text_model import SenseNovaUnderstandingModel

HERE = Path(__file__).resolve().parent

# The committed header of the published INT8 file, and the committed key names of the released
# 8-step adapter — the naming oracle. Both were generated from the real files' safetensors
# headers; neither this check nor that one reads tensor data.
DIT_NAMES = [n for n in (HERE / "sensenova_u16_dit_names.txt").read_text(encoding="utf-8").splitlines() if n]
ADAPTER_KEYS = [n for n in (HERE / "sensenova_u16_adapter_keys.txt").read_text(encoding="utf-8").splitlines() if n]

# The port's answer to the reference's `small_sensenova` fixture
# (`test_sensenova_runtime.py:282-287`): a real tree at test size, head counts left at the
# checkpoint's.
LAYERS, WIDTH, FFN = 2, 32, 64


def _pair() -> tuple[nn.Module, nn.Module]:
    """Both experts at test size, with no checkpoint on hand.

    The three constants the DiT's classes read at construction time are swapped for the test
    values and restored on the way out; `NUM_HEADS` / `NUM_KV_HEADS` / `HEAD_DIM` are left alone,
    because the DiT also reads them inside `forward` and a build that disagreed with them would
    not be the model the checkpoint describes. The two `TimestepEmbedder`s are rebuilt at the
    test width — their widths are bound defaults, which a module-attribute patch does not reach.
    Same construction as `checks/test_sensenova_driver.py:105`.
    """
    saved = {k: getattr(dit_tree, k) for k in ("NUM_LAYERS", "HIDDEN_SIZE", "INTERMEDIATE_SIZE")}
    try:
        dit_tree.NUM_LAYERS, dit_tree.HIDDEN_SIZE, dit_tree.INTERMEDIATE_SIZE = LAYERS, WIDTH, FFN
        torch.manual_seed(0)
        dit = dit_tree.SenseNovaGenTransformer2DModel()
        dit.timestep_embedder = dit_tree.TimestepEmbedder(WIDTH)
        dit.noise_scale_embedder = dit_tree.TimestepEmbedder(WIDTH)
        # The branch keeps the real vocab: its embedding is built with padding_idx=151643, so a
        # smaller one is refused by torch.
        branch = SenseNovaUnderstandingModel(hidden_size=WIDTH, intermediate_size=FFN, num_layers=LAYERS)
    finally:
        for k, v in saved.items():
            setattr(dit_tree, k, v)
    return dit, branch


@pytest.fixture
def driver():
    return get("sensenova_u16").load_driver()


def _linear_shapes(dit) -> dict[str, tuple[int, int]]:
    """`(in_features, out_features)` of every Linear in the tree, read before anything is wrapped."""
    return {n: (m.in_features, m.out_features) for n, m in dit.named_modules() if isinstance(m, nn.Linear)}


def _oracle_modules() -> list[str]:
    """The seven modules a block's adapter is keyed by, read off the committed oracle instead of
    typed in. The oracle's own shape — 882 = 42 blocks x 7 modules x 3 parts — is
    `checks/test_sensenova_branch_split.py`'s fact; this only asks it for the module list, so the
    names exercised here are the released adapter's names and not an invention of this file."""
    blocks = {n.split(".")[2] for n in ADAPTER_KEYS}
    parts = {n.split(".")[5] for n in ADAPTER_KEYS}
    assert len(blocks) == 42 and len(parts) == 3, "the adapter oracle is not 42 x 7 x 3"
    mods = sorted({".".join(n.split(".")[3:5]) for n in ADAPTER_KEYS})
    assert len(mods) == 7, mods
    return mods


def _adapter_file(path, modules, shapes, *, rank=2, alpha=8.0, prefix="diffusion_model.",
                  sizes: dict[str, tuple[int, int]] | None = None) -> dict[str, torch.Tensor]:
    """A LoRA file in the released adapter's naming — `<prefix><module>.lora_down.weight`,
    `<prefix><module>.lora_up.weight`, `<prefix><module>.alpha` (0-dim BF16, the oracle's dtype,
    8.0 like its `lora_alpha` metadata) — carrying the tensors the named module's own shapes ask
    for. `sizes` supplies them for a module the tree does not have (a text-branch key). The
    values are dyadic rationals, so the BF16 factor chain stays exact."""
    sizes = sizes or {}
    tensors: dict[str, torch.Tensor] = {}
    for module in modules:
        in_f, out_f = sizes.get(module) or shapes[module]
        tensors[f"{prefix}{module}.lora_down.weight"] = torch.full((rank, in_f), 0.5)
        tensors[f"{prefix}{module}.lora_up.weight"] = torch.full((out_f, rank), 0.25)
    tensors.update({f"{prefix}{m}.alpha": torch.tensor(alpha, dtype=torch.bfloat16) for m in modules})
    save_file(tensors, str(path))
    return tensors


def _patched(lora) -> set[str]:
    """The modules the adapter set actually landed on."""
    return {n for n, w in lora.wrapped.items() if w.adapters}


def _assert_wiring(expected, actual):
    """Exact-set equality on the modules an adapter patched — the reference's own form,
    `set(patched_model.patches) == {"diffusion_model." + image_key + ".weight"}`
    (`test_sensenova_runtime.py:352`) — with both sides named in the failure, so a mis-wiring
    says what it expected and what it got. Driven deliberately wrong in
    `test_the_wiring_assertion_fails_when_an_adapter_is_wired_to_another_module`."""
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise AssertionError("LoRA wiring mismatch: " + "; ".join(
            ([f"expected but not patched: {', '.join(missing)}"] if missing else [])
            + ([f"patched but not expected: {', '.join(extra)}"] if extra else [])))


def _collapse(name: str) -> str:
    """`layers.<N>.…` -> `layers.0.….`, so a 2-block build can be compared name for name with the
    released 42-block header (the `_layer_index` trick,
    `checks/test_sensenova_text_side.py:296`)."""
    parts = name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            parts[i + 1] = "0"
    return ".".join(parts)


# ---------------------------------------------------------------------- two branches, one file

def test_the_two_branches_share_no_state_dict_key():
    """`test_sensenova_runtime.py:294` — `assert not text_sd.keys() & image_sd.keys()`.

    The reference opens its round trip with it, and the whole branch split rests on it: the
    understanding branch and the generation expert never claim the same name, so one raw file can
    feed both without a collision and without a prefix. Both trees here are real `model.py` /
    `text_model.py` builds at test size — 43 names on the DiT side."""
    dit, branch = _pair()
    dit_keys, branch_keys = set(dit.state_dict()), set(branch.state_dict())
    assert dit_keys and branch_keys
    both = dit_keys & branch_keys
    assert not both, f"claimed by both branches: {sorted(both)}"


# ------------------------------------------------- the raw accounting, this time onto the tree

def test_the_generation_side_is_the_dits_own_state_dict_one_for_one():
    """`test_sensenova_runtime.py:294-307` re-keys a built model's state dict back into the raw
    vendor names; the released header of the same names carries the same accounting: 2296 raw
    tensors, 1151 generation-side and 1145 understanding-side.

    `checks/test_sensenova_branch_split.py:164` already counts that split over the header. This is
    the half a header cannot make: the 1151 generation-side names are exactly the DiT's own
    state-dict surface — 563 of them, `42 x 13 + 17` — mapped through the port's own
    `branches.dit_name`, and compared against a real tree with block indices collapsed there is
    nothing in the header the tree does not have and nothing in the tree the header does not
    name. A `dit_name` rule that dropped or invented a part (the noise-scale embedder has no
    entry in this particular file, so the header-only check could never have noticed) fails here."""
    assert len(DIT_NAMES) == 2296
    generation = [n for n in DIT_NAMES if key_branch(n) == "generation"]
    understanding = [n for n in DIT_NAMES if key_branch(n) == "understanding"]
    assert (len(generation), len(understanding)) == (1151, 1145)

    weights = [dit_name(n) for n in generation if not n.endswith((".weight_scale", ".comfy_quant"))]
    assert len(weights) == 563 == 42 * 13 + 17

    dit, _ = _pair()
    tree = {_collapse(n) for n in dit.state_dict()}
    header = {_collapse(n) for n in weights}
    assert header == tree, (f"only in the header: {sorted(header - tree)}; "
                            f"only in the tree: {sorted(tree - header)}")
    assert len(tree) == 30 == 13 + 17                     # 13 names per block, 17 outside the blocks


def test_the_int8_companions_sit_on_the_294_block_linears_and_nowhere_else():
    """The other half of the 1151: 563 weights plus 588 quantisation companions — 294
    `.weight_scale` and 294 `.comfy_quant`, i.e. the 42 x 7 Linears the adapter oracle is keyed
    by, and nothing else on this side is int8 — every INT8 tensor there carries a matching
    `.weight_scale`.

    This is why the released adapter touches exactly those 294 modules: the quantised set and the
    adapter set are the same 42 x 7, read out of two different files."""
    generation = [n for n in DIT_NAMES if key_branch(n) == "generation"]
    scales = [n for n in generation if n.endswith(".weight_scale")]
    markers = [n for n in generation if n.endswith(".comfy_quant")]
    assert (len(scales), len(markers)) == (294, 294)
    assert 1151 == 563 + 294 + 294
    assert {n[: -len(".weight_scale")] for n in scales} == {n[: -len(".comfy_quant")] for n in markers}

    quantised = {_collapse(dit_name(n[: -len(".weight_scale")])) for n in scales}
    assert quantised == {f"layers.0.{m}" for m in _oracle_modules()}, \
        f"the quantised modules are not the adapter's 7: {sorted(quantised)}"


def test_the_understanding_side_adds_up_and_touches_nothing_on_the_dit():
    """The 1145 understanding-side names: 553 weights (551 `.weight` + 2 `.bias`) plus 296
    `.weight_scale` and 296 `.comfy_quant` — the same arithmetic on the other branch, and the
    reason the two sides are 1151 + 1145 = 2296 with nothing unaccounted.

    None of them reaches the DiT: every one keeps its `language_model.` or `vision_model.`
    prefix, which no module of the generation expert has."""
    understanding = [n for n in DIT_NAMES if key_branch(n) == "understanding"]
    weights = [n for n in understanding if not n.endswith((".weight_scale", ".comfy_quant"))]
    scales = [n for n in understanding if n.endswith(".weight_scale")]
    markers = [n for n in understanding if n.endswith(".comfy_quant")]
    assert (len(weights), len(scales), len(markers)) == (553, 296, 296)
    assert 1145 == 553 + 296 + 296 == 2296 - 1151
    assert {n[: -len(".weight_scale")] for n in scales} == {n[: -len(".comfy_quant")] for n in markers}

    dit, _ = _pair()
    tree = {n for n, _ in dit.named_modules()}
    reached = {n for n in weights if not n.endswith(".bias") and n in tree}
    assert not reached, f"understanding-side names on the DiT: {sorted(reached)}"


# -------------------------------------------------- the adapter, from the file to the modules

def test_a_whole_block_adapter_resolves_onto_the_block_map(tmp_path, driver):
    """`test_sensenova_runtime.py:346-362` — the reference builds a LoRA dict from one DiT key and
    asserts where it landed. Here the file is written in the released adapter's naming
    (`_oracle_modules()` reads the seven module names off the committed oracle) for every module
    of both tiny blocks: 14 modules, 42 tensors.

    `FamilyLoRA.read_file` resolves all 14 stems, `add_file` covers exactly 14 Linears, and the
    modules carrying an adapter are exactly those 14 — the DiT side of "a key for the DiT patches
    only the DiT"."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    modules = sorted({m for m in shapes if m.startswith("layers.")})
    assert len(modules) == LAYERS * 7 == 14

    path = tmp_path / "u16.safetensors"
    tensors = _adapter_file(path, modules, shapes)
    assert len(tensors) == 42
    assert {_collapse(k) for k in tensors} <= {_collapse(n) for n in ADAPTER_KEYS}, \
        "the naming under test is not the released adapter's"

    lora = FamilyLoRA(dit, driver)
    assert len(lora.read_file(path)) == 14
    assert lora.add_file(path, "u16") == 14
    _assert_wiring(set(modules), _patched(lora))


def test_the_adapter_lands_on_dit_modules_and_nowhere_else(tmp_path, driver):
    """The containment half of `test_sensenova_runtime.py:352` — `set(patched_model.patches) ==
    {"diffusion_model." + image_key + ".weight"}` says the file touched that one module and no
    other. Every module the adapter set touched here is a DiT module the block map declares,
    nothing outside the block map was touched, and the understanding branch — which has no adapter
    path in this port at all — is not among them."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    modules = sorted({m for m in shapes if m.startswith("layers.")})
    path = tmp_path / "u16.safetensors"
    _adapter_file(path, modules, shapes)

    declared = set(driver.lora_target_names(dit))
    lora = FamilyLoRA(dit, driver)
    assert lora.add_file(path, "u16") == len(modules)
    patched = _patched(lora)
    assert patched == set(modules)
    assert patched <= declared, f"outside the block map: {sorted(patched - declared)}"
    assert not any(n.startswith(("language_model.", "vision_model.")) for n in patched)


def test_the_adapter_scales_its_module_output_by_alpha_over_rank(tmp_path, driver):
    """`test_sensenova_runtime.py:358` — `assert_close(patched_model…[image_key + '.weight'],
    image_weight + 1)`: the reference checks the adapter's numeric effect on the weight it patched.

    This port does not fold the delta into the base weight — it wraps the Linear and adds
    `s * B(A(x))` at forward time — so the same question is asked of the output: with the file's
    alpha 8.0 over rank 2, the module's output moves by exactly `4.0 * B(A(x))` and the base
    weight is left exactly as a fresh build has it. The factors and the input are held in BF16 (a
    frozen adapter is BF16, `families/lora.py:159`) and every value here is a dyadic rational, so
    the chain is exact and `torch.equal` holds rather than a tolerance."""
    module = "layers.0.self_attn.k_proj"
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    path = tmp_path / "u16.safetensors"
    tensors = _adapter_file(path, [module], shapes, rank=2, alpha=8.0)

    lora = FamilyLoRA(dit, driver)
    assert lora.add_file(path, "u16") == 1
    wrapped = lora.wrapped[module]
    x = torch.ones(3, shapes[module][0])
    with torch.no_grad():
        after, base = wrapped(x), wrapped.base(x)

    down = tensors[f"diffusion_model.{module}.lora_down.weight"].to(torch.bfloat16).to(torch.float32)
    up = tensors[f"diffusion_model.{module}.lora_up.weight"].to(torch.bfloat16).to(torch.float32)
    expected = base + 4.0 * ((x.to(torch.bfloat16).to(torch.float32) @ down.T) @ up.T)
    assert torch.equal(after, expected), (after - expected).abs().max().item()
    assert wrapped.scales == {"u16": 4.0}                 # alpha 8.0 / rank 2

    fresh, _ = _pair()                                    # same seed, so the same base weights
    assert torch.equal(wrapped.base.weight, fresh.layers[0].self_attn.k_proj.weight)


# ------------------------------------------------- a text-branch key never reaches the DiT

@pytest.mark.parametrize("prefix", ["", "text_encoders.", "diffusion_model."])
def test_a_text_branch_key_binds_nothing_in_the_dit(tmp_path, driver, prefix):
    """`test_sensenova_runtime.py:289` parametrizes the round trip over the two prefixes its
    converter accepts, and `:353` then asserts a text-branch key patches only the clip
    (`set(patched_clip.patcher.patches) == {text_key + ".weight"}`, with its numeric half at :359).

    In this port the branch has no adapter path at all — the LoRA machinery wraps DiT Linears and
    nothing else — so the honest form of "patches only the text encoder" is "binds nothing
    anywhere", and the three prefixes are the ways such a key can arrive: bare, under
    `text_encoders.` (the target the reference's converter gives it), and under
    `diffusion_model.` (the raw vendor name wearing the DiT's own prefix, which would collide if
    the branch predicate in `sensenova/branches.py` were wrong). None of the three resolves, and
    none covers a Linear."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    key = "language_model.model.layers.0.self_attn.q_proj"
    assert key not in shapes
    path = tmp_path / "text-branch.safetensors"
    _adapter_file(path, [key], shapes, prefix=prefix, sizes={key: (WIDTH, 1024)})

    lora = FamilyLoRA(dit, driver)
    assert lora.read_file(path) == {}, f"{prefix!r} resolved a text-branch stem"
    assert lora.add_file(path, "u16") == 0
    assert _patched(lora) == set()


def test_a_mixed_file_leaves_the_understanding_branch_bit_identical(tmp_path, driver):
    """The reference's combined file — one dict with a `text_encoders.` key and a
    `diffusion_model.` key, built at `test_sensenova_runtime.py:346-350` and applied by
    `comfy.sd.load_lora_for_models` at :351: the DiT key binds its module, the text key binds
    nothing, and
    the branch is measurably untouched — its prefix `(keys, values, time)` for the same prompt is
    bit-for-bit the same before and after the load. That is the assertion run against
    `sensenova/text_model.py` itself, rather than assumed from the fact that nothing wraps it."""
    dit, branch = _pair()
    shapes = _linear_shapes(dit)
    dit_module = "layers.0.self_attn.k_proj"
    text_key = "language_model.model.layers.0.self_attn.q_proj"
    path = tmp_path / "mixed.safetensors"
    tensors = _adapter_file(path, [dit_module], shapes)
    tensors.update({f"text_encoders.{text_key}.lora_down.weight": torch.full((2, WIDTH), 0.5),
                    f"text_encoders.{text_key}.lora_up.weight": torch.full((1024, 2), 0.25),
                    f"text_encoders.{text_key}.alpha": torch.tensor(8.0, dtype=torch.bfloat16)})
    save_file(tensors, str(path))

    ids = torch.randint(0, 151936, (1, 7), generator=torch.Generator().manual_seed(0))
    before_keys, before_values, before_time = branch.preprocess_prefix(ids)

    lora = FamilyLoRA(dit, driver)
    assert lora.add_file(path, "u16") == 1
    _assert_wiring({dit_module}, _patched(lora))

    after_keys, after_values, after_time = branch.preprocess_prefix(ids)
    assert before_time.tolist() == after_time.tolist()
    assert len(before_keys) == len(after_keys) == len(before_values) == len(after_values)
    for i, (b, a) in enumerate(zip(before_keys, after_keys)):
        assert torch.equal(b, a), f"the prefix K of block {i} moved"
    for i, (b, a) in enumerate(zip(before_values, after_values)):
        assert torch.equal(b, a), f"the prefix V of block {i} moved"


# ----------------------------------------------------------------------- the teeth it came with

def test_a_key_naming_one_module_never_reaches_another(tmp_path, driver):
    """The failure scenario, first as a measurement: a LoRA whose single key
    names `layers.0.self_attn.k_proj` (`test_sensenova_runtime.py:352` is the assertion).

    `k_proj` and `v_proj` are the same shape at every width (both `NUM_KV_HEADS x 128` wide), so
    nothing but the name can tell them apart — which is exactly what makes this the right case.
    The adapter lands on `k_proj`; `v_proj`'s output is bit-identical to the same module of a
    fresh build, and the two modules are still distinguishable afterwards."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    assert shapes["layers.0.self_attn.k_proj"] == shapes["layers.0.self_attn.v_proj"], \
        "the case only bites while K and V are the same shape"
    path = tmp_path / "k-named.safetensors"
    _adapter_file(path, ["layers.0.self_attn.k_proj"], shapes)

    lora = FamilyLoRA(dit, driver)
    assert lora.add_file(path, "u16") == 1
    _assert_wiring({"layers.0.self_attn.k_proj"}, _patched(lora))

    x = torch.ones(3, WIDTH)
    fresh, _ = _pair()
    with torch.no_grad():
        patched_v = lora.wrapped["layers.0.self_attn.v_proj"](x)
        untouched_v = fresh.layers[0].self_attn.v_proj(x)
        patched_k = lora.wrapped["layers.0.self_attn.k_proj"](x)
        untouched_k = fresh.layers[0].self_attn.k_proj(x)
    assert torch.equal(patched_v, untouched_v), "a K-named adapter reached the V module"
    assert not torch.equal(patched_k, untouched_k), "the K module was not patched at all"


def test_the_wiring_assertion_fails_when_an_adapter_is_wired_to_another_module(tmp_path, driver):
    """The same case as the injected fault, mirroring `checks/test_sensenova_branch_split.py`'s
    `test_a_mutated_adapter_name_is_reported_by_name`: the real round trip, and the reference's
    exact-set assertion (`test_sensenova_runtime.py:352`) driven with the module the key does not
    name — an adapter deliberately wired from a K-named key to the V module must fail it, and say
    which is which.

    If this test passed because the assertion were quiet, the wiring check would be decorative;
    it is here because the failure is real and named."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    path = tmp_path / "k-named.safetensors"
    _adapter_file(path, ["layers.0.self_attn.k_proj"], shapes)

    lora = FamilyLoRA(dit, driver)
    lora.add_file(path, "u16")
    with pytest.raises(AssertionError, match="expected but not patched: layers\\.0\\.self_attn\\.v_proj"):
        _assert_wiring({"layers.0.self_attn.v_proj"}, _patched(lora))


def test_a_pair_shaped_for_another_module_is_refused(tmp_path, driver):
    """The mechanical version of the same lesson (`test_sensenova_runtime.py:349-350` builds the
    pair to the named module's own shapes): the key names `q_proj` but the matrices carried under
    it are `o_proj`'s (transposed shapes). `read_file` is name-based and still resolves the
    stem, but `add_file` checks the pair against the module's own `in_features` / `out_features`,
    covers nothing, and leaves the module with no adapter at all."""
    dit, _ = _pair()
    shapes = _linear_shapes(dit)
    key_module, donor = "layers.0.self_attn.q_proj", "layers.0.self_attn.o_proj"
    path = tmp_path / "mis-shaped.safetensors"
    save_file({f"diffusion_model.{key_module}.lora_down.weight": torch.full((2, shapes[donor][0]), 0.5),
               f"diffusion_model.{key_module}.lora_up.weight": torch.full((shapes[donor][1], 2), 0.25),
               f"diffusion_model.{key_module}.alpha": torch.tensor(8.0, dtype=torch.bfloat16)},
              str(path))

    lora = FamilyLoRA(dit, driver)
    assert key_module in lora.read_file(path)             # the name resolves; the shapes do not fit
    assert lora.add_file(path, "u16") == 0
    assert not lora.wrapped[key_module].adapters
    assert _patched(lora) == set()
