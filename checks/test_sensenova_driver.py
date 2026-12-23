"""The SenseNova U1.6 driver: what it promises the shared layer, proven with no checkpoint on hand.

Every claim here is one the shared layer makes about the family, and each would fail silently in the
place it hurts most. A ``block_map`` that needs the model loaded breaks the LoRA card before a run
exists; a ``map_target`` off by the ``clamp_min(0.02)`` floor trains a velocity the DiT never
predicted at the noisy end, which is where most of the loss lands; a ``dit_gb`` read from the file's
size over-states the model by 1.3 GB and the short-RAM check then refuses a run that would have fit;
a conditioning that reaches the DiT with the loader's item axis still on it conditions all 42 blocks
on the wrong dimension and reports nothing; and a conditioning that pads two captions into one batch
changes every picture, because the prefix rides into the attention with no key mask to hold the
padding out (MOSS went through exactly this, #221). None of it needs the 8B checkpoint to prove: the
two experts are built at 32 wide and 2 blocks, and the driver's side of every contract is exercised
against them.

What is deliberately not here: ``load_text_encoder`` past its fill (the tokenizer comes from the
vendor's Hugging Face repo, and no check of this family may download anything), and ``load_dit`` on
a file that passes its refusals (that is the 16.33 GB build, and no check may allocate it). The
abilities this port now offers are pinned where they live: the slider pair and the edit pair at the
loss below, masked training in ``test_sensenova_masks.py``, and the noise and predict hooks that
training maps and subject isolation run through against the loss's own step.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch import nn  # noqa: E402

from fizgig.families.registry import get  # noqa: E402
from fizgig.sensenova import model as dit_tree  # noqa: E402
from fizgig.sensenova import text_model  # noqa: E402
from fizgig.sensenova.driver import (PixelSpaceIdentityVAE, SenseNovaPrefixEncoder,  # noqa: E402
                                     fill_understanding)

# The width and depth a U1.6 model costs nothing to build. The head counts stay at the checkpoint's
# (32 query over 8 KV, 128 a head) because the model reads them at call time, not only at
# construction — a check that shrank them would build a tree its own forward disagrees with.
WIDTH, FFN, LAYERS = 32, 64, 2
_SHRUNK = ("NUM_LAYERS", "HIDDEN_SIZE", "INTERMEDIATE_SIZE")


@pytest.fixture()
def driver():
    return get("sensenova_u16").load_driver()


@pytest.fixture()
def pair():
    """The two experts of U1.6 at test size, and the module constants back where they belong after.

    The DiT reads ``HIDDEN_SIZE`` inside its forward (the view into the pixel head), so the constants
    stay patched for as long as the models are in use and are restored when the test is done with
    them. The branch takes its widths as arguments and never needed the patch.
    """
    saved = {k: getattr(dit_tree, k) for k in _SHRUNK}
    for k, v in zip(_SHRUNK, (LAYERS, WIDTH, FFN)):
        setattr(dit_tree, k, v)
    torch.manual_seed(0)
    dit = dit_tree.SenseNovaGenTransformer2DModel()
    # TimestepEmbedder() is called with no arguments inside the model, so its default width is bound
    # to the checkpoint's 4096 whatever the constants say, and the head's 1024 is 4096/4 for the same
    # reason. Both are replaced with width-32 equivalents: the model's own class in one case, a
    # two-layer stand-in in the other.
    dit.timestep_embedder = dit_tree.TimestepEmbedder(WIDTH)
    dit.noise_scale_embedder = dit_tree.TimestepEmbedder(WIDTH)
    dit.head = _PixelHead(WIDTH)
    branch = text_model.SenseNovaUnderstandingModel(hidden_size=WIDTH, intermediate_size=FFN,
                                                   num_layers=LAYERS)
    try:
        yield dit.bfloat16().eval(), branch.bfloat16().eval()
    finally:
        for k, v in saved.items():
            setattr(dit_tree, k, v)


class _PixelHead(nn.Module):
    """(B, 32, th, tw) -> (B, 3, 32*th, 32*tw): the merged-patch pixel head at test width."""

    def __init__(self, hidden):
        super().__init__()
        self.up = nn.Upsample(scale_factor=32)
        self.conv = nn.Conv2d(hidden, 3, 1)

    def forward(self, hidden_states):
        return self.conv(self.up(hidden_states))


class _Tokenizer:
    """The family tokenizer's one contract: ``encode(text, ...)`` -> ids. Not a BPE — the flow under
    test asks nothing of it beyond that, and the real one needs the vendor repo's 293 added ids."""

    def encode(self, segment, add_special_tokens=False, split_special_tokens=False):
        return [b % 9000 + 1 for b in segment.encode()]


def _marker(conf):
    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


def _int8_weight(d, module, shape):
    """A module's three entries in an int8 ConvRot file: codes, per-row scale, marker."""
    d[f"{module}.weight"] = torch.zeros(*shape, dtype=torch.int8)
    d[f"{module}.weight_scale"] = torch.ones(shape[0], 1)
    d[f"{module}.comfy_quant"] = _marker({"format": "int8_tensorwise"})


def _save(tmp_path, name, tensors):
    path = os.path.join(str(tmp_path), name)
    save_file(tensors, path)
    return path


def _tiny_branch(vocab=96):
    """A branch small enough to fill in a check: 96 vocabulary rows at width 32.

    ``PAD_TOKEN_ID`` is the vendor's row 151643 and is read once, at the embedding's construction, so
    it moves with the vocabulary. Nothing downstream consults it, and the fill replaces every row.
    """
    saved = text_model.PAD_TOKEN_ID
    text_model.PAD_TOKEN_ID = 3
    try:
        torch.manual_seed(0)
        return text_model.SenseNovaUnderstandingModel(vocab_size=vocab, hidden_size=WIDTH,
                                                     intermediate_size=FFN, num_layers=LAYERS)
    finally:
        text_model.PAD_TOKEN_ID = saved


# ---- the two things a run asks for before a model exists -----------------------------------------

def test_block_map_is_written_from_no_model(driver):
    """The LoRA card's block list, with nothing loaded and nothing to load."""
    first, second = driver.block_map(), driver.block_map()
    assert len(first) == len(second) == 1
    (group,) = first
    assert len(group.blocks) == 42
    assert [b.id for b in group.blocks] == [f"block_{i}" for i in range(42)]
    assert group.blocks[0].label == "Block 0" and group.blocks[-1].label == "Block 41"
    assert len(group.blocks[0].modules) == 7
    assert group.blocks[-1].modules == [f"layers.41.{m}" for m in
                                        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                                         "mlp.down_proj")]


def test_the_family_shares_block_swap(driver):
    """The trunk's block-swap capacity, and the flag that lets the trainer send the copies one way.

    40 of the 42 blocks — the shared rule for a uniform DiT, two kept resident, the same figure the
    description's ``architecture_entry`` gives as ``blocks_swap_max``. With ``send_only_block_swap`` on,
    a frozen LoRA run reaches the plain streamer's case: the host holds an identical master, so a
    device→host copy back would be pure overhead.
    """
    assert driver.max_blocks_to_swap() == 40
    assert driver.send_only_block_swap is True


def test_the_noise_and_predict_hooks_are_the_losses_own_step(driver, pair):
    """The two hooks training maps and subject isolation run through are the loss's own step.

    ``noise_latents`` → ``predict`` → ``map_target`` on one draw gives exactly what ``training_loss``
    gives on the same generator — the two cannot disagree about the family's noise and timestep rules,
    because ``training_loss`` is built from the same two calls. Pinned so a future refactor cannot
    quietly separate them.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    latents = torch.zeros(1, 3, 64, 48)
    with torch.no_grad():
        loss, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3))
        state = driver.noise_latents(latents, torch.Generator().manual_seed(3))
        pred = driver.predict(dit, state, cond)
        target = driver.map_target(latents.float(), state)
    assert torch.isfinite(state["xt"]).all() and torch.isfinite(pred).all()
    assert torch.isfinite(target).all() and pred.shape == target.shape == latents.shape
    assert state["t"] == info["t"]
    assert torch.equal(torch.nn.functional.mse_loss(pred, target), loss)


# ---- the VAE there isn't ------------------------------------------------------------------------

def test_load_vae_is_the_pixel_identity(driver):
    """U1.6 has no VAE, so the family hands the shared layer an identity — and never opens a path.

    Both directions must return the very tensor they were given (an encoder that also rescaled would
    quietly move the pictures the DiT was trained on), and there must be at least one parameter,
    because the shared ``decode`` reaches for ``next(vae.parameters())`` as it does for every other
    family's VAE.
    """
    vae = driver.load_vae(os.devnull, "cpu")
    assert isinstance(vae, PixelSpaceIdentityVAE)
    x = torch.randn(1, 3, 8, 8)
    assert vae.encode(x) is x and vae.decode(x) is x
    assert [n for n, _ in vae.named_parameters()] == ["pixel_space_vae"]
    assert driver.load_vae("/no/such/vae.safetensors", "cpu") is not None


def test_a_picture_round_trips_the_latent_path(driver):
    """The cached "latent" is the picture: [-1, 1] in, the identical uint8 array out.

    Exactness is the point of the identity — a round trip that lost a level would be a generation
    target no picture ever matched."""
    vae = driver.load_vae(os.devnull, "cpu")
    pic = np.random.default_rng(0).integers(0, 256, (64, 48, 3), dtype=np.uint8)
    (lat,) = driver.encode_images(vae, [pic])
    assert lat.shape == (3, 64, 48) and lat.dtype == torch.float32
    assert float(lat.min()) == -1.0 and float(lat.max()) == 1.0
    assert torch.allclose(lat, torch.from_numpy(pic.astype(np.float32)).permute(2, 0, 1) / 127.5 - 1.0)
    assert (np.asarray(driver.decode(vae, lat, 48, 64)) == pic).all()
    rgba = np.dstack([pic, np.full((64, 48), 255, dtype=np.uint8)])
    assert torch.equal(driver.encode_images(vae, [rgba])[0], lat)


# ---- the loss's other half ---------------------------------------------------------------------

def test_map_target_carries_the_reference_floor(driver):
    """x0 / max(t, 0.02) — the velocity target the DiT's own head divides by, floor and all.

    The floor is not decoration: at t = 0.01 the un-floored target is 200 and the floored one is 100,
    and the DiT computes the floored one whatever the trainer asked for. Both the float and the
    tensor the loader produces have to land on the same value, since the run hands over the tensor.
    """
    x0 = torch.tensor([[[[1.0, 2.0]]]])
    xt = torch.tensor([[[[3.0, 4.0]]]])
    assert driver.map_target(x0, {"t": 0.5, "xt": xt}).flatten().tolist() == [4.0, 4.0]
    assert driver.map_target(x0, {"t": 0.01, "xt": xt}).flatten().tolist() == [100.0, 100.0]
    assert driver.map_target(x0, {"t": torch.tensor([0.25]), "xt": xt}).flatten().tolist() == [8.0, 8.0]
    assert driver.map_target(x0, {"t": torch.tensor([0.001]), "xt": xt}).flatten().tolist() == \
        [100.0, 100.0]


def test_precision_problem_is_always_empty(driver):
    """One precision, one build: there is no file/precision pair this driver objects to.

    The hook is for families where some files support a precision and some do not (H3's int8 needs a
    pruned file, #357). U1.6 refuses the wrong build where it matters, in ``load_dit``."""
    assert driver.precision_problem("int8", "/no/such/file.safetensors") == ""
    assert driver.precision_problem("bf16", "/no/such/file.safetensors") == ""


# ---- the file, read from its header ------------------------------------------------------------

def test_dit_gb_is_the_decoded_size(driver, tmp_path):
    """16.33 GB of bf16 out of a 17.63 GB file: the size the allocator sees, not the size on disk.

    The released file is 17,628,895,236 B and decodes to 16,333,743,488 B, so the base's
    ``os.path.getsize`` over-states the model by 1.3 GB — and this is the number ``families/quant.py``
    sizes precisions and the short-RAM check against. Arithmetic on the header's shapes."""
    d = {}
    _int8_weight(d, "language_model.model.layers.0.self_attn.q_proj_mot_gen", (8, 4))
    _int8_weight(d, "fm_modules.fm_head", (4, 2))
    path = _save(tmp_path, "int8_gen.safetensors", d)
    assert driver.dit_gb(path) == (8 * 4 + 4 * 2) * 2 / 1e9
    assert driver.dit_gb(path) != os.path.getsize(path) / 1e9


def test_load_dit_names_why_a_file_is_not_the_build(driver, tmp_path):
    """Three wrong files, three named reasons — and none of them starts a decode.

    The refusal reads the header, so a mistake costs a parse and not a 16 GB allocation: an
    understanding-only file (the same 42 layers, the plain expert, no DiT in it), a dense bf16 build
    (which would decode fine, and is still refused — PR 1 has one answer to that question), and a
    file whose markers say something other than ``int8_tensorwise``.
    """
    und = {}
    _int8_weight(und, "language_model.model.embed_tokens", (4, 2))
    _int8_weight(und, "language_model.lm_head", (4, 2))
    with pytest.raises(ValueError, match="no generation-side weights"):
        driver.load_dit(_save(tmp_path, "und_only.safetensors", und), "cpu")

    dense = {"language_model.model.layers.0.self_attn.q_proj_mot_gen.weight":
             torch.zeros(8, 4, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="none of its 1 generation-side weights is int8"):
        driver.load_dit(_save(tmp_path, "dense_gen.safetensors", dense), "cpu")

    bad = {"language_model.model.layers.0.self_attn.q_proj_mot_gen.weight":
           torch.zeros(8, 4, dtype=torch.int8),
           "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight_scale": torch.ones(8, 1),
           "language_model.model.layers.0.self_attn.q_proj_mot_gen.comfy_quant":
               _marker({"format": "float8_e4m3fn"})}
    with pytest.raises(ValueError, match="not the SenseNova U1.6 build"):
        driver.load_dit(_save(tmp_path, "bad_marker.safetensors", bad), "cpu")


def test_load_text_encoder_refuses_a_file_with_no_branch(driver, tmp_path):
    """A file with no understanding side is refused before the tokenizer is ever asked for.

    The branch is filled out of the DiT's own file, so one path answers for both experts — and a file
    carrying only generation weights has to fail there rather than hand back a randomly initialised
    conditioning. Nothing is downloaded on the way: the fill is the first thing that touches the
    file, and the refusal is the test."""
    d = {}
    _int8_weight(d, "language_model.model.layers.0.self_attn.q_proj_mot_gen", (8, 4))
    with pytest.raises(ValueError, match="wants 551 understanding-side weights"):
        driver.load_text_encoder(_save(tmp_path, "gen_only.safetensors", d), "cpu")


# ---- the understanding branch, filled by name ---------------------------------------------------

def test_fill_understanding_places_every_weight_it_is_given(tmp_path):
    """Every branch weight placed, frozen and off meta — with the two ``_UNBUILT`` groups skipped.

    The file also carries the lm_head and the final norm: names the checkpoint has and the module
    tree deliberately does not. They have to pass for the fill to succeed, and they must not count as
    placed — that difference is what keeps this family's declared shape from drifting into a silent
    mismatch between the name map and the tree."""
    branch = _tiny_branch()
    shapes = {n: p.shape for n, p in branch.named_parameters()}
    assert len(shapes) == 31
    d = {n: torch.randn(*s, dtype=torch.float32).to(torch.bfloat16) for n, s in shapes.items()}
    for extra in ("language_model.model.norm.weight", "language_model.lm_head.weight"):
        d[extra] = torch.zeros(2, 2, dtype=torch.bfloat16)

    assert fill_understanding(branch, _save(tmp_path, "und_full.safetensors", d)) == 31
    assert not any(p.is_meta for _, p in branch.named_parameters())
    assert not any(p.requires_grad for _, p in branch.named_parameters())
    assert all(torch.equal(p, d[n]) for n, p in branch.named_parameters())


def test_fill_understanding_refuses_both_directions(tmp_path):
    """A weight the tree has no place for, and a tree the file cannot fill, are both refusals.

    The first would land as a brand-new parameter on a module nobody asked for; the second would
    leave whatever the build happened to initialise — and a conditioning built from a half-filled
    branch reports no error anywhere, it just draws different pictures.
    """
    branch = _tiny_branch()
    stray = {"language_model.model.layers.0.self_attn.bogus.weight":
             torch.zeros(4, 4, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="no place for"):
        fill_understanding(branch, _save(tmp_path, "stray.safetensors", stray))

    gen_only = {"language_model.model.layers.0.self_attn.q_proj_mot_gen.weight":
                torch.zeros(4, 4, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="wants 31 understanding-side weights"):
        fill_understanding(branch, _save(tmp_path, "gen_only_2.safetensors", gen_only))


# ---- conditioning ------------------------------------------------------------------------------

def test_encode_text_is_one_conditioning_per_caption(driver, pair):
    """Two captions, two conditionings, two lengths — nothing shared and nothing padded.

    The prefix is concatenated into the attention with no key mask, so one padded batch would make
    every picture attend the other's padding (MOSS, #221). The lengths are the proof: they differ,
    and neither is the other's length. Each conditioning carries the DiT's own three names, one
    tensor per block per side with the batch inside the stack (that is what the DiT indexes by
    block), and the time token without its batch dimension — the loader's stack gives it back.
    """
    _, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    conds = driver.encode_text(te, ["a red fox", "a very long caption with far more tokens than the first"])
    assert len(conds) == 2
    for c in conds:
        assert sorted(c) == ["prefix_keys", "prefix_time", "prefix_values"]
        assert all(isinstance(v, torch.Tensor) for v in c.values())
        assert c["prefix_keys"].shape == c["prefix_values"].shape
        assert c["prefix_keys"].shape[0] == LAYERS and c["prefix_keys"].shape[1] == 1
        assert c["prefix_keys"].shape[-1] == 128
        assert c["prefix_time"].ndim == 0
    assert conds[0]["prefix_keys"].shape[3] != conds[1]["prefix_keys"].shape[3]
    assert not torch.equal(conds[0]["prefix_values"], conds[1]["prefix_values"])


def test_an_empty_caption_still_gets_its_own_conditioning(driver, pair):
    """An empty caption is not a missing one: the system message and the protocol tokens are still
    encoded, and the result is that caption's conditioning alone."""
    _, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (empty,) = driver.encode_text(te, [""])
    assert empty["prefix_keys"].ndim == 5 and empty["prefix_keys"].shape[3] > 0


def test_batch_cond_takes_the_loaders_item_dimension_back_off(driver, pair):
    """The training loader stacks every cached conditioning across the bucket, which for this family
    puts a second batch axis in front of the prefix — and the DiT reads that as the prefix batch.

    The result has to be the layout the DiT indexes by block, or all 42 blocks are conditioned on the
    wrong dimension with no error anywhere. So it is proved by using it: a finite loss off the
    loader's own batch dict.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    batch = {f"cond__{k}": torch.stack([v]) for k, v in cond.items()}      # image_dataset.py:729
    assert batch["cond__prefix_keys"].ndim == 6
    made = driver.batch_cond(batch, "cpu")
    assert made["prefix_keys"].ndim == 5 and made["prefix_keys"].shape[0] == LAYERS
    assert made["prefix_time"].ndim == 1
    assert torch.equal(made["prefix_keys"], cond["prefix_keys"])
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        loss, _ = driver.training_loss(dit, torch.zeros(1, 3, 64, 48), made, gen)
    assert torch.isfinite(loss)


def test_stack_conds_joins_captions_of_one_length(driver, pair):
    """Two same-length captions become one conditioning — the prefix batched inside the layer stack.

    The DiT reads ``prefix_keys[0].shape[0]`` as the prefix batch (``model.py:505``), so the two
    pictures stack on dim 1, into ``(layers, 2, kv, tokens, head)``, and each block then attends its
    own picture's prefix; stacking on dim 0 would have joined their layers instead, into ``(84, 1,
    ...)``. ``prefix_time`` carries no batch axis to grow, so its two scalars concatenate into the
    ``(2,)`` the DiT reads for the image tokens' temporal index. And each picture's rows are exactly
    the ones it had alone — nothing shared, nothing padded (MOSS, #221).
    """
    _, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    conds = driver.encode_text(te, ["one", "two"])
    stacked = driver.stack_conds(conds)
    assert stacked is not None
    layers, batch, kv, tokens, head = conds[0]["prefix_keys"].shape
    assert batch == 1 and layers == LAYERS
    assert stacked["prefix_keys"].shape == (layers, 2, kv, tokens, head)
    assert stacked["prefix_values"].shape == (layers, 2, kv, tokens, head)
    assert stacked["prefix_time"].shape == (2,)
    assert torch.equal(stacked["prefix_keys"][:, 0], conds[0]["prefix_keys"][:, 0])
    assert torch.equal(stacked["prefix_keys"][:, 1], conds[1]["prefix_keys"][:, 0])
    assert torch.equal(stacked["prefix_values"][:, 1], conds[1]["prefix_values"][:, 0])
    assert torch.equal(stacked["prefix_time"][0], conds[0]["prefix_time"])
    assert torch.equal(stacked["prefix_time"][1], conds[1]["prefix_time"])


def test_stack_conds_keeps_captions_of_two_lengths_apart(driver, pair):
    """Two captions of different lengths get no shared conditioning: the prefix rides into the
    attention with no key mask to hold the padding out, so one batch of two token counts would
    change both pictures (MOSS, #221).

    Returning None is the shared contract — the trainer then runs each shape's pictures as their own
    group, and a group of one stacks as it always did."""
    _, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    assert driver.stack_conds(driver.encode_text(te, ["one", "two three"])) is None


# ---- sampling and the step ---------------------------------------------------------------------

def test_generate_follows_the_reference_schedule(driver, pair):
    """A run of the sampler on the tiny DiT: the shape, the dtype, the seed, and CFG as a blend of
    two forwards.

    ``generate`` is where the family's conventions meet: the DiT is handed ``1 - sigma``, the sample is
    drawn on the CPU in float32 and carried in the model's own precision (bf16) from there, as the
    reference carries its latent, and the same seed has to give the same picture or the parity check
    against the reference cannot be run at all.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    # the previews hand a negative to generate exactly as encode_text returned it (train.py:1854)
    cond, neg = driver.encode_text(te, ["a red fox", ""])[:2]

    out = driver.generate(dit, cond, 48, 64, steps=4, seed=7, cfg=1.0)
    assert out.shape == (1, 3, 64, 48) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.equal(out, driver.generate(dit, cond, 48, 64, steps=4, seed=7, cfg=1.0))
    assert torch.equal(out, driver.generate(dit, cond, 48, 64, steps=4, seed=99, cfg=1.0,
                                            noise=driver.initial_noise(7, 48, 64)))
    guided = driver.generate(dit, cond, 48, 64, steps=4, seed=7, cfg=4.0, neg_cond=neg)
    assert guided.shape == out.shape and not torch.allclose(guided, out)
    seen = []
    driver.generate(dit, cond, 48, 64, steps=3, seed=1, cfg=1.0, on_step=lambda d, t: seen.append(d))
    assert seen == [0, 1, 2]


def test_generate_refuses_what_the_model_is_not(driver, pair):
    """Frames, sound, and CFG with no encoded negative: refused by name."""
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    with pytest.raises(RuntimeError, match="still image model"):
        driver.generate(dit, cond, 48, 64, steps=2, seed=1, frames=3)
    with pytest.raises(RuntimeError, match="still image model"):
        driver.generate(dit, cond, 48, 64, steps=2, seed=1, audio=True)
    with pytest.raises(ValueError, match="encoded negative"):
        driver.generate(dit, cond, 48, 64, steps=3, seed=1, cfg=4.0)


def test_generate_accepts_edit_preview_references(driver, pair):
    """Previews hand ``refs`` to generate for every pair dataset (train.py:825,847).

    The picture is already inside the conditioning the cache wrote; the extra reference latents are
    the training preview's own convention, so generate must take them and ignore them rather than
    refuse a run that only asked for a picture.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["give it the house grade"])
    refs = [torch.zeros(1, 3, 2, 2)]
    out = driver.generate(dit, cond, 48, 64, steps=2, seed=1, refs=refs)
    assert out.shape == (1, 3, 64, 48)
    assert torch.equal(out, driver.generate(dit, cond, 48, 64, steps=2, seed=1))


def test_a_sigma_schedule_that_does_not_fit_is_dropped_loudly(driver, pair, caplog):
    """A schedule the loop can't step through means the user's own two settings contradict: the trainer
    takes a speed LoRA's steps and its sigmas together (train.py:1246), so they only disagree when the
    step count was overridden under a loaded LoRA. The render gets a line in the log rather than an
    exception, because ``_render_previews`` restores its state in a ``finally`` with no ``except`` — a
    refusal here stops the run that was only asking for a picture.

    What the fallback is held to: the same picture as a run with no schedule at all, the warning named,
    and a matching length honoured without one.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])

    dropped = driver.generate(dit, cond, 48, 64, steps=3, seed=1, cfg=1.0, sigmas=[1.0, 0.6, 0.0])
    assert torch.equal(dropped, driver.generate(dit, cond, 48, 64, steps=3, seed=1, cfg=1.0))
    assert torch.isfinite(dropped).all()
    assert "dropping the 3-sigma schedule" in caplog.text

    caplog.clear()
    two = driver.generate(dit, cond, 48, 64, steps=2, seed=1, cfg=1.0, sigmas=[1.0, 0.25, 0.0])
    assert two.shape == (1, 3, 64, 48) and "dropping the" not in caplog.text


def test_training_loss_is_the_velocity_mse(driver, pair):
    """One picture, one draw, one step: a finite loss and the timestep it was taken at.

    The info dict's ``t`` is what the per-image loss watch and a resume read, so it is asserted here
    rather than trusted; the timestep comes off the generator, which is why two runs over the same
    generator agree to the bit.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    latents = torch.zeros(1, 3, 64, 48)
    with torch.no_grad():
        loss, info = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3))
    assert torch.isfinite(loss) and loss.ndim == 0
    assert 0.0 <= info["t"] <= 1.0
    with torch.no_grad():
        assert torch.equal(driver.training_loss(dit, latents, cond,
                                                torch.Generator().manual_seed(3))[0], loss)


def test_batched_loss_is_the_pictures_own_steps(driver, pair):
    """The batched forward gives each picture exactly what its own step gives it, and the batch's
    loss is the mean of theirs — the parity every batching family is tested against.

    Same generator, same draw order: picture 0's timestep, picture 0's noise, picture 1's timestep,
    picture 1's noise. The two sides then differ only in whether the DiT sees the pictures one at a
    time or in one batch — and the loss, each picture's own loss (``per``, what the loss watch
    weighs and records) and each picture's own timestep (``ts``) all come out the same. The real
    42-layer architecture at test width, on the CPU; if this ever drifts across runs, the batch
    path is not the pictures' own steps anymore and the tolerances must not absorb it.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    conds = driver.encode_text(te, ["one", "two"])
    lat = torch.randn(2, 3, 64, 48, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        batched, info = driver.training_loss_batch(dit, lat, driver.stack_conds(conds),
                                                   torch.Generator().manual_seed(7))
        g = torch.Generator().manual_seed(7)
        one = [driver.training_loss(dit, lat[i:i + 1], conds[i], g) for i in range(2)]
    mean = sum(float(l) for l, _ in one) / 2
    assert abs(float(batched) - mean) <= 1e-6 * abs(mean), (float(batched), mean)
    per = [float(x) for x in info["per"]]
    assert len(per) == 2
    for p, (l, i1), t in zip(per, one, info["ts"]):
        assert abs(p - float(l)) <= 1e-6 * abs(float(l)), (p, float(l))
        assert abs(t - float(i1["t"])) <= 1e-6, (t, i1["t"])


def test_dop_cache_prefix_reaches_the_dit_with_the_loader_axis_off(tmp_path, driver, pair):
    """A DOP / caption-dropout file is read through the shared loader, which puts a batch axis in
    front of every cached value. This family's prefix already carries the batch inside its block
    stack, so the extra axis made prefix_keys[index] 5-D against a 4-D attention key (the first DOP
    step of the 7 Dec 2026 card run). The driver takes it off at the DiT boundary; the ordinary
    cache layout, which batch_cond already fixed, passes through unchanged.
    """
    from fizgig.families import cache as cache_mod, train

    desc = get("sensenova_u16")
    path = str(tmp_path / "dop.safetensors")
    prefix = torch.zeros(LAYERS, 1, 8, 7, 128, dtype=torch.bfloat16)
    cache_mod.save_cond_file(desc, path, "a caption",
                             {"prefix_keys": prefix, "prefix_values": prefix.clone(),
                              "prefix_time": torch.tensor(3)}, "item")
    loaded = train._load_dop_cond(path)
    assert loaded["prefix_keys"].shape == (1, LAYERS, 1, 8, 7, 128)
    ready = driver._dit_cond(loaded)
    assert ready["prefix_keys"].shape == (LAYERS, 1, 8, 7, 128)
    assert ready["prefix_values"].shape == (LAYERS, 1, 8, 7, 128)
    assert ready["prefix_time"].shape == (1,)
    assert driver._dit_cond({"prefix_keys": prefix})["prefix_keys"].shape == prefix.shape

    dit, _ = pair
    latents = torch.zeros(1, 3, 64, 48)
    with torch.no_grad():
        pred = driver.predict(dit, {"xt": latents, "t": 0.4}, ready)
    assert pred.shape == latents.shape


def test_a_pair_step_weights_where_the_poles_differ(driver, pair):
    """A photo-pair slider's step: identical poles give the plain loss, and a difference in one corner
    carries the step at the clamp.

    Same generator and same picture on both sides, so only the weighting moves. The first is the
    normalisation to mean 1 — a pair that differs nowhere is the family's ordinary step, to the bit.
    The second is the house's formula: the corner at ``8`` over the mean, an unchanged cell at the
    ``1 - weight`` floor, the whole field scaled to mean 1.
    """
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    latents = torch.zeros(1, 3, 8, 8)
    with torch.no_grad():
        plain = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3))[0]
        same = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3),
                                    diff_ref=latents, diff_weight=0.5)[0]
    assert abs(float(same) - float(plain)) <= 1e-6 * abs(float(plain))
    corner = latents.clone()
    corner[:, :, 0, 0] = 1.0
    with torch.no_grad():
        step = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3),
                                    diff_ref=corner, diff_weight=0.5)[0]
    state = driver.noise_latents(latents, torch.Generator().manual_seed(3))
    target = driver.map_target(state["x0"], state)
    with torch.no_grad():
        se = (driver.predict(dit, state, cond) - target).pow(2).mean(dim=1)
    d = (state["x0"] - corner).abs().mean(dim=1)
    dm = d.mean().clamp_min(1e-8)
    w = (1.0 - 0.5) + 0.5 * (d / dm).clamp(max=8.0)
    w = w / w.mean().clamp_min(1e-8)
    assert abs(float(step) - float((se * w).mean())) <= 1e-6 * abs(float((se * w).mean()))


def test_an_edit_pair_draws_the_same_loss_as_the_caption_alone(driver, pair):
    """The picture is already inside the conditioning the cache wrote, so an edit pair's ``refs`` is
    accepted and ignored: the same seed draws the same timesteps and the same noise, and the loss is
    the velocity MSE either way."""
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    latents = torch.zeros(1, 3, 64, 48)
    with torch.no_grad():
        plain, _ = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(5))
        withrefs, _ = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(5), refs=[latents])
    assert float(plain) == float(withrefs)


def test_an_edit_conditioning_keeps_the_scalar_prefix_time(driver):
    """The edit arm's time is the grid's last temporal index — a scalar, not the text arm's (batch,) row.

    The driver used the text arm's ``[0]`` on it. That is an IndexError under torch 2.15, and the
    edit-conditioning checks stop at ``text_model``, where the rule is arithmetic; they never drove
    the encoder's handoff.

    The branch here is the seam ``encode_conditioning`` already exposes for synthetic models: it
    returns the shape the real branch returns, without the 4096-wide tower a tiny check cannot hold.
    """
    class _EditBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def preprocess_prefix(self, text_input_ids, compute_dtype=None, **_kwargs):
            prefix = torch.zeros(text_input_ids.shape[1], WIDTH)
            return [prefix], [prefix.clone()], torch.tensor(text_input_ids.shape[1], dtype=torch.long)

    te = SimpleNamespace(tokenizer=_Tokenizer(), model=_EditBranch())
    (cond,) = driver.encode_text_with_references(te, ["give it the house grade"],
                                                 [[np.zeros((64, 64, 3), np.uint8)]])
    assert cond["prefix_time"].ndim == 0


def test_activation_cache_replays_unchanged_blocks(driver, pair):
    from fizgig.families.act_cache import ActivationCache, block_modules

    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    modules = block_modules(driver, dit)
    assert len(modules) == len(dit.layers)

    cache = ActivationCache()
    calls = {bid: 0 for bid in modules}
    for bid, module in modules.items():
        original = module.forward

        def counted(*args, _original=original, _bid=bid, **kwargs):
            calls[_bid] += 1
            return _original(*args, **kwargs)

        module.forward = counted

    sig = {bid: 1.0 for bid in modules}

    def render():
        with cache.render(dit, modules, "same-prompt-and-settings", sig):
            return driver.generate(dit, cond, 48, 64, steps=2, seed=4, cfg=1.0,
                                   on_step=lambda done, total: cache.step(done))

    first = render()
    assert cache.last_replayed == 0
    assert all(n == 2 for n in calls.values())
    before = dict(calls)
    second = render()
    assert cache.last_replayed == len(modules)
    assert torch.equal(first, second)
    # Step one is replayed; the later step still executes every block.
    assert all(calls[bid] == before[bid] + 1 for bid in modules)


def test_generation_attention_routes_through_int8(driver, pair, monkeypatch):
    from fizgig.sensenova import model as dit_tree

    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    original_sdpa = dit_tree.F.scaled_dot_product_attention
    calls = 0

    def attend(query, key, value):
        nonlocal calls
        calls += 1
        return original_sdpa(query, key, value, enable_gqa=True)

    def unexpected_sdpa(*args, **kwargs):
        raise AssertionError("the INT8 route must not fall back to SDPA")

    monkeypatch.setattr(dit_tree._i8a, "attend", attend)
    monkeypatch.setattr(dit_tree.F, "scaled_dot_product_attention", unexpected_sdpa)
    driver.generate(dit, cond, 48, 64, steps=1, seed=4, cfg=1.0)
    assert calls == len(dit.layers)


def test_generation_attention_falls_back_to_sdpa(driver, pair, monkeypatch):
    from fizgig.sensenova import model as dit_tree

    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    original_sdpa = dit_tree.F.scaled_dot_product_attention
    calls = 0

    def sdpa(query, key, value, **kwargs):
        nonlocal calls
        calls += 1
        assert kwargs["enable_gqa"] is True
        return original_sdpa(query, key, value, **kwargs)

    monkeypatch.setattr(dit_tree._i8a, "attend", lambda query, key, value: None)
    monkeypatch.setattr(dit_tree.F, "scaled_dot_product_attention", sdpa)
    driver.generate(dit, cond, 48, 64, steps=1, seed=4, cfg=1.0)
    assert calls == len(dit.layers)


# ---- Background kept: masked training with part of the background left out ------------------------

def _masked_step(driver, pair, th=12, tw=12):
    dit, branch = pair
    te = SenseNovaPrefixEncoder(_Tokenizer(), branch, "cpu")
    (cond,) = driver.encode_text(te, ["a red fox"])
    latents = torch.rand(1, 3, th * 32, tw * 32, generator=torch.Generator().manual_seed(1)) * 2 - 1
    mask = torch.full((1, 1, th * 32, tw * 32), 0.1)
    mask[..., 5 * 32:7 * 32, 5 * 32:7 * 32] = 1.0
    return dit, cond, latents, mask


class _Prior:
    weight = 0.5

    @staticmethod
    def base(forward):
        with torch.no_grad():
            return forward() + 0.01


@pytest.mark.parametrize("prior", [None, _Prior()])
def test_background_kept_with_every_token_is_the_ordinary_masked_loss(driver, pair, monkeypatch, prior):
    from fizgig.families import thinning
    dit, cond, latents, mask = _masked_step(driver, pair)

    def step():
        with torch.no_grad():
            return driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3), loss_mask=mask,
                                        prior=prior)
    off, info = step()
    driver.background_kept = 0.25
    monkeypatch.setattr(thinning, "thin_tokens",
                        lambda mw, *a, **k: (torch.arange(mw.numel()), 0.5, mw.numel()))
    on, kept_info = step()
    assert torch.allclose(off, on, rtol=1e-5) and info == kept_info


def test_background_kept_runs_fewer_tokens_at_their_own_positions(driver, pair, monkeypatch):
    from fizgig.families import thinning
    dit, cond, latents, mask = _masked_step(driver, pair)
    driver.background_kept = 0.25
    keeps, lengths = [], []
    real = thinning.thin_tokens
    monkeypatch.setattr(thinning, "thin_tokens", lambda *a, **k: keeps.append(real(*a, **k)) or keeps[-1])
    layer = dit.layers[0]
    hook = layer.register_forward_hook(lambda m, args, out: lengths.append(args[0].shape[1]))
    loss, _ = driver.training_loss(dit, latents, cond, torch.Generator().manual_seed(3), loss_mask=mask)
    loss.backward()
    hook.remove()
    keep, _, n = keeps[0]
    assert torch.isfinite(loss) and n < 144 and lengths == [n]
    assert layer.self_attn.q_proj.weight.grad.abs().sum() > 0
    # a token's position travels with it: the same number of tokens from elsewhere predict something else
    state = driver.noise_latents(latents, torch.Generator().manual_seed(3))
    flat = {**state, "xt": torch.zeros_like(latents)}
    with torch.no_grad():
        a = driver._velocity(dit, flat["xt"], 0.5, cond, token_keep=torch.arange(0, 20))[..., :32, :32]
        b = driver._velocity(dit, flat["xt"], 0.5, cond, token_keep=torch.arange(100, 120))[..., 8 * 32:9 * 32, 4 * 32:5 * 32]
    assert a.shape == b.shape and not torch.allclose(a, b)


def test_the_pixel_head_is_exact_wherever_the_loss_is_taken():
    """The real head on a grid with holes: a kept token with all its neighbours comes out as in the whole picture,
    to the bit, and one beside a hole doesn't - which is why the loss leaves those out."""
    from fizgig.families import thinning
    torch.manual_seed(0)
    head = dit_tree.ConvDecoder().eval()
    full = torch.randn(1, 4096, 8, 9)
    keep = torch.tensor([r * 9 + c for r in range(8) for c in range(9) if r < 4 or c > 5])
    holed = torch.zeros_like(full).flatten(2).index_copy(2, keep, full.flatten(2)[:, :, keep]).view_as(full)
    at = thinning.whole_neighbours(keep, 8, 9)
    kept = torch.zeros(72, dtype=torch.bool).index_fill(0, keep, True).view(8, 9)
    assert at.any() and (kept & ~at).any() and not (at & ~kept).any()
    with torch.no_grad():
        off = (head(full) - head(holed)).abs().amax(1)[0]
    off = off.view(8, 32, 9, 32).amax(dim=(1, 3))
    assert float(off[at].max()) <= 1e-5
    assert float(off[kept & ~at].min()) > 1e-3


def test_the_background_still_counts_in_the_loss():
    """Drawn in patches, some background always has its neighbours beside it; the subject always does."""
    from fizgig.families import thinning
    mw = torch.full((1, 22, 22), 0.1)
    mw[0, 8:15, 9:14] = 1.0
    subject = mw[0] > 0.5
    near = torch.nn.functional.max_pool2d(subject[None, None].float(), 3, 1, 1)[0, 0] > 0
    seen = torch.zeros(22, 22, dtype=torch.bool)
    for frac in (0.25, 0.5):
        for seed in range(40):
            g = torch.Generator().manual_seed(seed)
            keep, _, n = thinning.thin_tokens(mw, 60, g, frac, block=4)
            assert keep.unique().numel() == n and torch.equal(keep, keep.sort().values)
            at = thinning.whole_neighbours(keep, 22, 22)
            assert at[near].all()
            assert (at & ~near).sum() >= 4, (frac, seed)
            seen |= at
    assert seen.all()                                   # over a run every part of the background gets its turn
