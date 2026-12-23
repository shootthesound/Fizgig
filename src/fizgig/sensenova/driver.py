"""SenseNova U1.6 — the family driver.

``families/sensenova_u16.py`` is the facts about the model; this file is the behaviour, and two of
this model's shapes are unlike every other family's.

**Conditioning that is not an embedding.** U1.6's text conditioning is the prefix key/value
stream its understanding branch leaves behind
(``text_model.SenseNovaUnderstandingModel.preprocess_prefix``), not hidden states a DiT
cross-attends to. It reaches the DiT as three named arguments — ``prefix_keys``, ``prefix_values``,
``prefix_time`` — so ``encode_text`` returns exactly those three under exactly those names and every
DiT call splats them straight in. They leave as stacked tensors rather than the per-block lists
``preprocess_prefix`` returns for two reasons: the shared text cache writes whatever ``encode_text``
hands back (``families/cache.py:88`` runs every value through ``v.detach().cpu().contiguous()`` and
saves the result as safetensors, so a list value crashes the cache and 42 numbered keys would be a
cache format of this family's own invention), and the DiT is indifferent between the two —
``model.py``'s ``_forward`` indexes ``prefix_keys[index]`` for block ``index``, and a
``(42, batch, 8, tokens, 128)`` tensor indexes exactly like a 42-element list.

**No VAE.** The model is a pixel-space DiT: its input is a 3-channel picture at a merged
32-patch step and its output is the same shape. So ``load_vae`` returns the identity module ComfyUI
builds for precisely this kind of model (``comfy/pixel_space_convert.py``'s
``PixelspaceConversionVAE`` — a parameter, an ``encode`` and a ``decode`` that return their input),
``encode_images`` is the house's uint8-to-[-1,1] conversion and ``decode`` its inverse, and a
"latent" in this family means the picture itself. The reasoning for the identity over ``None`` is on
``load_vae``; the [bucket_step=32]{.title-ref} the description declares is the same fact seen from
the size side.

Everything the port defers is deferred in the description's ``not_offered`` with its reason, and this
file stays inside that list: no fine-tune spec, no workbench engine, no park-for-preview. Four
abilities are offered and live here: block swap (``enable_block_swap``, on the family's own mover),
edit conditioning (``encode_text_with_references``), the photo-pair slider's per-cell weighting
(``training_loss``'s ``diff_ref``) and the mask's (``weighted_loss``). The batched loss is a fifth:
``stack_conds`` and ``training_loss_batch`` implement it, the description offers ``batch_training``
against a measured ``batch_gb``, and what keeps Auto on one picture a step is that a second picture's
speed is unmeasured, not a missing path.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fizgig.families import thinning
from fizgig.families.driver import FamilyDriver, prior_base, weighted_loss, with_prior
from fizgig.krea2.safetensors_utils import MemoryEfficientSafeOpen
from fizgig.minimax.convrot import parse_comfy_quant
from fizgig.sensenova import branches, loader, prompts, sampling, text_model
from fizgig.sensenova.int8_resident import keep_convrot

logger = logging.getLogger(__name__)

# The two parts of the understanding tree ``text_model`` deliberately does not build, and so the only
# understanding-side names the load may pass over: the final RMSNorm (its one reader is the
# text-decode path) and the LM head (the thinking pass is deferred). ``text_model.py``'s header carries
# the reasons; anything else the tree lacks is a name-map disagreement and a hard refusal, exactly as
# ``loader.fill_dit`` refuses one.
_UNBUILT = ("language_model.model.norm.", "language_model.lm_head")

# The two prefix tensors whose stack carries the batch *inside* it — (layers, batch, kv, tokens,
# head), the layout the DiT indexes by block. Every path that re-axes or re-batches the
# conditioning has to know this pair, and a third prefix tensor joining it means all of them move
# together — hence one name (``batch_cond``, ``_dit_cond`` and ``stack_conds`` below).
_PREFIX_KV = ("prefix_keys", "prefix_values")


class PixelSpaceIdentityVAE(nn.Module):
    """The no-VAE VAE: ``encode`` and ``decode`` return what they are given.

    The shape of ComfyUI's own answer for a pixel-space model
    (``comfy/pixel_space_convert.py``), kept that shape because the house treats the VAE as a module
    rather than as a promise: every driver's decode reads ``next(vae.parameters())`` for the device
    and dtype to line the latents up with, and the shared layer loads the piece unconditionally on
    every path that touches pictures — the latent cache (``families/cache.py:209``), the previews
    (``families/preview_worker.py:119``, ``families/train.py:1871``) and the offline check
    (``families/offline_check.py:33``). Returning ``None`` would turn each of those into a crash
    inside code this family must not edit; the identity costs one float and keeps all of them the
    shape they already are.

    The parameter is never trained and never read — it is what makes the identity a module. The
    value range is the shared one: ``encode_images`` puts a uint8 picture at 0..255 into [-1,1] and
    ``decode`` is its exact inverse, which is also the reference's width (ComfyUI's pixel branch
    applies ``image * 2 - 1`` and its pixel VAE converts nothing).
    """

    def __init__(self):
        super().__init__()
        self.pixel_space_vae = nn.Parameter(torch.tensor(1.0))

    def encode(self, pixels, *_args, **_kwargs):
        return pixels

    def decode(self, samples, *_args, **_kwargs):
        return samples


class SenseNovaPrefixEncoder:
    """What ``load_text_encoder`` hands back: the understanding branch, its tokenizer, and a way to
    drop the branch without dropping the holder.

    ``encode_text`` is the only thing that reaches it, and it reaches it through
    ``prompts.encode_conditioning`` — so the holder carries the two objects that call takes and
    nothing else. ``unload`` rebinds the branch onto the meta device, which is the one operation
    that frees an ``nn.Module``'s storage while anything already encoded from it stays valid (the
    ABC wraps every ``unload_text_encoder`` in ``release_memory()``).
    """

    def __init__(self, tokenizer, model, device):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def unload(self):
        self.model.to("meta")


def _understanding_state_name(raw: str) -> str:
    """A raw understanding-side checkpoint name -> the name ``text_model``'s tree holds it under.

    ``branches.text_encoder_name`` is the contract (``text_model.py``'s header states it): it is
    ``"text_encoders." + <the state-dict name>``, with the ``vision_model.embeddings.`` fold
    inside. The namespace prefix is the one thing the module tree does not carry, so it comes off
    here; nothing else is rewritten.
    """
    return branches.text_encoder_name(raw).removeprefix("text_encoders.")


def _read_understanding(f, raw: str, names, dtype: torch.dtype, device=None) -> torch.Tensor:
    """One understanding-side weight, from the file's storage to a ``dtype`` tensor on ``device``.

    The same decode the generation side uses — ``loader.decode_int8``, which is row-chunked above
    67.1 M elements and is what keeps the 151936 x 4096 embedding (622.4 M parameters, an int8
    payload of its own in this build) from holding a full fp32 copy of itself. A marker that isn't
    ``int8_tensorwise`` is refused rather than decoded the wrong way, as on the generation side:
    an unrotated U1.6 weight decodes to values that are quietly wrong.
    """
    module = raw[: -len(loader.WEIGHT_SUFFIX)] if raw.endswith(loader.WEIGHT_SUFFIX) else None
    if module is None or module + loader.QUANT_SUFFIX not in names:
        return f.get_tensor(raw, device=device, dtype=dtype)   # a dense weight: read it as it is
    marker = module + loader.QUANT_SUFFIX
    conf = parse_comfy_quant(f.get_tensor(marker))
    if not isinstance(conf, dict) or conf.get("format") != loader.INT8_FORMAT:
        raise ValueError(f"{marker} is not a {loader.INT8_FORMAT} marker: this build decodes int8 "
                         f"ConvRot only")
    # Read onto the target before the decode, as on the generation side: this is the path the
    # 151936 x 4096 embedding comes through, and a host-side decode followed by a copy was the whole
    # cost of it. ``device=None`` keeps the CPU read.
    dense = loader.decode_int8(f.get_tensor(raw, device=device),
                               f.get_tensor(module + loader.SCALE_SUFFIX, device=device), conf,
                               out_dtype=dtype)
    return dense


def fill_understanding(model: nn.Module, path: str, *, dtype=torch.bfloat16,
                       device=None, int8_resident: bool = False) -> int:
    """Place the file's understanding-side weights on ``model``, by name, frozen. Returns how many.

    The mirror of ``loader.fill_dit`` for the branch that file calls understanding: placement is by
    the name ``_understanding_state_name`` produced, never by position and never by a second name
    map. Both directions are refused rather than allowed — a weight the module doesn't have would
    land as a brand-new parameter, and a module weight the file lacks would keep whatever it was
    built with — with the single exception of ``_UNBUILT``, the three groups the branch declares
    absent. Not strict by name, strict by coverage: after the walk nothing may still be on meta.

    ``int8_resident`` keeps ConvRot-marked Linears and the token embedding in the file's int8
    storage (``sensenova/int8_resident.py``) rather than decoding them to `dtype`; dense weights and
    unrotated markers still take the ordinary path. The default remains the decoded load, so callers
    that do not ask for the resident form get exactly the weights they did before.
    """
    # The reader this fill hands its device to asks it for its ``.type`` (krea2/safetensors_utils.py:272),
    # so a device arriving as a string raised ``AttributeError: 'str' object has no attribute 'type'``
    # before a single weight landed: the way the first real-card run died on 4 Dec at ``load_dit``
    # (loader.py:232), and the way the first Studio render died here on 6 Dec. Convert once, as there.
    device = torch.device(device) if device is not None else None
    wanted = {name for name, _ in model.named_parameters()}
    placed = set()
    with MemoryEfficientSafeOpen(path) as f:
        names = set(f.keys())
        for raw in sorted(names):
            if raw.endswith(loader.QUANT_SUFFIX) or raw.endswith(loader.SCALE_SUFFIX):
                continue                                        # consumed by the decode, never decoded
            if branches.key_branch(raw) != "understanding":
                continue
            state = _understanding_state_name(raw)
            if state not in wanted:
                if state.startswith(_UNBUILT):
                    continue
                raise ValueError(f"{path}: {raw} is an understanding-side weight this branch has no "
                                 f"place for ({state}) — the name map and the module tree disagree")
            parent, _, leaf = state.rpartition(".")
            owner = model.get_submodule(parent)
            if not hasattr(owner, leaf):
                raise ValueError(f"{path}: the module has no {state} for {raw} — the name map and the "
                                 f"module tree disagree, and placing it would add a parameter")
            if int8_resident and leaf == "weight":
                module = raw[: -len(loader.WEIGHT_SUFFIX)]
                marker = module + loader.QUANT_SUFFIX
                if marker in names:
                    resident = keep_convrot(owner, f.get_tensor(raw, device=device),
                                            f.get_tensor(module + loader.SCALE_SUFFIX, device=device),
                                            parse_comfy_quant(f.get_tensor(marker)), dtype)
                    if resident is not None:
                        model.set_submodule(parent, resident)
                        placed.add(state)
                        continue
            setattr(owner, leaf, nn.Parameter(_read_understanding(f, raw, names, dtype, device),
                                              requires_grad=False))
            placed.add(state)
    left = sorted(wanted - placed)
    if left:
        raise ValueError(f"{path}: the branch wants {len(left)} understanding-side weights the file "
                         f"doesn't have (first: {left[0]})")
    return len(placed)


def _compute_device(dit, default):
    """Where this DiT runs, as opposed to where some of its weights are parked.

    The house's rule on a base that may be streamed: the first parameter actually resident on the card
    (``minimax/driver.py:876`` does exactly this for H3). A plain ``next(dit.parameters())`` is wrong on
    a run of this family twice over — a quantised block weight IS the first parameter, and under
    ``--blocks_to_swap`` the parked ones sit on the host — and the tensors are no guide either: the
    noise a render starts from is CPU float32 by house convention (``initial_noise``). A CPU-only
    process (the checks) has no card-resident parameter, and there the default is the right answer.
    """
    return next((p.device for p in dit.parameters() if p.device.type == "cuda"), default)


class SenseNovaU16Driver(FamilyDriver):
    """What a run does with the pieces in ``fizgig/sensenova/``."""

    # A frozen LoRA base — the only kind this family trains — copies host→device only, which is exactly
    # the case the plain streamer documents (krea2/offloading.py); the ring is the same case with the
    # base quantised, which is what a run of this family's published file is.
    send_only_block_swap = True

    # The published file IS the int8 base: ConvRot codes plus one fp32 scale per output row. Keeping
    # those codes is what `precision="int8"` means here, so ``load_planned`` returns the resident
    # model and the shared per-row absmax re-quantisation in ``quant._quantize_one`` must never run —
    # measured 0.90-8.62% away from the file's own weights against 0.47% for keeping them, and the
    # unrotated ``int8_weight_only_forward`` would then read them in the wrong basis. The shared
    # `int8_fp32_scales` / `int8_weight_only` knobs are inert on this family: there is no fresh
    # quantisation scale to compute and no A8W8 switch on a frozen ConvRot Linear.

    # ---- models ---------------------------------------------------------------------------------
    def load_planned(self, path, device, precision: str, blocks_to_swap: int):
        """The published file's int8 codes are already the base, so there is nothing to re-quantise.

        H3 and Qwen Image 2.1 make the same choice in their own ``load_planned``. NF4 genuinely needs
        the dense decode, so an nf4 request goes the shared way; an int8 run keeps its codes at every
        footprint, swapped included. The H2D mover pairs a resident ConvRot Linear by its own
        ``.qdata``/``.wscale`` buffers (``sensenova/offloading.py:SenseNovaStreamOffloader._swap_entry``)
        and streams the codes themselves — ~1 byte/param, the same traffic a dense decode would pay for a
        weight it never needs. The requantisation (0.90–8.62% off the checkpoint against 0.47% for the
        file's own codes) therefore never runs for this family, at any footprint.

        A precision this family does not offer becomes int8 rather than being honoured or refused.
        ``WorkbenchEngine.ensure_pipeline`` asks for bf16 whenever the card holds ``dit_gb`` + 6 GB
        free, and ``dit_gb`` is the *decoded* size — 16.33 GB — so any card with 22.33 GB free is
        handed exactly that request, and a second door reaches the same place (the ``elif`` there
        rewrites any explicit precision outside ``precisions`` to bf16). Letting it through decodes
        15.22 GiB of bf16 onto the card where the resident form holds 7.67 GiB of codes, and nothing
        stops it: ``_refuse_wrong_build`` reads the header, and the file genuinely is int8 — it has
        never defended against a bf16 *request*, only a bf16 *file*. Refusing it leaves the Studio
        with no build at all. H3, the only other family with no bf16 in ``precisions``, answers the
        same question the same way (``minimax/driver.py:198``). BF16 as a build stays deferred — the
        family absorbs a request it never offered. Training cannot reach it: ``launch.precision_key``
        turns any label outside ``precisions`` into "auto", which ``quant.plan`` resolves to an
        offered precision.
        """
        if precision == "nf4":
            return None
        self._refuse_wrong_build(path)
        swap = int(blocks_to_swap or 0)
        dit = loader.load_dit(path, device, int8_resident=True)
        if swap:
            self.enable_block_swap(dit, swap, device, supports_backward=True, send_only=True)
            return dit, swap
        logger.info("[precision] U1.6 int8 ConvRot: keeping the file's own codes, no re-quantisation")
        return dit, 0

    def load_dit(self, path: str, device):
        """The generation DiT, decoded from the published int8 ConvRot file.

        The refusal comes first and reads the header, so a file that isn't the build this family
        loads never starts a 16.33 GB decode on its way to a confusing failure.
        """
        self._refuse_wrong_build(path)
        return loader.load_dit(path, device)

    @staticmethod
    def _refuse_wrong_build(path: str) -> None:
        """Name the reason a file can't become this family's DiT, from its header and never its name.

        Three cases, in the order the header answers them: a file ``generation_tensors`` won't read
        honestly at all (no valid markers, mixed branches, a companion beside a dense weight); no
        generation-side weights, which is an understanding-only file — the same 42 layers, but the
        plain expert, and there is no DiT in it; and generation-side weights that are all dense,
        which is a bf16 build. The last one would decode fine and is still refused: PR 1's loader,
        its size figures and its parity work are all against the published ConvRot int8 file, and a
        silently accepted second build is a second answer to a question that has one.
        """
        try:
            index = loader.generation_tensors(path)
        except ValueError as exc:
            raise ValueError(f"{path}: not the SenseNova U1.6 build this family loads — {exc}") from exc
        if not index:
            raise ValueError(f"{path}: no generation-side weights — every name in this file is "
                             f"text-side (understanding), so there is no DiT in it to load")
        if not any(t.dtype == "I8" for t in index.values()):
            raise ValueError(f"{path}: none of its {len(index)} generation-side weights is int8 — this "
                             f"is a dense (bf16/fp32) build, and PR 1 loads the published ConvRot int8 "
                             f"file only")

    def precision_problem(self, precision: str, dit_path: str) -> str:
        """Always "": both of the family's precisions come from the same published int8 file.

        The hook is for a precision only some files support (H3's int8 needs a pruned file, #357).
        U1.6 has no such split — int8 keeps the file's own ConvRot codes, NF4 decodes them and
        quantises — so there is no file/precision pair this driver can object to. A file that isn't
        that build is refused where it matters, by ``load_dit`` and ``load_planned``.
        """
        return ""

    def max_blocks_to_swap(self, dit=None):
        """40: the trunk's 42 blocks with at least two kept resident — the shared rule for a uniform
        DiT, and the same figure the description's ``architecture_entry`` gives as ``blocks_swap_max``."""
        return (len(dit.layers) if dit is not None else self.description.n_blocks) - 2

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True, send_only=False):
        """Hand the streamed blocks to the family's own mover — ``sensenova/offloading.py``.

        Called with the DiT on CPU (families/quant.py:186), and the base contract
        (families/driver.py:145) is to leave everything the offloader does not own on `device`: that
        move happens at the end here. The mover is the shared H2D ring's class with this family's
        pairing applied, so ``krea2/offloading.py`` stays untouched and every other family streams
        exactly what it streamed before. What it streams is decided by what it pairs: a resident
        ConvRot Linear's own codes — its ``.qdata``/``.wscale`` buffers, the file's int8 precision,
        never a dense decode — so the resident build ``load_planned`` returns is the same build
        swapped and unswapped. The re-quantised int8 base streams as before (its codes are the weight
        and its scale a registered buffer), and the shared 4-bit form does not (its packed bytes are
        plain attributes only the ring can move).
        """
        from fizgig.families.quant import pin_swap_ok
        from fizgig.krea2.offloading import BlockSwapConfig
        from fizgig.sensenova.offloading import create_offloader

        device = torch.device(device)
        blocks = list(dit.layers)
        old = getattr(dit, "offloader", None)
        if old is not None:
            old.remove_hooks()                        # a replaced offloader's stale hooks double-swap blocks
        dit.blocks_to_swap = num_blocks
        # pin_swap_ok sizes the pinned allocation in GB, not a device: with the preference on, passing
        # the device here reached float(torch.device) and killed setup with a TypeError. The tail's
        # weights and buffers are what the offloader parks, so that is the figure it gets.
        tail_gb = sum(p.numel() * p.element_size() for b in blocks[len(blocks) - num_blocks:]
                      for p in (*b.parameters(), *b.buffers())) / 1e9
        # FIZGIG_SWAP_DEBUG=1 traces every move, wait and backward hook of the swap: the backward
        # recompute met a parked int8 weight (5 Dec 2026), and only the ordering at the crash says whether
        # a load was skipped or the module sat outside the swap jobs. Off otherwise, so a normal row
        # prints nothing.
        dit.offloader = create_offloader("sensenova", blocks, len(blocks), num_blocks, BlockSwapConfig(
            device, supports_backward=supports_backward, h2d_only=send_only,
            use_pinned_memory=pin_swap_ok(tail_gb), debug=os.environ.get("FIZGIG_SWAP_DEBUG") == "1"))
        # The model holds the whole block list back while it moves the rest, then asks the offloader
        # to place the blocks it owns (classic prepare / ring prepare). Without this, patch_embed,
        # both timestep embedders, norm and head stay on the host and step 0 meets a CPU Conv2d.
        dit.move_to_device_except_swap_blocks(device)

    def block_swap_mode(self, dit, inference: bool) -> None:
        """Put the blocks where the next forward starts, in whichever mode the caller is entering.

        The shared offloader swaps block 0 out to bring block 4 in and only a backward undoes that, so the
        placement is needed on both entries: a training-maps / DOP / masked-prior preview followed by the
        real step met 'mat2 is on cpu' with its activations on the card (the simulated-card parked-adapter
        check), and the mirror — the step's own layout entering the maps' forward with 10 blocks swapped on
        hardware — met 'found at least two devices, cuda:0 and cpu' inside the maps' first epoch (the card
        run-list's arm B, 7 Dec 2026). Krea 2 switches its model both ways (krea2/driver.py:157); this model
        has no switch, so the driver makes the two calls its switch makes: forward-only on the offloader for
        the direction, then the placement.
        """
        if not dit.blocks_to_swap:
            return
        set_forward_only = getattr(dit.offloader, "set_forward_only", None)
        if set_forward_only is not None:
            set_forward_only(bool(inference))
        dit.prepare_block_swap_before_forward()

    def dit_gb(self, path: str) -> float:
        """The DiT as ``load_dit`` builds it, in GB: the decoded size, not the file's.

        The released file is 17,628,895,236 B (17.63 GB) of int8 codes, per-row scales and markers;
        what it decodes to is 16,333,743,488 B (16.33 GB) of bf16 — 563 weights, 8,166,871,744
        parameters. The base's ``os.path.getsize`` would over-state the model by 1.3 GB, and this
        number is what ``families/quant.py`` sizes precisions and the short-RAM check against, so
        the file's size is the wrong quantity to hand it. Arithmetic on the header's shapes, never a
        measurement (``loader.decoded_size_bytes``).
        """
        return loader.decoded_size_bytes(path) / 1e9

    def enable_gradient_checkpointing(self, dit, on: bool = True) -> None:
        dit.enable_gradient_checkpointing(on)

    # ---- the VAE there isn't ---------------------------------------------------------------------
    def load_vae(self, path: str, device):
        """The identity (``PixelSpaceIdentityVAE``) — and ``path`` is not looked at.

        There is no VAE file for this model, so there is no path to honour: the description's vae
        row is optional and sits ``inside`` the DiT's own file, and a card that never downloads a
        second file still gets pictures. The identity is built on ``device`` like any other VAE so
        the ``next(vae.parameters())`` reads in ``decode`` behave as they do everywhere else.

        Why the identity and not ``None`` is on the class: the shared layer's picture paths are
        written against a module, this family may not edit them, and an identity is what ComfyUI
        itself does for a pixel-space model. It also makes the cache honest — the latent cache's
        entries are the training pictures in [-1,1], which is exactly what the DiT is conditioned
        on and generated its output in, so nothing is encoded away and nothing has to be recovered.
        """
        return PixelSpaceIdentityVAE().to(device).eval()

    # ---- text encoder (the understanding branch, same file) --------------------------------------
    def load_text_encoder(self, path: str, device):
        """The understanding branch and the tokenizer, out of the DiT's own file.

        One file, two experts: the generation side is the DiT and the understanding side is the
        branch whose prefix K/V conditions every DiT block, so the text encoder's path is the DiT's
        path (the description's text-encoder row says so with ``inside``). The branch is built on
        meta first and filled by name — the same shape as ``loader.load_dit`` — and it is frozen
        before it leaves: it is never a training target, and a LoRA bound here would rewrite the
        conditioning the whole memory model assumes is fixed while every step still reported
        success.

        The tokenizer is not in the file and not in this repo's hands: it comes from the
        ``helper_files`` repo the description lists, through ``from_pretrained`` so a cached setup
        runs offline. The reference builds it the same way — five files, ``Qwen2Tokenizer``, no
        ``tokenizer.json`` in the repo (``prompts.py``'s header).

        Weights stay in the file's int8 ConvRot form: 8.75 GiB resident where decoding the branch
        to bf16 took 17.45 GiB, which is the difference between fitting a 12 GB card for text
        caching and not fitting it. The embedding is gathered out of its codes, not decoded.
        """
        from transformers import Qwen2Tokenizer
        with torch.device("meta"):
            model = text_model.SenseNovaUnderstandingModel()
        placed = fill_understanding(model, path, device=device, int8_resident=True)
        left = [n for n, p in model.named_parameters() if p.is_meta]
        if left:
            raise ValueError(f"{path}: {len(left)} understanding-side parameters are still on meta "
                             f"(first: {left[0]}) — the fill did not place them")
        model.to(device).eval().requires_grad_(False)
        repo = self.description.helper_files[0][0]
        tokenizer = self.from_pretrained(Qwen2Tokenizer, repo)
        logger.info(f"[text] U1.6 understanding branch: {placed} weights from {path}, tokenizer from "
                    f"{repo}")
        return SenseNovaPrefixEncoder(tokenizer, model, device)

    def unload_text_encoder(self, te) -> None:
        te.unload()

    # ---- encoding (the generic cache calls these) ------------------------------------------------
    def encode_images(self, vae, images: list) -> list:
        """uint8 (H, W, 3) arrays -> the same pictures as float (3, H, W) in [-1, 1].

        No encoder runs; the conversion is the house's (``moss_image/driver.py``: ``.div(127.5)
        .sub(1.0)`` after taking the first three channels), because the shared layer hands over
        numpy arrays at 0..255 and every family's ``decode`` is the exact inverse of that. It stays
        in float32 on the CPU like every other family's cached latents, and it is the CPU residency
        that does the work: the cache never reaches the card at any precision, so no card — of any
        size — holds a second precision of the same picture.
        """
        out = []
        for a in images:
            x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1).float()
            out.append(x.div(127.5).sub(1.0))
        return out

    @torch.no_grad()
    def encode_text(self, te, captions: list) -> list:
        """Captions -> one conditioning dict each, in the DiT's own three names.

        One caption, one dict, never a padded batch — ``prompts.encode_conditioning`` states why
        (MOSS went through it, #221: the prefix is concatenated into the attention with no key
        mask, so padding makes every picture attend the padding and the pictures change). Two
        captions of the same length could share a pass, but nobody has measured that, so each
        conditioning stands alone and carries its own token count.

        The per-block lists ``preprocess_prefix`` returns are stacked into one tensor per side with
        the batch *inside* the stack — ``(layers, batch, kv, tokens, head)`` — because that is the
        layout the DiT indexes by block (``prefix_keys[index]``, ``model.py:516``). ``prefix_time``
        is stored without it: one value per caption, and the loader's stack gives it the ``(batch,)``
        the DiT reads. The same stack is wrong for the two prefix tensors, and ``batch_cond`` below
        takes it back off; the render callers hand a conditioning to ``generate`` exactly as it comes
        out of here. The module docstring carries why the cache needs tensors rather than lists.
        """
        # One fill, one dtype: ``fill_understanding`` decodes every weight the file carries on this side
        # to the same bf16, so the first parameter's dtype is the encoder's. That is a dependency worth
        # naming — were the fill ever to mix them (an fp32 norm beside bf16 Linears), this would read
        # whichever the tree registers first and the conditioning would come out in it, silently.
        compute = next(te.model.parameters()).dtype
        conds = prompts.encode_conditioning(te.tokenizer, te.model, captions, compute_dtype=compute)
        return [{"prefix_keys": torch.stack(c["prefix_keys"]),
                 "prefix_values": torch.stack(c["prefix_values"]),
                 "prefix_time": c["prefix_time"][0]} for c in conds]

    supports_references = True

    def load_reference_text_encoder(self, path, device):
        return self.load_text_encoder(path, device)

    @torch.no_grad()
    def encode_text_with_references(self, te, captions, references):
        """The edit arm: each caption with its before-pictures inside the prefix.

        The picture never reaches the DiT's forward — it has no reference input (it takes ``x``, the
        timesteps and the prefix K/V only) — so the images are baked into the conditioning here and
        ``refs`` stays unused at the loss. The inverse of Klein, where the references reach the DiT
        as latents only (``klein/driver.py:156``).
        """
        compute = next(te.model.parameters()).dtype
        conds = prompts.encode_conditioning(te.tokenizer, te.model, captions, compute_dtype=compute,
                                           references=references)
        # The text arm's prefix_time is a (batch,) row and the edit arm's a 0-dim grid maximum; the
        # DiT reads a scalar from either. Indexing the tensor itself worked for the row and raised
        # on the scalar under torch 2.15, so take the first of a one-element view instead.
        return [{"prefix_keys": torch.stack(c["prefix_keys"]),
                 "prefix_values": torch.stack(c["prefix_values"]),
                 "prefix_time": c["prefix_time"].reshape(1)[0]} for c in conds]

    def pad_conditioning(self, conds):
        """Prompt travel: zero-pad each layer's prefix K/V to one length and mark its real tokens.

        The DiT has no prefix key mask, so `_real_prefix` removes zero-weight tokens again before
        the forward. ``prefix_time`` stays at the real length: padding must not move the picture's
        temporal RoPE position.
        """
        length = max(c["prefix_keys"].shape[-2] for c in conds)
        out = []
        for c in conds:
            keys, values = c["prefix_keys"], c["prefix_values"]
            n = keys.shape[-2]
            pad = length - n
            if pad:
                keys = torch.cat((keys, keys.new_zeros(tuple(keys.shape[:-2]) + (pad, keys.shape[-1]))), dim=-2)
                values = torch.cat((values, values.new_zeros(tuple(values.shape[:-2]) + (pad, values.shape[-1]))),
                                   dim=-2)
            mask = torch.ones((1, n), dtype=torch.bool, device=keys.device)
            if pad:
                mask = torch.cat((mask, mask.new_zeros((1, pad))), dim=1)
            out.append({**c, "prefix_keys": keys, "prefix_values": values, "prefix_mask": mask})
        return out

    def batch_cond(self, batch: dict, device) -> dict:
        """The cached conditioning with the loader's item dimension taken back off the prefix.

        ``image_dataset`` stacks every ``cond__`` entry across the items of the bucket — which is how
        a family whose conditioning is one unbatched tensor per caption, ``(tokens, dim)``, grows the
        batch axis its model reads. This family's prefix is a stack over the 42 blocks with the batch
        *inside* it, ``(layers, batch, kv, tokens, head)``, because that is what the DiT indexes:
        ``prefix_keys[index]`` for block ``index``, and ``prefix_keys[0].shape[0]`` for how many
        samples that prefix conditions (``model.py:505``). The loader's stack puts a second batch axis
        in front of it, and the DiT reads 42 as the prefix batch, then conditions every block on the
        wrong axis — no shape error anywhere, just different pictures. One item per bucket is the only
        case this family runs (Auto plans a single picture a step; a second picture is offered rather
        than planned), so taking the first row back is exact rather than a guess.
        """
        cond = {}
        for key, value in batch.items():
            if not key.startswith("cond__"):
                continue
            name = key[len("cond__"):]
            cond[name] = (value[0] if name in _PREFIX_KV else value).to(device)
        return cond

    @staticmethod
    def _dit_cond(cond):
        """DOP and caption-dropout cache files pass through the shared loader, which adds a batch axis
        in front of every cached value. This family's prefix already carries the batch *inside* its
        block stack, (layers, batch, kv, tokens, head), and the DiT indexes dim 0 as the block. The
        extra axis handed it a 5-D prefix against a 4-D attention key on the first DOP step of the
        7 Dec 2026 card run ('Tensors must have same number of dimensions: got 5 and 4'). The normal
        cache path has batch_cond take that axis off already, so a 6-D prefix here is only the DOP
        loader's; keep the fix in the one place every cond reaches the DiT rather than in train.py.
        """
        return {k: (v[0] if k in _PREFIX_KV and v.ndim == 6 else v)
                for k, v in cond.items()}

    @staticmethod
    def _real_prefix(cond):
        """Remove zero-weight Royale padding before the DiT's unmasked prefix attention."""
        mask = cond.get("prefix_mask")
        if mask is None:
            return cond
        weights = mask[0] if mask.dim() == 2 else mask
        keep = (weights > 0).nonzero(as_tuple=False).flatten()
        out = dict(cond)
        for key in _PREFIX_KV:
            value = cond[key]
            out[key] = value.index_select(-2, keep.to(value.device))
        out.pop("prefix_mask", None)
        return out

    # ---- training --------------------------------------------------------------------------------
    @staticmethod
    def _sample_t(generator, min_t: float, max_t: float) -> float:
        """This step's timestep: logit-normal, scaled into the Timestep Range.

        The vendor publishes no training-time timestep distribution — what shipped is an inference
        checkpoint and a workflow — so this is the house rule for that case: the same assumption
        Flux 3 records against BFL ("hasn't published the training distribution: this is an
        assumption to verify", ``flux3/driver.py``) and Anima makes. It is an assumption, not a
        measurement, and it is the only unmeasured number a U1.6 training step takes; a real loss
        curve is what would replace it.
        """
        t = float(torch.sigmoid(torch.randn(1, generator=generator)))
        return min_t + (max_t - min_t) * t

    def _velocity(self, dit, xt, t, cond: dict, token_keep=None):
        """One DiT call: the model is handed ``1 - sigma`` and returns the velocity.

        The one place the family's timestep convention lives. The DiT's own docstring is the
        contract — "``timesteps`` the processed timestep ``(batch,)``, that is, ``1 - sigma``" — and
        it uses the same value twice over: the sinusoid reads it and
        ``(1.0 - timesteps).clamp_min(0.02)`` is the denominator that turns the head's x0 estimate
        into a velocity. Everything else here is in sigma (the noise fraction), which is what the
        house's ``x_t = (1 - t) x0 + t noise`` and the cached pictures are stated in.

        ``t`` is one number for the whole batch — every render and every per-picture step hands it
        that form — or a sequence of ``xt``'s batch length, one sigma per sample in ``xt``'s batch
        order, which is what the batched loss uses since each picture draws its own timestep. Both
        build the same ``(batch,)`` of ``1 - t``. ``token_keep``: the picture tokens that run (Background
        kept, ``_kept_loss``); ``None`` = all of them.
        """
        # The DiT's outside world is bf16 in every precision, and that has to be stated rather than read
        # off a parameter. Since int8 and nf4 joined `precisions`, `quant.load_base` quantises the base —
        # and this family's first parameter is `layers.0.self_attn.q_proj.weight`, one of the 294 block
        # Linears the quantise touches. Taking the dtype from it handed the patch embed a signed-char
        # picture whose bf16 bias refused it ("Input type (signed char) and bias type (c10::BFloat16)
        # should be the same", 4 Dec 2026). The quantised Linears round their own activations
        # inside their patched forward (`modules/int8_train.py`), and everything the input actually
        # meets — patch embed, the norms, the head — is bf16 from the loader. The device is the card's,
        # per ``_compute_device``: taking it from the tensors instead left a render's sample where its
        # noise was drawn, and the patch embed's card-side weight refused the host-side picture
        # ("Expected all tensors to be on the same device, but got weight is on cuda:0, different from
        # other tensors on cpu", the same run's preview, 4 Dec 2026).
        device = _compute_device(dit, xt.device)
        if isinstance(t, (float, int)):
            timesteps = torch.full((xt.shape[0],), 1.0 - float(t), device=device, dtype=torch.float32)
        else:
            timesteps = torch.as_tensor([1.0 - float(s) for s in t], device=device,
                                        dtype=torch.float32)
        cond = self._real_prefix(cond)
        kept = {} if token_keep is None else {"token_keep": token_keep}
        return dit(xt.to(device, torch.bfloat16), timesteps, **self._dit_cond(cond), **kept).float()

    def noise_latents(self, latents, generator, *, min_t: float = 0.0, max_t: float = 1.0) -> dict:
        """A noised training input: this family's own timestep draw, and the clean picture the pair
        weighting measures against, through the house's ``noise_scaling``. Opaque to the caller;
        handed back to ``predict``.

        These are the two hooks the shared layer calls: DOP's step (``train.py:_dop_step``), a prompt
        slider's poles (``_prompt_slider_step``), the training maps' per-pixel error.
        """
        x0 = latents.float()
        t = self._sample_t(generator, min_t, max_t)
        noise = torch.randn(x0.shape, generator=generator).to(x0.device)
        return {"t": t, "x0": x0, "xt": sampling.noise_scaling(torch.as_tensor(t), noise, x0)}

    def predict(self, dit, state: dict, cond: dict):
        """The model's prediction at a ``noise_latents()`` state for this conditioning."""
        return self._velocity(dit, state["xt"], state["t"], cond)

    def training_loss(self, dit, latents, cond: dict, generator, *, min_t: float = 0.0,
                      max_t: float = 1.0, refs=None, diff_ref=None, diff_weight: float = 0.0,
                      loss_mask=None, prior=None):
        """One picture, its own caption, the velocity MSE.

        The reference's own pair of equations, on the house's tensors: the input is
        ``x_t = sigma x (scale x noise) + (1 - sigma) x x0`` — the resolution noise scale read from
        the picture's size, which is also what the DiT embeds into its time embedding, so the two
        halves of the model see the same number — and the target is
        ``(x_t - x0) / max(sigma, 0.02)``, which recovers ``scale x noise - x0``, the velocity the
        head computes. A mask weights that MSE cell by cell through the shared ``weighted_loss``,
        whose mean-1 scaling is what keeps a picture with a small mask training as hard as one
        with a big one, and the prior that keeps the base model's own look outside the mask is
        ``prior_base`` before the forward and ``with_prior`` on the loss. A photo-pair slider's
        difference weights the same MSE by how much the two poles differ in each cell. The sigma
        weighting stays out: the description declines it with its reason.
        """
        # refs arrives for every edit pair (train.py:3378) and is deliberately unused: the picture is
        # already inside the conditioning the cache wrote, and the DiT's forward has no reference
        # input to put it in.
        state = self.noise_latents(latents, generator, min_t=min_t, max_t=max_t)
        # The mask is already the floored weight map (families/train.py's _loss_mask), on the
        # latent's own grid — for this family a picture-resolution one. Both it and a pair slider's
        # difference weights apply to the same per-pixel error; weighted_loss multiplies them and
        # normalises the product once, so a masked pair step is not just the masked step.
        mw = None if loss_mask is None else loss_mask.to(latents.device, torch.float32).mean(dim=1)
        frac = thinning.wanted(self, loss_mask, refs, diff_ref, latents.shape[0])
        if frac is not None:
            out = self._kept_loss(dit, state, cond, mw, prior, frac, generator)
            if out is not None:
                return out
        base = prior_base(prior, loss_mask, lambda: self.predict(dit, state, cond))
        pred = self.predict(dit, state, cond)
        target = self.map_target(latents.float(), state)
        se = (pred - target).pow(2).mean(dim=1)             # (1, h, w), one cell per picture pixel
        dw = None
        if diff_ref is not None and diff_weight > 0.0:
            # photo-pair sliders (Krea 2's weighting, per pixel cell): each cell's error weighted by how much the
            # two poles differ there, so the slider learns what changes between them, not what they share
            x0 = state["x0"]                                # noise_latents' own float copy of them
            d = (x0 - diff_ref.float().to(x0.device)).abs().mean(dim=1)      # (1, h, w)
            dm = d.mean().clamp_min(1e-8)
            dw = (1.0 - float(diff_weight)) + float(diff_weight) * (d / dm).clamp(max=8.0)
            dw = torch.ones_like(d) if float(dm) <= 1e-6 else dw / dw.mean().clamp_min(1e-8)
        if mw is None and dw is None:
            return F.mse_loss(pred, target), {"t": state["t"]}
        loss = weighted_loss(se, dw, mw)
        if base is not None:
            loss = with_prior(loss, prior, base, (pred - base).pow(2).mean(dim=1), mw, dw)
        return loss, {"t": state["t"]}

    def _kept_loss(self, dit, state, cond, mw, prior, frac, generator):
        """training_loss with part of the background left out (Background kept, families/thinning.py); None when
        nothing would be left out this step.

        The pixel head's convs reach one token sideways, so the loss is taken over the tokens whose neighbours all
        ran - every subject token and the inner half of the ring around it, always - and the background is drawn in
        4 x 4 patches, whose middles qualify. Drawn token by token almost none would, and the background would
        drop out of the loss. With every token kept this is the ordinary masked loss.
        """
        size = sampling.MERGED_PATCH
        h, w = mw.shape[-2:]
        if h % size or w % size:
            return None                                     # not a bucket's size: the model would pad it
        th, tw = h // size, w // size
        keep = thinning.kept_tokens(self, logger, mw[:, None], size, int(cond["prefix_keys"].shape[-2]), generator,
                                    frac, block=4)
        if keep is None:
            return None
        at = thinning.whole_neighbours(keep, th, tw)
        at = at.repeat_interleave(size, 0).repeat_interleave(size, 1)                   # (h, w), pixels

        def run():
            return self._velocity(dit, state["xt"], state["t"], cond, token_keep=keep)

        def error(a, b):
            return (a - b).pow(2).mean(dim=1)[:, at]                                    # (1, pixels that count)
        weights = mw[:, at]
        base = prior_base(prior, mw, run)
        pred = run()
        target = self.map_target(state["x0"], state).to(pred.device)
        loss = weighted_loss(error(pred, target), None, weights)
        if base is not None:
            loss = with_prior(loss, prior, base, error(pred, base), weights, None)
        return loss, {"t": state["t"]}

    def stack_conds(self, conds: list):
        """B pictures' batch_cond dicts (each batch 1) -> one dict with a batch of B, or None when
        they cannot be combined.

        The prefix stacks on dim 1, not on dim 0: this family's conditioning is the 42-block stack
        with the batch *inside* it — ``(layers, batch, kv, tokens, head)`` — because that is the
        layout the DiT indexes by block (``prefix_keys[index]`` for block ``index``, and
        ``prefix_keys[0].shape[0]`` for how many samples that prefix conditions, ``model.py:505``).
        Concatenating on dim 0 would join the two captions' layers, not their pictures: ``(84, 1,
        ...)`` for two. With the prefix batch equal to the sample batch, the DiT's
        ``_generation_batch_size`` is 1 and each block attends its own picture's prefix — the native
        B > 1 path ``model.py`` already implements, no padding anywhere.

        ``prefix_time`` is the exception: it is stored without the batch axis (one value per
        caption), so B of them concatenate on dim 0 into the ``(batch,)`` the DiT reads for the image
        tokens' temporal RoPE index — whether they arrive as the loader's ``(1,)`` rows or
        ``encode_text``'s scalars, each is one value and each contributes one row.

        None — the shared contract, and the trainer then runs each shape's pictures as their own
        group — when the dicts do not share their key set or any tensor value differs in shape: two
        captions of different lengths have different ``tokens``, and nothing pads one to the other's
        length (MOSS, #221: the prefix rides into the attention with no key mask).
        """
        if any("prefix_mask" in c for c in conds):
            return None
        keys = list(conds[0])
        if any(list(c) != keys for c in conds):
            return None
        out = {}
        for k in keys:
            vs = [c[k] for c in conds]
            if not all(torch.is_tensor(v) and v.shape == vs[0].shape for v in vs):
                return None
            if k in _PREFIX_KV:
                out[k] = torch.cat(vs, dim=1)                    # the batch axis inside the layer stack
            elif k == "prefix_time":
                out[k] = torch.cat([v.reshape(1) for v in vs])   # one value a picture -> (batch,)
            else:
                out[k] = torch.cat(vs)
        return out

    def training_loss_batch(self, dit, latents, cond: dict, generator, *, min_t: float = 0.0,
                            max_t: float = 1.0, loss_mask=None):
        """Batch Size above 1: the step's pictures in one forward, each at its own timestep.

        The contract the whole batch path is tested against: the pictures draw their timestep and
        their noise from ``generator`` in the order B consecutive ``training_loss`` calls would —
        picture 0's ``t``, picture 0's noise, picture 1's ``t``, and so on — so with the same
        generator this loss is the mean of theirs and each picture gets exactly what its own step
        gives it. The forward is the DiT's own batch path: with ``stack_conds``'s prefix batch equal
        to the sample batch, every block attends its own picture's prefix and nothing is padded.

        Returns ``(loss, {"t": the pictures' mean timestep, "per": each picture's own loss stacked,
        "ts": each picture's t})`` — the shape ``families/train.py``'s ``_batch_loss`` weighs and
        records the pictures one by one from, a group's loss weighted by its share of the step. The
        MSE is ``training_loss``'s, mask included: the step's mask rows are the pictures' own
        (B, 1, h, w), each picture weighted on its own grid, and the prior is no batch argument at
        all — ``prior_base`` has no batch form to be taken from.
        """
        n = latents.shape[0]
        states = [self.noise_latents(latents[i:i + 1], generator, min_t=min_t, max_t=max_t)
                  for i in range(n)]
        pred = self.predict(dit, {"xt": torch.cat([s["xt"] for s in states]),
                                  "t": [s["t"] for s in states]}, cond)
        ws = None if loss_mask is None else loss_mask.to(latents.device, torch.float32)
        per = []
        for i in range(n):
            p = pred[i:i + 1].float()
            tgt = self.map_target(latents[i:i + 1].float(), states[i])
            per.append(F.mse_loss(p, tgt) if ws is None else weighted_loss((p - tgt).pow(2), ws[i:i + 1]))
        per = torch.stack(per)
        ts = [s["t"] for s in states]
        return per.sum() / n, {"t": sum(ts) / n, "per": per, "ts": ts}

    def map_target(self, latents, state: dict):
        """The training target: ``(x_t - x0) / max(t, 0.02)``.

        The house's flow-matching form with the reference's floor on the denominator
        (``model.py``'s ``(1.0 - timesteps).clamp_min(0.02)``). The floor is a no-op everywhere the
        reference's is a no-op and saves the last steps of a run from training against a target the
        reference would not have produced, so it is reproduced rather than skipped. The maths lives
        in ``sampling.map_target``, which is the family's single copy of it; this is the hook the
        shared layer calls.
        """
        return sampling.map_target(latents, state)

    # ---- sampling --------------------------------------------------------------------------------
    def initial_noise(self, seed: int, width: int, height: int):
        """The seed's starting noise (CPU float32), exactly what ``generate`` draws for this seed."""
        return torch.randn((1, 3, height, width),
                           generator=torch.Generator().manual_seed(seed))

    @staticmethod
    def _home_speed_lora(dit, device):
        """Put the preview speed LoRA on the device this render runs on.

        The trainer parks it on the host between preview rounds and re-homes it before rendering,
        taking the device from the DiT's first parameter. On the resident int8 build that parameter
        IS the parked adapter: the ConvRot weights are buffers, so block 0's ``q_proj`` adapter
        leads the parameter list from the host. Measured on the published file with the vendor's
        8-step adapter loaded — first parameter ``cpu``, the render ``cuda:0``, and the first
        preview of every epoch dying in ``F.linear`` with the adapter still on the host. The family
        already keeps its own answer to where the DiT runs (``_compute_device``, above); the
        adapter now takes the same answer as the sample does, so the move and the render cannot
        disagree about where the render is.
        """
        from fizgig.families.train import SPEED          # a driver reaching shared internals: minimax/driver.py:336
        for m in dit.modules():
            adapters = getattr(m, "adapters", None)
            if isinstance(adapters, nn.ModuleDict) and SPEED in adapters:
                adapters[SPEED].to(device)

    @torch.no_grad()
    def generate(self, dit, cond: dict, width: int, height: int, *, steps: int, seed: int,
                 cfg: float = 1.0, neg_cond=None, sigmas=None, options=(), noise=None,
                 on_step=None, refs=None, frames: int = 1, audio: bool = False, **kw):
        """One picture from noise: Euler over the reference's shifted schedule.

        The schedule is ``sampling.upstream_sigmas`` — 1 down to 0, shifted by 3.0 — which is what
        the released workflow's 50-step and 8-step arms are cut from. Each step hands the DiT
        ``1 - sigma`` and gets the velocity back, and the sample moves by
        ``(sigma_next - sigma) x v``. The starting point is the reference's own ``noise_scaling`` at
        sigma 1: the noise scaled by the render's own resolution — the one scale the model uses
        everywhere else, which it computes from the same picture at every forward
        (``model.py:550``) — with nothing of the (non-existent) image in it.

        CFG is two forwards and a blend, not a doubled batch: the prefix conditioning is one
        caption's, and batching the guidance pair would need the negative's prefix resized to the
        positive's token count — padding, which is exactly what ``encode_text`` refuses.

        The sample is drawn on the CPU — ``initial_noise``'s house convention, the same numbers the
        parity check pins — and is carried in the model's own precision from there: cast to bf16 once
        before the loop, and every update stays there. That is the reference's path (its
        ``prepare_noise_inner`` draws float32 and casts to the latent's dtype before sampling), and it
        is the configuration the parity figures measure: at matched dtype the two implementations sit
        0.4 % apart on one prediction and about 5 % apart after a full 50-step loop, while each sits
        4.7 % from its own float32 run. Carrying the state in float32 instead left the live pair in neither case, which
        is why the same seed gave two different pictures. The update is ``x = x + (sigma_next - sigma) * v``.

        ``refs`` is the edit preview's own convention (``train.py:825``): an edit pair's picture is
        already inside ``cond``, so the extra reference latents are accepted and ignored.
        """
        if frames != 1 or audio:
            raise RuntimeError("SenseNova U1.6 is a still image model: it has no clip frames and no sound")
        travel_waypoints = cond.get("_travel_waypoints")
        prompt_travel_t = cond.get("_travel_t", 0.0)
        schedule = sampling.upstream_sigmas(steps, sampling.SHIFT)
        if sigmas is not None:
            # The loop walks the schedule one sigma at a time, so a schedule of another length is one this
            # run cannot step through. The trainer takes a speed LoRA's steps and its sigmas together
            # (train.py:1246), so the two only disagree when the step count was overridden under a loaded
            # LoRA — and when the user's own settings contradict, the preview is the wrong place to end a
            # run: ``_render_previews`` has a ``finally`` and no ``except``, so a refusal here stops training.
            # Name the schedule that was dropped, and step through the reference's own.
            if len(sigmas) != steps + 1:
                logger.warning(f"[sample] dropping the {len(sigmas)}-sigma schedule: U1.6 steps {steps} times, "
                               f"so it samples on {steps + 1} sigmas — rendering on the reference's own. A speed "
                               f"LoRA's schedule is cut for its own {len(sigmas) - 1} steps.")
            else:
                schedule = torch.as_tensor(sigmas, dtype=torch.float32)   # an explicit schedule, at its own length
        shape = (1, 3, height, width)
        if noise is None:
            noise = self.initial_noise(seed, width, height)
        x = sampling.noise_scaling(schedule[0], noise, torch.zeros(shape)).to(torch.bfloat16)
        device = _compute_device(dit, x.device)
        self._home_speed_lora(dit, device)
        x = x.to(device)
        travel = None
        if travel_waypoints is not None:
            if not travel_waypoints:
                raise ValueError("travel_waypoints must not be empty")
            if len(travel_waypoints) == 1:
                cond = travel_waypoints[0]
            else:
                t = min(max(float(prompt_travel_t or 0.0), 0.0), 1.0)
                pos = t * (len(travel_waypoints) - 1)
                j = min(int(pos), len(travel_waypoints) - 2)
                travel = (j, pos - j)
        for i in range(steps):
            if on_step is not None:
                on_step(i, steps)
            sigma, nxt = float(schedule[i]), float(schedule[i + 1])
            if travel is not None:
                j, local = travel
                v_a = self._velocity(dit, x, sigma, travel_waypoints[j]).to(torch.bfloat16)
                v_b = self._velocity(dit, x, sigma, travel_waypoints[j + 1]).to(torch.bfloat16)
                v = (1.0 - local) * v_a + local * v_b
            else:
                v = self._velocity(dit, x, sigma, cond).to(torch.bfloat16)
            if cfg != 1.0:
                if neg_cond is None:
                    raise ValueError("SenseNova U1.6 samples with CFG against an encoded negative (the "
                                     "empty prompt's conditioning by default); none was given")
                v_neg = self._velocity(dit, x, sigma, neg_cond).to(torch.bfloat16)
                v = v_neg + cfg * (v - v_neg)
            x = x + (nxt - sigma) * v
        return x

    @torch.no_grad()
    def decode(self, vae, latents, width: int, height: int):
        """The picture in [-1, 1] -> PIL RGB.

        The identity's other half: no decoder runs, the latents are the picture. ComfyUI's
        ``TensorToImage`` rounds (``* 255.0 + 0.5`` before the cast), so this does too — truncating
        would land every pixel on the level below the one its float value names, and a preview would
        come back a shade darker than the file it was trained from.
        """
        from PIL import Image
        z = latents[0] if latents.dim() == 4 else latents                     # (3, H, W)
        img = ((z.float().clamp(-1, 1) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return Image.fromarray(img.permute(1, 2, 0).cpu().numpy())
