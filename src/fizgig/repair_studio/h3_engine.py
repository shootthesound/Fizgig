"""Repair-Studio engine for MiniMax H3.

H3's `sampling.sample_image` is a complete sampler (audio carried-variable math included), so
the preview is thin: apply the slider state to the LoRA networks (the model-agnostic
`set_module_*_by_pattern` API) and call `sample_image`. The per-block slider config is the
shared `SliderState`; only the block ids/regex are H3-specific (`h3_blocks`).

**The preview regime is a 22-frame 768x768 clip judged by its MIDDLE frame.** A still is the
most out-of-distribution render H3 has (the trainer's preview-regime lesson: single-frame
previews misrepresent a video model), so the workbench renders the shortest clip that shows
real behaviour and decodes one frame of it.

Base precision is planned from free VRAM: >=28 GB free loads the accurate int8 base (~21 GB,
the checkpoint's own storage); anything less loads NF4-of-pruned (~10.5 GB) with NO block
swap — deliberately, so a future activation-cache resume never has to reason about the H2D
ring's walk-from-swap_from assumption. The community Turbo LoRA (6-step @ 0.75) is applied
once at load when configured — it conditions baseline and tweaked renders equally, and the
bake path reads the LoRA files, never the live network, so saves stay exact.

Public surface mirrors RepairEngine / Krea2RepairEngine so the shared UI and LoRA Royale
workers can drive any of the three.
"""

import gc
import hashlib
import logging
import os
import re
import threading
from typing import Optional, Set

import torch
from PIL import Image

from fizgig.families.video_workbench import ClipContract
from fizgig.repair_studio.h3_blocks import block_regex_h3, extract_block_ids_h3

logger = logging.getLogger(__name__)

H3_PREVIEW_FRAMES = 22          # shortest clip with real motion; ~7x a still, 1/5th of 124


class _Loaded:
    def __init__(self):
        self.is_loaded = True


def _locked(fn):
    """Run under the engine's wiring lock: a LoRA is wired onto the live DiT before its weights reach the GPU, so a
    render on another thread (the block library builder, a preview) must never run while one is being wired or
    unwired - a donor swapped mid-library-build died in F.linear with its weights still on the CPU."""
    import functools

    @functools.wraps(fn)
    def run(self, *a, **k):
        with self._wire_lock:
            return fn(self, *a, **k)
    return run


def _apply_lora(target, sd, multiplier, device, dtype):
    """Normalize foreign formats, build the network, apply it live, load the weights.
    Mirrors the verified Context-LoRA / preview path (ensure_kohya -> apply_to ->
    load_state_dict — create_network_from_weights only builds STRUCTURE; skipping the
    load leaves lora_up at zero and the LoRA contributes nothing)."""
    from fizgig.networks.lora import create_network_from_weights, ensure_kohya_lora_state_dict
    sd = ensure_kohya_lora_state_dict(sd)
    # Only standard-LoRA modules whose target Linear exists on THIS base with matching shapes
    # become modules — the same prefilter load_preview_turbo applies. A Turbo LoRA's 2688-wide
    # AdaLN rows fail that on the pruned base (they are injected at render time instead,
    # see _collect_adaln_pairs); until 4 Sep they were built as modules anyway and blew up in
    # the first forward. LyCORIS modules (no lora_down) pass through untouched.
    linears = {f"lora_unet_{n.replace('.', '_')}": m
               for n, m in target.named_modules() if isinstance(m, torch.nn.Linear)}
    keep, dropped = {}, []
    for name in sorted({k.split(".")[0] for k in sd if "." in k}):
        down = sd.get(f"{name}.lora_down.weight")
        up = sd.get(f"{name}.lora_up.weight")
        if down is not None and up is not None:
            m = linears.get(name)
            if not (m is not None and down.shape[1] == m.in_features
                    and up.shape[0] == m.out_features):
                dropped.append(name)
                continue
        for k, v in sd.items():
            if k.split(".")[0] == name:
                keep[k] = v
    if dropped:
        logger.info("%d LoRA modules don't fit the loaded base and are not wired as modules "
                    "(AdaLN rows are injected separately): %s%s", len(dropped),
                    ", ".join(dropped[:3]), "…" if len(dropped) > 3 else "")
    if not keep:
        raise RuntimeError("no module in this LoRA matches the loaded base — wrong file?")
    sd = keep
    net = create_network_from_weights(None, float(multiplier), sd, None, target, for_inference=True)
    net.apply_to(text_encoders=None, unet=target, apply_text_encoder=False, apply_unet=True)
    net.load_state_dict(sd, strict=False)
    net.to(device=device, dtype=dtype).eval()
    # The pruned base keeps its AdaLN projections in fp32 (ComfyUI's curve-checkpoint dtype)
    # and Repair Studio never asks the loader to drop that. A LoRA that carries AdaLN keys
    # (any run trained with AdaLN on; AI-Toolkit's 516-key files) then feeds an fp32
    # activation to a bf16 adapter and dies in F.linear. Match each module to the Linear it
    # wraps — the trainer sidesteps this by loading bf16 AdaLN when AdaLN is a target, which
    # a workbench that loads the base once and many LoRAs after cannot do.
    for m in getattr(net, "unet_loras", []):
        org = getattr(getattr(m, "org_forward", None), "__self__", None)
        w = getattr(org, "weight", None)
        if w is not None and w.dtype == torch.float32:
            m.to(torch.float32)
    return net


def _collect_adaln_pairs(dit, sd):
    """The full-model AdaLN rows of a LoRA that the pruned base cannot host as modules —
    the same matching load_preview_turbo does for the built-in Turbo. Returns
    [(lora_name, adaln_module, A, B)] with B UNscaled (the engine folds strength and the
    block's slider in at install time). Empty for a LoRA without AdaLN keys."""
    try:
        parents = {f"lora_unet_{n.replace('.', '_')}_linear": m
                   for n, m in dit.named_modules() if type(m).__name__ == "AdalnProj"}
    except Exception:
        return []
    if not parents:
        return []
    out = []
    for name in sorted({k.split(".")[0] for k in sd}):
        ap = parents.get(name)
        if ap is None:
            continue
        down = sd.get(f"{name}.lora_down.weight")
        up = sd.get(f"{name}.lora_up.weight")
        if down is None or up is None or up.shape[0] != ap.linear.out_features:
            continue
        if down.shape[1] == ap.linear.in_features:
            # Shaped for THIS base's projection: it is wired as an ordinary module by
            # _apply_lora (a LoRA trained on the pruned base with AdaLN as a target).
            # Injecting it as well doubled its effect (4 Sep). Only full-model-space rows
            # — the ones no module can host — are injected.
            continue
        out.append((name, ap, down.clone(), up.clone()))
    return out


class H3RepairEngine(ClipContract):
    def __init__(self):
        self._wire_lock = threading.RLock()   # renders vs LoRA wiring (see _locked)
        self.pipeline: Optional[_Loaded] = None
        self.dit = None
        self.decoder = None            # fp16 video VAE decoder, parked on CPU between decodes
        self.te_path: Optional[str] = None
        self.device = "cuda"
        self.dtype = torch.bfloat16

        self.on_status = None          # callable(str) — the GUI's status line, if it wants it
        self._te_parked = None         # the layer-streamed text encoder kept in system RAM
        self._turbo_lora_path = ""
        self._turbo_lora_strength = 0.75
        self.base_mode = "auto"          # the Base picker: auto / stream / nf4
        self.int8_attention = True       # comfy-kitchen's int8 attention wherever it exists
        # comfy-kitchen's int8 GEMM for the int8 base's linears (modules/int8_linear.py): what ComfyUI runs
        self.int8_linear = os.environ.get("FIZGIG_NO_INT8_LINEAR") != "1"
        self.base_plan = None            # (base_quant, blocks streamed) actually loaded
        self._te_parked_vision = False # ...built with the vision tower (serves text too)
        self.dit_path: Optional[str] = None
        self._prompt_cache_tags = None # token tags that go with _prompt_cache (ref mode only)
        self.primary_network = None
        self.donor_network = None
        self.primary_path: Optional[str] = None
        self.donor_path: Optional[str] = None
        self.primary_block_ids: Set[str] = set()
        self.donor_block_ids: Set[str] = set()
        self.primary_hash: Optional[str] = None
        self.donor_hash: Optional[str] = None

        # The community Turbo LoRA (6-step previews). Applied ONCE at ensure_pipeline and left
        # enabled — it conditions every render identically, so baseline-vs-tweaked comparisons
        # are apples to apples. (This is the ~780 MB preview accelerator, not Phase C's
        # activation-cache "Turbo Preview", now "Reuse unchanged blocks".)
        self._turbo_net = None
        self._turbo_adaln = []
        self._steps = 20               # 6 when the Turbo LoRA loads
        self._turbo_strength = 0.75    # the strength the Turbo was loaded at (Confirm regime)
        self._turbo_load_strength = 0.75   # what the AdaLN injection pairs were folded at
        self._primary_adaln = []           # (name, module, A, B) — a Turbo LoRA loaded as primary
        self._donor_adaln = []
        self._adaln_installed = None       # signature of the injection installed right now
        self._adaln_no_lora = False        # a no-LoRA render is in progress: LoRA rows stay out
        self._adaln_bid = {}               # lora_name -> block id (memo)
        self._last_state = None
        # Lazily-loaded, CPU-parked between uses: the audio VAE decoder (previews with
        # sound) and the video VAE ENCODER (first/last-frame keyframes). Both optional.
        self._audio_vae_path = None
        self.audio_decoder = None
        self.encoder = None

        # Encoded-prompt caches. The TE is Qwen3-VL-32B and takes ~2 minutes to load, so
        # prompts are cached at TWO levels: in-memory for the session, and on DISK keyed by
        # sha256(prompt + te_path) so later sessions never load the TE at all.
        self._prompt_cache_key = None
        self._prompt_cache = None      # CPU [1, L, 5120]
        self._te_cache_dir = None
        self._cancel_event = threading.Event()
        # Optional progress hook: called (step_done, total_steps) once per denoising step,
        # from the render thread. The GUI sets it to drive a determinate progress bar.
        self.on_step = None
        self._baseline_cache_key = None
        self._baseline_cache_image: Optional[Image.Image] = None
        self._baseline_clip_key = None
        self._baseline_clip: Optional[dict] = None
        self._nolora_clip_key = None
        self._nolora_clip: Optional[dict] = None
        self._last_frame_latent = None   # Klein-only chain; kept None for Royale's workers

        # Activation cache. `_turbo_enabled` is the OLD whole-render resume behind
        # generate_preview (measured misleading on H3 — stays False). `resume_enabled` is the
        # EXACT pass-1 resume in render_latent: only step 0 is recorded (~2.3 GB at 768²×22f,
        # ~1 GB at the ⅔ dial canvas) and only step 0 resumes. `_cache_device` is decided at
        # load: "cuda" when the card has the headroom, else "cpu" (a PCIe round trip per
        # render — worth it only if it still nets a saving; see ensure_pipeline).
        self._turbo_enabled = False
        self.resume_enabled = True
        self._cache_device = "cpu"
        self.last_resume_from = None   # what the last render skipped up to (None = full pass)
        self._act_cache = None
        self._act_cache_key = None
        self._act_cache_state = None

    # ----- pipeline + LoRA loading -------------------------------------------
    # Which base the studio runs, from free VRAM at load. 32 GB-class: the int8 base
    # resident. 24 GB-class (and 20 GB): the SAME int8 file with the last n blocks parked on
    # the CPU and streamed through per pass (0.39 GB each, rintic-13's H2D offloader) — the
    # int8 weights' 0.2% error instead of the NF4 base's 9.5%, which matters when you are
    # judging a block's effect. Below ~18 GB free the streamed count gets silly and the NF4
    # base (10.5 GB) takes over — 16 GB cards.
    _INT8_RESIDENT_GB = 21.3
    _INT8_BLOCK_GB = 0.39
    # Headroom over the resident int8 weights: the LoRA nets (~1.3) + the ring (0.8) + the
    # larger of the two phases — a render's working set (≤3.5 at 56 f) or the DECODE, which
    # is the 4.5 GB fp16 decoder + ~1 GB of tiled activations + ~2 GB the allocator loses to
    # fragmentation while it churns. 6 GB covered the renders and lost a 56-frame decode at
    # 768×640 by 316 MB (simulated 24 GB card, 4 Sep); 9 GB also leaves the decoder resident
    # between 22-frame renders (two round-trips saved per Dial move) — at 9 GB the decoder
    # was still parked after every decode (6.9 GB free beside the loaded base, 2.4 with the
    # decoder on it — under the working-set + 2 GB rule), so 10: three more blocks streamed
    # (~0.4 s per Dial move) against ~2 s of decoder round-trips saved.
    _STUDIO_HEADROOM_GB = 10.0
    _INT8_SWAP_MIN_FREE_GB = 18.0
    # "Stream blocks" (the Base picker): the exact int8 base on ANY card with enough blocks
    # streamed to leave room for the biggest clips — 1024×1024 × 56 frames with keyframes is
    # ~18k tokens, about 2.4× the 768×640 clip's working set and decode (Peter's OOM on the
    # 5090, 5 Sep). 18 GB over the resident weights covers it; on a 5090 that is 18 blocks.
    _STREAM_HEADROOM_GB = 18.0

    # What a clip render needs over the resident int8 weights, at its peak (the decode, with the
    # decoder on the card): measured on the 5090 with 18 blocks streamed, 768×640, reserved
    # bytes (12 Oct) — 22 frames 7.2 GB, 22 frames + first/last frame 8.0, 56 frames +
    # first/last 10.75, 22 frames + 2 references 8.7. The fixed part is the 4.5 GB decoder; the
    # rest scales with the canvas. 1024² × 56 frames + keyframes gives 17.8 — the 18 GB the
    # "Stream blocks" headroom was sized from (5 Sep). Fully resident, a 32 GB card (30.5 GB
    # free) has ~9 GB beside the base: 2 references or 56 frames paged through the driver for
    # minutes (Peter, 12 Oct) — so Auto plans from the clip, and streams more blocks before a
    # render that wouldn't fit. The measurements are GiB (torch's); the plan is in the decimal
    # GB plannable_free_vram reports. The base at rest beside its LoRA + Turbo nets measured
    # 22.0 GB fully resident (20.49 GiB). A reference render that peaked ~1 GB under the free
    # figure still paged (Windows starts before the card is full): 2 GB margin.
    #
    # Past 56 frames the per-frame slope above overstated it: the decode works in fixed chunks and tiles, so
    # its peak barely grows with length, and a long clip's sampling runs with the decoder parked. Measured
    # fully resident on the 5090 at 512x512 (12 Nov): 22, 56 and 124 frames all peak at the decode, 6.1-6.8
    # GiB over the base at rest; sampling a 124-frame clip alone takes 4.6. The old slope asked 10.3 GiB for
    # that clip and reloaded the base to stream 12 blocks it didn't need. So: the fitted line up to 56 frames,
    # then per extra frame only the decoded clip itself (fp32 on the card), and never less than the sampling
    # alone (2.3 + 0.052 per frame, plus a GiB).
    _INT8_REST_GB = 22.0
    _ROOM_MARGIN_GB = 2.0
    _NEED_FIT_FRAMES = 56

    # The decoder's weights on the card: the fp16 file 4.5 GiB, the int8 ConvRot file 2.3 (measured 12 Nov).
    _DECODER_FP16_GIB, _DECODER_INT8_GIB = 4.5, 2.3

    def _decoder_gib(self) -> float:
        d = getattr(self, "_decoder_gib_cached", None)
        if d is None:
            from fizgig.minimax.vae import video_decoder_is_int8
            d = self._decoder_gib_cached = (self._DECODER_INT8_GIB if video_decoder_is_int8(
                getattr(self, "_vae_path", "") or "") else self._DECODER_FP16_GIB)
        return d

    @classmethod
    def clip_need_gb(cls, width=768, height=640, frames=22, keyframes=2, references=0, decoder_gib=None) -> float:
        s = int(width) * int(height) / float(768 * 640)
        f, extra = min(int(frames), cls._NEED_FIT_FRAMES), max(0, int(frames) - cls._NEED_FIT_FRAMES)
        conds = 0.4 * int(keyframes) + 0.75 * int(references)
        decode = (cls._DECODER_FP16_GIB if decoder_gib is None else float(decoder_gib))             + s * (0.92 + 0.081 * f + 0.006 * extra + conds)
        sampling = 1.0 + s * (2.3 + 0.052 * int(frames) + conds)
        return max(decode, sampling) * 2 ** 30 / 1e9

    @classmethod
    def plan_base(cls, free_gb: float, mode: str = "auto", need_gb: float = None, keep_int8: bool = False):
        """(base_quant, blocks_to_swap) for `free_gb` of plannable VRAM.
        mode: "auto" (by free VRAM, room for a clip needing `need_gb` - the default canvas when
        None), "stream" (int8, blocks streamed for big-clip room on any card), "nf4" (the 4-bit
        base, smallest — 9.5% base error). keep_int8: a session already on the int8 base stays on it
        (a reload for more room streams more blocks; it never changes the base under the user)."""
        import math
        free_gb = float(free_gb or 0.0)
        mode = (mode or "auto").lower()
        if mode == "nf4":
            return "nf4", 0
        if mode == "stream":
            n = math.ceil((cls._INT8_RESIDENT_GB + cls._STREAM_HEADROOM_GB - free_gb) / cls._INT8_BLOCK_GB)
            return "int8", max(1, min(40, n))
        if free_gb >= cls._INT8_SWAP_MIN_FREE_GB or keep_int8:
            need = cls.clip_need_gb() if need_gb is None else float(need_gb)
            n = math.ceil((cls._INT8_REST_GB + need + cls._ROOM_MARGIN_GB - free_gb) / cls._INT8_BLOCK_GB)
            return "int8", max(0, min(cls._MAX_STREAMED, n))
        return "nf4", 0

    def ensure_room(self, width, height, frames, keyframes=0, references=0, state=None) -> None:
        """Before a render, under Auto on the int8 base: when this clip needs more room than the load planned
        for, stream more of the loaded base's blocks from system RAM (_stream_more: a second or two, nothing
        re-read from disk). Never for less room - a smaller clip keeps the plan it has. If the card's free
        memory doesn't rise by what those blocks hold, the base is reloaded planned for the clip instead."""
        import math
        if getattr(self, "base_mode", "auto") != "auto" or self.dit is None:
            return
        plan = getattr(self, "base_plan", None)
        free = getattr(self, "_plan_free", None)
        if not plan or plan[0] != "int8" or not free:
            return
        need = self.clip_need_gb(width, height, frames, keyframes, references, decoder_gib=self._decoder_gib())
        want = math.ceil((self._INT8_REST_GB + need + self._ROOM_MARGIN_GB - free) / self._INT8_BLOCK_GB)
        want = min(self._MAX_STREAMED, want)         # what plan_base can give: asking past it reloaded every render
        have = int(plan[1])
        if want <= have:
            return
        if self._stream_more(want):
            return
        logger.info("[h3-workbench] %dx%d x%d, %d keyframe(s), %d reference(s) needs ~%.1f GB: more than the "
                    "%d-block plan leaves - reloading the base for it", int(width), int(height), int(frames),
                    int(keyframes), int(references), need, have)
        self._status("This clip needs more room than the base was loaded with: reloading the base for it…")
        self.plan_canvas = (int(width), int(height), int(frames), int(keyframes), int(references))
        if self.decoder is not None and getattr(self, "_decoder_resident", False):
            self.decoder = self.decoder.to("cpu")     # the plan judges free VRAM: not with the decoder on it
            self._decoder_resident = False
        self._dit_strip()
        self._keep_int8 = True                       # more blocks streamed, never another base
        try:
            self._load_dit_and_turbo()
        finally:
            self._keep_int8 = False
        if self.primary_path is not None:             # "": no LoRA, the zero module wired again
            self._wire_primary(self.primary_path)
        if self.donor_path:
            self._wire_donor(self.donor_path)
        self._last_state = None
        if state is not None:
            self.apply_state(state)                  # the sliders, onto the re-wired LoRAs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _MAX_STREAMED = 40

    def _stream_more(self, want: int) -> bool:
        """`want` of the loaded int8 base's blocks streamed instead of the count it has now, without unloading
        it: enable_block_swap rebuilds the ring over the longer tail, the newly streamed blocks' int8 weights
        are copied to RAM and their copies on the card dropped. True when torch's allocation fell by what those
        blocks hold; False (the caller reloads) when it didn't or anything failed. Judged by the allocation, not
        the driver's free figure: about a third of the freed memory stays in torch's pool as free pieces between
        weights still in use (measured 12 Nov: 6 blocks, 1.8 GiB out of the allocation, 1.2 back to the driver) -
        the render and the decoder allocate from that pool, so it is room all the same. Judging by the driver's
        figure is why this was a reload from 12 Oct."""
        have = int(self.base_plan[1])
        self._status("Making room on the card for this clip…")
        try:
            self._invalidate_activation_cache()      # the pass-1 resume sits out on a streamed plan
            gc.collect()
            torch.cuda.empty_cache()
            before = torch.cuda.memory_allocated()
            got = int(self.dit.enable_block_swap(int(want), h2d_only=True, ring_size=2))
            gc.collect()
            torch.cuda.empty_cache()
            freed = (before - torch.cuda.memory_allocated()) / 1e9
        except Exception:
            logger.exception("[h3-workbench] streaming more blocks into the loaded base failed - reloading it")
            return False
        ring = min(2, got) - min(2, have)            # the ring's slots are on the card too
        expect = (got - have - ring) * self._INT8_BLOCK_GB
        if got < want or freed < 0.8 * expect:
            logger.warning("[h3-workbench] %d -> %d blocks streamed freed %.1f GB of the ~%.1f expected - "
                           "reloading the base instead", have, got, freed, expect)
            return False
        logger.info("[h3-workbench] %d -> %d blocks streamed in place: %.1f GB freed on the card", have, got, freed)
        self._blocks_swapped = got
        self.base_plan = ("int8", got)
        return True

    def _dit_strip(self) -> None:
        """The base and its LoRA / Turbo nets off the card for good, as reset() does it (their storages
        stripped: a reference held from outside kept the whole 20 GB base alive otherwise - so a plain release
        left the new plan measuring a full card and picking NF4, 12 Oct). The decoders and the encoder stay."""
        from fizgig.utils.device import release_module_tensors as _strip
        try:
            _off = getattr(self.dit, "_h2d_offloader", None)
            if _off is not None:
                _off.release()
        except Exception:
            pass
        for net in (self.primary_network, self.donor_network, self._turbo_net):
            if net is not None:
                try:
                    _strip(net)
                    for lora in net.unet_loras:
                        lora.org_forward = None
                    net.unet_loras.clear()
                except Exception:
                    pass
        try:
            from fizgig.minimax.common import turbo_adaln_unpatch
            turbo_adaln_unpatch(self._turbo_adaln)
            turbo_adaln_unpatch([(m, a, b) for _n, m, a, b in
                                 (self._primary_adaln or []) + (self._donor_adaln or [])])
        except Exception:
            pass
        self.primary_network = self.donor_network = self._turbo_net = None
        self._turbo_adaln, self._primary_adaln, self._donor_adaln = [], [], []
        self._adaln_installed, self._adaln_bid = None, {}
        self._invalidate_activation_cache()
        _strip(self.dit)
        self.dit = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_dit_and_turbo(self) -> None:
        """The DiT (base precision planned from free VRAM) + the Turbo LoRA. Called once by
        ensure_pipeline — and again by _dit_restore on a small-RAM machine that unloads
        the base for a text-encoder pass instead of parking 21 GB of it in RAM."""
        from fizgig.minimax.loader import load_minimax_h3_dit
        try:
            from fizgig.utils.device import plannable_free_vram
            free = plannable_free_vram()
        except Exception:
            free = 0.0
        canvas = getattr(self, "plan_canvas", None)        # the clip the caller expects to render first
        keep = bool(getattr(self, "_keep_int8", False))
        base_quant, n_swap = self.plan_base(free, getattr(self, "base_mode", "auto"),
                                            self.clip_need_gb(*(canvas or ()), decoder_gib=self._decoder_gib()),
                                            keep_int8=keep)
        from fizgig.minimax.common import int8_loadable
        if base_quant == "int8" and not int8_loadable(self.dit_path):
            base_quant = "nf4"            # the full unpruned file can't take int8 (#357)
        if keep and free < float(getattr(self, "_plan_free", 0.0) or 0.0) - 4.0:
            logger.warning("[h3-workbench] reloading for more room: %.1f GB free with the base unloaded, %.1f "
                           "when it was first loaded - something else is holding the card's memory; the int8 "
                           "base stays, with %d blocks streamed", free, self._plan_free, n_swap)
        self._plan_free = free
        self._blocks_swapped = int(n_swap)
        self.base_plan = (base_quant, int(n_swap))
        if getattr(self, "base_mode", "auto") != "auto":
            logger.info("[h3-workbench] Base picker: %s -> %s base, %d blocks streamed (%.1f GB free)",
                        self.base_mode, base_quant, n_swap, free)
        elif n_swap and base_quant != "int8":
            logger.info("[h3-workbench] %.1f GB free -> %s base (the full unpruned DiT can't take int8), the last %d "
                        "blocks streamed", free, base_quant, n_swap)
        elif n_swap:
            logger.info("[h3-workbench] %.1f GB free -> int8 base with the last %d blocks streamed "
                        "from CPU per pass (24 GB-class card: the int8 weights, 0.2%% error, "
                        "rather than the NF4 base's 9.5%%; the pass-1 resume sits out)",
                        free, n_swap)
        else:
            logger.info("[h3-workbench] %.1f GB free -> %s base, no block swap "
                        "(int8 needs ~21 GB resident + headroom; NF4-of-pruned is ~10.5 GB)",
                        free, base_quant)
        self.dit = load_minimax_h3_dit(self.dit_path, device=self.device, compute_dtype=self.dtype,
                                       quantize=True, blocks_to_swap=int(n_swap),
                                       base_quant=base_quant)
        if n_swap:
            # The loader only PARKS the tail blocks' weights; this sets the swap boundary
            # and installs the int8 ring offloader (static weights — norms, AdaLN — back
            # on the card, the int8 flats streamed per pass), exactly as the trainer does.
            self._blocks_swapped = int(self.dit.enable_block_swap(int(n_swap), h2d_only=True,
                                                                  ring_size=2))
        self.dit.eval()
        self.dit._abort_event = self._cancel_event      # a cancel lands within one block

        if self._turbo_lora_path and os.path.exists(self._turbo_lora_path):
            try:
                from fizgig.minimax.common import load_preview_turbo, turbo_adaln_patch
                self._turbo_net, _folded = load_preview_turbo(
                    self.dit, self._turbo_lora_path, float(self._turbo_lora_strength))
                self._turbo_net.to(device=self.device, dtype=self.dtype)
                for _m in self._turbo_net.unet_loras:
                    _m.enabled = True
                # Keep the AdaLN rows UNSCALED (load_preview_turbo folds the load strength
                # into B; rescaling that bf16 fold to another strength is not exact) — the
                # composer folds the dialled strength in at install time, exactly.
                try:
                    from safetensors.torch import load_file as _lf
                    from fizgig.networks.lora import ensure_kohya_lora_state_dict as _ek
                    self._turbo_adaln = [(m, a, b) for _nm, m, a, b in
                                         _collect_adaln_pairs(self.dit, _ek(_lf(self._turbo_lora_path)))]
                except Exception:
                    logger.exception("Turbo AdaLN rows: unscaled collection failed — using the folded ones")
                    self._turbo_adaln = [(m, a, b / float(self._turbo_lora_strength)) for m, a, b in _folded]                         if abs(float(self._turbo_lora_strength)) > 1e-9 else []
                self._steps = 6
                self._turbo_strength = float(self._turbo_lora_strength)
                self._turbo_load_strength = float(self._turbo_lora_strength)
                self._adaln_installed = None
                self._reinstall_adaln()
                n_ad = len(self._adaln_installed or ())
                logger.info("[h3-workbench] Turbo LoRA on for all previews — 6 steps at %g"
                            + (", %d adaln injected" % n_ad if n_ad else ""),
                            float(self._turbo_lora_strength))
            except Exception:
                logger.exception("[h3-workbench] Turbo LoRA failed to load — previews run "
                                 "the standard 20 steps")
                self._turbo_net, self._turbo_adaln, self._steps = None, [], 20
        else:
            logger.info("[h3-workbench] no Turbo LoRA configured — previews run 20 steps "
                        "(set it in Preferences for 6-step previews)")

    def ensure_pipeline(self, dit_path: str, vae_path: str, text_encoder_path: str,
                        device: str = "cuda", turbo_lora_path: str = "",
                        turbo_lora_strength: float = 0.75, te_cache_dir: str = "",
                        audio_vae_path: str = "", base_mode: str = "auto", **_ignored) -> None:
        """Load the DiT (base precision auto-planned from free VRAM, or forced by the Base
        picker: `base_mode` auto / stream / nf4) + the Turbo LoRA once. The video VAE decoder
        loads lazily at first decode; the TE loads only on a prompt-cache miss (and is freed
        straight after)."""
        if self.pipeline is not None and self.pipeline.is_loaded:
            return
        self.base_mode = (base_mode or "auto").lower()
        from fizgig.minimax.loader import load_minimax_h3_dit
        self.device = device
        self.te_path = text_encoder_path
        self.dit_path = dit_path
        self._vae_path = vae_path
        self._decoder_gib_cached = None
        self._audio_vae_path = audio_vae_path or None
        self._te_cache_dir = te_cache_dir or None

        self._turbo_lora_path = turbo_lora_path or ""
        self._turbo_lora_strength = float(turbo_lora_strength)
        self._load_dit_and_turbo()
        # Pass-1 resume cache placement. The step-0 block inputs are 1.7 GB at 768×640×22f
        # (~0.8 GB at the ⅔ dial canvas). Measured 3 Sep on the 5090 (int8 plan): a
        # CPU-parked cache costs +0.2 s per render for the PCIe round trip and the resumed
        # render saves exactly what the GPU-parked one does (4.22 s vs 4.18 s at block 45,
        # plain 5.71 s), so the resume is ON everywhere; the GPU only hosts the cache when
        # there is headroom left for the clip decoder beside it.
        try:
            from fizgig.utils.device import plannable_free_vram
            free_after = plannable_free_vram()
        except Exception:
            free_after = 0.0
        self.resume_enabled = True
        self._cache_device = "cuda" if free_after >= 8.0 else "cpu"
        if getattr(self, "_blocks_swapped", 0):
            logger.info("[h3-workbench] pass-1 resume sits out on the streamed-block plan "
                        "(%.1f GB free after the DiT)", free_after)
        else:
            logger.info("[h3-workbench] exact pass-1 resume ON, step-0 cache on the %s "
                        "(%.1f GB free after the DiT)", "GPU" if self._cache_device == "cuda"
                        else "CPU", free_after)
        # Warm the clip decoder now, on the CPU: the first decode of a session otherwise
        # pays ~10 s (4.8 GB off disk + first CUDA calls) in the middle of the first preview
        # — measured 3 Sep: 11.6 s cold, 1.8 s every decode after.
        try:
            self._ensure_decoder()
        except Exception:
            logger.exception("[h3-workbench] decoder pre-load failed (it loads at first decode)")
        self.pipeline = _Loaded()

    def _ensure_decoder(self):
        if self.decoder is not None:
            return self.decoder
        from fizgig.minimax.vae import load_video_decoder
        # FP16, not bf16 — the weights ship fp16 and this decoder was excluded from bf16 by
        # ComfyUI on purpose (see the trainer's decode-phase comment for the full story). The
        # int8 ConvRot decoder file loads here too (its Linears as int8 codes).
        self.decoder = load_video_decoder(self._vae_path)
        return self.decoder

    def _ensure_audio_decoder(self):
        """The audio VAE's decoder half (~0.45 GB), or None when no audio VAE is configured."""
        if self.audio_decoder is not None:
            return self.audio_decoder
        if not self._audio_vae_path or not os.path.exists(self._audio_vae_path):
            return None
        from fizgig.minimax.audio_vae import load_minimax_h3_audio_vae_decoder
        self.audio_decoder = load_minimax_h3_audio_vae_decoder(
            self._audio_vae_path, device="cpu", dtype=torch.float32).eval()
        return self.audio_decoder

    def _ensure_encoder(self):
        """The video VAE ENCODER (first/last-frame keyframes). fp32 like the caching script;
        parked on CPU between uses."""
        if self.encoder is not None:
            return self.encoder
        from safetensors import safe_open
        from fizgig.minimax.vae import MiniMaxH3VideoVAEEncoder
        enc = MiniMaxH3VideoVAEEncoder()
        with safe_open(self._vae_path, framework="pt", device="cpu") as f:
            enc.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=False)
        self.encoder = enc.to(torch.float32).eval()
        return self.encoder

    @_locked
    def set_turbo_strength(self, strength: float) -> None:
        """Re-dial the built-in Turbo LoRA live. 0 switches it OFF — every module disabled
        and the AdaLN injection removed — so the render is the base plus your LoRAs at the
        steps you chose (how a Turbo LoRA loaded as the primary is edited on its own). Any
        other strength scales the modules AND re-installs the injected AdaLN rows at that
        strength: they were folded at load strength, so they are rescaled by strength /
        load strength (until 4 Sep they stayed at load strength whatever the dial said)."""
        if self._turbo_net is None:
            return
        s = float(strength)
        for _m in self._turbo_net.unet_loras:
            _m.enabled = abs(s) > 1e-9
            _m.multiplier = s
        self._turbo_strength = s
        self._reinstall_adaln()

    def _block_factor(self, state, name, which):
        """The slider factor a LoRA's AdaLN row gets: its block's strength (0 when the block is
        off), 1.0 for a row no block pattern claims. Memoised name -> block id."""
        if state is None:
            return 1.0
        memo = getattr(self, "_adaln_bid", None)
        if memo is None:
            memo = self._adaln_bid = {}
        bid = memo.get(name)
        if bid is None:
            bid = ""
            for cand in state.blocks:
                try:
                    if re.search(block_regex_h3(cand), name):
                        bid = cand
                        break
                except ValueError:
                    continue
            memo[name] = bid
        bs = state.blocks.get(bid) if bid else None
        if bs is None:
            # A row no block owns (the final layer's): on while any block of that LoRA is
            # on, off when every block is off — so "all off" really is the LoRA out.
            for row in state.blocks.values():
                on = row.primary_enabled if which == "primary" else row.donor_enabled
                strength = row.primary_strength if which == "primary" else row.donor_strength
                if on and abs(float(strength)) > 1e-9:
                    return 1.0
            return 0.0
        on = bs.primary_enabled if which == "primary" else bs.donor_enabled
        strength = bs.primary_strength if which == "primary" else bs.donor_strength
        return float(strength) if on else 0.0

    def _adaln_pairs_now(self, no_lora=False):
        """Everything the AdaLN injection should add right now, as (module, A, B·factor):
        the built-in Turbo's rows at the dialled strength, plus the primary's / donor's
        rows at their load strength × block slider —
        none of the LoRAs' rows for a no-LoRA render."""
        pairs, sig = [], []
        turbo = getattr(self, "_turbo_adaln", None) or []          # unscaled rows
        ts = float(getattr(self, "_turbo_strength", 0.0) or 0.0)
        if turbo and abs(ts) > 1e-9:
            f = ts
            for m, a, b in turbo:
                pairs.append((m, a, b * f))
                sig.append((id(m), id(a), round(f, 6)))
        if not no_lora:
            st = getattr(self, "_last_state", None)
            for plist, which in ((getattr(self, "_primary_adaln", None) or [], "primary"),
                                 (getattr(self, "_donor_adaln", None) or [], "donor")):
                scale = float(getattr(st, f"{which}_scale", 1.0)) if st is not None else 1.0
                for name, m, a, b in plist:
                    f = scale * self._block_factor(st, name, which)
                    if abs(f) < 1e-9:
                        continue
                    pairs.append((m, a, b * f))
                    sig.append((id(m), id(a), round(f, 6)))
        return pairs, tuple(sig)

    def _reinstall_adaln(self, no_lora=None):
        """(Re)install the AdaLN injection when what it should contain changed — see
        _adaln_pairs_now. Instance-attribute forwards, so removal is a plain delete.
        no_lora=None reads the render's sticky flag (set for a no-LoRA render)."""
        if getattr(self, "dit", None) is None:
            return
        if no_lora is None:
            no_lora = bool(getattr(self, "_adaln_no_lora", False))
        pairs, sig = self._adaln_pairs_now(no_lora)
        if sig == getattr(self, "_adaln_installed", None):
            return
        mods = {id(m): m for m, _a, _b in (getattr(self, "_turbo_adaln", None) or [])}
        for plist in (getattr(self, "_primary_adaln", None) or [], getattr(self, "_donor_adaln", None) or []):
            for _n, m, _a, _b in plist:
                mods[id(m)] = m
        for m in mods.values():
            if "forward" in m.__dict__:
                del m.forward
        self._adaln_installed = ()
        if not pairs:
            return
        try:
            from fizgig.minimax.common import turbo_adaln_patch
            turbo_adaln_patch(self.dit, pairs, self.device, self.dtype)
            self._adaln_installed = sig
        except Exception:
            logger.exception("AdaLN injection failed — rows stay off")

    # ----- keyframes ---------------------------------------------------------
    @torch.no_grad()
    def encode_keyframe(self, image: Image.Image, width: int, height: int):
        """A PIL image -> keyframe latent [1, 24, 1, H/16, W/16] at the clip's OWN canvas.

        The caller crops (aspect-locked box); this only resizes to the exact canvas so the
        latent grid matches the target's — the DiT refuses anything else. Encoder to GPU for
        the call, parked back to CPU after (it is only ever used at conditioning time)."""
        w, h = int(width), int(height)
        w, h = (w // 32) * 32, (h // 32) * 32          # even latent grid, like the sampler
        from fizgig.utils.image import flatten
        img = flatten(image)
        if img.size != (w, h):
            img = img.resize((w, h), Image.LANCZOS)
        import numpy as np
        arr = torch.from_numpy(np.asarray(img).copy()).float().permute(2, 0, 1) / 127.5 - 1.0
        enc = self._ensure_encoder().to(self.device)
        try:
            z = enc.encode(arr.unsqueeze(0).to(self.device))     # [1, 24, 1, h, w]
        finally:
            self.encoder = enc.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return z.float().cpu()

    @torch.no_grad()
    def encode_reference_image(self, image: Image.Image, width: int, height: int):
        """A PIL image (already cropped) -> (resized PIL, normalized reference latent
        [1, 24, 1, h, w]) for ref2va. Sized to the clip's pixel budget ("match": down-only,
        32-px multiples) and THE SAME resized image goes to the VAE here and to the vision
        blocks in _encode_prompt — the pairing the r2v workflow depends on."""
        from fizgig.minimax.reference import resize_reference
        import numpy as np
        img = resize_reference(image, int(width), int(height), "match")
        arr = torch.from_numpy(np.asarray(img).copy()).float().permute(2, 0, 1) / 127.5 - 1.0
        enc = self._ensure_encoder().to(self.device)
        try:
            z = enc.encode(arr.unsqueeze(0).to(self.device))     # [1, 24, 1, h, w]
        finally:
            self.encoder = enc.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return img, z.float().cpu()

    def load_primary(self, path: str) -> None:
        if self.pipeline is None or not self.pipeline.is_loaded:
            raise RuntimeError("Pipeline not loaded; call ensure_pipeline() first.")
        if self.primary_network is not None:
            raise RuntimeError("Primary already loaded — call reset() to swap.")
        self._wire_primary(path)

    @_locked
    def _wire_primary(self, path: str) -> None:
        from safetensors.torch import load_file
        from fizgig.networks.lora import ensure_kohya_lora_state_dict
        from fizgig.minimax.reflora import lora_tensors
        if path:
            sd = ensure_kohya_lora_state_dict(lora_tensors(load_file(path)))     # a ReFLoRA: its weights
        else:                       # no LoRA: the base model, through one zero module (changes nothing)
            lin = self.dit.blocks[0].attn.qkv_proj
            k = "lora_unet_blocks_0_attn_qkv_proj"
            sd = {f"{k}.lora_down.weight": torch.zeros(1, lin.in_features),
                  f"{k}.lora_up.weight": torch.zeros(lin.out_features, 1), f"{k}.alpha": torch.tensor(1.0)}
        self.primary_network = _apply_lora(self.dit, sd, 1.0, self.device, self.dtype)
        self.primary_path = path or ""
        self.primary_block_ids = extract_block_ids_h3(self.primary_network) if path else []
        # A Turbo LoRA's AdaLN rows (full-model space) can't be modules on the pruned base —
        # they are injected at render time like the built-in Turbo's, scaled by the load
        # strength and each block's slider (missing until 4 Sep: a Turbo LoRA edited as the
        # primary lost its modulation and rendered badly at few steps).
        self._primary_adaln = _collect_adaln_pairs(self.dit, sd) if path else {}
        if self._primary_adaln:
            logger.info("H3 primary carries %d AdaLN rows — injected at render time",
                        len(self._primary_adaln))
        self._invalidate_baseline_cache()
        try:
            from fizgig.utils.lora_files import compute_lora_hash
            self.primary_hash = compute_lora_hash(path) if path else None
        except Exception:
            self.primary_hash = None
        logger.info("H3 primary loaded: %s (%d blocks)", path or "none (the base model)", len(self.primary_block_ids))

    def swap_primary_weights(self, path: str) -> bool:
        """LoRA Royale fast path: same-structure weight swap in place (epochs of one run).
        Returns False on a structure mismatch — caller resets and reloads."""
        if self.primary_network is None:
            raise RuntimeError("No primary loaded; call load_primary() first.")
        from fizgig.networks.lora import ensure_kohya_lora_state_dict
        from safetensors.torch import load_file
        from fizgig.minimax.reflora import lora_tensors
        try:
            sd = ensure_kohya_lora_state_dict(lora_tensors(load_file(path)))
        except Exception:
            logger.exception("swap_primary_weights: failed to load %s", path)
            return False
        try:
            info = self.primary_network.load_state_dict(sd, strict=False)
        except Exception as e:
            logger.info("swap_primary_weights: structure/shape mismatch, needs full reload (%s)", e)
            return False
        if sd and len(info.unexpected_keys) > 0.5 * len(sd):
            return False
        self.primary_network.to(device=self.device, dtype=self.dtype)
        self.primary_path = path
        self.primary_block_ids = extract_block_ids_h3(self.primary_network)
        try:
            from fizgig.utils.lora_files import compute_lora_hash
            self.primary_hash = compute_lora_hash(path)
        except Exception:
            self.primary_hash = None
        self._invalidate_baseline_cache()
        self._invalidate_activation_cache()
        return True

    def load_donor(self, path: str) -> None:
        if self.primary_network is None:
            raise RuntimeError("Load primary LoRA before donor.")
        if self.donor_network is not None:
            raise RuntimeError("Donor already loaded — unload_donor() or reset() first.")
        self._wire_donor(path)

    @_locked
    def _wire_donor(self, path: str) -> None:
        from safetensors.torch import load_file
        from fizgig.networks.lora import ensure_kohya_lora_state_dict
        from fizgig.minimax.reflora import lora_tensors
        sd = ensure_kohya_lora_state_dict(lora_tensors(load_file(path)))
        net = _apply_lora(self.dit, sd, 1.0, self.device, self.dtype)
        net.set_enabled(False)  # donor blocks are opt-in per-slider
        self.donor_network = net
        self._donor_adaln = _collect_adaln_pairs(self.dit, sd)
        self.donor_path = path
        self.donor_block_ids = extract_block_ids_h3(net)
        try:
            from fizgig.utils.lora_files import compute_lora_hash
            self.donor_hash = compute_lora_hash(path)
        except Exception:
            self.donor_hash = None
        logger.info("H3 donor loaded: %s (%d blocks)", path, len(self.donor_block_ids))

    @_locked
    def unload_primary(self) -> None:
        """Take the primary out without a full reset (RefMod Toolkit changing its LoRA): switched off for good,
        like unload_donor, and its AdaLN rows dropped."""
        if self.primary_network is not None:
            self.primary_network.set_enabled(False)
            self.primary_network = None
            self.primary_path = None
            self.primary_hash = None
            self.primary_block_ids = set()
            self._primary_adaln = []
            self._reinstall_adaln()
            self._invalidate_baseline_cache()

    @_locked
    def unload_donor(self) -> None:
        if self.donor_network is not None:
            self.donor_network.set_enabled(False)
            self.donor_network = None
            self.donor_path = None
            self.donor_hash = None
            self.donor_block_ids = set()
            self._donor_adaln = []
            self._reinstall_adaln()

    # ----- slider state ------------------------------------------------------
    def apply_state(self, state) -> None:
        """Push the per-block slider config into the live networks (regex-based, no reload)."""
        if self.primary_network is None:
            return
        # Load strength: each slider is relative to it (see SliderState.primary_scale).
        ps = float(getattr(state, "primary_scale", 1.0))
        ds = float(getattr(state, "donor_scale", 1.0))
        for bid, bs in state.blocks.items():
            try:
                pat = block_regex_h3(bid)
            except ValueError:
                continue
            self.primary_network.set_module_enabled_by_pattern(pat, bool(bs.primary_enabled))
            self.primary_network.set_module_multiplier_by_pattern(pat, float(bs.primary_strength) * ps)
            if self.donor_network is not None:
                self.donor_network.set_module_enabled_by_pattern(pat, bool(bs.donor_enabled))
                self.donor_network.set_module_multiplier_by_pattern(pat, float(bs.donor_strength) * ds)
        self._last_state = state
        self._reinstall_adaln()

    # ----- cancellation ------------------------------------------------------
    def request_cancel(self) -> None:
        self._cancel_event.set()

    def clear_cancel(self) -> None:
        self._cancel_event.clear()

    # ----- prompt encoding (two-level cache) ---------------------------------
    def _status(self, msg: str) -> None:
        cb = self.on_status
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    @staticmethod
    def _ref_fingerprint(images) -> str:
        """A short hash of the reference images as they will be shown to the encoder (size +
        pixels) — part of the prompt cache key, since the embedding depends on them."""
        if not images:
            return ""
        h = hashlib.sha256()
        for im in images:
            im = im.convert("RGB")
            h.update(f"{im.width}x{im.height}:".encode())
            h.update(im.tobytes())
        return h.hexdigest()[:16]

    def _prompt_disk_path(self, prompt: str, ref_fp: str = "") -> Optional[str]:
        if not self._te_cache_dir:
            return None
        h = hashlib.sha256((prompt + "\x00" + os.path.basename(self.te_path or "")
                            + ("\x00ref:" + ref_fp if ref_fp else "")).encode("utf-8")).hexdigest()
        return os.path.join(self._te_cache_dir, f"{h}.safetensors")

    @staticmethod
    def _items_fingerprint(items) -> str:
        """A short hash of numbered-reference items as the encoder will see them."""
        if not items:
            return ""
        from fizgig.minimax.embedder import frame_tensor
        h = hashlib.sha256()
        for it in items:
            kind = str(it.get("type", ""))
            h.update(f"{kind}:".encode())
            if kind == "image":
                t = (frame_tensor(it["data"]) * 255).round().to(torch.uint8)
                h.update(f"{tuple(t.shape)}:".encode()); h.update(t.numpy().tobytes())
            elif kind == "video":
                fr = it["data"]
                fr = torch.stack([frame_tensor(f) for f in fr]) if not isinstance(fr, torch.Tensor) else frame_tensor(fr)
                t = (fr * 255).round().to(torch.uint8)
                h.update(f"{tuple(t.shape)}:{list(it.get('timestamps') or [])}:".encode()); h.update(t.numpy().tobytes())
        return "items:" + h.hexdigest()[:24]

    def reference_items(self, latents, entries, reference_fps: float = 24.0):
        """The pack's Text Encode items for the Studio's bundle: per reference latent, a picture
        (its decoded frame) or a video (decoded and sampled at 2 fps with timestamps), then an
        audio label per bundled audio member. Decodes with the Studio's own decoder."""
        from fizgig.minimax.embedder import frame_tensor, sample_video_frames
        items = []
        for z, e in zip(latents, entries or [{}] * len(latents)):
            z5 = z.detach().to(torch.float32)
            if z5.dim() == 4:
                z5 = z5.unsqueeze(2)
            kind = str((e or {}).get("kind") or ("video" if int(z5.shape[2]) > 1 else "image"))
            if kind == "video" and int(z5.shape[2]) > 1:
                frames = self.decode_clip_frames(z5)
                data, times = sample_video_frames(frames, reference_fps)
                items.append({"type": "video", "data": data, "timestamps": times})
            else:
                items.append({"type": "image", "data": frame_tensor(self.decode_clip_frames(z5[:, :, :1])[0])})
            for _name in (e or {}).get("audio_members") or []:
                items.append({"type": "audio"})
        return items

    def _encode_prompt(self, prompt: str, images=None, items=None):
        """[1, L, 5120] on CPU. In-memory hit -> free; disk hit -> milliseconds; miss -> the
        32B TE loads once (couple of minutes), encodes, frees, and the result persists so no
        future session pays again. With `images` (ref2va): the vision-capable encoder sees
        `<Picture i>:` blocks ahead of the prompt and the per-row modality tags come back
        alongside (self._prompt_cache_tags) — cached under prompt + image fingerprint."""
        ref_fp = self._items_fingerprint(items) if items else (self._ref_fingerprint(images) if images else "")
        key = (prompt, ref_fp)
        if self._prompt_cache_key == key and self._prompt_cache is not None:
            return self._prompt_cache
        disk = self._prompt_disk_path(prompt, ref_fp)
        if disk and os.path.exists(disk):
            from safetensors.torch import load_file
            sd = load_file(disk)
            emb = sd["hidden_states"].unsqueeze(0)
            tags = sd.get("token_tags")
            if ref_fp and tags is None:
                pass                      # an old text-only file under a ref key: re-encode
            else:
                self._prompt_cache_key, self._prompt_cache = key, emb
                self._prompt_cache_tags = tags
                return emb
        logger.info("[h3-workbench] encoding prompt with the 32B TE (one-off per prompt — "
                    "cached to disk after this)")
        want_vision = bool(images) or bool(items)
        _parked = None
        if self.dit is not None and not self._te_can_park():
            # Small-RAM machine: no parked encoder, so the planned build is coming — the
            # resident one needs the whole card, and the planner decides with the card
            # empty. The DiT goes first, as it always did before parking existed.
            _parked = self._dit_offload()
        te, keep = self._te_get(want_vision)
        streamed = getattr(te, "layer_streamer", None) is not None
        if keep and streamed and getattr(self, "_te_was_parked", False):
            self._status("Encoding the prompt (text encoder parked in RAM — seconds)…")
        else:
            self._status("Encoding the prompt with the 32B text encoder — a couple of quiet "
                         "minutes, once" + (" (then it stays parked in RAM)" if keep else "")
                         + ("; reference set" if (images or items) else "") + "…")
        # The resident TE (~15.7 GB) and the resident base must never be co-resident (the
        # int8 base alone is ~21 GB): park the DiT + Turbo net for the encode and restore
        # after — a whole-model .to is safe because this engine never block-swaps. The
        # streamed build only needs its rings (~2 GB text, ~12.7 GB with vision): the DiT
        # stays put for a text encode when the card has the room.
        # The streamed build needs ~4.2 GB at most (measured 4 Sep: two references at
        # 768×640, or a 600-token prompt — rings + the resident embedding table), so the
        # DiT stays on the card for every encode; only the resident build (27 GB) parks
        # it. Parking the 21 GB base to the CPU and back was also leaving ~15 GB of host
        # memory retained per encode.
        need = 4.5 if streamed else 27.0             # streamed: measured 4.2 GB peak
        free = None
        try:
            from fizgig.utils.device import plannable_free_vram
            free = float(plannable_free_vram())
        except Exception:
            pass
        if _parked is None and self.dit is not None and (free is None or free < need + 1.0):
            _parked = self._dit_offload()
        tags = None
        try:
            if items:
                emb, tags = te.encode_with_items(prompt, list(items))
            elif images:
                emb, tags = te.encode_with_reference(prompt, list(images))
            else:
                emb = te.encode(prompt)
        finally:
            if keep:
                self._te_park()
            else:
                del te
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if _parked:
                self._dit_restore(_parked)
            self._status("Rendering…")
        emb = emb.cpu()
        tags = tags.cpu() if tags is not None else None
        if disk:
            try:
                os.makedirs(self._te_cache_dir, exist_ok=True)
                from safetensors.torch import save_file
                blob = {"hidden_states": emb[0].contiguous()}
                if tags is not None:
                    blob["token_tags"] = tags.contiguous()
                save_file(blob, disk, metadata={"prompt": prompt[:512],
                                                "te": os.path.basename(self.te_path or ""),
                                                "refs": ref_fp})
            except Exception:
                logger.exception("prompt disk-cache write failed (render continues)")
        self._prompt_cache_key, self._prompt_cache = key, emb
        self._prompt_cache_tags = tags
        return emb

    # ----- the text encoder, parked in system RAM between prompts -------------------------
    # A new prompt used to stream the 32B encoder in from disk every time (a minute or two —
    # editing a long prompt word by word paid it per Update). The layer-streamed build (#79,
    # @mabseyuk / rintic-13) keeps the packed ~19 GB model in system RAM and only rings two
    # layers through the GPU, so it can simply be KEPT for the session: the next prompt costs
    # seconds. Only when the box has the RAM: ~24 GB available to stage it, and it is let go
    # again if available RAM drops under 8 GB. Otherwise the old path — resident build, freed.
    # Measured 4 Sep: the parked build costs ~35 GB of process RSS in the app (packed
    # weights + pinned staging), and freed pinned blocks are not all handed back to the OS.
    _TE_PARK_MIN_AVAIL_GB = 40.0
    _TE_KEEP_MIN_AVAIL_GB = 12.0

    @staticmethod
    def _ram_available_gb():
        try:
            import psutil
            return psutil.virtual_memory().available / 1e9
        except Exception:
            return None

    # Getting the base out of the way for a resident text-encoder pass (small-RAM machines
    # only — the streamed encoder never needs it). Parking = the 21 GB base copied to system
    # RAM and back (fast, ~6 s each way) — but on a 32 GB box that copy alone starts the
    # machine paging (Peter, 4 Sep). Below the threshold the base is UNLOADED instead and
    # reloaded from disk after (~25 s from a fast SSD / the page cache), the LoRAs re-wired
    # from their files: no RAM needed at all.
    _DIT_PARK_MIN_AVAIL_GB = 29.0            # 21 GB copy + headroom

    def _dit_offload(self) -> str:
        """Free the card of the DiT for an encode. Returns the token _dit_restore needs."""
        if self.dit is None:
            return "none"
        avail = self._ram_available_gb()
        park = (avail is not None and avail >= self._DIT_PARK_MIN_AVAIL_GB
                and os.environ.get("FIZGIG_DIT_UNLOAD") != "1"
                # a base with streamed blocks must never be moved with .to(): the H2D
                # offloader's ring bindings don't survive it (its field notes) — unload
                and not getattr(self, "_blocks_swapped", 0))
        if park:
            self.dit.to("cpu")
            if self._turbo_net is not None:
                self._turbo_net.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return "park"
        logger.info("[h3-workbench] %s GB RAM available — unloading the base for the encoder "
                    "pass and reloading it after (no RAM copy)",
                    "?" if avail is None else f"{avail:.0f}")
        self._status("Unloading the base for the text encoder (small-RAM machine), reloading after…")
        self._dit_release()
        return "unload"

    def _dit_release(self) -> None:
        """Drop the DiT, the Turbo net and the LoRA networks (paths kept for re-wiring). Their storages are stripped
        (_dit_strip), not just dereferenced: the base and its LoRA wrappers point at each other, and one collector
        pass left 12 of 14.5 GiB on the card (a 24 GB card, 12 Nov 2026) - the text encoder then loaded beside the
        base it was making room for and ran out of memory."""
        if self.dit is not None:
            self._dit_strip()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _dit_restore(self, token: str) -> None:
        if token == "park" and self.dit is not None:
            self.dit.to(self.device)
            if self._turbo_net is not None:
                self._turbo_net.to(device=self.device, dtype=self.dtype)
        elif token == "unload":
            self._status("Reloading the base…")
            state = self._last_state                  # the sliders in force before the base went
            self._load_dit_and_turbo()
            if self.primary_path is not None:
                self._wire_primary(self.primary_path)
            if self.donor_path:
                self._wire_donor(self.donor_path)
            if state is not None:                     # onto the re-wired LoRAs: a fresh donor is wired switched off
                self._last_state = None               # and a fresh primary at 1.0, whatever was dialled
                self.apply_state(state)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _te_can_park(self) -> bool:
        """A parked encoder exists, or the box has the RAM to hold one."""
        if self._te_parked is not None:
            return True
        if os.environ.get("FIZGIG_NO_TE_PARK") == "1":
            return False
        avail = self._ram_available_gb()
        return avail is not None and avail >= self._TE_PARK_MIN_AVAIL_GB

    def _te_get(self, with_vision: bool):
        """(encoder, keep): a parked streamed build (loading one if RAM allows), else the
        planned resident build to be freed after the encode. A parked vision build serves
        text prompts too; a text-only one is replaced when references arrive."""
        te = self._te_parked
        if te is not None and (self._te_parked_vision or not with_vision):
            self._te_was_parked = True
            self._te_wake(te)
            return te, True
        if te is not None:                        # text-only parked, vision needed now
            self._te_free()
        self._te_was_parked = False
        avail = self._ram_available_gb()
        if avail is not None and avail >= self._TE_PARK_MIN_AVAIL_GB \
                and os.environ.get("FIZGIG_NO_TE_PARK") != "1":
            try:
                from fizgig.minimax.embedderH2D import load_minimax_h3_te as _load_h2d
                # Always the vision build: it encodes plain prompts identically (same
                # language stack) and serves references without a second build — one
                # session, one parked encoder (two of them + a parked DiT is what pushed
                # a 137 GB box into paging when fl2va switched to ref mode, 4 Sep).
                te = _load_h2d(self.te_path, device=self.device, compute_dtype=torch.bfloat16,
                               quantize=True, with_vision=True, layer_streaming=True)
                self._te_parked, self._te_parked_vision = te, True
                logger.info("[h3-workbench] text encoder parked in system RAM for the session "
                            "(%.0f GB available) — the next prompt costs seconds", avail)
                return te, True
            except Exception:
                logger.exception("streamed text encoder failed — using the resident build")
        from fizgig.minimax.embedder import load_minimax_h3_te_planned
        te = load_minimax_h3_te_planned(self.te_path, device=self.device,
                                        compute_dtype=torch.bfloat16, quantize=True,
                                        with_vision=bool(with_vision))
        return te, False

    @staticmethod
    def _te_resident_modules(te):
        """The parts of a streamed encoder that live on the GPU between layers: everything
        except the streamed decoder layers (embeddings, norms, the vision tower)."""
        mods = []
        try:
            decoder, _emb = te._get_decoder_and_embeddings()
        except Exception:
            return mods
        for name, child in decoder.named_children():
            if name != "layers":
                mods.append(child)
        if te.model is not decoder:
            for _name, child in te.model.named_children():
                if child is not decoder:
                    mods.append(child)
        return mods

    def _te_park(self):
        """After an encode: rings off the GPU, resident parts to the CPU — unless the box is
        short of RAM now, in which case the encoder is let go."""
        te = self._te_parked
        if te is None:
            return
        avail = self._ram_available_gb()
        if avail is not None and avail < self._TE_KEEP_MIN_AVAIL_GB:
            logger.info("[h3-workbench] only %.1f GB RAM available — releasing the parked "
                        "text encoder", avail)
            self._te_free()
            return
        try:
            ls = getattr(te, "layer_streamer", None)
            if ls is not None:
                ls.unload_all()
            # Remember where each resident part LIVES (the text-only streamed build keeps
            # its embedding table on the CPU on purpose — waking it onto the GPU broke the
            # lookup, 4 Sep), then park them all on the CPU.
            if getattr(self, "_te_home", None) is None:
                home = []
                for m in self._te_resident_modules(te):
                    try:
                        dev = str(next(m.parameters()).device)
                    except StopIteration:
                        dev = str(self.device)
                    home.append((m, dev))
                self._te_home = home
            for m, _dev in self._te_home:
                m.to("cpu")
        except Exception:
            logger.exception("parking the text encoder failed — releasing it")
            self._te_free()
            return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _te_wake(self, te):
        """Before an encode on a parked encoder: each resident part back to where it lived
        (the rings reload themselves on the first layer)."""
        for m, dev in (getattr(self, "_te_home", None) or []):
            m.to(dev)

    def _te_free(self):
        te = self._te_parked
        self._te_parked, self._te_parked_vision = None, False
        self._te_home = None
        if te is None:
            return
        try:
            ls = getattr(te, "layer_streamer", None)
            if ls is not None:
                ls.unload_all()
        except Exception:
            pass
        del te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # The streamed build's weights are PINNED host memory; PyTorch's host caching
            # allocator keeps freed pinned blocks for reuse, so ~24 GB stayed "in use"
            # after the encoder was dropped (measured 4 Sep). Hand them back to the OS
            # (blocks with a copy event still pending are skipped — hence the sync first).
            try:
                torch.cuda.synchronize()
                torch._C._host_emptyCache()
            except Exception:
                pass

    # ----- preview -----------------------------------------------------------
    @_locked
    def generate_preview(self, state, *, seed: Optional[int] = None,
                         prompt: Optional[str] = None, width: Optional[int] = None,
                         height: Optional[int] = None, steps: Optional[int] = None,
                         num_frames: Optional[int] = None,
                         seed_b: Optional[int] = None, travel_t: float = 0.0,
                         override_ctx=None, override_neg_ctx=None,
                         prev_latent=None, prev_latent_strength: float = 1.0) -> Image.Image:
        """Apply the slider state, render a 22-frame clip, return its MIDDLE frame.

        seed_b / travel_t / override_neg_ctx / prev_latent are accepted for call-signature
        parity with the other engines (LoRA Royale's shared workers); seed-travel and the
        Klein latent chain have no H3 wiring yet and are ignored. override_ctx (a precomputed
        [1, L, 5120] embed) drives prompt-travel."""
        from fizgig.minimax import sampling
        self.apply_state(state)
        prompt = prompt if prompt is not None else state.prompt
        seed = seed if seed is not None else state.seed
        width = width or state.preview_width
        height = height or state.preview_height
        steps = steps or self._steps
        frames = int(num_frames or H3_PREVIEW_FRAMES)

        emb = override_ctx if override_ctx is not None else self._encode_prompt(prompt)
        if isinstance(emb, tuple):          # travel waypoints carry (txt, None)
            emb = emb[0]

        def _abort_check(_seconds, _step, _total):
            cb = self.on_step
            if cb is not None:
                try:
                    cb(_step, _total)
                except Exception:
                    pass
            return True if self._cancel_event.is_set() else None

        # Activation-cache resume — OFF by default and NOT exposed in the H3 GUI. Measured on
        # the real 33B (18 Aug): the resume is 3-4x faster (3-4s vs 12.5s) but a resumed
        # render retains only ~6% of a block tweak's visible effect — on a 50-block model
        # most of the effect comes from the perturbation re-entering the EARLY blocks on
        # later steps, which a per-step resume never re-runs (Krea 2 hit the same wall at 28
        # blocks / 8 steps). Kept for programmatic use and as the base for a future
        # multi-step-aware cache; _turbo_enabled stays False for previews.
        cache_key = (self.primary_path, self.donor_path, int(seed), prompt,
                     width, height, frames,
                     round(float(getattr(state, "primary_scale", 1.0)), 4),
                     round(float(getattr(state, "donor_scale", 1.0)), 4))
        ctx = None
        if self._turbo_enabled and override_ctx is None and seed_b is None:
            resume = None
            if self._act_cache_key == cache_key and self._act_cache:
                resume = self._resume_from_diff(state)
            ctx = sampling.BlockCacheContext(
                entries=self._act_cache if self._act_cache_key == cache_key else {},
                resume_from=resume, cache_device="cpu")

        def _render(block_cache):
            from fizgig.minimax import model as _mm
            from fizgig.modules import int8_linear as _i8l
            _mm.set_int8_attention(bool(getattr(self, "int8_attention", False)))
            try:
                with torch.no_grad(), _i8l.renders(bool(getattr(self, "int8_linear", False))):
                    return _sample(block_cache)
            finally:
                _mm.set_int8_attention(False)

        def _sample(block_cache):
            with torch.no_grad():
                return sampling.sample_image(
                    self.dit, emb.to(self.device, self.dtype),
                    width=width, height=height, steps=steps, cfg_scale=1.0,
                    seed=int(seed), device=self.device, dtype=self.dtype,
                    num_frames=frames, on_slow_step=_abort_check, slow_step_s=0.0,
                    block_cache=block_cache, keyframes=getattr(state, "keyframes", None),
                    exact_frames=True)

        if ctx is not None:
            try:
                lat = _render(ctx)
                self._act_cache = ctx.new_entries
                self._act_cache_key = cache_key
                self._act_cache_state = state.copy()
            except sampling.PreviewAborted:
                raise
            except Exception:
                logger.exception("Reuse unchanged blocks failed — falling back to a full forward")
                self._invalidate_activation_cache()
                lat = _render(None)
        else:
            lat = _render(None)

        dec = self._ensure_decoder().to(self.device)
        try:
            px = dec.decode_middle_frame(lat.float())[0]      # [3, H, W] in [0, 1]
        finally:
            self._decoder_after_use(dec)
        arr = (px.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        return Image.fromarray(arr)

    # ----- clip primitives (Repair Studio video mode / effect lattice) --------
    @_locked
    def render_latent(self, state, *, seed: Optional[int] = None,
                      prompt: Optional[str] = None, width: Optional[int] = None,
                      height: Optional[int] = None, frames: Optional[int] = None,
                      steps: Optional[int] = None, turbo_strength: Optional[float] = None,
                      keyframes=None, on_denoised=None, no_lora: bool = False,
                      references=None, ref_latents=None, ref_schedule=None, ref_images=None,
                      ref_items=None, model=None, guide_rows: int = 0):
        """Apply the slider state and sample ONE clip: returns (latent [1,24,T,H/16,W/16] on
        CPU fp32, audio_rows [2*A, 32] on CPU fp32 or None). No decode — the caller decides
        (decode_clip_frames / decode_audio, or store it in the render cache).

        keyframes: [(pixel_frame_index, latent)] from encode_keyframe at THIS width/height;
        defaults to state.keyframes when the state carries them. turbo_strength re-dials the
        Turbo modules for this render (Dial 1.0 / Confirm 0.75) and restores nothing — the
        caller owns the regime; see set_turbo_strength. on_denoised(step, n, x0_estimate)
        fires after every pass (the "show early" hook).

        **Exact pass-1 resume.** When the previous render had the same setup (LoRA, donor,
        seed, prompt, canvas, length, steps, Turbo strength) and only blocks >= k changed,
        the FIRST pass skips blocks < k by restoring their cached input — bit-identical to a
        full pass, because nothing before k saw a different input yet. Passes 2..n always run
        in full: their input latent already carries the change, so nothing there is reusable
        (resuming them anyway was measured to keep ~6% of a tweak's effect — never again).
        Only pass 1 is recorded (one step's block inputs, not a whole render's). Off with
        keyframes (forward_cached doesn't lay them out). Measured 3 Sep at 768×640×22 Dial:
        bit-exact, saves 2% / 12% / 22% of the render for a change at block 5 / 25 / 45.

        no_lora: the base model on its own — every primary / donor module off for this render
        (the Turbo regime stays: it is the sampler, not the LoRA under test); the state is
        re-applied afterwards so the next render is unaffected, and the resume sits out.

        ref_latents: bare reference latents ([1,24,T,h,w] each — RefMods) riding as condition
        rows with the prompt encoded WITHOUT pictures (no vision side, no token tags), what
        refmod.render_previews does; ref_schedule(step, n, sigma) -> that step's list (the
        RefMod Toolkit's step curve). Either one turns the pass-1 resume off.

        model: what the sampler calls in place of the loaded model (a clip in pieces: minimax/continuation.py's
        Continue, which calls the loaded model itself); guide_rows: the condition rows it adds, for the room this
        render needs. The pass-1 resume sits out."""
        from fizgig.minimax import sampling
        self.apply_state(state)
        if no_lora and self.primary_network is not None:
            self.primary_network.set_enabled(False)
            if self.donor_network is not None:
                self.donor_network.set_enabled(False)
            # Sticky for the whole render: set_turbo_strength below re-composes the
            # injection and must keep the LoRAs' rows out (it didn't — the "no LoRA"
            # render carried the primary's AdaLN rows, 4 Sep).
            self._adaln_no_lora = True
            self._reinstall_adaln()
        prompt = prompt if prompt is not None else state.prompt
        seed = seed if seed is not None else state.seed
        width = width or state.preview_width
        height = height or state.preview_height
        steps = steps or self._steps
        frames = int(frames or getattr(state, "preview_frames", 0) or H3_PREVIEW_FRAMES)
        if keyframes is None:
            keyframes = getattr(state, "keyframes", None)
        if references is None:
            references = getattr(state, "references", None)
        if turbo_strength is not None:
            self.set_turbo_strength(turbo_strength)
        bare_refs = bool(ref_latents) or ref_schedule is not None
        text_tags = None
        if bare_refs:
            # RefMods: latents as condition rows. The prompt is encoded plain, or — numbered
            # references, the pack's Text Encode — with the mods' decoded frames shown to the
            # encoder as <Picture n> blocks, so "<Picture 1>" in the prompt means something.
            if ref_items:
                emb = self._encode_prompt(prompt, items=list(ref_items))
                text_tags = self._prompt_cache_tags
            elif ref_images:
                emb = self._encode_prompt(prompt, images=list(ref_images))
                text_tags = self._prompt_cache_tags
            else:
                emb = self._encode_prompt(prompt)
            ref_latents = [z.to(self.device, torch.float32) for z in (ref_latents or [])]
        elif references:
            # ref2va: the prompt is encoded WITH the reference pictures (vision blocks), and
            # the same pictures' latents ride as condition rows.
            emb = self._encode_prompt(prompt, images=[im for im, _z in references])
            text_tags = self._prompt_cache_tags
            ref_latents = [z for _im, z in references]
        else:
            ref_latents = None
            emb = self._encode_prompt(prompt)

        def _abort_check(_seconds, _step, _total):
            cb = self.on_step
            if cb is not None:
                try:
                    cb(_step, _total)
                except Exception:
                    pass
            return True if self._cancel_event.is_set() else None

        ctx = None
        key = (self.primary_path, self.donor_path, int(seed), prompt, int(width), int(height),
               int(frames), int(steps), self._turbo_strength,
               round(float(getattr(state, "primary_scale", 1.0)), 4),
               round(float(getattr(state, "donor_scale", 1.0)), 4),
               getattr(self, "dit_path", None), bool(getattr(self, "int8_attention", False)),
               bool(getattr(self, "speed_boost", False)), bool(getattr(self, "int8_linear", False)))
        resume_ok = (self.resume_enabled and not keyframes and not references and not no_lora
                     and not bare_refs and not getattr(self, "_blocks_swapped", 0)
                     and model is None and hasattr(self.dit, "forward_cached"))
        if self._act_cache and not (resume_ok and self._act_cache_key == key):
            # Another setup's cache is dead weight — on the GPU it can be several GB
            # (56 frames at 768² records ~5.1 GB), and it must go BEFORE the free-VRAM
            # checks below, not sit there while this render fights for room. That holds
            # for a keyframe / reference / no-LoRA render too, which never resumes.
            self._invalidate_activation_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Every render, resume or not: the canvas the decoder-residency rule sizes its
        # working set from, and the decoder / GPU cache giving way when the card is tight.
        # (These sat inside the resume branch until 4 Sep — on the streamed-block tier,
        # and for keyframe / reference / no-LoRA renders, the rule ran on a 2 GB guess.)
        self._last_canvas = (int(width), int(height), int(frames))
        self.ensure_room(width, height, frames, len(keyframes or ()) + int(guide_rows), len(ref_latents or ()),
                         state)
        self._park_decoder_if_tight(width, height, frames)
        self._evict_gpu_cache_if_tight(width, height, frames)
        if resume_ok:
            resume = None
            entries = {}
            if self._act_cache_key == key and self._act_cache:
                entries = self._act_cache
                resume = self._resume_from_diff(state)
            # The previous render's cache (same key) is replaced by this one: if it sits on
            # the GPU it is reclaimable, not "used" — without this the plan flip-flopped
            # cuda / cpu on alternate renders (Peter's log, 4 Sep).
            reclaim = (self.resume_cache_gb(width, height, frames)
                       if entries and getattr(self, "_act_cache_device", None) == "cuda" else 0.0)
            dev = self._resume_cache_device(width, height, frames, reclaim_gb=reclaim)
            ctx = sampling.BlockCacheContext(entries=entries, resume_from=resume,
                                             cache_device=dev, record_steps={0})
            self.last_resume_from = resume

        def _render(block_cache):
            from fizgig.minimax import model as _mm
            from fizgig.modules import int8_linear as _i8l
            _mm.set_int8_attention(bool(getattr(self, "int8_attention", False)))
            try:
                with torch.no_grad(), _i8l.renders(bool(getattr(self, "int8_linear", False))):
                    return _sample(block_cache)
            finally:
                _mm.set_int8_attention(False)

        def _sample(block_cache):
            with torch.no_grad():
                return sampling.sample_image(
                    model if model is not None else self.dit, emb.to(self.device, self.dtype),
                    width=width, height=height, steps=steps, cfg_scale=1.0,
                    seed=int(seed), device=self.device, dtype=self.dtype,
                    num_frames=frames, on_slow_step=_abort_check, slow_step_s=0.0,
                    return_audio=True, keyframes=keyframes, block_cache=block_cache,
                    on_denoised=on_denoised, exact_frames=True,
                    ref_latents=ref_latents, text_token_tags=text_tags,
                    ref_schedule=ref_schedule,
                    # the Studio's Speed Boost tick (off for every other caller: it sets the attribute per render)
                    speed_boost=bool(getattr(self, "speed_boost", False)))

        try:
            resume_failed = False
            if ctx is not None:
                try:
                    lat, audio = _render(ctx)
                    e0 = ctx.new_entries.get(0)
                    if e0 is not None:
                        self._act_cache = {0: e0}
                        self._act_cache_key = key
                        self._act_cache_state = state.copy()
                        self._act_cache_device = ctx.cache_device
                except sampling.PreviewAborted:
                    raise
                except Exception:
                    logger.exception("pass-1 resume failed — falling back to a full render")
                    resume_failed = True
            if resume_failed:
                # OUTSIDE the except block on purpose: inside it the exception's traceback
                # keeps every frame of the failed pass alive — including the half-filled
                # cache entry (~5 GB at 56 frames × 768²) — so a fallback run from there
                # ran out of VRAM too (measured 4 Sep). Out here the traceback is gone;
                # drop what ctx still holds, collect, and give the allocator its room back.
                self._invalidate_activation_cache()
                ctx.new_entries.clear()
                ctx.entries = {}
                ctx = None
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                lat, audio = _render(None)
            elif ctx is None:
                lat, audio = _render(None)
        finally:
            if no_lora and self.primary_network is not None:
                self.primary_network.set_enabled(True)
                self._adaln_no_lora = False
                self.apply_state(state)               # per-block flags + AdaLN rows back
        lat = lat.detach().float().cpu()
        audio = audio.detach().float().cpu() if audio is not None else None
        return lat, audio

    @torch.no_grad()
    def decode_reference_frame(self, latent) -> "Image.Image":
        """A mod latent's first frame as a PIL image — what the numbered-reference presentation
        shows the text encoder (the same weakened latent the DiT receives, as the pack does)."""
        z = latent.detach().to(torch.float32)
        if z.dim() == 4:
            z = z.unsqueeze(2)
        return self.decode_clip_frames(z[:, :, :1])[0]

    def decode_clip_frames(self, latent) -> "list[Image.Image]":
        """A clip latent -> PIL frames (all of them). At 22 frames the whole clip is one
        decoder chunk, so this costs what the middle-frame decode already did."""
        dec = self._ensure_decoder().to(self.device)
        try:
            z = latent.to(self.device).float()
            if z.shape[2] == 1:
                # A still: the single-latent decode (the 5n+2 clip grid has no T=1 rung).
                px = dec.decode(z)[0].unsqueeze(1)                    # [3, 1, H, W]
            else:
                px = dec.decode_clip(z)[0]                            # [3, F, H, W] in [0, 1]
            px = (px.permute(1, 2, 3, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        finally:
            self._decoder_after_use(dec)
        return [Image.fromarray(px[i]) for i in range(px.shape[0])]

    @torch.no_grad()
    def decode_audio(self, audio_rows):
        """[2*A, 32] denoised audio rows -> stereo waveform [2, L] float in [-1, 1] on CPU,
        or None when no audio VAE is configured (previews then play silent)."""
        if audio_rows is None:
            return None
        dec = self._ensure_audio_decoder()
        if dec is None:
            return None
        from fizgig.minimax.audio_vae import unpack_audio
        dec = dec.to(self.device)
        try:
            z = unpack_audio(audio_rows.to(self.device).float())   # [1, 32, 2, A]
            wav = dec.decode(z)[0].float().clamp(-1, 1).cpu()      # [2, L]
        finally:
            self.audio_decoder = dec.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return wav

    # ----- clip bundles (the Repair Studio video preview) --------------------
    # A "clip" is what the H3 tab actually shows: every decoded frame (for the in-app player),
    # the soundtrack when an audio VAE is configured, and the middle frame (what the main
    # panel, the metrics strip and the Royale workers still judge). Dial = 4 steps at Turbo
    # 1.0 (the fast loop), Confirm = 6 at 0.75 (the render that matches training previews).
    # The calls the tabs make (render_clip, baseline_clip, nolora_clip, clip_from_cache, ...) are
    # the shared video contract (families/video_workbench.py ClipContract); these are H3's hooks.
    default_clip_frames = H3_PREVIEW_FRAMES
    supports_keyframes = supports_base_modes = supports_banks = True
    supports_show_early = True

    def render_clip(self, state, *, frames=None, regime="confirm", with_audio=True, cache=None, no_lora=False,
                    steps=None, turbo_strength=None, decode=True, **kw):
        """The contract's render_clip; a clip longer than one piece with Studio's In pieces tick on (clip_pieces)
        is built by minimax/continuation.py instead: the same dict, its frames already joined. Such a clip is not
        kept in the render library (its joins are made on the decoded frames, not in the latent)."""
        from fizgig.minimax import continuation as _co
        n = self._clip_frames(state, frames)
        piece = _co.piece_frames(getattr(self, "clip_piece_frames", 0))       # the page's piece length box
        if not (getattr(self, "clip_pieces", False) and decode and n > piece):
            return super().render_clip(state, frames=frames, regime=regime, with_audio=with_audio, cache=cache,
                                       no_lora=no_lora, steps=steps, turbo_strength=turbo_strength, decode=decode,
                                       **kw)
        from fizgig.repair_studio.h3_render_cache import NOLORA_SIG, signature
        st, strength = self.regime_params(regime, steps, turbo_strength)
        lat, aud, imgs = _co.render_long(self, state, frames=n, steps=st, turbo_strength=strength,
                                         with_audio=with_audio, no_lora=no_lora, piece=piece)
        return {"latent": lat, "audio_rows": aud, "frames": imgs, "wav": self.decode_audio(aud) if with_audio else None,
                "middle": imgs[len(imgs) // 2], "regime": regime, "steps": st, "turbo_strength": strength,
                "frames_n": n, "cached": False, "sig": NOLORA_SIG if no_lora else signature(state),
                "int8_attention": self._int8_tag()}

    def loop_back_clip(self, state, clip, *, frames_new=0, regime="confirm", with_audio=True, steps=None,
                       turbo_strength=None, loop=True, **_ignored):
        """Studio's Loop back: `clip` (a render_clip dict) with a return after it. The return is an ordinary first /
        last frame clip on the state's prompt: its first frame is the clip's last frame and its last frame is the
        clip's first, so the two together end where they began. Nothing else is done to the join, and the clip
        itself is not rendered again. frames_new: the return's length (0 = the clip's own), on the frame grid.
        loop=False is Studio's Continue: the same first frame and no last frame, so the clip simply carries on."""
        from fizgig.repair_studio.h3_render_cache import signature
        frames = clip.get("frames") or []
        if len(frames) < 2:
            raise ValueError("Render a clip first: Loop back adds a return to the clip in the Tweaked pane.")
        w, h = int(state.preview_width), int(state.preview_height)
        n = max(22, 17 * round((int(frames_new or len(frames)) - 5) / 17) + 5)
        sts, strength = self.regime_params(regime, steps, turbo_strength)
        st = state.copy()
        st.references = getattr(state, "references", None)
        st.preview_frames = n
        st.keyframes = [(0, self.encode_keyframe(frames[-1], w, h))]
        if loop:
            st.keyframes.append((n - 1, self.encode_keyframe(frames[0], w, h)))
        lat, aud = self.render_latent(st, frames=n, steps=sts, turbo_strength=strength)
        back = self.decode_clip_frames(lat)
        wav = self.decode_audio(aud) if with_audio else None
        if wav is not None and clip.get("wav") is not None:
            # the return's first frame is the clip's last one, shown once: its sound starts one frame in
            wav = torch.cat([clip["wav"], wav[:, round(wav.shape[1] / len(back)):]], dim=1)
        elif clip.get("wav") is not None:
            wav = clip["wav"]
        imgs = list(frames) + back[1:]
        return {"latent": lat, "audio_rows": aud, "frames": imgs, "wav": wav, "middle": imgs[len(imgs) // 2],
                "regime": regime, "steps": sts, "turbo_strength": strength, "frames_n": len(imgs), "cached": False,
                "sig": signature(state), "int8_attention": self._int8_tag()}

    @_locked
    def upscale_clip(self, state, clip, *, width, height, denoise=None, steps=None, section=0, turbo_strength=None,
                     preview=0, first_guide=True, last_guide=True, bias=0.0, low=0.0, guide="light", **_ignored):
        """Studio's Upscale: `clip` (a render_clip dict) made again at width x height, on the state's prompt. The
        clip's frames are stretched and finished a section at a time at a low denoise (minimax/upscale.py): each
        section is a first / last frame clip pinned to its own two end frames, upscaled on their own first, and
        starts on the finished last frame of the section before. denoise: the noise level the stretched frames start
        from (0-1); steps: the passes from there; section: a section's frames (0 = 124). The sound is the clip's
        own, left as it is. The clip itself is not rendered again.

        first_guide / last_guide: the end frames upscaled on their own and shown to the model. Without first_guide
        the clip's first frame is finished like every other frame; without last_guide so is each section's last
        frame. A later section always starts on the finished last frame of the one before (that is the join).
        guide: how a guide frame is made from the clip's frame, one value for both or (first, last). "light" (the default): made again on its own at the
        denoise or GUIDE_DENOISE, whichever is lower, so it stays that frame however high the denoise goes; "full":
        at the denoise itself (at 1.0 that is a new picture from the prompt); "source": the frame as it is, only
        stretched.

        preview: a quick look at these settings on the middle of the clip. 1 = its middle frame alone, upscaled the
        way a section's end frames are; more = one section of that many frames (22 is the shortest clip) around the
        middle. The dict then also carries "before": the same frame(s) of the clip as rendered."""
        from fizgig.minimax import model as _mm
        from fizgig.minimax import sampling
        from fizgig.minimax import upscale as _up
        from fizgig.minimax.model import AUDIO_CHANNELS, audio_latents_for_frames
        from fizgig.modules import int8_linear as _i8l
        from fizgig.repair_studio.h3_render_cache import signature
        frames = list(clip.get("frames") or [])
        if len(frames) < 2:
            raise ValueError("Render a clip first: Upscale makes a larger copy of the clip in the Tweaked pane.")
        w, h = max(256, (int(width) // 32) * 32), max(256, (int(height) // 32) * 32)
        # The 4-bit base (16 GB cards) stays whole on the card, so a section is held to what fits beside it and
        # the base leaves the card for each decode. Only here, and only on that base
        nf4 = (getattr(self, "base_plan", None) or ("",))[0] == "nf4" and bool(getattr(self, "_plan_free", None))
        if nf4:
            fit = _up.room_frames(self._plan_free, w, h, nf4=True)
            if not fit:
                raise ValueError(f"{w} x {h} is too large to upscale on this card. Set a smaller size in the "
                                 f"Upscale fold's To boxes.")
            if _up.section_frames(section) > fit:
                section = fit
                self._status(f"Upscale: sections of {fit} frames, the longest this card fits at {w} x {h}")
        plan = _up.sections(len(frames), section)
        pv, mid = int(preview or 0), len(frames) // 2
        if pv:
            n = min(_up.grid_floor(pv), _up.grid_floor(len(frames)))
            plan = [(max(0, min(mid - n // 2, len(frames) - n)), n)]
        den = float(denoise) if denoise not in (None, "") else _up.DENOISE
        # bias: the steps' weighting (-1 to 1); low: the low end of the range the steps are taken in (0 = to clean)
        sig = _up.low_sigmas(den, int(steps or _up.STEPS), bias, low)
        den, k = sig[0], len(sig) - 1
        seed = int(state.seed)
        self.apply_state(state)
        if turbo_strength is not None:
            self.set_turbo_strength(turbo_strength)
        emb = self._encode_prompt(state.prompt).to(self.device, self.dtype)
        n_max = max(n for _a, n in plan)
        self._invalidate_activation_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._last_canvas = (w, h, n_max)
        self.ensure_room(w, h, n_max, 2, 0, state)
        self._park_decoder_if_tight(w, h, n_max)
        self._evict_gpu_cache_if_tight(w, h, n_max)
        d_a = int(self.dit.config.audio_latents_dim) if getattr(self.dit, "pack_audio_rows", False) else 0
        rows, n_all = clip.get("audio_rows"), audio_latents_for_frames(len(frames))
        if rows is not None and (not d_a or rows.shape[0] != n_all * AUDIO_CHANNELS):
            rows = None                        # a clip with something added after it: its rows are not the whole sound
        first_guide, last_guide = bool(first_guide), bool(last_guide)
        g_first, g_last = [g if g in ("full", "source") else "light"
                           for g in (guide if isinstance(guide, (list, tuple)) and len(guide) == 2 else (guide, guide))]
        den_g = min(den, _up.GUIDE_DENOISE)
        sig_g = sig if den_g >= den else _up.low_sigmas(den_g, k)      # a lighter guide: the model's own spacing
        stills = ((1 if first_guide and g_first != "source" else 0)
                  + (len(plan) if last_guide and g_last != "source" else 0))
        done, total = [0], (len(plan) + stills) * k

        def tick(_i, _n):
            if self._cancel_event.is_set():
                raise sampling.PreviewAborted("upscale cancelled")
            done[0] += 1
            cb = self.on_step
            if cb is not None:
                try:
                    cb(done[0], total)
                except Exception:
                    pass

        def noise(shape, s):
            return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(int(s) & 0xFFFFFFFF),
                               dtype=torch.float32)

        def run(x, levels=None, **kw):
            _mm.set_int8_attention(bool(getattr(self, "int8_attention", False)))
            try:
                with torch.no_grad(), _i8l.renders(bool(getattr(self, "int8_linear", False))):
                    return _up.finish(self.dit, x.to(self.device), emb, levels or sig, dtype=self.dtype, on_step=tick,
                                      **kw)
            finally:
                _mm.set_int8_attention(False)

        def keyframe(img):
            """A frame's keyframe latent at the upscale's size. On the 4-bit base it is encoded in tiles: a whole
            frame at this size does not fit beside that base."""
            if not nf4:
                return self.encode_keyframe(img, w, h)
            img = img.convert("RGB")
            enc = self._ensure_encoder().to(self.device)
            try:
                return _up.encode_still_tiled(enc, img if img.size == (w, h) else img.resize((w, h), Image.LANCZOS),
                                              self.device)
            finally:
                self.encoder = enc.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        def still(img, s, d=None, levels=None):
            """One frame upscaled on its own: stretched, then finished as a single-frame clip (d: from that noise
            level, over those levels; the upscale's own without)."""
            d = den if d is None else d
            z = keyframe(img)
            an = (noise((audio_latents_for_frames(1) * AUDIO_CHANNELS, d_a), s + 1).to(self.device) if d_a else None)
            return run((1.0 - d) * z + d * noise(z.shape, s), levels=levels, audio_noise=an).float().cpu()

        def guide_frame(img, s, how):
            """A guide frame from the clip's frame: as it is, or made again on its own (see guide)."""
            if how == "source":
                return keyframe(img)
            return still(img, s) if how == "full" else still(img, s, den_g, sig_g)

        def result(imgs, **more):
            return {"latent": None, "audio_rows": clip.get("audio_rows"), "frames": imgs, "wav": clip.get("wav"),
                    "middle": imgs[len(imgs) // 2], "regime": "custom", "steps": k,
                    "turbo_strength": self._turbo_strength, "frames_n": len(imgs), "cached": False,
                    "sig": signature(state), "int8_attention": self._int8_tag(),
                    "upscaled": (w, h, round(den, 3), k, len(plan)), **more}

        if pv == 1:
            self._status(f"Upscale preview: the middle frame at {w} x {h}")
            z = still(frames[mid].convert("RGB").resize((w, h), Image.LANCZOS), seed + 100)
            self._last_canvas = (w, h, 1)
            return result(self.decode_clip_frames(z), wav=None, before=[frames[mid]])
        out = []
        for j, (a, n) in enumerate(plan):
            self._status(f"Upscale preview: {n} frames from the middle at {w} x {h}" if pv else
                         f"Upscale to {w} x {h}: section {j + 1} of {len(plan)}")
            sub = [im.convert("RGB").resize((w, h), Image.LANCZOS) for im in frames[a:a + n]]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                from fizgig.utils.device import plannable_free_vram
                free = min(torch.cuda.mem_get_info()[0], plannable_free_vram() * 1e9) / 2 ** 30
            else:
                free = 99.0
            enc = self._ensure_encoder().to(self.device)
            try:
                up = _up.encode_tiled(enc, sub, self.device, tile=_up.tile_for(free - 1.5))
            finally:
                self.encoder = enc.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            first = (keyframe(out[a]) if out else
                     guide_frame(sub[0], seed + 100, g_first) if first_guide else None)
            last = guide_frame(sub[-1], seed + 101 + j, g_last) if last_guide else None
            kf = [(i, z.to(self.device, torch.float32)) for i, z in ((0, first), (n - 1, last)) if z is not None]
            audio = an = None
            if d_a:
                n_a = audio_latents_for_frames(n)
                an = noise((n_a * AUDIO_CHANNELS, d_a), seed + 12 + j).to(self.device)
                if rows is not None:
                    r0 = max(0, min(int(round(a * n_all / len(frames))), n_all - n_a))
                    audio = rows.reshape(AUDIO_CHANNELS, n_all, d_a)[:, r0:r0 + n_a].reshape(-1, d_a).to(self.device)
            x = run((1.0 - den) * up + den * noise(up.shape, seed + 11 + j), audio=audio, audio_noise=an, keyframes=kf or None)
            self._last_canvas = (w, h, n)
            token = self._dit_offload() if nf4 else None
            try:
                imgs = self.decode_clip_frames(x.float().cpu())
            finally:
                if token is not None:
                    self._dit_restore(token)
                    self._last_state = None
                    self.apply_state(state)
            out = (out[:a + 1] + imgs[1:]) if out else imgs
        if pv:
            a, n = plan[0]
            wav = clip.get("wav")
            if wav is not None:                # the sound of those frames
                per = wav.shape[1] / float(len(frames))
                wav = wav[:, int(round(a * per)):int(round((a + n) * per))]
            return result(out, wav=wav, before=frames[a:a + n])
        return result(out)

    def upscale_room(self):
        """[positions, guide frames] for the fold's section hint: the largest section Upscale fits on this card, in
        latent positions (frames x width/16 x height/16), from the memory planned at load, and the latent frames
        the guide rows take from it (the 4-bit base: 2). None unplanned."""
        from fizgig.minimax import upscale as _up
        plan, free = getattr(self, "base_plan", None), getattr(self, "_plan_free", None)
        if not plan or not free:
            return None
        return [_up.room_positions_nf4(free), 2] if plan[0] == "nf4" else [_up.room_positions(free), 0]

    def _clip_regimes(self):
        from fizgig.families.minimax import MINIMAX
        return {n: (st, tu) for n, st, tu in MINIMAX.clip_regimes}

    def _speed_loaded(self) -> bool:
        return self._turbo_net is not None

    def _plain_steps(self) -> int:
        return self._steps

    def _clip_base_state(self):
        from fizgig.repair_studio.state import SliderState
        return SliderState.default_h3()

    @staticmethod
    def block_label(bid: str) -> str:
        return "Refiner " + bid.split("_")[2] if bid.startswith("h3_rf_") else "Block " + bid.split("_")[1]

    def _int8_tag(self) -> bool:
        """What a clip dict records as its attention: the studio asked for int8 AND the
        kernel is really there. One helper for every dict builder (render_clip's fresh and
        cached paths, clip_from_cache) — v5.3.0 shipped a name that only one of them had
        imported, and every library peek / history view died on it (Peter, 5 Sep)."""
        try:
            from fizgig.minimax.model import int8_kernel_available
            return bool(getattr(self, "int8_attention", False)) and int8_kernel_available()
        except Exception:
            return False

    def render_refmod(self, *, seed: int, prompt: str, width: int, height: int, frames: int = 1,
                      regime: str = "confirm", ref_latents=None, ref_schedule=None,
                      with_audio: bool = True, early_step: int = 0, on_early=None,
                      steps=None, turbo_strength=None, ref_images=None, ref_items=None,
                      no_lora: bool = False) -> dict:
        """The RefMod Toolkit's render: the base model - with its LoRA when one is loaded (a ReFLoRA's weights; no_lora
        leaves it out) at default sliders - and bare reference
        latents as condition rows, decoded to the same clip dict render_clip returns
        ({"latent", "audio_rows", "frames", "wav", "middle", "regime", "steps",
        "turbo_strength", "frames_n"}). frames=1 is a still (no sound). No render cache —
        a RefMod setup has no slider signature."""
        from fizgig.repair_studio.state import SliderState
        state = SliderState.default_h3()
        state.seed, state.prompt = int(seed), prompt
        state.preview_width, state.preview_height = int(width), int(height)
        st, strength = self.regime_params(regime, steps, turbo_strength)
        frames = max(1, int(frames))

        def _on_denoised(step, n, x0):
            if on_early is None or step != int(early_step):
                return
            on_early(self.early_frame_image(x0), step, n)

        lat, aud = self.render_latent(state, seed=int(seed), prompt=prompt, width=width,
                                      height=height, frames=frames, steps=st,
                                      turbo_strength=strength,
                                      on_denoised=_on_denoised if early_step > 0 else None,
                                      ref_latents=ref_latents, ref_schedule=ref_schedule,
                                      ref_images=ref_images, ref_items=ref_items, no_lora=no_lora)
        imgs = self.decode_clip_frames(lat)
        wav = self.decode_audio(aud) if (with_audio and frames > 1) else None
        return {"latent": lat, "audio_rows": aud, "frames": imgs, "wav": wav,
                "middle": imgs[len(imgs) // 2], "regime": regime, "steps": st,
                "turbo_strength": strength, "frames_n": frames, "cached": False,
                "sig": "refmod", "int8_attention": self._int8_tag()}

    @torch.no_grad()
    def early_frame_image(self, latent) -> Optional[Image.Image]:
        """Show early's mid-render look (after pass 2), or None when the card can't take it. The decode happens while
        the render's own memory is still in use, and the decoder's weights are 4.5 GB: on a 32 GB card a 25 GB render
        plus the desktop plus those weights filled it, and Windows' driver then spilled the model to system RAM - the
        rest of the render crawled at "pass 2 of 6" (7 Nov 2026). So: only when the whole card (other apps counted)
        has the room, and the decoder goes back off the card straight after, the render still running.
        First choice is taeh3 (22.7 MB, 11x faster, fizgig/minimax/taeh3.py): until it's downloaded - or if it fails -
        the full decoder below is the fallback."""
        tae = getattr(self, "_taeh3", None)
        if tae is None:
            try:
                from fizgig.minimax import taeh3
                tae = self._taeh3 = taeh3.load(self.device)       # None until downloaded (a background fetch starts)
            except Exception:
                logger.exception("[h3-workbench] taeh3 didn't load - Show early uses the full decoder")
                tae = None
        if tae is not None:
            try:
                from fizgig.minimax import taeh3
                return taeh3.middle_frame(tae, latent)
            except Exception:
                logger.exception("[h3-workbench] taeh3 decode failed - Show early uses the full decoder")
        dec = self._ensure_decoder()
        on_card = next(dec.parameters()).device.type == "cuda"
        need = (0.0 if on_card else sum(p.numel() * p.element_size() for p in dec.parameters()) / 2**30) + 1.0
        try:
            from fizgig.utils.device import card_free_vram_gb
            free = card_free_vram_gb(torch.device(self.device).index or 0) if torch.cuda.is_available() else None
        except Exception:
            free = None
        if free is not None and free < need + 1.5:
            logger.info("[h3-workbench] Show early skipped: %.1f GB free on the card, its decode needs ~%.1f GB "
                        "(the clip renders on)", free, need)
            self.early_skipped_gb = need
            return None
        try:
            dec = dec.to(self.device)
            px = dec.decode_middle_frame(latent.to(self.device).float())[0]
            arr = (px.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        finally:
            self.decoder = dec.to("cpu")              # never resident mid-render: the rest of the render needs it
            self._decoder_resident = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return Image.fromarray(arr)

    def decode_middle_frame_image(self, latent) -> Image.Image:
        """One PIL frame (the clip's middle) from a latent — the early-look decode."""
        dec = self._ensure_decoder().to(self.device)
        try:
            px = dec.decode_middle_frame(latent.to(self.device).float())[0]
            arr = (px.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        finally:
            self._decoder_after_use(dec)
        return Image.fromarray(arr)

    def generate_baseline(self, state) -> Image.Image:
        """Baseline = primary at default 1.0 / all enabled, donor off. Cached on
        (primary_path, seed, prompt, w, h) — slider tweaks don't invalidate it."""
        from fizgig.repair_studio.state import SliderState
        key = (self.primary_path, state.seed, state.prompt,
               state.preview_width, state.preview_height,
               round(float(getattr(state, "primary_scale", 1.0)), 4),
               round(float(getattr(state, "donor_scale", 1.0)), 4))
        if self._baseline_cache_key == key and self._baseline_cache_image is not None:
            return self._baseline_cache_image
        base = SliderState.default_h3()
        base.seed = state.seed
        base.prompt = state.prompt
        base.preview_width = state.preview_width
        base.preview_height = state.preview_height
        # The baseline is the LoRA at its LOAD strength with every slider at 1.0.
        base.primary_scale = float(getattr(state, "primary_scale", 1.0))
        base.donor_scale = 0.0              # the primary alone: a loaded donor stays out of the baseline
        for bs in base.blocks.values():
            bs.donor_enabled = False
        img = self.generate_preview(base)
        self._baseline_cache_key = key
        self._baseline_cache_image = img
        return img

    # ----- prompt travel (Royale) --------------------------------------------
    def encode_travel_prompts(self, prompts):
        """Encode waypoint prompts in one TE cycle. Returns ([(emb, None), ...], None) to match
        the other engines' (waypoints, negative) shape."""
        from fizgig.minimax.sampling import encode_sample_prompts
        embs = encode_sample_prompts(self.te_path, list(prompts), device=self.device)
        self._prompt_cache_key = None      # the TE was cycled; session cache is stale
        self._prompt_cache = None
        return [(e.cpu(), None) for e in embs], None

    @staticmethod
    def interp_waypoints(vecs, t, mode="lerp"):
        """Piecewise lerp across ordered (emb, None) waypoints — H3 embeds are unpadded and can
        differ in L, so segments interpolate over the shorter length and keep the tail of the
        LONGER end (tokens fade in/out at segment boundaries rather than truncating hard)."""
        if len(vecs) == 1:
            return vecs[0]
        t = min(max(float(t), 0.0), 1.0)
        segs = len(vecs) - 1
        pos = t * segs
        i = min(int(pos), segs - 1)
        local = pos - i
        a, b = vecs[i][0].float(), vecs[i + 1][0].float()
        L = min(a.shape[1], b.shape[1])
        blended = torch.lerp(a[:, :L], b[:, :L], local)
        tail_src = a if a.shape[1] > b.shape[1] else b
        if tail_src.shape[1] > L:
            w = (1.0 - local) if tail_src is a else local
            blended = torch.cat([blended, tail_src[:, L:].float() * w], dim=1)
        return blended.to(vecs[i][0].dtype), None

    # ----- caches / shims ----------------------------------------------------
    def _invalidate_baseline_cache(self) -> None:
        self._baseline_cache_key = None
        self._baseline_cache_image = None
        self._baseline_clip_key = None
        self._baseline_clip = None
        self._nolora_clip_key = None
        self._nolora_clip = None

    def _invalidate_activation_cache(self) -> None:
        self._act_cache = None
        self._act_cache_key = None
        self._act_cache_state = None
        self._act_cache_device = None

    # VRAM the pass-1 cache must leave free beside itself for the render's own working set
    # — which grows with the cache (both scale with tokens): 3 GB plus half the cache.
    # Measured 4 Sep at 768×768×56 with 8.4 GB free: a 5.1 GB cache + the render did NOT
    # fit (needed ~3 GB of working set + fragmentation on top), so that size parks on the
    # CPU on a 32 GB card; the 22-frame dial (0.9 GB) stays on the GPU.
    _RESUME_HEADROOM_GB = 4.0
    _RESUME_HEADROOM_FRAC = 0.5
    # Never on the GPU above this: a 56-frame cache (4-5 GB) beside the 21 GB base left a
    # render that "fitted" by the numbers paging through the Windows driver instead of
    # failing — All off at 768×640×56 took 4½ minutes (Peter, 4 Sep). The 22-frame caches
    # (≤ 2.3 GB) are the ones the resume pays off on anyway; the CPU nets the same saving.
    _RESUME_GPU_MAX_GB = 2.5

    def resume_cache_gb(self, width, height, frames) -> float:
        """Size of one pass-1 cache for this canvas / length: every main block's input row
        block, [tokens, hidden] bf16. 512×416×22 ≈ 0.9 GB; 768×640×22 ≈ 1.9 GB;
        768×768×22 ≈ 2.3 GB; 768×768×56 ≈ 5.1 GB."""
        from fizgig.minimax.model import (latent_frames_for_pixels, audio_latents_for_frames,
                                          AUDIO_CHANNELS)
        cfg = self.dit.config
        lt = latent_frames_for_pixels(int(frames), exact=True)
        toks = (lt * (int(height) // 16 // 2) * (int(width) // 16 // 2)
                + audio_latents_for_frames(int(frames)) * AUDIO_CHANNELS + 256)
        return len(self.dit.blocks) * toks * int(cfg.hidden_size) * 2 / float(2 ** 30)

    # The 4.5 GB fp16 video decoder: moving it to the card and back costs ~1.1 s per decode
    # (measured 4 Sep), and a Dial render decodes twice (early look + clip) — ~2 s of a
    # 4–6 s render. It stays RESIDENT when the card has the next render's working set free
    # beside it, and is parked on the CPU only when the room is needed.
    _DECODER_GB = 4.5

    def _working_set_gb(self) -> float:
        """The render's own working set at the last canvas (~0.7 × the pass-1 cache size)."""
        try:
            w, h, f = self._last_canvas
            return 0.7 * self.resume_cache_gb(w, h, f)
        except Exception:
            return 2.0

    def _decoder_after_use(self, dec) -> None:
        """After a decode: keep the decoder on the card if the room is there, else park it."""
        free = None
        try:
            from fizgig.utils.device import plannable_free_vram
            if torch.cuda.is_available():
                # The decode's tiled churn leaves gigabytes reserved-but-free, and the
                # driver counts reserved as used: measured on the simulated 24 GB card,
                # 8 GB free with the decoder off the card read as 1.7 with it on. Judge
                # the true allocation.
                torch.cuda.empty_cache()
            free = float(plannable_free_vram())
        except Exception:
            pass
        if free is not None and free >= self._working_set_gb() + 2.0:
            self.decoder = dec                        # resident
            self._decoder_resident = True
            return
        self.decoder = dec.to("cpu")
        self._decoder_resident = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _park_decoder_if_tight(self, width, height, frames) -> None:
        """Before a render: a resident decoder gives way when the card lacks the working set."""
        if not getattr(self, "_decoder_resident", False) or self.decoder is None:
            return
        try:
            from fizgig.utils.device import plannable_free_vram
            if torch.cuda.is_available():
                torch.cuda.empty_cache()          # judge the allocation, not the churn
            free = float(plannable_free_vram())
            need = 0.7 * self.resume_cache_gb(width, height, frames) + 2.0
        except Exception:
            return
        if free >= need:
            return
        logger.info("[h3-workbench] %.1f GB free — parking the decoder for this render", free)
        self.decoder = self.decoder.to("cpu")
        self._decoder_resident = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _evict_gpu_cache_if_tight(self, width, height, frames) -> None:
        """A same-key cache sitting on the GPU is moved to the CPU when the card no longer
        has the render's working set free beside it (~0.7 × the cache size + 1.5 GB) —
        whatever took the room (a parked encoder's residue, another app). Paging is the
        alternative, and it is minutes."""
        entries = self._act_cache
        if not entries or getattr(self, "_act_cache_device", None) != "cuda":
            return
        try:
            from fizgig.utils.device import plannable_free_vram
            free = float(plannable_free_vram())
            est = self.resume_cache_gb(width, height, frames)
        except Exception:
            return
        if free >= 0.7 * est + 1.5:
            return
        logger.info("[h3-workbench] %.1f GB free beside a %.1f GB GPU cache — parking it on "
                    "the CPU for this render", free, est)
        for e in entries.values():
            try:
                e.block_inputs = [(t.to("cpu") if hasattr(t, "to") else t) for t in e.block_inputs]
            except Exception:
                pass
        self._act_cache_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _resume_cache_device(self, width, height, frames, reclaim_gb: float = 0.0) -> str:
        """Where THIS render's pass-1 cache lives: the GPU when it fits beside the model with
        headroom, else the CPU (parked over PCIe — measured to net the same saving at 22
        frames). Decided per render because the cache scales with tokens: the load-time
        "cuda" tier was sized for the 22-frame dial, and a 56-frame Confirm at 768² is
        2.4× that — recording it on the GPU is what ran the 5090 out of VRAM (4 Sep)."""
        try:
            est = self.resume_cache_gb(width, height, frames)
        except Exception:
            return "cpu"
        self.last_resume_cache_gb = est
        if self._cache_device != "cuda":
            return "cpu"
        try:
            from fizgig.utils.device import plannable_free_vram
            free = float(plannable_free_vram()) + float(reclaim_gb or 0.0)
        except Exception:
            return "cpu"
        # Fresh choice: the cache, half again for the render's working set, and the fixed
        # headroom. Staying: a same-key cache already on the GPU has proven the render fits
        # beside it, so only the cache plus the fixed headroom is needed (no flip-flop).
        need = est * (1.0 + self._RESUME_HEADROOM_FRAC) + self._RESUME_HEADROOM_GB
        if reclaim_gb and reclaim_gb > 0:
            need = est + self._RESUME_HEADROOM_GB
        dev = "cuda" if (need <= free and est <= self._RESUME_GPU_MAX_GB) else "cpu"
        if getattr(self, "_last_cache_plan", None) != (round(est, 2), dev):
            self._last_cache_plan = (round(est, 2), dev)
            logger.info("[h3-workbench] pass-1 cache %.2f GB for %dx%d x%d -> %s (%.1f GB free)",
                        est, int(width), int(height), int(frames), dev, free)
        return dev

    def mark_blocks_changed(self, blocks) -> None:
        pass          # the resume point derives from a state diff at render time (race-free)

    @staticmethod
    def _block_index(block_id):
        return int(block_id.split("_")[1]) if str(block_id).startswith("h3blk_") else None

    def _resume_from_diff(self, state):
        """Earliest main-block index whose primary/donor differs from the cached state, or
        None (full recompute) if a refiner block changed (it feeds block 0) or there is no
        cached state. Diffing the FULL state guarantees no edit made during an in-flight
        render is ever missed."""
        if self._act_cache_state is None:
            return None
        changed = state.diff_blocks(self._act_cache_state)
        if not changed:
            return None
        idxs = [self._block_index(b) for b in changed]
        if any(i is None for i in idxs):     # h3_rf_* changed -> full pass
            return None
        return min(idxs)

    # ----- teardown ----------------------------------------------------------
    @_locked
    def reset(self) -> None:
        """Full unload — drop networks (break forward-hook ref cycles), unpatch the Turbo's
        AdaLN forwards, then the DiT + decoder."""
        from fizgig.utils.device import release_module_tensors as _strip
        try:
            _off = getattr(self.dit, "_h2d_offloader", None)
            if _off is not None:
                _off.release()                    # the ring's pinned staging goes with it
        except Exception:
            pass
        for net in (self.primary_network, self.donor_network, self._turbo_net):
            if net is not None:
                try:
                    # Strip the LoRA weights themselves, not just our references: the field
                    # census showed a full turbo network (208 x up/down/alpha = 625 tensors)
                    # surviving reset via externally-held forward closures, its small weights
                    # pinning ~6 GB of allocator segments. Husks can't pin anything.
                    _strip(net)
                    for lora in net.unet_loras:
                        lora.org_forward = None
                    net.unet_loras.clear()
                except Exception:
                    pass
        try:
            from fizgig.minimax.common import turbo_adaln_unpatch
            turbo_adaln_unpatch(self._turbo_adaln)
            turbo_adaln_unpatch([(m, a, b) for _n, m, a, b in
                                 (self._primary_adaln or []) + (self._donor_adaln or [])])
        except Exception:
            pass
        self.primary_network = None
        self.donor_network = None
        self._turbo_net = None
        self._turbo_adaln = []
        self._primary_adaln = []
        try:
            self._te_free()
        except Exception:
            pass
        self._donor_adaln = []
        self._adaln_installed = None
        self._adaln_bid = {}
        self._last_state = None
        # Field leak (19 Aug): the whole DiT survived reset, pinned from outside the engine
        # (~1657 params alive, 20 GB). Dropping our reference isn't enough for a pinned
        # module — strip its storages so the VRAM comes back regardless of the holder.
        from fizgig.utils.device import release_module_tensors
        release_module_tensors(self.dit)
        release_module_tensors(self.decoder)
        release_module_tensors(self.audio_decoder)
        release_module_tensors(self.encoder)
        self.dit = None
        self.decoder = None
        self.audio_decoder = None
        self.encoder = None
        self.pipeline = None
        self.primary_path = None
        self.donor_path = None
        self.primary_block_ids = set()
        self.donor_block_ids = set()
        self.primary_hash = None
        self.donor_hash = None
        self._prompt_cache_key = None
        self._prompt_cache = None
        self._invalidate_baseline_cache()
        self._invalidate_activation_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Field leak (19 Aug): ~21 GB survived a reset with every attribute above nulled —
        # the holder was OUTSIDE the engine. If that happens again, name it in the console.
        from fizgig.utils.device import report_cuda_leak, flush_reserved_vram
        report_cuda_leak("h3-repair-reset")
        # Second field case: allocated 0.01 GB but 6 GB reserved — pinned allocator segments.
        flush_reserved_vram("h3-repair-reset")
