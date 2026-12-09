"""Krea 2 driver for Fizgig's standard layer (families/driver.py).

The original Krea 2 trainer's rules behind the FamilyDriver interface, so the generic cache / train / preview code
trains Krea 2 the way src/fizgig/krea2/trainer.py does:
* latents: Qwen-Image VAE (16 channels, 8x), normalised with its latents_mean / std, (16, h, w)
* conditioning: Qwen3-VL-4B multi-layer hidden stack + validity mask, padded to max_length
  -> {"hidden_states": (seq, layers, dim), "attention_mask": (seq,)}; valid tokens are gathered per forward
* training: flow matching, x_t = (1 - t) x0 + t noise, target = noise - x0; t logit-normal with the resolution-
  dependent shift exp(mu), mu linear in the image-token count (0.5 at 256 to 1.15 at 6400); unweighted MSE
* sampling: Euler on the same schedule (sampling.timesteps), mu pinned at 1.15 for the turbo previews
* LoRA: every Linear in the DiT (264: the 28 blocks, the text-fusion stack, the input / timestep / output layers);
  quantisation (INT8 / NF4) covers the blocks' Linears only, as the original's fp8 / int8 / NF4 paths
"""
import logging
import re

import numpy as np

import torch
import torch.nn.functional as F

from fizgig.families.driver import Block, BlockGroup, FamilyDriver, picture_losses, prior_base, weighted_loss, with_prior
from fizgig.krea2.generation_attention import configured_generation

DTYPE = torch.bfloat16
_BLOCK_MODULES = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")
_IO = ("first", "tmlp.0", "tmlp.2", "txtmlp.1", "txtmlp.3", "tproj.1", "last.linear")


def _mu(num_img_tokens):
    """musubi's get_lin_function through (256, 0.5) and (6400, 1.15): the flow shift's log for this token count."""
    m = (1.15 - 0.5) / (6400 - 256)
    return m * num_img_tokens + (0.5 - m * 256)


class _HostTensorCache:
    """Reusable host buffer pool (pinned when available) for stashing per-block boundary activations."""

    def __init__(self):
        self._bufs = {}
        self._pin_ok = True

    def stash(self, key, t: torch.Tensor):
        t = t.contiguous()
        n = t.numel()
        buf = self._bufs.get(key)
        if buf is None or buf.dtype != t.dtype or buf.numel() < n:
            if self._pin_ok and t.is_cuda:
                try:
                    buf = torch.empty(n, dtype=t.dtype, device="cpu", pin_memory=True)
                except RuntimeError:
                    self._pin_ok = False
                    buf = torch.empty(n, dtype=t.dtype, device="cpu")
            else:
                buf = torch.empty(n, dtype=t.dtype, device="cpu")
            self._bufs[key] = buf
        view = buf[:n].view(t.shape)
        view.copy_(t.detach(), non_blocking=True)
        return view

    def clear(self):
        self._bufs.clear()


class Krea2Driver(FamilyDriver):

    # INT8 scales computed in bf16, exactly as the original trainer's apply_int8_training quantises Krea 2 - so a
    # driver run starts from the same INT8 weights as a Krea 2 run.
    int8_fp32_scales = False

    def ft_spec(self, dit):
        # the original's component windows (balanced: attention ~30% of a block, the MLP split in its three
        # matrices), text fusion trained throughout, and its measured NF4-trunk planner calibration
        from fizgig.families.ft import FTSpec
        return FTSpec(blocks="blocks", components=("attn", "mlp.gate", "mlp.up", "mlp.down"),
                      always_on=("txtfusion",), overhead_gb=9.5, trunk_gb_per_block=0.217,
                      stream_base_gb=3.2,      # measured 30 Sep: 2.7 GB worst window (12 GB card) + 0.5 slack
                      calib_mp=0.25, act_gb_per_mp=3.2)   # 0.25 -> 0.98 MP measured +2.2 GB (3.0 GB/MP)

    def enable_native_gqa(self, dit, enabled: bool = True):
        from fizgig.krea2 import attention as _attn
        _attn.NATIVE_GQA = bool(enabled)

    def compile_targets(self, dit):
        return dit.blocks

    def compile_blocks(self, dit, boundary="inside", blocks_to_swap=0):
        """The shared compile, then the attention stops trimming to each sequence's own length (it would recompile
        every block for every new length; krea2/attention.py COMPILED_BLOCKS). Under LoRAStreamOffloader (send-only
        swap), base weights stay in fixed GPU ring slots, so compiling with checkpoint outside is safe."""
        from fizgig.krea2.offloading import LoRAStreamOffloader
        stream_swap = blocks_to_swap > 0 and isinstance(getattr(dit, "offloader", None), LoRAStreamOffloader)
        super().compile_blocks(dit, boundary=("outside" if stream_swap else boundary),
                               blocks_to_swap=blocks_to_swap, allow_stream_swap=stream_swap)
        import torch
        from fizgig.krea2 import attention as _attn
        if any(isinstance(b, torch._dynamo.eval_frame.OptimizedModule)
               or isinstance(getattr(b, "block", None), torch._dynamo.eval_frame.OptimizedModule)
               for b in self.compile_targets(dit)):
            _attn.COMPILED_BLOCKS = True

    def compile_plan(self, mode, total_steps, precision, blocks_to_swap, mp=0.25):
        """Krea 2's own measured rule (utils/capabilities: should_compile / compile_boundary) - its compiled-memory
        figures place the checkpoint inside the graph where it fits and outside where it does not."""
        from fizgig.utils.capabilities import compile_boundary, should_compile
        q4, q8 = precision == "nf4", ("int8" if precision == "int8" else "")
        if mode == "auto":
            return should_compile(total_steps, q4, q8, blocks_to_swap, mp=mp)
        if mode == "outside":
            return "outside", ""
        b = compile_boundary(q4, q8, mp=mp)
        return b, ("on: inside-the-graph won't fit at this token load - compiling with the checkpoint OUTSIDE the "
                   "region instead." if b == "outside" else "")

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path, device):
        from fizgig.krea2.utils import load_krea2_dit
        mapped = getattr(self, "_file_backed_inference", False) and torch.device(device).type == "cpu"
        dit = load_krea2_dit(path, device=device, dtype=DTYPE, fp8_scaled=False, loading_device=device,
                             mmap_cpu=mapped)
        dit.eval().requires_grad_(False)
        if mapped:
            weights = {m.weight: m.weight.detach() for m in dit.modules() if isinstance(m, torch.nn.Linear)}
            if any(hasattr(w.untyped_storage(), "_fizgig_mmap") for w in weights.values()):
                dit._cpu_weight_masters = weights
        return dit

    def stream_dit(self, path):
        """For a short-RAM load (families/quant.py _stream_load): the model on meta, the open file and the dtype
        load_dit reads it at. None for a pre-quantised fp8 file, which load_dit keeps fp8. An int8 / older fp8
        ComfyUI build is decoded a tensor at a time as it is read."""
        from fizgig.krea2.model import SingleStreamDiT
        from fizgig.krea2.utils import ComfyDecodeReader, dit_layout, single_mmdit_large_wide
        from fizgig.utils.safetensors import warm_file_cache
        if dit_layout(path) == "fp8":
            return None
        warm_file_cache(path)
        with torch.device("meta"):
            dit = SingleStreamDiT(single_mmdit_large_wide, attn_mode="torch", split_attn=False)
        return dit, ComfyDecodeReader(path, dit.state_dict().keys()), DTYPE

    def dit_gb(self, path):
        """An int8 / older fp8 ComfyUI build is decoded to bf16 at load: about twice its file."""
        from fizgig.krea2.utils import dit_layout
        size = super().dit_gb(path)
        return size * 2 if dit_layout(path) == "decode" else size

    send_only_block_swap = True

    def max_blocks_to_swap(self, dit=None):
        return (len(dit.blocks) if dit is not None else self.description.n_blocks) - 2

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True, send_only=False, ring_size=2, use_pinned_memory=None, fast_lora_stream=None, h2d_only=None):
        from fizgig.krea2.offloading import BlockSwapConfig
        from fizgig.families.quant import pin_swap_ok
        # LoRAStreamOffloader requires frozen base weights: enable H2D-only streaming with double-buffered ring when opted in
        is_frozen = not any(p.requires_grad for p in dit.parameters())
        if h2d_only is not None:
            use_h2d = bool(h2d_only and is_frozen)
        elif fast_lora_stream is not None:
            use_h2d = bool(fast_lora_stream and is_frozen)
        else:
            use_h2d = bool(send_only and is_frozen)
        cpu_weights = getattr(dit, "_cpu_weight_masters", None) if not supports_backward else None
        gb = sum(p.numel() * p.element_size() for b in dit.blocks[len(dit.blocks) - num_blocks:]
                 for p in (*b.parameters(), *b.buffers())) / 1e9
        pinned = (cpu_weights is None and pin_swap_ok(gb)) if use_pinned_memory is None else bool(use_pinned_memory)
        if cpu_weights is None:
            logging.getLogger(__name__).info(
                "[block swap] %d blocks (%.1f GB) %s", num_blocks, gb,
                "in pinned RAM" if pinned else "in ordinary RAM")
        dit.enable_block_swap(
            num_blocks,
            BlockSwapConfig(
                torch.device(device),
                supports_backward=supports_backward,
                h2d_only=use_h2d,
                ring_size=ring_size,
                use_pinned_memory=pinned,
                cpu_weights=cpu_weights,
            ),
        )
        dit.move_to_device_except_swap_blocks(torch.device(device))
        dit.switch_block_swap_for_training()

    def block_swap_mode(self, dit, inference):
        if inference:
            dit.switch_block_swap_for_inference()
        else:
            dit.switch_block_swap_for_training()

    def load_vae(self, path, device):
        from fizgig.krea2.vae_loader import load_vae
        vae = load_vae(path, input_channels=3, device=device, disable_mmap=True)
        return vae.to(device)

    def load_text_encoder(self, path, device):
        from fizgig.krea2.utils import load_krea2_text_encoder
        return load_krea2_text_encoder(path, dtype=DTYPE, device=device)

    def unload_text_encoder(self, te):
        # Its weights go to the meta device: the VRAM is freed even while a caller still holds the module, and nothing
        # is copied out first. The old move to CPU copied the whole encoder into RAM just before it was dropped -
        # 5.4 GB more peak RAM and 2.4 s per prompt in Studio (#380, measured by @xGnome on an RX 9070 XT). Every
        # caller discards it after this.
        if not getattr(self, "_file_backed_inference", False):
            try:
                te.to("meta")
            except Exception:
                try:
                    te.to("cpu")
                except Exception:
                    pass
        del te
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def enable_gradient_checkpointing(self, dit, on=True):
        if on:
            dit.enable_gradient_checkpointing()
        else:
            dit.disable_gradient_checkpointing()

    # ---- encoding (the original's caching.py, per item) -----------------------------------------
    @torch.no_grad()
    def encode_images(self, vae, images):
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(a[..., :3])) for a in images])
        x = x.permute(0, 3, 1, 2).unsqueeze(2) / 127.5 - 1.0                      # (B, C, 1, H, W)
        z = vae.encode_pixels_to_latents(x.to(vae.device, dtype=vae.dtype))
        return [(zi.squeeze(1) if zi.dim() == 4 else zi).cpu() for zi in z]

    @torch.no_grad()
    def encode_text(self, te, captions):
        """One caption per forward, as the original cache script: a batched forward rounds a bf16 step or two
        differently, so a caption's conditioning would depend on which captions shared its batch."""
        out = []
        for cap in captions:
            hiddens, mask = te([cap])                                            # (1, seq, L, D), (1, seq)
            out.append({"hidden_states": hiddens[0].cpu(), "attention_mask": mask[0].cpu().to(torch.bool)})
        return out

    def encode_text_with_image(self, te, captions, image, megapixels=1.0):
        """The original's preview reference: the image through Qwen3-VL's vision path (1 MP for training previews;
        the workbench passes its MP setting), one caption per forward."""
        out = []
        for cap in captions:
            hiddens, mask = te([cap], images=[[image]], vision_megapixels=float(megapixels))
            out.append({"hidden_states": hiddens[0].cpu(), "attention_mask": mask[0].cpu().to(torch.bool)})
        return out

    # ---- training -------------------------------------------------------------------------------
    @staticmethod
    def _sample_t(num_img_tokens, generator, min_t=0.0, max_t=1.0):
        """sample_krea2_timesteps: logit-normal base, shift exp(mu), rescaled INTO the window (never clamped)."""
        shift = float(np.exp(_mu(num_img_tokens)))
        t = torch.randn(1, generator=generator).sigmoid()
        t = (t * shift) / (1.0 + (shift - 1.0) * t)
        if min_t > 0.0 or max_t < 1.0:
            lo, hi = max(0.0, float(min_t)), min(1.0, float(max_t))
            t = lo + t * max(hi - lo, 1e-6)
        return t

    @staticmethod
    def _text(cond, device):
        from fizgig.krea2.sampling import gather_valid_text
        h, m = cond["hidden_states"], cond["attention_mask"]
        if h.dim() == 3:                      # one caption as encoded (previews); training batches carry a batch dim
            h, m = h[None], m[None]
        return gather_valid_text(h.to(device=device, dtype=DTYPE), m.to(device).bool())

    def _forward(self, dit, noised, t, cond, keep=None):
        """The DiT's velocity for a noised latent (B, 16, h, w) at t (B,), image tokens only. keep (Background kept,
        one picture): the image-token indices to run - the others are left out of the sequence, each kept token with
        its own position - and the result is those tokens' rows."""
        from fizgig.krea2.sampling import prepare
        device = noised.device
        txt, txtmask = self._text(cond, device)
        img, pos, mask = prepare(noised, txt.shape[1], dit.config.patch, txtmask)
        if keep is not None:
            n = img.shape[1]
            img = img[:, keep]
            pos = torch.cat((pos[:, :n][:, keep], pos[:, n:]), dim=1)
            mask = torch.cat((mask[:, :n][:, keep], mask[:, n:]), dim=1)
        with torch.autocast(device_type=device.type, dtype=DTYPE):
            return dit(img=img, context=txt, t=t.to(DTYPE), pos=pos, mask=mask)

    def loss_at(self, dit, latents, noise, t, cond, *, diff_ref=None, diff_weight=0.0, loss_mask=None, prior=None,
                per=False, keep=None):
        """The training loss for a given latent, noise and t - the original compute_loss's arithmetic, in the same
        dtype order. training_loss draws noise and t; tests call this directly to compare with the original. per:
        each picture's own loss, (B,) (training_loss_batch). keep (Background kept): the image tokens that run; the
        loss is over those, under their own mask weights."""
        from fizgig.krea2.sampling import patchify_block
        patch = dit.config.patch
        latent = latents.to(dtype=DTYPE)
        noise = noise.to(device=latent.device, dtype=DTYPE)
        t = t.to(latent.device)
        t_ = t.view(-1, 1, 1, 1).to(DTYPE)
        noised = (1.0 - t_) * latent + t_ * noise
        target, _, _ = patchify_block(noise - latent, patch)
        if keep is not None:
            target = target[:, keep]
        base = prior_base(prior, loss_mask, lambda: self._forward(dit, noised, t, cond, keep))
        pred = self._forward(dit, noised, t, cond, keep)
        w = None
        if diff_ref is not None and diff_weight > 0.0:
            d, _, _ = patchify_block((latent - diff_ref.to(device=latent.device, dtype=DTYPE)).abs(), patch)
            d = d.float().mean(dim=-1)
            dm = d.mean(dim=1, keepdim=True)
            r = (d / dm.clamp_min(1e-8)).clamp(max=8.0)
            w = (1.0 - float(diff_weight)) + float(diff_weight) * r
            w = w / w.mean(dim=1, keepdim=True).clamp_min(1e-8)
            w = torch.where(dm > 1e-6, w, torch.ones_like(w))      # identical pair: uniform, never all-zero
        mw = None
        if loss_mask is not None:                                  # a token's weight: its patch's average
            mw = patchify_block(loss_mask.to(latent.device).float(), patch)[0].mean(dim=-1)
            if keep is not None:
                mw = mw[:, keep]
        if per:
            return picture_losses((pred.float() - target.float()).pow(2).mean(dim=-1), w, mw)
        if w is None and mw is None:
            return F.mse_loss(pred.float(), target.float())
        loss = weighted_loss((pred.float() - target.float()).pow(2).mean(dim=-1), w, mw)
        if base is not None:
            loss = with_prior(loss, prior, base, (pred.float() - base).pow(2).mean(dim=-1), mw, w)
        return loss

    def training_loss(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, refs=None, diff_ref=None,
                      diff_weight=0.0, loss_mask=None, prior=None):
        if refs:
            raise RuntimeError("Krea 2 has no edit training (its DiT takes no reference latents)")
        patch = dit.config.patch
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        noise = torch.randn(latents.shape, generator=generator)
        t = self._sample_t(n_tokens, generator, min_t, max_t)
        keep = None
        from fizgig.families import thinning
        frac = thinning.wanted(self, loss_mask, refs, diff_ref, latents.shape[0])
        if frac is not None:                                       # Background kept: part of the background left out
            text_len = int(cond["attention_mask"].bool().sum())
            keep = thinning.kept_tokens(self, logging.getLogger(__name__), loss_mask.float().to(latents.device), patch,
                                        text_len, generator, frac)
        loss = self.loss_at(dit, latents, noise, t, cond, diff_ref=diff_ref, diff_weight=diff_weight,
                            loss_mask=loss_mask, prior=prior, keep=keep)
        return loss, {"t": float(t.mean())}

    def training_loss_outer_accum(self, dit, items, *, device, generator, min_t=0.0, max_t=1.0, accum=1):
        """Outer-loop over DiT blocks, inner-loop over accumulated micro-batches (plus Masked Prior base passes).
        Each swapped block is loaded onto GPU once per group of micro-batches in forward and once in backward,
        stashing only the lightweight inter-block boundary activations in host RAM."""
        if not items:
            return []
        from fizgig.families import thinning
        from fizgig.krea2.sampling import patchify_block, prepare

        patch = dit.config.patch
        k_items = len(items)
        cache = getattr(dit, "_outer_host_cache", None)
        if cache is None:
            cache = _HostTensorCache()
            dit._outer_host_cache = cache

        states = []
        for it in items:
            lat = it["latents"].to(device=device, dtype=DTYPE)
            cond_src = it["cond"]
            lm = it.get("loss_mask")
            prior = it.get("prior")
            n_tokens = (lat.shape[-2] // patch) * (lat.shape[-1] // patch)
            noise = torch.randn(lat.shape, generator=generator).to(device=device, dtype=DTYPE)
            t = self._sample_t(n_tokens, generator, min_t, max_t).to(device)
            keep = None
            frac = thinning.wanted(self, lm, None, 0.0, lat.shape[0])
            if frac is not None:
                text_len = int(cond_src["attention_mask"].bool().sum())
                keep = thinning.kept_tokens(self, logging.getLogger(__name__), lm.float().to(device), patch,
                                            text_len, generator, frac)
            t_ = t.view(-1, 1, 1, 1).to(DTYPE)
            noised = (1.0 - t_) * lat + t_ * noise
            target, _, _ = patchify_block(noise - lat, patch)
            if keep is not None:
                target = target[:, keep]
            mw = None
            if lm is not None:
                mw = patchify_block(lm.to(device).float(), patch)[0].mean(dim=-1)
                if keep is not None:
                    mw = mw[:, keep]
            states.append({
                "noised": noised, "t": t, "cond": cond_src, "keep": keep,
                "target": target, "mw": mw, "prior": prior, "weight": float(it["loss_weight"]),
            })

        def _pre_for(st):
            txt, txtmask = self._text(st["cond"], device)
            img, pos, mask = prepare(st["noised"], txt.shape[1], patch, txtmask)
            keep = st["keep"]
            if keep is not None:
                n = img.shape[1]
                img = img[:, keep]
                pos = torch.cat((pos[:, :n][:, keep], pos[:, n:]), dim=1)
                mask = torch.cat((mask[:, :n][:, keep], mask[:, n:]), dim=1)
            with torch.autocast(device_type=device.type, dtype=DTYPE):
                return dit.forward_pre_blocks(img, txt, st["t"].to(DTYPE), pos, mask)

        # Stage 1 (no_grad): frontend for training stream (and prior base stream if enabled)
        h_cur, t_embs, tvecs, freqs_l, aps, imglens = [], [], [], [], [], []
        prior_h, prior_t_embs, prior_tvecs, prior_freqs, prior_aps, prior_imglens = [], [], [], [], [], []
        prior_obj = next((st["prior"] for st in states if st["prior"] is not None and st["mw"] is not None), None)
        with torch.no_grad():
            for st in states:
                c, te, tv, fr, ap, il, _ = _pre_for(st)
                h_cur.append(c); t_embs.append(te); tvecs.append(tv)
                freqs_l.append(fr); aps.append(ap); imglens.append(il)
            if prior_obj is not None:
                try:
                    prior_obj.net.set_trainable_multiplier(0.0)
                    for st in states:
                        if st["prior"] is not None and st["mw"] is not None:
                            c, te, tv, fr, ap, il, _ = _pre_for(st)
                            prior_h.append(c); prior_t_embs.append(te); prior_tvecs.append(tv)
                            prior_freqs.append(fr); prior_aps.append(ap); prior_imglens.append(il)
                        else:
                            prior_h.append(None); prior_t_embs.append(None); prior_tvecs.append(None)
                            prior_freqs.append(None); prior_aps.append(None); prior_imglens.append(None)
                finally:
                    prior_obj.net.set_trainable_multiplier(1.0)

        # Stage 2 (no_grad): outer loop over blocks, stashing block-input boundary activations
        nblocks = len(dit.blocks)
        offloader = dit.offloader if getattr(dit, "blocks_to_swap", 0) else None
        stashed = [[None] * k_items for _ in range(nblocks)]
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=DTYPE):
            for index, block in enumerate(dit.blocks):
                if offloader is not None:
                    offloader.wait_for_block(index)
                for m in range(k_items):
                    stashed[index][m] = cache.stash((index, m), h_cur[m])
                    h_cur[m] = block(h_cur[m], tvecs[m], freqs_l[m], aps[m])
                if prior_obj is not None:
                    try:
                        prior_obj.net.set_trainable_multiplier(0.0)
                        for m in range(k_items):
                            if prior_h[m] is not None:
                                prior_h[m] = block(prior_h[m], prior_tvecs[m], prior_freqs[m], prior_aps[m])
                    finally:
                        prior_obj.net.set_trainable_multiplier(1.0)
                if offloader is not None:
                    offloader.submit_move_blocks_forward(dit.blocks, index)

        # Stage 3 (enable_grad): output layer + loss backward per micro-batch
        grad_h, grad_temb_last, grad_tvec_accum, results = [], [], [], []
        for m, st in enumerate(states):
            base = None
            if st["prior"] is not None and st["mw"] is not None and prior_h[m] is not None:
                try:
                    st["prior"].net.set_trainable_multiplier(0.0)
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=DTYPE):
                        bp = dit.last(prior_h[m], prior_t_embs[m])[:, :prior_imglens[m], :]
                    base = bp.detach().float()
                finally:
                    st["prior"].net.set_trainable_multiplier(1.0)
                prior_h[m] = None

            h_top = h_cur[m].detach().requires_grad_(True)
            t_emb_leaf = t_embs[m].detach().requires_grad_(True)
            h_cur[m] = None
            with torch.autocast(device_type=device.type, dtype=DTYPE):
                pred = dit.last(h_top, t_emb_leaf)[:, :imglens[m], :]
            mw = st["mw"]
            if mw is None:
                loss = F.mse_loss(pred.float(), st["target"].float())
            else:
                loss = weighted_loss((pred.float() - st["target"].float()).pow(2).mean(dim=-1), None, mw)
                if base is not None:
                    loss = with_prior(loss, st["prior"], base,
                                      (pred.float() - base).pow(2).mean(dim=-1), mw, None)
            (loss * st["weight"] if st["weight"] != 1.0 else loss).backward()
            grad_h.append(h_top.grad)
            grad_temb_last.append(t_emb_leaf.grad)
            grad_tvec_accum.append(torch.zeros_like(tvecs[m]))
            results.append((loss.detach().float(), {"t": float(st["t"].mean())}))

        # Stage 4 (enable_grad): reverse outer loop over blocks, accumulating LoRA grads in place
        if offloader is not None:
            offloader._manual_backward = True
            offloader._wait_ctx = "bwd"
        try:
            for index in range(nblocks - 1, -1, -1):
                block = dit.blocks[index]
                raw_block = block.block if getattr(block, "_handles_checkpointing", False) and hasattr(block, "block") else block
                if offloader is not None:
                    offloader.wait_for_block(index)
                for m in range(k_items):
                    h_leaf = stashed[index][m].to(device=device, non_blocking=True).detach().requires_grad_(True)
                    stashed[index][m] = None
                    tvec_leaf = tvecs[m].detach().requires_grad_(True)
                    with torch.autocast(device_type=device.type, dtype=DTYPE):
                        out = raw_block(h_leaf, tvec_leaf, freqs_l[m], aps[m])
                    torch.autograd.backward(out, grad_h[m])
                    grad_h[m] = h_leaf.grad
                    if tvec_leaf.grad is not None:
                        grad_tvec_accum[m].add_(tvec_leaf.grad)
                if offloader is not None:
                    offloader.submit_move_blocks_backward(index)
        finally:
            if offloader is not None:
                offloader._manual_backward = False
                offloader._wait_ctx = "fwd"

        # Stage 5 (enable_grad): frontend backward (first, tmlp, tproj, txtfusion, txtmlp)
        for m, st in enumerate(states):
            combined, te, tv, _, _, _, _ = _pre_for(st)
            tensors, grads = [], []
            for t_out, g_out in ((combined, grad_h[m]), (tv, grad_tvec_accum[m]), (te, grad_temb_last[m])):
                if g_out is not None and t_out.requires_grad:
                    tensors.append(t_out)
                    grads.append(g_out)
            if tensors:
                torch.autograd.backward(tensors, grads)

        return results

    def training_loss_batch(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, loss_mask=None):
        """Batch Size above 1: each picture's noise and t drawn as training_loss draws them, picture by picture, then
        one loss_at over the batch. Captions stack as encoded (512 tokens + validity mask each); _text gathers each
        one's valid tokens and pads to the batch's longest with a mask, as the shared attention expects."""
        patch = dit.config.patch
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        noises, ts = [], []
        for i in range(latents.shape[0]):
            noises.append(torch.randn(latents[i:i + 1].shape, generator=generator))
            ts.append(self._sample_t(n_tokens, generator, min_t, max_t))
        t = torch.cat(ts)
        per = self.loss_at(dit, latents, torch.cat(noises), t, cond, loss_mask=loss_mask, per=True)
        return per.mean(), {"t": float(t.mean()), "per": per, "ts": [float(v) for v in t]}

    def noise_latents(self, latents, generator, *, min_t=0.0, max_t=1.0):
        patch = 2
        n_tokens = (latents.shape[-2] // patch) * (latents.shape[-1] // patch)
        noise = torch.randn(latents.shape, generator=generator).to(latents.device, DTYPE)
        t = self._sample_t(n_tokens, generator, min_t, max_t).to(latents.device)
        t_ = t.view(-1, 1, 1, 1).to(DTYPE)
        return {"xt": (1.0 - t_) * latents.to(DTYPE) + t_ * noise, "t": t}

    def map_target(self, latents, state):
        """The target in predict()'s layout (training maps): noise - x0, patchified as loss_at does."""
        from fizgig.krea2.sampling import patchify_block
        t = state["t"].float().view(-1, 1, 1, 1).to(latents.device)
        return patchify_block((state["xt"].float() - latents.float()) / t, 2)[0]

    def predict(self, dit, state, cond):
        return self._forward(dit, state["xt"], state["t"], cond)

    def trigger_text(self, tokenizer, caption):
        """The encoder's system + user prefix (dropped: its 34 tokens never reach the DiT), the caption, the suffix
        (krea2/embedder.py: prompt_template_encode_prefix / _suffix)."""
        from fizgig.krea2.caption_text import ENCODE_SYSTEM_DESCRIPTOR
        prefix = "<|im_start|>system\n" + ENCODE_SYSTEM_DESCRIPTOR + "<|im_end|>\n<|im_start|>user\n"
        return prefix + caption + "<|im_end|>\n<|im_start|>assistant\n", prefix

    # ---- sampling (sampling.sample, split at the decode) ----------------------------------------
    @staticmethod
    def _grid(width, height):
        from fizgig.krea2.sampling import roundup
        align = 16                                                      # VAE 8 x patch 2
        return roundup(width, align, "width"), roundup(height, align, "height")

    def pad_conditioning(self, conds):
        """Prompt travel: every Krea 2 prompt is already the encoder's fixed 512 tokens with a validity mask, so the
        shapes match as they are; blending the masks (as weights) fades in the tokens only one prompt has."""
        return [dict(c) for c in conds]

    @torch.no_grad()
    def initial_noise(self, seed, width, height):
        width, height = self._grid(width, height)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        g = torch.Generator(device=dev).manual_seed(int(seed))
        return torch.randn(1, 16, height // 8, width // 8, device=dev, dtype=DTYPE, generator=g).float().cpu()

    @torch.no_grad()
    @configured_generation
    def generate(self, dit, cond, width, height, *, steps, seed, cfg=1.0, neg_cond=None, sigmas=None, options=(),
                 noise=None, on_step=None, refs=None):
        logging.getLogger(__name__).debug("Krea 2 sampling: %dx%d, seed %s, %d steps, attention=%s",
                                        width, height, seed, steps, dit.attn_mode)
        from fizgig.krea2.sampling import prepare, timesteps
        device = next(p for p in dit.parameters() if p.device.type != "meta").device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
        width, height = self._grid(width, height)
        opts = dict(options)
        patch = dit.config.patch
        txt, txtmask = self._text(cond, device)
        guided = cfg > 1.0 and neg_cond is not None
        if guided:
            untxt, untxtmask = self._text(neg_cond, device)
        x0 = (noise if noise is not None else self.initial_noise(seed, width, height)).to(device, DTYPE)
        img, pos, mask = prepare(x0, txt.shape[1], patch, txtmask)
        if guided:
            _, unpos, unmask = prepare(x0, untxt.shape[1], patch, untxtmask)
        x1, x2 = (256 // 16) ** 2, (1280 // 16) ** 2
        ts = list(sigmas) + [0.0] if sigmas is not None and len(sigmas) == steps else \
            timesteps(img.shape[1], steps, x1, x2, mu=opts.get("mu"))
        with torch.autocast(device_type=device.type, dtype=DTYPE):
            for i, (tc, tp) in enumerate(zip(ts[:-1], ts[1:])):
                if on_step is not None:
                    on_step(i, len(ts) - 1)
                t = torch.full((1,), tc, dtype=img.dtype, device=device)
                v = dit(img=img, context=txt, t=t, pos=pos, mask=mask)
                if guided:
                    u = dit(img=img, context=untxt, t=t, pos=unpos, mask=unmask)
                    v = u + cfg * (v - u)
                img = img + (tp - tc) * v
        from einops import rearrange
        return rearrange(img, "b (h w) (c ph pw) -> b c 1 (h ph) (w pw)", ph=patch, pw=patch,
                         h=height // 16, w=width // 16)

    @torch.no_grad()
    def decode(self, vae, latents, width, height):
        from PIL import Image
        dev = next(vae.parameters()).device
        logging.getLogger(__name__).debug("Krea 2 VAE decoding: %dx%d, dtype=%s, tiled=%s",
                                        width, height, next(vae.parameters()).dtype, vae.use_tiling)
        latents = latents.to(dev, torch.bfloat16)
        try:
            try:
                pixels = vae.decode_to_pixels(latents)                             # [0, 1], (B, C, H, W)
            except torch.OutOfMemoryError:
                if vae.use_tiling:
                    raise
                pixels = None
            if pixels is None:
                # Leave the failed forward's traceback before retrying, releasing its activations.
                logging.getLogger(__name__).warning("Krea 2 VAE decode ran out of VRAM; retrying with tiled decoding")
                vae.clear_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                vae.enable_tiling()
                try:
                    pixels = vae.decode_to_pixels(latents)
                finally:
                    vae.disable_tiling()
        finally:
            vae.clear_cache()
        arr = (pixels[0].float().permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        logging.getLogger(__name__).debug("Krea 2 image complete: %dx%d", width, height)
        return Image.fromarray(arr)

    # ---- LoRA and the block map -------------------------------------------------------------------
    def block_map(self, dit=None):
        names = {n for n, _ in dit.named_modules()} if dit is not None else None

        def keep(mods):
            return [m for m in mods if names is None or m in names]
        blocks = [Block(f"block_{i}", f"Block {i}", keep([f"blocks.{i}.{m}" for m in _BLOCK_MODULES]))
                  for i in range(self.description.n_blocks)]
        # the text-fusion stack as the original's four sliders (its layerwise and refiner blocks); its projector
        # rides with the input / output layers
        fusion = [Block(f"txt_{short}_{i}", f"Text fusion {name} {i}",
                        keep([f"txtfusion.{stack}_blocks.{i}.{m}" for m in _BLOCK_MODULES]))
                  for short, name, stack in (("lw", "layerwise", "layerwise"), ("rf", "refiner", "refiner"))
                  for i in range(2)]
        return [BlockGroup("Blocks", blocks),
                BlockGroup("Text fusion", fusion),
                BlockGroup("Input and output", [Block("io", "Input, timestep and output layers",
                                                      keep(list(_IO) + ["txtfusion.projector"]))])]

    # diffusers naming (OneTrainer, AI-Toolkit, diffusers exports) -> Krea 2's own, on flattened names; the same
    # table the original Krea 2 loader used (networks.lora._KREA2_DIFFUSERS_RENAMES, issue #50)
    _ALIASES = ((r"^transformer_blocks_(\d+)_", r"blocks_\1_"), (r"^text_fusion_", "txtfusion_"),
                (r"_attn_to_out_0$", "_attn_wo"), (r"_attn_to_gate$", "_attn_gate"), (r"_attn_to_q$", "_attn_wq"),
                (r"_attn_to_k$", "_attn_wk"), (r"_attn_to_v$", "_attn_wv"), (r"_ff_up$", "_mlp_up"),
                (r"_ff_gate$", "_mlp_gate"), (r"_ff_down$", "_mlp_down"), (r"^img_in$", "first"),
                (r"^final_layer_linear$", "last_linear"), (r"^txt_in_linear_1$", "txtmlp_1"),
                (r"^txt_in_linear_2$", "txtmlp_3"), (r"^time_embed_linear_1$", "tmlp_0"),
                (r"^time_embed_linear_2$", "tmlp_2"), (r"^time_mod_proj$", "tproj_1"))

    def alias_flat(self, flat):
        out = flat
        for pat, new in self._ALIASES:
            out = re.sub(pat, new, out)
        return out if out != flat else None

    def quant_target_names(self, dit):
        """The blocks' Linears only: the text-fusion stack and the I/O layers stay bf16, as in the original."""
        return [m for b in self.block_map(dit)[0].blocks for m in b.modules]
