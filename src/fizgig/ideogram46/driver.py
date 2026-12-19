"""Ideogram 4.6 dev driver for Fizgig's standard layer (families/driver.py).

* conditioning: Qwen3-VL-8B, 13 layers' hidden states concatenated -> {"llm": (L, 53248)} (embedder.py)
* latents: the Flux.2 VAE's mean, packed 2x2 and normalised with Ideogram's fixed table -> (128, H/16, W/16)
* training: flow matching. Fizgig's noise level s: x_s = (1 - s) x0 + s noise; the model's time is 1 - s and it
  predicts x0 - noise. s ~ logit-normal (mean 1, std 1), the official LoRA recipe's, scaled into the Timestep Range
* sampling: the reference's CFG-free Euler (12 steps, its resolution-aware logit-normal schedule); CFG above 1 adds a
  pass with no caption and no references (the official trainer's caption dropout drops both)
* edit: reference pictures go into the DiT's sequence as 4x4-patch latent tokens after the caption; the caption is
  encoded without the assistant turn, as the reference does when a prompt has references
"""
import logging
import os

import numpy as np
import torch

from fizgig.families.driver import (Block, BlockGroup, FamilyDriver, picture_losses, prior_base, weighted_loss,
                                    with_prior)
from fizgig.ideogram46 import sampling as S

logger = logging.getLogger(__name__)

N_BLOCKS = 34
BLOCK_MODULES = ("attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")
# Krea 2's / Fibo 2.0's "Input and output" Studio group: the per-type input projections (picture, references, the
# caption's 53248 features), the timestep embedding and the output layer
IO_MODULES = ("input_proj", "ref_latent_proj", "llm_cond_proj", "t_embedding.mlp_in", "t_embedding.mlp_out",
              "adaln_proj", "final_layer.linear", "final_layer.adaln_modulation")


class Ideogram46Driver(FamilyDriver):

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path, device):
        from fizgig.ideogram46.model import load_ideogram46_dit
        return load_ideogram46_dit(path, device=device, keep_convrot=False).eval().requires_grad_(False)

    def load_planned(self, path, device, precision, blocks_to_swap, supports_backward=True):
        """ComfyUI's int8 ConvRot file: its own int8 weights as stored, or decoded to Fizgig's INT8 when blocks
        stream (the offloader moves plain weights). Any other file: the shared load."""
        from fizgig.ideogram46.model import is_convrot, load_ideogram46_dit
        if not is_convrot(path):
            return None
        swap = min(int(blocks_to_swap or 0), self.max_blocks_to_swap())
        if swap <= 0:
            logger.info(f"[precision] {os.path.basename(path)}: int8 ConvRot, as stored")
            return load_ideogram46_dit(path, device=device).eval().requires_grad_(False), 0
        from fizgig.families import quant
        dit = load_ideogram46_dit(path, device="cpu", keep_convrot=False).eval().requires_grad_(False)
        quant.quantize(dit, self, "int8", device, store_device="cpu")
        self.enable_block_swap(dit, swap, device, supports_backward)
        logger.info(f"[precision] {os.path.basename(path)}: decoded to INT8 with {swap} blocks streamed")
        return dit, swap

    def dit_gb(self, path):
        from fizgig.ideogram46.model import is_convrot
        size = os.path.getsize(path) / 1e9
        return size * 2 if is_convrot(path) else size

    def max_blocks_to_swap(self, dit=None):
        return (len(dit.layers) if dit is not None else N_BLOCKS) - 2

    def enable_block_swap(self, dit, num_blocks, device, supports_backward=True):
        dit.enable_block_swap(num_blocks, device, supports_backward)
        dit.move_to_device_except_swap_blocks(device)

    def block_swap_mode(self, dit, inference):
        if inference:
            dit.switch_block_swap_for_inference()
        else:
            dit.switch_block_swap_for_training()

    def load_vae(self, path, device):
        from fizgig.ideogram46.autoencoder import load_vae
        return load_vae(path, device=device, dtype=torch.bfloat16)      # the reference runs it in bf16

    def load_text_encoder(self, path, device):
        """Text only (no LM head, no vision tower): bf16 when it fits with room to run, else INT8 weights (about
        8 GB), Qwen Image 2.1's loader for the same file; on an 8 GB card INT8 with the embedding table on the CPU."""
        from fizgig.families.quant import free_vram_gb
        from fizgig.ideogram46.embedder import Ideogram46TextEncoder
        free = free_vram_gb()
        # under ~9.5 GB (an 8 GB card): INT8 with the token-embedding table on the CPU (about 7 GB instead of 8.2)
        return Ideogram46TextEncoder(path, device=device, int8=free < 19.5, embed_on_cpu=free < 9.5)

    supports_references = True

    def load_reference_text_encoder(self, path, device):
        return self.load_text_encoder(path, device)      # references never reach the text encoder

    def unload_text_encoder(self, te):
        te.unload()

    def compile_targets(self, dit):
        return dit.layers

    def enable_gradient_checkpointing(self, dit, on=True):
        dit.enable_gradient_checkpointing(on)

    # ---- encoding -------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, vae, images):
        p = next(vae.parameters())
        out = []
        for a in images:
            x = torch.from_numpy(np.ascontiguousarray(a[..., :3])).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
            moments = vae.encoder(x.to(p.device, p.dtype))
            out.append(S.pack(moments[:, :32].float())[0].cpu())       # the mean only, as the reference
        return out

    @torch.no_grad()
    def encode_text(self, te, captions):
        return [{"llm": h} for h in te.encode(captions)]

    @torch.no_grad()
    def encode_text_with_references(self, te, captions, references):
        return [{"llm": h, "refs": torch.tensor(len(r))} for h, r in
                zip(te.encode(captions, references=[len(r) > 0 for r in references]), references)]

    # ---- helpers --------------------------------------------------------------------------------
    @staticmethod
    def _refs(refs, device):
        if not refs:
            return None, ()
        toks, grids = zip(*[S.ref_tokens(r.to(device)) for r in refs])
        return torch.cat(toks)[None], tuple(grids)

    @staticmethod
    def _text_valid(cond, device):
        m = cond.get("mask")
        return None if m is None else (m if m.dim() == 2 else m[None]).to(device)

    def _forward(self, dit, xt, t_ref, cond, gh, gw, refs=None, token_keep=None):
        """cond as training batches it ((B, L, F)) or as previews / the workbench hand it over ((L, F))."""
        device = xt.device
        r, grids = self._refs(refs, device)
        t = torch.as_tensor(t_ref, dtype=torch.float32, device=device).reshape(-1)
        llm = cond["llm"] if cond["llm"].dim() == 3 else cond["llm"][None]
        return dit(xt, llm.to(device), t, gh, gw, refs=r, ref_grids=grids,
                   text_valid=self._text_valid(cond, device), token_keep=token_keep)

    # ---- training -------------------------------------------------------------------------------
    @staticmethod
    def _sample_s(generator, min_t, max_t):
        return min_t + (max_t - min_t) * S.sample_noise_level(generator)

    def training_loss(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, refs=None, diff_ref=None,
                      diff_weight=0.0, loss_mask=None, prior=None):
        device = latents.device
        gh, gw = latents.shape[-2:]
        x0 = S.to_tokens(latents.float())
        noise = torch.randn(x0.shape, generator=generator).to(device)
        s = self._sample_s(generator, min_t, max_t)
        xt = (1 - s) * x0 + s * noise
        target = x0 - noise
        if int(cond.get("refs", torch.zeros(1)).reshape(-1)[0]) > 0 and not refs:
            raise RuntimeError("edit conditioning without its reference latents - re-cache the latents")
        from fizgig.families import thinning
        frac = thinning.wanted(self, loss_mask, refs, diff_ref, latents.shape[0])
        if frac is not None and not refs:
            # Background kept: part of the background left out (a token is one latent cell)
            keep = thinning.kept_tokens(self, logger, loss_mask.float().to(device), 1, 0, generator, frac)
            if keep is not None:
                def run():
                    return self._forward(dit, xt, 1 - s, cond, gh, gw, token_keep=keep)
                tgt = target[:, keep]
                mwk = S.to_tokens(loss_mask.to(device).float()).mean(dim=-1)[:, keep]
                base = prior_base(prior, loss_mask, run)
                pred = run()
                loss = weighted_loss((pred - tgt).pow(2).mean(dim=-1), None, mwk)
                if base is not None:
                    loss = with_prior(loss, prior, base, (pred - base).pow(2).mean(dim=-1), mwk, None)
                return loss, {"t": s}

        def run():
            return self._forward(dit, xt, 1 - s, cond, gh, gw, refs=refs)
        base = prior_base(prior, loss_mask, run)
        pred = run()
        w = None
        if diff_ref is not None and diff_weight > 0.0:
            # slider disentanglement: tokens where the two poles differ count more (Krea 2's formula)
            d = S.to_tokens((latents.float() - diff_ref.to(device).float()).abs()).mean(dim=-1)
            dm = d.mean(dim=1, keepdim=True)
            r = (d / dm.clamp_min(1e-8)).clamp(max=8.0)
            w = (1.0 - float(diff_weight)) + float(diff_weight) * r
            w = w / w.mean(dim=1, keepdim=True).clamp_min(1e-8)
            w = torch.where(dm > 1e-6, w, torch.ones_like(w))
        mw = None if loss_mask is None else S.to_tokens(loss_mask.to(device).float()).mean(dim=-1)
        if w is None and mw is None:
            return torch.nn.functional.mse_loss(pred, target), {"t": s}
        loss = weighted_loss((pred - target).pow(2).mean(dim=-1), w, mw)
        if base is not None:
            loss = with_prior(loss, prior, base, (pred - base).pow(2).mean(dim=-1), mw, w)
        return loss, {"t": s}

    def stack_conds(self, conds):
        """Batch Size above 1: captions zero-padded to the longest (a multiple of 16) with a mask of their real
        tokens; the padded keys are never attended and the picture's positions don't depend on the caption's length,
        so each picture trains as its unpadded caption would."""
        if any("refs" in c for c in conds):
            return None
        hs = [c["llm"][0] for c in conds]
        L = max(h.shape[0] for h in hs)
        L += -L % 16
        return {"llm": torch.stack([torch.cat([h, h.new_zeros(L - h.shape[0], h.shape[1])]) for h in hs]),
                "mask": torch.stack([torch.arange(L) < h.shape[0] for h in hs])}

    def training_loss_batch(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, loss_mask=None):
        device = latents.device
        gh, gw = latents.shape[-2:]
        x0 = S.to_tokens(latents.float())
        noises, ss = [], []
        for i in range(x0.shape[0]):
            noises.append(torch.randn(x0[i:i + 1].shape, generator=generator))
            ss.append(self._sample_s(generator, min_t, max_t))
        noise = torch.cat(noises).to(device)
        s = torch.tensor(ss, device=device, dtype=torch.float32).view(-1, 1, 1)
        xt = (1 - s) * x0 + s * noise
        pred = self._forward(dit, xt, 1 - s.view(-1), cond, gh, gw)
        mw = None if loss_mask is None else S.to_tokens(loss_mask.to(device).float()).mean(dim=-1)
        per = picture_losses((pred - (x0 - noise)).pow(2).mean(dim=-1), mw)
        return per.mean(), {"t": sum(ss) / len(ss), "per": per, "ts": [float(v) for v in ss]}

    def noise_latents(self, latents, generator, *, min_t=0.0, max_t=1.0):
        gh, gw = latents.shape[-2:]
        x0 = S.to_tokens(latents.float())
        noise = torch.randn(x0.shape, generator=generator).to(latents.device)
        s = self._sample_s(generator, min_t, max_t)
        return {"xt": (1 - s) * x0 + s * noise, "t": s, "hw": (gh, gw)}

    def predict(self, dit, state, cond):
        gh, gw = state["hw"]
        return self._forward(dit, state["xt"], 1 - state["t"], cond, gh, gw)

    def map_target(self, latents, state):
        """predict()'s target in its own layout: x0 - noise = (x0 - x_s) / s."""
        return (S.to_tokens(latents.float()).to(state["xt"].device) - state["xt"].float()) / float(state["t"])

    def trigger_text(self, tokenizer, caption):
        from fizgig.ideogram46.embedder import prompt_text
        return prompt_text(caption), ""

    # ---- sampling -------------------------------------------------------------------------------
    @torch.no_grad()
    def initial_noise(self, seed, width, height):
        return S.initial_noise(seed, height, width).cpu()

    @torch.no_grad()
    def generate(self, dit, cond, width, height, *, steps, seed, cfg=1.0, neg_cond=None, sigmas=None, options=(),
                 noise=None, on_step=None, refs=None):
        """The reference's Euler loop (pipeline_ideogram4_6.py __call__): z += v * (t_next - t), from the seed's
        float32 noise drawn on the render device. cfg above 1: v = v_uncond + cfg (v - v_uncond), the unconditional
        pass with neg_cond's caption (the empty caption) and no references."""
        device = dit.llm_cond_norm.weight.device     # never swapped, never LoRA-wrapped
        gh, gw = height // S.SPATIAL, width // S.SPATIAL
        opts = dict(options)
        ts = S.schedule(height, width, mu=opts.get("mu", S.MU), std=opts.get("std", S.STD),
                        alpha=opts.get("alpha", S.ALPHA), steps=steps)
        z = (noise.to(device).float() if noise is not None else S.initial_noise(seed, height, width, device))
        z = z.reshape(1, gh * gw, -1)
        guided = cfg > 1.0 and neg_cond is not None
        for i in range(steps):
            if on_step is not None:
                on_step(i, steps)
            v = self._forward(dit, z, ts[i], cond, gh, gw, refs=refs)
            if guided:
                vu = self._forward(dit, z, ts[i], neg_cond, gh, gw)
                v = vu + cfg * (v - vu)
            z = z + v * (ts[i + 1] - ts[i])
        return S.to_latents(z, gh, gw)

    def pad_conditioning(self, conds):
        """Captions zero-padded to one length with a mask (prompt travel). Padded keys are never attended and the
        picture's positions don't depend on the caption's length, so a padded prompt renders as the unpadded one."""
        L = max(c["llm"].shape[0] for c in conds)
        out = []
        for c in conds:
            h = c["llm"]
            pad = L - h.shape[0]
            out.append({"llm": torch.cat([h, h.new_zeros(pad, h.shape[1])]) if pad else h,
                        "mask": torch.cat([torch.ones(h.shape[0], dtype=torch.bool),
                                           torch.zeros(pad, dtype=torch.bool)])})
        return out

    @torch.no_grad()
    def decode(self, vae, latents, width, height):
        from PIL import Image
        lat = latents if latents.dim() == 4 else latents[None]
        p = next(vae.parameters())
        z = S.unpack(lat.to(p.device).float()).to(p.dtype)
        px = vae.decoder(z).float().clamp(-1.0, 1.0)
        px = ((px + 1.0) * 127.5).round().to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(px)

    # ---- LoRA structure -------------------------------------------------------------------------
    def block_map(self, dit=None):
        names = {n for n, _ in dit.named_modules()} if dit is not None else None

        def keep(mods):
            return [m for m in mods if names is None or m in names]
        blocks = [Block(f"block_{i}", f"Block {i}", keep([f"layers.{i}.{m}" for m in BLOCK_MODULES]))
                  for i in range(N_BLOCKS if dit is None else len(dit.layers))]
        return [BlockGroup("Blocks", blocks),
                BlockGroup("Input and output", [Block("io", "Input, text, timestep and output layers",
                                                      keep(list(IO_MODULES)))])]

    def lora_target_names(self, dit):
        """The 34 blocks' Linears, as Qwen Image 2.1 and MOSS-Image train: the input / output group stays frozen (Studio
        still shows it, for LoRAs from trainers that do adapt it)."""
        return [m for b in self.block_map(dit)[0].blocks for m in b.modules]

    def quant_target_names(self, dit):
        """The blocks' Linears only: the input / output layers stay bf16, as Krea 2's do."""
        return [m for b in self.block_map(dit)[0].blocks for m in b.modules]

    def convert_lora_state_dict(self, sd):
        """diffusers / PEFT LoRAs (the official trainer's): split to_q / to_k / to_v fused into qkv (down stacked,
        up block-diagonal, each part's alpha / rank folded into its up so the fused alpha is its rank), to_out.0
        renamed o; then the shared kohya conversion."""
        sd = dict(sd)
        bases = {k[: -len(".to_q.lora_A.weight")] for k in sd if k.endswith(".attention.to_q.lora_A.weight")}
        bases |= {k[: -len(".to_q.lora_down.weight")] for k in sd if k.endswith(".attention.to_q.lora_down.weight")}
        for base in bases:
            a_name, b_name = ("lora_A", "lora_B") if f"{base}.to_q.lora_A.weight" in sd else ("lora_down", "lora_up")
            downs, ups = [], []
            for part in ("to_q", "to_k", "to_v"):
                d = sd.pop(f"{base}.{part}.{a_name}.weight")
                u = sd.pop(f"{base}.{part}.{b_name}.weight")
                al = sd.pop(f"{base}.{part}.alpha", None)
                scale = (float(al) / d.shape[0]) if al is not None else 1.0
                downs.append(d)
                ups.append(u.float() * scale)
            sd[f"{base}.qkv.lora_down.weight"] = torch.cat(downs, 0)
            sd[f"{base}.qkv.lora_up.weight"] = torch.block_diag(*ups).to(downs[0].dtype)
            sd[f"{base}.qkv.alpha"] = torch.tensor(float(sum(x.shape[0] for x in downs)))
        for k in [k for k in sd if ".attention.to_out.0." in k]:
            sd[k.replace(".attention.to_out.0.", ".attention.o.")] = sd.pop(k)
        from fizgig.networks.lora import ensure_kohya_lora_state_dict
        return ensure_kohya_lora_state_dict(sd)

    # ---- fine-tune ------------------------------------------------------------------------------
    def ft_spec(self, dit):
        # measured 9 Dec 2026 on a 5090 (T:/Fizgig Ideogram 4.6/runs/run_ft_mem_*), the Fine-tune preset, one window of
        # every block's attention + MLP (17.3 GB bf16; 4-bit trunk ~4.7 GB), 6.34 GB allocated at planning: peak 24.1 GB
        # at 1 MP -> overhead 24.1 - 6.34 + 4.7 - 17.3 = 5.2 (5.5 with slack); 21.6 GB at 0.25 MP -> 3.4 GB per MP
        from fizgig.families.ft import FTSpec
        return FTSpec(blocks="layers", components=("attention", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"),
                      overhead_gb=5.5, calib_mp=1.0, act_gb_per_mp=3.4)
