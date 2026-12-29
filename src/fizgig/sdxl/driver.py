"""SDXL driver for Fizgig's standard layer (families/driver.py) - any SDXL checkpoint (Juggernaut XL, Illustrious,
Pony, RealVis, base SDXL ...), loaded from its single .safetensors file.

* model: diffusers' UNet2DConditionModel, AutoencoderKL and the two CLIP text encoders, read from the checkpoint
  (diffusers' single-file loader, with SDXL base 1.0's configs and tokenizers - the family's helper files)
* conditioning: both CLIPs' penultimate hidden states side by side -> {"hidden_states": (77, 2048)}, plus CLIP-G's
  pooled projection -> {"pooled": (1280,)}; SDXL's size conditioning (time_ids) is built from the image size
* latents: 4 channels at 1/8, scaled by the VAE's 0.13025
* training: the DDPM schedule SDXL was trained on (scaled-linear betas 0.00085-0.012, 1000 steps), uniform timesteps,
  epsilon prediction - or v-prediction, with the schedule rescaled to zero terminal SNR where the checkpoint was
  trained that way (NoobAI V-Pred). Read from the checkpoint (read_prediction); the "prediction" family option
  (auto / epsilon / v / v_zsnr) overrides it
* sampling: DPM++ 2M SDE with Karras sigmas by default (the community's Juggernaut choice; its noise comes from the
  seed), or Euler with trailing spacing (option sampler=euler), both on SDXL's training schedule. A zero-terminal-SNR
  checkpoint always takes Euler
* LoRA: the Linears of the 11 attention modules, named IN04 ... OUT05 as SDXL block-weight tools name them; kohya keys
  on diffusers module names (lora_unet_down_blocks_1_attentions_0_...), which ComfyUI maps
"""
import logging
import os
import re
import struct

import numpy as np
import torch
import torch.nn.functional as F

from fizgig.families.driver import Block, BlockGroup, FamilyDriver, picture_losses, prior_base, weighted_loss, with_prior
from fizgig.utils.hf_cache import single_file_cache_first

CONFIG_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
DTYPE = torch.bfloat16
logger = logging.getLogger(__name__)

# the "prediction" family option: (v-prediction, zero terminal SNR). "auto" reads the checkpoint (read_prediction)
PREDICTIONS = {"epsilon": (False, False), "v": (True, False), "v_zsnr": (True, True)}
PREDICTION_NAMES = {(False, False): "epsilon prediction", (True, False): "v-prediction",
                    (True, True): "v-prediction with zero terminal SNR"}

# the 11 attention modules, in run order, with SDXL block-weight names (input / middle / output)
ATTENTIONS = (
    ("IN04", "Input 4", "down_blocks.1.attentions.0"), ("IN05", "Input 5", "down_blocks.1.attentions.1"),
    ("IN07", "Input 7", "down_blocks.2.attentions.0"), ("IN08", "Input 8", "down_blocks.2.attentions.1"),
    ("MID", "Middle", "mid_block.attentions.0"),
    ("OUT00", "Output 0", "up_blocks.0.attentions.0"), ("OUT01", "Output 1", "up_blocks.0.attentions.1"),
    ("OUT02", "Output 2", "up_blocks.0.attentions.2"), ("OUT03", "Output 3", "up_blocks.1.attentions.0"),
    ("OUT04", "Output 4", "up_blocks.1.attentions.1"), ("OUT05", "Output 5", "up_blocks.1.attentions.2"),
)
# the same 11 in the checkpoint's own (LDM) names, which the fine-tune reads and writes
LDM_ATTENTIONS = ("input_blocks.4.1", "input_blocks.5.1", "input_blocks.7.1", "input_blocks.8.1", "middle_block.1",
                  "output_blocks.0.1", "output_blocks.1.1", "output_blocks.2.1", "output_blocks.3.1",
                  "output_blocks.4.1", "output_blocks.5.1")
# transformer blocks per attention module (SDXL's transformer_layers_per_block: 2 at 1/2, 10 at 1/4)
DEPTH = {"down_blocks.1": 2, "down_blocks.2": 10, "mid_block": 10, "up_blocks.0": 10, "up_blocks.1": 2}
TRANSFORMER_LINEARS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
                       "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")


# kohya / sd-scripts SDXL LoRAs (most community files) name the UNet in the original LDM layout:
# input_blocks_4_1_transformer_blocks_0_attn1_to_q -> down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q
_LDM = {"input_blocks_4_1": "down_blocks_1_attentions_0", "input_blocks_5_1": "down_blocks_1_attentions_1",
        "input_blocks_7_1": "down_blocks_2_attentions_0", "input_blocks_8_1": "down_blocks_2_attentions_1",
        "middle_block_1": "mid_block_attentions_0",
        "output_blocks_0_1": "up_blocks_0_attentions_0", "output_blocks_1_1": "up_blocks_0_attentions_1",
        "output_blocks_2_1": "up_blocks_0_attentions_2", "output_blocks_3_1": "up_blocks_1_attentions_0",
        "output_blocks_4_1": "up_blocks_1_attentions_1", "output_blocks_5_1": "up_blocks_1_attentions_2"}


def read_prediction(path):
    """((v-prediction, zero terminal SNR), where it says so) of an SDXL checkpoint, from its header alone. A v-pred
    checkpoint carries an empty "v_pred" tensor, and "ztsnr" beside it when its schedule ends at zero SNR - the markers
    ComfyUI goes by, so a preview here matches its render there. sd-scripts writes modelspec.prediction_type and
    ss_zero_terminal_snr instead, and so does a fine-tune made here (checkpoint_metadata). Neither: epsilon, as SDXL base."""
    from fizgig.utils.st_meta import read_header
    try:
        header = read_header(path)
    except (OSError, ValueError, struct.error):      # not readable as one: the loader says what is wrong with it
        return PREDICTIONS["epsilon"], ""
    meta = header.get("__metadata__") or {}
    zsnr = "ztsnr" in header or str(meta.get("ss_zero_terminal_snr") or "").strip().lower() == "true"
    if "v_pred" in header:
        return (True, zsnr), "the checkpoint's v_pred marker"
    if str(meta.get("modelspec.prediction_type") or "").strip().lower() in ("v", "v_prediction"):
        return (True, zsnr), "the checkpoint's metadata"
    return PREDICTIONS["epsilon"], ""


def _batched(key, v):
    """A conditioning tensor with its leading batch dim (hidden_states (77, 2048) -> (1, 77, 2048), pooled (1280,) ->
    (1, 1280))."""
    return v if v.dim() == (3 if key == "hidden_states" else 2) else v[None]


def _attention_modules(prefix):
    depth = DEPTH[prefix.rsplit(".attentions", 1)[0]]
    mods = [f"{prefix}.proj_in", f"{prefix}.proj_out"]
    for j in range(depth):
        mods += [f"{prefix}.transformer_blocks.{j}.{m}" for m in TRANSFORMER_LINEARS]
    return mods


class _TextEncoders:
    """SDXL's two CLIPs and their tokenizers, read from the checkpoint."""

    def __init__(self, path, device, encode_empty=False):
        """encode_empty: an empty prompt goes through the CLIPs like any other, instead of being all zeros."""
        from diffusers import StableDiffusionXLPipeline
        self.encode_empty = encode_empty
        # the pipeline's single-file loader reads the CLIPs out of the checkpoint. It cannot be built without its UNet
        # and VAE, so those load on the CPU too and are dropped at once (about 10 s at the cache stage)
        pipe = single_file_cache_first(StableDiffusionXLPipeline, path, CONFIG_REPO, torch_dtype=DTYPE)
        pipe.unet = pipe.vae = None
        self.tok1, self.tok2 = pipe.tokenizer, pipe.tokenizer_2
        for t in (self.tok1, self.tok2):
            t.model_max_length = 1 << 20      # long prompts are split into 77-token chunks (_chunks): no length warning
        self.te1 = pipe.text_encoder.to(device).eval().requires_grad_(False)
        self.te2 = pipe.text_encoder_2.to(device).eval().requires_grad_(False)
        self.device = device
        del pipe

    def _chunks(self, tok, cap):
        """The caption's token ids in 75-token chunks, each as BOS + chunk + EOS padded to 77 - ComfyUI's way past
        CLIP's 77-token limit (a longer prompt is several chunks side by side, nothing cut off)."""
        ids = tok(cap, add_special_tokens=False, truncation=False).input_ids
        bos, eos, pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
        parts = [ids[i:i + 75] for i in range(0, len(ids), 75)] or [[]]
        return [[bos] + c + [eos] + [pad] * (75 - len(c)) for c in parts]

    @torch.no_grad()
    def encode(self, captions):
        out = []
        for cap in captions:
            if not cap.strip() and not self.encode_empty:
                # an empty prompt is all zeros (SDXL base's force_zeros_for_empty_prompt): an empty negative = none
                out.append({"hidden_states": torch.zeros(77, 2048, dtype=DTYPE),
                            "pooled": torch.zeros(1280, dtype=DTYPE)})
                continue
            c1, c2 = self._chunks(self.tok1, cap), self._chunks(self.tok2, cap)
            n = max(len(c1), len(c2))
            c1 += [self._chunks(self.tok1, "")[0]] * (n - len(c1))
            c2 += [self._chunks(self.tok2, "")[0]] * (n - len(c2))
            hs, pooled = [], None
            for a, b in zip(c1, c2):
                o1 = self.te1(torch.tensor([a], device=self.device), output_hidden_states=True)
                o2 = self.te2(torch.tensor([b], device=self.device), output_hidden_states=True)
                hs.append(torch.cat([o1.hidden_states[-2], o2.hidden_states[-2]], dim=-1)[0])   # (77, 2048)
                if pooled is None:
                    pooled = o2.text_embeds[0]                     # the first chunk's, as ComfyUI
            out.append({"hidden_states": torch.cat(hs).to(DTYPE).cpu(), "pooled": pooled.to(DTYPE).cpu()})
        return out

    def unload(self):
        self.te1.to("cpu")
        self.te2.to("cpu")
        del self.te1, self.te2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class _ProbeProcessor:
    """A diffusers attention processor that first hands the cross-attention's queries and keys ([B, H, L, D], the
    LoRA included) to the training maps' trigger-word probe, then runs the original."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, *args, **kwargs):
        from fizgig.training import attn_probe
        if attn_probe._ACTIVE is not None and encoder_hidden_states is not None and hidden_states.dim() == 3:
            q, k = attn.to_q(hidden_states), attn.to_k(encoder_hidden_states)
            b, h = q.shape[0], attn.heads
            attn_probe.see(q.view(b, -1, h, q.shape[-1] // h).transpose(1, 2),
                           k.view(b, -1, h, k.shape[-1] // h).transpose(1, 2))
        return self.inner(attn, hidden_states, encoder_hidden_states, *args, **kwargs)


class SDXLDriver(FamilyDriver):

    _file_prediction = None      # what the checkpoint says, once it is named (set_checkpoint) or loaded (load_dit)

    # ---- models ---------------------------------------------------------------------------------
    def load_dit(self, path, device):
        from diffusers import UNet2DConditionModel
        self._file_prediction, where = read_prediction(path)
        used = self._prediction()
        if str(self.options.get("prediction") or "auto") != "auto":
            where = "the Prediction Type setting"
        where = where or "SDXL's default"
        logger.info(f"[sdxl] {os.path.basename(str(path))}: {PREDICTION_NAMES[used]} (from {where})")
        if not used[0] and re.search(r"v[-_ ]?pred", os.path.basename(str(path)), re.I):
            logger.warning("[sdxl] the file's name says v-pred, but nothing inside it does, so it is used as an epsilon "
                           "model. If the previews are noise or washed out, set Prediction Type (Training tab, Base "
                           "Model) to V-prediction.")
        unet = single_file_cache_first(UNet2DConditionModel, path, CONFIG_REPO, subfolder="unet", torch_dtype=DTYPE)
        return unet.to(device).eval().requires_grad_(False)

    def load_vae(self, path, device):
        """The checkpoint's VAE, or a separate SDXL VAE file (the Preferences override). fp32: SDXL's VAE overflows in
        half precision."""
        from diffusers import AutoencoderKL
        vae = single_file_cache_first(AutoencoderKL, path, CONFIG_REPO, subfolder="vae", torch_dtype=torch.float32)
        from fizgig.modules.wide_attention import ROCM, rocm_vae_processor
        if ROCM:                                      # its one 512-wide head, computed directly on ROCm (#179)
            vae.set_attn_processor(rocm_vae_processor())
        return vae.to(device).eval().requires_grad_(False)

    def set_checkpoint(self, dit_path):
        self._file_prediction = read_prediction(dit_path)[0]

    def load_text_encoder(self, path, device):
        """Both CLIPs. A V-Pred checkpoint gets a real encoding of an empty prompt: with SDXL base's zeros as the
        negative, NoobAI V-Pred renders streaks and dull colour (same seed, encoded: clean), and ComfyUI encodes it
        too. Epsilon keeps the zeros. With no checkpoint named yet, the encoders' own file says which it is."""
        return _TextEncoders(path, device, encode_empty=self._prediction(path)[0])

    def text_cache_key(self):
        return ("empty prompt encoded",) if self._v_pred() else ()

    def cache_stage(self, stage, datasets, args, device, aux):
        """The shared caching, told first what the model predicts (--aux prediction=... or checkpoint=FILE): the text
        encoders can come from another file, and a picture without a caption is an empty prompt."""
        if aux.get("prediction"):
            self.set_options({**self.options, "prediction": aux["prediction"]})
        if aux.get("checkpoint"):
            self.set_checkpoint(aux["checkpoint"])
        return False

    def unload_text_encoder(self, te):
        te.unload()

    def enable_gradient_checkpointing(self, dit, on=True):
        if on:
            dit.enable_gradient_checkpointing()
        else:
            dit.disable_gradient_checkpointing()

    # ---- encoding -------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, vae, images):
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(a[..., :3])) for a in images])
        x = x.permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(next(vae.parameters()).device)
        z = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
        return [l.to(DTYPE).cpu() for l in z]

    @torch.no_grad()
    def encode_text(self, te, captions):
        return te.encode(captions)

    # ---- the schedule ---------------------------------------------------------------------------
    def _prediction(self, path=None):
        """(v-prediction, zero terminal SNR): the "prediction" option, or on auto what the checkpoint says (`path`: the
        file to ask when none has been named or loaded yet)."""
        said = str(self.options.get("prediction") or "auto")
        if said == "auto":
            return self._file_prediction or (read_prediction(path)[0] if path else PREDICTIONS["epsilon"])
        if said not in PREDICTIONS:              # a typo would train the wrong target without a word
            raise ValueError(f"prediction={said}: use auto, {', '.join(PREDICTIONS)}")
        return PREDICTIONS[said]

    def _v_pred(self):
        return self._prediction()[0]

    def _zsnr(self):
        return self._prediction()[1]

    def _alphas(self, device):
        zsnr = self._zsnr()
        kept, a = getattr(self, "_ac", (None, None))
        if a is None or kept != zsnr or a.device != torch.device(device):
            betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
            a = torch.cumprod(1.0 - betas, dim=0)
            if zsnr:
                # Lin et al. 2023, algorithm 1: sqrt(alpha-bar) shifted so the last step is pure noise and scaled so
                # the first keeps its value (diffusers' rescale_zero_terminal_snr, the sampler's side of this)
                r = a.sqrt()
                a = ((r - r[-1]) * r[0] / (r[0] - r[-1])) ** 2
            a = a.float().to(device)
            self._ac = (zsnr, a)
        return a

    def run_metadata(self):
        """What the LoRA (or fine-tune) was trained as, under the names sd-scripts writes."""
        v, zsnr = self._prediction()
        return {"modelspec.prediction_type": "v" if v else "epsilon", "ss_zero_terminal_snr": str(zsnr)}

    def checkpoint_metadata(self):
        return self.run_metadata()           # read back by read_prediction: a merge may have no markers to keep

    @staticmethod
    def _time_ids(height, width, device, n=1):
        return torch.tensor([[height, width, 0, 0, height, width]] * n, device=device, dtype=DTYPE)

    def _unet(self, dit, x, t, cond, height, width):
        n = x.shape[0]
        hs = _batched("hidden_states", cond["hidden_states"]).to(x.device, DTYPE)
        pooled = _batched("pooled", cond["pooled"]).to(x.device, DTYPE)
        if hs.shape[0] != n:
            hs, pooled = hs.expand(n, -1, -1), pooled.expand(n, -1)
        return dit(x.to(DTYPE), t, encoder_hidden_states=hs,
                   added_cond_kwargs={"text_embeds": pooled, "time_ids": self._time_ids(height, width, x.device, n)},
                   return_dict=False)[0]

    # ---- training -------------------------------------------------------------------------------
    def noise_latents(self, latents, generator, *, min_t=0.0, max_t=1.0):
        """A noised training input: a uniform DDPM timestep in [min_t, max_t] and the noise it was made with."""
        device = latents.device
        x0 = latents.float()
        lo = int(round(min_t * 999))
        hi = max(lo + 1, int(round(max_t * 999)) + 1)
        t = int(torch.randint(lo, min(hi, 1000), (1,), generator=generator).item())
        noise = torch.randn(x0.shape, generator=generator)
        off = float(self.options.get("noise_offset") or 0.0)
        if off:
            # SDXL base was trained with a 0.0357 offset (sd-scripts docs/train_network_advanced.md)
            noise = noise + off * torch.randn((x0.shape[0], x0.shape[1], 1, 1), generator=generator)
        noise = noise.to(device)
        a = self._alphas(device)[t]
        return {"xt": a.sqrt() * x0 + (1 - a).sqrt() * noise, "t": t, "a": a, "x0": x0, "noise": noise,
                "hw": (x0.shape[-2] * 8, x0.shape[-1] * 8)}

    def trigger_key_positions(self, caption, word):
        """The caption's CLIP tokens sit in 75-token chunks, each BOS + chunk + EOS + padding (77): token i is key
        77 * (i // 75) + 1 + i % 75 (_chunks). Both CLIPs tokenize alike."""
        from fizgig.families import trigger_check
        from fizgig.training.attn_probe import trigger_positions
        tok = trigger_check.fast_tokenizer("sdxl")
        return [77 * (i // 75) + 1 + i % 75 for i in trigger_positions(tok, caption, "", caption, word)]

    def trigger_attention_hooks(self, dit):
        """The UNet's cross-attention processors (attn2), each wrapped to pass its queries and keys to the probe."""
        import contextlib

        @contextlib.contextmanager
        def hooks():
            mods = [m for n, m in dit.named_modules() if n.endswith("attn2") and hasattr(m, "processor")]
            old = [m.processor for m in mods]
            for m, p in zip(mods, old):
                m.processor = _ProbeProcessor(p)
            try:
                yield
            finally:
                for m, p in zip(mods, old):
                    m.processor = p
        return hooks()

    def predict(self, dit, state, cond):
        """The UNet's output (epsilon, or v for a v-pred checkpoint) at a noise_latents() state."""
        h, w = state["hw"]
        xt = state["xt"]
        from fizgig.training import attn_probe
        if attn_probe._ACTIVE is not None:      # the trigger map reads the quarter-size blocks (down 2, mid, up 0)
            n = (xt.shape[-2] // 4) * (xt.shape[-1] // 4)
            attn_probe.layout((0, n), 0, n, kv_total=-1)
        return self._unet(dit, xt, torch.tensor([state["t"]], device=xt.device), cond, h, w)

    def map_target(self, latents, state):
        """The UNet's target at this state (training maps): epsilon, or v for a v-pred checkpoint."""
        a, x0, noise = state["a"], state["x0"], state["noise"]
        return (a.sqrt() * noise - (1 - a).sqrt() * x0) if self._v_pred() else noise

    def training_loss(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, refs=None, diff_ref=None,
                      diff_weight=0.0, loss_mask=None, prior=None):
        st = self.noise_latents(latents, generator, min_t=min_t, max_t=max_t)
        a, x0, noise = st["a"], st["x0"], st["noise"]
        base = prior_base(prior, loss_mask, lambda: self.predict(dit, st, cond))
        pred = self.predict(dit, st, cond).float()
        target = (a.sqrt() * noise - (1 - a).sqrt() * x0) if self._v_pred() else noise
        wgt = None
        if diff_ref is not None and diff_weight > 0.0:
            # image-pair slider: latent cells where the two poles differ count more (Krea 2 / Qwen's formula)
            d = (x0 - diff_ref.to(x0.device).float()).abs().mean(dim=1).flatten(1)          # (1, h*w)
            dm = d.mean(dim=1, keepdim=True)
            r = (d / dm.clamp_min(1e-8)).clamp(max=8.0)
            wgt = (1.0 - float(diff_weight)) + float(diff_weight) * r
            wgt = wgt / wgt.mean(dim=1, keepdim=True).clamp_min(1e-8)
            wgt = torch.where(dm > 1e-6, wgt, torch.ones_like(wgt))   # identical pair: uniform, never all-zero
        mw = None if loss_mask is None else loss_mask.float().to(x0.device).flatten(1)        # (1, h*w)
        if wgt is None and mw is None:
            loss = F.mse_loss(pred, target)
        else:
            loss = weighted_loss((pred - target).pow(2).mean(dim=1).flatten(1), wgt, mw)
            if base is not None:
                loss = with_prior(loss, prior, base, (pred - base).pow(2).mean(dim=1).flatten(1), mw, wgt)
        gamma = float(self.options.get("min_snr") or 0.0)
        if gamma:
            # Min-SNR weighting (Hang et al. 2023), the SDXL trainers' default gamma 5
            snr = float(a / (1 - a))
            loss = loss * (min(snr, gamma) / ((snr + 1) if self._v_pred() else snr))
        return loss, {"t": st["t"] / 999.0}

    def training_loss_batch(self, dit, latents, cond, generator, *, min_t=0.0, max_t=1.0, loss_mask=None):
        """Batch Size above 1: each picture's timestep and noise drawn by noise_latents in turn (training_loss's
        draws, picture by picture), one UNet call for them all, the loss each picture's own and their mean."""
        sts = [self.noise_latents(latents[i:i + 1], generator, min_t=min_t, max_t=max_t)
               for i in range(latents.shape[0])]
        h, w = sts[0]["hw"]
        xt = torch.cat([st["xt"] for st in sts])
        ts = torch.tensor([st["t"] for st in sts], device=xt.device)
        a = torch.stack([st["a"] for st in sts]).view(-1, 1, 1, 1)
        x0, noise = torch.cat([st["x0"] for st in sts]), torch.cat([st["noise"] for st in sts])
        pred = self._unet(dit, xt, ts, cond, h, w).float()
        target = (a.sqrt() * noise - (1 - a).sqrt() * x0) if self._v_pred() else noise
        se = (pred - target).pow(2)
        losses = []
        for i in range(len(sts)):
            if loss_mask is None:
                li = se[i:i + 1].mean()
            else:
                li = weighted_loss(se[i:i + 1].mean(dim=1).flatten(1), loss_mask[i:i + 1].float().to(se.device).flatten(1))
            gamma = float(self.options.get("min_snr") or 0.0)
            if gamma:
                ai = sts[i]["a"]
                snr = float(ai / (1 - ai))
                li = li * (min(snr, gamma) / ((snr + 1) if self._v_pred() else snr))
            losses.append(li)
        per = torch.stack(losses)
        return per.mean(), {"t": sum(st["t"] for st in sts) / len(sts) / 999.0, "per": per,
                            "ts": [float(st["t"]) / 999.0 for st in sts]}

    # ---- sampling -------------------------------------------------------------------------------
    @torch.no_grad()
    def initial_noise(self, seed, width, height):
        g = torch.Generator("cpu").manual_seed(int(seed))
        return torch.randn((1, 4, height // 8, width // 8), generator=g, dtype=torch.float32)

    def preview_sampler(self, settings, dit_path):
        """Euler for a zero-terminal-SNR checkpoint (_scheduler), whatever the recipe names. Asked before the model
        loads too, so it reads the file itself."""
        if str(self.options.get("prediction") or "auto") == "auto":
            zsnr = read_prediction(dit_path)[0][1]
        else:
            zsnr = self._zsnr()
        return ("euler", "normal, trailing") if zsnr else super().preview_sampler(settings, dit_path)

    def _scheduler(self, sampler="dpmpp_2m_sde_karras"):
        from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler
        zsnr = self._zsnr()
        common = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000,
                      prediction_type="v_prediction" if self._v_pred() else "epsilon", rescale_betas_zero_snr=zsnr)
        # zero terminal SNR: Euler only (NoobAI V-Pred's model card: "other samplers will not work properly"). The first
        # sigma is ~4096 there, not 14.6, and Karras spacing puts most of the steps far above any picture content
        if sampler == "euler" or zsnr:
            return EulerDiscreteScheduler(timestep_spacing="trailing", **common)
        return DPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++", solver_order=2, use_karras_sigmas=True,
                                           **common)

    @torch.no_grad()
    def generate(self, dit, cond, width, height, *, steps, seed, cfg=1.0, neg_cond=None, sigmas=None, options=(),
                 noise=None, on_step=None, refs=None, **_ignored):
        device = next(dit.parameters()).device
        sch = self._scheduler(str(dict(options or ()).get("sampler", "dpmpp_2m_sde_karras")))
        sch.set_timesteps(int(steps), device=device)
        g = torch.Generator("cpu").manual_seed(int(seed) + 1)      # the SDE sampler's noise, from the seed
        x = (self.initial_noise(seed, width, height) if noise is None else noise).to(device) * sch.init_noise_sigma
        use_cfg = cfg > 1.0
        if use_cfg:
            # no negative given: zeros (the base pipeline's force_zeros_for_empty_prompt). An empty one is encoded by
            # the caller, as the checkpoint needs it (load_text_encoder)
            neg = neg_cond if neg_cond is not None else {k: torch.zeros_like(v) for k, v in cond.items()}
            n_c, c_c = self.pad_conditioning([{k: _batched(k, v) for k, v in neg.items()},
                                              {k: _batched(k, v) for k, v in cond.items()}])
            both = {k: torch.cat([n_c[k], c_c[k]]).to(device) for k in ("hidden_states", "pooled")}
        for i, t in enumerate(sch.timesteps):
            if on_step is not None:
                on_step(i, len(sch.timesteps))
            xin = sch.scale_model_input(torch.cat([x, x]) if use_cfg else x, t)
            pred = self._unet(dit, xin, t, both if use_cfg else cond, height, width).float()
            if use_cfg:
                pu, pc = pred.chunk(2)
                pred = pu + cfg * (pc - pu)
            x = sch.step(pred, t, x, return_dict=False, **({"generator": g} if "generator" in self._step_args(sch)
                                                              else {}))[0]
        return x

    @staticmethod
    def _step_args(sch):
        import inspect
        return inspect.signature(sch.step).parameters

    def pad_conditioning(self, conds):
        """Prompts of different lengths (77 tokens per chunk) brought to one: each repeated to the least common
        multiple of the lengths. Repeating every key and value of cross-attention the same number of times leaves its
        output unchanged, so this is exact - and lets CFG and prompt travel stack them."""
        import math
        lens = [_batched("hidden_states", c["hidden_states"]).shape[-2] for c in conds]
        L = lens[0]
        for n in lens[1:]:
            L = L * n // math.gcd(L, n)
        out = []
        for c, n in zip(conds, lens):
            c = dict(c)
            if n != L:
                h = c["hidden_states"]                                 # (..., n, 2048) -> (..., L, 2048)
                c["hidden_states"] = torch.cat([h] * (L // n), dim=-2)
            out.append(c)
        return out

    @torch.no_grad()
    def decode(self, vae, latents, width, height):
        from PIL import Image
        p = next(vae.parameters())
        img = vae.decode(latents.to(p.device, p.dtype) / vae.config.scaling_factor).sample[0].float().clamp(-1, 1)
        return Image.fromarray(((img.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8))

    def compile_blocks(self, dit, boundary="outside", blocks_to_swap=0):
        """torch.compile every transformer block (70, spread over the attention modules' own lists), in place, after
        the LoRA has wrapped its Linears. Diffusers' gradient checkpoint stays around each compiled block, so memory
        is unchanged. SDXL's training step is launch-bound - thousands of small kernels a step - and compiling fuses
        them: a real 1 MP run on a 5090 went 1.03 -> 0.75 s/step with fused AdamW, memory unchanged."""
        import logging
        from fizgig.families.compile import ready_to_compile
        if not ready_to_compile(blocks_to_swap):
            return
        lists = [m.transformer_blocks for m in dit.modules()
                 if isinstance(getattr(m, "transformer_blocks", None), torch.nn.ModuleList)]
        n = 0
        for blocks in lists:
            for i, blk in enumerate(blocks):
                blocks[i] = torch.compile(blk, fullgraph=False)
                n += 1
        logging.getLogger(__name__).info("[compile] %d SDXL transformer blocks compiled (the checkpoint stays "
                                         "outside) - the first step of each new shape pauses to compile", n)

    def alias_flat(self, flat):
        for ldm, diffusers in _LDM.items():
            if flat.startswith(ldm + "_"):
                return diffusers + flat[len(ldm):]
        return None

    # ---- LoRA and the block map -----------------------------------------------------------------
    def quant_target_names(self, dit):
        # proj_in / proj_out stay bf16: the fine-tune trains them for the whole run (ft_spec's always_on)
        return [n for n in self.lora_target_names(dit) if not n.endswith(("proj_in", "proj_out"))]

    def ft_spec(self, dit):
        """Fine-tuning: every Linear of the UNet's 70 transformer blocks (the 11 attention modules' lists), as
        self-attention, cross-attention and the two feed-forward matrices, plus each module's proj_in / proj_out all
        run. Convs, the time and added embeddings and the text encoders stay frozen: the community's SDXL tunes keep
        the text encoders frozen (OneTrainer's SDXL fine-tune preset, sd-scripts' 24 GB recipe, Animagine 3.1) and
        attention + MLP is LyCORIS's recommended scope (docs/algorithms/guidelines.md). The checkpoint names the
        blocks in LDM layout; the saved file keeps it, text encoders and VAE included, so it loads as a checkpoint."""
        from fizgig.families.ft import FTSpec
        return FTSpec(blocks=tuple(f"{p}.transformer_blocks" for _i, _l, p in ATTENTIONS),
                      components=("attn1", "attn2", "ff.net.0", "ff.net.2"),
                      always_on=tuple(f"{p}.{m}" for _i, _l, p in ATTENTIONS for m in ("proj_in", "proj_out")),
                      file_prefix="model.diffusion_model.",
                      file_names=tuple((f"{p}.", f"{ldm}.") for (_i, _l, p), ldm in zip(ATTENTIONS, LDM_ATTENTIONS)),
                      # measured 5 Oct on a 5090, one part per window: peaks 3.8-4.6 GB at 1 MP, 3.2-4.4 at 0.25 MP
                      # (2.39 GB allocated at planning, ~1.2 GB NF4 trunk) -> resident base 1.75 GB at 1 MP, growing
                      # ~0.8 GB/MP; every part at once peaked 6.7 GB (0.2 over a 2.0 base), so 2.3
                      overhead_gb=2.3, calib_mp=1.0, act_gb_per_mp=1.0)

    def block_map(self, dit=None):
        names = {n for n, _ in dit.named_modules()} if dit is not None else None

        def blk(bid, label, prefix):
            mods = _attention_modules(prefix)
            return Block(bid, label, [m for m in mods if names is None or m in names])
        groups = (("Input blocks", ATTENTIONS[:4]), ("Middle", ATTENTIONS[4:5]), ("Output blocks", ATTENTIONS[5:]))
        return [BlockGroup(label, [blk(*a) for a in items]) for label, items in groups]
