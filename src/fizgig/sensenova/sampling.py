# This file is derived from ComfyUI (https://github.com/comfyanonymous/ComfyUI), Copyright (C) comfyanonymous and
# the ComfyUI contributors, which is licensed under the GNU General Public License v3.0. This file therefore stays
# under GPL-3.0 and is not covered by Fizgig's Apache-2.0 licence. See docs/THIRD_PARTY_NOTICES.md (ComfyUI).
"""SenseNova U1.6 sampling: the reference's sigma schedule, its resolution-dependent noise scale, and the
x0 target rule with its 0.02 floor.

Ported arithmetic-first from ComfyUI's `comfy/ldm/sensenova/sampling.py` at 84cae5763 (the pinned reference
checkout) — `time_snr_shift` (:8-11), `inverse_time_snr_shift` (:14-17), `upstream_timesteps`
(:20-22), `upstream_sigmas` (:25-26), `resolution_noise_scale` (:29-35), the sigma <-> timestep pair its
sampling class uses (:47-53) and `noise_scaling` (:62-69) — plus the velocity rule at
`comfy/ldm/sensenova/model.py:774-775`, which is what the training target has to match. Nothing here is
re-derived, tabulated or approximated, and every function cites the lines it came from.

The house scheduler is NOT the reference's, which is why this module exists rather than a description row:
ComfyUI's `ModelSamplingDiscreteFlow.sigma` shifts `timestep / multiplier`, U1.6's shifts
`1 - timestep / multiplier` (the model is internally an x0-predictor, so the sampler hands it 1 - sigma), and
the noise it adds is scaled by the picture's resolution — 4.0x at 1024^2, 6.0x at 2048x1152, 16.0x capped —
where every other family adds it unscaled.

The two arms the released template ships, and the values the family's `SamplingSettings` carry
(`comfyui_workflow_templates_json/templates/image_sensenova_u16_t2i.json`, read at this commit): "Turbo
Mode?" (node 34, `default: [false]`) drives three switches —

    default arm   50 steps (node 36 -> switch 47), CFG 4.0 (node 37 -> switch 40), euler / simple (node 16,
                  the single KSampler's widgets), the checkpoint alone (switch 41's `on_false`);
    adapter arm   8 steps (node 35 -> switch 47), CFG 1.0 (node 38 -> switch 40), the same euler / simple
                  KSampler, the 8-step adapter merged onto the model (switch 41's `on_true` <- node 27).

Both arms therefore sample with node 16's euler / simple — the adapter's own header records no sampler or
scheduler of its own (its metadata is `tensor_kind: neo_hf_lora`, an EMA LoRA out of a DMD run at
step 65000, alpha 8.0). shift 3.0 and noise_scale 1.0 are the model's config
(`comfy/supported_models.py:1797-1800`); they are `SHIFT` and `NOISE_SCALE` below.
"""
import math

# torch loads inside the functions that take tensors, not here — the same lazy shape as
# families/driver.py's own default map_target (:368-375). The constants, the schedule helpers and
# `resolution_noise_scale` are pure math, and the parity checks import them to compare against the
# reference without a model. For the same reason `sensenova/__init__.py` must stay torch-free.

# The model's own sampling config (comfy/supported_models.py:1797-1800): shift 3.0, noise_scale 1.0.
SHIFT = 3.0
NOISE_SCALE = 1.0
# The timestep multiplier the reference's sampling class is built with (sampling.py:41-45, and ComfyUI's
# ModelSamplingDiscreteFlow default at comfy/model_sampling.py:308).
MULTIPLIER = 1000
# 32 = conditioning.MERGED_PATCH_SIZE: the model patches raw RGB itself, 32 px a token — there is no VAE
# between a picture and a latent (latent_formats.HiDreamO1Pixel, "patch_size=32"), so a latent's h and w
# are already pixel sizes wherever resolution_noise_scale is handed a shape.
MERGED_PATCH = 32
# resolution_noise_scale's own constants (sampling.py:29-35): 64 base tokens is the 8 x 8 token grid — 256^2
# at 32 px a token — where the scale is exactly noise_scale, and 16.0 is where the curve stops (4096^2).
BASE_SEQ_LEN = 64
MAX_NOISE_SCALE = 16.0
# model.py:774 floors the velocity denominator at 0.02, i.e. at sigma < 0.02 the reference divides by 0.02
# and not by sigma. The only place the port's target rule can drift from the reference's.
TARGET_FLOOR = 0.02


def time_snr_shift(shift, value):
    """The reference's timestep shift (sampling.py:8-11). Works on Python numbers and on tensors alike."""
    if shift == 1.0:
        return value
    return shift * value / (1.0 + (shift - 1.0) * value)


def inverse_time_snr_shift(shift, value):
    """Its exact inverse (sampling.py:14-17)."""
    if shift == 1.0:
        return value
    return value / (shift - (shift - 1.0) * value)


def upstream_timesteps(steps, shift, device=None):
    """The reference's timestep table (sampling.py:20-22): 1 - shift(1 - t) over `steps` + 1 points from 0
    to 1, so the model's 1000-scale input at the i-th sampling step. Torch tensors, dtype by the default."""
    import torch
    base = torch.linspace(0.0, 1.0, steps + 1, device=device)
    return 1.0 - time_snr_shift(shift, 1.0 - base)


def upstream_sigmas(steps, shift, device=None):
    """The reference's sigma schedule (sampling.py:25-26) — 1 - upstream_timesteps, so `steps` + 1 sigmas
    running 1.0 down to ~0. The reference pins this table itself: its unit test asserts
    `sigma(linspace(0, 1000, 51)) ~ upstream_sigmas(50, 3.0)` (test_sensenova.py:104-110), so the model's
    own sigma() mapping and this schedule are the same curve. A U1.6 render steps through it, and the
    training maps' timesteps come from it — not from a shared default."""
    return 1.0 - upstream_timesteps(steps, shift, device=device)


def resolution_noise_scale(height, width, base_seq_len=BASE_SEQ_LEN, noise_scale=NOISE_SCALE,
                           maximum=MAX_NOISE_SCALE):
    """How much louder the noise is at this picture size (sampling.py:29-35): sqrt(tokens / 64) x
    noise_scale, capped at 16. Tokens are ceil(h / 32) x ceil(w / 32), so 256^2 (8 x 8 tokens) is 1.0 x
    noise_scale, 1024^2 (32 x 32) is 4.0 x and 2048x1152 (64 x 36) is 6.0 x. The scale is a model input,
    not just a noise multiplier: model.py:734 embeds `resolution_noise_scale / 16` into the time embedding
    of every forward, so getting it wrong is a timestep the model never saw."""
    token_height = math.ceil(height / MERGED_PATCH)
    token_width = math.ceil(width / MERGED_PATCH)
    scale = math.sqrt(token_height * token_width / base_seq_len) * noise_scale
    return min(scale, maximum)


def model_timestep(sigma, shift=SHIFT, multiplier=MULTIPLIER):
    """What the DiT is handed at a given sigma (sampling.py:47-49): the un-shifted 1 - sigma, times the
    multiplier. The house's `ModelSamplingDiscreteFlow.timestep` has no 1 - on it; U1.6's has, and this is
    the half that decides whether the model reads noise - x0 or x0 - noise."""
    base_sigma = inverse_time_snr_shift(shift, sigma)
    return (1.0 - base_sigma) * multiplier


def model_sigma(timestep, shift=SHIFT, multiplier=MULTIPLIER):
    """The way back (sampling.py:51-53): shift the un-timed 1 - timestep / multiplier."""
    base_sigma = 1.0 - timestep / multiplier
    return time_snr_shift(shift, base_sigma)


def _reshape_sigma(sigma, noise_dim):
    """Broadcast a sigma to a latent's rank (comfy/model_sampling.py:24-28): one value stays a scalar,
    a per-batch row gains the singleton dimensions."""
    if sigma.nelement() == 1:
        return sigma.view(())
    return sigma.view(sigma.shape[:1] + (1,) * (noise_dim - 1))


def noise_scaling(sigma, noise, latent_image, noise_scale=NOISE_SCALE, max_denoise=False):
    """The noised input at a sigma (sampling.py:62-69): sigma x (scale x noise) + (1 - sigma) x latents,
    with `scale` read from the latent's own size. `max_denoise` is part of ComfyUI's noise_scaling
    signature and unused by the reference; kept so a caller can hand it positionally. The house's
    equivalent multiplies by sigma alone — the scaled noise is the family's difference, and this is the
    function a driver's noise_latents() should build its x_t with.

    The scale has exactly one source, the latent's own size, and that is the reference's rule rather
    than a simplification of it: `SenseNovaModelSampling.noise_scaling` reads
    `resolution_noise_scale(h, w, noise_scale=self.noise_scale)` off the latent too
    (comfy/ldm/sensenova/sampling.py:62-69), and the DiT embeds the same number into every forward
    (model.py:553). A second source for the noise alone would put the two out of step inside one
    step, so `checks/test_sensenova_parity.py` holds this function against the reference bit for
    bit — that comparison is what an override would have to beat."""
    sigma = _reshape_sigma(sigma, noise.ndim)
    scale = resolution_noise_scale(latent_image.shape[-2], latent_image.shape[-1],
                                   noise_scale=noise_scale)
    return sigma * (scale * noise) + (1.0 - sigma) * latent_image


def map_target(latents, state):
    """The training target at a noised state — the maths a U1.6 driver's `map_target` override
    (families/driver.py:368) returns, for the training maps' per-pixel error.

    The house default is (x_t - x0) / t, which is right here too: with x_t = (1 - sigma) x0 + sigma x
    (scale x noise), it recovers `scale x noise - x0`, the velocity model.py:774-775 computes from the
    head's x0 estimate. The one difference is the floor — the reference divides by
    (1 - timesteps).clamp_min(0.02), so below sigma 0.02 the target is divided by 0.02 rather than by
    sigma. Reproduce it and the floor is a no-op everywhere the reference's is; skip it and the last
    steps of every run train against a target the reference would not have produced."""
    import torch
    t = state["t"]
    if torch.is_tensor(t):        # the house's own handling of a tensor / scalar t (driver.py:372-375),
        denominator = t.float().view(-1, *([1] * (latents.dim() - 1))).to(latents.device).clamp_min(TARGET_FLOOR)
    else:                         # with the reference's floor on the denominator instead of t itself
        denominator = max(float(t), TARGET_FLOOR)
    return (state["xt"].float() - latents.float()) / denominator


# The resolution noise scale has one source — the picture being rendered — and no control that moves
# it. An earlier revision offered a Samples-tab row that could take the scale from the size the LoRA
# trained at instead. It went the wrong way on both counts a change to a sampled model has to answer:
# it had no reference (ComfyUI's sampler and the DiT both read the render's own size, and neither can
# be told otherwise), and it could not be tested on fixed weights, because the only process that
# knows a trained size is one that is training. A control that is neither reference-faithful nor
# testable is a guess with a dropdown on it, so the maths lives in one place: `resolution_noise_scale`
# above, read by `noise_scaling` and by the model.
