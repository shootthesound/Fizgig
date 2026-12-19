"""Ideogram 4.6 latents, schedule and sampler, as the reference pipeline does them.

Latents as Fizgig caches them: (128, H/16, W/16), the VAE's 32 channels packed 2x2 with channel index
(row * 2 + col) * 32 + c, normalised per slot with the reference's fixed shift / scale (latent_norm.py). A picture
token is one cell, (gh * gw, 128) row-major. Reference pictures are 4x4 patches of the same normalised 32-channel
latent: (gh/2 * gw/2, 512), index (row * 4 + col) * 32 + c.

Schedule (reference scheduler.py): Fizgig's noise level s = sigmoid(mean + std * z), the reference's time is 1 - s.
"""
import math

import torch

from fizgig.ideogram46.latent_norm import get_latent_norm

PATCH = 2
REF_PATCH = 4
SPATIAL = 16          # pixels per picture token
REF_SPATIAL = 32      # pixels per reference token
# V4_6_TURBO_12, the reference's only sampler preset (sampler_configs.py)
STEPS, MU, STD, ALPHA = 12, 1.25, 2.25, 0.25
# the official LoRA recipe's training timesteps (examples/lora_training/train_lora.sh --logit_mean / --logit_std)
TRAIN_MEAN, TRAIN_STD = 1.0, 1.0


def _norm(device):
    shift, scale = get_latent_norm()
    return shift.to(device), scale.to(device)


def pack(z32):
    """(B, 32, H/8, W/8) raw VAE mean -> (B, 128, H/16, W/16) normalised."""
    b, c, h, w = z32.shape
    x = z32.float().view(b, c, h // 2, 2, w // 2, 2).permute(0, 3, 5, 1, 2, 4).reshape(b, 4 * c, h // 2, w // 2)
    shift, scale = _norm(x.device)
    return (x - shift.view(1, -1, 1, 1)) / scale.view(1, -1, 1, 1)


def unpack(lat):
    """(B, 128, gh, gw) normalised -> (B, 32, 2gh, 2gw) raw, for the decoder."""
    b, _, gh, gw = lat.shape
    shift, scale = _norm(lat.device)
    x = lat.float() * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)
    return x.view(b, 2, 2, 32, gh, gw).permute(0, 3, 4, 1, 5, 2).reshape(b, 32, gh * 2, gw * 2)


def to_tokens(lat):
    """(B, 128, gh, gw) -> (B, gh*gw, 128)."""
    return lat.flatten(2).transpose(1, 2)


def to_latents(tokens, gh, gw):
    return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, gh, gw)


def ref_tokens(lat):
    """One reference picture's cached latent (1 or no batch, 128, gh, gw), gh and gw even -> ((gh/2*gw/2, 512),
    (gh/2, gw/2)) - the reference's _encode_reference_image packing."""
    lat = lat if lat.dim() == 4 else lat[None]
    z = unpack_normalised(lat)                      # (1, 32, 2gh, 2gw) normalised
    _, c, h, w = z.shape
    g_h, g_w = h // REF_PATCH, w // REF_PATCH
    z = z.view(1, c, g_h, REF_PATCH, g_w, REF_PATCH).permute(0, 2, 4, 3, 5, 1).reshape(g_h * g_w, REF_PATCH ** 2 * c)
    return z, (g_h, g_w)


def unpack_normalised(lat):
    """(B, 128, gh, gw) -> (B, 32, 2gh, 2gw) still normalised (each value keeps its slot's normalisation)."""
    b, _, gh, gw = lat.shape
    return lat.float().view(b, 2, 2, 32, gh, gw).permute(0, 3, 4, 1, 5, 2).reshape(b, 32, gh * 2, gw * 2)


def schedule(height, width, mu=MU, std=STD, alpha=ALPHA, steps=STEPS):
    """The reference's step times (t: 0 noise -> 1 clean), steps + 1 values from start to end: get_schedule_for_
    resolution + LogitNormalSchedule over make_step_intervals, walked from the last interval down."""
    mean = mu + alpha * math.log((height * width) / (512 * 512))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).to(torch.float64)
    t = 1 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min, t_max = 1.0 / (1 + math.exp(0.5 * 18.0)), 1.0 / (1 + math.exp(0.5 * -15.0))
    t = t.clamp(t_min, t_max).to(torch.float32)
    return [float(t[i]) for i in range(steps, -1, -1)]


def sample_noise_level(generator, mean=TRAIN_MEAN, std=TRAIN_STD):
    """Fizgig's noise level s (0 clean, 1 noise) for one training step: logit-normal (mean, std)."""
    return torch.sigmoid(mean + std * torch.randn(1, generator=generator)).item()


def initial_noise(seed, height, width, device=None):
    """The reference's start: randn (1, tokens, 128) float32 from a generator on the render device, seeded."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return torch.randn(1, (height // SPATIAL) * (width // SPATIAL), 128, dtype=torch.float32, device=dev, generator=g)
