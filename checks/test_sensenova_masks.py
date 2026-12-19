"""A picture's mask weights the U1.6 loss, and the prior keeps the base model's look outside it.

The mapping this family's old refusal said did not exist is generic and shape-driven:
``dataset/image_dataset.py`` asks the cached latent for its own spatial size and stretches the
``-masklabel.png`` onto it (``masks.load_mask``), so a family whose latents ARE its pictures gets
a picture-resolution mask and there is no VAE factor to reconcile. Pixel space is the easy case.
What was missing was the driver: ``training_loss`` and ``training_loss_batch`` both raised on a
mask, while the Training tab shows the mask floor and the prior-preservation picker to any family
whose description offers masked training - a box there has to run, so the prior comes with the
mask rather than after it.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fizgig.families.registry import get  # noqa: E402

C, H, W = 3, 8, 8


class StubDiT(torch.nn.Module):
    """A DiT that returns half its input, counting the calls it gets.

    Only the shape matters: every case below compares calls that see the same tensors, so the
    DiT's own maths cancels and what is left is the weighting's.
    """

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, xt, timesteps, **cond):
        self.calls += 1
        return xt * 0.5


class StubPrior:
    """Stands in for train._MaskPrior: ``base(forward)`` and ``weight``, nothing else.

    ``base`` halves the prediction so the outside-the-mask term is non-zero, and counts the DiT's
    forwards at that moment. Counting them is the only way the ordering is observable at all: the
    shared helper's rule is that the base is taken BEFORE the training forward, so the backward that
    follows is the training forward's own, and a flag set inside ``base`` reads the same whichever
    order the driver ran them in.
    """

    def __init__(self, weight=1.0, dit=None):
        self.weight, self.calls, self.dit_calls_at_base, self.dit = weight, 0, None, dit

    def base(self, forward):
        self.calls += 1
        self.dit_calls_at_base = self.dit.calls if self.dit is not None else None
        return forward().detach().float() * 0.5


def driver():
    return get("sensenova_u16").load_driver()


def picture(seed=3):
    return torch.rand(1, C, H, W, generator=torch.Generator().manual_seed(seed))


def loss_of(dit, latents, gen, *, loss_mask=None, prior=None):
    return driver().training_loss(dit, latents, {}, gen, loss_mask=loss_mask, prior=prior)


def half_mask(side):
    """1 on one half of the picture's grid, 0 on the other: what ``masks.mask_weight`` hands the
    driver for a floor of 0 once the picture's mask is on the latent's grid."""
    m = torch.zeros(1, 1, H, W)
    lo, hi = (0, W // 2) if side == "left" else (W // 2, W)
    m[0, 0, :, lo:hi] = 1.0
    return m


def test_no_mask_is_the_plain_velocity_mse():
    loss, info = loss_of(StubDiT(), picture(), torch.Generator().manual_seed(11))
    assert info["t"] > 0.0
    assert loss.ndim == 0 and loss.item() > 0.0


def test_an_all_white_mask_is_the_unmasked_loss():
    """The mean-1 scaling the shared ``weighted_loss`` applies makes a whole-picture mask a no-op,
    which is what keeps a picture that has no mask from training differently."""
    lat = picture()
    a = loss_of(StubDiT(), lat, torch.Generator().manual_seed(5))[0]
    b = loss_of(StubDiT(), lat, torch.Generator().manual_seed(5), loss_mask=torch.ones(1, 1, H, W))[0]
    assert b.item() == pytest.approx(a.item(), rel=1e-6)


def test_a_uniform_grey_mask_is_the_unmasked_loss():
    """A mask that is one value everywhere scales out: the weights are normalised per picture, so
    the loss is an average over the picture, not a sum over its white cells."""
    lat = picture()
    a = loss_of(StubDiT(), lat, torch.Generator().manual_seed(5))[0]
    b = loss_of(StubDiT(), lat, torch.Generator().manual_seed(5), loss_mask=torch.full((1, 1, H, W), 0.5))[0]
    assert b.item() == pytest.approx(a.item(), rel=1e-6)


def test_a_picture_counts_the_same_however_little_of_it_is_masked():
    """The house rule from ``docs/MASKED_TRAINING.md``: "a picture with a small mask isn't trained
    more weakly than one with a big mask". The two halves of one picture are each other's control:
    a mask over either half averages the squared error over that half, so the two losses add to
    twice the unweighted one and neither is scaled by how much of the frame it covers."""
    lat = picture()
    un = loss_of(StubDiT(), lat, torch.Generator().manual_seed(9))[0].item()
    left = loss_of(StubDiT(), lat, torch.Generator().manual_seed(9), loss_mask=half_mask("left"))[0].item()
    right = loss_of(StubDiT(), lat, torch.Generator().manual_seed(9), loss_mask=half_mask("right"))[0].item()
    assert left == pytest.approx(2.0 * un - right, rel=1e-5)


def test_the_mask_changes_the_loss_it_weights():
    """Sanity on the case above: the error is not spread evenly over the grid, so the two halves
    differ and the identity is the weighting's rather than a constant that would pass anyway."""
    lat = picture()
    left = loss_of(StubDiT(), lat, torch.Generator().manual_seed(9), loss_mask=half_mask("left"))[0].item()
    right = loss_of(StubDiT(), lat, torch.Generator().manual_seed(9), loss_mask=half_mask("right"))[0].item()
    assert left != right


def test_the_batch_loss_is_the_mean_of_the_pictures_under_their_masks():
    """The contract ``training_loss_batch`` is tested against, with masks: picture i draws its
    timestep and noise where the i-th single-picture call would, and each picture's own loss is
    its own weighted one, so the batch is the mean of the singles."""
    lat = torch.rand(2, C, H, W, generator=torch.Generator().manual_seed(4))
    masks = torch.cat([half_mask("left"), half_mask("right")])
    singles = []
    gen_s = torch.Generator().manual_seed(21)
    for i in range(2):
        singles.append(driver().training_loss(StubDiT(), lat[i:i + 1], {}, gen_s,
                                              loss_mask=masks[i:i + 1])[0].item())
    loss, info = driver().training_loss_batch(StubDiT(), lat, {}, torch.Generator().manual_seed(21),
                                              loss_mask=masks)
    assert [float(v) for v in info["per"]] == pytest.approx(singles, rel=1e-5)
    assert loss.item() == pytest.approx(sum(singles) / 2, rel=1e-5)


def test_the_batch_path_without_masks_is_unchanged():
    lat = torch.rand(2, C, H, W, generator=torch.Generator().manual_seed(4))
    loss, info = driver().training_loss_batch(StubDiT(), lat, {}, torch.Generator().manual_seed(21))
    assert float(loss.item()) == pytest.approx(sum(float(v) for v in info["per"]) / 2, rel=1e-6)


def test_a_mask_and_pair_weights_are_combined():
    """A masked photo-pair slider uses both weight fields, not just the mask."""
    from fizgig.families.driver import weighted_loss

    drv = driver()
    lat = picture()
    other = lat.clone()
    other[:, :, 0, 0] = 1.0
    mask = half_mask("left")
    state = drv.noise_latents(lat, torch.Generator().manual_seed(31))
    pred = drv.predict(StubDiT(), state, {})
    target = drv.map_target(lat, state)
    se = (pred - target).pow(2).mean(dim=1)
    d = (state["x0"] - other).abs().mean(dim=1)
    dm = d.mean().clamp_min(1e-8)
    dw = 0.5 + 0.5 * (d / dm).clamp(max=8.0)
    dw = dw / dw.mean().clamp_min(1e-8)
    expected = weighted_loss(se, dw, mask.mean(dim=1))
    got = drv.training_loss(StubDiT(), lat, {}, torch.Generator().manual_seed(31),
                            loss_mask=mask, diff_ref=other, diff_weight=0.5)[0]
    assert float(got) == pytest.approx(float(expected), rel=1e-6)


def test_the_prior_is_taken_before_the_training_forward():
    dit, lat = StubDiT(), picture()
    prior = StubPrior(dit=dit)
    driver().training_loss(dit, lat, {}, torch.Generator().manual_seed(13),
                           loss_mask=half_mask("left"), prior=prior)
    assert prior.calls == 1
    assert dit.calls == 2
    assert prior.dit_calls_at_base == 0, (prior.dit_calls_at_base, "the base pass ran after a training forward")


def test_the_prior_adds_the_outside_of_the_mask():
    lat, m = picture(), half_mask("left")
    plain = loss_of(StubDiT(), lat, torch.Generator().manual_seed(13), loss_mask=m)[0].item()
    kept = driver().training_loss(StubDiT(), lat, {}, torch.Generator().manual_seed(13),
                                  loss_mask=m, prior=StubPrior(1.0))[0].item()
    assert kept > plain


def test_a_zero_prior_weight_changes_nothing():
    lat, m = picture(), half_mask("left")
    plain = loss_of(StubDiT(), lat, torch.Generator().manual_seed(13), loss_mask=m)[0].item()
    zero = driver().training_loss(StubDiT(), lat, {}, torch.Generator().manual_seed(13),
                                  loss_mask=m, prior=StubPrior(0.0))[0].item()
    assert zero == pytest.approx(plain, rel=1e-6)


def test_a_prior_without_a_mask_is_not_taken():
    """``prior_base`` refuses without a mask: a picture with no mask has no outside to preserve,
    and the extra pass would cost a step for nothing."""
    dit, lat = StubDiT(), picture()
    prior = StubPrior()
    plain = driver().training_loss(dit, lat, {}, torch.Generator().manual_seed(13))[0].item()
    same = driver().training_loss(StubDiT(), lat, {}, torch.Generator().manual_seed(13),
                                  prior=prior)[0].item()
    assert prior.calls == 0 and dit.calls == 1
    assert same == pytest.approx(plain, rel=1e-6)


def test_the_shared_mapping_lands_a_mask_on_the_picture_grid(tmp_path):
    """The claim the old refusal denied. ``load_mask`` is told the latent's own (h, w); for this
    family that is the picture's size, and the mask arrives there — full resolution, no VAE
    factor, the orientation the latent has."""
    import numpy as np
    from PIL import Image

    from fizgig.dataset import masks

    path = tmp_path / "photo-masklabel.png"
    a = np.zeros((64, 96), dtype=np.uint8)
    a[:, :48] = 255
    Image.fromarray(a, "L").save(path)

    m = masks.load_mask(str(path), (96, 64), (96, 64), (64, 96))
    assert m.shape == (64, 96)
    assert m[:, :48].mean() > 0.99 and m[:, 48:].mean() < 0.01
