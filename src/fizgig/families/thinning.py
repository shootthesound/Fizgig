"""Background kept (masked training; train.py --background_kept, description.background_thinning): which of a picture's
tokens run through the model this step. Every subject token runs, plus a ring RING tokens wide around the mask; of the
rest of the background a fresh random share runs each step - context for the subject's attention, which is where its
light and blending come from. Each kept token keeps its own position (the driver gathers its RoPE row with it). The kept
count is rounded so image + caption tokens make a multiple of ROUND (ROUND_SMALL for a picture under SMALL tokens,
where a 64 step would round every token back in: H3 Image at 0.25 MP is ~240), so torch.compile sees few shapes.

A driver that offers it sets `background_kept` (a share 0-1, None = all) from the trainer, calls `thin_tokens` with its
step's mask weights on the token grid, runs its model on the kept tokens and takes the loss over them with their own
mask weights (the background's floor weight as it was). Measured first on MOSS-Image on an EVO-X2: all 0.80 s/step, a
quarter of the background 0.61, likeness and lighting judged the same (Peter, 29 Nov 2026)."""
import torch
import torch.nn.functional as F

RING, ROUND, ROUND_SMALL, SMALL = 2, 64, 16, 512


def keep_share(value):
    """A driver's background_kept as a share 0 <= f < 1, or None (all: the ordinary path)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if 0.0 <= f < 1.0 else None


def thin_tokens(mw, text_len, generator, keep_frac, ring=RING, round_to=None, avoid=None, block=1):
    """mw: the step's mask weights on the token grid, (h, w) or (1, h, w). Returns (keep, subject share, kept count):
    keep = the sorted image-token indices (LongTensor on mw's device) to run, or None when nothing would be left out.
    The subject is any token above halfway between the floor (the lowest weight) and 1. avoid: an optional (lo, hi)
    band of total token counts (image + caption) to step out of - an AMD GPU's slow matmul sizes. round_to: None =
    ROUND, or ROUND_SMALL for a picture under SMALL tokens. block: the background is drawn in patches this many
    tokens a side (on a grid that starts somewhere new each step) instead of token by token, for a model whose output
    layers mix neighbouring tokens (SenseNova): only a token with its neighbours beside it predicts as it would in
    the whole picture."""
    w = mw.reshape(mw.shape[-2], mw.shape[-1]).float()
    h, wd = w.shape
    n = h * wd
    if round_to is None:
        round_to = ROUND if n >= SMALL else ROUND_SMALL
    lo = float(w.min())
    if lo >= 0.999:                                       # all subject (or an all-white mask): nothing to thin
        return None, 1.0, n
    subj = w > lo + 0.5 * (1.0 - lo)
    core = F.max_pool2d(subj[None, None].float(), 2 * ring + 1, stride=1, padding=ring)[0, 0] > 0
    core = core.flatten()
    core_idx = core.nonzero().flatten()
    bg_idx = (~core).nonzero().flatten()
    n_core, n_bg = core_idx.numel(), bg_idx.numel()
    want = n_core + int(round(keep_frac * n_bg))
    total = -(-(want + text_len) // round_to) * round_to
    if avoid and avoid[0] < total <= avoid[1]:
        total = avoid[0] if avoid[0] - text_len >= n_core else -(-(avoid[1] + 1) // round_to) * round_to
    n_keep = max(n_core, min(n, total - text_len))
    share = float(subj.float().mean())
    if n_keep >= n:
        return None, share, n
    if block > 1:
        oy, ox = torch.randint(0, block, (2,), generator=generator).tolist()
        at, across = bg_idx.cpu(), (wd + ox - 1) // block + 1
        patch = (at // wd + oy) // block * across + (at % wd + ox) // block
        order = torch.randperm(((h + oy - 1) // block + 1) * across, generator=generator)
        perm = torch.argsort(order[patch], stable=True)[: n_keep - n_core].to(bg_idx.device)
    else:
        perm = torch.randperm(n_bg, generator=generator)[: n_keep - n_core].to(bg_idx.device)
    keep = torch.cat((core_idx, bg_idx[perm])).sort().values
    return keep, share, int(keep.numel())


def kept_tokens(driver, logger, mw, patch, text_len, generator, frac, **how):
    """A driver's first step: this step's kept token indices (row-major over the token grid, on mw's device), or None
    when nothing would be left out (the driver runs its ordinary loss). mw: the mask's weights at latent size,
    (1, 1, h, w); patch: latent pixels per token side (1 when a token is one latent position); how: thin_tokens'
    own options."""
    tok = F.avg_pool2d(mw[:, 0], patch) if patch > 1 else mw[:, 0]
    keep, share, kept = thin_tokens(tok, text_len, generator, frac, **how)
    log_step(driver, logger, frac, kept, tok[0].numel(), text_len, share)
    return None if keep is None else keep.to(mw.device)


def whole_neighbours(keep, h, w):
    """(h, w) bool on the token grid: the kept tokens whose every neighbour was kept too (past the picture's edge
    counts as kept) - where an output layer that reaches one token sideways sees what it sees in the whole picture."""
    out = torch.ones(h * w, device=keep.device)
    out[keep] = 0.0
    return F.max_pool2d(out.view(1, 1, h, w), 3, stride=1, padding=1)[0, 0] == 0


def wanted(driver, loss_mask, refs, diff_ref, batch):
    """The share to keep (0 <= f < 1) when this step can leave background out, else None: Background kept is on for
    the run, the picture has a mask, it is one picture, and nothing needs every token (an edit's references, a
    slider's pair)."""
    if loss_mask is None or refs or diff_ref is not None or batch != 1:
        return None
    return keep_share(getattr(driver, "background_kept", None))


def log_step(driver, logger, keep_frac, kept, total, text_len, share):
    """The trainer's [masks] line on steps 1, 10 and every 100th: this step's kept tokens and the running mean."""
    st = driver.__dict__.setdefault("_thin_stats", {"steps": 0, "kept": 0, "tokens": 0, "share": 0.0})
    st["steps"] += 1
    st["kept"] += kept
    st["tokens"] += total
    st["share"] += share
    s = st["steps"]
    if s in (1, 10) or s % 100 == 0:
        logger.info(f"[masks] background kept {keep_frac:g}: this step {kept}/{total} image tokens (+{text_len} "
                    f"caption); mean over {s} steps {st['kept'] / s:.0f}/{st['tokens'] / s:.0f} kept, subject share "
                    f"{st['share'] / s:.2f}")
