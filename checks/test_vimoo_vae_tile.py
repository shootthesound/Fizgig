"""Vimoo preview decode (fizgig/vimoo/vae.py::decode): the spatial-tile out-of-memory retry.

A long clip's full decode is one big allocation (a 49-frame 512x512 preview is 10.28 GiB,
measured on the 16 GB card's OOM), so decode() tries the full pass first and, on
OutOfMemoryError, retries in overlapping 256-px tiles with a 64-px cross-fade - the same
tiling ComfyUI ships for the Wan VAE. A clip that fits one tile re-raises (the tiled pass
would be this pass), so a genuinely small OOM is not masked. All CPU, no model file: a TINY
WanVAE_ answers for the mechanics - the tile layout, the single-tile collapse (bit-exact
against the full pass) and the retry path (a first pass that raises comes back as the tiled
decode, and nothing else may change). The real 2.8 GB VAE's quality of the tiled pass is
measured against the full pass on a GPU (see the pull request); this file pins the layout."""
import torch

from fizgig.vimoo import vae as V


def _tiny():
    m = V.WanVAE_(dim=16, dec_dim=32, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=1,
                  attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0)
    return m.eval().requires_grad_(False)


def test_split_tiles_covers_the_clip_exactly_and_stays_ratio_aligned():
    # every start / length / overlap is a multiple of RATIO and the per-row kept width
    # (tile minus its right overlap) sums to the clip length - no gap, no overflow
    for length in (16, 32, 64, 128, 256, 384, 512, 528, 768, 1024):
        starts, lens, ovs = V._split_tiles(length)
        assert starts[0] == 0
        for k in range(1, len(starts)):
            assert starts[k] == starts[k - 1] + lens[k - 1] - ovs[k - 1]
        for s, l, o in zip(starts, lens, ovs):
            assert s % V.RATIO == 0 and l % V.RATIO == 0 and o % V.RATIO == 0
        kept = [l - (ovs[k] if k < len(ovs) else 0) for k, l in enumerate(lens)]
        assert sum(kept) == length


def test_a_clip_that_fits_one_tile_decodes_bit_exact_as_the_full_pass():
    torch.manual_seed(0)
    m = _tiny()
    z = torch.randn(1, 48, 2, 4, 4)                    # 64x64 px: one tile at the default 256 px
    full = V.decode(m, z)
    scale = V._scale(z.device, z.dtype)
    collapsed = V._tiled_decode(m, z, scale).float().clamp_(-1, 1)
    assert tuple(full.shape) == (1, 3, 5, 64, 64)
    assert torch.equal(full, collapsed)


def test_the_tiled_canvas_tracks_the_full_pass():
    # not pixel-identical, by design: the decoder's middle block stacks 3x3 convs at latent
    # scale (a spatial receptive field of tens of latent pixels), so every tile is
    # edge-influenced and the neighbours are cross-faded across the overlap - the same
    # property H3's tiled preview has. What is pinned: the canvas covers exactly the clip
    # and tracks the full pass closely.
    V._TILE_PX, V._TILE_OVERLAP = 128, 32
    try:
        torch.manual_seed(0)
        m = _tiny()
        z = torch.randn(1, 48, 2, 16, 16)              # 256x256 px: 2x2 tiles at 128 px
        full = V.decode(m, z)
        scale = V._scale(z.device, z.dtype)
        tiled = V._tiled_decode(m, z, scale).float().clamp_(-1, 1)
        assert tuple(tiled.shape) == (1, 3, 5, 256, 256) and torch.isfinite(tiled).all()
        cos = torch.nn.functional.cosine_similarity(
            full.flatten().unsqueeze(0), tiled.flatten().unsqueeze(0)).item()
        assert cos > 0.9
    finally:
        V._TILE_PX, V._TILE_OVERLAP = 256, 64


def test_the_full_pass_that_runs_out_of_memory_comes_back_as_the_tiled_decode():
    # the retry is the whole point: on OutOfMemoryError decode() must retry in tiles and
    # return exactly the tiled decode. A 128-px clip at 64-px tiles (9 of them) exercises
    # the retry without ever needing a card. torch.OutOfMemoryError is raisable without a
    # CUDA context (it is torch's core OOM class; torch.cuda.OutOfMemoryError aliases it).
    V._TILE_PX, V._TILE_OVERLAP = 64, 16
    try:
        torch.manual_seed(0)
        m = _tiny()
        z = torch.randn(1, 48, 2, 8, 8)
        scale = V._scale(z.device, z.dtype)
        orig = m.decode
        calls = []

        def flaky(zz, ss):
            calls.append(1)
            if len(calls) == 1:
                raise torch.OutOfMemoryError("test: simulate the 16 GB clip preview")
            return orig(zz, ss)

        m.decode = flaky
        try:
            out = V.decode(m, z)
        finally:
            m.decode = orig
        expected = V._tiled_decode(m, z, scale).float().clamp_(-1, 1)
        n_tiles = 1 + len(V._split_tiles(128)[0]) ** 2
        assert len(calls) == n_tiles            # one full pass + one per tile
        assert torch.equal(out, expected) and torch.isfinite(out).all()
    finally:
        V._TILE_PX, V._TILE_OVERLAP = 256, 64


def test_a_clip_that_fits_one_tile_reraises_its_oom():
    # a 64-px clip at the default 256-px tile fits one tile: the retry would be this pass,
    # so decode() re-raises and the caller sees the real OOM, not a silent no-op
    torch.manual_seed(0)
    m = _tiny()
    z = torch.randn(1, 48, 2, 4, 4)
    orig = m.decode

    def flaky(zz, ss):
        raise torch.OutOfMemoryError("test: a small OOM stays an OOM")

    m.decode = flaky
    try:
        try:
            V.decode(m, z)
            raise AssertionError("the small OOM was swallowed")
        except torch.OutOfMemoryError:
            pass
    finally:
        m.decode = orig
