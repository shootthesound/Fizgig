"""Hardware verification for the shared block rings — the CUDA half of the
shared-ring-offloaders PR, and the only place its claims about real streaming are measured.

    python -m fizgig.scripts.check_ring_hardware                      # ~15 s on any card
    python -m fizgig.scripts.check_ring_hardware --h3-sized           # real streamed widths
    python -m fizgig.scripts.check_ring_hardware --only int8 --epochs 3
    python -m fizgig.scripts.check_ring_hardware --base c503ee94      # the PR's merge base

Why this exists: the branch moves minimax's int8 (#73 @rintic-13), NF4 (@mabseyuk) and HQQ
4-bit (#102 @rintic-13) block streamers into modules/offloading.py behind
create_ring_offloader. checks/ runs on CPU torch — nothing there has ever built a copy
stream, issued an H2D prefetch, or fired a backward hook, so the whole suite passes with
the rings unable to stream at all. This script needs a card and refuses to run without one.

It is a DIFFERENTIAL test. The pre-refactor classes are pulled out of git at `--base` and
imported next to the new ones; each phase runs the old ring and the new ring over two
identically-seeded synthetic block sets and compares what the modules end up holding —
block by block, tensor by tensor, byte for byte. Where the two are expected to disagree
(the int8 ring's mixed tail, where the old ranking and the old block count part company)
the phase says so and prints what each did instead of failing.

Phases:
  parity        construction, prepare, a forward walk, an autograd backward, teardown
  set-pricing   an explicit set of block indices against a contiguous tail — the int8
                ring's one capability addition, measured through real H2D copies
  mixed-tail    a streamed block carrying no quantised Linear
  pin-guard     forced unpinned staging (the #175 branch) still serving correct bytes
  picker        create_ring_offloader's dispatch, card derivation, refusal and
                register_ring_offloader, on real CUDA tensors

Exit status is 0 only when every phase passed. Nothing here runs in CI.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import traceback
import types

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

from fizgig.minimax.convrot import ConvRotInt8Linear   # noqa: E402
from fizgig.minimax.hqq4 import HQQ4bitLinear          # noqa: E402
from fizgig.modules import offloading as OFF           # noqa: E402

DEFAULT_BASE = "c503ee94"          # shared-ring-offloaders' merge base (9.9.3)
OLD_FILES = {
    "int8": "src/fizgig/minimax/h3_h2d_offload.py",
    "nf4": "src/fizgig/minimax/h3_nf4_h2d_offload.py",
    "hqq": "src/fizgig/minimax/h3_hqq_h2d_offload.py",
}
OLD_CLASS = {"int8": "H3Int8H2DOffloader", "nf4": "H3NF4H2DOffloader", "hqq": "H3HQQH2DOffloader"}
NEW_CLASS = {"int8": "Int8RingOffloader", "nf4": "NF4RingOffloader", "hqq": "HQQRingOffloader"}
# The Linear class each ring recognises, and the tensors it streams off each one.
STREAMED_TYPE = {"int8": "ConvRotInt8Linear", "nf4": "Linear4bit", "hqq": "HQQ4bitLinear"}
STREAMED_ATTRS = {"int8": ("qdata", "wscale"),
                  "nf4": ("weight",),
                  "hqq": ("W_q", "scale", "zero", "qmeta")}


# --------------------------------------------------------------------------- report -------
class Report:
    def __init__(self):
        self.rows = []

    def add(self, phase, ok, detail=""):
        self.rows.append((phase, ok, detail))
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {phase}" + (f" — {detail}" if detail else ""), flush=True)
        return ok

    def note(self, phase, detail):
        print(f"  [ .... ] {phase} — {detail}", flush=True)

    @property
    def failed(self):
        return [r for r in self.rows if r[1] is False]


# --------------------------------------------------------------------------- bytes --------
def tensor_bytes(t):
    """Comparable bytes for whatever a ring currently binds. bf16/f16 have no numpy dtype,
    so they go through as raw storage; everything else normalises to float32 or itself."""
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.uint8).reshape(-1).numpy().tobytes()
    if t.dtype.is_floating_point:
        t = t.to(torch.float32)
    return t.reshape(-1).numpy().tobytes()


def fingerprint(attr):
    """The identity of one bound tensor. A bnb Params4bit is only meaningful together with
    its quant_state, so those scalars ride along — two Params4bits holding the same packed
    codes under different offsets are NOT the same weight."""
    if type(attr).__name__ == "Params4bit":
        st = getattr(attr, "quant_state", None)
        parts = [b"Params4bit", tensor_bytes(attr.data)]
        if st is not None:
            parts.append(repr(tuple(getattr(st, "shape", ()) or ())).encode())
            parts.append(repr(getattr(st, "blocksize", None)).encode())
            for name in ("absolute_max", "offsets"):
                v = getattr(st, name, None)
                parts.append(b"" if v is None or not isinstance(v, torch.Tensor)
                             else tensor_bytes(v))
        return b"|".join(parts)
    if isinstance(attr, torch.Tensor):
        return type(attr).__name__.encode() + b"|" + tensor_bytes(attr)
    return repr(attr).encode()


def streamed_modules(block, kind):
    return [(name, m) for name, m in block.named_children()
            if m.__class__.__name__ == STREAMED_TYPE[kind]]


def snapshot(block, kind):
    """What the block's streamed tensors hold right now, in construction order."""
    out = []
    for name, mod in streamed_modules(block, kind):
        for attr in STREAMED_ATTRS[kind]:
            out.append((name, attr, fingerprint(getattr(mod, attr))))
    return tuple(out)


def served_correct(steps, ref):
    """Every block holds its OWN bytes at the moment its forward would run. The per-step
    comparison the whole port rests on — `served_after_backward` alone would let a block
    that was never loaded look fine because its storage never moved."""
    return all(s[3] == ref[s[1]] for s in steps if s[0] != "epoch" and s[1] in ref)


def pristine(model, kind):
    return {i: snapshot(model[i], kind) for i in range(len(model))
            if streamed_modules(model[i], kind)}


def swap_of(ring, n_blocks):
    return (list(ring.swap_list) if hasattr(ring, "swap_list")
            else list(range(ring.swap_from, n_blocks)))


# --------------------------------------------------------------------------- models -------
def make_streamed(kind, in_f, out_f, dev):
    """A real quantised Linear of the kind each ring streams, holding real quantised bytes."""
    if kind == "int8":
        m = ConvRotInt8Linear(in_f, out_f, bias=False, rot=256, compute_dtype=torch.bfloat16)
        m = m.to(dev)
        with torch.no_grad():
            m.qdata.copy_(torch.randint(-127, 128, (out_f, in_f), dtype=torch.int8, device=dev))
            m.wscale.copy_(torch.randn(out_f, 1, device=dev) * 1e-3)
        return m
    if kind == "hqq":
        m = HQQ4bitLinear(in_f, out_f, bias=False, compute_dtype=torch.bfloat16).to(dev)
        m.load_dense(torch.randn(out_f, in_f, device=dev) * 0.02, device=dev)
        return m
    from bitsandbytes.nn import Linear4bit, Params4bit
    m = Linear4bit(in_f, out_f, bias=False, quant_type="nf4",
                   compute_dtype=torch.bfloat16).to(dev)
    # The family's path: a dense Params4bit whose quantization happens on the .to(cuda) move.
    m.weight = Params4bit(torch.randn(out_f, in_f, device=dev) * 0.02,
                          requires_grad=False, quant_type="nf4").to(dev)
    return m


def build_model(kind, n_blocks, in_f, out_f, dev, seed=0, skip_at=None, static_f=512):
    """A synthetic block set. Every block carries two streamed quantised Linears at the real
    widths, the static machinery a real block has (a norm, an AdaLN Linear) — moved by
    move_static_weights_to_gpu, never by the ring — and a grad-requiring `probe` Linear.
    Chaining `probe` over the blocks is what gives the backward hooks a graph to fire on;
    the quantised Linears' forwards are never called, only their bindings are inspected.

    `static_f` is the width of those three, and it is scenery: the ring never inspects their
    bytes. At H3's 14336 each block carried 0.82 GB of fp32 in `adaln` and another 0.82 in
    `probe` — 13.2 GB per model, against the 1.2 GB of quantised tensors that are the actual
    subject — and building that was the bulk of the run's wall clock. The streamed Linears
    keep their real size, because that is what the ring moves, compares and prices.

    `skip_at` leaves that block with no quantised Linear at all: the mixed-tail case.
    """
    torch.manual_seed(seed)
    blocks = nn.ModuleList()
    for _ in range(n_blocks):
        blk = nn.Module()
        blk.norm = nn.LayerNorm(static_f).to(dev)
        blk.adaln = nn.Linear(static_f, static_f).to(dev)
        blk.probe = nn.Linear(static_f, static_f).to(dev)
        if skip_at is None or len(blocks) != skip_at:
            blk.q_a = make_streamed(kind, in_f, out_f, dev)
            blk.q_b = make_streamed(kind, in_f, out_f, dev)
        blocks.append(blk)
    return blocks


def models_are_identical(a, b, kind):
    return all(snapshot(a[i], kind) == snapshot(b[i], kind) for i in range(len(a))
               if streamed_modules(a[i], kind))


# ------------------------------------------------------------------------ the loop --------
def run_loop(ring, model, kind, epochs, measure=False):
    """The training-loop surface, in order: wait_for_block before a block,
    submit_move_blocks_forward after it, then a real autograd backward over the chain.

    Returns the per-step record — epoch, block, which block sits in each slot, and the
    bytes every streamed tensor of that block holds at the moment its forward would run —
    plus the state the backward prefetch left the ring in.
    """
    steps = []
    for ep in range(epochs):
        x = torch.zeros(2, model[0].probe.in_features, device=ring.device)
        t0 = time.perf_counter()
        for i in range(len(model)):
            ring.wait_for_block(i)
            served = snapshot(model[i], kind)
            x = model[i].probe(x)
            ring.submit_move_blocks_forward(i)
            steps.append((ep, i, tuple(ring.loaded_block), served))
        if measure:
            torch.cuda.synchronize()
            steps.append(("epoch", ep, round((time.perf_counter() - t0) / len(model) * 1e3, 3)))
        x.sum().backward()
    grads_ok = all(model[i].probe.weight.grad is not None for i in range(len(model)))
    # The gradients exist only to prove the backward hooks fired; nothing downstream reads
    # them, so they come straight back off the card.
    for i in range(len(model)):
        model[i].probe.weight.grad = None
    return {"steps": steps,
            "after_backward": tuple(ring.loaded_block),
            "grads_ok": grads_ok,
            "served_after_backward": {i: snapshot(model[i], kind)
                                       for i in range(len(model))
                                       if streamed_modules(model[i], kind)}}


# --------------------------------------------------------------------- old implementations --
def load_old_classes(base, tmpdir):
    """Import the pre-refactor rings from git as a throwaway package.

    Two of the three are import-standalone (torch and logging only). The HQQ one does
    `from .hqq4 import HQQ4bitLinear`, so the package gets `hqq4` aliased to the LIVE
    family module — the same class the new ring sees. That is what makes this a ring
    comparison rather than a quantizer comparison: identical buffers, identical tensors,
    the only variable is the machinery moving them.
    """
    pkg = types.ModuleType("oldrings")
    pkg.__path__ = [tmpdir]
    sys.modules["oldrings"] = pkg
    sys.modules["oldrings.hqq4"] = importlib.import_module("fizgig.minimax.hqq4")
    out = {}
    for kind, path in OLD_FILES.items():
        r = subprocess.run(["git", "-C", REPO, "show", f"{base}:{path}"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git show {base}:{path} failed: {r.stderr.strip()[:200]}")
        file_name = os.path.basename(path)
        dest = os.path.join(tmpdir, file_name)
        with open(dest, "w") as f:
            f.write(r.stdout)
        mod_name = f"oldrings.{file_name[:-3]}"
        spec = importlib.util.spec_from_file_location(mod_name, dest)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        out[kind] = getattr(mod, OLD_CLASS[kind])
    return out


# --------------------------------------------------------------------------- phases -------
def phase_parity(rep, kind, cfg, old_cls):
    """Old ring vs new ring over identical block sets: construction, prepare, the walk,
    the backward, teardown. The record equality is the assertion — every step's slot
    contents AND every streamed tensor's bytes have to match, or the port changed
    behaviour."""
    new_cls = getattr(OFF, NEW_CLASS[kind])
    mA = build_model(kind, cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=7)
    mB = build_model(kind, cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=7)
    if not models_are_identical(mA, mB, kind):
        return rep.add(f"{kind}/models identical", False,
                       "the two seeded builds differ — nothing downstream means anything")
    rep.add(f"{kind}/models identical", True, f"{cfg.blocks} blocks × 2 {STREAMED_TYPE[kind]}")

    ref = pristine(mA, kind)
    r_old = old_cls(mA, cfg.tail, torch.device(cfg.dev), ring_size=cfg.ring_size)
    r_new = new_cls(mB, cfg.tail, torch.device(cfg.dev), ring_size=cfg.ring_size)
    # The old int8 ring kept only `swap_from` and re-derived the tail everywhere; the port
    # gave it a `swap_list` like the other two. Compare the tail itself, not the attribute.
    same = (swap_of(r_old, cfg.blocks) == swap_of(r_new, cfg.blocks)
            and r_old.n_swap == r_new.n_swap and r_old.ring_size == r_new.ring_size)
    rep.add(f"{kind}/construction parity", same,
            f"swap_list={swap_of(r_new, cfg.blocks)[:4]}{'…' if cfg.blocks > cfg.tail + 4 else ''} "
            f"n_swap={r_new.n_swap} ring={r_new.ring_size}")

    r_old.move_static_weights_to_gpu()
    r_new.move_static_weights_to_gpu()

    # Each ring's own card footprint: the high-water mark across its life, less what was
    # already allocated when it began. staged_gb is host RAM; this is the VRAM side. Both
    # branches start from an identical pair of seeded builds and the second takes its
    # baseline with the first ring still resident, so the models' weights and the other
    # ring cancel out of the difference — what is left is the ring plus its own walk.
    dev = torch.device(cfg.dev)
    torch.cuda.reset_peak_memory_stats(dev)
    live_old = torch.cuda.memory_allocated(dev)
    r_old.prepare()
    prepared_old, staged_old = tuple(r_old.loaded_block), r_old.staged_gb
    a = run_loop(r_old, mA, kind, cfg.epochs, measure=True)
    peak_old = torch.cuda.max_memory_allocated(dev) - live_old

    torch.cuda.reset_peak_memory_stats(dev)
    live_new = torch.cuda.memory_allocated(dev)
    r_new.prepare()
    prepared_new, staged_new = tuple(r_new.loaded_block), r_new.staged_gb
    b = run_loop(r_new, mB, kind, cfg.epochs, measure=True)
    peak_new = torch.cuda.max_memory_allocated(dev) - live_new

    # Only meaningful once the block masters exist — at construction both are 0.0.
    rep.add(f"{kind}/staged_gb parity", abs(staged_old - staged_new) < 1e-9,
            f"{staged_new:.3f} GB staged across {r_new.n_swap} blocks")
    rep.add(f"{kind}/prepare parity", prepared_old == prepared_new,
            f"slots after prepare = {list(prepared_new)}")
    rep.add(f"{kind}/peak CUDA parity", peak_old == peak_new,
            f"{peak_old / 2 ** 30:.3f} GiB over the pre-ring baseline on both sides — ring "
            f"slots plus the walk's own allocations, the models cancelled out")
    steps_a = [s for s in a["steps"] if s[0] != "epoch"]
    steps_b = [s for s in b["steps"] if s[0] != "epoch"]
    rep.add(f"{kind}/walk parity", steps_a == steps_b,
            f"{len(steps_b)} steps compared (slot contents + tensor bytes)")
    rep.add(f"{kind}/served bytes correct",
            b["served_after_backward"] == ref and a["served_after_backward"] == ref,
            "every block held its own weights after the backward prefetch")
    rep.add(f"{kind}/own bytes at its own turn",
            served_correct(steps_b, ref) and served_correct(steps_a, ref),
            f"{len(steps_b)} steps checked against the pristine bytes")
    rep.add(f"{kind}/backward fired", a["grads_ok"] and b["grads_ok"],
            "grads reached every block, so the full-backward hooks ran")
    rep.add(f"{kind}/backward parity", a["after_backward"] == b["after_backward"],
            f"slots after backward = {b['after_backward']}")
    ms_a = [s[2] for s in a["steps"] if s[0] == "epoch"]
    ms_b = [s[2] for s in b["steps"] if s[0] == "epoch"]
    rep.note(f"{kind}/step time", f"old {ms_a[-1]} ms  new {ms_b[-1]} ms  "
                                   f"({cfg.in_f}×{cfg.out_f} × 2 linears)")

    r_old.release()
    r_new.release()
    rep.add(f"{kind}/teardown parity",
            (r_new.remove_handles == []
             and tuple(r_new.loaded_block) == tuple(r_old.loaded_block)
             and r_new.remove_handles == r_old.remove_handles),
            f"hooks removed, slot bookkeeping cleared identically "
            f"({r_new.loaded_block})")
    # Only the streamed blocks get re-bound: an unstreamed block's weights stay CUDA-resident
    # on purpose, and release() has no business touching them. This is the post-condition
    # whole-model parking depends on (a module must point at its own bytes, CPU or ring).
    rep.add(f"{kind}/teardown rebinds the streamed blocks",
            all(not getattr(m, at).is_cuda
                for i in r_new._ranked for _, m in streamed_modules(mB[i], kind)
                for at in STREAMED_ATTRS[kind]),
            f"{len(r_new._ranked)} streamed blocks back on CPU, "
            f"{cfg.blocks - len(r_new._ranked)} unstreamed left resident")


def phase_set_pricing(rep, cfg):
    """The int8 ring's one capability addition: `swap_from` as an explicit set of block
    indices, which the other two rings always took. Two claims, both measured through real
    H2D copies — that a set which happens to be a tail behaves exactly like the int, and
    that an arbitrary scattered set prices, prefetches and serves like a tail of its own."""
    new_cls = OFF.Int8RingOffloader
    tail = cfg.blocks - 3
    mA = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=11)
    mB = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=11)
    mC = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=11)
    ref_a, ref_c = pristine(mA, "int8"), pristine(mC, "int8")

    r_int = new_cls(mA, tail, torch.device(cfg.dev), ring_size=cfg.ring_size)
    r_set = new_cls(mB, list(range(tail, cfg.blocks)), torch.device(cfg.dev),
                    ring_size=cfg.ring_size)
    rep.add("set/identical to the int path",
            (list(r_set.swap_list) == list(r_int.swap_list)
             and r_set.n_swap == r_int.n_swap
             and r_set.staged_gb == r_int.staged_gb),
            f"n_swap={r_set.n_swap} staged={r_set.staged_gb:.4f} GB")
    for r in (r_int, r_set):
        r.move_static_weights_to_gpu()
        r.prepare()
    a = run_loop(r_int, mA, "int8", cfg.epochs, measure=True)
    b = run_loop(r_set, mB, "int8", cfg.epochs, measure=True)
    rep.add("set/walk identical to the int path",
            [s for s in a["steps"] if s[0] != "epoch"] == [s for s in b["steps"] if s[0] != "epoch"],
            "same slots, same bytes, same order")

    scattered = [0, (cfg.blocks // 2), cfg.blocks - 1]
    r_scat = new_cls(mC, iter(scattered), torch.device(cfg.dev), ring_size=cfg.ring_size)
    rep.add("set/ranks the streamed blocks it was given",
            r_scat._ranked == sorted(scattered) and r_scat.n_swap == len(scattered),
            f"_ranked={r_scat._ranked} n_swap={r_scat.n_swap} "
            f"(ring_size {r_scat.ring_size}, one prefetch hop = {r_scat.ring_size} ranks)")
    r_scat.move_static_weights_to_gpu()
    r_scat.prepare()
    c = run_loop(r_scat, mC, "int8", cfg.epochs, measure=True)
    rep.add("set/scattered blocks serve their own bytes",
            c["served_after_backward"] == ref_c and served_correct(c["steps"], ref_c),
            f"{len(scattered)} streamed ranks ({scattered}), "
            f"{sum(1 for s in c['steps'] if s[0] != 'epoch')} steps, no cross-talk")
    ms = [s[2] for s in c["steps"] if s[0] == "epoch"]
    rep.note("set/step time", f"scattered {ms[-1]} ms vs contiguous-tail "
                               f"{[s[2] for s in b['steps'] if s[0] == 'epoch'][-1]} ms")
    # A block outside the set must be a no-op, not a KeyError: the rings' own guard.
    before = tuple(r_scat.loaded_block)
    r_scat.wait_for_block(1)
    r_scat.submit_move_blocks_forward(1)
    rep.add("set/unstreamed block is a no-op", tuple(r_scat.loaded_block) == before,
            "wait_for_block/submit on an unstreamed index change nothing")
    # Teardown, like every phase does: each registered backward hook closes over the ring and
    # the ring holds every block, so an unreleased ring leaves its model in a reference cycle.
    for r in (r_int, r_set, r_scat):
        r.release()


def phase_mixed_tail(rep, cfg, old_cls):
    """A streamed block carrying no quantised Linear. The old int8 ring counted `n_swap`
    from the blocks that HAVE sources but assigned ranks positionally from `swap_from`, so
    the two disagree the moment a source-free block sits in the tail: prepare() walks into
    a block index that was never collected. The port ranks only source-bearing blocks, so
    the arithmetic cannot skew. H3 never produces this shape — every block has the same
    Linears — which is exactly why it was never measured."""
    new_cls = OFF.Int8RingOffloader
    skip = cfg.blocks - 2
    tail = skip - 1
    mNew = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=13, skip_at=skip)
    ref = pristine(mNew, "int8")
    r = new_cls(mNew, tail, torch.device(cfg.dev), ring_size=cfg.ring_size)
    want = [i for i in range(tail, cfg.blocks) if i != skip]
    rep.add("mixed/new ranks only source-bearing blocks",
            r._ranked == want and r.n_swap == len(want),
            f"_ranked={r._ranked} n_swap={r.n_swap} (source-free block {skip} excluded)")
    r.move_static_weights_to_gpu()
    r.prepare()
    c = run_loop(r, mNew, "int8", cfg.epochs, measure=True)
    rep.add("mixed/new serves every streamed block correctly",
            c["served_after_backward"] == ref and served_correct(c["steps"], ref),
            f"{len(ref)} blocks with sources, all correct over {cfg.epochs} epochs")
    before = tuple(r.loaded_block)
    r.wait_for_block(skip)
    rep.add("mixed/source-free block is a no-op", tuple(r.loaded_block) == before,
            f"wait_for_block({skip}) loads nothing")

    mOld = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=13, skip_at=skip)
    ro = old_cls(mOld, tail, torch.device(cfg.dev), ring_size=cfg.ring_size)
    rep.note("mixed/old n_swap", f"{ro.n_swap} (new: {r.n_swap}) — the old count already "
                                 f"excluded block {skip}")
    try:
        ro.move_static_weights_to_gpu()
        ro.prepare()
        run_loop(ro, mOld, "int8", 1)
        rep.note("mixed/old prepare", "succeeded — compare its served bytes against the new "
                                      "ring's before trusting the equivalence argument")
    except Exception as e:
        rep.note("mixed/old prepare", f"{type(e).__name__}: {str(e)[:120]} — the documented "
                                      f"divergence, and the reason the port ranks explicitly")
    # Both rings had hooks registered before the old one walked into the block it never
    # collected, so both models are cyclic until they come off (see phase_set_pricing).
    r.release()
    ro.release()


def phase_pin_guard(rep, cfg):
    """The #175 branch, exercised on hardware: staging from ordinary RAM. Every H2D copy
    goes synchronous, the prefetch overlap is gone, and correctness must not move."""
    m = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=17)
    ref = pristine(m, "int8")
    r = OFF.Int8RingOffloader(m, cfg.blocks - 3, torch.device(cfg.dev), ring_size=cfg.ring_size)
    r._pin_failed = True
    r.move_static_weights_to_gpu()
    r.prepare()
    rep.add("pin/unpinned staging selected",
            all(not f.is_pinned() for f in r.cpu_flat.values()),
            f"{len(r.cpu_flat)} block masters, all pageable")
    c = run_loop(r, m, "int8", cfg.epochs, measure=True)
    rep.add("pin/unpinned walk still correct", c["served_after_backward"] == ref,
            f"step time {[s[2] for s in c['steps'] if s[0] == 'epoch'][-1]} ms")

    m2 = build_model("int8", cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=17)
    r2 = OFF.Int8RingOffloader(m2, cfg.blocks - 3, torch.device(cfg.dev), ring_size=cfg.ring_size)
    r2.move_static_weights_to_gpu()
    r2.prepare()
    rep.note("pin/natural state", f"{sum(1 for f in r2.cpu_flat.values() if f.is_pinned())}"
                                  f"/{len(r2.cpu_flat)} masters page-locked "
                                  f"({'guard armed' if not r2._pin_failed else 'guard fired'})")
    r.release()
    r2.release()


def phase_picker(rep, cfg):
    """create_ring_offloader on real CUDA tensors: the dispatch each family now calls, the
    card it derives, the refusal when nothing streams, and the door register_ring_offloader
    leaves open for a base the layer has never seen.

    Toy geometry on purpose: the entry point picks by module TYPE and reads the card off the
    model's own tensors, and neither depends on how wide the blocks are. At --h3-sized this
    phase would build three 14 GB models to assert three dispatch lines.
    """
    pin, pout = 512, 1024
    for kind in ("int8", "nf4", "hqq"):
        m = build_model(kind, 3, pin, pout, cfg.dev, seed=19)
        r = OFF.create_ring_offloader(m, 1, ring_size=cfg.ring_size)
        # The card the model's tensors actually live on — that is what _ring_device has to
        # find. Comparing against the script's own torch.device("cuda") would never match:
        # it carries no index, and a derived device always does.
        on = next(t.device for t in m.parameters() if t.is_cuda)
        ok = (isinstance(r, getattr(OFF, NEW_CLASS[kind]))
              and r.device.type == on.type and r.device.index in (None, on.index))
        rep.add(f"picker/dispatches {STREAMED_TYPE[kind]}", ok,
                f"→ {NEW_CLASS[kind]} on {r.device} (model on {on}), n_swap={r.n_swap}")
        r.move_static_weights_to_gpu()
        r.prepare()
        r.release()

    dense = nn.ModuleList()
    for _ in range(3):
        blk = nn.Module()
        blk.q_a = nn.Linear(pin, pout).to(cfg.dev)
        dense.append(blk)
    try:
        OFF.create_ring_offloader(dense, 0)
        rep.add("picker/refuses a base it cannot stream", False, "no exception raised")
    except RuntimeError as e:
        rep.add("picker/refuses a base it cannot stream", "no ring-streamable" in str(e),
                str(e)[:110])

    class FakeQuantLinear(nn.Module):
        """A base the shared layer has never heard of, shaped like the ones it has."""
        def __init__(self, in_f, out_f):
            super().__init__()
            self.register_buffer("qdata", torch.zeros(out_f, in_f, dtype=torch.int8))
            self.register_buffer("wscale", torch.zeros(out_f, 1, dtype=torch.float32))

    class FakeRing:
        kind, streamed_attr = "fake", "qdata"

        def __init__(self, blocks, swap_from, device, ring_size=2):
            self.blocks, self.swap_list, self.device = blocks, [swap_from], device
            self.n_swap, self.ring_size, self.staged_gb = 1, 1, 0.0
            self.remove_handles, self.loaded_block = [], [None]

    fake = "FakeQuantLinear"
    assert fake not in OFF._RING_BY_MODULE
    try:
        OFF.register_ring_offloader(fake, FakeRing)
        m = nn.ModuleList()
        for _ in range(2):
            blk = nn.Module()
            blk.q_a = FakeQuantLinear(pin, pout).to(cfg.dev)
            m.append(blk)
        r = OFF.create_ring_offloader(m, 1)
        rep.add("picker/registered base dispatches", isinstance(r, FakeRing),
                f"→ {type(r).__name__} on {r.device}")
    finally:
        OFF._RING_BY_MODULE.pop(fake, None)
    rep.add("picker/registration unwinds", fake not in OFF._RING_BY_MODULE,
            f"{len(OFF._RING_BY_MODULE)} built-in types: "
            f"{list(OFF._RING_BY_MODULE)}")


# ---------------------------------------------------------------------------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help="git revision the pre-refactor rings come from (default: the PR's merge base)")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--in-features", dest="in_f", type=int, default=None)
    ap.add_argument("--out-features", dest="out_f", type=int, default=None)
    ap.add_argument("--h3-sized", action="store_true",
                    help="H3's real widths (5376 hidden × 14336 ffn) instead of 1024×1024")
    ap.add_argument("--ring-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--tail", type=int, default=None,
                    help="stream from this block index (default: last three)")
    ap.add_argument("--only", choices=["int8", "nf4", "hqq", "set", "mixed", "pin", "picker"],
                    action="append", help="run a subset")
    ap.add_argument("--no-differential", action="store_true",
                    help="skip the old-vs-new phases and check absolute correctness only")
    cfg = ap.parse_args()

    if not torch.cuda.is_available():
        print("This script verifies H2D block streaming: it needs a CUDA card and there is "
              "none here. checks/ covers the CPU-side logic.")
        return 3
    cfg.dev = torch.device("cuda")
    if cfg.h3_sized:
        cfg.in_f, cfg.out_f = cfg.in_f or 5376, cfg.out_f or 14336
    else:
        cfg.in_f, cfg.out_f = cfg.in_f or 1024, cfg.out_f or 1024
    cfg.tail = cfg.tail if cfg.tail is not None else max(0, cfg.blocks - 3)
    only = set(cfg.only or [])
    want = lambda k: not only or k in only

    free, total = torch.cuda.mem_get_info()
    print(f"card            {torch.cuda.get_device_name(0)}  "
          f"({free / 2**30:.1f} of {total / 2**30:.1f} GiB free)")
    # The rings are written against torch.cuda, which on a ROCm build IS HIP — the same
    # script, the same assertions, so say which backend the figures came from.
    backend = (f"hip {torch.version.hip}" if torch.version.hip
               else f"cuda {torch.version.cuda}")
    print(f"torch           {torch.__version__} ({backend})   bnb "
          f"{importlib.import_module('bitsandbytes').__version__}")
    print(f"plan            {cfg.blocks} blocks × 2 linears {cfg.in_f}×{cfg.out_f} "
          f"(statics 512), tail from {cfg.tail}, ring {cfg.ring_size}, "
          f"{cfg.epochs} epochs")
    print(f"comparing       new rings against {cfg.base}\n")

    rep = Report()
    old = {}
    # The pre-refactor sources are unpacked into a throwaway package and removed on exit — a
    # diagnostics run has no business leaving copies of the repo's history on the machine it
    # happened to run on.
    with tempfile.TemporaryDirectory(prefix="oldrings_") as tmpdir:
        if not cfg.no_differential:
            try:
                old = load_old_classes(cfg.base, tmpdir)
            except Exception as e:
                print(f"  old implementations unavailable ({type(e).__name__}: {e}) — "
                      f"running absolute checks only\n")
                old = {}
        else:
            print("  differential phases skipped (--no-differential)\n")

        def phase(title, fn, *args):
            """Print the heading, run the phase, then take the memory back. A registered
            backward hook closes over the ring, and the ring holds every block: a model whose
            rings were never released sits in a reference cycle, and a run that allocates CUDA
            tensors rather than Python containers can reach the end of the plan without ever
            triggering the gc pass that would break it. (--h3-sized OOMed at 92 GiB this way,
            three phases that skipped release() carrying ~77 GiB between them.)"""
            print(title)
            fn(rep, *args)
            gc.collect()
            torch.cuda.empty_cache()

        if old:
            if want("int8"):
                phase("int8 ring — old vs new", phase_parity, "int8", cfg, old["int8"])
            if want("nf4"):
                phase("NF4 ring — old vs new", phase_parity, "nf4", cfg, old["nf4"])
            if want("hqq"):
                phase("HQQ 4-bit ring — old vs new", phase_parity, "hqq", cfg, old["hqq"])
            if want("mixed"):
                phase("mixed tail (the documented divergence)", phase_mixed_tail, cfg,
                      old["int8"])
        else:
            print("absolute correctness only — new rings")
            for kind in ("int8", "nf4", "hqq"):
                if not want(kind):
                    continue
                m = build_model(kind, cfg.blocks, cfg.in_f, cfg.out_f, cfg.dev, seed=7)
                ref = pristine(m, kind)
                r = getattr(OFF, NEW_CLASS[kind])(m, cfg.tail, torch.device(cfg.dev),
                                                  ring_size=cfg.ring_size)
                r.move_static_weights_to_gpu()
                r.prepare()
                c = run_loop(r, m, kind, cfg.epochs)
                rep.add(f"{kind}/served bytes correct",
                        c["served_after_backward"] == ref and c["grads_ok"],
                        f"{len(ref)} streamed blocks over {cfg.epochs} epochs + backward")
                r.release()
                gc.collect()
                torch.cuda.empty_cache()

        if want("set"):
            phase("explicit block sets (the int8 ring's capability addition)",
                  phase_set_pricing, cfg)
        if want("pin"):
            phase("unpinned staging (the #175 guard, on hardware)", phase_pin_guard, cfg)
        if want("picker"):
            phase("the shared entry point", phase_picker, cfg)

    bad = rep.failed
    print(f"\n{len(rep.rows) - len(bad)} passed, {len(bad)} failed")
    for phase, _, detail in bad:
        print(f"  FAILED {phase}" + (f" — {detail}" if detail else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
