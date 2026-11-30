"""Exponential moving average of a trainable adapter — shared by the MiniMax H3 and Krea 2
trainers. Checkpoints and previews are saved from the average; training always runs on the
raw weights (swap_in / swap_out bracket a save or a preview).

Measured on MiniMax H3 (9 Sep 2026, 4-way A/B, 50 epochs, same seed): decay 0.98 sat five
likeness points above EMA-off on the late epochs with half the epoch-to-epoch spread; 0.99
smoothed without lifting the level; 0.995 lagged the run and finished below off."""
import torch


class EMAWeights:
    """Exponential moving average of the trainable adapter — the smooth center of a rough
    trajectory.

    High static LRs take big Adam strides that zigzag around the good solution; the raw
    weights at any single step are one corner of the zigzag, and that roughness reads as
    distortion in samples. The EMA is the running average of the path, so what gets SAVED
    (and previewed) is the center the strides orbit — the standard diffusion-training cure
    for exactly this. Training itself always runs on the raw weights: swap_in/swap_out
    bracket saves and previews only.

    Decay ramps in as min(decay, (1+n)/(10+n)) so the first steps track the weights closely
    instead of anchoring to the zero init. Shadow is fp32 (the adapter is small).

    on_cpu: the shadow lives in system memory (#422: LoKR factor 8's is 0.8 GB, the difference between fitting a 16 GB
    card and spilling past it). Each update copies the weights into a pinned buffer without waiting and averages them
    on a background thread while the next step trains: the same numbers as on the GPU. sync() waits for it; everything
    that reads the shadow calls it."""

    def __init__(self, network, decay: float, ramp: int = 10, on_cpu: bool = False):
        self.decay = float(decay)
        self.ramp = int(ramp)        # decay ramps in as min(decay, (1+n)/(ramp+n)); 10 = the default
        self.n = 0
        self.params = [p for p in network.parameters() if p.requires_grad]
        self.on_cpu = bool(on_cpu) and any(p.is_cuda for p in self.params)
        self._job = None
        if self.on_cpu:
            from concurrent.futures import ThreadPoolExecutor
            self.shadow = [p.detach().to("cpu", torch.float32, copy=True) for p in self.params]
            self._stage = [torch.empty(p.shape, dtype=p.dtype, pin_memory=True) for p in self.params]
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ema")
        else:
            self.shadow = [p.detach().clone().float() for p in self.params]
        self._backup = None

    def sync(self):
        """Wait for a background update (on_cpu) to land in the shadow."""
        job, self._job = self._job, None
        if job is not None:
            job.result()

    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (self.ramp + self.n))
        if not self.on_cpu:
            for s, p in zip(self.shadow, self.params):
                s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)
            return
        self.sync()                           # the staging buffers are free again
        for st, p in zip(self._stage, self.params):
            st.copy_(p.detach(), non_blocking=True)
        done = torch.cuda.Event()
        done.record()

        def _avg():
            done.synchronize()
            with torch.no_grad():
                for s, st in zip(self.shadow, self._stage):
                    s.mul_(d).add_(st if st.dtype == torch.float32 else st.float(), alpha=1.0 - d)
        self._job = self._pool.submit(_avg)

    @torch.no_grad()
    def swap_in(self):
        """Put the averaged weights into the live network (for a save or a preview).

        The raw-weight backup lives on CPU: swap_in brackets previews, and a clip preview
        is exactly when GPU headroom is scarcest — a GPU-resident backup (~0.6 GB at LoKR
        factor 8) was part of what tipped 32 GB cards back into the Windows VRAM spill."""
        self.sync()
        self._backup = [p.detach().to("cpu", copy=True) for p in self.params]
        for s, p in zip(self.shadow, self.params):
            p.data.copy_(s.to(p.device, p.dtype))

    @torch.no_grad()
    def swap_out(self):
        """Restore the raw training weights. Must always pair with swap_in."""
        for b, p in zip(self._backup, self.params):
            p.data.copy_(b.to(p.device, p.dtype))
        self._backup = None

    def state_dict(self):
        self.sync()
        return {"n": self.n, "decay": self.decay,
                "shadow": [s.detach().cpu() for s in self.shadow]}

    def load_state_dict(self, sd):
        self.sync()
        self.n = int(sd["n"])
        if len(sd["shadow"]) != len(self.shadow):
            raise ValueError(f"EMA state has {len(sd['shadow'])} tensors, network has "
                             f"{len(self.shadow)} — different run configuration?")
        self.shadow = [t.to(s.device, torch.float32) for t, s in zip(sd["shadow"], self.shadow)]
