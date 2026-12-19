"""The weights a save or a preview uses, when they aren't the ones training steps on.

Two things keep such weights: EMA (training/ema.py: a running average beside the training weights) and a
Schedule-Free optimizer (Prodigy + Schedule-Free, training/prodigy_plus.py: training steps on an interpolation, and
eval() puts the average into the model). Every save of the LoRA, every preview and every training map brackets its
work with swap_in() / swap_out() on this one object, so a new place that saves or previews gets both by calling it.
"""


def schedule_free(optimizer) -> bool:
    """True for an optimizer whose weights to save are its average, reached through eval() / train()."""
    if optimizer is None or not callable(getattr(optimizer, "eval", None)):
        return False
    return any(g.get("use_schedulefree") for g in getattr(optimizer, "param_groups", ()))


class EvalWeights:
    """swap_in(): the Schedule-Free average (optimizer.eval()), then the EMA's average on top of it; swap_out()
    undoes them in reverse. Pairs must not nest; swap_out() after a failed swap_in() is safe."""

    def __init__(self, optimizer=None, ema=None):
        self.optimizer = optimizer if schedule_free(optimizer) else None
        self.ema = ema
        self._in = []

    def __bool__(self):
        return self.optimizer is not None or self.ema is not None

    def swap_in(self):
        if self.optimizer is not None:
            self.optimizer.eval()
            self._in.append("sf")
        if self.ema is not None:
            self.ema.swap_in()
            self._in.append("ema")

    def swap_out(self):
        while self._in:
            if self._in.pop() == "ema":
                self.ema.swap_out()
            else:
                self.optimizer.train()


def eval_weights(optimizer, ema):
    """The trainer's EvalWeights, or None when the training weights are the ones to save (no EMA, no Schedule-Free):
    the call sites keep their `if x is not None:` guards."""
    ev = EvalWeights(optimizer, ema)
    return ev if ev else None
