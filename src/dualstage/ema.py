"""Exponential moving average of the MODEL WEIGHTS (user request, 2026-09-18).

    theta_ema(t) = (1 - alpha) * theta(t) + alpha * theta_ema(t - 1)

i.e. `alpha` is the decay applied to the accumulator, so 0.999 keeps a long memory and 0.9 a short one. This is the
shipped-weights EMA (timm's ModelEmaV2 idea), NOT `xview.EmaTeacher`, which exists to provide stop-gradient targets
for the consistency losses and is never evaluated or shipped.

Three details that decide whether it helps or silently misleads:

- **Buffers are averaged too, not copied.** For a CNN the BatchNorm `running_mean` / `running_var` ARE the model at
  eval time; averaging the weights while taking the last step's BN statistics gives a mismatched pair that can
  score far below either. Integer buffers (`num_batches_tracked`) are copied, since averaging them is meaningless.
- **Warm-up ramp.** A fresh accumulator initialised from step-0 weights needs ~1/(1-alpha) steps to forget them; at
  alpha 0.999 that is 1000 steps, which on 881 steps/epoch is most of the first epoch spent evaluating noise. The
  effective decay is therefore ramped: `min(alpha, (1 + step) / (10 + step))`.
- **It is evaluated, not assumed.** The trainer scores BOTH the live and the EMA weights every epoch and logs both,
  so the run itself measures whether the EMA helped rather than the choice being an act of faith.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class ModelEma:
    """Weight EMA with a warm-up ramp. `module` is a full, separate copy kept in eval mode."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.step = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    def _alpha(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.step) / (10.0 + self.step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        a = self._alpha()
        self.step += 1
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.is_floating_point():
                e.mul_(a).add_(m.detach().to(e.device, e.dtype), alpha=1.0 - a)
            else:
                e.copy_(m.detach())            # num_batches_tracked and friends: averaging is meaningless

    def state_dict(self) -> dict:
        return {"module": self.module.state_dict(), "decay": self.decay,
                "warmup": self.warmup, "step": self.step}

    def load_state_dict(self, sd: dict) -> None:
        self.module.load_state_dict(sd["module"])
        self.decay, self.warmup, self.step = float(sd["decay"]), bool(sd["warmup"]), int(sd["step"])
