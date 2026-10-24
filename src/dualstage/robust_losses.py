"""Noise-robust training terms for soft multi-label targets (NEXT_STEPS_classification_sota.md items 3 and 5).

All take logits z (B, K), soft targets y (B, K) in [0, 1] and per-cell weights w (B, K) (0 = masked cell), and
return the w-weighted mean over the batch and labels, the same reduction as the trainer's main BCE
(`(bce(z, y, reduction="none") * w).mean()`), so lambdas and mixes are comparable in the same units.

- GCE  (`mala`)   generalised cross-entropy, Zhang & Sabuncu, NeurIPS 2018, soft-binary form.
- ASL  (`genet`)  asymmetric loss, Ridnik et al., ICCV 2021 (https://arxiv.org/abs/2009.14119).
- ELR  (`wallaroo`) early-learning regularisation, Liu et al., NeurIPS 2020, binary form with a per-study,
                  per-label EMA target buffer (`ElrTargets`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gce_loss(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor, q: float = 0.7) -> torch.Tensor:
    """y (1 - s^q)/q + (1-y) (1 - (1-s)^q)/q. q -> 0 recovers BCE, q = 1 is MAE. Computed through logsigmoid so
    s^q stays finite and differentiable at saturated logits."""
    if not 0.0 < q <= 1.0:
        raise ValueError(f"GCE q must be in (0, 1], got {q}")
    z, y, w = z.float(), y.float(), w.float()
    sq = torch.exp(q * F.logsigmoid(z))            # s^q
    nq = torch.exp(q * F.logsigmoid(-z))           # (1-s)^q
    return ((y * (1.0 - sq) + (1.0 - y) * (1.0 - nq)) / q * w).mean()


def asl_loss(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor, gamma_neg: float = 4.0, gamma_pos: float = 0.0,
             clip: float = 0.05, eps: float = 1e-8) -> torch.Tensor:
    """-[y (1-s)^g+ log s + (1-y) s_m^g- log(1 - s_m)], s_m = max(s - clip, 0) (probability shifting).

    Soft targets enter as the weights y / 1-y, like BCE's. The focusing weights keep their gradient (the reference
    implementation's default `disable_torch_grad_focal_loss=False`)."""
    z, y, w = z.float(), y.float(), w.float()
    s = torch.sigmoid(z)
    log_p = F.logsigmoid(z)
    if clip > 0:
        one_minus_sm = (1.0 - s + clip).clamp(max=1.0)                # 1 - max(s - clip, 0)
        log_n = torch.log(one_minus_sm.clamp_min(eps))
        sm = 1.0 - one_minus_sm
    else:
        log_n = F.logsigmoid(-z)
        sm = s
    lp = y * log_p * ((1.0 - s) ** gamma_pos if gamma_pos > 0 else 1.0)
    ln = (1.0 - y) * log_n * (sm ** gamma_neg if gamma_neg > 0 else 1.0)
    return (-(lp + ln) * w).mean()


class ElrTargets:
    """Per-study, per-label EMA of the model's own sigmoid predictions, t <- beta t + (1-beta) s (detached).

    Indexed by the cache ROW of the study (the trainer's `sel`), which is stable across epochs and resumes. A cell's
    first visit sets t = s instead of blending with an arbitrary init: in Liu et al.'s softmax form a zero target
    contributes nothing (log(1 - 0) = 0), but in the binary form [t, 1-t] a zero t would be a confident NEGATIVE
    target, so the first-visit copy is the bias-free analogue. `state_dict` goes into resume.pt.
    """

    def __init__(self, n_rows: int, n_labels: int, beta: float = 0.7) -> None:
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"ELR beta must be in [0, 1), got {beta}")
        self.beta = float(beta)
        self.t = torch.zeros(n_rows, n_labels, dtype=torch.float32)
        self.seen = torch.zeros(n_rows, dtype=torch.bool)

    def blended(self, rows: np.ndarray, s: torch.Tensor) -> torch.Tensor:
        """-> the updated targets for these rows (B, K) on s.device, NOT yet written back (see `commit`)."""
        r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
        s = s.detach().float()
        old = self.t[r].to(s.device)
        seen = self.seen[r].to(s.device).unsqueeze(1)
        return torch.where(seen, self.beta * old + (1.0 - self.beta) * s, s)

    def commit(self, rows: np.ndarray, t_new: torch.Tensor) -> None:
        r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
        self.t[r] = t_new.detach().float().cpu()
        self.seen[r] = True

    def state_dict(self) -> dict:
        return {"t": self.t.clone(), "seen": self.seen.clone(), "beta": self.beta}

    def load_state_dict(self, sd: dict) -> None:
        if tuple(sd["t"].shape) != tuple(self.t.shape):
            raise ValueError(f"ELR buffer shape {tuple(sd['t'].shape)} != {tuple(self.t.shape)}")
        self.t = sd["t"].detach().float().cpu().clone()
        self.seen = sd["seen"].detach().bool().cpu().clone()
        self.beta = float(sd["beta"])

    def coverage(self) -> float:
        return float(self.seen.float().mean())


def elr_term(z: torch.Tensor, t: torch.Tensor, w: torch.Tensor, clamp: float = 1e-4) -> torch.Tensor:
    """mean(w * log(1 - (s t + (1-s)(1-t)))), Liu et al. 2020 binary form. NEGATIVE-valued; minimising it pushes s
    toward the side of 0.5 the target t is on. s is clamped to [clamp, 1-clamp] (as the reference does) and the
    log argument to >= clamp."""
    s = torch.sigmoid(z.float()).clamp(clamp, 1.0 - clamp)
    t = t.float()
    inner = s * t + (1.0 - s) * (1.0 - t)
    return (torch.log((1.0 - inner).clamp_min(clamp)) * w.float()).mean()
