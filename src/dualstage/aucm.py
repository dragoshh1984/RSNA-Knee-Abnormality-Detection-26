"""AUC-margin (AUC-M) min-max loss for multi-label soft targets (NEXT_STEPS_classification_sota.md item 2, `paca`).

Yuan et al., "Large-scale Robust Deep AUC Maximization", ICCV 2021 (https://arxiv.org/abs/2012.03173), the loss
LibAUC ships as `AUCMLoss`. Per label k, with s = sigmoid score, p = the label's training prevalence, m = margin:

    L_k = (1-p) E[y (s-a)^2] + p E[(1-y) (s-b)^2]
          + 2 alpha (p(1-p) m + E[p (1-y) s - (1-p) y s]) - p(1-p) alpha^2

min over (model, a, b), MAX over alpha >= 0. Because the auxiliary scalars absorb the pairwise structure, every term
is a per-sample expectation: it needs no positive/negative pairs, so batch 4 works and no memory bank is needed.

Two adaptations, both to be stated wherever results are reported:
- **Soft targets.** Our targets are graded means in [0, 1], not 0/1; they enter as weights y and 1-y on the positive
  and negative terms. The per-cell loss weights w (gold 3.0, confidence-scaled report cells, 0 = masked) multiply
  every expectation, exactly as they multiply the BCE.
- **Optimiser.** a, b live in an AdamW group (wd 0) of the model optimiser; alpha is NOT in the optimiser and is
  updated by sign-flipped SGD (gradient ascent) then clamped at 0 (`ascend_alpha`). LibAUC's PESG treats all of
  them with one proximal SGD; this is a simplification of PESG.

a and b are initialised lazily from the first batch (their closed-form minimisers E[y s]/E[y], E[(1-y) s]/E[1-y]),
because LibAUC's zero init would make the square terms pull every score of a converged warm start toward 0 until
a, b caught up. alpha starts at 0 like LibAUC's.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class AUCMLoss(nn.Module):
    """Per-label AUC-M with its own (a, b, alpha). ``prevalence`` (K,) from this fold's TRAIN soft targets."""

    def __init__(self, prevalence: np.ndarray, margin: float = 1.0) -> None:
        super().__init__()
        p = torch.as_tensor(np.asarray(prevalence, np.float64), dtype=torch.float32)
        if p.ndim != 1 or not bool(((p > 0) & (p < 1)).all()):
            raise ValueError(f"AUCM prevalence must be a (K,) vector strictly inside (0, 1), got {p.tolist()}")
        self.margin = float(margin)
        self.register_buffer("p", p)
        self.register_buffer("initialised", torch.zeros((), dtype=torch.bool))
        k = p.shape[0]
        self.a = nn.Parameter(torch.zeros(k))
        self.b = nn.Parameter(torch.zeros(k))
        self.alpha = nn.Parameter(torch.zeros(k))      # maximised: excluded from the optimiser, see ascend_alpha

    @torch.no_grad()
    def _lazy_init(self, s: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
        wp, wn = w * y, w * (1.0 - y)
        a0 = (wp * s).sum(0) / wp.sum(0).clamp_min(1e-6)
        b0 = (wn * s).sum(0) / wn.sum(0).clamp_min(1e-6)
        # a label with no positive (negative) mass in the first batch starts at 0.5; Adam moves it from there
        self.a.copy_(torch.where(wp.sum(0) > 0, a0, torch.full_like(a0, 0.5)))
        self.b.copy_(torch.where(wn.sum(0) > 0, b0, torch.full_like(b0, 0.5)))
        self.initialised.fill_(True)

    def forward(self, z: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """z (B, K) logits, y (B, K) soft targets, w (B, K) cell weights -> scalar (mean over labels)."""
        s = torch.sigmoid(z.float())
        y, w = y.float(), w.float()
        if not bool(self.initialised):
            self._lazy_init(s.detach(), y, w)
        p, m = self.p, self.margin
        pos = (w * y * (s - self.a) ** 2).mean(0)                      # E[y (s-a)^2], weighted
        neg = (w * (1.0 - y) * (s - self.b) ** 2).mean(0)              # E[(1-y) (s-b)^2]
        cross = (w * (p * (1.0 - y) * s - (1.0 - p) * y * s)).mean(0)  # E[p (1-y) s - (1-p) y s]
        lk = ((1.0 - p) * pos + p * neg + 2.0 * self.alpha * (p * (1.0 - p) * m + cross)
              - p * (1.0 - p) * self.alpha ** 2)
        return lk.mean()

    def ab_params(self) -> list[nn.Parameter]:
        return [self.a, self.b]

    @torch.no_grad()
    def ascend_alpha(self, lr: float, grad_scale: float = 1.0) -> bool:
        """Gradient ASCENT on alpha, then clamp >= 0. -> False (no update) when the grad is missing or non-finite.

        ``grad_scale``: the GradScaler's current scale (alpha is not in the optimiser, so `scaler.unscale_` never
        touches its grad). The step uses the PER-LABEL gradient, i.e. the grad of the label-mean loss times K, so
        ``lr`` does not depend on the number of labels."""
        g = self.alpha.grad
        if g is None:
            return False
        g = g / grad_scale * self.alpha.numel()
        if not bool(torch.isfinite(g).all()):
            self.alpha.grad = None
            return False
        self.alpha.add_(lr * g).clamp_(min=0.0)
        self.alpha.grad = None
        return True

    @torch.no_grad()
    def report(self) -> dict[str, float]:
        al = self.alpha.detach().float()
        return {"aucm_alpha_mean": float(al.mean()), "aucm_alpha_min": float(al.min()),
                "aucm_alpha_max": float(al.max()), "aucm_a_mean": float(self.a.detach().mean()),
                "aucm_b_mean": float(self.b.detach().mean()),
                "aucm_a_minus_b_mean": float((self.a - self.b).detach().mean())}
