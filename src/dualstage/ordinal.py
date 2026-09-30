"""CORAL ordinal supervision on the published report GRADES.

`report_labels_v2` does not carry binary labels. Every finding takes one of five graded values
`LEVELS` (no / unclear / mild / moderate / severe), and the production loss is a soft-target BCE
fitted directly to those numbers. That is a *calibration* target as well as a ranking one, and we
measured it to be the wrong calibration: against the 57 gold studies the grades run

    0.08 -> P(gold=1) 0.041   0.28 -> 0.136   0.68 -> 0.378   0.82 -> 0.688   0.94 -> 0.958

so soft BCE pulls every mild mention toward 0.68 when its real rubric rate is 0.378, and holds it
there — `sigmoid(z) -> y` is the unique minimiser of BCE at a soft target.

CORAL (Cao, Mirjalili & Raschka 2020, "Rank-consistent ordinal regression") keeps the model's
single scalar per finding and learns K-1 thresholds instead, supervising only

    P(grade > k) = sigmoid(z - b_k),    k = 0 .. K-2

with HARD 0/1 targets. The grade->score mapping becomes a learned free parameter, so the objective
constrains the ORDER of the grades and nothing else — which is exactly what macro AUC measures.

Nothing on the inference path changes. `sum_k sigmoid(z - b_k)` is strictly increasing in `z`, so
ranking studies by the expected grade is the same ordering as ranking by `z`; the thresholds are a
training-only parameter and the deployed checkpoint never needs them.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# The five values `report_labels_v2` takes, ascending. Gold studies carry hard 0.0/1.0, which
# snap to the two ends under `grade_of` — so gold needs no special case.
LEVELS: tuple[float, ...] = (0.08, 0.28, 0.68, 0.82, 0.94)


def grade_of(y: np.ndarray) -> np.ndarray:
    """Map target values to grade indices 0..len(LEVELS)-1 by nearest level.

    Works on the raw `Y` the trainer already builds, so no second label table is read and the
    training/holdout study sets are bit-identical to the control's.
    """
    lv = np.asarray(LEVELS, dtype=np.float32)
    return np.abs(y[..., None].astype(np.float32) - lv).argmin(-1).astype(np.int64)


def _inv_softplus(x: np.ndarray) -> np.ndarray:
    return np.log(np.expm1(np.clip(x, 1e-4, None)))


class OrdinalThresholds(nn.Module):
    """K-1 monotone per-finding thresholds sharing the base model's scalar logit.

    Monotonicity is by construction (`b_k = b_{k-1} + softplus(.)`), which is what makes the
    cumulative probabilities rank-consistent; an unconstrained parameterisation can cross and
    then `P(grade > k)` is not a survival function at all.
    """

    def __init__(self, n_target: int, n_level: int = len(LEVELS)):
        super().__init__()
        if n_level < 2:
            raise ValueError(f"n_level must be >= 2, got {n_level}")
        self.n_target, self.n_level = n_target, n_level
        self.beta = nn.Parameter(torch.zeros(n_target, n_level - 1))

    @torch.no_grad()
    def init_from_grades(self, grades: np.ndarray, log=print) -> None:
        """Place the thresholds so that at `z = 0` the model predicts the marginal grade rates.

        `sigmoid(0 - b_k) = P(grade > k)` gives `b_k = -logit(P(grade > k))`, which is increasing
        in `k` because the survival function is decreasing — so the monotone parameterisation is
        satisfiable and the first step starts from the base rates rather than from an arbitrary
        point the optimiser has to walk away from.
        """
        if grades.shape[1] != self.n_target:
            raise ValueError(f"grades has {grades.shape[1]} targets, expected {self.n_target}")
        surv = np.stack([(grades > k).mean(0) for k in range(self.n_level - 1)], 1)  # (T, K-1)
        surv = np.clip(surv, 1e-3, 1 - 1e-3)
        b = -np.log(surv / (1.0 - surv))                                             # (T, K-1)
        beta = np.empty_like(b)
        beta[:, 0] = b[:, 0]
        beta[:, 1:] = _inv_softplus(np.diff(b, axis=1))
        self.beta.copy_(torch.from_numpy(beta.astype(np.float32)))
        log(f"  ordinal: thresholds init from base rates; b range "
            f"[{b.min():.2f}, {b.max():.2f}], mean cut spacing {np.diff(b, axis=1).mean():.2f}")

    def thresholds(self) -> torch.Tensor:
        """(T, K-1), strictly increasing along the cut axis."""
        return torch.cat([self.beta[:, :1],
                          self.beta[:, :1] + F.softplus(self.beta[:, 1:]).cumsum(-1)], dim=-1)

    def loss(self, z: torch.Tensor, grade: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Weighted CORAL loss, in the same units as the BCE it replaces.

        The mean over cuts (rather than the sum) keeps the scale comparable to the production
        `binary_cross_entropy_with_logits(z, y)`, so every auxiliary lambda tuned against that
        loss keeps its meaning and the step-0 loss-scale audit stays readable.
        """
        b = self.thresholds().to(z.dtype)                                  # (T, K-1)
        logits = z.unsqueeze(-1) - b.unsqueeze(0)                          # (B, T, K-1)
        cuts = torch.arange(self.n_level - 1, device=grade.device)
        tgt = (grade.unsqueeze(-1) > cuts).to(logits.dtype)                # (B, T, K-1)
        per_cell = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none").mean(-1)
        return (per_cell * w).mean()
