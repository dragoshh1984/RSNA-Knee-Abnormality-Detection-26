"""Pairwise ranking loss — the direct surrogate for the competition metric.

The metric is macro ROC AUC, and AUC *is* `P(score_positive > score_negative)`. Everything we have
trained with so far is POINTWISE: soft-target BCE pulls each study toward a target probability.
That mismatch is not cosmetic — BCE has a fixed point. With the published graded targets, every
study at grade 0.68 is pulled to the same probability, so the loss actively resists separating a
bad mild tear from a trivial one. AUC only reads order and would reward that separation.

Two arms already tested nearby and neither removed the fixed point:
  * `aardwolf` (CORAL ordinal) replaced one pointwise target with four pointwise targets: −0.0083,
    and its pre-registered mechanism test was rejected (severity ordering 0.473 -> 0.470, flat).
  * `onager` (grade-weighted BCE) only reweighted the same pointwise loss: −0.0005, a wash.

A pairwise loss has no fixed point at all. It says nothing about what a score should BE, only which
of two studies should score higher — which is the only thing the metric reads.

PAIRS COME FROM THE GRADES, not the binary labels. A pair is a training signal whenever two studies
carry different published grades, so this also subsumes the "supervise on levels" idea in the form
that actually matches the metric: mild-vs-severe is a valid ordering constraint even though both
studies are binary-positive.

THE MEMORY BANK exists because the batch is 4 studies. Four studies give at most six pairs per
label, and for a rare label most batches have no grade variation at all, so the term would be zero
on most steps. The bank keeps the last `size` studies' logits and grades, DETACHED, and pairs the
live batch against them. Only the live side carries gradient — the same asymmetry the subset
distillation teacher uses, and it avoids backpropagating through stale weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class RankingBank:
    """FIFO bank of detached per-label logits and grades, and the pairwise loss against it."""

    def __init__(self, n_target: int, size: int = 256, device: torch.device | None = None):
        if size < 1:
            raise ValueError(f"bank size must be >= 1, got {size}")
        self.n_target, self.size, self.dev = n_target, int(size), device
        self.z: torch.Tensor | None = None       # (n, T) detached logits
        self.g: torch.Tensor | None = None       # (n, T) grade indices
        self.w: torch.Tensor | None = None       # (n, T) per-cell confidence weights

    def __len__(self) -> int:
        return 0 if self.z is None else int(self.z.shape[0])

    @torch.no_grad()
    def push(self, z: torch.Tensor, g: torch.Tensor, w: torch.Tensor) -> None:
        z, g, w = z.detach().float(), g.detach(), w.detach().float()
        if self.z is None:
            self.z, self.g, self.w = z, g, w
        else:
            self.z = torch.cat([self.z, z])[-self.size:]
            self.g = torch.cat([self.g, g])[-self.size:]
            self.w = torch.cat([self.w, w])[-self.size:]

    def loss(self, z: torch.Tensor, g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Mean `softplus(-(s_hi - s_lo))` over live-vs-bank pairs whose grades differ.

        `softplus` rather than a hinge: it is smooth everywhere and never saturates to exactly zero
        gradient, so a pair that is already correctly ordered still contributes a little signal
        instead of dropping out the moment it flips. Pairs are weighted by `min(w_live, w_bank)`,
        matching how the BCE already discounts low-confidence cells — a pair built on an UNK cell
        should not outrank one built on two confident reads.

        Returns a 0-d tensor. Zero (with no graph) when the bank is empty or no pair qualifies,
        which is correct: on those steps there is nothing to rank.
        """
        if self.z is None:
            return z.sum() * 0.0
        zb, gb, wb = self.z.to(z.device), self.g.to(z.device), self.w.to(z.device)
        zl = z.float()
        d = zl.unsqueeze(1) - zb.unsqueeze(0)                      # (B, n, T) live minus bank
        gd = g.unsqueeze(1) - gb.unsqueeze(0)                      # (B, n, T) grade difference
        sign = torch.sign(gd).to(d.dtype)                          # +1 live should score higher
        pw = torch.minimum(w.unsqueeze(1), wb.unsqueeze(0)).to(d.dtype)
        m = (sign != 0).to(d.dtype) * pw
        tot = m.sum()
        if float(tot) == 0.0:
            return z.sum() * 0.0
        # softplus(-sign*d): penalises the pair by how far it is from the correct ordering.
        return (F.softplus(-sign * d) * m).sum() / tot
