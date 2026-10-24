"""Sharpness-aware minimisation (Foret et al., ICLR 2021) as two helpers around the trainer's normal step (`nailtail`).

    1. forward/backward at w           -> g = grad L(w)
    2. w' = w + rho * g / ||g||         (`sam_perturb`, trainable params only, old values saved)
    3. forward/backward at w'          -> the gradient the optimiser actually uses
    4. w <- saved values (exact copy)  (`sam_restore`), then the trainer's usual unscale / clip / step / EMA update

Written for the trainer's AMP setup: the first-pass gradients are still SCALED by the GradScaler (no `unscale_`, which
may run only once per optimiser step and is kept for the second pass), so the norm divides the scale out explicitly.
A non-finite or zero first-pass norm returns None: the caller then steps on the first-pass gradients as a normal
(non-SAM) step, and the GradScaler's own inf check skips it if needed.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def sam_perturb(params: list[torch.Tensor], rho: float, grad_scale: float = 1.0) -> tuple[list, float] | None:
    """-> (saved copies aligned with ``params`` (None where a param got no grad), ||g||) or None (no perturbation)."""
    gs = [p.grad for p in params if p.grad is not None]
    if not gs:
        return None
    norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in gs]))) / grad_scale
    if not (norm > 0.0 and norm < float("inf")):
        return None
    k = rho / (norm + 1e-12) / grad_scale
    saved = []
    for p in params:
        if p.grad is None:
            saved.append(None)
            continue
        saved.append(p.detach().clone())
        p.add_(p.grad.to(p.dtype), alpha=k)
    return saved, norm


@torch.no_grad()
def sam_restore(params: list[torch.Tensor], saved: list) -> None:
    for p, s in zip(params, saved):
        if s is not None:
            p.copy_(s)
