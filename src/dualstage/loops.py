"""Training and prediction loops shared by the dual-stage entry scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import config
from .data import drop_slots, take_window
from .model import DualStageNet, stage2_loss, weighted_bce


def batch_of(C, M, Y, W, sel, dev, jitter: bool, slot_drop: float):
    raw = torch.from_numpy(C[sel]).to(dev)
    imgs = take_window(raw, config.K_FEED, config.K_CACHE, jitter)
    m = drop_slots(torch.from_numpy(M[sel]).to(dev), slot_drop).bool()
    return (imgs, m,
            torch.from_numpy(Y[sel]).to(dev),
            torch.from_numpy(W[sel]).to(dev))


def compute_loss(model: DualStageNet, out, y, w, present, arm: str):
    if model.stage == 1:
        return weighted_bce(out, y, w)
    alpha = config.AUX_ALPHA if arm == "post" else 0.0
    beta = config.AUX_BETA if arm == "pre" else 0.0
    return stage2_loss(out, y, w, present, alpha, beta)


@torch.no_grad()
def predict(model: DualStageNet, C, M, dev, batch: int) -> np.ndarray:
    """In-sample prediction: deterministic window, true presence mask, no dropout."""
    was_training = model.training
    model.eval()
    out = []
    for b in range(0, C.shape[0], batch):
        raw = torch.from_numpy(C[b:b + batch]).to(dev)
        imgs = take_window(raw, config.K_FEED, config.K_CACHE, jitter=False)
        m = torch.from_numpy(M[b:b + batch]).to(dev).bool()
        z = model(imgs, m)
        out.append(torch.sigmoid(z if model.stage == 1 else z["final"]).float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(out)


def attn_grad_norm(model: DualStageNet) -> float:
    """Gradient norm of the attention's projection weights — 0 means it is not learning."""
    if model.attn is None:
        return float("nan")
    gs = [p.grad.norm().item() for p in model.attn.attn.parameters() if p.grad is not None]
    return float(np.sqrt(sum(g * g for g in gs))) if gs else 0.0


def train_epochs(model: DualStageNet, C, M, Y, W, dev, *, epochs: int, batch: int,
                 lrs: tuple[float, float, float], arm: str = "post",
                 jitter: bool = False, slot_drop: float = 0.0,
                 tag: str = "run", curve_path: Path | None = None,
                 log=print, verbose_every: int = 5) -> list[dict]:
    """Train ``epochs`` epochs, scoring in-sample macro AUC after each one.

    Returns the per-epoch curve. Rows are appended to ``curve_path`` as they are
    produced, so a crashed run is still analysable.
    """
    from rsna_baseline.train.metrics import macro_auc

    opt = torch.optim.AdamW(model.param_groups(*lrs), weight_decay=config.WEIGHT_DECAY)
    n = C.shape[0]
    yb = (Y > 0.5).astype(int)
    curve: list[dict] = []

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        tot, nstep, agn = 0.0, 0, 0.0
        for b in range(0, n - batch + 1, batch):
            imgs, m, y, w = batch_of(C, M, Y, W, perm[b:b + batch], dev, jitter, slot_drop)
            loss = compute_loss(model, model(imgs, m), y, w, m, arm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            agn += attn_grad_norm(model) if model.stage == 2 else 0.0
            opt.step()
            tot += float(loss.item())
            nstep += 1

        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1),
               "train_auc": macro_auc(yb, predict(model, C, M, dev, batch))}
        if model.stage == 2:
            row["gate"] = float(model.attn.gate.mean().item())  # per-channel gate -> mean
            row["w_combine_std"] = float(model.w_combine.std().item())
            row["attn_grad"] = agn / max(nstep, 1)
        curve.append(row)
        if curve_path is not None:
            with open(curve_path, "a") as fh:
                fh.write(json.dumps({"tag": tag, **row}) + "\n")
        if ep < 3 or (ep + 1) % verbose_every == 0 or ep == epochs - 1:
            extra = (f"  gate {row['gate']:+.4f}  w_std {row['w_combine_std']:.4f}"
                     f"  |g_attn| {row['attn_grad']:.3e}") if model.stage == 2 else ""
            log(f"  epoch {ep + 1:3d}/{epochs}  loss {row['loss']:.4f}  "
                f"train macroAUC {row['train_auc']:.4f}{extra}")
    return curve
