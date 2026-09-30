"""kNN memory readout for window-MIL members — the inference-side twin of
`scripts/knn_memory_gate.py` (readout ``knn_mean``; measured OOF 0.8784 raw, 0.8770 with the 25 %
memory, 0.8789 rank-blended w=1 with wmil+TTA; registered `models/knn-memory-wmil`).

For one member (a fold's checkpoint) and its own memory (that fold's TRAIN windows, in that
checkpoint's 256-d window space):

  1. run the member once at (k_eval=6, no transform) with ``return_aux=True`` -> per-window
     features and logits: exactly the windows the OOF number was measured on;
  2. per present series and label t: the top-32 windows by that label's logit;
  3. each such window votes with the MEAN label of its k=30 nearest memory windows (cosine)
     among the memory windows kept for label t;
  4. study score for t = mean over the 32 windows, then mean over present series.

Memory file (``mem_fold{f}.npz``, `scripts/package_knn_memory.py`): ``feat`` (W, 256) f16
unit-norm, ``msel`` (W, 12) bool "window is in label t's memory", ``y`` (W, 12) f16 = the
training study's labels.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .v2data import load_triplets


def _dtype(dev) -> torch.dtype:
    # fp16 on CUDA matches the offline scoring; CPU half matmul is slow, the CPU path is the verifier's
    return torch.float16 if dev.type == "cuda" else torch.float32


class HostMemory:
    """One fold's memory, split per label and held in host RAM. ``to(dev)`` copies it to a device
    for one member's pass; the caller drops that copy afterwards, so at most one member's memory
    (~1 GB fp16) is resident next to the five wmil checkpoints on a 15 GB T4."""

    def __init__(self, path: Path, entry: dict | None = None, log=print) -> None:
        z = np.load(path)
        feat, msel, y = z["feat"], z["msel"], z["y"]
        if entry is not None and entry.get("sha256_16_head"):
            got = hashlib.sha256(np.ascontiguousarray(feat[:4096]).tobytes()).hexdigest()[:16]
            if got != entry["sha256_16_head"]:
                raise RuntimeError(f"{Path(path).name}: memory hash {got} != manifest "
                                   f"{entry['sha256_16_head']} — not the memory that was scored")
        self.n_target = y.shape[1]
        self.per_label = [(np.ascontiguousarray(feat[msel[:, t]]), y[msel[:, t], t].astype(np.float32))
                          for t in range(self.n_target)]
        n = sum(len(f) for f, _ in self.per_label)
        log(f"  knn memory {Path(path).name}: {len(feat):,} windows, {n:,} label-views, hash ok")

    def to(self, dev) -> list[tuple[torch.Tensor, torch.Tensor]]:
        dt = _dtype(dev)
        return [(torch.from_numpy(f).to(dev, dt), torch.from_numpy(yy).to(dev)) for f, yy in self.per_label]


def vote(q: torch.Tensor, mem_t: torch.Tensor, y_t: torch.Tensor, k: int, chunk: int = 512) -> torch.Tensor:
    """``q`` (Q, d) unit -> (Q,) mean label of the k nearest memory windows (cosine)."""
    out = torch.empty(len(q), device=q.device)
    k = min(k, len(mem_t))
    for c0 in range(0, len(q), chunk):
        sim = (q[c0:c0 + chunk] @ mem_t.T).float()
        out[c0:c0 + len(sim)] = y_t[sim.topk(k, dim=1).indices].mean(1)
    return out


@torch.no_grad()
def knn_member_scores(model, C, ND, META, M, idx, dev, mem: list, k_eval: int = 6,
                      batch: int = 4, topk: int = 32, k: int = 30) -> np.ndarray:
    """-> (len(idx), T) kNN-memory scores in [0, 1] for one member over one decoded chunk.
    ``mem`` is ``HostMemory.to(dev)``."""
    rng = np.random.default_rng(0)          # unused at jitter=False; same call as the dump
    n_t = len(mem)
    dt = mem[0][0].dtype
    out = np.zeros((len(idx), n_t), np.float32)
    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        present = torch.from_numpy(M[sel] > 0.5).to(dev)
        meta = torch.from_numpy(META[sel]).to(dev) if META is not None else None
        imgs = torch.from_numpy(load_triplets(C, ND, sel, k_eval, False, rng)).to(dev)
        _, aux = model(imgs, present, meta, return_aux=True)
        wf = torch.nn.functional.normalize(aux["window_feat"].float(), dim=2).to(dt)   # (N, W, d)
        wl = aux["window_logits"].float()                                              # (N, W, T)
        rows = present.nonzero(as_tuple=False)[:, 0]          # same order the model used
        top = wl.topk(min(topk, wl.shape[1]), dim=1).indices                           # (N, k, T)
        n, _, d = wf.shape
        series = torch.zeros(n, n_t, device=dev)
        for t in range(n_t):
            q = torch.gather(wf, 1, top[:, :, t].unsqueeze(-1).expand(-1, -1, d))       # (N, k, d)
            series[:, t] = vote(q.reshape(-1, d), mem[t][0], mem[t][1], k).reshape(n, -1).mean(1)
        cnt = torch.bincount(rows, minlength=len(sel)).clamp(min=1).float()
        study = torch.zeros(len(sel), n_t, device=dev).index_add_(0, rows, series)
        out[b0:b0 + len(sel)] = (study / cnt[:, None]).cpu().numpy()
        del imgs, aux, wf, wl
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite kNN memory scores")
    return out


def find_memory_package(base="/kaggle/input") -> tuple[Path, dict]:
    """Walk for the kNN memory manifest; the mount layout is never assumed."""
    import json, os
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("kind") == "knn_memory":
            return Path(root), man
    raise FileNotFoundError(f"no knn_memory manifest under {base}")
