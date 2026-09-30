"""Does the label-free latent still decorrelate once it is made STRONG?

Gate #0 found the first genuinely decorrelated peer in this project (residual correlation 0.776 / 0.793 against
the two production systems, bar 0.80) -- but at OOF 0.8166 against their 0.8746, a 0.058 gap. Every cross-family
blend that failed here, five of five, had exactly that shape: strong member + clearly weaker member. So the
single most useful thing is to close the strength gap and re-measure the correlation, because the project's own
rule predicts a strong-and-decorrelated member is the one thing that would transfer.

Method: the SAME encoder and the same three self-supervised targets, plus a supervised head on the latent.
Trained ONCE PER FOLD on that fold's training studies only -- every loss, self-supervised ones included -- and
scored on its held-out fold, so the OOF is honest. ~2 min per fold.

  uv run python scripts/sil_sup.py --epochs 40 --sup-lambda 1.0
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage.sil import SubsetLatent, losses_det, random_subset  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_dinov2b_pre")
    ap.add_argument("--text-emb", type=Path, default=PROJECT / "cache" / "report_emb_bge-m3")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dz", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--text-lambda", type=float, default=1.0)
    ap.add_argument("--sup-lambda", type=float, default=1.0)
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "subset_latent" / "antechinus_sup_oof.csv")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    F_ = np.load(a.bank / "feats.npy").astype(np.float16)
    M_ = np.load(a.bank / "mask.npy").astype(np.float32)
    Y = (np.load(a.bank / "y.npy") > 0.5).astype(np.float32)
    fold = np.load(a.bank / "fold.npy").astype(int)
    uids = json.load(open(a.bank / "uids.json"))
    te = np.load(a.text_emb / "emb_nolang.npy").astype(np.float32)
    tu = [str(x) for x in np.load(a.text_emb / "uids.npy", allow_pickle=True)]
    pos = {u: i for i, u in enumerate(tu)}
    T = te[[pos[u] for u in uids]]
    T = T / np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-6, None)

    P = np.zeros_like(Y)
    for f in range(5):
        tr = np.flatnonzero(fold != f); va = np.flatnonzero(fold == f)
        torch.manual_seed(a.seed)
        model = SubsetLatent(feat_dim=F_.shape[-1], dz=a.dz, n_slot=F_.shape[1], text_dim=T.shape[1]).to(dev)
        head = nn.Linear(a.dz, len(TARGETS)).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
        for ep in range(a.epochs):
            model.train(); perm = np.random.permutation(tr)
            for b0 in range(0, len(perm), a.batch):
                sel = perm[b0:b0 + a.batch]
                x = torch.from_numpy(F_[sel]).float().to(dev)
                m = torch.from_numpy(M_[sel]).float().to(dev)
                sub = random_subset(m, a.keep_p)
                tt = torch.from_numpy(T[sel]).to(dev)
                terms, _ = losses_det(model, x, m, sub, a.gamma, tt, a.text_lambda)
                loss = sum(w * t for t, w in terms.values())
                if a.sup_lambda > 0:
                    _, mu, _ = model.experts(x)
                    w0 = m.unsqueeze(-1)
                    zf = (mu * w0).sum(1) / w0.sum(1).clamp_min(1e-6)
                    ws = sub.unsqueeze(-1)
                    zs = (mu * ws).sum(1) / ws.sum(1).clamp_min(1e-6)
                    y = torch.from_numpy(Y[sel]).to(dev)
                    # supervise BOTH the full-set and the subset latent: the subset must not only agree with the
                    # full set, it must be right, which is what makes the member strong rather than merely stable
                    loss = loss + a.sup_lambda * 0.5 * (Fn.binary_cross_entropy_with_logits(head(zf), y)
                                                        + Fn.binary_cross_entropy_with_logits(head(zs), y))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 5.0)
                opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            for b0 in range(0, len(va), 256):
                sel = va[b0:b0 + 256]
                x = torch.from_numpy(F_[sel]).float().to(dev)
                m = torch.from_numpy(M_[sel]).float().to(dev)
                _, mu, _ = model.experts(x)
                w0 = m.unsqueeze(-1)
                z = (mu * w0).sum(1) / w0.sum(1).clamp_min(1e-6)
                P[sel] = torch.sigmoid(head(z)).cpu().numpy()
        auc = np.mean([roc_auc_score(Y[va][:, j], P[va][:, j]) for j in range(12)
                       if Y[va][:, j].min() != Y[va][:, j].max()])
        print(f"  fold {f}: {auc:.4f}", flush=True)

    df = pd.DataFrame(P, columns=[f"pred__{t}" for t in TARGETS])
    df.insert(0, "fold", fold); df.insert(0, "StudyInstanceUID", uids)
    for j, t in enumerate(TARGETS):
        df[f"true__{t}"] = Y[:, j].astype(int)
    a.out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False)
    R = df.groupby("fold")[[f"pred__{t}" for t in TARGETS]].rank(pct=True).to_numpy()
    print(f"OOF(rank) {np.mean([roc_auc_score(Y[:, j], R[:, j]) for j in range(12)]):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
