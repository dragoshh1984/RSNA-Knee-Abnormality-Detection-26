"""Train the DEPLOYABLE text-aligned latent and save everything needed to run it on Kaggle.

Why this exists: `sil_train.py` measures, it does not persist — no checkpoint, no probe, so nothing could ship.
The member is worth building: fold-honest blend with bharal ×5 reaches 0.8862 against the 0.8789 we ship
(+0.0073), and it is the only decorrelated member found (0.749 vs wmil, where every CNN sat at 0.87+).

Two things are deliberately different from the measurement runs:
- **One model on all 4,407 studies.** The latent objective is LABEL-FREE (report embedding + held-out-series
  reconstruction + subset agreement), so training it on every study leaks nothing into any fold.
- **The probe is fit on all studies WITH labels**, which is training data by definition and is exactly what a
  shipped model does. Its honest score is the fold-wise one already measured (0.8276 at 6 windows), not
  anything this script prints.

Window distillation is on (`--win-k 6`): the 16-window teacher costs 5.7 h of the 9 h cap, the distilled
6-window student costs 2.1 h and keeps the decorrelation (0.749).

  uv run python scripts/sil_export.py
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
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from dualstage.sil import SubsetLatent, losses_det, random_subset  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_dinov2b_pre")
    ap.add_argument("--text-emb", type=Path, default=PROJECT / "cache" / "report_emb_qwen3-0.6b",
                    help="qwen3 beat bge-m3 by +0.0040 at identical inference cost (the report is train-only)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dz", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--text-lambda", type=float, default=2.0)
    ap.add_argument("--no-subset", type=int, default=1,
                    help="report target only. Measured 2026-09-21: dropping subset agreement and held-out-series "
                         "reconstruction GAINS +0.0075 (0.8620 vs 0.8545) and lowers correlation 0.755 -> 0.747. "
                         "The subset machinery this campaign was built around was actively costing accuracy.")
    ap.add_argument("--win-k", type=int, default=6)
    ap.add_argument("--win-lambda", type=float, default=2.0)
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "models" / "antechinus-deploy")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    F_ = np.load(a.bank / "feats.npy").astype(np.float16)
    M_ = np.load(a.bank / "mask.npy").astype(np.float32)
    Y = (np.load(a.bank / "y.npy") > 0.5).astype(int)
    uids = json.load(open(a.bank / "uids.json"))
    te = np.load(a.text_emb / "emb_nolang.npy").astype(np.float32)
    tu = [str(x) for x in np.load(a.text_emb / "uids.npy", allow_pickle=True)]
    pos = {u: i for i, u in enumerate(tu)}
    T = te[[pos[u] for u in uids]]
    T = T / np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-6, None)

    model = SubsetLatent(feat_dim=F_.shape[-1], dz=a.dz, n_slot=F_.shape[1], text_dim=T.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(F_)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * ((n + a.batch - 1) // a.batch))
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(n); tot = {}
        for b0 in range(0, n, a.batch):
            sel = perm[b0:b0 + a.batch]
            f = torch.from_numpy(F_[sel]).float().to(dev)
            m = torch.from_numpy(M_[sel]).float().to(dev)
            tt = torch.from_numpy(T[sel]).to(dev)
            terms, _ = losses_det(model, f, m, random_subset(m, a.keep_p), a.gamma, tt, a.text_lambda,
                                  a.win_k, a.win_lambda, bool(a.no_subset))
            loss = sum(w * t for t, w in terms.values())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            for k, (t, _) in terms.items():
                tot[k] = tot.get(k, 0.0) + float(t.detach())
        if ep == 0 or (ep + 1) % 30 == 0:
            nb = (n + a.batch - 1) // a.batch
            print(f"  ep {ep+1:3d}  " + "  ".join(f"{k} {v/nb:.4f}" for k, v in tot.items()), flush=True)

    # Latents at the DEPLOYED width, then one probe per label on all studies.
    model.eval(); Z = []
    with torch.no_grad():
        for b0 in range(0, n, 256):
            ki = np.linspace(0, F_.shape[2] - 1, a.win_k).round().astype(int)   # spread, see sil.losses_det
            f = torch.from_numpy(F_[b0:b0 + 256][:, :, ki]).float().to(dev)
            m = torch.from_numpy(M_[b0:b0 + 256]).float().to(dev)
            _, mu, _ = model.experts(f)
            w = m.unsqueeze(-1)
            Z.append(((mu * w).sum(1) / w.sum(1).clamp_min(1e-6)).cpu().numpy())
    Z = np.concatenate(Z)
    W = np.zeros((len(TARGETS), a.dz), np.float32); B = np.zeros(len(TARGETS), np.float32)
    for j, t in enumerate(TARGETS):
        lr_ = LogisticRegression(max_iter=2000, C=1.0).fit(Z, Y[:, j])
        W[j], B[j] = lr_.coef_[0], lr_.intercept_[0]
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "probe_w": W, "probe_b": B,
                "cfg": {"feat_dim": int(F_.shape[-1]), "dz": a.dz, "n_slot": int(F_.shape[1]),
                        "text_dim": int(T.shape[1]), "win_k": a.win_k, "encoder": json.load(
                            open(a.bank / "manifest.json"))["encoder"], "img": 336, "seed": a.seed}},
               a.out / "antechinus.pt")
    (a.out / "config.json").write_text(json.dumps({
        "arm": "antechinus-deploy", "campaign": "subset_latent", "labels": "report_emb_bge-m3 (label-free)",
        "honest_score": "OOF 0.8620 (report-only, qwen3, win_k=6 spread); fold-honest blend with bharal 0.8990 vs shipped 0.8789",
        "blend": "fold-honest with bharal-cls-cv5 = 0.8862 vs shipped blend 0.8789",
        "correlation": {"bharal": 0.765, "wmil": 0.749}}, indent=1))
    print(f"latents {Z.shape}, probe {W.shape} -> {a.out}/antechinus.pt")


if __name__ == "__main__":
    main()
