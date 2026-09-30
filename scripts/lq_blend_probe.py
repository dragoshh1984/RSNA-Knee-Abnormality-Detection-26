"""OOF blend probe: does the anchored-query family add anything to window-MIL? (NEXT_STEPS_queries.md)

Rank-averages the per-fold-normalised OOF of two or more runs over a weight sweep and reports macro AUC, the
per-fold spread and the per-label deltas. Rank-normalisation is per fold BEFORE pooling, which is the project's
standing rule (fold models have different score scales and AUC reads order).

Context that decides how to read the output: five of five cross-family blends in this project gained on OOF and
delivered <= 0 on the LB. A blend is worth a submission slot only if it gains clearly here AND the members are of
comparable standalone strength -- which is the case for the first time (bharal x5 LB 0.939, wmil x5 0.938).

  uv run python scripts/lq_blend_probe.py --runs models/bharal-cls-cv5 models/wmil-mlp-cv5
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

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402


def load(run: Path) -> tuple[pd.DataFrame, np.ndarray]:
    d = pd.read_csv(run / "oof.csv").sort_values("StudyInstanceUID").reset_index(drop=True)
    P = d[[f"pred__{t}" for t in TARGETS]].to_numpy()
    # rank per fold, per label: the standing OOF-pooling rule
    R = np.zeros_like(P)
    for f in d["fold"].unique():
        m = (d["fold"] == f).to_numpy()
        R[m] = pd.DataFrame(P[m]).rank(pct=True).to_numpy()
    return d, R


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--truth", type=Path, default=PROJECT / "models" / "wmil-mlp-cv5" / "oof.csv")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "queries" / "blend_probe.json")
    a = ap.parse_args()
    ds, Rs = zip(*(load(r) for r in a.runs))
    uid = ds[0]["StudyInstanceUID"].to_numpy()
    for d in ds[1:]:
        if not np.array_equal(d["StudyInstanceUID"].to_numpy(), uid):
            raise SystemExit("runs cover different studies; refusing to blend")
    y = ds[0][[f"true__{t}" for t in TARGETS]].to_numpy()
    fold = ds[0]["fold"].to_numpy()

    solo = [float(macro_auc(y, R)) for R in Rs]
    out = {"runs": [str(r) for r in a.runs], "solo_macro_auc": solo, "sweep": []}
    for r, s in zip(a.runs, solo):
        print(f"  {r.name:22s} OOF(rank) {s:.4f}")
    if len(a.runs) != 2:
        raise SystemExit("the sweep below is written for exactly two runs")
    print(f"\n{'w(second)':>9s} {'macro':>8s} {'delta vs best solo':>19s}   per-fold")
    best = max(solo)
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        B = (1 - w) * Rs[0] + w * Rs[1]
        m = float(macro_auc(y, B))
        pf = [float(macro_auc(y[fold == f], B[fold == f])) for f in sorted(set(fold))]
        out["sweep"].append({"w": float(w), "macro": m, "delta_vs_best_solo": m - best, "per_fold": pf})
        print(f"{w:9.1f} {m:8.4f} {m - best:+19.4f}   " + " ".join(f"{x:.4f}" for x in pf))
    bestw = max(out["sweep"], key=lambda e: e["macro"])
    out["best"] = bestw
    B = (1 - bestw["w"]) * Rs[0] + bestw["w"] * Rs[1]
    out["per_label"] = {}
    print(f"\nbest w = {bestw['w']:.1f}: {bestw['macro']:.4f} ({bestw['delta_vs_best_solo']:+.4f} vs best solo)")
    print("per-label (blend - best solo):")
    for j, t in enumerate(TARGETS):
        from sklearn.metrics import roc_auc_score
        s0, s1, sb = (roc_auc_score(y[:, j], Rs[0][:, j]), roc_auc_score(y[:, j], Rs[1][:, j]),
                      roc_auc_score(y[:, j], B[:, j]))
        out["per_label"][t] = {"a": s0, "b": s1, "blend": sb, "delta": sb - max(s0, s1)}
        print(f"  {t:17s} {s0:.4f} / {s1:.4f} -> {sb:.4f}  {sb - max(s0, s1):+.4f}")
    # correlation of the two members' errors: the quantity that actually predicts blend value
    res = [(Rs[i] - y) for i in (0, 1)]
    cc = float(np.mean([np.corrcoef(res[0][:, j], res[1][:, j])[0, 1] for j in range(len(TARGETS))]))
    out["mean_residual_correlation"] = cc
    print(f"\nmean per-label residual correlation between members: {cc:.3f}  "
          f"(lower = more decorrelated = more blend value)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
