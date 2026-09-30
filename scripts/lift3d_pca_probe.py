"""S3 acceptance: does PCA-64 lose study-level signal? Logistic probe on per-slot mean tokens, fold 0.

Per study: the 6 slot vectors (series mean over every token of every slice; absent slots zero,
slot presence per `lift.study_frame`) concatenated + the presence mask. 768-d from
`series_mean768.npy`; 64-d / 128-d = the PCA projection of that mean (exact: the projection is
linear). One logistic regression per label, trained on folds != 0 (studies with any label weight),
scored on fold 0, macro AUC. Accept: AUC(768) - AUC(64) <= 0.005, else raise to PCA-128.
C is swept {0.01, 0.05, 0.2} and each representation is reported at its own best C (the same mild
optimism for every arm).

Usage:  PYTHONPATH=src uv run python scripts/lift3d_pca_probe.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from dualstage.data import load_targets  # noqa: E402
from lift3d import lift as L  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca64")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--Cs", default="0.01,0.05,0.2")
    ap.add_argument("--series-means", type=Path, default=None,
                    help="optional [n_series, d] per-series mean vectors (e.g. olinguito's projected tokens), indexed by "
                         "manifest series_idx; scored alone and concatenated with the PCA-128 means")
    ap.add_argument("--series-means-name", default="custom")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d" / "pca_probe.json")
    args = ap.parse_args()

    man = M.load(PROJECT / "cache" / "lift3d_manifest")
    if not np.load(args.tokens / "done.npy").all():
        raise SystemExit("token dump incomplete")
    mean768 = np.load(args.tokens / "series_mean768.npy")
    pca = np.load(args.tokens / "pca.npz")
    uids = sorted(man.series.study.unique())
    pres = np.zeros((len(uids), 6), bool)
    sidx = np.full((len(uids), 6), -1)
    for i, u in enumerate(uids):
        ser, _, _ = L.study_frame(man, u)
        for k, name in enumerate(L.SLOT_NAMES):
            if name in ser:
                pres[i, k], sidx[i, k] = True, ser[name].series_idx
    Y, W, src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    folds = fdf.set_index("StudyInstanceUID").loc[uids, "fold"].to_numpy()
    keep = W.sum(1) > 0
    tr, va = keep & (folds != args.fold), keep & (folds == args.fold)
    y = (Y > 0.5).astype(int)
    print(f"{len(uids)} studies, train {tr.sum()} / fold{args.fold} {va.sum()}; labels: {src}", flush=True)

    def feats(dim: int | None) -> np.ndarray:
        v = mean768 if dim is None else (mean768 - pca["mean"]) @ pca["components"][:dim].T
        X = np.zeros((len(uids), 6, v.shape[1]), np.float32)
        X[pres] = v[sidx[pres]]
        return np.concatenate([X.reshape(len(uids), -1), pres.astype(np.float32)], 1)

    res = {}
    reps = [(name, feats(dim)) for name, dim in (("pca64", 64), ("pca128", 128), ("full768", None))]
    if args.series_means is not None:
        sm = np.load(args.series_means).astype(np.float32)
        Xs = np.zeros((len(uids), 6, sm.shape[1]), np.float32)
        Xs[pres] = sm[sidx[pres]]
        Xs = np.concatenate([Xs.reshape(len(uids), -1), pres.astype(np.float32)], 1)
        reps += [(args.series_means_name, Xs),
                 (args.series_means_name + "+pca128", np.concatenate([Xs[:, :-6], feats(128)], 1))]
    for name, X in reps:
        sc = StandardScaler().fit(X[tr])
        a, b = sc.transform(X[tr]), sc.transform(X[va])
        by_c = {}
        for C in [float(c) for c in args.Cs.split(",")]:
            P = np.zeros((va.sum(), y.shape[1]))
            for j in range(y.shape[1]):
                P[:, j] = LogisticRegression(C=C, max_iter=3000).fit(a, y[tr, j]).predict_proba(b)[:, 1]
            by_c[C] = macro_auc(y[va], P)
        best = max(by_c, key=by_c.get)
        res[name] = {"dim_total": X.shape[1], "auc_by_C": by_c, "best_C": best, "auc": by_c[best]}
        print(f"  {name:8s} X {X.shape}  AUC by C {by_c}  -> {by_c[best]:.4f}", flush=True)
    gap = res["full768"]["auc"] - res["pca64"]["auc"]
    out = {"fold": args.fold, **res, "gap_768_minus_64": gap, "gap_768_minus_128": res["full768"]["auc"] - res["pca128"]["auc"],
           "accept": bool(gap <= 0.005), "explained": json.loads((args.tokens / "pca_fit.json").read_text())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in res}, indent=1))


if __name__ == "__main__":
    main()
