"""Fit and export the per-fold linear probes on a frozen-encoder embedding, for shipping.

The Gate #0 script fits these inside its loop and throws them away. A blend submission needs
them on Kaggle, where sklearn version drift is a real risk, so each fold's probe is exported
as plain arrays: StandardScaler mean/scale and LogisticRegression coef/intercept per label.
Inference is then `sigmoid(((x - mean) / scale) @ coef.T + intercept)` -- no sklearn needed.

Five fold probes are exported (not one all-data refit): at test time their probabilities are
AVERAGED, which is the member-wise construction the registered OOF blend used, so the shipped
configuration has a well-defined local number. The script re-scores the exported arrays on
each fold's holdout and asserts they reproduce the Gate #0 probe OOF.

Usage:
    uv run python scripts/fit_probes.py --emb cache/embeddings/raptor_vit_large_patch14_dinov2_k16 --tag raptor
    uv run python scripts/fit_probes.py --emb cache/embeddings/vjepa2_vitl --tag vjepa
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import numpy as np, pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

TRUE = [f"true__{t}" for t in TARGETS]


from dualstage.frozen_probe import probe_features  # noqa: E402  -- the ONE shared definition


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--C", type=float, default=0.05); ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    ap.add_argument("--out", default="outputs/probes")
    a = ap.parse_args()
    prefix = PROJECT / a.emb
    uids = (prefix.parent / (prefix.name + "_uids.txt")).read_text().splitlines()
    cls = np.load(f"{prefix}_cls.npy").astype(np.float32); present = np.load(f"{prefix}_present.npy")
    X = probe_features(cls, present)
    oof = pd.read_csv(PROJECT / a.prod).set_index("StudyInstanceUID").loc[uids].reset_index()
    y = (oof[TRUE].to_numpy() > 0.5).astype(int); folds = oof["fold"].to_numpy()

    out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    probe_oof = np.zeros((len(X), len(TARGETS)), np.float64)
    for f in sorted(np.unique(folds)):
        tr, te = folds != f, folds == f
        sc = StandardScaler().fit(X[tr])
        coef = np.zeros((len(TARGETS), X.shape[1]), np.float32); icpt = np.zeros(len(TARGETS), np.float32)
        Xtr = sc.transform(X[tr])
        for j in range(len(TARGETS)):
            lr = LogisticRegression(C=a.C, max_iter=2000).fit(Xtr, y[tr, j])
            coef[j], icpt[j] = lr.coef_[0], lr.intercept_[0]
        np.savez(out / f"probe_{a.tag}_fold{f}.npz", mean=sc.mean_.astype(np.float32),
                 scale=sc.scale_.astype(np.float32), coef=coef, intercept=icpt, C=a.C, tag=a.tag)
        # re-score from the EXPORTED arrays, not the sklearn objects
        z = np.load(out / f"probe_{a.tag}_fold{f}.npz")
        logits = ((X[te] - z["mean"]) / z["scale"]) @ z["coef"].T + z["intercept"]
        probe_oof[te] = 1 / (1 + np.exp(-logits))
        print(f"  fold {f}: probe AUC {macro_auc(y[te], probe_oof[te]):.4f}  (exported arrays)")
    # pooled, rank within fold, same as gate0
    r = np.zeros_like(probe_oof)
    for f in np.unique(folds):
        m = folds == f; r[m] = pd.DataFrame(probe_oof[m]).rank(pct=True).to_numpy()
    auc = macro_auc(y, r)
    ref = json.load(open(PROJECT / "outputs/gate0" / f"{prefix.name}_cls.json"))["candidate"]["probe_auc"]
    print(f"\n  pooled probe OOF from exported arrays: {auc:.4f}   gate0 recorded: {ref:.4f}   "
          f"{'OK' if abs(auc - ref) < 2e-4 else 'MISMATCH'}")
    assert abs(auc - ref) < 2e-4, "exported probes do not reproduce the Gate #0 probe OOF"
    json.dump({"tag": a.tag, "embedding": prefix.name, "dim": int(X.shape[1]), "C": a.C,
               "probe_oof_rank": auc, "n_folds": int(len(np.unique(folds)))},
              open(out / f"probe_{a.tag}_meta.json", "w"), indent=1)
    print(f"  wrote {out}/probe_{a.tag}_fold*.npz + meta")


if __name__ == "__main__":
    main()
