"""Register a rank-blend of a production run with a frozen-encoder linear probe as an explorer run.

The Gate #0 script quotes a blend gain; this makes it INSPECTABLE per study and per label, in the
same run-directory contract as every trained model, so a later "was this already tried" has an
artefact to look at, not a number in a log. Weight chosen NESTED (on the other four folds, applied
to the fifth), so the registered score carries no in-sample weight optimism.

Usage:
    uv run python scripts/register_probe_blend.py --probe outputs/gate0/vjepa2_vitl_cls_probe_oof.csv \
        --out models/blend-wmil-vjepa --note "..."
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import numpy as np, pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
PRED = [f"pred__{t}" for t in TARGETS]; TRUE = [f"true__{t}" for t in TARGETS]
def mauc(y, p): return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan for j in range(y.shape[1])]))
def rank_by_fold(p, folds):
    out = np.empty_like(p, dtype=np.float64)
    for f in np.unique(folds): m = folds == f; out[m] = pd.DataFrame(p[m]).rank(pct=True).to_numpy()
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/preds_val.csv")
    ap.add_argument("--probe", required=True); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--note", default=""); ap.add_argument("--weights", default="0.1,0.2,0.33,0.5,1.0")
    ap.add_argument("--fixed-w", type=float, default=None,
                    help="skip nested selection and use ONE weight everywhere -- the shipped configuration")
    a = ap.parse_args()
    prod = pd.read_csv(PROJECT / a.prod).set_index("StudyInstanceUID")
    probe = pd.read_csv(PROJECT / a.probe).set_index("StudyInstanceUID").loc[prod.index]
    assert (prod["fold"].to_numpy() == probe["fold"].to_numpy()).all()
    folds = prod["fold"].to_numpy(); y = (prod[TRUE].to_numpy() > 0.5).astype(int)
    rp, rq = rank_by_fold(prod[PRED].to_numpy(), folds), rank_by_fold(probe[PRED].to_numpy(), folds)
    ws = [float(w) for w in a.weights.split(",")]
    blend = np.zeros_like(rp); w_used = {}
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        w = a.fixed_w if a.fixed_w is not None else max(ws, key=lambda w: mauc(y[tr], (rp[tr] + w * rq[tr]) / (1 + w)))
        blend[te] = (rp[te] + w * rq[te]) / (1 + w); w_used[f"fold{f}"] = w
    per_fold = {f"fold{f}": mauc(y[folds == f], blend[folds == f]) for f in np.unique(folds)}
    hard = set(json.loads((PROJECT / "cache/hard_cohort_ids.json").read_text())["ids"])
    hm = prod.index.isin(hard)
    vals = np.array(list(per_fold.values()))
    scores = {"train": None, "cv_overall": float(vals.mean()), "cv_sd": float(vals.std()),
              "oof_pooled_rank": mauc(y, blend), "oof_pooled_raw": None, "cv_per_fold": per_fold,
              "cv_per_label": {t: float(roc_auc_score(y[:, j], blend[:, j])) for j, t in enumerate(TARGETS)},
              "hard": mauc(y[hm], blend[hm]), "typical": mauc(y[~hm], blend[~hm]),
              "n_holdout": int(len(prod)), "n_hard": int(hm.sum()), "coverage": "5 folds",
              "prod_oof_rank": mauc(y, rp), "probe_oof_rank": mauc(y, rq), "nested_weights": w_used}
    out = PROJECT / a.out; out.mkdir(parents=True, exist_ok=True)
    json.dump(scores, open(out / "scores.json", "w"), indent=1)
    json.dump({"campaign": "3d-aggregation", "note": a.note, "design": "rank-mean blend, nested weight",
               "members": [Path(a.prod).parent.name, Path(a.probe).name], "img": None, "slices_per_slot": None,
               "epochs": None, "seed": 2026}, open(out / "config.json", "w"), indent=1)
    df = prod[["fold"]].copy().reset_index()
    for j, t in enumerate(TARGETS): df[f"pred__{t}"] = blend[:, j]; df[f"true__{t}"] = y[:, j]
    df.to_csv(out / "preds_val.csv", index=False); df.to_csv(out / "oof.csv", index=False)
    print(f"{out.name}: OOF(rank) {scores['oof_pooled_rank']:.4f} (prod {scores['prod_oof_rank']:.4f}, probe {scores['probe_oof_rank']:.4f}) "
          f"| CV {scores['cv_overall']:.4f}+-{scores['cv_sd']:.4f} | hard {scores['hard']:.4f} | typical {scores['typical']:.4f} | w {w_used}")

if __name__ == "__main__":
    main()
