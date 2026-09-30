"""tenrec: fold-aware stacking head over wmil + babirusa cross-plane consensus features (stacking DIAGNOSTIC).

Per label j, a logistic regression on [logit(p_prod_j), 48 consensus features, 6 lifted-slot presence flags],
standardised on the training folds. Trained on the frozen report-hash folds, OUT OF FOLD: for held-out fold f the head
is fit on the other four folds only.
- Inputs are out of fold by construction: the production OOF (`--prod`) and the babirusa maps (fold-k wmil model on
  fold-k validation studies only).
- Regularisation is NESTED: for outer fold f, C is chosen by an inner leave-one-fold-out CV over the four training
  folds (global C maximising the inner macro AUC), then refit on all four.
- Labels: `true__*` of the production OOF (> 0.5), the same targets the production OOF is scored on.

Reports per fold, CV mean +- sd, rank-pooled OOF, hard / typical (frozen cohort), per label, all vs the production OOF,
and writes a `models/<name>/` dir (oof.csv, scores_folds.json, fold{k}/preds_val.csv) for `register_folds.py`.
DEPLOY NOTE: needs every-slice (or subsampled) wmil inference at test time to compute the consensus features.

Usage:
  uv run python scripts/lift3d_tenrec_stack.py --prod models/wmil-mlp-cv5/oof.csv --emb cache/embeddings/lift3d_babirusa_consensus --name tenrec
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def macro(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def rank_by_fold(p: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty_like(p, dtype=np.float64)
    for f in np.unique(folds):
        m = folds == f
        out[m] = pd.DataFrame(p[m]).rank(pct=True).to_numpy()
    return out


def design(logit: np.ndarray, emb: np.ndarray, present: np.ndarray, j: int) -> np.ndarray:
    return np.concatenate([logit[:, j:j + 1], emb, present.astype(np.float32)], 1)


def head(logit, emb, present, y, tr, te, C):
    """Fit per label on rows `tr`, predict rows `te`. -> (len(te), 12) probabilities."""
    out = np.zeros((te.sum(), y.shape[1]))
    for j in range(y.shape[1]):
        X = design(logit, emb, present, j)
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr, j])
        out[:, j] = lr.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", type=Path, default=Path("models/wmil-mlp-cv5/oof.csv"))
    ap.add_argument("--emb", type=Path, default=Path("cache/embeddings/lift3d_babirusa_consensus"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", type=Path, default=Path("models"))
    ap.add_argument("--no-write", action="store_true", help="score only (deploy-cost variants)")
    a = ap.parse_args()
    t0 = time.time()
    emb_prefix = PROJECT / a.emb
    uids = (emb_prefix.parent / (emb_prefix.name + "_uids.txt")).read_text().splitlines()
    emb = np.load(f"{emb_prefix}_cls.npy").astype(np.float32).reshape(len(uids), -1)
    present = np.load(f"{emb_prefix}_present.npy")
    prod = pd.read_csv(PROJECT / a.prod).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID").loc[uids]
    y = (prod[Y].to_numpy() > 0.5).astype(int)
    p = prod[P].to_numpy().clip(1e-5, 1 - 1e-5)
    logit = np.log(p / (1 - p))
    folds = prod["fold"].to_numpy()
    hard_ids = set(json.loads((PROJECT / "cache/hard_cohort_ids.json").read_text())["ids"])
    is_hard = np.array([u in hard_ids for u in uids])

    oof = np.zeros_like(p)
    chosen = {}
    for f in sorted(np.unique(folds)):
        tr_f = folds != f
        inner = {}
        for C in CS:
            pin = np.zeros_like(p)
            for g in sorted(np.unique(folds[tr_f])):
                tr_g, te_g = tr_f & (folds != g), folds == g
                pin[te_g] = head(logit, emb, present, y, tr_g, te_g, C)
            m = tr_f
            inner[C] = float(np.mean([macro(y[m & (folds == g)], pin[m & (folds == g)]) for g in np.unique(folds[tr_f])]))
        C_f = max(inner, key=inner.get)
        chosen[int(f)] = {"C": C_f, "inner_auc_by_C": inner}
        oof[folds == f] = head(logit, emb, present, y, tr_f, folds == f, C_f)
        print(f"  fold {f}: inner-CV C {C_f} (inner AUC {inner[C_f]:.4f}) -> held-out {macro(y[folds == f], oof[folds == f]):.4f} "
              f"vs prod {macro(y[folds == f], p[folds == f]):.4f}", flush=True)

    def summ(pr):
        per = {int(f): macro(y[folds == f], pr[folds == f]) for f in np.unique(folds)}
        r = rank_by_fold(pr, folds)
        return {"per_fold": per, "cv_mean": float(np.mean(list(per.values()))), "cv_sd": float(np.std(list(per.values()))),
                "oof_rank": macro(y, r), "hard": macro(y[is_hard], r[is_hard]), "typical": macro(y[~is_hard], r[~is_hard]),
                "per_label": {t: float(roc_auc_score(y[:, j], r[:, j])) for j, t in enumerate(TARGETS)}}

    s_head, s_prod = summ(oof), summ(p)
    res = {"name": a.name, "prod": str(a.prod), "emb": str(a.emb), "n": len(uids), "features_per_label": 1 + emb.shape[1] + present.shape[1],
           "nested_C": chosen, "head": s_head, "prod_summary": s_prod,
           "delta": {"cv": s_head["cv_mean"] - s_prod["cv_mean"], "oof_rank": s_head["oof_rank"] - s_prod["oof_rank"],
                     "hard": s_head["hard"] - s_prod["hard"], "typical": s_head["typical"] - s_prod["typical"],
                     "per_fold": {f: s_head["per_fold"][f] - s_prod["per_fold"][f] for f in s_prod["per_fold"]},
                     "folds_improved": int(sum(s_head["per_fold"][f] > s_prod["per_fold"][f] for f in s_prod["per_fold"])),
                     "per_label": {t: s_head["per_label"][t] - s_prod["per_label"][t] for t in TARGETS}},
           "seconds": round(time.time() - t0)}
    d = res["delta"]
    print(f"{a.name}: CV {s_head['cv_mean']:.4f} +- {s_head['cv_sd']:.4f} | OOF {s_head['oof_rank']:.4f} | hard {s_head['hard']:.4f} typical {s_head['typical']:.4f}")
    print(f"  prod ({a.prod}): CV {s_prod['cv_mean']:.4f} +- {s_prod['cv_sd']:.4f} | OOF {s_prod['oof_rank']:.4f} | hard {s_prod['hard']:.4f} typical {s_prod['typical']:.4f}")
    print(f"  delta: CV {d['cv']:+.4f} | OOF {d['oof_rank']:+.4f} | hard {d['hard']:+.4f} typical {d['typical']:+.4f} | folds up {d['folds_improved']}/5 | per fold " +
          " ".join(f"f{f} {v:+.4f}" for f, v in d["per_fold"].items()))
    print("  per label delta: " + ", ".join(f"{t} {v:+.4f}" for t, v in d["per_label"].items()))
    out_json = PROJECT / "outputs" / "lift3d" / f"tenrec_{a.name}.json"
    out_json.write_text(json.dumps(res, indent=1))
    if a.no_write:
        return
    run = PROJECT / a.out_root / a.name
    run.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"StudyInstanceUID": uids, "fold": folds})
    for j, t in enumerate(TARGETS):
        df[f"pred__{t}"] = oof[:, j]
    for j, t in enumerate(TARGETS):
        df[f"true__{t}"] = prod[Y[j]].to_numpy()
    df.to_csv(run / "oof.csv", index=False)
    for f in sorted(np.unique(folds)):
        (run / f"fold{f}").mkdir(exist_ok=True)
        df[df.fold == f].to_csv(run / f"fold{f}" / "preds_val.csv", index=False)
    json.dump({"cv_mean": s_head["cv_mean"], "cv_sd": s_head["cv_sd"],
               "per_fold": {f"fold{f}": v for f, v in s_head["per_fold"].items()},
               "per_fold_detail": [{"fold": f, "best_holdout": v, "best_epoch": 0, "n_holdout": int((folds == f).sum()),
                                    "C": chosen[f]["C"]} for f, v in s_head["per_fold"].items()],
               "epochs": 0, "seed": None, "wall_time_s": res["seconds"],
               "variant": {"design": "stacking diagnostic", "head": "per-label logistic, nested C", "prod": str(a.prod),
                           "features": str(a.emb), "deploy": "needs every-slice wmil inference (babirusa consensus)"}},
              open(run / "scores_folds.json", "w"), indent=1)
    print(f"  wrote {run.relative_to(PROJECT)} and {out_json.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
