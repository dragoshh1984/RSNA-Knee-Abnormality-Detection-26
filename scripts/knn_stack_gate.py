"""Idea #1 — a learned kNN vote: fold-aware per-label logistic stacker over the head's and the kNN
memory's per-study scores.

WHY. The fixed `knn_mean` readout beat the head by +0.0167 OOF, but the per-study view shows a
systematic flaw: studies with 4-6 positive findings are pulled toward the neighbourhood mean
(Δ -0.006/-0.007) while 0-1-positive studies gain +0.02-0.03. A per-label logistic model that sees
ALL 12 labels' head and kNN scores can learn "several findings nearby → do not regress this one".

HONESTY. Leave-one-fold-out on the frozen report-hash folds: the stacker that scores fold f is
fitted only on the OTHER folds' held-out scores, and C is chosen by an inner leave-one-fold-out
on those same folds (nested). With only two folds available (k10/k100 arrays exist for 0,2 only)
there is no inner loop; every C is then reported and none is selected. Features are ranked within
fold, because each fold model has its own score scale and AUC reads only order.

Usage:
  uv run python scripts/knn_stack_gate.py                                   # 5 folds, k30 features
  uv run python scripts/knn_stack_gate.py --prod models/wmil-mlp-cv5-tta/oof.csv
  uv run python scripts/knn_stack_gate.py --folds 0,2 --ks 10,30,100
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from knn_memory_gate import OUT, PRED, TRUE, WIN, macro_auc, rank_by_fold  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

VOTES = ("knn_mean", "soft_mean", "knn_max", "soft_max")


def fit_predict(Xtr, ytr, Xte, C):
    out = np.zeros((len(Xte), ytr.shape[1]))
    for j in range(ytr.shape[1]):
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr[:, j])
        out[:, j] = lr.decision_function(Xte)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="30")
    ap.add_argument("--Cs", default="0.01,0.03,0.1,0.3,1")
    ap.add_argument("--save-run", default="", help="register the 'all votes, all labels' stacker OOF here")
    args = ap.parse_args()

    uids = (WIN / "uids.txt").read_text().splitlines()
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    oof = pd.read_csv(PROJECT / args.prod).set_index("StudyInstanceUID")
    pos = {u: i for i, u in enumerate(uids)}; rows = np.array([pos[u] for u in oof.index])
    n, T = len(uids), len(TARGETS)
    y = np.zeros((n, T), int); y[rows] = (oof[TRUE].to_numpy() > 0.5)
    p = np.full((n, T), 0.5); p[rows] = oof[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    hard_ids = set(json.load(open(PROJECT / "cache" / "hard_cohort_ids.json"))["ids"])
    hard = np.array([u in hard_ids for u in uids])
    folds = [int(x) for x in args.folds.split(",")]; ks = [int(x) for x in args.ks.split(",")]
    Cs = [float(x) for x in args.Cs.split(",")]
    m = np.isin(fold_of, folds); m[np.setdiff1d(np.arange(n), rows)] = False
    ff, yy, hh = fold_of[m], y[m], hard[m]

    blocks = {"head": rank_by_fold(np.log(p[m] / (1 - p[m])), ff)}
    for k in ks:
        arr = {v: np.zeros((n, T)) for v in VOTES}
        for f in folds:
            z = np.load(OUT / f"fold{f}_scores_k{k}.npz"); mf = fold_of == f
            for v in VOTES:
                arr[v][mf] = z[v][mf]
        for v in VOTES:
            blocks[f"{v}_k{k}"] = rank_by_fold(arr[v][m], ff)
    knn_ref = blocks["knn_mean_k30"]
    head = blocks["head"]

    def stack(feature_names, cross_label: bool):
        """-> pooled out-of-fold decision scores (n_m, T), chosen C per outer fold."""
        X_all = np.concatenate([blocks[b] for b in feature_names], 1)          # (n_m, B*T)
        B = len(feature_names)
        out = np.zeros((len(ff), T)); chosen = {}
        for f in folds:
            tr, te = ff != f, ff == f
            inner = [g for g in folds if g != f]
            if len(inner) >= 3:                                                # nested C choice
                score = {}
                for C in Cs:
                    pr = np.zeros((tr.sum(), T)); fi = ff[tr]
                    for g in inner:
                        a, b = fi != g, fi == g
                        pr[b] = predict(X_all[tr][a], yy[tr][a], X_all[tr][b], C, B, cross_label)
                    score[C] = macro_auc(yy[tr], rank_by_fold(pr, fi))
                C = max(score, key=score.get)
            else:
                C = Cs[len(Cs) // 2]
            chosen[f] = C
            out[te] = predict(X_all[tr], yy[tr], X_all[te], C, B, cross_label)
        return out, chosen

    def predict(Xtr, ytr, Xte, C, B, cross_label):
        if cross_label:
            return fit_predict(Xtr, ytr, Xte, C)
        res = np.zeros((len(Xte), T))
        for j in range(T):                                  # only label j's own columns
            cols = [b * T + j for b in range(B)]
            lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr[:, cols], ytr[:, j])
            res[:, j] = lr.decision_function(Xte[:, cols])
        return res

    def report(name, s):
        r = rank_by_fold(s, ff)
        per = {f: macro_auc(yy[ff == f], r[ff == f]) for f in folds}
        o = macro_auc(yy, r)
        print(f"  {name:34s} OOF {o:.4f}  Δ knn {o - macro_auc(yy, knn_ref):+.4f}  Δ head {o - macro_auc(yy, head):+.4f}  "
              f"hard {macro_auc(yy[hh], r[hh]):.4f}  typ {macro_auc(yy[~hh], r[~hh]):.4f}  | "
              + " ".join(f"f{f} {v:.4f}" for f, v in per.items()))
        return {"oof": o, "per_fold": per, "hard": macro_auc(yy[hh], r[hh]), "typical": macro_auc(yy[~hh], r[~hh])}

    print(f"prod {args.prod} | folds {folds} | k {ks} | {m.sum()} studies\n")
    res = {"head": report("head (prod)", head), "knn_mean_k30": report("kNN mean k30 (fixed rule)", knn_ref),
           "blend_w1": report("rank blend head+kNN w=1", (head + knn_ref) / 2)}
    saved = {}
    feats_own = ["head", "knn_mean_k30"]
    feats_all = ["head"] + [b for b in blocks if b != "head"]
    for name, fn, cross in (("stack head+kNN30, own label", feats_own, False),
                            ("stack head+kNN30, all labels", feats_own, True),
                            (f"stack all votes, own label", feats_all, False),
                            (f"stack all votes, all labels", feats_all, True)):
        s, chosen = stack(fn, cross)
        res[name] = {**report(name, s), "C": chosen, "features": fn, "cross_label": cross}
        saved[name] = s
        if name.endswith("all labels") and fn is feats_all:
            best_s = s
    # does the stacker fix the multi-finding regression?
    r_k, r_s, r_h = knn_ref, rank_by_fold(best_s, ff), head
    corr = lambda r: np.where(yy == 1, r, 1 - r).mean(1)
    npos = yy.sum(1)
    tab = pd.DataFrame({"n_pos": np.minimum(npos, 6), "knn - head": corr(r_k) - corr(r_h), "stack - head": corr(r_s) - corr(r_h)})
    print("\n  per-study correctness Δ by positive count (6 = 6+):\n" + tab.groupby("n_pos").mean().round(4).to_string())
    tag = Path(args.prod).parent.name + "_f" + "".join(map(str, folds)) + "_k" + "-".join(map(str, ks))
    json.dump(res, open(OUT / f"stack_{tag}.json", "w"), indent=1, default=str)
    print(f"\n  wrote {OUT}/stack_{tag}.json")
    if args.save_run:
        name = "stack all votes, all labels"
        run = PROJECT / args.save_run; run.mkdir(parents=True, exist_ok=True)
        r = rank_by_fold(saved[name], ff)
        df = pd.DataFrame({"StudyInstanceUID": np.array(uids)[m], "fold": ff})
        for j, t in enumerate(TARGETS):
            df[f"pred__{t}"] = r[:, j]; df[f"true__{t}"] = yy[:, j]
        df.to_csv(run / "preds_val.csv", index=False); df.to_csv(run / "oof.csv", index=False)
        rr = res[name]
        json.dump({"campaign": "knn-memory", "design": "posthoc-stacker", "variant": name, "prod": args.prod,
                   "features": rr["features"], "cross_label": True, "C_per_fold": rr["C"], "folds": folds, "ks": ks,
                   "note": "Idea #1: nested leave-one-fold-out per-label logistic over fold-ranked head logits and kNN votes "
                           "(knn/soft x mean/max) of ALL 12 labels. scripts/knn_stack_gate.py --save-run."},
                  open(run / "config.json", "w"), indent=1, default=str)
        json.dump({"train": None, "cv_overall": float(np.mean(list(rr["per_fold"].values()))),
                   "cv_per_fold": {f"fold{f}": v for f, v in rr["per_fold"].items()}, "oof": rr["oof"],
                   "cv_per_label": {t: macro_auc(yy[:, [j]], r[:, [j]]) for j, t in enumerate(TARGETS)},
                   "hard": rr["hard"], "typical": rr["typical"],
                   "control": {"run": "knn-memory-wmil", **res["knn_mean_k30"]}},
                  open(run / "scores.json", "w"), indent=1, default=str)
        print(f"  registered {run}")


if __name__ == "__main__":
    main()
