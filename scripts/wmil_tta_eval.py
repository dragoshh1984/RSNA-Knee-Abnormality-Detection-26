"""Measure the established TTA policy on the window-MIL 5-fold models, no retraining.

WHAT IS BEING TESTED. `infer_v2.TTA_VIEWS` = [(k_eval=10, none), (k_eval=6, shift 5%)] is the
policy that scored +0.0041 mean / 5/5 folds over 19 tricks tested on the DINOv2 CLS-readout
family, and transferred to the LB near 1:1 (+0.0027 local -> +0.002 LB) — unlike model-diversity
averaging, which gained locally three times and delivered <=0 on the LB. Window-MIL changes the
readout (per-patch prediction, top-32 over window probabilities, then max over series), so the
policy has to be re-measured rather than assumed: a max over series is order-statistics, and
averaging two views' probabilities before that max is not the same operation it was under a
mean-pooled CLS readout.

WHAT THIS IS NOT. It re-scores the SAVED val-optimal checkpoints on their own held-out folds.
That is the same protocol the +0.0041 figure was measured under, and it is honest because no
checkpoint was selected using TTA — but it is a post-hoc evaluation policy, so the no-TTA column
here must reproduce each fold's recorded `best_holdout` before the TTA column means anything.
That check is asserted, not eyeballed.

Usage:
    uv run python scripts/wmil_tta_eval.py --run models/wmil-mlp-cv5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.data import load_targets  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"


def rank_norm(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a, dtype=np.float64)
    for j in range(a.shape[1]):
        order = np.argsort(a[:, j], kind="mergesort")
        r = np.empty(len(order), dtype=np.float64)
        r[order] = np.arange(len(order), dtype=np.float64)
        out[:, j] = r / max(len(order), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("models/wmil-mlp-cv5"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--views", default="",
                    help="override the TTA policy, e.g. '10:none,8:shift'. Default: infer_v2.TTA_VIEWS. "
                         "Motivation: the post-hoc k_eval sweep found k=8 (all 24 slices) +0.0019 5/5 "
                         "folds; the shipped policy's second view still reads 18 of 24.")
    ap.add_argument("--tag", default="tta", help="output dir suffix: models/<run>-<tag>/")
    ap.add_argument("--tol", type=float, default=2e-4,
                    help="max allowed |no-TTA AUC - recorded best_holdout| before aborting")
    args = ap.parse_args()

    run = PROJECT / args.run
    folds_scores = json.loads((run / "scores_folds.json").read_text())
    recorded = {int(d["fold"]): d["best_holdout"] for d in folds_scores["per_fold_detail"]}
    src = folds_scores.get("merged_from", {})
    variant = folds_scores.get("variant") or {}

    uids, C, M = cache_memmap.load(str(CACHE))
    ND = np.load(CACHE / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    folds = np.array([fmap[u] for u in uids])
    keep = set(np.where(W.sum(1) > 0)[0].tolist())

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"backbone": variant.get("backbone", "vit_base_patch14_dinov2.lvd142m"),
           "img": 336, "meta": bool(variant.get("meta", True)),
           # Existing checkpoints predate the window-MIL fields in best.pt, so the geometry
           # must be supplied here; new ones carry it themselves.
           "window_mil": bool(variant.get("window_mil", True)),
           "window_head": variant.get("window_head", "mlp"),
           "window_topk": int(variant.get("window_topk", 32))}
    if args.views:
        tf = {"none": None, "shift": infer_v2.shift_uint8}
        infer_v2.TTA_VIEWS = [(int(k), tf[t]) for k, t in (v.split(":") for v in args.views.split(","))]
    print(f"  model cfg: {cfg}")
    print(f"  TTA policy: {infer_v2.TTA_VIEWS}\n")

    rows, per_fold = [], {}
    out = run.parent / f"{run.name}-{args.tag}"
    for k in sorted(recorded):
        ck = run / f"fold{k}" / "best.pt"
        if not ck.is_file():
            raise SystemExit(f"missing {ck} — re-run wmil_merge_folds.py --link-checkpoints")
        idx = np.array([i for i in np.where(folds == k)[0] if i in keep])
        y = (Y[idx] > 0.5).astype(int)
        model = infer_v2.build_member(ck, cfg, dev)

        t0 = time.time()
        p_base = infer_v2.predict_member(model, C, ND, META, M, idx, dev,
                                         k_eval=int(variant.get("k_eval", 6)),
                                         batch=args.batch, tta=False)
        t_base = time.time() - t0
        t0 = time.time()
        p_tta = infer_v2.predict_member(model, C, ND, META, M, idx, dev,
                                        batch=args.batch, tta=True)
        t_tta = time.time() - t0
        infer_v2.release(model, dev)

        a_base, a_tta = macro_auc(y, p_base), macro_auc(y, p_tta)
        drift = abs(a_base - recorded[k])
        flag = "" if drift <= args.tol else f"  ** DRIFT {drift:.4f} vs recorded **"
        print(f"  fold {k}: no-TTA {a_base:.4f} (recorded {recorded[k]:.4f}){flag}  "
              f"TTA {a_tta:.4f}  delta {a_tta - a_base:+.4f}   "
              f"[{t_base:.0f}s / {t_tta:.0f}s]", flush=True)
        if drift > args.tol:
            raise SystemExit(
                f"fold {k}: the no-TTA path does not reproduce the recorded score "
                f"({a_base:.4f} vs {recorded[k]:.4f}). The eval path differs from training's; "
                f"a TTA delta measured on top of it would be meaningless. Fix before reading on.")
        per_fold[k] = {"no_tta": a_base, "tta": a_tta, "delta": a_tta - a_base}
        d = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in idx], "fold": k})
        for j, t in enumerate(TARGETS):
            d[f"pred__{t}"] = p_tta[:, j]
            d[f"true__{t}"] = y[:, j]
        rows.append(d)
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / f"fold{k}_tta_preds.csv", index=False)
        json.dump(per_fold, open(out / "per_fold_progress.json", "w"), indent=1)

    oof = pd.concat(rows, ignore_index=True)
    # float64 throughout: the prediction columns are float32, and pandas 3 raises
    # LossySetitemError rather than upcasting when a float64 rank block is assigned back.
    pcols = [f"pred__{t}" for t in TARGETS]
    normed = oof.copy()
    normed[pcols] = normed[pcols].astype("float64")
    for k in sorted(per_fold):
        m = (normed["fold"] == k).to_numpy()
        normed.loc[m, pcols] = rank_norm(normed.loc[m, pcols].to_numpy())
    yy = normed[[f"true__{t}" for t in TARGETS]].to_numpy() > 0.5
    pp = normed[[f"pred__{t}" for t in TARGETS]].to_numpy()
    hard = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    hm = normed["StudyInstanceUID"].isin(hard).to_numpy()

    deltas = np.array([v["delta"] for v in per_fold.values()])
    res = {"tta_views": [[k, (f.__name__ if f else None)] for k, f in infer_v2.TTA_VIEWS],
           "per_fold": {f"fold{k}": v for k, v in per_fold.items()},
           "cv_no_tta": float(np.mean([v["no_tta"] for v in per_fold.values()])),
           "cv_tta": float(np.mean([v["tta"] for v in per_fold.values()])),
           "cv_delta": float(deltas.mean()), "folds_positive": int((deltas > 0).sum()),
           "n_folds": len(per_fold),
           "oof_tta_rank": macro_auc(yy, pp),
           "hard_tta": macro_auc(yy[hm], pp[hm]), "typical_tta": macro_auc(yy[~hm], pp[~hm]),
           "source": src}
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof.csv", index=False)
    json.dump(res, open(out / "tta_scores.json", "w"), indent=1)

    print(f"\n  CV no-TTA {res['cv_no_tta']:.4f}  ->  TTA {res['cv_tta']:.4f}   "
          f"delta {res['cv_delta']:+.4f}  ({res['folds_positive']}/{res['n_folds']} folds positive)")
    print(f"  OOF(rank) with TTA {res['oof_tta_rank']:.4f}   "
          f"hard {res['hard_tta']:.4f}   typical {res['typical_tta']:.4f}")
    print(f"  wrote {out}/tta_scores.json + oof.csv")


if __name__ == "__main__":
    main()
