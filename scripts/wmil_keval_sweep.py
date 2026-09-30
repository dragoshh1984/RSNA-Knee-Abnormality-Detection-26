"""Post-hoc k_eval x top-k sweep on the finished window-MIL 5-fold models. No training.

WHY. Every winning volumetric recipe uses ALL slices; we cache 24 per series and evaluate on
18 (k_eval=6 triplets x 3). k_eval=8 reads all 24. But window-MIL's level-1 pool is a FIXED
top-32 over a candidate set whose size scales with k (576 patches per triplet): 3456 windows
at k=6, 4608 at k=8. A fixed k therefore changes the effective quantile (0.93% -> 0.69%), so
"more slices" and "sharper selection" are confounded unless top-k is scaled with the candidate
count. This sweeps both axes so the two effects can be read separately.

Same protocol as `wmil_tta_eval.py`: re-score the saved val-optimal checkpoints on their own
held-out folds; the (k_eval=6, top-32) cell must reproduce each fold's recorded best_holdout
or the run aborts.

Usage:
    uv run python scripts/wmil_keval_sweep.py --run models/wmil-mlp-cv5 --keval 6,8 --topk 32,43
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.data import load_targets  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("models/wmil-mlp-cv5"))
    ap.add_argument("--keval", default="6,8")
    ap.add_argument("--topk", default="32,43", help="43 = 32 * 4608/3456, quantile-matched for k=8")
    ap.add_argument("--zsmooth", default="none,smooth,pair",
                    help="post-hoc z-filter on the trained model's logits (no retraining)")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    run = PROJECT / args.run
    fs = json.loads((run / "scores_folds.json").read_text())
    recorded = {int(d["fold"]): d["best_holdout"] for d in fs["per_fold_detail"]}
    v = fs.get("variant") or {}
    cfg = {"backbone": v["backbone"], "img": 336, "meta": bool(v["meta"]),
           "window_mil": True, "window_head": v["window_head"], "window_topk": int(v["window_topk"])}

    uids, C, M = cache_memmap.load(str(CACHE))
    ND = np.load(CACHE / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    folds = np.array([fmap[u] for u in uids]); keep = set(np.where(W.sum(1) > 0)[0].tolist())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kevals = [int(x) for x in args.keval.split(",")]
    topks = [int(x) for x in args.topk.split(",")]
    zs = [x.strip() for x in args.zsmooth.split(",")]
    cells = [(k, t, z) for k in kevals for t in topks for z in zs]
    res = {f"k{k}_top{t}_{z}": {} for k, t, z in cells}
    print(f"  {len(cells)} cells x {len(recorded)} folds; control cell = k6_top32_none\n")

    for f in sorted(recorded):
        idx = np.array([i for i in np.where(folds == f)[0] if i in keep]); y = (Y[idx] > 0.5).astype(int)
        model = infer_v2.build_member(run / f"fold{f}" / "best.pt", cfg, dev)
        line = f"  fold {f} (rec {recorded[f]:.4f}):"
        for k, t, z in cells:
            model.window_topk = t; model.window_zsmooth = z          # plain attrs, read per forward
            t0 = time.time()
            p = infer_v2.predict_member(model, C, ND, META, M, idx, dev, k_eval=k, batch=args.batch)
            a = macro_auc(y, p); res[f"k{k}_top{t}_{z}"][f"fold{f}"] = a
            line += f"  k{k}/t{t}/{z[:2]} {a:.4f}"
            if (k, t, z) == (6, 32, "none") and abs(a - recorded[f]) > 2e-4:
                raise SystemExit(f"fold {f}: control cell {a:.4f} != recorded {recorded[f]:.4f}; eval path drifted")
        print(line, flush=True)
        infer_v2.release(model, dev)

    ctrl = np.mean(list(res["k6_top32_none"].values()))
    print(f"\n  {'cell':22s} {'CV':>7} {'delta':>8}  folds+")
    for name, d in res.items():
        vals = np.array(list(d.values())); cv = vals.mean()
        cvals = np.array([res['k6_top32_none'][k] for k in d]); pos = int((vals > cvals).sum())
        print(f"  {name:22s} {cv:.4f} {cv-ctrl:+8.4f}  {pos}/{len(vals)}")
    out = run.parent / f"{run.name}-keval"; out.mkdir(exist_ok=True)
    json.dump({"control": "k6_top32_none", "cv_control": ctrl, "cells": res}, open(out / "keval_sweep.json", "w"), indent=1)
    print(f"\n  wrote {out}/keval_sweep.json")


if __name__ == "__main__":
    main()
