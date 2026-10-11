"""Compare an eval-only prediction CSV against a reference preds_val.csv (deploy-parity standard of
`scripts/lq_verify_deploy.py` check A: max |dp| <= 2e-3 and Spearman >= 0.9999 per study x label).

Used for NEXT_STEPS_series_adapters.md §4.4: `train_v2_folds.py --series-set slots --eval-ckpt
models/zorse-f0/fold0/best.pt --eval-limit N` must reproduce zorse fold 0's own held-out predictions.

Usage:
  uv run python scripts/series_parity_compare.py --pred models/<out>/eval_<tag>_fold0.csv \
      --ref models/zorse-f0/fold0/preds_val.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TOL_ABS, TOL_RHO = 2e-3, 0.9999


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--min-studies", type=int, default=100)
    args = ap.parse_args()
    a = pd.read_csv(args.pred).set_index("StudyInstanceUID")
    b = pd.read_csv(args.ref).set_index("StudyInstanceUID")
    common = [u for u in a.index if u in b.index]
    if len(common) != len(a):
        raise SystemExit(f"{len(a) - len(common)} predicted studies are missing from the reference")
    cols = [c for c in a.columns if c.startswith("pred__")]
    pa, pb = a.loc[common, cols].to_numpy(float), b.loc[common, cols].to_numpy(float)
    ta = a.loc[common, [c.replace("pred__", "true__") for c in cols]].to_numpy()
    tb = b.loc[common, [c.replace("pred__", "true__") for c in cols]].to_numpy()
    d = np.abs(pa - pb)
    rho = float(spearmanr(pa.ravel(), pb.ravel()).correlation)
    per_label = {c.replace("pred__", ""): float(d[:, j].max()) for j, c in enumerate(cols)}
    res = {"n_studies": len(common), "n_cells": int(d.size), "max_abs_dp": float(d.max()),
           "mean_abs_dp": float(d.mean()), "spearman": rho, "targets_identical": bool(np.array_equal(ta, tb)),
           "max_abs_dp_per_label": per_label,
           "pass": bool(len(common) >= args.min_studies and d.max() <= TOL_ABS and rho >= TOL_RHO
                        and np.array_equal(ta, tb))}
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
