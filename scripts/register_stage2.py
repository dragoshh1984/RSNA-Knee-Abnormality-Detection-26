"""Register a 5-fold `train_stage2.py` run (heads on a frozen-feature bank) into the eval-explorer contract.

`train_stage2.py` runs several seeds and writes `preds_val_<variant>.csv` (one row per study x seed) and
`summary.json`. `register_folds.py` wants the `train_v2_folds.py` shape instead: `oof.csv` (one row per
study) + `scores_folds.json`. This writes those two from ONE seed's predictions, then defers to
`register_folds.py` so scoring, cohorts and the explorer files stay in that one tool.

Seed 0 by default because `train_stage2.py` computes its hard/typical cohorts on seed 0; the headline CV
(`cv_mean`, `per_fold`) is the 5-seed mean from `summary.json`, exactly as in the leaderboard row.

Usage:
    uv run python scripts/register_stage2.py models/aye-aye-mpatch-cv5 --variant FGATE_REG \
        --bank featbank_dinov2b_pre_mpatch --bank2 featbank_tipsv2b_pre_mpatch --campaign tips-fusion --note "..."
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--bank2", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--campaign", default="tips-fusion")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    run = args.run_dir.resolve()
    preds = pd.read_csv(run / f"preds_val_{args.variant}.csv")
    oof = preds[preds["seed"] == args.seed].drop(columns="seed")
    if sorted(oof["fold"].unique()) != [0, 1, 2, 3, 4]:
        raise SystemExit(f"{run.name}: seed {args.seed} covers folds {sorted(oof['fold'].unique())}, not 0-4")
    if oof["StudyInstanceUID"].duplicated().any():
        raise SystemExit(f"{run.name}: duplicate studies for seed {args.seed} (appended rerun?)")
    oof.to_csv(run / "oof.csv", index=False)

    s = json.loads((run / "summary.json").read_text())[args.variant]
    per_fold = {f"fold{f}": float(v) for f, v in sorted(s["per_fold_mean"].items())}
    vals = list(per_fold.values())
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)), "per_fold": per_fold,
               "epochs": 40, "img": 336, "slices": None, "seed": 2026,
               "variant": {"design": "stage2-bank", "variant": args.variant, "desc": s["desc"],
                           "bank": args.bank, "bank2": args.bank2 or None, "seeds": "2026-2030 (5)",
                           "registered_seed": 2026 + args.seed, "cv_seed_sd": s["cv_seed_sd"],
                           "oof_seed_mean": s["oof_seed_mean"], "hard_seed0": s["hard"],
                           "typical_seed0": s["typical"], "params_k": s["params_k"]}},
              open(run / "scores_folds.json", "w"), indent=1)
    subprocess.run([sys.executable, str(PROJECT / "scripts" / "register_folds.py"), str(run),
                    "--campaign", args.campaign, "--note", args.note], check=True)


if __name__ == "__main__":
    main()
