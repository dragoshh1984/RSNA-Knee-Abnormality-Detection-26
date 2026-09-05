"""Baseline training arm at the 12-slice configuration the shipped weights were fitted at.

`scripts/run_baseline_train.py` reproduces the notebook's *default*, which on any machine
resolves to 3 slices per slot because `N_GROUP_MAX = 1` bounds `plan_cache` regardless of
available memory. The 20 members in `pilkwang/rsna-knee-weights` were fitted at **12**
slices (`manifest.json` → pixel_group → "slices": 12). This entrypoint is the same code
at that configuration, so its holdout is comparable to the members' recorded `holdout`.

Only two knobs are overridden, both budget ceilings rather than modelling choices:

    N_GROUP_MAX          1  -> 4     4 groups x GROUP(3) = 12 cached slices per slot
    CACHE_BUDGET_MAX_GB  24 -> 48    the ceiling that would otherwise clamp it back

Sizing, with 4407 train + a 30% test allowance = 5729 studies at 6 slots x 336px:
3.61 GiB per cached slice, so 12 slices needs a 43.4 GiB budget — hence 48. The array
actually allocated for the training corpus is 4407 x 6 x 12 x 336^2 = 34.2 GiB, which the
machine's ~169 GB comfortably holds. Nothing about the model, optimiser, schedule,
augmentation, labels or split changes.

These are patched into `rsna_baseline.env`, not `rsna_baseline.config`: `env.py` imports
both names by value at import time, so `plan_cache` reads its own module's bindings.
`config` is kept in step so anything reading it later sees the same numbers.

Usage:  cd models/<run_dir> && uv run python ../../scripts/run_baseline_train_12sl.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401  (registers this PID with monitor.py)

import pandas as pd

import run_artifacts
from rsna_baseline import config, env, pipeline

N_GROUP_MAX = 4
CACHE_BUDGET_MAX_GB = 48.0
PROJECT = Path(__file__).parent.parent


def main() -> None:
    # plan_cache() closes over env's bindings; config is updated for consistency only.
    env.N_GROUP_MAX = config.N_GROUP_MAX = N_GROUP_MAX
    env.CACHE_BUDGET_MAX_GB = config.CACHE_BUDGET_MAX_GB = CACHE_BUDGET_MAX_GB

    pipeline.init()
    if config.CACHE_SLICES != 12:
        raise SystemExit(
            f"expected 12 cached slices per slot, planner chose {config.CACHE_SLICES}; "
            f"raise CACHE_BUDGET_MAX_GB (memory available now: {env.available_gb():.0f} GB)")
    pipeline.find_weights = lambda: None   # force the training arm; package stays mounted

    # The kernel's main() keeps its val-optimal state in a local and writes only test
    # submissions, so nothing per-study survives it. Record the holdout predictions so the
    # run can be registered in the eval explorer, as CLAUDE.md requires.
    rec = run_artifacts.install(pipeline, Path("."))
    try:
        pipeline.run()
    finally:
        rec.restore()
        folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
        summary = rec.write(targets=config.TARGETS,
                            fold_of=dict(zip(folds["StudyInstanceUID"], folds["fold"])))
        print(f"holdout predictions written: {summary}")


if __name__ == "__main__":
    main()
