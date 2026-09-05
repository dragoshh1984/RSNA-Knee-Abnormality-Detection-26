"""Reproduce ONE shipped member exactly: fold 0, seed 2026, 336 px, 12 slices, 60 epochs.

The weights package is 20 members = 5 folds x 4 seeds. Member `44128e3ff3` is the one our
setup can be compared against without any confound:

    fold 0        == our holdout (report-text md5 %5 == 0), the same 881 studies
    seed 2026     == rsna_baseline.config.SEED, unchanged
    img 336, slices 12, group 3, crop 130 mm, band [0.20, 0.80]
    variant small, unfreeze_last 6, pool cls_mean, prior false
    epochs_done 60
    holdout 0.8381                                    <- the number to reproduce

The four fold-0 members (seeds 2026/7717/20260808/31337) scored 0.8381, 0.8335, 0.8383,
0.8375 — sd ~0.002. That is the seed noise floor on this holdout, so a reproduction landing
within roughly +-0.004 of 0.8381 has matched it, and a gap much larger than that is a real
difference in the pipeline rather than sampling.

Overrides versus the notebook default, all of them recorded in the member's own manifest
entry rather than invented here:

    N_GROUP_MAX          1  -> 4     12 cached slices per slot
    CACHE_BUDGET_MAX_GB  24 -> 48    the ceiling that would otherwise clamp it back
    EPOCHS               10 -> 60    epochs_done for this member
    RUNS       [r224, r336] -> [r336]   the member's resolution; r224 would only cost time

`EPOCHS` also sets `OneCycleLR(total_steps=...)`, so the schedule stretches with the
horizon exactly as it would have when the member was fitted.

Usage:  cd models/<run_dir> && uv run python ../../scripts/run_baseline_member_repro.py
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

TARGET_MEMBER = "44128e3ff3"
TARGET_HOLDOUT = 0.8381
N_GROUP_MAX = 4
CACHE_BUDGET_MAX_GB = 48.0
EPOCHS = 60
PROJECT = Path(__file__).parent.parent


def main() -> None:
    env.N_GROUP_MAX = config.N_GROUP_MAX = N_GROUP_MAX
    env.CACHE_BUDGET_MAX_GB = config.CACHE_BUDGET_MAX_GB = CACHE_BUDGET_MAX_GB

    pipeline.init()
    if config.CACHE_SLICES != 12:
        raise SystemExit(f"expected 12 cached slices per slot, planner chose "
                         f"{config.CACHE_SLICES}; raise CACHE_BUDGET_MAX_GB")

    # main() reads these from its own module namespace, so rebinding them here is enough.
    pipeline.EPOCHS = EPOCHS
    pipeline.RUNS = [{"name": "r336", "img": 336}]
    pipeline.find_weights = lambda: None   # force the training arm; package stays mounted

    rec = run_artifacts.install(pipeline, Path("."))
    try:
        pipeline.run()
    finally:
        rec.restore()
        folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
        summary = rec.write(targets=config.TARGETS,
                            fold_of=dict(zip(folds["StudyInstanceUID"], folds["fold"])))
        print(f"holdout predictions written: {summary}")
        got = summary.get("r336", {}).get("best_holdout")
        if got is not None:
            print(f"member {TARGET_MEMBER}: stored holdout {TARGET_HOLDOUT:.4f}, "
                  f"reproduced {got:.4f}, delta {got - TARGET_HOLDOUT:+.4f} "
                  f"(seed noise floor on this holdout is ~0.002 sd)")


if __name__ == "__main__":
    main()
