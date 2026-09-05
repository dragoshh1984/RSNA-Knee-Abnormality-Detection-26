"""Run the pilkwang baseline's TRAINING arm (the no-weights-package path of main()).

The kernel picks its path by whether a weights package is mounted under /kaggle/input.
Ours is mounted (we want it for inference), so this entrypoint pins `find_weights` to
None in the pipeline namespace — main() then runs exactly the notebook's training path:
full train cache decode, r224-vs-r336 fine-tune comparison, holdout/annotation logging,
per-configuration submissions.

Usage:  cd models/<run_dir> && uv run python ../../scripts/run_baseline_train.py
(the kernel writes submission*.csv into the CWD)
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
from rsna_baseline import config, pipeline

PROJECT = Path(__file__).parent.parent


def main() -> None:
    pipeline.init()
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
