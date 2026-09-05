"""Run the pilkwang baseline end to end, exactly as the Kaggle kernel would.

With the weights package present under /kaggle/input, this is the inference path
(decode test studies, verify each member's fingerprint, rank-mean ensemble); with no
package it trains the two-resolution comparison from scratch.

Usage:  uv run python scripts/run_baseline.py            (writes submission*.csv to CWD)
"""

import os
import sys
from pathlib import Path

# The kernel pins BLAS pools to 4 threads (config.py setdefault); route our thread guard
# through the same cap so both mechanisms agree.
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401  (registers this PID with monitor.py)

from rsna_baseline import pipeline


def main() -> None:
    pipeline.init()
    pipeline.run()


if __name__ == "__main__":
    main()
