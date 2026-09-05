"""Thread/CPU guard. Import FIRST in every entry script, before numpy/torch.

Caps BLAS/OMP thread pools so parallel workers don't oversubscribe the box.
Opt-in cap via RSNA_KNEE_MAX_THREADS; defaults to all cores. Read the cap from
here (``max_threads()``) instead of hard-coding ``n_jobs=-1`` anywhere.
"""

import os

_ENV_VAR = "RSNA_KNEE_MAX_THREADS"


def max_threads() -> int:
    cap = os.environ.get(_ENV_VAR)
    n_cores = os.cpu_count() or 1
    if cap is None:
        return n_cores
    n = int(cap)
    if n < 1:
        raise ValueError(f"{_ENV_VAR}={cap!r} must be >= 1")
    return min(n, n_cores)


def _apply() -> None:
    n = str(max_threads())
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, n)


_apply()
