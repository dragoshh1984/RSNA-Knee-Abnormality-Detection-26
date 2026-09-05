"""Count how many of each slot-image's cached slices are genuinely distinct.

`read_slot` samples k positions across the slice band, takes `np.unique`, and then **pads by
repeating the last index** when the band holds fewer distinct slices than were asked for. At
k_cache=24 over band 0.20-0.80 that fires for ~91% of series: measured over 681 slot-images,
the mean number of distinct slices among the 24 is **17.8** (median 19, min 10, only 8% have
all 24). So the tail of every such slot-image is copies of one edge slice, and the sampler has
been feeding the trunk ~3 duplicates out of every 12 slices.

Because padding only ever appends repeats of the LAST unique index, every duplicate is
trailing — so the count is found by walking back from index -1 while planes stay equal.

Writes `n_distinct.npy` (n_study, n_slot) int16 beside the cache. Absent slots get 0.

Usage:  uv run python scripts/compute_distinct_slices.py --cache cache/dualstage_24sl_336px
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np

from dualstage import cache_memmap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path,
                    default=Path(__file__).parent.parent / "cache" / "dualstage_24sl_336px")
    args = ap.parse_args()

    uids, C, M = cache_memmap.load(args.cache)
    n_study, n_slot, k_cache = C.shape[:3]
    out = np.zeros((n_study, n_slot), np.int16)
    t0 = time.time()

    for i in range(n_study):
        for k in range(n_slot):
            if M[i, k] < 0.5:
                continue
            last = C[i, k, k_cache - 1]
            j = k_cache - 1
            while j > 0 and np.array_equal(C[i, k, j - 1], last):
                j -= 1
            out[i, k] = j + 1          # planes 0..j are the distinct ones
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{n_study}  {el:.0f}s  ETA {(n_study - i - 1) * el / (i + 1):.0f}s",
                  flush=True)

    np.save(args.cache / "n_distinct.npy", out)
    present = out[M > 0.5]
    print(f"\nwrote {args.cache / 'n_distinct.npy'}")
    print(f"distinct slices per present slot-image: mean {present.mean():.1f} "
          f"median {np.median(present):.0f} min {present.min()} max {present.max()}")
    print(f"slot-images with all {k_cache} distinct: {(present == k_cache).mean():.1%}")


if __name__ == "__main__":
    main()
