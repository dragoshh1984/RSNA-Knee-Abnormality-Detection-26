"""Per-(study, slot) acquisition parameters, for the metadata-conditioning arms.

The six-slot scheme already encodes plane x fluid-sensitive x fat-sat — a learned slot
embedding carries that for free. What it does not carry is the *continuous* acquisition
physics: repetition and echo time set the contrast weighting, pixel spacing sets the
physical scale (it varies 3.4x across this corpus), slice thickness sets the through-plane
resolution. The model currently has to infer all of it from pixels.

Writes `slot_meta.npy` (n_study, n_slot, 5) float32 beside the cache, aligned to the cache's
own uid order, plus `slot_meta_cols.json`. Absent slots are zero and are masked downstream.

Values are stored raw; normalisation happens at training time so the statistics can be
recomputed without redoing the header pass.

Usage:  uv run python scripts/extract_slot_meta.py --cache cache/dualstage_24sl_336px
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd

from dualstage import cache_memmap
from dualstage.data import ensure_root
from rsna_baseline.config import SLOTS
from rsna_baseline.data import annotate, pick_slots, walk

COLS = ["RepetitionTime", "EchoTime", "px_spacing", "slice_thickness", "n_slices"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path,
                    default=Path(__file__).parent.parent / "cache" / "dualstage_24sl_336px")
    args = ap.parse_args()

    uids, C, M = cache_memmap.load(args.cache)
    root = ensure_root()
    hdr = annotate(walk("train_series"))
    series = pd.read_csv(root / "train_series.csv")
    plane_map = dict(zip(series["SeriesInstanceUID"], series["Anatomical_Plane"]))
    # The cache's own recorded slot rule (absent = strict): a plane-fallback cache's slot_meta must describe the
    # series that cache actually holds in each slot.
    fb = json.loads((args.cache / "meta.json").read_text()).get("rules", {}).get("plane_fallback")
    slot_map = pick_slots(hdr, plane_map, plane_fallback=fb or None)

    out = np.zeros((len(uids), len(SLOTS), len(COLS)), np.float32)
    for i, u in enumerate(uids):
        chosen = slot_map.get(u, {})
        for k, (name, _, _, _) in enumerate(SLOTS):
            r = chosen.get(name)
            if r is None:
                continue
            def num(v, default=0.0):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return default
            px = getattr(r, "px", None)
            thick = num(getattr(r, "SliceThickness", None))
            out[i, k] = [num(getattr(r, "RepetitionTime", None)),
                         num(getattr(r, "EchoTime", None)),
                         num(px), thick, float(getattr(r, "n_slices", 0) or 0)]

    np.save(args.cache / "slot_meta.npy", out)
    (args.cache / "slot_meta_cols.json").write_text(json.dumps(COLS))
    present = out[M > 0.5]
    print(f"wrote {args.cache / 'slot_meta.npy'}  shape {out.shape}")
    for j, c in enumerate(COLS):
        v = present[:, j]
        nz = v[v > 0]
        print(f"  {c:18s} nonzero {len(nz) / max(len(v), 1):5.1%}  "
              f"median {np.median(nz) if len(nz) else 0:8.2f}  "
              f"p1 {np.percentile(nz, 1) if len(nz) else 0:8.2f}  "
              f"p99 {np.percentile(nz, 99) if len(nz) else 0:8.2f}")


if __name__ == "__main__":
    main()
