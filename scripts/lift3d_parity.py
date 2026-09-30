"""S2 acceptance: the lift3d slice cache reproduces `cache/dualstage_24sl_336px` bit for bit.

For N studies whose series are all cached: take each present slot's padded 24-index band
from `slices.u8`, reverse it for right-knee sagittal (the 2D rule), and compare with the 2D
cache. Accept: identical; <= 1 grey level only if bilinear numerics differ; larger = bug.

Usage:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run python scripts/lift3d_parity.py --studies 50
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from lift3d import manifest as M  # noqa: E402

SLOT_2D = ["SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS", "SAG_FLUID_NOFS", "COR_T1", "SAG_T1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--slices", type=Path, default=PROJECT / "cache" / "lift3d_slices_336")
    ap.add_argument("--cache2d", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--studies", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--filter", choices=["none", "uncropped", "decode_fail", "nonsquare"], default="none",
                    help="restrict to studies holding a series on a rare pixel path")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d" / "parity.json")
    args = ap.parse_args()

    man = M.load(args.manifest)
    s = man.series
    smeta = json.loads((args.slices / "meta.json").read_text())
    pix = np.memmap(args.slices / "slices.u8", dtype=np.uint8, mode="r",
                    shape=tuple(smeta["shape"]))
    done = np.load(args.slices / "done.npy")
    stats = np.load(args.slices / "stats.npy")

    m2 = json.loads((args.cache2d / "meta.json").read_text())
    if m2["slots"] != SLOT_2D or m2["band"] != man.meta["band"] or m2["crop_mm"] != man.meta["crop_mm"]:
        raise SystemExit(f"2D cache config differs: {m2['slots']} {m2['band']} {m2['crop_mm']}")
    c2 = np.memmap(args.cache2d / "cache.dat", dtype=np.uint8, mode="r", shape=tuple(m2["shape"]))
    mask2 = np.load(args.cache2d / "mask.npy")
    uid2 = {u: i for i, u in enumerate(m2["uids"])}

    per_study_done = s.assign(done=done).groupby("study")["done"].all()
    ready = sorted(per_study_done[per_study_done].index)
    if args.filter == "uncropped":
        ready = sorted(set(ready) & set(s.loc[~s["crop"].astype(bool), "study"]))
    elif args.filter == "decode_fail":
        ready = sorted(set(ready) & set(s.loc[stats[:, 3] > 0, "study"]))
    elif args.filter == "nonsquare":
        ready = sorted(set(ready) & set(s.loc[s["R"] != s["C"], "study"]))
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(ready, size=min(args.studies, len(ready)), replace=False))
    print(f"{len(ready)} fully cached studies; checking {len(chosen)}")

    rows, hist = [], np.zeros(256, np.int64)
    for st in chosen:
        i2 = uid2[st]
        present = set(s.loc[s.study == st, "slot"])
        for k, name in enumerate(SLOT_2D):
            if (name in present) != bool(mask2[i2, k] > 0.5):
                rows.append({"study": st, "slot": name, "error": "presence differs"})
                continue
            if name not in present:
                continue
            r = s[(s.study == st) & (s.slot == name)].iloc[0]
            i = int(r.series_idx)
            if stats[i, 0] != 1.0:
                rows.append({"study": st, "slot": name, "error": f"status {stats[i, 0]}"})
                continue
            band = pix[int(r.offset) + man.band_idx[i]]           # DICOM order, padded
            if r.side == "R" and r.plane == "Sagittal":
                band = band[::-1]
            ref = np.asarray(c2[i2, k])
            d = np.abs(band.astype(np.int16) - ref.astype(np.int16))
            hist += np.bincount(d.ravel(), minlength=256)[:256]
            rows.append({"study": st, "slot": name, "side": r.side, "plane": r.plane,
                         "crop": bool(r.crop), "max_diff": int(d.max()),
                         "n_px_diff": int((d > 0).sum()),
                         "n_slices_diff": int((d.reshape(24, -1).max(1) > 0).sum())})

    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    max_diff = max((r["max_diff"] for r in ok), default=-1)
    n_ident = sum(r["max_diff"] == 0 for r in ok)
    verdict = ("PASS bit-identical" if not errors and max_diff == 0 else
               "PASS within 1 grey level" if not errors and max_diff == 1 else "FAIL")
    sides = {}
    for r in ok:
        sides[f"{r['side'] or 'None'}/{r['plane']}"] = sides.get(f"{r['side'] or 'None'}/{r['plane']}", 0) + 1
    summary = {"studies": len(chosen), "slot_series_checked": len(ok), "errors": errors,
               "bit_identical_series": n_ident, "max_abs_diff": max_diff,
               "pixels_compared": int(hist.sum()), "pixels_differing": int(hist[1:].sum()),
               "diff_histogram_nonzero": {int(v): int(c) for v, c in enumerate(hist) if c and v},
               "side_plane_counts": sides, "verdict": verdict,
               "worst": sorted(ok, key=lambda r: -r["n_px_diff"])[:5]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "worst"}, indent=1))
    if max_diff > 0:
        print("worst:", json.dumps(summary["worst"], indent=1))


if __name__ == "__main__":
    main()
