"""S9 acceptance: window -> DICOM -> patient -> canonical-grid mapping (`lift3d.window_coords`).

Checks
 (a) triplet map == `dualstage.v2data.load_triplets` (jitter off, k_eval=6) for n_distinct 1..24,
     using an index-coded fake cache.
 (b) 20 random windows (5 each: R sagittal, R coronal/axial, L sagittal, L coronal/axial), with
     pixels re-rendered FROM DICOM (lift3d.slice_cache.process_series, independent of both caches):
     b1 the 14x14 patch at the mapped DICOM slice is bit-identical to the 2D cache window;
     b2 bilinear resampling of the normalised, cropped DICOM slice at the mapped continuous
        (row, col) of all 196 pixel centres reproduces the 2D window (<= 1 grey level expected).
 (c) round trip: token_coords(pixel_to_patient(window)) == (s, r, c).
 (d) patient_to_grid(voxel_centres) == the lifted array's index grid (mirror included), 20 studies.
 (e) coverage: fraction of k_eval=6 window centres inside the 32³ grid, 100 studies.

Usage:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run python scripts/lift3d_window_coords_check.py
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
from scipy.ndimage import map_coordinates  # noqa: E402

from dualstage.v2data import load_triplets  # noqa: E402
from lift3d import lift as L  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d import slice_cache as SC  # noqa: E402
from lift3d import window_coords as WC  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402

K_EVAL = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--cache2d", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d" / "window_coords_check.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    res: dict = {}

    # (a) triplet map vs production sampler
    fake = np.arange(24, dtype=np.uint8).reshape(1, 1, 24, 1, 1)
    bad_a = 0
    for nd in range(1, 25):
        got = load_triplets(fake, np.array([[nd]]), [0], K_EVAL, False, None)[0, 0, :, :, 0, 0]
        bad_a += int(not np.array_equal(got, WC.triplet_cache_indices(nd, K_EVAL)))
    res["a_triplet_map_mismatches_of_24"] = bad_a

    man = M.load(args.manifest)
    s = man.series
    m2 = json.loads((args.cache2d / "meta.json").read_text())
    c2 = np.memmap(args.cache2d / "cache.dat", dtype=np.uint8, mode="r", shape=tuple(m2["shape"]))
    nd2 = np.load(args.cache2d / "n_distinct.npy")
    uid2 = {u: i for i, u in enumerate(m2["uids"])}

    # (b, c) 20 stratified random windows
    strata = {"R_sag": (s.side == "R") & (s.plane == "Sagittal"),
              "R_cor_ax": (s.side == "R") & (s.plane != "Sagittal"),
              "L_sag": (s.side == "L") & (s.plane == "Sagittal"),
              "L_cor_ax": (s.side == "L") & (s.plane != "Sagittal")}
    rows = []
    for name, sel in strata.items():
        for i in rng.choice(np.flatnonzero(sel.to_numpy()), size=5, replace=False):
            r = s.iloc[i]
            ss = L.study_series(man, r.study)[r.slot]
            nd = int(nd2[uid2[r.study], int(r.slot_idx)])
            w = int(rng.integers(0, K_EVAL * WC.TOKENS_PER_TRIPLET))
            ti, pr, pc = (int(v) for v in WC.split_window(w))
            sd, row, col, t = WC.window_to_dicom(ss, man.band_idx[i], nd, w, K_EVAL)
            sd, t = int(sd), int(t)
            ref = np.asarray(c2[uid2[r.study], int(r.slot_idx), t,
                                pr * 14:(pr + 1) * 14, pc * 14:(pc + 1) * 14])
            o, n = int(r.offset), int(r.n_slices)
            full, st = SC.process_series(str(r.dir), man.files[o:o + n], man.band_idx[i],
                                         float(r.px), str(r.plane), str(r.side))
            b1 = int(np.abs(full[sd, pr * 14:(pr + 1) * 14, pc * 14:(pc + 1) * 14].astype(int)
                            - ref.astype(int)).max())
            # b2: continuous resample of the normalised cropped DICOM slice at mapped pixel centres
            a = SC._decode(os.path.join(str(r.dir), man.files[o + sd]))
            a = a[ss.r0:ss.r0 + ss.h, ss.c0:ss.c0 + ss.w] if bool(r.crop) else a
            a = np.clip((a - st["lo_v"]) / max(st["hi_v"] - st["lo_v"], 1e-6), 0, 1)
            yy, xx = np.meshgrid(np.arange(pr * 14, (pr + 1) * 14), np.arange(pc * 14, (pc + 1) * 14),
                                 indexing="ij")
            xs = (335 - xx) if (ss.side == "R" and ss.plane in ("Coronal", "Axial")) else xx
            src_r = np.maximum((yy + 0.5) * ss.h / 336 - 0.5, 0)      # torch clamps negative src
            src_c = np.maximum((xs + 0.5) * ss.w / 336 - 0.5, 0)
            samp = map_coordinates(a, [src_r.ravel(), src_c.ravel()], order=1, mode="nearest")
            samp = np.clip(np.round(samp * 255), 0, 255).reshape(14, 14)
            b2 = int(np.abs(samp - ref.astype(float)).max())
            # the patch centre from patch_to_pixel must equal the centre used above
            ctr_r = (pr * 14 + 6.5 + 0.5) * ss.h / 336 - 0.5 + ss.r0
            # (c) round trip through patient space
            P = ss.geom.pixel_to_patient(sd, row, col)
            tc = L.token_coords(ss, P, grid=WC.TOKENS)
            rt = float(np.abs(tc - np.array([sd, pr, pc])).max())
            frame = L.canonical_frame(L.study_series(man, r.study))
            ijk = WC.patient_to_grid(frame, P)
            rows.append({"stratum": name, "study": r.study, "slot": r.slot, "n_slices": n,
                         "n_distinct_prod": nd, "n_band_distinct": int(r.n_band_distinct),
                         "window": w, "triplet": ti, "patch_rc": [pr, pc], "cache_t": t,
                         "dicom_s": sd, "b1_max_diff": b1, "b2_max_diff": b2,
                         "row_centre_err": float(abs(ctr_r - row)), "roundtrip_err": rt,
                         "grid_ijk": [round(float(v), 2) for v in ijk],
                         "in_grid": bool(np.all((ijk >= -0.5) & (ijk <= L.GRID_N - 0.5)))})
    res["b1_bit_identical"] = sum(x["b1_max_diff"] == 0 for x in rows)
    res["b2_max_diff"] = max(x["b2_max_diff"] for x in rows)
    res["b2_within_1"] = sum(x["b2_max_diff"] <= 1 for x in rows)
    res["c_roundtrip_max"] = max(x["roundtrip_err"] for x in rows)
    res["n_windows"] = len(rows)

    # (d) grid consistency with the lift's own voxel centres
    worst_d = 0.0
    studies = list(dict.fromkeys(s.study))
    for st_uid in rng.choice(studies, size=20, replace=False):
        frame = L.canonical_frame(L.study_series(man, st_uid))
        ijk = WC.patient_to_grid(frame, L.voxel_centres(frame))
        ar = np.arange(L.GRID_N)
        ii, jj, kk = np.meshgrid(ar, ar, ar, indexing="ij")
        if frame.side == "R":
            ii = (L.GRID_N - 1) - ii
        worst_d = max(worst_d, float(np.abs(ijk - np.stack([ii, jj, kk], -1)).max()))
    res["d_grid_consistency_max_err"] = worst_d

    # (e) coverage of all k_eval=6 window centres
    inside = total = 0
    per_slot: dict[str, list[int]] = {}
    for st_uid in rng.choice(studies, size=100, replace=False):
        ser = L.study_series(man, st_uid)
        frame = L.canonical_frame(ser)
        for slot, ss in ser.items():
            i = ss.series_idx
            nd = int(nd2[uid2[st_uid], int(s.slot_idx.iat[i])])
            w = np.arange(K_EVAL * WC.TOKENS_PER_TRIPLET)
            _, ijk = WC.window_to_grid(ss, frame, man.band_idx[i], nd, w, K_EVAL)
            ok = np.all((ijk >= -0.5) & (ijk <= L.GRID_N - 0.5), axis=-1)
            inside += int(ok.sum())
            total += ok.size
            per_slot.setdefault(slot, [0, 0])
            per_slot[slot][0] += int(ok.sum())
            per_slot[slot][1] += ok.size
    res["e_window_centres_inside_grid"] = inside / total
    res["e_inside_by_slot"] = {k: round(v[0] / v[1], 3) for k, v in per_slot.items()}
    res["crop_mm"] = bconfig.CROP_MM
    res["verdict"] = ("PASS" if bad_a == 0 and res["b1_bit_identical"] == len(rows)
                      and res["b2_within_1"] == len(rows) and res["c_roundtrip_max"] < 0.05
                      and worst_d < 1e-6 else "FAIL")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": res, "windows": rows}, indent=1))
    print(json.dumps(res, indent=1))
    for x in rows:
        print(f"  {x['stratum']:9s} {x['slot']:15s} nd={x['n_distinct_prod']:2d}/{x['n_band_distinct']:2d} "
              f"w={x['window']:4d} t={x['cache_t']:2d} s={x['dicom_s']:3d} b1={x['b1_max_diff']} "
              f"b2={x['b2_max_diff']} rt={x['roundtrip_err']:.1e} ijk={x['grid_ijk']}")


if __name__ == "__main__":
    main()
