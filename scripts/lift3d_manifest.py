"""S1 of NEXT_STEPS_3d_lift: build `cache/lift3d_manifest/` and run its acceptance checks.

Accept (plan §4 S1): the slot-series are exactly the 20,130 of the 2D cache and all are keys
of `cache/slice_order.json`; the geometry order equals that file's order on 100 % of series;
the `lat_of` log line equals the one the 2D cache build printed.

Usage:
  CUDA_VISIBLE_DEVICES="" RSNA_KNEE_MAX_THREADS=12 PYTHONPATH=src \
    uv run python scripts/lift3d_manifest.py 2>&1 | tee outputs/lift3d/manifest.log

EVERY-SERIES mode (NEXT_STEPS_series_adapters.md §4.3): `--series-cache cache/dualstage_allseries_336px --out
cache/lift3d_manifest_allseries` writes one row per SERIES in the series cache's row order (series_idx == the
cache's series_row; non-slot series have slot "" and slot_idx -1), with the slice orders the cache build actually
used (its orders.jsonl). Acceptance there: 24,371 rows; every slot row identical to `--compare-manifest`
(cache/lift3d_manifest) field for field; the geometry failures of the extra series are counted, not refused
(they become `ok = False` tokens in the model, as the slot series without geometry always did).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "12")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

# Guarded: process-pool children re-import this module as __mp_main__ under forkserver and
# would otherwise each register themselves as a live job.
if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import SLOTS  # noqa: E402
from rsna_baseline.data import annotate, lat_of, pick_slots, walk  # noqa: E402
from rsna_baseline.data import headers as bheaders  # noqa: E402
from rsna_baseline.env import find_root  # noqa: E402

LAT_RX = re.compile(r"laterality: (\d+) from the tag, (\d+) from geometry, (\d+) unresolved; "
                    r"tag and geometry disagree on (\d+)")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compare_slot_rows(new_dir: Path, ref_dir: Path) -> dict:
    """Every-series mode: each slot row of the WRITTEN manifest must equal the slot manifest's row for the same
    series, field for field (scalars, axes, band indices, every slice position, every file name). Both sides are
    read back from disk, so the floats have been through the same CSV round trip (comparing the in-memory floats
    against CSV-loaded ones reports last-digit noise in slice_gap on ~12% of rows)."""
    new, ref = M.load(new_dir), M.load(ref_dir)
    rpos = {u: j for j, u in enumerate(ref.series["series_uid"])}
    cols = ["study", "slot", "slot_idx", "plane", "side", "dir", "n_slices", "px", "want", "crop", "r0", "c0", "h",
            "w", "R", "C", "dr", "dc", "slice_gap", "lat_tag", "n_band_distinct", "geom_ok", "order_source"]
    bad, n = [], 0
    for i, r in enumerate(new.series.itertuples(index=False)):
        if r.slot == "":
            continue
        n += 1
        j = rpos.get(r.series_uid)
        if j is None:
            bad.append((r.series_uid, "missing from the slot manifest"))
            continue
        o = ref.series.iloc[j]
        for c in cols:
            a, b = getattr(r, c), o[c]
            same = (a == b) or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))
            if not same:
                bad.append((r.series_uid, c, a, b))
                break
        else:
            no, ro, rn = int(r.offset), int(o["offset"]), int(o["n_slices"])
            if not (np.array_equal(new.axes[i], ref.axes[j], equal_nan=True)
                    and np.array_equal(new.band_idx[i], ref.band_idx[j])
                    and np.array_equal(new.ipp[no:no + rn], ref.ipp[ro:ro + rn], equal_nan=True)
                    and new.files[no:no + rn] == ref.files[ro:ro + rn]):
                bad.append((r.series_uid, "arrays differ"))
    return {"slot_rows_compared": n, "slot_rows_in_ref": int(len(ref.series)), "slot_rows_mismatch": len(bad),
            "slot_rows_mismatch_examples": [str(b) for b in bad[:5]],
            "slot_rows_pass": bool(n == len(ref.series) and not bad)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--workers", type=int, default=min(12, thread_guard.max_threads()))
    ap.add_argument("--slice-order", type=Path, default=PROJECT / "cache" / "slice_order.json")
    ap.add_argument("--series-cache", type=Path, default=None,
                    help="every-series mode: rows (and slice orders) from this series cache instead of the slots")
    ap.add_argument("--compare-manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest",
                    help="every-series mode: the slot manifest every slot row must equal")
    ap.add_argument("--ref-build-log", type=Path,
                    default=PROJECT / "outputs" / "dualstage_memmap_build.log",
                    help="log of the cache/dualstage_24sl_336px build (holds its lat_of line)")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="slice band of the 2D cache this manifest describes (default config.SLICE_BAND)")
    ap.add_argument("--crop-mm", type=float, default=None,
                    help="CROP_MM of the 2D cache this manifest describes (default config.CROP_MM 130)")
    ap.add_argument("--cache-slices", type=int, default=None,
                    help="K_CACHE of the 2D cache this manifest describes (default 24)")
    ap.add_argument("--plane-fallback", choices=("fluid_fs", "all"), default=None,
                    help="opt-in slot rule of the 2D cache this manifest describes (rsna_baseline.data.slots."
                         "pick_slots); default off = strict. Must equal that cache's meta.json rules.")
    ap.add_argument("--intensity-pct", choices=bconfig.RULES_OPT_IN["intensity_pct"], default=None,
                    help="opt-in intensity window of the 2D cache this manifest describes; recorded in meta.json "
                         "rules only (geometry does not depend on it). Must equal that cache's meta.json rules.")
    ap.add_argument("--img", type=int, default=None,
                    help="in-plane size of the 2D cache this manifest describes (default 336). Geometry rows do "
                         "not depend on it; meta.json img does, and xview.XviewGeometry reads its token grid "
                         "(img / 14) from there.")
    ap.add_argument("--extra-slice-order", type=Path, default=None,
                    help="JSONL {series_uid, files, good} of slice orders for slot series absent from "
                         "--slice-order (a plane-fallback cache's orders_fallback.jsonl: the order its decode used)")
    args = ap.parse_args()
    if args.plane_fallback is not None:
        bconfig.RULES = {**bconfig.RULES, "plane_fallback": args.plane_fallback}
    if args.band is not None:
        if not 0.0 <= args.band[0] < args.band[1] <= 1.0:
            raise SystemExit(f"--band {args.band}: need 0 <= LO < HI <= 1")
        bconfig.SLICE_BAND = tuple(float(x) for x in args.band)
    if args.intensity_pct is not None:
        bconfig.RULES = {**bconfig.RULES, "intensity_pct": args.intensity_pct}
    if args.img is not None:
        if args.img <= 0 or args.img % 14:
            raise SystemExit(f"--img {args.img}: must be a positive multiple of the DINOv2 patch (14)")
        M.IMG = int(args.img)
    if args.cache_slices is not None:
        M.CACHE_SLICES = int(args.cache_slices)
    if args.crop_mm is not None:
        bconfig.CROP_MM = float(args.crop_mm)
    if {k: v for k, v in bconfig.RULES.items() if k not in bconfig.RULES_OPT_IN} != bconfig.RULES_NATIVE:
        raise SystemExit(f"RULES {bconfig.RULES} != RULES_NATIVE")
    workers = min(args.workers, 12)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bconfig.ROOT = find_root()
    bheaders.HDR_THREADS = workers          # walk()'s pool; module global, code untouched
    log(f"header probe over {bconfig.ROOT}/train_series (walk, {workers} threads)")
    hdr = annotate(walk("train_series"))
    series_csv = pd.read_csv(Path(bconfig.ROOT) / "train_series.csv")
    plane_map = dict(zip(series_csv["SeriesInstanceUID"], series_csv["Anatomical_Plane"]))
    slot_map = pick_slots(hdr, plane_map)
    n_fallback = 0
    if args.plane_fallback is not None:
        strict = pick_slots(hdr, plane_map, plane_fallback=False)
        n_fallback = sum(len(slot_map[s]) - len(strict.get(s, {})) for s in slot_map)
        log(f"plane fallback {args.plane_fallback}: {n_fallback} slot(s) filled beyond the strict picks")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lat_map = lat_of(hdr, "train ")
    lat_line = buf.getvalue().strip()
    log(f"{len(hdr)} series probed, {len(slot_map)} studies, {time.time() - t0:.0f}s; {lat_line}")

    rows = []
    if args.series_cache is not None:
        # every-series mode: the series cache's own row order, so manifest series_idx == cache series_row
        table = pd.read_csv(args.series_cache / "series.csv", keep_default_na=False,
                            dtype={"slot": str, "side": str})
        hpos = {u: j for j, u in enumerate(hdr["SeriesInstanceUID"].astype(str))}
        for t in table.itertuples(index=False):
            rec = hdr.iloc[hpos[t.series_uid]]
            side = lat_map.get(t.study)
            if (side if side in ("L", "R") else "") != t.side:
                raise SystemExit(f"{t.series_uid}: side {side!r} != series cache side {t.side!r}")
            rows.append({"study": t.study, "slot": t.slot, "slot_idx": int(t.slot_idx),
                         "series_uid": t.series_uid, "plane": t.plane,
                         "side": side if side in ("L", "R") else "", "dir": rec["dir"],
                         "probe_files": list(rec["files"]), "px": float(rec["px"]),
                         "hdr_R": pd.to_numeric(rec["Rows"], errors="coerce"),
                         "hdr_C": pd.to_numeric(rec["Columns"], errors="coerce")})
    else:
        for study in sorted(slot_map):
            for slot_idx, (name, plane, _, _) in enumerate(SLOTS):
                rec = slot_map[study].get(name)
                if rec is None:
                    continue
                side = lat_map.get(study)
                rows.append({"study": study, "slot": name, "slot_idx": slot_idx,
                             "series_uid": rec["SeriesInstanceUID"], "plane": plane,
                             "side": side if side in ("L", "R") else "", "dir": rec["dir"],
                             "probe_files": list(rec["files"]), "px": float(rec["px"]),
                             "hdr_R": pd.to_numeric(rec["Rows"], errors="coerce"),
                             "hdr_C": pd.to_numeric(rec["Columns"], errors="coerce")})
    log(f"{len(rows)} series rows; reading every slice header with {workers} processes")

    jobs = [(i, r["dir"], r["probe_files"]) for i, r in enumerate(rows)]
    results: list[dict | None] = [None] * len(rows)
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(M.read_series_headers, jobs, chunksize=16)):
            results[res["series_idx"]] = res
            if (k + 1) % 2000 == 0:
                el = time.time() - t1
                log(f"  {k + 1}/{len(rows)} series  {el:.0f}s  "
                    f"ETA {(len(rows) - k - 1) * el / (k + 1):.0f}s")
    log(f"slice headers read in {time.time() - t1:.0f}s")

    if args.series_cache is not None:
        slice_order = {}
        for ln in (args.series_cache / "orders.jsonl").read_text().splitlines():
            e = json.loads(ln)
            slice_order[e["series_uid"]] = {"files": e["files"], "good": e["good"]}
        log(f"slice orders from {args.series_cache / 'orders.jsonl'}: {len(slice_order)} series")
    else:
        slice_order = json.loads(args.slice_order.read_text())
        if args.extra_slice_order is not None:
            n_extra = 0
            for ln in args.extra_slice_order.read_text().splitlines():
                e = json.loads(ln)
                if e["series_uid"] in slice_order:
                    raise SystemExit(f"{e['series_uid']} is in both {args.slice_order} and {args.extra_slice_order}")
                slice_order[e["series_uid"]] = {"files": e["files"], "good": e.get("good", True)}
                n_extra += 1
            log(f"{n_extra} extra slice orders from {args.extra_slice_order}")
    table, axes, band, ipp_all, files_all = [], [], [], [], []
    offset = 0
    for i, (r, res) in enumerate(zip(rows, results)):
        g = res["geom"]
        so = slice_order.get(r["series_uid"])
        files_2d = list(so["files"]) if so is not None else None
        geom_eq = bool(g is not None and files_2d is not None and list(g.files) == files_2d)
        native_eq = bool(files_2d is not None and res["native_order"] == files_2d)
        geom_ok, geom_err = g is not None, res["geom_err"]
        if geom_eq:
            stored, source = list(g.files), "geometry"
        elif files_2d is not None and sorted(files_2d) == sorted(res["files"]):
            stored, source = files_2d, "slice_order.json"
            if g is not None:
                geom_ok, geom_err = False, "geometry order != 2D slice order"
        else:
            stored, source = res["native_order"], "native"
            if g is not None:
                geom_ok, geom_err = False, "no matching 2D slice order"
        n = len(stored)
        if geom_ok:
            pos, ax = g.positions, np.stack([g.row_dir, g.col_dir, g.normal])
            R, C = g.shape_rc
            dr, dc = g.spacing_rc
            gap, lat_tag = g.slice_gap, g.laterality_tag or ""
        else:
            where = {f: j for j, f in enumerate(res["files"])}
            pos = res["raw_ipp"][[where[f] for f in stored]]
            ax = np.full((3, 3), np.nan)
            R = int(r["hdr_R"]) if np.isfinite(r["hdr_R"]) else -1
            C = int(r["hdr_C"]) if np.isfinite(r["hdr_C"]) else -1
            dr = dc = gap = float("nan")
            lat_tag = ""
        want, crop, r0, c0, h, w = M.crop_params(r["px"], R, C)
        bidx = M.band_indices(n)
        table.append({
            "series_idx": i, "study": r["study"], "slot": r["slot"], "slot_idx": r["slot_idx"],
            "series_uid": r["series_uid"], "plane": r["plane"], "side": r["side"],
            "dir": r["dir"], "n_slices": n, "offset": offset, "px": r["px"], "want": want,
            "crop": crop, "r0": r0, "c0": c0, "h": h, "w": w, "R": R, "C": C, "dr": dr,
            "dc": dc, "slice_gap": gap, "lat_tag": lat_tag,
            "n_band_distinct": len(np.unique(bidx)), "geom_ok": geom_ok, "geom_err": geom_err,
            "order_source": source, "order_geom_eq_2d": geom_eq,
            "order_native_eq_2d": native_eq, "n_header_fail": res["n_header_fail"]})
        axes.append(ax)
        band.append(bidx)
        ipp_all.append(pos)
        files_all.extend(stored)
        offset += n
    df = pd.DataFrame(table, columns=M.SERIES_COLUMNS)

    # ---------------- acceptance ----------------
    acc: dict = {}
    keys_missing = int((~df["series_uid"].isin(slice_order.keys())).sum())
    n_expected = 24371 if args.series_cache is not None else 20130 + n_fallback
    acc["n_slot_series"] = len(df)
    acc["slot_series_expected"] = n_expected
    acc["slot_series_missing_from_slice_order"] = keys_missing
    acc["slot_series_pass"] = bool(len(df) == n_expected and keys_missing == 0)
    acc["order_geom_eq_2d"] = int(df["order_geom_eq_2d"].sum())
    acc["order_native_eq_2d"] = int(df["order_native_eq_2d"].sum())
    acc["order_stored_eq_2d"] = int(sum(
        files_all[o:o + n] == slice_order[u]["files"]
        for o, n, u in zip(df["offset"], df["n_slices"], df["series_uid"])
        if u in slice_order))
    acc["order_pass"] = bool(acc["order_geom_eq_2d"] == len(df))
    if args.series_cache is not None:
        acc["geom_ok_slot_rows"] = int(df.loc[df["slot"] != "", "geom_ok"].sum())
        acc["geom_ok_extra_rows"] = int(df.loc[df["slot"] == "", "geom_ok"].sum())
        acc["n_extra_rows"] = int((df["slot"] == "").sum())
    acc["geom_ok"] = int(df["geom_ok"].sum())
    acc["geom_err_counts"] = (df.loc[~df["geom_ok"], "geom_err"]
                              .str.replace(r"[-\d.]+", "#", regex=True)
                              .value_counts().to_dict())
    ours = LAT_RX.search(lat_line)
    ref_line = ""
    if args.ref_build_log.is_file():
        ref_line = next((ln for ln in args.ref_build_log.read_text().splitlines()
                         if "laterality:" in ln), "")
    ref = LAT_RX.search(ref_line)
    acc["lat_line_ours"] = lat_line
    acc["lat_line_2d_build"] = ref_line.strip() or f"(not found in {args.ref_build_log})"
    acc["lat_pass"] = bool(ours and ref and ours.groups() == ref.groups())
    studies = df.drop_duplicates("study")
    acc["slot_studies_side_counts"] = studies["side"].replace("", "None").value_counts().to_dict()
    for k, v in acc.items():
        log(f"ACCEPT {k}: {v}")

    np.savez(args.out / "arrays.npz", axes=np.stack(axes), band_idx=np.stack(band),
             ipp=np.concatenate(ipp_all))
    (args.out / "files.txt").write_text("\n".join(files_all))
    df.to_csv(args.out / "series.csv", index=False)
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_series": len(df),
        "n_studies": int(df["study"].nunique()), "n_slices_total": int(offset),
        "img": M.IMG, "cache_slices": M.CACHE_SLICES, "crop_mm": bconfig.CROP_MM,
        "band": list(bconfig.SLICE_BAND), "rules": dict(bconfig.RULES),
        "slots": [s[0] for s in SLOTS], "root": str(bconfig.ROOT),
        "slice_order_source": str(args.slice_order), "seconds": round(time.time() - t0, 1),
        **({"extra_slice_order_source": str(args.extra_slice_order), "n_plane_fallback": n_fallback}
           if args.plane_fallback is not None else {}),
        "slices_per_series": {"median": float(df["n_slices"].median()),
                              "p95": float(df["n_slices"].quantile(0.95)),
                              "max": int(df["n_slices"].max())},
        "crop_applied": int(df["crop"].sum()), "acceptance": acc,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    if args.series_cache is not None:
        # after the write: both manifests compared as loaded from disk (see compare_slot_rows)
        cmp = compare_slot_rows(args.out, args.compare_manifest)
        for k, v in cmp.items():
            log(f"ACCEPT {k}: {v}")
        meta["acceptance"].update(cmp)
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"wrote {args.out}: {len(df)} series, {offset} slices, {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
