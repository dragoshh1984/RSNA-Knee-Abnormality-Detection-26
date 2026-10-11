"""Series tags + the every-series pixel cache (NEXT_STEPS_series_adapters.md §4.1, §4.2).

Stages (default: all three, in order):
  tags    header pass -> `cache/series_tags_v1.csv` (one row per training series, `dualstage.series_tags`) and the
          §2 group table, checked against the plan's numbers (a mismatch is REPORTED, never forced).
  build   decode every series into `--out` (`dualstage.cache_memmap.build_series`, resumable).
  verify  the slot series (20,130) must be byte-identical to their rows in `--ref-cache`; also the presence mask,
          n_distinct and the raw slot metadata. Writes `verify.json`, and `READY` only when everything matches.

Usage (CPU only, nice'd, modest thread count):
  CUDA_VISIBLE_DEVICES="" RSNA_KNEE_MAX_THREADS=12 nice -n 10 \
    uv run python scripts/build_allseries_cache.py --threads 12 2>&1 | tee outputs/series_cache_build.log
  ... --limit 40 --out /tmp/x --stage build        # rate measurement on the first 40 studies (no READY)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "12")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dualstage import cache_memmap, series_tags as stg  # noqa: E402
from dualstage.data import ensure_root  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import SLOTS  # noqa: E402
from rsna_baseline.data import annotate, lat_of, pick_slots, walk  # noqa: E402
from rsna_baseline.data import headers as bheaders  # noqa: E402

# NEXT_STEPS_series_adapters.md §2, measured on all 24,371 training series: (series, dropped today, % studies)
PLAN_TABLE = {
    ("plane", "Sagittal"): (9864, 1114, 100.0), ("plane", "Coronal"): (8609, 1572, 100.0),
    ("plane", "Axial"): (5898, 1555, 100.0),
    ("contrast", "FS_FLUID"): (13848, 1176, 99.1), ("contrast", "T1"): (5299, 717, 87.2),
    ("contrast", "NONFS_FLUID"): (4912, 2152, 72.6), ("contrast", "OTHER"): (312, 196, 6.0),
}
N_SERIES_EXPECTED, N_SLOT_SERIES_EXPECTED = 24371, 20130


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def headers(threads: int):
    """One header pass, shared by every stage: (hdr, plane_map, slot_map, lat_map, study_uids)."""
    root = ensure_root()
    bheaders.HDR_THREADS = threads               # walk()'s pool size is a module global; code untouched
    t0 = time.time()
    hdr = annotate(walk("train_series"))
    series_csv = pd.read_csv(Path(root) / "train_series.csv")
    plane_map = dict(zip(series_csv["SeriesInstanceUID"], series_csv["Anatomical_Plane"]))
    slot_map = pick_slots(hdr, plane_map)
    lat_map = lat_of(hdr, "train ")
    log(f"header pass: {len(hdr)} series, {len(slot_map)} studies, {time.time() - t0:.0f}s")
    return hdr, plane_map, slot_map, lat_map, sorted(slot_map)


def stage_tags(hdr, plane_map, slot_map, study_uids, out_csv: Path) -> pd.DataFrame:
    tags = stg.series_tags(hdr, plane_map)
    slot_series = {str(r["SeriesInstanceUID"]) for ch in slot_map.values() for r in ch.values()}
    # TR / TE are copied header scalars and are genuinely absent from some DICOMs (reported, kept as NaN rather
    # than invented); the TAG columns must have no nulls.
    tag_cols = ["SeriesInstanceUID", "StudyInstanceUID", "plane", "contrast", "plane_id", "contrast_id",
                "weight", "fatsat", "n_slices"]
    n_null = int(tags[tag_cols].isna().sum().sum())
    nulls = tags.isna().sum()
    log(f"TAGS: {len(tags)} rows (expected {N_SERIES_EXPECTED}); nulls per column (tag columns must be 0; TR/TE are raw header copies) "
        f"{nulls[nulls > 0].to_dict() or 'none'}; slot series {len(slot_series)} (expected {N_SLOT_SERIES_EXPECTED})")
    tab = stg.group_table(tags, slot_series, len(study_uids))
    mism = []
    for r in tab.itertuples(index=False):
        want = PLAN_TABLE[(r.axis, r.group)]
        got = (r.series, r.dropped_today, r.studies_pct)
        flag = "" if got == want else "   <-- MISMATCH vs plan " + str(want)
        if got != want:
            mism.append((r.axis, r.group, got, want))
        log(f"  {r.axis:8s} {r.group:12s} series {r.series:6d}  dropped today {r.dropped_today:5d}  "
            f"studies {r.studies_pct:5.1f}%{flag}")
    other = tags[tags["contrast"] == "OTHER"]
    log(f"  OTHER by (weight, fatsat): {other.groupby(['weight', 'fatsat']).size().to_dict()}")
    # Slot-derived tags (zebu) vs series-rule tags on the slot series: where the two disagree (e.g. a GRE series in
    # a T1 slot is OTHER under the series rule), counted so the difference between zebu and tapeti is on record.
    slot_tag = {}
    for ch in slot_map.values():
        for name, r in ch.items():
            rest = name.split("_", 1)[1]
            slot_tag[str(r["SeriesInstanceUID"])] = {"FLUID_FS": 0, "T1": 1, "FLUID_NOFS": 2}[rest]
    sub = tags[tags["SeriesInstanceUID"].isin(slot_tag)]
    dis = sub[sub["contrast_id"].to_numpy() != sub["SeriesInstanceUID"].map(slot_tag).to_numpy()]
    log(f"  slot series whose series-rule contrast differs from the slot-derived one: {len(dis)} "
        f"{dis.groupby('contrast').size().to_dict()}")
    if n_null or len(tags) != N_SERIES_EXPECTED:
        raise SystemExit(f"tags acceptance FAILED: {len(tags)} rows, {n_null} nulls")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tags.to_csv(out_csv, index=False)
    log(f"wrote {out_csv}; group-table mismatches vs plan: {mism or 'none'}")
    return tags


def stage_verify(out: Path, ref: Path, mode: str, seed: int = 2026) -> dict:
    """Byte-identity of the slot series against the slot cache (+ mask, n_distinct, slot_meta)."""
    t0 = time.time()
    S = cache_memmap.load_series(out, require_ready=False)
    ref_uids, C, Mref = cache_memmap.load(ref)
    nd_ref = np.load(ref / "n_distinct.npy")
    sm_ref = np.load(ref / "slot_meta.npy")
    if list(ref_uids) != list(S["meta"]["study_uids"]):
        raise SystemExit("study order differs between the slot cache and the series cache")
    sr = S["slot_rows"]
    pairs = [(i, s, int(sr[i, s])) for i in range(sr.shape[0]) for s in range(sr.shape[1]) if sr[i, s] >= 0]
    res = {"n_slot_series_layout": len(pairs), "ref_present": int((Mref > 0.5).sum())}
    # presence: every present slot of the reference must map to a decoded series row, and vice versa
    pres_new = np.zeros_like(Mref, dtype=bool)
    for i, s, r in pairs:
        pres_new[i, s] = S["ok"][r] > 0.5
    res["mask_mismatch"] = int((pres_new != (Mref > 0.5)).sum())
    if mode == "all":
        check = pairs
    else:
        rng = np.random.default_rng(seed)
        pick = set(rng.choice(len(pairs), size=min(2000, len(pairs)), replace=False).tolist())
        studies = set(rng.choice(sr.shape[0], size=50, replace=False).tolist())
        check = [p for j, p in enumerate(pairs) if j in pick or p[0] in studies]
    res["mode"] = mode
    res["n_checked"] = len(check)
    bad_pix, bad_nd, bad_meta = [], [], []
    for j, (i, s, r) in enumerate(check):
        if Mref[i, s] > 0.5 and not np.array_equal(np.asarray(S["pix"][r]), np.asarray(C[i, s])):
            bad_pix.append((i, s, r))
        if int(S["n_distinct"][r]) != int(nd_ref[i, s]):
            bad_nd.append((i, s, r))
        if not np.array_equal(S["slot_meta"][r], sm_ref[i, s], equal_nan=True):
            bad_meta.append((i, s, r))
        if (j + 1) % 2000 == 0:
            el = time.time() - t0
            log(f"  verify {j + 1}/{len(check)}  {el:.0f}s  ETA {(len(check) - j - 1) * el / (j + 1) / 60:.1f} min  "
                f"(pixel mismatches so far {len(bad_pix)})")
    res.update(pixel_mismatch=len(bad_pix), n_distinct_mismatch=len(bad_nd), slot_meta_mismatch=len(bad_meta),
               examples={"pixel": bad_pix[:5], "n_distinct": bad_nd[:5], "slot_meta": bad_meta[:5]},
               n_series=int(len(S["series"])), n_ok=int((S["ok"] > 0.5).sum()), seconds=round(time.time() - t0))
    res["pass"] = bool(res["n_slot_series_layout"] == N_SLOT_SERIES_EXPECTED and res["mask_mismatch"] == 0
                       and not bad_pix and not bad_nd and not bad_meta and res["n_series"] == N_SERIES_EXPECTED)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "dualstage_allseries_336px")
    ap.add_argument("--tags-out", type=Path, default=PROJECT / "cache" / "series_tags_v1.csv")
    ap.add_argument("--ref-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--order-cache", type=Path, default=PROJECT / "cache" / "slice_order.json",
                    help="slice orders of the slot series (read only); the rest are computed by order_slices")
    ap.add_argument("--stage", default="all", choices=["all", "tags", "build", "verify"])
    ap.add_argument("--verify", default="all", choices=["all", "sample"],
                    help="all = every slot series; sample = 2,000 random + every series of 50 random studies")
    ap.add_argument("--threads", type=int, default=min(12, thread_guard.max_threads()))
    ap.add_argument("--limit", type=int, default=None, help="first N studies only (rate measurement; never READY)")
    args = ap.parse_args()
    if bconfig.RULES != bconfig.RULES_NATIVE:
        raise SystemExit(f"RULES {bconfig.RULES} != RULES_NATIVE")
    threads = min(args.threads, thread_guard.max_threads())
    import dualstage.data as ddata
    ddata.ORDER_THREADS = threads               # not used by build_series, set so nothing below exceeds the budget
    log(f"threads {threads}; out {args.out}; stage {args.stage}")

    if args.stage in ("all", "tags", "build"):
        hdr, plane_map, slot_map, lat_map, study_uids = headers(threads)
        if args.stage in ("all", "tags") or not args.tags_out.is_file():
            tags = stage_tags(hdr, plane_map, slot_map, study_uids, args.tags_out)
        else:
            tags = pd.read_csv(args.tags_out)
            log(f"tags read from {args.tags_out} ({len(tags)} rows)")
        if args.stage == "tags":
            return
        table, study_series, slot_rows = cache_memmap.series_layout(hdr, plane_map, slot_map, lat_map, tags,
                                                                    study_uids)
        log(f"layout: {len(table)} series rows, {int((slot_rows >= 0).sum())} slot series, study_series "
            f"{study_series.shape}, series per study max {int((study_series >= 0).sum(1).max())}")
        if args.limit is not None:
            keep = set(range(args.limit))
            table = table[table["study_row"].isin(keep)].reset_index(drop=True)
            study_uids = study_uids[:args.limit]
            study_series, slot_rows = study_series[:args.limit], slot_rows[:args.limit]
            log(f"--limit {args.limit}: {len(table)} series rows")
        order_cache = json.loads(args.order_cache.read_text()) if args.order_cache.is_file() else {}
        log(f"order cache {args.order_cache}: {len(order_cache)} series")
        tags_arr = stg.tags_array(tags, table["series_uid"].tolist())
        cache_memmap.build_series(args.out, hdr, table, study_series, slot_rows, tags_arr, study_uids, lat_map,
                                  threads=threads, order_cache=order_cache,
                                  extra_meta={"tags_version": stg.TAGS_VERSION,
                                              "order_cache": str(args.order_cache),
                                              "limit": args.limit}, log=log)
        if args.limit is not None:
            log("limit build: no verification, no READY")
            return
    if args.stage in ("all", "verify"):
        res = stage_verify(args.out, args.ref_cache, args.verify)
        p = cache_memmap.series_paths(args.out)
        p["verify"].write_text(json.dumps(res, indent=1, default=str))
        log(f"VERIFY: {json.dumps({k: v for k, v in res.items() if k != 'examples'})}")
        if res["pass"]:
            p["ready"].write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"),
                                              "verify": res["mode"], "n_checked": res["n_checked"]}) + "\n")
            log(f"wrote {p['ready']}")
        else:
            log(f"VERIFY FAILED, examples {res['examples']}; READY not written")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
