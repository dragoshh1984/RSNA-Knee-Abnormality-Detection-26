"""Derive a PLANE-FALLBACK slot cache from an existing strict one, re-decoding only the slots that changed.

The plane fallback (`rsna_baseline.data.slots.pick_slots`, RULES["plane_fallback"]) only ever fills slots the strict
predicate left EMPTY, so every strict pick - and therefore every pixel already in the strict cache - is unchanged. This
script copies the strict cache (O_DIRECT `dd`, so a 67-89 GB copy does not evict the page cache a training run is
reading from), decodes the newly filled (study, slot) tiles with exactly `cache_memmap.build`'s decode
(`_apply_order` -> `read_slot` -> `normalise_laterality`), and rewrites the side tables:

  mask.npy             new slots set to 1 where they decoded
  n_distinct.npy       recomputed for the changed studies (same trailing-repeat rule as compute_distinct_slices.py)
  slot_meta.npy        recomputed from the fallback slot map (the series' REAL TR/TE/spacing/thickness/n_slices)
  slot_tags.npy        (n, 6, 3) float32 [fluid, fatsat, is_fallback] of the series actually in each slot (new file;
                       the slot index / slot embedding stays nominal, this records the true contrast)
  orders_fallback.jsonl  slice order the decode used for each NEW series (lift3d_manifest.py --extra-slice-order)
  fallback_slots.csv   one row per filled slot: study, slot, series, its weight/fatsat/n_slices, decoded
  meta.json            the source's meta with rules["plane_fallback"] set and provenance
  done.npy             written LAST: `cache_memmap.load` refuses the cache until the build has finished

Verification (written to verify_fallback.json): strict picks reproduce the source's uid list and presence mask; the
untouched slots of every changed study and a random sample of unchanged studies are byte-identical to the source; the
new tiles equal their rows in --ref-series-cache (the every-series cache, same decode) when its geometry matches.

Usage (CPU only, low priority):
  CUDA_VISIBLE_DEVICES= nice -n 15 ionice -c3 uv run python scripts/build_fallback_cache.py \
      --source cache/dualstage_24sl_336px --out cache/dualstage_24sl_336px_fallback --threads 4
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dualstage.data import _apply_order, ensure_root  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import SLOTS  # noqa: E402
from rsna_baseline.data import annotate, lat_of, normalise_laterality, pick_slots, read_slot, walk  # noqa: E402
from rsna_baseline.data import headers as bheaders  # noqa: E402

SIDE_FILES = ("mask.npy", "n_distinct.npy", "slot_meta.npy", "slot_meta_cols.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def slot_meta_row(r) -> list[float]:
    """Column for column what scripts/extract_slot_meta.py writes."""
    return [num(getattr(r, "RepetitionTime", None)), num(getattr(r, "EchoTime", None)),
            num(getattr(r, "px", None)), num(getattr(r, "SliceThickness", None)),
            float(getattr(r, "n_slices", 0) or 0)]


def n_distinct_of(tile: np.ndarray) -> int:
    k = tile.shape[0]
    last = tile[k - 1]
    j = k - 1
    while j > 0 and np.array_equal(tile[j - 1], last):
        j -= 1
    return j + 1


def direct_copy(src: Path, dst: Path) -> None:
    """Byte copy that bypasses the page cache on both sides (a training run is reading cached pages)."""
    size = src.stat().st_size
    bs = 64 * 1024 * 1024
    if size % 4096:
        raise SystemExit(f"{src}: size {size} is not 4 KiB aligned; O_DIRECT copy not safe")
    cmd = ["dd", f"if={src}", f"of={dst}", f"bs={bs}", "iflag=direct", "oflag=direct", "status=progress"]
    log(f"copy {src} -> {dst} ({size / 1024 ** 3:.1f} GB): {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    if dst.stat().st_size != size:
        raise SystemExit(f"copy size mismatch {dst.stat().st_size} != {size}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="existing STRICT slot cache (never written)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("fluid_fs", "all"), default="fluid_fs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ref-series-cache", type=Path, default=PROJECT / "cache" / "dualstage_allseries_336px",
                    help="every-series cache used to cross-check new tiles when its decode geometry matches")
    ap.add_argument("--verify-sample", type=int, default=200, help="unchanged studies compared byte for byte")
    args = ap.parse_args()

    src, out = args.source.resolve(), args.out.resolve()
    if src == out:
        raise SystemExit("--out must differ from --source")
    if (out / "done.npy").is_file():
        raise SystemExit(f"{out} already has done.npy (finished); refusing to rebuild over it")
    smeta = json.loads((src / "meta.json").read_text())
    if smeta["rules"] != bconfig.RULES_NATIVE:
        raise SystemExit(f"source rules {smeta['rules']} are not the strict native rules")
    sdone = np.load(src / "done.npy")
    if not sdone.all():
        raise SystemExit(f"{src} is incomplete")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Decode globals exactly as the source was built.
    k_cache, img = int(smeta["k_cache"]), int(smeta["img"])
    bconfig.SLICE_BAND = tuple(float(x) for x in smeta["band"])
    bconfig.CROP_MM = float(smeta["crop_mm"])
    if [s[0] for s in SLOTS] != smeta["slots"]:
        raise SystemExit(f"slot scheme mismatch: {smeta['slots']}")
    log(f"source {src}: shape {smeta['shape']} band {bconfig.SLICE_BAND} crop {bconfig.CROP_MM} mode {args.mode}")

    root = ensure_root()
    bheaders.HDR_THREADS = args.threads
    hdr = annotate(walk("train_series"))
    series = pd.read_csv(root / "train_series.csv")
    plane_map = dict(zip(series["SeriesInstanceUID"], series["Anatomical_Plane"]))
    strict = pick_slots(hdr, plane_map, plane_fallback=False)
    fb = pick_slots(hdr, plane_map, plane_fallback=args.mode)
    lat_map = lat_of(hdr, "train ")
    uids = list(smeta["uids"])
    if sorted(strict) != uids:
        raise SystemExit("strict pick_slots does not reproduce the source cache's study list")
    smask = np.load(src / "mask.npy")
    names = [s[0] for s in SLOTS]
    strict_present = np.array([[n in strict[u] for n in names] for u in uids])
    if (smask > 0.5)[~strict_present].any():
        raise SystemExit("source mask has a slot the strict picks leave empty")
    n_decode_fail_src = int((strict_present & (smask < 0.5)).sum())

    # Every strict pick must survive the fallback unchanged.
    new_jobs = []
    for i, u in enumerate(uids):
        for k, (name, plane, fluid, fs) in enumerate(SLOTS):
            a, b = strict[u].get(name), fb[u].get(name)
            if a is not None:
                if b is None or str(a["SeriesInstanceUID"]) != str(b["SeriesInstanceUID"]):
                    raise SystemExit(f"{u}/{name}: the fallback changed a strict pick")
            elif b is not None:
                new_jobs.append((i, k, plane, b))
    changed = sorted({i for i, *_ in new_jobs})
    per_slot = {n: sum(1 for _, k, _, _ in new_jobs if names[k] == n) for n in names}
    log(f"{len(new_jobs)} slots filled by the fallback in {len(changed)} studies: {per_slot}")

    # 1. copy (resumable: a copy that finished leaves COPIED)
    for f in SIDE_FILES:
        if (src / f).is_file():
            shutil.copyfile(src / f, out / f)
    if not (out / "COPIED").is_file():
        direct_copy(src / "cache.dat", out / "cache.dat")
        (out / "COPIED").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    shape = tuple(smeta["shape"])
    pix = np.memmap(out / "cache.dat", dtype=np.uint8, mode="r+", shape=shape)
    mask = np.load(src / "mask.npy").copy()
    nd = np.load(src / "n_distinct.npy").copy()

    # 2. decode the new tiles, exactly as cache_memmap.build does
    t1 = time.time()
    _apply_order([j[3] for j in new_jobs])
    orders, decoded = [], {}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for (i, k, plane, rec), tile in zip(new_jobs, pool.map(lambda j: read_slot(j[3], k_cache, img), new_jobs)):
            orders.append({"series_uid": str(rec["SeriesInstanceUID"]), "files": list(rec["ordered"]), "good": True})
            if tile is None:
                decoded[(i, k)] = False
                continue
            arr = normalise_laterality(tile, plane, lat_map.get(uids[i])).numpy()
            pix[i, k] = arr
            mask[i, k] = 1.0
            nd[i, k] = n_distinct_of(arr)
            decoded[(i, k)] = True
    pix.flush()
    log(f"decoded {sum(decoded.values())}/{len(new_jobs)} new tiles in {time.time() - t1:.0f}s")

    # 3. side tables
    smeta_arr = np.zeros((len(uids), len(SLOTS), 5), np.float32)
    tags = np.zeros((len(uids), len(SLOTS), 3), np.float32)
    rows = []
    for i, u in enumerate(uids):
        for k, name in enumerate(names):
            r = fb[u].get(name)
            if r is None:
                continue
            smeta_arr[i, k] = slot_meta_row(r)
            is_fb = name not in strict[u]
            tags[i, k] = [float(bool(r["fluid"])), float(bool(r["fatsat"])), float(is_fb)]
            if is_fb:
                rows.append({"study": u, "study_row": i, "slot": name, "slot_idx": k,
                             "series_uid": str(r["SeriesInstanceUID"]), "weight": r["weight"],
                             "fluid": bool(r["fluid"]), "fatsat": bool(r["fatsat"]),
                             "n_slices": int(r["n_slices"]), "decoded": decoded[(i, k)]})
    old_meta = np.load(src / "slot_meta.npy")
    keep = strict_present
    meta_eq = bool(np.array_equal(old_meta[keep], smeta_arr[keep], equal_nan=True))   # TR/TE are NaN on some series
    np.save(out / "slot_meta.npy", smeta_arr)
    np.save(out / "slot_tags.npy", tags)
    (out / "slot_tags_cols.json").write_text(json.dumps(["fluid", "fatsat", "is_fallback"]))
    pd.DataFrame(rows).to_csv(out / "fallback_slots.csv", index=False)
    with (out / "orders_fallback.jsonl").open("w") as fh:
        for o in orders:
            fh.write(json.dumps(o) + "\n")
    np.save(out / "mask.npy", mask)
    np.save(out / "n_distinct.npy", nd)

    # 4. verification
    ver: dict = {"n_filled": len(new_jobs), "n_filled_per_slot": per_slot, "n_changed_studies": len(changed),
                 "n_decoded": int(sum(decoded.values())), "n_strict_decode_fail_in_source": n_decode_fail_src,
                 "slot_meta_strict_rows_equal_source": meta_eq}
    spix = np.memmap(src / "cache.dat", dtype=np.uint8, mode="r", shape=shape)
    snd = np.load(src / "n_distinct.npy")
    bad_untouched = 0
    for i in changed:
        for k in range(len(SLOTS)):
            if (i, k) in decoded:
                continue
            if not np.array_equal(pix[i, k], spix[i, k]) or nd[i, k] != snd[i, k] or mask[i, k] != smask[i, k]:
                bad_untouched += 1
    ver["changed_studies_untouched_slots_mismatch"] = bad_untouched
    unchanged = sorted(set(range(len(uids))) - set(changed))
    rng = np.random.default_rng(0)
    sample = rng.choice(unchanged, size=min(args.verify_sample, len(unchanged)), replace=False)
    bad_sample = sum(int(not np.array_equal(pix[int(i)], spix[int(i)])) for i in sample)
    ver["unchanged_sample_n"] = int(len(sample))
    ver["unchanged_sample_mismatch"] = int(bad_sample)
    ver["unchanged_side_tables_equal"] = bool(
        np.array_equal(mask[unchanged], smask[unchanged]) and np.array_equal(nd[unchanged], snd[unchanged]))
    # cross-check new tiles against the every-series cache when it decoded with the same geometry
    rs = args.ref_series_cache
    if (rs / "READY").is_file():
        rmeta = json.loads((rs / "meta.json").read_text())
        same = (rmeta["k_cache"] == k_cache and rmeta["img"] == img and rmeta["band"] == smeta["band"]
                and rmeta["crop_mm"] == smeta["crop_mm"])
        if same:
            rtab = pd.read_csv(rs / "series.csv", keep_default_na=False, dtype={"slot": str, "side": str})
            rrow = dict(zip(rtab["series_uid"], rtab["series_row"]))
            rpix = np.memmap(rs / "cache.dat", dtype=np.uint8, mode="r", shape=tuple(rmeta["shape"]))
            rok = np.load(rs / "ok.npy")
            n_cmp, n_bad = 0, 0
            for (i, k, _, rec) in new_jobs:
                if not decoded[(i, k)]:
                    continue
                r = rrow.get(str(rec["SeriesInstanceUID"]))
                if r is None or rok[r] < 0.5:
                    continue
                n_cmp += 1
                n_bad += int(not np.array_equal(pix[i, k], rpix[r]))
            ver["ref_series_cache"] = str(rs)
            ver["ref_series_compared"], ver["ref_series_mismatch"] = n_cmp, n_bad
        else:
            ver["ref_series_cache"] = f"{rs} (decode geometry differs; not compared)"
    ok = (bad_untouched == 0 and bad_sample == 0 and meta_eq and ver["unchanged_side_tables_equal"]
          and ver.get("ref_series_mismatch", 0) == 0)
    ver["pass"] = bool(ok)
    (out / "verify_fallback.json").write_text(json.dumps(ver, indent=1))
    for k_, v_ in ver.items():
        log(f"VERIFY {k_}: {v_}")
    if not ok:
        raise SystemExit("verification FAILED; done.npy not written, the cache stays unloadable")

    meta = dict(smeta)
    meta["rules"] = {**smeta["rules"], "plane_fallback": args.mode}
    meta["derived_from"] = {"source": str(args.source), "n_filled": len(new_jobs), "n_filled_per_slot": per_slot,
                            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "script": "scripts/build_fallback_cache.py"}
    (out / "meta.json").write_text(json.dumps(meta))
    np.save(out / "done.npy", np.ones(len(uids), bool))
    log(f"done: {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
