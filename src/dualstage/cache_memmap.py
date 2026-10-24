"""Full-corpus 24-slice pixel cache, on disk as a ``np.memmap``.

``data.build_subset_cache`` allocates in RAM and is sized for the 24–64 study benches.
The real run needs all 4407 studies at ``k_cache=24``, which is **66.7 GB** — too much to
hold alongside a training process, and wasteful to rebuild per fold. On disk it is backed
by the page cache instead, so the five folds of one run (and concurrent runs) share one
copy and the kernel evicts under pressure rather than the process dying.

Resumable by construction: a per-study ``done`` flag array sits beside the memmap, so an
interrupted build restarts where it stopped instead of re-decoding 66.7 GB. The flag is
written *after* the pixels, so a study is never marked done with a partial write.

Usage:
  uv run python -m dualstage.cache_memmap --out cache/dualstage_24sl_336px [--limit 50]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_baseline import config as bconfig
from rsna_baseline.config import PIX_THREADS, SLOTS
from rsna_baseline.data import annotate, lat_of, normalise_laterality, pick_slots, read_slot, walk

from . import config
from .data import _apply_order, ensure_root

CHUNK_STUDIES = 256          # studies per flush; bounds the transient decode buffers


def _paths(out) -> dict:
    out = Path(out)
    return {"pix": out / "cache.dat", "done": out / "done.npy",
            "mask": out / "mask.npy", "meta": out / "meta.json"}


def _drop_source_pages(recs: list) -> None:
    """POSIX_FADV_DONTNEED every DICOM file of these series (the decode read some of them).

    `--drop-page-cache` only: a full-corpus build reads tens of GB of DICOM that nothing
    else on the box re-reads, and left in the page cache it evicts a concurrent training
    run's memmapped cache. Advisory; a file that cannot be opened is skipped (the decode
    already reported it if it mattered)."""
    for rec in recs:
        for f in rec["files"]:
            try:
                fd = os.open(os.path.join(rec["dir"], f), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def build(out: Path, k_cache: int = config.K_CACHE, img: int = config.IMG,
          limit: int | None = None, log=print, threads: int = PIX_THREADS,
          drop_page_cache: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    p = _paths(out)
    t0 = time.time()

    # walk() reads config.ROOT, which is None at import time by design.
    root = ensure_root()
    log(f"header pass over {root}/train_series/ …")
    hdr = annotate(walk("train_series"))
    series = pd.read_csv(root / "train_series.csv")
    plane_map = dict(zip(series["SeriesInstanceUID"], series["Anatomical_Plane"]))
    slot_map = pick_slots(hdr, plane_map)
    lat_map = lat_of(hdr, "train ")

    uids = sorted(slot_map)
    if limit is not None:
        uids = uids[:limit]
    n = len(uids)
    shape = (n, config.N_SLOT, k_cache, img, img)
    nbytes = int(np.prod(shape))
    log(f"target {shape} = {nbytes / 1024 ** 3:.1f} GB at {out}")

    # Existing artifacts are reused only when they describe the same tensor; a shape or
    # config change must not silently attach to a stale file, which is exactly the failure
    # the baseline's cache_tag() exists to prevent.
    meta = {"uids": uids, "shape": list(shape), "k_cache": k_cache, "img": img,
            "crop_mm": bconfig.CROP_MM, "band": list(bconfig.SLICE_BAND),
            "slots": [s[0] for s in SLOTS], "rules": dict(bconfig.RULES)}
    if p["meta"].is_file():
        old = json.loads(p["meta"].read_text())
        if old.get("shape") != meta["shape"] or old.get("band") != meta["band"]:
            raise SystemExit(f"{out} holds a cache of shape {old.get('shape')} / band "
                             f"{old.get('band')}; refusing to overwrite with {meta['shape']} "
                             f"/ {meta['band']}. Point --out elsewhere.")
        # crop and rules change the pixels without changing the shape (e.g. intensity_pct),
        # so a resume must not attach to a cache built under different ones either.
        for key in ("crop_mm", "rules"):
            if key in old and old[key] != meta[key]:
                raise SystemExit(f"{out} was built with {key}={old[key]!r}; refusing to resume it "
                                 f"with {key}={meta[key]!r}. Point --out elsewhere.")

    mode = "r+" if p["pix"].is_file() and p["pix"].stat().st_size == nbytes else "w+"
    if drop_page_cache:
        # Same bytes at the same offsets as the memmap path, written with pwrite and then
        # fdatasync + POSIX_FADV_DONTNEED per chunk, so the build never holds more than one
        # chunk of pixels in the page cache. Absent slots are never written: the file stays
        # sparse exactly like the memmap build's.
        fd = os.open(p["pix"], os.O_RDWR | os.O_CREAT | (os.O_TRUNC if mode == "w+" else 0), 0o664)
        if mode == "w+":
            os.ftruncate(fd, nbytes)
        pix = None
        slot_bytes = k_cache * img * img
    else:
        pix = np.memmap(p["pix"], dtype=np.uint8, mode=mode, shape=shape)
    done = (np.load(p["done"]) if (mode == "r+" and p["done"].is_file())
            else np.zeros(n, bool))
    mask = (np.load(p["mask"]) if (mode == "r+" and p["mask"].is_file())
            else np.zeros((n, config.N_SLOT), np.float32))
    if mode == "r+":
        log(f"resuming: {int(done.sum())}/{n} studies already cached")

    todo = [i for i in range(n) if not done[i]]
    if not todo:
        log("nothing to do")
        return {"uids": uids, "n_done": n, "seconds": 0.0}

    for c0 in range(0, len(todo), CHUNK_STUDIES):
        block = todo[c0:c0 + CHUNK_STUDIES]
        jobs = [(i, k, plane, slot_map[uids[i]][name])
                for i in block
                for k, (name, plane, _, _) in enumerate(SLOTS)
                if name in slot_map[uids[i]]]
        _apply_order([j[3] for j in jobs])
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for (i, k, plane, _), tile in zip(
                    jobs, pool.map(lambda j: read_slot(j[3], k_cache, img), jobs)):
                if tile is None:
                    continue
                arr = normalise_laterality(tile, plane, lat_map.get(uids[i])).numpy()
                if pix is None:
                    buf = np.ascontiguousarray(arr, dtype=np.uint8)
                    if buf.nbytes != slot_bytes:
                        raise RuntimeError(f"{uids[i]} slot {k}: tile {buf.shape} != ({k_cache}, {img}, {img})")
                    off = (i * config.N_SLOT + k) * slot_bytes
                    if os.pwrite(fd, buf, off) != slot_bytes:
                        raise OSError(f"short write at offset {off}")
                else:
                    pix[i, k] = arr
                mask[i, k] = 1.0
        if pix is None:
            os.fdatasync(fd)
            lo_off = block[0] * config.N_SLOT * slot_bytes
            hi_off = (block[-1] + 1) * config.N_SLOT * slot_bytes
            os.posix_fadvise(fd, lo_off, hi_off - lo_off, os.POSIX_FADV_DONTNEED)
            _drop_source_pages([j[3] for j in jobs])
        else:
            pix.flush()
        # done AFTER the pixel flush: a crash between them re-decodes a study, which is
        # cheap; the reverse would leave a study marked complete and half written.
        done[block] = True
        np.save(p["done"], done)
        np.save(p["mask"], mask)
        p["meta"].write_text(json.dumps(meta))
        el = time.time() - t0
        n_done = int(done.sum())
        rate = n_done / max(el, 1e-9)
        log(f"  {n_done}/{n} studies  {el:.0f}s  {rate:.2f} study/s  "
            f"ETA {(n - n_done) / max(rate, 1e-9) / 60:.1f} min")

    if pix is None:
        os.close(fd)
    log(f"done: {int(mask.sum())} slot-series filled, {time.time() - t0:.0f}s total")
    return {"uids": uids, "n_done": int(done.sum()), "seconds": time.time() - t0}


def load(out):
    """Open an existing cache read-only. Returns (uids, memmap, mask)."""
    out = Path(out)
    p = _paths(out)
    meta = json.loads(p["meta"].read_text())
    n = meta["shape"][0]
    # The length check is not redundant with .all(): np.save rewrites done.npy in place
    # after every chunk, so a reader landing mid-write could get a SHORT array whose
    # .all() is trivially true. Defensive — this has not been observed, only reasoned
    # about — but the cost is one comparison against a failure that would silently train
    # on a half-built cache.
    done = np.load(p["done"]) if p["done"].is_file() else np.zeros(0, bool)
    if done.shape != (n,) or not done.all():
        raise SystemExit(f"{out} is incomplete ({int(done.sum())}/{n} studies, array shape "
                         f"{done.shape}) — finish the build before training against it")
    pix = np.memmap(p["pix"], dtype=np.uint8, mode="r", shape=tuple(meta["shape"]))
    return meta["uids"], pix, np.load(p["mask"])


# ============================================================================ every-series cache
# NEXT_STEPS_series_adapters.md §4.2. One row per SERIES (all 24,371 training series), not per (study, slot), with
# exactly the decode of the slot cache above: same `read_slot` (130 mm crop, band 0.2-0.8, K_CACHE slices, 336 px),
# same slice-order source, same `normalise_laterality`. The 20,130 slot series are therefore byte-identical to their
# rows in `cache/dualstage_24sl_336px`, which `scripts/build_allseries_cache.py verify` checks before writing READY.
#
# Layout (`out/`):
#   cache.dat          (n_series, k_cache, img, img) uint8 memmap
#   done.npy / ok.npy  (n_series,) bool / float32: decoded (resumable) / at least one slice decoded (= the mask)
#   series.csv         one row per series row: study, series uid, plane, slot (or ""), tags, header scalars
#   study_series.npy   (n_study, s_max) int32 series rows per study, -1 padded (slot series first, slot order)
#   slot_rows.npy      (n_study, 6) int32 series row of each slot, -1 = slot absent (the `--series-set slots` view)
#   tags.npy           (n_series, 2) int64 (plane_id, contrast_id), `dualstage.series_tags`
#   slot_meta.npy      (n_series, 5) float32 raw TR, TE, pixel spacing, slice thickness, n_slices
#   n_distinct.npy     (n_series,) int16, written after the decode (same trailing-repeat rule as the slot cache,
#                      right-sagittal bug kept for comparability: memory `n-distinct-right-sagittal-bug`)
#   orders.jsonl       slice order actually used per series (appended per chunk; the manifest build reads it)
#   meta.json, READY   READY only after the build completes AND the byte-identity check passes

CHUNK_SERIES = 512
SERIES_COLUMNS = ["series_row", "study_row", "study", "series_uid", "plane", "slot", "slot_idx", "plane_id",
                  "contrast_id", "contrast", "weight", "fatsat", "RepetitionTime", "EchoTime", "px", "n_slices",
                  "side", "hdr_index"]


def series_paths(out) -> dict:
    out = Path(out)
    return {k: out / v for k, v in (
        ("pix", "cache.dat"), ("done", "done.npy"), ("ok", "ok.npy"), ("meta", "meta.json"),
        ("series", "series.csv"), ("study_series", "study_series.npy"), ("slot_rows", "slot_rows.npy"),
        ("tags", "tags.npy"), ("slot_meta", "slot_meta.npy"), ("n_distinct", "n_distinct.npy"),
        ("orders", "orders.jsonl"), ("ready", "READY"), ("verify", "verify.json"))}


def series_layout(hdr: pd.DataFrame, plane_map: dict, slot_map: dict, lat_map: dict, tags: pd.DataFrame,
                  study_uids: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """-> (series table in cache-row order, study_series (n_study, s_max), slot_rows (n_study, n_slot)).

    Row order: studies in ``study_uids`` order; within a study the slot series first (slot order), then every other
    series sorted by (plane_id, contrast_id, -n_slices, series uid). Deterministic from the headers alone.
    """
    tag = tags.set_index("SeriesInstanceUID")
    hpos = {u: j for j, u in enumerate(hdr["SeriesInstanceUID"].astype(str))}
    if len(hpos) != len(hdr):
        raise ValueError("duplicate SeriesInstanceUID in the header frame")
    by_study = {st: g for st, g in hdr.groupby("StudyInstanceUID")}
    rows, ss_lists = [], []
    slot_rows = np.full((len(study_uids), len(SLOTS)), -1, np.int32)
    for i, st in enumerate(study_uids):
        g = by_study[st]
        chosen = slot_map.get(st, {})
        slot_of = {str(chosen[name]["SeriesInstanceUID"]): (k, name)
                   for k, (name, _, _, _) in enumerate(SLOTS) if name in chosen}
        first = sorted(slot_of, key=lambda u: slot_of[u][0])
        rest = sorted((u for u in g["SeriesInstanceUID"].astype(str) if u not in slot_of),
                      key=lambda u: (int(tag.at[u, "plane_id"]), int(tag.at[u, "contrast_id"]),
                                     -int(tag.at[u, "n_slices"]), u))
        mine = []
        for u in first + rest:
            r = len(rows)
            k, name = slot_of.get(u, (-1, ""))
            if k >= 0:
                slot_rows[i, k] = r
                if plane_map[u] != SLOTS[k][1]:
                    raise ValueError(f"{u}: slot {name} plane {SLOTS[k][1]} != Anatomical_Plane {plane_map[u]}")
            h = hdr.iloc[hpos[u]]
            t = tag.loc[u]
            side = lat_map.get(st)
            rows.append({"series_row": r, "study_row": i, "study": st, "series_uid": u, "plane": plane_map[u],
                         "slot": name, "slot_idx": k, "plane_id": int(t["plane_id"]),
                         "contrast_id": int(t["contrast_id"]), "contrast": t["contrast"], "weight": t["weight"],
                         "fatsat": bool(t["fatsat"]), "RepetitionTime": t["RepetitionTime"],
                         "EchoTime": t["EchoTime"], "px": h["px"], "n_slices": int(t["n_slices"]),
                         "side": side if side in ("L", "R") else "", "hdr_index": hpos[u]})
            mine.append(r)
        ss_lists.append(mine)
    s_max = max(len(x) for x in ss_lists)
    study_series = np.full((len(study_uids), s_max), -1, np.int32)
    for i, x in enumerate(ss_lists):
        study_series[i, :len(x)] = x
    return pd.DataFrame(rows, columns=SERIES_COLUMNS), study_series, slot_rows


def raw_series_meta(hdr: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """(n_series, 5) raw acquisition parameters, column for column what `scripts/extract_slot_meta.py` writes."""
    def num(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    out = np.zeros((len(table), 5), np.float32)
    for r, j in enumerate(table["hdr_index"].to_numpy()):
        h = hdr.iloc[int(j)]
        out[r] = [num(getattr(h, "RepetitionTime", None)), num(getattr(h, "EchoTime", None)),
                  num(getattr(h, "px", None)), num(getattr(h, "SliceThickness", None)),
                  float(getattr(h, "n_slices", 0) or 0)]
    return out


def _order_recs(recs: list, order_cache: dict, threads: int) -> list[tuple[list[str], bool, str]]:
    """`data._apply_order` semantics (cache hit iff the uid is present with the same file count, else
    `order_slices`), but also returning the `good` flag and the source, so the orders can be written out."""
    from rsna_baseline.data.dicom_read import order_slices
    res: list = [None] * len(recs)
    todo = []
    for j, rec in enumerate(recs):
        e = order_cache.get(str(rec["SeriesInstanceUID"]))
        if e and len(e["files"]) == len(rec["files"]):
            res[j] = (list(e["files"]), bool(e.get("good", True)), "order_cache")
        else:
            todo.append(j)
    if todo:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for j, (files, good) in zip(todo, pool.map(lambda jj: order_slices(recs[jj]), todo)):
                res[j] = (list(files), bool(good), "order_slices")
    return res


def build_series(out: Path, hdr: pd.DataFrame, table: pd.DataFrame, study_series: np.ndarray,
                 slot_rows: np.ndarray, tags_arr: np.ndarray, study_uids: list[str], lat_map: dict,
                 k_cache: int = config.K_CACHE, img: int = config.IMG, threads: int = 8,
                 order_cache: dict | None = None, extra_meta: dict | None = None, log=print) -> dict:
    """Decode every series row of ``table`` into ``out`` (resumable). See the layout comment above."""
    from rsna_baseline.data.dicom_read import DECODE_FAILED
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = series_paths(out)
    t0 = time.time()
    n = len(table)
    shape = (n, k_cache, img, img)
    nbytes = int(np.prod(shape))
    meta = {"layout": "series", "study_uids": list(study_uids), "series_uids": table["series_uid"].tolist(),
            "shape": list(shape), "k_cache": k_cache, "img": img, "crop_mm": bconfig.CROP_MM,
            "band": list(bconfig.SLICE_BAND), "slots": [s[0] for s in SLOTS], "rules": dict(bconfig.RULES),
            "s_max": int(study_series.shape[1]), **(extra_meta or {})}
    if p["meta"].is_file():
        old = json.loads(p["meta"].read_text())
        for key in ("shape", "band", "series_uids", "study_uids", "crop_mm", "rules"):
            if old.get(key) != meta[key]:
                raise SystemExit(f"{out} holds a cache whose {key!r} differs from this build; refusing to attach "
                                 f"to it. Point --out elsewhere.")
    if p["ready"].is_file():
        raise SystemExit(f"{out} is READY; refusing to rebuild over a verified cache")
    mode = "r+" if p["pix"].is_file() and p["pix"].stat().st_size == nbytes else "w+"
    pix = np.memmap(p["pix"], dtype=np.uint8, mode=mode, shape=shape)
    done = np.load(p["done"]) if (mode == "r+" and p["done"].is_file()) else np.zeros(n, bool)
    ok = np.load(p["ok"]) if (mode == "r+" and p["ok"].is_file()) else np.zeros(n, np.float32)
    if mode == "w+" and p["orders"].is_file():
        p["orders"].unlink()                     # a fresh pixel file: the old per-chunk orders describe nothing
    # The side tables depend on the headers only: written up front, so the layout is inspectable mid-build.
    table.to_csv(p["series"], index=False)
    np.save(p["study_series"], study_series)
    np.save(p["slot_rows"], slot_rows)
    np.save(p["tags"], tags_arr)
    np.save(p["slot_meta"], raw_series_meta(hdr, table))
    p["meta"].write_text(json.dumps(meta))
    log(f"series cache {shape} = {nbytes / 1024 ** 3:.1f} GB at {out} ({mode}); "
        f"{int(done.sum())}/{n} series already done; {threads} threads")
    todo = np.flatnonzero(~done)
    n_fail0 = len(DECODE_FAILED)
    order_cache = order_cache or {}
    for c0 in range(0, len(todo), CHUNK_SERIES):
        block = todo[c0:c0 + CHUNK_SERIES]
        recs = [hdr.iloc[int(table.at[int(r), "hdr_index"])].copy() for r in block]
        orders = _order_recs(recs, order_cache, threads)
        for rec, (files, _, _) in zip(recs, orders):
            rec["ordered"] = files
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for r, tile in zip(block, pool.map(lambda rec: read_slot(rec, k_cache, img), recs)):
                if tile is None:
                    ok[r] = 0.0
                    continue
                st = int(table.at[int(r), "study_row"])
                pix[r] = normalise_laterality(tile, table.at[int(r), "plane"], lat_map.get(study_uids[st])).numpy()
                ok[r] = 1.0
        pix.flush()
        with p["orders"].open("a") as fh:
            for r, (files, good, src) in zip(block, orders):
                fh.write(json.dumps({"series_row": int(r), "series_uid": table.at[int(r), "series_uid"],
                                     "files": files, "good": good, "source": src}) + "\n")
        # done AFTER the pixel flush (same contract as `build`): a crash in between re-decodes a chunk.
        done[block] = True
        np.save(p["done"], done)
        np.save(p["ok"], ok)
        el = time.time() - t0
        n_now = int(done.sum())
        rate = (c0 + len(block)) / max(el, 1e-9)
        log(f"  {n_now}/{n} series  {el:.0f}s  {rate:.2f} series/s  "
            f"ETA {(n - n_now) / max(rate, 1e-9) / 60:.1f} min  (decode failures so far "
            f"{len(DECODE_FAILED) - n_fail0})")
    nd = series_n_distinct(pix, ok)
    np.save(p["n_distinct"], nd)
    log(f"done: {int(ok.sum())}/{n} series decoded, {len(DECODE_FAILED) - n_fail0} with a decode failure, "
        f"{time.time() - t0:.0f}s; n_distinct mean {nd[ok > 0.5].mean():.2f}")
    return {"n_series": n, "n_ok": int(ok.sum()), "seconds": time.time() - t0}


def series_n_distinct(pix: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """`scripts/compute_distinct_slices.py`'s rule per series row: walk back from the last cached slice while
    planes repeat. Kept as is (wrong end for right-knee sagittal) so the slot rows match the slot cache."""
    k_cache = pix.shape[1]
    out = np.zeros(len(ok), np.int16)
    for r in np.flatnonzero(ok > 0.5):
        v = np.asarray(pix[r])
        last = v[k_cache - 1]
        j = k_cache - 1
        while j > 0 and np.array_equal(v[j - 1], last):
            j -= 1
        out[r] = j + 1
    return out


def load_series(out, require_ready: bool = True, open_pixels: bool = True) -> dict:
    """Open an every-series cache read-only. -> dict of the arrays in the layout comment above, plus "meta",
    "series" (DataFrame) and "path" (the pixel file). Callers that hand data to DataLoader workers must pass the
    PATH and open the memmap per worker (memory `memmap-pickle-oom`)."""
    p = series_paths(out)
    if require_ready and not p["ready"].is_file():
        raise SystemExit(f"{out} has no READY file: the build is unfinished or its byte-identity check has not "
                         f"passed. Run scripts/build_allseries_cache.py first.")
    meta = json.loads(p["meta"].read_text())
    n = meta["shape"][0]
    done = np.load(p["done"]) if p["done"].is_file() else np.zeros(0, bool)
    if done.shape != (n,) or not done.all():
        raise SystemExit(f"{out} is incomplete ({int(done.sum())}/{n} series)")
    series = pd.read_csv(p["series"], keep_default_na=False, dtype={"slot": str, "side": str})
    res = {"meta": meta, "series": series, "path": p["pix"],
           "pix": (np.memmap(p["pix"], dtype=np.uint8, mode="r", shape=tuple(meta["shape"]))
                   if open_pixels else None),
           "ok": np.load(p["ok"]), "study_series": np.load(p["study_series"]),
           "slot_rows": np.load(p["slot_rows"]), "tags": np.load(p["tags"]),
           "slot_meta": np.load(p["slot_meta"]), "n_distinct": np.load(p["n_distinct"])}
    if len(series) != n or res["tags"].shape != (n, 2):
        raise SystemExit(f"{out}: side tables disagree with meta.json ({len(series)} rows vs {n})")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k-cache", type=int, default=config.K_CACHE)
    ap.add_argument("--img", type=int, default=config.IMG)
    ap.add_argument("--limit", type=int, default=None,
                    help="build only the first N studies — for measuring the rate before "
                         "committing to the full 66.7 GB, per NEXT_STEPS §7")
    ap.add_argument("--crop-mm", type=float, default=None,
                    help="physical extent of the centre crop, in mm, BEFORE the resize to "
                         "--img. This is the field-of-view knob: at fixed --img it sets the "
                         "pixel pitch (crop_mm/img) and therefore the TOKEN pitch, which is "
                         "what bounds how many tokens a 3 mm finding spans. Never swept.")
    ap.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="fraction of the ordered stack read_slot samples across (default config.SLICE_BAND "
                         "0.20 0.80); written into meta.json")
    ap.add_argument("--plane-fallback", choices=("fluid_fs", "all"), default=None,
                    help="opt-in: fill a slot the strict predicate leaves empty from an unused same-plane series "
                         "(rsna_baseline.data.slots.pick_slots). Recorded in meta.json rules; default off = strict. "
                         "To derive from an existing strict cache without re-decoding it, use "
                         "scripts/build_fallback_cache.py instead.")
    ap.add_argument("--intensity-pct", choices=bconfig.RULES_OPT_IN["intensity_pct"], default=None,
                    help="opt-in per-series percentile window (default absent = 1-99, every existing cache). "
                         "Recorded in meta.json rules, so packages built from this cache carry it to deploy.")
    ap.add_argument("--threads", type=int, default=PIX_THREADS,
                    help=f"decode threads (default PIX_THREADS={PIX_THREADS})")
    ap.add_argument("--drop-page-cache", action="store_true",
                    help="write pixels with pwrite + fdatasync + FADV_DONTNEED per chunk and drop the DICOM "
                         "sources from the page cache, so a build next to a training run does not evict its "
                         "cache. Same bytes as the default memmap writer.")
    args = ap.parse_args()
    if args.plane_fallback is not None:
        bconfig.RULES = {**bconfig.RULES, "plane_fallback": args.plane_fallback}
        print(f"RULES plane_fallback = {args.plane_fallback}")
    if args.intensity_pct is not None:
        bconfig.RULES = {**bconfig.RULES, "intensity_pct": args.intensity_pct}
        print(f"RULES intensity_pct = {args.intensity_pct}")
    if args.img % 14:
        print(f"WARNING: --img {args.img} is not a multiple of 14 (DINOv2 patch); fine for other encoders")
    if args.band is not None:
        lo, hi = args.band
        if not 0.0 <= lo < hi <= 1.0:
            raise SystemExit(f"--band {lo} {hi}: need 0 <= LO < HI <= 1")
        bconfig.SLICE_BAND = (float(lo), float(hi))
        print(f"SLICE_BAND overridden to {bconfig.SLICE_BAND}")
    if args.crop_mm is not None:
        # Set before build(): read_slot() crops from the module global, and the value is
        # written into meta.json so a cache can never be silently reused at the wrong extent.
        bconfig.CROP_MM = float(args.crop_mm)
        print(f"CROP_MM overridden to {bconfig.CROP_MM} mm "
              f"-> pitch {bconfig.CROP_MM / args.img:.4f} mm/px, "
              f"token pitch {14 * bconfig.CROP_MM / args.img:.2f} mm at patch 14")
    build(args.out, args.k_cache, args.img, args.limit, threads=args.threads,
          drop_page_cache=args.drop_page_cache)


if __name__ == "__main__":
    main()
