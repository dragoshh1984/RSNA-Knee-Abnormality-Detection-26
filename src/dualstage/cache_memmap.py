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


def build(out: Path, k_cache: int = config.K_CACHE, img: int = config.IMG,
          limit: int | None = None, log=print) -> dict:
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

    mode = "r+" if p["pix"].is_file() and p["pix"].stat().st_size == nbytes else "w+"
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
        with ThreadPoolExecutor(max_workers=PIX_THREADS) as pool:
            for (i, k, plane, _), tile in zip(
                    jobs, pool.map(lambda j: read_slot(j[3], k_cache, img), jobs)):
                if tile is None:
                    continue
                pix[i, k] = normalise_laterality(tile, plane, lat_map.get(uids[i])).numpy()
                mask[i, k] = 1.0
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
    args = ap.parse_args()
    if args.crop_mm is not None:
        # Set before build(): read_slot() crops from the module global, and the value is
        # written into meta.json so a cache can never be silently reused at the wrong extent.
        bconfig.CROP_MM = float(args.crop_mm)
        print(f"CROP_MM overridden to {bconfig.CROP_MM} mm "
              f"-> pitch {bconfig.CROP_MM / args.img:.4f} mm/px, "
              f"token pitch {14 * bconfig.CROP_MM / args.img:.2f} mm at patch 14")
    build(args.out, args.k_cache, args.img, args.limit)


if __name__ == "__main__":
    main()
