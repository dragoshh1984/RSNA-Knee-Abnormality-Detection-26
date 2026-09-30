"""S2 of NEXT_STEPS_3d_lift: every slot-series slice at read_slot's pixels -> one uint8 memmap.

Output `cache/lift3d_slices_336/`:
  slices.u8     uint8 [n_slices_total, 336, 336]; series i occupies rows offset_i : offset_i + n_i
                (offsets from `cache/lift3d_manifest/series.csv`). DICOM slice order; right-knee
                coronal/axial mirrored horizontally; right-knee sagittal NOT reversed (plan §3.3).
  done.npy      bool [n_series]   - a series is marked done only after its bytes are written
                AND the file has been fdatasync'ed, so a killed run restarts without redoing
                finished series and never trusts a partial write.
  stats.npy     float64 [n_series, len(STAT_COLUMNS)] - status, percentile window, decode
                failures, decoded shape, crop flag, seconds.
  meta.json

Usage (measure first, then the full build resumes from where the subset stopped):
  CUDA_VISIBLE_DEVICES="" RSNA_KNEE_MAX_THREADS=12 PYTHONPATH=src \
    uv run python scripts/cache_lift3d_slices.py --limit-studies 100
  ... nohup uv run python scripts/cache_lift3d_slices.py > outputs/lift3d/cache_slices.log 2>&1 &
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "12")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

# Guarded: forkserver children re-import this module as __mp_main__ and would each register.
if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402

import numpy as np  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d import slice_cache as SC  # noqa: E402

PIX_PER_SLICE = SC.IMG * SC.IMG


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "lift3d_slices_336")
    ap.add_argument("--limit-studies", type=int, default=0,
                    help="only the first N studies of the manifest (sorted UIDs), for timing")
    ap.add_argument("--workers", type=int, default=min(12, thread_guard.max_threads()))
    ap.add_argument("--sync-every", type=float, default=30.0, help="seconds between checkpoints")
    args = ap.parse_args()
    workers = min(args.workers, 12)

    man = M.load(args.manifest)
    s = man.series
    n_series, total = len(s), int(man.meta["n_slices_total"])
    args.out.mkdir(parents=True, exist_ok=True)
    pix_path = args.out / "slices.u8"
    meta_path = args.out / "meta.json"
    meta = {"shape": [total, SC.IMG, SC.IMG], "dtype": "uint8", "n_series": n_series,
            "manifest": str(args.manifest), "manifest_created": man.meta["created"],
            "stat_columns": SC.STAT_COLUMNS, "crop_mm": man.meta["crop_mm"],
            "band": man.meta["band"], "rules": man.meta["rules"],
            "order": "DICOM (manifest stored order); R coronal/axial hflipped; R sagittal NOT reversed"}
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        for k in ("shape", "n_series", "manifest_created"):
            if old.get(k) != meta[k]:
                raise SystemExit(f"{args.out} was built for {k}={old.get(k)}, now {meta[k]}; "
                                 f"refusing to mix. Point --out elsewhere.")
    nbytes = total * PIX_PER_SLICE
    if pix_path.is_file() and pix_path.stat().st_size != nbytes:
        raise SystemExit(f"{pix_path} has size {pix_path.stat().st_size}, expected {nbytes}")
    if not pix_path.is_file():
        with open(pix_path, "wb") as f:           # sparse until written
            f.truncate(nbytes)
        log(f"created {pix_path} ({nbytes / 1024 ** 3:.1f} GB sparse)")
    meta_path.write_text(json.dumps(meta, indent=1))

    done_path, stats_path = args.out / "done.npy", args.out / "stats.npy"
    done = np.load(done_path) if done_path.is_file() else np.zeros(n_series, bool)
    stats = (np.load(stats_path) if stats_path.is_file()
             else np.full((n_series, len(SC.STAT_COLUMNS)), np.nan))
    if done.shape != (n_series,) or stats.shape != (n_series, len(SC.STAT_COLUMNS)):
        raise SystemExit("done.npy / stats.npy shape does not match the manifest")

    studies = list(dict.fromkeys(s["study"]))
    if args.limit_studies:
        studies = studies[:args.limit_studies]
    sel = s["study"].isin(set(studies)).to_numpy()
    todo = [i for i in np.flatnonzero(sel) if not done[i]]
    todo_slices = int(s["n_slices"].to_numpy()[todo].sum()) if todo else 0
    log(f"{len(studies)} studies / {int(sel.sum())} series selected; {int(done[sel].sum())} "
        f"already done; {len(todo)} series / {todo_slices} slices to decode with {workers} processes")
    if not todo:
        log("nothing to do")
        return

    fd = os.open(pix_path, os.O_RDONLY)
    n_new = slices_new = 0
    pending_done: list[tuple[int, list[float]]] = []

    def checkpoint() -> None:
        os.fdatasync(fd)                     # bytes on disk before any series is marked done
        for i, row in pending_done:
            done[i] = True
            stats[i] = row
        pending_done.clear()
        _atomic_save(stats_path, stats)
        _atomic_save(done_path, done)

    t0 = last_sync = last_log = time.time()
    it = iter(todo)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            running = set()

            def submit_next() -> bool:
                i = next(it, None)
                if i is None:
                    return False
                r = s.iloc[i]
                o, n = int(r.offset), int(r.n_slices)
                job = (int(i), str(pix_path), o, str(r.dir), man.files[o:o + n],
                       man.band_idx[i].tolist(), float(r.px), str(r.plane), str(r.side))
                running.add(pool.submit(SC.worker, job))
                return True

            for _ in range(workers * 4):          # bounded queue: memory stays flat
                if not submit_next():
                    break
            while running:
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    i, row = fut.result()          # a worker exception stops the build here
                    pending_done.append((i, row))
                    n_new += 1
                    slices_new += int(s.n_slices.iat[i])
                    submit_next()
                now = time.time()
                if now - last_sync > args.sync_every:
                    checkpoint()
                    last_sync = now
                if now - last_log > 60:
                    rate = slices_new / (now - t0)
                    log(f"  {n_new}/{len(todo)} series  {slices_new}/{todo_slices} slices  "
                        f"{rate:.0f} slices/s  ETA {(todo_slices - slices_new) / max(rate, 1e-9) / 60:.1f} min")
                    last_log = now
    finally:
        checkpoint()
        os.close(fd)

    el = time.time() - t0
    rate = slices_new / max(el, 1e-9)
    log(f"decoded {n_new} series / {slices_new} slices in {el:.0f}s = {rate:.0f} slices/s, "
        f"{len(studies) / el * (len(todo) / max(int(sel.sum()), 1)):.2f} studies/s")
    remaining = int(s["n_slices"].to_numpy()[~done].sum())
    log(f"remaining over the whole manifest: {int((~done).sum())} series / {remaining} slices "
        f"-> {remaining / max(rate, 1e-9) / 60:.1f} min at this rate")

    st = stats[sel & done]
    sub = s[sel & done]
    absent = int((st[:, 0] == SC.STATUS_ABSENT).sum())
    shape_mismatch = int(((st[:, 5] != sub["R"].to_numpy()) | (st[:, 6] != sub["C"].to_numpy())).sum())
    crop_mismatch = int((st[:, 7].astype(bool) != sub["crop"].to_numpy().astype(bool)).sum())
    log(f"selected+done series: {len(sub)}; absent {absent}; series with decode failures "
        f"{int((st[:, 3] > 0).sum())} ({int(st[:, 3].sum())} slices); shape-zeroed slices "
        f"{int(st[:, 4].sum())}; decoded shape != header (R, C): {shape_mismatch}; "
        f"crop flag != manifest: {crop_mismatch}; done overall {int(done.sum())}/{n_series}")


if __name__ == "__main__":
    main()
