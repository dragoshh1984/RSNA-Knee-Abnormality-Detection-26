"""Parity gate for a packaged 3D-lift arm: DICOM -> prediction through `lift3d.infer3d` vs the scored predictions.

For each packaged member (fold k), a seeded sample of fold-k held-out studies is run through the TEST-TIME path from
the raw training DICOMs (header probe -> annotate -> pick_slots -> lat_of -> `Lift3DSystem.run_studies`), using only
the package (checkpoint, shipped encoder weights, pca.npz, manifest). Every stage is compared with what training used:

  manifest   runtime batch manifest rows == cache/lift3d_manifest rows (uid, side, crop, order, IPP, axes, band)
  frame      runtime StudyEntry (slots kept, dropped, centre, axes, side) == lift3d.data3d.build_index on the cache
  pixels     decoded slices == cache/lift3d_slices_336 (bit-identical)
  tokens     runtime DINOv2 + PCA == cache/lift3d_tokens_dinob_pca128 (max / mean |d|, relative L2, cosine)
  2D cache   band slices + laterality rule == cache/dualstage_24sl_336px, mask, n_distinct (the blend's shared decode)
  probs      runtime path vs models/<arm>/fold{k}/preds_val.csv; and a CONTROL: cached tokens through the same
             lift + nets, which separates token numerics from the lift / net path
  triplets   infer3d.triplet_index == scripts/lift3d_dump_tokens.triplet_index

Thresholds (fixed before running, from the precision each device runs): structural checks exact; probabilities on
cuda (fp16, the precision the dump and the trainer's eval used) mean |dp| < 1e-5, max < 1e-4; on cpu (fp32 encoder +
net vs fp16 references) mean < 1e-4, max < 1e-3; Pearson > 0.99999 on both.

Usage:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=src uv run python scripts/verify_lift3d_package.py --pkg outputs/kaggle_submission/weights_markhor --device cpu
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/verify_lift3d_package.py --pkg ... --device cuda --enc-batch 16
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage import cache_memmap, infer_v2  # noqa: E402
from lift3d import data3d as D  # noqa: E402
from lift3d import infer3d as I  # noqa: E402
from lift3d import manifest as MF  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.data import annotate, lat_of, pick_slots  # noqa: E402
from rsna_baseline.data.headers import probe  # noqa: E402
from rsna_baseline.env import find_root  # noqa: E402

P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]
SCALAR_COLS = ["series_uid", "plane", "side", "dir", "n_slices", "px", "want", "crop", "r0", "c0", "h", "w", "R", "C",
               "dr", "dc", "slice_gap", "lat_tag", "n_band_distinct", "geom_ok"]


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def same(a, b) -> bool:
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        a, b = float(a), float(b)
        return (np.isnan(a) and np.isnan(b)) or a == b
    return a == b if not isinstance(a, (np.bool_, bool)) else bool(a) == bool(b)


def script_triplet_index():
    """Import `triplet_index` from the dump script without registering a monitor job."""
    sys.modules.setdefault("monitor_hook", types.ModuleType("monitor_hook"))
    spec = importlib.util.spec_from_file_location("lift3d_dump_tokens", PROJECT / "scripts" / "lift3d_dump_tokens.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.triplet_index


def slot_map_for(studies: list[str]):
    """The header pass of scripts/lift3d_manifest.py, restricted to `studies` (walk's scandir order kept)."""
    items = []
    for s in studies:
        for ser in os.scandir(bconfig.ROOT / "train_series" / s):
            if ser.is_dir():
                items.append(("train_series", s, ser.name, ser.path))
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(probe, items))
    h = annotate(pd.DataFrame(rows))
    tr = pd.read_csv(bconfig.ROOT / "train_series.csv")
    plane_map = dict(zip(tr["SeriesInstanceUID"], tr["Anatomical_Plane"]))
    return pick_slots(h, plane_map), lat_of(h, "verify ")


def decode_2d_job(job):
    """Timing only: the 2D build_cache work for one slot-series (order_slices + read_slot), in a worker."""
    from rsna_baseline.data import order_slices, read_slot
    rec, n_slice, img = job
    t0 = time.time()
    rec = dict(rec)
    rec["ordered"], _ = order_slices(rec)
    read_slot(rec, n_slice, img)
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--n", type=int, default=16, help="held-out studies sampled per fold")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--study-batch", type=int, default=8)
    ap.add_argument("--enc-batch", type=int, default=48, help="48 = the token dump's batch (fp16 kernels are per size)")
    ap.add_argument("--tf32", type=int, default=1, help="cuda matmul TF32, as the token dump set it")
    ap.add_argument("--lift-batch", type=int, default=4)
    ap.add_argument("--family", choices=["lift3d", "kouprey"], default="lift3d",
                    help="kouprey = token-routed arms (lift3d.infer_kouprey.KoupreySystem); every stage up to the tokens "
                         "is shared, only the lift + net differ")
    ap.add_argument("--timing-series", type=int, default=0,
                    help="also time 2D vs 3D decode, single worker, on this many sampled slot-series")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ["RSNA_KNEE_MAX_THREADS"]))
    else:
        torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    bconfig.ROOT = find_root()
    man = json.loads((args.pkg / "manifest.json").read_text())
    system = man["system"]

    tm = MF.load(PROJECT / "cache" / "lift3d_manifest")
    trow = {(r.study, r.slot): i for i, r in enumerate(tm.series.itertuples(index=False))}
    # Scalars are compared with the values the manifest build WROTE (round-trip float parse). `MF.load` uses pandas'
    # default float parser, which can land one ulp off on long decimals (e.g. slice_gap); training read those. Both
    # are reported: exact vs the stored value, and the max relative difference vs what training loaded.
    tm_rt = pd.read_csv(PROJECT / "cache" / "lift3d_manifest" / "series.csv", keep_default_na=False,
                        float_precision="round_trip", dtype={"side": str, "lat_tag": str, "geom_err": str})
    if len(tm_rt) != len(tm.series) or not (tm_rt["series_uid"] == tm.series["series_uid"]).all():
        raise SystemExit("series.csv re-read disagrees with the loaded manifest")
    smeta = json.loads((PROJECT / "cache" / "lift3d_slices_336" / "meta.json").read_text())
    slices = np.memmap(PROJECT / "cache" / "lift3d_slices_336" / "slices.u8", dtype=np.uint8, mode="r",
                       shape=tuple(smeta["shape"]))
    tok_dir = PROJECT / man["tokens"]["cache"]
    tcache = np.memmap(tok_dir / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(man["tokens"]["shape"]))
    uids2d, C2, M2 = cache_memmap.load(PROJECT / "cache" / "dualstage_24sl_336px")
    pos2d = {u: i for i, u in enumerate(uids2d)}
    ND2 = np.load(PROJECT / "cache" / "dualstage_24sl_336px" / "n_distinct.npy")

    ti = script_triplet_index()
    trip_ok = all(np.array_equal(ti(n, r), I.triplet_index(n, r)) for n in range(1, 41) for r in (False, True))
    print(f"triplet_index == dump script: {trip_ok}", flush=True)

    report = {"pkg": str(args.pkg), "system": system, "device": args.device, "triplet_index_equal": trip_ok,
              "encoder_settings": {"enc_batch": args.enc_batch, "pad_batches": True,
                                   "tf32": bool(args.tf32) if dev.type == "cuda" else None},
              "folds": []}
    ok = trip_ok
    for m in sorted(man["members"], key=lambda x: x["fold"]):
        k = int(m["fold"])
        pv_path = PROJECT / Path(m["source_ckpt"]).parent / "preds_val.csv"
        mtime0 = pv_path.stat().st_mtime
        pv = pd.read_csv(pv_path).set_index("StudyInstanceUID")
        auc_file = macro_auc((pv[Y].to_numpy() > 0.5).astype(int), pv[P].to_numpy())
        paired = abs(auc_file - m["holdout"]) < 1e-6
        rng = np.random.default_rng(2026 + k)
        pick = sorted(rng.choice(pv.index.to_numpy(), size=min(args.n, len(pv)), replace=False))
        t0 = time.time()
        slot_map, lat_map = slot_map_for(pick)
        t_hdr = time.time() - t0

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if args.family == "kouprey":
            from lift3d.infer_kouprey import KoupreySystem as SystemCls
        else:
            SystemCls = I.Lift3DSystem
        sysm = SystemCls(dev, system, base=args.pkg, only_folds=[k], workers=args.workers,
                              study_batch=args.study_batch, enc_batch=args.enc_batch, lift_batch=args.lift_batch)
        mid = sysm.members[0][0]["id"]
        acc = {"manifest_mismatch": [], "frame_mismatch": [], "pixel_diff": 0, "pixel_total": 0,
               "tok_absmax": 0.0, "tok_abssum": 0.0, "tok_n": 0, "tok_d2": 0.0, "tok_r2": 0.0, "tok_cos": [],
               "c2d_diff_bytes": 0, "mask_mismatch": 0, "ndistinct_mismatch": 0, "series": 0, "slices_kept": 0,
               "loaded_float_max_rel": 0.0}
        cached_probs = {}

        def on_batch(ctx):
            bm, pix, ents, tok = ctx["manifest"], ctx["pixels"], ctx["entries"], ctx["tokens"]
            for r in bm.series.itertuples(index=False):
                acc["series"] += 1
                j = trow.get((r.study, r.slot))
                if j is None:
                    acc["manifest_mismatch"].append(f"{r.study}/{r.slot}: not in the training manifest")
                    continue
                t, t_rt = tm.series.iloc[j], tm_rt.iloc[j]
                bad = [c for c in SCALAR_COLS if not same(getattr(r, c), t_rt[c])]
                for c in ("px", "dr", "dc", "slice_gap"):
                    a, b = float(getattr(r, c)), float(t[c])
                    if np.isfinite(a) and np.isfinite(b) and b != 0:
                        acc["loaded_float_max_rel"] = max(acc["loaded_float_max_rel"], abs(a - b) / abs(b))
                i, o, n = int(r.series_idx), int(r.offset), int(r.n_slices)
                to, tn = int(t["offset"]), int(t["n_slices"])
                if bm.files[o:o + n] != tm.files[to:to + tn]:
                    bad.append("files")
                if not np.array_equal(bm.ipp[o:o + n], tm.ipp[to:to + tn], equal_nan=True):
                    bad.append("ipp")
                if not np.array_equal(bm.axes[i], tm.axes[j], equal_nan=True):
                    bad.append("axes")
                if not np.array_equal(bm.band_idx[i], tm.band_idx[j]):
                    bad.append("band_idx")
                if bad:
                    acc["manifest_mismatch"].append(f"{r.study}/{r.slot}: {bad}")
                if pix[i] is not None and n == tn:
                    ref = np.asarray(slices[to:to + tn])
                    acc["pixel_diff"] += int((pix[i] != ref).sum())
                    acc["pixel_total"] += int(ref.size)
            # frames
            for e in ents:
                te = D.build_index(tm, [e.uid])[0]
                fb = []
                if sorted(e.series) != sorted(te.series) or e.dropped != te.dropped:
                    fb.append(f"slots {sorted(e.series)} vs {sorted(te.series)}, dropped {e.dropped} vs {te.dropped}")
                if not (np.array_equal(e.frame.centre, te.frame.centre) and np.array_equal(e.frame.axes, te.frame.axes)
                        and e.frame.side == te.frame.side and e.frame.ref_slot == te.frame.ref_slot):
                    fb.append(f"frame centre d={np.abs(e.frame.centre - te.frame.centre).max():.2e}")
                if fb:
                    acc["frame_mismatch"].append(f"{e.uid}: {fb}")
            # tokens + cached-token control
            tok_c = np.zeros_like(tok)
            for e in ents:
                for name, ss in e.series.items():
                    to = int(tm.series.iloc[trow[(e.uid, name)]]["offset"])
                    ref = np.asarray(tcache[to:to + ss.n_slices])
                    tok_c[ss.offset:ss.offset + ss.n_slices] = ref
                    a = tok[ss.offset:ss.offset + ss.n_slices].astype(np.float32).reshape(-1, ref.shape[-1])
                    b = ref.astype(np.float32).reshape(-1, ref.shape[-1])
                    d = a - b
                    acc["tok_absmax"] = max(acc["tok_absmax"], float(np.abs(d).max()))
                    acc["tok_abssum"] += float(np.abs(d).sum())
                    acc["tok_n"] += d.size
                    acc["tok_d2"] += float((d.astype(np.float64) ** 2).sum())
                    acc["tok_r2"] += float((b.astype(np.float64) ** 2).sum())
                    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
                    acc["tok_cos"].append(cos[:: max(1, len(cos) // 2000)])
                    acc["slices_kept"] += ss.n_slices
            pc = sysm.predict_entries(ents, tok_c)[mid]
            for j, e in enumerate(ents):
                cached_probs[e.uid] = pc[j]
            # 2D cache rows from the shared decode
            names = ctx["studies"]
            Cb = np.zeros((len(names),) + C2.shape[1:], np.uint8)
            Mb = np.zeros((len(names), C2.shape[1]), np.float32)
            I.fill_2d(Cb, Mb, {s: i for i, s in enumerate(names)}, bm, pix)
            ndb = infer_v2.distinct_counts(Cb, Mb)
            for i, s in enumerate(names):
                q = pos2d[s]
                acc["c2d_diff_bytes"] += int((Cb[i] != np.asarray(C2[q])).sum())
                acc["mask_mismatch"] += int((Mb[i] != M2[q]).sum())
                acc["ndistinct_mismatch"] += int((ndb[i] != ND2[q]).sum())

        t1 = time.time()
        sysm.run_studies(pick, slot_map, lat_map, on_batch=on_batch, tag=f"verify f{k}")
        t_run = time.time() - t1
        timing = sysm.timing_summary()
        gpu_peak = round(torch.cuda.max_memory_reserved() / 2**20) if dev.type == "cuda" else None

        missing = [s for s in pick if s not in sysm.probs[mid]]
        got = np.array([sysm.probs[mid][s] for s in pick if s in sysm.probs[mid]])
        ctl = np.array([cached_probs[s] for s in pick if s in cached_probs])
        ref = pv.loc[[s for s in pick if s in sysm.probs[mid]], P].to_numpy()
        d, dc = np.abs(got - ref), np.abs(ctl - ref)
        r = float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
        rc = float(np.corrcoef(ctl.ravel(), ref.ravel())[0, 1])
        unchanged = pv_path.stat().st_mtime == mtime0
        tol_mean, tol_max = (1e-5, 1e-4) if dev.type == "cuda" else (1e-4, 1e-3)
        structural = (not acc["manifest_mismatch"] and not acc["frame_mismatch"] and acc["pixel_diff"] == 0
                      and acc["c2d_diff_bytes"] == 0 and acc["mask_mismatch"] == 0 and acc["ndistinct_mismatch"] == 0
                      and not missing)
        probs_ok = d.mean() < tol_mean and d.max() < tol_max and dc.mean() < tol_mean and r > 0.99999
        good = bool(paired and unchanged and structural and probs_ok)
        ok &= good
        cos = np.concatenate(acc["tok_cos"]) if acc["tok_cos"] else np.array([np.nan])
        row = {"fold": k, "n": len(pick), "paired": paired, "preds_auc": auc_file, "holdout": m["holdout"],
               "preds_unchanged": unchanged, "missing_3d": missing,
               "manifest_series": acc["series"], "manifest_mismatch": acc["manifest_mismatch"][:10],
               "manifest_float_max_rel_vs_loaded_by_training": acc["loaded_float_max_rel"],
               "frame_mismatch": acc["frame_mismatch"][:10],
               "pixels_differing": acc["pixel_diff"], "pixels_compared": acc["pixel_total"],
               "c2d_bytes_differing": acc["c2d_diff_bytes"], "c2d_mask_mismatch": acc["mask_mismatch"],
               "n_distinct_mismatch": acc["ndistinct_mismatch"],
               "tokens": {"slices": acc["slices_kept"], "max_abs": acc["tok_absmax"],
                          "mean_abs": acc["tok_abssum"] / max(acc["tok_n"], 1),
                          "rel_l2": float(np.sqrt(acc["tok_d2"] / max(acc["tok_r2"], 1e-12))),
                          "cos_min": float(np.nanmin(cos)), "cos_median": float(np.nanmedian(cos))},
               "probs_runtime": {"mean_abs": float(d.mean()), "max_abs": float(d.max()), "pearson": r},
               "probs_cached_tokens_control": {"mean_abs": float(dc.mean()), "max_abs": float(dc.max()), "pearson": rc},
               "thresholds": {"mean": tol_mean, "max": tol_max, "pearson": 0.99999},
               "timing": {"header_probe_s": round(t_hdr, 1), "run_s": round(t_run, 1),
                          **{kk: round(v, 4) for kk, v in timing.items()}},
               "gpu_peak_reserved_mib": gpu_peak, "pass": good}
        print(json.dumps(row, indent=1), flush=True)
        report["folds"].append(row)

        if args.timing_series:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            recs = [(s, name, plane, slot_map[s][name]) for s in pick for name, plane, _, _ in bconfig.SLOTS
                    if name in slot_map[s]][:args.timing_series]
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
                pool.submit(I.triplet_index, 1, False).result()           # spawn + imports outside the timing
                t2d = sum(pool.map(decode_2d_job, [(rec.to_dict(), 24, 336) for _, _, _, rec in recs]))
                t3d = sum(r["sec"] for r in pool.map(I.decode_series, [
                    (s, name, str(rec["dir"]), list(rec["files"]), float(rec["px"]), plane, lat_map.get(s) or "",
                     sysm.expect) for s, name, plane, rec in recs]))
            n_sl = sum(len(rec["files"]) for _, _, _, rec in recs)
            report["decode_timing"] = {"series": len(recs), "slices": n_sl, "cpu_s_2d": round(t2d, 2),
                                       "cpu_s_3d": round(t3d, 2), "ratio_3d_over_2d": round(t3d / t2d, 3),
                                       "note": "single worker, warm page cache (the parity run read these files)"}
            print(f"decode timing: {report['decode_timing']}", flush=True)
        sysm.close()

    report["pass"] = bool(ok)
    out = args.pkg.parent / f"verify_{system}_{args.device}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\n{'PASS' if ok else 'FAIL'}: {system} packaged 3D path vs scored predictions ({args.device})  -> {out}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
