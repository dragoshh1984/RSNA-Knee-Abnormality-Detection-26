"""babirusa step 1: dump wmil-mlp-cv5's per-patch 12-label logits on EVERY slice, fold-k model on fold-k val studies only.

Why val-only: the fold-k model saw fold-k's training studies (train AUC ~0.95), so its maps there are in-sample. For the
training-free Gate #0 each study's maps must come from the model that never trained on it; with fold-k model -> fold-k
validation studies, the union over k covers every study exactly once, out of fold.

Model path (no re-implementation): `infer_v2.build_member` + `StudyNetV2.forward(imgs, present, meta, return_aux=True)`
with ONE series present, its slices fed as triplets in chunks. `aux["window_logits"]` (1, K*576, 12) holds the per-patch
logits before top-k / max pooling. Chunking is exact because this checkpoint has no depth module and no z-smoothing
(`window_depth`/`window_zsmooth` unset): a slice's logits depend only on its own triplet, its slot embedding and its
series' meta. fp32 throughout (the trainer's eval disables autocast: fp16 gave non-finite logits).

Inputs per slice: the S2 slice cache `cache/lift3d_slices_336/slices.u8` (DICOM order, bit-identical to the 2D cache
pixels, right-knee cor/ax already flipped), triplet (k-1, k, k+1) edge-replicated, channel order reversed for right-knee
sagittal (the token-dump convention, plan §3.3). Meta: `normalise_meta(slot_meta, mask)` over the 2D cache, the exact
training normalisation. Slot index: the 2D-cache / lift3d slot order (identical).

Output per fold, `cache/lift3d_babirusa_logits/fold{k}/`:
  logits.f16   memmap [rows, 24, 24, 12] float16, rows = all slices of the fold's val geom_ok series, in series order
  series.csv   series_idx, study, slot, slot_idx, side, plane, n_slices, row_offset
  done.npy     bool per series (resume)
  meta.json    checkpoint, cfg, recorded holdout, shapes, timing, eval-path check

Eval-path check (per fold, `--check-studies` random val studies):
  (a) model k6 from the 2D cache (`load_triplets`, exactly the recorded eval path) vs the recorded fold preds_val: must
      match (max |dp| small) - proves checkpoint + meta + slot mapping.
  (b) k6 rebuilt from the DUMPED logits at the DICOM slices of the 2D triplet centres (2D-cache index -> DICOM via the
      band list) vs (a): quantifies the DICOM-adjacent-triplet approximation of the every-slice dump (2D triplets are
      DICOM-adjacent in ~98 % of cases).

Usage:
  uv run python scripts/lift3d_babirusa_dump.py --folds 0,1,2,3,4
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from dualstage.window_mil import max_over_series, topk_prob_pool  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES  # noqa: E402
from lift3d.window_coords import cache_to_dicom, triplet_cache_indices  # noqa: E402

CACHE2D = PROJECT / "cache" / "dualstage_24sl_336px"
SLICES = PROJECT / "cache" / "lift3d_slices_336"
MANIFEST = PROJECT / "cache" / "lift3d_manifest"
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def wait_for_headroom(limit: int) -> None:
    waited = 0
    while (used := gpu_used_mib()) > limit:
        if waited % 300 == 0:
            log(f"  GPU card at {used} MiB > {limit} MiB: waiting")
        time.sleep(15)
        waited += 15


def triplet_index(n: int, reverse: bool) -> np.ndarray:
    """[n, 3] slice indices per centre k: (k-1, k, k+1) edge-replicated, channel order reversed for R sagittal."""
    k = np.arange(n)
    idx = np.stack([np.clip(k - 1, 0, n - 1), k, np.clip(k + 1, 0, n - 1)], 1)
    return idx[:, ::-1].copy() if reverse else idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("models/wmil-mlp-cv5"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--chunk", type=int, default=48, help="slices per forward")
    ap.add_argument("--out", type=Path, default=Path("cache/lift3d_babirusa_logits"))
    ap.add_argument("--check-studies", type=int, default=40)
    ap.add_argument("--limit-studies", type=int, default=0,
                    help="smoke: only every series of the first N val studies per fold (eval-path check restricted to them)")
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    a = ap.parse_args()

    run = PROJECT / a.run
    fs = json.loads((run / "scores_folds.json").read_text())
    recorded = {int(d["fold"]): d["best_holdout"] for d in fs["per_fold_detail"]}
    v = fs.get("variant") or {}
    if v.get("window_depth") or v.get("window_zsmooth"):
        raise SystemExit("checkpoint uses window_depth / window_zsmooth: per-slice chunking would not be exact")
    cfg = {"backbone": v["backbone"], "img": 336, "meta": bool(v["meta"]),
           "window_mil": True, "window_head": v["window_head"], "window_topk": int(v["window_topk"])}

    uids2d, C2d, M2d = cache_memmap.load(str(CACHE2D))
    row2d = {u: i for i, u in enumerate(uids2d)}
    ND = np.load(CACHE2D / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE2D / "slot_meta.npy"), M2d)
    man = M.load(MANIFEST)
    smeta = json.loads((SLICES / "meta.json").read_text())
    pix = np.memmap(SLICES / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(smeta["shape"]))
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fold_of = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    dev = torch.device("cuda")
    out_root = PROJECT / a.out if not a.out.is_absolute() else a.out
    out_root.mkdir(parents=True, exist_ok=True)

    for f in [int(x) for x in a.folds.split(",")]:
        fdir = out_root / f"fold{f}"
        if (fdir / "meta.json").is_file() and not a.limit_studies:
            log(f"fold {f}: meta.json exists (complete) - skipped")
            continue
        fdir.mkdir(exist_ok=True)
        ser = man.series[(man.series["geom_ok"].astype(bool)) & (man.series["study"].map(fold_of) == f)].copy()
        ser = ser.sort_values("series_idx")
        if a.limit_studies:
            keep_studies = sorted(set(ser["study"]))[:a.limit_studies]
            ser = ser[ser["study"].isin(keep_studies)]
        ser["row_offset"] = np.concatenate([[0], np.cumsum(ser["n_slices"].to_numpy())[:-1]]).astype(np.int64)
        rows = int(ser["n_slices"].sum())
        cols = ["series_idx", "study", "slot", "slot_idx", "side", "plane", "n_slices", "row_offset"]
        if (fdir / "series.csv").is_file():
            prev = pd.read_csv(fdir / "series.csv")
            if len(prev) != len(ser) or (prev["series_idx"].to_numpy() != ser["series_idx"].to_numpy()).any():
                raise SystemExit(f"fold {f}: existing series.csv does not match this selection - refusing to resume")
        ser[cols].to_csv(fdir / "series.csv", index=False)
        mode = "r+" if (fdir / "logits.f16").is_file() else "w+"
        mm = np.memmap(fdir / "logits.f16", dtype=np.float16, mode=mode, shape=(rows, 24, 24, 12))
        done = np.load(fdir / "done.npy") if (fdir / "done.npy").is_file() else np.zeros(len(ser), bool)
        log(f"fold {f}: {len(ser)} val series, {rows} slices ({rows * 24 * 24 * 12 * 2 / 2**30:.2f} GiB), "
            f"{int(done.sum())} series already done; checkpoint {run / f'fold{f}' / 'best.pt'}")
        model = infer_v2.build_member(run / f"fold{f}" / "best.pt", cfg, dev)
        t0, n_img, last_sync = time.time(), 0, time.time()
        with torch.no_grad():
            for si, r in enumerate(ser.itertuples(index=False)):
                if done[si]:
                    continue
                k = SLOT_NAMES.index(r.slot)
                i2 = row2d[r.study]
                present = torch.zeros((1, 6), dtype=torch.bool, device=dev)
                present[0, k] = True
                meta = torch.from_numpy(META[i2:i2 + 1]).to(dev)
                n = int(r.n_slices)
                vol = np.asarray(pix[int(r.offset):int(r.offset) + n])
                tri = vol[triplet_index(n, r.side == "R" and r.plane == "Sagittal")]      # [n, 3, 336, 336]
                for c0 in range(0, n, a.chunk):
                    if n_img % 2000 < a.chunk:
                        wait_for_headroom(a.gpu_limit_mib)
                    x = tri[c0:c0 + a.chunk]
                    imgs = torch.zeros((1, 6, len(x), 3, 336, 336), dtype=torch.uint8, device=dev)
                    imgs[0, k] = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
                    _, aux = model(imgs, present, meta, return_aux=True)
                    wl = aux["window_logits"].float()                                     # (1, K*576, 12)
                    if not torch.isfinite(wl).all():
                        raise RuntimeError(f"non-finite window logits: series {r.series_idx} chunk {c0}")
                    mm[int(r.row_offset) + c0:int(r.row_offset) + c0 + len(x)] = \
                        wl.reshape(len(x), 24, 24, 12).half().cpu().numpy()
                    n_img += len(x)
                done[si] = True
                if time.time() - last_sync > 60:
                    mm.flush()
                    np.save(fdir / "done.npy", done)
                    last_sync = time.time()
                    el = time.time() - t0
                    left = rows - int(ser["n_slices"].to_numpy()[done].sum())
                    log(f"  fold {f}: {int(done.sum())}/{len(ser)} series, {n_img} slices this run, "
                        f"{n_img / el:.0f} img/s, ETA {left / max(n_img / el, 1e-6) / 60:.1f} min")
        mm.flush()
        np.save(fdir / "done.npy", done)
        dump_sec = time.time() - t0
        log(f"fold {f}: dump done in {dump_sec:.0f} s ({n_img / max(dump_sec, 1e-6):.0f} img/s)")

        # ---------------- eval-path check
        check = {}
        if a.check_studies:
            rng = np.random.default_rng(f)
            vstud = sorted(set(ser["study"]))
            pick = [vstud[i] for i in rng.choice(len(vstud), min(a.check_studies, len(vstud)), replace=False)]
            rec = pd.read_csv(run / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
            sel = np.array([row2d[u] for u in pick])
            present = torch.from_numpy(M2d[sel] > 0.5).to(dev)
            meta = torch.from_numpy(META[sel]).to(dev)
            model_k6 = np.zeros((len(sel), 12), np.float32)
            with torch.no_grad():
                for b0 in range(0, len(sel), 4):
                    s_ = sel[b0:b0 + 4]
                    imgs = torch.from_numpy(load_triplets(C2d, ND, s_, 6, False, np.random.default_rng(0))).to(dev)
                    out = model(imgs, present[b0:b0 + 4], meta[b0:b0 + 4])
                    model_k6[b0:b0 + len(s_)] = torch.sigmoid(out.float()).cpu().numpy()
            rec_p = rec.loc[pick, [f"pred__{t}" for t in TARGETS]].to_numpy()
            by_series = {(rr.study, rr.slot): rr for rr in ser.itertuples(index=False)}
            dump_k6 = np.zeros((len(sel), 12), np.float32)
            for bi, u in enumerate(pick):
                probs, pres = torch.zeros((1, 6, 12)), torch.zeros((1, 6), dtype=torch.bool)
                for k, slot in enumerate(SLOT_NAMES):
                    rr = by_series.get((u, slot))
                    if rr is None or M2d[row2d[u], k] < 0.5:
                        continue
                    band = man.band_idx[int(rr.series_idx)]
                    d_of = cache_to_dicom(band, rr.side if rr.side in ("L", "R") else None, str(rr.plane))
                    centres = triplet_cache_indices(int(ND[row2d[u], k]), 6)[:, 1]
                    d = np.clip(d_of[centres], 0, int(rr.n_slices) - 1)
                    wl = torch.from_numpy(np.asarray(mm[int(rr.row_offset) + d], dtype=np.float32)).reshape(1, -1, 12)
                    probs[0, k] = topk_prob_pool(wl, int(cfg["window_topk"]))[0]
                    pres[0, k] = True
                if pres.any():
                    dump_k6[bi] = torch.sigmoid(max_over_series(probs, pres))[0].numpy()
            from scipy.stats import spearmanr
            check = {"n_studies": len(pick),
                     "model_k6_vs_recorded_max_abs": float(np.abs(model_k6 - rec_p).max()),
                     "model_k6_vs_recorded_mean_abs": float(np.abs(model_k6 - rec_p).mean()),
                     "dump_k6_vs_model_k6_mean_abs": float(np.abs(dump_k6 - model_k6).mean()),
                     "dump_k6_vs_model_k6_max_abs": float(np.abs(dump_k6 - model_k6).max()),
                     "dump_k6_vs_model_k6_spearman": float(spearmanr(dump_k6.ravel(), model_k6.ravel()).correlation)}
            log(f"fold {f} eval-path check: " + json.dumps({k_: round(v_, 5) if isinstance(v_, float) else v_
                                                         for k_, v_ in check.items()}))
        (fdir / "meta.json").write_text(json.dumps(
            {"fold": f, "checkpoint": str((run / f"fold{f}" / "best.pt").relative_to(PROJECT)), "cfg": cfg,
             "recorded_holdout": recorded.get(f), "rows": rows, "n_series": len(ser), "shape": [rows, 24, 24, 12],
             "dtype": "float16", "dump_seconds": round(dump_sec), "img_per_s": round(n_img / max(dump_sec, 1e-6), 1),
             "eval_path_check": check, "triplet_rule": "(k-1,k,k+1) edge-replicated, reversed for R sagittal",
             "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        del model, mm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
