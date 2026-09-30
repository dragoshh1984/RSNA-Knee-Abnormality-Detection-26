"""addax (i) (NEXT_STEPS_3d_lift.md §10): reslice every series into its NEAREST canonical plane of the study frame, then
re-encode with the unchanged frozen DINOv2-B + PCA-128, so a token of a point describes a cut parallel to the canonical
grid (removes the obliquity residual, median ~8°, with little through-plane blur). Small check on the §10 reference
studies before any full cache rebuild.

Reslice, per series (frame = `lift.study_frame` on the ORIGINAL manifest, never recomputed from resliced geometry):
  new normal   the canonical axis (U, V or W) most aligned with the series normal, sign-matched
  in-plane     the remaining two canonical axes, assigned to the original row / column directions by best alignment and
               sign-matched (the image is never flipped or transposed), normal' = row' x col'
  slices       same count, same in-plane spacing and matrix; resliced slice k passes through original slice k's pixel
               centre, so the manifest's crop (r0, c0, h, w), offsets and slice counts stay valid for `token_coords`
  pixels       trilinear `scipy.ndimage.map_coordinates` (order 1, nearest-edge padding = `lift`'s border convention) on
               the float volume from `geometry.load_series_volume`, then EXACTLY the S2 pipeline: the series' original
               1st/99th-percentile window (stats.npy lo_v/hi_v), 130 mm centre crop, bilinear resize to 336, uint8,
               right-knee coronal/axial horizontal flip
  guard        new slice positions must increase along normal'; otherwise the series keeps its original tokens
Encode: the S3 encoder (`scripts/lift3d_dump_tokens.py` Encoder + triplet rule), PCA-128 from the existing cache.

Outputs (--out, default cache/lift3d_tokens_addax_i_pca128):
  tokens.f16 (sparse, full S3 layout, only resliced series written), meta.json, done.npy,
  geometry_override.npz (for `lift3d_slot_agreement.py --geometry-override`), reslice_log.csv (obliquity, timing),
  timing.json (CPU reslice s/slice, GPU img/s, full-cache disk/time estimate)
Then:
  uv run python scripts/lift3d_slot_agreement.py --select reference --tokens cache/lift3d_tokens_addax_i_pca128 \
      --geometry-override cache/lift3d_tokens_addax_i_pca128/geometry_override.npz --out outputs/lift3d/slot_agreement_addax_i.json
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d.geometry import load_series_volume  # noqa: E402
from lift3d.lift import SLOT_NAMES, study_frame  # noqa: E402

MANIFEST = PROJECT / "cache" / "lift3d_manifest"
PCA_CACHE = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
SLICES = PROJECT / "cache" / "lift3d_slices_336"
IMG, CROP_MM = 336, 130.0
EXAMPLES = ["1.2.826.0.1.3680043.8.498.10009639203170750274174707434356622764",
            "1.2.826.0.1.3680043.8.498.10081117556977868957150377234052259018",
            "1.2.826.0.1.3680043.8.498.10170898615867673028696505248839028269"]

_W: dict = {}


def reference_studies(man: M.Manifest) -> list[str]:
    ok = man.series[man.series["geom_ok"].astype(bool)]
    counts = ok.groupby("study")["slot"].nunique()
    six = sorted(counts[counts == len(SLOT_NAMES)].index)
    random.seed(0)
    return EXAMPLES + random.sample(six, 37)


def canonical_axes_for(geom, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """-> (row_dir', col_dir', obliquity deg, index of the canonical axis used as normal)."""
    d = axes @ geom.normal
    ax = int(np.argmax(np.abs(d)))
    rest = [j for j in range(3) if j != ax]
    jr = max(rest, key=lambda j: abs(axes[j] @ geom.row_dir))
    jc = [j for j in rest if j != jr][0]
    r = np.sign(axes[jr] @ geom.row_dir) * axes[jr]
    c = np.sign(axes[jc] @ geom.col_dir) * axes[jc]
    theta = float(np.degrees(np.arccos(min(1.0, abs(d[ax])))))
    return r, c, theta, ax


def _init() -> None:
    import torch
    torch.set_num_threads(1)
    _W["man"] = M.load(MANIFEST)
    _W["stats"] = np.load(SLICES / "stats.npy")


def reslice_series(job: tuple[int, list[list[float]]]) -> dict:
    """Pool entry: series_idx + frame axes -> resliced uint8 [S, 336, 336] + geometry, or a skip reason."""
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import map_coordinates
    series_idx, axes = job
    axes = np.asarray(axes, float)
    man = _W["man"]
    row = man.series.set_index("series_idx").loc[series_idx]
    t0 = time.time()
    geom = man.geometry(int(series_idx))
    r, c, theta, ax = canonical_axes_for(geom, axes)
    R, C = geom.shape_rc
    dr, dc = geom.spacing_rc
    S = geom.n_slices
    centres = geom.positions + ((C - 1) / 2) * dc * geom.row_dir + ((R - 1) / 2) * dr * geom.col_dir
    normal = np.cross(r, c)
    # Resliced slices must share ONE in-plane origin and differ only along the new normal: `patient_to_index` assumes
    # that (the manifest enforces <= 0.5 mm in-plane drift). Original centres step along the OLD normal, which has an
    # in-plane component in the new frame, so anchor at the middle slice and keep only the through-plane step.
    # (Bug fixed 2026-09-14: the first version used each original centre directly -> in-plane misplacement growing with
    # slice index, measured corr 0.38-0.61 between original and resliced intensity at the same 3D points.)
    c_mid = centres[S // 2]
    new_pos = (c_mid + ((centres - c_mid) @ normal)[:, None] * normal
               - ((C - 1) / 2) * dc * r - ((R - 1) / 2) * dr * c)
    k_new = new_pos @ normal
    base = {"series_idx": int(series_idx), "theta_deg": theta, "axis": ax, "n_slices": S}
    if S > 1 and not np.all(np.diff(k_new) > 0):
        return {**base, "skip": "positions not increasing along the new normal"}
    try:
        vol = load_series_volume(geom, n_threads=2)                                  # [S, R, C] float32
    except Exception as exc:                                                         # decode failure: keep original
        return {**base, "skip": f"decode: {type(exc).__name__}: {exc}"[:200]}
    if vol.shape[1:] != (R, C):
        return {**base, "skip": f"shape {vol.shape} vs {(S, R, C)}"}
    rr, cc = np.meshgrid(np.arange(R, dtype=float), np.arange(C, dtype=float), indexing="ij")
    out_f = np.empty((S, R, C), np.float32)
    for k in range(S):
        P = new_pos[k] + cc[..., None] * dc * r + rr[..., None] * dr * c                 # [R, C, 3]
        idx = geom.patient_to_index(P)                                                  # (s, row, col)
        out_f[k] = map_coordinates(vol, np.moveaxis(idx, -1, 0), order=1, mode="nearest")
    lo_v, hi_v = float(_W["stats"][int(series_idx), 1]), float(_W["stats"][int(series_idx), 2])
    px = float(row["px"])
    sl_r = sl_c = slice(None)
    if px and np.isfinite(px) and px > 0:
        want = int(round(CROP_MM / px))
        if 16 < want < min(R, C):
            cy, cx, half = R // 2, C // 2, want // 2
            sl_r, sl_c = slice(max(0, cy - half), cy + half), slice(max(0, cx - half), cx + half)
    vol_c = np.clip((out_f[:, sl_r, sl_c] - lo_v) / max(hi_v - lo_v, 1e-6), 0, 1)
    t = F.interpolate(torch.from_numpy(np.ascontiguousarray(vol_c)).unsqueeze(0), size=(IMG, IMG), mode="bilinear",
                      align_corners=False)
    u8 = (t.squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
    if row["side"] == "R" and row["plane"] in ("Coronal", "Axial"):
        u8 = np.ascontiguousarray(u8[:, :, ::-1])
    gaps = np.diff(k_new)
    return {**base, "u8": u8, "row_dir": r, "col_dir": c, "positions": new_pos,
            "slice_gap": float(np.median(gaps)) if len(gaps) else float(geom.slice_gap),
            "offset": int(row["offset"]), "side": row["side"], "plane": row["plane"],
            "seconds": time.time() - t0}


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("cache/lift3d_tokens_addax_i_pca128"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit-studies", type=int, default=0)
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    out = PROJECT / a.out if not a.out.is_absolute() else a.out
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("dump_tokens", PROJECT / "scripts" / "lift3d_dump_tokens.py")
    dt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dt)

    man = M.load(MANIFEST)
    meta0 = json.loads((PCA_CACHE / "meta.json").read_text())
    shape = tuple(meta0["shape"])
    pca = np.load(PCA_CACHE / "pca.npz")
    mu = torch.from_numpy(pca["mean"]).cuda()
    W = torch.from_numpy(pca["components"][:shape[-1]]).cuda()
    tok = np.memmap(out / "tokens.f16", dtype=np.float16, mode="r+" if (out / "tokens.f16").exists() else "w+", shape=shape)
    studies = reference_studies(man)
    if a.limit_studies:
        studies = studies[:a.limit_studies]
    jobs = []
    for u in studies:
        series, frame, _ = study_frame(man, u)
        for ss in series.values():
            jobs.append((int(ss.series_idx), frame.axes.tolist()))
    enc = dt.Encoder(torch.device("cuda"))
    log_rows, over, pos_all = [], {"series_idx": [], "row_dir": [], "col_dir": [], "n_slices": [], "pos_offset": [],
                                   "slice_gap": []}, []
    done = np.zeros(len(man.series), bool)
    t0, cpu_sec, n_slices, gpu_sec = time.time(), 0.0, 0, 0.0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for res in ex.map(reslice_series, jobs, chunksize=1):
            if "skip" in res:
                log_rows.append({k: v for k, v in res.items()})
                continue
            u8, S = res.pop("u8"), res["n_slices"]
            tri = u8[dt.triplet_index(S, res["side"] == "R" and res["plane"] == "Sagittal")]       # [S, 3, 336, 336]
            tg = time.time()
            z_all = []
            for b0 in range(0, S, a.batch):
                x = torch.from_numpy(np.ascontiguousarray(tri[b0:b0 + a.batch])).cuda()
                with torch.no_grad():
                    tk = enc(x)                                                            # [B, 576, 768] float32
                    z = ((tk - mu) @ W.T).half().reshape(-1, 24, 24, shape[-1])
                z_all.append(z.cpu().numpy())
            torch.cuda.synchronize()
            gpu_sec += time.time() - tg
            tok[res["offset"]:res["offset"] + S] = np.concatenate(z_all)
            done[res["series_idx"]] = True
            cpu_sec += res["seconds"]
            n_slices += S
            over["series_idx"].append(res["series_idx"]); over["row_dir"].append(res["row_dir"])
            over["col_dir"].append(res["col_dir"]); over["n_slices"].append(S)
            over["pos_offset"].append(sum(len(p) for p in pos_all)); over["slice_gap"].append(res["slice_gap"])
            pos_all.append(res["positions"])
            log_rows.append({k: v for k, v in res.items() if k not in ("row_dir", "col_dir", "positions")})
    tok.flush()
    np.savez(out / "geometry_override.npz", series_idx=np.array(over["series_idx"]), row_dir=np.array(over["row_dir"]),
             col_dir=np.array(over["col_dir"]), n_slices=np.array(over["n_slices"]), pos_offset=np.array(over["pos_offset"]),
             positions=np.concatenate(pos_all), slice_gap=np.array(over["slice_gap"]))
    np.save(out / "done.npy", done)
    lg = pd.DataFrame(log_rows)
    lg.to_csv(out / "reslice_log.csv", index=False)
    (out / "meta.json").write_text(json.dumps({**meta0, "addax": "variant (i): nearest canonical plane reslice",
                                               "studies": len(studies), "series_resliced": int(done.sum()),
                                               "note": "sparse file: only resliced series are written"}, indent=1))
    s_per_slice = cpu_sec / max(n_slices, 1)
    img_s = n_slices / max(gpu_sec, 1e-6)
    total = int(shape[0])
    est = {"slices_done": n_slices, "series_done": int(done.sum()), "series_skipped": int(lg["skip"].notna().sum()) if "skip" in lg else 0,
           "cpu_reslice_s_per_slice_single_process": s_per_slice, "gpu_encode_img_per_s": img_s,
           "wall_s": time.time() - t0,
           "full_cache_estimate": {"slices": total,
                                   "cpu_reslice_hours_12_processes": total * s_per_slice / 12 / 3600,
                                   "gpu_encode_hours": total / img_s / 3600,
                                   "tokens_disk_gb_pca128_f16": total * 24 * 24 * shape[-1] * 2 / 1e9,
                                   "optional_slice_cache_disk_gb": total * IMG * IMG / 1e9},
           "obliquity_deg": {"median": float(lg["theta_deg"].median()), "q90": float(lg["theta_deg"].quantile(0.9)),
                             "max": float(lg["theta_deg"].max())}}
    (out / "timing.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1))


if __name__ == "__main__":
    main()
