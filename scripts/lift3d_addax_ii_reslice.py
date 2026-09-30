"""addax (ii) (NEXT_STEPS_3d_lift.md §10): reslice EVERY series into ALL THREE canonical planes of the study frame (normals
U, V, W), re-encode with the unchanged frozen DINOv2-B + PCA-128, and measure the §10 slot agreement on the common cut.
Small check on the 40 §10 reference studies (the same selection as `lift3d_slot_agreement.py --select reference`).

Design (each choice is deliberate; see the addax (ii) entry in EXPERIMENTS.md for the numbers)
  Common grid       For cut c of a study, ONE pixel grid is shared by all six slots: the addax (i) nearest-plane grid of
                    the study's highest-priority series whose nearest canonical normal is c (SLOT_PRIORITY order, so
                    SAG_FLUID_FS / COR_FLUID_FS / AX_FLUID_FS). Every slot's c-cut is therefore sampled at the SAME planes,
                    in-plane origin, orientation, spacing and 130 mm crop window, i.e. tokens at a voxel describe the
                    same patch in the same context window, which is what the same-plane §10 rows (identically planned
                    series) enjoy. A study with no usable series of plane c falls back to a fixed-convention grid centred
                    on the frame centre (never needed on the 40 reference studies; used only by the full-cache count).
  Orientation       row / column directions of the grid = (i)'s sign-matched canonical axes of the grid-defining series.
                    Measured on the 40 studies: every series of a plane has the same convention (sagittal row +V col -W,
                    coronal row +U col -W, axial row +U col +V), so the image never gets flipped or transposed relative
                    to the native series of that plane.
  In-plane spacing  the grid-defining series' native PixelSpacing (dr, dc) over its S2 130 mm centre crop (manifest
                    crop_params); other slots are sampled at that spacing (trilinear across their slice gap). The final
                    image is the 130 mm crop resized to 336 px for every slot, so the mm scale per token equals S2's.
  Planes            the grid-defining series keeps EXACTLY its (i) slices (count, positions): its native cut reproduces
                    addax (i) bit for bit (checked with --check-i). For every other slot the lattice of the defining
                    series' planes is extended at its median gap, and the slot keeps the planes that intersect its own
                    crop-box support along the cut normal (slices at s in [-0.5, S-0.5], the lift's mask bound), capped
                    at +-80 mm from the frame centre (the 32^3 grid spans +-72 mm; 8 mm margin for training jitter).
  Pixels            trilinear `map_coordinates` (order 1, nearest-edge padding as in (i)) on the float volume from
                    `geometry.load_series_volume`. For every entry except the grid-defining series' own cut, pixels
                    outside the series' full image support (s, row or col beyond half a pixel/slice) are set to the
                    window low value (black) instead of edge-smeared: a cut across a sagittal slab shows black bands
                    where the slab ends, not the last slice smeared. Then exactly S2: the series' own 1st/99th
                    percentile window (stats.npy lo_v / hi_v), clip, bilinear resize to 336, uint8.
  Right knees       by CUT plane (the S2 rule applied to the cut, not the acquisition): coronal / axial cuts are
                    horizontally flipped (row axis is +U, so this is the left-right mirror), sagittal cuts use the
                    reversed triplet (k+1, k, k-1). The lift is given the cut plane so `token_coords` un-flips alike.
  Guard             the grid-defining series must pass (i)'s guard (projected positions strictly increasing), else the
                    next same-plane slot defines the grid, else the fallback grid. Every entry's planes are asserted
                    strictly increasing along the cut normal; an entry with no intersecting plane is skipped and logged.
  Encode            the S3 encoder and triplet rule (`scripts/lift3d_dump_tokens.py`), PCA-128 from the existing cache.

Validation (logged per entry in reslice_log.csv)
  place_on_*        the original and the resliced FLOAT volumes sampled at the same random 3D points ON the cut planes
                    (pure geometry test: only in-plane double interpolation) -> corr, mean |diff| / mean
  place_off_*       the same with points anywhere between cut planes (adds the through-cut resampling loss)
  lift_pixel_* / lift_cell_*
                    lifted intensity (S2 original vs resliced uint8, same canonical 32^3 grid) at pixel scale and at
                    token-cell scale (14 px average), with an 18 mm roll control

Stages
  reslice  plan + reslice + encode the reference studies -> --out cache (tokens.f16 compact, entry index in
           geometry.npz, meta.json, reslice_log.csv, timing.json with the full-cache estimate)
  agree    §10 statistics on the common cut, per cut, per pair kind, native vs resliced, within-slot stripe cost,
           with the original tokens on the same voxels as a paired control -> --agree-out JSON
  count    geometry-only plan of all studies (the full-cache slice count; also run at the end of `reslice`)

Usage
  RSNA_KNEE_MAX_THREADS=12 PYTHONPATH=src nice -n 10 uv run python scripts/lift3d_addax_ii_reslice.py --stage reslice \
      --limit-studies 2 --check-i --out <scratch>/addax_ii_smoke
  RSNA_KNEE_MAX_THREADS=12 PYTHONPATH=src nice -n 10 uv run python scripts/lift3d_addax_ii_reslice.py --stage all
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
import dataclasses  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d.geometry import load_series_volume  # noqa: E402
from lift3d.lift import IMG, SLOT_NAMES, SLOT_PRIORITY, SlotSeries, lift_study, study_frame  # noqa: E402

MANIFEST = PROJECT / "cache" / "lift3d_manifest"
PCA_CACHE = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
SLICES = PROJECT / "cache" / "lift3d_slices_336"
ADDAX_I = PROJECT / "cache" / "lift3d_tokens_addax_i_pca128"
REFERENCE_JSON = PROJECT / "outputs" / "lift3d" / "slot_agreement_reference.json"
CUT_PLANES = ("Sagittal", "Coronal", "Axial")              # cut index = canonical normal axis (U, V, W)
PLANE_OF_SLOT = {"SAG": 0, "COR": 1, "AX": 2}
# fallback-grid convention per cut: (row axis, sign, column axis, sign) in (U, V, W); the measured native conventions
FIXED_CONVENTION = {0: (1, 1.0, 2, -1.0), 1: (0, 1.0, 2, -1.0), 2: (0, 1.0, 1, 1.0)}
CUT_HALF_EXTENT_MM = 80.0
PLACEMENT_POINTS = 20000
STATUS = {2: "native-native", 1: "native-resliced", 0: "resliced-resliced"}


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AD = _load_script("addax_i_reslice", PROJECT / "scripts" / "lift3d_addax_reslice.py")   # (i): axes rule, studies
_W: dict = {}


# ----------------------------------------------------------------------------------------------------------- planning
def addax_i_grid(ss: SlotSeries, px: float, axes: np.ndarray) -> dict:
    """The addax (i) nearest-plane reslice grid of one series, with exactly the formulas of `AD.reslice_series`."""
    geom = ss.geom
    r, c, theta, ax = AD.canonical_axes_for(geom, axes)
    R, C = geom.shape_rc
    dr, dc = geom.spacing_rc
    S = geom.n_slices
    centres = geom.positions + ((C - 1) / 2) * dc * geom.row_dir + ((R - 1) / 2) * dr * geom.col_dir
    normal = np.cross(r, c)
    c_mid = centres[S // 2]
    new_pos = (c_mid + ((centres - c_mid) @ normal)[:, None] * normal
               - ((C - 1) / 2) * dc * r - ((R - 1) / 2) * dr * c)
    k_new = new_pos @ normal
    _, _, r0, c0, h, w = M.crop_params(px, R, C)
    return {"r": r, "c": c, "n": normal, "theta": theta, "ax": ax, "positions": new_pos, "k": k_new,
            "ok": bool(S == 1 or np.all(np.diff(k_new) > 0)), "spacing": (dr, dc), "shape": (R, C),
            "crop": (r0, c0, h, w), "gap": float(np.median(np.diff(k_new))) if S > 1 else float(geom.slice_gap),
            "source": ss.slot}


def fallback_grid(frame, cut: int, series: dict[str, SlotSeries], gap: float) -> dict:
    ri, rs, ci, cs = FIXED_CONVENTION[cut]
    r, c = rs * frame.axes[ri], cs * frame.axes[ci]
    n = np.cross(r, c)
    p = float(np.median([s.geom.spacing_rc[0] for s in series.values()]))
    H = 2 * (int(round(AD.CROP_MM / p)) // 2)
    fc = float(frame.centre @ n)
    m = int(np.ceil(CUT_HALF_EXTENT_MM / gap))
    ks = fc + gap * np.arange(-m, m + 1)
    origin = frame.centre - ((H - 1) / 2) * p * r - ((H - 1) / 2) * p * c
    pos = origin[None] + (ks - fc)[:, None] * n
    return {"r": r, "c": c, "n": n, "theta": 0.0, "ax": cut, "positions": pos, "k": pos @ n, "ok": True,
            "spacing": (p, p), "shape": (H, H), "crop": (0, 0, H, H), "gap": gap, "source": "fallback"}


def support_range(ss: SlotSeries, n: np.ndarray) -> tuple[float, float]:
    """Extent along `n` of the series' crop box at the lift's mask bounds (s in [-0.5, S-0.5], half-pixel margins)."""
    g = ss.geom
    dr, dc = g.spacing_rc
    k = g.slice_k
    proj = []
    for kv in (k[0] - 0.5 * g.slice_gap, k[-1] + 0.5 * g.slice_gap):
        base = g.positions[0] + (kv - k[0]) * g.normal
        for rw in (ss.r0 - 0.5, ss.r0 + ss.h - 0.5):
            for cl in (ss.c0 - 0.5, ss.c0 + ss.w - 0.5):
                proj.append(float((base + cl * dc * g.row_dir + rw * dr * g.col_dir) @ n))
    return min(proj), max(proj)


def plan_study(man: M.Manifest, uid: str, gap_fallback: dict[int, float]) -> tuple[list[dict], list[dict], object]:
    """Geometry-only plan of one study: -> (entries, skips, frame). One entry per (series, cut)."""
    series, frame, _ = study_frame(man, uid)
    px = man.series["px"].to_numpy()
    own = {k: addax_i_grid(ss, float(px[ss.series_idx]), frame.axes) for k, ss in series.items()}
    grids = {}
    for cut in range(3):
        src = next((k for k in SLOT_PRIORITY if k in own and own[k]["ax"] == cut and own[k]["ok"]), None)
        grids[cut] = own[src] if src else fallback_grid(frame, cut, series, gap_fallback[cut])
    entries, skips = [], []
    for slot, ss in series.items():
        for cut in range(3):
            G = grids[cut]
            base = {"study": uid, "series_idx": int(ss.series_idx), "slot": slot, "cut": cut,
                    "native": own[slot]["ax"] == cut, "grid_def": G["source"] == slot, "grid_source": G["source"],
                    "theta_deg": own[slot]["theta"], "side": ss.side, "row_dir": G["r"], "col_dir": G["c"],
                    "spacing": G["spacing"], "shape": G["shape"], "crop": G["crop"], "slice_gap": G["gap"]}
            if G["source"] == slot:
                pos = G["positions"]
            else:
                n, kr, gap = G["n"], G["k"], G["gap"]
                kmin, kmax = support_range(ss, n)
                fc = float(frame.centre @ n)
                lo, hi = max(kmin - gap / 2, fc - CUT_HALF_EXTENT_MM), min(kmax + gap / 2, fc + CUT_HALF_EXTENT_MM)
                m_lo = int(np.ceil((kr[0] - lo) / gap)) if lo < kr[0] else 0
                m_hi = int(np.ceil((hi - kr[-1]) / gap)) if hi > kr[-1] else 0
                ks = np.concatenate([kr[0] - gap * np.arange(m_lo, 0, -1), kr, kr[-1] + gap * np.arange(1, m_hi + 1)])
                sel = ks[(ks >= lo) & (ks <= hi)]
                if len(sel) == 0:
                    skips.append({**{k: base[k] for k in ("study", "series_idx", "slot", "cut")},
                                  "skip": "no cut plane intersects the series' support"})
                    continue
                pos = G["positions"][0] + (sel - kr[0])[:, None] * n
            k_e = pos @ np.cross(G["r"], G["c"])
            if len(k_e) > 1 and not np.all(np.diff(k_e) > 0):
                raise AssertionError(f"{uid} {slot} cut {cut}: planes not increasing along the cut normal")
            entries.append({**base, "positions": pos})
    return entries, skips, frame


def gap_fallbacks(man: M.Manifest) -> dict[int, float]:
    ok = man.series[man.series["geom_ok"].astype(bool)]
    return {i: float(ok.loc[ok["plane"] == p, "slice_gap"].median()) for i, p in enumerate(CUT_PLANES)}


def cut_slot_series(ss: SlotSeries, e: dict, offset: int) -> SlotSeries:
    """The SlotSeries the lift sees for one cut entry (geometry, crop and plane of the CUT)."""
    r, c = np.asarray(e["row_dir"], float), np.asarray(e["col_dir"], float)
    pos = np.asarray(e["positions"], float)
    geom = dataclasses.replace(ss.geom, files=tuple(str(i) for i in range(len(pos))), row_dir=r, col_dir=c,
                               normal=np.cross(r, c), positions=pos,
                               spacing_rc=(float(e["spacing"][0]), float(e["spacing"][1])),
                               shape_rc=(int(e["shape"][0]), int(e["shape"][1])), slice_gap=float(e["slice_gap"]))
    r0, c0, h, w = (int(x) for x in e["crop"])
    return dataclasses.replace(ss, geom=geom, plane=CUT_PLANES[int(e["cut"])], r0=r0, c0=c0, h=h, w=w, offset=offset)


# ------------------------------------------------------------------------------------------------------------ worker
def _init() -> None:
    import torch
    torch.set_num_threads(1)
    _W["man"] = M.load(MANIFEST)
    _W["stats"] = np.load(SLICES / "stats.npy")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 500 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def placement_check(vol: np.ndarray, geom, out_f: np.ndarray, blank: np.ndarray | None, e: dict,
                    rng: np.random.Generator) -> dict:
    """Original vs resliced float volume at the same random 3D points (on the cut planes, and anywhere between them)."""
    from scipy.ndimage import map_coordinates
    n_s, h, w = out_f.shape
    r0, c0, _, _ = e["crop"]
    dr, dc = e["spacing"]
    r, c = e["row_dir"], e["col_dir"]
    n = np.cross(r, c)
    k = e["positions"] @ n
    S, (R, C) = geom.n_slices, geom.shape_rc
    out = {}
    for mode in ("on", "off"):
        s = rng.integers(0, n_s, PLACEMENT_POINTS).astype(float) if mode == "on" else rng.uniform(0, n_s - 1, PLACEMENT_POINTS)
        rw, cl = rng.uniform(0, h - 1, PLACEMENT_POINTS), rng.uniform(0, w - 1, PLACEMENT_POINTS)
        P = (e["positions"][0] + (np.interp(s, np.arange(n_s), k) - k[0])[:, None] * n
             + ((cl + c0) * dc)[:, None] * r + ((rw + r0) * dr)[:, None] * c)
        idx = geom.patient_to_index(P)
        keep = ((idx[:, 0] >= 0) & (idx[:, 0] <= S - 1) & (idx[:, 1] >= 0) & (idx[:, 1] <= R - 1)
                & (idx[:, 2] >= 0) & (idx[:, 2] <= C - 1))
        if blank is not None:
            keep &= map_coordinates(blank.astype(np.float32), np.stack([s, rw, cl]), order=1) == 0
        v1 = map_coordinates(vol, idx[keep].T, order=1)
        v2 = map_coordinates(out_f, np.stack([s, rw, cl])[:, keep], order=1)
        out[f"place_{mode}_corr"] = _corr(v1, v2)
        out[f"place_{mode}_reldiff"] = float(np.abs(v1 - v2).mean() / (np.abs(v1).mean() + 1e-6)) if keep.any() else float("nan")
        out[f"place_{mode}_n"] = int(keep.sum())
    return out


def render_series(job: tuple[int, list[dict]]) -> dict:
    """Pool entry: decode one series once, render all its cut entries -> {"entries": [... u8 [S', 336, 336] ...]}."""
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import map_coordinates
    series_idx, entries = job
    man = _W["man"]
    t0 = time.time()
    geom = man.geometry(int(series_idx))
    try:
        vol = load_series_volume(geom, n_threads=2)                                  # [S, R, C] float32
    except Exception as exc:                                                         # decode failure: logged, skipped
        return {"series_idx": series_idx, "skip": f"decode: {type(exc).__name__}: {exc}"[:200]}
    S, (R, C) = geom.n_slices, geom.shape_rc
    if vol.shape[1:] != (R, C):
        return {"series_idx": series_idx, "skip": f"shape {vol.shape} vs {(S, R, C)}"}
    decode_s = time.time() - t0
    lo_v, hi_v = float(_W["stats"][int(series_idx), 1]), float(_W["stats"][int(series_idx), 2])
    rng = np.random.default_rng(int(series_idx))
    results = []
    for e in entries:
        te = time.time()
        r0, c0, h, w = e["crop"]
        dr, dc = e["spacing"]
        r, c = e["row_dir"], e["col_dir"]
        rr, cc = np.meshgrid(np.arange(r0, r0 + h, dtype=float), np.arange(c0, c0 + w, dtype=float), indexing="ij")
        n_s = len(e["positions"])
        out_f = np.empty((n_s, h, w), np.float32)
        blank = None if e["grid_def"] else np.zeros((n_s, h, w), bool)
        for k in range(n_s):
            P = e["positions"][k] + cc[..., None] * dc * r + rr[..., None] * dr * c              # [h, w, 3]
            idx = geom.patient_to_index(P)                                                  # (s, row, col)
            out_f[k] = map_coordinates(vol, np.moveaxis(idx, -1, 0), order=1, mode="nearest")
            if blank is not None:
                b = ((idx[..., 0] < -0.5) | (idx[..., 0] > S - 0.5) | (idx[..., 1] < -0.5) | (idx[..., 1] > R - 0.5)
                     | (idx[..., 2] < -0.5) | (idx[..., 2] > C - 0.5))
                blank[k] = b
                out_f[k][b] = lo_v
        render_s = time.time() - te
        place = placement_check(vol, geom, out_f, blank, e, rng)
        vol_c = np.clip((out_f - lo_v) / max(hi_v - lo_v, 1e-6), 0, 1)
        t = F.interpolate(torch.from_numpy(np.ascontiguousarray(vol_c)).unsqueeze(0), size=(IMG, IMG), mode="bilinear",
                          align_corners=False)
        u8 = (t.squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
        if e["side"] == "R" and CUT_PLANES[e["cut"]] in ("Coronal", "Axial"):
            u8 = np.ascontiguousarray(u8[:, :, ::-1])
        results.append({**e, "u8": u8, "n_slices": n_s, "render_s": render_s,
                        "blank_frac": float(blank.mean()) if blank is not None else 0.0, **place})
    return {"series_idx": series_idx, "decode_s": decode_s, "entries": results}


# --------------------------------------------------------------------------------------------------------- reslice
def lifted_intensity(ss_o: SlotSeries, vo: "torch.Tensor", ss_c: SlotSeries, u8: np.ndarray, frame) -> dict:  # noqa: F821
    import torch
    import torch.nn.functional as F
    k = SLOT_NAMES.index(ss_o.slot)
    vr = torch.from_numpy(u8.astype(np.float32))[None]
    out = {}
    for scale, grid in (("pixel", IMG), ("cell", 24)):
        a_in = vo if grid == IMG else F.avg_pool2d(vo[0][:, None], 14)[:, 0][None]
        b_in = vr if grid == IMG else F.avg_pool2d(vr[0][:, None], 14)[:, 0][None]
        fo, mo, _ = lift_study({ss_o.slot: ss_o}, {ss_o.slot: a_in}, grid=grid, frame=frame)
        fr, mr, _ = lift_study({ss_o.slot: ss_c}, {ss_o.slot: b_in}, grid=grid, frame=frame)
        a, b, m = fo[k, 0].numpy(), fr[k, 0].numpy(), (mo[k] & mr[k]).numpy()
        out[f"lift_{scale}_corr"] = _corr(a[m], b[m])
        ms = m & np.roll(m, 4, axis=0)
        out[f"lift_{scale}_shift18mm_ctl"] = _corr(a[ms], np.roll(b, 4, axis=0)[ms])
    return out


def full_cache_count(man: M.Manifest) -> dict:
    gaps = gap_fallbacks(man)
    uids = sorted(man.series.loc[man.series["geom_ok"].astype(bool), "study"].unique())
    n = {"grid_def": 0, "native_shared_grid": 0, "resliced": 0}
    thin, n_fallback, failed, entries_n = 0, 0, 0, 0
    for u in uids:
        try:
            ents, _, _ = plan_study(man, u, gaps)
        except ValueError:
            failed += 1
            continue
        n_fallback += len({(e["cut"]) for e in ents if e["grid_source"] == "fallback"})
        for e in ents:
            s = len(e["positions"])
            key = "grid_def" if e["grid_def"] else ("native_shared_grid" if e["native"] else "resliced")
            n[key] += s
            entries_n += 1
            m = 1 if e["grid_def"] or e["slice_gap"] >= 2.0 else max(1, int(round(3.0 / e["slice_gap"])))
            thin += s if m == 1 else int(np.ceil(s / m))
    return {"studies": len(uids), "studies_failed_frame": failed, "fallback_grids": n_fallback, "entries": entries_n,
            "slices_by_kind": n, "slices_total": int(sum(n.values())),
            "slices_total_if_thin_grids_thinned_to_3mm": int(thin)}


def stage_reslice(a: argparse.Namespace, out: Path) -> None:
    import torch
    dt = _load_script("dump_tokens", PROJECT / "scripts" / "lift3d_dump_tokens.py")
    man = M.load(MANIFEST)
    gaps = gap_fallbacks(man)
    studies = AD.reference_studies(man)
    if a.limit_studies:
        studies = studies[:a.limit_studies]
    plans, skips, jobs_by_series, frames, series_of = {}, [], {}, {}, {}
    for u in studies:
        ents, sk, frame = plan_study(man, u, gaps)
        skips += sk
        frames[u] = frame
        series_of[u] = study_frame(man, u)[0]
        for e in ents:
            jobs_by_series.setdefault(e["series_idx"], []).append(e)
    jobs = sorted(jobs_by_series.items())
    print(f"{len(studies)} studies, {len(jobs)} series, {sum(len(v) for _, v in jobs)} cut entries, "
          f"{sum(len(e['positions']) for _, v in jobs for e in v)} slices planned", flush=True)

    meta0 = json.loads((PCA_CACHE / "meta.json").read_text())
    C = int(meta0["shape"][-1])
    pca = np.load(PCA_CACHE / "pca.npz")
    mu = torch.from_numpy(pca["mean"]).cuda()
    Wp = torch.from_numpy(pca["components"][:C]).cuda()
    smeta = json.loads((SLICES / "meta.json").read_text())
    pix = np.memmap(SLICES / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(smeta["shape"]))
    print(f"GPU card used before encoder: {dt.gpu_used_mib()} MiB", flush=True)
    enc = dt.Encoder(torch.device("cuda"))
    if a.check_i:
        AD._init()
    out.mkdir(parents=True, exist_ok=True)
    log_rows, index = [dict(s) for s in skips], []
    tok_off, n_slices, gpu_sec, cpu_render, cpu_decode = 0, {"native": 0, "resliced": 0}, 0.0, {"native": 0.0, "resliced": 0.0}, 0.0
    t0 = time.time()
    with open(out / "tokens.f16", "wb") as ftok, ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for res in ex.map(render_series, jobs, chunksize=1):
            if "skip" in res:
                log_rows.append({"series_idx": res["series_idx"], "skip": res["skip"]})
                continue
            dt.wait_for_headroom(a.gpu_limit_mib)
            cpu_decode += res["decode_s"]
            first = res["entries"][0]
            u, slot = first["study"], first["slot"]
            ss_o = series_of[u][slot]
            vo = torch.from_numpy(np.asarray(pix[ss_o.offset:ss_o.offset + ss_o.n_slices], np.float32))[None]
            for e in res["entries"]:
                u8, S = e.pop("u8"), e["n_slices"]
                kind_ = "native" if e["native"] else "resliced"
                tri = u8[dt.triplet_index(S, e["side"] == "R" and e["cut"] == 0)]                # [S, 3, 336, 336]
                tg = time.time()
                z_all = []
                for b0 in range(0, S, a.batch):
                    x = torch.from_numpy(np.ascontiguousarray(tri[b0:b0 + a.batch])).cuda()
                    with torch.no_grad():
                        z = ((enc(x) - mu) @ Wp.T).half().reshape(-1, 24, 24, C)
                    z_all.append(z.cpu().numpy())
                torch.cuda.synchronize()
                gpu_sec += time.time() - tg
                ftok.write(np.ascontiguousarray(np.concatenate(z_all)).tobytes())
                row = {k: v for k, v in e.items() if k not in ("row_dir", "col_dir", "positions", "spacing", "shape", "crop")}
                row.update(lifted_intensity(ss_o, vo, cut_slot_series(ss_o, e, 0), u8, frames[u]))
                if a.check_i and e["grid_def"]:
                    ref = AD.reslice_series((e["series_idx"], frames[u].axes.tolist()))
                    row["check_i_bitexact"] = bool("u8" in ref and ref["u8"].shape == u8.shape and np.array_equal(ref["u8"], u8))
                row.update({"tok_offset": tok_off, "decode_s_series": res["decode_s"],
                            "spacing_r": e["spacing"][0], "shape_r": e["shape"][0], "crop_h": e["crop"][2]})
                log_rows.append(row)
                index.append({**e, "tok_offset": tok_off})
                tok_off += S
                n_slices[kind_] += S
                cpu_render[kind_] += e["render_s"]
            print(f"  series {res['series_idx']:6d} {slot:15s} done | slices so far {tok_off} | {time.time() - t0:.0f}s",
                  flush=True)
    shape = [tok_off, 24, 24, C]
    pos_off = np.cumsum([0] + [len(e["positions"]) for e in index])[:-1]
    np.savez(out / "geometry.npz",
             study=np.array([e["study"] for e in index]), slot=np.array([e["slot"] for e in index]),
             series_idx=np.array([e["series_idx"] for e in index]), cut=np.array([e["cut"] for e in index]),
             native=np.array([e["native"] for e in index]), grid_def=np.array([e["grid_def"] for e in index]),
             grid_source=np.array([e["grid_source"] for e in index]),
             row_dir=np.array([e["row_dir"] for e in index]), col_dir=np.array([e["col_dir"] for e in index]),
             spacing=np.array([e["spacing"] for e in index]), shape_rc=np.array([e["shape"] for e in index]),
             crop=np.array([e["crop"] for e in index]), slice_gap=np.array([e["slice_gap"] for e in index]),
             n_slices=np.array([len(e["positions"]) for e in index]), pos_offset=pos_off,
             positions=np.concatenate([e["positions"] for e in index]), tok_offset=np.array([e["tok_offset"] for e in index]))
    lg = pd.DataFrame(log_rows)
    lg.to_csv(out / "reslice_log.csv", index=False)
    (out / "meta.json").write_text(json.dumps({**meta0, "shape": shape, "addax": "variant (ii): all three canonical cuts, "
                                               "one shared grid per study and cut", "studies": len(studies),
                                               "entries": len(index), "index": "geometry.npz tok_offset (compact file)"},
                                              indent=1))
    total_slices = sum(n_slices.values())
    s_per_slice = (cpu_decode + sum(cpu_render.values())) / max(total_slices, 1)
    img_s = total_slices / max(gpu_sec, 1e-6)
    print("counting the full cache (geometry only) ...", flush=True)
    tc = time.time()
    full = full_cache_count(man)
    per_slice_bytes = 24 * 24 * C * 2
    est = {"studies": len(studies), "entries": len(index), "slices_done": total_slices, "slices_by_kind": n_slices,
           "native_slices_manifest_same_series": int(sum(series_of[u][k].n_slices for u in studies for k in series_of[u])),
           "cpu_decode_s_total": cpu_decode, "cpu_render_s_per_slice": {k: cpu_render[k] / max(n_slices[k], 1) for k in n_slices},
           "cpu_s_per_slice_single_process_incl_decode": s_per_slice, "gpu_encode_img_per_s": img_s,
           "wall_s": time.time() - t0, "count_seconds": time.time() - tc,
           "full_cache_estimate": {**full,
                                   "cpu_hours_12_processes": full["slices_total"] * s_per_slice / 12 / 3600,
                                   "gpu_encode_hours": full["slices_total"] / img_s / 3600,
                                   "tokens_disk_gb_pca128_f16": full["slices_total"] * per_slice_bytes / 1e9,
                                   "tokens_disk_gb_if_thinned": full["slices_total_if_thin_grids_thinned_to_3mm"] * per_slice_bytes / 1e9,
                                   "optional_slice_cache_disk_gb": full["slices_total"] * IMG * IMG / 1e9,
                                   "note": "CPU rate measured on the reference studies incl. one decode per series; the "
                                           "decode share shrinks per slice when the full cache is built"}}
    (out / "timing.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1), flush=True)
    num = lg.select_dtypes("number")
    if "native" in lg:
        grp = lg.groupby(["cut", "native", "grid_def"])[[c for c in num.columns if c.startswith(("place_", "lift_", "blank"))]]
        print(grp.median().round(3).to_string(), flush=True)
    if "check_i_bitexact" in lg:
        print("check (i) bit-exact:", lg["check_i_bitexact"].value_counts(dropna=True).to_dict(), flush=True)


# ----------------------------------------------------------------------------------------------------------- agree
def load_index(out: Path) -> tuple[dict, np.memmap]:
    z = np.load(out / "geometry.npz")
    meta = json.loads((out / "meta.json").read_text())
    tok = np.memmap(out / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
    idx = {}
    for j in range(len(z["series_idx"])):
        o, n = int(z["pos_offset"][j]), int(z["n_slices"][j])
        idx[(int(z["series_idx"][j]), int(z["cut"][j]))] = {
            "cut": int(z["cut"][j]), "native": bool(z["native"][j]), "grid_def": bool(z["grid_def"][j]),
            "row_dir": z["row_dir"][j], "col_dir": z["col_dir"][j], "positions": z["positions"][o:o + n],
            "spacing": z["spacing"][j], "shape": z["shape_rc"][j], "crop": z["crop"][j],
            "slice_gap": float(z["slice_gap"][j]), "tok_offset": int(z["tok_offset"][j]), "n": n}
    return idx, tok


def lift_cut(series: dict[str, SlotSeries], idx: dict, tok: np.memmap, cut: int, frame) -> tuple[np.ndarray, np.ndarray]:
    import torch
    sc, vols = {}, {}
    for k, ss in series.items():
        e = idx.get((int(ss.series_idx), cut))
        if e is None:
            continue
        sc[k] = cut_slot_series(ss, e, e["tok_offset"])
        t = np.asarray(tok[e["tok_offset"]:e["tok_offset"] + e["n"]], dtype=np.float32)
        vols[k] = torch.from_numpy(t).permute(3, 0, 1, 2).contiguous()
    with torch.no_grad():
        feat, mask, _ = lift_study(sc, vols, frame=frame)
    return np.moveaxis(feat.numpy(), 1, -1), mask.numpy()


def _within(sa, A: np.ndarray, B: np.ndarray, m: np.ndarray, mB: np.ndarray, shifts: tuple, min_vox: int) -> dict | None:
    """Within-slot agreement of two lifted volumes of the SAME slot: raw, centred and 18 mm-roll centred control."""
    if m.sum() < min_vox:
        return None
    ma, mb = A[m].mean(0), B[m].mean(0)
    out = {"raw": sa.median_cos(A[m], B[m]), "centred": sa.median_cos(A[m] - ma, B[m] - mb), "voxels": int(m.sum())}
    ms = m & np.roll(mB, shifts, axis=(0, 1, 2))
    if ms.sum() >= min_vox:
        out["shift_centred"] = sa.median_cos(A[ms] - ma, np.roll(B, shifts, axis=(0, 1, 2))[ms] - mb)
    return out


def _status(name: str, cut: int) -> str:
    a, b = name.split("-")
    return STATUS[int(PLANE_OF_SLOT[a.split("_")[0]] == cut) + int(PLANE_OF_SLOT[b.split("_")[0]] == cut)]


def _mean_rows(values: list[dict], metrics) -> dict:
    out = {"n": len(values)}
    for m in metrics:
        v = [x[m] for x in values if x.get(m) is not None]
        if v:
            out[m] = float(np.mean(v))
    return out


def stage_agree(a: argparse.Namespace, out: Path) -> None:
    sa = _load_script("slot_agreement", PROJECT / "scripts" / "lift3d_slot_agreement.py")
    t0 = time.time()
    man = M.load(MANIFEST)
    studies = AD.reference_studies(man)
    if a.limit_studies:
        studies = studies[:a.limit_studies]
    idx, tok_ii = load_index(out)
    meta_o = json.loads((PCA_CACHE / "meta.json").read_text())
    tok_o = np.memmap(PCA_CACHE / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta_o["shape"]))
    meta_i = json.loads((ADDAX_I / "meta.json").read_text())
    tok_i = np.memmap(ADDAX_I / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta_i["shape"]))
    over_i = sa.load_geometry_override(ADDAX_I / "geometry_override.npz")
    rows_ii = {c: {} for c in range(3)}
    rows_om = {c: {} for c in range(3)}
    prev_ii, prev_om = {c: None for c in range(3)}, {c: None for c in range(3)}
    vox = {c: {} for c in range(3)}
    within = {"stripe_native_cut_vs_resliced_cut": {}, "resliced_cut_vs_original": {}, "native_cut_vs_original": {},
              "native_cut_vs_addax_i": {}}
    tok_check = []
    for n_done, u in enumerate(studies):
        series, frame, _ = study_frame(man, u)
        F_o, M_o, info = sa.lifted(man, tok_o, u, None)
        F_i, M_i, _ = sa.lifted(man, tok_i, u, None, over_i)
        s0 = -a.shift if info["side"] == "R" else a.shift                      # the §10 `viewer` roll convention
        shifts = (s0, a.shift, a.shift)
        Fc, Mc = {}, {}
        for c in range(3):
            Fc[c], Mc[c] = lift_cut(series, idx, tok_ii, c, frame)
            Mk = Mc[c] & M_o
            pv, cv, _, prev_ii[c] = sa.study_stats(Fc[c], Mk, prev_ii[c], info["side"], a.shift, "viewer", a.min_voxels)
            sa.accumulate(rows_ii[c], pv, cv)
            pv, cv, _, prev_om[c] = sa.study_stats(F_o, Mk, prev_om[c], info["side"], a.shift, "viewer", a.min_voxels)
            sa.accumulate(rows_om[c], pv, cv)
            for i, j in itertools.combinations(range(len(SLOT_NAMES)), 2):
                vb = int((Mk[i] & Mk[j]).sum())
                if vb:
                    d = vox[c].setdefault(f"{SLOT_NAMES[i]}-{SLOT_NAMES[j]}", {"ii": [], "orig_full_masks": []})
                    d["ii"].append(vb)
                    d["orig_full_masks"].append(int((M_o[i] & M_o[j]).sum()))
        for i, slot in enumerate(SLOT_NAMES):
            if slot not in series:
                continue
            nc = PLANE_OF_SLOT[slot.split("_")[0]]
            e = idx.get((int(series[slot].series_idx), nc))
            got = _within(sa, Fc[nc][i], F_o[i], Mc[nc][i] & M_o[i], M_o[i], shifts, a.min_voxels)
            if got:
                within["native_cut_vs_original"].setdefault(f"{slot}|{CUT_PLANES[nc]}", []).append(got)
            got = _within(sa, Fc[nc][i], F_i[i], Mc[nc][i] & M_i[i], M_i[i], shifts, a.min_voxels)
            if got:
                key = f"{slot}|{CUT_PLANES[nc]}|{'grid_def' if e and e['grid_def'] else 'shared_grid'}"
                within["native_cut_vs_addax_i"].setdefault(key, []).append(got)
            if e is not None and e["grid_def"]:
                ss = series[slot]
                A = np.asarray(tok_ii[e["tok_offset"]:e["tok_offset"] + e["n"]], np.float32).reshape(-1, meta_o["shape"][-1])
                B = np.asarray(tok_i[ss.offset:ss.offset + ss.n_slices], np.float32).reshape(-1, meta_o["shape"][-1])
                if A.shape == B.shape:
                    cs = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-6)
                    tok_check.append({"slot": slot, "median": float(np.median(cs)), "min": float(cs.min())})
                else:
                    tok_check.append({"slot": slot, "shape_mismatch": [list(A.shape), list(B.shape)]})
            for c in range(3):
                if c == nc:
                    continue
                m = Mc[c][i] & Mc[nc][i] & M_o[i]
                got = _within(sa, Fc[c][i], Fc[nc][i], m, Mc[nc][i] & M_o[i], shifts, a.min_voxels)
                if got:
                    within["stripe_native_cut_vs_resliced_cut"].setdefault(f"{slot}|{CUT_PLANES[c]}", []).append(got)
                got = _within(sa, Fc[c][i], F_o[i], Mc[c][i] & M_o[i], M_o[i], shifts, a.min_voxels)
                if got:
                    within["resliced_cut_vs_original"].setdefault(f"{slot}|{CUT_PLANES[c]}", []).append(got)
        print(f"  [{n_done + 1}/{len(studies)}] {u[-12:]} {time.time() - t0:.0f}s", flush=True)

    metrics = ("raw", "centred", "shift_centred", "other_study_centred", "shift_raw", "other_study_raw")
    per_cut, by_status, by_status_om, all_cuts, all_cuts_om = {}, {}, {}, {}, {}
    for c in range(3):
        pairs, kinds = sa.summarise(rows_ii[c])
        pairs_om, kinds_om = sa.summarise(rows_om[c])
        per_cut[CUT_PLANES[c]] = {"kinds": kinds, "kinds_orig_same_voxels": kinds_om, "pairs": pairs,
                                  "pairs_orig_same_voxels": pairs_om,
                                  "median_overlap_voxels": {p: {k: float(np.median(v)) for k, v in d.items()}
                                                            for p, d in sorted(vox[c].items())}}
        for src, dst_s, dst_a in ((pairs, by_status, all_cuts), (pairs_om, by_status_om, all_cuts_om)):
            for name, p in src.items():
                dst_a.setdefault(p["kind"], []).append(p)
                if "-" in name:
                    dst_s.setdefault(p["kind"], {}).setdefault(_status(name, c), []).append(p)

    def agg_within(d: dict) -> dict:
        per = {k: {m: float(np.median([x[m] for x in v if m in x])) for m in ("raw", "centred", "shift_centred")
                   if any(m in x for x in v)} | {"n_studies": len(v)} for k, v in sorted(d.items())}
        return {"per_slot_cut": per, "mean_over_slot_cuts": _mean_rows(list(per.values()), ("raw", "centred", "shift_centred"))}

    ref = json.loads(REFERENCE_JSON.read_text())
    res = {"stage": "agree", "n_studies": len(studies), "tokens": str(out), "shift_voxels": a.shift,
           "shift_convention": "viewer", "min_voxels": a.min_voxels,
           "voxel_rule": "per cut, slot masks = cut-lift mask AND the original-token lift mask (only voxels where the "
                         "series has data); the `orig_same_voxels` control scores the ORIGINAL tokens on those masks",
           "reference_kinds_mean": {k: {m: s[m]["mean"] for m in metrics if m in s} for k, s in ref["kinds"].items()},
           "reference_n_studies": ref["n_studies"],
           "kind_all_cuts_mean": {k: _mean_rows(v, metrics) for k, v in all_cuts.items()},
           "kind_all_cuts_mean_orig_same_voxels": {k: _mean_rows(v, metrics) for k, v in all_cuts_om.items()},
           "kind_by_status_mean": {k: {s: _mean_rows(v, metrics) for s, v in d.items()} for k, d in by_status.items()},
           "kind_by_status_mean_orig_same_voxels": {k: {s: _mean_rows(v, metrics) for s, v in d.items()}
                                                    for k, d in by_status_om.items()},
           "per_cut": per_cut,
           "within_slot": {k: agg_within(v) for k, v in within.items()},
           "grid_def_native_tokens_vs_addax_i": {
               "n_series": len(tok_check),
               "median_of_median_cos": float(np.median([t["median"] for t in tok_check if "median" in t])) if tok_check else None,
               "min_of_min_cos": float(min(t["min"] for t in tok_check if "min" in t)) if tok_check else None,
               "shape_mismatches": sum("shape_mismatch" in t for t in tok_check)},
           "seconds": round(time.time() - t0, 1)}
    a.agree_out.parent.mkdir(parents=True, exist_ok=True)
    a.agree_out.write_text(json.dumps(res, indent=1))

    f = lambda d, m: f"{d[m]:.3f}" if d and d.get(m) is not None else "  -  "  # noqa: E731
    print(f"\n{len(studies)} studies | kind: reference(full masks) | orig tokens same voxels (all cuts) | addax(ii) all cuts")
    for k in ref["kinds"]:
        r0_, om, ii = res["reference_kinds_mean"].get(k, {}), res["kind_all_cuts_mean_orig_same_voxels"].get(k, {}), \
            res["kind_all_cuts_mean"].get(k, {})
        print(f"  {k:44s} raw {f(r0_, 'raw')} / {f(om, 'raw')} / {f(ii, 'raw')} | centred {f(r0_, 'centred')} / "
              f"{f(om, 'centred')} / {f(ii, 'centred')} | 18mm c {f(ii, 'shift_centred')} | other c {f(ii, 'other_study_centred')}")
    for cname, pc in per_cut.items():
        print(f"cut {cname}:")
        for k, s in pc["kinds"].items():
            so = pc["kinds_orig_same_voxels"].get(k, {})
            g = lambda d, m: f"{d[m]['mean']:.3f}" if m in d else "  -  "  # noqa: E731
            print(f"  {k:44s} raw {g(so, 'raw')} -> {g(s, 'raw')} | centred {g(so, 'centred')} -> {g(s, 'centred')} | "
                  f"18mm c {g(s, 'shift_centred')} | other c {g(s, 'other_study_centred')}")
    print("by status (addax ii, mean over pair x cut):")
    for k, d in res["kind_by_status_mean"].items():
        for s, v in d.items():
            vo = res["kind_by_status_mean_orig_same_voxels"][k][s]
            print(f"  {k:44s} {s:18s} n={v['n']:2d} raw {f(vo, 'raw')} -> {f(v, 'raw')} | centred {f(vo, 'centred')} -> "
                  f"{f(v, 'centred')} | 18mm c {f(v, 'shift_centred')}")
    for k, v in res["within_slot"].items():
        print(f"within-slot {k}: {v['mean_over_slot_cuts']}")
    print(f"grid-defining native tokens vs addax (i): {res['grid_def_native_tokens_vs_addax_i']}")
    print(f"wrote {a.agree_out} ({res['seconds']} s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["reslice", "agree", "all", "count"], default="all")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "lift3d_tokens_addax_ii_pca128")
    ap.add_argument("--agree-out", type=Path, default=PROJECT / "outputs" / "lift3d" / "slot_agreement_addax_ii.json")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit-studies", type=int, default=0)
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    ap.add_argument("--check-i", action="store_true", help="bit-compare grid-defining native cuts with (i)'s reslice")
    ap.add_argument("--shift", type=int, default=4)
    ap.add_argument("--min-voxels", type=int, default=300)
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    out = a.out if a.out.is_absolute() else PROJECT / a.out
    if a.stage == "count":
        print(json.dumps(full_cache_count(M.load(MANIFEST)), indent=1))
        return
    if a.stage in ("reslice", "all"):
        stage_reslice(a, out)
    if a.stage in ("agree", "all"):
        stage_agree(a, out)


if __name__ == "__main__":
    main()
