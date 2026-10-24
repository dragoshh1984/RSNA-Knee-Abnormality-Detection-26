"""Stage B of NEXT_STEPS_spirit_faithful.md: fixed-physical-scale per-compartment crops from raw DICOM.

One study -> for each compartment (MED_TF, LAT_TF, PF, NOTCH, MCL, POST) and each of its series slots: the slices
whose plane passes within +-SLAB_MM of the compartment centre (up to S, evenly spaced), each resampled to a
CROP_MM x CROP_MM window at R x R px centred on the orthogonal projection of the centre onto that slice.

Deployable: depends on numpy + pydicom (+ `lift3d.geometry`, itself numpy + pydicom). No torch, no manifest. The
training build (`scripts/build_spirit_crops.py`) and the Kaggle kernel run the same `crops_from_geometries`.

GEOMETRY CONVENTIONS (identical to indri's token geometry, `lift3d.lift.study_frame` + `dualstage.xview.StudyFrame`)
* Study frame: axes U, V, W from the highest-priority present slot (`SLOT_PRIORITY`), centre = mean of the slots'
  crop centres P(n//2, R//2, C//2); slots whose crop centre is > MAX_SLOT_OFFSET_MM from the reference slot's are
  dropped and the centre becomes the reference slot's crop centre (mixed-position rule).
* Knee frame mm: X = (P - centre) @ axes.T, then X[0] *= -1 for right knees (left-canonical; x < 0 medial).
* Compartment frame = knee frame, with X[0] negated once more for compartments in `MIRRORED` (LAT_TF), so the lateral
  compartment is stored in the medial orientation (Spirit's left/right sharing).
* Crop pixel axes (in the compartment frame, projected onto the slice plane and orthonormalised):
    Sagittal: columns +V (anterior -> posterior), rows -W (superior at top)
    Coronal : columns +U (medial -> lateral),     rows -W
    Axial   : columns +U,                          rows +V (anterior at top)
  The plane is decided from the slice normal's dominant compartment axis, not from the slot name.
  Stored slice order increases along the remaining compartment axis (U for sagittal, V coronal, W axial).
* Stored geometry is PHYSICAL (no compartment mirroring hidden in it): `centre_mm` = crop centre in knee-frame mm;
  `inplane[c, j]` = knee-frame unit vectors of (increasing column, increasing row, increasing stored slice index).
  A pixel (row i, col j) of slice s sits at  centre_mm[s] + (j - (R-1)/2)*px*inplane[0] + (i - (R-1)/2)*px*inplane[1]
  with px = CROP_MM / R. For LAT_TF inplane[0] (coronal/axial) and inplane[2] (sagittal) therefore point medially.

INTENSITY: the package rule (`rsna_baseline.data.dicom_read.read_slot`): RescaleSlope/Intercept, then a per-series
1st-99th percentile window measured over the central CROP_MM_WINDOW (130 mm) square of the slices this study decodes
for that series (read_slot measures it over its 24 band slices; the slab slices here cover most of the stack).
Out-of-FOV pixels are 0 and `valid_frac` records the in-FOV fraction of every stored slice crop.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom

from lift3d.geometry import GEOMETRY_TAGS, SeriesGeometry, geometry_from_headers

# Copied from lift3d.lift (which imports torch); the builder asserts they are still equal.
SLOT_PRIORITY = ("SAG_FLUID_FS", "SAG_FLUID_NOFS", "SAG_T1", "COR_FLUID_FS", "COR_T1", "AX_FLUID_FS")
MAX_SLOT_OFFSET_MM = 100.0

S_MAX = 12
R_PX = 224
CROP_MM = 64.0
SLAB_MM = 24.0
CROP_MM_WINDOW = 130.0              # rsna_baseline.config.CROP_MM: region the intensity percentiles are taken over
INTENSITY_PCT = (1.0, 99.0)         # rsna_baseline.config.INTENSITY_PCT_DEFAULT

# name, anchors whose mean is the centre, series slots in J order
COMPARTMENTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("MED_TF", ("Medial Meniscus", "Medial OA"), ("COR_FLUID_FS", "SAG_FLUID_FS", "COR_T1")),
    ("LAT_TF", ("Lateral Meniscus", "Lateral OA"), ("COR_FLUID_FS", "SAG_FLUID_FS", "COR_T1")),
    ("PF", ("PF OA",), ("AX_FLUID_FS", "SAG_FLUID_FS")),
    ("NOTCH", ("ACL",), ("SAG_FLUID_FS", "SAG_FLUID_NOFS", "COR_FLUID_FS")),
    ("MCL", ("MCL",), ("COR_FLUID_FS", "AX_FLUID_FS")),
    ("POST", ("Baker's",), ("AX_FLUID_FS", "SAG_FLUID_FS")),
)
COMP_NAMES = tuple(c[0] for c in COMPARTMENTS)
J_MAX = max(len(c[2]) for c in COMPARTMENTS)
MIRRORED = ("LAT_TF",)
PLANE_NAMES = ("Sagittal", "Coronal", "Axial")

# ---- per-study joint-line localisation (`localise="jointline"`, Diagnosis 2026-10-13 in NEXT_STEPS_spirit_faithful.md)
# The study frame is FOV-centred; on 399 studies the tibiofemoral joint line sits at knee-frame W median -16.0 mm
# (sd 8.5; p5 -30, p95 -6) while the anchor-derived TF crop centres sit at W -2.6, i.e. the crops are ~14 mm high and
# the tibial plateau is cut off in the worst studies. The detector: in central coronal slices, over the condyles
# (JL_X_MM < |X| < JL_X_MAX_MM), the per-mm-of-W mean intensity (series window, 0-255) has a DARK band at the joint on
# T1 (marrow bright) and a BRIGHT band on fat-suppressed fluid (fluid/cartilage between dark marrow). FS-bright agrees
# with T1-dark within 4 mm on 86 % of 300 studies with both (contrast > 10). Fallback = the population median.
JL_SOURCES = (("COR_T1", "dark"), ("COR_FLUID_FS", "bright"))
JL_X_MM, JL_X_MAX_MM, JL_W_MAX_MM = 8.0, 40.0, 60.0
JL_MIN_CONTRAST = 10.0
JL_FALLBACK_W = -16.0
JL_N_SLICES = 5
JL_SRC_CODE = {"none": -1, "fallback": 0, "COR_T1": 1, "COR_FLUID_FS": 2}


# ------------------------------------------------------------------------------------------------ anchors

def compartment_centres(anchor_files: list[str | Path]) -> tuple[dict[str, list[float]], dict]:
    """Compartment centres (knee-frame mm) = mean over the files of `anchor_mm`, then mean over the named anchors."""
    if not anchor_files:
        raise ValueError("no anchor files")
    docs = [json.loads(Path(f).read_text()) for f in anchor_files]
    names = docs[0]["names"]
    if any(d["names"] != names for d in docs):
        raise ValueError("anchor files disagree on finding names")
    mean = np.mean([np.asarray(d["anchor_mm"], float) for d in docs], axis=0)
    per_finding = {n: mean[i].tolist() for i, n in enumerate(names)}
    centres = {c: np.mean([mean[names.index(a)] for a in anchors], axis=0).tolist()
               for c, anchors, _ in COMPARTMENTS}
    return centres, per_finding


# ------------------------------------------------------------------------------------------------ frame

@dataclass(frozen=True)
class KneeFrame:
    centre: np.ndarray        # (3,) patient mm
    axes: np.ndarray          # (3, 3) rows U, V, W in patient coordinates
    mirror: bool              # right knee
    ref_slot: str
    dropped: tuple[str, ...]  # mixed-position slots excluded from the frame (and from the crops)

    def points(self, P: np.ndarray) -> np.ndarray:
        X = (np.asarray(P, float) - self.centre) @ self.axes.T
        if self.mirror:
            X[..., 0] = -X[..., 0]
        return X

    def dirs(self, D: np.ndarray) -> np.ndarray:
        X = np.asarray(D, float) @ self.axes.T
        if self.mirror:
            X[..., 0] = -X[..., 0]
        return X

    def to_patient(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, float)
        if self.mirror:
            X[..., 0] = -X[..., 0]
        return self.centre + X @ self.axes

    def canonical_axes(self, mirror_u: bool = False) -> np.ndarray:
        """(3, 3) rows = patient-coordinate directions of the (compartment-)canonical +X, +Y, +Z."""
        A = self.axes.copy()
        if self.mirror != mirror_u:
            A[0] = -A[0]
        return A


def _crop_centre(g: SeriesGeometry) -> np.ndarray:
    return g.pixel_to_patient(g.n_slices // 2, g.shape_rc[0] // 2, g.shape_rc[1] // 2)


def knee_frame(geoms: dict[str, SeriesGeometry], side: str | None) -> KneeFrame:
    """`lift3d.lift.study_frame` (mixed-position rule) + `canonical_frame`, on SeriesGeometry objects."""
    ref = next((s for s in SLOT_PRIORITY if s in geoms), None)
    if ref is None:
        raise ValueError(f"no reference slot among {sorted(geoms)}")
    rc = _crop_centre(geoms[ref])
    far = tuple(k for k, g in geoms.items() if np.linalg.norm(_crop_centre(g) - rc) > MAX_SLOT_OFFSET_MM)
    kept = {k: g for k, g in geoms.items() if k not in far}
    g = kept[ref]
    cand = np.stack([g.row_dir, g.col_dir, g.normal])
    best = max(itertools.permutations(range(3)), key=lambda perm: sum(abs(cand[perm[p], p]) for p in range(3)))
    U = cand[best[0]] * np.sign(cand[best[0], 0])
    V = cand[best[1]] * np.sign(cand[best[1], 1])
    W = np.cross(U, V)
    if W[2] <= 0:
        raise ValueError(f"canonical W does not point head-ward: {W}")
    centre = rc if far else np.mean([_crop_centre(x) for x in kept.values()], axis=0)
    return KneeFrame(centre=np.asarray(centre, float), axes=np.stack([U, V, W]), mirror=(side == "R"),
                     ref_slot=ref, dropped=far)


# ------------------------------------------------------------------------------------------------ geometry from headers

def read_series_geometry(series_dir: str, files: list[str] | None = None) -> SeriesGeometry:
    """Header-only geometry of one series, the way the lift3d manifest / xview_deploy read it."""
    if files is None:
        files = sorted(f for f in os.listdir(series_dir) if f.endswith(".dcm"))
    if not files:
        raise ValueError(f"{series_dir}: no .dcm files")
    headers = [pydicom.dcmread(os.path.join(series_dir, f), force=True, stop_before_pixels=True,
                               specific_tags=GEOMETRY_TAGS) for f in files]
    return geometry_from_headers(series_dir, list(files), headers)


# ------------------------------------------------------------------------------------------------ pixels

def decode_slice(path: str) -> np.ndarray:
    ds = pydicom.dcmread(path, force=True)
    a = ds.pixel_array.astype(np.float32)
    if a.ndim != 2:
        raise ValueError(f"{path}: pixel array has shape {a.shape}, expected 2D")
    return a * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)


def _bilinear(img: np.ndarray, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear sample at fractional (row, col); valid inside the pixel-edge box [-0.5, N-0.5], else 0."""
    H, W = img.shape
    valid = (row >= -0.5) & (row <= H - 0.5) & (col >= -0.5) & (col <= W - 0.5)
    r = np.clip(row, 0, H - 1)
    c = np.clip(col, 0, W - 1)
    r0 = np.minimum(np.floor(r).astype(np.int64), H - 2) if H > 1 else np.zeros_like(r, dtype=np.int64)
    c0 = np.minimum(np.floor(c).astype(np.int64), W - 2) if W > 1 else np.zeros_like(c, dtype=np.int64)
    fr, fc = r - r0, c - c0
    r1, c1 = np.minimum(r0 + 1, H - 1), np.minimum(c0 + 1, W - 1)
    out = (img[r0, c0] * (1 - fr) * (1 - fc) + img[r0, c1] * (1 - fr) * fc
           + img[r1, c0] * fr * (1 - fc) + img[r1, c1] * fr * fc)
    return np.where(valid, out, 0.0).astype(np.float32), valid


def _crop_axes(normal: np.ndarray, A: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """-> (plane index, u, v, order axis) in patient coords; A = compartment-canonical axes (rows X, Y, Z)."""
    dom = int(np.argmax(np.abs(A @ normal)))
    X, Y, Z = A
    u_want, v_want = {0: (Y, -Z), 1: (X, -Z), 2: (X, Y)}[dom]
    u = u_want - (u_want @ normal) * normal
    u /= np.linalg.norm(u)
    v = v_want - (v_want @ normal) * normal - (v_want @ u) * u
    v /= np.linalg.norm(v)
    order = normal * np.sign(normal @ A[dom])
    return dom, u, v, order


@dataclass
class _SeriesPlan:
    slot: str
    g: SeriesGeometry
    slices: np.ndarray        # [s] slice indices into g, stored order
    centres: np.ndarray       # [s, 3] patient mm
    u: np.ndarray
    v: np.ndarray
    order: np.ndarray
    plane: int


def _plan(g: SeriesGeometry, slot: str, Pc: np.ndarray, A: np.ndarray, slab_mm: float, s_max: int) -> _SeriesPlan:
    dom, u, v, order = _crop_axes(g.normal, A)
    k = g.positions @ g.normal
    near = np.nonzero(np.abs(k - Pc @ g.normal) <= slab_mm)[0]
    # stored order: increasing along `order` (= +-normal), then evenly spaced subsample
    near = near[np.argsort(g.positions[near] @ order, kind="stable")]
    if len(near) > s_max:
        near = near[np.round(np.linspace(0, len(near) - 1, s_max)).astype(int)]
    cen = Pc[None] - ((Pc[None] - g.positions[near]) @ g.normal)[:, None] * g.normal[None]
    return _SeriesPlan(slot, g, near, cen, u, v, order, dom)


def _window(planes: list[np.ndarray], g: SeriesGeometry) -> tuple[float, float]:
    R, C = g.shape_rc
    dr, dc = g.spacing_rc
    hr, hc = int(round(CROP_MM_WINDOW / dr)) // 2, int(round(CROP_MM_WINDOW / dc)) // 2
    if not (16 < 2 * hr < R and 16 < 2 * hc < C):
        hr, hc = R, C                                       # FOV smaller than the window: whole slice (read_slot)
    vals = np.concatenate([p[max(0, R // 2 - hr):R // 2 + hr, max(0, C // 2 - hc):C // 2 + hc].ravel()
                           for p in planes])
    lo, hi = np.percentile(vals, list(INTENSITY_PCT))
    return float(lo), float(hi)


def _band_profile(planes: list[tuple[np.ndarray, int]], g: SeriesGeometry, frame: KneeFrame,
                  lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean windowed intensity (0-255) per 1 mm of knee-frame W over the condyles, from decoded slices of g."""
    wb = np.arange(-JL_W_MAX_MM, JL_W_MAX_MM + 1.0, 1.0)
    acc, cnt = np.zeros(len(wb)), np.zeros(len(wb))
    dr, dc = g.spacing_rc
    sr, sc = max(1, int(round(1.0 / dr))), max(1, int(round(1.0 / dc)))      # ~1 mm sampling stride
    scale = 255.0 / max(hi - lo, 1e-6)
    for img, i in planes:
        rr, cc = np.meshgrid(np.arange(0, img.shape[0], sr), np.arange(0, img.shape[1], sc), indexing="ij")
        P = g.positions[i][None, None] + rr[..., None] * dr * g.col_dir + cc[..., None] * dc * g.row_dir
        X = frame.points(P)
        v = np.clip((img[rr, cc] - lo) * scale, 0, 255)
        keep = (np.abs(X[..., 0]) > JL_X_MM) & (np.abs(X[..., 0]) < JL_X_MAX_MM) & (np.abs(X[..., 2]) < JL_W_MAX_MM) \
            & (img[rr, cc] > lo)
        b = np.clip(np.round(X[..., 2][keep] + JL_W_MAX_MM).astype(int), 0, len(wb) - 1)
        np.add.at(acc, b, v[keep])
        np.add.at(cnt, b, 1)
    return wb, np.where(cnt > 20, acc / np.maximum(cnt, 1), np.nan)


def _band_peak(wb: np.ndarray, prof: np.ndarray, mode: str) -> tuple[float, float]:
    """W of the darkest (mode 'dark') / brightest ('bright') 1-mm band against both 5-20 mm flanks -> (w, contrast)."""
    if np.isnan(prof).all():
        return float("nan"), -1e9
    ps = np.convolve(np.nan_to_num(prof, nan=float(np.nanmean(prof))), np.ones(5) / 5, mode="same")
    sgn = 1.0 if mode == "bright" else -1.0
    best, bw = -1e9, float("nan")
    for t in range(20, len(wb) - 20):
        if np.isnan(prof[t]):
            continue
        up, dn = ps[t + 5:t + 20].mean(), ps[t - 20:t - 5].mean()
        sc = (ps[t] - max(up, dn)) if sgn > 0 else (min(up, dn) - ps[t])
        if sc > best:
            best, bw = sc, float(wb[t])
    return bw, float(best)


def joint_line_w(usable: dict[str, SeriesGeometry], frame: KneeFrame, decode=decode_slice,
                 decoded: dict | None = None) -> tuple[float, str, float]:
    """Per-study tibiofemoral joint-line height in knee-frame W mm -> (w, source, contrast).

    Tries `JL_SOURCES` in order on the JL_N_SLICES coronal slices nearest the frame centre; the first with contrast
    >= JL_MIN_CONTRAST wins, else (JL_FALLBACK_W, 'fallback', best contrast). ``decoded`` {(slot, i): img} is filled
    so the crop pass does not decode the same slices again."""
    best_c = -1e9
    for slot, mode in JL_SOURCES:
        g = usable.get(slot)
        if g is None or g.n_slices < 3:
            continue
        if int(np.argmax(np.abs(frame.axes @ g.normal))) != 1:          # not coronal in this frame
            continue
        d = (g.positions - frame.centre) @ g.normal
        idx = np.sort(np.argsort(np.abs(d), kind="stable")[:JL_N_SLICES])
        planes = []
        for i in idx:
            key = (slot, int(i))
            try:
                img = decoded[key] if decoded is not None and key in decoded else \
                    decode(os.path.join(g.series_dir, g.files[int(i)]))
            except Exception:
                continue
            if img.shape != tuple(g.shape_rc):
                continue
            if decoded is not None:
                decoded[key] = img
            planes.append((img, int(i)))
        if not planes:
            continue
        lo, hi = _window([p for p, _ in planes], g)
        w, c = _band_peak(*_band_profile(planes, g, frame, lo, hi), mode)
        best_c = max(best_c, c)
        if np.isfinite(w) and c >= JL_MIN_CONTRAST:
            return w, slot, c
    return JL_FALLBACK_W, "fallback", best_c


def crops_from_geometries(geoms: dict[str, SeriesGeometry], side: str | None, centres_mm: dict[str, list[float]],
                          r_px: int = R_PX, crop_mm: float = CROP_MM, slab_mm: float = SLAB_MM,
                          s_max: int = S_MAX, decode=decode_slice, localise: str = "none") -> dict:
    """Core: crops for one study from per-slot geometries (slices in `g.files` order under `g.series_dir`).

    ``localise="jointline"``: every compartment centre is translated along knee-frame W by (detected joint line -
    the mean W of the MED_TF/LAT_TF anchor centres), so the TF crops are centred on this study's joint line and the
    other compartments keep their anatomical offsets from it; adds out["jl"] = [w, shift, source code, contrast].
    The default "none" is the v1 behaviour, byte-identical."""
    if localise not in ("none", "jointline"):
        raise ValueError(f"localise must be 'none' or 'jointline', got {localise!r}")
    C, J = len(COMPARTMENTS), J_MAX
    out = {
        "crops": np.zeros((C, J, s_max, r_px, r_px), np.uint8),
        "mask": np.zeros((C, J, s_max), bool),
        "centre_mm": np.zeros((C, J, s_max, 3), np.float32),
        "inplane": np.zeros((C, J, 3, 3), np.float32),
        "valid_frac": np.zeros((C, J, s_max), np.float16),
    }
    info = {"frame_ok": False, "side": side, "dropped_slots": [], "missing_series": 0, "no_slices": 0,
            "decode_fail": 0, "plane_mismatch": 0, "windows": {}}
    if not geoms:
        info["frame_error"] = "no series with geometry"
        return {**out, "info": info}
    try:
        frame = knee_frame(geoms, side)
    except ValueError as exc:
        info["frame_error"] = str(exc)
        return {**out, "info": info}
    info.update(frame_ok=True, ref_slot=frame.ref_slot, dropped_slots=list(frame.dropped),
                frame_centre=frame.centre.tolist())
    usable = {k: g for k, g in geoms.items() if k not in frame.dropped}
    decoded: dict = {}
    shift_w = 0.0
    if localise == "jointline":
        jl_w, jl_src, jl_c = joint_line_w(usable, frame, decode, decoded)
        ref_w = 0.5 * (float(centres_mm["MED_TF"][2]) + float(centres_mm["LAT_TF"][2]))
        shift_w = float(jl_w) - ref_w
        out["jl"] = np.array([jl_w, shift_w, JL_SRC_CODE[jl_src], jl_c], np.float32)
        info["jl"] = {"w": round(float(jl_w), 2), "shift_w": round(shift_w, 2), "source": jl_src,
                      "contrast": round(float(jl_c), 2)}

    plans: dict[tuple[int, int], _SeriesPlan] = {}
    for c, (cname, _, slots) in enumerate(COMPARTMENTS):
        A = frame.canonical_axes(mirror_u=cname in MIRRORED)
        cxyz = np.asarray(centres_mm[cname], float)
        if shift_w:
            cxyz = cxyz + np.array([0.0, 0.0, shift_w])
        Pc = frame.to_patient(cxyz)
        for j, slot in enumerate(slots):
            g = usable.get(slot)
            if g is None:
                info["missing_series"] += 1
                continue
            p = _plan(g, slot, Pc, A, slab_mm, s_max)
            want_plane = {"SAG": 0, "COR": 1, "AX": 2}[slot.split("_")[0]]
            info["plane_mismatch"] += int(p.plane != want_plane)
            if len(p.slices) == 0:
                info["no_slices"] += 1
                continue
            plans[(c, j)] = p

    # decode each needed slice once per series
    need: dict[str, set[int]] = {}
    for p in plans.values():
        need.setdefault(p.slot, set()).update(int(i) for i in p.slices)
    pix: dict[str, dict[int, np.ndarray]] = {}
    win: dict[str, tuple[float, float]] = {}
    for slot, idx in need.items():
        g = usable[slot]
        got = {}
        for i in sorted(idx):
            if (slot, i) in decoded:                        # already decoded by the joint-line pass
                got[i] = decoded[(slot, i)]
                continue
            try:
                got[i] = decode(os.path.join(g.series_dir, g.files[i]))
            except Exception:                               # counted, the slice is dropped (mask False)
                info["decode_fail"] += 1
                continue
            if got[i].shape != tuple(g.shape_rc):
                del got[i]
                info["decode_fail"] += 1
        pix[slot] = got
        if got:
            win[slot] = _window(list(got.values()), g)
    info["windows"] = {k: [round(a, 3), round(b, 3)] for k, (a, b) in win.items()}

    px = crop_mm / r_px
    t = (np.arange(r_px) - (r_px - 1) / 2) * px
    for (c, j), p in plans.items():
        g = p.g
        dr, dc = g.spacing_rc
        out["inplane"][c, j] = frame.dirs(np.stack([p.u, p.v, p.order]))
        lo, hi = win.get(p.slot, (0.0, 1.0))
        scale = 1.0 / max(hi - lo, 1e-6)
        for s, (i, cen) in enumerate(zip(p.slices, p.centres)):
            img = pix[p.slot].get(int(i))
            if img is None:
                continue
            P = cen[None, None] + t[None, :, None] * p.u + t[:, None, None] * p.v      # [R(row), R(col), 3]
            d = P - g.positions[int(i)]
            samp, valid = _bilinear(img, d @ g.col_dir / dr, d @ g.row_dir / dc)
            v8 = np.clip((samp - lo) * scale, 0, 1) * 255.0
            out["crops"][c, j, s] = np.where(valid, np.round(v8), 0).astype(np.uint8)
            out["mask"][c, j, s] = True
            out["centre_mm"][c, j, s] = frame.points(cen)
            out["valid_frac"][c, j, s] = valid.mean()
    return {**out, "info": info}


def build_study_crops(series: dict[str, str | tuple[str, list[str]]], side: str | None,
                      centres_mm: dict[str, list[float]], **kw) -> dict:
    """Test-time entry: slot -> series dir (or (dir, file list)) + study laterality -> crop arrays.

    Geometry comes from the DICOM headers only (`read_series_geometry`); a series whose headers do not form a single
    parallel stack is treated as absent and counted in info["geometry_fail"]. Slot choice and laterality are the
    caller's (the kernel's `pick_slots` / `lat_of`, as for every other deployed member).
    """
    geoms, fails = {}, {}
    for slot, spec in series.items():
        sdir, files = (spec, None) if isinstance(spec, str) else spec
        try:
            geoms[slot] = read_series_geometry(sdir, files)
        except (ValueError, AttributeError, TypeError, OSError) as exc:
            fails[slot] = f"{type(exc).__name__}: {str(exc)[:120]}"
    res = crops_from_geometries(geoms, side, centres_mm, **kw)
    res["info"]["geometry_fail"] = fails
    return res


# ================================================================================================ crop-size extensions
# NEXT_STEPS_spirit_faithful.md "Crop-size extensions 2026-10-13". Everything below is NEW code: the v1 / v2jl path
# above (`crops_from_geometries`, `build_study_crops`) is untouched and stays byte-identical.
#
# A "part" is a crop cache in the v1 layout whose stacks share ONE pixel shape (S, H, W) but whose compartments may
# each have their own physical box and slab. A compartment's box is given in COMPARTMENT-frame mm along (U, V, W)
# (U = medial->lateral, V = anterior->posterior, W = inferior->superior; LAT_TF mirrored as in v1); a stack's in-plane
# window is the box's extent along the plane's (column, row) axes:
#     sagittal (col V, row W)    coronal (col U, row W)    axial (col U, row V)
# so a tall coronal MCL strip is box (64, 64, 120). Pixel (row i, col j) of slice s sits at
#     centre_mm[s] + (j - (W-1)/2) * (w_mm / W) * inplane[0] + (i - (H-1)/2) * (h_mm / H) * inplane[1]
# with (w_mm, h_mm) = extent_mm[c, j] (stored per study: knee-size scaling makes it study-specific).

@dataclass(frozen=True)
class CompSpec:
    name: str                          # anatomical compartment (the model's compartment id; scales share it)
    centre: tuple[str, ...]            # v1 compartment names whose centres are averaged; () = the frame centre
    slots: tuple[str, ...]             # series slots in J order
    box_mm: tuple[float, float, float]  # extent along compartment-frame (U, V, W)
    slab_mm: float                     # slices within +-slab of the centre (as v1 SLAB_MM)
    localise: bool = True              # apply the per-study joint-line W shift (v2jl rule) to this centre
    size_scale: bool = False           # multiply the in-plane extents by the study's knee-size factor


@dataclass(frozen=True)
class PartSpec:
    name: str
    comps: tuple[CompSpec, ...]
    H: int
    W: int
    S: int
    scale: int                         # the model's scale-embedding id (0 fine, 1 context, 2 whole bone)
    note: str = ""

    @property
    def J(self) -> int:
        return max(len(c.slots) for c in self.comps)


_PLANE_COLS_ROWS = {0: (1, 2), 1: (0, 2), 2: (0, 1)}      # plane -> (column axis, row axis) indices into (U, V, W)


def inplane_extent(box_mm, plane: int, factor: float = 1.0) -> tuple[float, float]:
    ci, ri = _PLANE_COLS_ROWS[plane]
    return float(box_mm[ci]) * factor, float(box_mm[ri]) * factor


# ---- knee-size measure: tibial-plateau / bicondylar width at the joint line (see `plateau_width`)
KS_X_MAX_MM = 70.0
KS_BAND_MM = 1.5          # joint band half-height around the detected joint line
KS_FLANK_MM = (4.0, 14.0)  # marrow flanks above (femur) and below (tibia) the band
KS_MIN_CONTRAST = 12.0
KS_MIN_RUN_MM = 6


def plateau_width(usable: dict[str, SeriesGeometry], frame: KneeFrame, jl_w: float, decode=decode_slice,
                  decoded: dict | None = None) -> tuple[float, str, float, float]:
    """Per-study knee width in mm at the tibiofemoral joint line -> (width, source, medial edge X, lateral edge X).

    On the JL_N_SLICES central coronal slices, per 1 mm column of knee-frame X (|X| < KS_X_MAX_MM): band = mean
    intensity within +-KS_BAND_MM of the joint line, flanks = mean over KS_FLANK_MM above and below. A column is
    "joint" when the band is darker than BOTH flanks by >= KS_MIN_CONTRAST on T1 (bright marrow, dark joint) or
    brighter than both on fat-suppressed fluid. Only bone has marrow on both sides of a cartilage/fluid band, so the
    joint columns span the tibial plateau; width = outermost medial to outermost lateral joint column among runs
    >= KS_MIN_RUN_MM wide. NaN when neither source gives a plausible width (the caller falls back to no scaling).

    MEASURED NOT ROBUST (2026-10-13, 240 random studies, `outputs/smoke_runs/spirit_v3_ks_probe.json`): T1 median
    70.0 mm (p5-p95 52.7-83.0, sd 9.3) vs FS 59.0 (46-74, sd 8.5); on 110 studies with both, T1 - FS median +11.0 mm,
    only 17 % within 5 mm, Pearson r 0.42. The measurement noise (~9 mm) exceeds the anatomical spread it would
    correct (plateau width sd ~6 mm on ~75 mm, i.e. +-8 %), so no knee-size-scaled cache was built; kept for a
    future, better detector (e.g. a learned bone mask)."""
    for slot, mode in JL_SOURCES:
        g = usable.get(slot)
        if g is None or g.n_slices < 3 or int(np.argmax(np.abs(frame.axes @ g.normal))) != 1:
            continue
        d = (g.positions - frame.centre) @ g.normal
        idx = np.sort(np.argsort(np.abs(d), kind="stable")[:JL_N_SLICES])
        xb = np.arange(-KS_X_MAX_MM, KS_X_MAX_MM + 1.0, 1.0)
        acc = np.zeros((3, len(xb)))
        cnt = np.zeros((3, len(xb)))
        planes = []
        for i in idx:
            key = (slot, int(i))
            try:
                img = decoded[key] if decoded is not None and key in decoded else \
                    decode(os.path.join(g.series_dir, g.files[int(i)]))
            except Exception:
                continue
            if img.shape != tuple(g.shape_rc):
                continue
            if decoded is not None:
                decoded[key] = img
            planes.append((img, int(i)))
        if not planes:
            continue
        lo, hi = _window([p for p, _ in planes], g)
        scale = 255.0 / max(hi - lo, 1e-6)
        dr, dc = g.spacing_rc
        sr, sc = max(1, int(round(0.5 / dr))), max(1, int(round(0.5 / dc)))
        for img, i in planes:
            rr, cc = np.meshgrid(np.arange(0, img.shape[0], sr), np.arange(0, img.shape[1], sc), indexing="ij")
            P = g.positions[i][None, None] + rr[..., None] * dr * g.col_dir + cc[..., None] * dc * g.row_dir
            X = frame.points(P)
            v = np.clip((img[rr, cc] - lo) * scale, 0, 255)
            dw = X[..., 2] - jl_w
            reg = np.full(dw.shape, -1)
            reg[np.abs(dw) <= KS_BAND_MM] = 0
            reg[(dw >= KS_FLANK_MM[0]) & (dw <= KS_FLANK_MM[1])] = 1
            reg[(-dw >= KS_FLANK_MM[0]) & (-dw <= KS_FLANK_MM[1])] = 2
            keep = (reg >= 0) & (np.abs(X[..., 0]) <= KS_X_MAX_MM)
            b = np.clip(np.round(X[..., 0][keep] + KS_X_MAX_MM).astype(int), 0, len(xb) - 1)
            np.add.at(acc, (reg[keep], b), v[keep])
            np.add.at(cnt, (reg[keep], b), 1)
        m = np.where(cnt > 3, acc / np.maximum(cnt, 1), np.nan)
        band, up, dn = m
        con = (np.minimum(up, dn) - band) if mode == "dark" else (band - np.maximum(up, dn))
        joint = np.nan_to_num(con, nan=-1e9) >= KS_MIN_CONTRAST
        runs, start = [], None
        for t, on in enumerate(np.append(joint, False)):
            if on and start is None:
                start = t
            elif not on and start is not None:
                if t - start >= KS_MIN_RUN_MM:
                    runs.append((start, t - 1))
                start = None
        if not runs:
            continue
        x0, x1 = xb[runs[0][0]], xb[runs[-1][1]]
        width = float(x1 - x0 + 1.0)
        if 45.0 <= width <= 110.0 and x0 < -10.0 and x1 > 10.0:     # must straddle the notch: both condyles
            return width, slot, float(x0), float(x1)
    return float("nan"), "none", float("nan"), float("nan")


def crops_from_spec(geoms: dict[str, SeriesGeometry], side: str | None, centres_mm: dict[str, list[float]],
                    part: PartSpec, localise: str = "jointline", jl_w: float | None = None,
                    windows: dict[str, tuple[float, float]] | None = None, size_factor: float | None = None,
                    decode=decode_slice) -> dict:
    """One study -> one part's arrays: crops (C, J, S, H, W) uint8, mask, centre_mm (C, J, S, 3), inplane (C, J, 3, 3),
    valid_frac, extent_mm (C, J, 2) = (w_mm, h_mm) per stack.

    Shares the v1 machinery (frame, slice plan, bilinear sampling, intensity rule, joint-line detector):
    * centres: `centres_mm` (the v1 anchor-derived compartment centres) averaged over CompSpec.centre; () = (0, 0, 0)
      (frame centre). localise="jointline" shifts every CompSpec.localise centre along W by (jl_w - mean W of the
      MED_TF/LAT_TF centres), the v2jl rule; ``jl_w`` = a precomputed joint line (e.g. the v2jl cache's jl.npy) or
      None to detect it here.
    * windows: per-slot (lo, hi) intensity windows to reuse (e.g. the v2jl cache's info.jsonl, so every scale of a
      series has the same intensities); a slot without one gets the v1 rule over the slices this part decodes.
    * size_factor: in-plane extents of CompSpec.size_scale compartments are multiplied by it (knee-size scaling).
    """
    if localise not in ("none", "jointline"):
        raise ValueError(f"localise must be 'none' or 'jointline', got {localise!r}")
    C, J, S, H, W = len(part.comps), part.J, part.S, part.H, part.W
    out = {
        "crops": np.zeros((C, J, S, H, W), np.uint8),
        "mask": np.zeros((C, J, S), bool),
        "centre_mm": np.zeros((C, J, S, 3), np.float32),
        "inplane": np.zeros((C, J, 3, 3), np.float32),
        "valid_frac": np.zeros((C, J, S), np.float16),
        "extent_mm": np.zeros((C, J, 2), np.float32),
    }
    info = {"frame_ok": False, "side": side, "dropped_slots": [], "missing_series": 0, "no_slices": 0,
            "decode_fail": 0, "plane_mismatch": 0, "windows": {}, "part": part.name}
    if not geoms:
        info["frame_error"] = "no series with geometry"
        return {**out, "info": info}
    try:
        frame = knee_frame(geoms, side)
    except ValueError as exc:
        info["frame_error"] = str(exc)
        return {**out, "info": info}
    info.update(frame_ok=True, ref_slot=frame.ref_slot, dropped_slots=list(frame.dropped),
                frame_centre=frame.centre.tolist())
    usable = {k: g for k, g in geoms.items() if k not in frame.dropped}
    decoded: dict = {}
    shift_w = 0.0
    if localise == "jointline":
        if jl_w is None:
            jl_w, jl_src, jl_c = joint_line_w(usable, frame, decode, decoded)
            info["jl_detected"] = {"source": jl_src, "contrast": round(float(jl_c), 2)}
        ref_w = 0.5 * (float(centres_mm["MED_TF"][2]) + float(centres_mm["LAT_TF"][2]))
        shift_w = float(jl_w) - ref_w
        out["jl"] = np.array([jl_w, shift_w], np.float32)
        info["jl"] = {"w": round(float(jl_w), 2), "shift_w": round(shift_w, 2)}
    fac = 1.0 if size_factor is None or not np.isfinite(size_factor) else float(size_factor)
    info["size_factor"] = round(fac, 4)

    plans: dict[tuple[int, int], tuple[_SeriesPlan, float, float]] = {}
    for c, cs in enumerate(part.comps):
        A = frame.canonical_axes(mirror_u=cs.name in MIRRORED)
        cxyz = (np.mean([np.asarray(centres_mm[n], float) for n in cs.centre], axis=0) if cs.centre
                else np.zeros(3))
        if cs.localise and shift_w:
            cxyz = cxyz + np.array([0.0, 0.0, shift_w])
        Pc = frame.to_patient(cxyz)
        for j, slot in enumerate(cs.slots):
            g = usable.get(slot)
            if g is None:
                info["missing_series"] += 1
                continue
            p = _plan(g, slot, Pc, A, cs.slab_mm, S)
            info["plane_mismatch"] += int(p.plane != {"SAG": 0, "COR": 1, "AX": 2}[slot.split("_")[0]])
            if len(p.slices) == 0:
                info["no_slices"] += 1
                continue
            w_mm, h_mm = inplane_extent(cs.box_mm, p.plane, fac if cs.size_scale else 1.0)
            plans[(c, j)] = (p, w_mm, h_mm)

    need: dict[str, set[int]] = {}
    for p, _, _ in plans.values():
        need.setdefault(p.slot, set()).update(int(i) for i in p.slices)
    pix: dict[str, dict[int, np.ndarray]] = {}
    win: dict[str, tuple[float, float]] = {}
    for slot, idx in need.items():
        g = usable[slot]
        got = {}
        for i in sorted(idx):
            if (slot, i) in decoded:
                got[i] = decoded[(slot, i)]
                continue
            try:
                got[i] = decode(os.path.join(g.series_dir, g.files[i]))
            except Exception:
                info["decode_fail"] += 1
                continue
            if got[i].shape != tuple(g.shape_rc):
                del got[i]
                info["decode_fail"] += 1
        pix[slot] = got
        if windows is not None and slot in windows:
            win[slot] = (float(windows[slot][0]), float(windows[slot][1]))
        elif got:
            win[slot] = _window(list(got.values()), g)
    info["windows"] = {k: [round(a, 3), round(b, 3)] for k, (a, b) in win.items()}
    info["windows_reused"] = sorted(k for k in win if windows is not None and k in windows)

    for (c, j), (p, w_mm, h_mm) in plans.items():
        g = p.g
        dr, dc = g.spacing_rc
        out["inplane"][c, j] = frame.dirs(np.stack([p.u, p.v, p.order]))
        out["extent_mm"][c, j] = (w_mm, h_mm)
        tc = (np.arange(W) - (W - 1) / 2) * (w_mm / W)
        tr = (np.arange(H) - (H - 1) / 2) * (h_mm / H)
        lo, hi = win.get(p.slot, (0.0, 1.0))
        scale = 1.0 / max(hi - lo, 1e-6)
        for s, (i, cen) in enumerate(zip(p.slices, p.centres)):
            img = pix[p.slot].get(int(i))
            if img is None:
                continue
            P = cen[None, None] + tc[None, :, None] * p.u + tr[:, None, None] * p.v      # [H(row), W(col), 3]
            d = P - g.positions[int(i)]
            samp, valid = _bilinear(img, d @ g.col_dir / dr, d @ g.row_dir / dc)
            v8 = np.clip((samp - lo) * scale, 0, 1) * 255.0
            out["crops"][c, j, s] = np.where(valid, np.round(v8), 0).astype(np.uint8)
            out["mask"][c, j, s] = True
            out["centre_mm"][c, j, s] = frame.points(cen)
            out["valid_frac"][c, j, s] = valid.mean()
    return {**out, "info": info}


def build_study_part(series: dict[str, str | tuple[str, list[str]]], side: str | None,
                     centres_mm: dict[str, list[float]], part: PartSpec, **kw) -> dict:
    """Test-time entry for a part (header-only geometry, as `build_study_crops`)."""
    geoms, fails = {}, {}
    for slot, spec in series.items():
        sdir, files = (spec, None) if isinstance(spec, str) else spec
        try:
            geoms[slot] = read_series_geometry(sdir, files)
        except (ValueError, AttributeError, TypeError, OSError) as exc:
            fails[slot] = f"{type(exc).__name__}: {str(exc)[:120]}"
    res = crops_from_spec(geoms, side, centres_mm, part, **kw)
    res["info"]["geometry_fail"] = fails
    return res


# ---- the parts built on 2026-10-13 (physical sizes: NEXT_STEPS_spirit_faithful.md "Crop-size extensions")
# mm/px kept <= ~0.33 wherever a compartment reads fine structure; the whole-bone view trades detail (0.52 mm/px)
# for field (176 mm, the acquired FOV's p75 height) because contusions / fractures are large, diffuse signals.
PART_SPECS: dict[str, PartSpec] = {
    "big336": PartSpec("big336", (
        CompSpec("NOTCH", ("NOTCH",), ("SAG_FLUID_FS", "SAG_FLUID_NOFS", "COR_FLUID_FS"), (96.0, 96.0, 96.0), 24.0),
        CompSpec("POST", ("POST",), ("AX_FLUID_FS", "SAG_FLUID_FS"), (90.0, 90.0, 90.0), 30.0),
        CompSpec("PF", ("PF",), ("AX_FLUID_FS", "SAG_FLUID_FS"), (100.0, 100.0, 100.0), 30.0)),
        H=336, W=336, S=16, scale=0,
        note="NOTCH 96 mm (0.286 mm/px), POST 90 (0.268), PF 100 (0.298) at 336 px; slab 24/30/30 mm, S 16"),
    "mclcor": PartSpec("mclcor", (
        CompSpec("MCL", ("MCL",), ("COR_FLUID_FS",), (64.0, 64.0, 120.0), 24.0),),
        H=364, W=196, S=12, scale=0,
        note="MCL coronal tall strip 64 mm (U) x 120 mm (W) at 196 x 364 px (0.327 x 0.330 mm/px), slab 24"),
    "ctx128": PartSpec("ctx128", tuple(CompSpec(n, (n,), slots, (128.0, 128.0, 128.0), SLAB_MM)
                                       for n, _, slots in COMPARTMENTS),
                       H=224, W=224, S=12, scale=1,
                       note="every v1 compartment at 128 mm / 224 px (0.571 mm/px), same centres, slab and slices "
                            "as the 64 mm v2jl crops (the context level of the two-scale pyramid)"),
    "bone": PartSpec("bone", (
        CompSpec("BONE", (), ("COR_FLUID_FS", "SAG_FLUID_FS"), (176.0, 176.0, 176.0), 56.0, localise=False),),
        H=336, W=336, S=24, scale=2,
        note="whole-bone views: one coronal + one sagittal FS stack, 176 x 176 mm at 336 px (0.524 mm/px), centred "
             "on the study frame (the FOV centre, so the acquired femur/tibia extent is used), slab +-56 mm, S 24"),
}

# A view = the parts one model reads. {"ref": <existing v1-layout cache>, "keep": {compartment: "*" | [slots]}}
# reuses a built cache read-only (optionally a subset of its stacks); a string is a part built under the view dir.
VIEWS: dict[str, list] = {
    "v3sz": [{"ref": "spirit_crops_v2jl", "keep": {"MED_TF": "*", "LAT_TF": "*", "MCL": ["AX_FLUID_FS"]},
              "scale": 0, "name": "fine64"}, "big336", "mclcor"],
    "v3ms": [{"ref": "spirit_crops_v2jl", "scale": 0, "name": "fine64"}, "ctx128"],
    "v3bone": [{"ref": "spirit_crops_v2jl", "scale": 0, "name": "fine64"}, "bone"],
}
