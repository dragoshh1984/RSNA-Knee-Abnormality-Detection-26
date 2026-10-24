"""Cross-series consistency arms of NEXT_STEPS_xview_pairs.md (tamandua, banteng, kiang, bettong, jerboa,
hellbender, kowari, ringtail), for both bases of `StudyNetV2`: `-cls` (triplet CLS readout) and `-wmil`
(window-MIL).

Nothing here is imported by `v2model` unless an xview flag is ON (the import there is lazy), so every existing
model, checkpoint and Kaggle kit is untouched by this file.

Sections
  1. RNG replay        -- recover the affine `augment` draws WITHOUT consuming the global RNG.
  2. Geometry          -- per-patch patient coordinates for `cache/dualstage_24sl_336px` tokens, in a study-centred
                          canonical frame (lift3d S4/S9 conventions; right knees mirrored like normalise_laterality).
  3. Neighbour index   -- <= K tokens of OTHER present series within r mm (through-plane scaled by slab thickness),
                          hellbender anchor projection, kowari / ringtail sampling. CPU torch.
  4. Modules           -- 3D RoPE, CrossSeriesBlock (kiang/bettong), PosMLP (jerboa), Hellbender, aux heads.
  5. Losses            -- tamandua consistency, aux window-MIL BCE, kowari InfoNCE, ringtail SmoothAP, anchor.
  6. XviewAux          -- trainer-side orchestrator: EMA teacher, frozen-tail anchor, aux modules, diagnostics.
  7. Synthetic geometry for CPU smoke tests (no data).

CONVENTIONS (read the code they mirror before changing any of them)
* Token order inside the model: series n (row-major over (study, slot) of the PRESENT mask the model receives),
  triplet t (0..K-1), patch p = row * 24 + col. Flat token id = n * K * 576 + t * 576 + p. This is exactly
  `patch.reshape(n, k * 576, d)` in `StudyNetV2._forward_window_mil`.
* A token's position = centre of its patch on the CENTRE channel's DICOM slice (lift3d.window_coords, S9), after
  undoing the per-image affine `augment` (theta replayed, section 1). Tokens whose source pixel falls outside the
  336 px image (border-padded by the zoom/shift) have `ok = False`.
* Canonical mm: X = (P - frame.centre) @ frame.axes.T, then X[0] *= -1 for right knees (= lift3d `patient_to_grid`
  without the 4.5 mm scaling / 15.5 offset). Distances are frame-free; RoPE / jerboa / hellbender read X.
* Slab thickness of a triplet = |k(d_ch2) - k(d_ch0)| + slice gap (the 3 DICOM slices the triplet's channels hold;
  a padded triplet whose channels repeat one slice has slab = gap).
* Scaled distance from a query point X to a key token c of series B (normal n_B, in-plane token pitch p_B, slab t_c):
      e = X - X_c,  e_n = e . n_B,  e_p^2 = |e|^2 - e_n^2,  d = sqrt(e_p^2 + (e_n * p_B / t_c)^2)
  i.e. one slab thickness through-plane costs one in-plane pitch. `slab_only` additionally requires |e_n| <= t_c / 2
  ("inside the slab", tamandua / ringtail). This is OUR reading of "through-plane distance scaled by slab thickness";
  it is recorded as such in the doc.
"""

from __future__ import annotations

from .queries import GEOMETRY_ROWS

import copy
import math
import time
from dataclasses import dataclass, field, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .window_mil import max_over_series, topk_prob_pool

PATCH = 14
IMG = 336                             # in-plane size of the 2D cache; set_image_size() changes it per process
TOK = IMG // PATCH                    # 24
TPI = TOK * TOK                       # tokens per image, 576


def set_image_size(img: int) -> None:
    """Point the token geometry at a 2D cache of ``img`` px (token grid img / PATCH).

    Every function here reads IMG / TOK / TPI at call time, so one call before the first geometry is built is
    enough. `XviewGeometry.from_manifest` calls it from the manifest's recorded ``img``; the deploy path
    (`xview_deploy.geometry_for_chunk`) from the adopted pixel group. Default 336 = every existing arm."""
    global IMG, TOK, TPI
    img = int(img)
    if img <= 0 or img % PATCH:
        raise ValueError(f"image size {img} is not a positive multiple of the patch ({PATCH})")
    IMG, TOK, TPI = img, img // PATCH, (img // PATCH) ** 2
PLANES = ("Sagittal", "Coronal", "Axial")
FS_SLOTS = ("SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS")


def _slots() -> tuple[tuple[str, str], ...]:
    """(slot name, plane) in the 2D-cache slot order. Lazy: rsna_baseline is only needed when xview is on."""
    from rsna_baseline.config import SLOTS
    return tuple((s[0], s[1]) for s in SLOTS)


# ============================================================================ 1. RNG replay
def rng_snapshot(dev: torch.device) -> torch.Tensor:
    """State of the generator `augment` draws from (CUDA on GPU, CPU otherwise). Reading it consumes nothing."""
    return torch.cuda.get_rng_state(dev) if dev.type == "cuda" else torch.get_rng_state()


def replay_affine_theta(state: torch.Tensor, n: int, dev: torch.device, augmod) -> torch.Tensor:
    """-> (n, 2, 3) float32: the affine thetas `rsna_baseline.train.augment.augment` drew from `state`.

    Replays the first four draws of `augment` op for op (rot, sc, tx, ty; same sizes, same order, same module
    globals read at call time) inside `torch.random.fork_rng`, so the global generator is exactly where
    `augment` left it when this returns. The smoke check (`scripts/xview_step0_check.py --mode synthetic`)
    reconstructs the warped pixels from the replayed theta and requires bit equality with `augment`.
    """
    devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        if dev.type == "cuda":
            torch.cuda.set_rng_state(state, dev)
        else:
            torch.set_rng_state(state)
        rot = (torch.rand(n, device=dev) - 0.5) * 2 * (augmod.AUG_ROT_DEG * np.pi / 180)
        sc = getattr(augmod, "AUG_SCALE_LO", 1.0) + torch.rand(n, device=dev) * augmod.AUG_SCALE
        tx = (torch.rand(n, device=dev) - 0.5) * 2 * augmod.AUG_SHIFT
        ty = (torch.rand(n, device=dev) - 0.5) * 2 * augmod.AUG_SHIFT
        if getattr(augmod, "AUG_P_ROT", 1.0) < 1.0:
            rot = rot * (torch.rand(n, device=dev) < augmod.AUG_P_ROT)
        if getattr(augmod, "AUG_P_SCALE", 1.0) < 1.0:
            sc = torch.where(torch.rand(n, device=dev) < augmod.AUG_P_SCALE, sc, torch.ones_like(sc))
        cos, sin = torch.cos(rot) / sc, torch.sin(rot) / sc
        theta = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, ty
    return theta


def build_fresh(seed: int, ctor):
    """Construct new modules with their own seed WITHOUT advancing the global CPU generator.

    Every xview module is built through this, which is what keeps (a) the base modules' initialisation and
    (b) every later CPU draw identical to the flags-off model built from the same seed.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return ctor()


# ============================================================================ 2. Geometry
@dataclass(frozen=True)
class SeriesPose:
    """One slot-series' header geometry + how the 2D cache cropped / mirrored / re-ordered it (patient mm)."""
    pos: np.ndarray            # (n_slices, 3) ImagePositionPatient, ordered along +normal
    row_dir: np.ndarray        # (3,) direction of increasing column
    col_dir: np.ndarray        # (3,) direction of increasing row
    normal: np.ndarray         # (3,)
    dr: float
    dc: float
    r0: int
    c0: int
    h: int
    w: int
    flip_x: bool               # right knee, coronal / axial: the cache image is h-flipped
    d_of_cache: np.ndarray     # (24,) DICOM slice held at each 2D-cache index (reversed for right sagittal)
    slice_k: np.ndarray        # (n_slices,) through-plane coordinate, mm
    gap: float
    plane: int                 # index into PLANES


@dataclass(frozen=True)
class StudyFrame:
    centre: np.ndarray         # (3,)
    axes: np.ndarray           # (3, 3) rows U, V, W
    mirror: bool               # right knee: U negated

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


class XviewGeometry:
    """Per-(study row, slot) poses for the rows of the 2D cache, built once and shared by every fold.

    Presence follows the 2D cache (`mask.npy`) exactly - that is what the model sees. Slots that
    `lift3d.lift.study_frame` drops (mixed-position studies, 8 studies / 18 slots measured) and studies whose frame
    cannot be built keep their pixels in the model but have NO geometry: their tokens get `ok = False`, no
    neighbours, no RoPE rotation, no jerboa term, no hellbender sample. Counts are logged, never silent.
    """

    def __init__(self, poses: dict[tuple[int, int], SeriesPose], frames: list[StudyFrame | None],
                 M: np.ndarray, ND: np.ndarray, seed: int = 2026, stats: dict | None = None) -> None:
        self.poses, self.frames, self.M, self.ND = poses, frames, M, ND
        self.stats = dict(stats or {})
        n = len(frames)
        rng = np.random.default_rng([int(seed), 7919])        # isolated: never the trainer's generators
        perm = rng.permutation(n)
        fixed = np.nonzero(perm == np.arange(n))[0]
        for a in fixed:                                         # derangement: nobody is its own partner
            b = (a + 1) % n
            perm[a], perm[b] = perm[b], perm[a]
        self.partner = perm

    @classmethod
    def from_manifest(cls, manifest_dir, uids: list[str], M: np.ndarray, ND: np.ndarray, seed: int = 2026,
                      log=print) -> "XviewGeometry":
        from lift3d import manifest as lman
        from lift3d.lift import study_frame
        from lift3d.window_coords import cache_to_dicom

        t0 = time.time()
        man = lman.load(manifest_dir)
        set_image_size(int(man.meta.get("img", 336)))
        slot_idx = {name: j for j, (name, _) in enumerate(_slots())}
        poses: dict[tuple[int, int], SeriesPose] = {}
        frames: list[StudyFrame | None] = [None] * len(uids)
        n_fail, n_dropped, missing = 0, 0, []
        for i, u in enumerate(uids):
            try:
                series, frame, dropped = study_frame(man, u)
            except ValueError as exc:
                n_fail += 1
                log(f"  xview geometry: study {u} has no frame ({exc}); its tokens get no geometry")
                continue
            n_dropped += len(dropped)
            frames[i] = StudyFrame(np.asarray(frame.centre, float), np.asarray(frame.axes, float),
                                   frame.side == "R")
            for name, ss in series.items():
                g = ss.geom
                band = man.band_idx[ss.series_idx]
                poses[(i, slot_idx[name])] = SeriesPose(
                    pos=np.asarray(g.positions, float), row_dir=np.asarray(g.row_dir, float),
                    col_dir=np.asarray(g.col_dir, float), normal=np.asarray(g.normal, float),
                    dr=float(g.spacing_rc[0]), dc=float(g.spacing_rc[1]), r0=ss.r0, c0=ss.c0, h=ss.h, w=ss.w,
                    flip_x=(ss.side == "R" and ss.plane in ("Coronal", "Axial")),
                    d_of_cache=np.asarray(cache_to_dicom(band, ss.side, ss.plane), np.int64),
                    slice_k=np.asarray(g.slice_k, float), gap=float(g.slice_gap), plane=PLANES.index(ss.plane))
            for s in range(M.shape[1]):
                if M[i, s] > 0.5 and (i, s) not in poses and _slots()[s][0] not in dropped:
                    missing.append((u, _slots()[s][0]))
            if M[i].max() > 0.5 and (ND[i][M[i] > 0.5] <= 0).any():
                raise ValueError(f"study {u}: a present slot has n_distinct <= 0")
        if missing:
            raise ValueError(f"{len(missing)} present 2D-cache slot-series are absent from the manifest, e.g. "
                             f"{missing[:3]} - the manifest and the cache disagree; refusing to guess")
        stats = {"n_studies": len(uids), "n_poses": len(poses), "n_frame_fail": n_fail,
                 "n_slots_dropped_mixed_position": n_dropped, "img": IMG, "token_grid": TOK,
                 "seconds": round(time.time() - t0, 1)}
        log(f"  xview geometry: {stats}")
        return cls(poses, frames, M, ND, seed, stats)

    @classmethod
    def from_series_manifest(cls, manifest_dir, uids: list[str], rows: np.ndarray, series_table, M: np.ndarray,
                             ND: np.ndarray, seed: int = 2026, log=print) -> "XviewGeometry":
        """Poses keyed by (study row, COLUMN) of the every-series study tables (`series_data.SeriesStudyTables`):
        ``rows`` (n_study, S_w) series rows (-1 absent), ``series_table`` the series cache's series.csv.

        The manifest must be the every-series one (`scripts/lift3d_manifest.py --series-cache`), whose series_idx is
        the cache's series row. The study frame is built from the SLOT series exactly as `from_manifest` builds it
        (`lift3d.lift.study_frame` skips the non-slot rows), so a slot series gets the identical pose under both
        constructors. An extra (non-slot) series gets a pose in that frame when its own header geometry is usable
        and its crop centre lies within `MAX_SLOT_OFFSET_MM` of the frame's reference slot (the mixed-position rule
        `study_frame` applies to slots); otherwise it keeps its pixels and gets `ok = False` tokens. Counted.
        """
        from lift3d import manifest as lman
        from lift3d.lift import MAX_SLOT_OFFSET_MM, SlotSeries, crop_centre, study_frame
        from lift3d.window_coords import cache_to_dicom

        t0 = time.time()
        man = lman.load(manifest_dir)
        set_image_size(int(man.meta.get("img", 336)))
        if len(man.series) != len(series_table) or not (
                man.series["series_uid"].astype(str).to_numpy() == series_table["series_uid"].astype(str).to_numpy()
        ).all():
            raise ValueError(f"{manifest_dir} is not the every-series manifest of this series cache "
                             f"({len(man.series)} vs {len(series_table)} rows, or a different row order)")

        def pose_of(ss) -> SeriesPose:
            g = ss.geom
            band = man.band_idx[ss.series_idx]
            return SeriesPose(
                pos=np.asarray(g.positions, float), row_dir=np.asarray(g.row_dir, float),
                col_dir=np.asarray(g.col_dir, float), normal=np.asarray(g.normal, float),
                dr=float(g.spacing_rc[0]), dc=float(g.spacing_rc[1]), r0=ss.r0, c0=ss.c0, h=ss.h, w=ss.w,
                flip_x=(ss.side == "R" and ss.plane in ("Coronal", "Axial")),
                d_of_cache=np.asarray(cache_to_dicom(band, ss.side, ss.plane), np.int64),
                slice_k=np.asarray(g.slice_k, float), gap=float(g.slice_gap), plane=PLANES.index(ss.plane))

        poses: dict[tuple[int, int], SeriesPose] = {}
        frames: list[StudyFrame | None] = [None] * len(uids)
        cnt = {"n_frame_fail": 0, "slot_dropped_mixed_position": 0, "slot_no_geometry": 0, "extra_posed": 0,
               "extra_no_geometry": 0, "extra_far_from_frame": 0, "extra_in_failed_frame": 0}
        sr = man.series
        for i, u in enumerate(uids):
            present = [(s, int(rows[i, s])) for s in range(rows.shape[1]) if rows[i, s] >= 0 and M[i, s] > 0.5]
            if M[i].max() > 0.5 and (ND[i][M[i] > 0.5] <= 0).any():
                raise ValueError(f"study {u}: a present series has n_distinct <= 0")
            try:
                slot_series, frame, dropped = study_frame(man, u)
            except ValueError as exc:
                cnt["n_frame_fail"] += 1
                cnt["extra_in_failed_frame"] += sum(1 for _, r in present if not sr.at[r, "slot"])
                log(f"  xview geometry: study {u} has no frame ({exc}); its tokens get no geometry")
                continue
            frames[i] = StudyFrame(np.asarray(frame.centre, float), np.asarray(frame.axes, float), frame.side == "R")
            ref_c = crop_centre(slot_series[frame.ref_slot])
            for s, r in present:
                if sr.at[r, "study"] != u:
                    raise ValueError(f"series row {r} belongs to {sr.at[r, 'study']}, not {u}")
                name = sr.at[r, "slot"]
                if name:
                    if name in slot_series:
                        poses[(i, s)] = pose_of(slot_series[name])
                    elif name in dropped:
                        cnt["slot_dropped_mixed_position"] += 1
                    else:
                        cnt["slot_no_geometry"] += 1
                    continue
                if not bool(sr.at[r, "geom_ok"]):
                    cnt["extra_no_geometry"] += 1
                    continue
                side = sr.at[r, "side"]
                ss = SlotSeries(series_idx=r, slot="", plane=sr.at[r, "plane"],
                                side=side if side in ("L", "R") else None, geom=man.geometry(r),
                                r0=int(sr.at[r, "r0"]), c0=int(sr.at[r, "c0"]), h=int(sr.at[r, "h"]),
                                w=int(sr.at[r, "w"]), offset=int(sr.at[r, "offset"]))
                if np.linalg.norm(crop_centre(ss) - ref_c) > MAX_SLOT_OFFSET_MM:
                    cnt["extra_far_from_frame"] += 1
                    continue
                poses[(i, s)] = pose_of(ss)
                cnt["extra_posed"] += 1
        n_present = int((M > 0.5).sum())
        stats = {"n_studies": len(uids), "n_present_series": n_present, "n_poses": len(poses),
                 "n_present_without_geometry": n_present - len(poses), **cnt, "seconds": round(time.time() - t0, 1)}
        log(f"  xview geometry (every-series manifest): {stats}")
        return cls(poses, frames, M, ND, seed, stats)

    # ------------------------------------------------------------------ per batch
    def batch_geometry(self, sel: np.ndarray, centres: np.ndarray, theta: np.ndarray | None,
                       present: np.ndarray, k: int, partner: bool = False,
                       cols: np.ndarray | None = None) -> "BatchGeometry":
        """Coordinates of every token the model will see for this batch.

        ``sel`` (B,) cache rows; ``centres`` (B, S, K) triplet centres as `v2data.triplet_centres` returned them
        (filled by `load_triplets(..., centres_out=)`); ``theta`` (B*S*K, 2, 3) replayed affine or None (eval);
        ``present`` (B, S) bool - the mask the MODEL receives (after slot dropout), which fixes the series order;
        ``partner`` - bettong: coordinates from another study's geometry (`self.partner`);
        ``cols`` (B, S) - every-series data path: batch column (b, s) is column ``cols[b, s]`` of the study tables
        the poses / ND are keyed by (None = the column IS the slot, as before).
        """
        if cols is not None and partner:
            raise ValueError("bettong (partner geometry) is a slot-keyed control; not wired for the series path")
        B, S = present.shape
        yy, xx = np.meshgrid(np.arange(TOK), np.arange(TOK), indexing="ij")
        xo = (PATCH * xx.ravel() + 6.5 + 0.5) / IMG * 2 - 1           # normalised output coords of patch centres
        yo = (PATCH * yy.ravel() + 6.5 + 0.5) / IMG * 2 - 1
        rows = [(b, s) for b in range(B) for s in range(S) if present[b, s]]
        N, W = len(rows), k * TPI
        xyz = np.zeros((N, k, TPI, 3), np.float32)
        ok = np.zeros((N, k, TPI), bool)
        O = np.zeros((N, k, 3)); Rd = np.zeros((N, 3)); Cd = np.zeros((N, 3)); Nd = np.zeros((N, 3))
        geo = np.zeros((N, 6))                                        # dr, dc, r0, c0, h, w
        flip = np.zeros(N, bool); valid = np.zeros(N, bool)
        slab = np.ones((N, k)); pitch = np.ones(N)
        tinv = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (N, k, 1, 1))
        study = np.array([r[0] for r in rows], np.int64)
        slot = np.array([r[1] for r in rows], np.int64)
        plane = np.zeros(N, np.int64)
        for n, (b, s) in enumerate(rows):
            i = int(sel[b])
            sg = s if cols is None else int(cols[b, s])
            if sg < 0:
                raise ValueError(f"batch row {b} column {s}: present but no study-table column")
            nd = int(self.ND[i, sg])
            pose, frame = self.poses.get((i, sg)), self.frames[i]
            if partner:
                j = int(self.partner[i])
                pose = self.poses.get((j, s), pose)
                frame = self.frames[j]
            if pose is None or frame is None or nd <= 0:
                continue
            cs = np.asarray(centres[b, s, :k], np.int64)
            if (cs < 0).any():
                raise ValueError(f"batch row {b} slot {s}: present but no triplet centres recorded")
            lo = np.maximum(0, np.minimum(cs - 1, nd - 3)) if nd >= 3 else np.zeros(k, np.int64)
            tri = np.clip(lo[:, None] + np.arange(3)[None], 0, nd - 1)
            dic = pose.d_of_cache[tri]                                 # (K, 3)
            dcen = dic[:, 1]
            slab[n] = np.abs(pose.slice_k[dic[:, 2]] - pose.slice_k[dic[:, 0]]) + pose.gap
            if theta is not None:
                th = theta[b * S * k + s * k: b * S * k + s * k + k].astype(float)      # (K, 2, 3)
                xin = th[:, 0, 0, None] * xo + th[:, 0, 1, None] * yo + th[:, 0, 2, None]
                yin = th[:, 1, 0, None] * xo + th[:, 1, 1, None] * yo + th[:, 1, 2, None]
                A = th[:, :, :2]
                Ai = np.linalg.inv(A)
                tinv[n, :, :, :2] = Ai
                tinv[n, :, :, 2] = -(Ai @ th[:, :, 2:]).squeeze(-1)
            else:
                xin, yin = np.broadcast_to(xo, (k, TPI)), np.broadcast_to(yo, (k, TPI))
            x336 = (xin + 1) * IMG / 2 - 0.5
            y336 = (yin + 1) * IMG / 2 - 0.5
            inside = (x336 >= -0.5) & (x336 <= IMG - 0.5) & (y336 >= -0.5) & (y336 <= IMG - 0.5)
            if pose.flip_x:
                x336 = (IMG - 1) - x336
            row = (y336 + 0.5) * pose.h / IMG - 0.5 + pose.r0
            col = (x336 + 0.5) * pose.w / IMG - 0.5 + pose.c0
            P = (pose.pos[dcen][:, None, :] + col[..., None] * pose.dc * pose.row_dir
                 + row[..., None] * pose.dr * pose.col_dir)
            xyz[n] = frame.points(P)
            ok[n] = inside
            O[n] = frame.points(pose.pos[dcen])
            Rd[n], Cd[n], Nd[n] = frame.dirs(pose.row_dir), frame.dirs(pose.col_dir), frame.dirs(pose.normal)
            geo[n] = (pose.dr, pose.dc, pose.r0, pose.c0, pose.h, pose.w)
            flip[n], valid[n], plane[n] = pose.flip_x, True, pose.plane
            pitch[n] = 0.5 * (PATCH * pose.h / IMG * pose.dr + PATCH * pose.w / IMG * pose.dc)
        f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))          # noqa: E731
        return BatchGeometry(
            B=B, S=S, K=k, W=W, study=torch.from_numpy(study), slot=torch.from_numpy(slot),
            plane=torch.from_numpy(plane), xyz=f32(xyz.reshape(N * W, 3)), ok=torch.from_numpy(ok.reshape(-1)),
            O=f32(O), R=f32(Rd), C=f32(Cd), Nrm=f32(Nd), geo=f32(geo), flip=torch.from_numpy(flip),
            valid=torch.from_numpy(valid), slab=f32(slab), pitch=f32(pitch), tinv=f32(tinv))

    # ------------------------------------------------------------------ hellbender anchors
    def anchor_positions(self, rows: np.ndarray, n_anchor: int = 256, stride: int = 3, grid_n: int = 32,
                         voxel_mm: float = 4.5, min_series: int = 2) -> np.ndarray:
        """(n_anchor, 3) canonical mm: the stride-`stride` lattice points of the 32^3 / 4.5 mm grid most often
        covered by >= `min_series` series' cached band footprints, over the TRAINING rows `rows` only.

        Our reading of "256 learned anchors on the coverage-masked 32^3 grid": anchor POSITIONS are a fixed
        coverage-ranked lattice subset (13.5 mm spacing at stride 3), anchor EMBEDDINGS are learned; per study,
        anchors no series covers are masked. Geometry only (no labels), so no fold leakage either way.
        """
        idx = np.arange(stride // 2, grid_n, stride)
        a = (idx - (grid_n - 1) / 2) * voxel_mm
        lat = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
        count = np.zeros(len(lat)); n_used = 0
        for i in rows:
            frame = self.frames[int(i)]
            if frame is None:
                continue
            P = frame.to_patient(lat)
            cov = np.zeros(len(lat), np.int64)
            for s in range(self.M.shape[1]):
                pose = self.poses.get((int(i), s))
                if pose is None or self.M[int(i), s] <= 0.5:
                    continue
                v = P - pose.pos[0]
                col, row = v @ pose.row_dir / pose.dc, v @ pose.col_dir / pose.dr
                kq = P @ pose.normal
                band = pose.slice_k[pose.d_of_cache]
                inside = ((kq >= band.min() - pose.gap / 2) & (kq <= band.max() + pose.gap / 2)
                          & (row >= pose.r0 - 0.5) & (row <= pose.r0 + pose.h - 0.5)
                          & (col >= pose.c0 - 0.5) & (col <= pose.c0 + pose.w - 0.5))
                cov += inside
            count += cov >= min_series
            n_used += 1
        if n_used == 0:
            raise ValueError("anchor_positions: no training study has a frame")
        order = np.lexsort((np.linalg.norm(lat, axis=1), -count))      # most covered first, ties -> central
        if len(lat) < n_anchor:
            raise ValueError(f"lattice has {len(lat)} points < {n_anchor} anchors; lower --xv-hb-stride")
        pick = order[:n_anchor]
        self.stats["hb_anchor_min_cover_frac"] = float(count[pick].min() / n_used)
        return lat[pick].astype(np.float32)


@dataclass
class BatchGeometry:
    """CPU tensors for one batch, series in MODEL order. See `XviewGeometry.batch_geometry`."""
    B: int
    S: int
    K: int
    W: int
    study: torch.Tensor        # (N,) batch row
    slot: torch.Tensor         # (N,)
    plane: torch.Tensor        # (N,)
    xyz: torch.Tensor          # (N*W, 3) canonical mm
    ok: torch.Tensor           # (N*W,) bool
    O: torch.Tensor            # (N, K, 3) canonical position of pixel (0, 0) of each triplet's centre slice
    R: torch.Tensor            # (N, 3) canonical row_dir (increasing column)
    C: torch.Tensor            # (N, 3) canonical col_dir (increasing row)
    Nrm: torch.Tensor          # (N, 3) canonical normal
    geo: torch.Tensor          # (N, 6) dr, dc, r0, c0, h, w
    flip: torch.Tensor         # (N,) bool
    valid: torch.Tensor        # (N,) bool: series has geometry
    slab: torch.Tensor         # (N, K) mm
    pitch: torch.Tensor        # (N,) mm per token in-plane (mean of row / column pitch)
    tinv: torch.Tensor         # (N, K, 2, 3) inverse affine: input-normalised -> output-normalised

    @property
    def N(self) -> int:
        return int(self.study.shape[0])

    def to(self, dev: torch.device) -> "BatchGeometry":
        return BatchGeometry(**{f.name: (getattr(self, f.name).to(dev) if torch.is_tensor(getattr(self, f.name))
                                         else getattr(self, f.name)) for f in fields(self)})


def mirror_token_geometry(g: BatchGeometry, mirror: np.ndarray,
                          negate_u: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(xyz, ok) of `g` for studies whose IMAGES were mirrored by `train_v2_folds.mirror_bag` / `mirror_imgs`.

    ``mirror`` (B,) bool over batch rows. The image mirror runs AFTER the affine augment, on the model's output
    images, so it is a pure permutation of a series' output tokens: coronal / axial slots flip the width (patch
    column c -> 23 - c; the patch-centre grid 14c + 6.5 is symmetric about 167.5, so the map is exact), sagittal slots
    reverse the triplet order and the 3 channels (triplet t -> K-1-t; the centre channel, which fixes a token's
    position, stays the centre). A mirrored token therefore shows exactly the anatomy of its permuted plain token,
    and it is placed where that anatomy would sit in a RIGHT knee: canonical U negated (StudyFrame.mirror). Slot
    planes follow the 2D-cache slot order (`_slots()`), the same rule the image mirror uses.

    ``negate_u=False`` (`--mirror-geom reorder`, 2026-10-12): the SAME permutation, but the canonical U is NOT
    negated, so every mirrored token keeps the canonical (left-knee) position of the anatomy it actually shows. The
    image is still the mirror of the knee (appearance, pixel layout), but medial anatomy stays at medial coordinates
    and therefore on the medial anchors. Motivation: the default (`negate`) places mirrored medial anatomy on the
    LATERAL anchors while the side labels are kept (no swap), which measurably hurt the lateral findings (kokako
    Lateral Meniscus -0.029). Note what reorder is NOT: keeping each token's own plain xyz without the permutation
    would place the anatomy of column 23-c at column c's position, i.e. approximately the same U flip as `negate`.

    Only xyz / ok are mirrored; every other BatchGeometry field stays the plain view's, so callers must refuse any
    consumer of O / R / C / Nrm / tinv / slab (kiang, hellbender, tamandua, kowari, ringtail). The query rows read
    xyz / ok only.
    """
    mirror = np.asarray(mirror, bool)
    if mirror.shape != (g.B,):
        raise ValueError(f"mirror has shape {mirror.shape}, batch has {g.B} studies")
    planes = [p for _, p in _slots()]
    if g.S != len(planes):
        raise ValueError(f"mirror needs the {len(planes)}-slot cache order, batch has S={g.S}")
    xyz = g.xyz.reshape(g.N, g.K, TOK, TOK, 3).clone()
    ok = g.ok.reshape(g.N, g.K, TOK, TOK).clone()
    for n in np.nonzero(mirror[g.study.numpy()])[0].tolist():
        plane = planes[int(g.slot[n])]
        if plane == "Sagittal":
            xyz[n], ok[n] = xyz[n].flip(0), ok[n].flip(0)
        elif plane in ("Coronal", "Axial"):
            xyz[n], ok[n] = xyz[n].flip(2), ok[n].flip(2)
        else:
            raise ValueError(f"slot {int(g.slot[n])} has plane {plane!r}; no mirror rule")
        if negate_u:
            xyz[n, ..., 0] = -xyz[n, ..., 0]
    return xyz.reshape(g.N * g.W, 3), ok.reshape(-1)


# ============================================================================ 3. Neighbour index & sampling
def project_pairs(g: BatchGeometry, n: torch.Tensor, t: torch.Tensor, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Points X (P, 3) onto series n (P,), triplet t (P,) -> fractional OUTPUT patch coords (row, col) (P,), (P,)."""
    v = X - g.O[n, t]
    dr, dc, r0, c0, h, w = g.geo[n].unbind(-1)
    col = (v * g.R[n]).sum(-1) / dc
    row = (v * g.C[n]).sum(-1) / dr
    y = (row - r0 + 0.5) * IMG / h - 0.5
    x = (col - c0 + 0.5) * IMG / w - 0.5
    x = torch.where(g.flip[n], (IMG - 1) - x, x)
    xin, yin = (x + 0.5) / IMG * 2 - 1, (y + 0.5) / IMG * 2 - 1
    ti = g.tinv[n, t]                                                    # (P, 2, 3)
    xo = ti[:, 0, 0] * xin + ti[:, 0, 1] * yin + ti[:, 0, 2]
    yo = ti[:, 1, 0] * xin + ti[:, 1, 1] * yin + ti[:, 1, 2]
    pc = ((xo + 1) * IMG / 2 - 0.5 + 0.5) / PATCH - 0.5
    pr = ((yo + 1) * IMG / 2 - 0.5 + 0.5) / PATCH - 0.5
    return pr, pc


def project_to_token(g: BatchGeometry, n: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Nearest token of series n (P,) whose slab contains X (P, 3); -1 when none (outside every slab / image)."""
    out = torch.full((X.shape[0],), -1, dtype=torch.long)
    good = g.valid[n]
    if not bool(good.any()):
        return out
    en = ((X[:, None, :] - g.O[n]) * g.Nrm[n][:, None, :]).sum(-1)       # (P, K)
    inside = en.abs() <= g.slab[n] / 2
    score = torch.where(inside, en.abs(), torch.full_like(en, float("inf")))
    t = score.argmin(1)
    hit = inside.any(1) & good
    pr, pc = project_pairs(g, n, t, X)
    r, c = pr.round().long(), pc.round().long()
    hit &= (r >= 0) & (r < TOK) & (c >= 0) & (c < TOK)
    tid = n * g.W + t * TPI + r.clamp(0, TOK - 1) * TOK + c.clamp(0, TOK - 1)
    hit &= g.ok[tid.clamp(0, g.ok.shape[0] - 1)]
    out[hit] = tid[hit]
    return out


def neighbour_index(g: BatchGeometry, radius_mm: float, k_max: int, slab_only: bool,
                    pair_ok=None, shift: torch.Tensor | None = None) -> torch.Tensor:
    """(N*W, k_max) long: flat ids of the <= k_max nearest tokens of OTHER present series of the same study.

    Scaled distance and `slab_only` as in the module docstring; -1 pads. ``pair_ok(slot_a, slot_b, plane_a,
    plane_b) -> bool`` restricts series pairs (ringtail); ``shift`` (N, 3) mm moves every query of series n before
    the search (tamandua-shift / kowari negatives). Candidate tokens are enumerated on the output patch grid
    around the projected point, wide enough for the maximum affine zoom (x1.08, margin x1.1).
    """
    T = g.N * g.W
    out = torch.full((T, k_max), -1, dtype=torch.long)
    qs, cs, ds = [], [], []
    ser_of = {}
    for n in range(g.N):
        if bool(g.valid[n]):
            ser_of.setdefault(int(g.study[n]), []).append(n)
    for series in ser_of.values():
        for a in series:
            qa = torch.arange(a * g.W, (a + 1) * g.W)
            qa = qa[g.ok[qa]]
            if qa.numel() == 0:
                continue
            Xa = g.xyz[qa] + (shift[a] if shift is not None else 0.0)
            for bb in series:
                if bb == a or (pair_ok is not None and not pair_ok(int(g.slot[a]), int(g.slot[bb]),
                                                                      int(g.plane[a]), int(g.plane[bb]))):
                    continue
                en = ((Xa[:, None, :] - g.O[bb][None]) * g.Nrm[bb]).sum(-1)          # (Q, K)
                lim = (en.abs() <= g.slab[bb] / 2) if slab_only else \
                    (en.abs() * g.pitch[bb] / g.slab[bb] <= radius_mm)
                qi, ti = lim.nonzero(as_tuple=True)
                if qi.numel() == 0:
                    continue
                nb = torch.full_like(ti, bb)
                pr, pc = project_pairs(g, nb, ti, Xa[qi])
                m = int(math.ceil(radius_mm / (float(g.pitch[bb]) / 1.1) + 0.5))
                off = torch.arange(-m, m + 1)
                rr = (pr.round().long()[:, None, None] + off[None, :, None]).expand(-1, 2 * m + 1, 2 * m + 1)
                cc = (pc.round().long()[:, None, None] + off[None, None, :]).expand(-1, 2 * m + 1, 2 * m + 1)
                rr, cc = rr.reshape(len(qi), -1), cc.reshape(len(qi), -1)
                inb = (rr >= 0) & (rr < TOK) & (cc >= 0) & (cc < TOK)
                gid = bb * g.W + ti[:, None] * TPI + rr.clamp(0, TOK - 1) * TOK + cc.clamp(0, TOK - 1)
                e = Xa[qi][:, None, :] - g.xyz[gid]
                e_n = (e * g.Nrm[bb]).sum(-1)
                st = g.slab[bb, ti][:, None]
                d2 = ((e * e).sum(-1) - e_n * e_n).clamp_min(0) + (e_n * g.pitch[bb] / st) ** 2
                keep = inb & g.ok[gid] & (d2 <= radius_mm ** 2)
                if slab_only:
                    keep &= e_n.abs() <= st / 2
                qs.append(qa[qi][:, None].expand_as(gid)[keep]); cs.append(gid[keep]); ds.append(d2[keep])
    if not qs:
        return out
    q, c, d = torch.cat(qs), torch.cat(cs), torch.cat(ds)
    order = torch.argsort(q.double() * 1e6 + d.double())                # radius^2 < 1e6 by construction
    q, c = q[order], c[order]
    _, counts = torch.unique_consecutive(q, return_counts=True)
    starts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    rank = torch.arange(len(q)) - starts
    keep = rank < k_max
    out[q[keep], rank[keep]] = c[keep]
    return out


def random_unit_shift(n: int, mm: float, gen: torch.Generator) -> torch.Tensor:
    """(n, 3) vectors of length `mm`, uniform direction, from an ISOLATED generator."""
    v = torch.randn(n, 3, generator=gen)
    return mm * v / v.norm(dim=1, keepdim=True).clamp_min(1e-9)


def anchor_projection(g: BatchGeometry, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hellbender: anchors (A, 3) canonical mm -> tri (N, A) long (-1 = not covered), grid (N, A, 2) in
    `grid_sample` (x, y) coords of that triplet's 24x24 token map (align_corners=False)."""
    A = anchors.shape[0]
    tri = torch.full((g.N, A), -1, dtype=torch.long)
    grid = torch.zeros(g.N, A, 2)
    for n in range(g.N):
        if not bool(g.valid[n]):
            continue
        en = ((anchors[:, None, :] - g.O[n][None]) * g.Nrm[n]).sum(-1)              # (A, K)
        inside = en.abs() <= g.slab[n] / 2
        t = torch.where(inside, en.abs(), torch.full_like(en, float("inf"))).argmin(1)
        nn_ = torch.full((A,), n, dtype=torch.long)
        pr, pc = project_pairs(g, nn_, t, anchors)
        gx, gy = (pc + 0.5) / TOK * 2 - 1, (pr + 0.5) / TOK * 2 - 1
        hit = inside.any(1) & (gx.abs() <= 1) & (gy.abs() <= 1)
        tri[n] = torch.where(hit, t, torch.full_like(t, -1))
        grid[n, :, 0], grid[n, :, 1] = gx, gy
    return tri, grid


def sample_kowari(g: BatchGeometry, nbr: torch.Tensor, per_study: int, shift_mm: float, ctx_max: int,
                  gen: torch.Generator) -> dict[str, torch.Tensor] | None:
    """Target tokens b of series B with context <= ctx_max neighbours of ONE other series A (that of the nearest
    neighbour), the 18 mm-shifted token of B, and the same canonical voxel in B's slot of another batch study."""
    has = (nbr >= 0).any(1)
    tgt_all = []
    for b in range(g.B):
        ids = torch.nonzero(has & (g.study.repeat_interleave(g.W) == b)).squeeze(1)
        if ids.numel():
            tgt_all.append(ids[torch.randperm(ids.numel(), generator=gen)[:per_study]])
    if not tgt_all:
        return None
    tgt = torch.cat(tgt_all)
    sb = tgt // g.W
    nb = nbr[tgt]
    sa = torch.where(nb >= 0, nb // g.W, torch.full_like(nb, -1))
    match = (sa == sa[:, :1]) & (nb >= 0)
    order = torch.argsort((~match).int(), dim=1, stable=True)            # series-A neighbours first, nearest first
    ctx = torch.where(match.gather(1, order), nb.gather(1, order), torch.full_like(nb, -1))[:, :ctx_max]
    v = (ctx >= 0).float()
    cx = g.xyz[ctx.clamp_min(0)]
    off = g.xyz[tgt] - (cx * v[..., None]).sum(1) / v.sum(1, keepdim=True).clamp_min(1)
    X = g.xyz[tgt]
    neg_shift = project_to_token(g, sb, X + random_unit_shift(len(tgt), shift_mm, gen))
    # another study of the batch with the same slot (next one cyclically)
    neg_other = torch.full_like(tgt, -1)
    by = {(int(g.study[n]), int(g.slot[n])): n for n in range(g.N) if bool(g.valid[n])}
    other_ser = torch.full_like(tgt, -1)
    for j in range(len(tgt)):
        st, sl = int(g.study[sb[j]]), int(g.slot[sb[j]])
        for dlt in range(1, g.B):
            o = by.get(((st + dlt) % g.B, sl))
            if o is not None:
                other_ser[j] = o
                break
    has_o = other_ser >= 0
    if bool(has_o.any()):
        neg_other[has_o] = project_to_token(g, other_ser[has_o], X[has_o])
    return {"tgt": tgt, "ctx": ctx, "off": off, "slot_a": g.slot[sa[:, 0].clamp_min(0)], "slot_b": g.slot[sb],
            "neg_shift": neg_shift, "neg_other": neg_other}


def sample_ringtail(g: BatchGeometry, max_pairs: int, radius_mm: float, gen: torch.Generator,
                    voxel_mm: float = 4.5) -> dict[str, torch.Tensor] | None:
    """Header-registered same-voxel pairs, fluid-FS <-> fluid-FS, different planes only."""
    names = [s[0] for s in _slots()]
    fs = {names.index(x) for x in FS_SLOTS}
    ok = lambda sa, sb, pa, pb: sa in fs and sb in fs and pa != pb        # noqa: E731
    nbr = neighbour_index(g, radius_mm, 1, slab_only=True, pair_ok=ok)[:, 0]
    q = torch.nonzero(nbr >= 0).squeeze(1)
    if q.numel() < 2:
        return None
    q = q[torch.randperm(q.numel(), generator=gen)[:max_pairs]]
    p = nbr[q]
    return {"q": q, "p": p, "vox_q": torch.floor(g.xyz[q] / voxel_mm).long(),
            "vox_p": torch.floor(g.xyz[p] / voxel_mm).long(),
            "study": g.study[q // g.W]}


# ============================================================================ 4. Modules
def fourier_features(xyz: torch.Tensor, n_freq: int, min_mm: float, max_mm: float) -> torch.Tensor:
    """(T, 3) mm -> (T, 6 * n_freq) float32 sin/cos at geometric wavelengths min_mm..max_mm."""
    lam = torch.exp(torch.linspace(math.log(min_mm), math.log(max_mm), n_freq, device=xyz.device))
    ang = xyz.float()[:, :, None] * (2 * math.pi / lam)
    return torch.cat([ang.sin(), ang.cos()], -1).reshape(xyz.shape[0], -1)


def rope3d(x: torch.Tensor, xyz: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """3D RoPE on patient mm. ``x`` (T, H, hd), ``xyz`` (T, 3), ``omega`` (F,) rad/mm -> same shape.

    The first 6F head dims are rotated in interleaved pairs, 2F per axis; the remaining hd - 6F dims are left as
    they are (hd = 64 -> F = 10, 4 dims untouched). q . k then depends on positions only through X_q - X_k.
    """
    f = omega.shape[0]
    ang = (xyz.float()[:, :, None] * omega[None, None, :]).reshape(xyz.shape[0], 1, 3 * f)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0:6 * f:2], x[..., 1:6 * f:2]
    r = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
    return torch.cat([r, x[..., 6 * f:]], -1)


class CrossSeriesBlock(nn.Module):
    """kiang / bettong: one block inserted BEFORE DINOv2 blocks[11] (0-indexed, the last block).

    Copy-initialised from that block (norm1, qkv, proj, ls1, norm2, mlp, ls2). Patch tokens only - prefix (CLS)
    tokens pass through untouched. Every patch token attends to {itself} U {<= K neighbour tokens of OTHER present
    series}, with 3D RoPE on canonical mm applied to q and k; the self key is what makes "attention mass on real
    neighbours" a meaningful diagnostic (1 - self weight). Update: x <- x + res_scale * (block(x) - x), res_scale a
    learnable scalar (0.1 by default; 0 makes the block an exact identity for the step-0 check).

    Memory: the gathered keys are (T, 1+K, H, hd) with T = N*K_img*576 ~ 46k at k_train 4, so the attention is
    evaluated in query chunks under non-reentrant checkpointing (no randomness inside, so recompute is exact).
    """

    def __init__(self, src_block: nn.Module, res_init: float = 0.1, rope_min_mm: float = 16.0,
                 rope_max_mm: float = 256.0, chunk: int = 4096) -> None:
        super().__init__()
        self.blk = copy.deepcopy(src_block)
        a = self.blk.attn
        for name in ("qkv", "proj", "num_heads", "head_dim", "scale", "q_norm", "k_norm", "norm"):
            if not hasattr(a, name):
                raise ValueError(f"CrossSeriesBlock needs a timm Attention with .{name}")
        if getattr(a, "gate", None) is not None:
            raise ValueError("gated attention is not supported")
        self.res_scale = nn.Parameter(torch.full((1,), float(res_init)))
        f = int(a.head_dim) // 6
        lam = torch.exp(torch.linspace(math.log(rope_min_mm), math.log(rope_max_mm), f))
        self.register_buffer("omega", 2 * math.pi / lam, persistent=False)
        self.chunk = int(chunk)
        self.stat = {"nbr_mass": 0.0, "n_mass": 0, "frac_with_nbr": 0.0, "n_frac": 0}

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keys: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        kk, vv = k[keys], v[keys]                                             # (C, L, H, hd)
        logits = torch.einsum("chd,clhd->chl", q.float(), kk.float()) * self.blk.attn.scale
        logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
        w = logits.softmax(-1).to(vv.dtype)
        return torch.einsum("chl,clhd->chd", w, vv).reshape(q.shape[0], -1)

    def forward(self, patch: torch.Tensor, xyz: torch.Tensor, ok: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        M, P, D = patch.shape
        T = M * P
        x = patch.reshape(T, D)
        a = self.blk.attn
        qkv = a.qkv(self.blk.norm1(x)).reshape(T, 3, a.num_heads, a.head_dim)
        q, k, v = qkv.unbind(1)
        q, k = a.q_norm(q), a.k_norm(k)
        pos = torch.where(ok[:, None], xyz, torch.zeros_like(xyz))
        q, k = rope3d(q, pos, self.omega), rope3d(k, pos, self.omega)
        keys = torch.cat([torch.arange(T, device=x.device)[:, None], nbr.clamp_min(0)], 1)
        valid = torch.cat([torch.ones(T, 1, dtype=torch.bool, device=x.device), nbr >= 0], 1)
        outs = []
        for s in range(0, T, self.chunk):
            e = min(T, s + self.chunk)
            if torch.is_grad_enabled():
                outs.append(torch.utils.checkpoint.checkpoint(self._attend, q[s:e], k, v, keys[s:e], valid[s:e],
                                                              use_reentrant=False))
            else:
                outs.append(self._attend(q[s:e], k, v, keys[s:e], valid[s:e]))
        out = a.proj(a.norm(torch.cat(outs)))
        x1 = x + self.blk.ls1(out)
        x2 = x1 + self.blk.ls2(self.blk.mlp(self.blk.norm2(x1)))
        if self.training:
            with torch.no_grad():
                e = min(T, self.chunk)
                kk = k[keys[:e]]
                lg = torch.einsum("chd,clhd->chl", q[:e].float(), kk.float()) * a.scale
                w = lg.masked_fill(~valid[:e, None, :], float("-inf")).softmax(-1).mean(1)     # (C, L)
                has = valid[:e, 1:].any(1)
                if bool(has.any()):
                    self.stat["nbr_mass"] += float(w[has, 1:].sum(-1).sum()); self.stat["n_mass"] += int(has.sum())
                okc = ok
                if bool(okc.any()):
                    self.stat["frac_with_nbr"] += float((nbr[okc] >= 0).any(1).float().mean()); self.stat["n_frac"] += 1
        return (x + self.res_scale.to(x.dtype) * (x2 - x)).to(patch.dtype).reshape(M, P, D)

    def report(self) -> dict[str, float]:
        s = self.stat
        out = {"xv_res_scale": float(self.res_scale.detach().float().item())}
        if s["n_mass"]:
            out["xv_attn_nbr_mass"] = s["nbr_mass"] / s["n_mass"]
        if s["n_frac"]:
            out["xv_frac_tokens_with_nbr"] = s["frac_with_nbr"] / s["n_frac"]
        self.stat = {"nbr_mass": 0.0, "n_mass": 0, "frac_with_nbr": 0.0, "n_frac": 0}
        return out


class PosMLP(nn.Module):
    """jerboa: x <- x + res_scale * MLP(Fourier(canonical mm)) on patch tokens before blocks[11]; no attention."""

    def __init__(self, dim: int, res_init: float = 0.1, n_freq: int = 16, min_mm: float = 8.0,
                 max_mm: float = 256.0) -> None:
        super().__init__()
        self.n_freq, self.min_mm, self.max_mm = int(n_freq), float(min_mm), float(max_mm)
        self.mlp = nn.Sequential(nn.Linear(6 * self.n_freq, dim), nn.GELU(), nn.Linear(dim, dim))
        self.res_scale = nn.Parameter(torch.full((1,), float(res_init)))

    def forward(self, patch: torch.Tensor, xyz: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        M, P, D = patch.shape
        e = self.mlp(fourier_features(xyz, self.n_freq, self.min_mm, self.max_mm)) * ok[:, None].float()
        return patch + (self.res_scale.float() * e.float()).to(patch.dtype).reshape(M, P, D)

    def report(self) -> dict[str, float]:
        return {"xv_res_scale": float(self.res_scale.detach().float().item())}


class Hellbender(nn.Module):
    """Anchored 3D queries over every present series' final-layer patch tokens.

    Per anchor a (fixed canonical position, learned embedding) and series n: LayerNorm + Linear(768 -> 256) on the
    tokens, bilinear sample of the triplet map whose slab contains the anchor (masked when none / outside the
    image); mean and max over covering series -> Linear(512 -> 256) + anchor embedding -> 2 pre-norm transformer
    layers over the covered anchors (dropout 0: no extra RNG draws) ->
      mode "wmil": 12 logits per anchor -> mean of the top-8 covered-anchor probabilities -> one extra "series"
                   in the max over series (`join`; set False to remove it, e.g. for the step-0 check);
      mode "cls" : gated attention pool over covered anchors -> 256-d vector -> `head_ext` (256 -> 12, no bias,
                   ZERO-initialised) added to the study logits. Mathematically the doc's "concatenate to the study
                   embedding with zero-initialised new columns", without touching `head` (state-dict keys and the
                   base head stay identical), so step 0 equals the control exactly.
    """

    def __init__(self, feat_dim: int, mode: str, d: int = 256, n_anchor: int = 256, n_target: int = 12,
                 topk: int = 8, n_layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        if mode not in ("wmil", "cls"):
            raise ValueError(f"hellbender mode {mode!r}")
        self.mode, self.topk, self.d = mode, int(topk), int(d)
        self.tok_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        # Architecture, not bookkeeping: persistent so the positions ship with the weights.
        self.register_buffer("anchor_mm", torch.zeros(n_anchor, 3))
        self.anchor_emb = nn.Parameter(torch.randn(n_anchor, d) * 0.02)
        self.fuse = nn.Linear(2 * d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.refine = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        if mode == "wmil":
            self.out = nn.Linear(d, n_target)
        else:
            self.pool_v, self.pool_u, self.pool_w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
            self.head_ext = nn.Linear(d, n_target, bias=False)
            nn.init.zeros_(self.head_ext.weight)
        self.join = True
        self.stat = {"cov": 0.0, "n": 0}

    def forward(self, patch: torch.Tensor, idx: torch.Tensor, b: int, k: int, tri: torch.Tensor,
                grid: torch.Tensor):
        """patch (N*K, 576, feat); idx (N, 2); tri (N, A) long; grid (N, A, 2).
        -> wmil: (prob (B, T) float32, any_covered (B,) bool); cls: logits increment (B, T)."""
        n, A = tri.shape
        tok = self.tok_proj(patch.float()).transpose(1, 2).reshape(n * k, self.d, TOK, TOK)
        g = torch.full((n, k, A, 2), 2.0, device=patch.device)
        for t in range(k):
            g[:, t] = torch.where((tri == t)[..., None], grid.float(), g[:, t])
        samp = F.grid_sample(tok, g.reshape(n * k, A, 1, 2), mode="bilinear", padding_mode="zeros",
                             align_corners=False)                                   # (N*K, d, A, 1)
        samp = samp.reshape(n, k, self.d, A).sum(1).transpose(1, 2)                  # (N, A, d)
        cov = tri >= 0
        study = idx[:, 0]
        cf = cov.float()
        s_sum = samp.new_zeros(b, A, self.d).index_add_(0, study, samp * cf[..., None])
        cnt = cf.new_zeros(b, A).index_add_(0, study, cf)
        neg = torch.where(cov[..., None], samp, torch.full_like(samp, -1e4))
        s_max = samp.new_full((b, A, self.d), -1e4).scatter_reduce_(
            0, study[:, None, None].expand(-1, A, self.d), neg, reduce="amax", include_self=True)
        has = cnt > 0
        s_max = torch.where(has[..., None], s_max, torch.zeros_like(s_max))
        h = self.fuse(torch.cat([s_sum / cnt.clamp_min(1)[..., None], s_max], -1)) + self.anchor_emb
        pad = ~has
        pad[~has.any(1), 0] = False                  # a fully padded row would be NaN inside attention
        h = torch.nan_to_num(self.refine(h, src_key_padding_mask=pad).float()) * has[..., None]
        if self.training:
            self.stat["cov"] += float(has.float().mean()); self.stat["n"] += 1
        if self.mode == "wmil":
            p = torch.sigmoid(self.out(h).float())
            p = torch.where(has[..., None], p, torch.full_like(p, -1.0))
            kk = min(self.topk, A)
            top = p.topk(kk, dim=1).values
            ncov = has.sum(1)
            m = (torch.arange(kk, device=p.device)[None, :] < ncov[:, None]).float()[..., None]
            prob = (top.clamp_min(0) * m).sum(1) / m.sum(1).clamp_min(1)
            return prob, ncov > 0
        a = self.pool_w(torch.tanh(self.pool_v(h)) * torch.sigmoid(self.pool_u(h))).squeeze(-1).float()
        a = torch.nan_to_num(a.masked_fill(~has, float("-inf")).softmax(1))
        return self.head_ext((a[..., None] * h).sum(1))

    def report(self) -> dict[str, float]:
        out = {}
        if self.stat["n"]:
            out["xv_hb_anchor_cov"] = self.stat["cov"] / self.stat["n"]
        if self.mode == "cls":
            out["xv_hb_head_ext_norm"] = float(self.head_ext.weight.detach().float().norm())
        self.stat = {"cov": 0.0, "n": 0}
        return out


class KowariPredictor(nn.Module):
    """g(mean of <= 8 series-A tokens near X, slot-A and slot-B embeddings, Fourier(offset)) -> 768-d token.
    Slot-A is included in addition to the doc's slot-B so the contrast mapping A -> B is expressible."""

    def __init__(self, feat_dim: int, n_slot: int, hidden: int = 512, n_freq: int = 8) -> None:
        super().__init__()
        self.n_freq = int(n_freq)
        self.ctx = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden))
        self.slot_a, self.slot_b = nn.Embedding(n_slot, 64), nn.Embedding(n_slot, 64)
        self.mlp = nn.Sequential(nn.Linear(hidden + 128 + 6 * self.n_freq, hidden), nn.GELU(),
                                 nn.Linear(hidden, feat_dim))

    def forward(self, ctx_mean, slot_a, slot_b, off):
        z = torch.cat([self.ctx(ctx_mean.float()).float(), self.slot_a(slot_a).float(),
                       self.slot_b(slot_b).float(), fourier_features(off, self.n_freq, 4.0, 64.0)], -1)
        return self.mlp(z)


def ringtail_head(feat_dim: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 256), nn.GELU(), nn.Linear(256, 64))


# ============================================================================ 5. Losses
def tamandua_consistency(z: torch.Tensor, p_teacher: torch.Tensor, nbr: torch.Tensor,
                         topk: int = 32) -> tuple[torch.Tensor, float]:
    """λ·BCE(p, sg(target)) term. ``z`` (N, W, T) student per-patch logits (grad); ``p_teacher`` (N, W, T) EMA
    teacher probabilities; ``nbr`` (N*W, Kn) partner tokens (other series, 5.4 mm in-plane / inside the slab).

    target(q, j) = mean teacher probability over q's partners. Cell (q, j) counts only if q or one of its partners
    is inside its own series' teacher top-`topk` for label j ("masked to patches in some covering series' top-32").
    -> (masked mean BCE, fraction of (query, label) cells in the mask).
    """
    N, W, T = z.shape
    pt = p_teacher.float()
    thr = pt.topk(max(1, min(topk, W)), dim=1).values[:, -1:, :]
    in_top = (pt >= thr).reshape(N * W, T)
    pt = pt.reshape(N * W, T)
    zf = z.reshape(N * W, T)
    qi = torch.nonzero((nbr >= 0).any(1)).squeeze(1)
    if qi.numel() == 0:
        return zf.float().sum() * 0.0, 0.0
    nb = nbr[qi]
    v = nb >= 0
    nbc = nb.clamp_min(0)
    vf = v.float()[..., None]
    tgt = (pt[nbc] * vf).sum(1) / vf.sum(1)
    mask = (in_top[qi] | (in_top[nbc] & v[..., None]).any(1)).float()
    bce = F.binary_cross_entropy_with_logits(zf[qi].float(), tgt, reduction="none")
    return (bce * mask).sum() / mask.sum().clamp_min(1.0), float(mask.mean())


def aux_window_bce(logits: torch.Tensor, idx: torch.Tensor, present: torch.Tensor, y: torch.Tensor,
                   w: torch.Tensor, topk: int = 32) -> torch.Tensor:
    """banteng / tamandua-cls aux head: per-patch logits (N, W, T) -> top-32 mean -> max over series -> weighted BCE,
    the same pooling and weighting as the window-MIL study loss."""
    b, s = present.shape
    sp = topk_prob_pool(logits, topk)
    pt = sp.new_zeros(b, s, sp.shape[-1])
    pt[idx[:, 0], idx[:, 1]] = sp
    z = max_over_series(pt, present)
    return (F.binary_cross_entropy_with_logits(z, y.float(), reduction="none") * w.float()).mean()


def anchor_cosine(student: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
    """Mean cosine distance of the fine-tuned final-layer patch tokens to the frozen pretrained ones (DDMS-style)."""
    return (1.0 - F.cosine_similarity(student.float(), frozen.float(), dim=-1)).mean()


def kowari_infonce(student_tok: torch.Tensor, teacher_tok: torch.Tensor, smp: dict, predictor: nn.Module,
                   tau: float) -> tuple[torch.Tensor, float]:
    """InfoNCE over {true X, X + 18 mm, same canonical voxel in another study}, all EMA-teacher tokens of slot B.
    Samples with no valid negative are dropped. -> (loss, top-1 accuracy)."""
    ctx = smp["ctx"]
    v = (ctx >= 0).float()[..., None]
    cm = (student_tok[ctx.clamp_min(0)].float() * v).sum(1) / v.sum(1).clamp_min(1.0)
    pred = F.normalize(predictor(cm, smp["slot_a"], smp["slot_b"], smp["off"]).float(), dim=-1)
    cand = torch.stack([smp["tgt"], smp["neg_shift"], smp["neg_other"]], 1)
    cv = cand >= 0
    keep = cv[:, 1:].any(1)
    if not bool(keep.any()):
        return pred.sum() * 0.0, float("nan")
    tt = F.normalize(teacher_tok[cand.clamp_min(0)].float(), dim=-1)
    logits = ((pred[:, None, :] * tt).sum(-1) / tau).masked_fill(~cv, float("-inf"))[keep]
    target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target), float((logits.argmax(1) == 0).float().mean())


def loo_voxel_centre(h: torch.Tensor, vox: torch.Tensor, study: torch.Tensor) -> torch.Tensor:
    """Per-voxel batch-mean centring, leave-one-STUDY-out: subtract the (detached) mean of the same 4.5 mm voxel's
    embeddings from the OTHER studies of the batch (0 when no other study has that voxel), then renormalise.
    Removes the "where in the knee" component the olinguito probe learned (other-study similarity 0.18 -> 0.42)."""
    key = ((vox[:, 0] + 512) * 1024 + (vox[:, 1] + 512)) * 1024 + (vox[:, 2] + 512)
    ks = key * 64 + study
    _, ik = torch.unique(key, return_inverse=True)
    _, iks = torch.unique(ks, return_inverse=True)
    hd = h.detach()
    one = torch.ones(len(h), device=h.device)
    sk = hd.new_zeros(int(ik.max()) + 1, h.shape[1]).index_add_(0, ik, hd)
    ck = one.new_zeros(int(ik.max()) + 1).index_add_(0, ik, one)
    sks = hd.new_zeros(int(iks.max()) + 1, h.shape[1]).index_add_(0, iks, hd)
    cks = one.new_zeros(int(iks.max()) + 1).index_add_(0, iks, one)
    den = ck[ik] - cks[iks]
    mean = (sk[ik] - sks[iks]) / den.clamp_min(1.0)[:, None] * (den > 0).float()[:, None]
    return F.normalize(h - mean, dim=-1)


def ringtail_smoothap(hq: torch.Tensor, hp: torch.Tensor, tau: float) -> torch.Tensor:
    """SmoothAP with one positive per query (its registered same-voxel token); negatives = the other queries'
    positives. AP_i = 1 / (1 + sum_j sigmoid((s_ij - s_ii) / tau)). -> 1 - mean AP."""
    S = hq @ hp.T
    pos = S.diagonal()
    over = torch.sigmoid((S - pos[:, None]) / tau) * (1.0 - torch.eye(len(S), device=S.device))
    return 1.0 - (1.0 / (1.0 + over.sum(1))).mean()


def grad_norm(params: list[torch.Tensor]) -> float:
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


# ============================================================================ 6. Trainer side
class EmaTeacher:
    """Stop-gradient EMA copies (decay 0.999), eval mode (no dropout -> no RNG draws), updated after every applied
    optimizer step. Parameters the live net does not train are skipped (they are constant and equal)."""

    def __init__(self, live: dict[str, nn.Module], decay: float) -> None:
        self.decay = float(decay)
        self.nets = {k: copy.deepcopy(m).eval().requires_grad_(False) for k, m in live.items()}

    @torch.no_grad()
    def update(self, live: dict[str, nn.Module]) -> None:
        for k, t in self.nets.items():
            for pt, ps in zip(t.parameters(), live[k].parameters()):
                if ps.requires_grad:
                    pt.lerp_(ps.detach().to(pt.dtype), 1.0 - self.decay)
            for bt, bs in zip(t.buffers(), live[k].buffers()):
                bt.copy_(bs)

    def state_dict(self) -> dict:
        return {k: t.state_dict() for k, t in self.nets.items()}

    def load_state_dict(self, sd: dict) -> None:
        for k, t in self.nets.items():
            t.load_state_dict(sd[k])


class FrozenTail(nn.Module):
    """Frozen pretrained copy of encoder.blocks[first:] + norm, taken before any training step. Fed the student's
    input to the first TRAINABLE block (blocks 0..first-1 are frozen, so it is the pretrained activation) it yields
    the frozen pretrained final-layer tokens for the anchor term at ~6 blocks of no-grad compute."""

    def __init__(self, encoder: nn.Module, first: int) -> None:
        super().__init__()
        self.blocks = copy.deepcopy(nn.ModuleList(list(encoder.blocks)[first:]))
        self.norm = copy.deepcopy(encoder.norm)
        self.n_prefix = int(encoder.num_prefix_tokens)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        t = pre
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)[:, self.n_prefix:]


@dataclass
class XviewConfig:
    window_mil: bool
    tamandua_on: bool = False
    tamandua: float = 0.0
    tamandua_shift_mm: float = 0.0
    tamandua_radius_mm: float = 5.4
    tamandua_k: int = 16
    aux_head_on: bool = False
    aux_head: float = 0.0
    kiang: bool = False
    jerboa: bool = False
    geometry: str = "own"                # own | partner (bettong)
    res_init: float = 0.1
    lr: float = 1e-4
    kiang_radius_mm: float = 8.0
    kiang_k: int = 16
    rope_min_mm: float = 16.0
    rope_max_mm: float = 256.0
    hellbender: bool = False
    hb_anchors: int = 256
    hb_topk: int = 8
    hb_stride: int = 3
    lq: str = ""                         # learned query tokens (src/dualstage/queries.py): anchor | series | compartment | free
    lq_join: str = "add"                 # add | reweight | replace
    lq_d: int = 256
    lq_heads: int = 4
    lq_sigma_focal_mm: float = 15.0
    lq_sigma_diffuse_mm: float = 40.0
    lq_anchor_init: str = "anatomical"   # anatomical | random (mechanism control) | frozen
    lq_anchor_spread_mm: float = 35.0
    lq2: str = ""                        # second, additive query head: "roigrid" on top of a geometry row (kouprey 2b)
    kowari_on: bool = False
    kowari: float = 0.0
    kowari_per_study: int = 64
    kowari_shift_mm: float = 18.0
    kowari_tau: float = 0.1
    ringtail_on: bool = False
    ringtail: float = 0.0
    ringtail_pairs: int = 512
    ringtail_radius_mm: float = 4.5
    ringtail_tau: float = 0.01
    anchor_mu: float = 0.05
    ema: float = 0.999
    seed: int = 2026

    @property
    def in_model(self) -> bool:
        return self.kiang or self.jerboa or self.hellbender or bool(self.lq)

    @property
    def needs_teacher(self) -> bool:
        return self.tamandua_on or self.kowari_on

    @property
    def needs_tokens(self) -> bool:
        return self.aux_head_on or self.kowari_on or self.ringtail_on

    @property
    def needs_anchor(self) -> bool:
        return self.kowari_on or self.ringtail_on

    @property
    def any(self) -> bool:
        return self.in_model or self.tamandua_on or self.aux_head_on or self.kowari_on or self.ringtail_on

    def validate(self) -> None:
        n_model = int(self.kiang) + int(self.jerboa) + int(self.hellbender) + int(bool(self.lq))
        n_loss = int(self.tamandua_on or self.aux_head_on) + int(self.kowari_on) + int(self.ringtail_on)
        if n_model > 1 or (n_model and n_loss) or n_loss > 1:
            raise ValueError("xview arms are wired one at a time (tamandua/banteng | kiang/bettong | jerboa | "
                             "hellbender | queries | kowari | ringtail)")
        if self.lq:
            from .queries import JOINS, ROWS
            if self.lq not in ROWS or self.lq_join not in JOINS:
                raise ValueError(f"queries: row {self.lq!r} not in {ROWS} or join {self.lq_join!r} not in {JOINS}")
        if self.lq2:
            from .queries import GEOMETRY_ROWS
            if self.lq2 != "roigrid" or self.lq not in GEOMETRY_ROWS:
                raise ValueError(f"queries: lq2 must be 'roigrid' on top of a geometry row, got lq={self.lq!r} lq2={self.lq2!r}")
        if self.geometry not in ("own", "partner"):
            raise ValueError(f"xv geometry {self.geometry!r}")
        if self.geometry == "partner" and not self.kiang:
            raise ValueError("--xv-geometry partner is the bettong control of kiang only")
        if self.aux_head_on and self.window_mil:
            raise ValueError("the aux patch head is the -cls arm; -wmil already predicts per patch")
        if self.tamandua_on and not self.window_mil and not self.aux_head_on:
            raise ValueError("tamandua-cls needs the aux patch head (--xv-aux-head 0.5)")

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class XviewAux:
    """Everything an xview arm adds to one fold's training, outside `StudyNetV2`'s module tree.

    Training-only modules (aux patch head, kowari predictor, ringtail head), the EMA teacher and the frozen tail
    live HERE, so the fold's best.pt holds exactly the control's state-dict keys for every training-only arm and
    `infer_v2.build_member` / the packager need no change. New modules are built with `build_fresh` (own seed,
    global CPU generator restored); sampling uses `self.gen`, an isolated CPU generator.
    """

    def __init__(self, cfg: XviewConfig, model: nn.Module, geometry: XviewGeometry, dev: torch.device,
                 n_target: int, first_trainable_block: int) -> None:
        cfg.validate()
        self.cfg, self.geom, self.dev, self.model = cfg, geometry, dev, model
        feat = int(model.feat_dim)
        mods: dict[str, nn.Module] = {}
        if cfg.aux_head_on:
            mods["aux_head"] = build_fresh(cfg.seed + 11, lambda: nn.Linear(feat, n_target))
        if cfg.kowari_on:
            mods["kowari"] = build_fresh(cfg.seed + 13, lambda: KowariPredictor(feat, int(model.n_slot)))
        if cfg.ringtail_on:
            mods["ringtail"] = build_fresh(cfg.seed + 17, lambda: ringtail_head(feat))
        self.modules = nn.ModuleDict(mods).to(dev)
        self.teacher = None
        if cfg.needs_teacher:
            live = {"model": model}
            if cfg.tamandua_on and cfg.aux_head_on:
                live["aux_head"] = self.modules["aux_head"]
            self.teacher = EmaTeacher(live, cfg.ema)
        self.tail = FrozenTail(model.encoder, first_trainable_block).to(dev) if cfg.needs_anchor else None
        self.gen = torch.Generator().manual_seed(int(cfg.seed) + 101)
        # `mirror_token_geometry(negate_u=)` for mirrored studies (train aug and mirror TTA); the trainer sets False
        # for --mirror-geom reorder. Default True = the original anchored-mirror behaviour.
        self.mirror_negate_u = True
        self._acc: dict[str, list[float]] = {}

    # ---------------------------------------------------------------- bookkeeping
    def acc(self, name: str, value: float) -> None:
        if value == value:                                               # drop NaN
            self._acc.setdefault(name, []).append(float(value))

    def param_groups(self, lr: float, weight_decay: float) -> list[dict]:
        dec = [p for p in self.modules.parameters() if p.ndim > 1]
        nod = [p for p in self.modules.parameters() if p.ndim <= 1]
        return [g for g in ({"params": dec, "lr": lr, "weight_decay": weight_decay, "name": "xv_aux"},
                            {"params": nod, "lr": lr, "weight_decay": 0.0, "name": "xv_aux_nd"}) if g["params"]]

    def epoch_report(self) -> dict[str, float]:
        out = {k: float(np.mean(v)) for k, v in self._acc.items() if v}
        self._acc = {}
        for name in ("xv_block", "xv_pos", "xv_hb", "xv_lq"):
            mod = getattr(self.model, name, None)
            if mod is not None:
                out.update(mod.report())
        return out

    def state_dict(self) -> dict:
        return {"modules": self.modules.state_dict(),
                "teacher": self.teacher.state_dict() if self.teacher is not None else None,
                "gen": self.gen.get_state()}

    def load_state_dict(self, sd: dict) -> None:
        self.modules.load_state_dict(sd["modules"])
        if self.teacher is not None:
            self.teacher.load_state_dict(sd["teacher"])
        # `resume.pt` is loaded with map_location=<cuda device>, which moves EVERY tensor in it -- including this
        # CPU generator state -- onto the GPU, and `torch.Generator.set_state` accepts only a CPU ByteTensor
        # ("RNG state must be a torch.ByteTensor"). Measured 2026-09-18: it broke the resume of every xview arm.
        self.gen.set_state(sd["gen"].detach().to("cpu", torch.uint8))

    # ---------------------------------------------------------------- per batch
    def prepare(self, sel: np.ndarray, centres: np.ndarray, theta: np.ndarray | None, present: np.ndarray,
                k: int, train: bool, cols: np.ndarray | None = None, mirror: np.ndarray | None = None) -> dict:
        """CPU geometry for one batch -> {"model": kwargs dict for StudyNetV2.forward(xgeo=...) or None, ...}.
        ``cols``: every-series data path only (see `XviewGeometry.batch_geometry`).
        ``mirror`` (B,) bool: studies whose images were anatomically mirrored (`mirror_token_geometry`)."""
        cfg = self.cfg
        t0 = time.time()
        g = self.geom.batch_geometry(sel, centres, theta, present, k, partner=(cfg.geometry == "partner"),
                                     **({"cols": cols} if cols is not None else {}))
        if mirror is not None and bool(np.asarray(mirror).any()):
            if cols is not None or not cfg.lq or cfg.geometry != "own":
                raise ValueError("mirrored geometry is wired for the slot-cache query rows only (xyz / ok consumers)")
            g.xyz, g.ok = mirror_token_geometry(g, mirror, negate_u=self.mirror_negate_u)
        if not train and getattr(self, "eval_rotate_deg", 0.0):
            # GEOMETRY-CONSISTENT TTA for the anchored family. `predict_member` refuses a PIXEL
            # transform here because the per-token anchors are fixed in patient mm and shifting
            # pixels breaks that correspondence. Rotating the token coordinates inside the same
            # frame does not: anchors and tokens stay in one coordinate system, so the distance
            # bias the query attention computes remains meaningful. Rotating tokens by +d is
            # equivalent to rotating the learned anchors by -d, which is the nuisance-pose
            # variance a TTA view is supposed to average over.
            a = math.radians(float(self.eval_rotate_deg))
            ca, sa = math.cos(a), math.sin(a)
            ok = g.ok
            p = g.xyz[ok]
            c = p.mean(0, keepdim=True)                      # rotate about the tokens' own centroid
            q = p - c
            # about the superior-inferior (z) axis: the pose ambiguity that varies most between
            # acquisitions once laterality is already normalised.
            x, y = q[:, 0].clone(), q[:, 1].clone()
            q[:, 0], q[:, 1] = ca * x - sa * y, sa * x + ca * y
            g.xyz = g.xyz.clone()
            g.xyz[ok] = q + c
        mg: dict[str, torch.Tensor] = {}
        if cfg.kiang:
            mg.update(xyz=g.xyz, ok=g.ok, nbr=neighbour_index(g, cfg.kiang_radius_mm, cfg.kiang_k, slab_only=False))
        if cfg.jerboa:
            mg.update(xyz=g.xyz, ok=g.ok)
        if cfg.hellbender:
            tri, grid = anchor_projection(g, self.model.xv_hb.anchor_mm.detach().float().cpu())
            mg.update(hb_tri=tri, hb_grid=grid)
        if cfg.lq in GEOMETRY_ROWS:
            mg.update(xyz=g.xyz, ok=g.ok)
        out: dict = {"g": g, "model": {kk: vv.to(self.dev, non_blocking=True) for kk, vv in mg.items()} or None}
        if train:
            if cfg.tamandua_on:
                shift = random_unit_shift(g.N, cfg.tamandua_shift_mm, self.gen) if cfg.tamandua_shift_mm > 0 else None
                nb = neighbour_index(g, cfg.tamandua_radius_mm, cfg.tamandua_k, slab_only=True, shift=shift)
                out["tam_nbr"] = nb.to(self.dev)
                self.acc("xv_tam_frac_tokens_with_partner", float((nb[g.ok] >= 0).any(1).float().mean())
                         if bool(g.ok.any()) else float("nan"))
            if cfg.kowari_on:
                smp = sample_kowari(g, neighbour_index(g, 8.0, 16, slab_only=False), cfg.kowari_per_study,
                                    cfg.kowari_shift_mm, 8, self.gen)
                out["kowari"] = {kk: vv.to(self.dev) for kk, vv in smp.items()} if smp else None
            if cfg.ringtail_on:
                smp = sample_ringtail(g, cfg.ringtail_pairs, cfg.ringtail_radius_mm, self.gen)
                out["ringtail"] = {kk: vv.to(self.dev) for kk, vv in smp.items()} if smp else None
            self.acc("xv_geo_ms", (time.time() - t0) * 1000.0)
        return out

    def losses(self, imgs: torch.Tensor, m: torch.Tensor, mt: torch.Tensor, prep: dict, ax: dict,
               y: torch.Tensor, w: torch.Tensor) -> dict[str, tuple[torch.Tensor, float]]:
        """Aux terms as {name: (term, weight)}; the caller adds weight * term to the study BCE."""
        cfg, g = self.cfg, prep["g"]
        n, W = g.N, g.W
        idx = m.nonzero(as_tuple=False)
        if idx.shape[0] != n:
            raise RuntimeError(f"geometry has {n} series but the model saw {idx.shape[0]}")
        terms: dict[str, tuple[torch.Tensor, float]] = {}
        tok = ax.get("patch_tokens")
        tax = None
        if self.teacher is not None:
            with torch.no_grad():
                _, tax = self.teacher.nets["model"](imgs, m, mt, return_aux=True, return_tokens=cfg.needs_tokens)
        al = None
        if cfg.aux_head_on:
            al = self.modules["aux_head"](tok).reshape(n, W, -1)
            terms["aux_mil"] = (aux_window_bce(al, idx, m, y, w), cfg.aux_head)
        if cfg.tamandua_on:
            if cfg.window_mil:
                zs, pt = ax["window_logits_live"], torch.sigmoid(tax["window_logits"].float())
            else:
                zs = al
                with torch.no_grad():
                    pt = torch.sigmoid(self.teacher.nets["aux_head"](tax["patch_tokens"]).float()).reshape(n, W, -1)
            loss, mf = tamandua_consistency(zs, pt, prep["tam_nbr"])
            terms["tamandua"] = (loss, cfg.tamandua)
            self.acc("xv_tam_mask_frac", mf)
        if cfg.needs_anchor:
            terms["anchor"] = (anchor_cosine(tok, self.tail(ax["pre_tokens"])), cfg.anchor_mu)
        if cfg.kowari_on and prep.get("kowari") is not None:
            loss, acc = kowari_infonce(tok.reshape(n * W, -1), tax["patch_tokens"].reshape(n * W, -1),
                                       prep["kowari"], self.modules["kowari"], cfg.kowari_tau)
            terms["kowari"] = (loss, cfg.kowari)
            self.acc("xv_kowari_top1", acc)
        if cfg.ringtail_on and prep.get("ringtail") is not None:
            r = prep["ringtail"]
            flat = tok.reshape(n * W, -1)
            h = F.normalize(self.modules["ringtail"](torch.cat([flat[r["q"]], flat[r["p"]]]).float()).float(), dim=-1)
            h = loo_voxel_centre(h, torch.cat([r["vox_q"], r["vox_p"]]), torch.cat([r["study"], r["study"]]))
            M = r["q"].shape[0]
            terms["ringtail"] = (ringtail_smoothap(h[:M], h[M:], cfg.ringtail_tau), cfg.ringtail)
        return terms

    def log_terms(self, bce: torch.Tensor, terms: dict[str, tuple[torch.Tensor, float]]) -> None:
        b = max(float(bce.detach()), 1e-9)
        for name, (t, lam) in terms.items():
            v = float(t.detach())
            self.acc(f"xv_{name}_raw", v)
            self.acc(f"xv_{name}_frac_bce", lam * v / b)

    def after_step(self) -> None:
        if self.teacher is not None:
            live = {"model": self.model}
            if "aux_head" in self.teacher.nets:
                live["aux_head"] = self.modules["aux_head"]
            self.teacher.update(live)


# ============================================================================ 7. Synthetic geometry (CPU tests)
def synthetic_geometry(n_studies: int = 2, n_slices: int = 30, nd: int = 20, seed: int = 0) -> XviewGeometry:
    """Orthogonal SAG / COR / AX stacks around the origin, 512^2 at 0.35 mm, 3.5 mm gap; odd studies are right knees
    (mirrored frame, h-flipped cor/ax, reversed sagittal cache order), exactly the conventions the real path uses."""
    from lift3d.manifest import band_indices, crop_params

    rng = np.random.default_rng(seed)
    slots = _slots()
    dirs = {"Sagittal": ((0, 1, 0), (0, 0, -1)), "Coronal": ((1, 0, 0), (0, 0, -1)), "Axial": ((1, 0, 0), (0, 1, 0))}
    R = Cn = 512
    dr = dc = 0.35
    _, _, r0, c0, h, w = crop_params(dr, R, Cn)
    poses, frames = {}, []
    M = np.ones((n_studies, len(slots)), np.float32)
    ND = np.full((n_studies, len(slots)), nd, np.int64)
    for i in range(n_studies):
        right = bool(i % 2)
        centre = rng.normal(0, 3.0, 3)
        frames.append(StudyFrame(np.zeros(3), np.eye(3), right))
        for s, (_, plane) in enumerate(slots):
            r_dir, c_dir = np.array(dirs[plane][0], float), np.array(dirs[plane][1], float)
            nrm = np.cross(r_dir, c_dir)
            gap = 3.5
            pos = np.stack([centre + (j - (n_slices - 1) / 2) * gap * nrm - (R // 2) * dr * c_dir - (Cn // 2) * dc * r_dir
                            for j in range(n_slices)])
            band = band_indices(n_slices)
            d_of = band[::-1].copy() if (right and plane == "Sagittal") else band.copy()
            poses[(i, s)] = SeriesPose(pos=pos, row_dir=r_dir, col_dir=c_dir, normal=nrm, dr=dr, dc=dc, r0=r0, c0=c0,
                                       h=h, w=w, flip_x=(right and plane in ("Coronal", "Axial")),
                                       d_of_cache=np.asarray(d_of, np.int64), slice_k=pos @ nrm, gap=gap,
                                       plane=PLANES.index(plane))
    return XviewGeometry(poses, frames, M, ND, seed, {"synthetic": True})
