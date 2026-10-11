"""S4 of NEXT_STEPS_3d_lift: canonical 3D frame per study and the voxel -> token lift.

Implements plan §3.4 (canonical grid, mirror) and §3.5 (voxel -> token coordinates) on top of
`lift3d.geometry` (the one pixel <-> patient map) and the S1 manifest (crop parameters, side).

The same `lift` samples any per-slice feature volume `(C, S, H, W)` whose H x W grid tiles the
336 px image: DINOv2 tokens (24 x 24, 14 px cells) or raw pixels (336 x 336, 1 px cells). The
intensity-lift geometry test (scripts/lift3d_intensity_check.py) uses exactly this code path.

Conventions
- Output voxel array index order is (i, j, k) along (U, V, W); `U ~ +x (patient left)`,
  `V ~ +y (posterior)`, `W = U x V ~ +z (head)`.
- Right knees are mirrored by flipping the voxel array along i AFTER sampling (§3.4).
- `F.grid_sample` uses `padding_mode="border"` (the plan leaves padding unspecified): the valid
  mask already admits the half-cell margin [-0.5, N-0.5], and border padding keeps that margin
  from blending with zeros.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from rsna_baseline.config import SLOTS

from .geometry import SeriesGeometry
from .manifest import Manifest

GRID_N = 32
VOXEL_MM = 4.5
IMG = 336
TOKEN_GRID = 24                      # 336 / 14
SLOT_NAMES = tuple(s[0] for s in SLOTS)
SLOT_PRIORITY = ("SAG_FLUID_FS", "SAG_FLUID_NOFS", "SAG_T1", "COR_FLUID_FS", "COR_T1",
                 "AX_FLUID_FS")


@dataclass(frozen=True)
class SlotSeries:
    """One slot-series as the lift sees it: geometry + how the 2D cache cropped/mirrored it."""
    series_idx: int
    slot: str
    plane: str
    side: str | None
    geom: SeriesGeometry
    r0: int
    c0: int
    h: int
    w: int
    offset: int                       # global row offset into the S2 slice memmap

    @property
    def n_slices(self) -> int:
        return self.geom.n_slices


def study_series(man: Manifest, study: str) -> dict[str, SlotSeries]:
    """Present slot-series of a study with usable geometry, keyed by slot name.

    Rows with no slot (the extra series of an every-series manifest, slot "") are skipped: the frame and every
    slot-keyed consumer see exactly the slot manifest's view."""
    out = {}
    for r in man.series[man.series["study"] == study].itertuples(index=False):
        if not bool(r.geom_ok) or not isinstance(r.slot, str) or not r.slot:
            continue
        out[r.slot] = SlotSeries(
            series_idx=int(r.series_idx), slot=r.slot, plane=r.plane,
            side=r.side if r.side in ("L", "R") else None,
            geom=man.geometry(int(r.series_idx)), r0=int(r.r0), c0=int(r.c0),
            h=int(r.h), w=int(r.w), offset=int(r.offset))
    return out


@dataclass(frozen=True)
class CanonicalFrame:
    centre: np.ndarray                # (3,) patient mm
    axes: np.ndarray                  # (3, 3) rows U, V, W (unit, right-handed)
    side: str | None
    ref_slot: str


def canonical_frame(series: dict[str, SlotSeries]) -> CanonicalFrame:
    """§3.4: axes from the highest-priority present slot, centre = mean crop centre."""
    ref_slot = next((s for s in SLOT_PRIORITY if s in series), None)
    if ref_slot is None:
        raise ValueError(f"no reference slot among {sorted(series)}")
    g = series[ref_slot].geom
    cand = np.stack([g.row_dir, g.col_dir, g.normal])          # candidate axes
    # 3x3 assignment: candidate perm[p] -> patient axis p, maximising total |dot|.
    best = max(itertools.permutations(range(3)),
               key=lambda perm: sum(abs(cand[perm[p], p]) for p in range(3)))
    U = cand[best[0]] * np.sign(cand[best[0], 0])
    V = cand[best[1]] * np.sign(cand[best[1], 1])
    W = np.cross(U, V)
    if W[2] <= 0:
        raise ValueError(f"canonical W does not point head-ward: {W}")
    sides = {s.side for s in series.values()}
    if len(sides) != 1:
        raise ValueError(f"slot-series disagree on side: {sides}")
    centres = [s.geom.pixel_to_patient(s.n_slices // 2, s.geom.shape_rc[0] // 2,
                                       s.geom.shape_rc[1] // 2) for s in series.values()]
    return CanonicalFrame(centre=np.mean(centres, axis=0), axes=np.stack([U, V, W]),
                          side=sides.pop(), ref_slot=ref_slot)


MAX_SLOT_OFFSET_MM = 100.0


def crop_centre(ss: SlotSeries) -> np.ndarray:
    """Patient-mm centre of the 2D crop: P(mid slice, R//2, C//2) (§3.4)."""
    g = ss.geom
    return g.pixel_to_patient(ss.n_slices // 2, g.shape_rc[0] // 2, g.shape_rc[1] // 2)


def study_frame(man: Manifest, study: str) -> tuple[dict[str, SlotSeries], CanonicalFrame, tuple[str, ...]]:
    """The slot set + frame every TRAINED arm uses (tamaraw, quoll, Gate #0), coordinator rule 2026-09-13.

    Mixed-position studies (a slot's crop centre > 100 mm from the reference slot's - measured: 8
    studies, 18 slots, series from both knees): those slots are ABSENT and the canonical centre is
    the reference slot's crop centre. Every other study keeps the S4-validated frame (mean crop
    centre over its slots). -> (present series, frame, dropped slot names).
    """
    series = study_series(man, study)
    ref = next((s for s in SLOT_PRIORITY if s in series), None)
    if ref is None:
        raise ValueError(f"{study}: no reference slot")
    rc = crop_centre(series[ref])
    far = tuple(k for k, v in series.items() if np.linalg.norm(crop_centre(v) - rc) > MAX_SLOT_OFFSET_MM)
    if not far:
        return series, canonical_frame(series), ()
    kept = {k: v for k, v in series.items() if k not in far}
    f = canonical_frame(kept)
    return kept, CanonicalFrame(centre=rc, axes=f.axes, side=f.side, ref_slot=f.ref_slot), far


@dataclass(frozen=True)
class RigidJitter:
    """Training-time grid jitter: rotation about W, translation, isotropic scale."""
    rot_deg: float = 8.0
    trans_mm: float = 4.0
    scale: float = 0.05

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
        th = np.deg2rad(rng.uniform(-self.rot_deg, self.rot_deg))
        c, s = np.cos(th), np.sin(th)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])    # in (U, V, W) coords
        return rot, rng.uniform(-self.trans_mm, self.trans_mm, 3), 1.0 + rng.uniform(-self.scale, self.scale)


def voxel_centres(frame: CanonicalFrame, n: int = GRID_N, voxel_mm: float = VOXEL_MM,
                  jitter: tuple[np.ndarray, np.ndarray, float] | None = None,
                  shift_uvw_mm: np.ndarray | None = None) -> np.ndarray:
    """[n, n, n, 3] patient-mm centres; P(i,j,k) = centre + ((i,j,k) - (n-1)/2)·voxel·(U,V,W).

    `jitter` = a `RigidJitter.sample()` draw; `shift_uvw_mm` translates the grid (diagnostics).
    """
    a = (np.arange(n) - (n - 1) / 2) * voxel_mm
    q = np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1)          # (U, V, W) mm
    if jitter is not None:
        rot, t, s = jitter
        q = s * (q @ rot.T) + t
    if shift_uvw_mm is not None:
        q = q + np.asarray(shift_uvw_mm, dtype=float)
    return frame.centre + q @ frame.axes


def token_coords(ss: SlotSeries, P: np.ndarray, grid: int = TOKEN_GRID) -> np.ndarray:
    """§3.5 steps 1-4: patient mm -> [..., 3] (s, ty, tx) in cell units of a `grid`² map."""
    sri = ss.geom.patient_to_index(P)
    s, row, col = sri[..., 0], sri[..., 1], sri[..., 2]
    y = (row - ss.r0 + 0.5) * IMG / ss.h - 0.5
    x = (col - ss.c0 + 0.5) * IMG / ss.w - 0.5
    if ss.side == "R" and ss.plane in ("Coronal", "Axial"):
        x = (IMG - 1) - x
    cell = IMG / grid
    return np.stack([s, (y + 0.5) / cell - 0.5, (x + 0.5) / cell - 0.5], axis=-1)


def lift(volumes: dict[str, torch.Tensor], coords: dict[str, np.ndarray], side: str | None,
         slots: tuple[str, ...] = SLOT_NAMES) -> tuple[torch.Tensor, torch.Tensor]:
    """§3.5 step 5 + mirror. volumes[slot] (C, S, H, W); coords[slot] [n, n, n, 3] (s, ty, tx).

    -> (feat [n_slot, C, n, n, n], mask [n_slot, n, n, n] bool), slots absent from `volumes`
    are zero with an all-False mask.
    """
    first = next(iter(volumes.values()))
    C, n = first.shape[0], next(iter(coords.values())).shape[0]
    feat = torch.zeros((len(slots), C, n, n, n), dtype=first.dtype, device=first.device)
    mask = torch.zeros((len(slots), n, n, n), dtype=torch.bool, device=first.device)
    for k, slot in enumerate(slots):
        if slot not in volumes:
            continue
        vol = volumes[slot]
        _, S, H, W = vol.shape
        t = torch.as_tensor(coords[slot], dtype=vol.dtype, device=vol.device)
        g = torch.stack([(t[..., 2] + 0.5) / W * 2 - 1,        # x -> W axis
                         (t[..., 1] + 0.5) / H * 2 - 1,        # y -> H axis
                         (t[..., 0] + 0.5) / S * 2 - 1], -1)   # s -> D axis
        mask[k] = (g.abs() <= 1).all(-1)
        feat[k] = F.grid_sample(vol[None], g[None], mode="bilinear", padding_mode="border",
                                align_corners=False)[0]
    if side == "R":
        feat, mask = feat.flip(2), mask.flip(1)
    return feat, mask


def lift_study(series: dict[str, SlotSeries], volumes: dict[str, torch.Tensor],
               grid: int = TOKEN_GRID, n: int = GRID_N, voxel_mm: float = VOXEL_MM,
               jitter: tuple[np.ndarray, np.ndarray, float] | None = None,
               shift_uvw_mm: dict[str, np.ndarray] | None = None,
               frame: CanonicalFrame | None = None) -> tuple[torch.Tensor, torch.Tensor, CanonicalFrame]:
    """Frame + voxel centres + per-slot coords + lift, for the slots present in `volumes`.

    `shift_uvw_mm[slot]` moves only that slot's sampling grid (registration diagnostics).
    """
    frame = frame or canonical_frame(series)
    P = voxel_centres(frame, n, voxel_mm, jitter)
    coords = {}
    for slot in volumes:
        Ps = P if not shift_uvw_mm or slot not in shift_uvw_mm else \
            P + np.asarray(shift_uvw_mm[slot], dtype=float) @ frame.axes
        coords[slot] = token_coords(series[slot], Ps, grid)
    feat, mask = lift(volumes, coords, frame.side)
    return feat, mask, frame
