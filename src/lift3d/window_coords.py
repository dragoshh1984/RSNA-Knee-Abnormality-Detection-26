"""S9 of NEXT_STEPS_3d_lift: a window-MIL window -> DICOM pixel -> patient mm -> canonical grid.

A window-MIL window is one DINOv2 patch token of one triplet of one slot-series. In the model
(`dualstage.v2model._forward_window_mil`) its index within a series is
`w = ti * 576 + r * 24 + c`: triplet `ti` of `k_eval`, patch row `r`, column `c` (timm patch
tokens, prefix removed, row-major).

Chain, each step mirroring the code that produced the pixels:
1. triplet -> 2D-cache slice index `t`: `dualstage.v2data.load_triplets` at jitter=False over the
   production `n_distinct.npy` count (channel 1 = the centre slice of the triplet).
2. `t` -> DICOM slice: the padded band list of `read_slot`, REVERSED for right-knee sagittal
   (`normalise_laterality` flips the slice axis). NB the production `n_distinct` walks back from
   the END for trailing repeats; for right-knee sagittal the repeats are at the FRONT, so it
   reads 24 there - this map honours the padded list, so duplicated cache slices map to the
   same DICOM slice, exactly as the pixels do.
3. patch (r, c) -> 336 px centre `y = 14 r + 6.5`, `x = 14 c + 6.5`; right-knee coronal/axial
   un-flip `x = 335 - x`; invert the crop/resize of §3.5 -> original (row, col).
4. `geometry.pixel_to_patient` -> P; `patient_to_grid` -> fractional (i, j, k) in the array
   index space of `lift.lift`'s output (right knees: i reversed, as the voxel array is).
"""

from __future__ import annotations

import numpy as np

from .lift import GRID_N, IMG, VOXEL_MM, CanonicalFrame, SlotSeries

PATCH = 14
TOKENS = IMG // PATCH                 # 24
TOKENS_PER_TRIPLET = TOKENS * TOKENS  # 576


def triplet_cache_indices(n_distinct: int, k: int = 6) -> np.ndarray:
    """[k, 3] 2D-cache slice indices of each deterministic triplet (= load_triplets, jitter off)."""
    from dualstage.v2data import triplet_centres       # read-only reuse of the production rule
    out = np.zeros((k, 3), np.int64)
    if n_distinct <= 0:
        raise ValueError("absent slot has no triplets")
    for ti, c in enumerate(triplet_centres(n_distinct, k, False, None)):
        lo = max(0, min(c - 1, n_distinct - 3)) if n_distinct >= 3 else 0
        out[ti] = np.clip(np.arange(lo, lo + 3), 0, n_distinct - 1)
    return out


def cache_to_dicom(band_idx: np.ndarray, side: str | None, plane: str) -> np.ndarray:
    """[24] DICOM slice index held at each 2D-cache slice index."""
    band_idx = np.asarray(band_idx)
    return band_idx[::-1].copy() if (side == "R" and plane == "Sagittal") else band_idx.copy()


def split_window(w: int | np.ndarray) -> tuple:
    """window index within a series -> (triplet, patch row, patch col)."""
    w = np.asarray(w)
    return w // TOKENS_PER_TRIPLET, (w % TOKENS_PER_TRIPLET) // TOKENS, (w % TOKENS_PER_TRIPLET) % TOKENS


def patch_to_pixel(ss: SlotSeries, r: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """patch (r, c) -> fractional ORIGINAL-image (row, col) of the patch centre (inverse of §3.5)."""
    y = (np.asarray(r, float) + 0.5) * PATCH - 0.5
    x = (np.asarray(c, float) + 0.5) * PATCH - 0.5
    if ss.side == "R" and ss.plane in ("Coronal", "Axial"):
        x = (IMG - 1) - x
    return (y + 0.5) * ss.h / IMG - 0.5 + ss.r0, (x + 0.5) * ss.w / IMG - 0.5 + ss.c0


def window_to_dicom(ss: SlotSeries, band_idx: np.ndarray, n_distinct: int, w: int | np.ndarray,
                    k_eval: int = 6, channel: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> (dicom slice s [int], row, col, cache slice t [int]) for window index/indices `w`."""
    ti, r, c = split_window(w)
    t = triplet_cache_indices(n_distinct, k_eval)[ti, channel]
    s = cache_to_dicom(band_idx, ss.side, ss.plane)[t]
    row, col = patch_to_pixel(ss, r, c)
    return s, row, col, t


def patient_to_grid(frame: CanonicalFrame, P: np.ndarray, n: int = GRID_N,
                    voxel_mm: float = VOXEL_MM) -> np.ndarray:
    """[..., 3] patient mm -> fractional (i, j, k) in `lift.lift`'s output index space."""
    q = (np.asarray(P, float) - frame.centre) @ frame.axes.T / voxel_mm + (n - 1) / 2
    if frame.side == "R":
        q[..., 0] = (n - 1) - q[..., 0]
    return q


def grid_to_normalized(ijk: np.ndarray, n: int = GRID_N) -> np.ndarray:
    """(i, j, k) -> grid_sample coords (x, y, z) = (k, j, i) for a (C, n, n, n) volume, align_corners=False."""
    ijk = np.asarray(ijk, float)
    return np.stack([(ijk[..., 2] + 0.5) / n * 2 - 1, (ijk[..., 1] + 0.5) / n * 2 - 1,
                     (ijk[..., 0] + 0.5) / n * 2 - 1], axis=-1)


def window_to_grid(ss: SlotSeries, frame: CanonicalFrame, band_idx: np.ndarray, n_distinct: int,
                   w: int | np.ndarray, k_eval: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """-> (patient P [..., 3], canonical grid (i, j, k) [..., 3]) of window centres."""
    s, row, col, _ = window_to_dicom(ss, band_idx, n_distinct, w, k_eval)
    P = ss.geom.pixel_to_patient(np.asarray(s, np.int64), row, col)
    return P, patient_to_grid(frame, P)
