"""Patient-space geometry of a DICOM series: the one place the pixel <-> millimetre map lives.

DICOM patient coordinates are LPS millimetres: +x is the patient's left, +y posterior, +z
head. For one slice with ImagePositionPatient `p` (the CENTRE of pixel [0, 0]),
ImageOrientationPatient `(r, c)` and PixelSpacing `(dr, dc)`:

    P(row, col) = p + col * dc * r + row * dr * c

`r` points along increasing COLUMN index and `c` along increasing ROW index; PixelSpacing[0]
is the spacing between rows (measured along `c`), PixelSpacing[1] between columns (along
`r`). Slices are ordered by `k = p . n` with `n = r x c`.

The alignment viewer (`scripts/viz_alignment_viser.py`) and the planned 3D lift both call
this module, so what the viewer shows as aligned is exactly what the lift will sample.

Measured 2026-09-12 (docs/research_3d_lifting.md): header geometry alone registers sagittal
and coronal content to <= 2 mm in 15/16 studies; FrameOfReferenceUID differs for every series
because the anonymiser re-mints it, so it is NOT a usable "same frame" test here.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pydicom

# In-plane origin drift between slices of one stack. A parallel stack has exactly zero
# (measured 0.0 mm over 205 series); anything larger means the "series" is several stacks
# or a reformat, and a single in-plane origin would silently mis-place part of it.
MAX_INPLANE_DRIFT_MM = 0.5
ORIENTATION_TOL = 1e-3


@dataclass(frozen=True)
class SeriesGeometry:
    series_dir: str
    files: tuple[str, ...]            # ordered along +normal
    row_dir: np.ndarray               # r: unit vector of increasing column index
    col_dir: np.ndarray               # c: unit vector of increasing row index
    normal: np.ndarray                # n = r x c
    positions: np.ndarray             # [S, 3] ImagePositionPatient per ordered slice, mm
    spacing_rc: tuple[float, float]   # (between rows, between columns), mm
    shape_rc: tuple[int, int]         # (Rows, Columns)
    slice_gap: float                  # median centre-to-centre distance along normal, mm
    laterality_tag: str | None        # 'L' / 'R' from (0020,0060) if present
    description: str

    @property
    def n_slices(self) -> int:
        return len(self.files)

    @property
    def slice_k(self) -> np.ndarray:
        """Signed through-plane coordinate of every slice, mm, increasing."""
        return self.positions @ self.normal

    def pixel_to_patient(self, s: np.ndarray | int, row: np.ndarray | float,
                         col: np.ndarray | float) -> np.ndarray:
        """Integer slice index + (fractional) pixel coordinates -> [..., 3] patient mm."""
        s = np.asarray(s)
        if not np.issubdtype(s.dtype, np.integer):
            raise TypeError("slice index must be integer; slices need not be evenly spaced")
        row, col = np.asarray(row, dtype=float), np.asarray(col, dtype=float)
        dr, dc = self.spacing_rc
        return (self.positions[s] + col[..., None] * dc * self.row_dir
                + row[..., None] * dr * self.col_dir)

    def patient_to_index(self, points: np.ndarray) -> np.ndarray:
        """[..., 3] patient mm -> [..., 3] fractional (slice, row, col).

        The slice coordinate interpolates between the actual slice positions (so uneven
        spacing is honoured) and extrapolates at the median gap outside the stack, so callers
        can mask with 0 <= s <= S-1 rather than receiving clamped, wrong-but-valid indices.
        """
        points = np.asarray(points, dtype=float)
        d = points - self.positions[0]
        dr, dc = self.spacing_rc
        col = d @ self.row_dir / dc
        row = d @ self.col_dir / dr
        k, kq = self.slice_k, points @ self.normal
        s = np.interp(kq, k, np.arange(self.n_slices, dtype=float))
        s = np.where(kq < k[0], (kq - k[0]) / self.slice_gap, s)
        s = np.where(kq > k[-1], self.n_slices - 1 + (kq - k[-1]) / self.slice_gap, s)
        return np.stack([s, row, col], axis=-1)

    def slice_corners(self, s: int) -> np.ndarray:
        """[4, 3] outer pixel-EDGE corners of slice `s`, in drawing order."""
        R, C = self.shape_rc
        rows = np.array([-0.5, -0.5, R - 0.5, R - 0.5])
        cols = np.array([-0.5, C - 0.5, C - 0.5, -0.5])
        return self.pixel_to_patient(np.full(4, s), rows, cols)

    def center(self) -> np.ndarray:
        """Patient-mm centre of the whole stack (pixel centres, mid-way along the normal)."""
        R, C = self.shape_rc
        mid = 0.5 * (self.pixel_to_patient(0, (R - 1) / 2, (C - 1) / 2)
                     + self.pixel_to_patient(self.n_slices - 1, (R - 1) / 2, (C - 1) / 2))
        return mid

    def inplane_square_corners(self, s: int, side_mm: float) -> np.ndarray:
        """[4, 3] corners of a `side_mm` square centred on the pixel-grid centre of slice `s`.

        This mirrors `rsna_baseline.data.dicom_read.read_slot`, which crops CROP_MM around
        pixel (h // 2, w // 2) - the IMAGE centre, not an anatomical one.
        """
        R, C = self.shape_rc
        dr, dc = self.spacing_rc
        half_r, half_c = side_mm / (2 * dr), side_mm / (2 * dc)
        cr, cc = R // 2, C // 2
        rows = np.array([cr - half_r, cr - half_r, cr + half_r, cr + half_r])
        cols = np.array([cc - half_c, cc + half_c, cc + half_c, cc - half_c])
        return self.pixel_to_patient(np.full(4, s), rows, cols)


def _vec(ds: pydicom.Dataset, tag: str, n: int, path: str) -> np.ndarray:
    value = getattr(ds, tag, None)
    if value is None or len(value) < n:
        raise ValueError(f"{path}: missing or short {tag}")
    return np.asarray([float(x) for x in value[:n]], dtype=float)


def load_series_geometry(series_dir: str, n_threads: int = 8) -> SeriesGeometry:
    """Read every header of one series and order its slices along the normal.

    Raises ValueError when the series is not a single parallel stack (mixed orientation,
    mixed matrix/spacing, in-plane origin drift), because one affine cannot describe it.
    """
    files = sorted(f for f in os.listdir(series_dir) if f.endswith(".dcm"))
    if not files:
        raise ValueError(f"{series_dir}: no .dcm files")

    def read(name: str) -> pydicom.Dataset:
        return pydicom.dcmread(os.path.join(series_dir, name), stop_before_pixels=True)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        headers = list(pool.map(read, files))
    return geometry_from_headers(series_dir, files, headers)


# Tags `geometry_from_headers` reads; pass as `specific_tags` to skip parsing the rest.
GEOMETRY_TAGS = ["ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing", "Rows",
                 "Columns", "SliceThickness", "Laterality", "SeriesDescription"]


def geometry_from_headers(series_dir: str, files: list[str],
                          headers: list[pydicom.Dataset]) -> SeriesGeometry:
    """Order + validate already-read headers (`headers[i]` belongs to `files[i]`).

    Split out of `load_series_geometry` so a corpus pass (the lift3d manifest) can read
    headers with `specific_tags` in its own worker pool and still go through the one
    validation and ordering rule.
    """
    if len(files) != len(headers) or not files:
        raise ValueError(f"{series_dir}: {len(files)} files vs {len(headers)} headers")
    iop = np.stack([_vec(h, "ImageOrientationPatient", 6, series_dir) for h in headers])
    if np.abs(iop - iop[0]).max() > ORIENTATION_TOL:
        raise ValueError(f"{series_dir}: slices have different orientations")
    r, c = iop[0, :3], iop[0, 3:]
    r, c = r / np.linalg.norm(r), c / np.linalg.norm(c)
    n = np.cross(r, c)

    spacing = {tuple(_vec(h, "PixelSpacing", 2, series_dir)) for h in headers}
    shapes = {(int(h.Rows), int(h.Columns)) for h in headers}
    if len(spacing) != 1 or len(shapes) != 1:
        raise ValueError(f"{series_dir}: mixed PixelSpacing {spacing} or matrix {shapes}")

    ipp = np.stack([_vec(h, "ImagePositionPatient", 3, series_dir) for h in headers])
    order = np.argsort(ipp @ n, kind="stable")
    ipp = ipp[order]
    offsets = ipp - ipp[0]
    drift = np.abs(offsets - np.outer(offsets @ n, n)).max()
    if drift > MAX_INPLANE_DRIFT_MM:
        raise ValueError(f"{series_dir}: in-plane origin drifts {drift:.2f} mm across slices")

    k = ipp @ n
    if len(k) > 1:
        gap = float(np.median(np.diff(k)))
    else:
        thickness = getattr(headers[0], "SliceThickness", None)
        if thickness is None:
            raise ValueError(f"{series_dir}: single slice and no SliceThickness")
        gap = float(thickness)
    if gap <= 0:
        raise ValueError(f"{series_dir}: non-positive slice gap {gap} (duplicate positions?)")

    tag = str(getattr(headers[0], "Laterality", "") or "").strip().upper()[:1] or None
    return SeriesGeometry(
        series_dir=series_dir,
        files=tuple(files[i] for i in order),
        row_dir=r, col_dir=c, normal=n,
        positions=ipp,
        spacing_rc=tuple(float(x) for x in next(iter(spacing))),
        shape_rc=next(iter(shapes)),
        slice_gap=gap,
        laterality_tag=tag if tag in ("L", "R") else None,
        description=str(getattr(headers[0], "SeriesDescription", "") or ""),
    )


def load_series_volume(geom: SeriesGeometry, n_threads: int = 8) -> np.ndarray:
    """Decode the ordered stack -> float32 [S, Rows, Columns], rescale slope/intercept applied."""

    def read(name: str) -> np.ndarray:
        ds = pydicom.dcmread(os.path.join(geom.series_dir, name))
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        return ds.pixel_array.astype(np.float32) * slope + intercept

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        planes = list(pool.map(read, geom.files))
    return np.stack(planes)


def study_laterality(geoms: list[SeriesGeometry], min_offset_mm: float) -> tuple[str | None, str]:
    """-> (side, source). Tag first, else the sign of the median series-centre x.

    Same rule as `rsna_baseline.data.headers.lat_of` under RULES_NATIVE, except that the
    centre here is the whole-stack centre rather than the centre of one probed slice; the
    two differ only along the normal, which for sagittal stacks is x itself, so a knee
    within a few mm of the dead zone may resolve differently.
    """
    tags = [g.laterality_tag for g in geoms if g.laterality_tag]
    if tags:
        return tags[0], "tag"
    xs = [float(g.center()[0]) for g in geoms]
    if not xs:
        return None, "none"
    m = float(np.median(xs))
    if abs(m) < min_offset_mm:
        return None, f"geometry (|x|={abs(m):.0f} mm inside dead zone)"
    return ("R" if m < 0 else "L"), f"geometry (x={m:+.0f} mm)"
