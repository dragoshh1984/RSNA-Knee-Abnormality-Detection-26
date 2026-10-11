"""S1 of NEXT_STEPS_3d_lift: one row per slot-series, with everything the 3D lift needs.

Which series fill the six slots, which side the knee is, and how `read_slot` crops a series
are decided by the baseline code (`walk` -> `annotate` -> `pick_slots`, `lat_of`) called
verbatim, so the lift and the 2D cache cannot disagree on them. What the baseline throws
away and the lift needs - every slice's ImagePositionPatient, the orientation, the stored
slice order - is read here from every slice header and ordered by `lift3d.geometry`.

On-disk layout (`cache/lift3d_manifest/`). No parquet: pyarrow is not in the environment and
a dependency change was not worth making while a training job holds the venv.

  series.csv    one row per slot-series, scalar columns (see `SERIES_COLUMNS`)
  arrays.npz    axes [n_series, 3, 3] (rows r, c, n), band_idx [n_series, 24] int32,
                ipp [n_slices_total, 3] float64 indexed by the global slice offset
  files.txt     n_slices_total file names in stored order, same global offset
  meta.json     counts, rules, timings, acceptance results

The global offset is shared with `cache/lift3d_slices_336/slices.u8`: rows
`offset : offset + n_slices` of `ipp`, `files.txt` and the slice memmap are the same slices.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pydicom

from rsna_baseline import config as bconfig

from .geometry import GEOMETRY_TAGS, SeriesGeometry, geometry_from_headers

CACHE_SLICES = 24          # read_slot's n_slice for cache/dualstage_24sl_336px (K_CACHE)
IMG = 336

SERIES_COLUMNS = [
    "series_idx", "study", "slot", "slot_idx", "series_uid", "plane", "side", "dir",
    "n_slices", "offset", "px", "want", "crop", "r0", "c0", "h", "w", "R", "C", "dr", "dc",
    "slice_gap", "lat_tag", "n_band_distinct", "geom_ok", "geom_err", "order_source",
    "order_geom_eq_2d", "order_native_eq_2d", "n_header_fail",
]


def band_indices(n: int, n_slice: int | None = None) -> np.ndarray:
    """The padded slice-index list `read_slot` reads (DICOM order, before any mirroring).

    `n_slice` defaults to the module's CACHE_SLICES read at CALL time, so a builder can override it."""
    n_slice = CACHE_SLICES if n_slice is None else n_slice
    lo, hi = int(bconfig.SLICE_BAND[0] * (n - 1)), int(bconfig.SLICE_BAND[1] * (n - 1))
    idx = np.unique(np.linspace(lo, hi, n_slice).astype(int)) if hi > lo else np.array([n // 2])
    while len(idx) < n_slice:
        idx = np.append(idx, idx[-1])
    return idx[:n_slice].astype(np.int32)


def crop_params(px: float, R: int, C: int) -> tuple[int, bool, int, int, int, int]:
    """-> (want, crop_applied, r0, c0, h, w) exactly as `read_slot` crops an (R, C) image.

    `want` is -1 when PixelSpacing is unusable (read_slot then skips the crop).
    """
    want = -1
    if px and np.isfinite(px) and px > 0:
        want = int(round(bconfig.CROP_MM / px))
        if 16 < want < min(R, C):
            half = want // 2
            return want, True, R // 2 - half, C // 2 - half, 2 * half, 2 * half
    return want, False, 0, 0, R, C


def _native_order(files: list[str], headers: list) -> list[str]:
    """`rsna_baseline...order_slices` under RULES_NATIVE, on headers already read.

    Replicated for diagnosis only: when the geometry order and the 2D order disagree this
    says whether the 2D rule itself would have produced the 2D order.
    """
    keyed = []
    for f, ds in zip(files, headers):
        k = None
        try:
            iop = np.asarray(ds.ImageOrientationPatient, dtype=float)
            ipp = np.asarray(ds.ImagePositionPatient, dtype=float)
            k = float(np.dot(ipp, np.cross(iop[:3], iop[3:])))
        except Exception:
            try:
                k = float(ds.InstanceNumber)
            except Exception:
                k = None
        keyed.append((k, f))
    if any(k is None for k, _ in keyed):
        return list(files)
    return [f for _, f in sorted(keyed, key=lambda t: t[0])]


def read_series_headers(job: tuple[int, str, list[str]]) -> dict:
    """Worker: every slice header of one series -> geometry (or the reason there is none)."""
    series_idx, series_dir, files = job
    headers, n_fail = [], 0
    for f in files:
        try:
            headers.append(pydicom.dcmread(os.path.join(series_dir, f), force=True,
                                           stop_before_pixels=True,
                                           specific_tags=GEOMETRY_TAGS + ["InstanceNumber"]))
        except Exception:
            headers.append(None)
            n_fail += 1

    raw_ipp = np.full((len(files), 3), np.nan)
    for i, ds in enumerate(headers):
        try:
            raw_ipp[i] = [float(x) for x in ds.ImagePositionPatient[:3]]
        except Exception:
            pass

    out = {"series_idx": series_idx, "n_header_fail": n_fail,
           "native_order": _native_order(files, headers), "raw_ipp": raw_ipp,
           "files": list(files), "geom": None, "geom_err": ""}
    try:
        if n_fail:
            raise ValueError(f"{n_fail} unreadable headers")
        out["geom"] = geometry_from_headers(series_dir, files, headers)
    except (ValueError, AttributeError, TypeError) as exc:
        out["geom_err"] = f"{type(exc).__name__}: {str(exc).replace(series_dir, '')[:160]}"
    return out


@dataclass(frozen=True)
class Manifest:
    """Loaded `cache/lift3d_manifest/`."""
    series: "pd.DataFrame"      # noqa: F821  (pandas imported lazily by load())
    axes: np.ndarray            # [n_series, 3, 3] rows r, c, n
    band_idx: np.ndarray        # [n_series, 24]
    ipp: np.ndarray             # [n_slices_total, 3]
    files: list[str]            # [n_slices_total]
    meta: dict

    def geometry(self, series_idx: int) -> SeriesGeometry:
        """SeriesGeometry of one slot-series, rebuilt from the manifest (no header reads)."""
        row = self.series.iloc[series_idx]
        if not bool(row.geom_ok):
            raise ValueError(f"series {series_idx} has no usable geometry: {row.geom_err}")
        o, n = int(row.offset), int(row.n_slices)
        r, c, nrm = self.axes[series_idx]
        lat = row.lat_tag if isinstance(row.lat_tag, str) and row.lat_tag in ("L", "R") else None
        return SeriesGeometry(
            series_dir=str(row.dir), files=tuple(self.files[o:o + n]),
            row_dir=r, col_dir=c, normal=nrm, positions=self.ipp[o:o + n],
            spacing_rc=(float(row.dr), float(row.dc)), shape_rc=(int(row.R), int(row.C)),
            slice_gap=float(row.slice_gap), laterality_tag=lat, description="")


def load(manifest_dir) -> Manifest:
    import json
    from pathlib import Path

    import pandas as pd

    d = Path(manifest_dir)
    series = pd.read_csv(d / "series.csv", keep_default_na=False,
                         dtype={"side": str, "lat_tag": str, "geom_err": str})
    arr = np.load(d / "arrays.npz")
    files = (d / "files.txt").read_text().split("\n")
    meta = json.loads((d / "meta.json").read_text())
    if len(files) != int(meta["n_slices_total"]) or len(series) != int(meta["n_series"]):
        raise ValueError(f"{d}: manifest files disagree with meta.json")
    return Manifest(series=series, axes=arr["axes"], band_idx=arr["band_idx"], ipp=arr["ipp"],
                    files=files, meta=meta)
