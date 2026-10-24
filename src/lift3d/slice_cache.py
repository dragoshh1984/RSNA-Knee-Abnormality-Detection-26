"""S2 of NEXT_STEPS_3d_lift: decode EVERY slice of a slot-series with `read_slot`'s pixels.

`read_slot` reads a padded 24-index band and normalises with percentiles of that band. The
lift needs every slice, but on the same intensity scale and at the same crop/resize, so the
2D and 3D branches see identical pixels wherever they overlap. This module therefore:

  1. decodes every slice (rescale slope/intercept, same try/except as read_slot);
  2. rebuilds read_slot's padded band volume from those decodes - including its decode-failure
     fill (nearest decoded BAND position) and its shape rule (a plane whose shape differs from
     the first band plane becomes zeros) - and takes the 1st/99th percentile over it;
  3. applies the same crop, normalisation, bilinear resize and uint8 rounding to all slices,
     in chunks (bilinear resize treats each channel independently, so chunking is exact);
  4. mirrors right knees horizontally for coronal/axial. Sagittal is stored in DICOM order:
     the 2D rule's slice reversal is applied where slices are consumed (plan §3.3), because
     tokens and geometry are indexed by DICOM slice.

Non-band slices that fail to decode are filled from the nearest decoded DICOM slice; a band
slice that fails takes read_slot's band-rule fill so it stays parity-exact.
"""

from __future__ import annotations

import os

import numpy as np
import pydicom

from rsna_baseline import config as bconfig

IMG = 336
RESIZE_CHUNK = 32          # slices per bilinear call; bounds float64 transients

# Per-series stats written beside the memmap, one float64 row per series.
STAT_COLUMNS = ["status", "lo_v", "hi_v", "n_decode_fail", "n_shape_zeroed", "dec_h", "dec_w",
                "crop", "seconds"]
STATUS_OK, STATUS_ABSENT = 1.0, 2.0   # absent = no band slice decodes (read_slot returns None)

_torch = None


def _init_torch():
    global _torch
    if _torch is None:
        import torch
        torch.set_num_threads(1)
        _torch = torch
    return _torch


def _decode(path: str) -> np.ndarray | None:
    try:
        ds = pydicom.dcmread(path, force=True)
        a = ds.pixel_array.astype(np.float32)
        sl = float(getattr(ds, "RescaleSlope", 1) or 1)
        ic = float(getattr(ds, "RescaleIntercept", 0) or 0)
        return a * sl + ic
    except Exception:
        return None


def process_series(series_dir: str, files: list[str], band_idx: np.ndarray, px: float,
                   plane: str, side: str) -> tuple[np.ndarray | None, dict]:
    """-> (uint8 [n, 336, 336] or None if absent, stats)."""
    torch = _init_torch()
    F = torch.nn.functional
    from rsna_baseline.data.dicom_read import intensity_percentiles   # after _init_torch: it imports torch
    planes = [_decode(os.path.join(series_dir, f)) for f in files]
    n = len(planes)
    stats = {"n_decode_fail": sum(p is None for p in planes), "n_shape_zeroed": 0,
             "lo_v": np.nan, "hi_v": np.nan, "dec_h": -1, "dec_w": -1, "crop": 0}

    # read_slot's band volume, failure fill in BAND position space
    band = [planes[int(i)] for i in band_idx]
    got = [k for k, p in enumerate(band) if p is not None]
    if not got:
        return None, stats
    band_fill: dict[int, np.ndarray] = {}
    for k, p in enumerate(band):
        if p is None:
            band[k] = band[min(got, key=lambda j: abs(j - k))]
            band_fill.setdefault(int(band_idx[k]), band[k])
    shp = band[0].shape
    band = [p if p.shape == shp else np.zeros(shp, np.float32) for p in band]

    decoded = [i for i, p in enumerate(planes) if p is not None]
    full = []
    for i, p in enumerate(planes):
        if p is None:
            p = band_fill.get(i)
            if p is None:
                p = planes[min(decoded, key=lambda j: abs(j - i))]
        if p.shape != shp:
            p = np.zeros(shp, np.float32)
            stats["n_shape_zeroed"] += 1
        full.append(p)

    h, w = shp
    stats["dec_h"], stats["dec_w"] = h, w
    vol_band = np.stack(band)
    sl_r = sl_c = slice(None)
    if px and np.isfinite(px) and px > 0:
        want = int(round(bconfig.CROP_MM / px))
        if 16 < want < min(h, w):
            cy, cx, half = h // 2, w // 2, want // 2
            sl_r = slice(max(0, cy - half), cy + half)
            sl_c = slice(max(0, cx - half), cx + half)
            stats["crop"] = 1
    vol_band = vol_band[:, sl_r, sl_c]
    lo_v, hi_v = np.percentile(vol_band, list(intensity_percentiles()))
    stats["lo_v"], stats["hi_v"] = float(lo_v), float(hi_v)
    denom = max(hi_v - lo_v, 1e-6)

    out = np.empty((n, IMG, IMG), np.uint8)
    for c0 in range(0, n, RESIZE_CHUNK):
        vol = np.stack(full[c0:c0 + RESIZE_CHUNK])[:, sl_r, sl_c]
        vol = np.clip((vol - lo_v) / denom, 0, 1)
        t = torch.from_numpy(np.ascontiguousarray(vol)).unsqueeze(0)
        t = F.interpolate(t, size=(IMG, IMG), mode="bilinear", align_corners=False)
        out[c0:c0 + RESIZE_CHUNK] = (t.squeeze(0) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
    if side == "R" and plane in ("Coronal", "Axial"):
        out = np.ascontiguousarray(out[:, :, ::-1])
    return out, stats


def worker(job: tuple) -> tuple[int, list[float]]:
    """Pool entry: decode one series and pwrite it at its global offset. -> (series_idx, stats row)."""
    import time
    (series_idx, pix_path, offset, series_dir, files, band_idx, px, plane, side) = job
    t0 = time.time()
    arr, st = process_series(series_dir, files, np.asarray(band_idx), px, plane, side)
    if arr is not None:
        if arr.shape[0] != len(files):
            raise RuntimeError(f"series {series_idx}: {arr.shape[0]} slices for {len(files)} files")
        fd = os.open(pix_path, os.O_WRONLY)
        try:
            buf = arr.tobytes()
            written = os.pwrite(fd, buf, offset * IMG * IMG)
            if written != len(buf):
                raise OSError(f"series {series_idx}: short write {written}/{len(buf)}")
        finally:
            os.close(fd)
    row = [STATUS_OK if arr is not None else STATUS_ABSENT, st["lo_v"], st["hi_v"],
           st["n_decode_fail"], st["n_shape_zeroed"], st["dec_h"], st["dec_w"], st["crop"],
           time.time() - t0]
    return series_idx, row
