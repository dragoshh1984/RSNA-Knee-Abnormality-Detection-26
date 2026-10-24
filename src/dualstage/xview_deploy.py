"""Per-token 3D geometry at INFERENCE time, for the anchored query arms (NEXT_STEPS_queries.md).

Training builds `xview.XviewGeometry` from `cache/lift3d_manifest`, which is a corpus pass over the training
DICOM headers. The Kaggle path has no manifest: `rsna_baseline.data.build_cache` decodes the test series and keeps
pixels, not poses. This module rebuilds the same `XviewGeometry` for one chunk of test studies, directly from the
headers of the files `build_cache` actually ordered, so a deployed anchored model sees coordinates computed by the
same rule as the ones it trained on.

Contract, and the three ways a series can end up WITHOUT geometry (its tokens then get `ok = False`, no distance
bias, exactly as for the training studies whose frame could not be built):
  - a header is unreadable, or the slices disagree on orientation / spacing / shape (`geometry_from_headers`);
  - the geometry's own slice order differs from the order `build_cache` used, i.e. the pixels in the cache are not
    the slices the poses describe -- the training manifest records this as `geom_ok = False` and so do we;
  - the study's slots sit more than `MAX_SLOT_OFFSET_MM` apart (mixed-position studies), where `lift3d.lift`
    drops the far slots from the frame.

Cost: one extra header read per slice (`stop_before_pixels`, `specific_tags`), after the ordering pass has already
read one. Measured on the local corpus at ~0.4 ms per slice with 8 threads.
"""

from __future__ import annotations

from .queries import GEOMETRY_ROWS

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .xview import PLANES, SeriesPose, StudyFrame, XviewGeometry, _slots, set_image_size

HDR_THREADS = 8


def _read_series(job: tuple[int, int, str, list[str]]) -> tuple[int, int, object, str]:
    """(row, slot, dir, ordered files) -> (row, slot, SeriesGeometry | None, error)."""
    import pydicom

    from lift3d.geometry import GEOMETRY_TAGS, geometry_from_headers

    row, slot, sdir, files = job
    try:
        headers = [pydicom.dcmread(os.path.join(sdir, f), force=True, stop_before_pixels=True,
                                   specific_tags=GEOMETRY_TAGS) for f in files]
    except Exception as exc:                                  # unreadable header: no geometry, never a crash
        return row, slot, None, f"header read: {type(exc).__name__}"
    try:
        g = geometry_from_headers(sdir, list(files), headers)
    except (ValueError, AttributeError, TypeError) as exc:
        return row, slot, None, f"{type(exc).__name__}: {str(exc)[:120]}"
    if list(g.files) != list(files):
        # The cache holds the pixels in `files` order; the poses describe `g.files` order. The training manifest
        # marks exactly this case geom_ok=False rather than pairing a pose with the wrong slice.
        return row, slot, None, "geometry order != decode order"
    return row, slot, g, ""


def geometry_for_chunk(studies: list[str], slot_map: dict, lat_map: dict, M: np.ndarray, ND: np.ndarray,
                       seed: int = 2026, log=print) -> XviewGeometry:
    """`XviewGeometry` for one chunk, rows in the order of ``studies``.

    ``slot_map[study][slot_name]`` are the records `build_cache` consumed; each carries ``dir`` and, after
    `build_cache` ran, ``ordered`` (the decode's slice order). ``M`` / ``ND`` are the presence mask and distinct
    counts of that same chunk, so the geometry and the pixels describe the same series.
    """
    from lift3d.lift import MAX_SLOT_OFFSET_MM, SLOT_PRIORITY, CanonicalFrame, canonical_frame, crop_centre
    from lift3d.lift import SlotSeries
    from lift3d import manifest as _lman
    from lift3d.manifest import band_indices, crop_params
    from lift3d.window_coords import cache_to_dicom

    from rsna_baseline import config as bconfig

    # token grid of the pixels this chunk was decoded at (adopt_config_globals set it from the member's pixel group)
    set_image_size(int(bconfig.IMG))
    t0 = time.time()
    slot_names = [n for n, _ in _slots()]
    slot_plane = {n: p for n, p in _slots()}
    jobs, meta = [], {}
    for i, study in enumerate(studies):
        for s, name in enumerate(slot_names):
            rec = slot_map.get(study, {}).get(name)
            if rec is None or M[i, s] <= 0.5:
                continue
            files = rec.get("ordered")
            if not files:
                raise RuntimeError(f"{study}/{name}: build_cache left no 'ordered' file list; the deploy geometry "
                                   f"must use the same slice order as the decode")
            jobs.append((i, s, rec["dir"], list(files)))
            meta[(i, s)] = rec
    if not jobs:
        raise RuntimeError("no present slot-series in this chunk")

    with ThreadPoolExecutor(max_workers=HDR_THREADS) as pool:
        results = list(pool.map(_read_series, jobs))

    # 1. SlotSeries per study, for the frame rule (only series that HAVE geometry take part)
    per_study: dict[int, dict[str, SlotSeries]] = {}
    errs: dict[str, int] = {}
    geoms: dict[tuple[int, int], object] = {}
    for row, slot, g, err in results:
        if g is None:
            errs[err.split(":")[0]] = errs.get(err.split(":")[0], 0) + 1
            continue
        name = slot_names[slot]
        rec = meta[(row, slot)]
        R, C = g.shape_rc
        _, _, r0, c0, h, w = crop_params(float(rec["px"]), R, C)
        side = lat_map.get(studies[row])
        per_study.setdefault(row, {})[name] = SlotSeries(
            series_idx=0, slot=name, plane=slot_plane[name], side=side if side in ("L", "R") else None,
            geom=g, r0=r0, c0=c0, h=h, w=w, offset=0)
        geoms[(row, slot)] = g

    # 2. frames + poses, mirroring `lift3d.lift.study_frame`'s mixed-position rule
    poses: dict[tuple[int, int], SeriesPose] = {}
    frames: list[StudyFrame | None] = [None] * len(studies)
    n_frame_fail = n_dropped = 0
    for row, series in per_study.items():
        try:
            ref = next((s for s in SLOT_PRIORITY if s in series), None)
            if ref is None:
                raise ValueError("no reference slot")
            rc = crop_centre(series[ref])
            far = tuple(k for k, v in series.items()
                        if np.linalg.norm(crop_centre(v) - rc) > MAX_SLOT_OFFSET_MM)
            kept = {k: v for k, v in series.items() if k not in far}
            f = canonical_frame(kept)
            if far:
                f = CanonicalFrame(centre=rc, axes=f.axes, side=f.side, ref_slot=f.ref_slot)
            n_dropped += len(far)
        except ValueError as exc:
            n_frame_fail += 1
            log(f"  xview deploy: {studies[row]} has no frame ({exc}); its tokens get no geometry")
            continue
        frames[row] = StudyFrame(np.asarray(f.centre, float), np.asarray(f.axes, float), f.side == "R")
        for name, ss in kept.items():
            s = slot_names.index(name)
            g = ss.geom
            nd = int(ND[row, s])
            if nd <= 0:
                raise ValueError(f"{studies[row]}/{name}: present but n_distinct = {nd}")
            poses[(row, s)] = SeriesPose(
                pos=np.asarray(g.positions, float), row_dir=np.asarray(g.row_dir, float),
                col_dir=np.asarray(g.col_dir, float), normal=np.asarray(g.normal, float),
                dr=float(g.spacing_rc[0]), dc=float(g.spacing_rc[1]), r0=ss.r0, c0=ss.c0, h=ss.h, w=ss.w,
                flip_x=(ss.side == "R" and ss.plane in ("Coronal", "Axial")),
                # n_slice from the ADOPTED pixel group (32 for the band 2-98% caches), not lift3d.manifest's
                # 24-slice module default: the decode above read CACHE_SLICES positions, so the geometry must too.
                d_of_cache=np.asarray(cache_to_dicom(band_indices(len(g.files), n_slice=int(bconfig.CACHE_SLICES or _lman.CACHE_SLICES)),
                                                     ss.side, ss.plane), np.int64),
                slice_k=np.asarray(g.slice_k, float), gap=float(g.slice_gap), plane=PLANES.index(ss.plane))

    n_present = int((M > 0.5).sum())
    stats = {"n_studies": len(studies), "n_present_slot_series": n_present, "n_poses": len(poses),
             "n_frame_fail": n_frame_fail, "n_slots_dropped_mixed_position": n_dropped,
             "no_geometry_reasons": errs, "seconds": round(time.time() - t0, 1)}
    log(f"  xview deploy geometry: {stats}")
    if poses and len(poses) < 0.5 * n_present:
        # Not fatal (those tokens simply lose their distance bias) but it would silently gut the arm.
        log(f"  WARNING: only {len(poses)}/{n_present} present series have geometry")
    return XviewGeometry(poses, frames, np.asarray(M, np.float32), np.asarray(ND), seed, stats)


class DeployXgeo:
    """Callable the inference loop hands to `predict_member`: (sel, k_eval) -> the model's ``xgeo`` kwargs.

    Holds one chunk's `XviewGeometry`; ``sel`` indexes rows of that chunk. Mirrors `train_v2_folds.predict`'s
    eval path: deterministic centres (no augment, theta=None), so the coordinates are the k_eval ones.
    """

    def __init__(self, geom: XviewGeometry, cfg, dev) -> None:
        self.geom, self.cfg, self.dev = geom, cfg, dev

    def __call__(self, sel: np.ndarray, centres: np.ndarray, present: np.ndarray, k: int) -> dict:
        from . import xview

        g = self.geom.batch_geometry(sel, centres, None, present, k)
        mg: dict = {}
        if self.cfg.lq in GEOMETRY_ROWS:
            mg.update(xyz=g.xyz, ok=g.ok)
        if self.cfg.kiang:
            mg.update(xyz=g.xyz, ok=g.ok,
                      nbr=xview.neighbour_index(g, self.cfg.kiang_radius_mm, self.cfg.kiang_k, slab_only=False))
        if self.cfg.jerboa:
            mg.update(xyz=g.xyz, ok=g.ok)
        if self.cfg.hellbender:
            raise NotImplementedError("hellbender deploy geometry is not wired (the arm was dropped)")
        if not mg:
            raise RuntimeError(f"xview cfg {self.cfg.lq!r} needs no geometry; do not build a DeployXgeo for it")
        return {k_: v.to(self.dev, non_blocking=True) for k_, v in mg.items()}
