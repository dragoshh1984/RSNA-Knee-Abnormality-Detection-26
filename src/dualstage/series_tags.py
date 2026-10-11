"""Series tags (plane, contrast) for the grouped series adapters and the every-series data path.

NEXT_STEPS_series_adapters.md §2 / §4.1. One rule, used by training and (later) deploy, that gives every series
a tag from its headers alone:

  plane     = ``Anatomical_Plane`` from ``train_series.csv`` / ``test_series.csv`` (always present, exact).
  contrast  from ``rsna_baseline.data.headers.annotate`` (``weight``, ``fatsat``; series description first,
            TR/TE fallback):
              FS_FLUID     weight in {PD, T2} and fat-suppressed
              NONFS_FLUID  weight in {PD, T2} and not fat-suppressed
              T1           weight == T1 and not fat-suppressed
              OTHER        everything else (gradient echo, T1 fat-suppressed, unknown)

Ids: plane Sagittal/Coronal/Axial -> 0/1/2; contrast FS_FLUID/T1/NONFS_FLUID/OTHER -> 0/1/2/3. The adapter code
(`lora.FactorLoRALinear`, ``n_contrast=3``) reads contrast id 3 as "no contrast adapter", which is exactly the
plan's "OTHER gets the plane adapter only".

Known weakness (stated in the plan, not measured): descriptions are anonymised on part of the corpus, so the
TR/TE fallback inside ``annotate`` will mis-tag some series. The plane tag is exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PLANES = ("Sagittal", "Coronal", "Axial")
CONTRASTS = ("FS_FLUID", "T1", "NONFS_FLUID", "OTHER")
N_PLANE, N_CONTRAST = len(PLANES), len(CONTRASTS)
TAGS_VERSION = "series_tags_v1"
CSV_COLUMNS = ["SeriesInstanceUID", "StudyInstanceUID", "plane", "contrast", "plane_id", "contrast_id",
               "weight", "fatsat", "RepetitionTime", "EchoTime", "n_slices"]


def contrast_of(weight: str, fatsat: bool) -> str:
    """The contrast group of one series from ``annotate``'s ``weight`` / ``fatsat``."""
    w = str(weight)
    if w in ("PD", "T2"):
        return "FS_FLUID" if bool(fatsat) else "NONFS_FLUID"
    if w == "T1" and not bool(fatsat):
        return "T1"
    return "OTHER"


def tag_ids(plane: str, weight: str, fatsat: bool) -> tuple[int, int]:
    """-> (plane_id 0..2, contrast_id 0..3). Raises on a plane outside PLANES rather than guessing."""
    if plane not in PLANES:
        raise ValueError(f"plane {plane!r} not in {PLANES}")
    return PLANES.index(plane), CONTRASTS.index(contrast_of(weight, fatsat))


def series_tags(hdr: pd.DataFrame, plane_map: dict[str, str]) -> pd.DataFrame:
    """Annotated header rows (``annotate(walk(split))``) + SeriesInstanceUID -> plane -> one tag row per series.

    Every series must get a plane from ``plane_map``; a missing one raises (the plan requires 100 % coverage).
    Rows are sorted by (study, series uid) so the table is reproducible from the rule alone.
    """
    for col in ("SeriesInstanceUID", "StudyInstanceUID", "weight", "fatsat"):
        if col not in hdr.columns:
            raise KeyError(f"header frame has no {col!r}; pass annotate(walk(split))")
    plane = hdr["SeriesInstanceUID"].map(plane_map)
    if plane.isna().any():
        bad = hdr.loc[plane.isna(), "SeriesInstanceUID"].tolist()
        raise ValueError(f"{len(bad)} series have no Anatomical_Plane, e.g. {bad[:3]}")
    contrast = [contrast_of(w, f) for w, f in zip(hdr["weight"], hdr["fatsat"])]
    out = pd.DataFrame({
        "SeriesInstanceUID": hdr["SeriesInstanceUID"].astype(str).values,
        "StudyInstanceUID": hdr["StudyInstanceUID"].astype(str).values,
        "plane": plane.values,
        "contrast": contrast,
        "plane_id": [PLANES.index(p) for p in plane.values],
        "contrast_id": [CONTRASTS.index(c) for c in contrast],
        "weight": hdr["weight"].astype(str).values,
        "fatsat": hdr["fatsat"].astype(bool).values,
        "RepetitionTime": pd.to_numeric(hdr["RepetitionTime"], errors="coerce").values,
        "EchoTime": pd.to_numeric(hdr["EchoTime"], errors="coerce").values,
        "n_slices": pd.to_numeric(hdr["n_slices"], errors="coerce").fillna(0).astype(int).values,
    }, columns=CSV_COLUMNS)
    if out["SeriesInstanceUID"].duplicated().any():
        raise ValueError("duplicate SeriesInstanceUID in the header frame")
    return out.sort_values(["StudyInstanceUID", "SeriesInstanceUID"]).reset_index(drop=True)


def group_table(tags: pd.DataFrame, slot_series: set[str], n_studies: int) -> pd.DataFrame:
    """The §2 table: per plane / contrast group -> series, of which not in a slot today, % of studies having it."""
    rows = []
    for axis, col, groups in (("plane", "plane", PLANES), ("contrast", "contrast", CONTRASTS)):
        for g in groups:
            sub = tags[tags[col] == g]
            rows.append({"axis": axis, "group": g, "series": len(sub),
                         "dropped_today": int((~sub["SeriesInstanceUID"].isin(slot_series)).sum()),
                         "studies_pct": round(100.0 * sub["StudyInstanceUID"].nunique() / n_studies, 1)})
    return pd.DataFrame(rows)


def tags_array(tags: pd.DataFrame, series_uids: list[str]) -> np.ndarray:
    """(len(series_uids), 2) int64 (plane_id, contrast_id), in the given series order; raises on a missing uid."""
    pos = dict(zip(tags["SeriesInstanceUID"], zip(tags["plane_id"], tags["contrast_id"])))
    missing = [u for u in series_uids if u not in pos]
    if missing:
        raise KeyError(f"{len(missing)} series have no tag row, e.g. {missing[:3]}")
    return np.array([pos[u] for u in series_uids], np.int64).reshape(-1, 2)
