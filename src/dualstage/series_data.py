"""Batch assembly for the every-series cache (NEXT_STEPS_series_adapters.md §4.4).

`train_v2_folds.py --series-set {slots,all}` reads `cache/dualstage_allseries_336px` (one row per series) through
this module instead of the six-slot cache. The study-level tables have the shapes the trainer already uses, with
the S axis being the study's SERIES LIST (all) or the six slots (slots):

  rows  (n_study, S_w) int32  series row of each column, -1 = absent (S_w = 6 for slots, 14 for all)
  M     (n_study, S_w) float32 presence (series row exists AND decoded), exactly `mask.npy` in slots mode
  ND    (n_study, S_w) int16   n_distinct of the series row, 0 when absent
  META  (n_study, S_w, 4)      `normalise_meta` over the present columns, exactly the slot path's in slots mode
  TAGS  (n_study, S_w, 2)      (plane_id, contrast_id) from `series_tags`, 0 when absent

`batch()` turns a batch of study rows into the per-batch arrays the model consumes. In slots mode it is the
identity on the column axis (S = 6, column = slot), so `load_triplets` draws the same RNG in the same order as the
slot path and the six-slot model sees byte-identical inputs (parity check, §4.4). In all mode it caps training
studies at `cap` series (uniform subset, drawn from the caller's generator), and trims S to the largest present
count in the batch.

The pixel memmap is opened lazily on first use and never pickled (memory `memmap-pickle-oom`); this module is used
from the main process only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache_memmap import load_series
from .v2data import normalise_meta

SERIES_SETS = ("slots", "all")


class _RowView:
    """Read-only (B, S, K, H, W) view onto the series memmap for one batch: ``view[b, s, idx]`` is
    ``pix[rows[b, s], idx]``. The only access pattern `v2data.load_triplets` uses (plus ``.shape``)."""

    def __init__(self, pix: np.ndarray, rows: np.ndarray) -> None:
        self._pix, self._rows = pix, rows
        self.shape = (rows.shape[0], rows.shape[1], *pix.shape[1:])

    def __getitem__(self, key):
        b, s, idx = key
        r = int(self._rows[b, s])
        if r < 0:
            raise IndexError(f"batch row {b} column {s} is absent")
        return self._pix[r, idx]


@dataclass
class SeriesBatch:
    view: _RowView              # pixels, indexed by local batch row
    sel_local: np.ndarray       # (B,) = arange(B): the study index `load_triplets` loops over
    nd: np.ndarray              # (B, S) int16
    m: np.ndarray               # (B, S) float32
    meta: np.ndarray            # (B, S, F) float32
    tags: np.ndarray | None     # (B, S, 2) int64 in all mode; None in slots mode (slot identity is the column)
    cols: np.ndarray            # (B, S) int64 column into the study tables (-1 = padding); the geometry key


class SeriesStudyTables:
    def __init__(self, cache_dir: Path, series_set: str, cap: int = 8, require_ready: bool = True,
                 meta_cols: list[int] | None = None) -> None:
        if series_set not in SERIES_SETS:
            raise ValueError(f"series_set {series_set!r} not in {SERIES_SETS}")
        if cap < 1:
            raise ValueError(f"series cap {cap} < 1")
        S = load_series(cache_dir, require_ready=require_ready, open_pixels=False)
        self.cache_dir, self.series_set, self.cap = Path(cache_dir), series_set, int(cap)
        self.path, self.pix_shape = Path(S["path"]), tuple(S["meta"]["shape"])
        self._pix = None
        self.meta_json, self.series = S["meta"], S["series"]
        self.uids: list[str] = list(S["meta"]["study_uids"])
        self.slot_names: list[str] = list(S["meta"]["slots"])
        rows = (S["slot_rows"] if series_set == "slots" else S["study_series"]).astype(np.int64)
        ok = S["ok"] > 0.5
        safe = rows.clip(0)
        valid = (rows >= 0) & ok[safe]
        self.rows = np.where(valid, rows, -1)
        self.M = valid.astype(np.float32)
        self.ND = np.where(valid, S["n_distinct"][safe], 0).astype(np.int16)
        raw = np.where(valid[..., None], S["slot_meta"][safe], 0.0).astype(np.float32)
        self.META = normalise_meta(raw, self.M)
        self.TAGS = np.where(valid[..., None], S["tags"][safe], 0).astype(np.int64)
        self.n_series_total = len(S["series"])
        self.n_undecoded = int(((rows >= 0) & ~ok[safe]).sum())

    @property
    def pix(self) -> np.ndarray:
        if self._pix is None:
            self._pix = np.memmap(self.path, dtype=np.uint8, mode="r", shape=self.pix_shape)
        return self._pix

    def __getstate__(self):
        # Defensive: a pickled copy (e.g. a DataLoader worker) must re-open the memmap, never carry the array.
        st = dict(self.__dict__)
        st["_pix"] = None
        return st

    def describe(self) -> str:
        n_pres = (self.M > 0.5).sum(1)
        return (f"series-set {self.series_set}: {self.M.shape[0]} studies x {self.M.shape[1]} columns, "
                f"{int(n_pres.sum())} present series (of {self.n_series_total} in the cache; {self.n_undecoded} "
                f"undecodable), per study mean {n_pres.mean():.2f} max {int(n_pres.max())}, "
                f"{int((n_pres > self.cap).sum())} studies above the training cap {self.cap}")

    def batch(self, sel: np.ndarray, train: bool, rng: np.random.Generator | None = None) -> SeriesBatch:
        """Per-batch arrays for study rows ``sel``. ``rng`` is used only for the training cap in all mode."""
        sel = np.asarray(sel, np.int64)
        B = len(sel)
        if self.series_set == "slots":
            cols = np.tile(np.arange(self.rows.shape[1], dtype=np.int64), (B, 1))
        else:
            lists = []
            for i in sel:
                present = np.flatnonzero(self.rows[i] >= 0)
                if train and len(present) > self.cap:
                    if rng is None:
                        raise ValueError("training batch above the series cap needs an rng")
                    present = np.sort(rng.choice(present, size=self.cap, replace=False))
                lists.append(present)
            s_b = max(1, max(len(x) for x in lists))
            cols = np.full((B, s_b), -1, np.int64)
            for b, x in enumerate(lists):
                cols[b, :len(x)] = x
        safe = cols.clip(0)
        rr = np.where(cols >= 0, self.rows[sel[:, None], safe], -1)
        have = rr >= 0
        nd = np.where(have, self.ND[sel[:, None], safe], 0).astype(np.int16)
        m = have.astype(np.float32)
        meta = np.where(have[..., None], self.META[sel[:, None], safe], 0.0).astype(np.float32)
        tags = (np.where(have[..., None], self.TAGS[sel[:, None], safe], 0).astype(np.int64)
                if self.series_set == "all" else None)
        return SeriesBatch(view=_RowView(self.pix, rr), sel_local=np.arange(B), nd=nd, m=m, meta=meta, tags=tags,
                           cols=np.where(have, cols, -1))
