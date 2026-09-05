"""Slot cache for the dual-stage model.

Decoding reuses ``rsna_baseline`` verbatim (``read_slot``, ``order_slices``,
``normalise_laterality``, ``pick_slots``, ``annotate``) — this module only chooses which
studies to decode and how many slices to keep, so the pixels are byte-identical to what
the baseline would produce at the same slice count.

``build_subset_cache`` decodes an explicit list of studies rather than a whole split,
which is what makes a component-overfit test cheap.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_baseline import config as bconfig
from rsna_baseline.config import ORDER_THREADS, PIX_THREADS, SLOTS, TARGETS
from rsna_baseline.data.dicom_read import order_slices, read_slot
from rsna_baseline.data.headers import annotate, lat_of, probe
from rsna_baseline.data.laterality import normalise_laterality
from rsna_baseline.data.slots import pick_slots
from rsna_baseline.env import find_root
from rsna_baseline.labels.loader import read_labels

from . import config


def ensure_root() -> Path:
    """Resolve the competition mount once, as ``pipeline.init()`` does.

    ``rsna_baseline.config.ROOT`` is deliberately ``None`` at import time so that
    importing the package never touches the filesystem; anything that reads data has to
    set it first.
    """
    if bconfig.ROOT is None:
        bconfig.ROOT = find_root()
    return Path(bconfig.ROOT)


def load_targets(train_df: pd.DataFrame, uids: list[str], table: str | None = None
                 ) -> tuple[np.ndarray, np.ndarray, str]:
    """Targets Y and per-target weights W, exactly as ``pipeline.py:95-108`` builds them.

    Returns the label-source description too — which table actually supplied the labels
    is a versioned property of the run and must be recorded, not assumed.

    ``table`` overrides label discovery with an explicit CSV in the published schema. The
    override lives here rather than in ``rsna_baseline.labels.loader`` so that package stays
    byte-untouched; ``find_label_table`` walks /kaggle/input first and would otherwise always
    win. Also read from ``RSNA_LABEL_TABLE`` so a run can be redirected without a code change.
    """
    table = table or os.environ.get("RSNA_LABEL_TABLE")
    if table:
        lab = pd.read_csv(table).set_index("StudyInstanceUID")
        missing = [c for c in TARGETS if c not in lab.columns]
        if missing:
            raise ValueError(f"{table} is missing target columns: {missing[:3]}")
    else:
        lab = read_labels(train_df)
    gold = train_df.set_index("StudyInstanceUID")[TARGETS]
    gold = gold[gold.notna().all(axis=1)]

    y = np.zeros((len(uids), len(TARGETS)), np.float32)
    w = np.zeros_like(y)
    n_gold = 0
    for i, st in enumerate(uids):
        if st in gold.index:
            y[i], w[i] = gold.loc[st].values, 3.0
            n_gold += 1
        elif st in lab.index:
            r = lab.loc[st]
            y[i] = r[TARGETS].values
            w[i] = 0.25 + 0.75 * r[[t + "__conf" for t in TARGETS]].values
    src = table if table else "read_labels()"
    return y, w, f"{src}; {n_gold}/{len(uids)} studies fully annotated (gold)"


def pick_diverse_studies(train_df: pd.DataFrame, n: int, seed: int = 2026) -> list[str]:
    """Choose ``n`` studies covering as many of the 12 findings as possible.

    A component-overfit test needs both classes present per target, otherwise macro AUC
    is undefined for most columns and the test reports nothing.
    """
    uids = train_df["StudyInstanceUID"].tolist()
    y, _, _ = load_targets(train_df, uids)
    yb = (y > 0.5).astype(int)
    rng = np.random.default_rng(seed)

    chosen: list[int] = []
    for j in range(yb.shape[1]):                      # two positives per finding
        pos = np.flatnonzero(yb[:, j] == 1)
        pos = [i for i in pos if i not in chosen]
        chosen += list(rng.permutation(pos)[:2])
        if len(chosen) >= n:
            break
    neg = [i for i in np.flatnonzero(yb.sum(1) == 0) if i not in chosen]
    chosen += list(rng.permutation(neg)[:max(0, n - len(chosen))])
    chosen = chosen[:n]
    return [uids[i] for i in chosen]


def _series_rows(study_uids: list[str], split: str = "train_series") -> pd.DataFrame:
    """Header rows for the chosen studies only — a subset of what ``walk`` would scan."""
    base = ensure_root() / split
    items = []
    for st in study_uids:
        d = base / st
        if not d.is_dir():
            raise FileNotFoundError(f"study directory missing: {d}")
        items += [(split, st, s.name, str(s.path)) for s in os.scandir(d) if s.is_dir()]
    with ThreadPoolExecutor(max_workers=ORDER_THREADS) as pool:
        return pd.DataFrame(list(pool.map(probe, items)))


def _apply_order(recs: list) -> int:
    """Fill ``rec["ordered"]`` from the shared order cache, computing what is missing."""
    seen = {}
    p = Path(bconfig.ORDER_CACHE) if bconfig.ORDER_CACHE else None
    if p and p.is_file():
        seen = json.loads(p.read_text())
    hits, todo = 0, []
    for rec in recs:
        e = seen.get(rec["SeriesInstanceUID"])
        if e and len(e["files"]) == len(rec["files"]):
            rec["ordered"] = e["files"]
            hits += 1
        else:
            todo.append(rec)
    if todo:
        with ThreadPoolExecutor(max_workers=ORDER_THREADS) as pool:
            for rec, (files, _good) in zip(todo, pool.map(order_slices, todo)):
                rec["ordered"] = files
    return hits


def build_subset_cache(study_uids: list[str], k_cache: int = config.K_CACHE,
                       img: int = config.IMG, log=print
                       ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Decode ``k_cache`` slices per slot for the given studies.

    Returns ``(uids, cache[n, 6, k_cache, img, img] uint8, mask[n, 6] float32)``.
    """
    t0 = time.time()
    series = pd.read_csv(ensure_root() / "train_series.csv")
    plane_map = dict(zip(series["SeriesInstanceUID"], series["Anatomical_Plane"]))

    hdr = annotate(_series_rows(study_uids))
    slot_map = pick_slots(hdr, plane_map)
    lat_map = lat_of(hdr, "subset ")

    uids = sorted(study_uids)
    sidx = {s: i for i, s in enumerate(uids)}
    cache = np.zeros((len(uids), config.N_SLOT, k_cache, img, img), np.uint8)
    mask = np.zeros((len(uids), config.N_SLOT), np.float32)

    jobs = [(st, k, plane, slot_map[st][name])
            for st in uids
            for k, (name, plane, _, _) in enumerate(SLOTS)
            if st in slot_map and name in slot_map[st]]
    hits = _apply_order([j[3] for j in jobs])
    log(f"cache: {len(jobs)} slot-series, {hits} orders reused from {bconfig.ORDER_CACHE}")

    with ThreadPoolExecutor(max_workers=PIX_THREADS) as pool:
        for (st, k, plane, _), img_t in zip(
                jobs, pool.map(lambda j: read_slot(j[3], k_cache, img), jobs)):
            if img_t is None:
                continue
            cache[sidx[st], k] = normalise_laterality(img_t, plane, lat_map.get(st)).numpy()
            mask[sidx[st], k] = 1.0

    log(f"cache: {cache.shape} = {cache.nbytes / 1024 ** 3:.2f} GB, "
        f"{int(mask.sum())}/{len(jobs)} slots filled, {time.time() - t0:.0f}s")
    return uids, cache, mask


def take_window(cache_t, k_feed: int, k_cache: int, jitter: bool, generator=None):
    """Select ``k_feed`` of ``k_cache`` cached slices, spread across the whole band.

    Deterministic (inference) selection is the evenly spread central window. Jittered
    (training) selection shifts the same lattice by a random offset, which is the slice
    augmentation the 24-slice cache exists to enable.
    """
    import torch
    stride = k_cache // k_feed
    if stride < 1:
        raise ValueError(f"k_cache={k_cache} must be >= k_feed={k_feed}")
    max_off = k_cache - (k_feed - 1) * stride - 1
    off = int(torch.randint(0, max_off + 1, (1,), generator=generator).item()) \
        if (jitter and max_off > 0) else max_off // 2
    idx = torch.arange(k_feed, device=cache_t.device) * stride + off
    return cache_t.index_select(2, idx)


def drop_slots(mask_t, p: float, generator=None):
    """Slot dropout: drop each present slot with probability ``p``, never emptying a bag."""
    import torch
    if p <= 0:
        return mask_t
    keep = mask_t.bool() & (torch.rand(mask_t.shape, device=mask_t.device,
                                       generator=generator) >= p)
    empty = ~keep.any(dim=1)
    if bool(empty.any()):
        keep[empty] = mask_t[empty].bool()      # restore the whole bag rather than one slot
    return keep.to(mask_t.dtype)

def sample_indices(n_distinct: int, k_feed: int, jitter: bool, rng, max_jit: float = 1.0):
    """``k_feed`` monotonic slice indices spread over the DISTINCT cached slices.

    Two defects in `take_window` motivated this.

    **Padding.** `read_slot` pads a slot-image by repeating its last index when the band
    holds fewer distinct slices than requested. At k_cache=24 over band 0.20-0.80 the median
    slot-image has only 19 distinct slices (mean 19.6, min 7; just 30% have all 24), so a
    window over [0, 24) fed the trunk ~3 duplicates of one edge slice out of every 12 — and
    the duplicate count varies per study with its slice count, making it a nuisance variable
    correlated with the acquisition protocol. Sampling over [0, n_distinct) removes it.

    **Jitter.** The old sampler used one global offset with stride ``k_cache // k_feed`` = 2,
    so it could reach exactly TWO windows: the even indices or the odd ones. Per-position
    jitter reaches vastly more while staying monotonic, which is what makes it augmentation
    along the slice axis rather than a coin flip.
    """
    if n_distinct <= k_feed:
        # Genuinely fewer slices than asked for: use them all and repeat the last. Still a
        # repeat, but bounded by what the series HAS rather than by a nominal 24.
        idx = np.arange(n_distinct, dtype=np.int64)
        if n_distinct < k_feed:
            idx = np.concatenate([idx, np.full(k_feed - n_distinct, n_distinct - 1, np.int64)])
        return idx
    base = np.linspace(0, n_distinct - 1, k_feed)
    if jitter:
        base = base + rng.uniform(-max_jit, max_jit, k_feed)
    return np.sort(np.clip(np.round(base), 0, n_distinct - 1).astype(np.int64))


def load_batch(C, n_distinct, sel, k_feed: int, jitter: bool, rng, max_jit: float = 1.0):
    """Read only the ``k_feed`` slices actually wanted, per (study, slot).

    Reads half the bytes the old path did — it used to pull all 24 cached slices and discard
    12 on the GPU — and lets each slot pick indices against its own distinct-slice count.
    """
    n_slot = C.shape[1]
    out = np.empty((len(sel), n_slot, k_feed) + C.shape[3:], np.uint8)
    for bi, i in enumerate(sel):
        for k in range(n_slot):
            nd = int(n_distinct[i, k])
            if nd <= 0:
                out[bi, k] = 0                     # absent slot; masked out downstream
                continue
            out[bi, k] = C[i, k, sample_indices(nd, k_feed, jitter, rng, max_jit)]
    return out
