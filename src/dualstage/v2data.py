"""Triplet sampling for the redesign — 3 adjacent slices per encoder pass.

The encoder is fed the 3-channel input it was pretrained on, so "depth" is expressed as
several triplets per series rather than as channels. Triplet centres are spread over the
series' DISTINCT cached slices (the cache pads ~70% of slot-images by repeating the last
index, so sampling over all 24 would feed duplicates), with per-position jitter at train
time and a deterministic spread at eval.

Training uses K_TRAIN triplets and evaluation uses every available one — the same asymmetry
the baseline uses with its 4 groups, and the reason the subsample doubles as slice
augmentation.
"""

from __future__ import annotations

import numpy as np

# TR, EchoTime, pixel spacing, n_slices. SliceThickness is dropped: it is not in the
# baseline's HDR_TAGS allowlist so it was never read, and the extractor measured it 0%
# populated. Kept out rather than fed to the model as a constant zero.
META_COLS = [0, 1, 2, 4]


def triplet_centres(n_distinct: int, k: int, jitter: bool, rng, max_jit: float = 1.0):
    """``k`` triplet centres spread over [1, n_distinct-2], monotonic."""
    lo, hi = 1, max(n_distinct - 2, 1)
    if hi <= lo:
        return np.full(k, lo, dtype=np.int64)
    base = np.linspace(lo, hi, k)
    if jitter:
        base = base + rng.uniform(-max_jit, max_jit, k)
    return np.sort(np.clip(np.round(base), lo, hi).astype(np.int64))


def load_triplets(C, n_distinct, sel, k: int, jitter: bool, rng, max_jit: float = 1.0,
                  centres_out: np.ndarray | None = None, width: int = 3):
    """-> (len(sel), n_slot, k, width, H, W) uint8. Absent slots are zero and masked later.

    ``centres_out`` (len(sel), n_slot, k) int64, optional: filled with the triplet centres actually used (the
    xview arms need them to place every token in patient mm). It only RECORDS the value of the one
    `triplet_centres` call that already happens, so the generator is consumed exactly as without it.

    ``width`` (odd, default 3 = the triplet, byte-identical to before): slices per window for the learned slice
    combiner (`v2model.SliceCombiner`, --slice-stem N). The window is the N slices centred on the SAME centre
    (c-h .. c+h, h = N // 2), clipped to [0, nd-1] (edge replication). Because centres lie in [1, nd-2], the middle
    three channels are exactly the triplet the width-3 path returns, for every nd (nd < 3 included); the generator is
    consumed identically (centres are drawn the same way, the width only changes which slices are gathered).
    """
    if width < 3 or width % 2 == 0:
        raise ValueError(f"width must be an odd integer >= 3, got {width}")
    n_slot = C.shape[1]
    H, W = C.shape[3], C.shape[4]
    out = np.zeros((len(sel), n_slot, k, width, H, W), np.uint8)
    half = width // 2
    for bi, i in enumerate(sel):
        for s in range(n_slot):
            nd = int(n_distinct[i, s])
            if nd <= 0:
                continue
            cs = triplet_centres(nd, k, jitter, rng, max_jit)
            if centres_out is not None:
                centres_out[bi, s, :] = cs
            for ti, c in enumerate(cs):
                if width == 3:
                    lo = max(0, min(c - 1, nd - 3)) if nd >= 3 else 0
                    idx = np.clip(np.arange(lo, lo + 3), 0, nd - 1)
                else:
                    idx = np.clip(np.arange(c - half, c + half + 1), 0, nd - 1)
                out[bi, s, ti] = C[i, s, idx]
    return out


def normalise_meta(meta_raw, mask):
    """Log-scale the wide-dynamic-range columns, then standardise over present slots.

    TR spans 18-6600 ms and slice counts run to 160, so a raw linear feature would let one
    column dominate the MLP's input scale. Statistics come from present slots only, since
    absent ones are structural zeros rather than measurements.
    """
    m = meta_raw[:, :, META_COLS].astype(np.float32).copy()
    # NaN before anything else. PixelSpacing is absent on some series, so the extractor
    # stored NaN there — and a single NaN poisons mean/std for the WHOLE array, which is
    # how every metadata feature arrived as NaN and the model emitted NaN logits from
    # step 1. A missing acquisition parameter is structurally the same as an absent slot:
    # zero it and let the mask carry the information.
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.log1p(np.clip(m, 0, None))
    present = mask > 0.5
    mu = m[present].mean(0)
    sd = m[present].std(0)
    sd[sd < 1e-6] = 1.0
    m = (m - mu) / sd
    m[~present] = 0.0
    if not np.isfinite(m).all():
        raise ValueError("metadata still non-finite after normalisation")
    return m.astype(np.float32)
