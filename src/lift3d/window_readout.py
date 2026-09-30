"""`margay`: pangolin's window-MIL readout on the cached PCA tokens (separates PCA loss from readout loss).

pangolin = frozen DINOv2-B + the window-MIL head of `dualstage.v2model.StudyNetV2` (`_forward_window_mil`,
window_head "mlp", topk 32, no z-smoothing, no depth module, meta on), trained with
`--train-only proj,slot_emb,meta_mlp,win_head`. `WindowReadoutNet` is that head, op for op, with the encoder
replaced by a token cache:

    w = proj(tokens) + slot_emb[slot] + meta_mlp(meta[b, slot])       proj = LayerNorm -> Linear(C->256) -> GELU
    w = Dropout(0.2)(w);  window logits = WindowHead(mlp)(w, slot)
    series prob = mean of the top-32 window probabilities;  study logit = logit(max over present series)

The helpers are imported from `dualstage.window_mil` (read-only), so the ops cannot drift from pangolin's.

Windows: pangolin encodes k triplets per series, chosen by `dualstage.v2data.load_triplets` over the 2D
cache's distinct-slice count. A triplet's patch tokens are keyed here by the CENTRE channel's 2D-cache index,
mapped to its DICOM slice with `lift3d.window_coords.cache_to_dicom`; the S3 cache holds, per DICOM slice k,
the tokens of the triplet (k-1, k, k+1) (right-knee sagittal (k+1, k, k-1)). Presence and n_distinct come from
the 2D cache (`mask.npy`, `n_distinct.npy`), exactly as pangolin saw them - not from the lift3d mixed-position
rule, which belongs to the geometry arms.

Known differences from pangolin, stated in the journal: no image augmentation (tokens are cached); the 2D
triplet (t-1, t, t+1) of band slices can skip a DICOM slice on long series where the cached triplet cannot;
the token source is PCA-C of DINOv2 tokens computed in fp16 autocast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dualstage.v2data import triplet_centres
from dualstage.window_mil import WindowHead, max_over_series, topk_prob_pool, zsmooth_logits

from .window_coords import cache_to_dicom

D_MODEL, N_SLOT, N_TARGET, TOKENS_PER_TRIPLET = 256, 6, 12, 576


class WindowReadoutNet(nn.Module):
    """pangolin's window-MIL head on a (N, K*576, C) token tensor."""

    GROUPS = ("proj", "slot_emb", "meta_mlp", "win_head")
    STATE_KEYS = ("proj.", "slot_emb", "meta_mlp.", "win_head.")      # loadable from a StudyNetV2 state dict

    def __init__(self, c_in: int, n_meta: int = 4, topk: int = 32, use_meta: bool = True):
        super().__init__()
        self.c_in, self.topk, self.use_meta = c_in, topk, use_meta
        self.proj = nn.Sequential(nn.LayerNorm(c_in), nn.Linear(c_in, D_MODEL), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(N_SLOT, D_MODEL) * 0.02)
        if use_meta:
            self.meta_mlp = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(), nn.Linear(64, D_MODEL))
        self.drop = nn.Dropout(0.2)
        self.win_head = WindowHead(D_MODEL, N_TARGET, N_SLOT, kind="mlp")

    def groups(self) -> dict[str, list[nn.Parameter]]:
        g = {"proj": list(self.proj.parameters()), "slot_emb": [self.slot_emb],
             "win_head": list(self.win_head.parameters())}
        if self.use_meta:
            g["meta_mlp"] = list(self.meta_mlp.parameters())
        return {k: [p for p in v if p.requires_grad] for k, v in g.items()}

    def forward(self, patch: torch.Tensor, idx: torch.Tensor, present: torch.Tensor,
                meta: torch.Tensor | None, k: int) -> torch.Tensor:
        """patch (N, K*576, C) for the present series in `idx` order; idx (N, 2) [study row, slot];
        present (B, S) bool (after slot dropout); meta (B, S, n_meta). -> study logits (B, 12).

        Mirrors `StudyNetV2._forward_window_mil` (non-fusion, depth none, zsmooth none).
        """
        b, s = present.shape
        slot = idx[:, 1]
        w = self.proj(patch)
        w = w + self.slot_emb[slot].unsqueeze(1)
        if self.use_meta and meta is not None:
            mv = meta[idx[:, 0], idx[:, 1]].to(w.dtype)
            w = w + self.meta_mlp(mv).unsqueeze(1)
        w = self.drop(w)
        win_logits = self.win_head(w, slot)
        win_logits = zsmooth_logits(win_logits, k, "none")
        series_p = topk_prob_pool(win_logits, self.topk)
        pt = series_p.new_zeros(b, s, N_TARGET)
        pt[idx[:, 0], idx[:, 1]] = series_p
        return max_over_series(pt, present)

    def load_pangolin_head(self, state: dict) -> None:
        """Load proj / slot_emb / meta_mlp / win_head tensors from a StudyNetV2 state dict (strict on those)."""
        sub = {k: v for k, v in state.items() if k.startswith(self.STATE_KEYS)}
        missing, unexpected = self.load_state_dict(sub, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"pangolin head load mismatch: missing {missing}, unexpected {unexpected}")


def window_centre_cache_indices(n_distinct: int, k: int, jitter: bool, rng, max_jit: float = 1.0) -> np.ndarray:
    """[k] 2D-cache index of the CENTRE channel of each triplet `load_triplets` would build (same rng use)."""
    out = np.empty(k, np.int64)
    for ti, c in enumerate(triplet_centres(n_distinct, k, jitter, rng, max_jit)):
        lo = max(0, min(c - 1, n_distinct - 3)) if n_distinct >= 3 else 0
        out[ti] = np.clip(np.arange(lo, lo + 3), 0, n_distinct - 1)[1]
    return out


def series_lookup(man, uids: list[str]) -> dict[tuple[int, int], tuple[int, np.ndarray, str | None, str]]:
    """(study row, slot index) -> (global slice offset, padded band list, side, plane) from the S1 manifest."""
    row_of = {u: i for i, u in enumerate(uids)}
    out = {}
    for r in man.series.itertuples(index=False):
        i = row_of.get(r.study)
        if i is None:
            continue
        out[(i, int(r.slot_idx))] = (int(r.offset), man.band_idx[int(r.series_idx)],
                                     r.side if r.side in ("L", "R") else None, str(r.plane))
    return out


class WindowTokens(torch.utils.data.Dataset):
    """Per study: tokens (K*576, C) float16 of each present slot's k windows, pangolin's window sampling."""

    def __init__(self, tokens_dir: Path, positions: np.ndarray, M: np.ndarray, ND: np.ndarray,
                 lookup: dict, k: int, jitter: bool, seed: int = 2026):
        self.tokens_dir, self.positions = Path(tokens_dir), np.asarray(positions)
        self.M, self.ND, self.lookup, self.k, self.jitter, self.seed = M, ND, lookup, k, jitter, seed
        self._tok = None

    def _tokens(self) -> np.memmap:
        if self._tok is None:
            meta = json.loads((self.tokens_dir / "meta.json").read_text())
            self._tok = np.memmap(self.tokens_dir / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
        return self._tok

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        i = int(self.positions[j])
        wi = torch.utils.data.get_worker_info()
        base = (wi.seed if wi is not None else self.seed) % (2**32)
        rng = np.random.default_rng([base, i])
        tok = self._tokens()
        slots, toks = [], []
        for s in range(N_SLOT):
            if self.M[i, s] <= 0.5:
                continue
            nd = int(self.ND[i, s])
            if nd <= 0:
                raise ValueError(f"study row {i} slot {s}: present but n_distinct {nd}")
            if (i, s) not in self.lookup:
                raise KeyError(f"study row {i} slot {s}: present in the 2D mask but absent from the manifest")
            offset, band, side, plane = self.lookup[(i, s)]
            cidx = window_centre_cache_indices(nd, self.k, self.jitter, rng)
            dicom = cache_to_dicom(band, side, plane)[cidx]
            t = np.array(tok[offset + dicom])                                  # (k, 24, 24, C) copy
            slots.append(s)
            toks.append(torch.from_numpy(t.reshape(self.k * TOKENS_PER_TRIPLET, t.shape[-1])))
        return {"i": i, "slots": slots, "tokens": toks}
