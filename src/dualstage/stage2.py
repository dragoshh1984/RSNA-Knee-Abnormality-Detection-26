"""Stage-2 heads over the cross-fit frozen-feature bank.

The two operators being replaced are the last things `StudyNetV2` does:

    pooled = (tok * w).sum(1) / w.sum(1)     # unweighted mean over <=6 slot tokens
    out    = head(drop(pooled))              # one Linear(256, 12) for all 12 findings

Both are crude in the same way. A meniscus tear lives in one sequence, and averaging its slot
with five that cannot show it dilutes the evidence up to six-fold; then all twelve findings
have to read themselves off one 256-number summary. The bank makes replacing them cheap
enough to test properly — seconds per epoch, so every variant runs five seeds.

`R0` reproduces the current model **on the bank**, and it is the reference every other variant
is judged against. Not the live-training 0.8490: frozen features carry no image augmentation
and will score differently for reasons that have nothing to do with the head, and charging
that difference to the head design would be a measurement error, not a result.

`H1` is the control that separates "attention helps" from "the linear head was too small".
Without it a win by H2/H3 is uninterpretable, so it is not optional.

Prior worth stating: a per-diagnosis `SlotHead` measured *worse* here once (0.7723 vs 0.7799).
That was under the EfficientNet full-finetune regime where train sat at 0.95 against val 0.78
and every arm was broken, so it is weak evidence, not a settled answer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_TARGET = 12


class _Base(nn.Module):
    """Shared plumbing: project bank features, add slot identity and metadata.

    Everything upstream of the pooling operator is held constant across variants, so a
    difference between two rows of the results table is the pooling and readout — not a
    different projection width or a different way of injecting metadata.
    """

    def __init__(self, feat_dim: int = 384, d: int = 256, n_slot: int = 6,
                 n_meta: int = 4, drop: float = 0.2, feat_drop: float = 0.0) -> None:
        super().__init__()
        self.d, self.n_slot = d, n_slot
        self.proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(n_slot, d) * 0.02)
        self.meta_mlp = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(), nn.Linear(64, d))
        self.drop = nn.Dropout(drop)
        # Feature-space dropout is the only regulariser left once the encoder is frozen and
        # the image augmentations are gone; triplet subsampling is the other.
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else nn.Identity()

    def tokens(self, f, present, meta):
        """``f`` (B, S, K, feat) -> triplet tokens (B, S, K, d) and slot tokens (B, S, d)."""
        t = self.proj(self.feat_drop(f))                          # (B, S, K, d)
        cond = self.slot_emb.unsqueeze(1) + self.meta_mlp(meta).unsqueeze(2)
        t = t + cond                                              # slot identity + physics
        return t, t.mean(2)

    @staticmethod
    def masked_mean(x, present):
        w = present.to(x.dtype).unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp_min(1e-6)


class R0(_Base):
    """Reference: mean over triplets, masked mean over slots, one linear readout."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.head = nn.Linear(self.d, N_TARGET)

    def forward(self, f, present, meta):
        _, slot = self.tokens(f, present, meta)
        return self.head(self.drop(self.masked_mean(slot, present)))


class H1(_Base):
    """Control: identical pooling to R0, a 2-layer MLP instead of a linear readout.

    Answers the question that would otherwise confound every attention result — is the gain
    attention, or merely capacity and a nonlinearity?
    """

    def __init__(self, hidden: int = 512, **kw):
        super().__init__(**kw)
        self.head = nn.Sequential(nn.Linear(self.d, hidden), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, N_TARGET))

    def forward(self, f, present, meta):
        _, slot = self.tokens(f, present, meta)
        return self.head(self.drop(self.masked_mean(slot, present)))


class _QueryHead(_Base):
    """12 learned finding queries cross-attending over a token set, one readout each.

    Each finding chooses what to look at instead of reading a single averaged vector, and the
    attention weights are the closest thing to localisation a label set with no masks allows.
    """

    def __init__(self, n_heads: int = 4, **kw):
        super().__init__(**kw)
        self.q = nn.Parameter(torch.randn(N_TARGET, self.d) * 0.02)
        self.attn = nn.MultiheadAttention(self.d, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(self.d)
        # Per-finding readout: a shared Linear(d, 12) would re-tie the twelve outputs to one
        # projection and undo the point of giving each finding its own pooled vector.
        self.readout = nn.Parameter(torch.randn(N_TARGET, self.d) * 0.02)
        self.bias = nn.Parameter(torch.zeros(N_TARGET))

    def _read(self, kv, key_pad):
        b = kv.shape[0]
        q = self.q.unsqueeze(0).expand(b, -1, -1)
        # A study with every slot absent would give an all-True mask and produce NaN; the
        # loader guarantees at least one present slot, and this asserts it rather than trusting.
        if bool(key_pad.all(dim=1).any()):
            raise RuntimeError("a study has no attendable tokens")
        out, w = self.attn(q, kv, kv, key_padding_mask=key_pad, need_weights=True)
        out = self.norm(self.drop(out))                        # (B, 12, d)
        self.last_attn = w.detach()
        return (out * self.readout).sum(-1) + self.bias        # (B, 12)


class H2(_QueryHead):
    """Finding queries over the 6 slot tokens — per-finding slot selection only."""

    def forward(self, f, present, meta):
        _, slot = self.tokens(f, present, meta)
        return self._read(slot, ~present)


class H3(_QueryHead):
    """Finding queries over all S x K triplet tokens — slot AND depth selection.

    The main hypothesis: a finding lives on two or three slices of one sequence, so let each
    finding attend to those slices directly rather than to a slot average of them.
    """

    def forward(self, f, present, meta):
        trip, _ = self.tokens(f, present, meta)
        b, s, k, d = trip.shape
        kv = trip.reshape(b, s * k, d)
        key_pad = (~present).unsqueeze(-1).expand(b, s, k).reshape(b, s * k)
        return self._read(kv, key_pad)


class H4(_Base):
    """Transformer over the 6 slot tokens, then masked mean and a linear readout.

    Slot-slot interaction without per-finding queries: it can learn that a finding visible in
    the sagittal fluid-sensitive slot should be corroborated by the coronal one, but every
    finding still reads the same pooled vector.
    """

    def __init__(self, n_heads: int = 4, layers: int = 2, **kw):
        super().__init__(**kw)
        enc = nn.TransformerEncoderLayer(self.d, n_heads, dim_feedforward=self.d * 2,
                                         dropout=0.2, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(self.d, N_TARGET)

    def forward(self, f, present, meta):
        _, slot = self.tokens(f, present, meta)
        slot = self.tr(slot, src_key_padding_mask=~present)
        return self.head(self.drop(self.masked_mean(slot, present)))


class H5(_Base):
    """Depth-aware: a small 1D conv over the triplet axis, then attention over slots.

    The current pooling is order-blind by construction, but triplets are ordered in depth and
    anatomy is spatially contiguous — a tear spanning three consecutive slices is a different
    object from the same three scattered through the volume.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.conv = nn.Sequential(nn.Conv1d(self.d, self.d, 3, padding=1, groups=8), nn.GELU(),
                                  nn.Conv1d(self.d, self.d, 3, padding=1, groups=8))
        self.gate = nn.Linear(self.d, 1)
        self.head = nn.Linear(self.d, N_TARGET)

    def forward(self, f, present, meta):
        trip, _ = self.tokens(f, present, meta)
        b, s, k, d = trip.shape
        x = trip.reshape(b * s, k, d)
        # Residual, so the conv has to earn its contribution: at initialisation the head sees
        # essentially the same tokens R0 does, and any gain is the depth mixing rather than a
        # different starting point.
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        a = self.gate(x).softmax(dim=1)
        slot = (a * x).sum(1).reshape(b, s, d)
        return self.head(self.drop(self.masked_mean(slot, present)))


class H6(_QueryHead):
    """H3 with a shared trunk before the per-finding readout.

    Twelve independent readouts over 4,407 studies is a lot of last-layer capacity for labels
    this correlated; a shared trunk lets the findings pool statistical strength while keeping
    their own pooled evidence.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.trunk = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Dropout(0.2))

    def forward(self, f, present, meta):
        trip, _ = self.tokens(f, present, meta)
        b, s, k, d = trip.shape
        kv = trip.reshape(b, s * k, d)
        key_pad = (~present).unsqueeze(-1).expand(b, s, k).reshape(b, s * k)
        q = self.q.unsqueeze(0).expand(b, -1, -1)
        if bool(key_pad.all(dim=1).any()):
            raise RuntimeError("a study has no attendable tokens")
        out, w = self.attn(q, kv, kv, key_padding_mask=key_pad, need_weights=True)
        self.last_attn = w.detach()
        out = self.trunk(self.norm(self.drop(out)))
        return (out * self.readout).sum(-1) + self.bias


VARIANTS = {"R0": R0, "H1": H1, "H2": H2, "H3": H3, "H4": H4, "H5": H5, "H6": H6}

DESCRIPTIONS = {
    "R0": "reference: mean over triplets, masked mean over slots, linear readout",
    "H1": "control: R0 pooling, 2-layer MLP readout (capacity, not attention)",
    "H2": "12 finding queries cross-attend over 6 slot tokens",
    "H3": "12 finding queries cross-attend over S*K triplet tokens (main hypothesis)",
    "H4": "2-layer transformer over slot tokens, then masked mean + linear",
    "H5": "1D conv over the depth axis per slot, gated pool, then masked mean + linear",
    "H6": "H3 plus a shared trunk before the per-finding readout",
}


def build(name: str, **kw) -> nn.Module:
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; have {sorted(VARIANTS)}")
    return VARIANTS[name](**kw)
