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


class Fusion2(nn.Module):
    """Two pretrained-frozen feature streams fused per TRIPLET, then R0's pooling and readout.

    The bank row is the two encoders' features concatenated on the last axis; ``feat_split``
    says where to cut. Each stream gets its own LayerNorm + projection first, because the raw
    scales differ several-fold (patch-token norm ~45 for DINOv2-B vs ~14 for TIPSv2-B on this
    data) and a gate fed unnormalised streams would spend itself correcting scale.

    ``sum``   t = (h1 + h2) / 2                      -- is LEARNING the mix worth anything?
    ``gate``  g = sigmoid(MLP([h1; h2; slot])), t = g*h1 + (1-g)*h2, per triplet and channel.
              The last gate layer is zero-initialised, so g = 0.5 exactly at step 0.
    ``film``  t = (1 + a(h2)) * h1 + b(h2), a and b zero-initialised: TIPSv2 modulates DINOv2
              and the model starts as the DINOv2 stream alone.

    ``aux`` > 0 adds a readout of each stream ALONE through the same head (per-branch loss,
    Gradient-Blending style), so both streams keep full gradient whatever g does.
    ``branch_drop`` p replaces the fused token by one stream for a fraction p of (study, slot)
    pairs during training, half each way. Both default off.

    ``ablate`` (eval only): "b1" removes stream 1, "b2" stream 2 -- the usage measurement. The
    value of g is not one: each projection can rescale its own output.
    """

    MODES = ("sum", "gate", "film")

    def __init__(self, feat_split: tuple[int, int] | None = None, mode: str = "gate",
                 aux: float = 0.0, branch_drop: float = 0.0, feat_dim: int | None = None,
                 d: int = 256, n_slot: int = 6, n_meta: int = 4, drop: float = 0.2,
                 feat_drop: float = 0.0) -> None:
        super().__init__()
        if feat_split is None:
            raise ValueError("fusion variants need a paired bank (--bank2)")
        d1, d2 = (int(x) for x in feat_split)
        if feat_dim is not None and feat_dim != d1 + d2:
            raise ValueError(f"feat_dim {feat_dim} != split {d1}+{d2}")
        if mode not in self.MODES:
            raise ValueError(f"mode {mode!r} not in {self.MODES}")
        if mode == "film" and (aux > 0 or branch_drop > 0):
            raise ValueError("film has no symmetric branches; aux/branch_drop are not defined")
        self.d1, self.d, self.n_slot = d1, d, n_slot
        self.mode, self.aux, self.branch_drop = mode, float(aux), float(branch_drop)
        self.proj1 = nn.Sequential(nn.LayerNorm(d1), nn.Linear(d1, d), nn.GELU())
        self.proj2 = nn.Sequential(nn.LayerNorm(d2), nn.Linear(d2, d), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(n_slot, d) * 0.02)
        self.meta_mlp = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(), nn.Linear(64, d))
        self.drop = nn.Dropout(drop)
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else nn.Identity()
        self.head = nn.Linear(d, N_TARGET)
        if mode == "gate":
            self.gate = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.gate[2].weight); nn.init.zeros_(self.gate[2].bias)
        elif mode == "film":
            self.film = nn.Linear(d, 2 * d)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.ablate: str | None = None
        self.aux_logits: list[torch.Tensor] = []
        self._g_sum = torch.zeros(n_slot, dtype=torch.float64)
        self._g_n = torch.zeros(n_slot, dtype=torch.float64)

    def _readout(self, t, cond, present):
        slot = (t + cond).mean(2)
        return self.head(self.drop(_Base.masked_mean(slot, present)))

    def forward(self, f, present, meta):
        f = self.feat_drop(f)
        h1 = self.proj1(f[..., :self.d1])                        # (B, S, K, d)
        h2 = self.proj2(f[..., self.d1:])
        cond = self.slot_emb.unsqueeze(1) + self.meta_mlp(meta).unsqueeze(2)
        g = None
        if self.mode == "sum":
            t = 0.5 * (h1 + h2)
        elif self.mode == "gate":
            se = self.slot_emb.view(1, self.n_slot, 1, self.d).expand_as(h1)
            g = torch.sigmoid(self.gate(torch.cat([h1, h2, se], dim=-1)))
            t = g * h1 + (1.0 - g) * h2
        else:
            a, b = self.film(h2).chunk(2, dim=-1)
            t = (1.0 + a) * h1 + b
        if self.ablate is not None:
            if self.training:
                raise RuntimeError("ablate is an eval-time measurement")
            if self.mode == "film":
                t = h1 if self.ablate == "b2" else torch.zeros_like(h1)
            else:
                t = h2 if self.ablate == "b1" else h1
        if self.training and self.branch_drop > 0:
            r = torch.rand(t.shape[0], t.shape[1], 1, 1, device=t.device)
            t = torch.where(r < self.branch_drop / 2, h2,
                            torch.where(r < self.branch_drop, h1, t))
        self.aux_logits = ([self._readout(h1, cond, present), self._readout(h2, cond, present)]
                           if self.training and self.aux > 0 else [])
        if g is not None and not self.training and self.ablate is None:
            gm = g.detach().float().mean(dim=(2, 3))             # (B, S)
            pm = present.to(gm.dtype)
            self._g_sum += (gm * pm).sum(0).double().cpu()
            self._g_n += pm.sum(0).double().cpu()
        return self._readout(t, cond, present)

    def pop_gate_stats(self) -> dict[str, float]:
        """Mean g (weight on stream 1) per slot over the last eval pass, then reset."""
        out = {f"g_slot{i}": float(self._g_sum[i] / self._g_n[i])
               for i in range(self.n_slot) if self._g_n[i] > 0}
        if self._g_n.sum() > 0:
            out["g_all"] = float(self._g_sum.sum() / self._g_n.sum())
        self._g_sum.zero_(); self._g_n.zero_()
        return out


VARIANTS = {"R0": R0, "H1": H1, "H2": H2, "H3": H3, "H4": H4, "H5": H5, "H6": H6}

# Fusion variants over a paired bank. Plain R0 on the paired bank is the no-gate concat control.
FUSION = {"FSUM": dict(mode="sum"), "FGATE": dict(mode="gate"),
          "FGATE_REG": dict(mode="gate", aux=0.5, branch_drop=0.2), "FFILM": dict(mode="film")}

DESCRIPTIONS = {
    "R0": "reference: mean over triplets, masked mean over slots, linear readout",
    "H1": "control: R0 pooling, 2-layer MLP readout (capacity, not attention)",
    "H2": "12 finding queries cross-attend over 6 slot tokens",
    "H3": "12 finding queries cross-attend over S*K triplet tokens (main hypothesis)",
    "H4": "2-layer transformer over slot tokens, then masked mean + linear",
    "H5": "1D conv over the depth axis per slot, gated pool, then masked mean + linear",
    "H6": "H3 plus a shared trunk before the per-finding readout",
    "FSUM": "paired bank: per-stream LN+proj, fixed 0.5 average, R0 pooling",
    "FGATE": "paired bank: learned per-triplet/channel gate (slot-conditioned), R0 pooling",
    "FGATE_REG": "FGATE + per-branch loss (0.5 each) + branch dropout p=0.2",
    "FFILM": "paired bank: stream 2 FiLM-modulates stream 1 (identity at init), R0 pooling",
}


def build(name: str, **kw) -> nn.Module:
    if name in FUSION:
        return Fusion2(**FUSION[name], **kw)
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; have {sorted(VARIANTS) + sorted(FUSION)}")
    kw.pop("feat_split", None)   # R0 & co. on a paired bank read the plain concat: no-gate control
    return VARIANTS[name](**kw)
