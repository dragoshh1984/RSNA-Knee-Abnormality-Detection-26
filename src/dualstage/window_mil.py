"""Per-window (patch-level) prediction with hierarchical top-k / max aggregation.

WHY THIS IS NOT THE DPT ARM AGAIN. The DPT campaign pooled FEATURES and then predicted once:
`head(pool(patch_features))`. This predicts at every patch and then pools PREDICTIONS:
`pool(head(patch_features))`. Those sound different but are NOT, in general:

    for a LINEAR head and a MEAN (or attention-weighted) pool,  mean(W x_i) == W mean(x_i)

which is exactly why `a0-spatial-attn` -- attention over patch features, linear head -- measured
+0.0008, i.e. nothing. It was already prediction-pooling in disguise.

The equivalence breaks the moment the aggregator is NON-LINEAR. That is the whole idea here:

    top-k mean over windows   (k=32 of ~2,300)   then   MAX over the 6 series

"this study has a meniscus tear if ANY window of ANY series shows one" is a hypothesis mean
pooling cannot represent at all. It is the standard Multiple Instance Learning formulation --
one bag-level label, an unknown small set of positive instances -- and it is what whole-slide
pathology uses for exactly this shape of problem.

Design decisions (settled 2026-09-08, see NEXT_STEPS_windowmil.md):

* WINDOW  = one DINOv2 patch token, 24x24 grid per image. Zero extra encoder cost -- they
  already exist, the v2 model simply discards them.
* LEVEL 1 = top-k mean of PROBABILITIES over all windows of a series (all patches x all
  triplets, ~2,304 at k_train=4 and ~3,456 at k_eval=6), k=32 fixed.
* LEVEL 2 = MAX over present series. A tear visible on sagittal but not axial should still make
  the study positive; and the measured slot-drop ablation says findings ARE series-specific
  (dropping AX_FLUID_FS costs Baker's 0.0724 but Lateral Meniscus 0.0002).
* The window head REPLACES the CLS path. Every gated side-branch in the DPT campaign was driven
  to ~0.001 by gradient descent; `a2-posk`, the only arm with no gate, was the only one that
  changed the model from epoch 1. A branch that CAN be ignored will be.
* Slot identity and acquisition metadata are added to the patch features BEFORE the head, by
  reusing the existing `proj` / `slot_emb` / `meta_mlp` -- so they keep doing exactly what they
  do today, one step earlier.

CONSEQUENCE worth stating: with two levels, `TripletAttentionPool` is gone. Windows are pooled
straight from all patches of all triplets in a series.

NUMERICS. Aggregating probabilities (not logits) was chosen deliberately -- bounded in [0,1], so
one extreme window cannot dominate. The cost is that returning to logit space needs a log, and
this forward pass already produces ~6% non-finite logits in fp16 (see `train_v2_folds.predict`).
Everything here therefore runs in fp32 with the probability clamped away from 0 and 1 before the
logit, so the caller's weighted BCEWithLogits and `predict()`'s sigmoid are untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Clamp before log(p/(1-p)). 1e-6 caps |logit| at ~13.8, comfortably inside fp32 and well past
# the range BCEWithLogits needs, while keeping the gradient finite at saturation.
_EPS = 1e-6


class WindowHead(nn.Module):
    """Score every window for all 12 labels. Three capacities, chosen per arm.

    ``linear``      one 256->12 layer, the same shape as the study head it replaces. The
                    non-linearity that makes this idea different lives in the AGGREGATOR, so a
                    linear head is already enough to break the pool-then-predict equivalence.
    ``mlp``         256->256->12. More capacity for "is THIS patch abnormal", which is a harder
                    local question than the global one the study head answers.
    ``per_series``  a separate 256->12 layer per slot: reading a meniscus on SAG_T1 is a
                    different visual task than on AX_FLUID_FS. Note the worst-populated slot has
                    only 1,871 studies, so its head sees far less data than the others.
    """

    KINDS = ("linear", "mlp", "per_series")

    def __init__(self, d_model: int, n_target: int, n_slot: int, kind: str = "linear") -> None:
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"window head kind {kind!r} not in {self.KINDS}")
        self.kind, self.n_target, self.n_slot = kind, n_target, n_slot
        if kind == "linear":
            self.head = nn.Linear(d_model, n_target)
        elif kind == "mlp":
            self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                      nn.Linear(d_model, n_target))
        else:
            self.w = nn.Parameter(torch.randn(n_slot, d_model, n_target) * (d_model ** -0.5))
            self.b = nn.Parameter(torch.zeros(n_slot, n_target))

    def forward(self, x: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """``x`` (N, W, d) window features, ``slot`` (N,) slot index -> logits (N, W, T)."""
        if self.kind != "per_series":
            return self.head(x)
        return torch.einsum("nwd,ndt->nwt", x, self.w[slot]) + self.b[slot].unsqueeze(1)


def topk_prob_pool(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of the k highest PROBABILITIES per label, over the window axis.

    ``logits`` (N, W, T) -> (N, T) probabilities in (0, 1).

    Probabilities rather than logits, and the mean of the top k rather than the max: the max over
    ~2,300 noisy windows is a very high-variance statistic and hands gradient to exactly one
    location per step, whereas k=32 keeps the "a few windows carry it" prior while averaging out
    single-window flukes and spreading gradient over 32 positions.
    """
    p = torch.sigmoid(logits.float())                       # fp32: see the module docstring
    k = max(1, min(int(k), p.shape[1]))
    top = p.topk(k, dim=1).values                           # (N, k, T)
    return top.mean(dim=1)


def topk_prob_pool_capped(logits: torch.Tensor, k: int, n_tri: int, cap: int) -> torch.Tensor:
    """`topk_prob_pool` with at most ``cap`` windows taken from any one triplet.

    MEASURED MOTIVATION (`scripts/window_pool_probe.py`, 2026-09-22): on the production checkpoint
    **52% of the top-32 windows come from a SINGLE triplet**, against 17% if they were spread
    evenly over the six. The pool therefore repeatedly selects neighbouring patches on one slice,
    so the 32 instances are far from 32 independent pieces of evidence and the EFFECTIVE k is much
    smaller than 32. A study whose abnormality is visible on several slices is being summarised by
    one of them.

    Capping per triplet forces the pool to spend its budget across the series.

    CONSTRAINT worth stating, because it is easy to get wrong: capping shrinks the candidate set to
    `n_tri * cap`, and `topk` then clamps k to that. So `cap < ceil(k / n_tri)` silently REDUCES
    THE EFFECTIVE k rather than merely spreading it -- at k=32, n_tri=6, cap=1 there are only 6
    candidates and the pool becomes a top-6 mean, which scores HIGHER simply because it averages
    fewer, better windows. That is a different change, not a spread. The smallest cap that still
    fills k is `ceil(k / n_tri)` (6 here), and that is the maximally-uniform setting to test.

    This is an inference-time change: it needs no retraining and can be scored on a frozen
    checkpoint, exactly as the k_eval finding was.
    """
    p = torch.sigmoid(logits.float())                       # (N, W, T)
    n, W, T = p.shape
    if n_tri < 1 or W % n_tri:
        raise ValueError(f"cannot split {W} windows into {n_tri} triplets")
    per = W // n_tri
    cap = max(1, min(int(cap), per))
    # (N, n_tri, per, T) -> keep the best `cap` of each triplet, then top-k over the survivors
    q = p.reshape(n, n_tri, per, T).topk(cap, dim=2).values.reshape(n, n_tri * cap, T)
    k = max(1, min(int(k), q.shape[1]))
    return q.topk(k, dim=1).values.mean(dim=1)


def max_over_series(prob: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """``prob`` (B, S, T) per-series probabilities, ``present`` (B, S) bool -> logits (B, T).

    Absent slots are filled with 0 rather than -inf: probabilities are strictly positive, so a
    masked slot can never win the max unless every present slot is exactly 0, and bags are never
    empty (`StudyNetV2.forward` raises if they are).
    """
    m = present.unsqueeze(-1).to(torch.bool)
    best = prob.masked_fill(~m, 0.0).amax(dim=1)            # (B, T)
    best = best.clamp(_EPS, 1.0 - _EPS)
    return torch.log(best) - torch.log1p(-best)             # back to logit space for BCE


def pool_over_series(prob: torch.Tensor, present: torch.Tensor, kind: str = "max",
                     tau: torch.Tensor | None = None) -> torch.Tensor:
    """Series aggregation with the hard MAX replaced by a softer selector.

    ``max_over_series`` takes the single best series and discards everything else, so a study where
    three series each fire moderately is indistinguishable from one where a single series fires at
    the same level. AGREEMENT ACROSS SERIES is exactly the kind of evidence a radiologist uses, and
    the max cannot see it. Replacing the readout is also the change class with the largest measured
    LB gain on this project (window-MIL itself was +0.019).

    ``kind``:
      * ``max``   -- unchanged, the production behaviour, so this function is a drop-in default.
      * ``lse``   -- log-sum-exp with a learned temperature: ``tau -> 0`` recovers the max,
                     ``tau -> inf`` recovers the mean, so the model can choose where to sit and
                     the arm cannot be worse than max except by optimisation.
      * ``top2``  -- mean of the two highest present series (one if only one is present). A
                     parameter-free middle point, and the cheapest falsifier of "agreement helps":
                     if top2 wins and lse does not, the gain is about using a SECOND series rather
                     than about the temperature.

    Absent slots are filled with 0 for max/top2 (probabilities are positive, so a masked slot
    cannot win) and with -inf inside the lse so they contribute nothing to the sum.
    """
    m = present.unsqueeze(-1).to(torch.bool)
    if kind == "max":
        best = prob.masked_fill(~m, 0.0).amax(dim=1)
    elif kind == "top2":
        filled = prob.masked_fill(~m, 0.0)
        k = min(2, filled.shape[1])
        top = filled.topk(k, dim=1).values                          # (B, k, T)
        n = present.sum(1).clamp(1, k).to(prob.dtype)[:, None]      # studies with 1 series use 1
        best = top.sum(1) / n
    elif kind == "lse":
        if tau is None:
            raise ValueError("lse pooling needs a temperature")
        # Range is WIDE and the caller inits strictly inside it. `clamp` passes NO gradient at
        # its boundary, so initialising tau exactly at the lower bound freezes the temperature
        # forever -- measured as an exactly-zero grad in the full-model plumbing test.
        t = tau.clamp(0.005, 20.0).to(prob.dtype)
        # Mask AFTER dividing. `masked_fill(-inf) / t` makes the mask itself a function of tau,
        # and the backward through -inf/t is NaN — the arm would train with a dead temperature
        # and look merely "unhelpful" rather than broken. Caught by the gradient-flow check.
        z = (prob / t).masked_fill(~m, float("-inf"))
        best = t * torch.logsumexp(z, dim=1)
        # logsumexp over n terms adds log(n); subtract it so the result stays a probability-scale
        # quantity and the arm reduces to the MEAN rather than to mean+log(n) as tau grows.
        best = best - t * torch.log(present.sum(1).clamp_min(1).to(prob.dtype))[:, None]
    else:
        raise ValueError(f"unknown series pooling {kind!r}")
    best = best.clamp(_EPS, 1.0 - _EPS)
    return torch.log(best) - torch.log1p(-best)


# ----------------------------------------------------------------------------- 3D aggregation
# Everything above treats the (triplet, patch) grid as a FLAT bag: window (t, p) and window
# (t+1, p) are unrelated candidates even though they are the same in-plane location one slice
# apart. Every volumetric-classification recipe that wins -- RSNA'23 (2.5D -> GRU over slices ->
# max), RSNA'24 (encoder -> LSTM -> attention), AnyMC3D (task-query attention over slice
# embeddings) -- puts SOME structure on the depth axis. The two hooks below are the cheapest
# forms of that structure that keep the rest of window-MIL unchanged.


def zsmooth_logits(logits: torch.Tensor, k: int, mode: str) -> torch.Tensor:
    """Couple each window's logit to the same patch in adjacent triplets.

    ``logits`` (N, K*P, T) laid out triplet-major, ``k`` triplets -> same shape.

    ``smooth``  1-D [0.25, 0.5, 0.25] filter along the triplet axis, replicate-padded. A
                single-triplet spike is damped by half; a finding present on two or three
                adjacent triplets is kept. Soft version of "must agree across depth".
    ``pair``    max over adjacent pairs of min(l_t, l_{t+1}): a window only scores as high
                as BOTH members of its best adjacent pair -- the hard "must agree" version.
                With k=1 there is no pair, so it degrades to the identity.

    Triplets are ordered by relative depth (`triplet_centres` spreads them over the 0.2-0.8
    band), so "adjacent" means adjacent in z at whatever spacing k implies. The spacing differs
    between k_train=4 and k_eval=6; the filter is spacing-agnostic by construction.
    """
    if mode in ("", "none") or k <= 1:
        return logits
    n, kp, t = logits.shape
    p = kp // k
    x = logits.reshape(n, k, p, t)
    if mode == "smooth":
        pad = torch.cat([x[:, :1], x, x[:, -1:]], dim=1)            # replicate
        x = 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]
    elif mode == "pair":
        pairs = torch.minimum(x[:, :-1], x[:, 1:])                    # (N, K-1, P, T)
        best = pairs.amax(dim=1, keepdim=True)                        # (N, 1, P, T)
        # Keep the per-triplet layout so top-k still sees K*P candidates, but every triplet's
        # value at (p) is now the best PAIR that patch belongs to.
        x = best.expand(-1, k, -1, -1)
    else:
        raise ValueError(f"window_zsmooth {mode!r} not in ('', 'none', 'smooth', 'pair')")
    return x.reshape(n, kp, t)


class DepthGRU(nn.Module):
    """Make each window's feature depth-aware BEFORE it is scored.

    For every in-plane patch position, a bidirectional GRU runs along the K triplets and its
    output is residual-added to the window feature. The window head then scores a feature that
    has seen what the same location looks like one slice up and one slice down -- the RSNA'23
    "2D encoder -> GRU over depth" recipe, applied per patch rather than per slice so the
    top-k / max aggregation downstream is untouched.

    Zero-initialised output projection: at step 0 the model is EXACTLY the flat window-MIL it
    started from, so the depth path has to earn its place through the loss rather than being
    imposed. (Gated side-branches in the DPT campaign were driven to ~0.001; this is not a
    gate -- there is no scalar to collapse -- but the same "start from the known-good model"
    logic applies.)
    """

    def __init__(self, d_model: int, hidden: int = 128) -> None:
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, w: torch.Tensor, k: int) -> torch.Tensor:
        """``w`` (N, K*P, d) triplet-major -> same shape, depth-mixed."""
        if k <= 1:
            return w
        n, kp, d = w.shape
        p = kp // k
        # (N, K, P, d) -> (N*P, K, d): one sequence per in-plane position
        seq = w.reshape(n, k, p, d).permute(0, 2, 1, 3).reshape(n * p, k, d)
        self.gru.flatten_parameters()
        h, _ = self.gru(seq.float())                                  # (N*P, K, 2H) fp32
        mix = self.out(h).to(w.dtype)
        mix = mix.reshape(n, p, k, d).permute(0, 2, 1, 3).reshape(n, kp, d)
        return w + mix
