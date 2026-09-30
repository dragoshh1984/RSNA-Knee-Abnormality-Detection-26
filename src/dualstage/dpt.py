"""Dense Prediction Transformer (Ranftl et al., ICCV 2021) as a NECK, not a dense predictor.

DPT was built to turn ViT tokens into a per-pixel map (depth, segmentation). This task has 12
binary labels per STUDY and no dense target whatsoever, so the decoder cannot do the job it was
designed for. What it is used for here is the part that still has a mechanism: **the current
model discards all 576 patch tokens and keeps only the final-layer CLS vector**
(`v2model.StudyNetV2.forward` -> `self.encoder(x)` returns `x[:, 0]`), so there is an unused
spatial channel and an unused set of intermediate depths. Reassemble+Fusion is a way to consume
both at once; its output is pooled to one vector per triplet and joined to the CLS path.

Because that is a weaker claim than the paper's, the cheap single-ingredient controls
(`spatial_pool` and `multi_cls` in v2model) exist and screen FIRST: if a spatial pool on the
last layer alone, or a concat of intermediate CLS tokens alone, captures the gain, this decoder
is not justified and a win here would not be attributable to fusion.

The neck is gated and the gate starts at zero, so an untrained arm begins from the existing
solution: at gate == 0 the model reproduces `v2-dinobase-frozen6` to one float32 ULP (1.19e-07
on the logits, from BLAS reduction order -- see the note in v2model._build_dense_branch).

Three deliberate deviations from the paper, each with a reason:

1. **Bilinear resampling, not the paper's learned transposed/strided convolutions.** DPT
   assumes patch 16 and reassembles to strides 4/8/16/32. Our token grid is 24x24 (patch 14 at
   336 px), so the target levels are not clean powers of two against the paper's assumption.
   Bilinear handles arbitrary ratios in one parameter-free line; learned resampling would need
   a different module per ratio for no measured benefit.

2. **GroupNorm, not BatchNorm, inside the fusion units.** Training runs under
   `torch.autocast` while evaluation is hard-pinned to fp32 because autocast eval produced
   ~6% non-finite logits on this data (`train_v2_folds.predict` docstring). The decoder's
   effective batch is N*K, which varies with slot presence. BatchNorm running statistics under
   those two conditions are not auditable; GroupNorm has no train/eval divergence at all.

3. **Four pyramid levels, one per tap** (default 48/24/12/6), where the design decision named
   three. Four taps require four levels. The binding constraint from that decision was capping
   the FINEST level at 2x the token grid -- 48, never 96 -- because the head pools to a scalar
   and interpolating 576 tokens to 9,216 positions cannot create information. That is honoured.

Everything in this module runs in fp32 regardless of autocast, for the same reason evaluation
does: `exp` and cross-scale feature sums are exactly the operations that overflow fp16 here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default taps. All four sit inside the trainable region under `unfreeze_last(6)`, which makes
# blocks[6..11] + encoder.norm trainable -- so every level co-adapts with the decoder instead
# of one level being a frozen extractor the decoder must adapt to one-directionally.
DEFAULT_TAPS: tuple[int, ...] = (6, 8, 10, 12)
# Finest level first, matching taps ascending: the EARLIEST tap goes to the FINEST grid, as in
# the paper (early layers carry texture and want resolution; late layers carry semantics).
DEFAULT_LEVELS: tuple[int, ...] = (48, 24, 12, 6)


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, c), c)


class Reassemble(nn.Module):
    """One tap's token sequence -> a 2D feature map at a target grid size.

    Prefix tokens (CLS, and registers if the backbone has them) are dropped rather than
    concatenated into every spatial position: the CLS vector is already the other branch of
    this model, so re-injecting it here would make the two paths carry the same information
    and confound the ablation this neck exists to support.
    """

    def __init__(self, d_in: int, width: int, grid: int, level: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Conv2d(d_in, width, kernel_size=1)
        self.grid, self.level = grid, level

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens`` (B, grid*grid, d_in) -> (B, width, level, level)."""
        b, n, d = tokens.shape
        if n != self.grid * self.grid:
            raise ValueError(f"Reassemble expected {self.grid ** 2} patch tokens, got {n}")
        x = self.norm(tokens).transpose(1, 2).reshape(b, d, self.grid, self.grid)
        x = self.proj(x)
        if self.level != self.grid:
            x = F.interpolate(x, size=(self.level, self.level), mode="bilinear",
                              align_corners=False)
        return x


class ResidualConvUnit(nn.Module):
    """The paper's RCU: two 3x3 convs with a residual, pre-activated."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.n1, self.c1 = _gn(width), nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.n2, self.c2 = _gn(width), nn.Conv2d(width, width, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.relu(self.n1(x)))
        h = self.c2(F.relu(self.n2(h)))
        return x + h


class FeatureFusionBlock(nn.Module):
    """Fuse the coarser level into this one, refine, hand upward."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.rcu_coarse = ResidualConvUnit(width)
        self.rcu_out = ResidualConvUnit(width)
        self.out = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor, coarse: torch.Tensor | None) -> torch.Tensor:
        if coarse is not None:
            coarse = F.interpolate(coarse, size=x.shape[-2:], mode="bilinear",
                                   align_corners=False)
            x = x + self.rcu_coarse(coarse)
        return self.out(self.rcu_out(x))


class DPTNeck(nn.Module):
    """Reassemble the taps into a pyramid, fuse coarse->fine, return the finest map."""

    def __init__(self, d_in: int, grid: int, width: int = 128,
                 levels: tuple[int, ...] = DEFAULT_LEVELS) -> None:
        super().__init__()
        if len(levels) < 1:
            raise ValueError("DPTNeck needs at least one pyramid level")
        self.levels, self.width = tuple(levels), width
        self.reassemble = nn.ModuleList(
            [Reassemble(d_in, width, grid, lv) for lv in self.levels])
        self.fusion = nn.ModuleList([FeatureFusionBlock(width) for _ in self.levels])

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        """``taps``: patch tokens per tap, ascending depth. -> (B, width, levels[0], levels[0])."""
        if len(taps) != len(self.levels):
            raise ValueError(f"{len(taps)} taps against {len(self.levels)} pyramid levels")
        maps = [r(t.float()) for r, t in zip(self.reassemble, taps)]
        x: torch.Tensor | None = None
        for i in reversed(range(len(maps))):        # coarsest -> finest
            x = self.fusion[i](maps[i], x)
        assert x is not None
        return x


class SpatialPool(nn.Module):
    """Collapse a dense map's spatial axes to one vector. THIS OPERATOR IS THE HYPOTHESIS.

    `mean` is permutation-invariant with uniform weight, so it cannot represent "the finding is
    here and not there" -- it is the one backend guaranteed to discard exactly what the decoder
    was built to obtain, and it is kept as the control that says so. `attn` and `lse` can be
    selective. `attn` additionally emits an inspectable per-position map, which is what lets
    the localisation question be answered by measurement instead of by another architecture.

    Computed in fp32 unconditionally: `lse` is built on `exp`, and this forward pass already
    overflows fp16 on ~6% of studies with the CLS-only path.
    """

    MODES = ("attn", "mean", "lse")

    def __init__(self, width: int, mode: str = "attn", hidden: int = 128,
                 tau_init: float = 1.0) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"spatial pool mode {mode!r} not in {self.MODES}")
        self.mode = mode
        if mode == "attn":
            # Same gated-MIL form as TripletAttentionPool, over positions instead of triplets.
            self.v = nn.Linear(width, hidden)
            self.u = nn.Linear(width, hidden)
            self.w = nn.Linear(hidden, 1)
        elif mode == "lse":
            # Normalised log-sum-exp: (logsumexp(tau*x) - log(HW)) / tau interpolates from the
            # mean (tau -> 0) to the max (tau -> inf), so tau is a readable diagnostic of how
            # localised the evidence turned out to be. Parameterised in log space to stay > 0.
            self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``x`` (B, C, H, W) -> (pooled (B, C), attention (B, H, W) or None)."""
        b, c, h, w = x.shape
        x = x.float()
        if self.mode == "mean":
            return x.mean(dim=(-2, -1)), None
        if self.mode == "lse":
            flat = x.reshape(b, c, h * w)
            tau = self.log_tau.exp().clamp(1e-3, 50.0)
            pooled = (torch.logsumexp(tau * flat, dim=-1) - math.log(h * w)) / tau
            return pooled, None
        seq = x.reshape(b, c, h * w).transpose(1, 2)                 # (B, HW, C)
        a = self.w(torch.tanh(self.v(seq)) * torch.sigmoid(self.u(seq)))
        a = a.softmax(dim=1)                                         # (B, HW, 1)
        return (a * seq).sum(1), a.squeeze(-1).reshape(b, h, w)


class SpatialLabelPool(nn.Module):
    """One query PER LABEL attending over the dense map's spatial positions.

    The architectural expression of "different findings live in different places", which this
    dataset supports directly: the per-label slot-drop ablation showed the labels want different
    evidence (dropping AX_FLUID_FS costs Baker's 0.0724 and Lateral Meniscus 0.0002), and
    `_SIDE_PAIRS` in the training script proves two label pairs are defined by anatomical side.

    Distinct from the existing `label_q` arm, which routes per label over the SIX SLOT TOKENS.
    That one was measured worse standalone (0.7723 vs 0.7799); this one routes over SPACE inside
    each slot, which is a different claim and was never testable before the patch tokens were
    reachable. Its contribution enters as a gated residual on the logits, so gate == 0 leaves
    the baseline head untouched.
    """

    def __init__(self, width: int, n_target: int) -> None:
        super().__init__()
        self.n_target = n_target
        self.q = nn.Parameter(torch.randn(n_target, width) * (width ** -0.5))
        self.k = nn.Linear(width, width)
        self.scale = width ** -0.5

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (M, C, H, W) -> (per-label vectors (M, T, C), attention (M, T, H, W))."""
        m, c, h, w = x.shape
        seq = x.float().reshape(m, c, h * w).transpose(1, 2)          # (M, HW, C)
        a = torch.matmul(self.q.unsqueeze(0), self.k(seq).transpose(1, 2)) * self.scale
        a = a.softmax(dim=-1)                                        # (M, T, HW)
        return torch.matmul(a, seq), a.reshape(m, self.n_target, h, w)


class DepthFiLM(nn.Module):
    """Modulate a dense map by the triplet's RELATIVE depth in the volume.

    Relative depth, never triplet index. `triplet_centres` spreads k triplets evenly over the
    0.20-0.80 band, so index i maps to depth i/(k-1), which depends on k -- and k_train=4 while
    k_eval=6. A per-index table would mean different anatomy at train and eval and would leave
    indices 4-5 without gradient. Feeding d = k/(K-1) in [0, 1] is K-agnostic by construction.
    """

    def __init__(self, width: int, hidden: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, 2 * width))
        nn.init.zeros_(self.mlp[-1].weight)      # starts as the identity, so the arm begins
        nn.init.zeros_(self.mlp[-1].bias)        # from the un-modulated solution

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """``maps`` (N, K, C, H, W) -> same shape."""
        _, k, c, _, _ = maps.shape
        d = torch.linspace(0.0, 1.0, k, device=maps.device, dtype=maps.dtype).view(k, 1)
        gb = self.mlp(d)                                              # (K, 2C)
        gamma, beta = gb[:, :c], gb[:, c:]
        return maps * (1.0 + gamma.view(1, k, c, 1, 1)) + beta.view(1, k, c, 1, 1)


class AxialKFusion(nn.Module):
    """Attention along the SLICE axis, per spatial position -- the literal 2.5D -> 3D step.

    Run at a reduced grid (default 12x12) and added back residually at full resolution. At the
    finest level this would be 48*48 = 2,304 sequences per triplet-bag per image; at 12x12 it is
    144, which is affordable at the N*K = up to 96 images per batch this model actually runs.
    """

    def __init__(self, width: int, heads: int = 4, grid: int = 12,
                 gate_init: float = 0.0) -> None:
        super().__init__()
        self.grid = grid
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads=heads, dropout=0.1,
                                          batch_first=True)
        # Starts inert by default, so the arm begins from the un-fused solution and the gate is
        # the weight sweep. MUST NOT be 0 for the masked-SLICE pretext: that task blanks whole
        # triplets, so the reconstruction can only route through this block, and at gate == 0
        # the shared encoder receives exactly zero gradient from the term (measured).
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """``maps`` (N, K, C, H, W) -> same shape."""
        n, k, c, h, w = maps.shape
        g = min(self.grid, h)
        x = F.interpolate(maps.reshape(n * k, c, h, w), size=(g, g), mode="bilinear",
                          align_corners=False)
        x = x.reshape(n, k, c, g * g).permute(0, 3, 1, 2).reshape(n * g * g, k, c)
        h_attn, _ = self.attn(self.norm(x), self.norm(x), self.norm(x), need_weights=False)
        h_attn = h_attn.reshape(n, g * g, k, c).permute(0, 2, 3, 1).reshape(n * k, c, g, g)
        h_attn = F.interpolate(h_attn, size=(h, w), mode="bilinear", align_corners=False)
        return maps + self.gate * h_attn.reshape(n, k, c, h, w)


class CorrespondenceHead(nn.Module):
    """Predict a dense offset from triplet k to triplet k+1 and score the warp's agreement.

    Self-supervised: adjacent triplets are a few millimetres apart along z, so a correct
    correspondence field should make the warped neighbour match the current slice's features.
    No ground truth and no registration pipeline is needed, but note the pretext may be
    ill-posed where through-plane spacing is coarse -- that is the risk this arm carries.
    """

    def __init__(self, width: int, max_disp: float = 0.15) -> None:
        super().__init__()
        self.max_disp = max_disp
        self.head = nn.Sequential(_gn(width), nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, 2, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """``maps`` (N, K, C, H, W) -> scalar loss. Returns 0 when K < 2."""
        _, k, c, h, w = maps.shape
        if k < 2:
            return maps.new_zeros(())
        cur = maps[:, :-1].reshape(-1, c, h, w)
        nxt = maps[:, 1:].reshape(-1, c, h, w)
        off = torch.tanh(self.head(cur)) * self.max_disp             # (M, 2, H, W)
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=maps.device, dtype=maps.dtype),
            torch.linspace(-1.0, 1.0, w, device=maps.device, dtype=maps.dtype), indexing="ij")
        base = torch.stack((xs, ys), dim=-1).unsqueeze(0)            # (1, H, W, 2)
        grid = base + off.permute(0, 2, 3, 1)
        warped = F.grid_sample(nxt, grid, mode="bilinear", padding_mode="border",
                               align_corners=True)
        a = F.normalize(cur, dim=1)
        b = F.normalize(warped, dim=1)
        return (1.0 - (a * b).sum(1)).mean()


class MaskedTokenRecon(nn.Module):
    """Reconstruct withheld layer-12 patch tokens from the neck output.

    The modality-appropriate dense pretext for this data. A monocular-depth teacher (MiDaS /
    DPT-Large) was considered and rejected: those models are trained on natural photographs and
    would emit confident nonsense on an MR slice stacked into RGB, so supervising against them
    is supervising against noise. Reconstructing the encoder's own final-layer features needs
    no external model, no labels, and no modality transfer.

    The target is DETACHED: this term must shape the decoder and the shared trainable blocks
    through the reconstruction path, not be satisfiable by collapsing the target.
    """

    def __init__(self, width: int, d_out: int, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.head = nn.Sequential(_gn(width), nn.Conv2d(width, width, 1), nn.GELU(),
                                  nn.Conv2d(width, d_out, 1))

    def forward(self, dense: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """``dense`` (B, C, H, W); ``target`` (B, grid*grid, d_out); ``mask`` (B, grid*grid) bool."""
        if not bool(mask.any()):
            return dense.new_zeros(())
        x = F.interpolate(dense, size=(self.grid, self.grid), mode="bilinear",
                          align_corners=False)
        pred = self.head(x).flatten(2).transpose(1, 2)                # (B, grid^2, d_out)
        a = F.normalize(pred[mask].float(), dim=-1)
        b = F.normalize(target[mask].detach().float(), dim=-1)
        return (1.0 - (a * b).sum(-1)).mean()


def through_plane_consistency(maps: torch.Tensor) -> torch.Tensor:
    """Cosine disagreement between spatially-corresponding positions of adjacent triplets.

    Label-free regulariser exploiting that slices a few millimetres apart should look similar.
    Parameter-free, so there is no gate to collapse -- its weight is the only knob, which makes
    it the cleanest of the M3 arms to interpret and the easiest to over-weight into blur.
    """
    if maps.shape[1] < 2:
        return maps.new_zeros(())
    a = F.normalize(maps[:, :-1].float(), dim=2)
    b = F.normalize(maps[:, 1:].float(), dim=2)
    return (1.0 - (a * b).sum(2)).mean()
