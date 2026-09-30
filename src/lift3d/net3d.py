"""Networks of the 3D-lift branch (NEXT_STEPS_3d_lift §4 S6).

tamaraw  per-slot Linear(c_tok->32) + slot embedding on the lifted 32³ token volumes -> concat 6x32 +
         6 slot masks + coverage (count/6) = 199 ch -> Conv 1³ ->64 -> 2 ResBlock3d(64) -> stride-2 ->
         96 @16³ 2 RB -> stride-2 -> 128 @8³ 2 RB (GroupNorm 8, GELU, pre-activation) -> Conv 1³ -> 12
         voxel logits -> masked top-16 of 512 MEAN PROBABILITY per label -> study logit.
quoll    no geometry: same per-slot adapter + slot embedding applied to every token -> per-token
         MLP(32->64->12) -> per-series mean of the top-k probabilities (k = 1.2 % of the series' tokens)
         -> max over present series -> study logit. Same readout family as window-MIL.

`c_tok` is the token width of the cache (64 for PCA-64, 128 for PCA-128); only the adapters see it.
Both output layers are ZERO-initialised: at step 0 every voxel/token logit is 0, the pooled probability is
exactly 0.5 and the init loss equals its analytic expectation. With default init the smoke runs of
2026-09-13 started at p=0.64 (tamaraw) and p=0.80 (quoll, init loss +59 %), because a top-k / max readout
of randomly spread probabilities is biased upward.

Both readouts pool probabilities (`dualstage.window_mil.topk_prob_pool` convention) and return
log-odds, so the trainer uses BCE-with-logits for both.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lift as L

EPS = 1e-6
N_SLOT, C_ADAPT, N_TARGET = 6, 32, 12


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(EPS, 1 - EPS)
    return torch.log(p) - torch.log1p(-p)


class SlotAdapter(nn.Module):
    """Per-slot Linear(c_tok -> 32) + a learned slot embedding (added)."""

    def __init__(self, c_tok: int):
        super().__init__()
        self.lin = nn.ModuleList([nn.Linear(c_tok, C_ADAPT) for _ in range(N_SLOT)])
        self.slot_emb = nn.Parameter(torch.randn(N_SLOT, C_ADAPT) * 0.02)

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:          # x (..., c_tok)
        return self.lin[k](x) + self.slot_emb[k]


class ResBlock3d(nn.Module):
    def __init__(self, c: int, groups: int = 8):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(groups, c), nn.GELU(), nn.Conv3d(c, c, 3, padding=1),
                                  nn.GroupNorm(groups, c), nn.GELU(), nn.Conv3d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


def _down(cin: int, cout: int, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(nn.GroupNorm(groups, cin), nn.GELU(), nn.Conv3d(cin, cout, 3, stride=2, padding=1))


class TamarawNet(nn.Module):
    GROUPS = ("adapter", "stem", "stage1", "down1", "stage2", "down2", "stage3", "head")

    def __init__(self, topk: int = 16, c_tok: int = 64, readout: int = 8, aux: bool = False,
                 late_d: int = 0, late_stage: int = 2):
        """`readout` 8: voxel logits at 8³ (18 mm) from stage3 (the plan's net). 16: at 16³ (9 mm) from
        stage2 + upsampled stage3 (1³ conv 128->96, trilinear x2, added) - the `bongo` arm."""
        super().__init__()
        if readout not in (8, 16):
            raise ValueError(f"readout must be 8 or 16, got {readout}")
        self.topk, self.c_tok, self.readout = topk, c_tok, readout
        self.GROUPS = TamarawNet.GROUPS + (("up",) if readout == 16 else ())
        self.adapter = SlotAdapter(c_tok)
        self.stem = nn.Conv3d(N_SLOT * C_ADAPT + N_SLOT + 1, 64, 1)
        self.stage1 = nn.Sequential(ResBlock3d(64), ResBlock3d(64))
        self.down1 = _down(64, 96)
        self.stage2 = nn.Sequential(ResBlock3d(96), ResBlock3d(96))
        self.down2 = _down(96, 128)
        self.stage3 = nn.Sequential(ResBlock3d(128), ResBlock3d(128))
        c_head = 128 if readout == 8 else 96
        if readout == 16:
            self.up = nn.Sequential(nn.GroupNorm(8, 128), nn.GELU(), nn.Conv3d(128, 96, 1))
        self.head = nn.Sequential(nn.GroupNorm(8, c_head), nn.GELU(), nn.Conv3d(c_head, N_TARGET, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # `colugo` arm (plateau fix b, 2026-09-14): auxiliary BCE head on the stage3 (8³) features, TRAINING ONLY
        # (dropped at inference; its logits are stored in `last_aux_logits` for the trainer's loss). Pooled like the
        # main readout with the same voxel fraction (top-k of 8³ = topk x 512 / readout³). Not zero-initialised
        # (std 1e-2) so stage3 receives gradient from the first step while the zero-init main head is still ~0.
        self.aux_k = max(1, round(topk * 512 / readout ** 3))
        self.last_aux_logits: torch.Tensor | None = None
        if aux:
            self.GROUPS = self.GROUPS + ("aux",)
            self.aux = nn.Sequential(nn.GroupNorm(8, 128), nn.GELU(), nn.Conv3d(128, N_TARGET, 1))
            nn.init.normal_(self.aux[-1].weight, std=1e-2)
            nn.init.zeros_(self.aux[-1].bias)
        # `cuscus` arm (olinguito late injection, 2026-09-14): the first `late_d` channels of `feat` are frozen olinguito
        # channels. Instead of entering the per-slot adapter they are averaged over present (kept) slots, avg-pooled to the
        # stage grid (16³ for stage2, 8³ for stage3) and added to that stage's input through GroupNorm + a ZERO-initialised
        # 1³ conv, so step 0 is numerically markhor. Built under a forked RNG, so every other weight keeps markhor's draws.
        self.late_d, self.late_stage = late_d, late_stage
        if late_d:
            if late_stage not in (2, 3):
                raise ValueError(f"late_stage must be 2 or 3, got {late_stage}")
            with torch.random.fork_rng(devices=[]):
                self.late = nn.Sequential(nn.GroupNorm(8, late_d), nn.Conv3d(late_d, 96 if late_stage == 2 else 128, 1))
            nn.init.zeros_(self.late[-1].weight)
            nn.init.zeros_(self.late[-1].bias)
            self.GROUPS = self.GROUPS + ("late",)

    def _late(self, late: torch.Tensor, m: torch.Tensor, cov: torch.Tensor, pool: int) -> torch.Tensor:
        """cuscus: mean of the late channels over present slots -> avg-pool by `pool` -> GroupNorm + zero-init 1³ conv."""
        v = (late * m[:, :, None]).sum(1) / cov.clamp_min(1)                # (B, late_d, n, n, n)
        return self.late(F.avg_pool3d(v, pool))

    @staticmethod
    def _pool_aux(vox: torch.Tensor, cov: torch.Tensor, r: int, topk: int) -> torch.Tensor:
        """Masked top-k mean probability over r³ voxels -> study logit (same ops as the main readout)."""
        valid = F.max_pool3d((cov > 0).float(), 32 // r) > 0
        p = torch.sigmoid(vox).masked_fill(~valid, -1.0).flatten(2)
        top = p.topk(min(topk, p.shape[-1]), dim=-1).values
        ok = (top >= 0).float()
        return _logit((top.clamp_min(0) * ok).sum(-1) / ok.sum(-1).clamp_min(1))

    def forward(self, feat: torch.Tensor, mask: torch.Tensor, return_aux: bool = False):
        """feat (B, 6, late_d + c_tok, n, n, n), mask (B, 6, n, n, n) bool (slot dropout already applied)."""
        m = mask.to(feat.dtype)
        late = None
        if self.late_d:
            late, feat = feat[:, :, :self.late_d], feat[:, :, self.late_d:]
        parts = [self.adapter(feat[:, k].movedim(1, -1), k).movedim(-1, 1) * m[:, k:k + 1]
                 for k in range(N_SLOT)]
        cov = m.sum(1, keepdim=True)
        h1 = self.stage1(self.stem(torch.cat(parts + [m, cov / N_SLOT], 1)))
        x2 = self.down1(h1)
        if late is not None and self.late_stage == 2:
            x2 = x2 + self._late(late, m, cov, 2)
        h2 = self.stage2(x2)
        x3 = self.down2(h2)
        if late is not None and self.late_stage == 3:
            x3 = x3 + self._late(late, m, cov, 4)
        h3 = self.stage3(x3)
        if "aux" in self._modules and self.training:
            self.last_aux_logits = self._pool_aux(self.aux(h3).float(), cov, 8, self.aux_k)
        if self.readout == 16:
            h = h2 + F.interpolate(self.up(h3), scale_factor=2, mode="trilinear", align_corners=False)
        else:
            h = h3
        vox = self.head(h).float()                                         # (B, 12, r, r, r)
        valid = F.max_pool3d((cov > 0).float(), 32 // self.readout) > 0    # (B, 1, r, r, r)
        p = torch.sigmoid(vox).masked_fill(~valid, -1.0).flatten(2)        # (B, 12, r³)
        k = min(self.topk, p.shape[-1])
        top = p.topk(k, dim=-1).values
        ok = (top >= 0).float()
        prob = (top.clamp_min(0) * ok).sum(-1) / ok.sum(-1).clamp_min(1)
        out = _logit(prob)
        return (out, {"voxel_logits": vox, "valid8": valid}) if return_aux else out


class QuollNet(nn.Module):
    GROUPS = ("adapter", "mlp")

    def __init__(self, topk_frac: float = 0.012, hidden: int = 64, c_tok: int = 64):
        super().__init__()
        self.topk_frac, self.c_tok = topk_frac, c_tok
        self.adapter = SlotAdapter(c_tok)
        self.mlp = nn.Sequential(nn.Linear(C_ADAPT, hidden), nn.GELU(), nn.Linear(hidden, N_TARGET))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, items: list[dict], slot_keep: torch.Tensor, token_drop: float = 0.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """items[b]: 'slots' list, 'tokens' list of (S, 24, 24, c_tok) tensors ON DEVICE; slot_keep (B, 6) bool."""
        B, dev = len(items), slot_keep.device
        probs = torch.zeros(B, N_SLOT, N_TARGET, device=dev)
        for b, it in enumerate(items):
            for k, t in zip(it["slots"], it["tokens"]):
                if not bool(slot_keep[b, k]):
                    continue
                x = t.reshape(-1, self.c_tok).float()
                p = torch.sigmoid(self.mlp(self.adapter(x, k)).float())     # (L, 12)
                n_tok = p.shape[0]
                if token_drop > 0:
                    drop = torch.rand(n_tok, device=dev, generator=generator) < token_drop
                    p = p.masked_fill(drop[:, None], -1.0)
                kk = max(1, int(round(self.topk_frac * n_tok)))
                top = p.topk(kk, dim=0).values
                ok = (top >= 0).float()
                probs[b, k] = (top.clamp_min(0) * ok).sum(0) / ok.sum(0).clamp_min(1)
        best = probs.masked_fill(~slot_keep[:, :, None], 0.0).amax(1)
        return _logit(best)


def lift_batch(items: list[dict], dev: torch.device, token_drop: float = 0.0,
               generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Items with tokens + coords -> (feat (B, 6, c_tok, 32³) float16, mask (B, 6, 32³) bool), on `dev`."""
    feats, masks = [], []
    for it in items:
        vols, coords = {}, {}
        for k, t, c in zip(it["slots"], it["tokens"], it["coords"]):
            v = t.to(dev, non_blocking=True).float().permute(3, 0, 1, 2)   # (c_tok, S, 24, 24)
            if token_drop > 0:
                keep = torch.rand(v.shape[1:], device=dev, generator=generator) >= token_drop
                v = v * keep
            vols[L.SLOT_NAMES[k]] = v
            coords[L.SLOT_NAMES[k]] = c.to(dev, non_blocking=True)
        f, m = L.lift(vols, coords, it["side"])
        feats.append(f.half())
        masks.append(m)
    return torch.stack(feats), torch.stack(masks)


def module_groups(net: nn.Module) -> dict[str, list[nn.Parameter]]:
    return {g: [p for p in getattr(net, g).parameters() if p.requires_grad] for g in net.GROUPS}
