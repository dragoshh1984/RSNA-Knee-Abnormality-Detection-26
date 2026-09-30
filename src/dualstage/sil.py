"""A SEPARATE, self-supervised model whose latent is meant to be the same whatever subset of series it is given.

This is the user's idea built as its own model (2026-09-20), not a flag on the classifier: per-series posteriors
fused as a PRODUCT OF EXPERTS, trained with no labels at all, so that q(z | 3 series) matches q(z | 6 series).

Three design choices, each with a reason:

- **Per-series Gaussian experts, fused by a product** (MVAE, Wu & Goodman NeurIPS 2018). q(z|S) proportional to
  p(z) * prod_{s in S} q(z|x_s), closed form mu = (sum T_s mu_s)/(T0 + sum T_s), var = 1/(T0 + sum T_s). A missing
  series simply drops out of the product, so a VARIABLE NUMBER OF SERIES IS FREE rather than engineered, and more
  series sharpens the posterior instead of moving it. That is what makes "same embedding" coherent: same location,
  more precision. KNOWN FLAW, recorded not hidden: the product is the correct Bayesian update only if the experts
  are conditionally independent given z. Ours are the same knee at the same moment, so precision will grow faster
  than the true information does. Safe if we use the mean; wrong if we use the width as calibrated uncertainty.

- **Asymmetric alignment with a stop-gradient teacher.** The subset posterior is pulled toward the FULL-set
  posterior, which receives no gradient. A symmetric objective has a constant solution as a global minimum
  (SimSiam: ImageNet linear 67.7 -> 0.1 without stop-grad); against a frozen, non-constant target a constant
  student pays the target's own variance, so collapse is not a stationary point. Forward KL (teacher || student)
  is mode-covering, which MVTCAE argues for explicitly so the student stays broad rather than overconfident about
  what it cannot see.

- **Reconstruction of the HELD-OUT series' summaries, not of pixels.** The subset's latent must predict the
  summary vectors of series it was not shown. That is the only term that asks the latent to carry what is
  missing rather than to agree about what is present, and it costs nothing next to a pixel decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeriesExpert(nn.Module):
    """One series' window features -> a summary and a diagonal Gaussian over z."""

    def __init__(self, feat_dim: int, d: int, dz: int, n_slot: int, depth: int = 0) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d), nn.GELU())
        self.attn = nn.Linear(d, 1)                       # pool over the K windows of the series
        self.slot_emb = nn.Parameter(torch.randn(n_slot, d) * 0.02)
        # The head input is normalised: with an unbounded mean the alignment KL carries ||mu_teacher - mu_student||^2
        # in its numerator and diverges (measured: align 0.08 -> 4.5e6 over 30 epochs before this was added).
        # `depth` extra residual blocks in the per-series path. Capacity in the LATENT was a dead end
        # (dz 512 < dz 256 by 0.0057), but the per-series encoder has only ever been one linear + GELU.
        self.body = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.extra = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
                                                 nn.Linear(d, d)) for _ in range(depth))
        self.mu = nn.Linear(d, dz)
        self.logvar = nn.Linear(d, dz)

    def forward(self, x: torch.Tensor, slot: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.inp(x)                                                    # (N, K, d)
        h = (h * self.attn(h).softmax(1)).sum(1) + self.slot_emb[slot]     # (N, d)
        h = self.body(h)
        for blk in self.extra:
            h = h + blk(h)
        # The log-variance is bounded: an unbounded expert can veto every other one (a product of experts gives
        # the sharpest expert the casting vote), which is the documented PoE failure mode.
        # Bound the expert precision HARD. Unbounded, a product of experts lets the sharpest expert veto the
        # rest, and the KL to the prior explodes (measured: 7,635 nats over 128 dims at clamp -6, which collapsed
        # the posterior mean to zero and drove the probe to chance, 0.477 vs 0.654 for a plain mean pool).
        return h, self.mu(h), self.logvar(h).clamp(-2.0, 2.0)


class SubsetLatent(nn.Module):
    def __init__(self, feat_dim: int = 768, d: int = 384, dz: int = 128, n_slot: int = 6,
                 text_dim: int = 0, depth: int = 0) -> None:
        super().__init__()
        self.dz = dz
        self.expert = SeriesExpert(feat_dim, d, dz, n_slot, depth)
        self.recon = nn.Sequential(nn.Linear(dz, d), nn.GELU(), nn.Linear(d, feat_dim))
        self.slot_q = nn.Parameter(torch.randn(n_slot, feat_dim) * 0.02)   # which series to reconstruct
        # REPORT HEAD (user's idea, 2026-09-20). The radiologist's report is the one thing that does NOT change
        # when a series is dropped, so it is the natural target for a representation shared across subsets --
        # and, unlike pixels, it is pure semantics, so it pulls the latent toward findings rather than texture.
        # Target is the LANGUAGE-RESIDUALISED embedding: images predict report language at 0.854 accuracy, so a
        # raw embedding lets the encoder score by identifying the site or scanner instead of reading the knee.
        self.txt = nn.Sequential(nn.Linear(dz, d), nn.GELU(), nn.Linear(d, text_dim)) if text_dim else None

    def experts(self, feats: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """feats (B, S, K, F) -> summaries (B,S,d), mu (B,S,dz), logvar (B,S,dz) for every slot."""
        b, s, k, f = feats.shape
        slot = torch.arange(s, device=feats.device).repeat(b)
        h, mu, lv = self.expert(feats.reshape(b * s, k, f), slot)
        return h.view(b, s, -1), mu.view(b, s, -1), lv.view(b, s, -1)

    def poe(self, mu: torch.Tensor, lv: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Product of the present experts and a unit prior expert -> (mu, logvar) of q(z|S)."""
        T = torch.exp(-lv) * mask.unsqueeze(-1)                 # absent experts contribute precision 0
        Tsum = T.sum(1) + 1.0                                   # + prior expert N(0, I)
        mu_j = (T * mu).sum(1) / Tsum
        return mu_j, -torch.log(Tsum)

    def forward(self, feats, mask):
        h, mu, lv = self.experts(feats)
        mj, lj = self.poe(mu, lv, mask)
        return h, mj, lj


def kl_gauss(mu_p, lv_p, mu_q, lv_q):
    """KL( N(mu_p, e^lv_p) || N(mu_q, e^lv_q) ), summed over dims, mean over batch."""
    return (0.5 * (lv_q - lv_p + (lv_p - lv_q).exp() + (mu_p - mu_q) ** 2 / lv_q.exp() - 1.0)).sum(-1).mean()


def losses_det(model: SubsetLatent, feats, mask, sub_mask, gamma: float, text=None, text_lambda: float = 0.0,
               win_k: int = 0, win_lambda: float = 0.0, no_subset: bool = False):
    """DETERMINISTIC rung: no variance anywhere. Prove the latent is worth having before adding a posterior.

    The variational version failed for a structural reason, not a tuning one: under a product of experts the
    precision is the SUM over present experts, so the full set is necessarily sharper than any subset, while the
    alignment asked the subset to MATCH that precision. The term grew 3.7 -> 72 over 40 epochs, fighting the
    fusion rule. Here the latent is a direction: subsets are aligned to the full set by cosine, which cannot ask
    for a precision a subset cannot have.
    """
    h, mu, _ = model.experts(feats)
    zf = _mean_pool(mu, mask)
    zs = _mean_pool(mu, sub_mask)
    zf_n = F.normalize(zf, dim=-1)
    zs_n = F.normalize(zs, dim=-1)
    align = (1.0 - (zs_n * zf_n.detach()).sum(-1)).mean()
    # Same held-out-series reconstruction as the variational rung, from the SUBSET's latent, against the frozen
    # bank features. This is what forces the latent to carry content rather than agree about nothing.
    pred = model.recon(zs).unsqueeze(1) + model.slot_q.unsqueeze(0)
    w = mask.unsqueeze(-1)
    tgt = F.layer_norm(feats.mean(2), (feats.shape[-1],))
    rec = (((pred - tgt) ** 2) * w).sum() / w.sum().clamp_min(1.0) / tgt.shape[-1]
    terms = {"align": (align, 1.0), "recon": (rec, gamma)}
    if no_subset:
        # Ablation: keep ONLY the report target. The earlier ablation put align+recon at +0.0061 combined
        # against the report's +0.0636, so this asks whether they earn their place at all.
        terms = {}
    if win_k:
        # WINDOW DISTILLATION. The latent's strength is bought with input width -- 16 windows/series scores
        # 0.8535 but costs 5.7 h of the 9 h cap, 6 windows costs 2.1 h and scores 0.8091. Same trick that worked
        # across series, applied to the window axis: a student that sees only the first `win_k` windows is pulled
        # toward the full-width latent, which is detached. If it holds, the cheap model inherits the expensive
        # one's accuracy and the member becomes affordable to blend.
        # SPREAD, not the first win_k. The bank's windows are triplet centres along the series, so the first k
        # cover only its opening k/K. Measured: spread 6 scores 0.8505 vs clustered 6 at 0.8276 (+0.0229), i.e.
        # nearly all of the apparent "cost of going cheap" was this subsampling choice, not width.
        ki = torch.linspace(0, feats.shape[2] - 1, win_k, device=feats.device).round().long()
        _, mu_k, _ = model.experts(feats[:, :, ki])
        zk = F.normalize(_mean_pool(mu_k, mask), dim=-1)
        terms["win"] = ((1.0 - (zk * zf_n.detach()).sum(-1)).mean(), win_lambda)
    if model.txt is not None and text is not None:
        # BOTH latents must predict the report: the full set because that is the anchor, the subset because that
        # is the invariance we actually want. Cosine, because the target is unit-norm.
        tf = F.normalize(model.txt(zf), dim=-1)
        ts = F.normalize(model.txt(zs), dim=-1)
        terms["text"] = ((2.0 - (tf * text).sum(-1) - (ts * text).sum(-1)).mean() * 0.5, text_lambda)
    # Variance across the batch, per dimension: a collapse alarm, logged not optimised.
    with torch.no_grad():
        std = zf_n.std(0).mean()
    return terms, float(std)


def _mean_pool(x, mask):
    w = mask.unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp_min(1e-6)


def losses(model: SubsetLatent, feats, mask, sub_mask, beta: float, gamma: float):
    """Self-supervised only: no labels anywhere."""
    h, mu, lv = model.experts(feats)
    mu_f, lv_f = model.poe(mu, lv, mask)                       # teacher: every present series
    mu_s, lv_s = model.poe(mu, lv, sub_mask)                   # student: a random strict subset
    # Align the CENTRES, not the widths. A full KL also asks the subset posterior to match the teacher's
    # PRECISION -- which a product of experts makes impossible by construction, since precision is the sum over
    # present experts and the subset has fewer. Measured: that term grew 3.7 -> 72 over 40 epochs, fighting the
    # fusion rule instead of teaching anything. Mahalanobis on the mean under the teacher's (detached) variance
    # keeps the intended contract: same location, wider posterior when fewer series are shown.
    align = (((mu_s - mu_f.detach()) ** 2) / lv_f.detach().exp()).mean()
    # Per-dimension, so beta does not silently scale with dz.
    prior = kl_gauss(mu_f, lv_f, torch.zeros_like(mu_f), torch.zeros_like(lv_f)) / mu_f.shape[-1]
    # Reconstruct every present series' RAW feature summary from the SUBSET's latent, including the withheld
    # ones. The target MUST be the frozen bank features, not the model's own learned summary: with a learnable
    # target the pair collapses -- measured 2026-09-20, reconstruction fell to 0.0048 while the probe on the
    # latent read 0.4822, i.e. chance, against 0.7838 for the raw features it was built from.
    z = mu_s + torch.randn_like(mu_s) * (0.5 * lv_s).exp()
    pred = model.recon(z).unsqueeze(1) + model.slot_q.unsqueeze(0)          # (B, S, F)
    w = mask.unsqueeze(-1)
    tgt = F.layer_norm(feats.mean(2), (feats.shape[-1],))                   # (B, S, F), frozen and informative
    rec = (((pred - tgt) ** 2) * w).sum() / w.sum().clamp_min(1.0) / tgt.shape[-1]
    return {"align": (align, 1.0), "prior": (prior, beta), "recon": (rec, gamma)}


def random_subset(mask: torch.Tensor, keep_p: float) -> torch.Tensor:
    """Strict random subset: >=1 series kept, and >=1 dropped whenever the study has two or more."""
    keep = (torch.rand_like(mask) < keep_p) * mask
    n, nk = mask.sum(1), keep.sum(1)
    fix = (nk == 0) | ((nk == n) & (n >= 2))
    for i in torch.nonzero(fix).flatten().tolist():
        p = torch.nonzero(mask[i]).flatten()
        p = p[torch.randperm(len(p), device=mask.device)]
        keep[i] = 0.0
        keep[i, p[: max(1, len(p) - 1)]] = 1.0
    return keep
