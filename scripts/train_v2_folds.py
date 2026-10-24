"""Train the Modification 2 redesign — shared 3-channel encoder, triplet pooling, metadata.

Held identical to every other arm so the numbers are comparable: frozen report-hash folds,
report_labels_v2 targets with the gold/confidence weighting, seed 2026, 60 epochs,
val-every-epoch with the val-optimal checkpoint, fp32 evaluation, the same 24-slice cache.

What differs is only the model and how slices reach it. See src/dualstage/v2model.py.

Usage:
  uv run python scripts/train_v2_folds.py --backbone efficientnet_b3 --meta 1 --out models/v2-...
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))          # lq_common, for the resume backfill
import thread_guard  # noqa: F401
# Allocator layout only (numerics unchanged), set before torch touches CUDA. dama (CoAtNet-2 @384) OOM'd in backward
# with 8.25 GiB reserved-but-unallocated, i.e. fragmentation; an explicit env setting still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import monitor_hook  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage import cache_memmap, config as dcfg
from dualstage.data import drop_slots, load_targets
from dualstage.lora import DEFAULT_TARGETS
from dualstage.v2data import load_triplets, normalise_meta
from dualstage.v2model import SliceCombiner, StudyNetV2
from dualstage.robust_losses import asl_loss, elr_term, gce_loss
from dualstage.sam import sam_perturb, sam_restore
from rsna_baseline import config
from rsna_baseline.config import TARGETS
from rsna_baseline.env import log
from rsna_baseline.train.augment import augment as affine_augment
import importlib as _importlib
# NOT `import rsna_baseline.train.augment as _augmod`: the package re-exports the FUNCTION `augment`, so that
# form binds the function and every setattr would silently miss the module globals the warp actually reads.
_augmod = _importlib.import_module("rsna_baseline.train.augment")   # module globals AUG_* overridable per run
_rbcfg = _importlib.import_module("rsna_baseline.config")           # coarse_dropout reads AUG_ERASE_P here


def mixup_bag(imgs, y, w, present, alpha: float, rng):
    """Convex-combine two studies' pixels AND their targets. -> (imgs_float, y, w).

    Every augmentation this project has tried is geometric or occlusion: affine jitter, slice
    jitter, coarse dropout, slot dropout. All of them perturb the INPUT and leave the label
    alone. Mixup is a different mechanism - it regularises the decision boundary by asking for
    a calibrated response to an input that lies between two studies - which is why it is worth
    trying even though "more augmentation strength" was measured flat (coarse dropout p=0.25,
    -0.0007, 2/5 folds, and it did not move the val optimum, which is what a regulariser that
    bites does).

    With 12 independent BCE targets, mixup is well defined per target: mix the labels with the
    same lambda as the pixels. The per-target weights are mixed too, because a study that is
    gold-annotated (w=3.0) blended with a report-derived one (w~0.25-1.0) should carry an
    intermediate confidence, not the first study's.

    The presence mask is taken from the FIRST study, not the union. Slot presence is structural
    - which sequences were acquired - and a union would invent bags whose slots hold a faded
    copy of another knee's anatomy at a slot this study never had. Where the first study is
    absent the slot is masked out downstream and its mixed pixels are discarded.
    """
    if alpha <= 0:
        return imgs.float(), y, w
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)          # keep the first study dominant; the pair is symmetric
    idx = torch.randperm(imgs.shape[0], device=imgs.device)
    x = imgs.float()

    # Mix ONLY where BOTH studies have the sequence. Studies carry 4.57 of 6 slots on average
    # and only 82% of A's present slots are also present in a random partner, so mixing
    # unconditionally makes the partner contribute ZEROS on ~18% of slots: the result is
    # lam*A, a darkening of up to 50% handed to the model as a normal slot. That is brightness
    # corruption, not mixup, and it lands on one slot in five of every mixed batch.
    both = (present & present[idx])                            # (B, S)
    m = both.view(*both.shape, 1, 1, 1, 1).to(x.dtype)          # broadcast over K, C, H, W
    x = x * (1.0 - m) + m * (lam * x + (1.0 - lam) * x[idx])

    # The label must be mixed by how much of A's VISIBLE evidence was actually replaced, not by
    # the nominal lam. If the partner only overlaps on half of A's slots, only half of A's
    # evidence moved, and asking for a full (1-lam) shift in the target is asking the model to
    # predict a finding whose pixels are not in the input.
    n_a = present.sum(1).clamp_min(1).to(x.dtype)
    frac = both.sum(1).to(x.dtype) / n_a                        # (B,)
    lam_eff = (1.0 - (1.0 - lam) * frac).unsqueeze(1)           # (B, 1)
    return x, lam_eff * y + (1.0 - lam_eff) * y[idx], lam_eff * w + (1.0 - lam_eff) * w[idx]
from rsna_baseline.train.metrics import macro_auc

PROJECT = Path(__file__).parent.parent
_RNG = np.random.default_rng(2026)


def _ints(spec: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(spec).split(",") if x.strip() != "")


def xview_config(args):
    """-> `dualstage.xview.XviewConfig`, or None when every --xv-* arm flag is off (then nothing xview runs).

    Imported lazily so a flags-off run does not even import the module. Combinations the xview code is not wired
    for are refused loudly rather than silently mis-geometried (mirroring / elastic / cutmix / mixup move pixels or
    mix studies, so per-token coordinates would be wrong).
    """
    from dualstage.xview import XviewConfig
    cfg = XviewConfig(
        window_mil=bool(args.window_mil), tamandua_on=args.xv_tamandua > 0, tamandua=float(args.xv_tamandua),
        tamandua_shift_mm=float(args.xv_tamandua_shift_mm), tamandua_radius_mm=float(args.xv_tamandua_radius_mm),
        aux_head_on=args.xv_aux_head > 0, aux_head=float(args.xv_aux_head), kiang=bool(args.xv_kiang),
        jerboa=bool(args.xv_jerboa), geometry=args.xv_geometry, res_init=float(args.xv_res_init), lr=float(args.xv_lr),
        kiang_radius_mm=float(args.xv_kiang_radius_mm), kiang_k=int(args.xv_kiang_k),
        hellbender=bool(args.xv_hellbender), hb_anchors=int(args.xv_hb_anchors), hb_topk=int(args.xv_hb_topk),
        hb_stride=int(args.xv_hb_stride), lq=str(args.xv_lq), lq_join=str(args.xv_lq_join), lq_d=int(args.xv_lq_d),
        lq_heads=int(args.xv_lq_heads), lq_sigma_focal_mm=float(args.xv_lq_sigma_focal_mm),
        lq_sigma_diffuse_mm=float(args.xv_lq_sigma_diffuse_mm), lq_anchor_init=str(args.xv_lq_anchor_init),
        lq_anchor_spread_mm=float(args.xv_lq_anchor_spread_mm), lq2=str(args.xv_lq2),
        kowari_on=args.xv_kowari > 0, kowari=float(args.xv_kowari),
        ringtail_on=args.xv_ringtail > 0, ringtail=float(args.xv_ringtail), anchor_mu=float(args.xv_anchor_mu),
        ema=float(args.xv_ema), seed=int(args.seed))
    if not cfg.any:
        if args.xv_geometry != "own" or args.xv_tamandua_shift_mm > 0:
            raise SystemExit("--xv-geometry / --xv-tamandua-shift-mm given without an xview arm")
        return None
    try:
        cfg.validate()
    except ValueError as exc:
        raise SystemExit(f"xview: {exc}")
    bad = [name for name, on in (
        # LoRA is allowed for the plain QUERY rows only (AnyMC3D arm `ratel`, 2026-10-04). Checked: with no teacher,
        # no frozen tail and no anchor term, `first` (the first trainable block) is read by nothing; LoRA only
        # rewrites Linear layers inside the encoder blocks and the queries read the encoder's output tokens; the
        # deploy path (infer_v2.build_member) re-applies the adapters from the checkpoint's "lora" block.
        ("--lora-r", int(args.lora_r) > 0 and not (cfg.lq and not cfg.needs_teacher and not cfg.needs_anchor
                                                   and not cfg.needs_tokens)),
        ("--fusion", bool(args.fusion)), ("--dpt", bool(args.dpt)),
        ("--spatial-pool", bool(args.spatial_pool)), ("--multi-cls", bool(args.multi_cls)),
        ("--label-q", args.label_q > 0), ("--slot-attn", args.slot_attn > 0),
        ("--window-depth", args.window_depth not in ("", "none")),
        ("--window-zsmooth", args.window_zsmooth not in ("", "none")),
        # --mirror-p is allowed for the slot-cache QUERY rows (2026-10-11): they read only xyz / ok, which
        # `xview.mirror_token_geometry` mirrors together with the pixels. Every other xview consumer stays refused.
        ("--mirror-p", args.mirror_p > 0 and not (cfg.lq and not args.series_set)),
        ("--elastic-p", args.elastic_p > 0), ("--cutmix-p", args.cutmix_p > 0), ("--mixup-alpha", args.mixup_alpha > 0),
        ("--text-emb", args.text_emb is not None),
        # `--full-data` is allowed for the QUERY rows only. Verified 2026-09-18: in full-data mode `va` stays as
        # fold k's studies and is explicitly an in-sample monitor, the best-epoch selection branch is skipped, and
        # the shipped weights come from the SWA window -- so nothing the query arm does depends on a holdout, and
        # its geometry is per batch either way. The training-only arms (tamandua / kowari / ringtail, with their
        # EMA teachers and frozen tails) have NOT been checked under full-data and stay refused.
        ("--full-data", bool(args.full_data) and not cfg.lq),
        # kouprey 2b phase A: training ONLY the second (ROI-grid) query head on a frozen warm-started model is safe --
        # no teacher / frozen tail involved; every other --train-only + xview combination stays refused.
        ("--train-only", bool(args.train_only) and not (cfg.lq2 and args.train_only.strip() == "xv_lq2."))) if on]
    if bad:
        raise SystemExit(f"xview arms are not wired together with {bad}")
    if cfg.needs_anchor and args.unfreeze_last <= 0:
        raise SystemExit("the kowari / ringtail anchor needs --unfreeze-last > 0 (frozen blocks feed the frozen tail)")
    return cfg


def xview_model_kwargs(args) -> dict:
    """StudyNetV2 kwargs for the xview arm, {} when off (the constructor call is then exactly as before)."""
    cfg = getattr(args, "xview_cfg", None)
    if cfg is None:
        return {}
    return dict(xview_tokens=True, xv_kiang=cfg.kiang, xv_jerboa=cfg.jerboa, xv_hellbender=cfg.hellbender,
                xv_res_init=cfg.res_init, xv_rope_min_mm=cfg.rope_min_mm, xv_rope_max_mm=cfg.rope_max_mm,
                xv_hb_anchors=cfg.hb_anchors, xv_hb_topk=cfg.hb_topk, xv_seed=cfg.seed,
                xv_lq=cfg.lq, xv_lq_join=cfg.lq_join, xv_lq_d=cfg.lq_d, xv_lq_heads=cfg.lq_heads,
                xv_lq_sigma_focal_mm=cfg.lq_sigma_focal_mm, xv_lq_sigma_diffuse_mm=cfg.lq_sigma_diffuse_mm,
                xv_lq_anchor_init=cfg.lq_anchor_init, xv_lq_anchor_spread_mm=cfg.lq_anchor_spread_mm,
                xv_lq2=cfg.lq2)


def vit_adapter_config(args) -> dict | None:
    """--vit-adapter -> the StudyNetV2 `vit_adapter` dict (None when off). Validated against the model at build."""
    if not int(args.vit_adapter):
        return None
    xcfg = getattr(args, "xview_cfg", None)
    bad = [n for n, on in (("--backbone cnn:/radio:", args.backbone.startswith(("cnn:", "radio:"))),
                           ("--backbone2/--fusion", bool(args.backbone2)),
                           ("an xview anchor term (kowari/ringtail: the frozen tail would skip the injectors)",
                            xcfg is not None and xcfg.needs_anchor),
                           ("--xv-kiang/--xv-jerboa", xcfg is not None and (xcfg.kiang or xcfg.jerboa))) if on]
    if bad:
        raise SystemExit(f"--vit-adapter is not wired together with {bad}")
    return {"blocks": [int(b) for b in str(args.vit_adapter_blocks).split(",") if b.strip()],
            "dim": int(args.vit_adapter_dim)}


def validate_objective_flags(args) -> None:
    """Refuse combinations the classification-SOTA flags are not wired for (no-op at the defaults)."""
    if args.loss != "bce" and (args.ordinal or args.pos_weight):
        raise SystemExit("--loss replaces the main BCE; it is not wired with --ordinal / --pos-weight")
    for nm_, v_ in (("--aucm-bce-mix", args.aucm_bce_mix), ("--gce-bce-mix", args.gce_bce_mix)):
        if not 0.0 <= v_ < 1.0:
            raise SystemExit(f"{nm_} must be in [0, 1), got {v_}")
    if args.loss == "gce" and not 0.0 < args.gce_q <= 1.0:
        raise SystemExit(f"--gce-q must be in (0, 1], got {args.gce_q}")
    if args.elr_lambda < 0 or args.sam_rho < 0 or args.query_mixup_alpha < 0:
        raise SystemExit("--elr-lambda / --sam-rho / --query-mixup-alpha must be >= 0")
    if args.elr_lambda > 0:
        bad = [n_ for n_, on in (("--query-mixup-alpha", args.query_mixup_alpha > 0),
                                 ("--mixup-alpha", args.mixup_alpha > 0), ("--cutmix-p", args.cutmix_p > 0),
                                 ("--mirror-p with --mirror-swap 1", args.mirror_p > 0 and bool(args.mirror_swap)),
                                 ("--ordinal", bool(args.ordinal))) if on]
        if bad:
            raise SystemExit(f"--elr-lambda keeps a per-STUDY prediction target; not wired with {bad} (they mix "
                             f"studies or swap label columns, so a prediction no longer belongs to one study's row)")
    if args.sam_rho > 0 and args.rank_lambda > 0:
        raise SystemExit("--sam-rho runs the forward twice; the ranking bank would be pushed twice per step")
    if args.query_mixup_alpha > 0:
        if not 0.0 < args.query_mixup_p <= 1.0:
            raise SystemExit(f"--query-mixup-p must be in (0, 1], got {args.query_mixup_p}")
        xc = getattr(args, "xview_cfg", None)
        bad = [n_ for n_, on in (("no --xv-lq anchor/compartment/free row", xc is None or xc.lq not in
                                  ("anchor", "compartment", "free")),
                                 ("--xv-lq-join other than add", xc is not None and xc.lq_join != "add"),
                                 ("--xv-lq2", xc is not None and bool(xc.lq2)), ("--window-mil", bool(args.window_mil)),
                                 ("--series-moments", bool(args.series_moments)), ("--label-q", args.label_q > 0),
                                 ("--dpt", bool(args.dpt)), ("--text-emb", args.text_emb is not None),
                                 ("--rank-lambda", args.rank_lambda > 0), ("--ordinal", bool(args.ordinal)),
                                 ("--series-set all", args.series_set == "all")) if on]
        if bad:
            raise SystemExit(f"--query-mixup-alpha is wired for the cls readout + one additive query row only: {bad}")


def objective_variant(args) -> dict:
    """scores_folds.json `variant` keys for the classification-SOTA flags; {} at the defaults (merges unchanged)."""
    on = (args.loss != "bce" or args.elr_lambda > 0 or args.sam_rho > 0 or args.query_mixup_alpha > 0
          or args.init_from is not None)
    if not on:
        return {}
    d = {"loss": args.loss, "lr_encoder": float(args.lr_encoder), "lr_new": float(args.lr_new),
         "factor_lora_lr": float(args.factor_lora_lr), "epochs": int(args.epochs)}
    if args.loss == "aucm":
        d.update(aucm_margin=float(args.aucm_margin), aucm_bce_mix=float(args.aucm_bce_mix),
                 aucm_ab_lr=float(args.aucm_ab_lr), aucm_alpha_lr=float(args.aucm_alpha_lr))
    elif args.loss == "gce":
        d.update(gce_q=float(args.gce_q), gce_bce_mix=float(args.gce_bce_mix))
    elif args.loss == "asl":
        d.update(asl_gneg=float(args.asl_gneg), asl_gpos=float(args.asl_gpos), asl_clip=float(args.asl_clip))
    if args.elr_lambda > 0:
        d.update(elr_lambda=float(args.elr_lambda), elr_beta=float(args.elr_beta))
    if args.sam_rho > 0:
        d.update(sam_rho=float(args.sam_rho))
    if args.query_mixup_alpha > 0:
        d.update(query_mixup_alpha=float(args.query_mixup_alpha), query_mixup_p=float(args.query_mixup_p))
    return {"objective": d}


def gate_report(model) -> dict[str, float]:
    """Every scalar that says whether the dense branch is being USED.

    `*_gate` starts at `dpt_gate_init` and must move off it for the branch to contribute at
    all; `log_tau` is the LSE pool's sharpness, which reads as how localised the evidence
    turned out to be (tau -> 0 is the mean, tau -> inf is the max).
    """
    out: dict[str, float] = {}
    for name, prm in model.named_parameters():
        if name.endswith(("gate", "log_tau")):
            out[f"g_{name.replace('.', '_')}"] = round(float(prm.detach().flatten()[0]), 5)
    return out


# Slots whose plane mirrors under a horizontal flip vs. those that mirror by reversing the
# slice ordering. Coronal and axial images of a right knee are the left-right mirror of a
# left knee's; sagittal stacks are not — their slices run medial-to-lateral in the opposite
# direction, so the ordering is reversed instead. This is exactly the rule
# `rsna_baseline.data.laterality.normalise_laterality` applies, run backwards.
_MIRROR_FLIPW = tuple(i for i, sl in enumerate(config.SLOTS) if sl[1] in ("Coronal", "Axial"))
_MIRROR_REVZ = tuple(i for i, sl in enumerate(config.SLOTS) if sl[1] == "Sagittal")
# Medial <-> lateral label pairs. Mirroring a left knee produces an anatomically valid RIGHT
# knee, so every label stays true — but the two side-defined pairs swap which one they name.
_SIDE_PAIRS = ((TARGETS.index("Medial Meniscus"), TARGETS.index("Lateral Meniscus")),
               (TARGETS.index("Medial OA"), TARGETS.index("Lateral OA")))


def intensity_bag(imgs: torch.Tensor, p: float) -> torch.Tensor:
    """MR-plausible intensity augmentation per (study, slot): contrast, brightness, gamma, noise, blur.

    Motivated by the RSNA 2024 lumbar-spine 1st place (RandomBrightnessContrast p=0.25) and the RSNA 2023
    abdominal-trauma 2nd place (color + blur augs). The existing pipeline has only a multiplicative +-10 %
    scale. Parameters are drawn once per series (slot) and shared by its triplets and slices, because a real
    acquisition changes contrast for the whole series, not slice by slice.

    ``imgs`` (B, S, K, 3, H, W) uint8 -> same shape/dtype. With probability ``p`` a series gets contrast
    x U(0.8, 1.2) about its mean, brightness + U(-0.08, 0.08), gamma U(0.8, 1.25); of those, 30 % also get
    Gaussian noise (sigma U(0, 0.02)) and 20 % a 3x3 Gaussian blur. Absent slots are zeros and are masked
    downstream, so touching them is harmless.
    """
    import torch.nn.functional as F
    B, S, K, C, H, W = imgs.shape
    dev = imgs.device
    x = imgs.float() / 255.0
    def u(lo, hi):
        return torch.empty(B, S, 1, 1, 1, 1, device=dev).uniform_(lo, hi)
    on = (torch.rand(B, S, 1, 1, 1, 1, device=dev) < p).float()
    mean = x.mean(dim=(2, 3, 4, 5), keepdim=True)
    z = ((x - mean) * u(0.8, 1.2) + mean + u(-0.08, 0.08)).clamp(0, 1) ** u(0.8, 1.25)
    noisy = (torch.rand(B, S, 1, 1, 1, 1, device=dev) < 0.3).float()
    z = z + noisy * torch.randn_like(z) * u(0.0, 0.02)
    blur = torch.rand(B, S, device=dev) < 0.2
    if bool(blur.any()):
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k2 = (k[:, None] * k[None, :]); k2 = (k2 / k2.sum()).view(1, 1, 3, 3)
        part = z[blur]                                               # (n, K, C, H, W)
        n = part.shape[0]
        flat = F.conv2d(F.pad(part.reshape(-1, 1, H, W), (1, 1, 1, 1), mode="replicate"), k2)
        z[blur] = flat.reshape(n, K, C, H, W)
    out = on * z + (1.0 - on) * x
    return (out.clamp(0, 1) * 255.0).round().to(imgs.dtype)


def paper_intensity_bag(imgs: torch.Tensor) -> torch.Tensor:
    """AnyMC3D's nnU-Net intensity augmentation (arXiv 2512.12887, App. A3), per (study, slot).

    Each op is drawn once per series and shared by all its triplets and slices, as the paper applies it to the 3D
    volume. Independent probabilities, in nnU-Net order: Gaussian noise p 0.25 (sigma U(0, 0.1) x the series std:
    batchgenerators' `noise_variance` is used as the normal's std on z-scored data); Gaussian blur p 0.2 (sigma U(0.5, 1.0) px); brightness
    x U(0.75, 1.25) p 0.15; contrast x U(0.75, 1.25) about the mean, clipped to the series range, p 0.15;
    low-resolution simulation p 0.2 (nearest downsample by U(0.5, 1), bilinear back up); gamma U(0.7, 1.5) on the
    min-max-rescaled series with inversion p 0.1, then without inversion p 0.3.
    ``imgs`` (B, S, K, 3, H, W) uint8 -> same shape/dtype. Absent slots are zeros and are masked downstream.
    """
    import torch.nn.functional as F
    B, S, K, C, H, W = imgs.shape
    dev = imgs.device
    x = imgs.float() / 255.0
    sh = (B, S, 1, 1, 1, 1)

    def on(p: float) -> torch.Tensor:
        return (torch.rand(sh, device=dev) < p).float()

    def u(lo: float, hi: float) -> torch.Tensor:
        return torch.empty(sh, device=dev).uniform_(lo, hi)

    dims = (2, 3, 4, 5)
    std = x.std(dim=dims, keepdim=True)
    x = x + on(0.25) * torch.randn_like(x) * u(0.0, 0.1) * std      # batchgenerators draws the STD from (0, 0.1)
    blur = (torch.rand(B, S, device=dev) < 0.2)
    if bool(blur.any()):
        part = x[blur]                                               # (n, K, C, H, W)
        n = part.shape[0]
        sig = torch.empty(n, device=dev).uniform_(0.5, 1.0)
        r = torch.arange(-2, 3, device=dev, dtype=torch.float32)
        k1 = torch.exp(-(r[None, :] ** 2) / (2 * sig[:, None] ** 2))
        k1 = k1 / k1.sum(1, keepdim=True)                            # (n, 5), one kernel per series
        flat = part.reshape(n, K * C, H, W).transpose(0, 1)          # (K*C, n, H, W): series as channels
        flat = F.conv2d(F.pad(flat, (2, 2, 0, 0), mode="replicate"), k1.view(n, 1, 1, 5), groups=n)
        flat = F.conv2d(F.pad(flat, (0, 0, 2, 2), mode="replicate"), k1.view(n, 1, 5, 1), groups=n)
        x[blur] = flat.transpose(0, 1).reshape(n, K, C, H, W)
    x = x * (1.0 + on(0.15) * (u(0.75, 1.25) - 1.0))
    lo, hi = x.amin(dim=dims, keepdim=True), x.amax(dim=dims, keepdim=True)
    mean = x.mean(dim=dims, keepdim=True)
    c_on = on(0.15)
    x = c_on * ((x - mean) * u(0.75, 1.25) + mean).clamp(lo, hi) + (1.0 - c_on) * x
    lowres = (torch.rand(B, S, device=dev) < 0.2)
    for i in torch.nonzero(lowres, as_tuple=False).tolist():
        f = float(torch.empty(1).uniform_(0.5, 1.0))
        v = x[i[0], i[1]]                                            # (K, C, H, W)
        small = F.interpolate(v, size=(max(1, int(H * f)), max(1, int(W * f))), mode="nearest")
        x[i[0], i[1]] = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)
    for p_g, invert in ((0.1, True), (0.3, False)):
        g_on = on(p_g)
        lo, hi = x.amin(dim=dims, keepdim=True), x.amax(dim=dims, keepdim=True)
        rng = (hi - lo).clamp_min(1e-6)
        z = ((x - lo) / rng).clamp(0, 1)
        z = 1.0 - (1.0 - z) ** u(0.7, 1.5) if invert else z ** u(0.7, 1.5)
        x = g_on * (z * rng + lo) + (1.0 - g_on) * x
    return (x.clamp(0, 1) * 255.0).round().to(imgs.dtype)


def elastic_bag(imgs: torch.Tensor, p: float, alpha: float = 0.03, grid: int = 4) -> torch.Tensor:
    """Smooth elastic / grid distortion per (study, slot), shared by every triplet and slice of the series.

    Motivated by elastic / distortion / perspective augmentations in RSNA top solutions: 2024 lumbar 3rd
    (Distortion), 2025 aneurysm 6th (ElasticTransform p=0.25-0.5), 2023 abdominal 1st (Perspective) and 2nd
    (ElasticTransform). A coarse grid x grid displacement field ~ N(0, alpha) in normalised coordinates is
    upsampled bicubically, so the warp is smooth; the same field is applied to the whole series so adjacent
    slices stay registered. ``imgs`` (B, S, K, 3, H, W) uint8 -> same.
    """
    import torch.nn.functional as F
    B, S, K, C, H, W = imgs.shape
    dev = imgs.device
    on = torch.rand(B, S, device=dev) < p
    if not bool(on.any()):
        return imgs
    part = imgs[on]                                                    # (n, K, C, H, W)
    n = part.shape[0]
    disp = F.interpolate(torch.randn(n, 2, grid, grid, device=dev) * alpha, size=(H, W),
                         mode="bicubic", align_corners=True)           # (n, 2, H, W)
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                            indexing="ij")
    field = torch.stack([gx, gy], dim=-1).unsqueeze(0) + disp.permute(0, 2, 3, 1)
    warped = F.grid_sample(part.reshape(n, K * C, H, W).float(), field, mode="bilinear",
                           padding_mode="border", align_corners=True)
    out = imgs.clone()
    out[on] = warped.reshape(n, K, C, H, W).round().clamp(0, 255).to(imgs.dtype)
    return out


def cutmix_bag(imgs, y, w, present, p: float, rng):
    """CutMix for multi-series bags. -> (imgs, y, w).

    Motivated by the RSNA 2023 abdominal-trauma 2nd place (cutmix p=0.5 on 2D, p=1.0 on crop models). With
    probability ``p`` per batch, each study A gets a box (area U(0.2, 0.6), aspect 1/2..2) pasted from a random
    partner B, at the SAME coordinates in every slice and triplet of every slot both studies have (a box that
    moved between slices would be anatomy no knee has). Labels and weights are mixed by the fraction of A's
    visible evidence replaced: box area x shared-slot fraction, the same accounting as `mixup_bag`.

    Caveat stated up front: for a MIL readout (top-k windows -> max over series) area-proportional labels are
    an approximation — a finding either lies in the pasted box or not. This arm measures whether the
    approximation still regularises usefully, as it did for the 2D models it comes from.
    """
    if p <= 0 or rng.random() >= p:
        return imgs, y, w
    B, S, K, C, H, W = imgs.shape
    dev = imgs.device
    idx = torch.randperm(B, device=dev)
    area = torch.empty(B, device=dev).uniform_(0.2, 0.6)
    ratio = torch.exp(torch.empty(B, device=dev).uniform_(float(np.log(0.5)), float(np.log(2.0))))
    bh = (torch.sqrt(area / ratio) * H).clamp(1, H).long()
    bw = (torch.sqrt(area * ratio) * W).clamp(1, W).long()
    y0 = (torch.rand(B, device=dev) * (H - bh + 1).float()).long()
    x0 = (torch.rand(B, device=dev) * (W - bw + 1).float()).long()
    rows = torch.arange(H, device=dev).view(1, H, 1)
    cols = torch.arange(W, device=dev).view(1, 1, W)
    box = ((rows >= y0.view(B, 1, 1)) & (rows < (y0 + bh).view(B, 1, 1))
           & (cols >= x0.view(B, 1, 1)) & (cols < (x0 + bw).view(B, 1, 1)))          # (B, H, W)
    both = present & present[idx]                                                    # (B, S)
    mask = box.view(B, 1, 1, 1, H, W) & both.view(B, S, 1, 1, 1, 1)
    out = torch.where(mask, imgs[idx], imgs)
    real_area = (bh * bw).float() / float(H * W)
    frac = real_area * both.sum(1).float() / present.sum(1).clamp_min(1).float()      # (B,)
    lam = (1.0 - frac).unsqueeze(1).to(y.dtype)
    return out, lam * y + (1.0 - lam) * y[idx], lam * w + (1.0 - lam) * w[idx]


def mirror_imgs(imgs: torch.Tensor) -> torch.Tensor:
    """Every study of a (B, S, K, 3, H, W) bag mirrored to the opposite knee (new tensor; labels untouched).

    The anatomical mirror of the 0.949 public notebook (discussion 746792, `_mirror_tri`): coronal/axial flip the
    width, sagittal reverses the slice ordering (triplet order AND the 3 channels). Pixels only: the query (xview)
    arms pair it with `xview.mirror_token_geometry` so the per-token coordinates follow."""
    imgs = imgs.clone()
    if _MIRROR_FLIPW:
        f = list(_MIRROR_FLIPW)
        imgs[:, f] = torch.flip(imgs[:, f], dims=[-1])
    if _MIRROR_REVZ:
        r = list(_MIRROR_REVZ)
        imgs[:, r] = torch.flip(imgs[:, r], dims=[2, 3])
    return imgs


def mirror_bag(imgs, y, w, p_mirror: float, rng, swap: bool = True, return_sel: bool = False):
    """Mirror a random subset of the batch to the opposite knee, swapping the side labels.

    The cache normalises every study onto a left-knee convention, which means medial is
    ALWAYS on the same side of every image. That hands the model a positional shortcut for
    the four side-defined labels, and the OOF says it takes it: medial meniscus scores 0.9002
    against lateral 0.8338, medial OA 0.8730 against lateral 0.8153, while the two members of
    each pair are predicted at roughly twice the correlation the labels actually have.
    Mirroring half the batch destroys the shortcut without inventing any unreal anatomy — the
    result is precisely what a right knee looks like before normalisation.

    MCL and Baker's keep their labels rather than being masked. Both are genuinely
    medial-sided structures, so after mirroring they appear on the opposite side of the image
    while still being the same structure — which is the situation an un-normalised right knee
    presents, and reading them then requires the anatomy rather than the position. That is
    the intended lesson and also the main risk of this arm.

    ``swap=False`` (`uakari`, 2026-10-10): keep EVERY label. A mirrored left knee is a real right knee whose medial
    meniscus is still medial, so the swap above ties the label to the image side and leaves the positional shortcut
    intact; the 0.949 notebook's mirror swaps nothing.

    ``return_sel`` (xview query arms): also return the (B,) numpy bool of mirrored studies, for the geometry. Same RNG
    draws either way.
    """
    if p_mirror <= 0:
        return (imgs, y, w, np.zeros(imgs.shape[0], bool)) if return_sel else (imgs, y, w)
    n = imgs.shape[0]
    sel = torch.from_numpy(rng.random(n) < p_mirror).to(imgs.device)
    if not bool(sel.any()):
        return (imgs, y, w, sel.cpu().numpy()) if return_sel else (imgs, y, w)
    if return_sel:
        return (*mirror_bag_apply(imgs, y, w, sel, swap), sel.cpu().numpy())
    return mirror_bag_apply(imgs, y, w, sel, swap)


def mirror_bag_apply(imgs, y, w, sel: torch.Tensor, swap: bool):
    """The pixel / label half of `mirror_bag` for a non-empty (B,) bool selection."""
    imgs = imgs.clone()
    idx = sel.nonzero(as_tuple=True)[0]
    if _MIRROR_FLIPW:
        f = list(_MIRROR_FLIPW)
        imgs[idx[:, None], f] = torch.flip(imgs[idx[:, None], f], dims=[-1])
    if _MIRROR_REVZ:
        r = list(_MIRROR_REVZ)
        # Reverse the full slice ordering: triplet order (dim k) AND the 3 slices inside
        # each triplet (dim c). Reversing only one of the two would scramble depth rather
        # than mirror it.
        imgs[idx[:, None], r] = torch.flip(imgs[idx[:, None], r], dims=[2, 3])
    if not swap:
        return imgs, y, w
    y, w = y.clone(), w.clone()
    for a, b in _SIDE_PAIRS:
        y[idx, a], y[idx, b] = y[idx, b].clone(), y[idx, a].clone()
        w[idx, a], w[idx, b] = w[idx, b].clone(), w[idx, a].clone()
    return imgs, y, w


def subset_mask(m: torch.Tensor, keep_p: float) -> torch.Tensor:
    """Random strict subset of each study's present series: each kept w.p. keep_p, at least one kept, and at least
    one dropped whenever the study has two or more (otherwise the student sees the teacher's input and the term
    only teaches self-agreement)."""
    keep = (torch.rand(m.shape, device=m.device) < keep_p) & m
    n_pres, n_keep = m.sum(1), keep.sum(1)
    for i in torch.nonzero((n_keep == 0) | ((n_keep == n_pres) & (n_pres >= 2))).flatten().tolist():
        p = torch.nonzero(m[i]).flatten()
        perm = p[torch.randperm(len(p), device=m.device)]
        keep[i] = False
        keep[i, perm[: max(1, len(p) - 1) if len(p) >= 2 else 1]] = True
        if int(n_pres[i]) >= 2 and int(n_keep[i]) == 0:
            keep[i] = False; keep[i, perm[0]] = True
    return keep


MONO_SLICE = False   # --mono-slice: set once in main()


def mono_slice(imgs: torch.Tensor) -> torch.Tensor:
    """--mono-slice (user, 2026-10-05): the 3 channels carry the CENTRE slice k three times instead of the (k-1, k,
    k+1) triplet, the paper-style single-slice input. ``imgs`` (B, S, K, 3, H, W); identity when the flag is off.
    The triplet centres (and so all per-token geometry) are unchanged: only the neighbour channels are replaced."""
    if not MONO_SLICE:
        return imgs
    return imgs[:, :, :, 1:2].expand(-1, -1, -1, 3, -1, -1).contiguous()


SERIES = None       # --series-set: dualstage.series_data.SeriesStudyTables, set once in main(); None = slot cache


def batch_arrays(C, ND, META, M, sel, train: bool):
    """-> (C_, ND_, sel_, m (B,S), meta (B,S,F), tags (B,S,2) | None, cols (B,S) | None) for one batch.

    Slot cache (no --series-set): exactly the arrays the loop always used (C, ND, sel, M[sel], META[sel]). Series
    cache: the per-batch view from `SeriesStudyTables.batch` (slots mode: same shapes and RNG use as the slot path;
    all mode: training cap drawn from `_RNG`, S trimmed to the batch's largest series count)."""
    if SERIES is None:
        return C, ND, sel, M[sel], META[sel], None, None
    sb = SERIES.batch(sel, train, _RNG if train else None)
    return sb.view, sb.nd, sb.sel_local, sb.m, sb.meta, sb.tags, sb.cols


def tag_kwargs(tg, dev) -> dict:
    """forward() kwargs for the every-series model; {} on the slot paths so their calls are unchanged."""
    return {} if tg is None else {"tags": torch.from_numpy(tg).to(dev)}


@torch.no_grad()
def predict(model, C, ND, META, M, idx, dev, batch, k_eval, xaux=None, mirror_tta: bool = False):
    """Every available triplet at eval; training subsamples. fp32 — autocast eval produced
    ~6% non-finite logits on this data.

    ``xaux`` (xview in-network arms only): builds the deterministic eval geometry (k_eval centres, no augment).
    `load_triplets` at jitter=False draws nothing from `_RNG`, with or without `centres_out`.
    """
    was = model.training
    model.eval()
    out = []
    geo_on = xaux is not None and xaux.cfg.in_model
    if mirror_tta and xaux is not None and not (geo_on and xaux.cfg.lq):
        raise SystemExit("mirror TTA: geometry mirroring is wired for the query rows only; refused for this xview arm")
    def _one(sel):
        Cb, NDb, selb, Mb, METAb, TGb, colsb = batch_arrays(C, ND, META, M, sel, train=False)
        cen = np.full((len(sel), Mb.shape[1], k_eval), -1, np.int64) if geo_on else None
        imgs = mono_slice(torch.from_numpy(load_triplets(Cb, NDb, selb, k_eval, False, _RNG, centres_out=cen,
                                                         width=getattr(model, "in_slices", 3))).to(dev))
        m = torch.from_numpy(Mb).to(dev).bool()
        mt = torch.from_numpy(METAb).to(dev)
        kw = tag_kwargs(TGb, dev)
        with torch.autocast("cuda", enabled=False):
            if geo_on:
                geo = xaux.prepare(sel, cen, None, Mb > 0.5, k_eval, train=False,
                                   **({"cols": colsb} if colsb is not None else {}))["model"]
                z = model(imgs, m, mt, xgeo=geo, **kw)
            else:
                z = model(imgs, m, mt, **kw)
            p = torch.sigmoid(z.float())
            if mirror_tta:
                # Equal mean of the plain and the anatomically mirrored view, labels unswapped (746792). Query arms:
                # the mirrored view's tokens get the mirrored geometry (same permutation as the pixels; U negated
                # unless --mirror-geom reorder, see `xview.mirror_token_geometry`).
                kwm = dict(kw)
                if geo_on:
                    kwm["xgeo"] = xaux.prepare(sel, cen, None, Mb > 0.5, k_eval, train=False,
                                               mirror=np.ones(len(sel), bool))["model"]
                p = 0.5 * (p + torch.sigmoid(model(mirror_imgs(imgs), m, mt, **kwm).float()))
        return p.cpu().numpy()

    def _split_on_oom(sel):
        # Eval is fp32 over every triplet and each study is scored independently, so halving a batch that does not fit
        # changes nothing but memory (CoAtNet-2 @384, dama, OOMs at 4 studies). A single study that still OOMs re-raises.
        try:
            return _one(sel)
        except torch.OutOfMemoryError:
            if len(sel) == 1:
                raise
            oom = True          # retry OUTSIDE the handler: the live exception pins the failed batch's tensors
        if oom:
            torch.cuda.empty_cache()
            h = len(sel) // 2
            return np.concatenate([_split_on_oom(sel[:h]), _split_on_oom(sel[h:])])

    for b in range(0, len(idx), batch):
        out.append(_split_on_oom(idx[b:b + batch]))
    model.train(was)
    p = np.concatenate(out) if out else np.zeros((0, len(TARGETS)), np.float32)
    n_bad = int((~np.isfinite(p)).sum())
    return (np.nan_to_num(p, nan=0.5) if n_bad else p), n_bad


def _final_ks(args) -> list[int]:
    """k_eval values the finished fold's best.pt is re-scored at (--final-k-eval), minus 0 and the selection k."""
    ks = [int(x) for x in str(args.final_k_eval).split(",") if x.strip()]
    return [k for k in ks if k > 0 and k != args.k_eval]


def save_fold_artifacts(args, fold, uids, va, state, pv, yv, best, best_ep):
    """Write best.pt and preds_val.csv for a fold. Called on every new best so a killed
    run still leaves the artifacts for the best epoch it reached."""
    fdir = args.out / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "fold": fold, "seed": args.seed,
                "backbone": args.backbone, "meta": bool(args.meta),
                "unfreeze_last": args.unfreeze_last,
                "lora": ({"r": int(args.lora_r), "alpha": float(args.lora_alpha),
                          "dropout": float(args.lora_dropout),
                          "targets": [x for x in args.lora_targets.split(",") if x],
                          "rslora": not args.lora_plain_scaling,
                          "dora": bool(args.lora_dora)} if int(args.lora_r) > 0 else None),
                # The window-MIL geometry is part of the ARCHITECTURE: without it
                # `build_member` constructs the CLS-readout model and the load fails on
                # unexpected `win_head.*` keys. It must travel with the weights, not only in
                # the run's scores_folds.json, which does not ship to Kaggle.
                "window_mil": bool(args.window_mil),
                "window_head": args.window_head,
                "window_topk": int(args.window_topk),
                "window_zsmooth": args.window_zsmooth,
                "window_depth": args.window_depth,
                "train_only": args.train_only,
                "backbone2": args.backbone2, "fusion": args.fusion,
                "fusion_aux": float(args.fusion_aux), "fusion_drop": float(args.fusion_drop),
                # xview arms only (key absent otherwise, so a flags-off best.pt is unchanged). In-network arms
                # (kiang/jerboa/hellbender) change which modules exist; `infer_v2.build_member` does NOT read this
                # yet, so those checkpoints are trainer-evaluated only until deploy geometry is wired.
                **({"xview": args.xview_cfg.to_dict()} if getattr(args, "xview_cfg", None) is not None else {}),
                # every-series data path / grouped adapters (keys absent otherwise, so a default best.pt is unchanged)
                **({"series_set": args.series_set, "series_cap": int(args.series_cap),
                    "series_cache": str(args.cache)} if args.series_set else {}),
                **({"factor_lora": {"r": int(args.factor_lora_r), "alpha": float(args.factor_lora_alpha),
                                    "targets": args.factor_lora_targets, "unfreeze_last": int(args.unfreeze_last)}}
                   if args.factor_lora_r > 0 else {}),
                # encoder input resize (key absent at the default 0, so a default best.pt is unchanged)
                **({"encoder_img": int(args.encoder_img)} if args.encoder_img else {}),
                # ViT-Adapter (key absent when off, so a default best.pt is unchanged); build_member rebuilds from it
                **({"vit_adapter": dict(args.vit_adapter_built)} if getattr(args, "vit_adapter_built", None) else {}),
                # learned slice combiner: architecture AND data width (windows of N slices); absent when off
                **({"slice_stem": int(args.slice_stem)} if getattr(args, "slice_stem", 0) else {}),
                # mirrored-token geometry convention (key absent at the default `negate`, so a default best.pt is
                # unchanged); a deploy mirror view must use the same convention the member was trained with
                **({"mirror_geom": args.mirror_geom} if getattr(args, "mirror_geom", "negate") != "negate" else {}),
                "holdout": best, "best_epoch": best_ep}, fdir / "best.pt")
    if "xv_lq.anchor_mm" in state:
        # learned anchors of the query arm, readable without loading the model (row anchor / compartment)
        from dualstage.queries import COMPARTMENTS
        names = list(TARGETS) if state["xv_lq.anchor_mm"].shape[0] == len(TARGETS) else list(COMPARTMENTS)
        (fdir / "anchors.json").write_text(json.dumps({
            "names": names, "init_mm": state["xv_lq.anchor_init_mm"].tolist(),
            "anchor_mm": state["xv_lq.anchor_mm"].float().tolist(),
            "anatomical_mm": state["xv_lq.anchor_anatomical_mm"].float().tolist(),
            "anchor_init": args.xv_lq_anchor_init,
            "sigma_mm": state["xv_lq.log_sigma"].float().exp().tolist(), "best_epoch": int(best_ep)}, indent=1))
    df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
    for j, tgt in enumerate(TARGETS):
        df[f"pred__{tgt}"] = pv[:, j]
    for j, tgt in enumerate(TARGETS):
        df[f"true__{tgt}"] = yv[:, j]
    df.to_csv(fdir / "preds_val.csv", index=False)
    return df


def apply_cell_weights(W: np.ndarray, uids, path: Path, log=print) -> tuple[np.ndarray, int]:
    """Multiply per-(study, label) loss weights by a table of multipliers (idea #5 step 2).

    ``path``: CSV with StudyInstanceUID, label, mult. Only the TRAINING loss weights change: the
    targets Y are untouched, so every holdout is scored against exactly the labels the control was.
    ``run_fold`` also derives WHICH studies are trained and scored from ``W.sum(1) > 0``; a
    multiplier that zeroed every cell of a study would silently change the split, so that is
    refused rather than allowed.
    """
    from rsna_baseline.config import TARGETS
    tab = pd.read_csv(path)
    pos = {u: i for i, u in enumerate(uids)}; col = {t: j for j, t in enumerate(TARGETS)}
    bad = set(tab["label"]) - set(col)
    if bad:
        raise SystemExit(f"--cell-weights: unknown labels {sorted(bad)}")
    Wn = W.copy(); n = 0
    for u, t, mult in zip(tab["StudyInstanceUID"], tab["label"], tab["mult"]):
        if u not in pos:
            raise SystemExit(f"--cell-weights: study {u} not in the cache")
        Wn[pos[u], col[t]] *= float(mult); n += 1
    changed = (Wn.sum(1) > 0) != (W.sum(1) > 0)
    if changed.any():
        raise SystemExit(f"--cell-weights would change the kept-study set for {int(changed.sum())} "
                         f"studies (all cells zeroed); refusing — it would alter the split")
    log(f"  CELL WEIGHTS {path.name}: {n} cells scaled "
        f"({int((tab['mult'] == 0).sum())} to 0, {int((tab['mult'] > 0).sum())} partial); "
        f"weight mean {W.mean():.4f} -> {Wn.mean():.4f}; kept-study set unchanged")
    return Wn, n


def train_targets_from_table(Y: np.ndarray, uids, table: Path, log=print) -> tuple[np.ndarray, int]:
    """Training targets from an alternative label table; holdout targets stay ``Y``.

    Rows come from ``load_targets(table=...)``; gold-annotated studies resolve to the gold labels
    in both, and any study the table does not cover keeps its default target, so the training
    set, the per-cell weights and every holdout are identical to the control. Only the values the
    loss is fitted to change.
    """
    Yt, Wt, src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids, table=str(table))
    covered = Wt.sum(1) > 0
    Yn = Y.copy(); Yn[covered] = Yt[covered]
    flips = int(((Yn > 0.5) != (Y > 0.5)).sum())
    log(f"  TRAIN LABEL TABLE {src}: {int(covered.sum())} studies covered; target mean "
        f"{Y.mean():.4f} -> {Yn.mean():.4f}; {flips} cells flip at 0.5; HOLDOUT still scored on the default labels")
    return Yn, flips


def run_fold(fold, args, uids, C, ND, META, M, Y, W, folds, dev, TEXT=None, Ytr=None, XGEO=None):
    """One fold, returning what the CV aggregation needs."""
    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    va = np.array([i for i in np.where(folds == fold)[0] if i in keep])
    drop = {int(x) for x in str(getattr(args, "exclude_train_fold", "") or "").split(",") if x != ""}
    tr = np.array([i for i in np.where(folds != fold)[0]
                   if i in keep and folds[i] not in drop])
    if drop:
        # Soup probe: several members must be trained on DIFFERENT overlapping subsets while
        # all excluding the same holdout, because that is the situation a fold-model soup is
        # actually in. Souping models that share training data is an easier problem and would
        # overstate the result.
        log(f"=== fold {fold}: train {len(tr)} (excluding fold(s) {sorted(drop)}) "
            f"/ holdout {len(va)} ===")
    else:
        log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} ===")

    if args.full_data:
        tr = np.array(sorted(keep))
        log(f"  *** FULL-DATA: training on all {len(tr)} labelled studies. The per-epoch 'holdout' below is "
            f"IN-SAMPLE (fold {fold}'s {len(va)} studies, now trained on): a monitor, NOT a score. Checkpoint = "
            f"uniform weight average of epochs {args.swa_start}-{args.swa_end}; no early stopping. ***")

    if 0 < args.train_frac < 1.0:
        # DATA-FRACTION SWEEP. The only candidate left at a meaningful scale is training members on
        # 100% of studies instead of the 80% a fold member sees: 56174562 (wmil fold x1, 0.918) vs
        # 56177732 (wmil full-data x1, 0.935) prices that at +0.017 LB. But a full-data member has
        # NO holdout by construction, so that bet cannot be validated locally -- it is 60 GPU-h on a
        # prior.
        #
        # This makes it measurable instead. Training on 20/40/60% of the SAME training folds, with
        # the holdout untouched, gives a score-vs-data curve that can be extrapolated to 100%. If
        # the curve is already flat by 80%, the full-data bet is not worth 60 GPU-h whatever the two
        # submissions suggested; if it is still climbing, the +0.017 has local support.
        #
        # Subsampled with a FIXED seed independent of --seed, so a 40% run is a superset-consistent
        # sample of the same studies across arms rather than a fresh draw each time.
        rs = np.random.default_rng(20260923)
        n_keep = max(1, int(round(len(tr) * args.train_frac)))
        tr = np.array(sorted(rs.permutation(tr)[:n_keep]))
        log(f"  *** TRAIN-FRAC {args.train_frac:.2f}: {len(tr)} of the fold's training studies "
            f"({len(tr) / 4407:.0%} of all 4407). Holdout is UNCHANGED, so this is a real "
            f"score-vs-data point. ***")

    if args.subset_n > 0:
        # Stage-1/2 plumbing gate, NOT a result. `tr` is truncated and the "holdout" is set to
        # the training subset itself, so the reported number is a MEMORISATION score: it says
        # whether gradient reaches the new modules and whether they have the capacity to fit,
        # and it says nothing whatsoever about generalisation. nn-forensics component overfit
        # test; the pass condition is train AUC -> ~1.0.
        tr = tr[:args.subset_n]
        va = tr.copy()
        log(f"  *** OVERFIT GATE: {len(tr)} studies, holdout == train subset. "
            f"This is a plumbing check and must never be reported as a score. ***")

    torch.manual_seed(args.seed)
    model = StudyNetV2(backbone=args.backbone, use_meta=bool(args.meta), encoder_img=int(args.encoder_img),
                       n_meta=META.shape[-1], pos_k=args.pos_k, slot_attn=args.slot_attn, label_q=args.label_q, flat_pool=bool(args.flat_pool), series_moments=bool(args.series_moments), series_pool=args.series_pool,
                       text_dim=(TEXT.shape[1] if TEXT is not None else None),
                       spatial_pool=args.spatial_pool, multi_cls=bool(args.multi_cls),
                       dpt=bool(args.dpt), dpt_taps=_ints(args.dpt_taps),
                       dpt_width=args.dpt_width, dpt_levels=_ints(args.dpt_levels),
                       dpt_pool=args.dpt_pool, dpt_join=args.dpt_join,
                       dpt_gate_init=args.dpt_gate_init, dpt_axial=args.dpt_axial,
                       dpt_film=bool(args.dpt_film), dpt_recon=bool(args.dpt_recon),
                       dpt_mask_ratio=args.dpt_mask_ratio,
                       dpt_mask_mode=args.dpt_mask_mode,
                       dpt_label_q=bool(args.dpt_label_q),
                       dpt_axial_gate_init=args.dpt_axial_gate_init,
                       dpt_zero_tap=args.dpt_zero_tap,
                       window_mil=bool(args.window_mil), window_head=args.window_head,
                       window_zsmooth=args.window_zsmooth, window_depth=args.window_depth,
                       window_topk=args.window_topk,
                       dpt_corr=bool(args.dpt_corr),
                       dpt_consist=bool(args.dpt_consist),
                       cls_off=bool(args.cls_off), backbone2=args.backbone2,
                       fusion=args.fusion, fusion_aux=args.fusion_aux,
                       fusion_drop=args.fusion_drop, **xview_model_kwargs(args),
                       **({"series_tags": True} if args.series_set == "all" else {}),
                       **({"vit_adapter": args.vit_adapter_cfg} if args.vit_adapter_cfg else {}),
                       **({"slice_stem": int(args.slice_stem)} if args.slice_stem else {})).to(dev)
    if model.slice_stem is not None:
        log(f"  SLICE STEM: 1x1x{model.slice_stem.n_slices} learned slice combiner -> 3 channels, identity-triplet "
            f"init, lr {args.slice_stem_lr:g}, wd 0; windows read {model.in_slices} slices")
    if model.vit_adapter is not None:
        from dualstage.vit_adapter import param_count
        args.vit_adapter_built = dict(model.vit_adapter_cfg)        # normalised (defaults filled) -> best.pt
        va_ = model.vit_adapter
        log(f"  VIT-ADAPTER {model.vit_adapter_cfg}: {param_count(va_) / 1e6:.3f}M params (SPM "
            f"{param_count(va_.spm) / 1e6:.3f}M, {len(va_.injectors)} injectors (gamma=0) "
            f"{sum(param_count(m) for m in va_.injectors) / 1e6:.3f}M, {len(va_.extractors)} extractors "
            f"{sum(param_count(m) for m in va_.extractors) / 1e6:.3f}M); lr {args.vit_adapter_lr:g}; always trainable")
    if args.fusion:
        if int(getattr(args, "lora_r", 0) or 0) > 0:
            raise SystemExit("--fusion with LoRA is not wired: adapters would only wrap encoder 1 "
                             "(--unfreeze-last applies to both encoders)")
        log(f"  fusion {args.fusion}: {args.backbone} + {args.backbone2}  "
            f"aux {args.fusion_aux:g}  branch-drop {args.fusion_drop:g}")
    if args.dpt or args.spatial_pool or args.multi_cls:
        n_new = sum(q.numel() for n_, q in model.named_parameters()
                    if q.requires_grad and not n_.startswith("encoder."))
        log(f"  dense branch: dpt={bool(args.dpt)} pool={args.dpt_pool} "
            f"join={args.dpt_join} taps={args.dpt_taps} levels={args.dpt_levels} "
            f"width={args.dpt_width} gate_init={args.dpt_gate_init:g} "
            f"axial={args.dpt_axial} film={bool(args.dpt_film)} "
            f"recon={bool(args.dpt_recon)} corr={bool(args.dpt_corr)} "
            f"consist={bool(args.dpt_consist)} cls_off={bool(args.cls_off)} "
            f"| {n_new / 1e6:.2f}M non-encoder trainable params")
    lora_r = int(getattr(args, "lora_r", 0) or 0)
    if lora_r > 0:
        if args.unfreeze_last > 0:
            raise SystemExit("--lora-r and --unfreeze-last are mutually exclusive: LoRA's "
                             "premise is that no pretrained weight moves.")
        wrapped, trn = model.apply_lora_adapters(
            r=lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            targets=tuple(x for x in args.lora_targets.split(",") if x),
            use_rslora=not args.lora_plain_scaling, use_dora=args.lora_dora)
        frozen = sum(q.numel() for q in model.encoder.parameters() if not q.requires_grad)
        variant = ("DoRA" if args.lora_dora else "LoRA") + \
                  ("" if args.lora_plain_scaling else "+rs") + \
                  ("" if args.lora_lr_ratio <= 0 else f"+lr{args.lora_lr_ratio:g}")
        log(f"  encoder: {variant} r={lora_r} a={args.lora_alpha:g} on {wrapped} layers "
            f"({trn / 1e6:.3f}M trainable), frozen {frozen / 1e6:.2f}M")
        if args.grad_ckpt:
            model.set_grad_ckpt(True)
            log("  encoder: activation checkpointing ON (--grad-ckpt)")
    elif args.unfreeze_last > 0:
        fr, trn = model.unfreeze_last(args.unfreeze_last)
        log(f"  encoder: last {args.unfreeze_last} blocks trainable ({trn / 1e6:.2f}M), "
            f"frozen {fr / 1e6:.2f}M")
    if args.grad_ckpt and lora_r <= 0:
        # Was honoured only on the LoRA path above and silently ignored otherwise (found 2026-10-06 wiring dama,
        # CoAtNet-2 @384 full fine-tune, which needs it to fit the card).
        model.set_grad_ckpt(True)
        log("  encoder: activation checkpointing ON (--grad-ckpt)")
    if args.factor_lora_r > 0:
        # cnn: (CoAtNet, loris) with --unfreeze-last 0 = full fine-tune; adapters then go on every transformer block
        if lora_r > 0 or (args.unfreeze_last <= 0 and not model._cnn):
            raise SystemExit("--factor-lora-r sits on top of --unfreeze-last (zorse's partial fine-tune), not LoRA")
        # every-series mode (tapeti): tags come per series from the cache; otherwise they are derived from the slot
        slot_names = (None if args.series_set == "all"
                      else json.loads((args.cache / "meta.json").read_text())["slots"])
        n_wr, n_ad = model.apply_factor_lora_adapters(
            args.unfreeze_last, args.factor_lora_r, args.factor_lora_alpha, slot_names,
            targets=tuple(x for x in args.factor_lora_targets.split(",") if x))
        tag_src = ("per-series tags from the series cache (series_tags_v1)" if slot_names is None else
                   f"slot tags (plane, contrast) {dict(zip(slot_names, model._flora_slot_tags.tolist()))}")
        log(f"  SERIES ADAPTERS: factor-LoRA r={args.factor_lora_r} a={args.factor_lora_alpha:g} on {n_wr} layers of "
            f"the last {args.unfreeze_last} blocks, {n_ad / 1e6:.3f}M params; {tag_src}; lr A {args.factor_lora_lr:g}, "
            f"B x{args.factor_lora_lr_ratio:g}")

    init_from = args.init_from
    if init_from is not None and "{fold}" in str(init_from):
        # PER-FOLD warm start. MANDATORY for any multi-fold --init-from: a single checkpoint
        # cannot seed every fold, because the fold-k model TRAINED on all the other folds. Using
        # fold 0's weights to initialise fold 1 puts fold 1's validation studies inside the
        # starting parameters -- the exact "cached fold-aware channel" leak CLAUDE.md warns
        # about, and it would inflate every fold but fold 0.
        init_from = Path(str(init_from).format(fold=fold))
        if not init_from.is_file():
            raise SystemExit(f"per-fold init checkpoint missing: {init_from}")
    if init_from:
        # Two-phase training. Phase A trains the dense branch ALONE (--cls-off 1) so it has no
        # pre-trained CLS path to compete with; phase B loads those weights, switches the CLS
        # path back on and learns the fusion. This exists because the single-scalar branch gate
        # is driven to ~0 by gradient descent whenever both paths train together: forced to 0.1
        # on live taps 9-12 it fell to 0.0021 in three epochs. A decoder that already solves the
        # task cannot be dismissed as "not yet useful".
        st = torch.load(init_from, map_location="cpu", weights_only=False)
        if isinstance(st, dict) and isinstance(st.get("ema"), dict) and "module" in st["ema"]:
            # a resume.pt carries both the live and the weight-EMA states: warm-start from the EMA, the weights the
            # trainer scores and usually selects. (best.pt has no "ema" key: its "model" already IS the selected
            # state -- the EMA whenever the EMA won that epoch.)
            sd = st["ema"]["module"]
            log(f"  INIT-FROM {init_from}: taking the weight-EMA state (ema step {st['ema'].get('step')})")
        else:
            sd = st["model"] if isinstance(st, dict) and "model" in st else st
        r = model.load_state_dict(sd, strict=False)
        if r.unexpected_keys:
            raise SystemExit(f"--init-from checkpoint has unexpected keys {r.unexpected_keys[:5]}"
                             " -- architectures differ")
        log(f"  INIT-FROM {init_from}: loaded {len(sd)} tensors, "
            f"{len(r.missing_keys)} missing ({r.missing_keys[:3]})")
    if args.train_only:
        pfx = tuple(x.strip() for x in args.train_only.split(",") if x.strip())
        n_tr = n_all = 0
        for name, q in model.named_parameters():
            q.requires_grad = name.startswith(pfx)
            n_all += q.numel(); n_tr += q.numel() if q.requires_grad else 0
        if n_tr == 0:
            raise SystemExit(f"--train-only {args.train_only!r} matched no parameters")
        log(f"  TRAIN-ONLY {pfx}: {n_tr / 1e6:.3f}M trainable of {n_all / 1e6:.1f}M "
            f"(everything else frozen)")

    xcfg = getattr(args, "xview_cfg", None)
    xaux = None
    if xcfg is not None:
        from dualstage import xview
        first = len(model.encoder.blocks) - args.unfreeze_last if args.unfreeze_last > 0 else 0
        if xcfg.hellbender:
            anchors = XGEO.anchor_positions(tr, xcfg.hb_anchors, xcfg.hb_stride)     # training rows only
            with torch.no_grad():
                model.xv_hb.anchor_mm.copy_(torch.from_numpy(anchors).to(dev))
            log(f"  hellbender: {len(anchors)} anchors, stride {xcfg.hb_stride}, "
                f"min coverage frac {XGEO.stats.get('hb_anchor_min_cover_frac')}")
        if xcfg.needs_anchor:
            if args.factor_lora_r > 0:
                raise SystemExit("factor-LoRA with an xview anchor term is not wired: the frozen tail would "
                                 "deep-copy the adapters without their tags")
            model._xv_pre_block = first
        xaux = xview.XviewAux(xcfg, model, XGEO, dev, len(TARGETS), first)
        xaux.mirror_negate_u = args.mirror_geom == "negate"     # --mirror-geom; train aug AND --eval-mirror TTA
        if args.mirror_geom != "negate":
            log(f"  MIRROR GEOMETRY: {args.mirror_geom} (mirrored tokens permuted with the pixels, canonical U kept)")
        n_in = sum(q.numel() for n_, q in model.named_parameters() if n_.startswith("xv_"))
        n_aux = sum(q.numel() for q in xaux.modules.parameters())
        log(f"  XVIEW arm {xcfg.to_dict()}")
        log(f"  XVIEW in-model params {n_in / 1e6:.3f}M, training-only aux params {n_aux / 1e6:.3f}M, "
            f"EMA teacher {'on' if xaux.teacher is not None else 'off'}, frozen tail "
            f"{'blocks ' + str(first) + '..' if xaux.tail is not None else 'off'}")
    groups = model.param_groups(
        args.lr_encoder, args.lr_new,
        lora_lr_ratio=(args.lora_lr_ratio if lora_r > 0 else 0.0),
        encoder_weight_decay=(args.lora_wd if lora_r > 0 else None),
        **({"flora_lr": args.factor_lora_lr, "flora_lr_ratio": args.factor_lora_lr_ratio}
           if args.factor_lora_r > 0 else {}),
        **({"lr_xview": xcfg.lr} if xcfg is not None else {}),
        **({"lr_vit_adapter": args.vit_adapter_lr} if model.vit_adapter is not None else {}),
        **({"lr_slice_stem": args.slice_stem_lr} if model.slice_stem is not None else {}))
    if xaux is not None:
        groups += xaux.param_groups(args.lr_new, dcfg.WEIGHT_DECAY)
    ordinal = None
    if args.ordinal:
        # CORAL supervision on the published GRADES. Training-only: the thresholds share the
        # model's existing scalar logit, and ranking by that logit is unchanged, so the packaged
        # checkpoint and every deploy path stay byte-identical to the control's.
        from dualstage.ordinal import OrdinalThresholds, grade_of
        ordinal = OrdinalThresholds(len(TARGETS)).to(dev)
        ordinal.init_from_grades(grade_of(Y if Ytr is None else Ytr)[tr], log)
        groups += [{"params": list(ordinal.parameters()), "lr": args.lr_new,
                    "weight_decay": 0.0}]
    # classification-SOTA arms (NEXT_STEPS_classification_sota.md): every object below is None at the defaults, so a
    # flags-off run builds exactly the groups / optimiser / RNG stream it always did.
    aucm = elr = qmix_rng = sam_params = None
    if args.loss == "aucm":
        from dualstage.aucm import AUCMLoss
        _yt, _on = (Y if Ytr is None else Ytr)[tr].astype(np.float64), (W[tr] > 0)
        _prev = (_yt * _on).sum(0) / np.maximum(_on.sum(0), 1)
        aucm = AUCMLoss(_prev, args.aucm_margin).to(dev)
        groups += [{"params": aucm.ab_params(), "lr": args.aucm_ab_lr, "weight_decay": 0.0, "name": "aucm_ab"}]
        log(f"  LOSS AUCM (fold {fold}): margin {args.aucm_margin}, bce mix {args.aucm_bce_mix}, a/b AdamW lr "
            f"{args.aucm_ab_lr:g} (lazy init from the first batch), alpha sign-flipped SGD lr {args.aucm_alpha_lr:g} "
            f"clamped >= 0; train prevalence " + "  ".join(f"{t}={v:.3f}" for t, v in zip(TARGETS, _prev)))
    elif args.loss == "gce":
        log(f"  LOSS GCE: q {args.gce_q}, bce mix {args.gce_bce_mix}")
    elif args.loss == "asl":
        log(f"  LOSS ASL: gamma- {args.asl_gneg}, gamma+ {args.asl_gpos}, clip {args.asl_clip}")
    if args.elr_lambda > 0:
        from dualstage.robust_losses import ElrTargets
        elr = ElrTargets(len(uids), len(TARGETS), args.elr_beta)
        log(f"  ELR: lambda {args.elr_lambda}, beta {args.elr_beta}; per-study EMA target buffer "
            f"{tuple(elr.t.shape)} indexed by cache row, first visit t = s")
    if args.query_mixup_alpha > 0:
        # own generator: the global numpy / torch / _RNG streams are consumed exactly as without mixup
        qmix_rng = np.random.default_rng(int(args.seed) + 7919 + int(fold))
        log(f"  QUERY MIXUP: lam ~ Beta({args.query_mixup_alpha}, {args.query_mixup_alpha}) on "
            f"{args.query_mixup_p:.0%} of batches; base-readout study features + per-finding query outputs mixed, "
            f"targets and cell weights mixed with the same lam; training only")
    if args.sam_rho > 0:
        sam_params = [p for p in model.parameters() if p.requires_grad]
        log(f"  SAM: rho {args.sam_rho} over {len(sam_params)} trainable tensors "
            f"({sum(p.numel() for p in sam_params) / 1e6:.2f}M params); two forward/backward passes per step")
    obj_acc: dict[str, list[float]] = {}           # per-epoch means of the new terms (empty when all flags are off)
    opt = torch.optim.AdamW(groups)
    ema = None
    if args.ema_decay > 0:
        from dualstage.ema import ModelEma
        ema = ModelEma(model, args.ema_decay, warmup=not args.ema_no_warmup)
    if args.subset_distill > 0:
        if ema is None:
            raise SystemExit("--subset-distill needs --ema-decay: the teacher IS the EMA copy")
        if xaux is not None:
            raise SystemExit("--subset-distill is not wired for the xview/anchored arms: their per-token geometry is "
                             "prepared against the present mask, so a subset student would need its own geometry")
        log(f"  WEIGHT EMA on: decay {args.ema_decay}, warm-up ramp "
            f"{'off' if args.ema_no_warmup else 'on'}; live and EMA weights are BOTH scored each epoch")
    steps = max(args.epochs * (len(tr) // args.batch), 1)
    if args.lr_schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.15)
    elif args.lr_schedule == "cosine":
        # Decay-only, no warm-up. For FINE-TUNING a converged checkpoint (--init-from), OneCycle
        # is the wrong shape at any peak value: it ramps the LR UP from a solution that is
        # already good. Measured on phase B of the two-phase recipe -- at max_lr 1e-3 the loss
        # went 0.3623 -> 0.3914 in four epochs, and at 3e-4 it still climbed 0.3576 -> 0.3755
        # over eleven, with epoch 1 (the inherited checkpoint, untouched) remaining the best
        # epoch in both runs. A schedule that only decays cannot do that.
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    log(f"  lr schedule: {args.lr_schedule}  "
        f"group lrs {[round(g['lr'], 8) for g in opt.param_groups]}")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    if xaux is not None:
        # gradient-norm diagnostic over the trainable encoder; a cnn: encoder (dama) has no block list, so it counts whole
        enc_parts = model.encoder.blocks[first:] if hasattr(model.encoder, "blocks") else [model.encoder]
        xv_blk_params = [p for blk in enc_parts for p in blk.parameters() if p.requires_grad]
        xv_new_params = [p for n_, p in model.named_parameters() if n_.startswith("xv_") and p.requires_grad]
        xv_step = 0
        _hard = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
        xv_is_hard = np.array([uids[i] in _hard for i in va], bool)

    Yfit = Y if Ytr is None else Ytr          # the targets the loss is fitted to
    # Grades for CORAL, derived from the same Yfit by nearest published level, so the label
    # source, the training set and every holdout are identical to the control's. The holdout is
    # still scored on the BINARY target below -- only the loss changes.
    Gfit = None
    if ordinal is not None or args.rank_lambda > 0:
        from dualstage.ordinal import grade_of
        Gfit = grade_of(Yfit)
    Wfit = W
    if args.grade_weight > 0:
        # `NEXT_STEPS_ordinal.md` fallback 2. Keeps soft-target BCE but lets the CONFIDENT grades
        # drive the gradient: a cell's loss weight scales with how far its published grade sits
        # from that label's mean. This isolates gradient density from CORAL's other claim (that
        # freeing the grade->score mapping is what matters), because the target values here are
        # untouched. Renormalised per label so the mean TRAINING weight is unchanged — otherwise
        # the arm is a learning-rate change wearing a loss-weight costume, and the comparison to
        # its control means nothing.
        ybar = Yfit[tr].mean(0, keepdims=True)
        g = 1.0 + args.grade_weight * np.abs(Yfit - ybar)
        # Normalise the PRODUCT, not the multiplier. W is not constant (0.25 + 0.75*conf, and 3.0
        # on gold cells) and it correlates with the grade, so scaling g to mean 1 still moved the
        # training weight mean 0.7765 -> 0.8004 on the first launch — a 3% effective learning-rate
        # rise riding along with the effect under test.
        Wg = W * g
        scale = np.where(Wg[tr].mean(0) > 0, W[tr].mean(0) / np.maximum(Wg[tr].mean(0), 1e-9), 1.0)
        Wfit = (Wg * scale[None, :]).astype(np.float32)
        log(f"  grade weighting gamma={args.grade_weight}: train weight mean "
            f"{W[tr].mean():.4f} -> {Wfit[tr].mean():.4f} (per-label renormalised), "
            f"spread {Wfit[tr].min():.3f}..{Wfit[tr].max():.3f}")
    yv, ytr = (Y[va] > 0.5).astype(int), (Yfit[tr] > 0.5).astype(int)
    pos_w_t = None
    if args.pos_weight:
        # BCE pos_weight per finding = n_neg / n_pos over THIS fold's training targets (soft targets: positives =
        # sum of targets, negatives = sum of 1 - target), counted over cells that carry loss weight (Wfit > 0) so
        # masked cells do not inflate either side. Clipped above at --pos-weight-clip (<= 0: no clip).
        _yt, _on = Yfit[tr].astype(np.float64), (Wfit[tr] > 0)
        _npos, _nneg = (_yt * _on).sum(0), ((1.0 - _yt) * _on).sum(0)
        if (_npos <= 0).any():
            raise SystemExit(f"--pos-weight: no positive mass for {[TARGETS[j] for j in np.where(_npos <= 0)[0]]}")
        pw = _nneg / _npos
        if args.pos_weight_clip > 0:
            pw = np.minimum(pw, args.pos_weight_clip)
        pos_w_t = torch.tensor(pw, dtype=torch.float32, device=dev)
        log(f"  POS-WEIGHT (fold {fold}, clip {args.pos_weight_clip}): "
            + "  ".join(f"{t}={v:.2f}" for t, v in zip(TARGETS, pw)))
    rbank = None
    if args.rank_lambda > 0:
        from dualstage.ranking import RankingBank
        rbank = RankingBank(len(TARGETS), args.rank_bank, dev)
        log(f"  ranking term: lambda {args.rank_lambda}, bank {args.rank_bank} studies; pairs are drawn "
            f"from the 5 published GRADES, live-vs-bank, bank detached")
    best, best_ep, best_pv, best_state = -1.0, -1, None, None
    swa_state, swa_n, swa_last = None, 0, -1      # --full-data weight average (CPU, float32)
    # --swa-windows: several weight averages over different epoch windows of ONE trajectory, each scored on the
    # holdout at the end. Measures how much a misplaced window costs, which is what a full-data run risks.
    mw_windows = [tuple(int(x) for x in w.split("-")) for w in args.swa_windows.split(",")] if args.swa_windows else []
    mw_state = {w: None for w in mw_windows}
    mw_n = {w: 0 for w in mw_windows}
    # --topk-avg: CPU state dicts of the K best epochs by holdout, [(score, epoch, state)], each the state that was
    # scored and selected that epoch (EMA when the EMA won). Not carried in resume.pt: after a resume it covers the
    # post-resume epochs only (the epochs used are recorded in the fold summary).
    topk: list[tuple[float, int, dict]] = []
    if args.topk_avg and args.resume:
        log(f"  --topk-avg with --resume: epochs before a resume are NOT in the top-{args.topk_avg} pool")
    t0 = time.time()

    # --resume: pick a fold back up mid-flight. Without this, ANY interruption costs the whole
    # fold — `best.pt` carries no optimizer/scheduler/epoch state, so a restart begins at epoch 1.
    # Opt-in because the per-epoch write is ~1 GB for a large encoder and pointless for short runs.
    ckpt = args.out / f"fold{fold}" / "resume.pt"
    start_ep = 0
    if args.resume and ckpt.is_file():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        if st.get("backbone") != args.backbone or st.get("epochs") != args.epochs:
            raise SystemExit(f"{ckpt} was written by a different config "
                             f"({st.get('backbone')}, epochs={st.get('epochs')}) — refusing to "
                             f"resume into {args.backbone}, epochs={args.epochs}")
        # `xv_lq.anchor_anatomical_mm` is a constant lookup added on 2026-09-17 with the anchor-init controls; a
        # resume.pt written before that date lacks it, and the freshly built module already holds the right values.
        # Same backfill `lq_common.load_state_backfilled` does for the probe scripts. Any other mismatch still raises.
        from lq_common import load_state_backfilled
        load_state_backfilled(model, st["model"], log=log); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        if xaux is not None:
            if st.get("xview_aux") is None:
                raise SystemExit(f"{ckpt} has no xview aux/teacher state - it was not written by this xview arm")
            xaux.load_state_dict(st["xview_aux"])
        if ema is not None:
            # Resuming without the accumulator would restart it from the CURRENT weights with step 0, i.e. the
            # warm-up ramp would run again and the EMA would briefly be a copy of the live model. Refuse instead.
            if st.get("ema") is None:
                raise SystemExit(f"{ckpt} carries no EMA state - it was written by a run without --ema-decay")
            ema.load_state_dict(st["ema"])
            log(f"  resumed weight EMA at step {ema.step}")
        for _nm, _obj in (("aucm", aucm), ("elr", elr)):
            if _obj is not None:
                if st.get(_nm) is None:
                    raise SystemExit(f"{ckpt} carries no {_nm} state - it was written by a run without that flag")
                _obj.load_state_dict(st[_nm])
        if aucm is not None:
            aucm.to(dev)
        if qmix_rng is not None:
            if st.get("qmix_rng") is None:
                raise SystemExit(f"{ckpt} carries no query-mixup generator state")
            qmix_rng.bit_generator.state = st["qmix_rng"]
        start_ep, best, best_ep = st["epoch"], st["best"], st["best_ep"]
        best_pv = st["best_pv"]
        np.random.set_state(st["np_state"])
        torch.set_rng_state(st["torch_state"].cpu() if hasattr(st["torch_state"], "cpu")
                            else st["torch_state"])
        _RNG.bit_generator.state = st["rng_state"]
        if args.full_data and st.get("swa_state") is not None:
            swa_state, swa_n, swa_last = st["swa_state"], st["swa_n"], st["swa_last"]
            log(f"  RESUMED weight average: {swa_n} epoch(s), last epoch {swa_last}")
        log(f"  RESUMED fold {fold} from epoch {start_ep} (best {best:.4f} @ep{best_ep})")
        if not args.full_data and args.patience and best_ep > 0 and start_ep - best_ep >= args.patience:
            # The fold had already early-stopped before the interruption. Without this the loop would
            # train one more epoch past the stop point (the patience check runs after an epoch) and
            # could silently move a closed fold's result.
            log(f"  fold {fold}: already early-stopped at epoch {start_ep} "
                f"({start_ep - best_ep} epochs since best) -- not training further")
            start_ep = args.epochs

    if args.eval_ckpt:
        # EVAL-ONLY: score an existing checkpoint on this fold's holdout through the trainer's OWN
        # `predict`, xaux geometry and target construction. A probe script that rebuilds the eval
        # path outside this file can differ from it silently -- the deploy/verify pair exists for
        # exactly that reason -- so anything comparing checkpoints is scored here instead.
        from lq_common import load_state_backfilled
        if args.eval_limit > 0:
            va, yv = va[:args.eval_limit], yv[:args.eval_limit]
            log(f"  EVAL-LIMIT: first {len(va)} holdout studies only (a parity check, not a fold score)")
        st = torch.load(args.eval_ckpt, map_location="cpu", weights_only=False)
        sd = st.get("model", st.get("state_dict", st))
        if args.soup_encoder:
            # Trunk soup (NEXT_STEPS_soup.md direction 1): average the ENCODER only. The heads sit
            # at ~1.0 relative drift between seeds and averaging those is what sinks a full soup.
            st2 = torch.load(args.soup_encoder, map_location="cpu", weights_only=False)
            sd2 = st2.get("model", st2.get("state_dict", st2))
            pre = "encoder." if not args.soup_all else ""
            n = 0
            sd = dict(sd)
            for k, v in sd.items():
                if k.startswith(pre) and k in sd2 and v.dtype.is_floating_point:
                    sd[k] = (v.float() + sd2[k].float()) / 2
                    n += 1
            log(f"  SOUP: averaged {n} tensor(s) matching {pre!r} from {args.soup_encoder}"
                + ("  (--soup-all: EVERYTHING, the control that should fail)" if args.soup_all else ""))
        load_state_backfilled(model, sd, log=log)
        if args.window_topk_eval:
            log(f"  WINDOW TOPK override: {model.window_topk} -> {args.window_topk_eval}")
            model.window_topk = int(args.window_topk_eval)
        if args.window_tri_cap:
            model.window_tri_cap = int(args.window_tri_cap)
            log(f"  WINDOW TRIPLET CAP: at most {args.window_tri_cap} of the top-{model.window_topk} "
                f"windows from any one triplet")
        if args.eval_rotate:
            if xaux is None:
                raise SystemExit("--eval-rotate needs an xview arm; this run has no geometry")
            xaux.eval_rotate_deg = float(args.eval_rotate)
            log(f"  EVAL ROTATION: {args.eval_rotate:+.1f} deg about the superior-inferior axis")
        pv, _ = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux,
                        mirror_tta=bool(args.eval_mirror))
        if args.eval_mirror:
            log("  EVAL MIRROR TTA: plain + anatomical mirror, probability mean, labels unswapped")
        d = macro_auc(yv, pv)
        tag = args.eval_tag or Path(args.eval_ckpt).parent.parent.name
        log(f"  EVAL-ONLY [{tag}] fold {fold}: macro AUC {d:.4f} on {len(va)} studies")
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / f"eval_{tag}_fold{fold}.csv"
        df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
        for j, t in enumerate(TARGETS):
            df[f"pred__{t}"] = pv[:, j]
            df[f"true__{t}"] = yv[:, j]
        df.to_csv(out, index=False)
        log(f"  wrote {out}")
        # Same shape `run_fold` always returns, so the caller's CV aggregation needs no special
        # case. `best_epoch` is -1 because nothing was trained: this is a score of an existing
        # checkpoint, and it must never be mistaken for a fold that ran.
        return {"fold": fold, "best_holdout": float(d), "best_epoch": -1,
                "n_holdout": int(len(va)), "eval_only": True,
                "eval_ckpt": str(args.eval_ckpt),
                "soup_encoder": str(args.soup_encoder) if args.soup_encoder else None,
                "soup_all": bool(args.soup_all)}, df

    for ep in range(start_ep, args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot, nstep, skipped = 0.0, 0, 0
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            sel = np.sort(perm[b:b + args.batch])
            # --series-set all: the training cap (<= --series-cap series per study) is drawn here, from `_RNG`
            Cb, NDb, selb, Mb, METAb, TGb, colsb = batch_arrays(C, ND, META, M, sel, train=True)
            kw = tag_kwargs(TGb, dev)
            # xview: record the triplet centres (no extra `_RNG` draw) and the generator state before the affine
            # augment, so every token can be placed in patient mm (`xview.replay_affine_theta`, fork_rng).
            cen = np.full((len(sel), Mb.shape[1], args.k_train), -1, np.int64) if xaux is not None else None
            # Scheduled slice augmentation (user idea 2026-10-04): from --slice-aug-from-epoch on, the triplet centres
            # are jittered by up to --slice-jitter slices instead of 1, so the per-study slice set (and, for the
            # ROI-grid head, the voxel coverage) changes more from epoch to epoch. Centres are still recorded in `cen`,
            # so per-token geometry stays exact. Evaluation is untouched (fixed k_eval spread).
            jit = (args.slice_jitter if args.slice_aug_from_epoch > 0 and ep + 1 >= args.slice_aug_from_epoch
                   else 1.0)
            imgs = mono_slice(torch.from_numpy(
                load_triplets(Cb, NDb, selb, args.k_train, True, _RNG, max_jit=jit, centres_out=cen,
                              width=model.in_slices)).to(dev))
            sh = imgs.shape
            rng_pre_aug = xview.rng_snapshot(dev) if xaux is not None else None
            imgs = affine_augment(imgs.reshape(-1, *sh[-3:])).reshape(sh)
            if args.intensity_p > 0:
                imgs = intensity_bag(imgs, args.intensity_p)
            if args.paper_aug:
                imgs = paper_intensity_bag(imgs)
            if args.elastic_p > 0:
                imgs = elastic_bag(imgs, args.elastic_p, args.elastic_alpha)
            m = drop_slots(torch.from_numpy(Mb).to(dev), dcfg.SLOT_DROP_P).bool()
            mt = torch.from_numpy(METAb).to(dev)
            y = torch.from_numpy(Yfit[sel]).to(dev)
            w = torch.from_numpy(Wfit[sel]).to(dev)
            mir = None
            if args.mirror_p > 0 and xaux is not None:
                # query arms: the mirrored studies' token geometry is mirrored in `xaux.prepare` (same RNG draws)
                imgs, y, w, mir = mirror_bag(imgs, y, w, args.mirror_p, _RNG, swap=bool(args.mirror_swap),
                                             return_sel=True)
            elif args.mirror_p > 0:
                imgs, y, w = mirror_bag(imgs, y, w, args.mirror_p, _RNG, swap=bool(args.mirror_swap))
            if args.cutmix_p > 0:
                imgs, y, w = cutmix_bag(imgs, y, w, m, args.cutmix_p, _RNG)
            if args.mixup_alpha > 0:
                imgs, y, w = mixup_bag(imgs, y, w, m, args.mixup_alpha, _RNG)
            prep = None
            if xaux is not None:
                # After slot dropout: the geometry follows the present mask the model actually receives.
                theta = xview.replay_affine_theta(rng_pre_aug, sh[0] * sh[1] * sh[2], dev, _augmod)
                prep = xaux.prepare(sel, cen, theta.cpu().double().numpy(), m.cpu().numpy(), args.k_train, train=True,
                                    **({"cols": colsb} if colsb is not None else {}), mirror=mir)
            need_aux = TEXT is not None or model.has_dense_aux or model.fusion_aux > 0
            qmix_on = False
            if qmix_rng is not None and qmix_rng.random() < args.query_mixup_p:
                # `aardvark`: manifold mixup at the readout (model side: `StudyNetV2.set_query_mixup`). Drawn from
                # its own generator; targets and cell weights mixed with the same lam (as `mixup_bag` mixes them).
                lam_q = float(qmix_rng.beta(args.query_mixup_alpha, args.query_mixup_alpha))
                perm_q = torch.from_numpy(qmix_rng.permutation(len(sel))).to(dev)
                y = lam_q * y + (1.0 - lam_q) * y[perm_q]
                w = lam_q * w + (1.0 - lam_q) * w[perm_q]
                model.set_query_mixup((perm_q, lam_q))
                qmix_on = True
                obj_acc.setdefault("qmix_lam", []).append(lam_q)
            if qmix_rng is not None:
                obj_acc.setdefault("qmix_frac_batches", []).append(float(qmix_on))

            def _fwd(elr_t=None):
                # one forward + loss on this batch (a function so SAM can run it a second time at perturbed weights)
                with torch.autocast("cuda", enabled=dev.type == "cuda"):
                    if xaux is not None:
                        z, ax = model(imgs, m, mt, return_aux=True, xgeo=prep["model"],
                                      return_tokens=xcfg.needs_tokens or xcfg.tamandua_on, **kw)
                    elif need_aux:
                        z, ax = model(imgs, m, mt, return_aux=True, **kw)
                    else:
                        z, ax = model(imgs, m, mt, **kw), {}
                    terms: dict[str, tuple[torch.Tensor, float]] = {}
                    if TEXT is not None:
                        # Cosine against the LANGUAGE-RESIDUALISED report embedding. The raw
                        # embedding encodes language at 0.964 and images predict language at
                        # 0.854, so the raw target would let the encoder satisfy this term by
                        # identifying the acquisition site rather than the finding.
                        tv = torch.nn.functional.normalize(
                            model.text_embed(ax["pooled"]).float(), dim=-1)
                        tgt = torch.from_numpy(TEXT[sel]).to(dev).float()
                        terms["text"] = ((1.0 - (tv * tgt).sum(-1)).mean(), args.text_lambda)
                    for bi, zb in enumerate(ax.get("branch_logits", ())):
                        # fusion per-branch loss: each encoder alone, same weighting as the main BCE
                        terms[f"branch{bi + 1}"] = ((torch.nn.functional.binary_cross_entropy_with_logits(
                            zb, y, reduction="none") * w).mean(), args.fusion_aux)
                    for nm, lam in (("recon", args.dpt_recon_lambda),
                                    ("consist", args.dpt_consist_lambda),
                                    ("corr", args.dpt_corr_lambda)):
                        if nm in ax and lam > 0:
                            terms[nm] = (ax[nm], lam)
                    if ordinal is not None:
                        g = torch.from_numpy(Gfit[sel]).to(dev)
                        bce = ordinal.loss(z.float(), g, w)
                    else:
                        bce = (torch.nn.functional.binary_cross_entropy_with_logits(
                            z, y, reduction="none", **({"pos_weight": pos_w_t} if pos_w_t is not None else {})) * w).mean()
                    if xaux is not None:
                        terms.update(xaux.losses(imgs, m, mt, prep, ax, y, w))
                    if args.subset_distill > 0:
                        # `phascogale` (NEXT_STEPS_subset_latent.md rung 2). ASYMMETRIC: the teacher is the weight-EMA
                        # copy on the FULL present set, under no_grad; the student is the live model on a random SUBSET.
                        # A frozen, non-constant target makes collapse a non-stationary point (BYOL §3.2), and the
                        # full-set path gets no gradient from this term, so it cannot be dragged toward the subset.
                        # Soft-target BCE on sharpened teacher probabilities is the multi-label analogue of DINO's
                        # cross-entropy on a sharpened softmax (their Table 14: CE 76.1 vs MSE 62.4).
                        ms = subset_mask(m, args.subset_keep_p)
                        with torch.no_grad():
                            zt = ema.module(imgs, m, mt).float()
                        zs = model(imgs, ms, mt).float()
                        tgt = torch.sigmoid(zt / args.subset_tau)
                        terms["subset"] = (torch.nn.functional.binary_cross_entropy_with_logits(zs, tgt),
                                           args.subset_distill)
                    if rbank is not None:
                        gsel = Gfit[sel]
                        if args.rank_shuffle:
                            # Permute grades ACROSS STUDIES, independently per label. The marginal grade
                            # distribution is untouched, so the pair count, the loss scale and the
                            # gradient path are all preserved -- only the correspondence to the image is
                            # destroyed. Anything the arm still gains is not ranking information.
                            gsel = np.stack([_RNG.permutation(gsel[:, j]) for j in range(gsel.shape[1])], 1)
                        gr = torch.from_numpy(np.ascontiguousarray(gsel)).to(dev)
                        terms["rank"] = (rbank.loss(z.float(), gr, w), args.rank_lambda)
                        # push AFTER scoring so the live batch is never ranked against itself
                        rbank.push(z.float(), gr, w)
                    if elr is not None:
                        # ELR (Liu et al. 2020, binary form): target = EMA of this study's own detached predictions; the
                        # SAM second pass reuses the first pass's target (`elr_t`), so the buffer moves once per step.
                        t_use = elr.blended(sel, torch.sigmoid(z.float())) if elr_t is None else elr_t
                        terms["elr"] = (elr_term(z, t_use, w), args.elr_lambda)
                    main = None
                    if args.loss != "bce":
                        # the MAIN head term only; auxiliary terms (branch / subset / xview / rank) keep their BCE
                        if args.loss == "aucm":
                            nb_, mix_ = aucm(z, y, w), args.aucm_bce_mix
                        elif args.loss == "gce":
                            nb_, mix_ = gce_loss(z, y, w, args.gce_q), args.gce_bce_mix
                        else:
                            nb_, mix_ = asl_loss(z, y, w, args.asl_gneg, args.asl_gpos, args.asl_clip), 0.0
                        main = nb_ if mix_ <= 0 else (1.0 - mix_) * nb_ + mix_ * bce
                    loss = bce if main is None else main
                    for tv_, lam in terms.values():
                        loss = loss + lam * tv_
                return {"terms": terms, "bce": bce, "loss": loss,
                        "main": main if args.loss != "bce" else None,
                        "elr_t": t_use if elr is not None else None}

            out_ = _fwd()
            terms, bce, loss = out_["terms"], out_["bce"], out_["loss"]
            # Audited TWICE on the first epoch. At step 0 a term that depends on accumulated
            # state reads exactly 0 and the audit says nothing about it -- the ranking bank is
            # empty until the first push, so its scale is only visible once it has filled.
            if terms and ep == 0 and nstep in (0, 50):
                # Loss-scale audit, per nn-forensics: every term must be compared in the same
                # units before any conclusion is drawn from a lambda value. A term at 0.1% of
                # the BCE is not being tested, and one at 300% is not an auxiliary.
                b0v = float(bce.detach())
                parts = "  ".join(
                    f"{nm} {float(tv_.detach()):.4f} (lam*{nm} is "
                    f"{lam * float(tv_.detach()) / max(b0v, 1e-9):.1%} of bce)"
                    for nm, (tv_, lam) in terms.items())
                log(f"  loss scales @step{nstep}: bce {b0v:.4f}  {parts}")
            if out_["main"] is not None and ep == 0 and nstep in (0, 50):
                log(f"  loss scales @step{nstep}: main {args.loss} {float(out_['main'].detach()):.4f}  "
                    f"(reference weighted bce {float(bce.detach()):.4f}, not in the loss unless mixed)")
            opt.zero_grad(set_to_none=True)
            if aucm is not None:
                aucm.alpha.grad = None                     # alpha is outside the optimiser: zero its grad by hand
            scaler.scale(loss).backward()
            if sam_params is not None:
                _pert = sam_perturb(sam_params, args.sam_rho, scaler.get_scale() if scaler.is_enabled() else 1.0)
                if _pert is not None:
                    opt.zero_grad(set_to_none=True)
                    if aucm is not None:
                        aucm.alpha.grad = None
                    out2_ = _fwd(elr_t=out_["elr_t"])
                    scaler.scale(out2_["loss"]).backward()
                    sam_restore(sam_params, _pert[0])
                    obj_acc.setdefault("sam_grad_norm", []).append(_pert[1])
                    obj_acc.setdefault("sam_loss_perturbed", []).append(float(out2_["loss"].detach()))
                    obj_acc.setdefault("sam_two_pass_frac", []).append(1.0)
                else:
                    obj_acc.setdefault("sam_two_pass_frac", []).append(0.0)
            if qmix_on:
                model.set_query_mixup(None)
            if elr is not None and bool(torch.isfinite(out_["elr_t"]).all()):
                elr.commit(sel, out_["elr_t"])
            if out_["main"] is not None:
                obj_acc.setdefault(f"loss_main_{args.loss}", []).append(float(out_["main"].detach()))
                obj_acc.setdefault("loss_bce_reference", []).append(float(bce.detach()))
            if elr is not None:
                obj_acc.setdefault("elr_raw", []).append(float(terms["elr"][0].detach()))
                obj_acc.setdefault("elr_frac_bce", []).append(
                    args.elr_lambda * float(terms["elr"][0].detach()) / max(float(bce.detach()), 1e-9))
            scaler.unscale_(opt)
            if xaux is not None:
                # pre-clip, post-unscale gradient norms: shared blocks 6-11, in-model xview modules, aux modules
                g_blk, g_xv = xview.grad_norm(xv_blk_params), xview.grad_norm(xv_new_params)
                g_aux = float(torch.nn.utils.clip_grad_norm_(list(xaux.modules.parameters()), 5.0)) \
                    if len(xaux.modules) else 0.0
            if ordinal is not None:
                torch.nn.utils.clip_grad_norm_(ordinal.parameters(), 5.0)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gn) or (xaux is not None and not np.isfinite(g_aux)):
                skipped += 1
                opt.zero_grad(set_to_none=True); scaler.update(); sched.step(); continue
            _gscale = scaler.get_scale() if (aucm is not None and scaler.is_enabled()) else 1.0
            scaler.step(opt); scaler.update(); sched.step()
            if aucm is not None:
                aucm.ascend_alpha(args.aucm_alpha_lr, _gscale)
            if ema is not None:
                ema.update(model)
            tot += float(loss.item()); nstep += 1
            if xaux is not None:
                xaux.after_step()
                xaux.log_terms(bce, terms)
                xaux.acc("xv_gn_blocks6_11", g_blk)
                xaux.acc("xv_gn_total_model", float(gn))
                if xv_new_params:
                    xaux.acc("xv_gn_new_in_model", g_xv)
                if len(xaux.modules):
                    xaux.acc("xv_gn_aux", g_aux)
                xv_step += 1
                if xv_step % 25 == 1:
                    srow = {"step": xv_step, "epoch": ep + 1, "loss": float(loss.item()), "gnorm": float(gn),
                            "clipped": bool(float(gn) > 5.0), "lr": opt.param_groups[0]["lr"],
                            "g__blocks6_11": g_blk}
                    if xv_new_params:
                        srow["g__xv_in_model"] = g_xv
                    if len(xaux.modules):
                        srow["g__xv_aux"] = g_aux
                    srow.update({f"t__{k_}": float(v_[0].detach()) for k_, v_ in terms.items()})
                    with (args.out / f"fold{fold}_steps.jsonl").open("a") as fh:
                        fh.write(json.dumps(srow) + "\n")

        pv, nb_v = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
        d = macro_auc(yv, pv)
        d_live, pv_live, ema_sel = d, pv, False
        if ema is not None:
            # The EMA is SCORED, never assumed: a run that picks the EMA and a run where the EMA is worse look
            # identical in the aggregate unless both numbers are on the record.
            pv_e, nb_e = predict(ema.module, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
            d_e = macro_auc(yv, pv_e)
            nb_v += nb_e
            if d_e > d:
                d, pv, ema_sel = d_e, pv_e, True
        fusion_row = model.fusion_report()           # gate means over the HOLDOUT pass only
        pt, nb_t = predict(model, C, ND, META, M, tr[:args.train_metric_n], dev,
                           args.eval_batch or args.batch, args.k_eval, xaux=xaux)
        model.fusion_report()                        # discard the train-subset pass
        t_auc = macro_auc(ytr[:args.train_metric_n], pt)
        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d, "train": t_auc,
               "skipped_steps": skipped, "nonfinite_preds": nb_v + nb_t}
        if ema is not None:
            row.update(holdout_live=d_live, holdout_ema=d_e, ema_selected=ema_sel,
                       ema_minus_live=d_e - d_live, ema_alpha=ema._alpha(), ema_steps=ema.step)
        # Gate-collapse readout. The specific way this architecture fails is the branch being
        # IGNORED -- the gate drifting to ~0 while the pre-trained CLS path carries the fit --
        # which looks identical to "the idea does not help" in the aggregate metric. Logging it
        # every epoch is what distinguishes the two afterwards.
        row.update(gate_report(model))
        row.update(fusion_row)
        if model._flora_by_block:
            # adapter diagnostics: RMS of each group's B over every wrapped layer (0 = that group never moved)
            with torch.no_grad():
                mods = [m for ms in model._flora_by_block.values() for m in ms]
                for gi, gn in enumerate(("sag", "cor", "ax")):
                    row[f"flora_B_plane_{gn}"] = float(torch.stack([m.flora_Bp[gi].pow(2).mean() for m in mods]).mean().sqrt())
                for gi, gn in enumerate(("fs_fluid", "t1", "nonfs_fluid")):
                    row[f"flora_B_contrast_{gn}"] = float(torch.stack([m.flora_Bc[gi].pow(2).mean() for m in mods]).mean().sqrt())
                row["flora_A_rms"] = float(torch.stack([m.flora_A.pow(2).mean() for m in mods]).mean().sqrt())
        if model.slice_stem is not None:
            # nn-forensics: movement from the identity-triplet init (EMA weights are what gets scored when EMA is on)
            for tag_, mod_ in (("live", model), ("ema", ema.module if ema is not None else None)):
                if mod_ is None:
                    continue
                st_ = mod_.slice_stem
                w_ = st_.weight.detach().float().cpu()
                w0_ = SliceCombiner(st_.n_slices).weight.detach().float()     # identity-triplet init
                row[f"slice_stem_{tag_}_w"] = [[round(float(v), 5) for v in r_] for r_ in w_.tolist()]
                row[f"slice_stem_{tag_}_b"] = [round(float(v), 5) for v in st_.bias.detach().float().cpu().tolist()]
                row[f"slice_stem_{tag_}_dW_rel"] = float((w_ - w0_).norm() / w0_.norm())
        if model.vit_adapter is not None:
            # injector scale: gamma RMS per interaction and ||gamma*inj|| / ||patch|| of the last training batch
            row.update(model.vit_adapter.diagnostics())
        if xaux is not None:
            # frozen hard cohort per epoch + the xview diagnostics (aux loss scales vs BCE, grad norm into
            # blocks 6-11, neighbour attention mass, residual scale, anchor coverage, geometry ms)
            row["hard"] = macro_auc(yv[xv_is_hard], pv[xv_is_hard]) if xv_is_hard.any() else None
            row["typical"] = macro_auc(yv[~xv_is_hard], pv[~xv_is_hard])
            row.update(xaux.epoch_report())
        if obj_acc or aucm is not None or elr is not None:
            row.update({f"obj_{k_}": float(np.mean(v_)) for k_, v_ in obj_acc.items() if v_})
            obj_acc = {}
            if aucm is not None:
                row.update(aucm.report())
            if elr is not None:
                row["elr_buffer_coverage"] = elr.coverage()
            log("  objective terms epoch " + str(ep + 1) + ": " + "  ".join(
                f"{k_}={v_:.4g}" for k_, v_ in row.items()
                if k_.startswith(("obj_", "aucm_", "elr_")) and isinstance(v_, float)))
        with (args.out / f"fold{fold}_curve.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if xaux is not None:
            from lift3d.run_report import write_report
            try:
                write_report(args.out)
            except Exception as exc:     # a report bug must not cost the GPU run: logged loudly, run continues
                log(f"  REPORT FAILED fold {fold} epoch {ep + 1}: {type(exc).__name__}: {exc}")
        log(f"  fold {fold} epoch {ep + 1}/{args.epochs}  loss {row['loss']:.4f}  "
            f"holdout {d:.4f}  train {t_auc:.4f}"
            + (f"  SKIPPED {skipped}" if skipped else "")
            + (f"  stem dW_rel {row['slice_stem_live_dW_rel']:.4f} w {row['slice_stem_live_w']}"
               if model.slice_stem is not None else ""))

        if args.full_data or args.swa_only:
            if args.swa_start <= ep + 1 <= args.swa_end:
                # With EMA on, the window averages the EMA weights, not the live ones. Reason: a full-data run has
                # NO holdout, so the stopping epoch cannot be validated and must be chosen from the fold runs'
                # peak epochs. The EMA (alpha 0.999 ~ a 1-epoch memory) is what the fold runs measured as better,
                # and the 9-epoch window is what makes the choice robust to picking the wrong epoch. Using both is
                # one smoother average of the same trajectory, not two competing schemes.
                cur = (ema.module if ema is not None else model).state_dict()
                if swa_state is None:
                    swa_state = {k: (v.detach().float().cpu().clone() if v.is_floating_point()
                                     else v.detach().cpu().clone()) for k, v in cur.items()}
                    swa_n = 1
                else:
                    swa_n += 1
                    for k, v in cur.items():
                        if v.is_floating_point():
                            swa_state[k].mul_((swa_n - 1) / swa_n).add_(v.detach().float().cpu(),
                                                                         alpha=1.0 / swa_n)
                        else:
                            swa_state[k] = v.detach().cpu().clone()
                swa_last = ep + 1
                log(f"  weight average: added epoch {ep + 1} ({swa_n} epoch(s) averaged"
                    f"{', from the EMA weights' if ema is not None else ''})")
        for w in mw_windows:
            if w[0] <= ep + 1 <= w[1]:
                # Same source as the --swa-only window: the EMA weights when EMA is on.
                cur = (ema.module if ema is not None else model).state_dict()
                mw_n[w] += 1
                if mw_state[w] is None:
                    mw_state[w] = {k: (v.detach().float().cpu().clone() if v.is_floating_point()
                                       else v.detach().cpu().clone()) for k, v in cur.items()}
                else:
                    for k, v in cur.items():
                        if v.is_floating_point():
                            mw_state[w][k].mul_((mw_n[w] - 1) / mw_n[w]).add_(v.detach().float().cpu(),
                                                                             alpha=1.0 / mw_n[w])
                        else:
                            mw_state[w][k] = v.detach().cpu().clone()
        if args.topk_avg > 0 and not args.full_data and (len(topk) < args.topk_avg or d > topk[-1][0]):
            src_k = ema.module if ema_sel else model
            topk.append((float(d), ep + 1, {k: v.detach().cpu().clone() for k, v in src_k.state_dict().items()}))
            topk.sort(key=lambda r: -r[0])
            del topk[args.topk_avg:]
        if (args.swa_only or not args.full_data) and d > best:
            best, best_ep, best_pv = d, ep + 1, pv.copy()
            src = ema.module if ema_sel else model
            best_state = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
            # Persist on every new best, not at the end of the fold. Two runs were killed
            # mid-fold today and left a curve but no checkpoint and no held-out predictions,
            # which meant re-running a fold purely to recover artifacts we had already paid
            # the GPU time for. ~90 MB written a dozen times a fold is a trivial price.
            save_fold_artifacts(args, fold, uids, va, best_state, best_pv, yv,
                                best, best_ep)
        if args.resume:
            # Written every epoch, best or not — the point is to restart from HERE, not from the
            # last improvement. best_state is deliberately excluded: `best.pt` already holds it,
            # and duplicating a 2.6 GB encoder state every epoch is not worth the I/O.
            tmp = ckpt.with_suffix(".tmp")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": ep + 1, "best": best, "best_ep": best_ep, "best_pv": best_pv,
                        "np_state": np.random.get_state(), "torch_state": torch.get_rng_state(),
                        "rng_state": _RNG.bit_generator.state,
                        "backbone": args.backbone, "epochs": args.epochs,
                        "swa_state": swa_state if args.full_data else None,
                        "swa_n": swa_n, "swa_last": swa_last,
                        **({"ema": ema.state_dict()} if ema is not None else {}),
                        **({"xview_aux": xaux.state_dict()} if xaux is not None else {}),
                        # classification-SOTA arms (keys absent when off, so a default resume.pt is unchanged)
                        **({"aucm": aucm.state_dict()} if aucm is not None else {}),
                        **({"elr": elr.state_dict()} if elr is not None else {}),
                        **({"qmix_rng": qmix_rng.bit_generator.state} if qmix_rng is not None else {})}, tmp)
            tmp.replace(ckpt)          # atomic: a kill mid-write cannot corrupt the checkpoint

        if args.full_data:
            if ep + 1 >= args.swa_end:
                log(f"  full-data: reached --swa-end {args.swa_end}, stopping")
                break
        elif mw_windows:
            # Early stopping is off: a late window must be filled even after the peak, that is the point.
            if ep + 1 >= max(b for _, b in mw_windows):
                log(f"  --swa-windows: reached the last window end {ep + 1}, stopping")
                break
        elif args.patience and (ep + 1) - best_ep >= args.patience:
            # The fold-1 probe peaked at 17 and spent the next 10 epochs drifting DOWN while
            # train climbed 0.92 -> 0.96. Past the peak this schedule only memorises, so the
            # remaining epochs buy nothing and cost half the wall clock.
            log(f"  fold {fold}: early stop at epoch {ep + 1} "
                f"({args.patience} epochs since best {best:.4f} @ep{best_ep})")
            break

    if args.full_data:
        if swa_state is None:
            raise SystemExit(f"full-data run ended before --swa-start {args.swa_start}: no weight average")
        ref = model.state_dict()
        avg = {k: (v.to(ref[k].dtype) if v.is_floating_point() else v) for k, v in swa_state.items()}
        model.load_state_dict(avg)
        # `xaux=` is not optional here: an in-network xview arm (the query rows) needs per-token geometry, and
        # without it this call raises "needs xgeo". It was never hit before 2026-09-18 because --full-data was
        # refused for every xview arm; narrowing that guard to the query rows exposed it.
        pv, _ = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
        best, best_ep, best_pv = macro_auc(yv, pv), swa_last, pv
        best_state = {k: v.detach().cpu().clone() for k, v in avg.items()}
        log(f"  FULL-DATA: averaged {swa_n} epoch(s) ({args.swa_start}-{swa_last}); IN-SAMPLE fold-{fold} AUC "
            f"{best:.4f} (trained on these studies -- NOT a held-out score)")
    if args.swa_only:
        # THE MEASUREMENT: score the averaged window on the SAME holdout as the val-optimal
        # checkpoint, so the two differ only in which weights are used. This is what separates
        # "full-data members are better because they see 100% of studies" from "...because they
        # ship an averaged checkpoint" -- the +0.017 between 56174562 and 56177732 conflates both.
        if swa_state is None:
            raise SystemExit(f"--swa-only ended before --swa-start {args.swa_start}: no average")
        ref = model.state_dict()
        avg = {k: (v.to(ref[k].dtype) if v.is_floating_point() else v) for k, v in swa_state.items()}
        keep = {k: v.detach().cpu().clone() for k, v in ref.items()}
        model.load_state_dict(avg)
        pv_swa, _ = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
        d_swa = macro_auc(yv, pv_swa)
        model.load_state_dict(keep)
        log(f"  SWA-ONLY: averaged {swa_n} epoch(s) ({args.swa_start}-{swa_last}) -> HELD-OUT "
            f"fold-{fold} AUC {d_swa:.4f}  vs val-optimal best.pt {best:.4f} @ep{best_ep}  "
            f"delta {d_swa - best:+.4f}")
        (args.out / f"swa_only_fold{fold}.json").write_text(json.dumps(
            {"fold": fold, "swa_auc": d_swa, "best_auc": best, "best_epoch": best_ep,
             "swa_window": [args.swa_start, swa_last], "n_averaged": swa_n,
             "delta": d_swa - best}, indent=1))
        if d_swa > best:
            log("  the AVERAGE beats the val-optimal checkpoint; shipping the average")
            best, best_ep, best_pv = d_swa, swa_last, pv_swa
            best_state = {k: v.detach().cpu().clone() for k, v in avg.items()}

    if mw_windows:
        ref = model.state_dict()
        keep = {k: v.detach().cpu().clone() for k, v in ref.items()}
        res = []
        for w in mw_windows:
            if mw_state[w] is None:
                raise SystemExit(f"--swa-windows: window {w[0]}-{w[1]} received no epochs")
            model.load_state_dict({k: (v.to(ref[k].dtype) if v.is_floating_point() else v)
                                   for k, v in mw_state[w].items()})
            pv_w, _ = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
            d_w = macro_auc(yv, pv_w)
            res.append({"window": list(w), "n_averaged": mw_n[w], "auc": d_w, "delta_vs_best": d_w - best})
            log(f"  SWA WINDOW {w[0]}-{w[1]} ({mw_n[w]} epochs) -> HELD-OUT fold-{fold} AUC {d_w:.4f}  "
                f"vs val-optimal {best:.4f} @ep{best_ep}  delta {d_w - best:+.4f}")
        model.load_state_dict(keep)
        # best.pt / preds stay the val-optimal checkpoint: the windows are a measurement, not a selection.
        (args.out / f"swa_windows_fold{fold}.json").write_text(json.dumps(
            {"fold": fold, "best_auc": best, "best_epoch": best_ep, "windows": res}, indent=1))

    if best_state is None and best_ep > 0:
        # Resumed and never beat the pre-resume best: the artifacts for it are already on disk.
        best_state = torch.load(args.out / f"fold{fold}" / "best.pt",
                                map_location="cpu", weights_only=False)["model"]
    df = save_fold_artifacts(args, fold, uids, va, best_state, best_pv, yv, best, best_ep)
    final_k = {}
    for kf in _final_ks(args):
        # User rule 2026-10-11: more eval windows read better (gelada fold 0: k6 0.8796 -> k16 0.8826 -> k22 0.8828),
        # so the val-optimal checkpoint is re-scored at each k_eval in --final-k-eval and those reads are reported
        # alongside. Selection stays at --k-eval (per-epoch validation cost unchanged). Studies per forward are scaled
        # down so each pass holds about as many triplets as the per-epoch eval. A failure here is logged and the run's
        # artifacts (already written above) stand: this is a measurement of a finished fold, never a reason to lose it.
        if best_state is None:
            break
        try:
            model.load_state_dict(best_state)
            fb = max(1, (args.eval_batch or args.batch) * args.k_eval // kf)
            pk, _ = predict(model, C, ND, META, M, va, dev, fb, kf, xaux=xaux)
            dk = macro_auc(yv, pk)
            dfk = df.copy()
            for j, tgt in enumerate(TARGETS):
                dfk[f"pred__{tgt}"] = pk[:, j]
            dfk.to_csv(args.out / f"fold{fold}" / f"preds_val_k{kf}.csv", index=False)
            final_k[f"best_holdout_k{kf}"] = float(dk)
            log(f"  fold {fold}: val-optimal best.pt @ k_eval {kf}: {dk:.4f}  (selected at k_eval {args.k_eval}: "
                f"{best:.4f}, delta {dk - best:+.4f})")
        except Exception as exc:
            log(f"  FINAL-K re-score FAILED fold {fold} (k_eval {kf}): "
                f"{'GPU memory' if isinstance(exc, torch.cuda.OutOfMemoryError) else type(exc).__name__} -- "
                f"best.pt / preds_val.csv are unaffected; re-score with --eval-ckpt")
            torch.cuda.empty_cache()
    topk_res = {}
    if topk:
        # --topk-avg: uniform weight average of the K best epochs' (scored) states. A measurement next to the
        # val-optimal checkpoint: best.pt / preds_val.csv stay the single best epoch.
        ref = model.state_dict()
        avg = {}
        for k_, v_ in ref.items():
            if v_.is_floating_point():
                avg[k_] = (sum(st[k_].double() for _, _, st in topk) / len(topk)).to(v_.dtype)
            else:
                avg[k_] = topk[0][2][k_]          # integer buffers: the best epoch's
        model.load_state_dict(avg)
        del avg
        eps_k = [e for _, e, _ in topk]
        pk, nb_k = predict(model, C, ND, META, M, va, dev, args.eval_batch or args.batch, args.k_eval, xaux=xaux)
        dk = macro_auc(yv, pk)
        dfk = df.copy()
        for j, tgt in enumerate(TARGETS):
            dfk[f"pred__{tgt}"] = pk[:, j]
        dfk.to_csv(args.out / f"fold{fold}" / "preds_val_topk.csv", index=False)
        topk_res = {"best_holdout_topk": float(dk), "topk_epochs": eps_k,
                    "topk_scores": [float(sc) for sc, _, _ in topk], "topk_nonfinite": int(nb_k)}
        _ck = ""
        if xaux is not None and xv_is_hard.any():
            topk_res["topk_hard"] = float(macro_auc(yv[xv_is_hard], pk[xv_is_hard]))
            topk_res["topk_typical"] = float(macro_auc(yv[~xv_is_hard], pk[~xv_is_hard]))
            _ck = f"  hard {topk_res['topk_hard']:.4f} typical {topk_res['topk_typical']:.4f}"
        log(f"  fold {fold}: TOP-{len(topk)} AVERAGE (epochs {eps_k}) @ k_eval {args.k_eval}: {dk:.4f}  "
            f"vs val-optimal {best:.4f} @ep{best_ep}  delta {dk - best:+.4f}{_ck}")
        for kf in _final_ks(args):
            # same failure policy as the val-optimal final-k reads above
            try:
                fb = max(1, (args.eval_batch or args.batch) * args.k_eval // kf)
                pkk, _ = predict(model, C, ND, META, M, va, dev, fb, kf, xaux=xaux)
                dkk = macro_auc(yv, pkk)
                dfk = df.copy()
                for j, tgt in enumerate(TARGETS):
                    dfk[f"pred__{tgt}"] = pkk[:, j]
                dfk.to_csv(args.out / f"fold{fold}" / f"preds_val_topk_k{kf}.csv", index=False)
                topk_res[f"best_holdout_topk_k{kf}"] = float(dkk)
                log(f"  fold {fold}: TOP-{len(topk)} AVERAGE @ k_eval {kf}: {dkk:.4f}  (val-optimal @ k{kf}: "
                    f"{final_k.get(f'best_holdout_k{kf}', float('nan')):.4f})")
            except Exception as exc:
                log(f"  TOPK FINAL-K re-score FAILED fold {fold} (k_eval {kf}): "
                    f"{'GPU memory' if isinstance(exc, torch.cuda.OutOfMemoryError) else type(exc).__name__}: {exc}")
                torch.cuda.empty_cache()
        topk.clear()
    log(f"  fold {fold}: BEST {best:.4f} @ep{best_ep}  ({time.time() - t0:.0f}s)")
    del model, opt, sched, scaler, best_state
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {"fold": fold, "best_holdout": best, "best_epoch": best_ep,
            "n_holdout": int(len(va)), **final_k, **topk_res}, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-batch", type=int, default=0,
                    help="studies per eval forward (fp32, all triplets); 0 = --batch. CoAtNet-2 @384 (dama) OOMs at 4")
    ap.add_argument("--encoder-img", type=int, default=0,
                    help="resize the cached triplets to this many px right before the encoder (0 = no resize). "
                         "384 gives a patch-16 encoder (DINOv3) the same 24x24 token grid as DINOv2-14 at 336, "
                         "which the per-token geometry of the anchored arms requires (docs/analysis_d4_blend.md)")
    ap.add_argument("--backbone", default="efficientnet_b3",
                    help="timm name, radio:<version>, or tips:<hf repo or local snapshot dir>")
    ap.add_argument("--backbone2", default="",
                    help="second encoder for window-MIL fusion (with --fusion); frozen encoders only")
    ap.add_argument("--fusion", default="", choices=["", "cat", "sum", "gate", "film"],
                    help="per-window fusion of --backbone and --backbone2 patch tokens")
    ap.add_argument("--fusion-aux", type=float, default=0.0,
                    help="weight of each per-branch window-MIL loss (sum/gate only)")
    ap.add_argument("--fusion-drop", type=float, default=0.0,
                    help="branch dropout: fraction of series that see one encoder only (sum/gate)")
    ap.add_argument("--meta", type=int, default=1)
    ap.add_argument("--k-train", type=int, default=4)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--final-k-eval", default="16,22",
                    help="comma list: after training, re-score the val-optimal best.pt at each k_eval and write "
                         "fold{k}/preds_val_k{K}.csv (user rule 2026-10-11: k16 and k22 are reported reads). "
                         "Selection stays at --k-eval; '' or 0 disables; values == --k-eval are skipped")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--unfreeze-last", type=int, default=0)
    ap.add_argument("--train-only", default="",
                    help="comma-separated parameter-name prefixes; everything else is frozen "
                         "(applied AFTER --init-from and --unfreeze-last). For 'add module X on "
                         "top of a trained checkpoint' probes: e.g. --init-from <best.pt> "
                         "--window-depth gru --train-only depth. NOTE --unfreeze-last 0 means "
                         "FULL fine-tune, not frozen -- unfreeze_last(0) returns early.")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="LoRA rank. >0 freezes the encoder entirely and adapts it with "
                         "low-rank updates instead; mutually exclusive with --unfreeze-last.")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", default=",".join(DEFAULT_TARGETS),
                    help="comma-separated Linear child names to wrap")
    ap.add_argument("--lora-dora", action="store_true",
                    help="DoRA: adapt direction only, keep a learnable magnitude per row")
    ap.add_argument("--lora-plain-scaling", action="store_true",
                    help="use alpha/r instead of rsLoRA's alpha/sqrt(r)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="with --lora-r: activation checkpointing over the encoder blocks (LoRA trains every block, "
                         "so backward otherwise keeps all 12 blocks' activations)")
    ap.add_argument("--lora-wd", type=float, default=None,
                    help="weight decay of the LoRA/encoder groups only (default: the project's 0.02). AnyMC3D: 1e-5")
    ap.add_argument("--lora-lr-ratio", type=float, default=16.0,
                    help="LoRA+: lr(B) = ratio * lr(A). 0 disables the split.")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--pos-k", type=int, default=0,
                    help="slice-position embedding over the triplet axis; must be >= k_eval")
    ap.add_argument("--slot-attn", type=int, default=0,
                    help="transformer layers over the 6 slot tokens; 0 = masked mean only")
    ap.add_argument("--flat-pool", type=int, default=0,
                    help="replace gated attention pooling over triplets with a plain mean — "
                         "a falsifier for whether the attention is doing any work at all")
    ap.add_argument("--subset-distill", type=float, default=0.0,
                    help="`phascogale`: lambda of a subset->full distillation term. Teacher = weight-EMA copy on the "
                         "full present set (no grad); student = live model on a random subset. Needs --ema-decay.")
    ap.add_argument("--subset-keep-p", type=float, default=0.5,
                    help="probability each present series is kept in the student's subset (>=1 kept, always < full)")
    ap.add_argument("--subset-tau", type=float, default=0.5,
                    help="teacher sharpening temperature: target = sigmoid(teacher_logit / tau); < 1 sharpens")
    ap.add_argument("--grade-weight", type=float, default=0.0,
                    help="`NEXT_STEPS_ordinal.md` fallback 2: scale each cell's BCE weight by "
                         "1 + gamma*|grade - label mean|, renormalised per label so the mean "
                         "training weight is unchanged. Keeps the soft targets; only the gradient "
                         "DENSITY changes, which separates that effect from CORAL's calibration-"
                         "freedom claim. 0 disables.")
    ap.add_argument("--rank-lambda", type=float, default=0.0,
                    help="`kipunji`: weight of a PAIRWISE RANKING term, the direct surrogate for macro AUC "
                         "(AUC is P(score_pos > score_neg)). Unlike BCE it has no fixed point, so it does not "
                         "resist separating two studies that share a published grade. Pairs come from the "
                         "GRADES, so mild-vs-severe is a valid constraint even between two positives. 0 disables.")
    ap.add_argument("--rank-shuffle", action="store_true",
                    help="CONTROL for --rank-lambda: shuffle the grades used to form pairs, so the ordering\n"
                         "constraint carries no information while the term keeps its shape, scale and gradient\n"
                         "path. If the arm gains WITH shuffled grades it is regularisation, not ranking -- the\n"
                         "same control that proved report-text distillation was content (shuffled sat BELOW no\n"
                         "distillation at -0.0042).")
    ap.add_argument("--rank-bank", type=int, default=256,
                    help="studies kept in the detached memory bank the live batch is ranked against. Batch 4 "
                         "gives at most 6 pairs per label on its own, and none at all when a batch has no grade "
                         "variation for that label.")
    ap.add_argument("--series-pool", default="max", choices=["max", "lse", "top2"],
                    help="how per-series probabilities combine into the study score. `max` is the production "
                         "readout and the default. `lse` learns a temperature (starts AT the max, so it is a "
                         "strict generalisation); `top2` averages the two best present series. The hard max "
                         "cannot see AGREEMENT across series, which is the evidence this tests for.")
    ap.add_argument("--window-topk-eval", type=int, default=0,
                    help="INFERENCE-TIME override of the top-k window pool size. k=32 was fixed early in the "
                         "campaign and never swept. The pool probe measured the 32nd window at 0.1756 against "
                         "the 1st at 0.3985, a 56%% drop, so the tail of the pool may be averaging in noise. "
                         "0 keeps the trained value.")
    ap.add_argument("--window-tri-cap", type=int, default=0,
                    help="INFERENCE-TIME: cap how many of the top-k windows may come from any one triplet. "
                         "Measured motivation: 52%% of the top-32 currently come from a SINGLE triplet vs 17%% "
                         "if spread evenly, so the 32 instances are far from independent. The smallest cap "
                         "that still fills k is ceil(k/n_triplets) = 6 at k=32, k_eval=6; smaller values "
                         "shrink the effective k instead of spreading it. 0 disables.")
    ap.add_argument("--eval-rotate", type=float, default=0.0,
                    help="with --eval-ckpt: rotate the xview token geometry by this many degrees about the "
                         "superior-inferior axis before scoring. GEOMETRY-CONSISTENT TTA for the anchored arm, "
                         "which refuses a pixel transform because its anchors are fixed in patient mm. Tokens "
                         "and anchors stay in one frame, so the query attention's distance bias stays valid.")
    ap.add_argument("--eval-ckpt", type=Path, default=None,
                    help="EVAL ONLY: load this checkpoint and score it on --folds through the trainer's own "
                         "predict/xaux path, then exit. No training. Use for checkpoint comparisons that must "
                         "not drift from the training eval path.")
    ap.add_argument("--eval-limit", type=int, default=0,
                    help="--eval-ckpt only: score the first N holdout studies (CPU parity checks); 0 = all")
    ap.add_argument("--soup-encoder", type=Path, default=None,
                    help="with --eval-ckpt: average this second checkpoint's `encoder.*` tensors into the "
                         "loaded ones (TRUNK SOUP). Heads are left alone -- they sit at ~1.0 relative drift "
                         "between seeds, which is what sinks a whole-model soup.")
    ap.add_argument("--soup-all", action="store_true",
                    help="with --soup-encoder: average EVERY tensor, not just the encoder. This is the control "
                         "that should reproduce the 2026-08-17 whole-model soup failure.")
    ap.add_argument("--eval-tag", default="",
                    help="name for the eval output file; defaults to the checkpoint's run dir")
    ap.add_argument("--ordinal", type=int, default=0,
                    help="CORAL ordinal supervision on the 5 published report GRADES instead of soft-target BCE "
                         "on their numeric values. The model keeps ONE logit per finding; K-1 learned monotone "
                         "thresholds per finding supervise P(grade > k) with hard targets, so the loss constrains "
                         "the ORDER of the grades and not their calibration (measured wrong: grade 0.68 has a gold "
                         "positive rate of 0.378). Training-only — ranking by the logit is unchanged, so the "
                         "packaged checkpoint and every deploy path are identical to the control's.")
    ap.add_argument("--series-moments", type=int, default=0,
                    help="`dunnart`: pool series tokens by mean AND std across present series (HeMIS), "
                         "through a zero-initialised head. CLS path only.")
    ap.add_argument("--label-q", type=int, default=0,
                    help="per-label evidence routing: N attention heads over 12 label "
                         "queries cross-attending the 6 slot tokens. 0 disables.")
    ap.add_argument("--mirror-p", type=float, default=0.0,
                    help="probability of mirroring a study to the opposite knee, swapping "
                         "the medial/lateral label pairs. Breaks the positional shortcut the "
                         "left-knee normalisation hands the four side-defined labels.")
    ap.add_argument("--mirror-swap", type=int, default=1, choices=[0, 1],
                    help="with --mirror-p: 1 = swap the medial/lateral label pairs on a mirrored study (the original "
                         "arm); 0 = keep every label, the anatomical mirror of the 0.949 notebook (uakari)")
    ap.add_argument("--eval-mirror", type=int, default=0, choices=[0, 1],
                    help="--eval-ckpt only: average the plain and the anatomically mirrored view (no label swap); "
                         "pixel-only, refused for xview arms")
    ap.add_argument("--mirror-geom", default="negate", choices=["negate", "reorder"],
                    help="xview query arms, with --mirror-p / --eval-mirror: token geometry of a mirrored study. "
                         "negate = permute with the pixels AND negate canonical U (the original anchored mirror: "
                         "mirrored medial anatomy sits on the lateral anchors); reorder = permute only, every token "
                         "keeps the canonical position of the anatomy it shows (xview.mirror_token_geometry)")
    ap.add_argument("--pos-weight", type=int, default=0, choices=[0, 1],
                    help="1 = main-loss BCE pos_weight per finding = n_neg / n_pos of the TRAINING fold's targets "
                         "(soft: positives = sum of targets), multiplied with the per-cell weights")
    ap.add_argument("--pos-weight-clip", type=float, default=10.0,
                    help="with --pos-weight 1: upper clip of the per-finding pos_weight (<= 0: no clip)")
    ap.add_argument("--topk-avg", type=int, default=0,
                    help="K > 0: after training, average the weights of the K best epochs by holdout (the scored "
                         "state, EMA when selected), score it at --k-eval and each --final-k-eval k, write "
                         "fold{k}/preds_val_topk[_k{K}].csv. best.pt / preds_val.csv stay the val-optimal epoch")
    ap.add_argument("--factor-lora-r", type=int, default=0,
                    help="grouped series adapters (NEXT_STEPS_series_adapters.md, zebu): rank of the per-(plane, "
                         "contrast) low-rank updates on the last --unfreeze-last blocks; 0 = off")
    ap.add_argument("--factor-lora-alpha", type=float, default=16.0)
    ap.add_argument("--factor-lora-lr", type=float, default=1e-4, help="lr of the shared A")
    ap.add_argument("--factor-lora-lr-ratio", type=float, default=16.0, help="B lr = A lr x this (LoRA+)")
    ap.add_argument("--factor-lora-targets", default="qkv,proj,fc1,fc2")
    ap.add_argument("--vit-adapter", type=int, default=0, choices=(0, 1),
                    help="ViT-Adapter (src/dualstage/vit_adapter.py): conv spatial prior + injector/extractor "
                         "interactions in the ViT block loop, zero-init injectors (step 0 == plain encoder); "
                         "always trainable, outside --unfreeze-last. 0 = off (default, byte-identical)")
    ap.add_argument("--vit-adapter-lr", type=float, default=1e-4, help="lr of every ViT-Adapter parameter")
    ap.add_argument("--vit-adapter-blocks", default="0,3,6,9",
                    help="block indices an injector runs BEFORE; an extractor runs at the end of every group but "
                         "the last")
    ap.add_argument("--vit-adapter-dim", type=int, default=256, help="adapter width (8 heads, 3x3 neighbourhood)")
    ap.add_argument("--slice-stem", type=int, default=0,
                    help="learned slice combiner (NEXT_STEPS_beyond_0950.md 7.1): each window reads N (odd, e.g. 5/7) "
                         "neighbouring slices from the same cache and a 1x1xN linear mix folds them into the 3 encoder "
                         "channels, initialised to the current triplet exactly (step 0 == flag off). 0 = off (default)")
    ap.add_argument("--slice-stem-lr", type=float, default=3e-5,
                    help="lr of the slice combiner (own group, weight decay 0)")
    ap.add_argument("--mono-slice", action="store_true",
                    help="feed the centre slice in all 3 channels instead of the (k-1, k, k+1) triplet (train AND eval)")
    ap.add_argument("--paper-aug", action="store_true",
                    help="AnyMC3D (arXiv 2512.12887) augmentation: rot +-30 p0.2, zoom 0.7-1.4 p0.2, per-series "
                         "noise/blur/brightness/contrast/low-res/gamma (paper_intensity_bag). No flips.")
    ap.add_argument("--aug-rot", type=float, default=None, help="override AUG_ROT_DEG (default 8)")
    ap.add_argument("--aug-shift", type=float, default=None, help="override AUG_SHIFT (default 0.05)")
    ap.add_argument("--aug-scale", type=float, default=None, help="override AUG_SCALE, zoom-in only (default 0.08)")
    ap.add_argument("--aug-intensity", type=float, default=None, help="override AUG_INTENSITY scale (default 0.10)")
    ap.add_argument("--erase-p", type=float, default=None, help="coarse dropout probability (default 0 = off)")
    ap.add_argument("--intensity-p", type=float, default=0.0,
                    help="per-series contrast/brightness/gamma/noise/blur probability (intensity_bag); 0 disables")
    ap.add_argument("--elastic-p", type=float, default=0.0,
                    help="per-series smooth elastic distortion probability (elastic_bag); 0 disables")
    ap.add_argument("--elastic-alpha", type=float, default=0.03,
                    help="elastic displacement sd in normalised coords (0.03 ~ 1.5 %% of the image)")
    ap.add_argument("--cutmix-p", type=float, default=0.0,
                    help="per-batch CutMix probability (cutmix_bag, same box across a study's slices); 0 disables")
    ap.add_argument("--mixup-alpha", type=float, default=0.0,
                    help="Beta(a,a) mixup on pixels AND targets; 0 disables. 0.2-0.4 typical.")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--series-set", default=None, choices=["slots", "all"],
                    help="read the EVERY-SERIES cache (--cache cache/dualstage_allseries_336px; NEXT_STEPS_series_"
                         "adapters.md): slots = the six slot series through the new loader (parity with the slot "
                         "cache), all = every series of a study with (plane, contrast) tag embeddings (reedbuck / "
                         "tapeti). Unset = the slot cache path, unchanged")
    ap.add_argument("--series-cap", type=int, default=8,
                    help="--series-set all: at most this many series per study per TRAINING step (uniform subset); "
                         "evaluation always uses every series")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-metric-n", type=int, default=250)
    ap.add_argument("--text-emb", type=Path, default=None,
                    help="directory holding emb_nolang.npy + uids.npy — enables the auxiliary "
                         "report-embedding distillation loss (TRAIN ONLY)")
    ap.add_argument("--text-lambda", type=float, default=0.2)
    ap.add_argument("--shuffle-text", action="store_true",
                    help="input-shuffle probe: randomly re-pair reports with studies. The aux "
                         "loss MUST get worse; if it does not, the term teaches nothing.")
    # ---------------------------------------------------------------- dense-branch arms ---
    # The baseline discards all 576 patch tokens and every intermediate layer. These flags
    # consume them, in ascending cost. --spatial-pool and --multi-cls need no decoder and are
    # the single-ingredient CONTROLS for the DPT hypothesis: they screen first, and if either
    # captures the gain then the decoder is not justified.
    ap.add_argument("--spatial-pool", default="", choices=["", "attn", "mean", "lse"],
                    help="A0: pool the FINAL layer's patch tokens into the triplet feature. "
                         "No decoder. 'mean' is the deliberate null control -- it is uniform "
                         "and cannot represent 'the finding is here and not there'.")
    ap.add_argument("--multi-cls", type=int, default=0,
                    help="A1: concatenate the CLS token of every --dpt-taps layer. Depth "
                         "diversity with no spatial component, and no decoder.")
    ap.add_argument("--dpt", type=int, default=0,
                    help="M1: DPT Reassemble+Fusion over the taps, pooled into the triplet "
                         "feature behind a gate. Requires a timm ViT backbone.")
    ap.add_argument("--dpt-taps", default="6,8,10,12",
                    help="1-indexed block outputs to tap. The default keeps every tap inside "
                         "the region unfreeze_last(6) makes trainable, so each level "
                         "co-adapts with the decoder instead of being a frozen extractor.")
    ap.add_argument("--dpt-width", type=int, default=128)
    ap.add_argument("--dpt-levels", default="48,24,12,6",
                    help="pyramid grid per tap, finest first. 48 is 2x the 24x24 token grid; "
                         "going finer interpolates rather than informs, because the head "
                         "pools to a scalar, and it is what dominates the memory cost.")
    ap.add_argument("--dpt-pool", default="attn", choices=["attn", "mean", "lse"],
                    help="how the dense map collapses to a vector. THIS OPERATOR IS THE "
                         "HYPOTHESIS -- see SpatialPool in src/dualstage/dpt.py.")
    ap.add_argument("--dpt-join", default="add", choices=["add", "concat"],
                    help="'add' makes gate==0 reproduce the baseline to 1 float32 ULP, so the "
                         "gate sweep is a clean control; 'concat' widens the triplet pool.")
    ap.add_argument("--dpt-gate-init", type=float, default=0.0,
                    help="initial branch gate. 0 starts from the existing solution; the "
                         "overfit gate uses 1.0 so the branch can carry the loss alone.")
    ap.add_argument("--dpt-axial-gate-init", type=float, default=0.0,
                    help="initial gate on the axial-K residual. Forced to 1.0 when "
                         "--dpt-mask-mode slice, because that pretext can only route through "
                         "the slice axis and at gate 0 the encoder gets no gradient from it.")
    ap.add_argument("--dpt-axial", type=int, default=0,
                    help="M3: attention heads along the SLICE axis over the dense maps. "
                         "0 disables. The literal 2.5D -> 3D step.")
    ap.add_argument("--dpt-film", type=int, default=0,
                    help="M3: FiLM-modulate the dense map on RELATIVE depth k/(K-1), which is "
                         "K-agnostic and therefore survives k_train=4 vs k_eval=6.")
    ap.add_argument("--dpt-recon", type=int, default=0,
                    help="M2: masked-token reconstruction of the deepest tap's features. A "
                         "monocular-depth teacher was rejected: MiDaS/DPT are trained on "
                         "natural photographs and emit confident nonsense on an MR slice.")
    ap.add_argument("--dpt-recon-lambda", type=float, default=0.1)
    ap.add_argument("--dpt-mask-ratio", type=float, default=0.4)
    ap.add_argument("--dpt-mask-mode", default="token", choices=["token", "slice"],
                    help="M2's two pretexts. 'token' masks random patch positions; 'slice' "
                         "blanks whole triplets, which is a through-plane inpainting task and "
                         "requires --dpt-axial > 0 to be solvable at all.")
    ap.add_argument("--dpt-label-q", type=int, default=0,
                    help="M1xI4: one query PER LABEL over the dense map's spatial positions, "
                         "entering as a gated residual on the logits. Distinct from --label-q, "
                         "which routes per label over the six SLOT tokens.")
    ap.add_argument("--dpt-corr", type=int, default=0,
                    help="M3: predict a dense offset between adjacent triplets and score the "
                         "warp's agreement. Zero-initialised, so it STARTS as the consistency "
                         "loss and has to earn any deviation from it.")
    ap.add_argument("--dpt-corr-lambda", type=float, default=0.05)
    ap.add_argument("--dpt-consist", type=int, default=0,
                    help="M3: cosine disagreement between adjacent triplets' dense maps. "
                         "Parameter-free, so there is no gate to collapse.")
    ap.add_argument("--dpt-consist-lambda", type=float, default=0.05)
    ap.add_argument("--cls-off", type=int, default=0,
                    help="PLUMBING GATE ONLY: zero the CLS path so the dense branch is the "
                         "only route to the loss. The pre-trained CLS path can memorise a "
                         "32-study subset by itself, so an overfit test that leaves it "
                         "connected would pass with a dead decoder.")
    ap.add_argument("--dpt-zero-tap", type=int, default=-1,
                    help="PLUMBING GATE ONLY: zero and freeze one tap's projection so that "
                         "pyramid level carries no information. Used to check each tap is "
                         "actually USED, which is a different failure from a dead decoder.")
    ap.add_argument("--train-label-table", type=Path, default=None,
                    help="CSV in the published label schema whose values replace the TRAINING targets "
                         "only (e.g. cache/qwen_labels/combined_070pub_030qwen.csv). Weights, the kept "
                         "study set, gold rows and holdout scoring stay on the default labels, so fold "
                         "scores compare directly with the control (unlike RSNA_LABEL_TABLE, which also "
                         "moves the holdout).")
    ap.add_argument("--cell-weights", type=Path, default=None,
                    help="CSV (StudyInstanceUID, label, mult) multiplying the per-cell TRAINING loss "
                         "weights, e.g. down-weighting suspected label noise. Targets and holdout "
                         "scoring are unchanged; refuses if any study would lose all its weight.")
    ap.add_argument("--subset-n", type=int, default=0,
                    help="PLUMBING GATE ONLY: train on the first N studies and set the "
                         "holdout to that same subset. Produces a memorisation score, never "
                         "a result.")
    # ---------------------------------------------------------------- window-MIL arms ------
    ap.add_argument("--window-mil", type=int, default=0,
                    help="predict at EVERY patch token, top-k mean the probabilities over a "
                         "series' windows, then MAX over present series. REPLACES the CLS path "
                         "entirely -- the DPT campaign showed any gated side-branch is driven to "
                         "~0.001. Non-linear aggregation is the point: mean-pooling features and "
                         "mean-pooling predictions are identical for a linear head, which is why "
                         "a0-spatial-attn measured +0.0008.")
    ap.add_argument("--window-head", default="linear",
                    choices=["linear", "mlp", "per_series"],
                    help="per-window scorer capacity: 256->12, 256->256->12, or one 256->12 per "
                         "slot.")
    ap.add_argument("--window-topk", type=int, default=32,
                    help="how many windows the level-1 mean averages, per series. ~2,300 "
                         "candidates at k_train=4; a finding plausibly spans 5-20 patches on "
                         "2-3 slices, so 32 is the right order of magnitude.")
    ap.add_argument("--window-zsmooth", default="none", choices=["none", "smooth", "pair"],
                    help="3D hook on the window LOGITS before top-k. 'smooth': [.25,.5,.25] "
                         "filter along the triplet axis per patch (damps single-slice spikes). "
                         "'pair': each patch scores as the best adjacent-pair MIN (hard 'must "
                         "agree across depth'). Motivated by every winning volumetric recipe "
                         "structuring the depth axis rather than treating (triplet,patch) as "
                         "a flat bag.")
    ap.add_argument("--window-depth", default="none", choices=["none", "gru"],
                    help="3D hook on the window FEATURES before scoring: a bidirectional GRU "
                         "along the triplet axis per in-plane patch, residual, zero-init "
                         "output (starts as the flat model). The RSNA'23 '2D encoder -> GRU "
                         "over depth' recipe applied per patch.")
    ap.add_argument("--lr-schedule", default="onecycle",
                    choices=["onecycle", "cosine", "flat"],
                    help="onecycle (default, unchanged) warms up then decays -- right for "
                         "training from scratch. cosine decays only, no warm-up -- right for "
                         "fine-tuning an --init-from checkpoint, which OneCycle damages by "
                         "ramping the LR up from an already-good solution. flat holds it fixed.")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="warm-start every matching parameter from this checkpoint before "
                         "training. Phase B of the two-phase branch recipe: point it at the "
                         "phase-A (--cls-off 1) best.pt so the dense branch arrives already "
                         "trained instead of having to earn its way in from random init. "
                         "May contain '{fold}', which is substituted per fold -- REQUIRED for "
                         "multi-fold runs, since one checkpoint cannot seed every fold without "
                         "leaking that fold's validation studies into the initial weights.")
    # ---------------------------------------------------------------- classification-SOTA arms (all default OFF)
    # NEXT_STEPS_classification_sota.md items 2-5. Training-only: best.pt keys and the deploy path are unchanged.
    ap.add_argument("--loss", default="bce", choices=["bce", "aucm", "gce", "asl"],
                    help="MAIN head loss (auxiliary terms keep BCE): bce (default, unchanged) | aucm (AUC-margin "
                         "min-max, paca) | gce (generalised CE, mala) | asl (asymmetric loss, genet)")
    ap.add_argument("--aucm-margin", type=float, default=1.0)
    ap.add_argument("--aucm-bce-mix", type=float, default=0.0, help="0 = pure AUCM; 0.5 = 0.5 BCE + 0.5 AUCM")
    ap.add_argument("--aucm-ab-lr", type=float, default=1e-2, help="AdamW lr of the AUCM a/b scalars (wd 0)")
    ap.add_argument("--aucm-alpha-lr", type=float, default=0.1,
                    help="sign-flipped SGD (ascent) lr of alpha, on the per-label gradient")
    ap.add_argument("--gce-q", type=float, default=0.7)
    ap.add_argument("--gce-bce-mix", type=float, default=0.0, help="0 = pure GCE; 0.5 = 0.5 BCE + 0.5 GCE")
    ap.add_argument("--asl-gneg", type=float, default=4.0)
    ap.add_argument("--asl-gpos", type=float, default=0.0)
    ap.add_argument("--asl-clip", type=float, default=0.05)
    ap.add_argument("--elr-lambda", type=float, default=0.0,
                    help="ELR (wallaroo) weight; 0 = off. Term is NEGATIVE-valued: lambda*mean(log(1-<p,t>))")
    ap.add_argument("--elr-beta", type=float, default=0.7, help="ELR target EMA momentum (per visit = per epoch)")
    ap.add_argument("--sam-rho", type=float, default=0.0, help="SAM (nailtail) radius over trainable params; 0 = off")
    ap.add_argument("--query-mixup-alpha", type=float, default=0.0,
                    help="manifold mixup on the query readout (aardvark): lam ~ Beta(a, a); 0 = off")
    ap.add_argument("--query-mixup-p", type=float, default=0.5, help="fraction of batches mixed")
    ap.add_argument("--full-data", action="store_true",
                    help="train ONE model on every labelled study (no holdout). The per-epoch 'holdout' is then IN-SAMPLE (the --folds study set, trained on) and only a monitor; early stopping is off and the checkpoint is the uniform average of the weights of epochs --swa-start..--swa-end, after which training stops. The LR schedule is still built for --epochs, so those epochs sit at the same schedule position as in the 5-fold runs.")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="Train on this fraction of the fold's training studies (holdout untouched). Builds a\n"
                         "score-vs-data curve so the full-data direction can be extrapolated from measurable\n"
                         "points instead of bet on. 1.0 = the normal 80%% of all studies.")
    ap.add_argument("--swa-only", action="store_true",
                    help="Run the SWA weight-average window WITHOUT --full-data, i.e. on a normal fold with a\n"
                         "real holdout. Exists to separate the two things that differ between a fold member and\n"
                         "a full-data member: 80%% vs 100%% of studies, AND best.pt vs an averaged window. The\n"
                         "+0.017 gap between 56174562 and 56177732 conflates both and has never been split.\n"
                         "Scores BOTH the averaged weights and the val-optimal checkpoint on the same holdout.")
    ap.add_argument("--swa-windows", default="",
                    help="comma list of a-b epoch windows (1-based, inclusive), e.g. 11-19,20-28. Keeps one weight "
                         "average per window (EMA weights when EMA is on) over a normal fold, disables early "
                         "stopping, stops at the last window end and scores every average on the holdout "
                         "(swa_windows_fold{k}.json). best.pt stays the val-optimal checkpoint.")
    ap.add_argument("--swa-start", type=int, default=22, help="--full-data: first epoch (1-based) in the weight average")
    ap.add_argument("--swa-end", type=int, default=30, help="--full-data: last epoch (1-based) in the weight average; training stops here")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="weight EMA: theta_ema(t) = (1-a)*theta(t) + a*theta_ema(t-1), a = this value "
                         "(0 = off; 0.999 typical). BOTH the live and the EMA weights are scored every epoch and "
                         "logged; the checkpoint keeps whichever is better, recorded in scores as `selected`.")
    ap.add_argument("--ema-no-warmup", action="store_true",
                    help="disable the min(a, (1+t)/(10+t)) ramp (the ramp stops the accumulator spending its first "
                         "~1/(1-a) steps still dominated by the random init)")
    ap.add_argument("--resume", action="store_true",
                    help="save resume.pt each epoch and continue from it if present")
    ap.add_argument("--exclude-train-fold", default="",
                    help="comma-separated folds to ALSO withhold from training (soup probe). "
                         "The holdout fold is excluded regardless.")
    # ---------------------------------------------------------------- xview arms (NEXT_STEPS_xview_pairs.md) ---
    # Every flag defaults OFF; with all of them off nothing below changes the run (see src/dualstage/xview.py).
    ap.add_argument("--xv-tamandua", type=float, default=0.0,
                    help="tamandua: lambda of the EMA-teacher cross-series consistency loss (0 = off)")
    ap.add_argument("--xv-tamandua-shift-mm", type=float, default=0.0,
                    help="tamandua-shift control: partners taken this many mm away (18); 0 = true partners")
    ap.add_argument("--xv-tamandua-radius-mm", type=float, default=5.4)
    ap.add_argument("--xv-aux-head", type=float, default=0.0,
                    help="-cls only: weight of the training-only 768->12 per-patch aux head's window-MIL BCE "
                         "(0.5 = banteng / tamandua-cls); dropped at inference (lives outside the model)")
    ap.add_argument("--xv-kiang", type=int, default=0, help="kiang: cross-series block before the last DINOv2 block")
    ap.add_argument("--xv-geometry", default="own", choices=["own", "partner"],
                    help="partner = bettong: the neighbour index / coordinates come from another study's geometry")
    ap.add_argument("--xv-jerboa", type=int, default=0, help="jerboa: additive 3D-position MLP, no attention")
    ap.add_argument("--xv-res-init", type=float, default=0.1, help="kiang/jerboa residual scale init (0 = identity)")
    ap.add_argument("--xv-lr", type=float, default=1e-4, help="lr group of the kiang/jerboa module")
    ap.add_argument("--xv-kiang-radius-mm", type=float, default=8.0)
    ap.add_argument("--xv-kiang-k", type=int, default=16)
    ap.add_argument("--xv-hellbender", type=int, default=0, help="hellbender: anchored 3D queries")
    ap.add_argument("--xv-hb-anchors", type=int, default=256)
    ap.add_argument("--xv-hb-topk", type=int, default=8)
    ap.add_argument("--xv-hb-stride", type=int, default=3)
    # learned anatomical query tokens (NEXT_STEPS_queries.md, src/dualstage/queries.py); "" = off
    ap.add_argument("--xv-lq", default="", choices=["", "anchor", "series", "compartment", "free", "roigrid"],
                    help="query row: anchor (12 finding queries, 3D anchors) | series (6x12 factorised, 2D) | "
                         "compartment (7 anchored compartments, hard table) | free (12 queries, no anchors) | "
                         "roigrid (kouprey anatomical ROI voxel grids + 3D CNN on the fine-tuned tokens)")
    ap.add_argument("--slice-aug-from-epoch", type=int, default=0,
                    help="from this (1-based, run-relative) epoch on, jitter triplet centres by --slice-jitter slices "
                         "instead of 1 (scheduled slice augmentation); 0 = off, behaviour unchanged")
    ap.add_argument("--slice-jitter", type=float, default=3.0, help="max triplet-centre jitter once slice aug is on")
    ap.add_argument("--xv-lq2", default="", choices=["", "roigrid"],
                    help="second, additive query head on the same tokens: roigrid on top of --xv-lq anchor "
                         "(kouprey phase 2b: bharal's anchor queries kept + anatomical ROI grids)")
    ap.add_argument("--xv-lq-join", default="add", choices=["add", "reweight", "replace"],
                    help="add: base + alpha*query (alpha init 0) | reweight: token score into the base readout "
                         "(beta init 0) | replace: query logits only")
    ap.add_argument("--xv-lq-d", type=int, default=256)
    ap.add_argument("--xv-lq-heads", type=int, default=4)
    ap.add_argument("--xv-lq-sigma-focal-mm", type=float, default=15.0, help="initial radius, focal findings")
    ap.add_argument("--xv-lq-sigma-diffuse-mm", type=float, default=40.0, help="initial radius, diffuse findings")
    ap.add_argument("--xv-lq-anchor-init", default="anatomical", choices=["anatomical", "random", "frozen"],
                    help="anatomical: positions from discussion 733343 | random: uniform in +-spread, one shared "
                         "radius (MECHANISM CONTROL: do anchors migrate to anatomy?) | frozen: anatomical, not trained")
    ap.add_argument("--xv-lq-anchor-spread-mm", type=float, default=35.0, help="--xv-lq-anchor-init random: half-width")
    ap.add_argument("--xv-kowari", type=float, default=0.0, help="kowari: lambda of the predictive InfoNCE (0 = off)")
    ap.add_argument("--xv-ringtail", type=float, default=0.0, help="ringtail: lambda of the SmoothAP loss (0 = off)")
    ap.add_argument("--xv-anchor-mu", type=float, default=0.05,
                    help="kowari / ringtail: weight of the cosine anchor to frozen pretrained final-layer tokens")
    ap.add_argument("--xv-ema", type=float, default=0.999)
    ap.add_argument("--xv-manifest", type=Path, default=None,
                    help="default: cache/lift3d_manifest (slot cache) or cache/lift3d_manifest_allseries "
                         "(--series-set)")
    args = ap.parse_args()
    # Validated before any data is touched (no RNG involved); None when every --xv-* arm flag is off.
    args.xview_cfg = xview_config(args)
    args.vit_adapter_cfg = vit_adapter_config(args)
    if args.mirror_geom != "negate":
        if args.xview_cfg is None or not args.xview_cfg.lq:
            raise SystemExit("--mirror-geom reorder only applies to the xview query arms (--xv-lq): no token geometry")
        if not (args.mirror_p > 0 or args.eval_mirror):
            raise SystemExit("--mirror-geom reorder needs --mirror-p > 0 or --eval-mirror 1 (nothing is mirrored)")
    if args.topk_avg < 0:
        raise SystemExit("--topk-avg must be >= 0")
    if args.topk_avg and (args.full_data or args.eval_ckpt):
        raise SystemExit("--topk-avg selects epochs by holdout: not with --full-data or --eval-ckpt")
    if args.pos_weight and args.ordinal:
        raise SystemExit("--pos-weight applies to the BCE main loss; --ordinal replaces it")
    validate_objective_flags(args)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.xv_manifest is None:
        args.xv_manifest = PROJECT / "cache" / ("lift3d_manifest_allseries" if args.series_set else "lift3d_manifest")
    if args.series_set:
        global SERIES
        from dualstage.series_data import SeriesStudyTables
        if args.series_set == "all":
            bad = [n_ for n_, on in (("--mirror-p", args.mirror_p > 0), ("--cutmix-p", args.cutmix_p > 0),
                                     ("--mixup-alpha", args.mixup_alpha > 0),
                                     ("--subset-distill", args.subset_distill > 0),
                                     ("--xv-tamandua/aux-head/kowari/ringtail",
                                      args.xview_cfg is not None and (args.xview_cfg.tamandua_on
                                                                      or args.xview_cfg.aux_head_on
                                                                      or args.xview_cfg.kowari_on
                                                                      or args.xview_cfg.ringtail_on))) if on]
            if bad:
                raise SystemExit(f"--series-set all is not wired with {bad}: they align studies or series by slot "
                                 f"position, which the series list does not have")
        SERIES = SeriesStudyTables(args.cache, args.series_set, cap=args.series_cap)
        uids, C, M, ND, META = SERIES.uids, None, SERIES.M, SERIES.ND, SERIES.META
        log(f"  SERIES CACHE {args.cache}: {SERIES.describe()}")
    else:
        uids, C, M = cache_memmap.load(args.cache)
        ND = np.load(args.cache / "n_distinct.npy")
        META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, label_src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    log(f"LABEL SET: {label_src}")   # provenance: which table produced these targets
    log(f"  target mean {Y.mean():.4f}  weight mean {W.mean():.4f}")
    if args.slice_stem and (args.slice_stem < 3 or args.slice_stem % 2 == 0):
        raise SystemExit(f"--slice-stem must be 0 (off) or an odd integer >= 3, got {args.slice_stem}")
    if args.slice_stem and args.mono_slice:
        raise SystemExit("--slice-stem and --mono-slice are exclusive (mono-slice rewrites the 3 triplet channels)")
    if args.mono_slice:
        global MONO_SLICE
        MONO_SLICE = True
        log("  MONO-SLICE: centre slice replicated to 3 channels (no k-1 / k+1 neighbours), train and eval")
    if args.paper_aug:
        # AnyMC3D (arXiv 2512.12887, App. A3) geometric settings, 2D in-plane version: rotation +-30 deg with p 0.2,
        # zoom U(0.7, 1.4) with p 0.2 (zoom-OUT included, unlike the project default). Translation stays the project's
        # +-5 % (the paper's +-10 voxels of 320 is ~3 %). No flips: laterality is normalised from headers and the
        # anchored queries encode anatomy (see rsna_baseline.train.augment.augment). Explicit --aug-* flags still win.
        for _name, _val in (("AUG_ROT_DEG", 30.0), ("AUG_P_ROT", 0.2), ("AUG_SCALE_LO", 0.7),
                            ("AUG_SCALE", 0.7), ("AUG_P_SCALE", 0.2)):
            setattr(_augmod, _name, _val)
        log("  PAPER AUG: rot +-30 p0.2, zoom 0.7-1.4 p0.2, + paper_intensity_bag (noise/blur/brightness/contrast/"
            "low-res/gamma); no flips")
    for _name, _val in (("AUG_ROT_DEG", args.aug_rot), ("AUG_SHIFT", args.aug_shift),
                        ("AUG_SCALE", args.aug_scale), ("AUG_INTENSITY", args.aug_intensity)):
        if _val is not None:
            setattr(_augmod, _name, float(_val))
            log(f"  AUG override {_name} = {_val}")
    if args.erase_p is not None:
        _rbcfg.AUG_ERASE_P = float(args.erase_p)
        log(f"  AUG override AUG_ERASE_P = {args.erase_p}")
    if args.intensity_p > 0 or args.cutmix_p > 0 or args.mixup_alpha > 0 or args.elastic_p > 0 or args.mirror_p > 0:
        log(f"  AUG intensity_p={args.intensity_p} elastic_p={args.elastic_p} (alpha {args.elastic_alpha}) "
            f"cutmix_p={args.cutmix_p} mixup_alpha={args.mixup_alpha} mirror_p={args.mirror_p}")
    Ytr, n_flip = None, 0
    if args.train_label_table is not None:
        Ytr, n_flip = train_targets_from_table(Y, uids, args.train_label_table, log)
    n_cell_w = 0
    if args.cell_weights is not None:
        W, n_cell_w = apply_cell_weights(W, uids, args.cell_weights, log)
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    TEXT = None
    if args.text_emb is not None:
        te = np.load(args.text_emb / "emb_nolang.npy")
        tu = list(np.load(args.text_emb / "uids.npy", allow_pickle=True))
        pos = {u: i for i, u in enumerate(tu)}
        missing = [u for u in uids if u not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} studies have no report embedding")
        TEXT = te[np.array([pos[u] for u in uids])].astype(np.float32)
        if args.shuffle_text:
            TEXT = TEXT[np.random.default_rng(1234).permutation(len(TEXT))]
            log("  *** SHUFFLE-TEXT PROBE: report<->study pairing randomised ***")
        log(f"  text target {TEXT.shape} from {args.text_emb.name} "
            f"(language-residualised), lambda {args.text_lambda}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"cache {SERIES.pix_shape if SERIES is not None else C.shape}; meta {META.shape}; patience {args.patience}; "
        f"folds {args.folds}; {args.backbone} unfreeze_last={args.unfreeze_last}")

    if args.swa_windows:
        if args.full_data or args.swa_only or args.resume:
            raise SystemExit("--swa-windows is a held-out measurement: not with --full-data, --swa-only or --resume")
        for w in args.swa_windows.split(","):
            a, b = (int(x) for x in w.split("-"))
            if not 1 <= a <= b <= args.epochs:
                raise SystemExit(f"--swa-windows: bad window {w!r} for --epochs {args.epochs}")
    if args.full_data:
        if len(args.folds.split(",")) != 1:
            raise SystemExit("--full-data trains one model: pass a single --folds value (its studies are the in-sample monitor)")
        if not (1 <= args.swa_start <= args.swa_end <= args.epochs):
            raise SystemExit(f"--full-data needs 1 <= --swa-start ({args.swa_start}) <= --swa-end ({args.swa_end}) <= --epochs ({args.epochs})")
    XGEO = None
    if args.xview_cfg is not None:
        # Header geometry for every cache row, built once (CPU, no pixels) and shared by all folds.
        from dualstage.xview import XviewGeometry
        if SERIES is not None:
            XGEO = XviewGeometry.from_series_manifest(args.xv_manifest, uids, SERIES.rows, SERIES.series, M, ND,
                                                      args.seed, log)
        else:
            # The slot rule (strict vs plane fallback) must be the same on both sides, or a slot's pose describes a
            # different series than its pixels. Absent key = strict, so every pre-existing pair passes unchanged.
            _fb = [json.loads((d / "meta.json").read_text()).get("rules", {}).get("plane_fallback")
                   for d in (args.cache, args.xv_manifest)]
            if _fb[0] != _fb[1]:
                raise SystemExit(f"--cache plane_fallback={_fb[0]!r} but --xv-manifest plane_fallback={_fb[1]!r}")
            XGEO = XviewGeometry.from_manifest(args.xv_manifest, uids, M, ND, args.seed, log)
    t0 = time.time()
    summaries, parts = [], []
    for fold in [int(x) for x in args.folds.split(",")]:
        s, df = run_fold(fold, args, uids, C, ND, META, M, Y, W, folds, dev, TEXT, Ytr, XGEO=XGEO)
        summaries.append(s); parts.append(df)
        pd.concat(parts).to_csv(args.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(args.out / "folds_progress.json", "w"), indent=1)

    vals = [s["best_holdout"] for s in summaries]
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": args.epochs,
               "img": dcfg.IMG, "slices": args.k_train * 3, "seed": args.seed,
               "wall_time_s": round(time.time() - t0),
               # top level, NOT in `variant`: a measurement setting, so folds trained before it existed still merge
               "final_k_eval": _final_ks(args),
               # top level, NOT in `variant` (a measurement of the finished folds, like final_k_eval)
               **({"topk_avg": int(args.topk_avg),
                   **({"cv_mean_topk": float(np.mean([s["best_holdout_topk"] for s in summaries]))}
                      if summaries and all("best_holdout_topk" in s for s in summaries) else {}),
                   **{f"cv_mean_topk_k{k}": float(np.mean([s[f"best_holdout_topk_k{k}"] for s in summaries]))
                      for k in _final_ks(args)
                      if summaries and all(f"best_holdout_topk_k{k}" in s for s in summaries)}}
                  if args.topk_avg else {}),
               **{f"cv_mean_k{k}": float(np.mean([s[f"best_holdout_k{k}"] for s in summaries]))
                  for k in _final_ks(args) if summaries and all(f"best_holdout_k{k}" in s for s in summaries)},
               "variant": {"design": "v2", "backbone": args.backbone,
                           "meta": bool(args.meta), "k_train": args.k_train,
                           "aug": {"rot": args.aug_rot, "shift": args.aug_shift, "scale": args.aug_scale,
                                   "intensity": args.aug_intensity, "erase_p": args.erase_p,
                                   "intensity_p": args.intensity_p, "cutmix_p": args.cutmix_p,
                                   "elastic_p": args.elastic_p, "elastic_alpha": args.elastic_alpha,
                                   "mixup_alpha": args.mixup_alpha, "mirror_p": args.mirror_p,
                                   "mirror_swap": int(args.mirror_swap)},
                           "train_label_table": (str(args.train_label_table) if args.train_label_table else None),
                           "train_label_flips": int(n_flip),
                           "cell_weights": (str(args.cell_weights) if args.cell_weights else None),
                           "cell_weights_n": int(n_cell_w),
                           "text_emb": (str(args.text_emb) if args.text_emb else None),
                           "text_lambda": (args.text_lambda if args.text_emb else None),
                           "shuffle_text": bool(args.shuffle_text),
                           "k_eval": args.k_eval, "batch": args.batch,
                           "unfreeze_last": args.unfreeze_last,
                           "lora_r": int(args.lora_r),
                           "lora_alpha": float(args.lora_alpha),
                           "lora_dora": bool(args.lora_dora),
                           "lora_rslora": not args.lora_plain_scaling,
                           "lora_lr_ratio": float(args.lora_lr_ratio),
                           "lora_wd": args.lora_wd,
                           "paper_aug": bool(args.paper_aug),
                           "mono_slice": bool(args.mono_slice),
                           **({"slice_stem": int(args.slice_stem), "slice_stem_lr": float(args.slice_stem_lr)}
                              if args.slice_stem else {}),
                           "series_set": args.series_set,
                           "series_cap": (int(args.series_cap) if args.series_set == "all" else None),
                           "series_cache": (str(args.cache) if args.series_set else None),
                           "factor_lora": ({"r": args.factor_lora_r, "alpha": args.factor_lora_alpha,
                                            "lr": args.factor_lora_lr, "lr_ratio": args.factor_lora_lr_ratio,
                                            "targets": args.factor_lora_targets}
                                           if args.factor_lora_r > 0 else None),
                           "lora_targets": args.lora_targets,
                           "encoder_img": int(args.encoder_img),
                           **({"vit_adapter": dict(args.vit_adapter_built), "vit_adapter_lr": float(args.vit_adapter_lr)}
                              if getattr(args, "vit_adapter_built", None) else {}),
                           "mirror_p": float(args.mirror_p), "mirror_swap": int(args.mirror_swap),
                           # keys absent at their defaults, so merges against older folds keep working
                           **({"mirror_geom": args.mirror_geom} if args.mirror_geom != "negate" else {}),
                           **({"pos_weight": 1, "pos_weight_clip": float(args.pos_weight_clip)}
                              if args.pos_weight else {}),
                           "label_q": int(args.label_q),
                           "flat_pool": bool(args.flat_pool),
                           "series_moments": bool(args.series_moments),
                           "ordinal": bool(args.ordinal),
                           "series_pool": str(args.series_pool),
                           "rank_lambda": float(args.rank_lambda),
                           "rank_shuffle": bool(args.rank_shuffle),
                           "swa_only": bool(args.swa_only),
                           "swa_windows": str(args.swa_windows),
                           "train_frac": float(args.train_frac),
                           "slice_aug_from_epoch": int(args.slice_aug_from_epoch),
                           "slice_jitter": float(args.slice_jitter),
                           "rank_bank": int(args.rank_bank),
                           "grade_weight": float(args.grade_weight),
                           "subset_distill": float(args.subset_distill),
                           "subset_keep_p": float(args.subset_keep_p),
                           "subset_tau": float(args.subset_tau),
                           "spatial_pool": args.spatial_pool,
                           "multi_cls": bool(args.multi_cls),
                           "dpt": bool(args.dpt), "dpt_taps": args.dpt_taps,
                           "dpt_width": int(args.dpt_width),
                           "dpt_levels": args.dpt_levels, "dpt_pool": args.dpt_pool,
                           "dpt_join": args.dpt_join,
                           "dpt_gate_init": float(args.dpt_gate_init),
                           "dpt_axial": int(args.dpt_axial),
                           "dpt_axial_gate_init": float(args.dpt_axial_gate_init),
                           "dpt_film": bool(args.dpt_film),
                           "dpt_recon": bool(args.dpt_recon),
                           "dpt_recon_lambda": float(args.dpt_recon_lambda),
                           "dpt_mask_ratio": float(args.dpt_mask_ratio),
                           "dpt_mask_mode": args.dpt_mask_mode,
                           "dpt_label_q": bool(args.dpt_label_q),
                           "dpt_corr": bool(args.dpt_corr),
                           "dpt_corr_lambda": float(args.dpt_corr_lambda),
                           "dpt_consist": bool(args.dpt_consist),
                           "dpt_consist_lambda": float(args.dpt_consist_lambda),
                           "cls_off": bool(args.cls_off),
                           "init_from": (str(args.init_from) if args.init_from else None),
                           "lr_schedule": args.lr_schedule,
                           "subset_n": int(args.subset_n),
                           "dpt_zero_tap": int(args.dpt_zero_tap),
                           "window_mil": bool(args.window_mil),
                           "window_head": args.window_head,
                           "window_topk": int(args.window_topk),
                           "window_zsmooth": args.window_zsmooth,
                           "window_depth": args.window_depth,
                           "train_only": args.train_only,
                           "backbone2": args.backbone2, "fusion": args.fusion,
                           "fusion_aux": float(args.fusion_aux),
                           "fusion_drop": float(args.fusion_drop),
                           "patience": args.patience,
                           "full_data": bool(args.full_data),
                           "swa_start": (args.swa_start if args.full_data else None),
                           "swa_end": (args.swa_end if args.full_data else None),
                           **({"xview": args.xview_cfg.to_dict()} if args.xview_cfg is not None else {}),
                           **objective_variant(args)}},
              open(args.out / "scores_folds.json", "w"), indent=1)
    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']}")
    log(f"  CV mean {np.mean(vals):.4f} +- {np.std(vals):.4f}   (baseline 0.8424)")


if __name__ == "__main__":
    main()
