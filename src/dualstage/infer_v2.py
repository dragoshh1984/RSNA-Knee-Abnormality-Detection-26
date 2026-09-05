"""Inference path for `StudyNetV2` — the piece the Kaggle notebook calls.

Kept deliberately parallel to how the fold models were *scored* locally, because the OOF
number a blend weight was chosen from is only meaningful if the deployed path reproduces
it. Concretely, three things are pinned rather than re-derived:

**1. No TTA.** The 0.8486 OOF was measured with ``k_eval=6`` deterministic triplet centres
(``jitter=False``). Adding test-time windows here would be a change never validated
locally, so a v2 member costs exactly one pass and its runtime is predictable.

**2. Metadata normalisation statistics come from TRAINING, not from the test set.**
``v2data.normalise_meta`` standardises using the mean/sd of the array it is handed. Handing
it the ~1300 test studies would standardise against a different population than the model
was fitted on — every value shifted, silently, with all shapes still agreeing. The stats are
therefore frozen at packaging time into the manifest and replayed here.

**3. Distinct-slice counts are recomputed from the pixels**, by the same trailing-duplicate
walk ``scripts/compute_distinct_slices.py`` uses, so a test study is sampled over its real
slices exactly as a training study was.

The pixel path itself is `rsna_baseline`'s (`build_cache` under adopted config globals), so
a slice is decoded, cropped, laterality-normalised and banded identically to training.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch

from .v2data import META_COLS, load_triplets

# The decode parameters `cache/dualstage_24sl_336px` was actually built with, copied from its
# `meta.json`. Shipped in the manifest too; this is the fallback and the documentation of what
# the numbers assumed.
#
# `slots` is not decoration: `adopt_config_globals` refuses to run when the pipeline's slot
# definition differs from the one the members were fitted under, and members read through a
# different slot scheme get pixels their weights never saw with every shape still agreeing.
# The list below is what the TRAINING cache recorded, so the check keeps comparing against
# training rather than against whatever the pipeline happens to define today.
TRAIN_SLOTS = ["SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS",
               "SAG_FLUID_NOFS", "COR_T1", "SAG_T1"]

PIXEL_GROUP = {"img": 336, "group": 3, "slices": 24, "crop_mm": 130.0, "band": [0.2, 0.8],
               "slots": TRAIN_SLOTS,
               "rules": {"order": "normal", "lat": "centre",
                         "slot_fallback": False, "decode_fill": "nearest"}}


def pixel_group_of(man: dict) -> dict:
    """The manifest's decode parameters, with any key an older package omitted filled in.

    Kept as a function rather than trusting `man["pixel_group"]` directly because the first
    v2 package shipped without `slots` and died on Kaggle after the queue wait, 18 s into the
    run. Filling from the recorded training values keeps old packages runnable without
    weakening the check they failed.
    """
    pg = dict(PIXEL_GROUP)
    pg.update(man.get("pixel_group") or {})
    for k, v in PIXEL_GROUP.items():
        pg.setdefault(k, v)
    return pg


def distinct_counts(C: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(n_study, n_slot) int16 — how many of each slot-image's slices are genuinely distinct.

    ``read_slot`` pads a short slot-image by repeating its LAST unique index, so every
    duplicate is trailing and the count is found by walking back while planes stay equal.
    At k=24 over band 0.20-0.80 this fires for ~91% of series, and sampling over the padded
    tail would feed the encoder copies of one edge slice.
    """
    n_study, n_slot, k = C.shape[:3]
    out = np.zeros((n_study, n_slot), np.int16)
    for i in range(n_study):
        for s in range(n_slot):
            if M[i, s] < 0.5:
                continue
            last = C[i, s, k - 1]
            j = k - 1
            while j > 0 and np.array_equal(C[i, s, j - 1], last):
                j -= 1
            out[i, s] = j + 1
    return out


def meta_stats(meta_raw: np.ndarray, mask: np.ndarray) -> dict:
    """Training-set statistics for `apply_meta`, computed once at packaging time.

    Mirrors ``v2data.normalise_meta`` exactly up to the point where it standardises: NaN to
    zero first (a single NaN poisons mean/sd for the whole array — that is how every
    metadata feature once arrived as NaN and the model emitted NaN logits from step 1),
    then log1p, then mean/sd over PRESENT slots only, since absent slots are structural
    zeros rather than measurements.
    """
    m = meta_raw[:, :, META_COLS].astype(np.float32).copy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.log1p(np.clip(m, 0, None))
    present = mask > 0.5
    mu = m[present].mean(0)
    sd = m[present].std(0)
    sd[sd < 1e-6] = 1.0
    return {"mu": mu.tolist(), "sd": sd.tolist(), "cols": list(META_COLS)}


def apply_meta(meta_raw: np.ndarray, mask: np.ndarray, stats: dict) -> np.ndarray:
    """Normalise test metadata with the FROZEN training statistics."""
    cols = stats.get("cols", META_COLS)
    m = meta_raw[:, :, cols].astype(np.float32).copy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.log1p(np.clip(m, 0, None))
    m = (m - np.asarray(stats["mu"], np.float32)) / np.asarray(stats["sd"], np.float32)
    m[~(mask > 0.5)] = 0.0
    if not np.isfinite(m).all():
        raise ValueError("metadata non-finite after normalisation with frozen stats")
    return m.astype(np.float32)


def slot_meta_from_headers(studies, slot_map, n_slot: int) -> np.ndarray:
    """(n_study, n_slot, 5) raw acquisition parameters, same order as `extract_slot_meta.py`.

    Columns: RepetitionTime, EchoTime, pixel spacing, SliceThickness, n_slices. Absent slots
    stay zero and are masked downstream. Values are raw; `apply_meta` does the scaling.
    """
    from rsna_baseline.config import SLOTS

    def num(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    out = np.zeros((len(studies), n_slot, 5), np.float32)
    for i, st in enumerate(studies):
        chosen = slot_map.get(st, {})
        for k, (name, _, _, _) in enumerate(SLOTS):
            r = chosen.get(name)
            if r is None:
                continue
            out[i, k] = [num(getattr(r, "RepetitionTime", None)),
                         num(getattr(r, "EchoTime", None)),
                         num(getattr(r, "px", None)),
                         num(getattr(r, "SliceThickness", None)),
                         float(getattr(r, "n_slices", 0) or 0)]
    return out


def build_member(ckpt_path: Path, cfg: dict, dev) -> torch.nn.Module:
    """Reconstruct StudyNetV2 for one fold and load its weights.

    ``pretrained=False`` — the checkpoint carries every weight, and Kaggle has no internet
    to fetch a timm hub download from.
    """
    from .v2model import StudyNetV2

    model = StudyNetV2(backbone=cfg["backbone"], pretrained=False,
                       img=int(cfg.get("img", 336)),
                       use_meta=bool(cfg.get("meta", True)),
                       n_meta=int(cfg.get("n_meta", len(META_COLS)))).to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # A LoRA member's state dict carries adapter tensors that only exist once the Linear
    # layers have been wrapped, so the wrapping has to happen BEFORE the load. The recipe
    # travels in the checkpoint itself (and may be overridden by the manifest), because the
    # adapter geometry is part of the architecture, not of the run's bookkeeping.
    lcfg = cfg.get("lora") or ck.get("lora")
    if lcfg and int(lcfg.get("r", 0)) > 0:
        model.apply_lora_adapters(
            r=int(lcfg["r"]), alpha=float(lcfg.get("alpha", 32.0)),
            dropout=0.0,  # inference: the adapter dropout must not perturb predictions
            targets=tuple(lcfg["targets"]) if lcfg.get("targets") else None,
            use_rslora=bool(lcfg.get("rslora", True)),
            use_dora=bool(lcfg.get("dora", False)))
        model.to(dev)
    state = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # `RadioEncoder` re-exposes the inner ViT's blocks and final norm as `encoder.blocks` /
    # `encoder.norm` so `unfreeze_last` can walk them. Those are the SAME module objects as
    # `encoder.radio.model.blocks` / `.norm`, so the state dict carries every one of their
    # tensors twice and a saved checkpoint is 4.78 GB instead of 2.43 GB. The packager drops
    # the alias copies; loading the canonical path fills the aliased modules by identity, so
    # their absence here is expected and inert. Anything else missing is a real error.
    ALIAS = ("encoder.blocks.", "encoder.norm.")
    real_missing = [k for k in missing if not k.startswith(ALIAS)]
    if real_missing or unexpected:
        raise RuntimeError(f"{ckpt_path.name}: state_dict mismatch — "
                           f"missing {real_missing[:6]}, unexpected {list(unexpected)[:6]}")
    model.eval()
    del ck
    return model


def shift_uint8(x: torch.Tensor, dx: float = 0.05, dy: float = 0.05) -> torch.Tensor:
    """Translate by a fraction of the field of view, in and out of uint8.

    The one geometric TTA view that earned its place: +0.0023 on its own and +0.0041 paired
    with k_eval=10, positive on 5/5 folds. It works here for a reason that does not generalise
    to every pipeline — training used affine augmentation, so a shifted view is *in* the
    training distribution, and DINOv2 is a ViT with LayerNorm, so there are no BatchNorm
    running statistics for the shift to desynchronise. Published results on TTA in medical
    imaging find geometric transforms harmful; measured here they are the only category that
    helps, and intensity transforms are inert.

    Deliberately NOT a horizontal flip. The pixel path normalises laterality — left knees are
    mirrored so every study presents the same handedness — so a flip would hand the encoder
    exactly what training removed.
    """
    import torch.nn.functional as F
    sh = x.shape
    v = x.float().div(255.0).reshape(-1, 1, sh[-2], sh[-1])
    theta = torch.tensor([[[1.0, 0.0, dx], [0.0, 1.0, dy]]],
                         dtype=torch.float32, device=x.device).expand(v.shape[0], 2, 3)
    grid = F.affine_grid(theta, v.shape, align_corners=False)
    v = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return v.clamp(0, 1).mul(255.0).round().to(torch.uint8).reshape(sh)


# The measured TTA policy: (k_eval, transform). +0.0041 mean, 5/5 folds, over 19 tricks tested.
TTA_VIEWS = [(10, None), (6, shift_uint8)]


@torch.no_grad()
def predict_member(model, C, ND, META, M, idx, dev, k_eval: int = 6,
                   batch: int = 4, n_target: int = 12, tta: bool = False,
                   precision: str = "fp32") -> np.ndarray:
    """(len(idx), n_target) probabilities.

    ``precision`` defaults to **fp32**, and that default is not casual. Under autocast fp16 the
    DUAL-STAGE (EfficientNet) model produced 500-700 non-finite logits per epoch because its
    pooled feature magnitudes overflow half range; that bug invalidated every dual-stage number
    recorded before 2026-08-15.

    That finding is about a specific architecture, not about half precision in general. RADIO
    (ViT-H, LayerNorm throughout) keeps its activations three orders of magnitude below the
    65504 ceiling, so ``precision="fp16"`` is available for it — but only ever after the
    fp32-vs-fp16 agreement has been measured on a real holdout for the exact weights being
    shipped, never on the strength of this docstring. The non-finite guard below stays armed in
    both modes and raises rather than silently emitting a degraded prediction.
    """
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"precision must be fp32 or fp16, got {precision!r}")
    use_half = precision == "fp16" and dev.type == "cuda"
    rng = np.random.default_rng(0)          # unused at jitter=False; kept for signature parity
    out = np.zeros((len(idx), n_target), np.float32)

    # A view is (k_eval, transform). The measured TTA policy is TWO views that differ in BOTH
    # the triplet count and the transform — (k=10, none) and (k=6, shift) — because that is the
    # pair the 5-fold probe scored at +0.0041, 5/5 folds. Collapsing them to one shared k would
    # be a different policy than the one measured.
    #
    # Probabilities are averaged rather than ranks: measured difference between the two rules is
    # +0.00013, and prob-averaging works per batch whereas ranking would be chunk-local.
    views = TTA_VIEWS if tta else [(k_eval, None)]

    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        present = torch.from_numpy((M[sel] > 0.5)).to(dev)
        meta = torch.from_numpy(META[sel]).to(dev) if META is not None else None
        acc = None
        for k_v, tf in views:
            imgs = torch.from_numpy(load_triplets(C, ND, sel, k_v, False, rng)).to(dev)
            if tf is not None:
                imgs = tf(imgs)
            # cache_enabled=False is not optional here. autocast keeps an fp16 shadow copy of
            # every weight it casts; five resident RADIO members are 12.2 GB of fp32 weights on
            # a 14.56 GB T4, which fits until the shadow copies land on top of it — that OOM'd
            # on a THREE-study sample. Disabling the cache re-casts per op and frees, at a cost
            # of ~11 ms per member per forward (~36 s over the whole test set), and leaves the
            # numerics identical to the fp32-vs-fp16 agreement measured on fold 1.
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_half,
                                cache_enabled=False):
                logits = model(imgs, present, meta)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite logits at inference (precision={precision}) — "
                                   f"this configuration is not safe for these weights")
            p = torch.sigmoid(logits.float()).cpu().numpy()
            acc = p if acc is None else acc + p
            del imgs, logits
        out[b0:b0 + len(sel)] = acc / len(views)
        del present, meta
    return out


def release(model, dev) -> None:
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def load_manifest(path: Path) -> dict:
    return json.loads((Path(path) / "manifest.json").read_text())
