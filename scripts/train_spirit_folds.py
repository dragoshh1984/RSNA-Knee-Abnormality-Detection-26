"""Train the Spirit arms (`huia`, NEXT_STEPS_spirit_faithful.md Stage C) on the per-compartment crop cache.

Same contract and artifacts as `scripts/train_v2_folds.py`, so `register_folds.py`, `wmil_merge_folds.py` and the
explorer work unchanged: frozen report-hash folds, holdout / train / hard / typical scored on the DEFAULT labels
(v2 + gold), training targets optionally from --train-label-table (the v2/JEV mix by project rule), seed 2026,
onecycle, val every epoch on BOTH the live and the EMA weights, val-optimal checkpoint, early stopping on patience.

Artifacts (models/<arm>/):
  config.json  fold{f}_curve.jsonl  fold{f}_steps.jsonl  fold{f}_attn.jsonl  fold{f}_meta.json
  fold{f}/best.pt (val-optimal, carries the full `spirit` config so `spirit.model.load_spirit_checkpoint` rebuilds it)
  fold{f}/preds_val.csv  fold{f}/preds_val_k8.csv  fold{f}/resume.pt (--resume)
  oof.csv  folds_progress.json  scores_folds.json  report.html

Selection is at --k-eval (4); the val-optimal best.pt is re-scored at each --final-k-eval (8) and reported alongside.

Usage (fold 0 of huia; see NEXT_STEPS_spirit_faithful.md "Build status"):
  uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v1 --folds 0 --out models/huia \
      --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv --resume
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import config as dcfg  # noqa: E402
from dualstage.data import drop_slots, load_targets  # noqa: E402
from rsna_baseline import config as rbcfg  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.env import log  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402
from spirit.data import CropArrays, CropMeta, crop_augment, make_loader, read_uids  # noqa: E402
from spirit.data import MultiCropArrays, MultiCropMeta, load_crop_meta, split_parts  # noqa: E402
from spirit.model import SpiritNet  # noqa: E402

PROJECT = Path(__file__).parent.parent

# indri's per-image activation with block checkpointing, measured at 336 px (577 tokens incl. CLS)
INDRI_MB_PER_IMG = (26.0, 38.0)
INDRI_TOKENS = 577
WHOLE = None        # piopio --whole-context 1: spirit.data.WholeArrays, set once in main(); None = huia
INDRI_IN = None     # Spirit-as-residual --residual-base: spirit.residual.IndriInputs, set once in main(); None = off


def train_targets_from_table(Y: np.ndarray, uids, table: Path) -> tuple[np.ndarray, int]:
    """Imported from train_v2_folds so the train-label override is byte-identical to every other arm's."""
    from train_v2_folds import train_targets_from_table as _t
    return _t(Y, uids, table, log)


def model_kwargs(args) -> dict:
    return {"d": args.d_model, "heads": args.heads, "layers": args.layers, "ff": args.ff, "dropout": args.dropout,
            "n_freq": args.n_freq, "min_mm": args.min_mm, "max_mm": args.max_mm, "bias_init": args.bias_init,
            "maxcomp_topk": args.maxcomp_topk,
            # key present only when on, so huia's config / variant / resume check stay byte-identical
            **({"whole_context": True} if args.whole_context else {}),
            # diagnosis-2026-10-13 options, same rule (absent when off)
            **({"encoder_img": int(args.encoder_img)} if args.encoder_img else {}),
            **({"whole_img": int(args.whole_img)} if args.whole_img else {}),
            **({"whole_mask": _mask_list(args)} if _mask_list(args) else {}),
            **({"no_crops": True} if args.no_crops else {}),
            # Spirit-as-residual (2026-10-15), same rule (absent when off)
            **({"residual": True, "residual_gate_init": float(args.residual_gate_init)} if args.residual_base else {}),
            # first-order residual init (2026-10-15), same rule (absent at the default gate0)
            **({"residual_init": str(args.residual_init)} if args.residual_init != "gate0" else {})}


def _residual_cfg(args) -> dict:
    """The residual block of variant() / spirit_cfg(): what the base is and how it is windowed."""
    return {"base": str(args.residual_base), "base_k_eval": int(args.residual_base_k_eval),
            "base_train": str(args.residual_base_train), "base_k_train": _base_k_train(args),
            **({"base_jitter": float(args.residual_base_jitter)} if args.residual_base_train == "live" else {}),
            "dualstage_cache": str(args.residual_dualstage_cache)}


def _base_k_train(args) -> int:
    if args.residual_base_k_train:
        return int(args.residual_base_k_train)
    return 4 if args.residual_base_train == "live" else int(args.residual_base_k_eval)   # live: indri's k_train 4


def _mask_list(args) -> list[str]:
    out = [x.strip() for x in str(args.whole_mask_findings).split(",") if x.strip()]
    bad = [x for x in out if x not in TARGETS]
    if bad:
        raise SystemExit(f"--whole-mask-findings: unknown findings {bad}; valid {TARGETS}")
    return out


def _whole_k_train(args) -> int:
    return int(args.whole_k_train) if args.whole_k_train else int(args.k_train)


def _whole_k_eval(args) -> int:
    return int(args.whole_k_eval) if args.whole_k_eval else int(args.k_eval)


def spirit_cfg(args, meta: CropMeta) -> dict:
    """Everything needed to rebuild the architecture (spirit.model.build_spirit_model); saved in every best.pt."""
    return {"backbone": args.backbone,
            **({"crop_parts": meta.to_dict()} if isinstance(meta, MultiCropMeta) else {"crop_meta": meta.to_dict()}),
            "model_kwargs": model_kwargs(args),
            "unfreeze_last": int(args.unfreeze_last),
            "factor_lora": ({"r": int(args.factor_lora_r), "alpha": float(args.factor_lora_alpha),
                             "targets": args.factor_lora_targets} if args.factor_lora_r > 0 else None),
            "k_eval": int(args.k_eval), "final_k_eval": _final_ks(args),
            **({"whole_k_eval": int(args.whole_k_eval)} if args.whole_k_eval else {}),
            **({"init_encoder": str(args.init_encoder)} if args.init_encoder else {}),
            **({"whole": {"slots": list(WHOLE.slots), "cache": str(args.whole_cache), "img": int(WHOLE.shape[-1]),
                          "geometry": "spirit.data.whole_geometry(xview geometry)"}} if args.whole_context else {}),
            **({"residual": {**_residual_cfg(args), "final_base_k": {str(lab): kw_ for lab, _, kw_ in _final_specs(args)},
                             "deploy": "logit = indri logits (spirit.residual.indri_logits, base_k_eval or the final "
                                       "spec's base k) + res_gate * crop-branch logits"}} if args.residual_base else {}),
            **({"freeze_encoder": True} if args.freeze_encoder else {})}


def variant(args) -> dict:
    """Config block compared verbatim by wmil_merge_folds (no data-dependent values here)."""
    return {"design": "spirit", "backbone": args.backbone, "spirit_crops": str(args.spirit_crops),
            "k_train": args.k_train, "k_eval": args.k_eval, "batch": args.batch, "epochs": args.epochs,
            "patience": args.patience, "lr_encoder": args.lr_encoder, "lr_new": args.lr_new,
            "unfreeze_last": args.unfreeze_last,
            "factor_lora": ({"r": args.factor_lora_r, "alpha": args.factor_lora_alpha, "lr": args.factor_lora_lr,
                             "lr_ratio": args.factor_lora_lr_ratio, "targets": args.factor_lora_targets}
                            if args.factor_lora_r > 0 else None),
            "ema_decay": args.ema_decay, "grad_ckpt": bool(args.grad_ckpt), "slice_jitter": args.slice_jitter,
            "stack_drop_p": args.stack_drop_p, "affine_aug": bool(args.affine_aug),
            "train_label_table": (str(args.train_label_table) if args.train_label_table else None),
            "lr_schedule": args.lr_schedule, "subset_n": int(args.subset_n), **model_kwargs(args),
            **({"whole_cache": str(args.whole_cache), "whole_jitter": float(args.whole_jitter)}
               if args.whole_context else {}),
            **({"whole_k_train": int(args.whole_k_train)} if args.whole_k_train else {}),
            **({"whole_k_eval": int(args.whole_k_eval)} if args.whole_k_eval else {}),
            **({"init_encoder": str(args.init_encoder)} if args.init_encoder else {}),
            **({"lr_start_frac": float(args.lr_start_frac)} if args.lr_schedule != "onecycle" else {}),
            **({"residual_cfg": _residual_cfg(args)} if args.residual_base else {}),
            **({"residual_gate_lr_mult": float(args.residual_gate_lr_mult)} if args.residual_gate_lr_mult != 1.0 else {}),
            **({"freeze_encoder": True} if args.freeze_encoder else {})}


def _final_specs(args) -> list[tuple]:
    """--final-k-eval entries -> [(label, crop k, WHOLE k or None)]. "8" = crops and WHOLE at 8 (piopio rule; label
    the int 8, as before); "8:16" = crops at 8, WHOLE at 16 (label "8w16"). Residual arms: the second number is the
    frozen indri base's k (its full view), "8" = base at --residual-base-k-eval."""
    out = []
    for x in str(args.final_k_eval).split(","):
        x = x.strip()
        if not x:
            continue
        if ":" in x:
            a, b_ = (int(v) for v in x.split(":"))
            if a > 0 and b_ > 0:
                out.append((f"{a}w{b_}", a, b_))
        else:
            k = int(x)
            if k > 0 and k != args.k_eval:
                out.append((k, k, None))
    return out


def _final_ks(args) -> list:
    return [lab for lab, _, _ in _final_specs(args)]


def batches_of(idx: np.ndarray, batch: int, drop_last: bool) -> list[np.ndarray]:
    out = [np.sort(idx[b:b + batch]) for b in range(0, len(idx), batch)]
    if drop_last and out and len(out[-1]) < batch:
        out = out[:-1]
    return out


def to_dev(bt: dict, dev) -> dict:
    return {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items() if k != "sel"}


@torch.no_grad()
def predict(model, arrays: CropArrays, idx: np.ndarray, dev, batch: int, k: int, workers: int,
            whole_k: int | None = None, no_crops: bool = False, base: np.ndarray | None = None):
    """fp32 eval at k triplets per present stack (deterministic centres); WHOLE at whole_k (None = k).
    ``base`` (N_crop, 12): residual arms, the frozen indri logits of every study (`BaseLogitCache.get`).
    -> (probs, n_nonfinite, attn mass (Q, C))."""
    was = model.training
    model.eval()
    out, mass, n_mass = [], None, 0
    extra = {}
    if whole_k is not None:
        extra["whole_k"] = int(whole_k)
    if no_crops:
        extra["no_crops"] = True
    loader = make_loader(arrays, batches_of(idx, batch, False), k, False, 0, 0, workers,
                         **({"whole": WHOLE} if WHOLE is not None else {}), **extra)
    for bt in loader:
        bkw = {} if base is None else {"base": base_batch(base, bt["sel"].numpy(), dev)}
        t = to_dev(bt, dev)
        with torch.autocast("cuda", enabled=False):
            if isinstance(arrays, MultiCropArrays):
                z, ax = model.forward_multi(split_parts(t, len(arrays.parts)), return_aux=True,
                                            **({"whole": whole_dict(t)} if WHOLE is not None else {}), **bkw)
            else:
                z, ax = model(t["imgs"], t["present"], t["centre"], t["inplane"], return_aux=True,
                              **({"whole": whole_dict(t)} if WHOLE is not None else {}), **bkw)
        out.append(torch.sigmoid(z.float()).cpu().numpy())
        m = ax["attn_mass"].sum(0).cpu().numpy()
        mass = m if mass is None else mass + m
        n_mass += z.shape[0]
    model.train(was)
    p = np.concatenate(out) if out else np.zeros((0, len(TARGETS)), np.float32)
    n_bad = int((~np.isfinite(p)).sum())
    return (np.nan_to_num(p, nan=0.5) if n_bad else p), n_bad, (mass / max(n_mass, 1) if mass is not None else None)


def base_batch(base: np.ndarray, sel: np.ndarray, dev) -> torch.Tensor:
    """Residual arms: the cached indri logits of one batch's studies; a missing row is a bug, never a 0."""
    b = base[np.asarray(sel, np.int64)]
    if not np.isfinite(b).all():
        raise RuntimeError(f"residual base logits missing for {int((~np.isfinite(b).all(1)).sum())} studies of a batch")
    return torch.from_numpy(np.ascontiguousarray(b)).to(dev)


def whole_dict(t: dict, present=None, theta=None) -> dict:
    """forward(whole=...) from a device batch (piopio)."""
    return {"w_imgs": t["w_imgs"], "w_present": t["w_present"] if present is None else present,
            "w_centre": t["w_centre"], "w_axes": t["w_axes"], "w_ok": t["w_ok"],
            **({"w_theta": theta} if theta is not None else {})}


def cohort_scores(yv, pv, is_hard) -> dict:
    return {"hard": (macro_auc(yv[is_hard], pv[is_hard]) if is_hard.any() else None),
            "typical": (macro_auc(yv[~is_hard], pv[~is_hard]) if (~is_hard).any() else None)}


def memory_estimate(model: SpiritNet, imgs_per_fwd: float, tokens_per_img: int) -> dict:
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    state_gb = (n_all * 4 * 2 + n_tr * (4 + 8)) / 1e9            # weights + EMA copy + grads + AdamW moments
    scale = tokens_per_img / INDRI_TOKENS
    act = [imgs_per_fwd * mb * scale / 1e3 for mb in INDRI_MB_PER_IMG]
    return {"params_total_M": n_all / 1e6, "params_trainable_M": n_tr / 1e6, "state_gb": state_gb,
            "act_gb_lo": act[0], "act_gb_hi": act[1], "total_gb_lo": state_gb + act[0],
            "total_gb_hi": state_gb + act[1], "imgs_per_forward": imgs_per_fwd, "tokens_per_img": tokens_per_img,
            "mb_per_img_scaled": [mb * scale for mb in INDRI_MB_PER_IMG]}


def grad_norm(params) -> float:
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(g).norm()) if g else 0.0


def save_fold_artifacts(args, meta, fold, uids, va, state, pv, yv, best, best_ep):
    fdir = args.out / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "spirit": spirit_cfg(args, meta), "fold": fold, "seed": args.seed,
                "backbone": args.backbone, "unfreeze_last": args.unfreeze_last,
                "factor_lora": ({"r": int(args.factor_lora_r), "alpha": float(args.factor_lora_alpha),
                                 "targets": args.factor_lora_targets, "unfreeze_last": int(args.unfreeze_last)}
                                if args.factor_lora_r > 0 else None),
                "holdout": best, "best_epoch": best_ep}, fdir / "best.pt")
    df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
    for j, tgt in enumerate(TARGETS):
        df[f"pred__{tgt}"] = pv[:, j]
    for j, tgt in enumerate(TARGETS):
        df[f"true__{tgt}"] = yv[:, j]
    df.to_csv(fdir / "preds_val.csv", index=False)
    return df


def run_fold(fold, args, meta, arrays, uids, Y, W, Ytr, folds, keep, is_hard_all, dev):
    va = np.array([i for i in np.where(folds == fold)[0] if keep[i]])
    tr = np.array([i for i in np.where(folds != fold)[0] if keep[i]])
    log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} ===")
    if args.subset_n > 0:
        tr = tr[:args.subset_n]
        va = tr.copy()
        log(f"  *** OVERFIT GATE: {len(tr)} studies, holdout == train subset. Plumbing check, never a score. ***")

    torch.manual_seed(args.seed)
    multi = isinstance(meta, MultiCropMeta)
    if multi:
        model = SpiritNet(meta.compartments, meta.slot_comp(0), meta.parts[0].meta.slot_tags(),
                          meta.parts[0].meta.crop_mm, img=meta.parts[0].H, backbone=args.backbone,
                          pretrained=not args.no_pretrained, **model_kwargs(args), parts=meta.model_parts(),
                          **({"whole_slots": WHOLE.slots} if WHOLE is not None else {}))
    else:
        model = SpiritNet(meta.compartments, meta.slot_comp(), meta.slot_tags(), meta.crop_mm, img=meta.R,
                          backbone=args.backbone, pretrained=not args.no_pretrained, **model_kwargs(args),
                          **({"whole_slots": WHOLE.slots} if WHOLE is not None else {}))
    model.crop_meta = meta
    if args.unfreeze_last > 0:
        fr, trn = model.unfreeze_last(args.unfreeze_last)
        log(f"  encoder: last {args.unfreeze_last} blocks trainable ({trn / 1e6:.2f}M), frozen {fr / 1e6:.2f}M")
    if args.factor_lora_r > 0:
        n_wr, n_ad = model.apply_factor_lora(args.unfreeze_last, args.factor_lora_r, args.factor_lora_alpha,
                                             tuple(x for x in args.factor_lora_targets.split(",") if x))
        log(f"  SERIES ADAPTERS: factor-LoRA r={args.factor_lora_r} a={args.factor_lora_alpha:g} on {n_wr} layers, "
            f"{n_ad / 1e6:.3f}M params; slot tags "
            f"{meta.slot_tags().tolist() if not multi else [pm.meta.slot_tags().tolist() for pm in meta.parts]}")
    if args.init_encoder:
        src = Path(str(args.init_encoder).format(fold=fold, fsuf=("" if fold == 0 else f"-f{fold}")))
        src = src if src.is_absolute() else PROJECT / src
        info = model.init_encoder_from(src)
        log(f"  ENCODER INIT from {src}: {info['n_tensors']} encoder tensors (incl. factor-LoRA); source fold "
            f"{info['src_fold']} holdout {info['src_holdout']} @ep{info['src_best_epoch']}")
        if info["src_fold"] is not None and int(info["src_fold"]) != fold:
            raise SystemExit(f"--init-encoder {src} is fold {info['src_fold']}, not fold {fold}: it trained on this "
                             f"fold's holdout")
    if args.freeze_encoder:
        # residual crop branch, cheap variant: indri's encoder (+ its factor-LoRA adapters) frozen, only the
        # aggregator / embeddings / heads / gates train
        for p_ in model.encoder.parameters():
            p_.requires_grad = False
        log(f"  ENCODER FROZEN (--freeze-encoder): {sum(p_.numel() for p_ in model.encoder.parameters()) / 1e6:.2f}M "
            f"parameters incl. factor-LoRA")
    if args.grad_ckpt:
        model.set_grad_ckpt(True)
    model = model.to(dev)
    BASE = None          # residual: {"sel": (N,12) at base_k_eval, "train": (N,12) cache-mode train base, k: final}
    bl = None
    if args.residual_base:
        from spirit.residual import BaseLogitCache, member_path
        bsrc = member_path(args.residual_base, fold, PROJECT)      # same {fold}/{fsuf} rule as the oof base
        bfold = torch.load(bsrc, map_location="cpu", weights_only=False).get("fold")
        if bfold is not None and int(bfold) != fold:
            raise SystemExit(f"--residual-base {bsrc} is fold {bfold}, not fold {fold}: it trained on this fold's holdout")
        rcd = args.residual_cache_dir if args.residual_cache_dir.is_absolute() else PROJECT / args.residual_cache_dir
        bl = BaseLogitCache(rcd, bsrc, INDRI_IN, dev, log)
        kb, kt = int(args.residual_base_k_eval), _base_k_train(args)
        # oof: the fold-f member is needed on the holdout only (its in-sample train logits are what oof replaces)
        BASE = {"sel": bl.get(kb, va if args.residual_base_train == "oof" else np.concatenate([tr, va]))}
        if args.residual_base_train == "cache":
            BASE["train"] = BASE["sel"] if kt == kb else bl.get(kt, tr)
        elif args.residual_base_train == "oof":
            # HONEST training base: each training study's logits from the indri member it is held out in
            from spirit.residual import oof_base_logits
            BASE["train"], _ = oof_base_logits(args.residual_base, folds, tr, kt, rcd, INDRI_IN, dev, PROJECT,
                                               exclude_fold=fold, log=log)
            ytb = (Y[tr] > 0.5).astype(int)
            sig = lambda z: 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
            ins_z, ins_done = bl._load(kt)                  # in-sample comparison only if already cached (no compute)
            ins_r = INDRI_IN.rows[tr]
            ins_s = (f" vs the in-sample fold-{fold} member {macro_auc(ytb, sig(ins_z[ins_r])):.4f}"
                     if ins_done[ins_r].all() else " (in-sample fold-member logits not cached; no comparison)")
            log(f"  RESIDUAL OOF BASE: train-study AUC of the oof base {macro_auc(ytb, sig(BASE['train'][tr])):.4f}"
                f"{ins_s} (default labels)")
        for _lab, _kc, kw_ in _final_specs(args):
            kf_ = int(kw_) if kw_ is not None else kb
            if kf_ not in BASE:
                BASE[kf_] = BASE["sel"] if kf_ == kb else bl.get(kf_, va)
        if args.residual_base_train != "live":
            bl.release()
        yb = (Y[va] > 0.5).astype(int)
        pb = 1.0 / (1.0 + np.exp(-BASE["sel"][va].astype(np.float64)))
        log(f"  RESIDUAL BASE {bsrc} (fold {bfold}): holdout of indri ALONE at k{kb} = {macro_auc(yb, pb):.4f}"
            + "".join(f", k{kf_} {macro_auc(yb, 1.0 / (1.0 + np.exp(-BASE[kf_][va].astype(np.float64)))):.4f}"
                      for kf_ in BASE if isinstance(kf_, int) and kf_ != kb)
            + f"; train base = {args.residual_base_train} k{kt}"
            + (f" jitter {args.residual_base_jitter}" if args.residual_base_train == "live" else ""))
    n_enc = sum(p.numel() for n_, p in model.named_parameters() if n_.startswith("encoder.") and ".flora_" not in n_)
    n_agg = sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("encoder."))
    log(f"  params: encoder {n_enc / 1e6:.2f}M, aggregator+heads {n_agg / 1e6:.3f}M, "
        f"total {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # images per forward = batch x mean present stacks x k_train (from this fold's training studies)
    if multi:
        # crop-token-equivalent stacks: a part's image has (H/ps)(W/ps)+prefix tokens vs the 224 px crop's 257
        ps_ = model._ps
        sp = [x[tr] for x in arrays.stacks_per_part()]
        teq = [((pm.H // ps_) * (pm.W // ps_) + model.n_prefix) / (model.grid ** 2 + model.n_prefix)
               for pm in meta.parts]
        for pm, x, te_ in zip(meta.parts, sp, teq):
            log(f"  PART {pm.name}: {pm.H}x{pm.W} px scale {pm.scale}, {x.mean():.2f} stacks/study, "
                f"{te_:.2f} x 224-px tokens/img")
        stacks = sum(x * te_ for x, te_ in zip(sp, teq))
    else:
        stacks = np.asarray(arrays.open().mask[tr].any(-1)).reshape(len(tr), -1).sum(1)
    n_whole = 0.0
    if WHOLE is not None:
        n_whole = float(((WHOLE.M[tr] > 0.5) & (WHOLE.ND[tr] > 0)).sum(1).mean())
        log(f"  WHOLE context: {n_whole:.2f} present slots/study -> +{args.batch * n_whole * _whole_k_train(args):.0f} "
            f"images/forward (336 px slot cache "
            + (f"resized to {model.whole_img})" if model.whole_img != WHOLE.shape[-1] else "at native resolution)"))
    if args.no_crops:
        stacks = stacks * 0
    if WHOLE is not None and (model.whole_img != model.img or _whole_k_train(args) != args.k_train):
        # crop-token-equivalent images: WHOLE at whole_img has (whole_img/ps)^2 tokens per image
        wtok = (model.whole_img // (model.img // model.grid)) ** 2 + model.n_prefix
        n_eq = float(stacks.mean()) * args.k_train + n_whole * _whole_k_train(args) * wtok / (model.grid ** 2 + model.n_prefix)
        log(f"  WHOLE at {model.whole_img} px ({wtok} tokens/img), k_train {_whole_k_train(args)}: "
            f"{args.batch * n_whole * _whole_k_train(args):.0f} WHOLE images/forward")
        est = memory_estimate(model, args.batch * n_eq, model.grid ** 2 + model.n_prefix)
    else:
        est = memory_estimate(model, args.batch * (float(stacks.mean()) + n_whole) * args.k_train,
                              model.grid ** 2 + model.n_prefix)
    log(f"  BUDGET: {stacks.mean():.1f} present crop stacks/study (min {stacks.min()}, max {stacks.max()}) -> "
        f"{est['imgs_per_forward']:.0f} images/forward at batch {args.batch} x k_train {args.k_train} "
        f"({est['tokens_per_img']} tokens/img); est. GPU {est['total_gb_lo']:.1f}-{est['total_gb_hi']:.1f} GB "
        f"(state {est['state_gb']:.1f} GB + activations {est['act_gb_lo']:.1f}-{est['act_gb_hi']:.1f} GB at "
        f"{est['mb_per_img_scaled'][0]:.1f}-{est['mb_per_img_scaled'][1]:.1f} MB/img, indri's 26-38 MB x "
        f"{est['tokens_per_img']}/{INDRI_TOKENS} tokens)")

    groups = model.param_groups(args.lr_encoder, args.lr_new, dcfg.WEIGHT_DECAY,
                                args.factor_lora_lr if args.factor_lora_r > 0 else None, args.factor_lora_lr_ratio,
                                **({"res_gate_lr_mult": float(args.residual_gate_lr_mult)}
                                   if args.residual_gate_lr_mult != 1.0 else {}))
    opt = torch.optim.AdamW(groups)
    ema = None
    if args.ema_decay > 0:
        from dualstage.ema import ModelEma
        ema = ModelEma(model, args.ema_decay)
    steps = max(args.epochs * (len(tr) // args.batch), 1)
    if args.lr_schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                    total_steps=steps, pct_start=0.15)
    else:
        # "cosine": no warmup. Starts at lr * --lr-start-frac and decays to 0. For runs whose encoder is initialised
        # from a CONVERGED model: re-warming it to the one-cycle peak diverged guina at its peak (2026-10-14).
        for g in opt.param_groups:
            g["lr"] = g["lr"] * float(args.lr_start_frac)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    log(f"  groups {[(g.get('name'), g['lr'], sum(p.numel() for p in g['params'])) for g in opt.param_groups]}")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    p_enc = [p for n_, p in model.named_parameters() if n_.startswith("encoder.") and ".flora_" not in n_
             and p.requires_grad]
    p_fa = [p for n_, p in model.named_parameters() if n_.endswith("flora_A")]
    p_fb = [p for n_, p in model.named_parameters() if n_.endswith(("flora_Bp", "flora_Bc"))]
    p_gate = [model.maxcomp_gate]
    p_agg = [p for n_, p in model.named_parameters() if not n_.startswith("encoder.") and n_ not in ("maxcomp_gate",
                                                                                                 "res_gate")]

    Yfit = Y if Ytr is None else Ytr
    yv, ytr = (Y[va] > 0.5).astype(int), (Yfit[tr] > 0.5).astype(int)   # as train_v2_folds: train metric on the fitted targets
    is_hard = is_hard_all[va]
    best, best_ep, best_pv, best_state = -1.0, -1, None, None
    t0 = time.time()
    ckpt = args.out / f"fold{fold}" / "resume.pt"
    start_ep = 0
    if args.resume and ckpt.is_file():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        if st.get("variant") != variant(args):
            raise SystemExit(f"{ckpt} was written by a different config; refusing to resume")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        if ema is not None:
            ema.load_state_dict(st["ema"])
        start_ep, best, best_ep, best_pv = st["epoch"], st["best"], st["best_ep"], st["best_pv"]
        np.random.set_state(st["np_state"])
        torch.set_rng_state(st["torch_state"].cpu())
        if st.get("cuda_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st["cuda_state"].cpu())
        log(f"  RESUMED fold {fold} from epoch {start_ep} (best {best:.4f} @ep{best_ep})")
        if args.patience and best_ep > 0 and start_ep - best_ep >= args.patience:
            log(f"  fold {fold}: already early-stopped at epoch {start_ep}; not training further")
            start_ep = args.epochs

    meta_path = args.out / f"fold{fold}_meta.json"
    if not meta_path.is_file():
        meta_path.write_text(json.dumps({"params": sum(p.numel() for p in model.parameters()),
                                         "params_trainable": sum(p.numel() for p in model.parameters()
                                                                 if p.requires_grad),
                                         "n_train": int(len(tr)), "n_val": int(len(va)),
                                         "init_loss_expected": float(np.log(2.0)), "budget": est}, indent=1))
    if BASE is not None and start_ep == 0 and float(args.residual_gate_init) == 0.0:
        # init equivalence: with res_gate = 0 the model's holdout prediction IS indri's
        # (also under --residual-init head0: gate 1 x delta 0 with a zeroed last layer, logits == base bitwise)
        p0, _, _ = predict(model, arrays, va, dev, args.eval_batch or args.batch, args.k_eval, args.workers,
                           base=BASE["sel"])
        # same float32 sigmoid as predict(): with res_gate == 0 the logits are base + 0 * delta == base exactly
        pb0 = torch.sigmoid(torch.from_numpy(np.ascontiguousarray(BASE["sel"][va]))).numpy()
        rinit = {"init_holdout": float(macro_auc(yv, p0)), "base_holdout": float(macro_auc(yv, pb0)),
                 "init_maxdiff_prob_vs_base": float(np.abs(p0 - pb0).max())}
        log(f"  RESIDUAL INIT CHECK: holdout at step 0 {rinit['init_holdout']:.6f} vs indri alone "
            f"{rinit['base_holdout']:.6f}; max |p - p_indri| {rinit['init_maxdiff_prob_vs_base']:.2e}")
        mj = json.loads(meta_path.read_text())
        mj["residual_init"] = rinit
        meta_path.write_text(json.dumps(mj, indent=1))
    step = start_ep * (len(tr) // args.batch)
    for ep in range(start_ep, args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        loader = make_loader(arrays, batches_of(perm, args.batch, True), args.k_train, True, args.seed, ep,
                             args.workers, max_jit=args.slice_jitter,
                             **({"whole": WHOLE, "whole_jit": args.whole_jitter} if WHOLE is not None else {}),
                             **({"whole_k": _whole_k_train(args)} if args.whole_k_train else {}),
                             **({"no_crops": True} if args.no_crops else {}))
        tot, nstep, skipped, te = 0.0, 0, 0, time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for bi_, bt in enumerate(loader):
            sel = bt["sel"].numpy()
            bkw = {}
            if BASE is not None:
                if args.residual_base_train == "live":
                    # indri's training windowing, own RNG stream per (seed, epoch, batch): resume replays it
                    bkw["base"] = bl.live(sel, _base_k_train(args), args.residual_base_jitter,
                                          np.random.default_rng([args.seed, ep, bi_, 2])).float()
                else:
                    bkw["base"] = base_batch(BASE["train"], sel, dev)
            t = to_dev(bt, dev)
            if multi:
                pin = split_parts(t, len(meta.parts))
                for q in pin:
                    if args.affine_aug:
                        q["imgs"], th_ = crop_augment(q["imgs"], rbcfg.AUG_ROT_DEG, rbcfg.AUG_SCALE,
                                                      rbcfg.AUG_SHIFT, rbcfg.AUG_INTENSITY)
                        q["theta"] = th_.reshape(*q["imgs"].shape[:3], 2, 3)
                # one stack-dropout bag across all parts (never empties a study)
                cat = drop_slots(torch.cat([q["present"] for q in pin], 1), args.stack_drop_p).bool()
                for q, pr in zip(pin, cat.split([q["present"].shape[1] for q in pin], 1)):
                    q["present"] = pr
                imgs = pin[0]["imgs"]
                present = cat
            else:
                imgs, theta = t["imgs"], None
                if args.affine_aug:
                    imgs, theta = crop_augment(imgs, rbcfg.AUG_ROT_DEG, rbcfg.AUG_SCALE, rbcfg.AUG_SHIFT,
                                               rbcfg.AUG_INTENSITY)
                    theta = theta.reshape(*imgs.shape[:3], 2, 3)
                present = drop_slots(t["present"], args.stack_drop_p).bool()
            wkw = {}
            if WHOLE is not None:
                w_imgs, w_theta = t["w_imgs"], None
                if args.affine_aug:
                    w_imgs, w_theta = crop_augment(w_imgs, rbcfg.AUG_ROT_DEG, rbcfg.AUG_SCALE, rbcfg.AUG_SHIFT,
                                                   rbcfg.AUG_INTENSITY)
                    w_theta = w_theta.reshape(*w_imgs.shape[:3], 2, 3)
                wkw["whole"] = dict(whole_dict(t, drop_slots(t["w_present"], args.stack_drop_p).bool(), w_theta),
                                    w_imgs=w_imgs)
            y = torch.from_numpy(Yfit[sel]).to(dev)
            w = torch.from_numpy(W[sel]).to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                if multi:
                    z = model.forward_multi(pin, **wkw, **bkw)
                else:
                    z = model(imgs, present, t["centre"], t["inplane"], theta=theta, **wkw, **bkw)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y, reduction="none")
                        * w).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            g_parts = None
            if step % args.log_every == 0:
                g_parts = {"g__encoder": grad_norm(p_enc), "g__flora_A": grad_norm(p_fa),
                           "g__flora_B": grad_norm(p_fb), "g__aggregator": grad_norm(p_agg),
                           "g__gate": grad_norm(p_gate),
                           **({"g__res_gate": grad_norm([model.res_gate])} if BASE is not None else {})}
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gn):
                skipped += 1
                opt.zero_grad(set_to_none=True); scaler.update(); sched.step(); step += 1
                continue
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                ema.update(model)
            tot += float(loss.item()); nstep += 1
            if g_parts is not None:
                srow = {"step": step + 1, "epoch": ep + 1, "loss": float(loss.item()), "gnorm": float(gn),
                        "clipped": bool(float(gn) > 5.0), "lr": opt.param_groups[0]["lr"], **g_parts,
                        "gate": model.maxcomp_gate.detach().float().cpu().tolist(),
                        **({"res_gate": model.res_gate.detach().float().cpu().tolist()} if BASE is not None else {}),
                        "imgs_per_forward": int(present.sum()) * imgs.shape[2]
                        + (int(wkw["whole"]["w_present"].sum()) * imgs.shape[2] if wkw else 0)}
                with (args.out / f"fold{fold}_steps.jsonl").open("a") as fh:
                    fh.write(json.dumps(srow) + "\n")
            step += 1
        train_sec = time.time() - te

        ekw = {**({"whole_k": _whole_k_eval(args)} if args.whole_k_eval else {}),
               **({"no_crops": True} if args.no_crops else {}),
               **({"base": BASE["sel"]} if BASE is not None else {})}
        pv, nb_v, mass = predict(model, arrays, va, dev, args.eval_batch or args.batch, args.k_eval, args.workers,
                                 **ekw)
        d = macro_auc(yv, pv)
        d_live, ema_sel, d_e = d, False, None
        if ema is not None:
            pv_e, nb_e, mass_e = predict(ema.module, arrays, va, dev, args.eval_batch or args.batch, args.k_eval,
                                         args.workers, **ekw)
            d_e = macro_auc(yv, pv_e)
            nb_v += nb_e
            if d_e > d:
                d, pv, mass, ema_sel = d_e, pv_e, mass_e, True
        src = ema.module if ema_sel else model
        n_tm = min(args.train_metric_n, len(tr))
        # oof base: the train metric adds the base the model is trained on (key absent otherwise = unchanged)
        pt, nb_t, _ = predict(model, arrays, tr[:n_tm], dev, args.eval_batch or args.batch, args.k_eval, args.workers,
                              **{**ekw, **({"base": BASE["train"]} if BASE is not None
                                           and args.residual_base_train == "oof" else {})})
        t_auc = macro_auc(ytr[:n_tm], pt)
        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d, "train": t_auc,
               "skipped_steps": skipped, "nonfinite_preds": nb_v + nb_t, "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - te, 1), "train_sec": round(train_sec, 1),
               "pred_std": float(pv.std(0).mean()), **cohort_scores(yv, pv, is_hard)}
        if ema is not None:
            row.update(holdout_live=d_live, holdout_ema=d_e, ema_selected=ema_sel, ema_minus_live=d_e - d_live,
                       ema_steps=ema.step)
        if dev.type == "cuda":
            row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        with torch.no_grad():
            row["maxcomp_gate_contusion"], row["maxcomp_gate_fracture"] = \
                [float(x) for x in src.maxcomp_gate.detach().cpu()]
            if BASE is not None:
                rg = src.res_gate.detach().float().cpu()
                row["res_gate_mean"], row["res_gate_absmax"] = float(rg.mean()), float(rg.abs().max())
                row["res_gate"] = dict(zip(TARGETS, [float(v) for v in rg]))
            bias_shift = (src.comp_bias.detach() - src.comp_bias_init).abs().max()
            row["comp_bias_max_shift"] = float(bias_shift)
            mods = [m for ms in src._flora_by_block.values() for m in ms]
            if mods:
                for gi, gname in enumerate(("sag", "cor", "ax")):
                    row[f"flora_B_plane_{gname}"] = float(torch.stack([m.flora_Bp[gi].pow(2).mean()
                                                                       for m in mods]).mean().sqrt())
                for gi, gname in enumerate(("fs_fluid", "t1", "nonfs_fluid")):
                    row[f"flora_B_contrast_{gname}"] = float(torch.stack([m.flora_Bc[gi].pow(2).mean()
                                                                          for m in mods]).mean().sqrt())
        if mass is not None:
            # how much of each finding query's last-layer attention lands in its preferred compartment
            from spirit.model import PREFERRED
            for f, comp in PREFERRED.items():
                if comp in meta.compartments:
                    row[f"attn_own__{f}"] = float(mass[TARGETS.index(f), meta.compartments.index(comp)])
            comps_att = meta.compartments + (["WHOLE"] if WHOLE is not None else [])
            if WHOLE is not None:
                for j, f in enumerate(TARGETS):
                    row[f"attn_whole__{f}"] = float(mass[j, -1])
            with (args.out / f"fold{fold}_attn.jsonl").open("a") as fh:
                fh.write(json.dumps({"epoch": ep + 1, "ema_selected": ema_sel, "compartments": comps_att,
                                     "attn_mass": {f: dict(zip(comps_att, [float(v) for v in mass[j]]))
                                                   for j, f in enumerate(TARGETS)},
                                     "comp_bias": {f: dict(zip(meta.compartments,
                                                               [float(v) for v in src.comp_bias[j].detach().cpu()]))
                                                   for j, f in enumerate(TARGETS)}}) + "\n")
        with (args.out / f"fold{fold}_curve.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        try:
            from lift3d.run_report import write_report
            write_report(args.out)
        except Exception as exc:          # a report bug must not cost the GPU run
            log(f"  REPORT FAILED fold {fold} epoch {ep + 1}: {type(exc).__name__}: {exc}")
        log(f"  fold {fold} epoch {ep + 1}/{args.epochs}  loss {row['loss']:.4f}  holdout {d:.4f}"
            f"{' (EMA)' if ema_sel else ''}  train {t_auc:.4f}  hard {row['hard']}  ({row['sec']:.0f}s)"
            + (f"  SKIPPED {skipped}" if skipped else ""))

        if d > best:
            best, best_ep, best_pv = d, ep + 1, pv.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
            save_fold_artifacts(args, meta, fold, uids, va, best_state, best_pv, yv, best, best_ep)
        if args.resume:
            tmp = ckpt.with_suffix(".tmp")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1, "best": best, "best_ep": best_ep,
                        "best_pv": best_pv, "np_state": np.random.get_state(), "torch_state": torch.get_rng_state(),
                        "cuda_state": (torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
                        "variant": variant(args), **({"ema": ema.state_dict()} if ema is not None else {})}, tmp)
            tmp.replace(ckpt)
        if args.patience and (ep + 1) - best_ep >= args.patience:
            log(f"  fold {fold}: early stop at epoch {ep + 1} ({args.patience} epochs since best {best:.4f} "
                f"@ep{best_ep})")
            break

    if best_state is None and best_ep > 0:
        best_state = torch.load(args.out / f"fold{fold}" / "best.pt", map_location="cpu", weights_only=False)["model"]
    df = save_fold_artifacts(args, meta, fold, uids, va, best_state, best_pv, yv, best, best_ep)
    detail = {"fold": fold, "best_holdout": best, "best_epoch": best_ep, "n_holdout": int(len(va)),
              **cohort_scores(yv, best_pv, is_hard)}
    for kf, kc, kw_ in _final_specs(args):
        try:
            model.load_state_dict(best_state)
            fb = max(1, (args.eval_batch or args.batch) * args.k_eval // (kc if BASE is not None else max(kc, kw_ or 0)))
            pk, _, _ = predict(model, arrays, va, dev, fb, kc, args.workers,
                               **({"whole_k": kw_} if kw_ is not None and BASE is None else {}),
                               **({"no_crops": True} if args.no_crops else {}),
                               **({"base": BASE[int(kw_) if kw_ is not None else int(args.residual_base_k_eval)]}
                                  if BASE is not None else {}))
            dk = macro_auc(yv, pk)
            dfk = df.copy()
            for j, tgt in enumerate(TARGETS):
                dfk[f"pred__{tgt}"] = pk[:, j]
            dfk.to_csv(args.out / f"fold{fold}" / f"preds_val_k{kf}.csv", index=False)
            detail[f"best_holdout_k{kf}"] = float(dk)
            cs = cohort_scores(yv, pk, is_hard)
            detail[f"hard_k{kf}"], detail[f"typical_k{kf}"] = cs["hard"], cs["typical"]
            log(f"  fold {fold}: val-optimal best.pt @ k_eval {kf}: {dk:.4f} (selected at k_eval {args.k_eval}: "
                f"{best:.4f}, delta {dk - best:+.4f})")
        except Exception as exc:
            log(f"  FINAL-K re-score FAILED fold {fold} (k_eval {kf}): {type(exc).__name__}: {exc} -- best.pt / "
                f"preds_val.csv are unaffected")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    log(f"  fold {fold}: BEST {best:.4f} @ep{best_ep}  ({time.time() - t0:.0f}s)")
    if bl is not None:
        bl.release()
    del model, opt, sched, scaler, best_state, ema
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return detail, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spirit-crops", type=Path, default=PROJECT / "cache" / "spirit_crops_v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--eval-batch", type=int, default=0)
    ap.add_argument("--k-train", type=int, default=2, help="triplets per present (compartment, series) stack")
    ap.add_argument("--k-eval", type=int, default=4, help="selection k (per-epoch validation)")
    ap.add_argument("--final-k-eval", default="8", help="k values the val-optimal best.pt is re-scored at")
    ap.add_argument("--slice-jitter", type=float, default=1.0, help="train triplet-centre jitter, in stored slices")
    ap.add_argument("--stack-drop-p", type=float, default=dcfg.SLOT_DROP_P,
                    help="train-time dropout of present crop stacks (never empties a study)")
    ap.add_argument("--affine-aug", type=int, default=1, choices=(0, 1),
                    help="package rigid jitter per image; the XYZ tokens follow the same affine")
    ap.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder init (CPU tests only)")
    ap.add_argument("--unfreeze-last", type=int, default=9)
    ap.add_argument("--lr-encoder", type=float, default=8e-6)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", default="onecycle", choices=("onecycle", "cosine"),
                    help="onecycle (default, unchanged) or cosine = no warmup, start at lr*--lr-start-frac, decay to 0")
    ap.add_argument("--lr-start-frac", type=float, default=1.0, help="--lr-schedule cosine: starting LR as a fraction of each group's LR")
    ap.add_argument("--factor-lora-r", type=int, default=8)
    ap.add_argument("--factor-lora-alpha", type=float, default=16.0)
    ap.add_argument("--factor-lora-lr", type=float, default=1e-5)
    ap.add_argument("--factor-lora-lr-ratio", type=float, default=16.0)
    ap.add_argument("--factor-lora-targets", default="qkv,proj,fc1,fc2")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--grad-ckpt", type=int, default=1, choices=(0, 1))
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-freq", type=int, default=8)
    ap.add_argument("--min-mm", type=float, default=4.0)
    ap.add_argument("--max-mm", type=float, default=256.0)
    ap.add_argument("--bias-init", type=float, default=1.0, help="initial finding->compartment attention bias")
    ap.add_argument("--maxcomp-topk", type=int, default=16)
    ap.add_argument("--train-label-table", type=Path, default=None)
    ap.add_argument("--train-metric-n", type=int, default=250)
    ap.add_argument("--subset-n", type=int, default=0, help="overfit gate: train N studies, holdout = the same N")
    ap.add_argument("--allow-partial-cache", action="store_true",
                    help="drop studies the crop cache has not built (done=False) instead of refusing")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--whole-context", type=int, default=0, choices=(0, 1),
                    help="piopio: add the full-FOV 2D slot cache as a 7th context compartment WHOLE (0 = huia)")
    ap.add_argument("--whole-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--whole-jitter", type=float, default=3.0, help="WHOLE triplet-centre jitter (indri: 3)")
    ap.add_argument("--xv-manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest",
                    help="header geometry of the 2D slot cache (WHOLE token XYZ)")
    # ---- diagnosis 2026-10-13 (NEXT_STEPS_spirit_faithful.md); every default = huia / piopio unchanged
    ap.add_argument("--encoder-img", type=int, default=0,
                    help="build the encoder at this size with a dynamic pos-embed (336 = indri's; needed for "
                         "--whole-img != crop R and for --init-encoder from indri); 0 = crop R")
    ap.add_argument("--whole-img", type=int, default=0, help="WHOLE resolution fed to the encoder (336 = native, no "
                                                             "resize); 0 = crop R (piopio: 336 -> 224)")
    ap.add_argument("--whole-k-train", type=int, default=0, help="WHOLE triplets per slot in training (indri: 4); "
                                                                 "0 = --k-train")
    ap.add_argument("--whole-k-eval", type=int, default=0, help="WHOLE triplets per slot at selection (indri: 6); "
                                                                "0 = --k-eval")
    ap.add_argument("--whole-mask-findings", default="", help="comma list of findings whose query may not attend "
                                                              "WHOLE tokens (e.g. ACL)")
    ap.add_argument("--no-crops", type=int, default=0, choices=(0, 1),
                    help="WHOLE-only control: ignore the crop stacks (needs --whole-context 1)")
    ap.add_argument("--init-encoder", default="",
                    help="checkpoint whose encoder.* (incl. factor-LoRA) initialises ours; {fold} and {fsuf} "
                         "('' for fold 0, '-f<k>' otherwise) are substituted, e.g. models/indri{fsuf}/fold{fold}/best.pt "
                         "(fold-matched: that model never trained on this fold's holdout)")
    # ---- Spirit-as-residual (2026-10-15, NEXT_STEPS_spirit_faithful.md); every default = all earlier arms unchanged
    ap.add_argument("--residual-base", default="",
                    help="frozen anchored-query v2 checkpoint (indri, ruru = indri + ViT-Adapter, ...) whose logits "
                         "the crop branch adds to: logit = l_base + g * delta, g per finding init --residual-gate-init "
                         "(0 = step 0 is the base). {fold}/{fsuf} as --init-encoder, e.g. models/indri{fsuf}/fold{fold}/"
                         "best.pt or models/ruru{fsuf}/fold{fold}/best.pt (ruru/fold0, ruru-f1/fold1, ...; fold-matched, "
                         "refused otherwise). '' = off")
    ap.add_argument("--residual-base-k-eval", type=int, default=6,
                    help="base windows per slot at selection / train metric (indri: 6); finals take the k after ':'")
    ap.add_argument("--residual-base-train", default="cache", choices=("cache", "live", "oof"),
                    help="training base: cache = deterministic eval logits at --residual-base-k-train (exact, cached "
                         "once, no GPU cost per step); live = frozen indri forward per step on indri's training windowing "
                         "(k jittered centres, --residual-base-jitter; no affine aug / slot dropout); oof = HONEST "
                         "base: each training study's cached k logits from the --residual-base member of the fold it "
                         "is HELD OUT in (its report-hash fold), i.e. indri's genuine OOF logits; holdout base unchanged")
    ap.add_argument("--residual-base-k-train", type=int, default=0,
                    help="training base k (0 = --residual-base-k-eval for cache, 4 = indri's k_train for live)")
    ap.add_argument("--residual-base-jitter", type=float, default=3.0, help="live base: centre jitter (indri: 3)")
    ap.add_argument("--residual-gate-init", type=float, default=0.0, help="initial per-finding residual gate")
    ap.add_argument("--residual-init", default="gate0", choices=("gate0", "head0"),
                    help="gate0 = res_gate at --residual-gate-init (0), delta head random (second-order: dL/d delta = "
                         "g = 0); head0 = res_gate 1 and delta's last layer (head_w, head_b, maxcomp_gate) zeroed: step 0 "
                         "still equals the base bitwise, dL/d head_w first-order from step 1 (NEXT_STEPS_spirit_faithful.md "
                         "'First-order residual init')")
    ap.add_argument("--residual-gate-lr-mult", type=float, default=1.0,
                    help="res_gate lr = lr_new x this, in its own param group (1 = in new_nd, the earlier layout)")
    ap.add_argument("--residual-cache-dir", type=Path, default=Path("cache/residual_base"),
                    help="exact base-logit cache, keyed by checkpoint sha256 and k (shared by every residual arm)")
    ap.add_argument("--residual-dualstage-cache", type=Path, default=Path("cache/dualstage_24sl_336px"),
                    help="indri's 2D slot cache (its training input)")
    ap.add_argument("--freeze-encoder", type=int, default=0, choices=(0, 1),
                    help="freeze the whole crop encoder incl. factor-LoRA after --init-encoder (aggregator-only branch)")
    args = ap.parse_args()
    if args.residual_base_train == "oof" and "{fold}" not in str(args.residual_base):
        raise SystemExit("--residual-base-train oof needs a {fold}/{fsuf} template in --residual-base")
    if args.residual_base and (args.whole_context or args.no_crops):
        raise SystemExit("--residual-base: the full view is the frozen indri base; --whole-context / --no-crops are refused")
    if not args.residual_base and (args.residual_base_train != "cache" or args.residual_base_k_train
                                   or args.residual_gate_init != 0.0):
        raise SystemExit("--residual-base-* / --residual-gate-init need --residual-base")
    if not args.residual_base and (args.residual_init != "gate0" or args.residual_gate_lr_mult != 1.0):
        raise SystemExit("--residual-init / --residual-gate-lr-mult need --residual-base")
    if args.residual_init == "head0" and args.residual_gate_init != 0.0:
        raise SystemExit("--residual-init head0 sets the gate to 1; leave --residual-gate-init at 0")
    if (args.no_crops or args.whole_img or args.whole_k_train or args.whole_k_eval or args.whole_mask_findings) \
            and not args.whole_context:
        raise SystemExit("--no-crops / --whole-img / --whole-k-* / --whole-mask-findings need --whole-context 1")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.spirit_crops if args.spirit_crops.is_absolute() else PROJECT / args.spirit_crops
    meta = load_crop_meta(cache)
    uids = read_uids(cache)
    if isinstance(meta, MultiCropMeta):
        if args.no_crops:
            raise SystemExit("--no-crops is the single-cache kiwa control; not defined for a multipart view")
        if any((pm.H, pm.W) != (meta.parts[0].H,) * 2 for pm in meta.parts) and not args.encoder_img:
            raise SystemExit(f"{cache}: parts of different pixel shapes need --encoder-img (dynamic pos-embed)")
        arrays = MultiCropArrays(cache, meta, len(uids))
        done = arrays.done()
    else:
        done = np.load(cache / "done.npy")
        arrays = CropArrays(cache, meta, len(uids))
    if len(done) != len(uids):
        raise SystemExit(f"{cache}: done.npy has {len(done)} rows but uids.txt {len(uids)}")
    if args.whole_context:
        global WHOLE
        from dualstage import cache_memmap
        from dualstage.xview import XviewGeometry
        from spirit.data import WholeArrays, whole_geometry
        wc = args.whole_cache if args.whole_cache.is_absolute() else PROJECT / args.whole_cache
        w_uids, _pix, WM = cache_memmap.load(wc)
        wpos = {u: r for r, u in enumerate(w_uids)}
        miss = [u for u in uids if u not in wpos]
        if miss:
            raise SystemExit(f"{len(miss)} crop-cache studies are not in {wc}, e.g. {miss[:2]}")
        wrows = np.array([wpos[u] for u in uids], np.int64)       # identity for spirit_crops_v1 (same order)
        log(f"  WHOLE rows: {'identity' if (wrows == np.arange(len(uids))).all() else 'remapped'} vs the crop cache")
        WND_all = np.load(wc / "n_distinct.npy")
        wmeta = json.loads((wc / "meta.json").read_text())
        xg = XviewGeometry.from_manifest(args.xv_manifest, list(w_uids), WM, WND_all, args.seed, log)
        wcen, wax, wok = whole_geometry(xg, wrows, WM.shape[1], int(wmeta["k_cache"]), int(wmeta["img"]))
        WM, WND = WM[wrows], WND_all[wrows]
        WHOLE = WholeArrays(wc, WM, WND, wcen, wax, wok, list(wmeta["slots"]), rows=wrows)
        npres = int(((WM > 0.5) & (WND > 0)).sum())
        log(f"WHOLE CONTEXT {wc}: slots {wmeta['slots']}; {npres} present slot-series, "
            f"{int((((WM > 0.5) & (WND > 0)) & ~wok).sum())} without geometry (no XYZ term); jitter {args.whole_jitter}")
    if args.residual_base:
        global INDRI_IN
        from spirit.residual import IndriInputs
        dcc = args.residual_dualstage_cache
        INDRI_IN = IndriInputs(dcc if dcc.is_absolute() else PROJECT / dcc,
                               args.xv_manifest if args.xv_manifest.is_absolute() else PROJECT / args.xv_manifest,
                               uids, args.seed, log)
    if isinstance(meta, MultiCropMeta):
        log(f"SPIRIT CROPS (multipart) {cache}: {len(uids)} studies, {int(done.sum())} built; compartments "
            f"{meta.compartments}; parts " + "; ".join(
                f"{pm.name} {pm.H}x{pm.W} S{pm.meta.S} scale {pm.scale} "
                f"{[(c, [x for j, x in enumerate(pm.meta.series[ci]) if x and pm.keep[ci * pm.meta.J + j]]) for ci, c in enumerate(pm.meta.compartments)]}"
                for pm in meta.parts))
    else:
        log(f"SPIRIT CROPS {cache}: {len(uids)} studies, {int(done.sum())} built; compartments {meta.compartments}; "
            f"series {meta.series}; S {meta.S} R {meta.R} crop {meta.crop_mm} mm; mirrored {meta.mirrored}")

    Y, W, label_src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    log(f"LABEL SET (holdout/train metric): {label_src}; target mean {Y.mean():.4f} weight mean {W.mean():.4f}")
    Ytr = None
    if args.train_label_table is not None:
        Ytr, n_flip = train_targets_from_table(Y, uids, args.train_label_table)
    labelled = W.sum(1) > 0
    missing = labelled & ~done
    if missing.any():
        msg = f"{int(missing.sum())} labelled studies are not built in the crop cache"
        if not args.allow_partial_cache:
            raise SystemExit(msg + " (pass --allow-partial-cache to drop them; holdouts would then differ from "
                                   "every other arm's)")
        log(f"  *** PARTIAL CACHE: {msg}; DROPPED from train and holdout -- not comparable to full-fold scores ***")
    has_stack = arrays.has_stack() if isinstance(arrays, MultiCropArrays) else \
        np.asarray(arrays.open().mask).reshape(len(uids), -1).any(1)
    no_stack = labelled & done & ~has_stack
    if no_stack.any():
        log(f"  {int(no_stack.sum())} built studies have no crop stack at all; dropped (no input to score)")
    keep = labelled & done & has_stack
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    hard_ids = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    is_hard_all = np.array([u in hard_ids for u in uids], bool)

    cfg = {"trainer": "train_spirit_folds", **{k: (str(v) if isinstance(v, Path) else v)
                                               for k, v in vars(args).items()},
           "spirit": spirit_cfg(args, meta), "label_src": label_src}
    (args.out / "config.json").write_text(json.dumps(cfg, indent=1))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device {dev}; folds {args.folds}; k_train {args.k_train} k_eval {args.k_eval} final {_final_ks(args)}")
    t0 = time.time()
    summaries, parts = [], []
    for fold in [int(x) for x in args.folds.split(",")]:
        s, df = run_fold(fold, args, meta, arrays, uids, Y, W, Ytr, folds, keep, is_hard_all, dev)
        summaries.append(s); parts.append(df)
        pd.concat(parts).to_csv(args.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(args.out / "folds_progress.json", "w"), indent=1)

    vals = [s["best_holdout"] for s in summaries]
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": args.epochs,
               "img": (meta.R if isinstance(meta, CropMeta) else [[pm.H, pm.W] for pm in meta.parts]),
               "slices": args.k_train * 3, "seed": args.seed, "wall_time_s": round(time.time() - t0),
               "final_k_eval": _final_ks(args),
               **{f"cv_mean_k{k}": float(np.mean([s[f"best_holdout_k{k}"] for s in summaries]))
                  for k in _final_ks(args) if all(f"best_holdout_k{k}" in s for s in summaries)},
               "variant": variant(args)},
              open(args.out / "scores_folds.json", "w"), indent=1)
    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']}"
            + "".join(f"  k{k} {s.get(f'best_holdout_k{k}', float('nan')):.4f}" for k in _final_ks(args)))
    log(f"  CV mean {np.mean(vals):.4f} +- {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
