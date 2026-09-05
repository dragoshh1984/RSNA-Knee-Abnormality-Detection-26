"""Full 5-fold training of the dual-stage EfficientNet-B3 — stage 1, and optionally stage 2.

Spec: ``NEXT_STEPS_dualstage.md`` §2–§5. This is the production counterpart to
``scripts/overfit_dualstage.py``: that one memorises 24 studies in-sample to prove the
components are wired; this one trains on real folds and scores held-out macro AUC, which
is the only thing that can settle whether the architecture helps.

Deliberately mirrors ``scripts/train_folds.py`` so the comparison to `cv5-12sl-60ep`
(0.8424) is apples-to-apples: same frozen report-hash folds, same labels, same weighting
(gold 3.0, else 0.25 + 0.75·conf), same seed, same 60-epoch horizon, same
val-every-epoch / ship-the-val-optimal-checkpoint law, same artifacts on disk.

What differs is only the model and the cache: a 24-slice on-disk memmap read through a
jittered 12-slice window at train and a fixed central window at eval.

Usage:
  uv run python scripts/train_dualstage_folds.py --stage 1 --epochs 60 \
      --cache cache/dualstage_24sl_336px --out models/stage1-BN
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage import cache_memmap, config as dcfg
from dualstage.data import drop_slots, load_batch, load_targets, take_window
from dualstage.model import DualStageNet, stage2_loss, weighted_bce
from rsna_baseline.config import TARGETS
from rsna_baseline.env import log
from rsna_baseline.train.augment import augment as affine_augment
from rsna_baseline.train.metrics import macro_auc

PROJECT = Path(__file__).parent.parent
_RNG = np.random.default_rng(2026)


def fold_of(uids):
    """The frozen report-hash split. Read from the file, never recomputed."""
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    m = dict(zip(f["StudyInstanceUID"], f["fold"]))
    missing = [u for u in uids if u not in m]
    if missing:
        raise SystemExit(f"{len(missing)} cached studies are absent from the frozen fold "
                         f"file (first {missing[0]}) — the split and the cache disagree")
    return np.array([m[u] for u in uids])


@torch.no_grad()
def predict(model, C, M, idx, dev, batch, ND=None, group_size=None):
    """Held-out prediction: fixed central window, true presence mask, no slot dropout."""
    was = model.training
    model.eval()
    out = []
    for b in range(0, len(idx), batch):
        sel = idx[b:b + batch]
        if ND is not None:
            imgs = torch.from_numpy(load_batch(C, ND, sel, dcfg.K_FEED, False, _RNG)).to(dev)
        else:
            raw = torch.from_numpy(np.ascontiguousarray(C[sel])).to(dev)
            imgs = take_window(raw, dcfg.K_FEED, dcfg.K_CACHE, jitter=False)
        m = torch.from_numpy(M[sel]).to(dev).bool()
        # fp32 for evaluation. Under autocast this path produced 500-700 non-finite logits
        # per epoch (~6% of values) once the trunk had trained, while parameters, gradients
        # and BN statistics all stayed finite — i.e. fp16 range, not divergence. Eval is a
        # fraction of epoch cost and correctness of the number being optimised against
        # matters more than its speed, so it is computed in full precision.
        with torch.autocast("cuda", enabled=False):
            if group_size:
                # Average the probabilities over every group, which is what the baseline
                # does at inference: one group is a training draw, all groups are the
                # prediction. Averaging probabilities rather than logits is an arithmetic
                # mean of risk, matching the baseline's TTA_POOL="prob".
                acc = None
                for g in range(imgs.shape[2] // group_size):
                    zz = model(imgs[:, :, g * group_size:(g + 1) * group_size], m)
                    zz = zz if model.stage == 1 else zz["final"]
                    s_ = torch.sigmoid(zz.float())
                    acc = s_ if acc is None else acc + s_
                out.append((acc / (imgs.shape[2] // group_size)).cpu().numpy())
                continue
            z = model(imgs, m)
        z = z if model.stage == 1 else z["final"]
        out.append(torch.sigmoid(z.float()).cpu().numpy())
    model.train(was)
    p = np.concatenate(out) if out else np.zeros((0, len(TARGETS)), np.float32)
    # A non-finite prediction is a real defect and must be visible, but it must not throw
    # away a multi-hour run inside roc_auc_score. Substitute the neutral 0.5, and return
    # the count so the caller can log it and the run can be judged knowing it happened.
    n_bad = int((~np.isfinite(p)).sum())
    if n_bad:
        p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
    return p, n_bad


@torch.no_grad()
def recalibrate_bn(model, C, M, tr, dev, batch, n_batches=200, log=log, ND=None,
                   group_size=None):
    """Re-estimate BatchNorm running statistics before training starts.

    Required by NEXT_STEPS_dualstage.md §4 and omitted in the first version of this script.
    The stems are initialised from the pretrained stem kernel tiled 3->12 channels and
    rescaled by 3/12, which leaves `bn1` seeing ~0.707x the activation scale it was
    pretrained under — so the inherited running stats start ~30% low. Training in train()
    mode fixes them eventually, but every eval before then reads statistics that do not
    describe the activations, which is both a wrong metric and a route to overflow.

    Forward passes only, in train() mode so the running estimates update, with grad off.
    """
    was = model.training
    model.train()
    rng = np.random.default_rng(0)
    for i in range(n_batches):
        sel = np.sort(rng.choice(tr, batch, replace=False))
        if ND is not None:
            imgs = torch.from_numpy(load_batch(C, ND, sel, dcfg.K_FEED, True, rng)).to(dev)
        else:
            raw = torch.from_numpy(np.ascontiguousarray(C[sel])).to(dev)
            imgs = take_window(raw, dcfg.K_FEED, dcfg.K_CACHE, jitter=True)
        if group_size:
            # The stem takes GROUP_SIZE channels in `groups` mode, so recalibration must see
            # the same shape training will — a random group, not the whole lattice.
            g = int(rng.integers(imgs.shape[2] // group_size))
            imgs = imgs[:, :, g * group_size:(g + 1) * group_size]
        m = torch.from_numpy(M[sel]).to(dev).bool()
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            model(imgs, m)
    model.train(was)
    log(f"  BN recalibrated over {n_batches} batches ({n_batches * batch} study-passes)")


def train_fold(fold, args, C, M, Y, W, folds, uids, dev, outdir, stage1_ckpt=None, ND=None):
    va = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]
    keep = np.where(W.sum(1) > 0)[0]
    va = np.array([i for i in va if i in set(keep.tolist())])
    tr = np.array([i for i in tr if i in set(keep.tolist())])
    log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} ===")

    torch.manual_seed(args.seed)
    # In `groups` mode the stem takes GROUP_SIZE channels, not the whole lattice. At 3 that
    # makes `inflate_stem_weight` a no-op (reps=1, scale 3/3=1), so every stem IS the
    # pretrained kernel — no 3->12 tiling, no x0.25 rescale. That is the whole point of the
    # mode: it removes the input-path perturbation the DINOv2 arms implicated.
    k_in = args.group_size if args.slice_mode == "groups" else dcfg.K_FEED
    model = DualStageNet(norm=args.norm, head_dropout=args.head_dropout,
                         backbone=args.backbone, k_slices=k_in,
                         head_type=args.head_type).to(dev)
    if args.freeze_trunk:
        # Freeze the entire pretrained trunk: only the six stems, the projection and
        # the head train. The strongest regulariser available and the cheapest run —
        # and for a strong SSL encoder (DINOv2) it is a serious candidate rather than
        # a fallback, since the baseline already gets 0.8424 by adapting very little.
        for prm in model.trunk.parameters():
            prm.requires_grad = False
        log(f"  froze the whole trunk; "
            f"{sum(q.numel() for q in model.parameters() if q.requires_grad)/1e6:.2f}M trainable")
    if args.freeze_blocks:
        # The baseline adapts only the last 6 of DINOv2's 12 blocks at LR 8e-6 while this
        # model full-finetunes every trunk parameter. Freezing the early blocks removes
        # that structural difference and cuts trainable capacity at the same time. Early
        # conv blocks are generic edge/texture filters; the late ones carry semantics.
        n_frozen = 0
        for blk in model.trunk.blocks[:args.freeze_blocks]:
            for prm in blk.parameters():
                prm.requires_grad = False
                n_frozen += prm.numel()
        trainable = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        log(f"  froze trunk blocks[0:{args.freeze_blocks}] = {n_frozen / 1e6:.2f}M params; "
            f"{trainable / 1e6:.2f}M trainable")
    if stage1_ckpt is None and args.norm == "bn":
        recalibrate_bn(model, C, M, tr, dev, args.batch, args.bn_recal_batches, ND=ND,
                       group_size=(args.group_size if args.slice_mode == 'groups' else None))
    if stage1_ckpt is not None:
        model.load_state_dict(torch.load(stage1_ckpt, map_location="cpu")["model"])
        # `--attn off` PINS the gate at zero (gate_trainable=False) rather than removing
        # the module: the attention contributes exactly nothing and cannot be switched on,
        # which is how the bench asked "does the head stack help without cross-slot mixing".
        # There is no ctx_mode="off" — off is a pinned gate, not a wiring change.
        model.promote_to_stage2(ctx_mode=args.ctx, exclude_self=True,
                                gate_init=0.0, gate_trainable=(args.attn == "on"))
        model.to(dev)

    groups = model.param_groups(dcfg.LR_TRUNK, dcfg.LR_STEMS, dcfg.LR_NEW)
    for g in groups:
        g["params"] = [p_ for p_ in g["params"] if p_.requires_grad]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps = max(args.epochs * (len(tr) // dcfg.BATCH_STUDIES), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    gs = args.group_size if args.slice_mode == "groups" else None
    yv = (Y[va] > 0.5).astype(int)
    ytr = (Y[tr] > 0.5).astype(int)
    best, best_state, best_ep, best_pv = -1.0, None, -1, None

    # The whole point of the two-stage design: stage 2 must START at stage 1's score.
    if stage1_ckpt is not None:
        p0, _ = predict(model, C, M, va, dev, args.batch, ND, gs)
        log(f"  fold {fold} epoch 0 (warm-start equivalence check) holdout "
            f"{macro_auc(yv, p0):.4f}")

    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot, nstep, n_skipped = 0.0, 0, 0
        for b in range(0, len(perm) - dcfg.BATCH_STUDIES + 1, dcfg.BATCH_STUDIES):
            sel = np.sort(perm[b:b + dcfg.BATCH_STUDIES])   # sorted: memmap locality
            if ND is not None:
                imgs = torch.from_numpy(
                    load_batch(C, ND, sel, dcfg.K_FEED, True, _RNG, args.slice_jit)).to(dev)
            else:
                raw = torch.from_numpy(np.ascontiguousarray(C[sel])).to(dev)
                imgs = take_window(raw, dcfg.K_FEED, dcfg.K_CACHE, jitter=True)
            # Pixel augmentation, reused verbatim from the baseline per NEXT_STEPS §1.7:
            # rotation +-8 deg, zoom-in-only 1.00-1.08, shift +-5%, intensity +-10%, no
            # flips (a flip would undo the laterality normalisation). It folds the (B, S)
            # bag axes and jitters each slot-image independently, applying the SAME warp to
            # all 12 slice-channels.
            #
            # Its absence is why the first stage-1 run reached train AUC 0.9925 against
            # holdout 0.7278: the dual-stage full-finetunes ~11M parameters where the
            # baseline adapts only its last 6 blocks, so it needs MORE regularisation than
            # the baseline, and it was running with strictly less.
            if args.slice_mode == "groups":
                g = int(np.random.randint(dcfg.K_FEED // args.group_size))
                imgs = imgs[:, :, g * args.group_size:(g + 1) * args.group_size]
            if not args.no_affine_aug:
                imgs = affine_augment(imgs)
            m = drop_slots(torch.from_numpy(M[sel]).to(dev), dcfg.SLOT_DROP_P).bool()
            y = torch.from_numpy(Y[sel]).to(dev)
            w = torch.from_numpy(W[sel]).to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                out = model(imgs, m)
                if model.stage == 1:
                    loss = weighted_bce(out, y, w)
                else:
                    loss = stage2_loss(out, y, w, m,
                                       dcfg.AUX_ALPHA if args.arm == "post" else 0.0,
                                       dcfg.AUX_BETA if args.arm == "pre" else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            # Clip before stepping. The first run of this script died at epoch 2 with NaN
            # predictions while loss, gradients and BN stats were all finite over three
            # separately-seeded epochs — i.e. a rare spike on one data order, not a
            # systematic divergence. Clipping bounds that tail; measured gradient norms sit
            # at 0.3-1.5, so a ceiling of 5.0 never binds on an ordinary step.
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gnorm):
                n_skipped += 1          # AMP produced inf/nan grads: drop this step
                opt.zero_grad(set_to_none=True)
                scaler.update()
                sched.step()
                continue
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.item())
            nstep += 1

        pv, n_bad_v = predict(model, C, M, va, dev, args.batch, ND, gs)
        d = macro_auc(yv, pv)
        # Train metric on every scored run, as CLAUDE.md requires — on a subsample, since
        # scoring all 3.5k training studies every epoch would cost more than the epoch.
        sub = tr[:args.train_metric_n]
        pt, n_bad_t = predict(model, C, M, sub, dev, args.batch, ND, gs)
        t_auc = macro_auc(ytr[:args.train_metric_n], pt)
        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d, "train": t_auc,
               "skipped_steps": n_skipped, "nonfinite_preds": n_bad_v + n_bad_t}
        if model.stage == 2:
            row["gate"] = float(model.attn.gate.mean().item())
            row["w_combine_std"] = float(model.w_combine.std().item())
        with (outdir / f"fold{fold}_curve.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        warn = ""
        if n_skipped:
            warn += f"  SKIPPED {n_skipped} step(s) (non-finite grads)"
        if n_bad_v + n_bad_t:
            warn += f"  !! {n_bad_v + n_bad_t} NON-FINITE PREDICTIONS -> 0.5"
        log(f"  fold {fold} epoch {ep + 1}/{args.epochs}  loss {row['loss']:.4f}  "
            f"holdout {d:.4f}  train {t_auc:.4f}"
            + (f"  gate {row['gate']:+.4f}" if model.stage == 2 else "") + warn)

        if d > best:
            best, best_ep, best_pv = d, ep + 1, pv.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    fdir = outdir / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "fold": fold, "seed": args.seed,
                "stage": model.stage, "norm": args.norm, "arm": args.arm,
                "ctx": args.ctx, "epochs_done": args.epochs,
                "holdout": best, "best_epoch": best_ep,
                "config": {"img": dcfg.IMG, "k_cache": dcfg.K_CACHE, "k_feed": dcfg.K_FEED,
                           "backbone": dcfg.BACKBONE}},
               fdir / "best.pt")

    df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
    for j, t in enumerate(TARGETS):
        df[f"pred__{t}"] = best_pv[:, j]
    for j, t in enumerate(TARGETS):
        df[f"true__{t}"] = yv[:, j]
    df.to_csv(fdir / "preds_val.csv", index=False)

    log(f"  fold {fold}: best holdout {best:.4f} at epoch {best_ep}/{args.epochs}")
    del model, opt, sched, scaler, best_state
    import gc
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"fold": fold, "best_holdout": best, "best_epoch": best_ep,
            "n_holdout": int(len(va)), "n_train": int(len(tr))}, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), default=1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--norm", default="bn", choices=("bn", "gn"))
    ap.add_argument("--arm", default="post", choices=("post", "pre"))
    ap.add_argument("--ctx", default="add", choices=("concat", "add"),
                    help="how a slot's context enters its head. concat: head_k reads "
                         "[tok_k ; ctx_k ; skip_k] and can ignore ctx (worst case degenerates "
                         "to off). add: the original residual form, which overwrites tok_k")
    ap.add_argument("--attn", default="off", choices=("on", "off"),
                    help="off pins the attention gate at 0 so only the per-modality heads, "
                         "the stem skip and the learned combiner are active")
    ap.add_argument("--stage1-dir", type=Path, default=None,
                    help="stage-2 only: directory holding fold<k>/best.pt from stage 1")
    ap.add_argument("--batch", type=int, default=dcfg.BATCH_STUDIES)
    ap.add_argument("--seed", type=int, default=dcfg.SEED)
    ap.add_argument("--train-metric-n", type=int, default=600)
    ap.add_argument("--slice-mode", default="block", choices=("block", "groups"),
                    help="block: feed all K_FEED slices at once through a stem inflated to "
                         "K_FEED channels (the current dual-stage). groups: feed GROUP_SIZE "
                         "at a time through the UNMODIFIED pretrained stem, one random group "
                         "per training step and every group averaged at eval — which is "
                         "exactly how the baseline consumes its encoder")
    ap.add_argument("--group-size", type=int, default=3)
    ap.add_argument("--distinct-sampling", action="store_true",
                    help="sample from each slot-image's DISTINCT cached slices with "
                         "per-position jitter instead of a fixed stride over all 24. Fixes "
                         "the padding defect (median 19 of 24 distinct) and raises reachable "
                         "windows from 2 to ~300. Off by default so earlier runs reproduce")
    ap.add_argument("--slice-jit", type=float, default=1.0)
    ap.add_argument("--backbone", default=dcfg.BACKBONE,
                    help="efficientnet_b3 | convnext_tiny.fb_in22k_ft_in1k | "
                         "convnext_small.fb_in22k_ft_in1k | vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="freeze the entire trunk; train stems + proj + head only")
    ap.add_argument("--head-type", default="linear", choices=("linear", "slothead"),
                    help="linear: the stage-1 head as specified (Linear -> masked mean -> "
                         "Linear, which collapses to ONE linear map). slothead: the "
                         "baseline's SlotHead imported verbatim — LayerNorm+Linear+GELU, a "
                         "learned slot embedding and 12 per-diagnosis attention queries")
    ap.add_argument("--head-dropout", type=float, default=0.0,
                    help="dropout on the pooled study vector before the stage-1 head; the "
                         "baseline SlotHead uses 0.2 and this model shipped with none")
    ap.add_argument("--freeze-blocks", type=int, default=0,
                    help="freeze trunk.blocks[0:N] (EfficientNet-B3 has 7 block stages)")
    ap.add_argument("--weight-decay", type=float, default=dcfg.WEIGHT_DECAY)
    ap.add_argument("--erase", type=float, default=0.0,
                    help="coarse-dropout probability per slot-image, via the baseline "
                         "augment. Round 1 measured this NEUTRAL on the DINOv2 baseline - "
                         "but that model was not overfitting-limited and this one is, so "
                         "the null does not transfer and it is worth re-testing here")
    ap.add_argument("--slot-drop", type=float, default=None,
                    help="override the slot-dropout probability (default 0.2)")
    ap.add_argument("--no-affine-aug", action="store_true",
                    help="disable the baseline affine/intensity augmentation (it is ON by "
                         "default per NEXT_STEPS §1.7); kept as a flag so the un-augmented "
                         "run that measured CV 0.7538 stays reproducible")
    ap.add_argument("--bn-recal-batches", type=int, default=200,
                    help="no-grad forward batches used to re-estimate BN running stats "
                         "before training (NEXT_STEPS_dualstage.md §4)")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = dcfg.EPOCHS_STAGE1 if args.stage == 1 else dcfg.EPOCHS_STAGE2
    if args.stage == 2 and args.stage1_dir is None:
        raise SystemExit("--stage 2 needs --stage1-dir")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    import rsna_baseline.config as bcfg
    bcfg.AUG_ERASE_P = args.erase
    if args.slot_drop is not None:
        dcfg.SLOT_DROP_P = args.slot_drop
    args.out.mkdir(parents=True, exist_ok=True)

    uids, C, M = cache_memmap.load(args.cache)
    ND = None
    if args.distinct_sampling:
        nd_path = args.cache / "n_distinct.npy"
        if not nd_path.is_file():
            raise SystemExit(f"--distinct-sampling needs {nd_path}; run "
                             f"scripts/compute_distinct_slices.py first")
        ND = np.load(nd_path)
        pres = ND[M > 0.5]
        log(f"distinct sampling ON: {pres.mean():.1f} distinct slices/slot-image "
            f"(median {np.median(pres):.0f}), per-position jitter +-{args.slice_jit}")
    log(f"cache {args.cache}: {C.shape} = {C.nbytes / 1024 ** 3:.1f} GB, "
        f"{int(M.sum())} slot-series present ({M.sum() / (len(uids) * 6):.1%})")

    train_df = pd.read_csv(PROJECT / "data" / "train.csv")
    Y, W, src = load_targets(train_df, uids)
    log(f"labels: {src}; supervised {int((W.sum(1) > 0).sum())}/{len(uids)}")
    folds = fold_of(uids)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    summaries, oof_parts = [], []
    for fold in [int(f) for f in args.folds.split(",")]:
        ck = (args.stage1_dir / f"fold{fold}" / "best.pt") if args.stage == 2 else None
        s, df = train_fold(fold, args, C, M, Y, W, folds, uids, dev, args.out, ck, ND)
        summaries.append(s)
        oof_parts.append(df)
        pd.concat(oof_parts).to_csv(args.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(args.out / "folds_progress.json", "w"), indent=1)

    oof = pd.concat(oof_parts)
    oof.to_csv(args.out / "oof.csv", index=False)
    vals = [s["best_holdout"] for s in summaries]
    scores = {"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
              "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
              "per_fold_detail": summaries, "epochs": args.epochs, "img": dcfg.IMG,
              "slices": dcfg.K_FEED, "seed": args.seed,
              "wall_time_s": round(time.time() - t0),
              "variant": {"affine_aug": not args.no_affine_aug,
                          "backbone": args.backbone, "freeze_trunk": args.freeze_trunk,
                          "head_type": args.head_type,
                          "slice_mode": args.slice_mode, "group_size": args.group_size,
                          "distinct_sampling": args.distinct_sampling,
                          "slice_jit": args.slice_jit,
                          "head_dropout": args.head_dropout,
                          "freeze_blocks": args.freeze_blocks,
                          "weight_decay": args.weight_decay,
                          "erase_p": args.erase, "slot_drop_p": dcfg.SLOT_DROP_P,
                          "stage": args.stage, "norm": args.norm, "arm": args.arm,
                          "ctx": args.ctx, "attn": args.attn,
                          "k_cache": dcfg.K_CACHE, "slot_drop_p": dcfg.SLOT_DROP_P}}
    json.dump(scores, open(args.out / "scores_folds.json", "w"), indent=1)

    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} (best epoch {s['best_epoch']})")
    log(f"  CV mean {scores['cv_mean']:.4f} +- {scores['cv_sd']:.4f}  "
        f"(baseline cv5-12sl-60ep = 0.8424)")


if __name__ == "__main__":
    main()
