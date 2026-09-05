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
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage import cache_memmap, config as dcfg
from dualstage.data import drop_slots, load_targets
from dualstage.lora import DEFAULT_TARGETS
from dualstage.v2data import load_triplets, normalise_meta
from dualstage.v2model import StudyNetV2
from rsna_baseline import config
from rsna_baseline.config import TARGETS
from rsna_baseline.env import log
from rsna_baseline.train.augment import augment as affine_augment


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


def mirror_bag(imgs, y, w, p_mirror: float, rng):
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
    """
    if p_mirror <= 0:
        return imgs, y, w
    n = imgs.shape[0]
    sel = torch.from_numpy(rng.random(n) < p_mirror).to(imgs.device)
    if not bool(sel.any()):
        return imgs, y, w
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
    y, w = y.clone(), w.clone()
    for a, b in _SIDE_PAIRS:
        y[idx, a], y[idx, b] = y[idx, b].clone(), y[idx, a].clone()
        w[idx, a], w[idx, b] = w[idx, b].clone(), w[idx, a].clone()
    return imgs, y, w


@torch.no_grad()
def predict(model, C, ND, META, M, idx, dev, batch, k_eval):
    """Every available triplet at eval; training subsamples. fp32 — autocast eval produced
    ~6% non-finite logits on this data."""
    was = model.training
    model.eval()
    out = []
    for b in range(0, len(idx), batch):
        sel = idx[b:b + batch]
        imgs = torch.from_numpy(load_triplets(C, ND, sel, k_eval, False, _RNG)).to(dev)
        m = torch.from_numpy(M[sel]).to(dev).bool()
        mt = torch.from_numpy(META[sel]).to(dev)
        with torch.autocast("cuda", enabled=False):
            z = model(imgs, m, mt)
        out.append(torch.sigmoid(z.float()).cpu().numpy())
    model.train(was)
    p = np.concatenate(out) if out else np.zeros((0, len(TARGETS)), np.float32)
    n_bad = int((~np.isfinite(p)).sum())
    return (np.nan_to_num(p, nan=0.5) if n_bad else p), n_bad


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
                "holdout": best, "best_epoch": best_ep}, fdir / "best.pt")
    df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
    for j, tgt in enumerate(TARGETS):
        df[f"pred__{tgt}"] = pv[:, j]
    for j, tgt in enumerate(TARGETS):
        df[f"true__{tgt}"] = yv[:, j]
    df.to_csv(fdir / "preds_val.csv", index=False)
    return df


def run_fold(fold, args, uids, C, ND, META, M, Y, W, folds, dev, TEXT=None):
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

    torch.manual_seed(args.seed)
    model = StudyNetV2(backbone=args.backbone, use_meta=bool(args.meta),
                       n_meta=META.shape[-1], pos_k=args.pos_k, slot_attn=args.slot_attn, label_q=args.label_q, flat_pool=bool(args.flat_pool),
                       text_dim=(TEXT.shape[1] if TEXT is not None else None)).to(dev)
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
    elif args.unfreeze_last > 0:
        fr, trn = model.unfreeze_last(args.unfreeze_last)
        log(f"  encoder: last {args.unfreeze_last} blocks trainable ({trn / 1e6:.2f}M), "
            f"frozen {fr / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.param_groups(
        args.lr_encoder, args.lr_new,
        lora_lr_ratio=(args.lora_lr_ratio if lora_r > 0 else 0.0)))
    steps = max(args.epochs * (len(tr) // args.batch), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    yv, ytr = (Y[va] > 0.5).astype(int), (Y[tr] > 0.5).astype(int)
    best, best_ep, best_pv, best_state = -1.0, -1, None, None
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
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep, best, best_ep = st["epoch"], st["best"], st["best_ep"]
        best_pv = st["best_pv"]
        np.random.set_state(st["np_state"])
        torch.set_rng_state(st["torch_state"].cpu() if hasattr(st["torch_state"], "cpu")
                            else st["torch_state"])
        _RNG.bit_generator.state = st["rng_state"]
        log(f"  RESUMED fold {fold} from epoch {start_ep} (best {best:.4f} @ep{best_ep})")

    for ep in range(start_ep, args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot, nstep, skipped = 0.0, 0, 0
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            sel = np.sort(perm[b:b + args.batch])
            imgs = torch.from_numpy(
                load_triplets(C, ND, sel, args.k_train, True, _RNG)).to(dev)
            sh = imgs.shape
            imgs = affine_augment(imgs.reshape(-1, *sh[-3:])).reshape(sh)
            m = drop_slots(torch.from_numpy(M[sel]).to(dev), dcfg.SLOT_DROP_P).bool()
            mt = torch.from_numpy(META[sel]).to(dev)
            y = torch.from_numpy(Y[sel]).to(dev)
            w = torch.from_numpy(W[sel]).to(dev)
            if args.mirror_p > 0:
                imgs, y, w = mirror_bag(imgs, y, w, args.mirror_p, _RNG)
            if args.mixup_alpha > 0:
                imgs, y, w = mixup_bag(imgs, y, w, m, args.mixup_alpha, _RNG)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                if TEXT is None:
                    z = model(imgs, m, mt)
                    aux = None
                else:
                    z, pooled = model(imgs, m, mt, return_pooled=True)
                    # Cosine against the LANGUAGE-RESIDUALISED report embedding. The raw
                    # embedding encodes language at 0.964 and images predict language at
                    # 0.854, so the raw target would let the encoder satisfy this term by
                    # identifying the acquisition site rather than the finding.
                    tv = torch.nn.functional.normalize(
                        model.text_embed(pooled).float(), dim=-1)
                    tgt = torch.from_numpy(TEXT[sel]).to(dev).float()
                    aux = (1.0 - (tv * tgt).sum(-1)).mean()
                bce = (torch.nn.functional.binary_cross_entropy_with_logits(
                    z, y, reduction="none") * w).mean()
                loss = bce if aux is None else bce + args.text_lambda * aux
            if aux is not None and nstep == 0 and ep == 0:
                # Loss-scale audit, per nn-forensics: the two terms must be compared in the
                # same units before any conclusion is drawn from a lambda value.
                b0v, a0v = float(bce.detach()), float(aux.detach())
                log(f"  loss scales @step0: bce {b0v:.4f}  aux {a0v:.4f}  "
                    f"lambda*aux {args.text_lambda * a0v:.4f}  "
                    f"(aux is {args.text_lambda * a0v / max(b0v, 1e-9):.1%} of bce)")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gn):
                skipped += 1
                opt.zero_grad(set_to_none=True); scaler.update(); sched.step(); continue
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.item()); nstep += 1

        pv, nb_v = predict(model, C, ND, META, M, va, dev, args.batch, args.k_eval)
        d = macro_auc(yv, pv)
        pt, nb_t = predict(model, C, ND, META, M, tr[:args.train_metric_n], dev,
                           args.batch, args.k_eval)
        t_auc = macro_auc(ytr[:args.train_metric_n], pt)
        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d, "train": t_auc,
               "skipped_steps": skipped, "nonfinite_preds": nb_v + nb_t}
        with (args.out / f"fold{fold}_curve.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  fold {fold} epoch {ep + 1}/{args.epochs}  loss {row['loss']:.4f}  "
            f"holdout {d:.4f}  train {t_auc:.4f}"
            + (f"  SKIPPED {skipped}" if skipped else ""))

        if d > best:
            best, best_ep, best_pv = d, ep + 1, pv.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
                        "backbone": args.backbone, "epochs": args.epochs}, tmp)
            tmp.replace(ckpt)          # atomic: a kill mid-write cannot corrupt the checkpoint

        if args.patience and (ep + 1) - best_ep >= args.patience:
            # The fold-1 probe peaked at 17 and spent the next 10 epochs drifting DOWN while
            # train climbed 0.92 -> 0.96. Past the peak this schedule only memorises, so the
            # remaining epochs buy nothing and cost half the wall clock.
            log(f"  fold {fold}: early stop at epoch {ep + 1} "
                f"({args.patience} epochs since best {best:.4f} @ep{best_ep})")
            break

    if best_state is None and best_ep > 0:
        # Resumed and never beat the pre-resume best: the artifacts for it are already on disk.
        best_state = torch.load(args.out / f"fold{fold}" / "best.pt",
                                map_location="cpu", weights_only=False)["model"]
    df = save_fold_artifacts(args, fold, uids, va, best_state, best_pv, yv, best, best_ep)
    log(f"  fold {fold}: BEST {best:.4f} @ep{best_ep}  ({time.time() - t0:.0f}s)")
    del model, opt, sched, scaler, best_state
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {"fold": fold, "best_holdout": best, "best_epoch": best_ep,
            "n_holdout": int(len(va))}, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="efficientnet_b3")
    ap.add_argument("--meta", type=int, default=1)
    ap.add_argument("--k-train", type=int, default=4)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--unfreeze-last", type=int, default=0)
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
    ap.add_argument("--label-q", type=int, default=0,
                    help="per-label evidence routing: N attention heads over 12 label "
                         "queries cross-attending the 6 slot tokens. 0 disables.")
    ap.add_argument("--mirror-p", type=float, default=0.0,
                    help="probability of mirroring a study to the opposite knee, swapping "
                         "the medial/lateral label pairs. Breaks the positional shortcut the "
                         "left-knee normalisation hands the four side-defined labels.")
    ap.add_argument("--mixup-alpha", type=float, default=0.0,
                    help="Beta(a,a) mixup on pixels AND targets; 0 disables. 0.2-0.4 typical.")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-metric-n", type=int, default=250)
    ap.add_argument("--text-emb", type=Path, default=None,
                    help="directory holding emb_nolang.npy + uids.npy — enables the auxiliary "
                         "report-embedding distillation loss (TRAIN ONLY)")
    ap.add_argument("--text-lambda", type=float, default=0.2)
    ap.add_argument("--shuffle-text", action="store_true",
                    help="input-shuffle probe: randomly re-pair reports with studies. The aux "
                         "loss MUST get worse; if it does not, the term teaches nothing.")
    ap.add_argument("--resume", action="store_true",
                    help="save resume.pt each epoch and continue from it if present")
    ap.add_argument("--exclude-train-fold", default="",
                    help="comma-separated folds to ALSO withhold from training (soup probe). "
                         "The holdout fold is excluded regardless.")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, label_src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    log(f"LABEL SET: {label_src}")   # provenance: which table produced these targets
    log(f"  target mean {Y.mean():.4f}  weight mean {W.mean():.4f}")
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
    log(f"cache {C.shape}; meta {META.shape}; patience {args.patience}; "
        f"folds {args.folds}; {args.backbone} unfreeze_last={args.unfreeze_last}")

    t0 = time.time()
    summaries, parts = [], []
    for fold in [int(x) for x in args.folds.split(",")]:
        s, df = run_fold(fold, args, uids, C, ND, META, M, Y, W, folds, dev, TEXT)
        summaries.append(s); parts.append(df)
        pd.concat(parts).to_csv(args.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(args.out / "folds_progress.json", "w"), indent=1)

    vals = [s["best_holdout"] for s in summaries]
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": args.epochs,
               "img": dcfg.IMG, "slices": args.k_train * 3, "seed": args.seed,
               "wall_time_s": round(time.time() - t0),
               "variant": {"design": "v2", "backbone": args.backbone,
                           "meta": bool(args.meta), "k_train": args.k_train,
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
                           "lora_targets": args.lora_targets,
                           "mirror_p": float(args.mirror_p),
                           "label_q": int(args.label_q),
                           "flat_pool": bool(args.flat_pool),
                           "patience": args.patience}},
              open(args.out / "scores_folds.json", "w"), indent=1)
    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']}")
    log(f"  CV mean {np.mean(vals):.4f} +- {np.std(vals):.4f}   (baseline 0.8424)")


if __name__ == "__main__":
    main()
