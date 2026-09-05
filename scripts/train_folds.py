"""Full k-fold training over the baseline pipeline: real OOF, saved weights, saved predictions.

The kernel's `main()` hard-codes one split (`grp == 0`) and keeps its best state in a local,
so it can only ever produce a single-fold number and leaves no weights behind. This runs the
identical recipe across every fold and persists what a campaign actually needs:

    fold<k>/best.pt          val-optimal checkpoint + the fingerprint that identifies it
    fold<k>/preds_val.csv    that fold's held-out studies, pred + truth per label
    fold<k>/preds_test.csv   the test split under that fold's model (for ensembling later)
    oof.csv                  every training study, predicted by the model that did NOT see it
    scores.json              per-fold macro AUC, the CV mean and spread, and the OOF number

Per fold the recipe is line-for-line `main()`: same targets (gold at weight 3.0, else
0.25 + 0.75*confidence), same report-hash grouping, same AdamW/OneCycleLR, same augment,
same per-epoch selection on the holdout with the annotation check reported but never
arbitrating. Only the held-out group changes. Fold 0 therefore reproduces
`member-44128e3ff3-repro` (0.8367) up to GPU nondeterminism, which doubles as a check that
this runner did not drift from the reproduction.

The decode is done ONCE and reused by every fold — that is the whole reason the folds run in
one process rather than five.

Usage:
  uv run python scripts/train_folds.py --epochs 60 --img 336 --slices 12 [--folds 0,1,2,3,4]
"""

import argparse
import hashlib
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
import torch.nn.functional as F

from rsna_baseline import config, env, pipeline
from rsna_baseline.config import (BATCH_STUDIES, LR_BACKBONE, LR_HEAD, SEED, TARGETS,
                                  UNFREEZE_LAST, WEIGHT_DECAY)
from rsna_baseline.data import annotate, build_cache, lat_of, pick_slots, walk
from rsna_baseline.env import log
from rsna_baseline.inference.fingerprint import fingerprint
from rsna_baseline.labels import read_labels
from rsna_baseline.models import build_model
from rsna_baseline.train import augment, macro_auc, predict, take_group
from rsna_baseline.train.augment import drop_slots

PROJECT = Path(__file__).parent.parent


def build_targets(st_tr, train_df):
    """Y, W, keep, grp — exactly as main() builds them."""
    lab = read_labels(train_df)
    gold = train_df.set_index("StudyInstanceUID")[TARGETS]
    gold = gold[gold.notna().all(axis=1)]

    Y = np.zeros((len(st_tr), len(TARGETS)), np.float32)
    W = np.zeros_like(Y)
    for i, st in enumerate(st_tr):
        if st in gold.index:
            Y[i], W[i] = gold.loc[st].values, 3.0
        elif st in lab.index:
            r = lab.loc[st]
            Y[i] = r[TARGETS].values
            W[i] = 0.25 + 0.75 * r[[t + "__conf" for t in TARGETS]].values
    keep = np.where(W.sum(1) > 0)[0]

    rep = train_df.set_index("StudyInstanceUID")["Report"].fillna("")
    grp = np.array([int(hashlib.md5(rep.get(s, s).encode()).hexdigest()[:8], 16) % 5
                    for s in st_tr])
    log(f"supervised {len(keep)} of {len(st_tr)} studies (annotated {len(gold)})")
    return Y, W, keep, grp, gold


def train_one_fold(fold, img, epochs, Ctr, Mtr, Y, W, keep, grp, gold, st_tr,
                   Cte, Mte, st_te, dev, outdir):
    va = np.array([i for i in keep if grp[i] == fold])
    tr = np.array([i for i in keep if grp[i] != fold])
    log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} studies, {img}px ===")

    gpos = {s: i for i, s in enumerate(st_tr)}
    va_set = set(va.tolist())
    gi = np.array([gpos[s] for s in gold.index if s in gpos and gpos[s] in va_set])
    gold_y = gold.loc[[st_tr[i] for i in gi]].values.astype(int) if len(gi) else None
    yv = (Y[va] > 0.5).astype(int)

    torch.manual_seed(config.SEED)
    model = build_model(UNFREEZE_LAST).to(dev)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad],
         "lr": LR_BACKBONE},
        {"params": model.head.parameters(), "lr": LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    steps = max(epochs * (len(tr) // BATCH_STUDIES), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[LR_BACKBONE, LR_HEAD], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best, best_state, best_ep, best_annot, best_pv = -1.0, None, -1, float("nan"), None
    curve = []
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot, nstep = 0.0, 0
        for b in range(0, len(perm) - BATCH_STUDIES + 1, BATCH_STUDIES):
            sel = perm[b:b + BATCH_STUDIES]
            rows = torch.from_numpy(Ctr[sel]).to(dev)
            g = int(torch.randint(config.N_GROUP, (1,)).item())
            imgs = augment(take_group(rows, g))
            m = drop_slots(torch.from_numpy(Mtr[sel]).to(dev))
            y = torch.from_numpy(Y[sel]).to(dev)
            w = torch.from_numpy(W[sel]).to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = (F.binary_cross_entropy_with_logits(
                    model(imgs, m, img), y, reduction="none") * w).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nstep += 1

        pv = predict(model, Ctr, Mtr, va, dev, img)
        d = macro_auc(yv, pv)
        g_auc = float("nan")
        if gold_y is not None and len(gi):
            g_auc = macro_auc(gold_y, predict(model, Ctr, Mtr, gi, dev, img))
        curve.append({"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d,
                      "annot": None if np.isnan(g_auc) else g_auc})
        log(f"  fold {fold} epoch {ep + 1}/{epochs}  loss {tot / max(nstep, 1):.4f}"
            f"  holdout {d:.4f}  annot(n={len(gi)}) {g_auc:.4f}")
        # JSONL as we go, so a killed run is still analysable.
        with (outdir / f"fold{fold}_curve.jsonl").open("a") as fh:
            fh.write(json.dumps(curve[-1]) + "\n")

        if d > best:
            best, best_ep, best_annot, best_pv = d, ep + 1, g_auc, pv.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    fdir = outdir / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    # The fingerprint travels with the weights for the same reason the kernel's does: a
    # checkpoint that loads but is read through a different preprocessing produces
    # predictions rather than an error.
    torch.save({"model": best_state,
                "fingerprint": fingerprint(model, dev, config.IMG).tolist(),
                "config": {"img": img, "slices": config.CACHE_SLICES, "group": config.GROUP,
                           "crop_mm": config.CROP_MM, "band": list(config.SLICE_BAND),
                           "variant": "small", "unfreeze_last": UNFREEZE_LAST,
                           "pool": "cls_mean", "prior": False, "rules": dict(config.RULES)},
                "fold": fold, "seed": config.SEED, "epochs_done": epochs,
                "holdout": best, "annot": None if np.isnan(best_annot) else best_annot},
               fdir / "best.pt")

    df = pd.DataFrame({"StudyInstanceUID": [st_tr[i] for i in va], "fold": fold})
    for j, t in enumerate(TARGETS):
        df[f"pred__{t}"] = best_pv[:, j]
    for j, t in enumerate(TARGETS):
        df[f"true__{t}"] = yv[:, j]
    df.to_csv(fdir / "preds_val.csv", index=False)

    pt = predict(model, Cte, Mte, np.arange(len(st_te)), dev, img)
    dt = pd.DataFrame({"StudyInstanceUID": st_te})
    for j, t in enumerate(TARGETS):
        dt[f"pred__{t}"] = pt[:, j]
    dt.to_csv(fdir / "preds_test.csv", index=False)

    log(f"  fold {fold}: best holdout {best:.4f} at epoch {best_ep}/{epochs}")
    del model, opt, sched, scaler, best_state
    import gc
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"fold": fold, "best_holdout": best, "best_epoch": best_ep,
            "last_holdout": curve[-1]["holdout"], "annot": best_annot,
            "n_holdout": int(len(va)), "n_train": int(len(tr))}, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--img", type=int, default=336)
    ap.add_argument("--slices", type=int, default=12)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", type=Path, default=Path("."))
    # --- variant knobs; every default reproduces the runs recorded before they existed ---
    ap.add_argument("--erase", type=float, default=0.0,
                    help="coarse-dropout probability per slot-image (0 = off)")
    ap.add_argument("--slot-drop", type=float, default=0.0,
                    help="probability of marking a present slot absent (0 = off)")
    ap.add_argument("--band", default=None, metavar="LO,HI",
                    help="fraction of the ordered stack to sample across (default 0.20,0.80)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="seed for numpy, torch and the per-fold model init. The gate in "
                         "docs/VARIANTS_round1.md requires a winning arm to be confirmed on "
                         "a second seed, which is what this exists for")
    ap.add_argument("--cache-gb", type=float, default=48.0,
                    help="ceiling on the pixel cache; raise for more slices")
    ap.add_argument("--cache-img", type=int, default=None,
                    help="resolution the pixels are DECODED at (default 336). Distinct from "
                         "--img, which is only what the model downsamples the cache to: the "
                         "kernel's r224-vs-r336 comparison reads one 336 cache through two "
                         "sampling grids. Raise this only to test a resolution above the "
                         "cache, which needs a decode of its own")
    ap.add_argument("--test-share", type=float, default=None,
                    help="floor on the test corpus used when sizing the cache. The 0.30 "
                         "default exists for the scored run, where the hidden test set is "
                         "real; locally test is 3 studies, so 0 stops it reserving ~30%% of "
                         "the budget for a cache that will never be built")
    args = ap.parse_args()

    folds = [int(f) for f in args.folds.split(",")]
    n_group = max(args.slices // 3, 1)
    env.N_GROUP_MAX = config.N_GROUP_MAX = n_group
    env.CACHE_BUDGET_MAX_GB = config.CACHE_BUDGET_MAX_GB = args.cache_gb
    config.AUG_ERASE_P = args.erase
    config.AUG_SLOT_DROP_P = args.slot_drop
    if args.band is not None:
        config.SLICE_BAND = tuple(float(x) for x in args.band.split(","))
    if args.test_share is not None:
        env.TEST_SHARE = config.TEST_SHARE = args.test_share
    config.SEED = args.seed
    if args.cache_img is not None:
        config.CACHE_IMG = config.IMG = args.cache_img
    log(f"variant: model {args.img}px, cache {config.IMG}px x {args.slices}sl, "
        f"band {config.SLICE_BAND}, erase p={args.erase}, slot_drop p={args.slot_drop}")

    pipeline.init()
    if config.CACHE_SLICES != args.slices:
        raise SystemExit(f"asked for {args.slices} slices, planner chose {config.CACHE_SLICES}")

    outdir = args.out.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(config.ROOT / "train.csv")
    train_series = pd.read_csv(config.ROOT / "train_series.csv")
    test_series = pd.read_csv(config.ROOT / "test_series.csv")
    both = pd.concat([train_series, test_series])
    plane_map = dict(zip(both["SeriesInstanceUID"], both["Anatomical_Plane"]))

    htr = annotate(walk("train_series"))
    hte = annotate(walk("test_series"))
    st_tr, Ctr, Mtr = build_cache(pick_slots(htr, plane_map), plane_map,
                                  lat_of(htr, "train "), "train")
    st_te, Cte, Mte = build_cache(pick_slots(hte, plane_map), plane_map,
                                  lat_of(hte, "test "), "test")

    Y, W, keep, grp, gold = build_targets(st_tr, train_df)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    summaries, oof_parts = [], []
    for fold in folds:
        s, df = train_one_fold(fold, args.img, args.epochs, Ctr, Mtr, Y, W, keep, grp,
                               gold, st_tr, Cte, Mte, st_te, dev, outdir)
        summaries.append(s)
        oof_parts.append(df)
        # Write after every fold so a crash keeps what already cost GPU-hours.
        pd.concat(oof_parts).to_csv(outdir / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(outdir / "folds_progress.json", "w"), indent=1)

    oof = pd.concat(oof_parts)
    oof.to_csv(outdir / "oof.csv", index=False)

    y = oof[[f"true__{t}" for t in TARGETS]].to_numpy()
    p = oof[[f"pred__{t}" for t in TARGETS]].to_numpy()
    per_fold = {f"fold{s['fold']}": s["best_holdout"] for s in summaries}
    vals = list(per_fold.values())
    scores = {
        "oof_macro_auc": macro_auc(y, p) if len(folds) == 5 else None,
        "cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
        "per_fold": per_fold, "per_fold_detail": summaries,
        "epochs": args.epochs, "img": args.img, "slices": args.slices,
        "seed": args.seed,
        "wall_time_s": round(time.time() - t0),
        # Everything that distinguishes this arm from the reference, so a registered run
        # carries its own definition rather than depending on the command being remembered.
        "variant": {
            "band": list(config.SLICE_BAND), "cache_img": config.IMG,
            "erase_p": args.erase, "slot_drop_p": args.slot_drop,
            "erase_holes": list(config.AUG_ERASE_HOLES) if args.erase > 0 else None,
            "erase_h": list(config.AUG_ERASE_H) if args.erase > 0 else None,
            "erase_w": list(config.AUG_ERASE_W) if args.erase > 0 else None,
            "n_group": config.N_GROUP, "group": config.GROUP,
        },
    }
    json.dump(scores, open(outdir / "scores_folds.json", "w"), indent=1)

    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} (best epoch {s['best_epoch']})")
    log(f"  CV mean {scores['cv_mean']:.4f} +- {scores['cv_sd']:.4f}")
    if scores["oof_macro_auc"] is not None:
        log(f"  OOF macro AUC over {len(oof)} studies: {scores['oof_macro_auc']:.4f}")


if __name__ == "__main__":
    main()
