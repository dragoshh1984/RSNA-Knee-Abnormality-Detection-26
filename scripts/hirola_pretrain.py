"""hirola Stage A: pretrain the window-MIL encoder + patch head on fastMRI+ radiologist boxes.

The output checkpoint is then the ONLY change in a competition run:
  uv run python scripts/train_v2_folds.py <exact wmil-mlp-cv5 flags> \
      --init-from cache/hirola_pretrain/best.pt --folds 0 --out models/hirola
compared against wmil-mlp-cv5 fold 0. Spec: NEXT_STEPS_hirola.md.

Model: the same StudyNetV2 window-MIL architecture as wmil-mlp-cv5 (DINOv2-B, last 6 blocks
trainable, mlp window head, top-32, metadata MLP), built fresh from the ImageNet/LVD DINOv2 weights.
Loss: per-patch BCE on group logits + slice-level top-k MIL BCE (dualstage.hirola.hirola_loss).
Validation every epoch on the held-out ~10% of volumes; the val-optimal checkpoint (mean patch
AUROC over groups) is shipped. A fixed train subset of the same size is scored too (train metric).

Usage:
  uv run python scripts/hirola_pretrain.py [--cache cache/hirola_fastmri_336] [--epochs 10] \
      [--out cache/hirola_pretrain]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import torch

from dualstage import hirola
from dualstage.v2model import StudyNetV2

PROJECT = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_batch(cache, vols, meta, rng, batch: int, p_pos: float, intensity: float):
    """``batch`` triplets: with prob ``p_pos`` centred on a slice carrying a box, else uniform."""
    vol, cover, ignore = cache["vol"], cache["cover"], cache["ignore"]
    xs, cv, ig, slot, mt = [], [], [], [], []
    for _ in range(batch):
        v = vols[rng.integers(len(vols))]
        pos_sl = v["_pos_slices"]
        c = int(rng.choice(pos_sl)) if (len(pos_sl) and rng.random() < p_pos) else int(rng.integers(v["n"]))
        xs.append(hirola.triplet(vol, v["start"], v["n"], c))
        cv.append(cover[v["start"] + c])
        ig.append(ignore[v["start"] + c])
        slot.append(v["slot"])
        mt.append(meta[v["file"]])
    x = torch.from_numpy(np.stack(xs)).float().div_(255.0)
    if intensity > 0:                                    # per-triplet contrast/brightness jitter
        a = 1 + torch.empty(len(xs), 1, 1, 1).uniform_(-intensity, intensity)
        b = torch.empty(len(xs), 1, 1, 1).uniform_(-intensity / 2, intensity / 2)
        x = (x * a + b).clamp_(0, 1)
    G = hirola.N_GROUP
    cv = torch.from_numpy(np.stack(cv).astype(np.float32)).reshape(batch, -1, G)
    ig = torch.from_numpy(np.stack(ig)).reshape(batch, -1, G)
    return x, cv, ig, torch.tensor(slot), torch.from_numpy(np.stack(mt))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "hirola_fastmri_336")
    ap.add_argument("--comp-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "hirola_pretrain")
    ap.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--unfreeze-last", type=int, default=6)
    ap.add_argument("--window-head", default="mlp")
    ap.add_argument("--window-topk", type=int, default=32)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = 8 triplets per train volume / batch")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--p-pos", type=float, default=0.5, help="share of triplets centred on a boxed slice")
    ap.add_argument("--slice-lambda", type=float, default=1.0)
    ap.add_argument("--pos-weight-cap", type=float, default=50.0)
    ap.add_argument("--intensity", type=float, default=0.10)
    ap.add_argument("--acq", choices=["both", "pdfs"], default="both",
                    help="pdfs = only fat-suppressed volumes (the COR_FLUID_FS slot)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit-volumes", type=int, default=0, help="smoke: first N train volumes")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = hirola.load_cache(args.cache)
    vols = [v for v in cache["volumes"] if args.acq == "both" or v["acquisition"] == "CORPDFS_FBK"]
    pos_any = (cache["cover"] >= 0.5).reshape(len(cache["cover"]), -1).any(1)
    for v in vols:
        v["_pos_slices"] = np.where(pos_any[v["start"]:v["start"] + v["n"]])[0]
    tr = [v for v in vols if v["split"] == "train"]
    va = [v for v in vols if v["split"] == "val"]
    if args.limit_volumes:
        tr, va = tr[:args.limit_volumes], va[:max(2, args.limit_volumes // 4)]
    tr_eval = [tr[i] for i in np.random.default_rng(0).permutation(len(tr))[:len(va)]]
    raw = np.array([v["meta_raw"] for v in vols], np.float32)
    meta = dict(zip([v["file"] for v in vols], hirola.meta_norm(raw, args.comp_cache)))

    # pos_weight per group from TRAIN patches: neg/pos, capped
    gi = np.concatenate([np.arange(v["start"], v["start"] + v["n"]) for v in tr])
    cov = cache["cover"][gi].reshape(-1, hirola.N_GROUP).astype(np.float32)
    ign = cache["ignore"][gi].reshape(-1, hirola.N_GROUP)
    n_pos = ((cov >= 0.5) & ~ign).sum(0)
    n_neg = ((cov <= 0) & ~ign).sum(0)
    pw = torch.tensor(np.clip(n_neg / np.maximum(n_pos, 1), 1.0, args.pos_weight_cap), dtype=torch.float32)
    log(f"{len(tr)} train / {len(va)} val volumes; "
        f"pos patches per group {dict(zip(hirola.GROUP_NAMES, n_pos.tolist()))}")
    log(f"pos_weight {dict(zip(hirola.GROUP_NAMES, np.round(pw.numpy(), 1).tolist()))}")

    model = StudyNetV2(backbone=args.backbone, use_meta=True, n_meta=len(next(iter(meta.values()))),
                       window_mil=True, window_head=args.window_head, window_topk=args.window_topk).to(dev)
    hirola.check_model(model)
    fr, trn = model.unfreeze_last(args.unfreeze_last)
    log(f"encoder: last {args.unfreeze_last} blocks trainable ({trn / 1e6:.2f}M), frozen {fr / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.param_groups(args.lr_encoder, args.lr_new))
    spe = args.steps_per_epoch or max(1, math.ceil(8 * len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=spe * args.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                      for k, v in vars(args).items()}, indent=1))
    curve = (args.out / "curve.jsonl").open("w")
    best, best_ep = -1.0, -1
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), {"loss": 0.0, "l_patch": 0.0, "l_slice": 0.0}
        for _ in range(spe):
            x, cv, ig, slot, mt = sample_batch(cache, tr, meta, rng, args.batch, args.p_pos, args.intensity)
            x, cv, ig, slot, mt = x.to(dev), cv.to(dev), ig.to(dev), slot.to(dev), mt.to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                lg = hirola.patch_logits(model, x, slot, mt)
            loss, parts = hirola.hirola_loss(lg.float(), cv, ig, pw, args.window_topk,
                                             slice_lambda=args.slice_lambda)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep}: {parts}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run["loss"] += loss.item() / spe
            for k in parts:
                run[k] += parts[k] / spe
        ev_va = hirola.evaluate(model, cache, va, meta, dev, topk=args.window_topk)
        ev_tr = hirola.evaluate(model, cache, tr_eval, meta, dev, topk=args.window_topk)
        rec = {"epoch": ep, "step": ep * spe, **{k: round(v, 5) for k, v in run.items()},
               "val_patch_auc": ev_va["mean_patch_auc"], "val_slice_auc": ev_va["mean_slice_auc"],
               "train_patch_auc": ev_tr["mean_patch_auc"], "train_slice_auc": ev_tr["mean_slice_auc"],
               "val_groups": ev_va["groups"], "sec": round(time.time() - t0, 1)}
        curve.write(json.dumps(rec) + "\n")
        curve.flush()
        log(f"ep {ep:2d} loss {run['loss']:.4f} (patch {run['l_patch']:.4f} slice {run['l_slice']:.4f}) "
            f"| val patchAUC {ev_va['mean_patch_auc']:.4f} sliceAUC {ev_va['mean_slice_auc']:.4f} "
            f"| train patchAUC {ev_tr['mean_patch_auc']:.4f} | {rec['sec']:.0f}s")
        if ev_va["mean_patch_auc"] is not None and ev_va["mean_patch_auc"] > best:
            best, best_ep = ev_va["mean_patch_auc"], ep
            # keys mirror train_v2_folds.save_fold_artifacts so build_member / --init-from read it
            torch.save({"model": model.state_dict(), "seed": args.seed, "backbone": args.backbone,
                        "meta": True, "unfreeze_last": args.unfreeze_last, "lora": None,
                        "window_mil": True, "window_head": args.window_head,
                        "window_topk": args.window_topk, "window_zsmooth": "none", "window_depth": "none",
                        "train_only": "", "backbone2": "", "fusion": "", "fusion_aux": 0.0, "fusion_drop": 0.0,
                        "hirola": {"val_patch_auc": best, "best_epoch": ep, "groups": hirola.GROUP_NAMES},
                        "holdout": best, "best_epoch": ep}, args.out / "best.pt")
    curve.close()
    (args.out / "scores.json").write_text(json.dumps({"best_val_patch_auc": best, "best_epoch": best_ep,
                                                      "last": rec["val_patch_auc"]}, indent=1))
    log(f"best val patch AUC {best:.4f} @ ep {best_ep} (last {rec['val_patch_auc']:.4f}) -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
