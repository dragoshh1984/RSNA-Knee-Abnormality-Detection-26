"""Train AnyMC3D as the paper specifies it (src/dualstage/anymc3d.py), on this project's evaluation contract.

Shared with every other arm, so the numbers are comparable: frozen report-hash folds, the published label set via
`dualstage.data.load_targets` (+ its per-target weights), holdout labels Y > 0.5, macro AUC every epoch, the
val-optimal checkpoint, a "train" AUC from an eval-mode pass over the first --train-metric-n training studies, the
run-directory contract read by `register_folds.py`, and the per-run `report.html`.

Paper-specified (App. A1-A3), NOT inherited from train_v2_folds.py: whole volumes (every slice, resampled to a fixed
depth along the slice axis) from `cache/lift3d_slices_336`; frozen backbone + per-view LoRA; class-token slice
embeddings; Eq. 5 query pooling over slices and over views; one linear head; focal loss; LoRA lr 1e-4 / wd 1e-5,
query+head lr 1e-3 / wd 1e-4; batch 2; constant learning rate (the paper states no schedule); no EMA, no metadata,
no slot dropout, no anchors.

Usage:
  PYTHONPATH=src uv run python scripts/train_anymc3d_folds.py --backbone vit_base_patch14_dinov2.lvd142m \
      --folds 0 --out models/falanouc
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage.anymc3d import AnyMC3DNet, augment_study, focal_loss, zscore
from dualstage.data import load_targets
from rsna_baseline.config import TARGETS
from rsna_baseline.env import log
from rsna_baseline.train.metrics import macro_auc

PROJECT = Path(__file__).resolve().parent.parent
SIDE_PAIRS = [(TARGETS.index("Medial Meniscus"), TARGETS.index("Lateral Meniscus")),
              (TARGETS.index("Medial OA"), TARGETS.index("Lateral OA"))]


class VolumeSet(torch.utils.data.Dataset):
    """Study i -> (uint8 (V, S, H, W), present (V,)). Every slice of each slot series, linearly resampled to S along
    the slice axis. The cache stores right-knee coronal/axial already mirrored but right-knee sagittal NOT reversed
    (cache/lift3d_slices_336/meta.json "order"); sagittal right stacks are reversed here so every view is in the
    left-knee convention the other arms use."""

    def __init__(self, idx: np.ndarray, off: np.ndarray, nsl: np.ndarray, rev: np.ndarray, slices: np.memmap,
                 depth: int) -> None:
        # Keep only the memmap's path and shape: a np.memmap pickles as its FULL array, so handing it to DataLoader
        # workers copied the 76 GB cache into the parent (OOM-killed the first smoke run, 2026-10-04). Each worker
        # opens its own read-only map on first use.
        self.idx, self.off, self.nsl, self.rev, self.S = idx, off, nsl, rev, depth
        self.path, self.shape = str(slices.filename), tuple(slices.shape)
        self.mm = None

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        if self.mm is None:
            self.mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=self.shape)
        i = int(self.idx[k])
        V, (H, W) = self.off.shape[1], self.shape[1:]
        out = np.zeros((V, self.S, H, W), np.uint8)
        present = self.nsl[i] > 0
        for v in np.nonzero(present)[0]:
            o, n = int(self.off[i, v]), int(self.nsl[i, v])
            blk = np.asarray(self.mm[o:o + n], dtype=np.float32)
            if self.rev[i, v]:
                blk = blk[::-1]
            pos = np.linspace(0.0, n - 1, self.S)
            i0 = np.floor(pos).astype(int)
            i1 = np.minimum(i0 + 1, n - 1)
            t = (pos - i0).astype(np.float32)[:, None, None]
            out[v] = np.clip(np.rint(blk[i0] * (1 - t) + blk[i1] * t), 0, 255).astype(np.uint8)
        return k, torch.from_numpy(out), torch.from_numpy(present)


def study_tables(uids: list[str], man_dir: Path):
    meta = json.loads((man_dir / "meta.json").read_text())
    slots = meta["slots"]
    planes = [{"SAG": "Sagittal", "COR": "Coronal", "AX": "Axial"}[s.split("_")[0]] for s in slots]
    ser = pd.read_csv(man_dir / "series.csv")
    if ser.duplicated(["study", "slot_idx"]).any():
        raise SystemExit("manifest has more than one series per (study, slot)")
    pos = {u: i for i, u in enumerate(uids)}
    off = np.zeros((len(uids), len(slots)), np.int64)
    nsl = np.zeros_like(off)
    rev = np.zeros(off.shape, bool)
    for r in ser.itertuples():
        i = pos.get(r.study)
        if i is None:
            continue
        off[i, r.slot_idx], nsl[i, r.slot_idx] = r.offset, r.n_slices
        rev[i, r.slot_idx] = (r.plane == "Sagittal") and (r.side == "R")
    return slots, planes, off, nsl, rev


@torch.no_grad()
def predict(model, loader, dev, n: int) -> np.ndarray:
    model.eval()
    out = np.zeros((n, len(TARGETS)), np.float32)
    for k, vol, pres in loader:
        vol, pres = vol.to(dev, non_blocking=True).float(), pres.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model(zscore(vol, pres), pres)
        out[k.numpy()] = torch.sigmoid(z.float()).cpu().numpy()
    return out


def run_fold(fold, args, uids, Y, W, folds, tabs, mm, dev):
    slots, planes, off, nsl, rev = tabs
    keep = W.sum(1) > 0
    va = np.where((folds == fold) & keep)[0]
    tr = np.where((folds != fold) & keep)[0]
    if args.smoke:
        tr, va = tr[:4 * args.smoke], va[:2 * args.smoke]      # plumbing check only, never a score
    log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} ===")
    rs = np.random.RandomState(args.seed + fold)
    torch.manual_seed(args.seed + fold)
    model = AnyMC3DNet(args.backbone, len(slots), len(TARGETS), img=mm.shape[1], r=args.lora_r,
                       alpha=args.lora_alpha, grad_ckpt=not args.no_grad_ckpt, lora_mlp=args.lora_mlp,
                       per_finding=args.per_finding, temperature=args.temperature,
                       finetune_last=args.finetune_last).to(dev)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc = (f"last {args.finetune_last} blocks FINE-TUNED (no LoRA) @ lr {args.lr_ft:g}" if args.finetune_last
           else f"view-LoRA r={args.lora_r} a={args.lora_alpha:g} on {model.n_wrapped} layers x {len(slots)} views"
                f"{' (attn+MLP)' if args.lora_mlp else ''} @ lr {args.lr_lora:g}")
    log(f"  AnyMC3D: {args.backbone}, {enc}, {n_tr / 1e6:.3f}M trainable, depth {args.depth}, focal g{args.gamma} "
        f"a{args.alpha}, pooling {'PER-FINDING queries' if args.per_finding else 'single query'}"
        f"{' + learnable temperature' if args.temperature else ''}")
    opt = torch.optim.AdamW(model.param_groups(args.lr_lora, args.wd_lora, args.lr_head, args.wd_head,
                                               args.lr_ft, args.wd_ft))
    mk = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    ev_bs = max(1, args.batch * 2)
    dl_va = torch.utils.data.DataLoader(VolumeSet(va, off, nsl, rev, mm, args.depth), batch_size=ev_bs, **mk)
    trm = tr[:args.train_metric_n]
    dl_tm = torch.utils.data.DataLoader(VolumeSet(trm, off, nsl, rev, mm, args.depth), batch_size=ev_bs, **mk)
    yv, ytm = (Y[va] > 0.5).astype(int), (Y[trm] > 0.5).astype(int)
    fdir = args.out / f"fold{fold}"
    fdir.mkdir(parents=True, exist_ok=True)
    curve, steps = args.out / f"fold{fold}_curve.jsonl", args.out / f"fold{fold}_steps.jsonl"
    curve.write_text(""); steps.write_text("")
    best, best_ep, t0, gstep = -1.0, 0, time.time(), 0
    Yt, Wt = torch.from_numpy(Y).to(dev), torch.from_numpy(W).to(dev)
    for ep in range(args.epochs):
        model.train()
        order = rs.permutation(tr)
        dl_tr = torch.utils.data.DataLoader(VolumeSet(order, off, nsl, rev, mm, args.depth), batch_size=args.batch,
                                            shuffle=False, drop_last=True, num_workers=args.workers, pin_memory=True)
        tot, nb, te = 0.0, 0, time.time()
        for k, vol, pres in dl_tr:
            ids = torch.from_numpy(order[k.numpy()]).to(dev)
            vol, pres = vol.to(dev, non_blocking=True).float(), pres.to(dev)
            x = zscore(vol, pres)
            x, y, w = augment_study(x, pres, planes, Yt[ids], Wt[ids], SIDE_PAIRS)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = model(x, pres)
            loss = focal_loss(z, y, w, args.gamma, args.alpha)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep + 1} step {gstep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb, gstep = tot + float(loss), nb + 1, gstep + 1
            if gstep % 50 == 0:
                with steps.open("a") as fh:
                    fh.write(json.dumps({"step": gstep, "epoch": ep + 1, "loss": float(loss)}) + "\n")
        t_train = time.time() - te
        pv = predict(model, dl_va, dev, len(va))
        d = macro_auc(yv, pv)
        t_auc = macro_auc(ytm, predict(model, dl_tm, dev, len(trm)))
        row = {"epoch": ep + 1, "loss": tot / max(nb, 1), "holdout": d, "train": t_auc,
               "sec_train": round(t_train, 1), "sec_epoch": round(time.time() - te, 1),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else None}
        with curve.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  fold {fold} epoch {ep + 1}/{args.epochs}  loss {row['loss']:.4f}  holdout {d:.4f}  train {t_auc:.4f}"
            f"  ({row['sec_epoch']:.0f}s, peak {row['peak_gb']} GB)")
        try:
            from lift3d.run_report import write_report
            write_report(args.out)
        except Exception as exc:     # a report bug must not cost the GPU run: logged loudly, run continues
            log(f"  REPORT FAILED: {type(exc).__name__}: {exc}")
        if d > best:
            best, best_ep = d, ep + 1
            torch.save({"model": model.trainable_state(), "fold": fold, "arch": "anymc3d", "backbone": args.backbone,
                        "slots": slots, "depth": args.depth, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
                        "lora_mlp": args.lora_mlp, "per_finding": args.per_finding, "temperature": args.temperature,
                        "finetune_last": args.finetune_last,
                        "holdout": best, "best_epoch": best_ep}, fdir / "best.pt")
            df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
            for j, t in enumerate(TARGETS):
                df[f"pred__{t}"] = pv[:, j]
            for j, t in enumerate(TARGETS):
                df[f"true__{t}"] = yv[:, j]
            df.to_csv(fdir / "preds_val.csv", index=False)
        elif args.patience and (ep + 1) - best_ep >= args.patience:
            log(f"  fold {fold}: early stop at epoch {ep + 1} ({args.patience} epochs since best {best:.4f} @ep{best_ep})")
            break
    log(f"  fold {fold}: BEST {best:.4f} @ep{best_ep}  ({time.time() - t0:.0f}s)")
    return {"fold": fold, "best_holdout": best, "best_epoch": best_ep, "n_holdout": int(len(va))}, \
        pd.read_csv(fdir / "preds_val.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--depth", type=int, default=28, help="slices per volume after resampling (paper MRI: 28)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--wd-lora", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd-head", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=2.0)
    # opt-in extensions beyond the paper (2026-10-05); defaults reproduce the faithful recipe
    ap.add_argument("--lora-mlp", action="store_true", help="LoRA also on mlp.fc1/fc2")
    ap.add_argument("--per-finding", action="store_true", help="one slice/task query + readout per finding")
    ap.add_argument("--temperature", action="store_true", help="learnable temperature on both pooling softmaxes")
    ap.add_argument("--finetune-last", type=int, default=0, help=">0: no LoRA, last N ViT blocks fully trainable")
    ap.add_argument("--lr-ft", type=float, default=8e-6)
    ap.add_argument("--wd-ft", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--train-metric-n", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="plumbing test on a few studies (never a score)")
    ap.add_argument("--slices", type=Path, default=PROJECT / "cache" / "lift3d_slices_336")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty: refusing to overwrite a run")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cmd.txt").write_text(" ".join(sys.argv) + "\n")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uids = json.loads((PROJECT / "cache" / "dualstage_24sl_336px" / "meta.json").read_text())["uids"]
    Y, W, label_src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    log(f"LABEL SET: {label_src}")
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    tabs = study_tables(uids, args.manifest)
    smeta = json.loads((args.slices / "meta.json").read_text())
    mm = np.memmap(args.slices / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(smeta["shape"]))
    log(f"slots {tabs[0]}; studies with >=1 series {int((tabs[3] > 0).any(1).sum())}/{len(uids)}; "
        f"slices/series median {int(np.median(tabs[3][tabs[3] > 0]))}")
    t0 = time.time()
    summaries, parts = [], []
    for fold in [int(x) for x in args.folds.split(",")]:
        s, df = run_fold(fold, args, uids, Y, W, folds, tabs, mm, dev)
        summaries.append(s); parts.append(df)
        pd.concat(parts).to_csv(args.out / "oof.csv", index=False)
    per = [s["best_holdout"] for s in summaries]
    json.dump({"cv_mean": float(np.mean(per)), "cv_sd": float(np.std(per)), "per_fold": per,
               "per_fold_detail": summaries, "epochs": args.epochs, "img": int(mm.shape[1]), "slices": args.depth,
               "seed": args.seed, "wall_time_s": round(time.time() - t0, 1),
               "variant": {"arch": "anymc3d (arXiv 2512.12887, reimplemented)", "backbone": args.backbone,
                           "label_set": label_src, **{k: (str(v) if isinstance(v, Path) else v)
                                                      for k, v in vars(args).items() if k not in ("out",)}}},
              open(args.out / "scores_folds.json", "w"), indent=1)
    log(f"CV {np.mean(per):.4f} +- {np.std(per):.4f}  per fold {[round(x, 4) for x in per]}")


if __name__ == "__main__":
    main()
