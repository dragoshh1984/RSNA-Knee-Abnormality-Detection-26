"""`margay` fold trainer: pangolin's window-MIL head on the cached PCA tokens (NEXT_STEPS_3d_lift, 2026-09-13).

Question: quoll (per-token top-k readout on PCA-128 tokens) sits at 0.800 on fold 0, pangolin (window-MIL head on
the frozen 768-d tokens) at 0.834. margay swaps ONLY the token source of pangolin (PCA-128 cache instead of the
live frozen encoder) and keeps pangolin's head and recipe:

  head      `lift3d.window_readout.WindowReadoutNet` (op-for-op `StudyNetV2._forward_window_mil`; parity-gated by
            `scripts/lift3d_margay_parity.py` on pangolin's own tokens and weights)
  windows   k_train 4 jittered / k_eval 6 triplets by `load_triplets`' rule over the 2D cache's n_distinct; presence
            and metadata from the 2D cache (`mask.npy`, `slot_meta.npy` via `normalise_meta`)
  recipe    batch 4 studies (last incomplete batch dropped), slot dropout 0.2, fp16 autocast train / fp32 eval,
            weighted BCE, AdamW wd 0.02 on >=2-D weights except slot_emb, OneCycle pct_start 0.15 over
            epochs*(n_train//batch) steps, grad clip 5 with non-finite steps skipped, pangolin's default head init
  lr        its own LR range test (`--lr-range`, analysed by `scripts/lift3d_lr_range_analyze.py --sensitivity`)
  horizon   60 epochs, patience off (one-cycle arms run the full horizon), val-optimal checkpoint shipped

Known differences from pangolin (not removable with cached tokens): no image-level affine augmentation; cached
triplets are DICOM-adjacent where pangolin's 2D-band triplets can skip a slice on long series; tokens are PCA-C
of fp16 DINOv2 outputs.

Outputs follow the lift3d run contract (`train_lift3d_folds.py`): fold{k}/best.pt, preds_val.csv, preds_train.csv,
fold_done.json, fold{k}_curve.jsonl (incl. val logit spread + epoch grad-norm stats), fold{k}_steps.jsonl,
fold{k}_meta.json, oof.csv, scores_folds.json, report.html.

Usage:
  PYTHONPATH=src nice -n 10 uv run python scripts/train_margay_folds.py --lr-range --name margay --out outputs/smoke_runs/lift3d_lrrange_margay
  PYTHONPATH=src nice -n 10 uv run python scripts/train_margay_folds.py --folds 0 --lr <chosen> --out models/margay
  PYTHONPATH=src uv run python scripts/train_margay_folds.py --folds 0 --lr <chosen> --out models/margay --probe
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

# Guarded: DataLoader workers (forkserver) re-import this module as __mp_main__.
if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import train_lift3d_folds as TL  # noqa: E402  (helpers only; that script is not modified)
from dualstage import cache_memmap  # noqa: E402
from dualstage.data import drop_slots, load_targets  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from lift3d import manifest as MAN  # noqa: E402
from lift3d import window_readout as WR  # noqa: E402
from lift3d.data3d import collate  # noqa: E402
from lift3d.run_report import write_report  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

CACHE2D = PROJECT / "cache" / "dualstage_24sl_336px"
TOKENS = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
log = TL.log


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4, help="pangolin's batch (studies)")
    ap.add_argument("--eval-batch", type=int, default=16, help="eval is per-study independent; batch only sets speed")
    ap.add_argument("--lr", type=float, default=1e-3, help="OneCycle max_lr (pangolin used 1e-3)")
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--slot-drop", type=float, default=0.2)
    ap.add_argument("--k-train", type=int, default=4)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--uw-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--lr-range", action="store_true")
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-max", type=float, default=1e-1)
    ap.add_argument("--lr-range-steps", type=int, default=400)
    ap.add_argument("--name", default=None)
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    ap.add_argument("--tokens", type=Path, default=TOKENS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    return a


class MCtx:
    """2D-cache presence / n_distinct / metadata (as pangolin), manifest lookup, targets, folds, cohorts."""

    def __init__(self, a):
        uids, _, M = cache_memmap.load(CACHE2D)
        self.uids = list(uids)
        self.M = np.asarray(M)
        self.present = self.M > 0.5
        self.ND = np.load(CACHE2D / "n_distinct.npy")
        self.META = normalise_meta(np.load(CACHE2D / "slot_meta.npy"), self.M)
        man = MAN.load(PROJECT / "cache" / "lift3d_manifest")
        if sorted(man.series.study.unique()) != self.uids:
            raise SystemExit("manifest studies != 2D cache uids")
        self.lookup = WR.series_lookup(man, self.uids)
        self.train_df = pd.read_csv(PROJECT / "data" / "train.csv")
        self.Y, self.W, self.label_src = load_targets(self.train_df, self.uids)
        fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
        self.folds = fdf.set_index("StudyInstanceUID").loc[self.uids, "fold"].to_numpy()
        self.keep = self.W.sum(1) > 0
        self.hard = np.isin(self.uids, json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
        self.c_tok = int(json.loads((a.tokens / "meta.json").read_text())["shape"][-1])
        log(f"margay ctx: {len(self.uids)} studies, {int(self.present.sum())} slots present (2D mask), tokens C={self.c_tok}, "
            f"meta {self.META.shape}; labels: {self.label_src}")


def loader(a, ctx, positions, train: bool, shuffle: bool, gen_seed: int = 0, drop_last: bool = False):
    ds = WR.WindowTokens(a.tokens, positions, ctx.M, ctx.ND, ctx.lookup, a.k_train if train else a.k_eval,
                         jitter=train, seed=a.seed + gen_seed)
    g = torch.Generator().manual_seed(a.seed + gen_seed)
    return torch.utils.data.DataLoader(ds, batch_size=a.batch if train else a.eval_batch, shuffle=shuffle,
                                       drop_last=drop_last, num_workers=a.workers, collate_fn=collate,
                                       worker_init_fn=TL._worker_init, persistent_workers=False,
                                       prefetch_factor=2 if a.workers else None, generator=g)


def forward(a, net, items, ctx, dev, train: bool, slot_keep_override=None):
    sel = [it["i"] for it in items]
    present = torch.from_numpy(ctx.present[sel]).to(dev)
    if slot_keep_override is not None:
        present = present & slot_keep_override
    if train and a.slot_drop > 0:
        present = drop_slots(present.float(), a.slot_drop).bool()
    rows, patches = [], []
    for b, it in enumerate(items):                       # (study, slot) ascending = present.nonzero() order
        for s, t in zip(it["slots"], it["tokens"]):
            if bool(present[b, s]):
                rows.append((b, s))
                patches.append(t)
    if not patches:
        raise RuntimeError("batch has no present series")
    idx = torch.tensor(rows, device=dev, dtype=torch.long)
    patch = torch.stack(patches).to(dev, non_blocking=True).float()
    meta = torch.from_numpy(ctx.META[sel]).to(dev)
    k = a.k_train if train else a.k_eval
    if train:
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(patch, idx, present, meta, k)
    else:
        with torch.autocast("cuda", enabled=False):       # pangolin evaluated in fp32
            z = net(patch, idx, present, meta, k)
    return z.float(), sel


@torch.no_grad()
def predict(a, net, ctx, positions, dev, slot_keep_override=None):
    net.eval()
    out = np.zeros((len(positions), len(TARGETS)), np.float32)
    row = {int(p): r for r, p in enumerate(positions)}
    for items in loader(a, ctx, positions, train=False, shuffle=False):
        z, sel = forward(a, net, items, ctx, dev, False, slot_keep_override)
        p = torch.sigmoid(z).cpu().numpy()
        for b, i in enumerate(sel):
            out[row[i]] = p[b]
    bad = int((~np.isfinite(out)).sum())
    return np.nan_to_num(out, nan=0.5), bad


def build(a, ctx, dev):
    net = WR.WindowReadoutNet(c_in=ctx.c_tok, n_meta=ctx.META.shape[-1], topk=a.topk).to(dev)
    decay, nodecay = [], []
    for name, p in net.named_parameters():
        if p.requires_grad:
            (nodecay if (p.ndim <= 1 or name == "slot_emb") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "lr": a.lr, "weight_decay": a.wd, "mult": 1.0},
                             {"params": nodecay, "lr": a.lr, "weight_decay": 0.0, "mult": 1.0}])
    return net, opt


def train_step(a, net, opt, scaler, items, ctx, dev, groups, params, sched=None, lr=None):
    """One pangolin-recipe step. -> (loss or None if skipped, pre-clip norm, per-group norms, z, sel)."""
    if lr is not None:
        for g in opt.param_groups:
            g["lr"] = lr
    z, sel = forward(a, net, items, ctx, dev, True)
    y = torch.from_numpy(ctx.Y[sel]).to(dev).float()
    w = torch.from_numpy(ctx.W[sel]).to(dev).float()
    loss = TL.weighted_bce(z, y, w)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = {g: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None)))
          if any(p.grad is not None for p in ps) else 0.0 for g, ps in groups.items()}
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
    if not math.isfinite(gnorm):                          # pangolin: skip the step, keep the schedule moving
        opt.zero_grad(set_to_none=True)
        scaler.update()
        if sched is not None:
            sched.step()
        return None, gnorm, gn, z, sel
    scaler.step(opt)
    scaler.update()
    if sched is not None:
        sched.step()
    return float(loss.detach()), gnorm, gn, z, sel


def run_lr_range(a, ctx, dev):
    fold = int(a.folds.split(",")[0])
    name = a.name or a.out.name
    tr = np.flatnonzero((ctx.folds != fold) & ctx.keep)
    torch.manual_seed(a.seed)
    net, opt = build(a, ctx, dev)
    groups, params = net.groups(), [p for p in net.parameters() if p.requires_grad]
    scaler = torch.amp.GradScaler("cuda")
    lrs = np.geomspace(a.lr_min, a.lr_max, a.lr_range_steps)
    rows, step, ema, best_ema, ep, t0 = [], 0, 0.0, float("inf"), 0, time.time()
    log(f"LR range margay: lr {a.lr_min:g}->{a.lr_max:g} over {a.lr_range_steps} steps, batch {a.batch}")
    net.train()
    stop = False
    while step < a.lr_range_steps and not stop:
        for items in loader(a, ctx, tr, train=True, shuffle=True, gen_seed=7000 + ep, drop_last=True):
            if step >= a.lr_range_steps:
                break
            lv, gnorm, _, _, _ = train_step(a, net, opt, scaler, items, ctx, dev, groups, params, lr=float(lrs[step]))
            if lv is None:
                rows.append({"step": step, "lr": float(lrs[step]), "loss": float("nan"), "ema": float("nan"), "gnorm": gnorm})
                step += 1
                continue
            ema = 0.98 * ema + 0.02 * lv
            ema_c = ema / (1 - 0.98 ** (step + 1))
            best_ema = min(best_ema, ema_c)
            rows.append({"step": step, "lr": float(lrs[step]), "loss": lv, "ema": ema_c, "gnorm": gnorm})
            step += 1
            if step > 30 and ema_c > 4 * best_ema:
                log(f"  diverged at lr {lrs[step - 1]:.2e}")
                stop = True
                break
        ep += 1
    fin = [r for r in rows if math.isfinite(r["loss"])]
    for r in rows:                                       # the analyser smooths raw losses; carry skipped steps forward
        if not math.isfinite(r["loss"]):
            prev = [x["loss"] for x in rows[:r["step"]] if math.isfinite(x["loss"])]
            r["loss"] = prev[-1] if prev else fin[0]["loss"]
    em = np.array([r["ema"] if math.isfinite(r["ema"]) else np.nan for r in rows])
    i_min = int(np.nanargmin(em))
    summary = {"name": name, "arm": "margay", "steps_run": len(rows), "lr_min": a.lr_min, "lr_max": a.lr_max,
               "batch": a.batch, "lr_at_min_ema_loss": rows[i_min]["lr"], "min_ema_loss": float(em[i_min]),
               "chosen_max_lr": rows[i_min]["lr"] / 10, "rule": "builtin min-loss/10 (superseded by the analyser)",
               "seconds": round(time.time() - t0)}
    out = PROJECT / "outputs" / "lift3d"
    (out / f"lr_range_{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    TL._plot_lr_range(out / f"lr_range_{name}.png", np.array([r["lr"] for r in rows]), np.array([r["loss"] for r in rows]),
                      np.nan_to_num(em, nan=float(np.nanmax(em))), {"min_loss": summary["lr_at_min_ema_loss"]},
                      f"LR range test - {name} (margay), fold {fold} train split, batch {a.batch}, {len(rows)} steps")
    log("LR RANGE " + json.dumps(summary))


def run_fold(a, ctx, fold, dev):
    fdir = a.out / f"fold{fold}"
    if (fdir / "fold_done.json").is_file():
        s = json.loads((fdir / "fold_done.json").read_text())
        log(f"=== fold {fold}: already done ({s['best_holdout']:.4f} @ep{s['best_epoch']}), skipping ===")
        return s, pd.read_csv(fdir / "preds_val.csv")
    for p in (a.out / f"fold{fold}_curve.jsonl", a.out / f"fold{fold}_steps.jsonl"):
        if p.exists():
            p.rename(p.with_suffix(f".stale{int(time.time())}.jsonl"))
    torch.manual_seed(a.seed + fold)
    np.random.seed(a.seed + fold)
    va = np.flatnonzero((ctx.folds == fold) & ctx.keep)
    tr = np.flatnonzero((ctx.folds != fold) & ctx.keep)
    fdir.mkdir(parents=True, exist_ok=True)
    net, opt = build(a, ctx, dev)
    groups, params = net.groups(), [p for p in net.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    spe = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=a.epochs * spe, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    log(f"=== margay fold {fold}: train {len(tr)} / val {len(va)} | params {n_params:,} | {spe} steps/epoch | "
        f"lr {a.lr:g} | batch {a.batch} | k {a.k_train}/{a.k_eval} | slot drop {a.slot_drop} ===")
    first = next(iter(loader(a, ctx, tr[:a.batch], train=False, shuffle=False)))
    net.eval()
    with torch.no_grad():
        z0, sel0 = forward(a, net, first, ctx, dev, False)
        y0 = torch.from_numpy(ctx.Y[sel0]).to(dev).float()
        w0 = torch.from_numpy(ctx.W[sel0]).to(dev).float()
        init_loss = float(TL.weighted_bce(z0, y0, w0))
        init_expected = float(TL.weighted_bce(torch.zeros_like(y0), y0, w0))
    meta = {"arm": "margay", "run": a.out.name, "fold": fold, "params": n_params, "n_train": int(len(tr)), "n_val": int(len(va)),
            "init_loss": init_loss, "init_loss_expected": init_expected, "init_mean_prob": float(torch.sigmoid(z0).mean()),
            "init_note": "pangolin's default head init (not zero-init), kept for fidelity; expectation shown is p=0.5",
            "clip": a.clip, "groups": {g: int(sum(p.numel() for p in ps)) for g, ps in groups.items()},
            "arch": [{"name": n, "type": type(m).__name__, "out_shape": None,
                      "n_params": int(sum(p.numel() for p in m.parameters(recurse=False)))}
                     for n, m in net.named_modules() if len(list(m.children())) == 0],
            "label_src": ctx.label_src, "config": {k: str(v) for k, v in vars(a).items()},
            "parity": json.loads((PROJECT / "outputs" / "lift3d" / "margay_parity.json").read_text())
            if (PROJECT / "outputs" / "lift3d" / "margay_parity.json").is_file() else None}
    (a.out / f"fold{fold}_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"  init loss {init_loss:.4f} (p=0.5 expectation {init_expected:.4f}, mean init prob {meta['init_mean_prob']:.3f})")

    yv = (ctx.Y[va] > 0.5).astype(int)
    best, best_ep, step, t_fold = -1.0, 0, 0, time.time()
    curve_p, steps_p = a.out / f"fold{fold}_curve.jsonl", a.out / f"fold{fold}_steps.jsonl"
    for ep in range(a.epochs):
        TL.wait_for_headroom(a.gpu_limit_mib)
        torch.cuda.reset_peak_memory_stats()
        net.train()
        t_ep, tot, n_ok, skipped, p_tr, y_tr, rows, ep_gn = time.time(), 0.0, 0, 0, [], [], [], []
        for items in loader(a, ctx, tr, train=True, shuffle=True, gen_seed=fold * 1000 + ep, drop_last=True):
            step += 1
            do_uw = step % a.uw_every == 1
            before = {g: torch.cat([p.detach().flatten().float() for p in ps]).clone() for g, ps in groups.items()} if do_uw else None
            lv, gnorm, gn, z, sel = train_step(a, net, opt, scaler, items, ctx, dev, groups, params, sched=sched)
            ep_gn.append(gnorm)
            r = {"step": step, "epoch": ep + 1, "loss": lv, "gnorm": gnorm if math.isfinite(gnorm) else None,
                 "clipped": bool(math.isfinite(gnorm) and gnorm > a.clip), "lr": opt.param_groups[0]["lr"],
                 **{f"g__{g}": v for g, v in gn.items()}}
            if lv is None:
                skipped += 1
                r["nonfinite"] = True
            else:
                if do_uw:
                    for g, ps in groups.items():
                        after = torch.cat([p.detach().flatten().float() for p in ps])
                        r[f"uw__{g}"] = float((after - before[g]).norm() / after.norm().clamp_min(1e-12))
                tot += lv
                n_ok += 1
                p_tr.append(torch.sigmoid(z.detach()).cpu().numpy())
                y_tr.append(ctx.Y[sel])
            rows.append(r)
            if len(rows) >= 200:
                with steps_p.open("a") as fh:
                    fh.write("".join(json.dumps(x) + "\n" for x in rows))
                rows = []
        if rows:
            with steps_p.open("a") as fh:
                fh.write("".join(json.dumps(x) + "\n" for x in rows))
        t_train = time.time() - t_ep
        pv, bad = predict(a, net, ctx, va, dev)
        d = macro_auc(yv, pv)
        vloss = float(TL.weighted_bce(torch.logit(torch.from_numpy(pv).clamp(1e-6, 1 - 1e-6)),
                                      torch.from_numpy(ctx.Y[va]).float(), torch.from_numpy(ctx.W[va]).float()))
        t_auc = macro_auc((np.concatenate(y_tr) > 0.5).astype(int), np.concatenate(p_tr)) if p_tr else float("nan")
        hard, typ = TL.cohort_auc(ctx, va, pv)
        pc = np.clip(pv.astype(np.float64), 1e-7, 1 - 1e-7)
        lstd = (np.log(pc) - np.log1p(-pc)).std(0)
        g_arr = np.array(ep_gn, float)
        g_fin = g_arr[np.isfinite(g_arr)]
        row = {"epoch": ep + 1, "loss": tot / max(n_ok, 1), "val_loss": vloss, "holdout": d, "train": t_auc,
               "hard": hard, "typical": typ, "lr": opt.param_groups[0]["lr"], "skipped_steps": skipped,
               "nonfinite_preds": bad, "pred_std": float(pv.std(0).mean()),
               "val_logit_std_mean": float(lstd.mean()), "val_logit_std_min": float(lstd.min()),
               "val_logit_std_per_label": [round(float(v), 4) for v in lstd],
               "gnorm_median": float(np.median(g_fin)) if len(g_fin) else None,
               "gnorm_p95": float(np.percentile(g_fin, 95)) if len(g_fin) else None,
               "gnorm_nonfinite": int((~np.isfinite(g_arr)).sum()),
               "clip_rate": float((g_fin > a.clip).mean()) if len(g_fin) else None,
               "sec": round(time.time() - t_ep), "sec_train": round(t_train),
               "gpu_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20), "card_mib": TL.gpu_used_mib()}
        with curve_p.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  {a.out.name} f{fold} ep {ep + 1}/{a.epochs} loss {row['loss']:.4f} val_loss {vloss:.4f} val {d:.4f} "
            f"train {t_auc:.4f} hard {hard:.4f} [{row['sec']}s, mem {row['gpu_max_reserved_mib']} MiB, card {row['card_mib']}]"
            + (f" SKIPPED {skipped}" if skipped else ""))
        if d > best:
            best, best_ep = d, ep + 1
            torch.save({"net": net.state_dict(), "arm": "margay", "fold": fold, "epoch": best_ep, "holdout": best,
                        "config": {k: str(v) for k, v in vars(a).items()}}, fdir / "best.pt")
            TL.preds_frame(ctx, va, fold, pv).to_csv(fdir / "preds_val.csv", index=False)
        write_report(a.out, title=a.out.name)
        if a.patience and (ep + 1) - best_ep >= a.patience:
            log(f"  early stop at epoch {ep + 1} (best {best:.4f} @ep{best_ep})")
            break
    net.load_state_dict(torch.load(fdir / "best.pt", map_location=dev, weights_only=False)["net"])
    ptr, _ = predict(a, net, ctx, tr, dev)
    TL.preds_frame(ctx, tr, fold, ptr).to_csv(fdir / "preds_train.csv", index=False)
    train_clean = macro_auc((ctx.Y[tr] > 0.5).astype(int), ptr)
    pvb = pd.read_csv(fdir / "preds_val.csv")[[f"pred__{t}" for t in TARGETS]].to_numpy()
    hard, typ = TL.cohort_auc(ctx, va, pvb)
    curve = [json.loads(x) for x in curve_p.read_text().splitlines() if x.strip()]
    s = {"fold": fold, "best_holdout": best, "best_epoch": best_ep, "last_epoch": curve[-1]["epoch"],
         "last_holdout": curve[-1]["holdout"], "train_clean_best": train_clean, "hard": hard, "typical": typ,
         "n_holdout": int(len(va)), "sec": round(time.time() - t_fold)}
    (fdir / "fold_done.json").write_text(json.dumps(s))
    write_report(a.out, title=a.out.name)
    log(f"  {a.out.name} fold {fold}: BEST {best:.4f} @ep{best_ep} | clean train {train_clean:.4f} | hard {hard:.4f} "
        f"typical {typ:.4f} ({s['sec']}s)")
    return s, pd.read_csv(fdir / "preds_val.csv")


def run_probes(a, ctx, fold, dev):
    fdir = a.out / f"fold{fold}"
    ck = torch.load(fdir / "best.pt", map_location=dev, weights_only=False)
    net, _ = build(a, ctx, dev)
    net.load_state_dict(ck["net"])
    va = np.flatnonzero((ctx.folds == fold) & ctx.keep)
    y = (ctx.Y[va] > 0.5).astype(int)
    pv, _ = predict(a, net, ctx, va, dev)
    auc = macro_auc(y, pv)
    rec = pd.read_csv(fdir / "preds_val.csv")[[f"pred__{t}" for t in TARGETS]].to_numpy()
    probes = {"eval_path": {"recorded_best": ck["holdout"], "reproduced": auc, "abs_diff": abs(auc - ck["holdout"]),
                            "max_abs_pred_diff_vs_preds_val": float(np.abs(rec - pv).max()),
                            "pass": bool(abs(auc - ck["holdout"]) < 2e-4)},
              "collapse": {"per_label_val_pred_std": {t: float(v) for t, v in zip(TARGETS, pv.std(0))},
                           "labels_std_below_1e-3": int((pv.std(0) < 1e-3).sum())},
              "geometry_shuffle": "not applicable (margay has no geometry)"}
    sd = {}
    for k in range(6):
        keep = torch.ones(6, dtype=torch.bool, device=dev)
        keep[k] = False
        m = ctx.present[va][:, [x for x in range(6) if x != k]].any(1)
        pk, _ = predict(a, net, ctx, va, dev, slot_keep_override=keep)
        sd[WR.__name__ and ["SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS", "SAG_FLUID_NOFS", "COR_T1", "SAG_T1"][k]] = {
            "auc_without": macro_auc(y[m], pk[m]), "auc_with_same_studies": macro_auc(y[m], pv[m]),
            "delta": macro_auc(y[m], pk[m]) - macro_auc(y[m], pv[m]), "n_studies_with_slot": int(ctx.present[va][:, k].sum())}
    probes["slot_drop"] = sd
    meta_p = a.out / f"fold{fold}_meta.json"
    meta = json.loads(meta_p.read_text())
    meta["probes"] = probes
    meta_p.write_text(json.dumps(meta, indent=1, default=str))
    write_report(a.out, title=a.out.name)
    log("PROBES " + json.dumps(probes, indent=1))


def main() -> None:
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cmd.txt").write_text(" ".join(sys.argv) + "\n")
    dev = torch.device("cuda")
    if not np.load(a.tokens / "done.npy").all():
        raise SystemExit(f"{a.tokens} incomplete")
    ctx = MCtx(a)
    folds = [int(x) for x in a.folds.split(",")]
    if a.lr_range:
        run_lr_range(a, ctx, dev)
        return
    if a.probe:
        for f in folds:
            run_probes(a, ctx, f, dev)
        return
    t0, summaries, parts = time.time(), [], []
    for fold in folds:
        s, df = run_fold(a, ctx, fold, dev)
        summaries.append(s)
        parts.append(df)
        pd.concat(parts).to_csv(a.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(a.out / "folds_progress.json", "w"), indent=1)
    vals = [s["best_holdout"] for s in summaries]
    pca = json.loads((a.tokens / "pca_fit.json").read_text()) if (a.tokens / "pca_fit.json").is_file() else {}
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": a.epochs, "img": 336, "slices": f"k_eval {a.k_eval} triplets",
               "seed": a.seed, "wall_time_s": round(time.time() - t0),
               "variant": {"design": "lift3d", "arm": a.out.name, "family": "margay (pangolin head on cached tokens)",
                           "token_cache": os.path.relpath(a.tokens.resolve(), PROJECT),
                           "pca": f"PCA-{ctx.c_tok} (explained {pca.get('explained_' + str(ctx.c_tok))})",
                           "head": "pangolin window-MIL mlp, top-32 -> max, meta on", "batch": a.batch, "lr": a.lr,
                           "wd": a.wd, "slot_drop": a.slot_drop, "k_train": a.k_train, "k_eval": a.k_eval,
                           "patience": a.patience, "labels": ctx.label_src,
                           "presence": "2D cache mask.npy / n_distinct.npy (as pangolin)",
                           "differences_vs_pangolin": "no image augmentation; DICOM-adjacent cached triplets; PCA tokens"}},
              open(a.out / "scores_folds.json", "w"), indent=1)
    write_report(a.out, title=a.out.name)
    log("---- summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']} (last {s['last_holdout']:.4f} @ep{s['last_epoch']})")


if __name__ == "__main__":
    main()
