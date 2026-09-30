"""Train study-level heads on V-JEPA 2 ViT-L: window-MIL over its 3D tokens, or the mean probe.

Arms (see NEXT_STEPS_3d.md):
  1a  --head wmil --token-cache cache/vjepa_tokens            frozen encoder, cached tokens, fresh head
  1b  --head wmil --unfreeze-last 6 --init-from <1a>/fold{fold}/best.pt   warm start, last 6/24 blocks
  2   --head meanprobe --unfreeze-last 6 --probe-dir outputs/probes      warm start AT the Gate #0 probe

Protocol matches `train_v2_folds.py` so every number is comparable to `wmil-mlp`: frozen report-hash
folds, the same keep rule (W.sum>0), weighted BCE-with-logits, AMP + GradScaler, grad-norm clip 5.0,
held-out macro AUC every epoch, val-optimal checkpoint, patience. Train AUC is the IN-EPOCH estimate
from the training batches (dropout and augmentation on) -- stated, because it is not a clean refit.

Outputs follow the run contract (`fold{k}/best.pt`, `fold{k}/preds_val.csv`, `fold{k}_curve.jsonl`
appended per epoch, `folds_progress.json`, `scores_folds.json` with a `variant` block, raw `oof.csv`),
so `wmil_merge_folds.py` and `register_folds.py` consume it unchanged. Fold-level resume: a fold with
`fold{k}/fold_done.json` is skipped.

`best.pt` stores the HEAD state and only the TRAINABLE encoder tensors (the frozen 300M never change
and ship once), plus the full config needed to rebuild the model.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402
import numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap  # noqa: E402
from dualstage.data import load_targets  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from dualstage.vjepa_mil import REPO, MeanProbeHead, VJepaEncoder, WindowMILHead  # noqa: E402
from rsna_baseline import config  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.env import log  # noqa: E402
from rsna_baseline.train.augment import augment as affine_augment  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, choices=["wmil", "meanprobe"])
    ap.add_argument("--unfreeze-last", type=int, default=0, help="trainable V-JEPA blocks, of 24")
    ap.add_argument("--token-cache", type=Path, default=None,
                    help="frozen-encoder fast path (requires --unfreeze-last 0; no augmentation)")
    ap.add_argument("--init-from", default=None, help="checkpoint path; '{fold}' is substituted per fold")
    ap.add_argument("--probe-dir", type=Path, default=PROJECT / "outputs" / "probes",
                    help="meanprobe warm start: probe_vjepa_fold{k}.npz")
    ap.add_argument("--no-probe-init", action="store_true")
    ap.add_argument("--window-head", default="mlp", choices=["linear", "mlp", "per_series"])
    ap.add_argument("--topk", type=int, default=24,
                    help="tokens averaged per series. 24/2048 = 1.17%%, between wmil-mlp's train "
                         "(32/2304 = 1.39%%) and eval (32/3456 = 0.93%%) quantiles")
    ap.add_argument("--meta", type=int, default=1)
    ap.add_argument("--lr-encoder", type=float, default=8e-6)
    ap.add_argument("--lr-new", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", default="onecycle", choices=["onecycle", "cosine"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8, help="STUDIES per step")
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke only: truncate the train set")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.token_cache and a.unfreeze_last:
        ap.error("--token-cache is the frozen path; it cannot be combined with --unfreeze-last")
    return a


class TokenSource:
    """Supplies (N, 2048, 1024) tokens for the present series of a batch of studies."""

    def __init__(self, a, C, dev):
        self.a, self.C, self.dev = a, C, dev
        self.enc = None
        if a.token_cache:
            self.tok = np.load(a.token_cache / "tokens.npy", mmap_mode="r")
            self.row_of = np.load(a.token_cache / "row_of.npy")
        else:
            self.enc = VJepaEncoder(REPO, a.unfreeze_last, bool(a.grad_ckpt)).to(dev)

    def __call__(self, sel, idx_np, train: bool) -> torch.Tensor:
        if self.enc is None:
            rows = self.row_of[sel[idx_np[:, 0]], idx_np[:, 1]]
            if (rows < 0).any():
                raise RuntimeError("token cache has no row for a present series")
            order = np.argsort(rows)                       # memmap locality
            t = np.empty((len(rows), *self.tok.shape[1:]), np.float16)
            t[order] = self.tok[rows[order]]
            return torch.from_numpy(t).to(self.dev, non_blocking=True)
        x = torch.from_numpy(np.ascontiguousarray(self.C[sel])).to(self.dev)   # (B, 6, 24, H, W) u8
        if train and self.a.aug:
            x = affine_augment(x)                          # one warp per series, shared across depth
        idx = torch.from_numpy(idx_np).to(self.dev)
        return self.enc(self.enc.clips(x[idx[:, 0], idx[:, 1]]))


def build_head(a, fold):
    if a.head == "wmil":
        return WindowMILHead(n_target=len(TARGETS), use_meta=bool(a.meta), kind=a.window_head, topk=a.topk)
    npz = None if a.no_probe_init else a.probe_dir / f"probe_vjepa_fold{fold}.npz"
    return MeanProbeHead(n_target=len(TARGETS), probe_npz=str(npz) if npz else None)


@torch.no_grad()
def predict(src, head, idx_set, M, META, dev, bs):
    head.eval()
    if src.enc is not None:
        src.enc.eval()
    out, bad = [], 0
    for b0 in range(0, len(idx_set), bs):
        sel = idx_set[b0:b0 + bs]
        present = M[sel] > 0.5
        idx_np = np.argwhere(present)
        pres_t = torch.from_numpy(present).to(dev)
        meta = torch.from_numpy(META[sel]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            z = head(src(sel, idx_np, train=False), torch.from_numpy(idx_np).to(dev), pres_t, meta)
        p = torch.sigmoid(z.float()).cpu().numpy()
        bad += int((~np.isfinite(p)).sum())
        out.append(np.nan_to_num(p, nan=0.5))
    return np.concatenate(out), bad


def run_fold(a, fold, uids, C, M, META, Y, W, folds, dev):
    fdir = a.out / f"fold{fold}"
    if (fdir / "fold_done.json").is_file():
        s = json.loads((fdir / "fold_done.json").read_text())
        log(f"=== fold {fold}: already done ({s['best_holdout']:.4f} @ep{s['best_epoch']}), skipping ===")
        return s, pd.read_csv(fdir / "preds_val.csv")
    torch.manual_seed(a.seed + fold); np.random.seed(a.seed + fold)
    keep = W.sum(1) > 0
    va = np.array([i for i in np.where(folds == fold)[0] if keep[i]])
    tr = np.array([i for i in np.where(folds != fold)[0] if keep[i]])
    if a.limit_train:
        tr = tr[:a.limit_train]
    log(f"=== fold {fold}: train {len(tr)} / holdout {len(va)} ===")

    src = TokenSource(a, C, dev)
    head = build_head(a, fold).to(dev)
    if a.init_from:
        ck_path = Path(str(a.init_from).format(fold=fold))
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        r = head.load_state_dict(ck["head"], strict=True)
        if src.enc is not None and ck.get("encoder_trainable"):
            src.enc.load_state_dict(ck["encoder_trainable"], strict=False)
        log(f"  INIT-FROM {ck_path}: head loaded ({r}), "
            f"{len(ck.get('encoder_trainable') or {})} encoder tensors")
    enc_params = [q for q in (src.enc.parameters() if src.enc is not None else []) if q.requires_grad]
    head_params = [q for q in head.parameters() if q.requires_grad]
    log(f"  trainable: encoder {sum(q.numel() for q in enc_params) / 1e6:.2f}M "
        f"(last {a.unfreeze_last}/24 blocks) | head {sum(q.numel() for q in head_params) / 1e3:.1f}K"
        f" | tokens {'CACHED (no aug)' if a.token_cache else 'on-the-fly'}")
    groups = [{"params": head_params, "lr": a.lr_new, "weight_decay": config.WEIGHT_DECAY}]
    if enc_params:
        groups.insert(0, {"params": enc_params, "lr": a.lr_encoder, "weight_decay": config.WEIGHT_DECAY})
    opt = torch.optim.AdamW(groups)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    if a.lr_schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                    total_steps=steps, pct_start=0.15)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler("cuda")
    yv = (Y[va] > 0.5).astype(int)

    # epoch 0: before any update. For a probe warm start this MUST reproduce the probe's fold score.
    pv0, _ = predict(src, head, va, M, META, dev, a.eval_batch)
    log(f"  fold {fold} epoch 0 (no training)  holdout {macro_auc(yv, pv0):.4f}")

    best, best_ep, t_fold = -1.0, 0, time.time()
    curve = a.out / f"fold{fold}_curve.jsonl"
    rng = np.random.default_rng(a.seed + fold)
    for ep in range(a.epochs):
        head.train()
        if src.enc is not None:
            src.enc.train()
        perm = rng.permutation(tr)
        tot, nstep, skipped, p_tr, y_tr = 0.0, 0, 0, [], []
        t_ep = time.time()
        for b0 in range(0, len(perm), a.batch):
            sel = np.sort(perm[b0:b0 + a.batch])
            present = M[sel] > 0.5
            if not present.any():
                continue
            idx_np = np.argwhere(present)
            pres_t = torch.from_numpy(present).to(dev)
            meta = torch.from_numpy(META[sel]).to(dev)
            y = torch.from_numpy(Y[sel]).to(dev).float()
            w = torch.from_numpy(W[sel]).to(dev).float()
            with torch.autocast("cuda", dtype=torch.float16):
                z = head(src(sel, idx_np, train=True), torch.from_numpy(idx_np).to(dev), pres_t, meta)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * w).mean()
            if not torch.isfinite(loss):
                skipped += 1; opt.zero_grad(set_to_none=True); sched.step(); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc_params + head_params, 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss); nstep += 1
            p_tr.append(torch.sigmoid(z.detach().float()).cpu().numpy()); y_tr.append(Y[sel])
        pv, bad = predict(src, head, va, M, META, dev, a.eval_batch)
        d = macro_auc(yv, pv)
        t_auc = macro_auc((np.concatenate(y_tr) > 0.5).astype(int), np.concatenate(p_tr))
        row = {"epoch": ep + 1, "loss": tot / max(nstep, 1), "holdout": d, "train": t_auc,
               "lr": [g["lr"] for g in opt.param_groups], "skipped_steps": skipped,
               "nonfinite_preds": bad, "sec": round(time.time() - t_ep)}
        with curve.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  fold {fold} epoch {ep + 1}/{a.epochs}  loss {row['loss']:.4f}  holdout {d:.4f}  "
            f"train {t_auc:.4f}  [{row['sec']}s]" + (f"  SKIPPED {skipped}" if skipped else ""))
        if d > best:
            best, best_ep = d, ep + 1
            fdir.mkdir(parents=True, exist_ok=True)
            torch.save({"head": head.state_dict(),
                        "encoder_trainable": src.enc.trainable_state() if src.enc is not None else {},
                        "fold": fold, "seed": a.seed, "holdout": best, "best_epoch": best_ep,
                        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                        "repo": REPO}, fdir / "best.pt")
            df = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in va], "fold": fold})
            for j, t in enumerate(TARGETS):
                df[f"pred__{t}"] = pv[:, j]
            for j, t in enumerate(TARGETS):
                df[f"true__{t}"] = yv[:, j]
            df.to_csv(fdir / "preds_val.csv", index=False)
        if a.patience and (ep + 1) - best_ep >= a.patience:
            log(f"  fold {fold}: early stop at epoch {ep + 1} ({a.patience} epochs since best {best:.4f} @ep{best_ep})")
            break
    s = {"fold": fold, "best_holdout": best, "best_epoch": best_ep, "n_holdout": int(len(va)),
         "sec": round(time.time() - t_fold)}
    (fdir / "fold_done.json").write_text(json.dumps(s))
    log(f"  fold {fold}: BEST {best:.4f} @ep{best_ep}  ({s['sec']}s)")
    del src, head, opt
    torch.cuda.empty_cache()
    return s, pd.read_csv(fdir / "preds_val.csv")


def main() -> None:
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cmd.txt").write_text(" ".join(sys.argv) + "\n")
    dev = torch.device("cuda")
    uids, C, M = cache_memmap.load(str(CACHE))
    META = normalise_meta(np.load(CACHE / "slot_meta.npy"), M)
    Y, W, src_desc = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    folds = np.array([fmap[u] for u in uids])
    log(f"V-JEPA {a.head} | unfreeze_last {a.unfreeze_last} | folds {a.folds} | labels: {src_desc}")
    t0 = time.time(); summaries, parts = [], []
    for fold in [int(x) for x in a.folds.split(",")]:
        s, df = run_fold(a, fold, uids, C, M, META, Y, W, folds, dev)
        summaries.append(s); parts.append(df)
        pd.concat(parts).to_csv(a.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(a.out / "folds_progress.json", "w"), indent=1)
    vals = [s["best_holdout"] for s in summaries]
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": a.epochs, "img": 256, "slices": 16,
               "seed": a.seed, "wall_time_s": round(time.time() - t0),
               "variant": {"design": "vjepa", "backbone": REPO, "head": a.head,
                           "unfreeze_last": a.unfreeze_last, "token_cache": bool(a.token_cache),
                           "window_head": a.window_head, "topk": a.topk, "meta": bool(a.meta),
                           "lr_encoder": a.lr_encoder, "lr_new": a.lr_new, "lr_schedule": a.lr_schedule,
                           "batch": a.batch, "aug": bool(a.aug and not a.token_cache),
                           "init_from": a.init_from, "k_eval": 0, "patience": a.patience}},
              open(a.out / "scores_folds.json", "w"), indent=1)
    log("---- CV summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']}")


if __name__ == "__main__":
    main()
