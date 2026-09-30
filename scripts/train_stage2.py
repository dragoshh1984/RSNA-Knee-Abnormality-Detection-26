"""Train and score stage-2 heads on the cross-fit frozen-feature bank.

Because an epoch on the bank takes seconds, this does what has never been affordable in this
project: **every variant runs 5 seeds x 5 folds**, so the noise floor is measured rather than
assumed. All previous deltas here were single-seed against a 0.004 floor estimated from a
different setup.

The comparison target is `R0` **on the bank**, not the live-training 0.8490. Frozen features
carry no image augmentation and score differently for reasons that have nothing to do with the
head; charging that difference to the head design would be a measurement error.

Judged per the agreed gate: a variant counts if its seed-mean beats R0 by more than twice the
measured seed spread AND at least 4 of 5 folds are positive. Cohorts (overall / hard / typical)
are reported for every variant because a change that lifts the average without the tail is
cosmetic.

Usage:
  uv run python scripts/train_stage2.py --variants R0,H1,H2,H3,H4,H5,H6 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from dualstage import stage2

PROJECT = Path(__file__).parent.parent
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


class Bank:
    def __init__(self, path: Path, path2: Path | None = None):
        self.manifest = json.loads((path / "manifest.json").read_text())
        self.feats = np.load(path / "feats.npy", mmap_mode="r")
        self.mask = np.load(path / "mask.npy")
        self.meta = np.load(path / "meta.npy")
        self.y = np.load(path / "y.npy")
        self.fold = np.load(path / "fold.npy")
        self.uids = json.loads((path / "uids.json").read_text())
        self.k = int(self.manifest["k"])
        self.feat_dim = int(self.manifest["feat_dim"])
        if not self.manifest.get("cross_fit") and not self.manifest.get("pretrained_frozen"):
            raise SystemExit("bank is not cross-fit — a head trained on it would see "
                             "memorised features for its own training rows")
        if self.manifest.get("pretrained_frozen"):
            # A PRETRAINED encoder never trained on any of these studies, so there are no
            # memorised rows and cross-fitting is meaningless. The guard above exists for banks
            # built from encoders fine-tuned on this task (train AUC 0.91-0.95 vs val 0.84-0.87);
            # it does not apply here. Such banks are comparable only to each other.
            print(f"bank: PRETRAINED-FROZEN encoder {self.manifest.get('encoder')} — "
                  f"cross-fitting not required (nothing memorised)")
        # Optional second bank: the model reads the two feature streams concatenated on the last
        # axis, and `feat_split` says where to cut. Every other array must match exactly.
        self.feats2, self.feat_split = None, None
        if path2 is not None:
            other = Bank(path2)
            same = (other.uids == self.uids and other.k == self.k
                    and np.array_equal(other.fold, self.fold) and np.array_equal(other.mask, self.mask)
                    and np.array_equal(other.meta, self.meta) and np.array_equal(other.y, self.y))
            if not same:
                raise SystemExit(f"paired banks {path.name} / {path2.name} disagree on "
                                 "studies, folds, mask, meta, labels or k")
            self.feats2 = other.feats
            self.feat_split = (self.feat_dim, other.feat_dim)
            self.feat_dim += other.feat_dim
            print(f"bank: PAIRED with {path2.name} -> feat split {self.feat_split}")

    def take(self, idx, pos) -> np.ndarray:
        """(len(idx), S, len(pos), feat_dim) float16, streams concatenated when paired."""
        f = np.asarray(self.feats[idx])[:, :, pos]
        if self.feats2 is not None:
            f = np.concatenate([f, np.asarray(self.feats2[idx])[:, :, pos]], axis=-1)
        return f

    def spread(self, k_use: int, rng=None, jitter: bool = False) -> np.ndarray:
        """``k_use`` positions spread across the cached ``k``, monotonic.

        The 16 cached centres span the whole depth range of a slot-image. Taking the FIRST
        k_use of them would feed only the shallow third of the volume — the live model used
        `triplet_centres(..., jitter=False)`, an even spread across the full range, and the
        bank has to reproduce that or the reference is measuring a different input.

        With jitter this is the training-time augmentation: the same lattice shifted, which
        keeps the spread property a uniform random subset would destroy (6 random of 16 can
        land adjacent and cover a fifth of the volume).
        """
        if k_use >= self.k:
            return np.arange(self.k)
        base = np.linspace(0, self.k - 1, k_use)
        if jitter and rng is not None:
            base = base + rng.uniform(-1.0, 1.0, k_use)
        return np.unique(np.clip(np.round(base), 0, self.k - 1).astype(np.int64))

    def batch(self, idx, k_use: int, rng, dev):
        """Sample ``k_use`` of the cached ``k`` triplets — the only augmentation left."""
        pos = self.spread(k_use, rng, jitter=True) if k_use < self.k else np.arange(self.k)
        f = self.take(idx, pos)                                # (b, S, k_use, d)
        return (torch.from_numpy(f.astype(np.float32)).to(dev),
                torch.from_numpy(self.mask[idx] > 0.5).to(dev),
                torch.from_numpy(self.meta[idx]).to(dev),
                torch.from_numpy(self.y[idx]).to(dev))


def run_fold(bank: Bank, variant: str, fold: int, seed: int, args, dev):
    tr = np.flatnonzero(bank.fold != fold)
    va = np.flatnonzero(bank.fold == fold)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = stage2.build(variant, feat_dim=bank.feat_dim, d=args.d,
                         n_slot=bank.mask.shape[1], n_meta=bank.meta.shape[2],
                         drop=args.dropout, feat_drop=args.feat_drop,
                         feat_split=bank.feat_split).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.BCEWithLogitsLoss()

    best, best_ep, best_p, best_tr, best_extra = -1.0, -1, None, None, {}
    yva = (bank.y[va] > 0.5).astype(int)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        for b0 in range(0, len(perm), args.batch):
            idx = np.sort(perm[b0:b0 + args.batch])
            f, m, mt, y = bank.batch(idx, args.k_train, rng, dev)
            yt = (y > 0.5).float()
            loss = lossf(model(f, m, mt), yt)
            for za in getattr(model, "aux_logits", []):   # fusion per-branch losses, if enabled
                loss = loss + model.aux * lossf(za, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = predict(model, bank, va, args, dev)
            v = macro_auc(yva, pv)
            gate = model.pop_gate_stats() if hasattr(model, "pop_gate_stats") else {}
            if v > best:
                sub = rng.choice(tr, min(len(tr), 1200), replace=False)
                pt = predict(model, bank, np.sort(sub), args, dev)
                best, best_ep = v, ep
                best_p = pv
                best_tr = macro_auc((bank.y[np.sort(sub)] > 0.5).astype(int), pt)
                best_extra = dict(gate)
                if hasattr(model, "ablate"):
                    # Usage by removal, at the val-optimal epoch: held-out AUC with each stream gone.
                    for which in ("b1", "b2"):
                        model.ablate = which
                        best_extra[f"val_ablate_{which}"] = macro_auc(yva, predict(model, bank, va, args, dev))
                    model.ablate = None
                if hasattr(model, "pop_gate_stats"):
                    model.pop_gate_stats()                   # discard the train-subset pass
    return best, best_ep, best_tr, best_p, va, best_extra


@torch.no_grad()
def predict(model, bank, idx, args, dev):
    """Deterministic evaluation: ``k_eval`` triplets evenly spread over the cached range."""
    out = np.zeros((len(idx), len(TARGETS)), np.float32)
    take = bank.spread(args.k_eval)
    for b0 in range(0, len(idx), args.batch_eval):
        sel = idx[b0:b0 + args.batch_eval]
        f = torch.from_numpy(bank.take(sel, take).astype(np.float32)).to(dev)
        m = torch.from_numpy(bank.mask[sel] > 0.5).to(dev)
        mt = torch.from_numpy(bank.meta[sel]).to(dev)
        logits = model(f, m, mt)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits in stage-2 eval")
        out[b0:b0 + len(sel)] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_v2dino_v1")
    ap.add_argument("--bank2", type=Path, default=None,
                    help="second pretrained-frozen bank, same studies/k: fusion variants and concat R0")
    ap.add_argument("--variants", default="R0,H1,H2,H3,H4,H5,H6")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batch-eval", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--feat-drop", type=float, default=0.1)
    ap.add_argument("--k-train", type=int, default=6)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--out", type=Path, default=PROJECT / "models" / "stage2-sweep")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = Bank(args.bank, args.bank2)
    args.out.mkdir(parents=True, exist_ok=True)
    jsonl = open(args.out / "results.jsonl", "a", buffering=1)   # incremental: a crash still reports

    hard_ids = set(json.loads(
        (PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    is_hard = np.array([u in hard_ids for u in bank.uids])

    folds = [int(x) for x in args.folds.split(",")]
    variants = args.variants.split(",")
    print(f"device {dev} · bank {args.bank.name} k={bank.k} feat_dim={bank.feat_dim} · "
          f"{len(bank.uids)} studies\n"
          f"{len(variants)} variant(s) x {args.seeds} seed(s) x {len(folds)} fold(s) "
          f"= {len(variants) * args.seeds * len(folds)} runs\n")

    summary = {}
    for variant in variants:
        n_par = sum(p.numel() for p in stage2.build(
            variant, feat_dim=bank.feat_dim, d=args.d, n_slot=bank.mask.shape[1],
            n_meta=bank.meta.shape[2], feat_split=bank.feat_split).parameters())
        print(f"=== {variant}: {stage2.DESCRIPTIONS[variant]} ({n_par/1e3:.0f}k params) ===")
        seed_means, per_fold_all, oof_by_seed = [], {f: [] for f in folds}, []
        for seed in range(args.seeds):
            oof = np.zeros((len(bank.uids), len(TARGETS)), np.float32)
            vals, trains = [], []
            t0 = time.time()
            for f in folds:
                v, ep, tr_auc, pv, va, extra = run_fold(bank, variant, f, 2026 + seed, args, dev)
                # rank within fold before pooling: fold models have different score scales
                oof[va] = pd.DataFrame(pv).rank(pct=True).to_numpy()
                vals.append(v); trains.append(tr_auc); per_fold_all[f].append(v)
                jsonl.write(json.dumps({"variant": variant, "seed": seed, "fold": f,
                                        "val": v, "best_epoch": ep, "train": tr_auc, **extra}) + "\n")
                # Held-out predictions at the val-optimal epoch, one row per (study, seed), appended
                # per fold so a partial run still leaves them. Raw probabilities; rank within fold
                # before pooling folds, as above.
                pdf = pd.DataFrame(pv, columns=[f"pred__{t}" for t in TARGETS])
                pdf.insert(0, "seed", seed); pdf.insert(0, "fold", f)
                pdf.insert(0, "StudyInstanceUID", [bank.uids[i] for i in va])
                for j, t in enumerate(TARGETS):
                    pdf[f"true__{t}"] = (bank.y[va, j] > 0.5).astype(int)
                ppath = args.out / f"preds_val_{variant}.csv"
                pdf.to_csv(ppath, mode="a", header=not ppath.exists(), index=False)
            yb = (bank.y > 0.5).astype(int)
            # An OOF pooled over a subset of folds leaves the rest of the array at zero and
            # scores ~0.5, which reads like a broken model rather than a partial run.
            full = len(folds) == len(np.unique(bank.fold))
            o = macro_auc(yb, oof) if full else float("nan")
            oof_by_seed.append(o)
            seed_means.append(float(np.mean(vals)))
            print(f"  seed {seed}: CV {np.mean(vals):.4f} · OOF {o:.4f} · "
                  f"train {np.mean(trains):.4f} · {time.time()-t0:.0f}s · "
                  f"folds {' '.join(f'{v:.4f}' for v in vals)}")
            if seed == 0:
                # Cohorts over the studies actually scored, so a fold-subset screen still reports
                # its tail (ranks are within-fold, so pooling a subset of folds is valid).
                scored = np.isin(bank.fold, folds)
                summary.setdefault(variant, {})["hard"] = macro_auc(yb[scored & is_hard], oof[scored & is_hard])
                summary[variant]["typical"] = macro_auc(yb[scored & ~is_hard], oof[scored & ~is_hard])

        summary[variant].update({
            "cv_seed_mean": float(np.mean(seed_means)),
            "cv_seed_sd": float(np.std(seed_means, ddof=1)) if args.seeds > 1 else 0.0,
            "oof_seed_mean": float(np.mean(oof_by_seed)),
            "per_fold_mean": {str(f): float(np.mean(v)) for f, v in per_fold_all.items()},
            "params_k": n_par / 1e3, "desc": stage2.DESCRIPTIONS[variant],
        })
        s = summary[variant]
        print(f"  -> CV {s['cv_seed_mean']:.4f} +- {s['cv_seed_sd']:.4f} (seed sd) · "
              f"OOF {s['oof_seed_mean']:.4f} · hard {s['hard']:.4f} · "
              f"typical {s['typical']:.4f}\n")
        json.dump(summary, open(args.out / "summary.json", "w"), indent=1)

    # ---- the agreed gate, applied ----
    if "R0" in summary:
        R = summary["R0"]["cv_seed_mean"]
        s_noise = summary["R0"]["cv_seed_sd"]
        print(f"\nreference R0 = {R:.4f}, measured seed sd = {s_noise:.4f}, "
              f"gate = R + 2sd = {R + 2*s_noise:.4f}\n")
        print(f"{'variant':<8} {'CV':>8} {'+-sd':>7} {'delta':>8} {'folds+':>7} "
              f"{'hard':>8} {'typical':>8} {'params':>8}  verdict")
        for v, s in summary.items():
            d = s["cv_seed_mean"] - R
            pos = sum(1 for f in summary["R0"]["per_fold_mean"]
                      if s["per_fold_mean"][f] > summary["R0"]["per_fold_mean"][f])
            ok = (d > 2 * s_noise) and pos >= 4
            print(f"{v:<8} {s['cv_seed_mean']:8.4f} {s['cv_seed_sd']:7.4f} {d:+8.4f} "
                  f"{pos:>4}/5   {s['hard']:8.4f} {s['typical']:8.4f} "
                  f"{s['params_k']:7.0f}k  {'CLEARS GATE' if ok else '-' if v != 'R0' else 'reference'}")
    jsonl.close()
    print(f"\nwrote {args.out}/summary.json and results.jsonl")


if __name__ == "__main__":
    main()
