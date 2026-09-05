"""Does weight-averaging our fold models work? Measured on a clean holdout.

A soup of the five production fold models cannot be scored honestly: model *k* is the only one
that excluded fold *k*, so a soup of all five has seen every training study through at least
four of its components and there is no leak-free holdout anywhere.

So this probe reproduces the *situation* instead of the artifact. Three members, each trained
on a different 3-of-4 subset of folds 1-4, all excluding fold 0. That matters: souping models
that share their training data is a strictly easier problem and would flatter the result, while
these three differ in data exactly as the production fold models do. Fold 0's 881 studies are
clean for all three.

All three also start from a byte-identical initialisation — `run_fold` seeds before building
the model, and only the last 6 of 12 blocks move at lr 8e-6 — which is the regime where weight
averaging is supposed to work. If it fails *here* it cannot be expected to work in production.

Reports four things on the same studies:
  single (mean of the three)  ·  3-model rank-mean ensemble  ·  the soup  ·  soup vs ensemble

Usage:
  uv run python scripts/soup_probe.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from dualstage import cache_memmap
from dualstage.data import ensure_root, load_targets
from dualstage.v2data import load_triplets, normalise_meta
from dualstage.v2model import StudyNetV2

PROJECT = Path(__file__).parent.parent


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


@torch.no_grad()
def predict(model, C, ND, META, M, idx, dev, k_eval=6, batch=4):
    out = np.zeros((len(idx), 12), np.float32)
    rng = np.random.default_rng(0)
    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        imgs = torch.from_numpy(load_triplets(C, ND, sel, k_eval, False, rng)).to(dev)
        pres = torch.from_numpy(M[sel] > 0.5).to(dev)
        mt = torch.from_numpy(META[sel]).to(dev)
        lg = model(imgs, pres, mt)
        if not torch.isfinite(lg).all():
            raise RuntimeError("non-finite logits")
        out[b0:b0 + len(sel)] = torch.sigmoid(lg.float()).cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+",
                    default=[f"models/soupprobe-ex{i}" for i in (1, 2, 3)])
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"), list(uids))

    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    va = np.array([i for i in np.where(folds == args.fold)[0] if i in keep])
    yb = (Y[va] > 0.5).astype(int)
    print(f"holdout fold {args.fold}: {len(va)} studies · device {dev}\n")

    states, preds, singles = [], [], []
    for r in args.runs:
        ck = torch.load(Path(r) / f"fold{args.fold}" / "best.pt", map_location="cpu",
                        weights_only=False)
        sd = ck.get("model", ck)
        states.append({k: v.float() for k, v in sd.items()})
        model = StudyNetV2(backbone=args.backbone, pretrained=False,
                           use_meta=True, n_meta=META.shape[-1]).to(dev)
        model.load_state_dict(sd)
        model.eval()
        p = predict(model, C, ND, META, M, va, dev)
        auc = macro_auc(yb, p)
        preds.append(p); singles.append(auc)
        print(f"  {Path(r).name:<20} single  {auc:.4f}")
        del model, ck
        torch.cuda.empty_cache()

    # --- 3-model ensemble: rank-mean, the rule used in every submission ---
    ens = np.mean([pd.DataFrame(p).rank(pct=True).to_numpy() for p in preds], axis=0)
    ens_auc = macro_auc(yb, ens)

    # --- soup: uniform average of every parameter ---
    keys = states[0].keys()
    if any(set(s.keys()) != set(keys) for s in states[1:]):
        raise SystemExit("state dicts differ in structure — cannot soup")
    soup_sd = {k: torch.stack([s[k] for s in states]).mean(0) for k in keys}
    smodel = StudyNetV2(backbone=args.backbone, pretrained=False,
                        use_meta=True, n_meta=META.shape[-1]).to(dev)
    smodel.load_state_dict(soup_sd)
    smodel.eval()
    soup_p = predict(smodel, C, ND, META, M, va, dev)
    soup_auc = macro_auc(yb, soup_p)

    # How far apart were the members? Weight averaging only works inside one basin, and the
    # displacement from the shared init is what says whether they are still in it.
    drift = float(np.mean([
        torch.norm(states[0][k] - states[1][k]).item() /
        max(torch.norm(states[0][k]).item(), 1e-9)
        for k in keys if states[0][k].ndim > 1]))

    mean_single = float(np.mean(singles))
    print(f"\n{'configuration':<28}{'AUC':>9}{'vs single':>11}{'cost':>10}")
    print(f"{'single member (mean of 3)':<28}{mean_single:9.4f}{0.0:+11.4f}{'1x':>10}")
    print(f"{'3-model rank-mean ensemble':<28}{ens_auc:9.4f}{ens_auc-mean_single:+11.4f}{'3x':>10}")
    print(f"{'SOUP (averaged weights)':<28}{soup_auc:9.4f}{soup_auc-mean_single:+11.4f}{'1x':>10}")
    print(f"\nsoup vs ensemble: {soup_auc - ens_auc:+.4f}")
    print(f"soup retains {100*(soup_auc-mean_single)/max(ens_auc-mean_single,1e-9):.0f}% "
          f"of the ensemble's gain at 1/3 of its cost")
    rho = float(np.mean([spearmanr(soup_p[:, j], ens[:, j]).statistic for j in range(12)]))
    print(f"soup vs ensemble prediction Spearman: {rho:.3f}")
    print(f"mean relative weight drift between members: {drift:.4f}")

    verdict = ("SOUP WORKS — same cost as one member, most of the ensemble's gain"
               if soup_auc >= ens_auc - 0.002 else
               "SOUP PARTIAL — better than one member, short of the ensemble"
               if soup_auc > mean_single else
               "SOUP FAILS — no better than a single member")
    print(f"\n{verdict}")
    json.dump({"single_each": singles, "single_mean": mean_single, "ensemble": ens_auc,
               "soup": soup_auc, "soup_minus_ensemble": soup_auc - ens_auc,
               "pred_spearman": rho, "weight_drift": drift, "n_holdout": int(len(va)),
               "fold": args.fold, "runs": args.runs},
              open(PROJECT / "models" / "soupprobe_result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
