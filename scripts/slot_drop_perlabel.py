"""Per-label slot-drop ablation: which SERIES carries which FINDING?

The existing slot-drop numbers are macro-only (AX_FLUID_FS -0.0266, SAG_T1 -0.0011), which
answers "which slot matters" but not "which slot matters FOR WHAT". That distinction is the
whole question behind per-label evidence routing: the model currently reads all 12 findings
off ONE pooled vector with ONE attention distribution, and its predictions come out far more
correlated than the labels are (66/66 pairs, effective rank 5.57 vs 10.39). If dropping a slot
costs Baker's cyst a lot and ACL nothing, per-label routing has a target. If every label
degrades proportionally, it does not, and the idea should be dropped.

Inference only — loads an existing best.pt, never trains. Slots are removed by clearing the
presence mask, which is exactly how a genuinely absent series is represented, so the model
sees a state it already handles rather than an out-of-distribution input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dualstage import cache_memmap
from dualstage.data import load_targets
from dualstage.v2data import load_triplets, normalise_meta
from dualstage.v2model import StudyNetV2
from rsna_baseline.config import SLOTS, TARGETS
from rsna_baseline.env import log

_RNG = np.random.default_rng(0)


def predict(model, C, ND, META, M, idx, dev, batch, k_eval, drop_slot: int | None):
    """Held-out probabilities, optionally with one slot masked out of the bag."""
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), batch):
            sel = idx[b:b + batch]
            imgs = torch.from_numpy(load_triplets(C, ND, sel, k_eval, False, _RNG)).to(dev)
            m = torch.from_numpy(M[sel]).to(dev).bool()
            if drop_slot is not None:
                m = m.clone()
                m[:, drop_slot] = False
            mt = torch.from_numpy(META[sel]).to(dev)
            with torch.autocast("cuda", enabled=False):
                z = model(imgs, m, mt)
            out.append(torch.sigmoid(z.float()).cpu().numpy())
    p = np.concatenate(out)
    return np.nan_to_num(p, nan=0.5)


def per_label_auc(y: np.ndarray, p: np.ndarray) -> list[float]:
    return [roc_auc_score(y[:, j], p[:, j]) if len(np.unique(y[:, j])) > 1 else float("nan")
            for j in range(y.shape[1])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2-dinobase-frozen6")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    log(f"LABEL SET: {src}")
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])

    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    va = np.array([i for i in np.where(folds == args.fold)[0] if i in keep])
    log(f"fold {args.fold}: {len(va)} holdout studies")

    ck = torch.load(args.run / f"fold{args.fold}" / "best.pt", map_location="cpu",
                    weights_only=False)
    n_meta = META.shape[-1]
    model = StudyNetV2(backbone=ck["backbone"], pretrained=False,
                       use_meta=bool(ck.get("meta", True)), n_meta=n_meta).to(dev)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing {missing[:5]} "
                           f"unexpected {list(unexpected)[:5]}")
    log(f"loaded {ck['backbone']} fold {args.fold} @ep{ck.get('best_epoch')} "
        f"(holdout {ck.get('holdout'):.4f})")

    # Training uses the SOFT derived target; scoring binarises at 0.5, exactly as
    # train_v2_folds.py:184 does. Reproducing that here is what makes these numbers
    # comparable to the run's own recorded holdout AUC.
    yv = (Y[va] > 0.5).astype(int)
    # Availability matters for reading the deltas: a slot present in few studies cannot cost
    # much on average no matter how informative it is where it does appear.
    avail = M[va].mean(0)

    base_p = predict(model, C, ND, META, M, va, dev, args.batch, args.k_eval, None)
    base = per_label_auc(yv, base_p)
    log(f"baseline macro {np.nanmean(base):.4f}")

    # Predictions are persisted so the deltas can be tested with a PAIRED bootstrap. The two
    # AUCs being compared come from the same model on the same studies and differ only by one
    # masked slot, so they are strongly correlated; treating them as independent inflates the
    # variance of their difference by a large factor and hides every real effect but the
    # largest. Without these arrays the paired test is impossible after the fact.
    preds = {"__base": base_p}

    rows = {}
    for s, (name, *_rest) in enumerate(SLOTS):
        p = predict(model, C, ND, META, M, va, dev, args.batch, args.k_eval, s)
        preds[name] = p
        a = per_label_auc(yv, p)
        rows[name] = {"per_label": a, "macro": float(np.nanmean(a)),
                      "availability": float(avail[s])}
        log(f"  drop {name:16s} macro {np.nanmean(a):.4f} "
            f"({np.nanmean(a) - np.nanmean(base):+.4f})  present in {avail[s]:.1%}")

    np.savez_compressed(args.run / f"slot_drop_preds_fold{args.fold}.npz",
                        y=yv, uids=np.array([uids[i] for i in va]), **preds)
    out = args.out or (args.run / f"slot_drop_perlabel_fold{args.fold}.json")
    json.dump({"fold": args.fold, "run": str(args.run), "n_holdout": int(len(va)),
               "targets": list(TARGETS), "baseline_per_label": base,
               "baseline_macro": float(np.nanmean(base)), "drops": rows},
              open(out, "w"), indent=1)
    log(f"wrote {out}")

    # Report: per-label delta matrix. The question is whether the columns differ in SHAPE,
    # not in magnitude — proportional degradation everywhere means one shared representation
    # is enough and routing has nothing to route.
    print(f"\n{'label':20s} {'base':>7s} " + " ".join(f"{n[:11]:>11s}" for n in rows))
    for j, t in enumerate(TARGETS):
        cells = " ".join(f"{rows[n]['per_label'][j] - base[j]:+11.4f}" for n in rows)
        print(f"{t:20s} {base[j]:7.4f} {cells}")
    print(f"{'MACRO':20s} {np.nanmean(base):7.4f} " +
          " ".join(f"{rows[n]['macro'] - np.nanmean(base):+11.4f}" for n in rows))


if __name__ == "__main__":
    main()
