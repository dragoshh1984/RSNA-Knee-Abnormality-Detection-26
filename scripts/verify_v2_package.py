"""Prove the packaged v2 weights reproduce the scores they were selected on.

CLAUDE.md's deployment rule is to score locally *exactly* as submitted. A checkpoint that
loads cleanly can still be scored through a path that differs from training in ways no
exception reveals — a different metadata normalisation, a different triplet sampler, autocast
where fp32 was used. Each of those changes the numbers while every shape still agrees.

So this rebuilds each fold model **from the packaged artifacts only** (the copied `.pt`, the
manifest's config, and the manifest's FROZEN metadata statistics) and re-scores it on its own
holdout fold. Agreement to ~1e-4 means the packaged path is the scored path.

Usage:
  uv run python scripts/verify_v2_package.py [--folds 0] [--limit 300]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dualstage import cache_memmap, infer_v2
from dualstage.data import ensure_root, load_targets

PROJECT = Path(__file__).parent.parent


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "weights_v2")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N holdout studies (smoke mode)")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    man = infer_v2.load_manifest(args.pkg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    meta_raw = np.load(args.cache / "slot_meta.npy")
    # The packaged, frozen statistics — NOT statistics of whatever subset is being scored.
    META = infer_v2.apply_meta(meta_raw, M, man["meta_stats"])

    folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    fold_of = np.array([fmap[u] for u in uids])

    train_df = pd.read_csv(ensure_root() / "train.csv")
    Y, _, _ = load_targets(train_df, list(uids))
    yb = (Y > 0.5).astype(int)

    print(f"device {dev} · {len(uids)} studies · "
          f"k_eval {man['members'][0]['config']['k_eval']} · no TTA\n")
    print(f"{'fold':>4} {'recorded':>9} {'repackaged':>11} {'delta':>9} {'n':>6} {'s':>6}")
    deltas = []
    for k in [int(x) for x in args.folds.split(",")]:
        m = next(mm for mm in man["members"] if mm["fold"] == k)
        idx = np.flatnonzero(fold_of == k)
        if args.limit:
            idx = idx[:args.limit]

        t0 = time.time()
        model = infer_v2.build_member(args.pkg / m["file"], m["config"], dev)
        p = infer_v2.predict_member(model, C, ND, META, M, idx, dev,
                                    k_eval=int(m["config"]["k_eval"]), batch=args.batch)
        infer_v2.release(model, dev)

        got = macro_auc(yb[idx], p)
        rec = m["holdout"]
        deltas.append(got - rec)
        print(f"{k:>4} {rec:9.4f} {got:11.4f} {got - rec:+9.4f} "
              f"{len(idx):>6} {time.time() - t0:6.0f}")

    worst = max(abs(d) for d in deltas)
    print(f"\nlargest |delta| {worst:.5f}")
    if args.limit:
        print("NOTE: --limit was set, so these are subsets and the recorded scores are not "
              "the right comparison. Run without --limit for the real check.")
    elif worst > 1e-3:
        raise SystemExit("FAIL: the packaged path does not reproduce the recorded scores "
                         f"(worst {worst:.5f}) — do not submit this package")
    else:
        print("PASS: the packaged path reproduces the scores these weights were selected on.")


if __name__ == "__main__":
    main()
