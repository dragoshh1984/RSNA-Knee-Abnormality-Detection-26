"""Rank-mean blending and decorrelation analysis over run OOF files.

Each run directory must contain an ``oof.csv`` with the run-directory contract's schema:
``StudyInstanceUID, fold, pred__<target> x12, true__<target> x12``.

Two things this script does that an ad-hoc pandas snippet gets wrong:

1. **Rank-normalises within each fold before pooling.** Fold models have different score
   scales and AUC reads order, so pooling raw scores across folds mixes five different
   calibrations. Measured on the baseline: 0.8421 pooled after per-fold ranking vs 0.8378
   pooled raw.
2. **Ranks per (fold, label)**, not per fold globally — the 12 targets have very different
   prevalences and score distributions, and a single rank over all of them would let the
   high-prevalence labels dominate the blend.

Reports macro ROC AUC overall / hard / typical (``cache/hard_cohort_ids.json``), the
pairwise Spearman matrix between systems (a member earns its place by decorrelation, not
by its own score), and optionally an exhaustive all-subsets search so a reported blend can
be checked against the possibility that it is a selection artifact.

Usage:
  uv run python scripts/blend_oof.py --runs models/cv5-12sl-60ep models/v2-dino-frozen6
  uv run python scripts/blend_oof.py --runs models/a models/b --all-subsets
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
PRED = "pred__"
TRUE = "true__"


def load_oof(run: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(run / "oof.csv")
    targets = [c[len(PRED):] for c in df.columns if c.startswith(PRED)]
    missing = [t for t in targets if TRUE + t not in df.columns]
    if missing:
        raise ValueError(f"{run}: pred columns without matching true columns: {missing}")
    return df.set_index("StudyInstanceUID"), targets


def rank_within_fold(df: pd.DataFrame, targets: list[str]) -> np.ndarray:
    """-> (n_study, n_target) in [0, 1], ranked per (fold, label)."""
    out = np.zeros((len(df), len(targets)), np.float64)
    fold = df["fold"].to_numpy()
    for j, t in enumerate(targets):
        v = df[PRED + t].to_numpy()
        for f in np.unique(fold):
            m = fold == f
            # average ties, then scale to [0, 1] so folds of different size contribute
            # comparably to the pooled ranking.
            out[m, j] = (rankdata(v[m]) - 1) / max(m.sum() - 1, 1)
    return out


def macro_auc(y: np.ndarray, p: np.ndarray, targets: list[str]) -> tuple[float, dict]:
    per = {}
    for j, t in enumerate(targets):
        col = y[:, j]
        if col.min() == col.max():          # a cohort can be single-class for rare labels
            continue
        per[t] = float(roc_auc_score(col, p[:, j]))
    if not per:
        return float("nan"), per
    return float(np.mean(list(per.values()))), per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--hard", type=Path, default=ROOT / "cache" / "hard_cohort_ids.json")
    ap.add_argument("--all-subsets", action="store_true",
                    help="score every non-empty subset; guards against selection artifacts")
    ap.add_argument("--out", type=Path, default=None, help="write blended OOF here")
    args = ap.parse_args()

    frames, targets_ref, names = [], None, []
    for run in args.runs:
        df, targets = load_oof(run)
        if targets_ref is None:
            targets_ref = targets
        elif targets != targets_ref:
            raise ValueError(f"{run}: target columns differ from {names[0]}")
        frames.append(df)
        names.append(run.name)

    # Align on the intersection of study UIDs, in one fixed order.
    uids = frames[0].index
    for df in frames[1:]:
        uids = uids.intersection(df.index)
    uids = pd.Index(sorted(uids))
    if len(uids) != len(frames[0]):
        print(f"note: intersecting to {len(uids)} studies "
              f"(inputs had {[len(f) for f in frames]})")
    frames = [df.loc[uids] for df in frames]

    fold = frames[0]["fold"].to_numpy()
    for name, df in zip(names, frames):
        if not np.array_equal(df["fold"].to_numpy(), fold):
            raise ValueError(f"{name}: fold assignment differs — runs use different splits")

    y = frames[0][[TRUE + t for t in targets_ref]].to_numpy()
    for name, df in zip(names, frames):
        if not np.array_equal(df[[TRUE + t for t in targets_ref]].to_numpy(), y):
            raise ValueError(f"{name}: truth columns differ from {names[0]}")

    ranked = [rank_within_fold(df, targets_ref) for df in frames]

    hard_ids = set(json.loads(args.hard.read_text())["ids"]) if args.hard.exists() else set()
    is_hard = np.array([u in hard_ids for u in uids])

    def report(p: np.ndarray) -> tuple[float, float, float]:
        overall, _ = macro_auc(y, p, targets_ref)
        hard = macro_auc(y[is_hard], p[is_hard], targets_ref)[0] if is_hard.any() else float("nan")
        typ = macro_auc(y[~is_hard], p[~is_hard], targets_ref)[0] if (~is_hard).any() else float("nan")
        return overall, hard, typ

    print(f"\nstudies {len(uids)} · targets {len(targets_ref)} · "
          f"hard cohort {int(is_hard.sum())}\n")
    print(f"{'system':<34} {'overall':>8} {'hard':>8} {'typical':>8}")
    singles = {}
    for name, p in zip(names, ranked):
        o, h, t = report(p)
        singles[name] = o
        print(f"{name:<34} {o:8.4f} {h:8.4f} {t:8.4f}")

    blend = np.mean(ranked, axis=0)
    o, h, t = report(blend)
    print(f"{'BLEND (' + str(len(names)) + ' systems)':<34} {o:8.4f} {h:8.4f} {t:8.4f}")
    best_single = max(singles.values())
    print(f"\nblend vs best single ({max(singles, key=singles.get)}): "
          f"{o - best_single:+.4f}")

    if len(names) > 1:
        print("\npairwise Spearman (mean over the 12 labels) — lower is worth more:")
        print(f"{'':<34}" + "".join(f"{n[:11]:>13}" for n in names))
        for i, ni in enumerate(names):
            row = ""
            for j in range(len(names)):
                rho = np.mean([spearmanr(ranked[i][:, k], ranked[j][:, k]).statistic
                               for k in range(len(targets_ref))])
                row += f"{rho:13.3f}"
            print(f"{ni:<34}{row}")

    if args.all_subsets and len(names) > 1:
        print("\nall non-empty subsets, best 10:")
        rows = []
        for r in range(1, len(names) + 1):
            for combo in itertools.combinations(range(len(names)), r):
                sc = report(np.mean([ranked[i] for i in combo], axis=0))[0]
                rows.append((sc, "+".join(names[i] for i in combo)))
        for sc, label in sorted(rows, reverse=True)[:10]:
            print(f"  {sc:.4f}  {label}")
        print(f"\n  full-set blend ranks "
              f"{1 + sum(1 for sc, _ in rows if sc > o)} of {len(rows)} subsets")

    if args.out:
        out = pd.DataFrame(blend, index=uids, columns=[PRED + t for t in targets_ref])
        out.insert(0, "fold", fold)
        for j, tgt in enumerate(targets_ref):
            out[TRUE + tgt] = y[:, j]
        out.index.name = "StudyInstanceUID"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
