"""How small a gain can the public LB actually resolve?

Three consecutive submissions scored **exactly 0.946** while their local scores climbed +0.0045.
Two readings fit that:

  (a) the gains are real but do not transfer — the family's offset absorbs them; or
  (b) the gains transfer fine and the public LB **cannot see them**, because it is ~1300 studies
      and a macro-AUC on 1300 studies has sampling noise of its own.

These imply completely different strategies. Under (a) the next idea must change the offset; under
(b) the next idea must be BIG, and anything under the LB's own resolution is unmeasurable no matter
how real it is locally.

This script estimates the resolution. It bootstraps our own OOF predictions down to the public LB's
study count and reports the spread of macro AUC, plus the paired spread of the DIFFERENCE between
two systems — which is the quantity that actually matters, and is much tighter than the spread of
either score alone because the same studies are resampled for both.

What it can and cannot say. The hidden test has different labels (radiologist annotations, not our
derived ones) and possibly different prevalences, so this is the sampling noise of *a* macro AUC at
that sample size and these prevalences, not the LB's exact error bar. It bounds the order of
magnitude; it does not calibrate the LB.

  uv run python scripts/lb_resolution.py --a models/bharal-cls-cv5 --b models/wmil-mlp-cv5
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]


def load(run: Path) -> tuple[pd.DataFrame, np.ndarray]:
    d = pd.read_csv(run / "oof.csv").sort_values("StudyInstanceUID").reset_index(drop=True)
    R = np.zeros((len(d), len(TARGETS)))
    for f in d["fold"].unique():
        m = (d["fold"] == f).to_numpy()
        R[m] = d.loc[m, PRED].rank(pct=True).to_numpy()
    return d, R


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--n-test", type=int, default=1300, help="public LB study count (~1300)")
    ap.add_argument("--boots", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    da, Ra = load(args.a)
    db, Rb = load(args.b)
    if not da["StudyInstanceUID"].equals(db["StudyInstanceUID"]):
        raise SystemExit("the two runs cover different studies")
    y = da[TRUE].to_numpy().astype(int)
    n = len(y)
    print(f"A = {args.a.name}   B = {args.b.name}")
    print(f"full-OOF macro AUC: A {macro_auc(y, Ra):.4f}   B {macro_auc(y, Rb):.4f}   "
          f"(n={n})\n")
    print(f"bootstrapping {args.boots} resamples of {args.n_test} studies "
          f"(the public LB's size)...")

    rng = np.random.default_rng(args.seed)
    sa, sb, sd_ = [], [], []
    for _ in range(args.boots):
        i = rng.integers(0, n, args.n_test)
        ya = y[i]
        if any(len(np.unique(ya[:, j])) < 2 for j in range(ya.shape[1])):
            continue
        va, vb = macro_auc(ya, Ra[i]), macro_auc(ya, Rb[i])
        sa.append(va); sb.append(vb); sd_.append(va - vb)
    sa, sb, sd_ = np.array(sa), np.array(sb), np.array(sd_)

    print(f"\n{'quantity':<38} {'sd':>8} {'95% width':>11}")
    print(f"{'macro AUC of A alone':<38} {sa.std():>8.4f} {2*1.96*sa.std():>11.4f}")
    print(f"{'macro AUC of B alone':<38} {sb.std():>8.4f} {2*1.96*sb.std():>11.4f}")
    print(f"{'PAIRED difference A - B':<38} {sd_.std():>8.4f} {2*1.96*sd_.std():>11.4f}")

    res = 1.96 * sd_.std()
    print(f"\nThe paired difference is the one that matters: the same studies are resampled for "
          f"both systems,\nso the shared study-difficulty noise cancels and only the disagreement "
          f"between them survives.")
    print(f"\n1.96 sd of the paired difference at LB scale: **{res:.4f}**")

    print("""
HOW TO READ THIS -- and how NOT to.

The public test set is FIXED. Two of our submissions are scored on the SAME ~1300 studies, so the
difference between their public scores is DETERMINISTIC, not noisy: 0.946 vs 0.946 means those
systems rank those studies equally well, to within the 3-decimal rounding of +-0.0005. This number
is NOT an error bar on comparing two of our own submissions.

What it does bound is TRANSFER. A gain measured on one sample (our 4407-study OOF) realises on a
different fixed sample with a discrepancy of this order. So a real local +0.0045 could land
anywhere from roughly -0.001 to +0.010 on the hidden test, and where it lands is a property of
that one draw, not something more submissions of the same idea would average away.

So the three 0.946s do NOT prove the gains failed to transfer. They prove that on THIS test set
these three systems are indistinguishable. Both readings survive:
  (a) the offset absorbs the gains, or
  (b) the gains transferred but realised near zero on this particular draw.
Three in a row favours (a), but the three blends share most of their members, so they are not
three independent tests.

PRACTICAL CONSEQUENCE, which is the same either way: an idea worth ~+0.005 locally cannot be
distinguished from zero by a single submission. Spend slots on ideas big enough to clear
""" + f"~{res:.3f}" + """, or on measurements that reduce an UNKNOWN (a member's offset) rather
than chasing another increment.
""")
    print("CAVEAT: the hidden test has different labels and possibly different prevalences, so "
          "this bounds the order of magnitude, it does not calibrate the LB.\n\n")


if __name__ == "__main__":
    main()
