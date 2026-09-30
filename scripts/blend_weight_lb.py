"""Fit blend weights to maximise the PREDICTED LB, not the local OOF.

Every blend this project has shipped chose its weights by maximising the local fold-honest OOF.
That is the wrong objective, and 2026-09-22 made it measurable: three consecutive blends scored
**0.946** while their local scores climbed 0.8789 -> 0.8813 -> 0.8834, with the implied offset
falling -0.0045 in lockstep and absorbing the gain exactly.

The reason is in the offsets. They differ per member:

    wmil-mlp-cv5      OOF 0.8617   LB 0.938   offset +0.0763   <- WEAKEST locally, BEST offset
    bharal-cls-cv5    OOF 0.8688   LB 0.939   offset +0.0702
    phascogale-cv5    OOF 0.8699   LB  n/a    offset ~+0.0592  <- back-solved, never solo

So maximising local score systematically **underweights the member whose local score understates
its LB contribution**. The shipped three-way put `wmil` at 0.20 and `phascogale` at 0.40 — exactly
backwards from what the offsets imply.

This script sweeps the simplex and reports both optima side by side:

    local(w)                       what we have always maximised
    LB_hat(w) = local(w) + sum_i w_i*offset_i - bias    what actually gets scored

`bias` is the rule's measured overprediction (+0.0059 on fully-measured blends).

**This is a reweighting, not a new member.** It costs no GPU and no training. It cannot be
validated locally by construction — the whole point is that the local metric disagrees — so it is
a submission-slot decision, and the honest statement of its risk is that `phascogale`'s offset is
back-solved rather than measured, and the back-solve is worth +-0.005.

  uv run python scripts/blend_weight_lb.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import itertools  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]

# offset = LB(solo) - OOF(solo). phascogale is BACK-SOLVED from 56443375, not measured.
OFFSET = {
    "bharal-cls-cv5": 0.0702,
    "wmil-mlp-cv5":   0.0763,
    "phascogale-cv5": 0.0592,
}
BIAS = 0.0059           # the rule's measured overprediction on fully-measured blends


def load(run: str) -> tuple[pd.DataFrame, np.ndarray]:
    d = pd.read_csv(PROJECT / "models" / run / "oof.csv").sort_values("StudyInstanceUID")
    d = d.reset_index(drop=True)
    R = np.zeros((len(d), len(TARGETS)))
    for f in d["fold"].unique():                      # rank per fold: the standing pooling rule
        m = (d["fold"] == f).to_numpy()
        R[m] = d.loc[m, PRED].rank(pct=True).to_numpy()
    return d, R


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--runs", nargs="+",
                    default=["bharal-cls-cv5", "phascogale-cv5", "wmil-mlp-cv5"])
    ap.add_argument("--step", type=float, default=0.05)
    args = ap.parse_args()

    frames, ranks = zip(*(load(r) for r in args.runs))
    base = frames[0]
    for r, f in zip(args.runs[1:], frames[1:]):
        if not base["StudyInstanceUID"].equals(f["StudyInstanceUID"]):
            raise SystemExit(f"{r} covers different studies than {args.runs[0]}")
    y = base[TRUE].to_numpy().astype(int)
    offs = np.array([OFFSET[r] for r in args.runs])

    n = len(args.runs)
    steps = int(round(1.0 / args.step))
    best_local, best_lb = None, None
    grid = []
    for combo in itertools.product(range(steps + 1), repeat=n - 1):
        if sum(combo) > steps:
            continue
        w = np.array([*combo, steps - sum(combo)], float) / steps
        R = sum(wi * Ri for wi, Ri in zip(w, ranks))
        loc = macro_auc(y, R)
        lb = loc + float(w @ offs) - BIAS
        grid.append((w, loc, lb))
        if best_local is None or loc > best_local[1]:
            best_local = (w, loc, lb)
        if best_lb is None or lb > best_lb[2]:
            best_lb = (w, loc, lb)

    names = " / ".join(args.runs)
    print(f"members: {names}")
    print(f"offsets: {' / '.join(f'{o:+.4f}' for o in offs)}   bias {BIAS:+.4f}\n")
    print(f"{'objective':<22} {'weights':<26} {'local':>8} {'LB_hat':>8}")
    for label, (w, loc, lb) in (("max local (shipped way)", best_local), ("max predicted LB", best_lb)):
        print(f"{label:<22} {'/'.join(f'{x:.2f}' for x in w):<26} {loc:>8.4f} {lb:>8.4f}")

    wl, ll, _ = best_local
    wb, lb_loc, lb_lb = best_lb
    print(f"\nre-weighting for LB costs {lb_loc - ll:+.4f} locally and buys "
          f"{lb_lb - best_local[2]:+.4f} predicted LB")
    if np.allclose(wl, wb):
        print("  the two optima COINCIDE — the offsets are too similar for reweighting to matter, "
              "and this lever is empty for these members.")
    else:
        print("  the two optima DIFFER. The local metric is choosing different weights from the "
              "one that gets scored, which is the reweighting lever.")
    print(f"\nshipped three-way was 0.40/0.40/0.20 (bharal/phascogale/wmil) -> LB 0.946")
    for w, loc, lb in grid:
        if np.allclose(w, [0.40, 0.40, 0.20]):
            print(f"  that point on this grid: local {loc:.4f}, LB_hat {lb:.4f} "
                  f"(actual 0.946, so LB_hat is off by {lb - 0.946:+.4f})")
    print("\nCAVEAT: phascogale's offset is BACK-SOLVED (+0.0592), not measured solo; the "
          "back-solve is worth +-0.005, which is the same size as the gain on offer here.")


if __name__ == "__main__":
    main()
