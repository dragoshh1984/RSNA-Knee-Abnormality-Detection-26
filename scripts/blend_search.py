"""Exhaustive blend search under the SIZE-CORRECTED offset rule.

Why this exists. Until 2026-09-22 the rule was `LB ~= local + sum(w_i * offset_i) - 0.0059`, with a
constant bias. Measuring `phascogale`'s offset solo (+0.0711, submission 56456903) let every scored
blend be checked against fully-measured members, and the bias turned out to scale with the number
of blended SYSTEMS: **+0.0059 on four 2-system blends, +0.0092 on the one 3-system blend**. The
likely mechanism is degrees of freedom -- blend weights are FITTED on local data, so three systems
fit two free weights where two fit one, and part of the extra local gain is noise that does not
exist on the hidden test.

That has a sharp consequence worth searching over: **a 3-system blend must beat the best 2-system
blend by more than 0.0033 LOCALLY just to break even.** The shipped tri-blend gained exactly 0.0045
(0.8834 vs 0.8789) and scored an exact tie -- which this now explains arithmetically rather than as
"adding members stopped working".

So the question is no longer "what is the best local blend" but "what is the best blend AFTER the
size penalty". This enumerates every combination of the systems whose offsets are MEASURED SOLO,
fits weights on the local OOF, and ranks by predicted LB.

Members are restricted to solo-measured systems on purpose: giving weight to an unmeasured member
is what cost submission 56431363 thirty-four thousandths.

  uv run python scripts/blend_search.py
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

from offset_predict import SOLO, rule_bias  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]


def load(run: str):
    d = pd.read_csv(PROJECT / "models" / run / "oof.csv").sort_values("StudyInstanceUID")
    d = d.reset_index(drop=True)
    R = np.zeros((len(d), len(TARGETS)))
    for f in d["fold"].unique():                       # rank per fold: the standing pooling rule
        m = (d["fold"] == f).to_numpy()
        R[m] = d.loc[m, PRED].rank(pct=True).to_numpy()
    return d, R


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--systems", nargs="+", default=sorted(SOLO))
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--best", type=float, default=0.946)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    avail, data = [], {}
    for name in args.systems:
        if not (PROJECT / "models" / name / "oof.csv").is_file():
            print(f"  skip {name}: no oof.csv on disk")
            continue
        avail.append(name)
        data[name] = load(name)
    base = data[avail[0]][0]
    for n in avail[1:]:
        if not base["StudyInstanceUID"].equals(data[n][0]["StudyInstanceUID"]):
            raise SystemExit(f"{n} covers different studies than {avail[0]}")
    y = base[TRUE].to_numpy().astype(int)
    print(f"systems with a MEASURED solo offset: {len(avail)}")
    for n in avail:
        ref, lb, oof = SOLO[n]
        print(f"  {n:<22} offset {lb - oof:+.4f}  (solo {ref}: LB {lb:.3f}, OOF {oof:.4f})")

    steps = int(round(1.0 / args.step))
    results = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(avail, k):
            offs = np.array([SOLO[c][1] - SOLO[c][2] for c in combo])
            Rs = [data[c][1] for c in combo]
            bias = rule_bias(k)
            best = None
            for parts in itertools.product(range(steps + 1), repeat=k - 1):
                if sum(parts) > steps:
                    continue
                w = np.array([*parts, steps - sum(parts)], float) / steps
                loc = macro_auc(y, sum(wi * Ri for wi, Ri in zip(w, Rs)))
                lb = loc + float(w @ offs) - bias
                if best is None or lb > best[2]:
                    best = (w, loc, lb)
            results.append((combo, *best, bias))

    results.sort(key=lambda r: -r[3])
    print(f"\n{'systems':<52} {'weights':<18} {'local':>7} {'bias':>7} {'pred LB':>8} {'vs best':>8}")
    for combo, w, loc, lb, bias in results[:args.top]:
        names = "+".join(c.replace("-cv5", "") for c in combo)
        ws = "/".join(f"{x:.1f}" for x in w)
        print(f"{names:<52} {ws:<18} {loc:>7.4f} {bias:>7.4f} {lb:>8.4f} {lb - args.best:>+8.4f}")

    print(f"\nRead this as a RANKING, not as forecasts: the 3-system bias rests on one observation,")
    print(f"and the LB itself only resolves differences of about 0.006, so anything within that of")
    print(f"our current {args.best:.3f} is a predicted tie.")


if __name__ == "__main__":
    main()
