"""Read the `huemul` data-fraction curve — with the reading PRE-REGISTERED before the data exists.

Written 2026-09-23 while `huemul` was still queued, deliberately. This session produced five
corrections, every one from reading an encouraging number the most favourable way after seeing it.
The decision this curve informs is a ~60 GPU-h commitment to full-data members, so the rule for
reading it is fixed here, in advance.

THE QUESTION. Every member we ship trains on 80% of studies (4 of 5 folds). A full-data member
trains on 100% but has NO holdout, so it cannot be screened — the +0.017 attributed to it
(56174562 fold x1 0.918 -> 56177732 full-data x1 0.935) was never a clean measurement. This curve
measures the score-vs-data slope on points that DO have a holdout, and extrapolates.

THE PRE-REGISTERED DECISION RULE, fixed before any point was observed:

  Fit  auc(n) = a - b * n**(-c)   (standard power-law learning curve, c > 0) on the four points
  0.2 / 0.4 / 0.6 / 1.0, where n is the number of TRAINING studies and 1.0 = 3526 = the 80% a fold
  member sees. Then predict auc(4407), the full-data point.

  * predicted gain >= +0.010  -> the 60 GPU-h bet is justified; the +0.017 has local support.
  * predicted gain 0.004-0.010 -> marginal. Worth it ONLY if the fit is good (R^2 >= 0.95) AND the
    top of the curve is confirmed on the bharal arm, which peaks far earlier and may differ.
  * predicted gain < +0.004   -> DO NOT SPEND THE 60 GPU-h. The extra 20% is not where the gain is,
    whatever the two old submissions appeared to show, and the +0.017 must then be explained by
    something else about those runs.

  A fit with R^2 < 0.9 means the four points do not lie on a learning curve at all; report that and
  extrapolate nothing.

Extrapolating one fifth beyond the largest observed point is already a stretch; this script prints
the extrapolation distance so that is not forgotten when the number is quoted.

  uv run python scripts/datafrac_curve.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

N_TRAIN_FULL_FOLD = 3526      # fold 0's training set = 80% of 4407
N_ALL = 4407                  # what a full-data member sees


def law(n, a, b, c):
    return a - b * np.power(n, -c)


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--anchor", type=float, default=0.8649,
                    help="the train-frac 1.0 point: wmil-mlp-cv5 fold 0, identical config")
    args = ap.parse_args()

    pts = [(1.0, args.anchor, "wmil-mlp-cv5 f0 (anchor)")]
    for tag, frac in (("020", 0.2), ("040", 0.4), ("060", 0.6)):
        f = PROJECT / "models" / f"huemul-{tag}-f0" / "scores_folds.json"
        if not f.is_file():
            print(f"  huemul-{tag} not finished yet")
            continue
        auc = json.loads(f.read_text())["per_fold_detail"][0]["best_holdout"]
        pts.append((frac, auc, f"huemul-{tag}"))
    pts.sort()

    print(f"{'frac':>6} {'n_train':>8} {'% of 4407':>10} {'holdout AUC':>12}   source")
    for frac, auc, src in pts:
        n = int(round(N_TRAIN_FULL_FOLD * frac))
        print(f"{frac:>6.2f} {n:>8} {n / N_ALL:>9.0%} {auc:>12.4f}   {src}")

    if len(pts) < 4:
        print(f"\nonly {len(pts)} of 4 points — the pre-registered rule needs all four. Not fitting.")
        return

    n = np.array([N_TRAIN_FULL_FOLD * f for f, _, _ in pts], float)
    y = np.array([a for _, a, _ in pts], float)
    try:
        popt, _ = curve_fit(law, n, y, p0=[0.90, 1.0, 0.3], maxfev=20000)
    except Exception as exc:
        print(f"\nfit failed: {exc}. Extrapolate nothing.")
        return
    yhat = law(n, *popt)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    full = float(law(N_ALL, *popt))
    gain = full - args.anchor

    print(f"\nfit  auc(n) = {popt[0]:.4f} - {popt[1]:.4g} * n^-{popt[2]:.4f}   R^2 = {r2:.4f}")
    print(f"predicted at n={N_ALL} (full data): {full:.4f}   gain over the 80% anchor: {gain:+.4f}")
    print(f"extrapolation distance: {N_ALL / n.max():.2f}x beyond the largest observed point")

    print("\nPRE-REGISTERED VERDICT:")
    if r2 < 0.90:
        print(f"  R^2 {r2:.3f} < 0.90 — the points do not lie on a learning curve. Extrapolate")
        print("  nothing; the sweep has not answered the question.")
    elif gain >= 0.010:
        print(f"  gain {gain:+.4f} >= +0.010 — the 60 GPU-h full-data bet IS justified.")
    elif gain >= 0.004:
        print(f"  gain {gain:+.4f} is MARGINAL (0.004-0.010). Justified only if R^2 >= 0.95 "
              f"({'met' if r2 >= 0.95 else 'NOT met'}) and the top of the curve is confirmed on the")
        print("  bharal arm, which peaks far earlier and may have a different slope.")
    else:
        print(f"  gain {gain:+.4f} < +0.004 — DO NOT spend the 60 GPU-h. The extra 20% is not where")
        print("  the gain is, and the +0.017 between 56174562 and 56177732 must be explained by")
        print("  something else about those two runs.")


if __name__ == "__main__":
    main()
