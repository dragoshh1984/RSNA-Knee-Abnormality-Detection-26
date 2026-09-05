"""Judge variant arms against a reference, by the rule agreed in docs/VARIANTS_round1.md.

Comparisons are **paired per fold**. Fold difficulty dominates the raw spread here — the
reference's own folds run 0.8325 to 0.8596, sd 0.0093, against a ~0.002 seed noise floor — and
that difficulty is identical for both arms, so it cancels when the same fold is differenced.
Comparing means instead would drown a real 0.005 effect in variance that pairing removes.

An arm counts as a win when BOTH hold:
  1. mean paired delta > 0.004  (~2x the measured same-seed run-to-run noise), and
  2. the sign holds on >= 4 of 5 folds.

Reported alongside, never as the gate:
  * **Nadeau-Bengio corrected paired t.** The ordinary paired t assumes independent folds. CV
    folds share training data (here each pair of folds shares ~60% of it), so the naive
    variance is too small and the naive t is anti-conservative. The correction inflates the
    variance by (1/k + n_test/n_train).
  * **Wilcoxon signed-rank**, which with 5 pairs cannot go below p=0.0625 two-sided even when
    every fold agrees — it is printed for completeness and must not be read as a gate.

Usage:
  uv run python scripts/compare_variants.py --base models/cv5-12sl-60ep \
      models/v1a-extent-12sl-band0595 models/v3-erase025-12sl ...
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
from scipy import stats

DELTA_FLOOR = 0.004
SIGN_MIN = 4


def nadeau_bengio_t(deltas, n_train, n_test):
    """Paired t with the variance correction for overlapping CV training sets.

    Nadeau & Bengio (2003): the naive paired t treats k fold results as independent, but the
    training sets overlap heavily, so its variance is underestimated and it declares
    significance far too often. The corrected statistic scales the variance by
    (1/k + n_test/n_train).
    """
    d = np.asarray(deltas, float)
    k = len(d)
    if k < 2:
        return float("nan"), float("nan")
    var = d.var(ddof=1)
    if var <= 0:
        return float("inf") * np.sign(d.mean()), 0.0
    corrected_se = np.sqrt(var * (1.0 / k + n_test / n_train))
    t = d.mean() / corrected_se
    p = 2 * (1 - stats.t.cdf(abs(t), df=k - 1))
    return float(t), float(p)


def load(run_dir):
    s = json.loads((Path(run_dir) / "scores.json").read_text())
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--base", type=Path, required=True)
    args = ap.parse_args()

    base = load(args.base)
    bf = base["cv_per_fold"]
    print(f"reference: {args.base.name}  CV {base['cv_overall']:.4f} ± {base['cv_sd']:.4f}  "
          f"hard {base['hard']:.4f}")
    print(f"gate: mean paired delta > {DELTA_FLOOR} AND sign holds on >= {SIGN_MIN}/5 folds\n")

    hdr = (f"{'arm':<34}{'CV':>8}{'Δ mean':>9}{'signs':>7}{'NB t':>7}{'NB p':>8}"
           f"{'hard Δ':>9}{'verdict':>12}")
    print(hdr); print("-" * len(hdr))

    for run in args.runs:
        try:
            s = load(run)
        except FileNotFoundError:
            print(f"{run.name:<34}  (not finished)")
            continue
        folds = sorted(set(bf) & set(s["cv_per_fold"]))
        d = np.array([s["cv_per_fold"][f] - bf[f] for f in folds])
        n_pos = int((d > 0).sum())
        signs = max(n_pos, len(d) - n_pos)
        # fold sizes: ~881 held out of 4407, so ~3526 train
        t, p = nadeau_bengio_t(d, n_train=3526, n_test=881)
        win = d.mean() > DELTA_FLOOR and n_pos >= SIGN_MIN
        lose = -d.mean() > DELTA_FLOOR and (len(d) - n_pos) >= SIGN_MIN
        verdict = "WIN" if win else ("WORSE" if lose else "inconclusive")
        print(f"{run.name:<34}{s['cv_overall']:>8.4f}{d.mean():>+9.4f}"
              f"{f'{n_pos}/{len(d)}':>7}{t:>7.2f}{p:>8.3f}"
              f"{s['hard'] - base['hard']:>+9.4f}{verdict:>12}")
        print(f"{'':<34}per-fold Δ: " + "  ".join(f"{f}:{x:+.4f}" for f, x in zip(folds, d)))
        if s.get("best_epochs") and max(s["best_epochs"].values()) >= 58:
            print(f"{'':<34}⚠ horizon-limited (a fold peaked at ≥58) — not judgeable yet")
        try:
            w = stats.wilcoxon(d).pvalue
            print(f"{'':<34}(wilcoxon p={w:.4f}; floor is 0.0625 at n=5, not a gate)")
        except ValueError:
            pass
        print()


if __name__ == "__main__":
    main()
