"""Seed-averaging probe: how much does a second seed of the SAME system buy?

`NEXT_STEPS_after_0912.md` item 2. Seed averaging is pure within-family variance reduction —
the one blending mechanism with a perfect LB transfer record here, against 0/6 for diversity
blending. Its pre-registered falsifier: **if the two seeds' blend gains < 0.002 over the better
solo, seed variance is already below the noise floor and the direction closes.**

This runs on whatever folds BOTH systems have finished, so the falsifier can be read hours before
a 5-fold run completes, rather than after. It reads only saved `preds_val.csv`, so it costs no GPU
and cannot disturb a running lane.

Why it is a different question from `lq_blend_probe`: there the members are different systems and
the interesting number is their decorrelation. Here they are the same system at two seeds, so the
correlation is expected to be high (two seeds of the same model measured 0.950 elsewhere in this
project) and the gain comes from averaging independent optimisation noise, not from diversity.

  uv run python scripts/seed_blend_probe.py \
      --a models/bharal-cls-ema-cv5 --b-glob 'models/bharal-seed777-f*'
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import glob as _glob  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]


def _read(p: Path) -> pd.DataFrame | None:
    """Held-out predictions for one run directory, or None if it has not written any yet.

    Falls back to `oof.csv`, which carries the same `pred__` / `true__` / `fold` columns. Some
    single-fold runs finish cleanly and write `oof.csv` and `scores_folds.json` but no
    `preds_val.csv` (observed on `bharal-seed777-f1`, early-stopped at epoch 27 under `--resume`),
    and refusing to read those would silently drop a finished fold from the comparison.
    """
    f = next((q for q in (p / "preds_val.csv", p / "oof.csv") if q.exists()), None)
    if f is None:
        return None
    d = pd.read_csv(f)
    missing = [c for c in PRED + TRUE + ["fold"] if c not in d.columns]
    if missing:
        raise SystemExit(f"{f} is missing columns: {missing[:4]}")
    return d


def collect(spec: str) -> dict[int, pd.DataFrame]:
    """Map fold -> held-out rows, from one merged run dir or a glob of per-fold run dirs."""
    paths = [Path(x) for x in sorted(_glob.glob(spec))] if any(c in spec for c in "*?[") \
        else [Path(spec)]
    out: dict[int, pd.DataFrame] = {}
    for p in paths:
        d = _read(p)
        if d is None:
            continue
        for f, g in d.groupby("fold"):
            f = int(f)
            if f in out:
                raise SystemExit(f"fold {f} supplied twice (second time by {p})")
            out[f] = g.sort_values("StudyInstanceUID").reset_index(drop=True)
    return out


def ranked(g: pd.DataFrame) -> np.ndarray:
    """Per-label percentile rank within the fold — the project's standing pooling rule."""
    return g[PRED].rank(pct=True).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="run dir (merged) or glob for seed A")
    ap.add_argument("--b-glob", required=True, help="run dir (merged) or glob for seed B")
    ap.add_argument("--gate", type=float, default=0.002,
                    help="pre-registered falsifier: a mean gain below this closes the direction")
    args = ap.parse_args()

    A, B = collect(args.a), collect(args.b_glob)
    folds = sorted(set(A) & set(B))
    if not folds:
        raise SystemExit(f"no fold is finished in both: A has {sorted(A)}, B has {sorted(B)}")
    print(f"A = {args.a}   folds {sorted(A)}")
    print(f"B = {args.b_glob}   folds {sorted(B)}")
    print(f"comparing on the {len(folds)} fold(s) both have finished: {folds}\n")

    ws = np.round(np.arange(0.0, 1.01, 0.1), 2)
    rows, per_fold_best = [], {}
    for f in folds:
        a, b = A[f], B[f]
        if not a["StudyInstanceUID"].equals(b["StudyInstanceUID"]):
            raise SystemExit(f"fold {f}: the two runs cover different studies — not comparable")
        y = a[TRUE].to_numpy().astype(int)
        if not np.array_equal(y, b[TRUE].to_numpy().astype(int)):
            raise SystemExit(f"fold {f}: the two runs were scored against different targets")
        Ra, Rb = ranked(a), ranked(b)
        sa, sb = macro_auc(y, Ra), macro_auc(y, Rb)
        curve = {float(w): macro_auc(y, (1 - w) * Ra + w * Rb) for w in ws}
        # residual correlation: how much independent error is left after each member's own
        # signal is removed. High is EXPECTED here — same system, different seed.
        ra, rb = Ra - Ra.mean(0), Rb - Rb.mean(0)
        corr = float(np.corrcoef(ra.ravel(), rb.ravel())[0, 1])
        best_w = max(curve, key=curve.get)
        rows.append((f, sa, sb, curve[0.5], curve[best_w], best_w, corr))
        per_fold_best[f] = curve[0.5] - max(sa, sb)

    print(f"{'fold':>5} {'seed A':>8} {'seed B':>8} {'50/50':>8} {'best w':>8} {'w*':>5} "
          f"{'d(50/50)':>9} {'corr':>6}")
    for f, sa, sb, m, bw, w, c in rows:
        print(f"{f:>5} {sa:>8.4f} {sb:>8.4f} {m:>8.4f} {bw:>8.4f} {w:>5.1f} "
              f"{m - max(sa, sb):>+9.4f} {c:>6.3f}")

    n = len(rows)
    mA = float(np.mean([r[1] for r in rows])); mB = float(np.mean([r[2] for r in rows]))
    mM = float(np.mean([r[3] for r in rows])); mC = float(np.mean([r[6] for r in rows]))
    gain = mM - max(mA, mB)
    won = sum(1 for f in folds if per_fold_best[f] > 0)
    print(f"\n{'mean':>5} {mA:>8.4f} {mB:>8.4f} {mM:>8.4f} {'':>8} {'':>5} {gain:>+9.4f} {mC:>6.3f}")
    print(f"\n50/50 blend gains {gain:+.4f} over the better solo, on {won}/{n} fold(s); "
          f"mean residual correlation {mC:.3f}")
    if n < 3:
        print(f"NOT A RESULT YET — {n} fold(s). The project standard is >= 3 folds with the "
              f"spread reported; fold 1 additionally reads ~40% hot and must be discounted.")
    print(f"pre-registered falsifier: mean gain < {args.gate:.3f} closes seed averaging. "
          f"This reads {'ABOVE' if gain >= args.gate else 'BELOW'} it"
          + ("" if n >= 3 else ", but on too few folds to act on."))


if __name__ == "__main__":
    main()
