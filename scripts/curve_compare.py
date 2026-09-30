"""Compare two runs' per-epoch validation curves, against the epoch-to-epoch noise.

Written after reading a single-epoch delta as a result twice in one night. On this task the
holdout AUC moves ~0.010 between consecutive epochs of the SAME run, so a +0.003 or -0.004
single-epoch difference between two runs is noise, and quoting it as "ahead" or "behind" is
wrong even when the arithmetic is right.

What this reports instead:

  * **best-so-far** for each run at the matched epoch — the quantity the project actually ships,
    since the contract is "validate every epoch, ship the val-optimal checkpoint";
  * a **rolling-3 mean**, which is the smallest smoother that survives one bad epoch;
  * the **epoch-to-epoch noise** of each run, as the median |delta| between consecutive epochs,
    so every number above can be read against the scale of its own jitter.

A run that is behind on best-so-far by less than that noise is not behind. Judge at the peak:
the control reaches its fold-0 peak around epoch 33 of 60.

  uv run python scripts/curve_compare.py \
      --run models/aardwolf-f0 --control models/wmil-mlp-cv5 --fold 0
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


def curve(run: Path, fold: int) -> dict[int, float]:
    f = run / f"fold{fold}_curve.jsonl"
    if not f.exists():
        raise SystemExit(f"{f} does not exist — no curve for fold {fold} in {run}")
    out: dict[int, float] = {}
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("holdout") is not None:
            out[int(d["epoch"])] = float(d["holdout"])
    return out


def train_curve(run: Path, fold: int) -> dict[int, float]:
    """In-sample AUC per epoch. Required on every scored run by CLAUDE.md, because underfitting
    and noise are different diagnoses. Read alongside the holdout as a GAP, never optimised: the
    train-holdout gap is anti-correlated with the held-out score and is a diagnostic only.
    """
    out: dict[int, float] = {}
    for line in (run / f"fold{fold}_curve.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("train") is not None:
            out[int(d["epoch"])] = float(d["train"])
    return out


def noise(c: dict[int, float]) -> float:
    """Median |change| between consecutive epochs — this run's own jitter scale."""
    eps = sorted(c)
    d = [abs(c[b] - c[a]) for a, b in zip(eps, eps[1:])]
    return float(np.median(d)) if d else float("nan")


def rolling3(c: dict[int, float], e: int) -> float:
    vals = [c[k] for k in (e - 2, e - 1, e) if k in c]
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--control", required=True, type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tail", type=int, default=8, help="how many recent epochs to print")
    args = ap.parse_args()

    a, c = curve(args.run, args.fold), curve(args.control, args.fold)
    ta, tc = train_curve(args.run, args.fold), train_curve(args.control, args.fold)
    shared = sorted(set(a) & set(c))
    if not shared:
        raise SystemExit("the two curves share no epoch")
    na, nc = noise(a), noise(c)

    print(f"run     {args.run}  fold {args.fold}  ({len(a)} epochs)")
    print(f"control {args.control}  fold {args.fold}  ({len(c)} epochs)")
    print(f"epoch-to-epoch noise (median |delta|): run {na:.4f}, control {nc:.4f}\n")

    print(f"{'ep':>4} {'run':>8} {'ctl':>8} {'raw d':>8} | {'run r3':>8} {'ctl r3':>8} "
          f"{'r3 d':>8} | {'run bsf':>8} {'ctl bsf':>8} {'bsf d':>8} | "
          f"{'run gap':>8} {'ctl gap':>8}")
    for e in shared[-args.tail:]:
        ba = max(a[k] for k in a if k <= e)
        bc = max(c[k] for k in c if k <= e)
        ra, rc = rolling3(a, e), rolling3(c, e)
        ga = ta[e] - a[e] if e in ta else float("nan")
        gc = tc[e] - c[e] if e in tc else float("nan")
        print(f"{e:>4} {a[e]:>8.4f} {c[e]:>8.4f} {a[e] - c[e]:>+8.4f} | "
              f"{ra:>8.4f} {rc:>8.4f} {ra - rc:>+8.4f} | "
              f"{ba:>8.4f} {bc:>8.4f} {ba - bc:>+8.4f} | "
              f"{ga:>8.4f} {gc:>8.4f}")

    e = shared[-1]
    ba = max(a[k] for k in a if k <= e); bc = max(c[k] for k in c if k <= e)
    d = ba - bc
    scale = max(na, nc)
    print(f"\nat epoch {e} of the run's horizon: best-so-far {ba:.4f} vs {bc:.4f} = {d:+.4f}")
    print(f"that is {abs(d) / scale:.1f}x the epoch noise ({scale:.4f})")
    if abs(d) < scale:
        print("  WITHIN the noise — neither run is ahead. Judge at the peak, not here.")
    else:
        print(f"  {'AHEAD' if d > 0 else 'BEHIND'} by more than one epoch of jitter, but this is "
              f"still a running curve, not a result: the val-optimal checkpoint is what ships.")
    print(f"control's own peak: {max(c.values()):.4f} @ep{max(c, key=c.get)} "
          f"(of {max(c)} epochs recorded)")

    # Underfitting and noise are different diagnoses, so say which one this is. A run that is
    # behind on the holdout AND fitting the training set just as hard is generalising worse; a
    # run that is behind on both is simply learning more slowly.
    if e in ta and e in tc:
        ga, gc = ta[e] - a[e], tc[e] - c[e]
        print(f"train-holdout gap at epoch {e}: run {ga:.4f}, control {gc:.4f} "
              f"({ga - gc:+.4f})")
        if abs(ga - gc) < 0.01:
            print(f"  gaps match — the run is NOT overfitting differently. In-sample "
                  f"{ta[e]:.4f} vs {tc[e]:.4f}: it is fitting the training set "
                  f"{'less' if ta[e] < tc[e] else 'more'} hard too.")
        elif ga > gc:
            print("  the run overfits MORE than the control at this epoch.")
        else:
            print("  the run overfits LESS than the control — it may be underfitting.")


if __name__ == "__main__":
    main()
