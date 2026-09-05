"""Aggregate the per-fold TTA libraries into one verdict per trick, and pick a mix honestly.

Two things this does that the per-fold probe cannot:

**Sign consistency across folds.** A delta that is paired-significant on one fold can still be
a property of that fold. Every trick here reports its per-fold delta, the mean, and how many of
5 folds were positive — the project's standing bar is mean above the noise floor AND >=4/5.

**A mix chosen without selection bias.** The fold-1 greedy search reached +0.0052 by choosing
views that maximised the very studies it then reported on; that number is an upper bound, not
an estimate. Here the greedy runs **leave-one-fold-out**: views are selected on 4 folds and
scored on the 5th, rotating through all five. The mean of those five out-of-selection scores is
an honest estimate of what the mix would actually deliver, and the spread of the *selected
sets* shows whether the choice is even stable.

Usage:
  uv run python scripts/tta_aggregate.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from dualstage import cache_memmap
from dualstage.data import ensure_root, load_targets

PROJECT = Path(__file__).parent.parent
NOISE = 0.002          # measured seed noise floor for this project


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def rank_pct(p):
    return np.stack([(rankdata(p[:, j]) - 1) / max(len(p) - 1, 1)
                     for j in range(p.shape[1])], 1)


def agg(lib, names, how="rank"):
    ps = [lib[n] for n in names]
    if len(ps) == 1:
        return ps[0]
    if how == "rank":
        return np.mean([rank_pct(p) for p in ps], axis=0)
    return np.mean(ps, axis=0)


TRICKS = [
    ("1. k_eval 8", ["k8"], "prob"),
    ("1. k_eval 10", ["k10"], "prob"),
    ("1. k_eval 12", ["k12"], "prob"),
    ("1. k_eval 16", ["k16"], "prob"),
    ("2. slice-window x2", ["identity", "slice_win1"], "rank"),
    ("2. slice-window x3", ["identity", "slice_win1", "slice_win2"], "rank"),
    ("2. slice-window x4", ["identity", "slice_win1", "slice_win2", "slice_win3"], "rank"),
    ("3. slice-window x4 PROB", ["identity", "slice_win1", "slice_win2", "slice_win3"], "prob"),
    ("4. slice-win x3 no orig", ["slice_win1", "slice_win2", "slice_win3"], "rank"),
    ("5. gamma +/-", ["identity", "gamma0.80", "gamma1.25"], "rank"),
    ("5. contrast +/-", ["identity", "contrast0.85", "contrast1.15"], "rank"),
    ("6. blur + noise", ["identity", "blur", "noise"], "rank"),
    ("7. slot leave-one-out", ["identity"] + [f"noslot{s}" for s in range(6)], "rank"),
    ("8. affine rot +/-5", ["identity", "rot+5", "rot-5"], "rank"),
    ("8. affine shift", ["identity", "shift"], "rank"),
    ("9. zoom in/out", ["identity", "zoom_in", "zoom_out"], "rank"),
    ("8+9. shift+rot+zoom", ["identity", "shift", "rot+5", "rot-5", "zoom_in", "zoom_out"],
     "rank"),
    ("1+8. k10 + shift", ["k10", "shift"], "rank"),
    ("1+8+9. k10+shift+zoom", ["k10", "shift", "zoom_in", "zoom_out"], "rank"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, default=PROJECT / "models" / "tta-probe")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    args = ap.parse_args()

    uids, C, M = cache_memmap.load(args.cache)
    Y, W, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"), list(uids))
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    keep = set(np.where(W.sum(1) > 0)[0].tolist())

    libs, ys, have = {}, {}, []
    for k in range(5):
        p = args.probe / f"lib_fold{k}.npz"
        if not p.is_file():
            continue
        libs[k] = dict(np.load(p))
        va = np.array([i for i in np.where(folds == k)[0] if i in keep])
        ys[k] = (Y[va] > 0.5).astype(int)
        have.append(k)
    if len(have) < 2:
        raise SystemExit(f"only folds {have} have libraries; run tta_probe.py for the rest")
    print(f"folds with libraries: {have}\n")

    base = {k: macro_auc(ys[k], libs[k]["identity"]) for k in have}
    print(f"baseline (k_eval=6, no TTA) per fold: "
          + "  ".join(f"f{k} {base[k]:.4f}" for k in have)
          + f"  | mean {np.mean(list(base.values())):.4f}\n")

    rows = []
    for label, views, how in TRICKS:
        if any(v not in libs[have[0]] for v in views):
            continue
        d = {k: macro_auc(ys[k], agg(libs[k], views, how)) - base[k] for k in have}
        pos = sum(1 for k in have if d[k] > 0)
        rows.append((float(np.mean(list(d.values()))), d, pos, label, len(set(views)), how))

    print(f"{'trick':<26}" + "".join(f"{'f'+str(k):>9}" for k in have)
          + f"{'mean':>9}{'sd':>8}{'pos':>6}{'passes':>8}  verdict")
    for mean, d, pos, label, npass, how in sorted(rows, reverse=True):
        sd = float(np.std(list(d.values()), ddof=1)) if len(d) > 1 else 0.0
        ok = mean > NOISE and pos >= 4
        print(f"{label:<26}" + "".join(f"{d[k]:+9.4f}" for k in have)
              + f"{mean:+9.4f}{sd:8.4f}{pos:>4}/{len(have)}{npass:>8}  "
              + ("PASSES" if ok else "-"))

    # ---- honest mix: select on N-1 folds, score on the held-out one ------------------- #
    print(f"\nleave-one-fold-out greedy — views chosen on the other folds, scored on the "
          f"held-out one.\nThis is the number a mix would actually deliver; the single-fold "
          f"greedy was selection-biased.")
    outs, picks = [], []
    for held in have:
        rest = [k for k in have if k != held]
        chosen, cur = ["identity"], float(np.mean([base[k] for k in rest]))
        while True:
            best = None
            for n in libs[held]:
                if n in chosen:
                    continue
                s = float(np.mean([macro_auc(ys[k], agg(libs[k], chosen + [n], "rank"))
                                   for k in rest]))
                if best is None or s > best[0]:
                    best = (s, n)
            if best is None or best[0] <= cur + 1e-5:
                break
            cur, n = best
            chosen.append(n)
        got = macro_auc(ys[held], agg(libs[held], chosen, "rank")) - base[held]
        outs.append(got); picks.append(chosen)
        print(f"  held f{held}: chose {len(chosen)} views {chosen}")
        print(f"            -> out-of-selection delta on f{held}: {got:+.4f}")
    print(f"\nhonest mix delta: mean {np.mean(outs):+.4f} "
          f"(sd {np.std(outs, ddof=1):.4f}, {sum(1 for o in outs if o>0)}/{len(outs)} positive)")
    cnt = collections.Counter(v for p in picks for v in p if v != "identity")
    print(f"view selection stability (times chosen out of {len(picks)}): "
          + ", ".join(f"{v}:{c}" for v, c in cnt.most_common()))

    json.dump({"folds": have, "baseline": base,
               "tricks": [{"label": l, "mean": m, "per_fold": d, "pos": p, "passes": n}
                          for m, d, p, l, n, _ in sorted(rows, reverse=True)],
               "honest_mix": {"deltas": outs, "mean": float(np.mean(outs)),
                              "selected": picks}},
              open(args.probe / "aggregate.json", "w"), indent=1)
    print(f"\nwrote {args.probe}/aggregate.json")


if __name__ == "__main__":
    main()
