"""Confident learning over the LLM-derived labels, using the existing OOF predictions.

RSNA 2024 Lumbar Spine 2nd place used OOF-ensemble disagreement to flag training labels that
the ensemble strongly contradicts, then removed or down-weighted them. Our labels come from an
LLM reading multilingual free-text reports, and 25% of label cells already sit at the lowest
deriver-confidence tier, so systematic derivation error is plausible rather than hypothetical.

Method: Northcutt et al.'s confident joint (arXiv:1911.00068), applied per label as a binary
problem. For label j, the self-confidence threshold t_j is the mean predicted probability over
the studies labelled positive for j. A study labelled negative whose predicted probability
exceeds t_j is a candidate FALSE NEGATIVE; a study labelled positive whose probability falls
below t_j is a candidate FALSE POSITIVE. The thresholds are per-label and data-derived, which
is what makes the method robust to the wide prevalence spread here (0.071 to 0.602).

Two things this script deliberately does NOT do:
  * It does not use rank-normalised predictions. Ranks are fine for pooling an OOF into a
    macro-AUC, but confident learning compares a probability against a probability threshold,
    so it needs the raw per-fold sigmoid outputs on their own scale.
  * It does not rewrite any label. It writes a per-cell suspicion score for a later run to
    consume as a weight, because flipping a label changes the target and would silently break
    comparability with every CV number already on the leaderboard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd

from dualstage.data import load_targets
from rsna_baseline.config import TARGETS
from rsna_baseline.env import log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2-dinobase-frozen6")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "label_suspicion_v1.csv")
    args = ap.parse_args()

    frames = []
    for f in sorted((args.run).glob("fold*/preds_val.csv")):
        d = pd.read_csv(f)
        d["__fold"] = int(f.parent.name.replace("fold", ""))
        frames.append(d)
    oof = pd.concat(frames, ignore_index=True)
    log(f"OOF rows {len(oof)} from {len(frames)} folds")

    tr = pd.read_csv(PROJECT / "data" / "train.csv")
    uids = sorted(tr["StudyInstanceUID"].unique().tolist())
    Y, W, src = load_targets(tr, uids)
    log(f"LABEL SET: {src}")
    conf = pd.DataFrame((W - 0.25) / 0.75, columns=[f"conf__{t}" for t in TARGETS])
    conf["StudyInstanceUID"] = uids
    gold = pd.DataFrame({"StudyInstanceUID": uids, "is_gold": (W.max(1) >= 3.0 - 1e-6)})
    oof = oof.merge(conf, on="StudyInstanceUID").merge(gold, on="StudyInstanceUID")

    out = oof[["StudyInstanceUID", "__fold", "is_gold"]].copy()
    summary = []
    for t in TARGETS:
        y = oof[f"true__{t}"].to_numpy()
        # Thresholds are computed WITHIN a fold: each fold model has its own score scale, and
        # a single global threshold would systematically over-flag the folds whose model runs
        # cold. This is the same reason OOF pooling rank-normalises per fold.
        susp = np.zeros(len(oof))
        for fo in sorted(oof["__fold"].unique()):
            m = (oof["__fold"] == fo).to_numpy()
            p = oof.loc[m, f"pred__{t}"].to_numpy()
            yy = y[m]
            if yy.sum() < 5 or (1 - yy).sum() < 5:
                continue
            t_pos = p[yy == 1].mean()
            s = np.zeros(len(p))
            # candidate false negative: labelled 0, model confidently says positive
            s[(yy == 0) & (p >= t_pos)] = (p[(yy == 0) & (p >= t_pos)] - t_pos) / max(1 - t_pos, 1e-6)
            # candidate false positive: labelled 1, model confidently says negative
            s[(yy == 1) & (p < t_pos)] = -(t_pos - p[(yy == 1) & (p < t_pos)]) / max(t_pos, 1e-6)
            susp[m] = s
        out[f"susp__{t}"] = susp
        fn = int(((susp > 0) & (y == 0)).sum())
        fp = int(((susp < 0) & (y == 1)).sum())
        # Does the flag agree with the deriver's own confidence? If the cells confident
        # learning distrusts are also the cells the LLM was unsure about, two independent
        # signals agree and the flag is more believable.
        c = oof[f"conf__{t}"].to_numpy()
        flagged = np.abs(susp) > 0.3
        agree = (c[flagged].mean() - c[~flagged].mean()) if flagged.any() and (~flagged).any() else np.nan
        summary.append({"label": t, "prevalence": float(y.mean()),
                        "cand_false_neg": fn, "cand_false_pos": fp,
                        "frac_flagged_0.3": float(flagged.mean()),
                        "conf_delta_flagged_minus_clean": float(agree)})

    out.to_csv(args.out, index=False)
    s = pd.DataFrame(summary)
    log(f"wrote {args.out}")
    print(f"\n{'label':20s} {'prev':>6s} {'cand FN':>8s} {'cand FP':>8s} {'flagged':>8s} "
          f"{'conf(flag)-conf(clean)':>23s}")
    for r in summary:
        print(f"{r['label']:20s} {r['prevalence']:6.3f} {r['cand_false_neg']:8d} "
              f"{r['cand_false_pos']:8d} {r['frac_flagged_0.3']:8.3f} "
              f"{r['conf_delta_flagged_minus_clean']:23.4f}")
    print(f"\nmean fraction flagged (|susp|>0.3): {s['frac_flagged_0.3'].mean():.3f}")
    print(f"mean confidence delta (flagged - clean): "
          f"{s['conf_delta_flagged_minus_clean'].mean():+.4f}   "
          f"(negative => confident learning distrusts the SAME cells the deriver was unsure "
          f"about, i.e. two independent signals agree)")
    json.dump(summary, open(args.out.with_suffix(".summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
