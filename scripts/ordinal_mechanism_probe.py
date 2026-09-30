"""Does CORAL help for the REASON it was proposed? (`NEXT_STEPS_ordinal.md`)

An aggregate AUC delta cannot tell a real mechanism from a lucky run. The ordinal arm was
pre-registered with a specific claim, and this script is the test of that claim rather than of
the headline number.

**The claim.** Soft-target BCE has a unique minimiser, `sigmoid(z) -> y`, so every study at one
published grade is pulled to the same probability and the loss resists separating studies *within*
a grade. CORAL replaces that with `K-1` hard cumulative targets, freeing the grade->score mapping.
If that is what is happening, then:

  1. the model's **severity ordering** should improve — Spearman between the published grade and
     the prediction rank, measured WITHIN report-positive studies, should rise above the control's
     mean of 0.467; and
  2. the per-label AUC gains should be **largest where the control's severity ordering was worst**
     (Fracture 0.171, Synovitis 0.348, Lateral OA 0.376), because that is where the fixed point
     compresses hardest.

A uniform gain across all 12 labels, or a gain with no rho improvement behind it, means the
improvement is real but **not** for the reason claimed — which is a different finding and must be
reported as one.

Falsifier, pre-registered: the rank correlation between a label's control rho and its AUC delta
should be **negative** (worst-ordered labels gain most). A correlation near zero or positive
rejects the mechanism even if the aggregate AUC improves.

Scored on whatever folds both runs have finished, against the PUBLISHED labels only.

  uv run python scripts/ordinal_mechanism_probe.py \
      --run models/aardwolf-f0 --control models/wmil-mlp-cv5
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage.ordinal import LEVELS, grade_of  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]
V2 = Path("/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")


def load(run: Path) -> pd.DataFrame:
    # `oof.csv` carries the same pred__/true__/fold columns; some single-fold runs write it and
    # no preds_val.csv (see the note in seed_blend_probe._read).
    f = next((q for q in (run / "preds_val.csv", run / "oof.csv") if q.exists()), None)
    if f is None:
        raise SystemExit(f"{run} has neither preds_val.csv nor oof.csv — no held-out fold yet")
    return pd.read_csv(f)


def per_label(df: pd.DataFrame, G: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(AUC per label, severity-ordering rho per label) on one set of held-out rows.

    Ranks are taken WITHIN the fold, per label, which is the project's standing pooling rule —
    fold models have different score scales and both AUC and Spearman read order.
    """
    auc = np.full(len(TARGETS), np.nan)
    rho = np.full(len(TARGETS), np.nan)
    R = np.zeros((len(df), len(TARGETS)))
    for f in df["fold"].unique():
        m = (df["fold"] == f).to_numpy()
        R[m] = df.loc[m, PRED].rank(pct=True).to_numpy()
    y = df[TRUE].to_numpy().astype(int)
    grade = G.loc[df["StudyInstanceUID"]].to_numpy()
    for j in range(len(TARGETS)):
        if len(np.unique(y[:, j])) > 1:
            auc[j] = roc_auc_score(y[:, j], R[:, j])
        # severity ordering: only among studies the report calls positive (grades 2..4), since
        # the ordering question is "does it rank severe above mild", not "does it find disease"
        pos = grade[:, j] >= 2
        if pos.sum() > 30 and len(np.unique(grade[pos, j])) > 1:
            rho[j] = spearmanr(grade[pos, j], R[pos, j]).statistic
    return auc, rho


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path, help="the ordinal arm")
    ap.add_argument("--control", required=True, type=Path, help="its matched control")
    ap.add_argument("--labels", type=Path, default=V2)
    args = ap.parse_args()

    a, c = load(args.run), load(args.control)
    common = sorted(set(a["StudyInstanceUID"]) & set(c["StudyInstanceUID"]))
    if not common:
        raise SystemExit("the two runs share no held-out studies")
    a = a[a["StudyInstanceUID"].isin(common)].sort_values("StudyInstanceUID").reset_index(drop=True)
    c = c[c["StudyInstanceUID"].isin(common)].sort_values("StudyInstanceUID").reset_index(drop=True)
    if not np.array_equal(a[TRUE].to_numpy().astype(int), c[TRUE].to_numpy().astype(int)):
        raise SystemExit("the two runs were scored against different targets — not comparable")

    lab = pd.read_csv(args.labels).set_index("StudyInstanceUID")
    # report_labels_v2 covers 4406 of the 4407 studies. Dropping the uncovered one keeps the two
    # arms on exactly the same rows rather than silently grading one of them from nothing.
    dropped = [u for u in common if u not in lab.index]
    if dropped:
        common = [u for u in common if u in lab.index]
        keep = set(common)
        a = a[a["StudyInstanceUID"].isin(keep)].reset_index(drop=True)
        c = c[c["StudyInstanceUID"].isin(keep)].reset_index(drop=True)
        print(f"  dropped {len(dropped)} held-out study/studies absent from {args.labels.name}")
    G = pd.DataFrame(grade_of(lab.loc[common, TARGETS].to_numpy()),
                     index=common, columns=TARGETS)

    print(f"run     {args.run}   folds {sorted(a['fold'].unique())}")
    print(f"control {args.control}")
    print(f"{len(common)} shared held-out studies; grades from {args.labels.name} "
          f"(levels {LEVELS})\n")

    aa, ra = per_label(a, G)
    ac, rc = per_label(c, G)

    print(f"{'label':<18} {'AUC run':>8} {'AUC ctl':>8} {'dAUC':>8} | "
          f"{'rho run':>8} {'rho ctl':>8} {'drho':>8}")
    for j, t in enumerate(TARGETS):
        print(f"{t:<18} {aa[j]:>8.4f} {ac[j]:>8.4f} {aa[j] - ac[j]:>+8.4f} | "
              f"{ra[j]:>8.3f} {rc[j]:>8.3f} {ra[j] - rc[j]:>+8.3f}")

    d_auc, d_rho = aa - ac, ra - rc
    print(f"\n{'MACRO':<18} {np.nanmean(aa):>8.4f} {np.nanmean(ac):>8.4f} "
          f"{np.nanmean(d_auc):>+8.4f} | {np.nanmean(ra):>8.3f} {np.nanmean(rc):>8.3f} "
          f"{np.nanmean(d_rho):>+8.3f}")

    # --- the pre-registered mechanism test ---
    ok = np.isfinite(rc) & np.isfinite(d_auc)
    r = spearmanr(rc[ok], d_auc[ok]).statistic if ok.sum() >= 5 else np.nan
    won = int((d_auc[np.isfinite(d_auc)] > 0).sum()); tot = int(np.isfinite(d_auc).sum())
    print(f"\nlabels improved: {won}/{tot}")
    print(f"severity ordering (mean rho): {np.nanmean(rc):.3f} -> {np.nanmean(ra):.3f} "
          f"({np.nanmean(d_rho):+.3f})")
    print(f"PRE-REGISTERED TEST — Spearman(control rho, dAUC) = {r:+.3f}")
    if not np.isfinite(r):
        print("  undefined — fewer than 5 scorable labels, or dAUC is constant "
              "(it is exactly 0 when a run is probed against itself).")
    elif r < -0.3:
        print("  NEGATIVE as predicted: the gains land where the fixed point compressed hardest. "
              "The claimed mechanism survives this test.")
    elif r > 0.3:
        print("  POSITIVE — the OPPOSITE of the prediction. Whatever changed, it is not the "
              "mechanism this arm was proposed on.")
    else:
        print("  NEAR ZERO: the gains are spread evenly across labels, so this test does NOT "
              "support the claimed mechanism. Report the AUC delta on its own merits.")


if __name__ == "__main__":
    main()
