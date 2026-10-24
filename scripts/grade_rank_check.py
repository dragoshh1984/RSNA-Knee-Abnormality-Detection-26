"""Does the image model's OOF rank track finding SEVERITY, per label?  (CPU, seconds.)

Two reads per label and per run, on existing files only:
  spearman_grade  Spearman(report grade, per-fold OOF rank) within REPORT-POSITIVE studies
                  (v2 value >= 0.68: mild / moderate / severe = 0.68 / 0.82 / 0.94).  Blind to
                  negatives; asks whether the model orders mild < moderate < severe.
  auc_gold_in_pos AUC of the OOF for gold-positive vs gold-negative among the gold studies whose
                  REPORT is positive, i.e. can the model tell which report-positives meet the
                  radiologists' rubric (the extent / size threshold).  n is tiny (<= 58 studies).
  auc_gold        AUC on all gold studies, for reference.

The question behind it (NEXT_STEPS_beyond_0950 / 2026-10-19 input review): Effusion, Lateral OA
and PF OA are size-thresholded findings and our weakest labels; if the OOF tracks grade worse
there than for ACL / Fracture, pooling over sparse slices cannot see extent.

usage: uv run python scripts/grade_rank_check.py --oof models/loris-cv5/oof.csv models/ruru-cv5/oof.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import thread_guard  # noqa: E402,F401  (first import, repo rule)

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
           "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
POS_GRADE = 0.68 - 1e-6     # v2 values: 0.08 no / 0.28 unclear / 0.68 mild / 0.82 moderate / 0.94 severe


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Rank AUC (ties get half credit); nan when one class is missing."""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--v2", default="/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--out", default="docs/grade_rank_check_2026-10-19.md")
    args = ap.parse_args()

    v2 = pd.read_csv(args.v2).set_index("StudyInstanceUID")[TARGETS]
    tr = pd.read_csv(args.train).set_index("StudyInstanceUID")[TARGETS]
    gold = tr[tr.notna().all(axis=1)]
    print(f"v2 {len(v2)} studies, gold {len(gold)} studies")

    rows = []
    for path in args.oof:
        run = Path(path).parent.name
        o = pd.read_csv(path).set_index("StudyInstanceUID")
        pred = o[[f"pred__{t}" for t in TARGETS]].copy()
        pred.columns = TARGETS
        # per-fold rank-normalise (fold models have different score scales; AUC reads order)
        pred = pred.groupby(o["fold"]).rank(pct=True)
        common = pred.index.intersection(v2.index)
        pred, v = pred.loc[common], v2.loc[common]
        for t in TARGETS:
            rp = v[t] >= POS_GRADE
            sp = pred.loc[rp, t].corr(v.loc[rp, t], method="spearman") if rp.sum() >= 10 else float("nan")
            g = gold.index.intersection(common)
            yg = gold.loc[g, t].to_numpy().astype(int)
            a_all = auc(pred.loc[g, t].to_numpy(), yg)
            gp = g[(v.loc[g, t] >= POS_GRADE).to_numpy()]
            a_in = auc(pred.loc[gp, t].to_numpy(), gold.loc[gp, t].to_numpy().astype(int))
            rows.append({"run": run, "label": t, "n_report_pos": int(rp.sum()), "spearman_grade": sp,
                         "n_gold_pos_report": len(gp),
                         "gold_pos_rate_in_report_pos": float(gold.loc[gp, t].mean()) if len(gp) else float("nan"),
                         "auc_gold_in_report_pos": a_in, "auc_gold": a_all})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    piv = df.pivot(index="label", columns="run", values="spearman_grade").round(3).reset_index()

    def md_table(d: pd.DataFrame) -> str:  # no tabulate in the venv
        d = d.round(3).astype(str)
        return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
                         + ["| " + " | ".join(r) + " |" for r in d.to_numpy()])

    md = ["# Grade-vs-rank check (2026-10-19)", "",
          "Per-fold rank-normalised OOF vs report grade (within report-positives) and vs gold within report-positives.",
          f"Runs: {', '.join(sorted(df.run.unique()))}. Script: `scripts/grade_rank_check.py`.", "",
          "## Spearman(grade, OOF rank) within report-positives", "", md_table(piv), "",
          "## Full table", "", md_table(df), ""]
    Path(args.out).write_text("\n".join(md))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
