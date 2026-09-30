"""Score runs' out-of-fold predictions against TWO label sets, per fold: old (published report_labels_v2)
and new (a replacement table, default the Qwen mix `cache/qwen_labels/combined_070pub_030qwen.csv`).

WHY. A model trained on the new labels is scored, by the harness, against the OLD labels, and a model trained
on the old labels would be favoured by that. Scoring every model against both sets on the same folds is the
fair comparison: a label change that helps should at least win on the labels it was trained toward, and the
two columns show how much of any gap is just "agreement with one's own training target".

Gold-annotated studies resolve to the gold labels in both sets (load_targets). Predictions are ranked within
fold before scoring (the project OOF rule). A run still training contributes the folds it has finished, plus the
running fold's current best checkpoint (fold{f}/preds_val.csv), marked as such.

Usage:  uv run python scripts/score_two_labelsets.py [--runs wmil-mlp-cv5 wmil-mlp-cv5-tta ...]
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from dualstage.data import load_targets  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan for j in range(y.shape[1])]))


def run_preds(run: str) -> tuple[pd.DataFrame, dict]:
    """-> (StudyInstanceUID-indexed predictions with a fold column, {fold: 'done'|'best-so-far'})."""
    d = PROJECT / "models" / run
    fold_of = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv").set_index("StudyInstanceUID")["fold"]
    status, parts = {}, []
    if (d / "oof.csv").is_file():
        o = pd.read_csv(d / "oof.csv").drop_duplicates("StudyInstanceUID")
        parts.append(o); status.update({int(f): "done" for f in o["fold"].unique()})
    for f in range(5):
        pv = d / f"fold{f}" / "preds_val.csv"
        if f not in status and pv.is_file():
            o = pd.read_csv(pv)
            if "fold" not in o.columns:
                o["fold"] = o["StudyInstanceUID"].map(fold_of)
            parts.append(o); status[f] = "best-so-far"
    if not parts:
        raise SystemExit(f"{run}: no predictions found")
    df = pd.concat(parts).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    return df, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["wmil-mlp-cv5", "wmil-mlp-cv5-tta", "wmil-relabel-cv5",
                                                   "wmil-relabel-cv5-tta", "wmil-qwencomb-cv5"])
    ap.add_argument("--new-table", default="cache/qwen_labels/combined_070pub_030qwen.csv")
    ap.add_argument("--json-out", default="outputs/two_labelsets.json")
    args = ap.parse_args()

    train = pd.read_csv(PROJECT / "data" / "train.csv")
    uids = train["StudyInstanceUID"].tolist()
    Y_old, _, _ = load_targets(train, uids)
    Y_new, W_new, _ = load_targets(train, uids, table=str(PROJECT / args.new_table))
    covered = W_new.sum(1) > 0
    Y_new[~covered] = Y_old[~covered]                      # the one study the table lacks keeps its default
    yo = pd.DataFrame((Y_old > 0.5).astype(int), index=uids, columns=TARGETS)
    yn = pd.DataFrame((Y_new > 0.5).astype(int), index=uids, columns=TARGETS)
    print(f"label cells that differ at 0.5 (old vs new): {int((yo.values != yn.values).sum())} of {yo.size}\n")

    res = {}
    for run in args.runs:
        try:
            df, status = run_preds(run)
        except SystemExit as e:
            print(f"  skip {e}"); continue
        row = {}
        for f in sorted(status):
            s = df[df["fold"] == f]
            p = s[PRED].rank(pct=True).to_numpy()
            row[f] = {"old": macro_auc(yo.loc[s.index].to_numpy(), p), "new": macro_auc(yn.loc[s.index].to_numpy(), p),
                      "status": status[f], "n": int(len(s))}
        res[run] = row
    json.dump(res, open(PROJECT / args.json_out, "w"), indent=1)

    hdr = "| run | " + " | ".join(f"f{f} old | f{f} new" for f in range(5)) + " | CV old | CV new |"
    print(hdr); print("|" + "---|" * (2 + 10 + 2))
    for run, row in res.items():
        cells = []
        for f in range(5):
            if f in row:
                mark = "*" if row[f]["status"] != "done" else ""
                cells += [f"{row[f]['old']:.4f}{mark}", f"{row[f]['new']:.4f}{mark}"]
            else:
                cells += ["—", "—"]
        done = [f for f in row if row[f]["status"] == "done"]
        cvo = f"{np.mean([row[f]['old'] for f in done]):.4f}" if len(done) == 5 else "—"
        cvn = f"{np.mean([row[f]['new'] for f in done]):.4f}" if len(done) == 5 else "—"
        print(f"| {run} | " + " | ".join(cells) + f" | {cvo} | {cvn} |")
    print("\n* = running fold, current best checkpoint")


if __name__ == "__main__":
    main()
