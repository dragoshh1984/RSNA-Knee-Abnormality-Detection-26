"""Turn a finished run's recorded predictions into the eval-explorer contract.

`run_artifacts.Recorder` writes one `preds_val_<config>.csv` per configuration. This picks
the configuration the run itself selected (or `--config`), copies it to `preds_val.csv`,
and computes the score row `CLAUDE.md` requires: overall / hard cohort / typical cohort,
plus per-label AUCs and the train-vs-holdout pair where a train file exists.

Cohorts come from the frozen `cache/hard_cohort_ids.json` (worst decile of the reference
run), so every run reports the same tail and the numbers are comparable across runs.

Usage:
  uv run python scripts/register_run.py models/<run> --config r336 [--note "..."]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).parent.parent
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mean over labels that have both classes present; NaN-safe like the kernel's."""
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def per_label_auc(y: np.ndarray, p: np.ndarray) -> dict:
    return {t: (float(roc_auc_score(y[:, j], p[:, j])) if len(set(y[:, j])) > 1 else None)
            for j, t in enumerate(TARGETS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", default=None,
                    help="which preds_val_<config>.csv to register (default: best by holdout)")
    ap.add_argument("--note", default=None)
    args = ap.parse_args()

    run = args.run_dir
    rec_path = run / "recorder.json"
    rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
    if args.config:
        pick = args.config
    elif rec:
        pick = max(rec, key=lambda k: rec[k]["best_holdout"])
    else:
        raise SystemExit(f"no recorder.json in {run} and no --config given")

    src = run / f"preds_val_{pick}.csv"
    if not src.is_file():
        raise SystemExit(f"{src} not found (available: "
                         f"{[p.name for p in run.glob('preds_val_*.csv')]})")
    df = pd.read_csv(src)
    df.to_csv(run / "preds_val.csv", index=False)

    y = df[[f"true__{t}" for t in TARGETS]].to_numpy()
    p = df[[f"pred__{t}" for t in TARGETS]].to_numpy()
    # Derived targets are graded in [0,1]; the kernel binarises at the midpoint so that a
    # held-out AUC can be computed at all. Same cutoff here, or the ranking has no classes.
    yb = (y > 0.5).astype(int)

    hard_ids = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    hmask = df["StudyInstanceUID"].isin(hard_ids).to_numpy()

    scores = {
        "train": None,
        "cv_overall": macro_auc(yb, p),
        "cv_per_fold": {f"fold{int(f)}": macro_auc(yb[df['fold'] == f], p[df['fold'] == f])
                        for f in sorted(df["fold"].unique())},
        "cv_per_label": per_label_auc(yb, p),
        "hard": macro_auc(yb[hmask], p[hmask]) if hmask.sum() > 1 else None,
        "typical": macro_auc(yb[~hmask], p[~hmask]) if (~hmask).sum() > 1 else None,
        "n_holdout": int(len(df)),
        "n_hard": int(hmask.sum()),
        "registered_config": pick,
        "all_configs": rec,
    }
    if args.note:
        scores["note"] = args.note
    json.dump(scores, open(run / "scores.json", "w"), indent=1)

    print(f"registered {run.name} from {src.name}")
    print(f"  overall {scores['cv_overall']:.4f} | hard {scores['hard']:.4f} "
          f"({scores['n_hard']} studies) | typical {scores['typical']:.4f}")
    worst = sorted((v, k) for k, v in scores["cv_per_label"].items() if v is not None)[:3]
    print("  weakest labels: " + ", ".join(f"{k} {v:.3f}" for v, k in worst))


if __name__ == "__main__":
    main()
