"""Register a `train_folds.py` output directory into the eval-explorer contract.

`train_folds.py` leaves `oof.csv` + `scores_folds.json`; the explorer wants
`preds_val.csv` + `scores.json` + `config.json` with the cohort row `CLAUDE.md` requires.
This does that conversion, so a variant registers itself the moment it finishes instead of
by hand hours later.

Cohorts come from the frozen `cache/hard_cohort_ids.json`, so every run reports the same
tail and the numbers stay comparable across runs.

Pooling note: the OOF is scored two ways and both are kept. `oof_pooled_raw` pools the raw
probabilities of five different models, which are not calibrated to each other, so it is
pessimistic; `oof_pooled_rank` ranks within fold first, which is what the metric actually
reads. `cv_overall` — the mean of the per-fold scores — is the headline, because it is the
quantity the per-fold spread describes.

Usage:
  uv run python scripts/register_folds.py models/<run> --campaign variants-r1 --note "..."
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


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--campaign", default="variants-r1")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    run = args.run_dir.resolve()
    oof = pd.read_csv(run / "oof.csv")
    folds_scores = json.loads((run / "scores_folds.json").read_text())

    y = oof[[f"true__{t}" for t in TARGETS]].to_numpy()
    p = oof[[f"pred__{t}" for t in TARGETS]].to_numpy()

    # Rank within fold before pooling: five models, five calibrations, one metric that only
    # reads order.
    pr = np.vstack([pd.DataFrame(p[(oof["fold"] == f).to_numpy()]).rank(pct=True).to_numpy()
                    for f in sorted(oof["fold"].unique())])
    yr = np.vstack([y[(oof["fold"] == f).to_numpy()] for f in sorted(oof["fold"].unique())])

    hard_ids = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    is_hard = oof["StudyInstanceUID"].isin(hard_ids).to_numpy()

    scores = {
        "train": None,
        "cv_overall": folds_scores["cv_mean"],
        "cv_sd": folds_scores["cv_sd"],
        "oof_pooled_rank": macro_auc(yr, pr),
        "oof_pooled_raw": macro_auc(y, p),
        "cv_per_fold": folds_scores["per_fold"],
        "cv_per_label": {t: (float(roc_auc_score(y[:, j], p[:, j]))
                             if len(set(y[:, j])) > 1 else None)
                         for j, t in enumerate(TARGETS)},
        "hard": macro_auc(y[is_hard], p[is_hard]),
        "typical": macro_auc(y[~is_hard], p[~is_hard]),
        "n_holdout": int(len(oof)),
        "n_hard": int(is_hard.sum()),
        "coverage": f"{len(folds_scores['per_fold'])} folds",
        "best_epochs": {f"fold{d['fold']}": d["best_epoch"]
                        for d in folds_scores.get("per_fold_detail", [])},
        "wall_time_s": folds_scores.get("wall_time_s"),
    }
    json.dump(scores, open(run / "scores.json", "w"), indent=1)

    cfg = {"campaign": args.campaign, "note": args.note,
           "img": folds_scores.get("img"), "slices_per_slot": folds_scores.get("slices"),
           "epochs": folds_scores.get("epochs"), "seed": 2026}
    cfg.update(folds_scores.get("variant", {}))
    json.dump(cfg, open(run / "config.json", "w"), indent=1)

    oof.to_csv(run / "preds_val.csv", index=False)

    be = scores["best_epochs"]
    print(f"{run.name}: CV {scores['cv_overall']:.4f} +- {scores['cv_sd']:.4f} | "
          f"OOF(rank) {scores['oof_pooled_rank']:.4f} | hard {scores['hard']:.4f} | "
          f"typical {scores['typical']:.4f} | best epochs {sorted(be.values())}")
    if be and max(be.values()) >= 58:
        print("  ⚠ HORIZON-LIMITED: a fold peaked at epoch >=58 — judge only after a longer run")


if __name__ == "__main__":
    main()
