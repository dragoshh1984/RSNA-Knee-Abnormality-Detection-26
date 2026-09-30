"""S7 read-out: tamaraw vs quoll vs wmil-mlp-cv5 on one fold, per the plan's report list.

Numbers
  - per arm: best val, best epoch, last epoch + val, clean train AUC (best ckpt), hard / typical
    (frozen cohort), curve shape (epochs from best to stop, val slope over the last 10 epochs)
  - tamaraw − quoll (promotion bar +0.004, noise ~0.0044 one-fold same-seed) and tamaraw − wmil
  - residual correlation of tamaraw with wmil on the same studies: per label Pearson r of
    (y − p_tamaraw) and (y − p_wmil), mean over labels; plus Spearman r of the predictions.
    Low residual correlation = decorrelated errors = what a fusion arm could use.
  - per-study deltas (tamaraw − quoll): per-study mean over labels of the change in rank-normalised
    score toward the truth; most-helped and worst-hurt studies NAMED (visualize before any verdict).

Usage:  uv run python scripts/lift3d_compare_fold0.py --fold 0
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]


def arm_summary(run: Path, fold: int, hard: set) -> dict:
    curve = [json.loads(x) for x in (run / f"fold{fold}_curve.jsonl").read_text().splitlines() if x.strip()]
    done = json.loads((run / f"fold{fold}" / "fold_done.json").read_text())
    best = max(curve, key=lambda r: r["holdout"])
    tail = curve[-10:]
    slope = float(np.polyfit([r["epoch"] for r in tail], [r["holdout"] for r in tail], 1)[0]) if len(tail) > 2 else float("nan")
    return {"best_val": best["holdout"], "best_epoch": best["epoch"], "last_epoch": curve[-1]["epoch"],
            "last_val": curve[-1]["holdout"], "train_in_epoch_at_best": best.get("train"),
            "train_clean_best_ckpt": done.get("train_clean_best"), "hard": done.get("hard"),
            "typical": done.get("typical"), "val_slope_last10_per_epoch": slope,
            "shape": ("peaked then flat/declining" if curve[-1]["epoch"] - best["epoch"] >= 10 else
                      "still rising at stop" if best["epoch"] == curve[-1]["epoch"] else "peaked late")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tamaraw", type=Path, default=PROJECT / "models" / "tamaraw")
    ap.add_argument("--quoll", type=Path, default=PROJECT / "models" / "quoll")
    ap.add_argument("--wmil", type=Path, default=PROJECT / "models" / "wmil-mlp-cv5")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d" / "fold0_compare.json")
    args = ap.parse_args()
    f = args.fold
    hard = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])

    res = {"fold": f, "tamaraw": arm_summary(args.tamaraw, f, hard), "quoll": arm_summary(args.quoll, f, hard)}
    T = pd.read_csv(args.tamaraw / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
    Q = pd.read_csv(args.quoll / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
    Wm = pd.read_csv(args.wmil / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
    common = T.index.intersection(Q.index).intersection(Wm.index)
    T, Q, Wm = T.loc[common], Q.loc[common], Wm.loc[common]
    y = T[TRUE].to_numpy().astype(int)
    if not np.array_equal(y, (Wm[TRUE].to_numpy() > 0.5).astype(int)):
        res["warning"] = "truth columns differ between tamaraw and wmil preds on common studies"
    pt, pq, pw = T[PRED].to_numpy(), Q[PRED].to_numpy(), Wm[PRED].to_numpy()
    auc_t, auc_q, auc_w = macro_auc(y, pt), macro_auc(y, pq), macro_auc(y, pw)
    res["common_studies"] = int(len(common))
    res["auc_on_common"] = {"tamaraw": auc_t, "quoll": auc_q, "wmil": auc_w}
    res["tamaraw_minus_quoll"] = auc_t - auc_q
    res["tamaraw_minus_wmil"] = auc_t - auc_w
    res["promotion_bar"] = 0.004
    res["promote_to_fold2"] = bool(auc_t - auc_q >= 0.004)
    res["noise_floor_one_fold"] = 0.0044
    rt, rw = y - pt, y - pw
    res["residual_corr_tamaraw_wmil"] = float(np.nanmean([np.corrcoef(rt[:, j], rw[:, j])[0, 1] for j in range(12)]))
    res["residual_corr_quoll_wmil"] = float(np.nanmean([np.corrcoef((y - pq)[:, j], rw[:, j])[0, 1] for j in range(12)]))
    res["spearman_pred_tamaraw_wmil"] = float(np.nanmean([spearmanr(pt[:, j], pw[:, j])[0] for j in range(12)]))
    res["per_label_auc"] = {t: {"tamaraw": macro_auc(y[:, [j]], pt[:, [j]]), "quoll": macro_auc(y[:, [j]], pq[:, [j]]),
                                "wmil": macro_auc(y[:, [j]], pw[:, [j]])} for j, t in enumerate(TARGETS)}
    # per-study delta: rank-normalised score moved toward the truth, mean over labels
    rank = lambda p: pd.DataFrame(p).rank(pct=True).to_numpy()  # noqa: E731
    sign = np.where(y == 1, 1.0, -1.0)
    delta = ((rank(pt) - rank(pq)) * sign).mean(1)
    order = np.argsort(delta)
    res["per_study_delta_tamaraw_vs_quoll"] = {
        "mean": float(delta.mean()), "median": float(np.median(delta)),
        "frac_helped": float((delta > 0).mean()),
        "most_helped": [{"study": common[i], "delta": float(delta[i]), "hard": common[i] in hard} for i in order[::-1][:5]],
        "worst_hurt": [{"study": common[i], "delta": float(delta[i]), "hard": common[i] in hard} for i in order[:5]],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
