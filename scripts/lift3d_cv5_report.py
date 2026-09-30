"""5-fold report for a merged lift3d run: per fold / CV / rank-pooled OOF / hard + typical vs references, plus the
OOF blend with a reference system (per-fold rank average) and residual correlations.

Metrics
- per fold: macro ROC AUC over the 12 labels on that fold's holdout (the project's local proxy).
- CV: mean +- sd (population sd, as register_folds.py) of the per-fold AUCs.
- OOF (rank): predictions rank-normalised to [0,1] within each fold and label, pooled over the 4407 studies, then
  macro AUC; hard / typical are the same AUC on the frozen hard cohort (cache/hard_cohort_ids.json) and its complement.
- blend(w): per fold and label, (1-w) * rank(reference) + w * rank(candidate); scored per fold (CV) and pooled (OOF).
- residual correlation: Pearson over all (study, label) cells of (rank-normalised prediction - binary truth),
  candidate vs reference. High = the two systems make the same mistakes (little blend value).

Usage:
  uv run python scripts/lift3d_cv5_report.py --run models/markhor-cv5 --refs models/wmil-mlp-cv5 models/binturong-cv5 \
      --blend-ref models/binturong-cv5 --out outputs/lift3d/cv5_report_markhor.json
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]


def macro(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def load(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "oof.csv")
    df = df.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    return df


def rank_within_fold(df: pd.DataFrame) -> pd.DataFrame:
    r = df.copy()
    r[P] = df.groupby("fold")[P].rank(pct=True)
    return r


def summary(df: pd.DataFrame, hard: set[str]) -> dict:
    folds = sorted(df["fold"].unique())
    per = {int(k): macro((df.loc[df.fold == k, Y].to_numpy() > 0.5).astype(int), df.loc[df.fold == k, P].to_numpy())
           for k in folds}
    rk = rank_within_fold(df)
    y = (rk[Y].to_numpy() > 0.5).astype(int)
    is_hard = rk.index.isin(list(hard))
    return {"per_fold": per, "cv_mean": float(np.mean(list(per.values()))), "cv_sd": float(np.std(list(per.values()))),
            "oof_rank": macro(y, rk[P].to_numpy()), "hard": macro(y[is_hard], rk[P].to_numpy()[is_hard]),
            "typical": macro(y[~is_hard], rk[P].to_numpy()[~is_hard]), "n": int(len(rk)),
            "per_label_oof_rank": {t: float(roc_auc_score(y[:, j], rk[P].to_numpy()[:, j])) for j, t in enumerate(TARGETS)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--refs", nargs="*", type=Path, default=[])
    ap.add_argument("--blend-ref", type=Path, default=None)
    ap.add_argument("--weights", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    hard = set(json.loads((PROJECT / "cache/hard_cohort_ids.json").read_text())["ids"])

    cand = load(PROJECT / a.run)
    res = {"run": str(a.run), "candidate": summary(cand, hard), "refs": {}}
    for ref in a.refs:
        r = load(PROJECT / ref)
        common = cand.index.intersection(r.index)
        if len(common) != len(cand) or (r.loc[common, "fold"] != cand.loc[common, "fold"]).any():
            raise SystemExit(f"{ref}: study set or fold assignment differs from {a.run}")
        rs = summary(r.loc[cand.index], hard)
        cr, rr = rank_within_fold(cand), rank_within_fold(r.loc[cand.index])
        resid = np.corrcoef((cr[P].to_numpy() - (cr[Y].to_numpy() > 0.5)).ravel(),
                            (rr[P].to_numpy() - (rr[Y].to_numpy() > 0.5)).ravel())[0, 1]
        res["refs"][ref.name] = {**rs, "delta_cv": res["candidate"]["cv_mean"] - rs["cv_mean"],
                                 "delta_oof_rank": res["candidate"]["oof_rank"] - rs["oof_rank"],
                                 "delta_per_fold": {k: res["candidate"]["per_fold"][k] - rs["per_fold"][k] for k in rs["per_fold"]},
                                 "delta_hard": res["candidate"]["hard"] - rs["hard"],
                                 "delta_typical": res["candidate"]["typical"] - rs["typical"],
                                 "residual_corr_rank": float(resid)}
    if a.blend_ref is not None:
        r = load(PROJECT / a.blend_ref).loc[cand.index]
        cr, rr = rank_within_fold(cand), rank_within_fold(r)
        blends = {}
        for w in [float(x) for x in a.weights.split(",")]:
            b = cr.copy()
            b[P] = (1 - w) * rr[P].to_numpy() + w * cr[P].to_numpy()
            s = summary(b, hard)
            base = summary(r, hard)
            blends[f"w{w:.1f}"] = {**{k: s[k] for k in ("per_fold", "cv_mean", "cv_sd", "oof_rank", "hard", "typical")},
                                   "delta_cv_vs_ref": s["cv_mean"] - base["cv_mean"],
                                   "delta_oof_vs_ref": s["oof_rank"] - base["oof_rank"],
                                   "delta_per_fold_vs_ref": {k: s["per_fold"][k] - base["per_fold"][k] for k in s["per_fold"]},
                                   "folds_improved": int(sum(s["per_fold"][k] > base["per_fold"][k] for k in s["per_fold"])),
                                   "delta_hard_vs_ref": s["hard"] - base["hard"],
                                   "delta_typical_vs_ref": s["typical"] - base["typical"]}
        res["blend"] = {"ref": a.blend_ref.name, "method": "per-fold per-label rank average (1-w)*ref + w*candidate",
                        "weights": blends}
    out = PROJECT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    c = res["candidate"]
    print(f"{a.run.name}: CV {c['cv_mean']:.4f} +- {c['cv_sd']:.4f} | OOF(rank) {c['oof_rank']:.4f} | hard {c['hard']:.4f} "
          f"typical {c['typical']:.4f} | per fold " + " ".join(f"f{k} {v:.4f}" for k, v in c["per_fold"].items()))
    for name, r in res["refs"].items():
        print(f"  vs {name}: CV {r['cv_mean']:.4f} ({r['delta_cv']:+.4f}) | OOF {r['oof_rank']:.4f} ({r['delta_oof_rank']:+.4f}) | "
              f"hard {r['delta_hard']:+.4f} typical {r['delta_typical']:+.4f} | per fold "
              + " ".join(f"f{k} {v:+.4f}" for k, v in r["delta_per_fold"].items()) + f" | resid corr {r['residual_corr_rank']:.3f}")
    if "blend" in res:
        for w, s in res["blend"]["weights"].items():
            print(f"  blend {res['blend']['ref']} {w}: CV {s['cv_mean']:.4f} ({s['delta_cv_vs_ref']:+.4f}, {s['folds_improved']}/5 folds up) "
                  f"| OOF {s['oof_rank']:.4f} ({s['delta_oof_vs_ref']:+.4f}) | hard {s['delta_hard_vs_ref']:+.4f} typical {s['delta_typical_vs_ref']:+.4f}")
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
