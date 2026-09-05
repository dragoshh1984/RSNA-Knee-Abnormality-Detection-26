"""Assemble `oof.csv` for a run from its per-fold `preds_val.csv` files.

`train_v2_folds.py` only writes `oof.csv` for the folds of a single invocation, so a run whose
folds were trained across several launches (a resume, a fold trained separately) never gets
one. The per-fold `preds_val.csv` files are always written, so rebuild from those instead.

Scored two ways, both kept, because they answer different questions: `raw` pools the
probabilities as-is and is pessimistic when fold models sit on different score scales;
`rank` ranks within each fold before pooling, which is what a ranking metric actually sees.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parent.parent
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j])
                             if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()
    run = args.run if args.run.is_absolute() else PROJECT / args.run

    parts = []
    for f in [int(x) for x in args.folds.split(",")]:
        p = run / f"fold{f}" / "preds_val.csv"
        if not p.is_file():
            raise SystemExit(f"missing {p}")
        d = pd.read_csv(p)
        d["fold"] = f
        parts.append(d)
        print(f"  fold {f}: {len(d)} studies")
    oof = pd.concat(parts, ignore_index=True)
    dup = oof["StudyInstanceUID"].duplicated().sum()
    if dup:
        raise SystemExit(f"{dup} studies appear in more than one fold — folds are not disjoint")
    oof.to_csv(run / "oof.csv", index=False)

    pc = [f"pred__{t}" for t in TARGETS]
    tc = [f"true__{t}" for t in TARGETS]
    y = oof[tc].to_numpy()
    p = oof[pc].to_numpy()
    m = oof["fold"].to_numpy()
    pr = np.vstack([pd.DataFrame(p[m == f]).rank(pct=True).to_numpy() for f in sorted(set(m))])
    yr = np.vstack([y[m == f] for f in sorted(set(m))])

    per_fold = {int(f): macro_auc(y[m == f], p[m == f]) for f in sorted(set(m))}
    hard_f = PROJECT / "cache" / "hard_cohort_ids.json"
    scores = {"n": len(oof), "per_fold": per_fold,
              "cv_mean": float(np.mean(list(per_fold.values()))),
              "cv_sd": float(np.std(list(per_fold.values()), ddof=1)),
              "oof_pooled_rank": macro_auc(yr, pr),
              "oof_pooled_raw": macro_auc(y, p)}
    if hard_f.is_file():
        _hc = json.loads(hard_f.read_text())
        # The frozen cohort is a dict {ids, source_run, rule, frozen}; older dumps were a
        # bare list. Accept both rather than silently scoring an empty cohort.
        hard = set(_hc["ids"] if isinstance(_hc, dict) else _hc)
        is_h = oof["StudyInstanceUID"].isin(hard).to_numpy()
        order = np.concatenate([np.where(m == f)[0] for f in sorted(set(m))])
        hr = is_h[order]
        scores["hard"] = macro_auc(yr[hr], pr[hr])
        scores["typical"] = macro_auc(yr[~hr], pr[~hr])
        scores["n_hard"] = int(hr.sum())
    (run / "scores_oof.json").write_text(json.dumps(scores, indent=1))

    print(f"\nwrote {run/'oof.csv'} ({len(oof)} studies) and scores_oof.json")
    for f, v in per_fold.items():
        print(f"  fold {f}: {v:.4f}")
    print(f"  CV mean {scores['cv_mean']:.4f} +/- {scores['cv_sd']:.4f}")
    print(f"  OOF pooled rank {scores['oof_pooled_rank']:.4f}  (raw {scores['oof_pooled_raw']:.4f})")
    if "hard" in scores:
        print(f"  hard {scores['hard']:.4f} (n={scores['n_hard']})  typical {scores['typical']:.4f}")


if __name__ == "__main__":
    main()
