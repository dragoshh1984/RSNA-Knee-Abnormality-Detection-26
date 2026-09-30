"""Idea #5, step 1: flag likely-wrong derived labels with OUT-OF-FOLD evidence, and validate the flags
against an INDEPENDENT labeler before anything is retrained.

The 2026-08-23 confident-learning run (`cache/label_suspicion_v1.csv`, older CLS model) was
INCONCLUSIVE because its only validator was the deriver's own confidence. Here:

  evidence e(i,t) = mean of the fold-ranked wmil head OOF and the fold-ranked kNN-memory OOF
  suspicion       = e for a derived-negative cell, 1 - e for a derived-positive cell
  flag            = top --top-frac of suspicion within each (label, derived value) group

Validators, in order of independence:
  lexicon  `cache/labels_lexicon_v1` — rule-based, a different method (agrees with v2 on 87.5 % of cells)
  qwen     `cache/qwen_labels/all_p1_nf4.csv` — an LLM; v2 may partly contain it (92.5 %), so weaker
  gold     58 hand-labelled studies in train.csv — independent but tiny

A flag set finds real label noise if the flagged cells disagree with the validator MUCH more often
than unflagged cells of the same label and derived value (enrichment > 1). The same validation is
applied to head-only, kNN-only, and the v1 confident-learning flags so the detectors can be compared.
Nothing is relabelled here.

Usage:  uv run python scripts/knn_label_flags.py [--top-frac 0.05]
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

PRED = [f"pred__{t}" for t in TARGETS]; TRUE = [f"true__{t}" for t in TARGETS]
OUT = PROJECT / "outputs" / "knn_memory"


def fold_rank(df: pd.DataFrame) -> np.ndarray:
    out = np.empty((len(df), len(TARGETS)))
    for f in df["fold"].unique():
        m = (df["fold"] == f).to_numpy()
        out[m] = df.loc[m, PRED].rank(pct=True).to_numpy()
    return out


def enrichment(flag: np.ndarray, y: np.ndarray, val: np.ndarray, valid: np.ndarray) -> dict:
    """Disagreement with the validator, flagged vs unflagged, within (label, y) strata, pooled."""
    rows = []
    for t in range(len(TARGETS)):
        for yv in (0, 1):
            s = (y[:, t] == yv) & valid[:, t]
            fl, cl = s & flag[:, t], s & ~flag[:, t]
            if fl.sum() == 0 or cl.sum() == 0:
                continue
            rows.append({"label": TARGETS[t], "y": yv, "n_flag": int(fl.sum()), "n_ctrl": int(cl.sum()),
                         "dis_flag": float((val[fl, t] != yv).mean()), "dis_ctrl": float((val[cl, t] != yv).mean())})
    d = pd.DataFrame(rows)
    nf, nc = d.n_flag.sum(), d.n_ctrl.sum()
    pf = float((d.dis_flag * d.n_flag).sum() / nf); pc = float((d.dis_ctrl * d.n_ctrl).sum() / nc)
    se = np.sqrt(pf * (1 - pf) / nf + pc * (1 - pc) / nc)
    return {"n_flag": int(nf), "dis_flag": pf, "dis_ctrl": pc, "ratio": pf / max(pc, 1e-9), "diff": pf - pc, "diff_se": float(se),
            "per_stratum": d}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--top-frac", type=float, default=0.05)
    a = ap.parse_args()
    head = pd.read_csv(PROJECT / "models/wmil-mlp-cv5/oof.csv")
    knn = pd.read_csv(PROJECT / "models/knn-memory-wmil/oof.csv").set_index("StudyInstanceUID").loc[head.StudyInstanceUID].reset_index()
    uids = head.StudyInstanceUID.to_numpy()
    y = (head[TRUE].to_numpy() > 0.5).astype(int)
    r_head, r_knn = fold_rank(head), fold_rank(knn)

    lx = pd.read_csv(PROJECT / "cache/labels_lexicon_v1/report_labels_lexicon.csv").set_index("StudyInstanceUID").reindex(uids)
    qw = pd.read_csv(PROJECT / "cache/qwen_labels/all_p1_nf4.csv").set_index("StudyInstanceUID").reindex(uids)
    gold = pd.read_csv(PROJECT / "data/train.csv").set_index("StudyInstanceUID").reindex(uids)
    validators = {
        "lexicon": ((lx[TARGETS] > 0.5).astype(int).to_numpy(), lx[TARGETS].notna().to_numpy()),
        "qwen": ((qw[TARGETS] > 0.5).astype(int).to_numpy(), qw[TARGETS].notna().to_numpy()),
        "gold": ((gold[TARGETS] > 0.5).astype(int).to_numpy(), gold[TARGETS].notna().to_numpy()),
    }
    v1 = pd.read_csv(PROJECT / "cache/label_suspicion_v1.csv").set_index("StudyInstanceUID").reindex(uids)
    susp_v1 = np.abs(v1[[f"susp__{t}" for t in TARGETS]].fillna(0).to_numpy())

    def flags_from(evidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.where(y == 1, 1 - evidence, evidence)
        flag = np.zeros_like(y, bool)
        for t in range(len(TARGETS)):
            for yv in (0, 1):
                idx = np.where(y[:, t] == yv)[0]
                k = max(1, int(round(len(idx) * a.top_frac)))
                flag[idx[np.argsort(-s[idx, t])[:k]], t] = True
        return flag, s

    detectors = {"head+kNN": flags_from((r_head + r_knn) / 2), "head only": flags_from(r_head), "kNN only": flags_from(r_knn)}
    # v1 flags at the SAME budget: top-frac of |susp| per (label, y), for a like-for-like comparison
    f1 = np.zeros_like(y, bool)
    for t in range(len(TARGETS)):
        for yv in (0, 1):
            idx = np.where(y[:, t] == yv)[0]; k = max(1, int(round(len(idx) * a.top_frac)))
            f1[idx[np.argsort(-susp_v1[idx, t])[:k]], t] = True
    detectors["confident-learning v1"] = (f1, susp_v1)

    print(f"flag budget: top {a.top_frac:.0%} of cells per (label, derived value)\n")
    print(f"  {'detector':24s} {'validator':8s} {'n flagged':>9} {'disagree flagged':>16} {'disagree ctrl':>13} {'ratio':>6} {'diff ± se':>16}")
    summary = {}
    for dname, (flag, _) in detectors.items():
        for vname, (val, valid) in validators.items():
            e = enrichment(flag, y, val, valid)
            summary[f"{dname}|{vname}"] = {k: v for k, v in e.items() if k != "per_stratum"}
            print(f"  {dname:24s} {vname:8s} {e['n_flag']:9d} {e['dis_flag']:16.3f} {e['dis_ctrl']:13.3f} {e['ratio']:6.2f} "
                  f"{e['diff']:+.3f} ± {e['diff_se']:.3f}")
        print()
    flag, s = detectors["head+kNN"]
    e = enrichment(flag, y, *validators["lexicon"])
    ps = e["per_stratum"].assign(ratio=lambda d: d.dis_flag / d.dis_ctrl.clip(lower=1e-9)).round(3)
    print("  head+kNN vs lexicon, per label and derived value:\n" + ps.to_string(index=False))
    print(f"\n  overlap: head+kNN flags that v1 also flags (same budget) {float((flag & f1).sum() / flag.sum()):.1%}")
    rows = [{"StudyInstanceUID": uids[i], "label": TARGETS[t], "derived": int(y[i, t]), "suspicion": float(s[i, t]),
             "head_rank": float(r_head[i, t]), "knn_rank": float(r_knn[i, t]),
             "lexicon": int(validators["lexicon"][0][i, t]), "qwen": int(validators["qwen"][0][i, t])}
            for i, t in zip(*np.where(flag))]
    pd.DataFrame(rows).sort_values("suspicion", ascending=False).to_csv(OUT / "label_flags_v2.csv", index=False)
    json.dump({"top_frac": a.top_frac, "summary": summary}, open(OUT / "label_flags_v2_summary.json", "w"), indent=1)
    print(f"  wrote {OUT}/label_flags_v2.csv ({len(rows)} cells) and label_flags_v2_summary.json")


if __name__ == "__main__":
    main()
