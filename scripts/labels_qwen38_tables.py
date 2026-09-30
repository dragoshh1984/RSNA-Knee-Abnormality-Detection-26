"""Build label tables from the Qwen3.8 rubric extraction (cache/labels_qwen38_rubric_v1/raw.jsonl).

All tables use the PUBLISHED schema (per finding: score, ``<F>__conf``, ``<F>__verdict``), so they plug into
``load_targets(table=...)`` / ``--train-label-table`` unchanged. Studies whose record failed to parse are left out
(a table that does not cover a study keeps the default target under --train-label-table).

(a) nilgai.csv       CheXpert-4 from the certainty ARGMAX: POS = DEFINITE/LIKELY (0.90, conf 0.95),
                     HEDGED = POSSIBLE (0.50, conf 0.50), NEG = UNLIKELY/ABSENT (0.10, conf 0.85),
                     NOT_MENTIONED (P(NOT_MENTIONED) > 0.5) -> 0.10 with conf 0 and verdict NOT_MENTIONED.
(b) duiker.csv       hard rubric target from the GRADE distribution: mass at/above the cut-off vs below it vs
                     NOT_STATED; if NOT_STATED holds the most mass, fall back to certainty (POS iff DEFINITE/LIKELY).
                     A cell whose certainty argmax is UNLIKELY/ABSENT is NEG whatever the grade. Values 1/0;
                     conf 0.95 POS, 0.85 NEG, 0.05 for NEG cells that were NOT_MENTIONED.
(c) certainty_soft.csv  continuous: soft certainty (sum p_k s_k, s = 1/.8/.5/.2/0) x P_cut, where
                     P_cut = P(grade in cut-off levels) + P(NOT_STATED) (NOT_STATED defers to certainty).
                     conf 0.95 if mentioned, 0.05 if not.
(d) per_cell_long.parquet  one row per (study, finding, field, option): prob, argmax, raw allowed mass, evidence,
                     language (needs pyarrow: run with ``uv run --with pyarrow``).
(e) nilgai_mask_cell_weights.csv  StudyInstanceUID,label,mult=0 for NOT_MENTIONED cells, for ``--cell-weights``.

MASKING NOTE. ``load_targets`` turns conf into a loss weight 0.25 + 0.75*conf, so conf 0 is weight 0.25, NOT a
mask. And ``--train-label-table`` replaces only the TARGETS: weights still come from the default (published)
table, so a table's __conf is ignored there. To actually mask NOT_MENTIONED cells, pass (e) as
``--cell-weights`` together with ``--train-label-table nilgai.csv``. (e) skips gold studies (their gold labels
are real) and skips studies whose 12 cells would all be zero (``apply_cell_weights`` refuses those because it
would change the split); both counts are printed and written to tables_summary.json.

Usage: uv run --with pyarrow python scripts/labels_qwen38_tables.py [--raw cache/labels_qwen38_rubric_v1/raw.jsonl]
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import labels_qwen38_prompt as P  # noqa: E402

OUT_DIR = REPO / "cache" / "labels_qwen38_rubric_v1"
POS_CERT = {"DEFINITE", "LIKELY"}
NEG_CERT = {"UNLIKELY", "ABSENT"}


def load_records(path: Path) -> tuple[list[dict], dict]:
    recs, info = [], Counter()
    hashes = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        hashes.add(r["prompt_hash"])
        info["records"] += 1
        if "findings" not in r:
            info["parse_failed"] += 1
            continue
        for fl in r["flags"]:
            info["flag_" + fl.split(":")[0]] += 1
        recs.append(r)
    if len(hashes) != 1:
        raise ValueError(f"{path} mixes prompt hashes: {sorted(hashes)}")
    return recs, {"prompt_hash": hashes.pop(), **info}


def cell_features(f: str, e: dict, cut: list[str] | None = None) -> dict:
    """Everything the three tables need for one (study, finding) cell.

    ``cut`` overrides which grade levels count as positive (default: the rubric cut-off). Used by the
    effusion-cut-at-SMALL variant, where gold says SMALL is already 59 % positive.
    """
    cert = e["certainty"]["dist"]
    grade = e["grade"]["dist"]
    cut = set(cut if cut is not None else P.RUBRIC_POSITIVE[f])
    p_pos = sum(p for g, p in grade.items() if g in cut)
    p_ns = grade.get("NOT_STATED", 0.0)
    p_neg = 1.0 - p_pos - p_ns
    cert_arg = max(cert, key=cert.get)
    return {
        "p_not_mentioned": e["mention"]["dist"]["NOT_MENTIONED"],
        "cert_argmax": cert_arg,
        "cert_soft": e["certainty"]["soft"],
        "p_cut": p_pos, "p_not_stated": p_ns, "p_below": p_neg,
        "grade_argmax": max(grade, key=grade.get),
    }


def nilgai_cell(c: dict) -> tuple[float, float, str]:
    if c["p_not_mentioned"] > 0.5:
        return 0.10, 0.0, "NOT_MENTIONED"
    if c["cert_argmax"] in POS_CERT:
        return 0.90, 0.95, "POS"
    if c["cert_argmax"] == "POSSIBLE":
        return 0.50, 0.50, "HEDGED"
    return 0.10, 0.85, "NEG"


def duiker_cell(c: dict) -> tuple[float, float, str]:
    nm = c["p_not_mentioned"] > 0.5
    if c["cert_argmax"] in NEG_CERT:
        pos = False
    elif c["p_not_stated"] >= max(c["p_cut"], c["p_below"]):
        pos = c["cert_argmax"] in POS_CERT
    else:
        pos = c["p_cut"] > c["p_below"]
    if pos:
        return 1.0, 0.95, "POS"
    return 0.0, (0.05 if nm else 0.85), ("NEG_NOT_MENTIONED" if nm else "NEG")


def soft_cell(c: dict) -> tuple[float, float, str]:
    score = c["cert_soft"] * min(1.0, c["p_cut"] + c["p_not_stated"])
    return round(score, 6), (0.05 if c["p_not_mentioned"] > 0.5 else 0.95), "SOFT"


BUILDERS = {"nilgai": nilgai_cell, "duiker": duiker_cell, "certainty_soft": soft_cell}


def build_tables(recs: list[dict]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """-> ({table name: published-schema frame}, per-cell feature frame)."""
    rows = {name: [] for name in BUILDERS}
    feats = []
    for r in recs:
        out = {name: {"StudyInstanceUID": r["uid"]} for name in BUILDERS}
        for f in P.FINDINGS:
            c = cell_features(f, r["findings"][f])
            feats.append({"StudyInstanceUID": r["uid"], "finding": f, "language": r.get("language"), **c})
            for name, fn in BUILDERS.items():
                s, conf, verdict = fn(c)
                out[name][f], out[name][f + "__conf"], out[name][f + "__verdict"] = s, conf, verdict
        for name in BUILDERS:
            rows[name].append(out[name])
    cols = ["StudyInstanceUID"] + [x for f in P.FINDINGS for x in (f, f + "__conf", f + "__verdict")]
    return {name: pd.DataFrame(v)[cols] for name, v in rows.items()}, pd.DataFrame(feats)


def long_frame(recs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in recs:
        for f in P.FINDINGS:
            e = r["findings"][f]
            for field in ("mention", "certainty", "grade", "acuity"):
                if field not in e:
                    continue
                d = e[field]
                for opt, p in d["dist"].items():
                    rows.append((r["uid"], r.get("language"), f, field, opt, p, opt == d["value"], d["mass"],
                                 e["evidence"]))
    return pd.DataFrame(rows, columns=["StudyInstanceUID", "language", "finding", "field", "option", "prob",
                                       "argmax", "raw_allowed_mass", "evidence"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=OUT_DIR / "raw.jsonl")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    recs, info = load_records(args.raw)
    tables, feats = build_tables(recs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"raw": str(args.raw), **info, "n_studies": len(recs), "tables": {}}
    for name, df in tables.items():
        path = args.out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        verd = df[[f + "__verdict" for f in P.FINDINGS]]
        summary["tables"][name] = {
            "path": str(path),
            "verdict_counts": {f: verd[f + "__verdict"].value_counts().to_dict() for f in P.FINDINGS},
            "mean_score": {f: round(float(df[f].mean()), 4) for f in P.FINDINGS},
        }
        print(f"wrote {path}  ({len(df)} studies)")

    long_frame(recs).to_parquet(args.out_dir / "per_cell_long.parquet", index=False)
    print(f"wrote {args.out_dir / 'per_cell_long.parquet'}")

    train = pd.read_csv(REPO / "data" / "train.csv")
    gold_uids = set(train.loc[train[P.FINDINGS].notna().all(axis=1), "StudyInstanceUID"])
    nm = tables["nilgai"].set_index("StudyInstanceUID")[[f + "__verdict" for f in P.FINDINGS]].eq("NOT_MENTIONED")
    all_nm = nm.all(axis=1)
    mask = [(u, f, 0.0) for u, row in nm.iterrows() if u not in gold_uids and not all_nm[u]
            for f in P.FINDINGS if row[f + "__verdict"]]
    pd.DataFrame(mask, columns=["StudyInstanceUID", "label", "mult"]).to_csv(
        args.out_dir / "nilgai_mask_cell_weights.csv", index=False)
    summary["mask"] = {"cells_masked": len(mask), "studies_skipped_all_not_mentioned": int(all_nm.sum()),
                       "gold_studies_skipped": len(gold_uids & set(nm.index))}
    # Silence must never become a positive target, and must always stay maskable. Unmentioned cells carry
    # certainty ABSENT (the model has no other way to answer), so every table keys negativity and masking on
    # `mention`, never on certainty: nilgai gives them conf 0 and verdict NOT_MENTIONED, duiker gives them the
    # distinct verdict NEG_NOT_MENTIONED with conf 0.05, certainty_soft gives score 0 with conf 0.05. This matters
    # because in gold, unmentioned synovitis is positive ~34 % of the time while explicit "no synovitis" is ~0 %.
    nm_mask = feats["p_not_mentioned"] > 0.5
    nm_idx = set(zip(feats.loc[nm_mask, "StudyInstanceUID"], feats.loc[nm_mask, "finding"]))
    for name, df in tables.items():
        ix = df.set_index("StudyInstanceUID")
        bad = [(u, f) for (u, f) in nm_idx if ix.at[u, f] > 0.5]
        if bad:
            raise AssertionError(f"{name}: {len(bad)} NOT_MENTIONED cells carry a positive target, e.g. {bad[:3]}")
        confs = {round(float(ix.at[u, f + "__conf"]), 3) for (u, f) in list(nm_idx)[:2000]}
        if max(confs, default=0.0) > 0.25:
            raise AssertionError(f"{name}: NOT_MENTIONED cells have conf {sorted(confs)[-3:]}, too high to mask")
    summary["not_mentioned"] = {
        "cells": int(nm_mask.sum()),
        "per_finding": feats[nm_mask]["finding"].value_counts().to_dict(),
        "checked": "no table gives a NOT_MENTIONED cell a positive target; all keep conf <= 0.25 so --cell-weights "
                   "can zero them",
        "WARNING": "training on any of these tables WITHOUT --cell-weights nilgai_mask_cell_weights.csv makes every "
                   "unmentioned cell a hard negative. For synovitis that is 84 % of the corpus, and gold says ~34 % "
                   "of those are positive.",
    }
    summary["cells"] = {"cert_argmax": feats["cert_argmax"].value_counts().to_dict(),
                        "possible_but_grade_at_cut": int(((feats["cert_argmax"] == "POSSIBLE")
                                                          & (feats["p_cut"] > feats["p_below"])
                                                          & (feats["p_cut"] > feats["p_not_stated"])).sum())}
    (args.out_dir / "tables_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "tables"}, indent=1))


if __name__ == "__main__":
    main()
