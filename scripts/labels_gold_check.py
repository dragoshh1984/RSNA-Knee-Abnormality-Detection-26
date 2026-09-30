"""Gold check of the Qwen3.8 rubric label tables (labels_qwen38_rubric_v1) against the 58 image-read gold studies.

RUN ONLY AFTER THE PROMPT IS FROZEN: refuses unless cache/labels_qwen38_rubric_v1/prompt_freeze.json exists and its
hash equals the hash stamped on every raw.jsonl record.

Reports, per table (nilgai / duiker / certainty_soft) against the published v2 table:
  - per-finding and macro ROC AUC on the gold studies present in both tables (v2 reference ~0.870 on 57);
  - paired study-level bootstrap (default 2,000) of macro AUC(table) - AUC(v2): mean, 95 % CI, P(delta <= 0);
  - AUC on pairs untied in BOTH tables (pos/neg pairs where neither table ties), per finding and macro;
  - P(gold+ | state) with Wilson 95 % intervals for each table's verdict, and for the certainty and grade argmax;
  - diagnostics: AUC of soft certainty alone and of P_cut alone.
Plus Cohen's kappa vs the v2 verdicts on ALL studies, per report language (LLM-emitted ISO code; languages with
< 30 reports pooled as "other"): nilgai 3-class (POS->YES, NEG->NO, HEDGED/NOT_MENTIONED->UNK) and duiker binary
(POS vs v2 YES).

Usage: uv run python scripts/labels_gold_check.py [--boot 2000]
Output: outputs/labels/qwen38_rubric_v1_gold_check.json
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import labels_qwen38_prompt as P  # noqa: E402
from labels_qwen38_tables import build_tables, load_records  # noqa: E402

V2 = Path("/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")
DIR = REPO / "cache" / "labels_qwen38_rubric_v1"
OUT = REPO / "outputs" / "labels" / "qwen38_rubric_v1_gold_check.json"
T = P.FINDINGS


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro(Y: np.ndarray, S: np.ndarray, idx: np.ndarray | None = None) -> tuple[float, list[float]]:
    """Macro AUC over the findings that have both classes present. A resample can leave none of them defined
    (common when the gold set is small), so that case returns NaN explicitly rather than warning on an empty slice."""
    if idx is not None:
        Y, S = Y[idx], S[idx]
    per = [auc(Y[:, j], S[:, j]) for j in range(Y.shape[1])]
    ok = [v for v in per if not np.isnan(v)]
    return (float(np.mean(ok)) if ok else float("nan")), per


def untied_pair_auc(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), 0
    da = a[pos][:, None] - a[neg][None, :]
    db = b[pos][:, None] - b[neg][None, :]
    keep = (da != 0) & (db != 0)
    n = int(keep.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    return float((da[keep] > 0).mean()), float((db[keep] > 0).mean()), n


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"n": 0, "k": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"n": n, "k": k, "p": round(p, 4), "lo": round(float(c - h), 4), "hi": round(float(c + h), 4)}


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DIR / "raw.jsonl")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=OUT,
                    help="where the report goes. Point it elsewhere for a dry run on a partial raw.jsonl, so a "
                         "partial result can never be mistaken for the real one at the default path")
    args = ap.parse_args()
    out_path = args.out

    freeze = DIR / "prompt_freeze.json"
    if not freeze.exists():
        raise SystemExit("prompt not frozen: refusing to score against gold")
    fz = json.loads(freeze.read_text())
    recs, info = load_records(args.raw)
    if info["prompt_hash"] != fz["prompt_hash"] or P.prompt_hash() != fz["prompt_hash"]:
        raise SystemExit(f"hash mismatch: raw {info['prompt_hash']} / code {P.prompt_hash()} / freeze {fz['prompt_hash']}")
    tables, feats = build_tables(recs)

    train = pd.read_csv(REPO / "data" / "train.csv")
    gold = train.set_index("StudyInstanceUID")[T]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    v2 = pd.read_csv(V2).set_index("StudyInstanceUID")
    tabs = {k: v.set_index("StudyInstanceUID") for k, v in tables.items()}
    # klipspringer, when it has been built. Its values are FITTED on these same gold studies, so the leave-one-out
    # table is the honest headline and the in-sample one is an upper bound; both are reported, labelled.
    for name, path in (("klipspringer_INSAMPLE", DIR / "klipspringer.csv"),
                       ("klipspringer_CV5", DIR / "klipspringer_cv5_gold.csv"),
                       ("klipspringer_LOO", DIR / "klipspringer_loo_gold.csv"),
                       # duiker_effsmall fits nothing per cell; its only gold-derived df is the threshold, which the
                       # CV5 table re-selects per fold. INSAMPLE here means "threshold chosen on all 57".
                       ("duiker_effsmall_INSAMPLE", DIR / "duiker_effsmall.csv"),
                       ("duiker_effsmall_CV5", DIR / "duiker_effsmall_cv5_gold.csv"),
                       ("klipspringer_pav_INSAMPLE", DIR / "klipspringer_pav.csv"),
                       ("klipspringer_pav_CV5", DIR / "klipspringer_pav_cv5_gold.csv"),
                       ("klipspringer_pav_LOO", DIR / "klipspringer_pav_loo_gold.csv")):
        if path.exists():
            tabs[name] = pd.read_csv(path).set_index("StudyInstanceUID")
    uids = [u for u in gold.index if u in v2.index and all(u in t.index for t in tabs.values())]
    Y = gold.loc[uids, T].to_numpy()
    S_v2 = v2.loc[uids, T].to_numpy(float)
    fe = feats.set_index(["StudyInstanceUID", "finding"])
    diag = {"cert_soft": np.array([[fe.loc[(u, f), "cert_soft"] for f in T] for u in uids]),
            "p_cut_plus_not_stated": np.array([[min(1.0, fe.loc[(u, f), "p_cut"] + fe.loc[(u, f), "p_not_stated"])
                                                for f in T] for u in uids])}

    rng = np.random.default_rng(args.seed)
    boots = rng.integers(0, len(uids), size=(args.boot, len(uids)))
    m_v2, per_v2 = macro(Y, S_v2)
    report = {"prompt_hash": fz["prompt_hash"], "raw": str(args.raw), "raw_info": info, "n_gold": int(len(gold)),
              "n_matched": len(uids), "positives_per_finding": dict(zip(T, Y.sum(0).tolist())),
              "v2": {"macro_auc": r4(m_v2), "per_finding": dict(zip(T, map(r4, per_v2)))},
              "tables": {}, "diagnostics": {}}
    bv2 = np.array([macro(Y, S_v2, b)[0] for b in boots])

    for name, t in tabs.items():
        S = t.loc[uids, T].to_numpy(float)
        m, per = macro(Y, S)
        bt = np.array([macro(Y, S, b)[0] for b in boots])
        d = bt - bv2
        dv = d[np.isfinite(d)]
        untied = {}
        for j, f in enumerate(T):
            a_t, a_v, n = untied_pair_auc(Y[:, j], S[:, j], S_v2[:, j])
            untied[f] = {"table": r4(a_t), "v2": r4(a_v), "n_pairs": n}
        verd = t.loc[uids, [f + "__verdict" for f in T]]
        state = {}
        for j, f in enumerate(T):
            state[f] = {s: wilson(int(Y[(verd[f + "__verdict"] == s).to_numpy(), j].sum()),
                                  int((verd[f + "__verdict"] == s).sum()))
                        for s in sorted(verd[f + "__verdict"].unique())}
        report["tables"][name] = {
            "macro_auc": r4(m), "per_finding": dict(zip(T, map(r4, per))),
            # A resample where no finding has both classes gives a NaN delta; dropping those keeps the CI from
            # collapsing to null, and n_boot_usable says how much of the bootstrap actually informed it.
            "delta_vs_v2": {"point": r4(m - m_v2), "boot_mean": r4(dv.mean() if dv.size else float("nan")),
                            "ci95": ([r4(np.quantile(dv, .025)), r4(np.quantile(dv, .975))] if dv.size else [None, None]),
                            "p_delta_le_0": r4((dv <= 0).mean() if dv.size else float("nan")),
                            "n_boot": args.boot, "n_boot_usable": int(dv.size)},
            "untied_pairs": {**untied,
                             "macro_table": r4(np.nanmean([v["table"] if v["table"] is not None else np.nan
                                                           for v in untied.values()])),
                             "macro_v2": r4(np.nanmean([v["v2"] if v["v2"] is not None else np.nan
                                                        for v in untied.values()]))},
            "p_gold_pos_given_verdict": state,
        }
    for name, S in diag.items():
        m, per = macro(Y, S)
        report["diagnostics"][name] = {"macro_auc": r4(m), "per_finding": dict(zip(T, map(r4, per)))}
    for key in ("cert_argmax", "grade_argmax"):
        report["diagnostics"][f"p_gold_pos_given_{key}"] = {
            f: {s: wilson(int(sum(gold.at[u, f] for u in uids if fe.loc[(u, f), key] == s)),
                          int(sum(1 for u in uids if fe.loc[(u, f), key] == s)))
                for s in sorted({fe.loc[(u, f), key] for u in uids})} for f in T}

    # kappa vs v2 verdicts on every study both cover, by report language
    lang = {r["uid"]: r.get("language") or "??" for r in recs}
    allu = [u for u in tabs["nilgai"].index if u in v2.index]
    counts = pd.Series([lang[u] for u in allu]).value_counts()
    group = {u: (lang[u] if counts[lang[u]] >= 30 else "other") for u in allu}
    nil3 = tabs["nilgai"].loc[allu, [f + "__verdict" for f in T]].replace(
        {"POS": "YES", "NEG": "NO", "HEDGED": "UNK", "NOT_MENTIONED": "UNK"})
    dk = tabs["duiker"].loc[allu, [f + "__verdict" for f in T]].eq("POS")
    v2v = v2.loc[allu, [f + "__verdict" for f in T]]
    kap = {}
    for g in sorted(set(group.values()), key=lambda x: -sum(1 for v in group.values() if v == x)):
        sel = [u for u in allu if group[u] == g]
        a = nil3.loc[sel].to_numpy().ravel()
        b = v2v.loc[sel].to_numpy().ravel()
        kap[g] = {"n_reports": len(sel),
                  "nilgai_3class_vs_v2": r4(cohen_kappa_score(a, b)),
                  "duiker_pos_vs_v2_yes": r4(cohen_kappa_score(dk.loc[sel].to_numpy().ravel(),
                                                               (v2v.loc[sel] == "YES").to_numpy().ravel())),
                  "agreement_nilgai_3class": r4((a == b).mean())}
    kap["ALL"] = {"n_reports": len(allu),
                  "nilgai_3class_vs_v2": r4(cohen_kappa_score(nil3.to_numpy().ravel(), v2v.to_numpy().ravel())),
                  "duiker_pos_vs_v2_yes": r4(cohen_kappa_score(dk.to_numpy().ravel(),
                                                               (v2v == "YES").to_numpy().ravel()))}
    kap["per_finding_all_languages"] = {
        f: {"nilgai_3class_vs_v2": r4(cohen_kappa_score(nil3[f + "__verdict"], v2v[f + "__verdict"])),
            "duiker_pos_vs_v2_yes": r4(cohen_kappa_score(dk[f + "__verdict"], v2v[f + "__verdict"] == "YES"))}
        for f in T}
    report["kappa_vs_v2_by_language"] = kap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"wrote {out_path}")
    print(f"matched gold {len(uids)}; v2 macro {m_v2:.4f}")
    for name, t in report["tables"].items():
        dv = t["delta_vs_v2"]
        print(f"  {name:15s} macro {t['macro_auc']:.4f}  delta {dv['point']:+.4f}  CI {dv['ci95']}  "
              f"untied {t['untied_pairs']['macro_table']} vs v2 {t['untied_pairs']['macro_v2']}")


if __name__ == "__main__":
    main()
