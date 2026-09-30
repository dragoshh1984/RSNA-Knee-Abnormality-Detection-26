"""Two cheap refinements of the rubric tables, built on CPU from the frozen extraction. NOT probe candidates yet.

(a) duiker_effsmall — duiker with the effusion cut-off moved from MODERATE to SMALL. ONE threshold, informed by ONE
    measured number: effusion graded SMALL is 13/22 = 59 % gold-positive while the rubric scores it 0. Compare with
    klipspringer's ~84 fitted values, which did not survive held-out scoring.
    Nothing is fitted per cell, so LOO/CV of fitted values is meaningless here. The single gold-derived degree of
    freedom is the threshold itself, so the honest analogue is a cross-fit in which the cut-off is CHOSEN on the
    training folds and applied to the held-out fold (`duiker_effsmall_cv5_gold.csv`). That prices the one df.

(b) klipspringer_pav — klipspringer with each finding's ordinal grade ladder forced non-decreasing by weighted
    pool-adjacent-violators. Adds no parameters; it only removes inversions the fit had no reason to respect
    (Fracture OLD_OR_HEALED 0.28 at n=1 under STRESS 0.44; Baker's RUPTURED under MODERATE_OR_LARGE). States outside
    the ordinal ladder (grafts, POSTOP, CHRONIC_REMOTE, RUPTURED, EDEMA_WITH_FRACTURE, NOT_MENTIONED, NS_*) keep their
    shrunk values. Fitted, so it gets the same in-sample / CV5 / LOO treatment as klipspringer.

Usage: uv run python scripts/labels_label_variants.py [--k 4.0] [--cv 5]
Then:  uv run python scripts/labels_gold_check.py --boot 2000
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

import labels_qwen38_prompt as P  # noqa: E402
from labels_klipspringer import prior_of, state_of  # noqa: E402
from labels_qwen38_tables import cell_features, duiker_cell, load_records  # noqa: E402

DIR = REPO / "cache" / "labels_qwen38_rubric_v1"
EFF_CUT_SMALL = ["SMALL", "MODERATE", "LARGE"]
_MEN_LADDER = ["INTACT", "DEGENERATION_NO_SURFACE", "TEAR", "COMPLEX_OR_DISPLACED"]
_OA_LADDER = ["NONE", "LOW_GRADE_OR_SMALL", "HIGH_GRADE_1CM_PLUS"]
LADDER = {  # ordinal severity order per finding; states not listed keep their unconstrained value
    "ACL": ["INTACT", "SPRAIN_OR_MUCOID", "LOW_GRADE_PARTIAL", "HIGH_GRADE_PARTIAL", "COMPLETE"],
    "MCL": ["INTACT", "GRADE1_SPRAIN", "GRADE2_PARTIAL", "GRADE3_COMPLETE"],
    "Medial Meniscus": _MEN_LADDER, "Lateral Meniscus": _MEN_LADDER,
    "Medial OA": _OA_LADDER, "Lateral OA": _OA_LADDER, "PF OA": _OA_LADDER,
    "Effusion": ["NONE_OR_PHYSIOLOGIC", "SMALL", "MODERATE", "LARGE"],
    "Synovitis": ["NONE", "MILD", "MODERATE", "SEVERE"],
    "Baker's": ["NONE", "SMALL", "MODERATE_OR_LARGE"],
    "Contusion": ["NONE", "DEGENERATIVE_OR_REACTIVE_EDEMA", "TRAUMATIC_CONTUSION"],
    "Fracture": ["NONE", "OLD_OR_HEALED", "STRESS_OR_INSUFFICIENCY", "ACUTE"],
}
COLS = ["StudyInstanceUID"] + [x for f in P.FINDINGS for x in (f, f + "__conf", f + "__verdict")]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pav(values: list[float], weights: list[float]) -> list[float]:
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence in weighted squared error."""
    blocks = [[v, w] for v, w in zip(values, weights)]      # [mean, weight]
    sizes = [1] * len(blocks)
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] <= blocks[i + 1][0] + 1e-12:
            i += 1
            continue
        v0, w0 = blocks[i]
        v1, w1 = blocks[i + 1]
        w = w0 + w1
        blocks[i] = [(v0 * w0 + v1 * w1) / w, w]
        sizes[i] += sizes[i + 1]
        del blocks[i + 1], sizes[i + 1]
        if i > 0:
            i -= 1
    out: list[float] = []
    for (v, _), s in zip(blocks, sizes):
        out += [v] * s
    return out


def fit_map(n: dict, pos: dict, k: float, drop: dict | None = None, monotone: bool = False) -> dict:
    """{(finding, state): shrunk P(gold+)}. ``drop`` subtracts held-out counts; ``monotone`` applies PAV per ladder."""
    keys = set(n) | set(drop or {})
    out = {}
    for (f, s) in keys:
        nn = n.get((f, s), 0) - (drop or {}).get((f, s), (0, 0))[0]
        pp = pos.get((f, s), 0) - (drop or {}).get((f, s), (0, 0))[1]
        out[(f, s)] = (k * prior_of(f, s) + pp) / (k + nn)
    if monotone:
        for f, ladder in LADDER.items():
            present = [s for s in ladder if (f, s) in out]
            if len(present) < 2:
                continue
            w = [k + n.get((f, s), 0) - (drop or {}).get((f, s), (0, 0))[0] for s in present]
            for s, v in zip(present, pav([out[(f, s)] for s in present], w)):
                out[(f, s)] = v
    return out


def val(fmap: dict, f: str, s: str) -> float:
    """Value for a state, falling back to the rubric prior. The corpus contains states the 58 gold studies never
    exhibit (e.g. Medial Meniscus / NS_NEGATED); those are unestimable, so they sit at the prior."""
    return fmap.get((f, s), prior_of(f, s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DIR / "raw.jsonl")
    ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=DIR)
    args = ap.parse_args()

    recs, info = load_records(args.raw)
    train = pd.read_csv(REPO / "data" / "train.csv")
    gold = train.set_index("StudyInstanceUID")[P.FINDINGS]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    known = {r["uid"] for r in recs}
    gold = gold[[u in known for u in gold.index]]

    # ---------------------------------------------------------------- (a) duiker with the effusion cut at SMALL
    rows, eff_state, mentioned = [], {}, {}
    for r in recs:
        row = {"StudyInstanceUID": r["uid"]}
        mentioned[r["uid"]] = {}
        for f in P.FINDINGS:
            cut = EFF_CUT_SMALL if f == "Effusion" else None
            c = cell_features(f, r["findings"][f], cut=cut)
            s, conf, verdict = duiker_cell(c)
            row[f], row[f + "__conf"], row[f + "__verdict"] = s, conf, verdict
            mentioned[r["uid"]][f] = c["p_not_mentioned"] <= 0.5
            if f == "Effusion":
                eff_state[r["uid"]] = c
        rows.append(row)
    eff_tab = pd.DataFrame(rows)[COLS]
    eff_tab.to_csv(args.out_dir / "duiker_effsmall.csv", index=False)

    # Cross-fit that prices the single degree of freedom: pick the effusion cut on the training folds, apply to the
    # held-out fold. Every other finding is identical to duiker, so only the effusion column can move.
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(gold))
    fold_of = {u: int(order[i] % args.cv) for i, u in enumerate(gold.index)}
    cand = {"rubric_MODERATE": None, "SMALL": EFF_CUT_SMALL}
    eff_by_cut = {name: {u: duiker_cell(cell_features("Effusion", next(r for r in recs if r["uid"] == u)["findings"]
                                                      ["Effusion"], cut=c))[0] for u in gold.index}
                  for name, c in cand.items()}
    picked, cv_eff = {}, {}
    y_eff = gold["Effusion"].to_numpy()
    for kf in range(args.cv):
        tr = [i for i, u in enumerate(gold.index) if fold_of[u] != kf]
        best, best_auc = None, -1.0
        for name in cand:
            s = np.array([eff_by_cut[name][u] for u in gold.index])[tr]
            a = auc(y_eff[tr], s)
            if not np.isnan(a) and a > best_auc:
                best, best_auc = name, a
        picked[kf] = best
        for u in gold.index:
            if fold_of[u] == kf:
                cv_eff[u] = eff_by_cut[best][u]
    eff_idx = eff_tab.set_index("StudyInstanceUID")
    cv_rows = []
    for u in gold.index:
        row = {"StudyInstanceUID": u}
        for f in P.FINDINGS:
            row[f] = cv_eff[u] if f == "Effusion" else eff_idx.at[u, f]
            row[f + "__conf"] = eff_idx.at[u, f + "__conf"]
            row[f + "__verdict"] = eff_idx.at[u, f + "__verdict"]
        cv_rows.append(row)
    pd.DataFrame(cv_rows)[COLS].to_csv(args.out_dir / "duiker_effsmall_cv5_gold.csv", index=False)

    # ---------------------------------------------------------------- (b) klipspringer with monotone ladders
    states = {r["uid"]: {f: state_of(f, cell_features(f, r["findings"][f])) for f in P.FINDINGS} for r in recs}
    n: dict[tuple[str, str], int] = {}
    pos: dict[tuple[str, str], int] = {}
    for u in gold.index:
        for f in P.FINDINGS:
            key = (f, states[u][f])
            n[key] = n.get(key, 0) + 1
            pos[key] = pos.get(key, 0) + int(gold.at[u, f])

    full = fit_map(n, pos, args.k, monotone=True)

    def write(path: Path, uids, value_of) -> None:
        out = []
        for u in uids:
            row = {"StudyInstanceUID": u}
            for f in P.FINDINGS:
                row[f] = round(value_of(u, f), 4)
                row[f + "__conf"] = 0.95 if mentioned[u][f] else 0.05
                row[f + "__verdict"] = states[u][f]
            out.append(row)
        pd.DataFrame(out)[COLS].to_csv(path, index=False)

    write(args.out_dir / "klipspringer_pav.csv", list(states), lambda u, f: val(full, f, states[u][f]))

    loo_cache = {}
    def loo_value(u: str, f: str) -> float:
        key = (u,)
        if key not in loo_cache:
            drop = {(ff, states[u][ff]): (1, int(gold.at[u, ff])) for ff in P.FINDINGS}
            loo_cache[key] = fit_map(n, pos, args.k, drop=drop, monotone=True)
        return val(loo_cache[key], f, states[u][f])
    write(args.out_dir / "klipspringer_pav_loo_gold.csv", list(gold.index), loo_value)

    fold_maps = {}
    for kf in range(args.cv):
        drop: dict[tuple[str, str], tuple[int, int]] = {}
        for u in gold.index:
            if fold_of[u] != kf:
                continue
            for f in P.FINDINGS:
                key = (f, states[u][f])
                dn, dp = drop.get(key, (0, 0))
                drop[key] = (dn + 1, dp + int(gold.at[u, f]))
        fold_maps[kf] = fit_map(n, pos, args.k, drop=drop, monotone=True)
    write(args.out_dir / "klipspringer_pav_cv5_gold.csv", list(gold.index),
          lambda u, f: val(fold_maps[fold_of[u]], f, states[u][f]))

    inversions = {f: [(a, b) for a, b in zip(LADDER[f], LADDER[f][1:])
                      if (f, a) in full and (f, b) in full and full[(f, a)] > full[(f, b)] + 1e-9]
                  for f in LADDER}
    summary = {"k": args.k, "cv": args.cv, "seed": args.seed, "prompt_hash": info["prompt_hash"],
               "effusion_cut_picked_per_fold": picked,
               "effusion_positive_rate": {"rubric_MODERATE": round(float(np.mean([eff_by_cut["rubric_MODERATE"][u]
                                                                                 for u in gold.index])), 4),
                                          "SMALL": round(float(np.mean([eff_by_cut["SMALL"][u] for u in gold.index])), 4)},
               "pav_ladders": {f: {s: round(full[(f, s)], 4) for s in LADDER[f] if (f, s) in full} for f in LADDER},
               "inversions_remaining_after_pav": {f: v for f, v in inversions.items() if v}}
    (args.out_dir / "label_variants_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote duiker_effsmall.csv, duiker_effsmall_cv5_gold.csv, klipspringer_pav*.csv, "
          f"label_variants_summary.json  (gold {len(gold)})")
    print("effusion cut chosen per fold:", picked)
    for f in ("Effusion", "Fracture", "Baker's", "ACL"):
        print(f"  PAV {f:10s}", {s: round(full[(f, s)], 3) for s in LADDER[f] if (f, s) in full})


if __name__ == "__main__":
    main()
