"""klipspringer: replace the hard rubric cut-off with the MEASURED P(gold+ | finding, state), Beta-shrunk.

Motivation (gold check, 2026-09-16). `duiker` applies the rubric cut-off as a hard 0/1 and scores macro AUC 0.7879
against v2's 0.8700 on the 57 gold studies. Two measured causes, neither of which is bad report reading:
  * ties — a binary table ties most pairs by construction (on pairs untied in both, duiker is 0.9537 vs v2 0.9620);
  * the cut-off is stricter than the radiologists' own reads — effusion graded SMALL is 13/22 = 59 % gold-positive,
    yet the rubric ("moderate or large") scores it 0.
klipspringer keeps the extracted states exactly as they are and only changes the VALUE attached to each state.

State of a cell (few states per finding, so 57 gold studies can actually estimate them):
    NOT_MENTIONED                      the report never discusses it
    <grade>                            the grade argmax, when it is not NOT_STATED
    NS_ASSERTED / NS_HEDGED / NS_NEGATED   grade NOT_STATED, split by the certainty argmax

Target: p = (k*prior + positives) / (k + n), with **prior = duiker's hard decision for that state** (0.85 at or above
the rubric cut-off, 0.10 below). So the rubric is the prior and gold only moves it, and a 3-study cell cannot dominate.

⚠️ CIRCULARITY. The full fit is estimated on the same 57 gold studies any gold check scores. `klipspringer.csv` (all
4,407 studies, for training) therefore carries that fit, while `klipspringer_loo_gold.csv` holds leave-one-out values
for the gold studies: the mapping used for study i never saw study i. The LOO number is the honest one; the in-sample
number is an upper bound. Only a training/LB probe actually arbitrates.

Usage: uv run python scripts/labels_klipspringer.py [--k 4.0]
Outputs (cache/labels_qwen38_rubric_v1/): klipspringer.csv, klipspringer_loo_gold.csv, klipspringer_mapping.json
Masking is unchanged, so reuse `nilgai_mask_cell_weights.csv` (states and mention handling are identical).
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

import labels_qwen38_prompt as P  # noqa: E402
from labels_qwen38_tables import cell_features, load_records  # noqa: E402

DIR = REPO / "cache" / "labels_qwen38_rubric_v1"
PRIOR_POS, PRIOR_NEG = 0.85, 0.10


def state_of(finding: str, c: dict) -> str:
    if c["p_not_mentioned"] > 0.5:
        return "NOT_MENTIONED"
    if c["grade_argmax"] != "NOT_STATED":
        return c["grade_argmax"]
    if c["cert_argmax"] in ("DEFINITE", "LIKELY"):
        return "NS_ASSERTED"
    return "NS_HEDGED" if c["cert_argmax"] == "POSSIBLE" else "NS_NEGATED"


def prior_of(finding: str, state: str) -> float:
    """duiker's hard decision for this state: the rubric cut-off, plus its NOT_STATED fallback to certainty."""
    if state in P.RUBRIC_POSITIVE[finding] or state == "NS_ASSERTED":
        return PRIOR_POS
    return PRIOR_NEG


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DIR / "raw.jsonl")
    ap.add_argument("--k", type=float, default=4.0, help="Beta pseudo-counts on the rubric prior")
    ap.add_argument("--out-dir", type=Path, default=DIR)
    ap.add_argument("--cv", type=int, default=5, help="folds for the cross-fit estimate (0 disables)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    recs, info = load_records(args.raw)
    states = {}          # uid -> {finding: state}
    mentioned = {}       # uid -> {finding: bool}
    for r in recs:
        states[r["uid"]] = {}
        mentioned[r["uid"]] = {}
        for f in P.FINDINGS:
            c = cell_features(f, r["findings"][f])
            states[r["uid"]][f] = state_of(f, c)
            mentioned[r["uid"]][f] = c["p_not_mentioned"] <= 0.5

    train = pd.read_csv(REPO / "data" / "train.csv")
    gold = train.set_index("StudyInstanceUID")[P.FINDINGS]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    gold = gold[[u in states for u in gold.index]]

    # counts per (finding, state) over the gold studies
    n: dict[tuple[str, str], int] = {}
    pos: dict[tuple[str, str], int] = {}
    for u in gold.index:
        for f in P.FINDINGS:
            key = (f, states[u][f])
            n[key] = n.get(key, 0) + 1
            pos[key] = pos.get(key, 0) + int(gold.at[u, f])

    def fitted(f: str, s: str, drop_y: int | None = None) -> float:
        """Shrunk P(gold+ | f, s). ``drop_y`` removes one study's own contribution (leave-one-out)."""
        key = (f, s)
        nn, pp = n.get(key, 0), pos.get(key, 0)
        if drop_y is not None:
            nn, pp = nn - 1, pp - drop_y
        return (args.k * prior_of(f, s) + pp) / (args.k + nn)

    cols = ["StudyInstanceUID"] + [x for f in P.FINDINGS for x in (f, f + "__conf", f + "__verdict")]

    rows = []
    for uid, st in states.items():
        row = {"StudyInstanceUID": uid}
        for f in P.FINDINGS:
            row[f] = round(fitted(f, st[f]), 4)
            row[f + "__conf"] = 0.95 if mentioned[uid][f] else 0.05
            row[f + "__verdict"] = st[f]
        rows.append(row)
    table = pd.DataFrame(rows)[cols]
    table.to_csv(args.out_dir / "klipspringer.csv", index=False)

    loo_rows = []
    for u in gold.index:
        row = {"StudyInstanceUID": u}
        for f in P.FINDINGS:
            row[f] = round(fitted(f, states[u][f], drop_y=int(gold.at[u, f])), 4)
            row[f + "__conf"] = 0.95 if mentioned[u][f] else 0.05
            row[f + "__verdict"] = states[u][f]
        loo_rows.append(row)
    pd.DataFrame(loo_rows)[cols].to_csv(args.out_dir / "klipspringer_loo_gold.csv", index=False)

    # Cross-fit: same idea as LOO but holding out a whole fold, which is the LESS distorted of the two honest
    # estimates. With LOO, dropping study i from its own state moves that state's value away from i's label, so every
    # study sharing the state is anti-ordered; the effect shrinks as the held-out block grows. Measured on oribi:
    # LOO 0.796 vs 5-fold 0.830. Both are biased DOWN, so LOO <= CV <= in-sample brackets the truth.
    if args.cv > 1:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(gold))
        fold_of = {u: int(order[i] % args.cv) for i, u in enumerate(gold.index)}
        fn: dict[tuple[str, str, int], int] = {}
        fp: dict[tuple[str, str, int], int] = {}
        for u in gold.index:
            for f in P.FINDINGS:
                key = (f, states[u][f], fold_of[u])
                fn[key] = fn.get(key, 0) + 1
                fp[key] = fp.get(key, 0) + int(gold.at[u, f])
        cv_rows = []
        for u in gold.index:
            row = {"StudyInstanceUID": u}
            for f in P.FINDINGS:
                s, k_ = states[u][f], fold_of[u]
                nn = n.get((f, s), 0) - fn.get((f, s, k_), 0)
                pp = pos.get((f, s), 0) - fp.get((f, s, k_), 0)
                row[f] = round((args.k * prior_of(f, s) + pp) / (args.k + nn), 4)
                row[f + "__conf"] = 0.95 if mentioned[u][f] else 0.05
                row[f + "__verdict"] = s
            cv_rows.append(row)
        pd.DataFrame(cv_rows)[cols].to_csv(args.out_dir / "klipspringer_cv5_gold.csv", index=False)

    small = {f: sum(1 for u in gold.index if n.get((f, states[u][f]), 0) <= 3) for f in P.FINDINGS}
    mapping = {"k": args.k, "n_gold": int(len(gold)), "cv_folds": args.cv, "cv_seed": args.seed,
               "gold_cells_in_states_with_n_le_3": small, "prior": {"at_or_above_cut": PRIOR_POS, "below": PRIOR_NEG},
               "prompt_hash": info["prompt_hash"], "per_finding": {}}
    for f in P.FINDINGS:
        seen = sorted({s for (ff, s) in n if ff == f})
        mapping["per_finding"][f] = {
            s: {"n": n[(f, s)], "gold_pos": pos[(f, s)], "prior": prior_of(f, s), "fitted": round(fitted(f, s), 4),
                "raw": round(pos[(f, s)] / n[(f, s)], 4)} for s in seen}
    (args.out_dir / "klipspringer_mapping.json").write_text(json.dumps(mapping, indent=1))

    print(f"wrote {args.out_dir / 'klipspringer.csv'} ({len(table)} studies), "
          f"{args.out_dir / 'klipspringer_loo_gold.csv'} ({len(loo_rows)} gold), klipspringer_mapping.json")
    print(f"k={args.k}  gold={len(gold)}  prompt {info['prompt_hash'][:12]}")
    for f in ("Effusion", "ACL", "MCL", "Synovitis", "Baker's", "Fracture"):
        cells = mapping["per_finding"][f]
        print(f"  {f:10s} " + "  ".join(f"{s}:{v['fitted']:.2f}(n{v['n']},{v['gold_pos']})" for s, v in cells.items()))


if __name__ == "__main__":
    main()
