"""Pick the NON-gold prompt-development set for the Qwen3.8 rubric extraction (labels_qwen38_rubric_v1).

Gold studies (all 12 labels filled in data/train.csv) are excluded before anything else, so the prompt is
never designed against a report whose image read we score on later.

Stratification: a per-language quota (crude script + stopword language guess, the same one
alignment_audit.py uses, plus Greek/Cyrillic script detection), then a greedy, seeded cover of strata that
the prompt must handle: published-v2 YES on the rarer findings, and lexicon hits for hedges, ACL grafts,
sprains, fractures and degeneration. Deterministic given --seed.

Usage: uv run python scripts/labels_qwen38_devset.py [--seed 2026] [--show]
Output: cache/labels_qwen38_rubric_v1/dev_uids.json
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
import re  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alignment_audit import guess_lang  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
V2 = Path("/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")
OUT = REPO / "cache" / "labels_qwen38_rubric_v1" / "dev_uids.json"
QUOTA = {"en": 8, "es": 5, "tr": 5, "el": 4, "de": 3, "cyr": 3, "nl": 2, "it": 2, "fr": 2, "pt": 1, "?": 1}
LEXICON = {
    "hedge": r"possibl|probabl|cannot be excluded|not excluded|suspici|may represent|posibl|no se puede descartar|"
             r"sospech|olas|şüphe|düşündür|muhtemel|fraglich|verdacht|wahrscheinlich|nicht auszuschlie|πιθαν|ενδεχ|"
             r"вероятн|възможн|mogelijk|waarschijnlijk|sospett|évoqu|suspect|provável",
    "graft": r"graft|reconstruct|plast|greft|rekonstr|μόσχευμ|πλαστικ|присадк|пластик",
    "sprain": r"sprain|esguince|burkul|zerrung|distors|διάστρεμ|διάτασ|разтягане|verrek|entorse",
    "fracture": r"fractur|fraktur|kırık|κάταγ|фрактур|breuk|frattur",
    "degen": r"degenerat|dejenera|μυξοειδ|εκφυλ|дегенер|mucoid|mukoid|myxoid",
}
V2_YES_STRATA = ["ACL", "MCL", "Synovitis", "Baker's", "Contusion", "Fracture", "Lateral OA"]


def language(texts: list[str]) -> list[str]:
    guess = guess_lang(texts)
    out = []
    for t, g in zip(texts, guess):
        if re.search(r"[Ͱ-Ͽ]", t):
            out.append("el")
        elif re.search(r"[Ѐ-ӿ]", t):
            out.append("cyr")
        else:
            out.append(str(g))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--show", action="store_true", help="print the chosen reports (non-gold only)")
    args = ap.parse_args()

    train = pd.read_csv(REPO / "data" / "train.csv")
    gold = train[TARGETS].notna().all(axis=1)
    ng = train[~gold].reset_index(drop=True)
    ng["lang"] = language(ng["Report"].fillna("").tolist())
    v2 = pd.read_csv(V2).set_index("StudyInstanceUID")
    verd = v2.loc[ng["StudyInstanceUID"], [t + "__verdict" for t in TARGETS]].reset_index(drop=True)

    strata = pd.DataFrame(index=ng.index)
    for name, pat in LEXICON.items():
        strata[name] = ng["Report"].str.contains(pat, case=False, regex=True)
    for t in V2_YES_STRATA:
        strata[f"v2yes_{t}"] = verd[t + "__verdict"].eq("YES")

    rng = np.random.default_rng(args.seed)
    chosen: list[int] = []
    for lang, quota in QUOTA.items():
        pool = list(rng.permutation(np.flatnonzero(ng["lang"].eq(lang).to_numpy())))
        # Too-long reports make a poor dev read; the tail above ~2500 chars is ~5 %.
        pool = [i for i in pool if 150 < len(ng.at[i, "Report"]) < 2500]
        covered = strata.loc[chosen].any(axis=0) if chosen else pd.Series(False, index=strata.columns)
        for _ in range(quota):
            gain = [(int((strata.loc[i] & ~covered).sum()), -k, i) for k, i in enumerate(pool) if i not in chosen]
            if not gain:
                break
            _, _, best = max(gain)
            chosen.append(best)
            covered = covered | strata.loc[best]

    sel = ng.loc[chosen]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": args.seed, "quota": QUOTA, "n": len(sel),
                               "uids": sel["StudyInstanceUID"].tolist(),
                               "lang": sel["lang"].tolist()}, indent=1))
    print(f"wrote {OUT} ({len(sel)} non-gold reports)")
    print("strata covered:", strata.loc[chosen].sum(axis=0).to_dict())
    if args.show:
        for k, (_, r) in enumerate(sel.iterrows()):
            vv = {t: verd.at[r.name, t + "__verdict"] for t in TARGETS}
            print(f"\n##### dev{k:02d} [{r['lang']}] {r['StudyInstanceUID'][-8:]} v2={vv}\n{r['Report']}")


if __name__ == "__main__":
    main()
