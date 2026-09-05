"""Freeze the k=5 CV split, grouped the way the baseline kernel groups its holdout.

Some reports are byte-identical across studies (a template read for an unremarkable knee),
so every study sharing a report receives the same derived target vector. Splitting such a
group across the divide scores a model on a target whose source it trained on. The kernel
therefore assigns by a hash of the report text, and this file generalises that same rule
from one holdout to five folds:

    fold(study) = int(md5(report_text)[:8], 16) % 5

so **fold 0 is exactly the kernel's holdout**, and any number we compute on fold 0 is
directly comparable to the `holdout` figures in its manifest.

The assignment is a pure function of the report text — md5 is deterministic and takes no
seed — so there is no seed to record and the split is reproducible from this rule alone.
Studies whose report is missing fall back to hashing their StudyInstanceUID, matching the
kernel's `rep.get(s, s)`.

Usage:  uv run python scripts/make_folds.py
Output: cache/folds_k5_reporthash.csv  (StudyInstanceUID, fold, report_group)
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import pandas as pd

PROJECT = Path(__file__).parent.parent
TRAIN_CSV = PROJECT / "data" / "train.csv"
OUT = PROJECT / "cache" / "folds_k5_reporthash.csv"
K = 5


def main() -> None:
    df = pd.read_csv(TRAIN_CSV, usecols=["StudyInstanceUID", "Report"])
    rep = df.set_index("StudyInstanceUID")["Report"].fillna("")

    digest = {s: hashlib.md5(rep.get(s, s).encode()).hexdigest() for s in df["StudyInstanceUID"]}
    out = pd.DataFrame({
        "StudyInstanceUID": df["StudyInstanceUID"],
        "fold": [int(digest[s][:8], 16) % K for s in df["StudyInstanceUID"]],
        "report_group": [digest[s][:12] for s in df["StudyInstanceUID"]],
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    counts = out["fold"].value_counts().sort_index()
    n_group = out["report_group"].nunique()
    dup = len(out) - n_group
    # A report group split across two folds would be the leak this rule exists to prevent.
    spread = out.groupby("report_group")["fold"].nunique()
    assert (spread == 1).all(), f"{(spread > 1).sum()} report groups span >1 fold"

    print(f"{len(out)} studies -> {OUT}")
    print(f"fold sizes: {counts.to_dict()}")
    print(f"{n_group} distinct report groups ({dup} studies share a report with another)")
    print("every report group lands in exactly one fold")


if __name__ == "__main__":
    main()
