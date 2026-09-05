"""Run the baseline's lexicon extractor over train.csv reports.

This is the kernel's fallback label source, run standalone: writes the same columns the
LLM table carries (12 scores + 12 confidences + npos/nneg diagnostics) so the two label
sources can be compared. CPU-only, no torch.

Usage:  uv run python scripts/extract_report_labels.py [out_csv]
Output: cache/labels_lexicon_v1/report_labels_lexicon.csv by default.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import pandas as pd

from rsna_baseline.labels import extract

PROJECT = Path(__file__).parent.parent
TRAIN_CSV = PROJECT / "data" / "train.csv"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        PROJECT / "cache" / "labels_lexicon_v1" / "report_labels_lexicon.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_CSV, usecols=["StudyInstanceUID", "Report"])
    t0 = time.time()
    lab = pd.DataFrame([extract(r) for r in df["Report"].fillna("")])
    lab.insert(0, "StudyInstanceUID", df["StudyInstanceUID"].values)
    lab.to_csv(out, index=False)
    print(f"{len(lab)} studies extracted in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
