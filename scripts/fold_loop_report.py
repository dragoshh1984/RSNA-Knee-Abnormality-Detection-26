"""Per-fold progress table for any v2-family run, read from its `fold*_curve.jsonl`.

The curve files are the authoritative record: appended per epoch, and they survive a log
truncation (a `>` redirect on relaunch once wiped a whole fold's history out of the run log).
Duplicate epoch entries left by a `--resume` are collapsed by taking the max epoch, never the
line count.

Usage:  fold_loop_report.py <run_dir> [--label NAME] [--control-label NAME]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
# The frozen DINOv2-base control: per-fold best holdout of models/v2-dinobase-frozen6.
CONTROL = {0: 0.8475, 1: 0.8372, 2: 0.8658, 3: 0.8445, 4: 0.8502}
PATIENCE, HORIZON = 10, 60


def read(run: Path) -> dict:
    rows = {}
    for p in sorted(run.glob("fold*_curve.jsonl")):
        f = int(re.search(r"fold(\d+)_", p.name).group(1))
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if not recs:
            continue
        b = max(recs, key=lambda x: x["holdout"])
        n = max(r["epoch"] for r in recs)
        done = (n - b["epoch"]) >= PATIENCE or n >= HORIZON
        rows[f] = {"best": b["holdout"], "ep": b["epoch"], "n": n,
                   "train": b.get("train"), "status": "DONE" if done else "running"}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--label", default=None)
    ap.add_argument("--control-label", default="DINOv2")
    args = ap.parse_args()
    run = args.run if args.run.is_absolute() else PROJECT / args.run
    label = args.label or run.name
    rows = read(run)

    print(f"| fold | {args.control_label} best | {label} best | Δ | {label} epochs | status |")
    print("|---:|---:|---:|---:|---:|---|")
    for f in range(5):
        c = CONTROL[f]
        if f in rows:
            r = rows[f]
            print(f"| {f} | {c:.4f} | {r['best']:.4f} @ep{r['ep']} | {r['best']-c:+.4f} | "
                  f"{r['n']} | {r['status']} |")
        else:
            print(f"| {f} | {c:.4f} | – | – | 0 | queued |")
    ks = sorted(rows)
    if ks:
        print(f"| **mean {ks}** | {st.mean([CONTROL[f] for f in ks]):.4f} | "
              f"{st.mean([rows[f]['best'] for f in ks]):.4f} | "
              f"{st.mean([rows[f]['best']-CONTROL[f] for f in ks]):+.4f} | | |")


if __name__ == "__main__":
    main()
