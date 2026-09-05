"""RADIO-vs-DINO fold table, read from the per-epoch curve files.

The curve JSONLs are the authoritative record: they are appended per epoch and survive a log
truncation, which is what a `>` redirect on relaunch does to the run log. Parsing the log
instead silently lost fold 2's whole history once.

A fold is DONE when it early-stopped (max_epoch - best_epoch >= patience) or hit the horizon.
Duplicate epoch entries from a resume are collapsed by taking the max epoch, not the line count.
"""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "models" / "v2radio-v4h"
DINO = {0: 0.8475, 1: 0.8372, 2: 0.8658, 3: 0.8445, 4: 0.8502}
PATIENCE, HORIZON = 10, 60

rows, best = {}, {}
for p in sorted(RUN.glob("fold*_curve.jsonl")):
    f = int(re.search(r"fold(\d+)_", p.name).group(1))
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not recs:
        continue
    b = max(recs, key=lambda x: x["holdout"])
    n = max(r["epoch"] for r in recs)
    done = (n - b["epoch"]) >= PATIENCE or n >= HORIZON
    rows[f] = (b["holdout"], b["epoch"], n, "DONE" if done else "running")

print("| fold | DINO best | RADIO best | Δ | RADIO epochs done | status |")
print("|---:|---:|---:|---:|---:|---|")
for f in range(5):
    d = DINO[f]
    if f in rows:
        h, be, n, stat = rows[f]
        print(f"| {f} | {d:.4f} | {h:.4f} @ep{be} | {h - d:+.4f} | {n} | {stat} |")
    else:
        print(f"| {f} | {d:.4f} | – | – | 0 | queued |")
ks = sorted(rows)
if ks:
    print(f"| **mean {ks}** | {st.mean([DINO[f] for f in ks]):.4f} | "
          f"{st.mean([rows[f][0] for f in ks]):.4f} | "
          f"{st.mean([rows[f][0] - DINO[f] for f in ks]):+.4f} | | |")
