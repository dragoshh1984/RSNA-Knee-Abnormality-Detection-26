"""Assemble models/repr-compare/index.json from whatever the extractor has produced.

The viewer discovers studies by scanning this index rather than a hand list, so a partial
extraction still renders — a study appears as soon as either family's file exists.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "models" / "repr-compare"

sel = json.loads((OUT / "selection.json").read_text())
rows = []
for s in sel["studies"]:
    key = s["uid"][-16:]
    have = [f for f in ("dino", "radio") if (OUT / f"{f}_{key}.json").is_file()]
    if not have:
        continue
    rows.append({"uid": s["uid"], "fold": int(s["fold"]), "group": s["group"],
                 "disagree": round(float(s["disagree"]), 4),
                 "dino_err": round(float(s["dino_err"]), 4),
                 "radio_err": round(float(s["radio_err"]), 4),
                 "nslot": int(s["nslot"]), "have": have})
(OUT / "index.json").write_text(json.dumps(
    {"targets": sel["targets"], "slots": sel["slots"], "studies": rows}, indent=1))
n_both = sum(1 for r in rows if len(r["have"]) == 2)
print(f"index.json: {len(rows)} studies ({n_both} with both families) "
      f"of {len(sel['studies'])} selected")
