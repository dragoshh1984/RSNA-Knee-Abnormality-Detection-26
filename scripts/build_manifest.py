"""Scan models/<run>/ directories and merge them into eval_dashboard/manifest.json.

The explorer discovers runs ONLY through this manifest — never a hand-maintained list.
Re-run after registering a run. Cached: a run's entry is rebuilt only when a file in its
directory is newer than the existing manifest.

Usage:  uv run python scripts/build_manifest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401  (must precede numpy/pandas imports)

import json

PROJECT = Path(__file__).parent.parent
MODELS = PROJECT / "models"
MANIFEST = PROJECT / "eval_dashboard" / "manifest.json"

REQUIRED = ["config.json", "scores.json", "preds_val.csv"]


def run_entry(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.json").read_text())
    scores = json.loads((run_dir / "scores.json").read_text())
    return {
        "name": run_dir.name,
        "config": config,
        "scores": scores,
        "has_train_preds": (run_dir / "preds_train.csv").exists(),
        "has_report": (run_dir / "report.html").exists(),
        "campaign": config.get("campaign", "default"),
        "mtime": max(p.stat().st_mtime for p in run_dir.iterdir()),
    }


def main() -> None:
    old: dict[str, dict] = {}
    presets: dict = {}
    if MANIFEST.exists():
        prev = json.loads(MANIFEST.read_text())
        old = {r["name"]: r for r in prev.get("runs", [])}
        presets = prev.get("presets", {})

    runs, skipped = [], []
    for run_dir in sorted(p for p in MODELS.iterdir() if p.is_dir()):
        missing = [f for f in REQUIRED if not (run_dir / f).exists()]
        if missing:
            skipped.append((run_dir.name, missing))
            continue
        cached = old.get(run_dir.name)
        mtime = max(p.stat().st_mtime for p in run_dir.iterdir())
        if cached and cached.get("mtime") == mtime:
            runs.append(cached)
        else:
            runs.append(run_entry(run_dir))

    manifest = {"runs": runs, "presets": presets}
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"manifest: {len(runs)} runs -> {MANIFEST}")
    for name, missing in skipped:
        print(f"  SKIPPED {name}: missing {missing}")


if __name__ == "__main__":
    main()
