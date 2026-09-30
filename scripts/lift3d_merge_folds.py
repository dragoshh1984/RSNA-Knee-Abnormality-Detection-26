"""Merge lift3d single-fold run directories into one 5-fold run directory (explorer contract via register_folds.py).

Why not `wmil_merge_folds.py`: it refuses to merge unless each dir's `variant` block is IDENTICAL, and the lift3d trainer
stores the run name in `variant["arm"]` (markhor, markhor-f1-s2, ...), so identical configs always look different.
This script compares the variants with `--ignore-keys` (default: arm) removed and refuses on any other difference.

It also records, per fold, the seed actually used (from `fold{k}_meta.json`) and the training-signal stall-rule
decisions logged for that fold's runs in `outputs/lift3d/arm_queue.log` (STALL-RULE lines, including stopped seeds),
so a merged package states which folds were restarted with another seed.

Output: `oof.csv` + `scores_folds.json` + `fold{k}/preds_val.csv` + `fold{k}_curve.jsonl` (+ optional `fold{k}/best.pt`
symlinks to the ORIGINAL checkpoints, never renamed). No scoring here; run `register_folds.py` next.

Usage:
  uv run python scripts/lift3d_merge_folds.py --dirs models/markhor models/markhor-f1-s2 models/markhor-f2-s2 \
      models/markhor-f3-s2 models/markhor-f4 --out models/markhor-cv5 --link-checkpoints
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expect-folds", type=int, default=5)
    ap.add_argument("--ignore-keys", default="arm", help="comma-separated variant keys allowed to differ")
    ap.add_argument("--link-checkpoints", action="store_true")
    ap.add_argument("--queue-log", type=Path, default=PROJECT / "outputs/lift3d/arm_queue.log")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    ignore = {k.strip() for k in a.ignore_keys.split(",") if k.strip()}
    qlog = a.queue_log.read_text() if a.queue_log.exists() else ""

    frames, detail, seen, variant, ref_dir = {}, {}, {}, None, None
    fold_notes, walls = {}, 0.0
    for d in a.dirs:
        run = (PROJECT / d).resolve() if not d.is_absolute() else d
        js = json.loads((run / "scores_folds.json").read_text())
        walls += float(js.get("wall_time_s") or 0)
        v = {k: val for k, val in (js.get("variant") or {}).items() if k not in ignore}
        if variant is None:
            variant, ref_dir = v, run.name
        elif v != variant:
            diff = {k: (variant.get(k), v.get(k)) for k in set(variant) | set(v) if variant.get(k) != v.get(k)}
            raise SystemExit(f"{run.name} differs from {ref_dir} beyond {sorted(ignore)}: {diff} - refusing to merge")
        for det in js.get("per_fold_detail", []):
            k = int(det["fold"])
            f = run / f"fold{k}" / "preds_val.csv"
            if not (run / f"fold{k}" / "fold_done.json").is_file():
                raise SystemExit(f"fold {k} in {run.name} has no fold_done.json (unfinished run)")
            if not f.is_file():
                raise SystemExit(f"fold {k} scored in {run.name} but {f} is missing")
            if k in frames:
                raise SystemExit(f"fold {k} present in two dirs: {seen[k].name} and {run.name}")
            meta = json.loads((run / f"fold{k}_meta.json").read_text())
            seed = int(meta["config"]["seed"])
            base = re.sub(r"-s\d+$", "", run.name)
            rule_lines = [ln.split("] ", 1)[-1] for ln in qlog.splitlines()
                          if re.search(rf"STALL-RULE {re.escape(base)}(-s\d+)? seed \d+ ep", ln)
                          or (k == 0 and re.search(rf"STALL-RULE {re.escape(run.name)} seed", ln))]
            frames[k], detail[k], seen[k] = pd.read_csv(f), {**det, "seed": seed, "run": run.name}, run
            fold_notes[k] = {"run": run.name, "seed": seed, "stall_rule_log": rule_lines}
            print(f"  fold {k}: {len(frames[k]):4d} studies  best {det['best_holdout']:.4f} @ep{det['best_epoch']}  "
                  f"seed {seed}  <- {run.name}  ({len(rule_lines)} stall-rule log lines)")

    ks = sorted(frames)
    if len(ks) != a.expect_folds:
        raise SystemExit(f"only folds {ks} found, expected {a.expect_folds} - not writing a partial merge")
    uid = pd.concat([frames[k]["StudyInstanceUID"] for k in ks])
    if uid.duplicated().any():
        raise SystemExit(f"{int(uid.duplicated().sum())} studies appear in >1 fold holdout")

    out = PROJECT / a.out if not a.out.is_absolute() else a.out
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([frames[k] for k in ks], ignore_index=True).to_csv(out / "oof.csv", index=False)
    vals = np.array([detail[k]["best_holdout"] for k in ks], dtype=float)
    json.dump({"cv_mean": float(vals.mean()), "cv_sd": float(vals.std()),
               "per_fold": {f"fold{k}": detail[k]["best_holdout"] for k in ks},
               "per_fold_detail": [detail[k] for k in ks],
               "epochs": 60, "seed": {f"fold{k}": detail[k]["seed"] for k in ks},
               "wall_time_s": round(walls), "variant": {**variant, "arm": out.name},
               "variant_ignored_keys": sorted(ignore), "merged_from": {str(k): seen[k].name for k in ks},
               "fold_notes": {str(k): fold_notes[k] for k in ks}, "note": a.note},
              open(out / "scores_folds.json", "w"), indent=1)
    ckpts = {}
    for k in ks:
        src, dst = seen[k] / f"fold{k}", out / f"fold{k}"
        dst.mkdir(exist_ok=True)
        shutil.copy(src / "preds_val.csv", dst / "preds_val.csv")
        if (src / "preds_train.csv").is_file():
            shutil.copy(src / "preds_train.csv", dst / "preds_train.csv")
        ck = src / "best.pt"
        ckpts[k] = str(ck.relative_to(PROJECT))
        if a.link_checkpoints and ck.is_file() and not (dst / "best.pt").exists():
            (dst / "best.pt").symlink_to(ck)
        cur = seen[k] / f"fold{k}_curve.jsonl"
        if cur.is_file():
            shutil.copy(cur, out / f"fold{k}_curve.jsonl")
    (out / "checkpoints.json").write_text(json.dumps({f"fold{k}": ckpts[k] for k in ks}, indent=1))
    print(f"\n  CV mean {vals.mean():.4f} +- {vals.std():.4f} over folds {ks}")
    print(f"  wrote {out.relative_to(PROJECT)}/oof.csv, scores_folds.json, checkpoints.json (+ fold*/preds_val.csv, curves)")
    for k in ks:
        print(f"  best.pt fold {k}: {ckpts[k]}")


if __name__ == "__main__":
    main()
