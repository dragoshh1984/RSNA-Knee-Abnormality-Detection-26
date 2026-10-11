"""Merge folds trained into SEPARATE output dirs into one `train_v2_folds`-shaped run dir.

WHY IT EXISTS. `train_v2_folds.py` has no per-fold resume: it trains whatever is in `--folds` and
then rewrites `oof.csv` / `scores_folds.json` from ONLY those folds. The window-MIL `mlp` screen
ran folds 0 and 2 into `models/wmil-mlp/`; extending to five folds in the same directory would
have overwritten that record, and re-running all five would have discarded 3.5 h of finished
training. So folds 1/3/4 went to `models/wmil-mlp-f134/` with byte-identical flags, and this
script stitches the five folds back into one directory.

It deliberately does NOT score anything. Output is exactly the two files `register_folds.py`
already consumes — raw `oof.csv` and `scores_folds.json` — so the scoring, rank-pooling, cohort
split and explorer contract all stay in that one existing tool rather than being reimplemented
here. Run this, then `register_folds.py`.

Usage:
    uv run python scripts/wmil_merge_folds.py \
        --dirs models/wmil-mlp models/wmil-mlp-f134 --out models/wmil-mlp-cv5
    uv run python scripts/register_folds.py models/wmil-mlp-cv5 --campaign window-mil --note "..."
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


# Top-level trainer flags added after a run was recorded. Same reasoning as `_fill_xview_defaults`: a key that is
# ABSENT from an older fold's record and present at its DEFAULT in a newer fold's is the same effective config, and
# refusing that merge blocks five identically-trained folds. `tayra` fold 0 (2026-09-20) predates --series-moments
# and --subset-distill; folds 1-4 carry them at their off values. A fold that genuinely used a non-default value
# still differs and is still refused.
_TOP_LEVEL_DEFAULTS = {"series_moments": False, "ordinal": False, "grade_weight": 0.0,
                       "series_pool": "max", "rank_lambda": 0.0, "rank_bank": 256, "rank_shuffle": False, "swa_only": False, "train_frac": 1.0,
                       "subset_distill": 0.0,
                       "subset_keep_p": 0.5, "subset_tau": 0.5,
                       "mirror_swap": 1}
# Same for keys added inside the recorded `aug` block (--mirror-swap, 2026-10-10: loris folds 0-2 predate it,
# folds 3-4 record its default 1; with mirror_p 0.0 it never executes either way).
_AUG_DEFAULTS = {"mirror_swap": 1}


def _fill_top_level_defaults(variant: dict | None) -> dict | None:
    if not variant:
        return variant
    filled = {k: v for k, v in _TOP_LEVEL_DEFAULTS.items()
              if variant.get(k) is None and k not in variant or variant.get(k) is None}
    if filled:
        variant = dict(variant)
        variant.update(filled)
        print(f"  filled top-level defaults absent from this record: {sorted(filled)}")
    if isinstance(variant.get("aug"), dict):
        aug_filled = {k: v for k, v in _AUG_DEFAULTS.items() if k not in variant["aug"]}
        if aug_filled:
            variant = dict(variant)
            variant["aug"] = {**variant["aug"], **aug_filled}
            print(f"  filled aug defaults absent from this record: {sorted(aug_filled)}")
    return variant


def _fill_xview_defaults(variant: dict | None) -> dict | None:
    """Fill xview keys added to `XviewConfig` after a run was trained, with the dataclass defaults.

    The comparability guard below compares the recorded `variant` dicts verbatim, which is right: two folds trained
    with different flags must never be pooled. But a flag ADDED later appears as a missing key in the older fold's
    record even though that fold ran with exactly the default it now records. `bharal-cls` fold 0 predates
    `lq_anchor_init` / `lq_anchor_spread_mm` (added 2026-09-17 with the random / frozen anchor controls) and folds
    1-4 carry them at their defaults, so comparing the raw dicts refused a merge of five identically-trained folds.
    Filling defaults makes the comparison one of EFFECTIVE configs; a fold that genuinely used a non-default value
    still differs and is still refused.
    """
    if not variant or not variant.get("xview"):
        return variant
    from dataclasses import fields

    from dualstage.xview import XviewConfig

    xv = dict(variant["xview"])
    filled = {f.name: f.default for f in fields(XviewConfig) if f.name not in xv}
    if filled:
        xv.update(filled)
        print(f"  filled xview defaults absent from this record: {sorted(filled)}")
    variant = dict(variant)
    variant["xview"] = xv
    return variant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expect-folds", type=int, default=5)
    ap.add_argument("--exclude-folds", default="",
                    help="comma-separated folds to drop, e.g. a fold killed before convergence")
    ap.add_argument("--link-checkpoints", action="store_true",
                    help="symlink each fold's best.pt into the merged dir (they are ~350 MB each)")
    args = ap.parse_args()

    frames, detail, seen, variant = {}, {}, {}, None
    meta, unverified, walls = {}, [], 0.0
    drop = {int(x) for x in args.exclude_folds.split(",") if x.strip()}
    for d in args.dirs:
        run = (PROJECT / d).resolve()
        sf = run / "scores_folds.json"
        if sf.is_file():
            js = json.loads(sf.read_text())
        elif (run / "folds_progress.json").is_file():
            # The run was killed before its CV summary. `folds_progress.json` is rewritten after
            # EVERY completed fold, so the folds that did finish are fully recorded there -- but
            # it carries no `variant` block, so this dir's flags CANNOT be checked against the
            # others. Recorded as variant_verified=false rather than silently assumed equal.
            js = json.loads((run / "folds_progress.json").read_text())
            js = {"per_fold_detail": js["per_fold"], "variant": None}
            unverified.append(run.name)
            print(f"  !! {run.name}: no scores_folds.json (run killed?) -- using "
                  f"folds_progress.json; FLAGS NOT VERIFIED against the other dirs")
        else:
            print(f"  SKIP {run.name}: no scores_folds.json / folds_progress.json")
            continue
        walls += float(js.get("wall_time_s") or 0)
        js["variant"] = _fill_xview_defaults(js.get("variant"))
        js["variant"] = _fill_top_level_defaults(js.get("variant"))
        if js.get("variant") is None:
            pass                      # unverifiable dir; flags checked by the caller
        elif variant is None:
            variant, meta = js.get("variant", {}), js
        elif js.get("variant", {}) != variant:
            diff = {k: (variant.get(k), js["variant"].get(k))
                    for k in set(variant) | set(js.get("variant", {}))
                    if variant.get(k) != js.get("variant", {}).get(k)}
            raise SystemExit(f"{run.name} was trained with different flags, refusing to merge "
                            f"folds that are not comparable: {diff}")
        for det in js.get("per_fold_detail", []):
            k = int(det["fold"])
            if k in drop:
                print(f"  fold {k}: EXCLUDED by --exclude-folds")
                continue
            f = run / f"fold{k}" / "preds_val.csv"
            if not f.is_file():
                raise SystemExit(f"fold {k} scored in {run.name} but {f} is missing")
            if k in frames:
                raise SystemExit(f"fold {k} present in two dirs: {seen[k]} and {run.name}")
            frames[k], detail[k], seen[k] = pd.read_csv(f), det, run
            print(f"  fold {k}: {len(frames[k]):4d} studies  best {det['best_holdout']:.4f} "
                  f"@ep{det['best_epoch']}   <- {run.name}")

    if not frames:
        raise SystemExit("no completed folds found")
    ks = sorted(frames)
    if len(ks) != args.expect_folds:
        print(f"\n  *** PARTIAL: {len(ks)} of {args.expect_folds} folds ({ks}). "
              f"Register only when complete. ***")

    # A study may appear in exactly one fold's holdout, else the pool is not out-of-fold.
    uid = pd.concat([frames[k]["StudyInstanceUID"] for k in ks])
    if uid.duplicated().any():
        raise SystemExit(f"{int(uid.duplicated().sum())} studies appear in >1 fold holdout")

    out = (PROJECT / args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([frames[k] for k in ks], ignore_index=True).to_csv(out / "oof.csv", index=False)

    vals = np.array([detail[k]["best_holdout"] for k in ks], dtype=float)
    json.dump({"cv_mean": float(vals.mean()), "cv_sd": float(vals.std()),
               "per_fold": {f"fold{k}": detail[k]["best_holdout"] for k in ks},
               "per_fold_detail": [detail[k] for k in ks],
               "epochs": meta.get("epochs"), "img": meta.get("img"),
               "slices": meta.get("slices"), "seed": meta.get("seed"),
               "wall_time_s": round(walls), "variant": variant,
               "variant_verified": not unverified,
               "variant_unverified_dirs": unverified,
               "excluded_folds": sorted(drop),
               "merged_from": {str(k): seen[k].name for k in ks}},
              open(out / "scores_folds.json", "w"), indent=1)

    for k in ks:
        src, dst = seen[k] / f"fold{k}", out / f"fold{k}"
        dst.mkdir(exist_ok=True)
        shutil.copy(src / "preds_val.csv", dst / "preds_val.csv")
        ck = src / "best.pt"
        if args.link_checkpoints and ck.is_file() and not (dst / "best.pt").exists():
            (dst / "best.pt").symlink_to(ck)
        cur = seen[k] / f"fold{k}_curve.jsonl"
        if cur.is_file():
            shutil.copy(cur, out / f"fold{k}_curve.jsonl")

    print(f"\n  CV mean {vals.mean():.4f} +- {vals.std():.4f} over folds {ks}")
    print(f"  wrote {out}/oof.csv + scores_folds.json (+ fold*/preds_val.csv, curves)")
    print(f"  next: uv run python scripts/register_folds.py {args.out} --campaign window-mil")


if __name__ == "__main__":
    main()
