#!/usr/bin/env bash
# Variant round 1 — the five arms agreed in docs/VARIANTS_round1.md, run sequentially.
#
# Reference (V0) is models/cv5-12sl-60ep: 336 px, 12 slices, band 0.20-0.80, 60 epochs,
# CV 0.8424 +- 0.0093. Every arm below changes exactly ONE factor against it, so a delta is
# attributable. Order is cheap-and-informative first: three answers land within ~7 h, and the
# expensive least-promising arm (V2) is last so it can be cancelled for free.
#
# --test-share 0 is REQUIRED, not cosmetic: the cache planner otherwise reserves 30% of the
# budget for a hidden test set that locally is 3 studies, and the run aborts with
# "asked for N slices, planner chose M".
#
# --cache-img is deliberately separate from --img: --img is only what the model downsamples
# the cache to (the kernel's r224-vs-r336 comparison reads ONE 336 cache through two sampling
# grids). Only V2 needs a decode of its own.
#
# Usage:  bash scripts/run_variants_round1.sh [arm ...]     (default: all five, in order)
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PROJECT="$PWD"

run_arm () {
    local name="$1"; shift
    local note="$1"; shift
    local dir="$PROJECT/models/$name"

    if [[ -f "$dir/scores_folds.json" ]]; then
        echo "== $name already complete, skipping =="
        return 0
    fi
    echo "== $(date '+%H:%M:%S')  START $name :: $* =="
    mkdir -p "$dir"
    ( cd "$dir" && uv run --project "$PROJECT" python "$PROJECT/scripts/train_folds.py" \
        --epochs 60 --folds 0,1,2,3,4 --test-share 0 "$@" ) >"$dir/run.log" 2>&1
    local rc=$?
    if [[ $rc -ne 0 ]]; then
        echo "!! $name FAILED (exit $rc) — see $dir/run.log"
        tail -15 "$dir/run.log"
        return $rc
    fi
    uv run --project "$PROJECT" python "$PROJECT/scripts/register_folds.py" "$dir" \
        --campaign variants-r1 --note "$note"
    echo "== $(date '+%H:%M:%S')  DONE $name =="
}

# ---------------------------------------------------------------------------------------
# V1a-extent — same 12 slices, but sampled across a WIDER band of the stack.
# Free: zero padding, same RAM, same compute as V0. Isolates anatomical EXTENT (reaching the
# periphery, where a Baker's cyst sits) from sampling density.
v1a () {
  run_arm "v1a-extent-12sl-band0595" \
    "V1a extent: 12sl @ band 0.05-0.95 (V0 is 0.20-0.80). Isolates extent from density; free." \
    --img 336 --slices 12 --band 0.05,0.95 --cache-gb 60
}

# V3-erase — coarse dropout / random erase, the user's albumentations params reimplemented in
# torch. 1-6 holes, h 0.05-0.15, w 0.10-0.25 of the image, fill 0, p=0.25 per slot-image,
# SAME box through all 3 slices of a group (they are adjacent slices, not colour channels).
v3 () {
  run_arm "v3-erase025-12sl" \
    "V3 erase: coarse dropout p=0.25, 1-6 holes, same box in all 3 slices. Everything else V0." \
    --img 336 --slices 12 --erase 0.25 --cache-gb 60
}

# V4-slotdrop — mark a PRESENT slot absent with p=0.15, never emptying a bag. The only
# augmentation that exercises the head's masked softmax; studies already average 4.57/6 slots
# present, so this moves absence 24% -> ~35%, the same regime rather than a distribution shift.
v4 () {
  run_arm "v4-slotdrop015-12sl" \
    "V4 slot dropout p=0.15 on present slots, bag never emptied. Everything else V0." \
    --img 336 --slices 12 --slot-drop 0.15 --cache-gb 60
}

# V1b-density — 18 slices at V0's ORIGINAL band (0.20-0.80).
#
# SWAPPED 2026-08-15 after V1a measured the wide band at -0.0134 CV (0/5 folds positive,
# hard cohort -0.030). The original design put density on top of extent; with extent measured
# as a real loss, that would have tested "does density recover a hole we just dug". At V0's
# band this is instead a clean single-factor test: 12 -> 18 slices, nothing else.
#
# Cost of the swap: 18 slices inside 0.20-0.80 pads 35.7% of series (mean 0.44 degenerate
# groups of 6, where a group repeats one slice three times) versus 4.2% at the wide band. That
# padding is the price of not paying the -0.0134 the wide band demonstrably costs.
v1b () {
  run_arm "v1b-density-18sl-band0208" \
    "V1b density: 18sl @ V0's band 0.20-0.80 — pure single-factor test vs V0 (12->18 slices). Swapped off the wide band after V1a measured it at -0.0134." \
    --img 336 --slices 18 --cache-gb 60
}

# V2-res448 — the only arm needing its own decode (cache at 448). Expected to do little:
# 224->336 measured +0.002 at 12 slices, and 130 mm / 336 px already clears the Nyquist bound
# for a 1 mm tear. Runs last precisely so it can be dropped without costing an answer.
v2 () {
  run_arm "v2-res448-12sl" \
    "V2 resolution: 448 px model AND cache, 12sl, band 0.20-0.80. Everything else V0." \
    --img 448 --cache-img 448 --slices 12 --cache-gb 72
}

if [[ $# -gt 0 ]]; then ARMS=("$@"); else ARMS=(v1a v3 v4 v1b v2); fi
for arm in "${ARMS[@]}"; do
    # A failing arm must not take the batch down with it: the remaining arms are
    # independent, and losing an overnight run to one bad config is the expensive mistake.
    "$arm" || echo "!! continuing after failure in $arm"
done

echo
echo "== all requested arms finished; comparing =="
uv run --project "$PROJECT" python "$PROJECT/scripts/compare_variants.py" \
    --base "$PROJECT/models/cv5-12sl-60ep" \
    "$PROJECT"/models/v1a-extent-12sl-band0595 \
    "$PROJECT"/models/v3-erase025-12sl \
    "$PROJECT"/models/v4-slotdrop015-12sl \
    "$PROJECT"/models/v1b-density-18sl-band0208 \
    "$PROJECT"/models/v2-res448-12sl 2>/dev/null || true
