#!/usr/bin/env bash
# Wait for the seed-7 confirmation run to release the GPU, then launch dual-stage stage 1.
#
# Sequential rather than concurrent: the two runs would contend for the same GPU and net
# throughput is roughly conserved, while running alone keeps peak memory predictable.
#
# Stage 1 is deliberately apples-to-apples with models/cv5-12sl-60ep (CV 0.8424): same
# frozen report-hash folds, same LLM labels, same weighting, same seed, same 60-epoch
# horizon. The only differences are the model and the 24-slice jittered cache.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PROJECT="$PWD"

# `train_folds.py` is the baseline runner; `train_dualstage_folds.py` does not match it.
while pgrep -f "scripts/train_folds.py" > /dev/null; do sleep 60; done
echo "== $(date '+%H:%M:%S') GPU free; registering seed-7 then starting stage1-BN =="

uv run --project "$PROJECT" python "$PROJECT/scripts/register_folds.py" \
    "$PROJECT/models/v4-slotdrop015-12sl-seed7" --campaign variants-r1 \
    --note "V4 slot dropout p=0.15, SECOND SEED (7) — gate confirmation for round 1" \
    || echo "!! seed-7 registration failed (run may have died); continuing to stage 1"

mkdir -p "$PROJECT/models/stage1-BN"
cd "$PROJECT/models/stage1-BN"
PYTHONPATH="$PROJECT/src" RSNA_ORDER_CACHE="$PROJECT/cache/slice_order.json" \
  uv run --project "$PROJECT" python "$PROJECT/scripts/train_dualstage_folds.py" \
    --stage 1 --epochs 60 --folds 0,1,2,3,4 \
    --cache "$PROJECT/cache/dualstage_24sl_336px" --out . > run.log 2>&1
echo "== $(date '+%H:%M:%S') stage1-BN exited $? =="

cd "$PROJECT"
uv run --project "$PROJECT" python "$PROJECT/scripts/register_folds.py" \
    "$PROJECT/models/stage1-BN" --campaign dualstage \
    --note "Dual-stage EfficientNet-B3, 6 unshared stems + shared trunk, STAGE 1 only (no attention, no per-modality heads). 12 of 24 cached slices, jittered. 60 ep, seed 2026." \
    || echo "!! stage1 registration failed"
