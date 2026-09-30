#!/bin/bash
# Fires when onager fold 2 finishes, freeing ~11.6 GB. Screens the two series-pooling readouts on
# fold 0 against wmil-mlp-cv5's 0.8649, sequentially so only one extra lane is ever on the card.
#
# Why this arm, and what it is NOT. `max_over_series` takes the single best series and discards the
# rest, so its value can only rise as more series are added. Gate #0 (NEXT_STEPS_after_0946.md)
# measured that bias: the residual correlates with the number of present series at 4x the shuffled
# control, and wmil's deficit against bharal -- which has no max-over-series -- is MONOTONE in that
# count, +0.0055 ahead at 3 series to 0.0209 behind at 6.
#
# The same Gate #0 put the size at ~+0.005 overall, because the deficit sits where the population is
# thin (n=6 is 7.7% of studies). That is at or below what one submission can distinguish from zero,
# so this is a LOCAL experiment with a measured mechanism, NOT a submission candidate. Recorded
# before it runs so the result is not oversold afterwards.
#
#   lse   -- learned temperature, starts near max (tau=0.02) and can move to the mean.
#   top2  -- mean of the two best present series, parameter-free. The cheap falsifier: if top2 wins
#            and lse does not, the gain is about consulting a SECOND series, not about temperature.
set -u
cd /home/babi/projects/rsna-knee-abnormality-2026
L=outputs/ordinal/seriespool.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }

log "waiting for onager fold 2 to exit"
while pgrep -f "[o]nager-f2" > /dev/null; do sleep 120; done
sleep 20
log "onager fold 2 gone; verified with pgrep"

BASE="--backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 --lr-new 1e-3 \
--k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --folds 0 --seed 2026 --meta 1 \
--lr-schedule onecycle --window-mil 1 --window-head mlp --window-topk 32"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for KIND in top2 lse; do
  log "launching series-pool=$KIND on fold 0 (control wmil-mlp-cv5 fold 0 = 0.8649)"
  uv run python scripts/train_v2_folds.py $BASE --series-pool $KIND \
    --out models/serpool-$KIND-f0 >> outputs/ordinal/serpool_${KIND}_f0.log 2>&1
  S=$(.venv/bin/python -c "
import json
try:
    print(f\"{json.load(open('models/serpool-$KIND-f0/scores_folds.json'))['per_fold_detail'][0]['best_holdout']:.4f}\")
except Exception:
    print('NONE')")
  log "series-pool=$KIND fold 0 = $S   (control 0.8649)"
done
log "SERIES-POOL SCREEN COMPLETE"
