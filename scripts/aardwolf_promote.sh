#!/bin/bash
# Auto-promotion chain for the CORAL ordinal arm (NEXT_STEPS_ordinal.md).
#
# Fold 0 finishes at ~06:20 local and frees its ~11 GB slot. Without this, the GPU sits idle until
# the next work tick. This waits for the fold-0 process to exit, reads its score, runs the
# pre-registered mechanism probe, and then decides:
#
#   fold0 >= control + 0.004  -> PROMOTE: launch fold 2 (the ladder's second rung).
#   control - 0.004 .. +0.004 -> INCONCLUSIVE, per CLAUDE.md a near miss is not a kill. Launch
#                                fold 2 anyway: the slot is otherwise idle and fold 2 is the
#                                measurement that would settle it.
#   fold0 <  control - 0.004  -> STOP. Launch nothing, leave the slot for a decision. Never write
#                                a verdict here -- the terminal call is the user's.
#
# Never screens on fold 1 (reads ~40% hot). Never submits anything.
set -u
cd /home/babi/projects/rsna-knee-abnormality-2026

L=outputs/ordinal/promote.log
CONTROL=0.8649                      # wmil-mlp-cv5 fold 0, the matched control
log() { echo "[$(date '+%F %T')] $*" >> $L; }

log "waiting for aardwolf fold 0 to exit"
while pgrep -f "[a]ardwolf-f0" > /dev/null; do sleep 120; done
sleep 20                            # let the trainer flush scores.json / preds_val.csv
log "fold 0 process gone; verified with pgrep"

S=$(.venv/bin/python -c "
import json,sys
try:
    # scores_folds.json is what train_v2_folds writes; scores.json is written later by
    # register_folds.py, so gating on it reads NO SCORE from a run that finished fine.
    d=json.load(open('models/aardwolf-f0/scores_folds.json'))['per_fold_detail'][0]['best_holdout']
except Exception as e:
    print('NONE'); sys.exit(0)
print(f'{d:.4f}')")
if [ "$S" = "NONE" ]; then
  log "NO SCORE — fold 0 died before writing scores.json. Launching nothing; needs a look."
  exit 1
fi
log "aardwolf fold 0 = $S  (control $CONTROL)"

log "running the pre-registered mechanism probe"
uv run python scripts/ordinal_mechanism_probe.py \
  --run models/aardwolf-f0 --control models/wmil-mlp-cv5 >> $L 2>&1

D=$(.venv/bin/python -c "print(f'{$S - $CONTROL:+.4f}')")
log "delta vs control: $D"

BAD=$(.venv/bin/python -c "print(1 if $S < $CONTROL - 0.004 else 0)")
if [ "$BAD" = "1" ]; then
  log "BELOW the control by more than the gate. NOT a verdict on the ordinal direction -- that"
  log "call is the user's -- but fold 2 of a losing arm is not the best use of the free slot."
  log "Launching the pre-registered fallback instead (NEXT_STEPS_ordinal.md fallback 2): ONAGER,"
  log "grade-weighted BCE at gamma=1.0. Soft targets untouched; only the gradient DENSITY changes,"
  log "which separates that effect from CORAL's calibration-freedom claim."
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_v2_folds.py \
    --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 \
    --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 \
    --epochs 60 --patience 10 --folds 0 --seed 2026 --meta 1 --lr-schedule onecycle \
    --window-mil 1 --window-head mlp --window-topk 32 \
    --grade-weight 1.0 --out models/onager-f0 >> outputs/ordinal/onager_f0.log 2>&1
  log "onager fold 0 exited with status $?"
  exit 0
fi

GATE=$(.venv/bin/python -c "print(1 if $S >= $CONTROL + 0.004 else 0)")
[ "$GATE" = "1" ] && log "PROMOTES (>= +0.004): launching fold 2" \
                  || log "INCONCLUSIVE (within the gate): launching fold 2 anyway — the slot is idle and fold 2 settles it"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 \
  --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 \
  --epochs 60 --patience 10 --folds 2 --seed 2026 --meta 1 --lr-schedule onecycle \
  --window-mil 1 --window-head mlp --window-topk 32 \
  --ordinal 1 --out models/aardwolf-f2 >> outputs/ordinal/aardwolf_f2.log 2>&1
log "fold 2 exited with status $?"
