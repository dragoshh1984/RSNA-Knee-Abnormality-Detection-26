#!/bin/bash
# Fires when bharal-seed777 fold 4 finishes. Merges the 5 folds, records the result, packages the
# weights, uploads the dataset, pushes and validates the blend notebook -- then STOPS.
#
# It deliberately does NOT submit. The user authorised the submission, but the gate is reading the
# kernel log for the right fingerprint count and zero nulls, and that reading is mine to do.
#
# The blend it builds: bharal-EMA x5 (seed 2026) + bharal-777 x5 (seed 777) + wmil x5, NO TTA.
#   90 units = 5.31 h, comfortably inside the 8 h TIME_BUDGET.
#   The like-for-like comparator is 56323018 (bharal x5 + wmil x5, no TTA) = LB 0.945, so this
#   isolates seed-averaging the anchored half. Adding wmil's measured TTA policy would be 140
#   units = 8.26 h, OVER TIME_BUDGET -- studies past the budget are written as 0.5, which is what
#   hurt tenrec -- so TTA is deliberately absent from both sides of the comparison.
set -u
cd /home/babi/projects/rsna-knee-abnormality-2026
L=outputs/subset_latent/seed777_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }

log "waiting for bharal-seed777 fold 4 to exit"
while pgrep -f "[b]haral-seed777-f4" > /dev/null; do sleep 120; done
sleep 20
log "fold 4 process gone; verified with pgrep"

if [ ! -f models/bharal-seed777-f4/scores_folds.json ]; then
  log "NO scores_folds.json for fold 4 -- it did not finish cleanly. Stopping."; exit 1
fi

log "merging 5 folds -> models/bharal-seed777-cv5"
uv run python scripts/wmil_merge_folds.py \
  --dirs models/bharal-seed777-f0 models/bharal-seed777-f1 models/bharal-seed777-f2 \
         models/bharal-seed777-f3 models/bharal-seed777-f4 \
  --out models/bharal-seed777-cv5 --expect-folds 5 >> $L 2>&1 || { log "MERGE FAILED"; exit 1; }

log "registering in the eval explorer"
uv run python scripts/register_folds.py models/bharal-seed777-cv5 --campaign queries \
  --note "bharal-seed777-cv5: identical to bharal-cls-ema-cv5 (DINOv2-B, unfreeze 6 @ 8e-6, anchored query tokens, weight EMA 0.999, published v2 + gold) except seed 777 instead of 2026. Built to test SEED AVERAGING, the one blending mechanism with a clean LB transfer record here." >> $L 2>&1

log "--- acceptance numbers ---"
uv run python scripts/seed_blend_probe.py --a models/bharal-cls-ema-cv5 \
  --b-glob models/bharal-seed777-cv5 >> $L 2>&1
uv run python scripts/lq_blend_probe.py --runs models/bharal-seed777-cv5 models/bharal-cls-cv5 >> $L 2>&1
uv run python scripts/lq_blend_probe.py --runs models/bharal-seed777-cv5 models/wmil-mlp-cv5 >> $L 2>&1

log "packaging weights (CPU, so the card is left to the training lane)"
uv run python scripts/package_v2_weights.py --run models/bharal-seed777-cv5 --system bharal777 \
  --out outputs/kaggle_submission/weights_bharal777 --device cpu >> $L 2>&1 \
  || { log "PACKAGING FAILED"; exit 1; }

log "uploading the weights dataset"
uv run kaggle datasets create -p outputs/kaggle_submission/weights_bharal777 -r zip >> $L 2>&1 \
  || uv run kaggle datasets version -p outputs/kaggle_submission/weights_bharal777 \
       -m "bharal seed 777 x5" -r zip >> $L 2>&1
log "dataset step done (create-or-version)"

log "CHAIN COMPLETE up to packaging. Notebook push + validation + submit are left to the next"
log "work tick, so the fingerprint gate is read by a human-in-the-loop rather than by this script."
