#!/usr/bin/env bash
# Stage-1 regularisation sweep — screen on 2 folds, confirm the winner on 5.
#
# WHY A 2-FOLD SCREEN. CLAUDE.md bans single/partial-fold numbers as *results*, because the
# deltas that rule usually guards (0.002-0.004) are swamped by a 0.010 fold sd. This is a
# different regime: the dual-stage sits 0.083 below the baseline and each arm costs ~36 min
# per fold, so a 4-arm sweep at 5 folds is 12 h. Screening on folds 0+1 detects effects of
# the size we are hunting and costs 4.8 h. NOTHING FROM THE SCREEN IS A RESULT — the winner
# is re-run on all 5 folds before any claim is made or anything is registered.
#
# The control is models/stage1-BN (affine augmentation, BN recalibrated, grad-clipped),
# whose folds 0 and 1 are the paired reference for exactly these two folds.
#
# Diagnosis being acted on: fold 0 reads train 0.9169 / holdout 0.7562 at its best epoch.
# The model memorises. Four levers, one factor each:
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PROJECT="$PWD"
FOLDS="${FOLDS:-0,1}"
EPOCHS="${EPOCHS:-60}"

arm () {
    local name="$1"; shift
    local dir="$PROJECT/models/$name"
    if [[ -f "$dir/scores_folds.json" ]]; then echo "== $name done, skipping =="; return 0; fi
    echo "== $(date '+%H:%M:%S') START $name :: $* =="
    mkdir -p "$dir"
    ( cd "$dir" && PYTHONPATH="$PROJECT/src" uv run --project "$PROJECT" python \
        "$PROJECT/scripts/train_dualstage_folds.py" --stage 1 --epochs "$EPOCHS" \
        --folds "$FOLDS" --cache "$PROJECT/cache/dualstage_24sl_336px" --out . \
        "$@" ) > "$dir/run.log" 2>&1
    local rc=$?
    [[ $rc -ne 0 ]] && { echo "!! $name FAILED ($rc)"; tail -12 "$dir/run.log"; return $rc; }
    echo "== $(date '+%H:%M:%S') DONE $name =="
    uv run --project "$PROJECT" python - "$dir" <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "/scores_folds.json"))
print(f"   CV {s['cv_mean']:.4f} +- {s['cv_sd']:.4f}  " +
      "  ".join(f"{k}:{v:.4f}" for k, v in s["per_fold"].items()))
PY
}

# R1 — head dropout 0.2. The baseline's SlotHead has exactly this and the dual-stage head
# shipped with none, so this closes a known asymmetry rather than inventing a knob.
arm "s1reg-headdrop02" --head-dropout 0.2

# R2 — freeze the trunk up to the last block. B3's parameters are back-loaded: blocks[0:6]
# is 6.82M of ~10.7M (64%), leaving blocks[6] + conv_head + stems + head trainable. This is
# the structural analogue of the baseline adapting only its last blocks, and it cuts
# capacity where dropout only perturbs it.
arm "s1reg-freeze6" --freeze-blocks 6

# R3 — coarse dropout. Round 1 measured this NEUTRAL on the DINOv2 baseline, but that model
# was shown not to be overfitting-limited; this one demonstrably is, so the null does not
# transfer. Same knob, different regime.
arm "s1reg-erase025" --erase 0.25

# R4 — weight decay 0.02 -> 0.10. The cheapest lever and the least likely to matter alone,
# included because it is nearly free once the others are queued.
arm "s1reg-wd010" --weight-decay 0.10

echo
echo "== screen complete; folds $FOLDS. Control = models/stage1-BN (same folds). =="
echo "== Re-run the winner on all 5 folds before registering or claiming anything. =="
