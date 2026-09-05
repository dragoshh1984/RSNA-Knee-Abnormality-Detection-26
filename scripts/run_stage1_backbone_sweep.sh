#!/usr/bin/env bash
# Stage-1 backbone sweep — is the deficit capacity, or encoder quality?
#
# The regularisation sweep can only answer "how much do we damp this model". This one asks a
# different question: the baseline reaches 0.8424 with DINOv2-small (self-supervised on 142M
# images) adapting only its last 6 blocks, while the dual-stage uses ImageNet-supervised
# EfficientNet-B3 and full-finetunes it. Two variables moved at once. These arms separate them.
#
# The DINOv2 arms are the informative ones: SAME encoder as the baseline, but reached through
# the 6-stem / 12-slice input path instead of 3-slices-as-RGB. If DINOv2-frozen closes most of
# the gap, the deficit was encoder quality and the 6-stem input path is fine. If it does not,
# the input path itself is the problem and no backbone will rescue it.
#
# One factor per arm against models/stage1-BN (affine aug, BN recal, grad clip, nothing else),
# so the backbone/freeze effect is not entangled with the regularisation arms.
#
# 2-fold screen, same caveat as the regularisation sweep: NOTHING HERE IS A RESULT. The winner
# is re-run on all 5 folds before it is registered or claimed.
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

DINO="vit_small_patch14_dinov2.lvd142m"
CNX="convnext_tiny.fb_in22k_ft_in1k"

# The cheapest and most informative arm first: the baseline's own encoder, frozen. 5.62M
# trainable, so it cannot overfit the way a full finetune does, and it runs fast.
arm "s1bb-dino-frozen"   --backbone "$DINO" --freeze-trunk
# Same encoder, adapted. Isolates "frozen vs finetuned" on a fixed encoder.
arm "s1bb-dino-ft"       --backbone "$DINO"
# A different supervised-pretrained conv family, frozen — controls for "is it just freezing?"
arm "s1bb-convnext-frozen" --backbone "$CNX" --freeze-trunk
# ...and adapted, which is the closest analogue of the current B3 arm.
arm "s1bb-convnext-ft"   --backbone "$CNX"

echo
echo "== backbone screen complete on folds $FOLDS =="
echo "== control: models/stage1-BN (EfficientNet-B3, full finetune, same folds) =="
