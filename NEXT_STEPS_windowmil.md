# NEXT_STEPS — patch-level prediction with hierarchical top-k / max aggregation (window-MIL)

Status **2026-09-08**: implemented, CPU-smoke-verified, **running** on folds 0 and 2.

```bash
# the sweep that is running (3 head variants x folds 0,2, seed 2026, ~9 h)
for H in linear per_series mlp; do
  uv run python scripts/train_v2_folds.py \
    --backbone vit_base_patch14_dinov2.lvd142m --meta 1 --unfreeze-last 6 \
    --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 \
    --epochs 60 --patience 10 \
    --window-mil 1 --window-head $H --window-topk 32 \
    --folds 0,2 --seed 2026 --out models/wmil-$H
done
```

Baseline to beat (`v2-dinobase-frozen6`): **fold 0 = 0.8505, fold 2 = 0.8697**, CV 0.8534.

---

## 1. The idea, and why it is not the DPT arm again

The DPT campaign pooled FEATURES and predicted once: `head(pool(patch_features))`.
This predicts at every patch and pools PREDICTIONS: `pool(head(patch_features))`.

Those are **not** different in general:

> for a LINEAR head and a MEAN (or attention-weighted) pool, `mean(W x_i) == W mean(x_i)`

which is exactly why `a0-spatial-attn` -- attention over patch features, linear head -- measured
**+0.0008**. It was already prediction-pooling in disguise. Measured on random tensors:
feature-mean vs prediction-mean differ by **0.0004**.

The equivalence breaks only for a **non-linear** aggregator. Same measurement,
prediction-mean vs **top-k**: **0.2185**. That is the whole hypothesis:

> "this study has a meniscus tear if ANY window of ANY series shows one"

Mean pooling cannot represent that. This is the standard Multiple Instance Learning formulation
-- one bag-level label, an unknown small set of positive instances -- as used for whole-slide
pathology, which is the same shape of problem.

## 2. Architecture

```
DINOv2 ViT-B/14 @336  ->  576 patch tokens per image   (the v2 model DISCARDS these)
   -> proj 768->256, + slot_emb + meta_mlp(meta)       <- metadata enters PER WINDOW
   -> per-window head -> 12 logits at EVERY patch
   -> sigmoid, top-32 mean over ~2,300 windows/series  <- LEVEL 1 (non-linear)
   -> MAX over present series                          <- LEVEL 2
   -> back to logit, into the existing weighted BCEWithLogits
```

`src/dualstage/window_mil.py`; flags `--window-mil --window-head {linear,mlp,per_series}
--window-topk`.

## 3. Design decisions (settled 2026-09-08) and their reasons

| decision | choice | why |
|---|---|---|
| window | **one patch token**, 24x24 grid | zero extra encoder cost; they already exist |
| level-1 aggregator | **top-32 mean of PROBABILITIES** | non-linear (the point); softer than max, which over ~2,300 noisy windows is high-variance and gives gradient to one location per step |
| hierarchy | **window -> series -> study**, 2 levels | keeps the slot structure and metadata MLP |
| level-2 aggregator | **MAX over present series** | a tear on sagittal but not axial should still make the study positive; the slot-drop ablation says findings ARE series-specific (dropping AX_FLUID_FS costs Baker's 0.0724, Lateral Meniscus 0.0002) |
| placement | **REPLACES the CLS path** | every gated side-branch in the DPT campaign was driven to ~0.001; `a2-posk`, the only arm with no gate, was the only one that changed the model from epoch 1. A branch that CAN be ignored will be |
| metadata | **added to patch features before the head** | reuses `proj`/`slot_emb`/`meta_mlp` unchanged, one step earlier |
| head capacity | **all three tried** | linear 3.1K params, per_series 6.2K, mlp 68.9K |
| screen | **folds 0 and 2, 1 seed** | see section 5 |

**CONSEQUENCE:** with two levels, `TripletAttentionPool` is GONE. Windows are pooled straight
from all patches of all triplets in a series (~2,304 at k_train=4, ~3,456 at k_eval=6).

**DEVIATION FROM MY RECOMMENDATION, recorded:** I recommended building the cheapest falsifier
first (top-k on final-layer patches, ~40 lines) so that a flat result would be attributable. The
user chose the full build. Each choice is therefore a separate FLAG, so the variants can be
ablated afterwards rather than rebuilt.

## 4. CPU smoke checks that passed before launch

* all three head variants produce finite (B, 12) logits
* **top-k is genuinely non-linear**: 0.2185 vs mean, against 0.0004 for feature-vs-prediction mean
* presence masking works: a 0.99 in an ABSENT slot is correctly excluded from the max
* gradients reach `win_head`, `proj`, `slot_emb`, `meta_mlp`, `encoder.blocks.11`
* the CLS head receives **no** gradient -- it really is replaced, not gated
* K-agnostic: K=3 train / K=6 eval both run
* **probability -> logit stays finite at +-60 logits.** Aggregating probabilities (the user's
  choice) needs a `log` to return to logit space, and this forward pass already produces ~6%
  non-finite logits in fp16. Everything in `window_mil.py` runs in fp32 with the probability
  clamped to [1e-6, 1-1e-6], so the caller's weighted BCEWithLogits and `predict()` are untouched.

## 5. Why folds 0 AND 2, rather than the usual fold-0 screen

The phase-2 fine-tune scored **+0.0042 on a fold-0 2-seed screen with both seeds agreeing** and
**-0.0009 on the 5-fold OOF**. It died on **fold 2** -- the fold whose baseline is strongest
(0.8697). A fold-0-only screen structurally cannot see that failure mode.

Folds 0 and 2 are the extremes of starting quality (0.8505 / 0.8697), so they test robustness for
the same compute as the old 2-seed fold-0 screen. Two folds is below the project's ">=3 folds"
rule, so this **ranks the three head variants; it does not conclude.** Anything that clears goes
to a full 5-fold + genuine OOF run.

## 6. What would make this a real result

* beat 0.8505 (fold 0) AND 0.8697 (fold 2) -- both, not one
* then 5-fold + OOF over all 4,407 studies, plus the 441-study hard cohort
* the per-window logits are returned in `aux["window_logits"]`: feed them to
  `scripts/inspect_attention.py` to check the top-32 windows land on plausible anatomy. If the
  score improves but the windows are on the image border, the aggregator is exploiting an
  artefact rather than finding lesions.

## 7. If it lands flat

Not a kill -- the ordered next formulations:

1. **k sweep.** 32 is reasoned, not measured. k=8 (sharper, closer to max) and top-1% (adaptive,
   removes the k_train=4 vs k_eval=6 candidate-count mismatch) are one flag each.
2. **Level-2 aggregator.** Max is the strong prior; top-2 mean over series is the robust middle.
3. **Supervise the windows.** The report text names compartments ("medial meniscus posterior
   horn") -- a coarse spatial target derivable at train time only, mirroring the distillation
   that already measured +0.0070 with a shuffled control BELOW no-distillation. This is the
   version where the per-window head gets a signal about WHERE, which nothing currently provides.
