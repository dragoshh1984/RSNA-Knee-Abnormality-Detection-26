# NEXT STEPS — augmentation screen on window-MIL (paused 2026-09-12 15:10, user: "we'll do this at a later time")

Scores in this file are on the **published labels only** (`report_labels_v2` + gold), per the 2026-09-12 user rule.

## Protocol
- **Model:** best recipe `wmil-mlp-cv5` (DINOv2-base, last 6 blocks @ 8e-6, window-MIL mlp head, top-32 → max,
  k_eval 6, 60-epoch OneCycle, patience 10, seed 2026). One augmentation change per arm; every new flag defaults off.
- **Screen:** folds 0 and 2. Control = `wmil-mlp-cv5` fold 0 **0.8649**, fold 2 **0.8747**. Noise band ±0.0044
  per fold. Report per-fold holdout, train AUC at the best epoch, the hard / typical cohorts, best-epoch and curve shape.
- **Promotion:** an arm that clears the band on both folds, or helps the hard cohort, gets all 5 folds before any
  claim. Augmentation is a variance-reduction-type change, the kind that has transferred to the LB before (TTA:
  local +0.0059 → LB +0.004). A 2-fold SAME therefore does not rule an arm out for a 5-fold + LB check.

## Already in the baseline recipe (every arm inherits these)
| augmentation | setting |
|---|---|
| rigid affine | rotation ±8°, zoom-in 0–8 %, shift ±5 % (`AUG_ROT_DEG`, `AUG_SCALE`, `AUG_SHIFT`) |
| intensity | multiplicative ±10 % (`AUG_INTENSITY`) |
| slice-position jitter | random triplet centres at train; deterministic at eval |
| slot dropout | p = 0.2 per present series, never empties the bag (`SLOT_DROP_P`) |
| flips | **none** by design — knees are normalised to one laterality |

## All augmentations: tried, queued, and not yet implemented

### A. Screened or started (folds 0, 2)
| # | arm / run dir | flags | what it does | fold 0 | fold 2 | verdict / state |
|---|---|---|---|---|---|---|
| 1 | `aug-affine-strong` | `--aug-rot 20 --aug-shift 0.10 --aug-scale 0.15` | stronger rigid affine, matching the lumbar-2024 1st-place setting | **0.8656** (+0.0007), best ep 29, train 0.9552 | **0.8758** (+0.0011), best ep 31, train 0.9608 | **SAME.** Pooled f0+f2 0.8702 vs 0.8694; hard cohort 0.7091 vs 0.7155 (−0.0064), typical +0.0017. Regularises: lower train AUC at the peak on fold 0, peak delayed on fold 2 (ep 31 vs 17). Done. |
| 2 | `aug-intensity05` | `--intensity-p 0.5` | `intensity_bag`: per-series contrast U(0.8, 1.2) about the mean, brightness ±0.08, gamma U(0.8, 1.25); of augmented bags 30 % also get Gaussian noise and 20 % blur | **0.8628** (−0.0021), best ep 29, train 0.9633 | best so far **0.8716** at ep 13; stopped at ep 19 (resume.pt saved) | fold 0 SAME; **fold 2 unfinished** — resume with `--resume`, it continues from epoch 19 |

### B. Implemented, queued, never run
| # | arm / run dir | flags | what it does | why it is in the queue |
|---|---|---|---|---|
| 3 | `aug-mirror05` | `--mirror-p 0.5` | `mirror_bag`: left-right flip of the whole study with a **medial/lateral label swap** (Medial↔Lateral Meniscus, Medial↔Lateral OA) | flips with label swap appear in ~9 of 16 top RSNA solutions; measured null once on the old CLS family (+0.0018, 3 folds), never on window-MIL |
| 4 | `aug-mixup04` | `--mixup-alpha 0.4` | `mixup_bag`: pixel mixup of two studies' bags, labels and weights mixed by λ ~ Beta(0.4, 0.4) | cervical-spine 2022 1st place; aneurysm 2025 9th; started once on the CLS family, never measured |
| 5 | `aug-elastic05` | `--elastic-p 0.5 --elastic-alpha 0.03` | `elastic_bag`: smooth 4×4-grid displacement field, one warp shared across all slices of a series | elastic / distortion in ~5 of 16 top solutions |
| 6 | `aug-erase025` | `--erase-p 0.25` | coarse dropout: 1–6 holes, height 5–15 %, width 10–25 % | measured −0.0007 on the baseline family (2/5 folds); never on window-MIL |
| 7 | `aug-cutmix05` | `--cutmix-p 0.5` | `cutmix_bag`: one box pasted from another study, same box on every slice; labels mixed by the replaced-area fraction — an approximation for a top-k/max MIL readout | abdominal-trauma 2023 2nd place (p 0.5 / 1.0); 2 of 16 top solutions |

### C. Seen in top RSNA solutions, not implemented yet
| augmentation | where it was used | notes / how it would fit window-MIL |
|---|---|---|
| random resized crop (scale 0.5–1) | aneurysm 2025 5th, ICH 2019 1st, PE 2020 2nd (448 of 512) | ours is zoom-in only; a real crop changes which windows exist — keep the same crop across a series |
| perspective transform | abdominal trauma 2023 1st | same transform for every slice of a series |
| standalone blur / noise (motion, median, Gaussian) | lumbar 2024 3rd, aneurysm 2025 5th/6th | partly covered inside `intensity_bag`; a separate arm would isolate it |
| CLAHE | aneurysm 2025 5th (p 0.5), lumbar 2024 14th (preprocessing) | could be an augmentation or a fixed preprocessing step; must match at inference if fixed |
| stronger slice-index / coordinate jitter (±2 slices) | lumbar 2024 1st ("crucial") | ours jitters triplet centres; test a wider jitter range |
| sequence-order flip | lumbar 2024 2nd | reverses slice order within a series; the model has no explicit depth order today, so expect little |
| left/right mixing across series | lumbar 2024 2nd | combine series from different studies of the same label; needs a label rule |
| manifold mixup on window features | lumbar 2024 2nd | mix the head's 256-d window features instead of pixels; needs a MIL-specific mixing rule |
| mosaic | aneurysm 2025 9th (p 0.4) | detection-style; poor fit for study-level labels |
| RandAugment | PE 2020 2nd | policy search; costly to screen |
| 3D coarse dropout | abdominal trauma 2023 14th (p 0.1) | slab-shaped holes across slices; variant of arm 6 |
| rot90 / independent x-y-z flips | abdominal trauma 2023 14th | rot90 breaks MRI plane semantics; flips covered by arm 3 |
| histogram shift, wide gamma 0.5–2.5 | abdominal trauma 2023 14th (p 0.05) | stronger variant of arm 2 |
| TTA: rotations (9×), flips | lumbar 2024 2nd / 3rd / 7th, aneurysm 2025 2nd | inference-side, not training; current TTA is k10 ⊕ k6-shift (+0.004 LB) |

Sources and per-solution parameters: `docs/augmentation_research_rsna.md`.

## How to resume
1. **Check the GPU.** It is shared with other projects. Wait for ≥ 12 GB free, or ask the user before killing anything.
2. **Run the remaining arms**, in this order, from **bash** (zsh does not word-split `$BASE`):
   ```bash
   cd ~/projects/rsna-knee-abnormality-2026
   BASE="--backbone vit_base_patch14_dinov2.lvd142m --meta 1 --unfreeze-last 6 --lr-encoder 8e-6 --lr-new 1e-3 \
     --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --window-mil 1 --window-head mlp --window-topk 32 \
     --seed 2026 --resume --folds 0,2"
   .venv/bin/python scripts/train_v2_folds.py $BASE --intensity-p 0.5 --out models/aug-intensity05 >> outputs/aug_aug-intensity05.log 2>&1
   .venv/bin/python scripts/train_v2_folds.py $BASE --mirror-p 0.5 --out models/aug-mirror05 >> outputs/aug_aug-mirror05.log 2>&1
   .venv/bin/python scripts/train_v2_folds.py $BASE --mixup-alpha 0.4 --out models/aug-mixup04 >> outputs/aug_aug-mixup04.log 2>&1
   .venv/bin/python scripts/train_v2_folds.py $BASE --elastic-p 0.5 --elastic-alpha 0.03 --out models/aug-elastic05 >> outputs/aug_aug-elastic05.log 2>&1
   .venv/bin/python scripts/train_v2_folds.py $BASE --erase-p 0.25 --out models/aug-erase025 >> outputs/aug_aug-erase025.log 2>&1
   .venv/bin/python scripts/train_v2_folds.py $BASE --cutmix-p 0.5 --out models/aug-cutmix05 >> outputs/aug_aug-cutmix05.log 2>&1
   ```
   The guarded lane that waits for GPU memory and retries on out-of-memory is `outputs/smoke_runs/gpu_lane_v9.sh`.
   It expects the PID of a running intensity job as its first argument; for a fresh start, put `aug-intensity05`
   back at the top of its `ARMS` list and drop the PID wait.
3. **Resume behaviour.** `--resume` continues each fold from `resume.pt`. A fold that had already early-stopped is
   skipped (guard added 2026-09-12), so `aug-intensity05` fold 0 keeps 0.8628 and only fold 2 trains, from epoch 19.
4. **After each arm:** per-fold holdout from `models/<arm>/scores_folds.json`, train AUC at the best epoch from
   `fold*_curve.jsonl`, rank-pooled f0+f2 with hard / typical cohorts, a LEADERBOARD.md row and an EXPERIMENTS.md
   entry. Published labels only.
5. **Next formulations if the pixel-level arms stay flat:** manifold mixup on window features, same-crop random
   resized crop, and stronger slice-index jitter — the three highest-prevalence ideas not yet implemented.
