# 3D-aggregation campaign — plan and live record (started 2026-09-09 ~22:40)

Control: `wmil-mlp` (window-MIL, mlp head, top-32, max over series). 5-fold CV 0.8620,
fold 0 **0.8649**, fold 2 **0.8747**, OOF 0.8617, hard 0.7027. LB pending (56129452 / 56129528).

## Why (research summary, sources in EXPERIMENTS.md)
Every winning volumetric-classification recipe — RSNA'23 (2.5D→GRU→max), RSNA'24 (enc→LSTM→attn),
AnyMC3D (frozen 2D FM + task-query attention, beats 3D CNN/ViT/medical-3D FMs on 12 tasks),
Raptor (train-free DINOv2-L, beats 5 trained 3D FMs) — is a strong 2D encoder + a DELIBERATE
depth aggregator. True 3D SSL wins only at hospital scale (NeuroVFM: 5.24M volumes). We have 4407.
Our window-MIL treats (triplet, patch) as a flat bag: window (t,p) and (t+1,p) are unrelated
candidates though they are the same in-plane location one slice apart. That is the gap.

## Tier 1 — 3D aggregation on the working model (flags, code in window_mil.py / v2model.py)
| arm | flag | what | state |
|---|---|---|---|
| T1c | post-hoc `wmil_keval_sweep.py` | k_eval 6→8 (all 24 slices) × top-k 32/43 × z-filter none/smooth/pair on the TRAINED wmil-mlp-cv5 | **DONE: k8 CV 0.8639 = +0.0019, 5/5 folds, both top-k; k6/top43 −0.0005; post-hoc smooth −0.012…−0.018 and pair −0.017…−0.028, 0/5.** Free win at inference. Follow-up running: TTA with the k=6 view moved to k=8 (`wmil_tta_eval.py --views 10:none,8:shift --tag tta-k8`) |
| T1a | `--window-zsmooth smooth\|pair` | fixed z-priors on logits before top-k | **smooth: f0 0.8588 (−0.0061, 44 ep); f2 STOPPED at ep17 by user decision (best 0.8684 @ep16 vs 0.8747, running −0.009) — clearly below the control on both folds. `pair` SKIPPED (0/5 post-hoc, strictly more constrained). ~5 h saved → `dinoL`.** |
| T1b | `--window-depth gru` | biGRU along triplets per patch, residual, zero-init out | **NULL: f0 0.8620 (−0.0029), f2 0.8765 (+0.0018), mean −0.0006**, both inside 0.0044 run noise; train AUC ran +0.01 higher = capacity without held-out signal. Agrees with the post-hoc z-filters from the other direction: depth axis of THIS representation is exhausted. |
Screen protocol as before: folds 0 AND 2, seed 2026, byte-identical recipe otherwise.

| T1b-warm | `--init-from wmil-mlp/fold{fold}/best.pt --window-depth gru --train-only depth` | GRU on top of the trained checkpoint, everything else frozen; bit-exact start | **DONE, FLAT: f0 0.8655 (+0.0006, best ep = ep1), f2 0.8771 (+0.0024 slow creep), mean +0.0015** inside run noise. Third independent null on the depth axis. |

## Tier 2 — Gate #0 on frozen encoders (`gate0_residual.py`: ridge on wmil-mlp OOF residual, fold-aware, vs shuffled control)
| candidate | weights | extractor | state |
|---|---|---|---|
| Raptor-style DINOv2-L, all 24 slices × 6 slots, CLS / mean-patch / rproj K=16 | timm, ok | `embed_raptor.py` | **PASS** (28.8 min extract): resid R² +0.030 vs −0.010 shuf, corr +0.17, probe 0.7615, nested blend **+0.0060** |
| V-JEPA 2 ViT-L (fpc64-256), slices-as-frames | HF `facebook/vjepa2-vitl-fpc64-256` | `embed_vjepa.py` | **PASS** (10.2 min extract): resid R² +0.031 vs −0.011, corr +0.17, probe **0.7688**, nested blend **+0.0076**. New family → needs its own LB offset. (V-JEPA 2.1 ViT-B not public — hubconf → localhost:8300) |
| NeuroVFM / Vol-JEPA ViT-B (3D, brain-pretrained) | HF `mlinslab/neurovfm-encoder`, CC-BY-NC-SA | — | **PARKED 2026-09-10 00:08.** Five install attempts: `pip install -e .` pulls none of its 22 pinned deps; the code imports `flash_attn` (hard, in `models/vit.py`), `torch_scatter`, `wandb`, and two non-PyPI modules (`waldo`, `various`). No prebuilt flash-attn wheel for torch 2.6+cu124+py3.12; building from source is hours. Not worth it for a brain-pretrained model whose knee transfer is the weakest Tier-2 premise. Revisit only if Raptor AND V-JEPA both FAIL Gate #0 (then 'true 3D' is the last untested hypothesis). |
Gate #0 verdicts: PASS if residual-R² gap > 0.01, borderline 0.003–0.01, FAIL below. **Both PASS; combined R² +0.034 / blend +0.0072 ≈ V-JEPA alone → redundant, pick one.** Ridge α must be swept (α=100 gave negative R² both arms — fixed 01:25).

## Blends promoted (user, 14:30): wmil+TTA+Raptor (OOF 0.8730) and wmil+TTA+V-JEPA (0.8737) at fixed w=0.2 → two submissions, chained after local verification (`outputs/frozen_submit.log`). **Verify PASSED 15:08** (raptor: encoder bit-exact, probe Δ 1.6e-7, blend 0.8737=registered; vjepa: encoder rel 3.5e-6, blend 0.8748=registered). Frozen dataset uploaded (14 files, 2.5 GB). Gate-2 listing raced Kaggle's async unpack (403) → chain resumed with retries (`frozen_submit_chain2.sh`) → code version → kernels → gate 3 (fingerprints, transformers≥4.53, 0 nulls) → submit. Code: `src/dualstage/frozen_probe.py`, `kaggle_v2.predict_systems(probes=...)`, `blend_with_probes`; scripts `fit_probes.py`, `package_frozen_probes.py`, `make_frozen_blend_kit.py`, `verify_frozen_package.py`.

## dinoL fold 0 DONE 15:20: 0.8599 @ep30 vs 0.8649 = **−0.0050** (40 ep, 6.6 h at batch 2; train AUC tracked -B within 0.005 throughout → the 4× encoder reproduced the -B curve, no better). **fold 2 SKIPPED by user at ep5 (16:07).** Submissions 56144071 (raptor blend) / 56144072 (vjepa blend) in at 15:21.

## Tier 3 — both passed. Queued: `wmil3d-dinoL` (fine-tune DINOv2-L in the identical window-MIL recipe, batch 2) as the 4th training arm. V-JEPA fine-tuning needs a video-input model class — not built; its frozen-member blend is the actionable path.

## Decision 08:43 — user: skip smooth f2 + pair, start dinoL now. Done.

## Recommendation after GRU (05:24)
The two fixed-prior arms (smooth, pair) are strictly more constrained than the GRU and were 0/5 post-hoc; expected value ≈ 0. Recommend skipping them and running `dinoL` now (~5 h saved). Lane left as queued (covers all directions) pending the user's call.

## Order / lanes
GPU: T1c sweep (~1 h) → Raptor extract (~1 h) → T1a-smooth, T1a-pair, T1b-gru 2-fold screens (~1.7 h/fold/arm ≈ 10 h) → V-JEPA extract.
CPU: gate0 as embeddings land; V-JEPA / NeuroVFM extractor scripts; write-ups.

## V-JEPA campaign (user, 16:10) — order: 1 window-MIL on tokens (frozen → unfreeze-6) · 2 mean-probe unfreeze-6 · 3 depth-resolved probes
Code: `src/dualstage/vjepa_mil.py` (VJepaEncoder with block-split freezing + grad-ckpt, WindowMILHead, MeanProbeHead),
`scripts/cache_vjepa_tokens.py` (84 GB f16 token cache, checked vs the Gate #0 extraction), `scripts/train_vjepa_folds.py`
(same protocol as train_v2_folds: weighted BCE, AMP, clip 5, val-optimal ckpt, run contract). Verified: block-split encoder
bit-exact vs HF; unfreeze-6 grads only in last 6 blocks + norm (75.6M); 4.6 GB / 0.5 s per 4-study step; trainer smoke
epoch-0 = 0.7650 = the Gate #0 probe's fold-0 score. Lane: `outputs/gpu_lane_vjepa.log`, `outputs/vjepa_train.log`.
Arm 3 (CPU): depth-max probe 0.7587 / blend 0.8730; mean+max+std 0.7681 / 0.8735 — no gain over the mean (0.7688 / 0.8737)
for a LINEAR probe; 8-position probe running.
Fusion brainstorm (user): A union-bag (both encoders' tokens in one top-k→max bag, own proj + source emb) → first;
B channel-concat on a resampled grid; C cross-attention (zero-init; DPT-style ignore risk); D late fusion = current submissions.

**Arm 3 DONE (17:03):** depth-resolved LINEAR probes on V-JEPA: max 0.7587 / mean+max+std 0.7681 / all 8 positions (49K-dim) 0.7700 vs mean 0.7688; blends 0.8730 / 0.8735 / 0.8735 vs 0.8737. **SAME** — a linear probe cannot use the depth structure.
**Arm 1a fold 0 DONE (17:03):** window-MIL (top-24 → max) over FROZEN V-JEPA tokens = **0.7759 @ep29** vs linear mean probe 0.7656 → **+0.0103 standalone**. The nonlinear top-k readout over the 3D tokens beats the mean over the same tokens. Fold 2 running.
**Arm 1a fold 0 as a BLEND MEMBER (the number that matters):** wmil+TTA + arm1a at w=0.2 = **0.8712** vs + linear probe = **0.8748** (wmil+TTA alone 0.8694). Better standalone, WORSE as a member: residual correlation with wmil rose 0.737 (probe) → 0.807 (arm1a). Training the head on the same labels with the wmil-winning readout pulled its errors toward wmil's — exactly the decorrelation trade-off flagged before launch. Verdict on the standalone axis BETTER, on the blend axis WORSE.

## kNN memory post-hoc (user idea, go 2026-09-10 17:57) — queued after V-JEPA 1b fold 0
Windows that drive each window-MIL call (per-label top-32 per series, in the head's own 256-d
space) are dumped per fold by `scripts/wmil_dump_windows.py` → `cache/wmil_windows/fold{f}/`.
`scripts/knn_memory_gate.py` builds a label-specific memory from the TRAIN fold, kNN-votes
(k=30, cosine; mean and softmax-weighted) the held-out windows, reads out mean-over-32 → max /
mean over series, and runs Gate #0 (residual ridge vs shuffled, standalone AUC, nested-w blend,
residual corr, hard/typical). Chain: `outputs/smoke_runs/knn_memory_chain.sh`, log
`outputs/knn_memory.log`, results `outputs/knn_memory/gate_folds*_k30.json`. Folds 0,2 first,
then 1,3,4 → 5-fold OOF csv for registration. Clustering (k-means / HDBSCAN prototypes) only if
the gate passes — it is compression, not signal.
