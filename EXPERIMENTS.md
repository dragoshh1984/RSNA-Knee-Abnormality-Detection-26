# Experiment journal — RSNA Knee Abnormality 2026

One entry per scored run, including negatives: config path, seed, code/label-set version,
what & why, result. Newest first.

---

## 2026-09-14 — tenrec submission kit (wmil ×5 + babirusa consensus + per-fold heads): parity PASS 5/5 folds; not uploaded

**What / why.** Coordinator request: deploy the 3D agent's `tenrec` stacker in two variants, (a) consensus from every
3rd slice (OOF 0.8744) and (b) from the production band (OOF 0.8765), vs wmil k6 0.8617.
- **Code:**
  - `src/lift3d/infer_tenrec.py` imports the decode (`infer3d.iter_decoded` / `batch_manifest` / `fill_2d`), the wmil
    member path (`infer_v2`), `lift3d_babirusa_consensus.study_features` and `lift3d_tenrec_stack.design`.
  - Only the dump's per-slice forward is restated (its script imports monitor_hook unguarded).
  - `infer3d`'s decode iterator moved to module level: a pure refactor; markhor ×5 GPU verify re-run, probabilities and
    tokens identical.
- **Heads:** per-fold heads, fold-k head applied to wmil member k (`weights_wmil` checkpoints are byte-identical to
  wmil-mlp-cv5). Why:
  - Each fold-k head is exactly the head that produced fold-k's OOF, so the deploy path is gated against the scored
    OOF.
  - Every head was fit on single-model out-of-fold maps, the same kind of map each member produces on test studies.
  - A full-data refit was not scored.
  - The step3 / band heads were REFIT (their runs were `--no-write`): per-fold AUCs reproduce the recorded ones exactly
    (|Δ| 0.0, C = 0.01 on every fold); fold 0 equals the script's `head()`; the numpy application equals
    `predict_proba` (2e-16). `scripts/package_tenrec_heads.py` → `outputs/kaggle_submission/weights_tenrec/` (165 kB).
- **Members:** head applied per member, then per-member pct ranks over all test studies averaged (rank scope "all").

**Parity** (`scripts/verify_tenrec_package.py`, GPU fp32, 16 held-out studies per fold, only that fold's member; gate
mean |Δp| < 1e-4, max < 1e-3):

| fold | k6 vs recorded (max) | logits vs dump (mean / max) | step3 head vs OOF mean / max | band head vs OOF mean / max | features max | pass |
|---|---|---|---|---|---|---|
| 0 | 1.2e-7 | 1.2e-6 / 0.0078 | 1.3e-7 / 1.8e-6 | 1.2e-7 / 3.0e-6 | 1.2e-5 | ✅ |
| 1 | 1.3e-7 | 9.5e-7 / 0.0078 | 9.4e-8 / 1.6e-6 | 5.1e-8 / 1.1e-6 | 7.3e-6 | ✅ |
| 2 | 1.8e-7 | 9.6e-7 / 0.0078 | 1.2e-7 / 1.4e-6 | 8.8e-8 / 2.2e-6 | 1.6e-5 | ✅ |
| 3 | 7.7e-8 | 1.4e-6 / 0.0078 | 1.6e-7 / 5.4e-6 | 4.9e-8 / 1.4e-6 | 8.7e-6 | ✅ |
| 4 | 1.5e-7 | 9.5e-7 / 0.0039 | 2.0e-7 / 1.8e-6 | 1.4e-7 / 2.5e-6 | 1.6e-5 | ✅ |

- Slot presence identical everywhere. The head-parameter control is ~1e-16.
- **Residual source:** the runtime-features-only control equals the head residual, and the runtime-k6-only control is
  ~4e-9. So the residual comes from the per-slice logits: fp32 at a different batch size than the dump, stored fp16
  (max = one fp16 step).
- **GPU memory exceeded the ≤ 2 GB limit:** torch reserved 1.99 GB, and the timing run was sampled at 2,948 MiB per
  nvidia-smi.

**Cost** (`scripts/tenrec_timing.py`, one member, 16 fold-0 studies, shared RTX 5090, dump chunk 8, k6 batch 1):
- k6: 0.084–0.093 s/study (27.8 images).
- step3 dump: 0.195 s (53.9 images, ×2.32 k6 time).
- band dump: 0.300 s (84.2 images, ×3.24).
- consensus features: 0.05 CPU-s per study per member.

**T4 projection** (NOT measured): k6 0.714 s/study-member (wmil ×5 1.8 h anchor), dump = k6 × local ratio, decode
1.20 × 1,758 s, features × 1.5.
- **(a) step3 ≈ 5.1 h:** k6 1.31 + dump 3.04 + decode 0.59 + features 0.14 + fixed 0.04.
- **(b) band ≈ 6.3 h:** dump 4.25.
- Both under TIME_BUDGET 8 h.

**CPU smoke:** both notebooks on the 3 local studies give 3 rows, 0 nulls; 5/5 wmil fingerprints each.

---

## 2026-09-14 — Audit: `kaggle_v2`'s per-chunk ranking costs ≈ 0.001 macro AUC in every single-system notebook

**What / why.** Found while matching the 3D blend to the OOF definition.
- **What the default does:** `predict_systems` defaults to rank_scope "chunk". It ranks EACH MEMBER's probabilities
  (TTA views already averaged) per label within 384-study chunks of the sorted-UID test list, then averages the
  members.
- **What reaches the submission:** `write_submission`'s global rank is monotone, so the column is a global rank of
  member-averaged within-chunk ranks. That holds for every `kaggle_v2` submission: v2dino, wmil ×5 ± TTA, the
  distillation / label-noise / Qwen-mix variants, the kNN and probe blends, binturong.
- **Why it isn't harmless:** AUC is computed over studies from different chunks, and a chunk-local monotone transform
  equals the global one only when the chunk is the whole set.

**Simulation** (`scripts/audit_chunk_ranking.py` → `outputs/chunk_ranking_audit.json`, CPU):
- **Setup:** OOF of `wmil-mlp-cv5` and `binturong-cv5`, one prediction per study (a single "member": the distortion is
  shared by every member of a chunk). Published labels. Notebook chunking (sorted UID, blocks of 384) plus 20 random
  orders. All 4,407 studies, and 20 random 1,322-study subsets (the hidden test: chunks 384/384/384/170).

| run | input | scenario | global | per-chunk | Δ mean | Δ min (worst) |
|---|---|---|---|---|---|---|
| wmil-mlp-cv5 | fold-rank OOF | 4,407, sorted UID | 0.8617 | 0.8610 | −0.0008 | – |
| wmil-mlp-cv5 | fold-rank OOF | 4,407, 20 random orders | 0.8617 | 0.8607 | −0.0010 | −0.0015 |
| wmil-mlp-cv5 | fold-rank OOF | 1,322 subsets, sorted UID | 0.8623 | 0.8613 | −0.0010 | −0.0020 |
| binturong-cv5 | fold-rank OOF | 4,407, sorted UID | 0.8658 | 0.8650 | −0.0009 | – |
| binturong-cv5 | fold-rank OOF | 4,407, 20 random orders | 0.8658 | 0.8649 | −0.0010 | −0.0015 |
| binturong-cv5 | fold-rank OOF | 1,322 subsets, sorted UID | 0.8664 | 0.8654 | −0.0010 | −0.0020 |

- **Raw pooled probabilities** give the same picture: −0.0007…−0.0010 mean, −0.0020 worst.
- **Per label:** the worst label loses −0.002…−0.003 on average, down to −0.006 (Fracture and other rare labels).
  Across 160 paired draws the delta was positive once (+0.00006).
- **Reading:**
  - It is a small, near-systematic loss of ~0.001 AUC, ~2× that in bad chunk draws.
  - The earlier LB numbers and proxy→LB offsets include it, but they differ from each other by more than this.
  - `rank_scope="all"` removes it at no cost (raw per-member probabilities < 1 MB).
- **Decision pending (coordinator):** whether "all" becomes the default for single-system notebooks. No shipped
  notebook was changed; the 3D blends already use "all".

---

## 2026-09-14 — 3D-lift submission kit (markhor, kagu, binturong blend): fold-0 parity PASS on GPU; not uploaded, not submitted

**What / why.** The user wants the 3D-lift branch submitted: `markhor` and `kagu` standalone, plus the better arm blended
with binturong. No inference path existed. Added `src/lift3d/infer3d.py`, which goes from test DICOMs to 12
probabilities by importing the training modules: the manifest row rule, `slice_cache.process_series`,
`data3d.build_index` + `StudyTokens(train=False)` and `net3d.lift_batch` + `TamarawNet`. Also added
`scripts/{package,verify}_lift3d_package.py`, `scripts/make_lift3d_submission_kit.py`, and an additive
`cache_builder` hook in `kaggle_v2.predict_systems`, so the blend decodes every slice once. Weights datasets hold fold
0 only for now: 0.36 GB each, most of it the shipped DINOv2-B @336 safetensors, plus `pca.npz`.

**Parity gate (fold 0, 16 held-out studies, GPU fp16, torch peak 1.42 GB):**
- **Structural checks, all exact:** manifest rows (71 series), frames, pixels (0 of 271,853,568 differ), the 2D cache
  cut from the shared decode (0 bytes, mask and n_distinct equal), and `triplet_index`.
- **Tokens:** bit-identical on all 2,408 slices.
- **Probabilities vs `preds_val.csv`:** markhor mean |Δp| 8.6e-6, max 5.8e-5; kagu mean 1.3e-6, max 7.2e-6. Gates were
  1e-5 / 1e-4, fixed before running.
- **CPU smoke** from the code-dataset copy on the 3 local test studies: standalone gives 0 nulls; the shared decode
  equals `build_cache` byte for byte; binturong ×5 ranks are identical with either builder; the blend writes 0 nulls.

**Negative / diagnostic findings, kept:**
- **fp16 kernels depend on batch size.** Rebuilding the dump's own batches of 48 with TF32 gives bit-identical tokens.
  TF32 off gives relative L2 2.8e-4; batch 16 gives 2.5e-3–6e-3. So `infer3d` encodes at 48 and pads the last batch.
- **Kagu at batch 16** failed the probability gate: mean 1.5e-4, max 9.2e-4, Pearson 0.9999996. The lift+net path
  alone was 1.3e-6. This is the size of deviation to expect from a T4's own fp16 kernels.
- **CPU fp32** (2 studies) gave mean 5.6e-4, from token precision.
- **TF32 moves the fp32 encoder fingerprint** by 3.7e-4 relative, so the check forces it off.

**Runtime projection** (T4, 1,322 studies, NOT measured on Kaggle):
- **3D ×5:** ≈ 1.0–1.25 h. Decode 1.20× the 2D decode (≈ 35 min), DINOv2 fp16 on 150 images/study (20–33 min), lift
  + nets ≈ 5 min.
- **Blend binturong ×5 no-TTA + 3D ×5:** ≈ 3.6–3.8 h with the shared decode.
- **Blend + TTA:** ≈ 8.0–8.3 h. Over the 8 h TIME_BUDGET, so not shipped.

**3D grid TTA** (coordinator-approved; `scripts/lift3d_tta_eval.py`, `outputs/lift3d/tta_eval.json`):
- **Views:** identity and ±2.25 mm (half a voxel) along the canonical diagonal, over the same cached tokens, on full val
  folds. Pre-registered rule: `diag3` must beat no-TTA on all three runs.
- **Result:** it did. markhor f0 0.8417 → 0.8421 (+0.0004); kagu f0 0.8429 → 0.8437 (+0.0008); markhor-f2-s2 f2
  0.8522 → 0.8533 (+0.0011). Hard cohort +0.0010…+0.0012.
- **diag2** (identity + one shift) gained less on every run: +0.0002 / +0.0006 / +0.0006.
- **Reading:** small and paired on the same models, each inside one-fold seed noise, but the sign held everywhere.
- **Shipped as** `notebook_{markhor,kagu}-tta` and `notebook_binturong-kagu-tta` (binturong without TTA). About +10 min
  on a T4, projected.
- **markhor 5-fold list** (coordinator): folds 1–3 on seed 2027 (`-s2`), folds 0 and 4 on seed 2026. Confirmed at
  merge.

**markhor ×5, packaged and verified (after merge).**
- **Package:** folds f0 `markhor`, f1–f3 `-s2`, f4 `markhor-f4`; 0.42 GB.
- **GPU parity passes on all five folds** against each fold's own `preds_val.csv`: mean |Δp| 5.7e-6–8.6e-6, max
  2.5e-5–6.1e-5. Tokens are bit-identical and every structural check is exact.
- **Notebooks:** `markhor`, `markhor-tta`, `binturong-markhor`, `binturong-markhor-tta`. W3D = 0.2 is the OOF sweep's
  pick: CV +0.0059 over binturong, 5/5 folds, hard −0.0008.
- **Blend-ranking fix:** `kaggle_v2.predict_systems(rank_scope="all")`, so every member is ranked over all test studies
  as in the OOF definition. Before, members were ranked within 384-study chunks. The default is unchanged.
- **Smokes:** all four notebooks executed on 3 test studies give 3 rows and 0 nulls.
- **Projected T4:** 1.0–1.2 / 1.2–1.4 / 3.6–3.8 / 3.8–4.0 h.

**`notebook_wmil-tta-markhor`** (user request):
- **What:** wmil ×5 + TTA, as in 56129528 (LB 0.942), blended 0.8 / 0.2 with markhor ×5 no-TTA. Global member ranking.
  OOF sweep CV 0.8737 (+0.0058 over wmil+TTA, 5/5 folds, hard +0.0005).
- **Checks:** shared-decode 2D inputs byte-identical to `build_cache`; 5/5 wmil fingerprints ok; 2 TTA views active;
  CPU smoke 3 rows, 0 nulls.
- **Projected T4:** ~4.6–4.8 h.

Details and the 5-fold commands are in `NEXT_STEPS_3d_lift.md` § Submission kit.

---

## 2026-09-14 — binturong-cv5: fine-tuned TIPSv2 × DINOv2 fusion, 5 folds — CV +0.0042 over production, 5/5 folds

**What / why.** Promotion of `binturong` along the user ladder:
- fold 0 +0.0031;
- fold 2 +0.0062, clearing the +0.004 bar;
- then folds 1, 3, 4, with the user also promoting it "to the end".

It tests whether TIPSv2-B patch tokens add information to fine-tuned DINOv2-B window-MIL when both encoders train and a per-branch loss forces each to be useful on its own.

**Config.**
- Script and flags: `scripts/train_v2_folds.py --window-mil 1 --window-head mlp --window-topk 32 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --seed 2026 --meta 1 --lr-schedule onecycle --unfreeze-last 6 --lr-encoder 8e-6 --lr-new 1e-3 --backbone vit_base_patch14_dinov2.lvd142m --backbone2 tips:google/tipsv2-b14 --fusion gate --fusion-aux 0.5 --fusion-drop 0.2`.
- Labels: `report_labels_v2` + gold. Split: frozen report-hash 5-fold.
- Run dirs: `models/binturong` (f0), `models/binturong-f2`, `models/binturong-f134`.
- Merge: `scripts/wmil_merge_folds.py` → `models/binturong-cv5`, registered under campaign `tips-fusion`, manifest rebuilt.
- Chain: `outputs/tips_fusion/chain_binturong_cv5.sh`.

**Result (published labels).**

| fold | binturong | `wmil-mlp-cv5` | Δ | best ep | in-epoch train at best |
|---|---|---|---|---|---|
| 0 | 0.8680 | 0.8649 | +0.0031 | 25 | 0.9564 |
| 1 | 0.8524 | 0.8485 | +0.0039 | 22 | 0.9467 |
| 2 | 0.8809 | 0.8747 | +0.0062 | 25 | 0.9508 |
| 3 | 0.8615 | 0.8587 | +0.0028 | 22 | 0.9394 |
| 4 | 0.8681 | 0.8630 | +0.0051 | 18 | 0.9235 |
| **CV** | **0.8662 ± 0.0093** | 0.8620 ± 0.0085 | **+0.0042** | | |
| OOF (rank-pooled) | 0.8658 | 0.8617 | +0.0041 | | |
| hard (441) / typical | 0.7102 / 0.8741 | 0.7027 / 0.8720 | +0.0075 / +0.0021 | | |

- **Statistics:** paired per-fold Δ has mean +0.0042 and sd 0.0014.
  - Nadeau–Bengio corrected resampled t = 4.42 (df 4, p 0.012).
  - Wilcoxon signed-rank p = 0.0625, the smallest possible with 5 folds all positive.
  - One seed. The one-fold seed noise measured on wmil is 0.0044, so no single fold would settle it; the consistency over 5 folds does.
- **Per label (CV):**
  - Up: Lateral Meniscus +0.013, Fracture +0.012, Effusion +0.012, ACL +0.009, Lateral OA +0.005, Baker's +0.004, Medial Meniscus +0.004, Contusion +0.001.
  - Down: PF OA −0.007, Synovitis −0.006, MCL −0.004, Medial OA −0.003.
- **Per study** (OOF, within-fold rank of each label's prediction, correct-side rank averaged over labels): mean Δ +0.0016, median +0.0013, 51.2 % of 4407 studies helped. The gain is spread thinly, not driven by a few studies.
  - Most helped: …6099792199 +0.341, …4537629865 +0.234, …7177887969 +0.232.
  - Worst hurt: …3916272476 −0.396, …9280193085 −0.299, …9886917274 −0.268. None of the six is in the hard cohort.
  - The hard cohort's AUC gain (+0.0075) does not show up as a per-study mean (+0.0002). The gain is in how the hard studies are ranked against each other, not a uniform shift.
- **Train metric:** no clean in-sample pass was written for these v2 folds (no `preds_train.csv`). The in-epoch augmented train AUC at the best epoch is 0.92–0.96, against 0.85–0.88 held out. That is the usual fine-tuned window-MIL gap, and the val curves peaked at epochs 18–25 before early stopping.

**Reading.**
- The fusion is a real, small, consistent gain over the production model on every fold and cohort.
- The per-branch loss is the component that carries it: `dugong`, the same fusion without it, was −0.0008 on fold 0.
- **Costs and caveats:**
  - About 2× inference: projected T4 ×5 no-TTA ≈ 3.1 h, ×5 + TTA ≈ 7.5 h. That makes it an accuracy-slot system; on the efficiency track it loses.
  - The LB offset for this fusion is unmeasured. The window-MIL no-TTA offset (+0.076) would put it near 0.942, but a new backbone family can shift the offset (governing fact 1).
  - One seed.

**Next.**
- 5-fold submission kit: done 04:00. All 5 folds PASS the packaged-path verification (16 held-out studies per fold; mean |Δp| ≤ 7.2e-7, Pearson 1.0000000, AUCs equal the holdouts), and both notebooks are rebuilt (`outputs/kaggle_submission/verify_binturong.json`).
- **Submitted on user request (2026-09-14 06:17–06:19 local)** by `outputs/tips_fusion/binturong_submit.log`. The chain uploaded the weights dataset `dragoshh1984/rsna-knee-binturong-weights` (5 folds + TIPSv2 snapshot), versioned the code dataset, pushed both notebooks, gated on the kernel logs (5 fingerprints, 5 members blended, TTA flag, no traceback, `submission.csv` present), and confirmed each submission by its presence in the submissions list:
  - **56220130**: binturong ×5, no TTA (compare 56129452, wmil ×5 no TTA, 0.938);
  - **56220154**: binturong ×5 + TTA (compare 56129528, wmil ×5 + TTA, 0.942).
  - **LB (2026-09-14): 56220130 = 0.939, 56220154 = 0.935.**
    - binturong no-TTA is +0.001 over wmil ×5 no-TTA (0.938), much less than the local +0.0041 OOF. Offset +0.073 (OOF 0.8658).
    - TTA HURT binturong (−0.004), unlike wmil (+0.004): wmil's TTA policy does not carry over to the fusion model.
    - The best LB is still wmil ×5 + TTA, 0.942.
  - **3D and blend submissions, same day:**
    - markhor ×5 no-TTA 56223710 = **0.899** (OOF 0.8346 → offset +0.064).
    - markhor ×5 + diag3 TTA 56223850 = 0.899 (no TTA gain).
    - binturong+markhor blend w0.2 no-TTA 56223754 = **0.938**: the local +0.0059 did not transfer; −0.001 vs binturong alone. This is the 4th cross-family blend that gained locally and gave ≤0 on the LB.
    - The blend-with-3D-TTA submission was cancelled before its retry.
- Candidates, not started:
  - (a) TIPSv2 as a training-only teacher, for single-encoder runtime;
  - (b) tune per-branch loss weight / branch dropout (untuned 0.5 / 0.2);
  - (c) a second seed if the LB result is ambiguous.

---

## 2026-09-13 — binturong submission kit (packaged + verified on CPU; not uploaded, not submitted)

User promoted binturong to a submission regardless of the 5-fold outcome, one seed. Package
`outputs/kaggle_submission/weights_binturong/` = folds {0, 2} (693 MB each, fp32) + vendored TIPSv2-B/14 snapshot
(vision-only safetensors 345 MB) = **1.73 GB**; `infer_v2.build_member` gained fusion members and `tips:` snapshot
resolution (existing wmil member fingerprint unchanged, |Δ| 2e-5). Scripts: `package_fusion_weights.py`,
`verify_fusion_package.py`, `make_binturong_submission_kit.py`. **Verification (CPU, 16 held-out studies/fold vs
`preds_val.csv`)**: fold 0 mean |Δp| 6.2e-7 / max 3.5e-6 / Pearson 1.0000000; fold 2 7.1e-7 / 4.1e-6 / 1.0000000;
both preds files pair with their holdouts (0.8680, 0.8809). Notebook call chain from the code-dataset copy on the 3
local test studies: fingerprints ok, 0 nulls. **Runtime projection (T4, not measured)**: local model-cost ratio
binturong/wmil 1.98 (no TTA) / 1.93 (TTA) on a shared RTX 5090 → ×2 ≈ 1.5 h, ×5 ≈ 3.1 h no TTA; ×5 + TTA ≈ 7.5 h
(thin margin under TIME_BUDGET 8 h). Re-package with all five folds once `binturong-f134` finishes — commands in
`NEXT_STEPS_tips_fusion.md` § Submission kit.

---

## 2026-09-12 — TIPSv2 × DINOv2 fusion, phase 1 (frozen-feature probes): every arm that entered the ladder gains 5/5 folds; best +0.0131 OOF

**What & why.** User idea: TIPSv2-B (Google DeepMind, CVPR'26, arXiv:2604.12012 — text-aligned dense
features, iBOT++ on all patch tokens) as a second backbone next to DINOv2, with a learnable gate between
the two embeddings so the supervision decides which to use. Same patch size 14 → identical 24×24 grid at
336 px, so per-window fusion is well defined. Plan agreed with the user: probes with the prior
frozen-bank method first (phase 1), then window-MIL over frozen encoders (phase 2), fine-tuning later.
Screening ladder (user rule): fold 0 → gain ≥ +0.005 over the arm's control → fold 2 → gain there too →
5 folds. Arms are named after rare animals (new global rule).

**Code (uncommitted; HEAD e1e2be5 + working tree).**
- `src/dualstage/tips_encoder.py` — TIPSv2 vision tower imported from the HF snapshot's own
  `image_encoder.py`, weights loaded strictly from `model.safetensors` (no `trust_remote_code`, no
  sentencepiece), SDPA attention (max|Δ| vs reference 1.6e-5), timm-ViT tapped-path contract.
- `scripts/build_featbank_pretrained.py` — `tips:` encoder kind, `--out-mpatch` (mean patch token
  bank), `--emb-prefix` (Gate #0 embeddings).
- `src/dualstage/stage2.py` `Fusion2` (FSUM / FGATE / FGATE_REG / FFILM); `scripts/train_stage2.py`
  `--bank2`, per-branch loss, eval-time stream ablation, gate means, held-out predictions saved,
  cohorts on fold subsets.
- `src/dualstage/v2model.py` + `scripts/train_v2_folds.py` — `--backbone tips:…`, `--backbone2`,
  `--fusion {cat,sum,gate,film}`, `--fusion-aux`, `--fusion-drop` (window-MIL, frozen encoders only).
  Existing path verified unchanged: `wmil-mlp-cv5` fold-0 predictions reproduced to 4.7e-6.
- `scripts/register_stage2.py`. Chains and logs: `outputs/tips_fusion/`.

**Data / labels / split.** `cache/dualstage_24sl_336px`; `read_labels()` = `report_labels_v2`
(published) + 58 gold; frozen report-hash folds. Banks (pretrained-frozen, k=16 triplets, 336 px):
`cache/featbank_{dinov2b,tipsv2b}_pre` (CLS) and `…_pre_mpatch` (mean patch token);
Gate #0 embeddings `cache/embeddings/{dinov2b,tipsv2b}_pre_*`. Phase 0 on real MRI: no high-norm artifact
tokens (max/median patch norm 1.56 DINOv2-B, 1.60 TIPSv2-B); token norms differ ≈45 vs ≈14, hence
per-stream LayerNorm before any fusion; throughput equal (~1190 img/s bf16).

**Recipe.** `train_stage2.py` defaults (40 epochs, AdamW lr 1e-3 cosine, batch 64, d 256, dropout 0.2,
feat-drop 0.1, k_train 6 / k_eval 6), seeds 2026–2030. FGATE_REG = per-branch loss weight 0.5 + branch
dropout 0.2, untuned. Gate zero-initialised (g = 0.5 at step 0), FiLM identity at init. CV = mean over
folds of the 5-seed mean; OOF = seed mean of rank-pooled OOF; hard/typical from seed 0.

**Results — 5 folds** (Δ vs the arm's control; "abl −D / −T" = held-out AUC with the DINOv2 / TIPSv2
stream removed at eval, 5-fold mean):

| arm | streams | fusion | CV | OOF | ΔOOF | Δhard | Δtypical | folds + | paired sd | train | gate on D | abl −D | abl −T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| saola-cls-cv5 | D CLS | control | 0.8014 | 0.8012 | – | – | – | – | – | 0.8420 | – | – | – |
| aye-aye-cls-cv5 | D+T CLS | gate + aux + drop | 0.8077 | 0.8074 | +0.0063 | +0.0037 | +0.0056 | 5/5 | 0.0013 | 0.8554 | 0.72 | 0.7913 | 0.8008 |
| fossa-cls-cv5 | D+T CLS | gate | 0.8081 | 0.8078 | +0.0066 | +0.0039 | +0.0057 | 5/5 | 0.0014 | 0.8605 | 0.67 | 0.7032 | 0.7806 |
| saola-mpatch-cv5 | D mpatch | control | 0.7954 | 0.7952 | – | – | – | – | – | 0.8257 | – | – | – |
| numbat-mpatch-cv5 | D+T mpatch | concat | 0.8032 | 0.8029 | +0.0077 | +0.0057 | +0.0076 | 5/5 | 0.0018 | 0.8371 | – | – | – |
| tuatara-mpatch-cv5 | D+T mpatch | fixed 0.5 | 0.8027 | 0.8025 | +0.0073 | +0.0050 | +0.0076 | 5/5 | 0.0012 | 0.8332 | – | 0.7800 | 0.7775 |
| aye-aye-mpatch-cv5 | D+T mpatch | gate + aux + drop | 0.8085 | 0.8083 | **+0.0131** | +0.0098 | +0.0135 | 5/5 | 0.0025 | 0.8472 | 0.53 | 0.7984 | 0.7944 |
| fossa-mpatch-cv5 | D+T mpatch | gate | 0.8082 | 0.8080 | +0.0128 | **+0.0116** | +0.0130 | 5/5 | 0.0024 | 0.8547 | 0.53 | 0.7533 | 0.7613 |
| axolotl-mpatch-cv5 | D+T mpatch | FiLM | 0.8070 | 0.8067 | +0.0116 | +0.0149 | +0.0101 | 5/5 | 0.0027 | 0.8671 | – | 0.5988 | 0.7467 |

Seed sd per run 0.0003–0.0010; fold sd ~0.011, so the paired per-fold deltas are the evidence.

**Fold 0 only — did not clear +0.005 (negatives kept):** vaquita-cls (TIPSv2 CLS alone) 0.7850, −0.0084
(train 0.816 vs 0.845: fits worse, not overfitting) · numbat-cls +0.0025 · tuatara-cls +0.0011 ·
axolotl-cls +0.0033 · vaquita-mpatch (TIPSv2 mean-patch alone) 0.7919, **+0.0041** — TIPSv2 loses to
DINOv2 on the global token and beats it on patch tokens.

**Gate #0** (`gate0_residual.py`, ridge on `wmil-mlp-cv5` OOF residual, 5-fold, row-shuffled control):
residual-R² gap DINOv2-B CLS 0.0411 / mpatch 0.0398; TIPSv2-B CLS 0.0399 / mpatch 0.0393. All "PASS",
but TIPSv2 − DINOv2 = −0.0012 / −0.0005: frozen TIPSv2 predicts the production model's errors no better
than any frozen encoder does. Linear-probe AUC TIPSv2 CLS 0.7868 vs DINOv2 0.7741.

**Reading.**
- Fusing frozen TIPSv2 with frozen DINOv2 beats frozen DINOv2 on every fold, for every fusion that was
  promoted. On patch-token features a learned gate gives ~1.7× the gain of concatenation or a fixed
  average (+0.013 vs +0.0075); on CLS features gating adds little over concatenation (+0.0065 vs +0.0025
  fold 0).
- The per-branch loss does not change the score (aye-aye ≈ fossa on both views) but changes the solution:
  with it each stream stands alone (removing one costs ~0.01); without it the streams co-adapt (removing
  one costs 0.05–0.10). FiLM gains by fitting harder and depends on DINOv2 almost entirely.
- **Not shown:** that this helps the production model. This is the frozen-probe level (R0 pooling,
  0.80 vs `wmil-mlp-cv5` 0.8649 on fold 0). **Confounder not removed:** "two encoders = more features" —
  there is no DINOv2 + non-text-encoder fusion control, and Gate #0 says TIPSv2-specific information is
  not what the production model is missing. LB offset of this family unmeasured.

**Phase 2 (running).** pangolin — frozen DINOv2-B, window-MIL head only — fold 0 **0.8343 @ep37**
(early stop at 47), hard 0.6919, typical 0.8460; −0.0306 vs fine-tuned `wmil-mlp-cv5`. solenodon (frozen
TIPSv2-B, same head) fold 0 **0.8299 @ep43** (early stop at 53), hard 0.6792, typical 0.8409: **−0.0044 vs
pangolin** (hard −0.0127, typical −0.0051); the gap was −0.059 at epoch 6. gharial (cat, frozen) and takin
(fixed 0.5, frozen) were **stopped at 21:50 by user decision**, incomplete and not scored: gharial best
0.8090 @ep13/13, takin 0.7997 @ep9/10 (pangolin at the same epochs 0.8083 / 0.7972). shoebill / hirola /
olm (frozen) cancelled. Reason: frozen arms cap near 0.83 against a fine-tuned production 0.8649 and cost
~7 h each at ~530 s/epoch; frozen screens have not predicted fine-tuned outcomes here (C-RADIO, DINOv3).

**Capacity control (frozen probe, fold 0, same FGATE_REG mean-patch head).** bilby-mpatch = DINOv2-B +
DINOv2-S: 0.7940, **+0.0061** over saola-mpatch, vs aye-aye-mpatch (DINOv2-B + TIPSv2-B) +0.0118 — about half
of the fusion gain comes from adding any second feature stream, the other half is TIPSv2-specific. Not size
matched (DINOv2-S 22 M vs TIPSv2-B 86 M); the size-matched kouprey-mpatch (DINOv2-B + DINOv2-L) was stopped
with the frozen runs (its L bank OOM'd once at batch 2 beside two phase-2 jobs, then was killed at batch 1).

**Phase 3 (launched 21:52, `outputs/tips_fusion/chain_unfrozen.sh`).** All fine-tuned with the exact
`wmil-mlp-cv5` recipe (last 6/12 blocks of every encoder @ 8e-6, heads 1e-3, onecycle, 60 ep, patience 10),
both encoders from pretrained weights, fold 0, control `wmil-mlp-cv5` fold 0 = 0.8649: binturong (gate +
per-branch loss + branch dropout), tarsier (TIPSv2-B alone), dugong (gate), okapi (FiLM), quokka (concat),
saiga (fixed 0.5). `unfreeze_last` now applies to both encoders (CPU smoke: 85.08 M trainable, gradient reaches
the last block of both, frozen blocks none, gate 0.5 at init).

**binturong — fine-tuned fusion, fold 0 (finished 2026-09-13 01:24).** Best **0.8680 @ep25**, early stop at
35; train 0.9564 at the best epoch (0.98 by ep 34). Control `wmil-mlp-cv5` fold 0 = 0.8649 @ep33 (train 0.9708).
**Δ +0.0031 overall, hard +0.0123 (79 studies; 0.7516 vs 0.7394), typical +0.0021.** Per label: ACL +0.0211,
Lateral Meniscus +0.0168, Contusion +0.0113, Effusion +0.0081, MCL +0.0045, Synovitis +0.0041, Medial OA
+0.0036, Lateral OA +0.0028, Fracture +0.0022; PF OA −0.0165, Baker's −0.0138, Medial Meniscus −0.0070.
Per study (rank-normalised mean absolute error change > 0.02): 324 helped, 290 hurt, mean +0.0009 — a broad,
small shift, not a few studies. Matched-epoch lead from ep 7 on in 23 of 29 epochs (+0.003…+0.012), but the
peak came 8 epochs earlier than the control's and held-out then sat at 0.856–0.865 while train kept rising.
Gate: 0.5 → 0.57 (ep 2) → ~0.5 (ep 6–10) → **0.35–0.38 on DINOv2 from ep 24**, i.e. it leans on TIPSv2.
Loss with the two per-branch terms 0.69–0.98 (vs ~0.33 BCE alone). 365 s/epoch, 12,771 s wall; ~25–32 GB,
four caching-allocator OOM retries early on, all recovered (later arms run with expandable segments).
**Not promoted:** 0.0009 below the user's +0.004 bar (0.8689), and the margin is inside one-fold seed noise
(0.0044), so fold 0 alone cannot separate it from noise in either direction. Reading: the first fine-tuned
evidence that a TIPSv2 branch adds to the production recipe, concentrated in the hard tail; needs a second
fold (or seed) before any claim. Registered `models/binturong`. Queue continued with tarsier (TIPSv2-B alone,
fine-tuned) at 01:24.

**tarsier — TIPSv2-B alone, fine-tuned, fold 0 (finished 2026-09-13 03:48).** Best **0.8430 @ep36**, early stop
at 46; train 0.9576 at the best epoch (0.971 by ep 44); 188 s/epoch, 8,626 s, ~12 GB, no allocator retries.
**Δ −0.0220 vs `wmil-mlp-cv5` fold 0; hard −0.0308 (0.7086 vs 0.7394), typical −0.0207.** Per label: Fracture
−0.0552, MCL −0.0376, Lateral Meniscus −0.0331, Medial Meniscus −0.0326, Lateral OA −0.0311, PF OA −0.0297,
Synovitis −0.0191, Medial OA −0.0117, Baker's −0.0117, ACL −0.0114; Effusion +0.0065, Contusion +0.0032.
Matched-epoch gap closed from −0.052 (ep 5) to ~−0.02 by ep 14 and stayed there; held-out flat at 0.837–0.843
from ep 25 while train rose. Same ordering as frozen (solenodon −0.0044 vs pangolin) but a larger gap once
fine-tuned, and the same as the phase-1 CLS probe (TIPSv2 −0.0084).
Reading: **TIPSv2-B is a weaker standalone backbone than DINOv2-B here**; its value in binturong is as a second,
decorrelated view. Evidence for the decorrelation: mean per-label Spearman of fold-0 predictions tarsier vs
`wmil-mlp-cv5` 0.776 (binturong vs control 0.836), and an **equal rank-average of tarsier and `wmil-mlp-cv5` on
fold 0 = 0.8705 (+0.0056 vs the control, above binturong's 0.8680)**. That is a post-hoc, untuned, single-fold
diagnostic of a two-model cross-family blend: it costs 2× inference like binturong, and model-diversity blends
have transferred at ≤0 on the LB five times — so it ranks the blend-vs-fusion question, it does not answer it.
Registered `models/tarsier`. Queue continued with dugong (gate, no per-branch loss) at 03:48.

**dugong — fine-tuned fusion WITHOUT per-branch loss / branch dropout, fold 0 (finished 2026-09-13 08:08).** Best
**0.8641 @ep33**, early stop at 43; train 0.9756 at the best epoch (0.984 by ep 40); 365 s/epoch, 15,600 s, ~23 GB,
no allocator retries (expandable segments). **Δ −0.0008 vs `wmil-mlp-cv5` fold 0; hard +0.0089 (0.7483), typical
−0.0019 (0.8728).** Against binturong (identical except the per-branch loss 0.5 + branch dropout 0.2):
**−0.0039 overall, −0.0034 hard, −0.0040 typical.** Per label vs control: ACL +0.0275, Lateral Meniscus +0.0067,
Medial OA +0.0051, Contusion +0.0032, PF OA +0.0031, Effusion +0.0028; Fracture −0.0165, Baker's −0.0159, Medial
Meniscus −0.0122, Lateral OA −0.0062, MCL −0.0059, Synovitis −0.0016. Gate: 0.51 (ep 1) → 0.46 (ep 10) → 0.64
(ep 20) → **0.58 on DINOv2 at the best epoch** — the opposite lean to binturong (0.35–0.38).
Reading: the per-branch loss is what makes the fusion use TIPSv2 and is what carries binturong's gain; without
it the fused model settles on DINOv2 and ends level with DINOv2 alone (single seed, single fold — the
binturong−dugong gap, 0.0039, is itself inside one-fold seed noise, 0.0044).
**Blend diagnostic (post-hoc, fold 0, equal rank-average with `wmil-mlp-cv5`):** + tarsier 0.8705, + dugong 0.8762,
+ binturong 0.8766 (control alone 0.8649). Mean per-label Spearman vs control: tarsier 0.776, dugong 0.817,
binturong 0.836. Caveat that decides how to read this: adding ANY second fine-tuned member was measured at
≈ +0.0085 in the baseline family, so most of +0.011 is generic two-model ensembling, not evidence for TIPSv2; the
fair comparison is control + a second-seed control, which does not exist on fold 0. Registered `models/dugong`.
Queue continued with okapi (FiLM) at 08:08.

**Wind-down (2026-09-13 10:20, user delegated the stop decision).** quokka (concat) and saiga (fixed 0.5), both
fine-tuned, **cancelled before starting**: the frozen screens ranked both below the gates, and dugong showed that
once fine-tuned a gate without the per-branch loss adds nothing — the expected information did not justify ~9 h.
okapi (FiLM) is left to finish (at ep 20: best 0.8588 @ep16, level with the control's 0.8603 by then). One
decisive run is queued after it: **binturong on fold 2** (`models/binturong-f2`, control 0.8747), because
binturong's +0.0031 on fold 0 sits inside one-fold seed noise. Resume doc with the branches for either outcome:
`NEXT_STEPS_tips_fusion.md`.

**okapi — fine-tuned FiLM fusion, fold 0 (finished 2026-09-13 12:27).** TIPSv2 produces a per-window scale and
shift for DINOv2's features (zero-initialised: starts as DINOv2 alone), both encoders fine-tuned, no per-branch
loss. Best **0.8648 @ep33**, early stop at 43; train 0.9721 at the best epoch (0.986 by ep 41); 365 s/epoch,
15,536 s. **Δ −0.0001 vs `wmil-mlp-cv5` fold 0 (level); hard −0.0050 (0.7344), typical +0.0003 (0.8750).
vs binturong: −0.0032 overall, −0.0172 hard, −0.0018 typical.** Per label vs control: ACL +0.0162, Medial OA
+0.0102, MCL +0.0089, Contusion +0.0038, Lateral Meniscus +0.0017; Fracture −0.0162, Baker's −0.0110, Lateral
OA −0.0066, Synovitis −0.0028, Effusion −0.0023, Medial Meniscus −0.0019, PF OA −0.0013. Curve: slow creep
(0.8588 @16 → 0.8611 @23 → 0.8629 @25 → 0.8648 @33) while train rose steadily. Mean per-label Spearman to the
control 0.830; fold-0 rank-average with the control 0.8758 (binturong 0.8766, dugong 0.8762) — the same
generic-ensembling caveat as above. Reading: FiLM conditioning ends level with DINOv2 alone and, unlike the gate
with per-branch loss, does not lift the hard tail. Of the four fine-tuned arms only binturong is above the control.
Registered `models/okapi`. binturong-f2 started at 12:27.

**binturong-f2 — binturong on fold 2 (finished 2026-09-13 16:07).** Identical flags to binturong, `--folds 2`.
Best **0.8809 @ep25**, early stop at 35; train 0.9508 at the best epoch (0.973 by ep 31); ~375 s/epoch (≤ 406 s
while the lift3d slice cache was building), 13,170 s. Gate 0.34 on DINOv2 at the best epoch (drifted 0.59 at ep 1
→ 0.47 ep 10 → 0.34 ep 25).

| cohort | fold 0: binturong / control | Δ fold 0 | fold 2: binturong / control | Δ fold 2 |
|---|---|---|---|---|
| overall | 0.8680 / 0.8649 | +0.0031 | 0.8809 / 0.8747 | **+0.0062** |
| hard | 0.7516 / 0.7394 (79) | +0.0123 | 0.7018 / 0.6865 (86) | **+0.0153** |
| typical | 0.8768 / 0.8747 | +0.0021 | 0.8942 / 0.8881 | **+0.0061** |

Per label, fold 2 vs control: Lateral OA +0.0344, Fracture +0.0215, Baker's +0.0160, Lateral Meniscus +0.0100,
Effusion +0.0086, Medial Meniscus +0.0068, PF OA +0.0053, Synovitis +0.0011; ACL −0.0092, MCL −0.0090, Contusion
−0.0068, Medial OA −0.0043. The labels that move are not the same as on fold 0 (ACL, Contusion up there; Baker's,
PF OA, Fracture down there) — the consistent part is the aggregate and the hard cohort, not a specific finding.
Mean per-label Spearman to the control 0.825 (fold 0: 0.836); equal rank-average with the control 0.8890 (fold 0:
0.8766).
Reading: fold 2 clears the user's +0.004 bar (fold 0 missed it by 0.0009); same direction on both folds and on all
three cohorts, with the largest gain on the hard tail both times. Still one seed per fold. **Promoted to 5 folds** per
the ladder and the user's "promote it to the end": `binturong-f134` (folds 1,3,4) → merge with `binturong` (f0) +
`binturong-f2` into `binturong-cv5`. The user also promoted binturong to a submission regardless of the 5-fold outcome
(kit: `NEXT_STEPS_tips_fusion.md`). Registered `models/binturong-f2`.

**Next.** Phase-2 fusion arms against pangolin; if they gain, the capacity control (DINOv2 + a second
non-text encoder under the same gate) before any fine-tune; tune the FGATE_REG weights (untuned 0.5 / 0.2).




## 2026-08-19 — NVIDIA C-RADIOv4 as an encoder: frozen probe NEGATIVE (5/5), fine-tune stopped at ep6

Full detail + exact resume command: `NEXT_STEPS_radio.md`. Assessment page:
`docs/radio_assessment.html`.

**Licence finding, decisive before any experiment:** only the **`C-RADIO`** family is under the
NVIDIA Open Model License (commercial OK). Plain `RADIO` / `E-RADIO` — including every
`radio_v2.5-*`, which are the first search hits — are **non-commercial**. Wrong side of the line
for a prize competition.

**Measured here, not quoted:**

| encoder | params | img/s @336 | feat dim |
|---|---|---|---|
| DINOv2-small (current, LB 0.915) | 21.8 M | 2402.5 | 384 |
| DINOv2-base (best single, LB 0.921) | 86.0 M | 1314.4 | 768 |
| **C-RADIOv4-H** | **651.6 M** | **264.8** (9.1× slower) | 2560 |

Interface fit is excellent — 336 px native (patch 16 → 441 tokens), `[0,1]` input with its own
conditioner, 3-channel patch embed so the slice-triplet trick is unchanged, 32 blocks + norm so
`unfreeze_last` works.

### Frozen probe — COMPLETE, 5/5 folds negative
Both sides **pretrained-frozen**, 3 seeds × 5 folds, R0 head. This fairness point mattered: the
existing `featbank_v2dino_v1` is built from *fine-tuned* fold encoders, so comparing a pretrained
RADIO against it would have been rigged. New builder `scripts/build_featbank_pretrained.py`.

| | DINOv2-small | C-RADIOv4-H | Δ |
|---|---|---|---|
| val | **0.7929** | 0.7876 | **−0.0053** |
| train | 0.8230 | 0.8073 | −0.0157 |
| gap | 0.0301 | **0.0209** | |

Seed noise ≤0.0014, so all five fold deltas are outside noise. **RADIO loses frozen at 29.9× the
params and 9.1× the compute** — but with a narrower train–val gap, which is why the fine-tune was
worth trying (user's call, and a sound mechanism argument: fine-tuning removes the fit ceiling).

### Fine-tune — stopped at epoch 6/~28, indistinguishable
`models/v2radio-v4h-f1`, fold 1, **full-rank partial fine-tune, not LoRA**: blocks 26–31 of 32
trainable (118.06 M) / 533.58 M frozen, lr 8e-6, batch 2.

RADIO ahead on 4 of 6 epochs, **mean Δ +0.0017** — noise. Best 0.7938 @ep6 vs the control's
**0.8372 @ep18**; the decisive stretch (ep 8–18) was never reached. Stopped by user request.

### Operational lessons
- **`--batch 4` OOMs; `--batch 2` + `expandable_segments:True` is required.** The memory benchmark
  used `k_train=4` (96 images/step) but **validation runs `k_eval=6` = 144 images**, which is what
  exceeds 32 GB. The symptom is a *silent stall* — the caching allocator retries and no epoch ever
  completes. `grep -c OOM` on the log is the check.
- **Verify kills with `nvidia-smi --query-compute-apps`, never `pgrep -f`.** `pgrep -f <script>`
  matches the wrapper shell's own command string. It produced a false "still alive", an infinite
  `while pgrep` wait-loop that could never exit, and — after I targeted a wrapper pid — the
  accidental kill of the live training run.
- **`train_v2_folds.py` has no `--resume`.** Checkpoints save only on val improvement and carry no
  optimizer/scheduler/epoch state, so any interruption costs the whole run. Second time this has
  bitten; worth fixing before the next multi-hour job.

### Not concluded
RADIO is **not** killed — the fine-tune never reached the epochs that decide it. Open in cost
order: finish fold 1 (~5.5 h) · lr sweep (118 M trainable at a lr tuned for 10.65 M) · unfreeze by
fraction rather than count (6/32 = 19% vs 6/12 = 50%) · LoRA · 448 px (RADIO v2.5+ prefers ≥768 px;
336 is near the bottom of its range) · C-RADIOv3-B (~90 M, ~7–8 h for 5 folds).

## 2026-08-19 — local Qwen labelling campaign: NEGATIVE on both gates, closed by pre-registered stop rule

**Question.** Only 58 of 4407 studies carry radiologist labels; the rest come from an LLM reading
the report (`pilkwang/rsna-knee-llm-labels`, `claude-opus-5` effort=low — *their* artefact,
downloaded 2026-08-14, not produced here). Can a **fully local** reader improve them?

**Design** (grilled and pre-registered before any run): label-quality triage on gold-58 first,
model training only for a variant that clears the bar. Content variants gated on macro AUC
(measured invariant to value re-mapping: re-scaling the five levels left AUC at 0.8700 to 12
decimals while Brier moved 0.1462 → 0.1786). Bar **+0.034** = 2 bootstrap sd. All 58 kept for
selection, winner's curse accepted, model run + LB as confirmation.

**Setup.** `Qwen3-14B` (hybrid `enable_thinking`, so the effort axis is one checkpoint), nf4,
**10.0 GB VRAM, 4 s load, 3.54 reports/s → full corpus in 20.7 min**. Formulation deliberately NOT
generative: one prefill per report, 12 answers decoded in lockstep, and each finding's score read
as `softmax` over exactly three answer tokens {YES, NO, UNK}. No schema, no parsing, no format
failures, continuous scores (the published labels have only ~4.8 distinct values per finding and
**28.3% tied positive/negative pairs**, each worth exactly 0.5 AUC regardless of the report).

### Stage 2 — label triage, gold-57

| label set | macro AUC | sd | agree | Brier | logloss | Δ |
|---|---|---|---|---|---|---|
| published (baseline) | 0.8700 | 0.017 | 0.7953 | 0.1462 | 0.4501 | — |
| qwen P0 (plain prompt) | 0.8572 | 0.018 | 0.8275 | 0.1647 | 1.8258 | −0.0128 |
| qwen P1 (strict prompt) | 0.8601 | 0.017 | 0.8275 | 0.1662 | 1.8725 | −0.0099 |
| **0.7 published / 0.3 qwen** | **0.8889** | 0.017 | 0.8289 | 0.1347 | 0.4288 | **+0.0188** |
| mean | 0.8888 | 0.017 | 0.8289 | 0.1347 | 0.4288 | +0.0187 |
| logit-mean | 0.8826 | 0.016 | — | — | — | +0.0126 |
| min | 0.8837 | 0.018 | — | — | — | +0.0136 |
| max | 0.8572 | 0.017 | — | — | — | −0.0129 |

**+0.0188 = 1.13σ against a 2σ bar — did not clear.** The gain was flat across every sensible
weighting (0.0184–0.0188), so it was not a lucky knob; it was one small effect seen four ways.
`min` helping and `max` hurting is the fingerprint of over-calling.

### Stage 3 — model confirmation (run anyway, user call, borderline clause)

`models/v2dino-qwencomb-labels` — identical `v2-dino-frozen6` recipe, **only the target values
changed**; weights held identical by construction (mean 0.7759 both). 5 folds, 2.97 h.

| run | gold-58 OOF (real target) | full OOF vs published |
|---|---|---|
| `v2-dino-frozen6` (control) | **0.8602** | 0.8496 |
| `v2dino-qwencomb-labels` | **0.8534** | 0.8548 |
| Δ | **−0.0068** | +0.0052 |

**Failed, in the wrong direction.** Note the per-fold holdout numbers in the run log
(0.8623/0.8558/0.8818/0.8650/0.8709, "CV 0.8672") are scored against **the labels it trained on**
and are *not* comparable to any other run — that circularity is exactly why gold-58 OOF was
pre-registered as the gate.

### The actual finding
**Labels that agree better with radiologists produced a worse model.** Triage said +0.0188;
the trained model said −0.0068. The most economical explanation is that +0.0188 was the 1.1σ noise
we suspected. Recorded as a caution: *label-agreement improvements under ~2σ on n=57 do not
survive to model quality.*

### Reusable facts
- **Over-calling confirmed at corpus scale**: Qwen calls YES less often on **all 12** labels across
  4407 studies (ACL 27.8→18.7%, Contusion 29.4→19.5%, Lateral OA 24.7→15.4%). Previously known only
  from 57 gold studies.
- **A local 14B is near parity with the published reader**: 0.8601 vs 0.8700 (~0.6σ). Worth knowing
  before anyone proposes local labelling again.
- **Prompt engineering bought ~nothing**: strict vs plain = +0.0029 (0.2σ). The gain came from
  having a *second reader*, not a better-instructed one.
- **Reader disagreement is large**: overall verdict agreement 0.718 across 52,872 cells; worst on
  the highest-UNK labels (Fracture 0.420, Synovitis 0.579, Baker's 0.591).
- Artefacts: `cache/qwen_labels/{all_p1_nf4,combined_070pub_030qwen}.csv`,
  `scripts/qwen_label_reports.py`, `scripts/score_label_set.py`.
- Tooling: `load_targets(..., table=)` / `RSNA_LABEL_TABLE` override added in `src/dualstage/data.py`
  (leaves `src/rsna_baseline/` untouched); `train_v2_folds.py` now logs `LABEL SET:` provenance.

### Process notes
- The first launch was killed 75 s in because the trainer discarded the label-source string — a run
  about label sets with no record of its label set. Restarted with provenance logging.
- `kill <pid>` reported success but the process survived (`uv run` child). Confirmed dead only via
  `pkill -f` plus GPU back at 0%. The `CLAUDE.md` warning is real.
- Control pooling: earlier quoted 0.8560 (raw-pooled), corrected to **0.8602** (rank-pooled, per the
  project OOF rule). Both runs above use the same method; the bar should have been set after fixing
  the pooling, not before.

### Not tested (deliberately)
Self-consistency / N-sample consensus, per-label specialist passes, think-then-score, and the
whole UNK/uncertainty question — parked in `docs/OPEN_uncertainty_and_UNK.md`.

## 2026-08-18 — distillation on `small`: FLAT (−0.0003). The base gain is backbone-dependent, not fold noise

**Run** `models/distil-small-lam0.05-5fold` · seed 2026 · LLM v2 · 5 folds · 10247 s (2.85 h).
Command = the `v2-dino-frozen6` command plus exactly two flags:
`--text-emb cache/report_emb_qwen3-0.6b --text-lambda 0.05`. Its control is therefore the existing
`v2-dino-frozen6` (identical recipe, no text loss), which makes this a fully paired 5-fold test.
Step-0 loss audit: bce 0.5540, aux 0.9496, λ·aux 0.0475 — **aux = 8.6% of bce** (base read 10.2%).

| fold | distil | control | Δ | best ep |
|---|---|---|---|---|
| 0 | 0.8490 | 0.8475 | +0.0015 | 15 |
| 1 | 0.8372 | 0.8372 | +0.0001 | 27 |
| 2 | 0.8647 | 0.8658 | −0.0011 | 12 |
| 3 | 0.8419 | 0.8445 | −0.0025 | 21 |
| 4 | 0.8511 | 0.8502 | +0.0008 | 21 |
| **mean** | **0.8488 ± 0.0094** | 0.8490 ± 0.0095 | **−0.0003** | |

**3/5 signs, |Δ| 0.0003** — an order of magnitude under the 0.004 gate and under the ~0.002 seed
floor. Flat.

### The sharp result is fold 1
Base fold 1 gave **+0.0070**; small fold 1 gives **+0.0001**. Same fold, same λ, same target, same
loss. So the base result is **not** explained by "fold 1 runs ~40% hot" — it is a **backbone
interaction**. Base has ~6× the trainable encoder capacity (63.6M vs 10.65M) to spend satisfying a
1024-d text constraint; small evidently does not. This narrows the claim rather than refuting it:
the base fold-1 evidence still stands, including its shuffle control at −0.0042 (a wrong target
*hurts*, so it was reading content). **Only base 5-fold (~7.5 h) can settle it.**

### Decorrelated, but not shipped — and the reason is measured
`scripts/blend_oof.py` over the DINOv2 family:

| subset | OOF |
|---|---|
| small + base + **distil-small** | **0.8636** |
| base + distil-small | 0.8616 |
| small + base (the shipped blend) | 0.8613 |

Spearman **0.834** to base — *below* small-to-base (0.838), i.e. genuinely decorrelated.
**Not adopted.** Precedent: blending small into base raised OOF **+0.0079** and delivered
**0.000** LB (0.921 → 0.921); the implied offset fell +0.067 → **+0.060**, absorbing the whole
gain. A third member worth +0.0023 OOF — a third of a gain that already delivered nothing — should
be expected to deliver nothing, and it costs runtime on a slot that also serves the efficiency
track. **This extends fact (b): within-family blending fails to transfer too, not just
cross-family.**

### Worth remembering
- **Hard cohort +0.0068** (0.6652 vs 0.6584) while flat overall. Scores here are usually
  tail-driven, so this run is the starting point if we ever target the tail specifically.
- Best epoch came *later* on the folds where it helped or tied — the signature of a constraint that
  bites rather than noise. It bit; it just bought no score.
- λ=0.01 on small is now much less interesting: if λ=0.05 is flat, gentler λ tends toward
  no-distillation-at-all.

## 2026-08-18 — step 1: attention IS study-specific where it matters, collapsed where it doesn't

**Script**: `scripts/inspect_attention.py`. **Artifacts**: `models/attention-inspect/attn_fold1.{npy,json}`.
Model: `v2dinobase` fold 1, its own 834-study holdout, K=6 triplets (uniform weight 0.167).

Purpose was to decide whether localization supervision has a target: does `TripletAttentionPool`
localise, or is it averaging / reusing one fixed positional prior? Per-finding attention heads had
*failed* on the frozen-feature bank (H2 −0.0059, H3 −0.0028) while a depth-order conv won
(H5 +0.0015), and the two explanations — wrong architecture vs no signal to learn from — needed
separating.

### Aggregate
mean MAX weight per slot **0.520** vs uniform 0.167 · entropy 1.218 / 1.792 (68%) ·
mean |w − uniform| 0.1433 · **84% of the deviation from uniform is study-specific.**
Headline verdict: *STUDY-SPECIFIC — the model is genuinely localising.*

### But the per-slot breakdown overturns the headline

| slot | mean w[5] | % study-specific | slot-drop cost (fold 1) |
|---|---|---|---|
| AX_FLUID_FS | 0.166 (≈uniform) | **92%** | **−0.0266** |
| COR_FLUID_FS | 0.190 | 80% | −0.0099 |
| SAG_FLUID_FS | 0.437 | 65% | −0.0032 |
| COR_T1 | 0.195 | 65% | −0.0036 |
| SAG_FLUID_NOFS | **0.767** | **29%** | −0.0054 |
| SAG_T1 | **0.736** | **33%** | −0.0011 |

The 84% is carried by the slots whose attention is near-**uniform**. The two slots with the most
**concentrated** attention are the **least** study-specific — a fixed "always take the last
triplet" habit — and they are exactly the slots that matter least (SAG_T1 costs −0.0011 to drop).
So attention collapses where there is no signal to attend to. Coherent, not a bug.

### Artifact checks (both clear)
- Triplet sampler produces **6.00 distinct centres of 6** (min 5) — no positional collapse.
- `corr(w[5], n_distinct) = +0.076`, and w[5] is ~0.70-0.78 across every slice-count bucket — so
  padding / short series are not driving it.

### Consequences — one of them corrects an earlier claim
1. **The gate as written was wrong.** `NEXT_STEPS_stage2_text.md` tied step 4 (cropping) to this
   result. It should not: this attention is over **depth** (which triplet), while cropping
   addresses **in-plane framing**. Different localizations. **This result does not bear on
   cropping at all.**
2. What it does bear on is **step 3 (depth-position auxiliary head): its ceiling is lower than
   claimed.** Depth localization already works where the signal is (AX 92%, COR_FLUID 80%), so
   teaching depth position has little left to add. Step 3 demoted.
3. It says **nothing** about whether the model finds the right *structures within* a slice — which
   is what 4c (MedSAM class-specific masks) would supply. That question remains open.

---

## 2026-08-17 — 🔬 report-embedding distillation, base fold 1: +0.0070 at λ=0.05, shuffle probe passes

**Runs**: `models/distil-base-f1-lam{0.05,0.2,0.2-shuf,0.5}`. **Scripts**:
`scripts/embed_reports.py`, `scripts/alignment_audit.py`, plus `--text-emb/--text-lambda/
--shuffle-text` on `scripts/train_v2_folds.py` and an optional `text_dim` head on `StudyNetV2`.

Auxiliary loss: `bce(head(pooled), labels) + λ·(1 − cos(text_proj(pooled), emb_nolang))`.
`text_proj` is a `Linear(256, 1024)` used **only in training** and dropped from the shipped
checkpoint — `Report` is a train-time-only field and the inference path has no text input to leak
through.

### Result — DINOv2-base, fold 1 only, control 0.8378

| arm | aux % of bce | best | vs control |
|---|---|---|---|
| **λ=0.05** | 10.2% | **0.8448 @ep17** | **+0.0070** |
| **λ=0.2** | 40.8% | **0.8438 @ep15** | **+0.0060** |
| λ=0.2 **shuffled** | 41.6% | 0.8336 @ep17 | **−0.0042** |
| λ=0.5 | ~102% | ≈0.8328 | ≈−0.005 |

**Shuffle probe passed.** Randomly re-pairing reports with studies at identical λ and epoch budget
costs 0.010 versus the real pairing, and lands *below* no-distillation at all. So the gain comes
from report **content**, not from the extra 263k-parameter branch acting as a regulariser — the
failure mode that would have made the whole direction meaningless.

**λ=0.5's failure was forecast, not discovered.** The step-0 loss-scale audit put the aux term at
~102% of the BCE; at that weight it competes with the objective rather than shaping it. Keep that
line — it predicted the outcome before the epochs ran.

λ ordering is monotone (0.05 > 0.2 ≫ 0.5), so the optimum may sit **below** 0.05 and λ=0.01 is the
missing arm.

### The audit that changed the design — images predict report LANGUAGE at 0.854

| model | target | lang acc ↓ | label AUC ↑ | Gate #0 R² | control |
|---|---|---|---|---|---|
| BGE-M3 | raw | 0.964 | 0.9051 | +0.1830 | −0.1153 |
| BGE-M3 | language removed | 0.500 | 0.9071 | +0.0813 | −0.1164 |
| Qwen3-0.6B | raw | 0.968 | 0.9083 | +0.2117 | −0.1148 |
| **Qwen3-0.6B** | **language removed** | **0.508** | **0.9070** | **+0.0871** | −0.1160 |

Language correlates with acquisition site → scanner → **visible in the pixels** (probe: 0.854 vs
majority 0.492). So the raw embedding lets the encoder satisfy the auxiliary loss by identifying
the site instead of the finding, and **more than half the apparent Gate #0 signal was that
shortcut** (0.183 → 0.081). Projecting the language subspace out drops language predictability to
chance and leaves label AUC unchanged (0.9051 → 0.9071) — the subspace is orthogonal to pathology,
so the fix is free. The plan doc originally specified the raw target; that was **corrected**.

Had we used the raw embedding, the symptom would have been the aux loss falling smoothly while val
did nothing — indistinguishable from "distillation doesn't work here", and a viable direction would
probably have been killed on a confounded run.

### Model selection, and the compliance answer
Both candidates **ungated, no agreement to accept**: BAAI/bge-m3 (MIT), Qwen/Qwen3-Embedding-0.6B
(Apache-2.0). Fully local: only weights are fetched, `HF_HUB_OFFLINE=1` by default afterwards,
4,407 reports embedded in 12 s (BGE-M3) / 38 s (Qwen3). Qwen3 chosen on the marginally stronger
residualised Gate #0 (+0.0871 vs +0.0813); the choice is close enough not to revisit.

Report profile: median 977 chars, p90 2,118, max 4,743; ≈ en 40% / ? 19% / es 13% / **tr 12%** /
de 6% / nl 4% / it 3% / pt 2% / fr 2%. **0 truncated at 2048 tokens** — which is why LaBSE (256)
and multilingual-E5 (512) were eliminated on context length before any quality comparison.

### Status
**NOT a result** — one fold, and fold 1 reads ~40% hot (it gave TTA +0.0057 against a 0.0041
five-fold mean). User decision: λ=0.05 and λ=0.2 are the usable arms; whether and how to use them
is deferred. 5-fold confirmation is the next step, per
`docs/NEXT_STEPS_resume_2026-08-17.md`.

---

## 2026-08-17 — 🔬 TTA: 19 tricks measured on 5 folds. `k_eval=10` + 5% shift wins, +0.0027 on base

**Scripts**: `scripts/tta_probe.py` (25-view prediction library per fold),
`scripts/tta_aggregate.py` (5-fold verdict + leave-one-fold-out greedy).
**Artifacts**: `models/tta-probe/lib_fold{0..4}.npz`, `lib_base_fold{0..4}.npz`, `aggregate.json`.

### Method
Each trick is an *aggregation over views*, so the encoder passes were paid **once** into a cached
library per fold and every trick — and the greedy search — became free arithmetic. A naive
per-trick loop would have re-encoded the same views ~19 times. 11 min/fold for 25 views.
Leak-free: fold *k*'s model scored only on fold *k*'s holdout.

### Result on DINOv2-small (5 folds, baseline CV 0.8490)

| trick | mean Δ | sd | folds+ | passes | verdict |
|---|---|---|---|---|---|
| **k10 + shift** | **+0.0041** | 0.0018 | 5/5 | **2** | PASSES |
| k10+shift+zoom | +0.0038 | 0.0017 | 5/5 | 4 | PASSES |
| shift+rot+zoom | +0.0031 | 0.0014 | 5/5 | 6 | PASSES |
| k_eval 16 | +0.0029 | 0.0021 | 5/5 | **1** | PASSES |
| k_eval 10 | +0.0027 | 0.0023 | 5/5 | **1** | PASSES |
| affine rot ±5 | +0.0025 | 0.0013 | 5/5 | 3 | PASSES |
| zoom in/out | +0.0024 | 0.0012 | 5/5 | 3 | PASSES |
| affine shift | +0.0023 | 0.0009 | 5/5 | 2 | PASSES |
| slice-window ×4 | +0.0017 | 0.0009 | 5/5 | 4 | below floor |
| gamma ± | +0.0003 | 0.0001 | 5/5 | 3 | below floor |
| contrast ± | +0.0002 | 0.0005 | 3/5 | 3 | below floor |
| blur + noise | +0.0001 | 0.0005 | 3/5 | 3 | below floor |
| **slot leave-one-out** | **−0.0006** | 0.0002 | **0/5** | 7 | WORSE |

### Confirmed on DINOv2-base before submitting — and it differs

| fold | base k6 | k10 only | shift only | k10+shift | Δ |
|---|---|---|---|---|---|
| 0 | 0.8505 | 0.8516 | 0.8488 | 0.8523 | +0.0018 |
| 1 | 0.8378 | 0.8375 | 0.8364 | 0.8393 | +0.0015 |
| 2 | 0.8697 | 0.8721 | 0.8708 | 0.8738 | +0.0042 |
| 3 | 0.8546 | 0.8575 | 0.8552 | 0.8589 | +0.0043 |
| 4 | 0.8542 | 0.8569 | 0.8502 | 0.8561 | +0.0019 |
| **mean** | **0.8534** | | | **0.8561** | **+0.0027** |

Base's gain is 0.0027 vs small's 0.0041, and **`shift` alone is *worse* than baseline on 3 of 5
base folds** while still adding +0.0009 to the pair. Confirming on the deployed backbone was
therefore not a formality — the per-view ranking does not transfer between backbones, only the
paired policy does.

### Three findings worth keeping
1. **The published result inverts here.** [*I Can't Believe TTA Is Not Better* (2026)](https://arxiv.org/abs/2604.09697)
   finds geometric TTA harmful and intensity TTA safe, with BatchNorm statistics mismatch as the
   mechanism. We measure the opposite: geometric is the only category that helps, intensity is
   inert. Consistent with that mechanism being absent — DINOv2 is a ViT with **LayerNorm, no BN
   running statistics** — and with affine already being a *training* augmentation here, so
   shifted views are in-distribution while blurred ones never were.
2. **The greedy mix is a plateau, not a peak.** Leave-one-fold-out greedy (select on 4 folds,
   score on the 5th) reached +0.0041 with ~8 views — identical to the 2-view pair. The
   single-fold greedy had reported +0.0052, but that is **selection-biased** (views chosen on the
   same 834 studies it reported on) and is an upper bound, not an estimate. Selection was highly
   stable: `k10`, `shift`, `k16`, `zoom_in`, `rot-5` all chosen 5/5.
3. **Slot dropout is damage, not augmentation** — 0/5 folds. Side finding from fold 1's
   individual views: dropping slot 2 (AX_FLUID_FS) costs **−0.0266**, versus −0.0011 for slot 5
   (SAG_T1). Large asymmetry in how much each sequence carries.

### Deployment detail that could have gone wrong silently
The probe aggregated views by **rank**-mean, but ranking on Kaggle is **chunk-local** (384
studies decoded at a time), which would not have matched how it was measured. Checked rather than
assumed: prob-mean scores +0.0042 against rank-mean's +0.0041 (difference 0.00013, 5/5 either
way), so the deployed path prob-averages per batch and the chunking issue disappears.
`infer_v2.TTA_VIEWS = [(10, None), (6, shift_uint8)]`.

**Submitted**: 55576730, `v2dinobase ×5 + TTA`.

---

## 2026-08-17 — stage-2 stacking head: 7 variants × 5 seeds × 5 folds on a frozen-feature bank

**Bank**: `cache/featbank_v2dino_v1` — cross-fit, `(4407, 6, 16, 384)` fp16, 311 MB, built in
301 s. Every study's features come from the encoder of **its own fold**, i.e. the one that never
trained on it. **Run**: `models/stage2-sweep/`.

Because a bank epoch takes seconds, every variant ran **5 seeds × 5 folds** — the first time this
project could measure its noise floor rather than assume it. **R0 seed sd = 0.0002**, against the
0.004 we had been assuming.

| variant | CV | seed sd | ΔCV | hard | Δhard | params | |
|---|---|---|---|---|---|---|---|
| R0 reference (masked mean → linear) | 0.8571 | 0.0002 | — | 0.6857 | — | 121k | |
| H1 MLP readout (capacity control) | 0.8580 | 0.0003 | +0.0010 | 0.6886 | +0.0029 | 256k | passes |
| **H5 depth-conv + gated pool** | **0.8586** | 0.0007 | **+0.0015** | **0.6927** | **+0.0070** | 171k | **best** |
| H3 finding-queries over triplets | 0.8543 | 0.0007 | −0.0028 | 0.6891 | +0.0034 | 388k | |
| H6 H3 + shared trunk | 0.8536 | 0.0006 | −0.0035 | 0.6879 | +0.0022 | 453k | |
| H2 finding-queries over slots | 0.8512 | 0.0008 | −0.0059 | 0.6831 | −0.0026 | 388k | |
| H4 slot transformer | 0.8508 | 0.0012 | −0.0062 | 0.6846 | −0.0011 | 1175k | |

**The main hypothesis lost.** All four attention variants (H2/H3/H4/H6) came in *below* the
reference. The winner is **H5 — depth-order awareness** (a 171k residual Conv1d along the triplet
axis), +0.0015 overall and **+0.0070 on the hard cohort**. So what mattered was that slices are
*ordered*, not that findings should choose their own slices. H2/H3 peak at ~epoch 4 then decline
while R0/H1 peak at ~9, which reads as an optimisation/regularisation problem for the attention
heads rather than a refutation — lower LR or warmup is the next formulation, not a kill.

**Most of the gain is not the head.** R0 on the bank scores 0.8571 against the live model's
0.8490 — **+0.0081 from retraining a head on frozen cross-fit features at all.** The best head
architecture adds +0.0015 on top.

**Bug caught by the plumbing test, worth 0.056.** Evaluation initially read `feats[:, :, :6]` —
the *first* 6 of 16 cached triplet positions, i.e. only the shallow third of each volume, where
the live model spreads its 6 centres across the full depth. Fixing it moved R0's fold 0 from
0.7985 to 0.8542. Unfixed, every variant would have looked terrible against a broken reference
and the bank would have been written off as lossy.

**Not acted on.** +0.0015 is below the resolution the LB can see, so H5 has not been promoted.

---

## 2026-08-17 — model soup FAILS: weight-averaging fold models is worse than any single member

**Script**: `scripts/soup_probe.py`. **Artifacts**: `models/soupprobe_result.json`,
`models/soupprobe-ex{1,2,3}/`.

A soup of the five production fold models has **no leak-free holdout** — model *k* is the only one
excluding fold *k*, so a soup of all five has seen every study through ≥4 components. So the probe
reproduces the *situation*: three members trained on different 3-of-4 subsets of folds 1-4, all
excluding fold 0. Souping models that share training data is a strictly easier problem and would
have flattered the result.

| configuration | AUC on fold 0 | vs single | cost |
|---|---|---|---|
| single member (mean of 3: 0.8366 / 0.8367 / 0.8353) | 0.8362 | — | 1× |
| 3-model rank-mean ensemble | **0.8526** | **+0.0164** | 3× |
| **soup (averaged weights)** | **0.7957** | **−0.0405** | 1× |

**The soup is worse than any member in it.** Mean relative weight drift between members is
**0.20** — well outside a linearly-connected basin. Predictions still correlate 0.781 with the
ensemble's, so it lands somewhere coherent but distinctly worse: the signature of interpolating
outside the basin.

This held **despite ideal preconditions** — `run_fold` seeds before building the model so all
members share a byte-identical initialisation, only 6 of 12 blocks move, lr 8e-6. Not enough.
Training on different data shards makes this federated averaging, not a model soup, and that
distinction turned out to be the whole story.

**Consequence elsewhere:** the measured 3-model ensembling gain of **+0.0164** replaced an assumed
~0.008 in `scripts/efficiency_score.py`, which flipped the single-vs-five-member efficiency
ranking twice before the LB settled it (cost of 5→1 members = 0.016, LB 0.915 → 0.899).

---

## 2026-08-16 — 🏆 `v2-dino-frozen6`: first architecture change to clear the gate. CV 0.8490, blend 0.8530 → 0.8584

**Run**: `models/v2-dino-frozen6/` · seed 2026 · label set LLM v2 · split
`cache/folds_k5_reporthash.csv` · cache `cache/dualstage_24sl_336px` · wall 9,905 s.

```
PYTHONPATH=src uv run python scripts/train_v2_folds.py \
  --backbone vit_small_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 \
  --folds 0,1,2,3,4 --out models/v2-dino-frozen6
```

### What it is
DINOv2-small; **last 6 of 12 blocks trainable** (10.65 M) at lr 8e-6, 11.10 M frozen. Input is
3-slice triplets through the **unmodified** patch embed — the pretrained 3-channel distribution
is preserved rather than inflated to 12 channels at ×0.25 as the dual-stage did. Gated attention
pooling (Ilse et al.) over triplets, learned slot embedding + metadata MLP (TR, TE, pixel spacing,
slice count), masked mean across slots, linear head.

### Result

| fold | v2-dino-frozen6 | best ep | train @ best | gap | baseline `cv5-12sl-60ep` | Δ |
|---|---|---|---|---|---|---|
| 0 | 0.8475 | 15 | 0.9124 | 0.065 | 0.8390 | +0.0085 |
| 1 | 0.8372 | 18 | 0.9289 | 0.092 | 0.8325 | +0.0047 |
| 2 | 0.8658 | 20 | 0.9453 | 0.079 | 0.8596 | +0.0062 |
| 3 | 0.8445 | 21 | 0.9420 | 0.097 | 0.8374 | +0.0071 |
| 4 | 0.8502 | 17 | 0.9116 | 0.061 | 0.8438 | +0.0064 |
| **mean** | **0.8490 ± 0.0095** | | 0.9280 | 0.079 | 0.8424 | **+0.0066** |

OOF (rank-pooled) **0.8486** · hard 0.6523 · typical 0.8607 (raw-pooled, per `register_folds.py`).
**Δ +0.0066, 5/5 folds, above the 0.004 floor** — the first architecture change in this project
to clear the gate on a full 5-fold.

### The blend is again the bigger result: 0.8530 → **0.8584** (+0.0054)

`scripts/blend_oof.py` (new; reproduces the recorded 4-system 0.8530 exactly, which validates it).
All figures rank-pooled within (fold, label).

| system | overall | hard | typical |
|---|---|---|---|
| cv5-12sl-60ep | 0.8421 | 0.6335 | 0.8590 |
| v4-slotdrop015-12sl | 0.8447 | 0.6343 | 0.8617 |
| v1b-density-18sl-band0208 | 0.8435 | 0.6384 | 0.8608 |
| v2-res448-12sl | 0.8443 | 0.6439 | 0.8608 |
| **v2-dino-frozen6** | **0.8486** | **0.6584** | **0.8655** |
| BLEND 4 (previous) | 0.8530 | 0.6434 | 0.8697 |
| **BLEND 5** | **0.8584** | 0.6512 | **0.8749** |

**Decorrelation is the mechanism, and it is measured.** Mean pairwise Spearman over the 12 labels:
the four older systems sit at **0.898–0.906** with each other; v2-dino-frozen6 sits at **0.820–0.828**
against all four. It is both the best single system *and* the least correlated one — the first time
those have coincided here.

**Not a selection artifact.** Best of all 31 non-empty subsets is 0.8590
(`v4 + v2-res448 + v2-dino`) against 0.8584 for the full set — subset choice is worth 0.0006.
**Every one of the top 10 subsets contains v2-dino-frozen6.**

### Two honest caveats
1. **Fold 3's best epoch is probably noise-topped.** ep21 scored 0.8445 as a single +0.0099
   excursion out of a five-epoch plateau at ~0.836, and it reverted immediately (ep22 0.8333,
   ep23 0.8295). Val-optimal checkpoint selection banks it regardless, so fold 3's +0.0071 —
   and hence the CV mean — carries an upward selection bias. The 5/5 sign consistency does not
   depend on it (fold 3 would still be ≈+0.000 at the plateau level, not negative).
2. **The blend's hard cohort (0.6512) is *lower* than v2-dino-frozen6 alone (0.6584).** Averaging
   with four mutually-correlated weaker systems dilutes exactly where the new system is uniquely
   strong. Caveat on the caveat: the hard cohort was frozen from `cv5-12sl-60ep`'s own worst
   decile, so "v2-dino is better there" is partly a different-failures effect rather than a pure
   tail improvement. Worth a weighted blend or the 3-system subset as a follow-up.

### Health checks
**Zero non-finite predictions across all 5 folds** (the fp32-eval fix holds; the fp16 eval bug had
been producing 500–700 non-finite logits/epoch and invalidated every dual-stage number before
2026-08-15 ~13:00). 7–9 skipped steps per fold, unchanged from prior runs.

### Why this worked when nine previous arms did not
Every failing dual-stage arm shared an ImageNet-supervised CNN under a **full finetune**. The
eliminations were run one at a time and all came back negative: regularisation (4 arms, −0.0152
to +0.0040), head expressiveness (SlotHead 0.7723 < linear 0.7799), capacity (freezing 64% made
it worse), input path (3-channel groups 0.7785 ≈ 12-channel 0.7799, v2 redesign 0.7713). The
remaining shared factor was **encoder + training regime**, and swapping to DINOv2-small under the
baseline's own partial-freeze regime cleared the deficit immediately. Recorded because the value
is in the elimination order, not the final config.

### Tooling note — an evaluation inconsistency found while registering
`scripts/register_folds.py` writes `oof_pooled_rank` **and** `oof_pooled_raw`, but computes
`hard`/`typical` from the **raw** pooled probabilities only (lines 76–77), while the headline OOF
everywhere else is the rank-pooled one. The project has already measured raw pooling as
pessimistic (0.8378 vs 0.8421 on `cv5-12sl-60ep`). The two agree for some runs by coincidence
(`cv5` 0.6335 either way) and differ for others (`v2-res448` 0.6375 raw vs 0.6439 rank). Every
stored `hard`/`typical` is internally consistent, so no historical comparison is wrong — but the
cohort columns are computed on a pooling the project considers pessimistic. **Not changed**:
fixing it renumbers `hard`/`typical` in every registered run, which is the user's call.

### Submitted 2026-08-16 (user-authorised): two kernels, inference-only

- **`rsna-knee-v2dino`** — v2dino alone, 5 fold models, rank mean.
- **`rsna-knee-ens5`** — 5 systems, equal weight, 25 members. The 0.8584 OOF configuration.

Packaging: `scripts/package_v2_weights.py` → `rsna-knee-v2dino-weights` (440 MB, 5 × 88 MB +
manifest); `src/dualstage/{infer_v2,kaggle_v2}.py` added to `rsna-knee-code`;
`scripts/make_v2_submission_kit.py` builds both notebooks.

Three things pinned so the deployed path matches the scored one:
1. **Metadata normalisation statistics frozen into the manifest.** `v2data.normalise_meta`
   standardises using the statistics of whatever array it is given, so on Kaggle it would
   have normalised against the ~1300 test studies instead of the 4407 training ones — every
   shape agreeing, no exception, just quietly worse. Stats now travel with the weights.
2. **No TTA, fp32, `k_eval=6` deterministic centres** — exactly how the 0.8486 OOF was
   measured. Also why a v2 member's cost is fixed rather than window-scaled.
3. **Chunked decode.** 336 px × 24 slices × 6 slots is ~16.3 MB/study = **~21 GB at 1300
   studies**, more than any cache previously built on the ~29 GB host (peak was ~17.5 GB).
   `kaggle_v2.predict_system` chunks the pixels at 384 studies and keeps the five 88 MB
   models resident instead, inverting the usual loop.

Checked before pushing: imports resolve from the packaged tree in isolation; frozen-stat
metadata path handles the NaN pixel-spacing case; distinct-slice walk returns 17 on a
synthetic 24-slice cache padded at 17; submission format matches `sample_submission.csv`;
five distinct member fingerprints; and `ensemble_infer.align_extra` unit-tested for shuffled
order, missing studies, unknown ids and both shape guards.

**Reproduction check: PASS, exactly.** `scripts/verify_v2_package.py` rebuilds each member
from the packaged artifacts alone (copied `.pt` + manifest config + manifest's frozen metadata
statistics) and re-scores it on its own holdout:

| fold | recorded | repackaged | delta |
|---|---|---|---|
| 0 | 0.8475 | 0.8475 | +0.0000 |
| 1 | 0.8372 | 0.8372 | +0.0000 |
| 2 | 0.8658 | 0.8658 | +0.0000 |
| 3 | 0.8445 | 0.8445 | +0.0000 |
| 4 | 0.8502 | 0.8502 | +0.0000 |

Largest |delta| 0.00000. The frozen-statistics path is correct and a packaging-induced
scoring loss is **ruled out** — the LB numbers are about the model, not the packaging.

### One real bug, found only on Kaggle

The first push of both kernels died at 18 s: `adopt_config_globals` requires a `slots` key in
the pixel-group dict and the v2 manifest omitted it (`KeyError: 'slots'`). That check exists to
refuse reading weights against a slot scheme they were not fitted on, so it is load-bearing,
not ceremony.

**The reproduction check above would not have caught it** — it scores against the local pixel
cache and never calls `adopt_config_globals`. This was a manifest-contract bug living only on
the deploy path, which is an argument for the end-to-end dry run rather than for more local
scoring. Fixed in two places: `package_v2_weights.py` now takes `slots` from the training
cache's `meta.json`, and `infer_v2.pixel_group_of()` fills keys an older package omitted from
the recorded **training** values — not from the pipeline's current `SLOTS`, which would have
made the check vacuous.

Afterwards the whole Kaggle path was dry-run locally against the 3-study visible sample
(discovery → manifest → config adoption → decode → distinct-slice walk → frozen-stat metadata
→ 5 fingerprints → chunking → ranking → submission format), and it is now green on Kaggle too:
zero errors, all five fingerprints verified, 3 studies, 0 nulls. Hidden test confirmed at
**1322 studies**; measured 1.33 s/study for all five members implies ~30 min of inference plus
decode in the scoring rerun, well inside the 8 h budget.

### Submissions
- **55561942** — v2dino alone, kernel `rsna-knee-v2dino` v2. PENDING at time of writing.
- ens5 v2 auto-submits when its kernel completes.

### The reason submission A exists — a pattern in the LB history

| submission | OOF | public LB | implied offset |
|---|---|---|---|
| ours, 5-fold (55513030) | 0.8421 | 0.894 | +0.052 |
| ours + pilkwang (55513035) | 0.8496 | 0.894 | +0.044 |
| 4-system ensemble (55543624) | 0.8530 | 0.895 | +0.042 |

**OOF has moved +0.0109; the public LB has moved +0.001.** Either the public subset cannot
resolve differences of this size (plausible — macro-AUC noise on a few hundred studies is
order ±0.005–0.01), or local gains are not transferring because we are optimising agreement
with LLM-derived labels rather than with radiologists. These two submissions cannot separate
those readings either, and the earlier claim in `docs/NEXT_STEPS_stage2_text.md` that
submission A would *measure* v2's offset is **overstated** — it can detect a gross difference,
not measure one. Recorded so the correction is not lost.

### Next
Plan agreed and written up in `docs/NEXT_STEPS_stage2_text.md` (submission → stage-2 stacking
head on a cross-fit frozen-feature bank → report-embedding distillation, strictly serial).

---

## 2026-08-16 — 🎯 ROUND 1 CLOSED: no single arm cleared the gate, but the BLEND gives +0.0109

**Reference V0 = `models/cv5-12sl-60ep`** — DINOv2-small, 336 px cache and model input, 12 slices
per slot, slice band 0.20–0.80, 60 epochs, seed 2026, no added augmentation.
CV 0.8424 ± 0.0093, OOF 0.8421, hard 0.6335, public LB 0.894.

Gate (pre-registered, `docs/VARIANTS_round1.md`): mean paired per-fold delta > 0.004 **and** sign
holds on ≥4/5 folds. Nadeau–Bengio corrected paired t reported alongside, never as the gate.

| arm | run name | the ONE change vs V0 | CV | Δ | signs | NB p | hard Δ | verdict |
|---|---|---|---|---|---|---|---|---|
| V1a | `v1a-extent-12sl-band0595` | slice band 0.20–0.80 → **0.05–0.95** | 0.8291 | −0.0134 | 0/5 | 0.000 | −0.0300 | **WORSE** |
| V3 | `v3-erase025-12sl` | **coarse dropout p=0.25** (1–6 holes, h 0.05–0.15, w 0.10–0.25, fill 0, same box across all 3 slices) | 0.8417 | −0.0007 | 2/5 | 0.737 | −0.0067 | flat |
| V4 | `v4-slotdrop015-12sl` | **slot dropout p=0.15** on present slots, bag never emptied | **0.8450** | +0.0026 | **5/5** | 0.014 | +0.0007 | below floor |
| V1b | `v1b-density-18sl-band0208` | **12 → 18 slices/slot**, band unchanged | 0.8438 | +0.0013 | 3/5 | 0.338 | +0.0045 | flat |
| V2 | `v2-res448-12sl` | **448 px** model input and cache | 0.8446 | +0.0021 | 5/5 | 0.136 | +0.0040 | below floor |

### 🏆 The blend is the actual result: OOF 0.8421 → **0.8530** (+0.0109)

Rank-mean (ranked within fold, since five fold-models have different score scales and AUC reads
only order) of **V0 + V4 + V1b + V2**. Larger than every single-arm delta combined, and larger
than the ~+0.0085 that 20-member ensembling bought the imported package.

**This is not a selection artifact.** The best of all 57 non-empty subsets is 0.8530; "all but
V1a" is 0.8528 and "all six" is 0.8518 — the subset choice is worth ≤0.0002, so the gain is the
ensembling, not the search. Mean OOF-rank correlation to V0 runs 0.884 (V1a) to 0.916 (V3),
i.e. these arms are genuinely decorrelated despite sharing an architecture and a fold split.

**V1a earns its keep as a blend member despite losing by 0.0134 standalone** — it is the *least*
correlated arm (0.884), exactly the contract's point that blend value is decorrelation, not
accuracy. It is only excluded from the top subset by 0.0002, which is nothing.

Caveat: OOF blending predicts one model per system per study; at test time each system is a real
5-fold ensemble, so 0.8530 is a conservative reference, not an LB prediction. Expect the usual
+0.052 proxy→true offset to move too, since it is a property of the label source.

### What the negatives bought

- **Widening the slice band is actively harmful** (−0.0134, 0/5 folds, tail −0.0300 — twice the
  average). The outer slices of a knee series are mostly soft tissue outside the joint; at fixed
  slice count they displace samples that carry signal. The notebook's 0.20–0.80 band is now
  measured rather than asserted.
- **We are not overfitting-limited.** Coarse dropout moved neither the score nor the val optimum
  (best epochs 21/30/31/31/35 vs V0's 19/21/29/32/37). A regularizer that bites moves the optimum
  later — which V4 did on every fold (31/31/33/38/39). Regularization is not the lever; more
  augmentation strength is not the next thing to try.
- **Coverage is saturated at 12 slices.** 3→12 was worth +0.021…+0.028; 12→18 is +0.0013.
  *Caveat:* 18 slices inside band 0.20–0.80 pads 35.7% of series (≈0.44 of 6 groups repeat one
  slice three times), so this measures 18-as-samplable, not 18-distinct.
- **Resolution is nearly exhausted**: 448 px gives +0.0021 for ~1.8× the compute per step.

### Methodological note for round 2

The 0.004 floor was calibrated as ~2× *single-fold* same-seed noise, but it was applied to a
5-fold **paired mean** whose standard error is ~0.0004. Those are different quantities, and the
floor is over-conservative for the latter — V4 is 5/5 with NB p=0.014 and still reads
"inconclusive". The rule was pre-registered so it stood; round 2 must state up front which
statistic governs. `v4-slotdrop015-12sl-seed7` is running to settle V4 on a second seed.


## 2026-08-15 — dualstage: component-overfit + attention forensics (NOT a scored CV run)

Architecture designed and built in `src/dualstage/` (spec: `NEXT_STEPS_dualstage.md`, diagrams:
`docs/dualstage_architecture.html`). EfficientNet-B3, 6 unshared per-slot stems → shared
pretrained trunk → stage 2 with slot attention + 6 per-modality heads + learned combiner.
**No 5-fold run has been made.** Everything below is a plumbing/forensics bench on 24–64
studies at 10–30× production LRs, per the `nn-forensics` rule that a first run is never a
verdict. Labels `report_labels_v2` (4406/4407), seed 2026.

**Passed** (`scripts/overfit_dualstage.py`, 24 studies): 11.13M params; gather contract exact
(19/24 present pairs into the trunk, 0 blanks, 20.8% FLOPs saved); gradient reaches the *shared*
trunk (blocks[0] 2.27e-02, blocks[6] 6.51e-02); stage-1 train macro-AUC 0.6822 → **1.0000**;
stage-2 exact-equivalence warm start `max|s2−s1| = 9.54e-07` with epoch-0 AUC = stage-1 final.

**Gate init** (`scripts/probe_gate_init.py`): `dL/dW_attn` is exactly 0 at step 0, but AdamW
moves `g` on that step and the attention has gradient from step 1 — a one-step delay, not a
deadlock. `gate_init` ∈ {0, 0.01, 0.1} all reach AUC 1.0 and all settle near 0. **Keep 0.0.**

**Attention is inert here, and harmful when forced** (`scripts/probe_attention_headroom.py`,
64 studies, from an underfit stage-1 checkpoint at AUC 0.7528):

| arm | attention | ep→0.99 | ep→0.999 | loss end | gate end |
|---|---|---|---|---|---|
| stage-1 continued (control) | — | 6 | 9 | — | — |
| stage-2, pinned OFF | none | **4** | **7** | 0.3162 | 0.0000 |
| stage-2, scalar gate learned | optional | 4 | 7 | 0.3158 | +0.0088 |
| stage-2, per-channel gate 1e-2 | optional | 4 | 7 | 0.3201 | −0.0004 |
| stage-2, FORCED g=1 | full | 5 | **16** | 0.3176 | 1.0 (pinned) |

The 6 heads + skip + combiner **do** help (0.99 at epoch 4 vs the control's 6). The attention
does not: given a free gate the optimiser parks it at ~0 twice independently (scalar and
per-channel), and forced on it costs 9 epochs to reach 0.999. Slot tokens are *not* collapsed
(pairwise cosine 0.6419, range −0.899…0.979), so "nothing to mix" is ruled out.

**Neither reformulation rescued it** (`scripts/probe_attention_fix.py`, gate pinned in all 6):

| arm | ep→0.999 | loss last-5 (±sd) | ctx/tok | slot cosine |
|---|---|---|---|---|
| plain / off | **7** | **0.3181** ±0.0015 | 0.000 | 0.6750 |
| plain / add (h=tok+attn) | 7 | 0.3275 ±0.0019 | 0.471 | 0.6171 |
| plain / concat (head reads ctx) | 8 | 0.3201 ±0.0012 | **1.128** | 0.5172 |
| tokennorm / off | 10 | 0.3247 ±0.0023 | 0.000 | 0.7871 |
| tokennorm / add | 9 | 0.3316 ±0.0026 | 0.465 | 0.7547 |
| tokennorm / concat | 8 | 0.3215 ±0.0008 | 0.446 | 0.9053 |

- **`concat` + exclude-self fixed the damage but bought no gain**: it never overwrites `tok_k`,
  so it degenerates toward `off` (cost 0.0020) instead of hurting like `add` (0.0094). At
  ctx/tok = 1.128 the head is handed a context signal *larger than its own token* and still
  declines it — so this is not a scale or plumbing problem.
- **`token_norm` is harmful, and the cosine column says why**: LayerNorm on the token stream
  raises slot-token cosine 0.6750 → 0.7871, stripping per-slot *magnitude* that the heads were
  using. Diagnosis of the 15×-scale-mismatch was numerically right, the remedy was wrong.

**Not a verdict.** A 64-study memorisation bench measures optimisation and capacity, not
generalisation — and cross-slot attention is a generalisation mechanism, so this is exactly the
setting least able to show its value. The falsifier is a real 5-fold run. Recommendation on the
table (undecided): make attention-off the primary stage-2, keep `concat` as the single attention
arm, drop `add` and `token_norm`.

**Also measured**: full 24-slice cache build extrapolates to **~22 min** for all 4407 studies
(6 s for 24 studies) — closes the previously-unestimated gap. Stem inflation ×3/k gives a
stem-output std ratio of 0.707 vs the pretrained 3-channel stem (2.829 without the rescale).
`RSNA_ORDER_CACHE=cache/slice_order.json` must be exported or slice ordering is silently
recomputed. Added `timm==1.0.28`.

---

## 2026-08-14 — 🎯 LB SCORES IN: both 0.894; proxy→true offset measured at +0.052

| submission | ref | public LB | local |
|---|---|---|---|
| ours — 5 folds rank-mean | 55513030 | **0.894** | CV 0.8424 |
| blend — ours + package 50/50 | 55513035 | **0.894** | OOF 0.8496 |

Rank **536 / 1545**; LB top 0.946.

**The offset is +0.052, and it is structural rather than luck.** Our CV scores agreement with
**LLM-derived** labels; the LB scores agreement with **real radiologist annotations** — a
different target, and evidently an easier one to rank. So a CV number is not an LB estimate;
add ~0.05, and re-measure whenever the label set changes, because the offset is a property of
the label source. This is the first observation of the pair; log every future one.

**The gold-annotation check is worse than useless as a predictor and should stay non-arbitrating.**
Its per-fold values are 0.824 / 0.807 / 0.699 / 0.961 / 0.836 on 11–20 studies each — a
0.26-wide range driven purely by sampling. Its mean (0.8254) sits *further* from the LB than
the derived-label CV does. The kernel's own §2 argument (Hanley–McNeil SE ≈ 0.09 at these
counts) is vindicated exactly.

**Ours and the blend are indistinguishable on the public LB.** Both read 0.894 and the
leaderboard reports only 3 decimals, so the +0.0075 the OOF predicted for blending is below
the resolution of the score. That is *not* evidence the blend failed, nor that it helped —
the measurement simply cannot resolve it. Distinguishing them would need finer LB precision
or the private LB. Worth remembering before spending more on blend weighting.

**Honest caveat on the +0.052.** One (CV, LB) pair on one public subset. Prevalence is
explicitly not guaranteed to match across train/public/private, so treat this as a first
anchor, not a calibration curve.

## 2026-08-14 — 🚀 TWO SUBMISSIONS MADE (user-authorised)

Datasets published (both private): `dragoshh1984/rsna-knee-code`,
`dragoshh1984/rsna-knee-our-weights` (5 fold checkpoints, 426 MB). Kernels
`dragoshh1984/rsna-knee-ours` and `.../rsna-knee-blend`, both version 4, both COMPLETE on
the visible test, both submitted:

| ref | submission | local reference |
|---|---|---|
| 55513030 | ours — 5 folds, rank-mean | CV 0.8424 ± 0.0093, OOF 0.8421 |
| 55513035 | blend — ours + package, 50/50 by system | OOF blend 0.8496 |

**Five failures preceded the working push; each was a real defect, not a flake.** Recording
them because every one would have recurred:

1. **Notebook line order.** The runtime-ceiling block imported `rsna_baseline` *above* the
   `sys.path.insert`. Caught by executing the generated notebook JSON verbatim rather than
   trusting it — the single most valuable check in this whole sequence.
2. **`kaggle datasets create` skips bare subdirectories.** `src/` never uploaded; shipped a
   `code.zip` instead.
3. **Kaggle re-extracts that archive into a folder named after it**, so the package landed at
   `<mount>/code/src/…`, not `<mount>/src/…`.
4. **The mount layout is `/kaggle/input/datasets/<owner>/<slug>/`**, not `/kaggle/input/<slug>/`.
   After guessing wrong twice, replaced *all* path assumptions with discovery: the preamble
   rglobs for `rsna_baseline/__init__.py`, and `ensemble_infer.discover_systems()` walks for
   `manifest.json` and identifies each system by its members' `tag` field. **Lesson: on
   Kaggle, discover, never hardcode a mount path** — the package's own `find_weights`/
   `find_dinov2` already worked for exactly this reason.
5. **Kernel slug ≠ metadata id** unless the title slugifies to the id, so `kernels push`
   silently updated a different kernel than `kernels status` reported on.

**And one bug the Kaggle logs exposed that local runs could not.** The budget probe timed
`_predict_one`, which includes model build + fingerprint, then divided by window count —
pricing the fixed cost as if it scaled. On the visible 3-study test it claimed the blend
needed **116 minutes**; extrapolated to 1300 studies it would have cut TTA from 10 windows to
**1** on both submissions. This is the exact error the original notebook warns about in
`infer_from_package`, and I reintroduced it. Fixed by timing load and predict separately;
Kaggle now reports **23 s fixed per member, 83 ms per study-window**, and both runs keep all
10 windows on the visible test.

**Projection for the hidden 1300 studies** from those measured constants: ours ≈ 1.5 h (full
TTA); blend ≈ 7.7 h, so it will trim to roughly 8 of 10 windows — uniformly across all 25
members, so the 50/50 system weighting stays honest. `TIME_BUDGET = 8 h` remains an
assumption: the competition's real limit is still not exposed via API or the static page.

Scores pending; log them in `LEADERBOARD.md` with the CV→LB offset when they land.

## 2026-08-14 — submission kit built and rehearsed (not submitted)

Three notebooks in `outputs/kaggle_submission/` (see its README): `baseline` (their weights,
our code), `ours` (our 5 folds), `blend` (50/50 by system). Our weights are packaged as a
Kaggle-shaped weights dataset — and its `pixel_group` key is **byte-identical to the
package's**, so all 25 members share a single decode.

**The blend needed new aggregation code.** `infer_from_package` rank-averages members flatly,
which would give our 5 members 20% of the say against their 20 — not the 50/50 system
weighting the 0.8496 measurement used. `src/ensemble_infer.py` aggregates within a system
first, then across systems by weight.

**Rehearsal caught a real bug.** Executing the generated notebook JSON verbatim against
simulated `/kaggle/input` mounts failed with `ModuleNotFoundError: rsna_baseline` — the
runtime-ceiling block sat *above* the `sys.path.insert`. It would have failed identically on
Kaggle. Fixed and re-rehearsed; all three now produce a valid 3×13 submission, no nulls, all
fingerprints matching.

**Runtime is the open risk, and it is unverified.** The notebook time limit is not exposed
through the API or the static page, so `TIME_BUDGET = 8h` is an assumption with a knob to
change it. At full TTA the blend projects to **~11.9 h on a Kaggle T4** versus 2.0 h locally,
so it will hit the ceiling and shed TTA windows — uniformly across all members, by design, so
the 50/50 weighting stays honest. `ours` projects to ~2.4 h and has headroom.

**Estimate caveat**: 0.8496 came from OOF (one model per study, group-averaged inference). At
test time our side is a real 5-model ensemble, so the OOF figure is a conservative reference,
not an LB prediction.

## 2026-08-14 — ✅ FIRST REAL CV + OOF; matches and slightly beats the package (cv5-12sl-60ep)

`scripts/train_folds.py --epochs 60 --img 336 --slices 12` — all five folds, one shared
decode, 7964 s wall (2h13m). Artifacts kept: `fold<k>/best.pt` (5 × 85 MB, each with its
fingerprint), `fold<k>/preds_val.csv`, `fold<k>/preds_test.csv`, `oof.csv` (4407 studies),
per-epoch `fold<k>_curve.jsonl`.

| fold | ours | package member mean | delta | our best epoch |
|---|---|---|---|---|
| 0 | 0.8390 | 0.8369 | +0.0021 | 37/60 |
| 1 | 0.8325 | 0.8307 | +0.0018 | 32/60 |
| 2 | 0.8596 | 0.8587 | +0.0009 | 19/60 |
| 3 | 0.8374 | 0.8323 | +0.0051 | 21/60 |
| 4 | 0.8438 | 0.8406 | +0.0032 | 29/60 |
| **CV mean** | **0.8424 ± 0.0093** | **0.8398** | **+0.0026** | |

**The package's implied CV is reproduced and marginally exceeded.** Each individual delta is
within the ~0.002 seed noise, but the sign is the same on **all five folds**, which is not
what noise looks like (5/5 one-sided ≈ p 0.03 under a sign test). The likely cause is
horizon: our members all ran 60 epochs, theirs ran 20–60 with mode 30. Fold difficulty
ordering also reproduces exactly (2 easiest at 0.859, 1 hardest at 0.833), confirming our
split is byte-identical to theirs.

**OOF: 0.8421** over all 4407 studies, hard cohort **0.6335**, typical **0.8590**.

One methodological point worth keeping: **pooling raw probabilities across folds gives 0.8378,
but rank-normalising within each fold first gives 0.8421** (+0.0043). Each fold's model is a
different function with its own score scale, and AUC reads order — so pooling raw sigmoids
lets an inter-fold calibration difference corrupt the global ranking. Rank-per-fold removes
exactly that and nothing else. **The registered OOF is the rank-normalised one**; the raw
number is kept in `scores.json` as `oof_pooled_raw`. Any future OOF here must do the same or
it is not comparable.

**Our models are worth something to the package's ensemble.** On the same 4407 studies:
ours (5 single models) 0.8421, package (20-member ensemble) 0.8477, and the **rank-mean
blend of the two 0.8496** — better than either alone. Mean per-label Spearman is 0.922, so
the decorrelation is real rather than redundant, which is exactly the property the ensembling
rule says to look for.

## 2026-08-14 — the local noise floor, measured (kernel-baseline-repro-train-3sl)

Re-ran the 3-slice default config at the **same seed and same code** purely to attach the
recorder, which incidentally measures our own run-to-run reproducibility:

| config | first run | re-run | delta |
|---|---|---|---|
| r224 | 0.7922 | 0.7939 | +0.0017 |
| r336 | 0.8014 | 0.8015 | +0.0001 |

Identical seed, identical data, identical code — so the spread is GPU nondeterminism
(autocast + non-deterministic kernels), not anything about the model. **Same-seed run-to-run
noise is therefore up to ~0.002 on this box**, the same order as the ~0.002 seed noise floor
across the shipped fold-0 members. Practical rule for this project: on a single fold, a
difference below **~0.004** is not evidence of anything. Registered
`kernel-baseline-repro-train-3sl`: overall 0.8015, hard 0.5958, typical 0.8162.
`kernel-baseline-repro-train` is the same run without the recorder and is marked superseded.

## 2026-08-14 — ✅ SHIPPED MEMBER REPRODUCED TO WITHIN THE NOISE FLOOR (member-44128e3ff3-repro)

`scripts/run_baseline_member_repro.py` — fold 0, seed 2026, 336 px, 12 slices, 60 epochs,
r336 only; every other knob as the member's own manifest entry records it. 1837 s wall.

| | holdout |
|---|---|
| member `44128e3ff3` as shipped (fold 0, seed 2026, 60 epochs) | **0.8381** |
| our reproduction | **0.8367** |
| delta | **−0.0014** |
| seed noise floor on this holdout (sd over the 4 fold-0 members) | ~0.002 |
| the 4 fold-0 members | 0.8381 / 0.8335 / 0.8383 / 0.8375 (mean 0.8369) |

**−0.0014 is inside the noise floor, and our number sits essentially on the fold-0 member
mean (0.8369).** Combined with the earlier fingerprint checks (which prove the *inference*
path is byte-faithful), the restructured code is now shown to reproduce the package's
*training* as well. Best epoch 29 of 60, so the val optimum is real and interior — the
horizon was finally long enough. Registered: overall 0.8367, hard **0.6387**, typical
0.8525.

**The side-defined-target deficit was horizon, not a laterality bug.** The open question
from the 12-slice entry below is answered by the 10→60 epoch deltas: MCL **+0.051**,
Medial Meniscus **+0.036**, ACL **+0.025** — the three targets that looked structurally
broken were simply undertrained. Nothing in the laterality/slot path needs changing.

Per label, ours(60 ep) vs the 20-member ensemble: ACL and Medial OA now match it,
**Synovitis beats it (+0.017)**, and the residual gaps are small (MCL −0.021,
Lateral Meniscus −0.022). Macro 0.8367 vs 0.8452, i.e. **~0.0085 is what 20-member
rank-mean ensembling buys** over a single member — consistent with a single-vs-twenty
comparison rather than a pipeline difference.

One anomaly worth flagging rather than burying: **Fracture fell 0.891 → 0.854 with more
epochs** while everything else rose. Fracture has only 59 positives in this holdout, so the
Hanley–McNeil standard error is large and this is most likely sampling noise — but it is
the one label that moved against the trend, and it should be re-checked on another fold
before anyone treats the 60-epoch model as uniformly better.

Improvement over the 10-epoch 12-slice run is **not cosmetic**: overall +0.0139 but hard
cohort **+0.0347** (0.6040 → 0.6387), i.e. the gain is concentrated in the tail.

## 2026-08-14 — slice coverage beats resolution; both horizons too short (repro-train-12sl)

Ran the same code at the **shipped-weights configuration** (12 slices/slot) —
`scripts/run_baseline_train_12sl.py`, overriding only two budget ceilings
(`N_GROUP_MAX` 1→4, `CACHE_BUDGET_MAX_GB` 24→48). 719 s wall.

| config | slices | best holdout | best epoch | annot(n=11) |
|---|---|---|---|---|
| r224 | 3 | 0.7922 | 8 | 0.7825 |
| r336 | 3 | 0.8014 | 8 | 0.7669 |
| r224 | 12 | 0.8206 | **10 (last)** | 0.8372 |
| r336 | 12 | **0.8228** | **10 (last)** | 0.8393 |

Registered `kernel-baseline-repro-train-12sl` (r336): overall **0.8228**, hard **0.6040**
(79 of the frozen 441 land in fold 0), typical **0.8372**. Weakest labels MCL 0.745,
PF OA 0.786, Lateral Meniscus 0.788.

Two findings, both load-bearing:

1. **Slice coverage buys more than resolution here.** 12-slice r224 (0.8206) beats 3-slice
   r336 (0.8014) by +0.019 — i.e. going from 3 to 12 slices at the *lower* resolution beats
   the resolution increase the notebook's r224-vs-r336 comparison was built to test. At
   fixed slices, resolution is worth +0.009 (3sl) and +0.002 (12sl); slices are worth
   +0.028 (r224) and +0.021 (r336). The notebook argues resolution from Nyquist and never
   varies coverage, because `N_GROUP_MAX = 1` fixes it at 3 — a T4-memory constraint, not a
   modelling choice. On a 32 GB card that constraint is gone.
2. **10 epochs is too short at 12 slices.** Both 12-slice arms have their best epoch at the
   *last* epoch and were still improving; the 3-slice arms turned over at epoch 8. Per the
   contract's rule (val still improving at the end ⇒ horizon too short), the 10-epoch default
   is now the binding constraint. The manifest confirms it: members ran 20–60 epochs
   (modal 30), not 10.

**Per-label comparison against the imported OOF on the identical 881 studies**
(ours 0.8228 vs imported 0.8452 — but note the imported side is a 20-member rank-mean
ensemble, so this is one model vs twenty, not a like-for-like member comparison):

The deficit is **concentrated in the side-defined targets**, which is not where a uniform
"fewer epochs" gap would sit: MCL −0.072, Medial Meniscus −0.042, Lateral Meniscus −0.028,
ACL −0.025 — while Fracture (−0.002), Synovitis (−0.008), Lateral OA (−0.008) are nearly
matched. MCL, the two menisci and the two tibiofemoral compartments are exactly the five
targets whose axis depends on the laterality normalisation, and MCL's slot prior points at
the two coronal slots. Worth probing whether the gap is horizon alone or something in the
laterality/slot path; the 60-epoch run separates those (if it closes uniformly, it was
horizon).

Mean per-label Spearman(ours, imported) = **0.925**. Not redundant: a member's blend value
is its decorrelation, so ~0.93 leaves real room to contribute to an ensemble — though per
the ensembling rule, making this member individually stronger would raise that correlation
and could *reduce* its blend value.

Gap to the package: our 0.8228 vs the four fold-0 members' 0.8369 mean (seed sd ~0.002).
Remaining differences are horizon (10 vs 20–60 epochs) and that a member is one seed of a
20-member rank-mean ensemble. Next: `scripts/run_baseline_member_repro.py` — fold 0, seed
2026, 336 px, 12 slices, **60 epochs**, targeting member `44128e3ff3`'s stored 0.8381.

## 2026-08-14 — training-arm reproduction launched (kernel-baseline-repro-train) [DONE: r224 0.7922 / r336 0.8014, r336 selected]

- Full data extracted and verified: 4407 train study dirs / 24,371 series (exactly the row count
  of `train_series.csv`), 3 test study dirs, zip removed, 1.6 TB free.
- Launched `scripts/run_baseline_train.py` (forces the no-package branch of the kernel's `main()`
  while the weights stay mounted) with `RSNA_ORDER_CACHE=cache/slice_order.json` — the geometric
  slice order depends on the DICOM headers alone, so caching it lets every later re-decode at a
  different resolution/slice count skip the ordering pass, which is the heaviest I/O stage.
- **Configuration caveat — this is NOT a like-for-like reproduction of the shipped weights.**
  `plan_cache` is bounded by `N_GROUP_MAX = 1`, and the run's own first log line confirms it:
  169 GB available → 24 GB cache budget → **1 group × 3 slices = 3 slices per slot**. The 20
  imported members were fitted at **12 slices** (`manifest.json` pixel_group). So this arm
  reproduces the notebook's *default* configuration as any reader running the kernel unmodified
  would get it — not the configuration the package came from. Reproducing the package itself
  would mean raising `N_GROUP_MAX` to 4 and training 20 members × 60 epochs: a multi-day
  campaign, not one run.
- Expected sequence: header pass over 24,371 series → ordering pass → decode ~4407×6 slots into
  a uint8 cache → r224 fine-tune (10 epochs) → r336 fine-tune (10 epochs) → `submission_r224.csv`,
  `submission_r336.csv`, `submission_rankmean.csv`. `TIME_BUDGET` 8 h, degrades gracefully.
- Result to be filled in on completion; holdout is scored against derived labels, with the
  annotation check (gold studies falling in the holdout) reported but never arbitrating.

## 2026-08-14 — scored-path reproduction complete (kernel-baseline-repro-infer)

- `scripts/run_baseline.py` run on the local GPU against the extracted `test_series/` (3 example
  studies, 15 series, 557 DICOMs): weights package found, 12/12 slots filled, laterality 1 from
  tag + 2 from geometry (0 disagreements), **all 20 member fingerprints matched on GPU
  (1.2e-07…4.8e-07)**, `submission.csv` written as the rank mean of 20 members — 3×13, no nulls,
  per-column ranks {1/3, 2/3, 1} exactly as the kernel's scored run would produce.
- Artifacts: `models/kernel-baseline-repro-infer/{run.log,submission.csv}`. Wall time 17.3 s.
- This is the run Kaggle scores (the notebook's package-inference path) reproduced 1:1 locally.
- Training-arm reproduction (`scripts/run_baseline_train.py`) queued behind the 247 GB
  train_series extraction.

## 2026-08-14 — pilkwang baseline imported, restructured, verified (kernel-baseline-oof)

- Pulled `pilkwang/rsna-knee-baseline-v1` and restructured the whole notebook into
  `src/rsna_baseline/` (verbatim code; only change: mutable pixel-path globals live on
  `rsna_baseline.config`, preserving `adopt_config_globals` semantics). Cell→module map in
  `docs/baseline_kernel_map.md`.
- Downloaded its inputs: `rsna-knee-llm-labels` (LLM-read report labels v2 + the API labeler
  script), `rsna-knee-weights` (20 trained members + manifest + OOF), DINOv2-small Kaggle model
  (`/kaggle/input/models/metaresearch-dinov2-small/`).
- **Fidelity proof**: all 20 members pass their stored fingerprint check through the restructured
  code (max deviation 6.4e-06 vs 2e-3 tolerance) — the full forward path (byte scaling → ImageNet
  norm → resize → DINOv2 → slot-attention head) is byte-faithful to what trained the weights.
- **Label sources reproduced**: lexicon extractor run over all 4407 train reports
  (`cache/labels_lexicon_v1/`); vs the 58 gold-annotated studies: lexicon 0.8138, LLM table
  0.8700 macro AUC — matches the notebook's "large and one-sided" claim.
- **Registered `kernel-baseline-oof`**: the package's out-of-fold predictions. Macro AUC 0.8486
  vs derived labels, 0.8400 vs gold-58. Hard cohort frozen from it (441 worst-decile studies by
  per-study mean |y_derived − pred|): hard 0.6133, typical 0.8672.
- Split note: the kernel's holdout groups by **hash of the report text** (byte-identical template
  reports share one target vector), not by StudyInstanceUID alone — adopt this grouping for our
  own folds.
- Pending on the 247 GB image download: the scored-run reproduction
  (`scripts/run_baseline.py` = weights-package inference over test_series) and any training.

## 2026-08-14 — project init (no experiment)

- Scaffolded project (`ml-project-init`): CLAUDE.md contract, run-directory schema, eval explorer
  stub, monitor, thread guard, SessionStart hook.
- Data (247 GB) downloading to `/kaggle/input/competitions/rsna-knee-abnormality-detection/`
  (symlinked as `data/`).
- Key facts pinned in the contract: macro AUC over 12 labels; only a small subset of train studies
  carry labels, the rest have free-text multilingual `Report` (train-only — never an inference
  input); ~1300 hidden test studies, code competition; mixed DICOM transfer syntaxes; per-series
  `Fluid_Sensitive` / `Fat_Suppression` / `Anatomical_Plane` available at test time.
- Next: after extraction — EDA (label prevalence, labeled-subset size, patient/site keys in the 86
  DICOM tags), freeze the fold file, label-derivation v1 from reports, prevalence baseline.

---

## 2026-08-21 — 🔬 Framing (`croph`): macro null, but it is a CANCELLATION. Plane-agnostic crop is the defect

**Artifacts**: `models/tta-probe/lib_crop_fold{0..4}.npz`, `result_crop_fold{0..4}.json` (run
2026-08-18, never journalled until now). **Explainer**: `docs/localization_and_deformable.html`.
**Figures**: `/tmp/expl_fig/make_figs.py`.

### Method
`scripts/tta_probe.py:143 t_crop_h(frac)` keeps the central `frac` of the HEIGHT and resizes back
to 336. Cache is fixed at 130 mm / 336 px, so this **isolates FRAMING from RESOLUTION** — cropping
cached pixels and upsampling adds no detail, it only stops the model spending capacity outside the
crop. DINOv2-base, `k_eval=6`, 5 folds, scored leak-free per fold.

### Result — macro
| view | keeps | cuts/side | f0 | f1 | f2 | f3 | f4 | mean | sd | folds+ |
|---|---|---|---|---|---|---|---|---|---|---|
| croph90 | 116.8 mm | 6.6 mm | −0.0001 | −0.0005 | +0.0019 | +0.0022 | −0.0003 | **+0.0006** | 0.0013 | 2/5 |
| croph80 | 104.1 mm | 12.8 mm | +0.0010 | +0.0014 | +0.0006 | +0.0006 | −0.0017 | **+0.0004** | 0.0012 | 4/5 |
| croph70 | 90.9 mm | 19.3 mm | +0.0005 | −0.0003 | +0.0012 | −0.0011 | −0.0028 | **−0.0005** | 0.0015 | 2/5 |
| greedy* | – | – | +0.0026 | +0.0026 | +0.0036 | +0.0034 | +0.0016 | +0.0027 | 0.0008 | 5/5 |

\* selection-biased (views chosen on the fold they report on) and it is TTA variance reduction,
not framing. Not evidence about the crop.

### The macro null hides two real, opposite effects
| label | croph90 | croph80 | croph70 | reading |
|---|---|---|---|---|
| **Lateral OA** | +0.0017 (3/5) | +0.0030 (3/5) | **+0.0057 (5/5)** | monotone UP |
| Medial OA | −0.0005 | +0.0010 | +0.0015 (4/5) | monotone up, weak |
| **Baker's** | −0.0007 | −0.0017 | **−0.0085 (0/5)** | monotone DOWN |

Ten labels sit inside ±0.0015. Calibration: with 12 labels × 5 folds a 5/5 sign run arises ~0.75×
by chance, so the sign run alone is marginal — what lifts these two is **monotonicity across three
crop levels** (dose–response). Suggestive, not established.

### Why Baker's dies — MEASURED, not asserted
`t_crop_h` crops **rows identically on all six slots**, but rows mean superior–inferior on
sagittal/coronal (trims shaft) and **anterior–posterior on axial** (trims the popliteal fossa).
Bright-fluid mass (≥240/255, 5 cached slices) discarded by croph70, Baker's+ vs controls,
Mann–Whitney U two-sided:

| slot (plane) | Baker's + | Baker's − | Δ | p | n |
|---|---|---|---|---|---|
| SAG_FLUID_FS (Sagittal) | 10.98 ± 1.05 % | 14.49 ± 0.72 % | −3.50 pp | 1.6e-05 | 139/250 |
| COR_FLUID_FS (Coronal) | 11.98 ± 1.16 % | 15.38 ± 0.76 % | −3.40 pp | 2.0e-05 | 148/250 |
| **AX_FLUID_FS (Axial)** | **24.96 ± 1.76 %** | **14.50 ± 0.95 %** | **+10.46 pp** | **8.5e-07** | 150/250 |

The sign **flips between planes**. On axial the crop removes 1.7× more of the relevant signal from
Baker's-positive studies. Caveat: this shows the crop removes disproportionately more fluid signal;
it does not by itself prove that is why AUC fell. The falsifier is the plane-aware crop below.

### Conclusions
1. **A plane-agnostic row-crop is not a fair test of the framing hypothesis** — it conflates
   "remove shaft" (proposed) with "remove the popliteal fossa" (nobody proposed). Next: crop rows
   on sagittal/coronal only, leave axial intact. ~15 lines, ~1 GPU-h, no re-decode.
2. **Framing ≠ resolution and this probe can only see framing.** Token pitch is the real
   bottleneck: DINOv2/14 at 336 px over a 130 mm box = **5.42 mm per token**, and a 3 mm tear is
   7.75 px = **0.55 of one token**. `CROP_MM` 130→91 at fixed 336 px gives 3.79 mm/token at
   *identical* compute. Expected gain is the resolution component alone; nearest prior is
   224→336 (pitch ratio 1.5×, +0.002…+0.009) but that confounds pitch with token count.
3. **`CROP_MM` has still never been swept.** It is one float, already threaded through the cache
   key (`dicom_read.py:38`), `pipeline.py:140`, `cache_memmap.py:73`, `inference/package.py:233`.
   Cost of turning it is a 66.7 GB re-decode.
4. **Note for any localization work**: in-plane the model has NO localization mechanism at all —
   `RadioEncoder.forward` returns `out[0]` (summary) and drops the (N, 441, d) spatial map; the
   timm path returns the pooled vector. 441–576 spatial tokens are computed and discarded every
   forward pass. `TripletAttentionPool` attends over the **z** axis only, so the earlier
   "localization has no target" finding is about z and does not speak to (x, y).

---

## 2026-08-21 — 🔬 Representation forensics: DINOv2 vs C-RADIO, frozen vs fine-tuned

**Scripts**: `scripts/extract_repr.py`, `scripts/analyse_repr.py`, `scripts/build_repr_index.py`.
**Viewer**: http://localhost:8871/models/repr-compare/viewer.html
**Artifacts**: `models/repr-compare/{index,selection,disagreement,analysis.csv}` + 80 per-study
JSONs (52 MB). GPU: training paused at fold-2 epoch 28 (clean checkpoint), 6 min of extraction,
resumed. Nothing lost.

### Method
40 studies from folds 0/1 (the only folds where both families are final), stratified by who
wins: 12 `radio_wins`, 12 `dino_wins`, 6 `both_wrong`, 6 `agree_control`, 4 `both_right`.
Four model states: {DINOv2-base, C-RADIOv4-H} x {pretrained-frozen, fold-trained}. Both states
of a family are held in memory together so the per-position cosine is computed on
byte-identical pixels.

Maps per (study, slot, triplet): PCA-3 of final patch tokens, token L2 norm, **drift** =
1 - cos(frozen, trained), and Grad x activation attribution for each of the 12 labels.

Two deliberate depth choices, both load-bearing:
- Representation maps use the **final** patch tokens (after `encoder.norm`).
- Attribution uses the **input of the last block**. Gradient w.r.t. the final patch tokens is
  ~0 by construction — at layer L the summary token attends to layer L-1 patches, so layer-L
  patches do not feed the output. Attributing there renders every map black and reads as
  "the model looks nowhere".

**Validity check**: frozen blocks of the trained checkpoint are bit-identical to the pretrained
weights (`blocks.0/3/5` and `patch_embed` max|Δ| = 0.000e+00; `blocks.6/9/11` and `norm` moved,
max|Δ| 1.7e-02…3.4e-02). So drift is attributable to the 6 trained blocks + final norm, nothing else.

### Results (40 studies, both families)

**1. Fine-tuning moves the representation a long way — and RADIO's move is more structured.**

| family | trainable blocks | mean drift (1−cos) | within-map sd | across-position sd |
|---|---|---|---|---|
| DINOv2-base | 6/12 = **50%** | **0.5425** | 0.1141 | 0.0530 |
| C-RADIOv4-H | 6/32 = **19%** | 0.4250 | 0.1177 | **0.0840** |

DINO moves further overall (more trainable depth) but RADIO's change varies **1.6× more across
positions** — RADIO changes selectively, DINO changes globally.

**2. Attribution sits on the joint, not the shaft — drift does not.**
Fraction of map mass inside the central 50% of rows (uniform = 0.500):

| family | attribution | drift |
|---|---|---|
| DINOv2-base | **0.719** | 0.511 |
| C-RADIOv4-H | **0.667** | 0.516 |

Attribution is 1.34–1.44× enriched on the joint band; drift is indistinguishable from uniform.
⇒ **Independent confirmation of the croph null.** The model is not spending in-plane attention
on femoral/tibial shaft, so "capacity wasted on shaft" is not the lever — measured two ways now
(a 5-fold TTA crop probe and a gradient attribution map) that share no machinery.
Fine-tuning, meanwhile, recalibrates the whole field rather than re-focusing it.

**3. Same answers, different evidence.** Cross-family attribution correlation on a shared 24×24
grid: **r = 0.233 ± 0.057**. Per-study error correlation between the families is 0.810. So the
two backbones reach highly correlated conclusions from weakly correlated spatial evidence.

| group | n | attribution r | pred gap |
|---|---|---|---|
| agree_control | 6 | 0.289 | 0.065 |
| radio_wins | 12 | 0.242 | 0.142 |
| both_wrong | 6 | 0.258 | 0.121 |
| dino_wins | 12 | 0.207 | 0.107 |
| both_right | 4 | 0.165 | 0.045 |

**4. Spatial disagreement does not explain prediction disagreement.**
corr(attribution r, prediction gap) = **+0.128** — near zero, and if anything the wrong sign.
Where they look does not predict whether they answer differently; the divergence lives in the
readout, not in localisation.

### Consequences
- The **framing/shaft hypothesis is now doubly negative** in-plane. The open half of the crop
  question is purely **resolution** (token pitch 5.42 mm → ~3.8 mm via `CROP_MM` 130→91), which
  the croph probe structurally could not test.
- **r = 0.233 is a decorrelation argument for the blend**, and it is measured on evidence rather
  than on predictions. It also says the two families are not redundant encoders — which makes
  the LB result (5-system blend worst) about the offset-per-family rule, not about redundancy.
- Attribution is joint-concentrated in **both** families ⇒ spatial attention pooling (direction C
  in `docs/localization_and_deformable.html`) would be pooling over a field that is already
  concentrated. Lowers its expected upside; does not kill it, since pooling ≠ attribution.

---

## 2026-08-22 — C-RADIOv4-H 5-fold: CV 0.8528. DINOv3-base: 4/4 folds NEGATIVE

### C-RADIOv4-H ×5 — `models/v2radio-v4h`
| fold | DINOv2-small | RADIO | Δ | best epoch |
|---|---|---|---|---|
| 0 | 0.8475 | 0.8503 | +0.0028 | 18 |
| 1 | 0.8372 | 0.8446 | +0.0074 | 22 |
| 2 | 0.8658 | 0.8684 | +0.0026 | 19 |
| 3 | 0.8445 | 0.8455 | +0.0010 | 21 |
| 4 | 0.8502 | 0.8552 | +0.0050 | 18 |

**CV 0.8528 ± 0.0097, OOF-rank 0.8524** (raw 0.8471 — the 0.0053 gap is why rank-normalising
per fold before pooling is the standing rule), **hard 0.6717, typical 0.8678**, all 4407 studies.

Read it against the right control: the loop table's "DINO" column is DINOv2-**small** (0.8490).
Against DINOv2-**base** (CV 0.8534) RADIO is **level, not ahead** (−0.0006) — but its tail is
better (0.6717 vs 0.6695) and its family offset differs, which is what the submission tests.

### Submissions
| ref | config | local | LB | note |
|---|---|---|---|---|
| 55682799 | RADIO ×5 **fp32** | CV 0.8528 | **0.500** | TIMED OUT — benchmark placeholder survived |
| 55685363 | RADIO ×5 **fp16** | CV 0.8528 | pending | ~2.0 h projected |

### 🔴 Why the fp32 submission died, and the lesson
Projected at 8.0 h from the 3-study sample; the real run exceeded the 9 h cap and was killed,
leaving the constant-0.5 benchmark `write_benchmark_submission()` writes *before* inference.

**A single-chunk sample cannot measure per-chunk cost.** The sample runs ONE chunk of 3 studies;
the hidden test runs four chunks of 384. The pixel cache alone goes 0.0 GB → ~6.3 GB per chunk.
Inference scaling was verified linear (4.0 s/study/member at both 1 and 5 members) and that part
was right — the error was treating the sample's *fixed* costs as if they were the whole overhead.

### fp16 — GATED, not assumed
The fp32-only rule in `infer_v2` came from the **dual-stage EfficientNet** (500-700 non-finite
logits/epoch); that is a fact about one architecture, not about half precision. Measured on
fold 1's full 834-study holdout with the exact shipped weights:

| | macro AUC | ms/study | non-finite |
|---|---|---|---|
| fp32 | 0.84455 | 715 | 0 |
| fp16 | 0.84456 | 209 | 0 |

**ΔAUC +0.00001, per-label Spearman 0.999998, max |prob diff| 0.00101.** AUC is rank-based, so
Spearman is the number that matters. Measured 3.42× on RTX 5090; **5.0× on the T4** (0.80 vs
4.0 s/study/member) — Turing's fp16 tensor cores are a bigger relative win than Blackwell's.

**`cache_enabled=False` is mandatory.** autocast caches an fp16 shadow copy of every weight;
five resident ViT-H members are 12.2 GB of fp32 weights on a 14.56 GB T4, which fits until the
shadows land on top — it OOM'd on a THREE-study sample. Cost of disabling: ~36 s over the test set.

### Time guard added to `kaggle_v2`
Measures on the first REAL chunk, projects the rest, sheds lowest-holdout members if the budget
cannot hold. Per-member accumulation (<1 MB) means dropping a member is excluding it from the
mean — no re-decode, and every study stays scored by the SAME membership. NOT yet exercised: the
3-study sample is one chunk and the guard arms only at n_chunks > 1.

### Other infrastructure fixes
- **Alias stripping now works end to end**: `build_member` whitelists the missing
  `encoder.blocks.*`/`encoder.norm.*` keys (they are the same module objects, filled by identity),
  verified 0 tensors differing. 4.78 → 2.43 GB per member, 24 → 12.2 GB for five.
- **`make_submission_kit.py` never copied `src/dualstage`** — every v2/RADIO notebook imports it,
  so it had been hand-added to the uploaded dataset. That is exactly how a code fix fails to ship.
- **Fingerprint seed is a coupling**: the packager must use `manual_seed(1234)` to match
  `kaggle_v2._check_fingerprint`, or the check compares two different synthetic studies and
  reports a weight problem that does not exist.
- **`kaggle datasets status` "ready" reports the PREVIOUS version.** The only trustworthy check
  is downloading the changed file back and grepping it.

### DINOv3-base — `models/v3-dinobase-frozen6` (paused at fold 4 ep22)
Identical recipe to DINOv2-base, 42.52M vs 42.54M trainable — only pretraining and patch size
differ. 4 complete folds: **CV 0.8318 ± 0.0132, OOF-rank 0.8317, hard 0.6320**.

| fold | DINOv2-small | DINOv3 | Δ |
|---|---|---|---|
| 0 | 0.8475 | 0.8349 | −0.0126 |
| 1 | 0.8372 | 0.8158 | −0.0214 |
| 2 | 0.8658 | 0.8476 | −0.0182 |
| 3 | 0.8445 | 0.8290 | −0.0155 |

4/4 negative, spread −0.013…−0.021, outside the ~0.010 fold sd. ≈ −0.021 vs DINOv2-base.

**Diagnosis — same fit, worse transfer.** DINOv3 reaches train 0.9385 at best epoch against
DINOv2-base's 0.9386, and generalises 0.021 worse; largest train/holdout gap of any arm
(0.1067 vs 0.0747–0.0883). It is not underfitting, it is discarding pretrained structure.
(The gap is a diagnostic, NOT an objective — do not optimise it.)

**Two candidate causes, both untested, in `NEXT_STEPS_dinov3_lora.md`:**
1. **Capacity** — LoRA/DoRA built and verified (2.442M vs 42.52M trainable, exactly inert at
   init), never launched. Mechanism from *LoRA Learns Less and Forgets Less* (arXiv:2405.09673).
2. **Token pitch** — DINOv3 is patch-16: 441 tokens at 6.19 mm vs DINOv2's 576 at 5.42 mm, a 14%
   coarser grid than the control it loses to. At 384 px it matches exactly. Cheaper to test and
   supported by arXiv:2510.07191 ("Resolution scaling governs DINOv3 transfer performance").

---

## 2026-08-23 — LoRA/DoRA wired into the training entrypoint (code change, no scored result yet)

`src/dualstage/lora.py` existed and was unit-verified but had no way to be run. Now wired:

- `StudyNetV2.apply_lora_adapters(r, alpha, dropout, targets, use_rslora, use_dora)` — freezes
  the encoder outright, then wraps the target `nn.Linear` children. Raises if it wraps 0 layers,
  so a wrong `--lora-targets` fails loudly instead of training a frozen encoder to a null result.
- `StudyNetV2.param_groups(..., lora_lr_ratio)` — LoRA+ split, lr(B) = ratio · lr(A). B starts at
  zero while A is random, so a shared lr makes B the bottleneck (Hayou et al., ICML 2024).
- `scripts/train_v2_folds.py`: `--lora-r --lora-alpha --lora-dropout --lora-targets --lora-dora
  --lora-plain-scaling --lora-lr-ratio`. `--lora-r` + `--unfreeze-last` is a hard error — LoRA's
  premise is that no pretrained weight moves, so leaving blocks trainable defeats it.
- Recipe stored in `best.pt["lora"]` and in `scores_folds.json["variant"]`.
- `infer_v2.build_member` re-applies adapters (dropout → 0) before `load_state_dict`, so a LoRA
  member loads through the normal Kaggle path with no special case.

Verified on the real DINOv3-base encoder, CPU only (fold 4 of arm B held the GPU throughout):

| check | result |
|---|---|
| layers wrapped | 48 (`qkv`, `proj`, `fc1`, `fc2` × 12 blocks) |
| trainable | **2.442M / 88.08M = 2.77%** (vs 42.52M under `unfreeze-last 6`) |
| identity at init | `max|Δ| = 0.0` through the full encoder forward |
| grad flow, step 1 | A=0, B=48, m=48 — A's zero is B=0 at init, not detachment |
| grad flow, step 2 | **A=48, B=48, m=48** — A is live once B leaves zero |
| base weights with grad | **0** — the pretrained tensors really are frozen |
| save → rebuild → reload | 0 missing, 0 unexpected, `max|Δ| = 0.0` |
| LoRA+ groups | lr(A)=8.0e-06, lr(B)=1.28e-04 |

Not launched — nothing scored, no leaderboard row. **Open risk to settle first**: `--lr-encoder
8e-6` is inherited from the full-finetune recipe and is likely far too low for adapters (usual
range 1e-4…1e-3). First run is a plumbing test; sweep the adapter lr before reading any verdict.

---

## 2026-08-23 — fold-1 arm sweep: all three arms closed, none promoted

Three single-change arms on DINOv2-base, identical recipe otherwise, probed on fold 1 first.
Arm B was the only one to clear the fold-1 gate, so it went to 5 folds — and did not survive.

| arm | change | fold-1 Δ vs 0.8378 | multi-fold outcome |
|---|---|---:|---|
| A | slice-position embedding over relative depth (`--pos-k 8`) | +0.0032 | below the +0.004 gate, not promoted |
| B | cross-slot attention, 1 transformer layer over the 6 slot tokens | +0.0048 | **4-fold mean −0.0014 ± 0.0047, 1/4 positive** |
| C | `CROP_MM` 130→95 (token pitch 5.42→3.96 mm, real re-decode) | −0.0025 | worse than control |

Arm B per fold (control = `v2-dinobase-frozen6`): f0 0.8489 vs 0.8505 (−0.0016), f1 0.8426 vs
0.8378 (+0.0048), f2 0.8674 vs 0.8697 (−0.0023), f3 0.8481 vs 0.8546 (−0.0065). Fold 4 stopped
at ep12 by user decision once the 4-fold mean was unambiguously null — no arithmetic on fold 4
could lift the mean to the ~0.002 noise floor, let alone a submission gate. Artifacts for folds
0-3 are complete (`best.pt`, `preds_val.csv`, curves); fold 4 is partial and must not be pooled.

**The transferable lesson, now with three independent confirmations: a fold-1 gain does not
survive.** TTA read +0.0057 on fold 1 against a 5-fold mean of +0.0041; arm B read +0.0048 on
fold 1 against a 4-fold mean of −0.0014. Fold 1 is systematically the most optimistic fold in
this split. Future fold-1 probes should be discounted ~40% before spending 5-fold compute, and a
fold-1-only margin under ~+0.008 is not worth promoting.

Cross-slot attention as a *mechanism* is not disproven — one transformer layer at d_model over 6
slot tokens is the cheapest possible version of it, trained inside the existing recipe with no
lr or warmup of its own. What is measured is that this formulation adds nothing. Untried
variants: attention before pooling rather than after, slot-conditioned cross-attention into the
triplet tokens, or a deeper stack with its own learning-rate group.

---

## 2026-08-23 — Per-label slot-drop ablation: evidence routing has a target (DIAGNOSTIC, 2 folds)

`scripts/slot_drop_perlabel.py`. Inference only on `v2-dinobase-frozen6` fold 1 and fold 2 —
no training. Each of the 6 slots is removed by clearing the presence mask (exactly how a
genuinely absent series is represented), and per-label AUC is recorded. Baseline reproduced the
run's recorded holdout exactly (0.8378 fold 1, 0.8697 fold 2), verifying the eval path.

**Motivation.** All 12 labels are read off ONE pooled vector with ONE attention distribution.
Measured consequence: prediction correlation exceeds label correlation on **66/66 pairs**
(mean 0.449 vs 0.148); effective rank 5.57 vs 10.39 for the labels. The question this ablation
answers is whether the 12 labels want *different* evidence, or the same evidence.

**Answer: different, decisively.** The macro number hides an enormous per-label range.

| slot | macro (f1/f2) | per-label range (f1) | carries |
|---|---|---|---|
| AX_FLUID_FS | −0.0175 / −0.0184 | **−0.0724 … −0.0002** | Baker's, Effusion, Synovitis, PF OA |
| COR_FLUID_FS | −0.0124 / −0.0162 | −0.0363 … **+0.0080** | Contusion, Lat Meniscus, MCL, ACL |
| SAG_FLUID_FS | −0.0058 / −0.0034 | −0.0339 … +0.0048 | Fracture, Baker's, Med Meniscus |
| SAG_FLUID_NOFS | −0.0032 / −0.0004 | −0.0101 … +0.0130 | Medial/Lateral OA |
| COR_T1 | −0.0039 / −0.0040 | −0.0128 … +0.0050 | Lateral OA, Medial OA |
| SAG_T1 | −0.0033 / −0.0041 | −0.0097 … +0.0074 | (weakest overall) |

Dropping AX_FLUID_FS costs Baker's 0.0724 and Lateral Meniscus 0.0002 — the same slot, a 360×
spread, entirely invisible in the −0.0175 macro.

**Three significant POSITIVE deltas — deleting a slot IMPROVES the label:**
Fracture +0.0130 (drop SAG_FLUID_NOFS), Baker's +0.0080 (drop COR_FLUID_FS), Effusion +0.0050
(drop COR_T1). This is direct evidence that the shared pool forces unwanted evidence into
labels, which is the mechanism behind the correlation collapse.

**Replication (fold 1 vs fold 2):** argmax slot agrees on **8/12** labels; cell-level
correlation across all 72 cells **0.756**; per-label vector correlation mean 0.631. The four
disagreements (Medial Meniscus, Medial OA, Lateral OA, Fracture) are all labels whose top-two
slots sit within ~0.005 of each other. Baker's/AX_FLUID_FS replicates at −0.0724 / −0.0827.

**The map matches clinical convention** (MOAKS/WORMS assign a preferred sequence per feature):
coronal fluid-sensitive → meniscus/collaterals; axial fluid-sensitive fat-sat → effusion,
Baker's cyst, synovitis; non-fat-sat T1 → osteoarthritis. The model has learned the correct
anatomy↔sequence associations and the shared pool is diluting them.

**VERDICT: per-label evidence routing (label-query head) is promoted.** It has a measured
target, replicated on an independent fold, with a mechanism and a clinical prior behind it.

### Method note that changed the answer
The first significance test treated the baseline and dropped AUCs as independent
(1.96·√2·bootstrap sd) and found **1/72** cells significant. That is the wrong test: both AUCs
come from the same model on the same studies and differ only by one masked slot, so they are
strongly correlated and the variance of their difference is far smaller. Re-running with the
predictions persisted (`slot_drop_preds_fold*.npz`) allowed a **paired** bootstrap over
studies: **29/72** cells significant. A test that looks conservative can simply be wrong.

### Incidental finding: the derived labels are SOFT, not binary
`load_targets` returns 7 distinct values (0, 0.08, 0.28, 0.68, 0.82, 0.94, 1.0); **98.7% of
label cells are non-binary**. Training uses the soft target directly (`Y[sel]`); scoring
binarises at 0.5 (`train_v2_folds.py:184`). Deriver uncertainty is therefore already encoded
twice — as a soft target AND as a per-cell weight `w = 0.25 + 0.75·conf`. This tempers the
confident-learning direction below.

## 2026-08-23 — Confident learning over derived labels (INCONCLUSIVE, not promoted)

`scripts/confident_learning.py`, per-label binary confident joint (Northcutt et al.,
arXiv:1911.00068) with per-FOLD thresholds (each fold model has its own score scale). Writes
`cache/label_suspicion_v1.csv` — a per-cell suspicion score. **No label is rewritten**: flipping
a target would break comparability with every CV number on the leaderboard.

Flags ~8.5% of cells at |susp| > 0.3, dominated by candidate false positives.

**The validation check is ambiguous.** Naively, flagged cells had *higher* deriver confidence
(+0.19) — but that is the same confound caught earlier: high confidence selects for positives,
and the flags concentrate on positive cells. Stratified by label value, flagged cells have
*lower* confidence (−0.063 on negatives, −0.029 on positives), i.e. weak agreement — but it is
inconsistent across labels (Medial OA −0.36, yet ACL +0.17, MCL +0.14, Synovitis +0.14).

Given (a) the weak and heterogeneous agreement and (b) the incidental finding that deriver
uncertainty is *already* encoded twice in the loss, this does not yet justify a retrain. Not
killed — the artifact is written and it can be revisited as a weighting experiment. The honest
limit: our CV scores agreement with the derived labels, so genuinely cleaning them should move
LB more than CV, and may make CV look worse.

---

## 2026-08-23 — Session arm sweep: six arms, no multi-fold gain

All arms DINOv2-base, identical recipe except the one change, judged best-vs-best against
`v2-dinobase-frozen6` per fold.

| arm | change | fold 1 | multi-fold mean | folds | verdict |
|---|---|---:|---:|---:|---|
| A `v2base-posk8` | slice-position embedding over relative depth (`--pos-k 8`) | +0.0032 | – | 1 | below gate, not promoted |
| B `v2base-slotattn1` | cross-slot attention, 1 transformer layer over 6 slot tokens | +0.0048 | **−0.0014** | 4 | null |
| C `v2base-crop95` | `CROP_MM` 130→95 (token pitch 5.42→3.96 mm) | −0.0025 | – | 1 | worse |
| `v2base-mirror05` | mirror to opposite knee + swap medial/lateral labels, p=0.5 | +0.0056 | **+0.0018** | 3 | null |
| `v2base-labelq4` | 12 label queries cross-attending the 6 slot tokens, 4 heads | +0.0055 | **−0.0002** | 3 | null |

`labelq4` per fold: f0 0.8479 vs 0.8505 (−0.0026), f1 0.8433 vs 0.8378 (+0.0055),
f2 0.8661 vs 0.8697 (−0.0036). 1/3 folds positive.

### The load-bearing negative result
`labelq4` had by far the strongest prior of any arm — the per-label slot-drop ablation showed
29/72 significant slot×label cells, argmax slot agreeing 8/12 across two folds, and three labels
that get measurably BETTER when a slot is deleted. Per-label evidence routing was not a guess;
it was built on replicated evidence, and it still produced nothing.

Most likely reason: by the time the label queries see the slot tokens, each slot is already ONE
vector pooled over all its triplets by the gated attention. The per-series information the
ablation detected is present in the *input*, but the routing decision is being made after the
compression that destroys it. Real per-label routing has to act BEFORE within-slot pooling — at
triplet or spatial-token granularity, which is the CoPAS design (Nat Comms 2024, +0.031 over
late fusion on 12 knee findings) and a genuine rebuild, not a head swap.

### Process finding: fold 1 is a biased screen, and it cost us
Every arm was positive on fold 1 and ~zero elsewhere. Five arms were promoted to multi-fold on a
fold-1 pass and five came back null. Fold-1 margins seen: +0.0032, +0.0048, +0.0056, +0.0055 —
all in the same narrow band, none predictive. **Stop screening on fold 1.** Screen on fold 0 or
2, or run two folds from the start and accept the 2× cost; a fold-1 pass carries almost no
information about the mean.

Second, smaller note: per-epoch diffs on a single fold swing ±0.012 epoch to epoch, which is
wider than the effects being chased. Only best-vs-best at the peak counts; mid-curve "leads" led
me to over-read labelq4 twice and to call fold 2 negative prematurely.

### What is NOT concluded
No claim that the task is capped. Six arms failed; all six were incremental modifications to the
pooling/head or to augmentation. The formulation levers with external quantified evidence
(wider field of view, contrastive text pretraining, pre-pooling routing) are untested here.

---

## 2026-08-23 — flatpool: the gated attention pool over triplets is not earning its place (5 folds)

`--flat-pool 1` replaces `TripletAttentionPool` with a parameter-free mean over triplets,
disabling 197K parameters. Screened on folds 0 and 2 (NOT fold 1 — see the process note below).

| fold | control | flatpool | Δ |
|---|---:|---:|---:|
| 0 | 0.8505 | 0.8542 | +0.0037 |
| 1 | 0.8378 | 0.8439 | +0.0061 |
| 2 | 0.8697 | 0.8699 | +0.0002 |
| 3 | 0.8546 | 0.8482 | −0.0064 |
| 4 | 0.8542 | 0.8563 | +0.0021 |

**CV 0.8545 ± 0.0099 vs control 0.8534 ± 0.0102. Δ mean +0.0011 ± 0.0047, 4/5 folds positive.**

**Verdict: the accuracy delta is at the noise floor and is NOT a gain.** But the change is
free in the other direction — it removes 197K parameters and a little inference time at
equal-or-better accuracy, which matters for the efficiency track. On that basis flatpool is
the better model of the two, not because it scores higher.

**Why this was worth testing.** Our own attention inspection (`models/attention-inspect/`)
found the two most CONCENTRATED slots are the LEAST study-specific — a fixed "take the last
triplet" habit — and they are the slots that cost least to drop. Two RSNA solutions agree:
Abdominal Trauma 1st place reduces 32 slice-triplets to study level with plain max, and 14th
place measured flat pooling BEATING a bi-LSTM. The mechanism, if the small positive is real:
attention concentrating on one triplet discards the others, and when the concentration is not
informative a plain mean simply uses more evidence.

**Consequence for the other arms.** Five arms this session modified or sat downstream of this
pool (cross-slot attention over its output, label queries consuming its output, a position
embedding inside it). If the pool contributes ~nothing, those arms were tuning an inert
component — which explains six uniform nulls better than six independent coincidences.

### Process note — fold 1 is a biased screen and it cost five runs
Every arm was positive on fold 1 and ~zero elsewhere; fold-1 margins ran +0.0032/+0.0048/
+0.0056/+0.0055 and none predicted the mean. flatpool was therefore screened on folds 0 and 2.
Also: per-epoch diffs on one fold swing ±0.012, wider than the effects being chased — only
best-vs-best at the peak counts. I misread mid-curve leads twice before adopting that rule.


---

## 2026-09-07/08 — DPT as a neck on DINOv2: **negative**, with the mechanism measured

**Question.** The v2 model keeps only DINOv2's final-layer CLS token — all 576 patch tokens and
every intermediate layer are discarded (`v2model.py:229`). Does a DPT (Ranftl et al., ICCV 2021)
Reassemble+Fusion neck over those discarded tokens add anything?

**Code.** `src/dualstage/dpt.py` (new), `v2model.py` + `train_v2_folds.py` (flags),
`scripts/dpt_arms.py` / `dpt_gate.py` / `dpt_screen.py` / `dpt_tap_ablation.py` /
`dpt_twophase.py`. Label set `report_labels_v2.csv`, folds `cache/folds_k5_reporthash.csv`,
seeds 2026/2027, all arms gated side-branches starting at gate 0 (bitwise-equivalent to the
control at init, verified to 1 float32 ULP).

### Screen — fold 0, 2 seeds, paired against a RE-RUN control (control 0.8481)

| arm | mean | delta | hard | delta hard |
|---|---|---|---|---|
| a0-spatial-attn (final-layer patch tokens, no decoder) | 0.8488 | +0.0008 | 0.6823 | +0.0091 |
| a1-multicls (intermediate CLS concat, no decoder) | 0.8494 | +0.0013 | 0.6919 | +0.0186 |
| a2-posk (relative-depth table on the triplet pool) | — | -0.0023 (s1) | 0.6726 | -0.0006 |
| **m1-attn (full DPT decoder)** | 0.8488 | **+0.0007** | 0.6862 | +0.0130 |

Nothing near the +0.003 bar. Control reproduced the reference to **-0.0017** at the identical
peak epoch, so the baseline was intact and the deltas are trustworthy.

### Why: the branch gate is driven to zero, and it is a COLD-START artefact

`f = f + dpt_gate * branch_proj(decoder_out)`, one learnable scalar.

| decoder at init | scalar outcome |
|---|---|
| random (m1-attn x2 seeds, 60 ep) | ~0.001 throughout |
| random, forced to 0.1 on live taps 9-12 | 0.100 -> 0.017 -> 0.005 -> **0.002** in 3 epochs |
| **pre-trained** (two-phase, 3 runs) | **held at 0.57-0.82** |

So the nulls were NOT redundancy-by-construction — a randomly initialised branch gets muted
before it can become useful. Train it alone first and the optimiser keeps it.

### Phase A — the DPT decoder ALONE equals the baseline

With `--cls-off 1` (CLS contribution zeroed) the decoder reached **0.8473** on fold 0, versus the
control's 0.8473 / 0.8488. **Patch tokens through a DPT neck are a complete SUBSTITUTE for the
CLS readout, not an addition to it.** That is the campaign's central finding and it explains
every null: both paths read the same information out of the same encoder.

### Phase B — fusing a trained decoder, and the control that killed it

| run | fold-0 best | vs base control |
|---|---|---|
| base control | 0.8488 | — |
| phase B, trained DPT + CLS | 0.8514 | +0.0026 |
| **phase B, NO DPT (same 2nd phase)** | **0.8528** | **+0.0040** |

The +0.0026 was the *second fine-tuning phase*, not the decoder. Its own control scored higher on
overall, hard AND typical. DPT's measured contribution: **-0.0014**.

### The second-phase fine-tune itself — 5 folds, genuine OOF: also null

`models/v2dinobase-phase2-cosine/` — reload each fold's `v2-dinobase-frozen6` checkpoint, train
again with a decay-only cosine schedule at `lr_new 3e-4`.

| | baseline | phase-2 | delta |
|---|---|---|---|
| CV | 0.8534 +- 0.0102 | **0.8526 +- 0.0084** | -0.0008 |
| OOF (4407) | 0.8532 | **0.8523** | **-0.0009** |
| hard (441) | 0.6760 | **0.6813** | +0.0053 |
| typical | 0.8684 | 0.8689 | +0.0005 |

Both OOFs recomputed with identical rank-normalisation. NOTE the baseline hard recomputes to
**0.6760**, not the 0.6695 in CLAUDE.md — that older figure used a different method and quoting
it would have inflated the tail delta to +0.0118.

**The per-fold deltas are perfectly monotone in starting-checkpoint quality:**

| fold | start | after | delta |
|---|---|---|---|
| 1 | 0.8378 | 0.8398 | **+0.0020** |
| 0 | 0.8505 | 0.8516 | +0.0011 |
| 4 | 0.8542 | 0.8535 | -0.0007 |
| 3 | 0.8546 | 0.8518 | -0.0028 |
| 2 | **0.8697** | 0.8663 | **-0.0034** |

It rescues under-trained checkpoints and damages well-trained ones. Not a technique — a
diagnostic that some fold models are slightly under-trained.

**A two-seed single-fold screen with BOTH seeds agreeing (+0.0040, +0.0044) gave the wrong sign.**
Fold 0 simply had the most room. This is the clearest justification yet for the full-OOF rule.

### Tap ablation is a ~1-minute predictor of a ~6-hour result

Post-hoc zeroing of one pyramid level on the branch-alone checkpoint
(`scripts/dpt_tap_ablation.py`, no retraining):

| arm | tap6 | tap8 | tap10 | tap12 |
|---|---|---|---|---|
| m1-attn | -0.0003 | +0.0004 | -0.0042 | **-0.0273** |
| m1-lse | -0.0018 | -0.0022 | -0.0030 | **-0.0129** |
| m1-mean | -0.0002 | -0.0000 | -0.0067 | **-0.0084** |

3/3 arms: only the deepest tap matters; multi-layer fusion — DPT's whole premise — was never
used. From this alone, the prediction "the decoder arms will land near a0 (+0.0008)" was recorded
BEFORE they ran. m1-attn came in at **+0.0007**. Run this before any future dense-neck idea.

### Three learning-rate failures, all ours — twice nearly recorded as a negative about the idea

1. `lr_new 1e-3` collapsed phase A at exactly the OneCycle peak (881 steps/ep x 60 ep x
   pct_start 0.15 = **epoch 9.0**): loss 0.4607 -> 0.4843, train 0.7916 -> 0.5922, held-out
   0.7552 -> **0.5904**, all worsening together. At 3e-4 the same run reached **0.8473**.
2. **OneCycle is the wrong SHAPE for `--init-from`** — it ramps UP from a converged checkpoint.
   Phase B degraded at both 1e-3 and 3e-4; epoch 1 stayed the best epoch in both.
   Added `--lr-schedule {onecycle,cosine,flat}`.
3. Cosine still starts at full LR (OneCycle divides by 25 at step 0). Both point at the same
   number: the LR that preserves a converged checkpoint here is **~1e-5**, not 3e-4.

**Rule:** `lr_new 1e-3` is calibrated for small new heads. It is wrong for a load-bearing
multi-million-parameter decoder and for fine-tuning any converged checkpoint.
Evidence kept: `models/dpt-twophase/*-COLLAPSED/`, `*-DEGRADED/`.

### Four harness bugs found and fixed

1. Tap ablation measured nothing — retraining in the stage-2 config where train AUC is pinned at
   1.0000; first two runs returned delta 0.0000 and the other 38 would have too (~2.8 h for forty
   zeros). Replaced with post-hoc zeroing.
2. **Hard cohort silently empty** — `cache/hard_cohort_ids.json` is a DICT with an `"ids"` key;
   `set(json.load(...))` yielded the four KEY names, `.isin()` matched nothing, and the hard
   column would have been blank for all 14 runs with no error.
3. Curve files concatenate (APPEND mode), mixing epochs across runs — `_last_run()` now splits on
   the final `epoch == 1`.
4. Resume detection keyed on `preds_val.csv`, which is rewritten on every new best, so a run
   killed at epoch 2 looked complete. Now keys on `scores_folds.json`.
5. **`--init-from` needed per-fold substitution.** One checkpoint across folds leaks: the fold-k
   model trained on every other fold. Added `{fold}` templating before the 5-fold run.

### What is NOT concluded

DPT is not "impossible here". What is measured is that a DPT neck over DINOv2 patch tokens
**re-encodes what the CLS token already carries** on this task and this backbone. Untested
reformulations: taps on the FROZEN early blocks (0/2/4, where SSL features are untouched by
fine-tuning); per-label spatial queries (`m1-labelq`, built and gate-cleared, never run);
the M2/M3 arms (masked reconstruction, axial/through-plane); and `a1-multicls`'s unexplained
hard-cohort gain (+0.0186, both seeds), for which the shuffled-tap control was never run.

---

## Window-MIL: patch-level prediction with hierarchical top-k / max aggregation — 2026-09-08/09

**Why.** The DPT campaign closed negative with the mechanism measured: a DPT neck over DINOv2
patch tokens *re-encodes what the CLS token already carries* (decoder alone 0.8473 ≈ baseline with
CLS off; against its own control −0.0014). The obvious question left open was whether the failure
was the decoder or the **pooling**. Every DPT arm pooled FEATURES and predicted once —
`head(pool(x))`. This inverts it: predict at every patch, then pool PREDICTIONS — `pool(head(x))`.

**The reason that is not the same experiment twice, stated before running.** For a linear head and
a mean (or attention-weighted) pool the two are *algebraically identical*: `mean(W·xᵢ) == W·mean(xᵢ)`.
That is exactly why `a0-spatial-attn` — attention over patch features, linear head — measured
+0.0008. It was prediction-pooling in disguise. Measured on random tensors: feature-mean vs
prediction-mean differ by **0.0004**; prediction-mean vs **top-k** differ by **0.2185**. The
equivalence breaks only for a non-linear aggregator, so the hypothesis under test is the
aggregator, not the head:

> "this study has a finding if ANY window of ANY series shows one"

Standard Multiple Instance Learning — one bag label, an unknown small positive set — as used for
whole-slide pathology. Level 1 = **top-32 mean of per-window probabilities** over ~2,300 windows
per series (all patches × all triplets); level 2 = **max over present series**. The window head
REPLACES the CLS path (`TripletAttentionPool` is gone), because every gated side-branch in the DPT
campaign was driven to ~0.001 — a branch that *can* be ignored will be.

Config: `--window-mil 1 --window-head {linear,per_series,mlp} --window-topk 32`, DINOv2-base
`vit_base_patch14_dinov2.lvd142m`, `unfreeze_last 6`, `lr_encoder 8e-6`, `lr_new 1e-3`,
`k_train 4 / k_eval 6`, `batch 4`, `epochs 60`, `patience 10`, seed 2026, label set
`report_labels_v2.csv`, folds `cache/folds_k5_reporthash.csv`. Code: `src/dualstage/window_mil.py`.

**Screen on folds 0 AND 2, not the usual fold-0 screen.** The phase-2 fine-tune scored +0.0042 on a
fold-0 2-seed screen *with both seeds agreeing* and −0.0009 on the 5-fold OOF; it died on fold 2,
the fold with the strongest baseline. A fold-0-only screen cannot see that failure mode.

| variant | head params | fold 0 (base 0.8505) | fold 2 (base 0.8697) | mean | sd | wall |
|---|---|---|---|---|---|---|
| wmil-linear | 3.1K | 0.8584 @ep17 (+0.0079) | 0.8745 @ep18 (+0.0048) | 0.8664 | 0.0081 | 3.00 h |
| wmil-per_series | 6.2K | 0.8582 @ep25 (+0.0077) | 0.8707 @ep23 (+0.0010) | 0.8644 | 0.0062 | 3.62 h |
| **wmil-mlp** | 68.9K | **0.8649** @ep33 (+0.0144) | **0.8747** @ep17 (+0.0050) | **0.8698** | **0.0049** | 3.57 h |

All three clear the +0.003 promotion bar on **both** folds — the first thing in either campaign to
do so. `mlp` promoted to 5 folds (folds 1/3/4 launched 2026-09-09 04:55).

**RESULT: the aggregator carries it, the head does not.** 3.1K → 6.2K → 68.9K head parameters give
+0.0064 / +0.0044 / +0.0097 — a 22× capacity range moving the result by less than the fold-to-fold
sd. Two structurally different heads agree to **0.0002 on fold 0** (0.8584 / 0.8582). What all three
share is the non-linear top-32→max aggregation.

`mlp`'s edge is **tail stability, measured at matched training AUC** rather than a higher peak.
Fold 2 at train ≈0.947: per_series 0.8692, mlp 0.8729. Fold 0 at train ≈0.951–0.957: linear 0.8679,
mlp 0.8725. Consistently +0.004–0.005 at equal fit, on both folds. Its headline +0.0144 on fold 0
overstates it — ep33 was the top of a flat shelf (ep21–32 held 0.854–0.861 while train climbed
0.947→0.968), so the shelf-level advantage is nearer +0.011.

`per_series` is the cautionary case and the reason the 2-fold screen was worth the extra compute:
it matched `linear` to 0.0002 on fold 0 and delivered **+0.0010** on fold 2. It also plateaued
twice mid-run (ep8–10 flat at 0.836, ep17–22 flat at 0.865) and broke out of both — a run that
looks converged here is not necessarily converged.

### Uncertainty weighting of windows — all three schemes NEGATIVE

Post-hoc on the `wmil-linear` fold-0 checkpoint, inference only, `outputs/wmil_probe.log`. Plain
top-32 reproduces the checkpoint to 0.8584/0.8584, verifying the eval path.

| scheme | AUC | Δ |
|---|---|---|
| plain top-32, canonical view | 0.8584 | — |
| **ordinary TTA, mean of 8 slice-jittered views** | **0.8624** | **+0.0041** |
| MC-dropout precision weighting, w = 1/σ², 8 passes | 0.8535 | −0.0048 |
| jitter precision weighting, w = 1/σ², 8 views | 0.8433 | −0.0150 |
| ↳ **shuffled-σ control** | 0.8458 | −0.0126 |

**The shuffled control kills the mechanism, not the signal.** Permuting σ randomly across windows
scores **better** than the real σ (0.8458 vs 0.8433): real per-window uncertainty is *worse than
random* at deciding which windows to trust. Mechanism — mean jitter σ is **0.0043**, so `1/σ²`
hands nearly all mass to windows whose variance is ≈0, and a window that does not move under input
perturbation is typically a saturated background patch. The scheme systematically upweights the
least informative windows; shuffling breaks that coupling, which is why it *helps*. Per-slot σ is
sensibly ordered (COR_FLUID_FS least stable 0.0685, SAG_FLUID_NOFS most stable 0.0449), so the
information exists — `1/σ²` is the wrong way to spend it. Untried: rank-based or
softmax(−σ/τ) weighting with bounded dynamic range; σ as an *input feature* to the aggregator
rather than a fixed weight; weighting at the SERIES level (6 values) instead of the window level
(~2,300), where the estimate is far less noisy.

**Ordinary TTA over the same 8 forward passes is the one positive**, +0.0041 — and TTA is the
mechanism that has transferred ~1:1 to LB before (+0.0027 local → +0.002 LB), unlike
model-diversity averaging which delivered ≤0 three times.

### Where the top-32 windows land (`NEXT_STEPS_windowmil.md` §6 artefact check)

Central 12×12 holds **46.8%** of picks vs 25% uniform (1.87×) — the model looks at the joint.
Per-slot share tracks the earlier slot-drop ablation almost rank-for-rank: AX_FLUID_FS 21.6%
(costliest to drop, −0.0266) → SAG_T1 9.1% (cheapest, −0.0011).

**One anomaly, worth a follow-up.** The (0,0) corner takes **8.85% of all top-32 picks, 52×
uniform**; row 0 is 3.04× and col 0 2.95× while row/col 23 are ≈0. The full outer ring is only
1.07×, which is why a ring-wide test misses it entirely — the two probes printed 17.1% and 26.3%
for "the ring" and the 9.2% difference *is* the corners. Its high-σ fraction is **0.40 vs 0.56 in
the central 12×12**, i.e. the corner is MORE stable than the joint region: the signature of a
saturated padding/normalisation response, not anatomy. ~9% of the window budget is spent on a cell
that cannot contain a knee. Untested one-flag fix: exclude the border ring from the top-k
candidate set.

### Harness note

`train_v2_folds.py` has **no per-fold resume** — it trains whatever is in `--folds` and then
rewrites `oof.csv` and `scores_folds.json` from only those folds. Extending `models/wmil-mlp/`
(folds 0,2) in place would have silently overwritten the completed 2-fold record; re-running all
five would have discarded 3.5 h. Folds 1/3/4 therefore went to `models/wmil-mlp-f134/` with
byte-identical flags, and `scripts/wmil_merge_folds.py` stitches them back into one run dir
(raw `oof.csv` + `scores_folds.json`) for the existing `scripts/register_folds.py` to score and
register. The merge script refuses to combine folds whose `variant` blocks differ and rejects any
study appearing in two holdouts. It deliberately computes no metrics — a first draft that
duplicated `register_folds.py`'s scoring and cohort logic was deleted rather than left to drift.

### ✅ TTA on the window-MIL 5-fold models — POSITIVE, 5/5 folds

`scripts/wmil_tta_eval.py`, post-hoc on the saved val-optimal checkpoints, no retraining.
Policy is the project's existing `infer_v2.TTA_VIEWS` — [(k_eval=10, none), (k_eval=6, 5%
shift)], probabilities averaged — the pair that scored +0.0041 / 5-5 folds over 19 tricks tested
on the CLS-readout family and transferred to LB near 1:1.

| fold | no TTA | TTA | Δ |
|---|---|---|---|
| 0 | 0.8649 | 0.8694 | +0.0044 |
| 1 | 0.8485 | 0.8547 | +0.0062 |
| 2 | 0.8747 | 0.8799 | +0.0052 |
| 3 | 0.8587 | 0.8664 | +0.0077 |
| 4 | 0.8630 | 0.8693 | +0.0062 |
| **CV** | **0.8620** | **0.8679** | **+0.0059** |

OOF(rank) 0.8617 → **0.8677**; hard 0.7027 → **0.7121**; typical 0.8720 → **0.8810**.
Against the control that is **+0.0145 CV / +0.0426 hard**.

**Why this was re-measured rather than assumed.** The +0.0041 figure belongs to a mean-pooled
CLS readout. Window-MIL aggregates by top-k over window probabilities and then a MAX over
series — order statistics, not an average — so a policy that helps a mean need not help a max.
It does, and by MORE (+0.0059 vs +0.0041).

**Eval-path verification is asserted, not eyeballed.** The no-TTA column must reproduce each
fold's recorded `best_holdout` to within 1e-4 or the script raises: a TTA delta measured on top
of a drifted eval path is meaningless. All five reproduce exactly. Running the whole evaluation
twice also produced bit-identical numbers, so the eval path is deterministic even though
training is not (see the reproducibility note below).

**A confound worth recording, specific to top-k.** View 1 runs `k_eval=10`, giving 10x576=5760
candidate windows per series against view 2's 6x576=3456, while `window_topk` stays 32. The
effective quantile therefore differs between the two views — top 0.56% vs top 0.93%. For a
mean-pooled readout the two views differ only in sampling; for a top-k readout they also differ
in selectivity. The policy still wins 5/5, but this makes the planned k-sweep a question about
TTA as well: a k proportional to the candidate count (top-1%) would remove the mismatch and may
beat a fixed 32.

Cost: ~2.7x inference time (66 s -> 176 s per fold). The efficiency track prices the whole
notebook wall-clock at +0.001 AUC ~ 72 s.

### ✅ FULL 5-FOLD OOF — `mlp` head (registered: `models/wmil-mlp-cv5/`)

All 4407 studies, 5 folds, seed 2026. Control `v2-dinobase-frozen6` — same backbone, recipe,
label set, folds; window-MIL replaces the CLS readout. Flag blocks verified identical between
the fold-0/2 screen dir and the fold-4 dir.

| | control | wmil-mlp | Δ |
|---|---|---|---|
| CV | 0.8534 ± 0.0102 | **0.8620 ± 0.0085** | **+0.0086** |
| OOF (rank-pooled) | 0.8532 | **0.8617** | +0.0085 |
| **hard (441)** | 0.6695 | **0.7027** | **+0.0332** |
| typical (3966) | 0.8618 | **0.8720** | +0.0102 |

Per-fold: 0.8649/0.8485/0.8747/0.8587/0.8630 (best epochs 33/25/17/31/24) vs control
0.8505/0.8378/0.8697/0.8546/0.8542. **5/5 positive**, spread tightens 0.0102 → 0.0085.
**Hard-cohort gain is 3.9× the average gain.**

Per-label deltas are ordered against the control's own weakness: PF OA +0.0297 (control's worst
label at 0.8014), Lateral Meniscus +0.0294, Baker's +0.0208, Lateral OA +0.0161 … and the only
two regressions are the control's two strongest labels, Medial Meniscus −0.0043 (0.8971) and ACL
−0.0029 (0.8393), both under 0.005. That is what the MIL hypothesis predicts: pooling predictions
with top-k → max helps most where the finding is focal and a global readout dilutes it, and
costs a little where the global readout was already near-saturated.

**Reproducibility measured, and it bounds what a single fold can claim.** Fold 4 was trained
twice — same seed, same flags, same data (an interrupted run and this one). The curves diverged
by up to 0.018 at matched epoch, mean absolute 0.0044, with excursions that mostly self-corrected
within 1–2 epochs. Sources: cuDNN autotuning selecting different algorithms under a different
allocator state (30.7 GB cached vs 27.7 GB), non-deterministic scatter-adds in the backward pass,
and the fp16 gradient guard skipping different steps. Consequences: (1) single-fold deltas of
+0.004–0.005 (folds 2 and 3) are within run noise and NOT individually resolved — only the 5-fold
mean is; (2) the interrupted run's 0.8637 @ep16 was a favourable draw, 0.006–0.014 above this
run at matched epochs, so excluding it was right on the number as well as on the rule;
(3) val-optimal selection over ~30 noisy epochs inflates absolute levels by roughly the
per-epoch noise — applied identically to control and variant, so comparisons stay fair.

### 4-fold intermediate result (superseded by the above; kept for audit: `models/wmil-mlp-cv4/`)

Folds 1/3/4 were trained separately from the 0/2 screen because `train_v2_folds.py` has no
per-fold resume (see the harness note above). Fold 4 was killed mid-training at the user's
request and is excluded; it is being retrained.

| fold | control `v2-dinobase-frozen6` | wmil-mlp | Δ | best epoch |
|---|---|---|---|---|
| 0 | 0.8505 | **0.8649** | +0.0144 | 33 |
| 1 | 0.8378 | **0.8485** | +0.0107 | 25 |
| 2 | 0.8697 | **0.8747** | +0.0050 | 17 |
| 3 | 0.8546 | **0.8587** | +0.0041 | 31 |
| **CV** | **0.8531 ± 0.0114** | **0.8617 ± 0.0095** | **+0.0086** | |

Cohorts, both restricted to the same 3537 studies (folds 0–3) so the comparison is like-for-like
— the control's registered `scores.json` figures (hard 0.6695, typical 0.8618, OOF 0.8532) are
5-fold and must NOT be compared against a 4-fold number:

| | control | wmil-mlp | Δ |
|---|---|---|---|
| OOF (rank-pooled) | 0.8531 | **0.8615** | +0.0084 |
| **hard** (360 of 441) | 0.6753 | **0.7014** | **+0.0261** |
| typical | 0.8686 | **0.8754** | +0.0068 |

**The tail gain is 3× the average gain**, which is the direction that matters — scores here are
tail-driven and a change that lifts the mean but not the hard cohort is cosmetic.

The per-fold deltas are ordered **inversely to control strength**: the two folds where the control
is weakest (0.8378, 0.8505) gain +0.0107/+0.0144, the fold where it is strongest (0.8697) gains
+0.0050. That is the signature of added capability rather than a fold-specific quirk, and it is
the exact inverse of the phase-2 fine-tune, which gained +0.0042 on a fold-0 2-seed screen and
delivered −0.0009 on the 5-fold OOF because it reversed on fold 2.

**Curve shape, all four folds**: peak between ep17 and ep33, then decay while train AUC continues
to 0.97–0.98. No fold was horizon-limited (none peaked at ≥ep58). Two folds climbed out of an
apparent plateau after 6–9 flat epochs (fold-0 `mlp` at ep33, fold-1 at ep25) — a run that looks
converged in this configuration is not necessarily converged, which is why patience is 10.

**Fold 4 exclusion, stated explicitly.** Killed at ep16/~30 reading 0.8637 (+0.0095 vs its 0.8542
control). Its `best.pt` and `preds_val.csv` exist but are a MID-TRAINING checkpoint: every other
fold peaked at ep17–33 and then fell, fold 3 by 0.008 over its last ten epochs. Including it would
break the ship-the-val-optimal-checkpoint rule and inflate the CV. Artefacts kept for audit at
`models/wmil-mlp-f134/fold4_KILLED_ep16/`.

### What is NOT concluded

**4 folds, not 5.** Above the project's ≥3-fold rule, below its FULL-OOF standard, so this is not
a headline result until fold 4 lands. The 2-fold head screen ranks the three heads and concludes
nothing on its own. Nothing here has an LB number, and the DINOv2-family proxy→LB offset
(+0.066/+0.068) applies — 0.8617 is not an LB estimate. Untested: whether the gain survives
blending with the existing DINOv2-family members (a member's blend value is its decorrelation,
not its accuracy, so a better single system is not automatically a better blend member).

---

## 3D-aggregation campaign — 2026-09-10 (running; `NEXT_STEPS_3d.md` is the live record)

**Why.** Every winning volumetric-classification recipe puts structure on the depth axis —
RSNA'23 1st (2.5D→CNN→GRU over slices→max over slice logits), RSNA'24 2nd (encoder→LSTM→attention),
AnyMC3D (frozen DINOv2/v3-L + task-query attention over slice embeddings; beats 3D CNN/ViT and
medical 3D FMs on 12 tasks incl. three 10k-volume shoulder-MRI tasks with ~1M trainable params),
Raptor (train-free DINOv2-L, all slices × 3 axes, mean-pool → random projection → logistic
regression; beats five trained 3D medical FMs). True 3D SSL wins only at hospital scale (NeuroVFM:
5.24M volumes). We have 4407. Our window-MIL treats (triplet, patch) as a flat bag — window (t,p)
and (t+1,p) are unrelated candidates though they are the same in-plane location one slice apart.
Three gaps vs the winners: no depth ordering, no 3D neighbourhood, and only 18 of 24 cached slices
read at eval. Sources: arXiv 2512.12887, 2507.08254, github Nischaydnk/RSNA-2023-1st-place-solution,
brendanartley/RSNA-2024-Competition, PMC12687827 (NeuroVFM).

**Tier 1c — all 24 slices at inference: +0.0019, 5/5 folds, free.** See LEADERBOARD. Fixed
post-hoc depth priors 0/5 (smooth −0.012…−0.018, pair −0.017…−0.028).

**Tier 1a/1b — trained-in depth structure** (`src/dualstage/window_mil.py`: `zsmooth_logits`,
`DepthGRU`; flags `--window-zsmooth {smooth,pair}`, `--window-depth gru`). DepthGRU is a per-patch
bidirectional GRU along the triplet axis, residual, with a ZERO-INITIALISED output projection so
the model is bit-exact the flat window-MIL at step 0 (verified: Δ=0.00e+00) and the GRU's gradient
is 0 at step 0 then unblocks at step 1 (verified: 0 → 2.5 → 5.0) — a zero-init path that stayed dead
would have looked like a null. 362K params. Screen: folds 0 and 2, seed 2026, byte-identical recipe
to `wmil-mlp`. Queue order GRU → smooth → pair, set by the post-hoc result.

**Tier 2 — Gate #0 on frozen encoders** (`scripts/gate0_residual.py`: ridge on wmil-mlp's OOF
residual, fold-aware on the frozen split, vs a row-shuffled control; plus linear-probe AUC and
rank-blend value). Candidates: Raptor-style DINOv2-L over all 24 slices × 6 slots
(`embed_raptor.py`: CLS, mean-patch, and a K=16 random-projected 576-token map per slot);
V-JEPA 2 ViT-L with slices as frames (`embed_vjepa.py`: 16 frames @256, 2048×1024 tokens, mean +
per-tubelet). **V-JEPA 2.1 ViT-B is not public** (hubconf fetches from localhost:8300).
**NeuroVFM/Vol-JEPA parked**: 22 pinned deps its editable install does not pull, hard import of
`flash_attn` with no wheel for torch 2.6+cu124+py3.12, two non-PyPI modules; revisit only if both
other probes FAIL Gate #0.

**Tier 1b result — depth GRU is a null** (`models/wmil3d-depth-gru`): f0 0.8620 vs 0.8649,
f2 0.8765 vs 0.8747, mean −0.0006, both inside the 0.0044 same-seed noise. Train AUC ~0.01 above
the control at matched epochs throughout: capacity without held-out signal. Together with the
post-hoc z-filters (0/5), the depth axis of the current 2.5D representation is measured as
exhausted; the only depth lever that paid was reading all 24 slices (+0.0019, 5/5). Reformulations
that change the representation (denser triplets so z-neighbours overlap; 3D windows at the
patch-embed) remain untested. See LEADERBOARD for the full write-up.

**LB result (2026-09-10 08:17):** window-MIL ×5 no-TTA **0.938** (OOF 0.8617, offset +0.076);
+TTA **0.942** (OOF 0.8677, offset +0.074). Previous best 0.923. TTA transferred ~70% (+0.0059
local → +0.004 LB). New family offset recorded in CLAUDE.md governing fact #1. All 3D-aggregation
arms are measured against this system.

**Tier 1b-warm — GRU on top of the trained checkpoint (user's variant): FLAT.** Frozen encoder +
heads, only the zero-init GRU trains from the shipped `best.pt` (bit-exact start, verified).
f0 0.8655 (+0.0006, best epoch = epoch 1), f2 0.8771 (+0.0024, slow monotone creep over 15 ep),
mean +0.0015 — inside the 0.0044 run noise. New harness flag `--train-only <prefixes>`; NB in this
codebase `--unfreeze-last 0` means FULL fine-tune (`unfreeze_last(0)` returns early), which the
new flag's help text now says. Depth axis: three approaches, three nulls/negatives; only "read all
24 slices" pays.

**Verifier lesson (2026-09-10 14:54).** The first packaged-path check for the frozen-probe blends
FAILED with probe AUC 0.9916 on fold 0 — impossible for a held-out fold. Cause: the verifier
applied the shipped 5-way average of fold probes to fold-0 studies, and 4 of those 5 probes were
TRAINED on fold 0. In-sample by construction. On the hidden test set no probe has seen any study,
so the 5-way average is valid there; on a training fold only the fold-k probe is out-of-sample.
Fixed: the verifier now checks (a) packaged-encoder embeddings vs the cached offline embeddings
(encoder path), (b) the fold-k probe alone vs the Gate #0 probe OOF (probe path), (c) the blend
arithmetic vs the registered per-fold score. The submit chain is gated on it. Rule to keep:
**a member-averaged probe can never be validated on training data; validate its parts.**

**kNN memory readout (user idea, 2026-09-10 17:57 → 20:45) — BETTER, 5/5 folds, +0.0167 OOF.**
`scripts/wmil_dump_windows.py` (per-fold dump of the per-label top-32 windows in the head's 256-d
space, `cache/wmil_windows/`, ~1.5 GB/fold, 0.16 s/study; `v2model._forward_window_mil` now returns
`window_feat` in aux) → `scripts/knn_memory_gate.py` (label-specific cosine kNN, k=30, memory = train
fold only; readouts knn/soft × max/mean; Gate #0 + blends + cohorts; `--mem-frac`, `--mem-kmeans`)
→ `scripts/knn_memory_diag.py` (near-duplicate leak check). Registered `models/knn-memory-wmil/`
(config, scores, preds_val/oof). CV 0.8787 ± 0.0072 vs 0.8620 ± 0.0095; OOF 0.8784 vs 0.8617; hard
0.7172 vs 0.7049. Resid corr 0.95 → readout change, not a member. Duplicate check passed; k-insensitive;
random 25 % memory keeps the gain, k-means prototypes lose it. Not yet on the LB. Next: 25 %-memory
5-fold + vs-TTA 5-fold (running), then a submission kit with the memory shipped as a dataset.

**LB: frozen V-JEPA-L probe blend = 0.937 (56144072)** vs 0.942 without it. +0.0060 local → −0.005 LB.
Diversity blends on this LB are now 0-for-4, including a frozen member. The kNN-memory submission in
flight is a readout change (resid corr 0.94 with the head), not a diversity member — but it is also
delivered as a rank blend, so this result is the relevant prior for reading its LB number.

**kNN-memory submission kit — verified on CPU (2026-09-10 21:23), GPU left to the user.**
`src/dualstage/knn_memory.py` (HostMemory with manifest-hash check, `knn_member_scores`),
`kaggle_v2.predict_systems(..., knn=True)` (one extra (k_eval=6, untransformed) pass per wmil
member, memories moved to the device one member at a time, raw scores averaged over members,
returned as `acc['probe:knn']` so `blend_with_probes` applies), `scripts/package_knn_memory.py`
(seeded 25 % memory identical to the gate's `--mem-frac 0.25` draw; 2.8 GB, ~1.0 M windows /
1.55 M label-views per fold), `scripts/verify_knn_package.py`, `scripts/make_knn_submission_kit.py`.
Packaged path vs the scored offline arrays, 40 held-out studies x 12 labels, fp32 CPU vs fp16 GPU:
fold 0 mean|Δ| 8.1e-4 / max 6.5e-3 / Pearson 0.99999; fold 2 1.4e-3 / 1.0e-2 / 0.99997 → PASS.
Full notebook call chain on the 3 local test studies (CPU): 5/5 fingerprints, 5/5 memory hashes,
kNN for 5 members, submission 3 rows 0 nulls, 482 s. Notebook `rsna-knee-wmil-tta-knn`
(datasets: rsna-knee-wmil-weights, rsna-knee-knnmem, rsna-knee-code); chain
`outputs/smoke_runs/knn_submit_chain.sh`, log `outputs/knn_submit.log`. Submitted on the user's
explicit request.

**HDBSCAN memory (user idea, CPU only) — WORSE than raw memory.** Folds 0,2 pooled, standalone
0.8571 at best for clusters-only (~50 prototypes/label; mcs 25/100 collapse to 0.50–0.76) and 0.8733
for clusters + noise singletons (~8.4k) vs 0.8826 raw and 0.8783 k-means-16k. 56–60 % density noise on
every label and setting: no dense modes to compress. Fit on 15k/514k windows in 16-d PCA (stated
limit). `outputs/knn_memory/hdbscan_folds02.json`, log `outputs/knn_hdbscan.log`. Memory-compression
ranking now measured: raw > random 25 % (−0.001) > random 10 % (−0.002) > k-means 16k (−0.004) >
HDBSCAN+noise (−0.009) > k-means 1k (−0.010) >> HDBSCAN clusters only.

**LB: frozen DINOv2-L probe blend = 0.937 (56144071).** Same −0.005 as the V-JEPA blend. Two different
frozen encoders, two different probes, the same loss — the rank blend at w=0.2 with a ~0.77-AUC member
costs ~0.005 on the LB regardless of which encoder supplies it. Diversity blends: 0-for-5.

**Submitted 56149885 (kNN memory readout on wmil+TTA), 2026-09-10 21:36**, on the user's explicit
request. Kaggle kernel `dragoshh1984/rsna-knee-wmil-tta-knn` v1 COMPLETE, gate 3 OK. LB pending.

**kNN memory — per-study view (`models/knn-memory-wmil/per_study_delta.csv`).** Per-study correctness =
mean over 12 labels of the fold-rank of the true side (r if positive, 1−r if negative); Δ = kNN − head.
Not symmetric noise: 51 % of studies improve, but the tails are lopsided — 1st pct −0.135, 99th pct
**+0.254**; 783 studies gain > 0.05 vs 694 lose > 0.05. The five most-helped studies all have 0–1
positive labels and were over-called by the head (correctness 0.37–0.47 → 0.76–0.86): the memory's
neighbours from negative training studies pull near-normal knees back down, which is the lookalike
mechanism the idea was built on. By positive count: 0 positives +0.031, 1 +0.023, 2 +0.008, 3 +0.002,
4–6 −0.006/−0.007/−0.007 — multi-finding studies are mildly hurt (the mean-label vote regresses toward
the neighbourhood). Worst hurt: head-confident studies at 0.91–0.96 correctness falling to ~0.70–0.74.
Hard-cohort mean Δ +0.0023 vs typical +0.0068 on this per-study measure (the cohort AUC gain was
+0.0123; the two measure different things). Next formulation this suggests: a label-count-aware or
logit-weighted vote to stop the regression on multi-finding studies.

**Idea #1, learned kNN vote — SAME (+0.001 OOF), hard +0.006.** Nested fold-aware logistic stacker over head
+ kNN votes. Fixes the multi-finding regression (4-pos −0.006 → +0.003) but gives back the near-normal gain
(0-pos +0.031 → +0.019): the fixed kNN rule's errors are a trade between the two groups, not a free
inefficiency. Registered `models/knn-stack-wmil/`. Not worth a new kit on overall; the hard-cohort gain is
the only argument for it. 2-fold cross-label fits are unreliable (0.8710) — do not stack on <3 folds.

## 2026-09-10 22:05 — Idea #5 step 1: label-noise flags from OOF evidence, validated against an independent labeler

`scripts/knn_label_flags.py` → `outputs/knn_memory/label_flags_v2.csv` (2,646 cells), `label_flags_v2_summary.json`.
Revisits the INCONCLUSIVE 2026-08-23 confident-learning run with (a) the stronger window-MIL head and
kNN memory as evidence and (b) a validator that is NOT the deriver's own confidence: the rule-based
lexicon labeler (agrees with v2 on 87.5 % of cells), plus qwen (92.5 %, may be partly inside v2).
Flag = top 5 % suspicion per (label, derived value); suspicion = fold-ranked OOF evidence against the
derived label. Enrichment = validator disagreement on flagged vs unflagged cells of the same stratum.

| detector | lexicon: disagree flagged | ctrl | ratio | diff ± se | qwen ratio |
|---|---|---|---|---|---|
| head + kNN | 0.214 | 0.121 | 1.76 | +0.092 ± 0.008 | 2.29 |
| head only | 0.215 | 0.121 | 1.77 | +0.093 ± 0.008 | 2.28 |
| kNN only | 0.218 | 0.121 | 1.80 | +0.096 ± 0.008 | 2.31 |
| confident-learning v1 (old model), same budget | 0.201 | 0.122 | 1.65 | +0.079 ± 0.008 | 2.20 |

**The flags find real label disagreement** (~11 SE above the control, consistent across both
validators), unlike the v1 check that could not show it. But **~79 % of flagged cells still agree with
the independent labeler**, so a flag is a candidate, not a verdict. The kNN adds nothing as a *detector*
over the head (1.80 vs 1.77); the stronger model beats v1 modestly (1.76 vs 1.65); the two flag sets
overlap 48.8 %. Strongest strata are derived NEGATIVES the model calls positive — Contusion 4.4×,
PF OA 4.1×, MCL 3.5×, Lateral OA 3.4×, ACL 2.9× — i.e. likely false negatives in the derived labels; and
Synovitis negatives disagree with the lexicon 52 % of the time when flagged (24 % unflagged), a label
the labelers do not agree on at all. The 58 gold studies are uninformative: their training labels ARE
the gold labels (0 % disagreement flagged and unflagged).
Step 2 (not run, GPU): retrain with flagged cells down-weighted or softened toward the evidence. Caveat
stands — local CV scores the same derived labels, so a genuine fix can read SAME/WORSE locally.

**Record correction — report-text distillation evidence (checked 2026-09-10 22:25).** What exists:
base fold 1 +0.0070 at λ=0.05 with the shuffled-report control below no-distillation (2026-08-17, one
fold); DINOv2-small 5-fold **FLAT** (−0.0003, 3/5 folds). `models/distil-base-lam0.05-5fold` is **not a
result**: it stopped at epoch 11 of fold 0 (curve file last written 2026-08-18 02:10), best 0.8457 on
its last logged epoch (still rising) vs the 60-epoch control's fold-0 0.8505 — no scores file, no other
folds. So distillation has never been measured multi-fold on DINOv2-base, and never on window-MIL. The
training harness already supports it for window-MIL (`--text-emb` uses aux["pooled"] = mean window
feature). Treat it as unmeasured, not as a known win.

**#5 step 2 — launched 2026-09-10 22:45 (user asked for a submission with the label-noise flags).**
`models/wmil-relabel-cv5`: the wmil-mlp-cv5 recipe exactly (DINOv2-base, unfreeze 6, lr 8e-6/1e-3, k_train 4 /
k_eval 6, batch 4, 60 ep, patience 10, mlp head, top-32, seed 2026), all 5 folds, plus
`--cell-weights cache/cell_weights_flags_v2.csv`: the 2,646 flagged cells of `label_flags_v2.csv` get their
training loss weight x0 where the independent lexicon labeler also disagrees with the derived label (565) and
x0.5 otherwise (2,081); weight mean 0.7759 → 0.7520. Targets Y and every holdout are untouched and the
kept-study set is asserted unchanged (`train_v2_folds.apply_cell_weights`), so fold scores compare directly
with wmil-mlp-cv5. Caveats, stated before the number exists: (1) CV scores against the ORIGINAL labels, so a
genuine fix can read SAME/WORSE; (2) the flags came from out-of-fold models that trained on the other folds'
labels — a second-order leak into local CV only, none into the test set. Lane
`outputs/smoke_runs/gpu_lane_relabel.sh` (after #2): train → `wmil_tta_eval.py` → `package_v2_weights.py
--system wmilrw` → `verify_v2_package.py` (must PASS) → kit (`make_wmil_submission_kit.py --system wmilrw
--only-tta`) → `relabel_submit_chain.sh` (upload, push, log gate, submit) → then #3 distillation on folds 0,2.

**Idea #2, kNN over TTA views — SAME.** 3-view kNN alone 0.8803/0.8919 vs single view 0.8775/0.8885; in the
blend with the TTA head 0.8807/0.8922 vs 0.8803/0.8912. Head TTA already absorbs the variance reduction.
Dumps `cache/wmil_windows_k10`, `cache/wmil_windows_k6shift` (folds 0,2); log `outputs/knn_tta.log`. Not
worth a new kit for accuracy; the 2-TTA-view variant is a candidate runtime saving if the efficiency track
matters. The relabel lane started immediately after (22:55).

**Qwen-mix supervision on window-MIL — prepared 2026-09-11 00:40 (user request).** Label set = the
2026-08-19 campaign's `cache/qwen_labels/combined_070pub_030qwen.csv` (0.7 published / 0.3 Qwen3-14B;
same confidences, 2,028 cells flip at 0.5, target mean 0.3491 → 0.3182). New harness flag
`train_v2_folds.py --train-label-table` (`train_targets_from_table`) swaps ONLY the training targets:
weights, kept-study set, gold rows and holdout labels stay on `report_labels_v2`, so fold scores compare
directly with wmil-mlp-cv5 — this fixes the circularity of `v2dino-qwencomb-labels`, whose logged fold
scores were computed against its own training labels. Gate as pre-registered then: gold-58 OOF, plus the
standard CV. Verified on CPU on the real label arrays (gold rows identical, 4,349 rows changed). Not yet
launched: the GPU is held by `wmil-relabel-cv5`, which was started without `--resume` (no resume.pt), so
stopping it loses its fold-0 progress.
[09-11 00:39] GPU order (user): relabel -> its submission chain -> wmil-qwencomb-cv5 5 folds (--train-label-table, --resume) -> #3. Lane v2 outputs/smoke_runs/gpu_lane_v2.sh.

**LB: kNN memory readout submission 56149885 = 0.941** (vs 0.942 without it). OOF +0.0112 → LB −0.001. The
per-study analysis had shown the gain concentrated on near-normal studies over-called by the head; that is the
part of the ranking the derived labels reward and the radiologist labels apparently do not. Sixth local-blend gain
that did not transfer. Still not tested on the LB: the kNN readout ALONE (no rank blend) — OOF 0.8770 at 25 %
memory, which would separate "blending hurts" from "the kNN signal does not transfer".

**#5 step 2 result (2026-09-11 07:00) — SAME, leaning positive.** 5-fold CV 0.8654 ± 0.0078 vs 0.8620 ± 0.0085
(+0.0034, 4/5 folds), OOF 0.8650 vs 0.8617, hard +0.0065, gold-58 +0.0107 (noise-level on n=58 but the first
label change not negative there). Registered `models/wmil-relabel-cv5`. TTA fold 0: 0.8633 → 0.8697 (+0.0064,
no-TTA path reproduced exactly). Submission chain armed; the LB is the real test because CV scores the same
labels the intervention changes.

**Submitted 56158545 (label-noise down-weighted window-MIL + TTA), 2026-09-11 07:36**, on the user's request. Isolates
the label intervention against 56129528. Qwen-mix label run (`wmil-qwencomb-cv5`) started 07:22 on the GPU.

**Two-label-set scoring (user request, 2026-09-11 09:00).** `scripts/score_two_labelsets.py`, output
`outputs/two_labelsets.json`. All models +~0.010 on the Qwen-mix labels vs published; relabel gain holds on both
sets (+0.0034 / +0.0031 CV; TTA +0.0020 / +0.0031); Qwen-trained fold 0 (best-so-far) −0.0022 old / −0.0001 new vs
the best model. Status reports now carry old | new per fold for the best model and every label-intervention run.

**LB result, 56158545 (label-noise down-weighted wmil×5 + TTA): public 0.938** (scored by 2026-09-11 13:10).
vs 56129528 = 0.942, the identical recipe on the published training weights: **−0.004 on LB against +0.0019 OOF+TTA,
5/5 folds up, hard +0.0068 locally.** Offset +0.068 vs window-MIL's +0.074. First same-architecture, non-blend
retrain to lose on the LB; before this only blends (0-for-6 incl. kNN memory 0.941) had failed to transfer, and
TTA (+0.0059 → +0.004) is still the only local gain that has transferred. Unresolved: whether −0.004 is public-subset
noise. The paired difference of two highly correlated models is far less noisy than either score, but it is not
measured here, and TTA's own LB effect was the same size. Hypothesis, not a finding: the flags come from the model's
own out-of-fold disagreement with the derived labels, so down-weighting them teaches the model to trust its own
priors; that is scored as neutral-to-positive against derived labels, but radiologist annotations may side with
the report on some of those cells. Its gold-58 check was not negative (the first label intervention for which that held), on too
few studies to arbitrate. Consequence for the Qwen-label run (`wmil-qwencomb-cv5`, also a training-target change): its
local result cannot be assumed to transfer.

**wmil-qwencomb-cv5, folds 0–2 closed (13:02)** — old / new labels: f0 0.8641 / 0.8786 (best ep 34), f1 0.8514 /
0.8607 (ep 24), f2 0.8763 / 0.8868 (ep 22) vs wmil-mlp 0.8649 / 0.8777, 0.8485 / 0.8562, 0.8747 / 0.8855. Δ per fold
old −0.0008 / +0.0029 / +0.0016 (mean +0.0012), new +0.0009 / +0.0045 / +0.0013 (mean +0.0022): SAME on every fold.
The new-label lead exceeds the old-label lead by only ~0.001, so it is not merely fitting the Qwen labeler. Peaks
come ~5 epochs later than the control on folds 1–2. Fold 3 started 13:02.

**wmil-qwencomb-cv5 fold 3 closed (14:43)** — 0.8656 / 0.8774 (best ep 23, last ep 33 0.8614, train 0.9746) vs
wmil-mlp 0.8587 / 0.8707: **+0.0069 / +0.0067**, the first fold past the 0.0044 band on both label sets; it beat the
control's fold-3 best at three separate epochs (16, 21, 23). 4-fold mean Δ **+0.0027 old (3/4 folds up) / +0.0034 new
(4/4)**. Caution: the per-fold pattern mirrors the label-noise retrain (f0 −0.0016, f1 +0.0047, f2 +0.0027,
f3 +0.0073), whose +0.0034 CV became −0.004 on the LB. Fold 3 favours both training-label interventions about
equally. Fold 4 started 14:43.

**wmil-qwencomb-cv5 CLOSED (2026-09-11 16:26), all 5 folds** — config: wmil-mlp recipe unchanged (DINOv2-base,
last 6 blocks @ 8e-6, window-MIL mlp head, top-32 → max, k_eval 6, patience 10, seed 2026); only change
`--train-label-table cache/qwen_labels/combined_070pub_030qwen.csv`; holdout labels = published report_labels_v2 + gold.
Fold 4 0.8655 / 0.8813 (best ep 24, stopped ep 34) vs 0.8630 / 0.8736. **CV 0.8646 ± 0.0079 old / 0.8770 new vs
0.8620 / 0.8728 (+0.0026 / +0.0042)**; rank-pooled OOF 0.8644 vs 0.8617, hard 0.7069 vs 0.7049 (+0.0020), typical
0.8776 vs 0.8752, gold-58 0.8946 vs 0.8843. Train AUC at best epoch 0.9577 (vs its own targets) vs
control 0.9498. Best epochs 34/24/22/23/24 vs the control's peaks, typically ~5 later.
Statistics on the 5 per-fold deltas: paired t 2.10 p=0.104; Nadeau–Bengio corrected t 1.40 p=0.234; Wilcoxon
signed-rank p=0.125. **Verdict SAME** by the 0.0044 rule — not distinguishable from the label-noise retrain
(+0.0034 CV) either.
Per label (OOF, vs control): Lateral Meniscus +0.0146 (relabel +0.0173), Baker's +0.0083, MCL / Medial Meniscus
+0.0034, PF OA −0.0047, Fracture −0.0017. Per study (mean |y − rank pred| over labels): 1,628 studies helped by
>0.02, 1,566 hurt — broad and nearly symmetric, a small positive shift; the hard cohort's mean error got slightly
WORSE (−0.0038) while its AUC rose +0.0020, typical +0.0016. Largest movers (all typical): helped
…36193046 (f2) +0.229, …96791010 (f3) +0.227; hurt …11371400 (f3) −0.304, …13158644 (f3) −0.296 — the worst-hurt
list is 4/5 fold 3, the fold with the biggest AUC gain, so fold 3's ranking changed a lot in both directions.
**Per-study delta correlates 0.505 with the label-noise retrain's**: the two training-label interventions shift the
same studies, and that retrain lost 0.004 on the LB. Registered `models/wmil-qwencomb-cv5`
(scores.json carries rank-pooled cohorts, gold58, two-label CV, control). TTA eval (`wmil-qwencomb-cv5-tta`) running.

**wmil-qwencomb-cv5 + TTA (16:47)** — no-TTA path reproduced all 5 recorded folds exactly. TTA gain +0.0069 /
+0.0011 / +0.0076 / +0.0076 / +0.0044 (CV 0.8646 → 0.8701, 5/5). **CV 0.8701 old / 0.8826 new vs wmil+TTA 0.8679 /
0.8778 (+0.0022 / +0.0048)**; per fold old +0.0016 / −0.0022 / +0.0041 / +0.0068 / +0.0005 (4/5). OOF(rank) 0.8699 vs
0.8677, hard 0.7127 vs 0.7121, typical 0.8830 vs 0.8810. Versus the relabel+TTA submission (LB 0.938): +0.0002 old,
+0.0017 new, hard −0.0062. SAME. Fold 1's TTA gain is unusually small (+0.0011 vs +0.0036…+0.0076 on every other
fold of the three runs) and is the one fold where it falls behind wmil+TTA. Two-label table:
outputs via `scripts/score_two_labelsets.py` (qwencomb+TTA f0–f4 new 0.8839 / 0.8634 / 0.8940 / 0.8854 / 0.8864).

**#3 report-text distillation on window-MIL — crashed at step 0 (16:48), fixed, relaunched.** `RuntimeError: size of
tensor a (16) must match b (4)` in the text term: `_forward_window_mil` returned `aux["pooled"] = w.mean(1)`, one
vector per SERIES (N = 4 studies × 4 slots), while the text target is one vector per STUDY. Only consumer of
`aux["pooled"]` is the distillation term, so no earlier result is affected. Fix (`src/dualstage/v2model.py`): mean
over a series' windows, then `index_add_` / `bincount` mean over each study's present series → (B, d_model), the
same contract as the CLS path's masked mean. Checked against an explicit per-study loop (max |diff| 3e-4 in fp16)
and a 64-study, 1-epoch overfit-gate smoke (`outputs/smoke_runs/wmil-distil-smoke`): step-0 bce 1.0083, text
1.0207, λ·text = 5.1 % of bce — the loss-scale audit clears; forward, loss and eval contract run end to end.
The augmentation lane (queued after #3 by the user) was stopped while still waiting — no training had started —
and relaunched behind the fixed #3 in one lane, preserving the requested order.

**Submitted the Qwen-mix label pair, 2026-09-11 17:46 (user request): 56167458 (no TTA) and 56167461 (+TTA).**
Same 5 checkpoints for both, so the pair isolates TTA; each isolates training labels against its LB control
(56129452 = 0.938 / 56129528 = 0.942). Packaged as `wmilqw` on CPU because #3 held 30 of 32.6 GB GPU; the usual
GPU full-holdout verify was replaced by a CPU prediction-level check (scratchpad `verify_pkg_vs_oof_cpu.py`,
log `outputs/wmil_qwencomb_verify_cpu.log`): package-only rebuild vs the run's saved OOF on the first 40 holdout
studies of every fold, ΔAUC +0.00000 and min per-label Spearman 1.00000 on 5/5 folds. Fingerprint tolerance on
Kaggle is 1e-2 absolute, so CPU-computed fingerprints pass on T4 (confirmed: 5/5 ok). Chain
`outputs/smoke_runs/qwen_submit_chain.sh`, log `outputs/qwen_submit.log`, which also polls the LB. **LB: 56167458 (no TTA) = 0.937** vs control 56129452 = 0.938 (−0.001; local OOF +0.0027,
4/5 folds). Offset +0.073 vs window-MIL's +0.076. Second training-label change in a row that is flat-to-negative on
the LB after a small local gain (label-noise: +0.0019 OOF+TTA → −0.004). **LB: 56167461 (+TTA) = 0.941** vs control 56129528 = 0.942 (−0.001; local
OOF+TTA +0.0022, 4/5 folds); offset +0.071 vs +0.074. TTA's LB effect is identical on both label sets (+0.004), so the
pair is internally consistent: training on the Qwen mix costs ~0.001 on the public LB with or without TTA. Neither
training-label intervention transferred (label-noise −0.004, Qwen mix −0.001/−0.001); the offset shrinks by ~0.003
under both, i.e. the local gain is measured against labels the LB does not reward. Best submission remains 56129528.

**#3 report-text distillation on window-MIL (λ=0.05, Qwen3-Embedding-0.6B emb_nolang), fold 0 closed 18:50** —
`models/wmil-distil-lam0.05`: best 0.8605 @ep26 (train 0.9606), stopped ep36 (holdout 0.8595, train 0.9824) vs
wmil-mlp 0.8649 @ep33 (train 0.9708). Two label sets: **0.8605 / 0.8723 vs 0.8649 / 0.8777 → −0.0044 / −0.0054**.
Exactly at the noise floor on old labels, just past it on new — borderline, one fold, not a verdict. Curve:
trailed by up to 0.019 in the warm-up (ep 3–5), level from ep 10, peaked 7 epochs EARLIER than the control and
never reached its late peak. Step-0 loss scale λ·text = 8.9 % of BCE. Prior distillation evidence was fold 1 on the
CLS family (+0.0070) and a 5-fold small-backbone SAME (CV 0.8488 vs 0.8490), so the effect has not yet replicated
beyond one fold. Fold 2 running. Next formulations if it stays flat: λ=0.01 (λ ordering was monotone 0.05 > 0.2 ≫ 0.5,
so the optimum may lie lower) and aligning the text target to the top-k WINDOW features the head actually scores
rather than the mean-pooled study vector.

**#3 CLOSED (2026-09-11 20:57), folds 0,2** — fold 2 best 0.8790 @ep26 (train 0.9597), stopped ep36 (0.8762 / 0.9820)
vs control 0.8747 @ep17 (train 0.9119). Two label sets per fold: f0 **0.8605 / 0.8723 (−0.0044 / −0.0054)**, f2
**0.8790 / 0.8860 (+0.0043 / +0.0005)**. 2-fold mean old 0.8698 vs 0.8698 (**±0.0000**), new 0.8792 vs 0.8816 (−0.0024).
Rank-pooled over folds 0+2 (1,818 studies): 0.8693 vs 0.8694, hard 0.7069 vs 0.7155 (**−0.0086**, 165 studies),
typical 0.8825 vs 0.8810 (+0.0015), gold 0.8782 vs 0.8917 (17 studies only). Per label: Medial Meniscus +0.0078,
Lateral OA +0.0074, MCL +0.0055, Fracture −0.0143, Lateral Meniscus −0.0035. Per study: 661 helped / 669 hurt by
>0.02, mean +0.0004 — symmetric noise with a small shift away from the hard tail. **Verdict SAME** (the two folds
disagree in sign by the same size). Train AUC at best epoch is lower on fold 0 (0.9606 vs 0.9708) and much higher
on fold 2 (0.9597 vs 0.9119, because the control peaked 9 epochs earlier) — the aux term does not act as a
consistent regulariser. Not proven dead (one λ, 2 folds, hard cohort moved the wrong way): the next formulations
remain λ=0.01 and window-level text alignment; neither is queued.
The augmentation lane's GPU guard is holding at 20:57: the user's locate-3d job took the freed memory (27.3 GB),
free 3.5 GB < 15 GB needed.

**Submitted the distillation pair, 2026-09-12 00:47/00:49 (user request): 56173031 (no TTA), 56173040 (+TTA).** Only
2 members exist (folds 0,2), so the LB comparison against the 5-member controls is confounded by member count; a
2-member wmil-mlp control (folds 0,2) would isolate distillation but was not submitted. Packaging needed a code change:
`scripts/package_v2_weights.py --drop-prefix text_proj.` removes the training-only text head from the packaged copy
(build_member refuses unexpected keys; the head is not on the prediction path) — default behaviour unchanged. CPU
verify of the stripped package against saved OOF: ΔAUC 0.00000, min Spearman 1.00000 (40 studies/fold). Chain bug:
`kaggle competitions submit` printed nothing on success, the chain's `grep success` read that as failure and slept to
retry after UTC midnight, which would have DUPLICATED 56173031; stopped by hand, TTA gated and submitted manually.
Fix for future chains: confirm a submission by its presence in `competitions submissions`, never by CLI stdout.

**LB: 56173031 (distillation, 2 members, no TTA) = 0.921** vs 56129452 (5 members, no distillation) = 0.938: −0.017.
Not attributable yet — the only measured member-count cost is DINOv2-small ×5 0.915 → ×1 0.899 (−0.016), so 2 members
alone could plausibly cost ~−0.01. The single-fold submission (wmil fold 0, no distillation; queued after UTC midnight)
separates the two: if it scores ≥ 0.921 with ONE member, distillation is costing on the LB.

**LB: 56173040 (distillation, 2 members, +TTA) = 0.926** vs 56129528 (×5 + TTA) = 0.942: −0.016, the same gap as the
no-TTA pair (−0.017). TTA transferred +0.005 (0.921 → 0.926), consistent with +0.004 on both earlier pairs, so the
distillation weights respond to TTA normally; the deficit is entirely in the member-count/distillation component.

## 2026-09-11 09:40 — Augmentation screen, queued after lane v2 (user request)

**What the pipeline already had** (wmil-mlp recipe): rigid affine (rot ±8°, zoom-in 0–8 %, shift ±5 %), multiplicative
intensity ±10 %, slice-position jitter, slot dropout p=0.2. Deliberately NO flips (laterality normalisation; knees
have a canonical orientation). Measured before, other families: coarse dropout p=0.25 −0.0007 (baseline family,
2/5), mirror-to-opposite-knee +0.0018 (DINOv2-base CLS, 3 folds, null). Mixup was started once
(`v2base-mixup04`, 9 epochs of fold 1) and never measured.

**What past RSNA winners used** (research 2026-09-11):
- Lumbar spine 2024, 1st: RandomBrightnessContrast p=0.25; ShiftScaleRotate(shift 0.1, scale ±0.1, rot 20, p=0.5);
  coordinate/slice-index jitter (the author calls the slice shift crucial). 2nd: heavy augs, sequence-order flip,
  left/right mixing across sequences, manifold mixup on embeddings, 9-rotation TTA.
- Abdominal trauma 2023, 1st: Perspective, H/V flips, Rotate ±25. 2nd: HFlip, ShiftScaleRotate, colour, blur,
  ElasticTransform + CutMix p=0.5 (2D) / p=1.0 (crop models).
- Cervical spine 2022, 1st: mixup on images + targets (2.5D CNN + LSTM).
- Intracranial hemorrhage 2019, 1st: ShiftScaleRotate, random resized crop, HFlip.
- Pulmonary embolism 2020 (top solutions): random crop at train, centre crop at test.

**Arms** (`outputs/smoke_runs/gpu_lane_aug.sh`, folds 0,2, one change each, control wmil-mlp-cv5 0.8649/0.8747,
scored on old AND new labels): `aug-affine-strong` (rot 20, shift 0.10, zoom 0–15 %), `aug-intensity05`
(new `intensity_bag`: per-series contrast/brightness/gamma + noise 30 % + blur 20 %, p=0.5), `aug-mixup04`
(existing `mixup_bag`, α=0.4), `aug-cutmix05` (new `cutmix_bag`, same box across a study's slices, labels mixed
by replaced-evidence fraction — an approximation for a MIL readout, stated), `aug-erase025` (coarse dropout on
window-MIL). Not queued, with reasons: flips / slice-order flip (change laterality labels; mirror measured null),
elastic/perspective (not yet implemented; next if geometry pays), manifold mixup on window features (needs a
MIL-specific mixing rule; next if pixel mixup pays). New flags default off, so every existing command is unchanged.

**Augmentation research extended to top-10 solutions (2026-09-11 10:15)** — `docs/augmentation_research_rsna.md`.
Prevalence across 16 top solutions with details: affine ~11, flips (with label swap) ~9, brightness/contrast/gamma
~7, blur/noise ~5, elastic/distortion ~5, random crop ~4, mixup family ~4, coarse dropout 2, CutMix/mosaic 2. Queue
reordered accordingly and two arms added: `aug-mirror05` (flip + medial/lateral swap, never measured on window-MIL)
and `aug-elastic05` (new `elastic_bag`, smooth warp shared across a series). CutMix moved last (1 of 16 winners).

## 2026-09-12 01:15 — Efficiency candidates: single fold and full-data model (user request)

**Why.** The efficiency score is AUC/(0.5 − maxAUC) + runtime/32400, so at maxAUC ≈ 0.954 one 0.001 AUC ≈ 71 s of
runtime. Timing lines from today's four 3-study Kaggle T4 runs: decode ≈ 1.3 s/study (fixed), inference ≈ 0.75 s/study
per member without TTA and ≈ 2.2 s/study with it. Projected at ~1300 studies: 5 members no TTA ~1.8 h, 5 + TTA ~4.5 h
(matches the recorded ~4.7 h of 55576730), 1 member no TTA ~45 min, 1 + TTA ~1.3 h. 5→1 members saves ~64 min ≈ 0.054
AUC-equivalent against a measured member-count cost of −0.016 LB (DINOv2-small 0.915 → 0.899); TTA on 1 member costs
~32 min ≈ 0.027 for a measured +0.004 → skipped. Projections rest on 3 studies (±20 %).

**(1) Single fold** — notebook `rsna-knee-wmil-f0`: `predict_system(system='wmil', only_folds=[0])` on the already-verified
5-member `rsna-knee-wmil-weights`; no new upload. Kaggle gates passed (restricted to fold 0 of 5, fingerprint, 1 member,
no TTA, 0 nulls). Submit returned `400 Bad Request` at 00:57 — the 6th submission of the UTC day, i.e. the daily limit;
`outputs/smoke_runs/f0_submit_chain.sh` retries after 00:05 UTC and checks the submissions list first (no duplicates).

**(3) Full-data model** — new `scripts/train_v2_folds.py --full-data --swa-start A --swa-end B` (default off, all other
runs unchanged): trains on every labelled study; the per-epoch "holdout" is the `--folds` study set, IN-SAMPLE, logged as
a monitor only; no early stopping; the checkpoint is the uniform weight average of epochs A..B, after which training
stops; the LR schedule is still built for `--epochs` so the averaged epochs sit where the 5-fold peaks did (best epochs
17/24/25/31/33, median 25). The running average is stored inside resume.pt (one atomic write per epoch, so a kill cannot
double-count an epoch). CPU smoke (8 studies, 3 epochs, average 2-3, `outputs/smoke_runs/wmil-full-smoke`): stopped at
epoch 3, best.pt == the stored average and != the last-epoch weights, and a `--resume` rerun restored the 2-epoch average
and reproduced the same checkpoint. Queued as lane v7 (`outputs/smoke_runs/gpu_lane_v7.sh`) after aug-affine-strong:
`models/wmil-full-avg22-30` (60-epoch OneCycle, average epochs 22-30) → package `wmilfull` → CPU path check → no-TTA
notebook → `full_submit_chain.sh` (submission confirmed via the submissions list) → the remaining 6 augmentation arms.
No local held-out score can exist for this model; its only test is the LB against the single-fold submission.

**Single fold submitted 2026-09-12 03:05 as 56174562** (retry after the UTC-midnight reset, confirmed once in the
submissions list). **LB 0.918** — −0.020 vs the 5-member 56129452 (0.938): the measured cost of dropping to one
window-MIL member on the public LB. It also resolves the distillation confound: one plain member 0.918 < two
distillation members 0.921, so the distillation pair's −0.017 is explained by member count (1→2 members plausibly
worth more than +0.003); distillation is not shown to cost, nor to help. Efficiency: at maxAUC ≈ 0.954, 0.020 AUC ≈
1,420 s ≈ 24 min, against ~64 min of runtime saved by the projection, so the single member remains the better
efficiency candidate unless the hidden-test runtime is far from the 3-study projection. The full-data model (same
runtime) is the next attempt to recover part of the 0.020.

**Augmentation screen, arm 1 `aug-affine-strong` (rot ±20°, shift ±10 %, scale 15 %; was ±8° / 5 % / 8 %), fold 0 closed
2026-09-12 02:38** — paused 21:07–00:40 for the user's GPU work and resumed from epoch 1 via --resume (shared GPU at
start: 6 allocator OOM retries, no crash). Best 0.8656 @ep29 (train 0.9552), stopped ep39 (0.8620 / 0.9750) vs
wmil-mlp 0.8649 @ep33 (train 0.9708), last 0.8595 / 0.9869. Two label sets: **0.8656 / 0.8770 vs 0.8649 / 0.8777 →
+0.0007 / −0.0007, SAME**. Train AUC at the best epoch is 0.016 lower and the post-peak holdout decays less (last epoch
+0.0025 vs the control's last epoch): the stronger affine regularises as intended but does not move the peak on this
fold. Fold 2 started 02:38.

**aug-affine-strong CLOSED (2026-09-12 04:44), folds 0,2** — fold 2 best 0.8758 @ep31 (train 0.9608), stopped ep41
vs control 0.8747 @ep17 (train 0.9119). Two label sets: f0 0.8656 / 0.8770 (+0.0007 / −0.0007), f2 **0.8758 / 0.8856
(+0.0011 / +0.0001)**; 2-fold mean 0.8707 / 0.8813 vs 0.8698 / 0.8816 (**+0.0009 / −0.0003**). Rank-pooled f0+f2: 0.8702 vs
0.8694, hard 0.7091 vs 0.7155 (-0.0064), typical 0.8827 vs 0.8810 (+0.0017), gold
0.8913 vs 0.8917 (17 studies). Per label: best Lateral Meniscus +0.0132, Contusion +0.0104; worst Fracture -0.0078,
MCL -0.0072. Per study: 634 helped / 621 hurt by >0.02. **Verdict SAME.** Mechanism reading: the
stronger affine regularises on fold 0 (train AUC at the peak 0.9552 vs 0.9708, slower post-peak decay; peak at
ep29 vs 33) and delays the peak on fold 2 (ep31 vs 17), without raising the peak; the hard cohort moved the wrong way (−0.0064) — the model is not capacity- or geometry-starved at this augmentation level. Not dead: it is a
variance-reduction-type change, the kind that has transferred to the LB (TTA), so if a 5-fold run is ever made it
should be judged on the LB, not on this 2-fold SAME.

**Submitted 2026-09-12 06:36 — 56177732: window-MIL ×1 FULL-DATA, no TTA** — `models/wmil-full-avg22-30`: wmil-mlp recipe
trained on all 4407 studies, 60-epoch OneCycle schedule stopped at 30, weights = uniform average of epochs 22–30 (training
exit 0 at 06:29, 6,306 s). No held-out score exists (in-sample fold-0 monitor of the average 0.9566 — not a score). Package
`wmilfull` (346 MB, 1 member); CPU path check vs the run's saved predictions ΔAUC 0.00000 / Spearman 1.00000; Kaggle gates
passed (fingerprint, no TTA, 1 member, 0 nulls); confirmed once in the submissions list. Compare with 56174562 (single
fold, 0.918): same runtime, so the LB difference is what training on all the data is worth. **LB 56177732 = 0.935** (scored by 07:20): +0.017 over the single fold (0.918),
−0.003 vs the 5-member ×5 no-TTA (0.938). Training one model on all 4407 studies with the epoch-22–30 weight average
recovers 85 % of what the 5-fold ensemble adds, at one-member runtime. Efficiency at maxAUC≈0.954: −0.003 AUC ≈ 3.6 min
of runtime against ~64 min projected saved vs ×5 → the full-data model is the efficiency final candidate. Local proxy
cannot see this: it has no holdout by construction.

**Augmentation screen arm 2 `aug-intensity05` (contrast/brightness/gamma jitter on 50 % of bags), fold 0 closed
2026-09-12 08:37** — best 0.8628 @ep29 (train 0.9633), stopped ep39 (0.8574 / 0.9811) vs wmil-mlp 0.8649 @ep33 (train
0.9708), last 0.8595 / 0.9869. Two label sets: **0.8628 / 0.8768 vs 0.8649 / 0.8777 → −0.0021 / −0.0009, SAME.** Tracked the
control within ±0.005 at matched epochs from epoch 13 on; slightly less overfit at the peak (train −0.0075). Fold 2
started 08:37.

**2026-09-12 14:58 — augmentation screen resumed after the user's pause (lane v8, `outputs/smoke_runs/gpu_lane_v8.sh`).**
Code change: `train_v2_folds.py --resume` now skips a fold whose resume.pt shows it had already early-stopped
(`start_ep - best_ep >= patience`); before, the loop trained one extra epoch past the stop point because the patience
check runs after an epoch, which could silently move a closed fold's result. Default behaviour for unfinished folds and
for `--full-data` runs is unchanged. Verified on the live resume: aug-intensity05 fold 0 logged "already early-stopped
at epoch 39 … not training further" and kept BEST 0.8628 @ep29; fold 2 resumed from epoch 17 (best 0.8716 @ep13).
Queue: intensity05 fold 2 → mirror05 → mixup04 → elastic05 → erase025 → cutmix05, same GPU guard (≥12 GB free, OOM retry).

**2026-09-12 15:10 — augmentation screen STOPPED by the user ("we'll do this at a later time").** Lane v9 and
`aug-intensity05` stopped at fold 2 epoch 19 (best 0.8716 @ep13, resume.pt saved); fold 0 closed at 0.8628. Remaining
queued arms never started: mirror05, mixup04, elastic05, erase025, cutmix05. Every augmentation — screened, queued, and
seen in top RSNA solutions but not implemented — plus resume commands: `docs/NEXT_STEPS_augmentation.md`.

## 2026-09-13 — 3D-lift branch (`NEXT_STEPS_3d_lift.md` is the live record): `tamaraw` (3D lift) vs `quoll` (no-geometry control)

Hypothesis: window-MIL never lets planes see each other. Placing every slot series in one header-aligned 3D frame
and learning cross-plane correspondence at the same voxel adds signal. Arms were renamed from the plan's draft names
because those names were already used: tamaraw (was saola), quoll (numbat), sifaka (hirola), serow (kouprey K2),
takahe (kouprey K1); deferred hutia (olm) and babirusa (solenodon).

**Pipeline, all verified before any learning (CPU):**
- **S1 manifest:** 20,130 slot-series; slice order equals the 2D order on 100 %; `lat_of` output identical to the 2D build.
- **S2 slice cache:** 678,385 slices, bit-identical to `dualstage_24sl_336px` on every sampled series (50 random
  studies plus the crop-skipped, non-square and decode-failure paths); 13.4 min to build.
- **S4 geometry test:** true geometry beats the wrong-study control on 199/199 studies.
- **S9 window → 3D mapping:** 20 windows re-rendered from DICOM, bit-identical.
- **Found, not fixed:** `n_distinct` is wrong for right-knee sagittal slots (reads 24 on 4,203 of 4,544; true mean 18).

**Decisions (coordinator, 2026-09-13):**
1. **Mixed-position studies** — 8 studies with series from both knees. Slots more than 100 mm from the reference
   slot's crop centre are absent in BOTH arms, and the frame is centred on the reference slot (18 slots dropped).
2. **The 151 opposite-side slot-series** in 35 studies keep the 2D cache's study-side mirroring. All sit more than
   40 mm from the midline, so none is in the 20 mm dead zone.
3. The manifest stays CSV/npz.

**S3 — frozen token dump (GPU, shared with binturong-f134):**
- Encoder: timm `vit_base_patch14_dinov2.lvd142m` @336, frozen, fp16.
- Input: a triplet around every DICOM slice, (k−1, k, k+1); right-knee sagittal reversed.
- PCA-64, label-free, fit on 2,030,325 tokens from 400 random studies (seed 2026). Explained variance 0.730
  (128 components: 0.825).
- Speed: 593 img/s alone (1.4 GB), 525–530 img/s during the dump.
- Output: `cache/lift3d_tokens_dinob_pca64/tokens.f16` [678,385, 24, 24, 64].
- The fold-0 results follow below as they complete.

**S3 acceptance (PCA probe) — FAIL.** Logistic probe on the per-slot mean token, fold 0, each representation at its
own best C (0.0005–0.2 swept): 768-d **0.7962**, PCA-128 **0.7832**, PCA-64 **0.7751**. Gaps to 768-d: PCA-64
0.0211, PCA-128 0.0130; the bar is 0.005. Stronger regularisation widened the gaps, so this is not a grid artefact.
Per the plan, S7 uses PCA-128 (`cache/lift3d_tokens_dinob_pca128/`, same PCA basis, re-dumped). The 0.013 gap is
still open. Next formulations if the lift proves representation-limited: PCA-256, or a learned projection.

**S5 Gate #0 — PASS on both views; the geometry-pooled view adds nothing over the mean token.** Residual R² gap
vs a shuffled control: (b) per-slot mean PCA-64 token **+0.0331**; (a) lifted 32³ → 4³ pooled, 24,582-d **+0.0332**.
Probe AUC 0.7773 / 0.7813. Nested blend with wmil-mlp-cv5 OOF 0.8617 → 0.8698 / 0.8699 (+0.0081 / +0.0082).
Ridge α was swept 1e2–1e7, and the candidate optima are interior. Reading: the frozen tokens hold information
window-MIL lacks, but a ridge sees no benefit from spatial layout. That question is left to the 3D CNN;
this is not a kill gate.

**S6 init-loss finding (fixed before any run was scored).** The top-k and max readouts were biased high at default
init: mean prediction 0.64 for tamaraw, 0.80 for quoll (init loss +59 %). The final layers are now zero-initialised;
init loss 0.5778 = its p = 0.5 expectation.

**S6 component overfit (64 label-diverse studies, train = eval, no augmentation, 60 epochs / 240 steps):**
- Results: tamaraw **0.9386**, quoll **0.9334**. Both miss the 0.98 bar, and both were still rising at the end.
- Not a label ceiling. A model reproducing the soft targets exactly would score AUC 1.0000. The weighted-BCE floor
  is 0.256; the final losses were 0.350 / 0.357.
- Gradients reach adapter and stem (clip rate 0 %); update/weight ratios are 1e-4 to 8e-3.
- Both arms stall at the same level despite a 240× difference in parameters (3.7 M vs 15.6 k). That points to the
  test's short schedule rather than a tamaraw-specific defect.
- **tamaraw, 200 epochs / 800 steps: PASS.** It first reaches ≥ 0.98 at epoch 103 and peaks at **0.9946** @ep189.
  Final loss 0.273 vs the 0.256 floor. On this schedule it was already 0.9484 at epoch 60, so the 60-epoch test was
  horizon-limited. The adapter → stem → 3D CNN → top-16 readout can memorise 64 studies; the component-overfit check
  is cleared by the longer run (`outputs/smoke_runs/lift3d_tamaraw_overfit64_e200/report.html`).
- quoll's 200-epoch confirmation was queued after the fold-0 screens (cancelled with the queue, see below).
- The full fold-0 runs have about 55× more optimizer steps than the overfit test, so its short-horizon limit does not
  apply to them.

**`tamaraw` fold 0, lr 1e-3 — PARTIAL, stopped at epoch 14 of 60 by user decision (underfitting). Registered as the
lr-1e-3 reference, not a verdict** (`models/tamaraw`, campaign `lift3d`).
- Config: PCA-128 tokens, 3,748,396 params, batch 16, OneCycle max_lr 1e-3, wd 0.02, slot drop 0.15, token drop 0.1,
  full grid jitter, top-16 of 512 @8³, seed 2026, LLM v2 labels + gold.
- Result: best **0.7394 @ep14** (= the last epoch run), in-epoch train 0.7451, hard **0.5352**, typical 0.7527.
- Curve: val 0.519 → 0.708 by epoch 4, flat ~0.72 over epochs 5–11 around the OneCycle peak, then 0.733 / 0.735 /
  0.739. Train tracked val within 0.01 throughout, so this is underfitting, not overfitting.
- Vs `wmil-mlp-cv5` fold 0 (0.8649): −0.1255. Vs frozen `pangolin` (0.8343): −0.0949.
- Instrumentation at stop:
  - gradient reaches every module group on every step (except step 1, the zero-init head);
  - clip rate 0.1 %, no non-finite values;
  - update/weight: trunk 4e-3–1e-2, head ~7e-4.
- Cost: 93–103 s/epoch, 4.5 GB. binturong-f134 epochs during it: 453 s / 468 s (+21 / +25 %), then 463 s (+23 %)
  after renicing to 10 / ionice 7.
- Stopped cleanly: queue → chain → trainer and workers; verified with ps / nvidia-smi.

**Retry plan (user direction 2026-09-13):**
- LR range tests for tamaraw and quoll (every baseline gets its own LR).
- Then, one GPU job at a time on fold 0:
  - `anoa`: tamaraw with only max_lr changed.
  - `quoll` at its own LR: the diagnostic control.
    - Near pangolin (~0.83) → the 3D network is the bottleneck.
    - Also ~0.73 → the token pipeline is.
  - `bongo`: anoa + 16³ readout (top-128 of 4,096, same volume fraction) + regularisation halved + head lr ×10. A
    "does anything fix underfitting" probe, to be split only if it helps. The head ×10 group went here, not into
    anoa, so anoa remains a pure LR change.
- Promotion bar +0.004; no fold-2 launch.

**LR range tests (fold-0 train split, batch 16, augmentation on, 400 steps, lr 1e-5 → 1e-1) — tamaraw's lr was not
too low.**
- **Built-in rule unusable.** It picked tamaraw 6.9e-3 and quoll 5.7e-4. Its "steepest descent" (1.8e-5) was EMA
  warm-up, and tamaraw's loss minimum sat on a high-lr plateau where the gradient norm had fallen to 0.25× its
  pre-onset level. That looks like collapse toward the label prior, not an optimum.
- **Robust re-analysis** (`scripts/lift3d_lr_range_analyze.py`): 41-step moving-average loss after a 60-step skip,
  local slope vs log lr, instability onset = loss rise / gradient-norm spike / non-finite gradient. Median over 5
  estimator settings.
- **tamaraw:** steepest 4e-5–1e-4; onset 9.4e-4–1.9e-3 (gradient norm 0.2 → 0.9 at 2–3e-3); **chosen 2.3e-4**.
  The underfitting run at 1e-3 sat at the onset.
- **quoll:** steepest 3e-4–5e-4; onset 1.3e-3–4.4e-2 (loss 0.62 at 0.1, 2 non-finite gradients at ≥ 6.4e-2);
  **chosen 8.9e-4**.
- **CORRECTION (found 2026-09-13 21:3x while automating the rule): quoll's lr was not the median.** Its 5
  suggestions were 6.4e-4 / 9.7e-4 / 1.0e-3 / 1.0e-3 / 8.9e-4, so the median is **9.7e-4**
  (`lift3d_lr_range_analyze.py --sensitivity` gives 9.65e-4). 8.9e-4, the fifth setting's value, was used by
  mistake.
  - quoll fold 0 therefore ran at a max_lr 8 % below the rule. That is inside the suggestion spread
    (6.4e-4–1.0e-3), so no material effect is expected on its 0.8002; this has not been measured.
  - quoll-f2 keeps 8.9e-4 so both quoll folds share one config.
  - tamaraw's 2.3e-4 was the correct median (suggestions 2.9 / 2.9 / 1.2 / 1.2 / 2.3e-4), re-verified by the
    analyzer.
- **Consequence:** `anoa` tests a ~4× lower max_lr, following the spec (range-test value). A higher lr is
  contraindicated by the sweep and was not run. If anoa fails to beat 1e-3, a direct 3e-3 arm would settle the
  high side.
- **Caveats:** a 400-step sweep confounds lr with training progress; batch-16 loss noise is about ±0.05.
- Curves: `outputs/lift3d/lr_range_{tamaraw,quoll}{,_analysis}.png`. Queue: anoa → quoll → bongo (bongo body lr
  2.3e-4, head ×10).

**`markhor` added (coordinator, 2026-09-13): tamaraw with ONLY max_lr 3e-3** (OneCycle pct_start 0.15, clip 5, all
else as tamaraw).
- Why: the user asked for a higher-lr retry, and the range test alone should not settle the high side.
- Queue: anoa → markhor → quoll → bongo.
- From markhor on, each epoch also logs:
  - the val logit spread per label (mean / min / per label), which detects collapse to the label mean;
  - the epoch's pre-clip gradient norms: median, p95, non-finite count, clip rate.
- To be reported side by side with anoa (2.3e-4) and tamaraw (1e-3, partial).

**anoa early-epoch diagnosis (coordinator check at epoch 4–5, from existing logs): a slow start, not a collapse or
a stall.**
- Epochs 1–4: val 0.530 → 0.482, val probability std ≈ 0.0000, so every study got the same prediction. Head
  gradient 0.18–0.28 (healthy); adapter/stem gradient ~1e-4; update/weight trunk 7e-5 → 2.6e-4, head 3e-5 → 9e-5.
  Loss fell steadily 0.532 → 0.497.
- Epoch-1 checkpoint: per-label val logit std 0.001–0.27 (mean 0.12); mean predicted probability already moving
  from 0.5 toward prevalence (mean |p − prevalence| 0.097). Only per-label offsets were being learned.
- Epoch 5: breakout. Val **0.6691**, probability std 0.0265, adapter/stem gradient 3–4e-4, trunk update/weight
  2.1e-3.
- Mechanism: the zero-initialised output layer passes gradient upstream only in proportion to its own weights,
  which grow ∝ lr, so the dead phase lasts ∝ 1/lr.
- tamaraw (1e-3) showed the same phase and broke out at epoch 3, at cumulative lr 0.082. anoa broke out at epoch 5,
  cumulative lr 0.063. The two match on cumulative lr: at ~0.035–0.037, tamaraw (ep2) had 0.563 and anoa (ep4)
  0.482, both with spread 0.
- Verdict: healthy slow start, let it run. Remedies for later arms, not applied to anoa:
  - head lr ×10 (already in bongo);
  - small nonzero head init (std ~1e-3), a candidate separate arm.
- **Queue reordered 18:05 (coordinator): anoa → quoll → markhor → bongo.** anoa tracks tamaraw at 4× lower lr
  (ep7 0.7183 vs 0.7176, ep8 0.7198 vs 0.7207), so lr is not what sets the ~0.72 plateau. quoll now runs first; it
  locates the ceiling (3D network vs token/readout pipeline).
- **anoa leaves the plateau after ep14:** 0.7289 @ep14 (tamaraw was stopped at 0.7394 @ep14), then 0.7427 @ep16,
  0.7684 @ep20, 0.7875 @ep25, **0.8024 @ep32** (hard 0.6364), still rising. So "a 4× lr change did not move the
  plateau" held only up to ep14. The stopped tamaraw run is confounded beyond that point.
- **tamaraw 1e-3: full rerun, not resume.** The trainer has no mid-fold resume, and `best.pt` stores no
  optimizer / scheduler / scaler / RNG state. The partial run was moved to `models/tamaraw-partial-ep14/` and
  re-registered (LEADERBOARD row renamed). The rerun goes to `models/tamaraw`: same config and seed, not
  bit-identical (head in its own AdamW group at ×1; cuDNN nondeterminism).
- Queue: anoa → quoll → markhor → tamaraw → bongo.

**`anoa` fold 0 — FINISHED (60 epochs, `models/anoa`, campaign `lift3d`): best 0.8169 @ep55.**

Config: tamaraw with ONLY OneCycle max_lr 2.3e-4 (the LR-range-test value). Everything else as tamaraw: PCA-128
tokens, 32³ @ 4.5 mm grid, 3D CNN, top-16 of 512 @8³, batch 16, wd 0.02, slot drop 0.15, token drop 0.1, full
jitter, patience 10, seed 2026, LLM v2 labels + gold.

| metric | value |
|---|---|
| best val (fold 0 holdout) | **0.8169 @ep55** |
| last val | 0.8167 @ep60 |
| train, clean pass with the best checkpoint | 0.8852 |
| train, in-epoch at the best epoch | 0.8709 |
| hard / typical | **0.6545 / 0.8297** |
| wall time | 5,918 s (~99 s/epoch), 4.4 GB |

- **Curve:**
  - epochs 1–4: dead start from the zero-init head (spread 0);
  - epochs 5–14: plateau at 0.72–0.73, identical to tamaraw at 1e-3 (0.7289 vs 0.7394 at ep14);
  - epochs 15–31: steady climb as OneCycle decays (0.7427 @16, 0.7684 @20, 0.7975 @30, 0.8003 @31);
  - epochs 32–49: slow gains to 0.8161;
  - epochs 50–60: flat (slope over the last 10 epochs +3e-5 / epoch).
  - Best is not the last epoch and val did not decline, so the horizon was adequate: the run ended on a plateau,
    not mid-climb.
- **No collapse:** at the best checkpoint the mean per-label val logit std is 1.03 (min 0.645); mean |mean p −
  prevalence| is 0.072.
- **Vs `wmil-mlp-cv5` fold 0 (0.8649): −0.0480.** Behind on all 12 labels; worst MCL −0.086, Effusion −0.064,
  Synovitis −0.064, Fracture −0.063.
- **Vs `pangolin` (frozen DINOv2-B window-MIL, 0.8343): −0.0174.**
  - Ahead on Lateral Meniscus +0.030, ACL +0.018, Medial Meniscus +0.003.
  - Behind on Effusion −0.075, MCL −0.058, Synovitis −0.056, Contusion −0.029, Baker's −0.019.
  - The 3D lift is competitive on the meniscus/ligament labels a frozen 2D head handles least well. It trails on
    the diffuse labels (effusion, synovitis).
- **Vs `tamaraw-partial-ep14` (lr 1e-3, stopped at ep14, 0.7394): +0.0775.** Confounded: the 1e-3 run never
  reached the lr-decay phase where anoa's gain happened. The full 1e-3 rerun (`tamaraw`) is queued.
- **GPU sharing:** binturong-f134 epochs 13–24 during anoa: 459–469 s (+22 to +25 %).
- **Harness bug found and fixed:** the run crashed after `fold_done.json` in the summary path (`relative_to` on
  the relative `--tokens` path), leaving no `scores_folds.json`.
  - Fold results were unaffected.
  - Fixed with `os.path.relpath`; anoa was finalized by a no-training re-invocation.
  - `quoll` had already started with the old code and needs the same finalize step when it ends.
- **Not a verdict:** single fold, a first formulation of a substantive change. Forensics (geometry shuffle, slot
  drop, eval path) run on the best arm after the queue.

**Policy (coordinator, 2026-09-13 19:5x): one-cycle arms run the full horizon; patience off; val-optimal checkpoint
still shipped.**
- Why: on a 60-epoch OneCycle, patience 10 stops arms at the plateau before the lr-decay gains (anoa gained
  +0.08 over epochs 15–31). Different stop points would also confound the arms.
- quoll (lr 8.9e-4) was stopped after epoch 21 and restarted with `--patience 60`. Its partial run is kept for
  audit at `outputs/lift3d/quoll_patience10_partial{/,.log}` (not registered); best there was 0.7952 @ep21, and
  0.79 was reached at ep15.
- markhor, tamaraw (rerun) and bongo are also queued with `--patience 60`.
- anoa ran the full 60 epochs under patience 10 because it never fired, so its horizon matches.

**`quoll` fold 0 — FINISHED (60 epochs, patience off, `models/quoll`, campaign `lift3d`): best 0.8002 @ep44.**

Config: the no-geometry control. Same frozen DINOv2-B PCA-128 tokens and slot presence as anoa; per-slot
Linear(128→32) + slot embedding → per-token MLP(32→64→12) → per-series mean of the top-1.2 % token probabilities →
max over slots. OneCycle max_lr 8.9e-4 (its own range test), batch 16, wd 0.02, slot drop 0.15, token drop 0.1,
seed 2026, LLM v2 labels + gold. 27,852 params.

| metric | value |
|---|---|
| best val | **0.8002 @ep44** |
| last val | 0.7990 @ep60 (slope over the last 15 epochs −1e-5) |
| train, clean pass with the best checkpoint | 0.8823 |
| train, in-epoch at best | 0.8631 (train − val gap 0.063) |
| hard / typical | **0.6307 / 0.8145** |
| wall time | 4,546 s |

- **Curve:** fast start (0.726 @5, 0.771 @10, 0.794 @15), near-flat from ep15, peak 0.8002 @44, gently declining
  after.
- Epochs 1–21 were bit-identical to the patience-10 partial, so the restart reproduced it exactly.
- **Collapse check at best:** val logit std mean 0.939 (min 0.661); gradient norm median 0.27 / p95 0.44; clip
  rate 0; no non-finite steps.

**anoa (3D lift, 2.3e-4) vs quoll (no geometry, 8.9e-4), fold 0, same 881 studies:**

| | anoa | quoll | Δ anoa − quoll |
|---|---|---|---|
| macro AUC | 0.8169 | 0.8002 | **+0.0167** |
| hard cohort | 0.6545 | 0.6307 | **+0.0238** |
| typical | 0.8297 | 0.8145 | +0.0152 |
| clean train | 0.8852 | 0.8823 | +0.0029 |

- **Promotion ladder:** +0.0167 is 3.8× the ~0.0044 one-fold same-seed noise and above the +0.004 bar →
  **qualifies for fold 2. NOT launched (coordinator: report and stop).**
- **Where geometry helps, per label:** ACL +0.052, Medial Meniscus +0.052, Lateral Meniscus +0.043, PF OA +0.038,
  Medial OA +0.037, Lateral OA +0.031, Baker's +0.022.
- **Where it hurts:** Effusion −0.050, Synovitis −0.025, MCL −0.006; flat on Contusion and Fracture.
- **Reading:** the lift pays on structures defined by where they sit across planes (cruciate, menisci,
  compartments). It costs on diffuse fluid findings, which the per-token max readout already captures from any
  single plane.
- **Per study:** mean rank-delta toward the truth +0.0073, median −0.0003, 49.8 % of studies helped. The gain is
  label-concentrated and symmetric across studies; no study group carries it.
  - Most helped: …8556099719, …5816463426, …8012829166.
  - Worst hurt: …3525200849, …0270551224, …0293737650.
  - None of the named studies is in the hard cohort.
- **Decorrelation:** residual correlation with wmil-mlp-cv5 is 0.875 for anoa and 0.877 for quoll; Spearman of
  predictions anoa ~ wmil 0.703. The lift does not buy a more decorrelated error structure against production.
- **Ceiling diagnosis** (the question quoll was queued for):
  - quoll landed at **0.8002**, between the two predicted outcomes (~0.83 → the 3D net is the bottleneck; ~0.73 →
    the token pipeline is).
  - Vs frozen `pangolin` (768-d window-MIL on the same frozen encoder, 0.8343): quoll **−0.0341**, behind on all
    12 labels. So the PCA-128 token cache plus the per-token top-k readout cost ~0.03. That is consistent with
    the S3 probe gap (768 → 128: −0.013 on a linear mean-token probe) plus readout differences.
  - The 3D lift recovers about half of that (+0.0167 over quoll). Both the token pipeline and the 3D network sit
    below pangolin.
- **Next formulations** (none launched):
  - `sifaka`: fine-tuned wmil tokens instead of frozen ones;
  - a wider token cache (PCA-256, or 768-d on a slice subset);
  - a quoll variant with pangolin's window readout, to split PCA loss from readout loss.
- Queue continues: markhor (3e-3, started 21:13:33) → tamaraw (1e-3 rerun) → bongo.

**`markhor` fold 0 — FINISHED (60 epochs, patience off, `models/markhor`, campaign `lift3d`): best 0.8417 @ep42.
Best 3D arm so far.**

Config: tamaraw with ONLY OneCycle max_lr **3e-3** (the user's higher-lr retry; pct_start 0.15, clip 5). Everything
else as tamaraw/anoa: PCA-128 tokens, 32³ @ 4.5 mm grid, 3D CNN, top-16 of 512 @8³, batch 16, wd 0.02, slot drop
0.15, token drop 0.1, full jitter, 4 workers, seed 2026, LLM v2 labels + gold. 3,748,396 params.

| metric | value |
|---|---|
| best val | **0.8417 @ep42** |
| last val | 0.8365 @ep60 (slope over the last 10 epochs −1.1e-4 / epoch: mild post-peak decline) |
| train, clean pass with the best checkpoint | 0.9296 |
| train, in-epoch at best | 0.9051 (train − val gap 0.063) |
| hard / typical | **0.7001 / 0.8507** |
| wall time | 6,808 s, median 114 s / epoch, of which **744 s paused** (see GPU sharing) |

- **Curve:** 0.716 @5, 0.743 @10, 0.782 @15, 0.810 @20, 0.832 @30, **0.8417 @42**, 0.838 @50, 0.8365 @60.
  - The ~0.72 plateau lasted only to ep10, versus ep14 for anoa.
  - It climbed through the lr decay and peaked before the end of the schedule, so the horizon was adequate.
- **Health at best:** val logit std mean 1.172 (min 0.709), no collapse; gradient norm median 0.108 / p95 0.169;
  clip rate 0; 0 non-finite gradients; 0 skipped steps.

| vs | overall | hard | notes |
|---|---|---|---|
| anoa (lr 2.3e-4) | **+0.0247** | **+0.0456** | per study: mean +0.0092, median +0.0130, 57.3 % helped |
| quoll (no geometry, lr 8.9e-4) | +0.0415 | +0.0694 | per study: mean +0.0165, median +0.0187, 58.9 % helped; **lr-confounded, see below** |
| `pangolin` (frozen 768-d window-MIL, 0.8343) | **+0.0074** | – | first lift3d arm above the frozen 2D reference |
| `wmil-mlp-cv5` fold 0 (0.8649) | −0.0233 | – | |

- **Per label vs pangolin:**
  - Ahead: Fracture +0.034, PF OA +0.034, Lateral Meniscus +0.031, Medial Meniscus +0.030, ACL +0.020, Medial OA
    +0.016, Lateral OA +0.008.
  - Behind: Baker's −0.026, Synovitis −0.025, Effusion −0.019, MCL −0.010, Contusion −0.005.
- **Per label vs anoa:** up on 10 of 12. Largest: Effusion +0.056, MCL +0.048, Fracture +0.042, PF OA +0.039,
  Synovitis +0.031. Baker's −0.008 is the only clear loss. The higher lr recovered much of anoa's deficit on the
  diffuse labels.
- **Per study:**
  - vs anoa: the gain is broad, not a few studies.
    - Most helped: …9830673843 (hard cohort), …6907169581, …2753922967.
    - Worst hurt: …0941789021, …3295694739, …4283666904.
  - vs quoll:
    - Most helped: …9816364091, …2477328450, …2821643665.
    - Worst hurt: …4765204905, …6948913437, …5035013133.
- **Decorrelation:** residual correlation with wmil-mlp-cv5 is 0.880 (anoa 0.875, quoll 0.877); Spearman of
  predictions markhor ~ wmil 0.711. More accurate, not more decorrelated.
- **GPU sharing (coordinator pre-approval):**
  - binturong-f134 fold 3 epochs 9 / 10 ran 476 / 471 s with markhor on the card.
  - `scripts/lift3d_gpu_guard.py` then applied an external **SIGSTOP / SIGCONT duty cycle of 8 s paused per 60 s**
    to markhor's main process from 21:33:33 (≈ep12) to the end.
  - Totals: 93 cycles, **744 s paused** of 6,808 s wall. markhor's epochs went from 97–104 s to 105–120 s.
  - binturong epochs under the cycle: 452–469 s (all ≤ 470); no escalation to 15/60 was needed.
  - Pausing does not change the optimisation, but markhor's reported wall time includes the pauses.
- **CORRECTION to the LR-range reading.** The range test's suggestion (anoa's 2.3e-4) is beaten by +0.0247 at
  3e-3, which the sweep had labelled past the instability onset.
  - Lesson: a 400-step sweep on this architecture under-picks max_lr; treat it as a floor and settle the high
    side with a direct run.
  - Consequence for the control: quoll's range-tested 8.9e-4 may also be too low, so markhor − quoll (+0.0415) is
    lr-confounded. A quoll run at a higher max_lr is needed before quoting a geometry value at the best lr.
    anoa − quoll (+0.0167, both range-tested) remains the cleaner, smaller estimate.
- **Consequence for fold 2:** by the fold-2 waiter's rule (≥ anoa + 0.004), the 3D fold-2 run is **`markhor-f2` at
  3e-3**, unless the running tamaraw rerun (1e-3) ends above 0.8417.
- **Not a verdict:** single fold; fold 2 is queued. Forensics (geometry shuffle, slot drop, eval path) run on the
  best arm once the queue completes.

**`pudu` queued (coordinator, 2026-09-13 23:3x): quoll with ONLY OneCycle max_lr 3e-3.**
- Why: markhor showed the range test under-picks max_lr, so the no-geometry control must be tuned the same way
  before any geometry value is quoted.
- Everything else as quoll: fold 0, 60 epochs, patience off, seed 2026, same GPU rules.
- Queue (single waiter `outputs/lift3d/queue_after_tamaraw.sh`, replacing the three chained waiters):
  tamaraw rerun (running) → **pudu** → bongo → fold-2 pair → margay.
- **Fold-2 lr rules, decided at launch and logged in `outputs/lift3d/arm_queue.log`:**
  - 3D arm: markhor (3e-3) unless tamaraw (1e-3) beats 0.8417; anoa only if neither clears anoa + 0.004.
  - quoll-f2: whichever of quoll (8.9e-4) / pudu (3e-3) scored higher on fold 0, any margin.
- **Once pudu finishes, report:** geometry value = best 3D arm − best quoll-family arm on fold 0 (overall / hard /
  per-study median / per label), next to anoa − quoll (+0.0167).
- **GPU guard scope widened:** `scripts/lift3d_gpu_guard.py --match` now covers every lift3d / margay trainer (was 3D
  arms only), so pudu, quoll-f2 and margay get the same duty-cycle rule. Restarted while idle (tamaraw at 0/60).
- **Memory:** lesson saved as `lr-range-test-underpicks.md`.

**`zorilla` queued (coordinator, 2026-09-13 23:2x): margay with ONLY max_lr = max(3e-3, 3 × margay's range-test lr).**
- Why: margay's lr comes from the same kind of range test that under-picked max_lr for the lift3d nets.
- Fold 0, 60 epochs, patience off, same GPU guard; probes after.
- Queued by `outputs/lift3d/queue_zorilla.sh`, a second waiter behind the main queue (whose last step is margay fold
  0 + probes). The running main queue script was not edited.
- The lr is computed at launch and logged to `arm_queue.log`; zorilla is skipped with a logged reason if margay's
  range-test analysis does not exist.
- margay's PCA-loss vs readout-loss reading uses the better of margay / zorilla, and both are reported.

**`bongo` redefined before it ran (coordinator, 2026-09-13 23:4x).**
- Old definition: anoa + 16³ readout + halved regularisation + head lr ×10, at anoa's 2.3e-4. markhor showed that
  base lr is too low, so bongo would have measured changes against a mistuned baseline.
- **New definition:** markhor + 16³ readout (stage2 + upsampled stage3, top-128 of 4,096, the same 3.1 % volume as
  top-16 of 512) + halved regularisation (token drop 0.05, slot drop 0.075, grid jitter ×0.5).
  - OneCycle max_lr 3e-3, pct_start 0.15, **head lr ×1**. The ×10 head group was a fix for slow head updates at
    low lr and would put the head at 3e-2.
  - Everything else as markhor: PCA-128, batch 16, wd 0.02, 4 workers, 60 epochs, patience off, seed 2026.
  - **Control: markhor (0.8417).**
  - A two-change probe, split only if it helps.
  - The name is unchanged because the arm had not run.
- lr rule: follows the 3D lr decision (markhor's 3e-3 unless the tamaraw rerun beats 0.8417 → 1e-3), computed after
  pudu and logged in `arm_queue.log`.
- Queue waiters replaced (the running script held the old bongo args): `queue_after_tamaraw_v2.sh`, with
  `queue_zorilla.sh` re-chained on its PID.
- GPU sharing: binturong-f134 epoch 13 = 469 s (+25.1 %) with anoa running. The contention is GPU compute
  (binturong 55–96 %, anoa 13–40 % in pmon), not CPU (load 2.7 / 32 cores), so renice / taskset cannot reduce it.

**`tamaraw` fold 0 (lr-1e-3 rerun): FINISHED 2026-09-14 00:58.** 60 epochs, patience off, `models/tamaraw`, campaign `lift3d`.
- **Result:** best **0.8074 @ep52** (last 0.8068, slope over the last 10 epochs ≈ 0). Hard 0.6387, typical 0.8225,
  clean train at the best checkpoint 0.8889. Wall time 6,653 s.
- **Config:** identical to `tamaraw-partial-ep14`: PCA-128 tokens, 32³ grid, top-16/512, OneCycle max_lr 1e-3,
  pct_start 0.15, head lr ×10, wd 0.02, clip 5, batch 16, slot drop 0.15, token drop 0.1, jitter ×1, 4 workers,
  seed 2026. Only patience changed (60).
- **Reproducibility:** val and train AUC over epochs 1–14 match the stopped partial exactly (max |Δ| = 0.0), so the
  partial and this run are the same trajectory.
- **Curve:** 0.7136 @ep5, 0.7217 @ep10, 0.7394 @ep14, 0.7544 @ep20, 0.7843 @ep30, 0.8000 @ep40, 0.8074 @ep52.
  - This is the same slow shape as anoa: a plateau around 0.72, then a climb during the lr decay.
  - At the best epoch: val logit std mean 1.05 (min 0.63, not collapsed), grad-norm median 0.24 (p95 0.37),
    clip rate 0, no non-finite gradients, no skipped steps.
- **Fold-0 lr sweep for the 3D arm (one seed each):** 2.3e-4 → 0.8169 (anoa), **1e-3 → 0.8074**, 3e-3 → 0.8417
  (markhor). The ordering is **not monotonic**.
  - tamaraw − anoa = −0.0095. That is about 2× the ~0.0044 one-fold noise measured on wmil, and that noise estimate
    comes from a different model family.
  - A one-seed sweep cannot tell whether the dip is real or seed variance. A second seed at 1e-3 would settle it.
  - The conclusion that matters is unaffected: 3e-3 is best by ≥ +0.025 over both lower lrs.
- **Per label vs markhor:** tamaraw is lower on all 12 labels.
  - Largest gaps: MCL −0.110 (0.6883), Fracture −0.065, Lateral OA −0.038, Effusion −0.035, Lateral Meniscus −0.034,
    Medial OA −0.034.
  - Smallest gaps: ACL −0.008, Baker's −0.012.
  - vs anoa it is mixed: better on PF OA +0.021, Effusion +0.020, Synovitis +0.016; worse on MCL −0.061 and Lateral
    Meniscus −0.033.
- **3D lr decision:** unchanged, because tamaraw (0.8074) < markhor (0.8417).
  - bongo runs at 3e-3 against the markhor control.
  - The 3D fold-2 arm is `markhor-f2`.
  - `queue_after_tamaraw_v2.sh` logs the decision after pudu.
- **GPU sharing:** binturong-f134 fold-3 epochs 24–26 took 469 / 468 / **473 s** with tamaraw unthrottled.
  - The guard applied the 8 s/60 s duty cycle at 23:35:53, during tamaraw epoch 17.
  - After that, binturong epochs ran 440–448 s (fold 3 epochs 27–32, fold 4 epochs 2–5).
  - tamaraw was paused for 656 s in total over 82 cycles. Its epochs went from 99.6 s (ep1–15) to 112.9 s (ep16–60).
  - The guard reset to off when tamaraw exited, and pudu starts unthrottled.
- **Queue:** pudu started at 00:59:02 (`--arm quoll --lr 3e-3`).

**`pudu` fold 0: FINISHED 2026-09-14 02:14.** 60 epochs, patience off, `models/pudu`, campaign `lift3d`.
- **Config:** quoll with ONLY OneCycle max_lr 3e-3 (quoll 8.9e-4). Otherwise the same: PCA-128 tokens, per-slot
  adapter + per-token MLP, top-1.2 % per series → max over slots, pct_start 0.15, wd 0.02, clip 5, batch 16, 4 workers,
  seed 2026. It is the geometry control tuned the same way as markhor.
- **Result:** best **0.8082 @ep22**, last 0.8052. Hard 0.6602, typical 0.8190, clean train at the best checkpoint
  0.8731. Wall time 4,528 s (74.5 s per epoch).
- **Curve:** 0.6426 @ep1, 0.7613 @ep5, 0.7939 @ep10, 0.8032 @ep20, **0.8082 @ep22**, then flat: 0.8028 @ep25,
  0.8022 @ep30, 0.8057 @ep40, 0.8052 @ep60.
  - In-epoch train kept rising (0.843 @ep22 → 0.900 @ep60). Validation loss was lowest at ep22 (0.442) and was
    0.444 at ep60.
  - This is mild overfitting on a plateau, not a collapse.
  - The ep22 best sits about +0.003 above its neighbours, so part of it may be selection luck on this fold.
    markhor's best was selected the same way.
- **Trained properly:** at the best epoch, val logit std mean 0.95 (min 0.64); grad-norm median 0.18 (p95 0.29);
  clip rate 0.
  - 3 non-finite gradient steps over 60 epochs, handled by the AMP GradScaler skip.
- **lr effect on the control: pudu − quoll = +0.0080** (hard +0.0296, typical +0.0046, per-study median +0.0032).
  - That is small next to the 3D net's lr gain (markhor − anoa = +0.0247).
  - So the higher lr mostly helps the geometry model, not the token readout.
- **Geometry value at matched lr (both arms at 3e-3): markhor − pudu.**
  `outputs/lift3d/fold0_compare_markhor_vs_pudu.json`

  | comparison | overall | hard | typical | per-study median (mean, % helped) | resid. corr with wmil (3D / control) |
  |---|---|---|---|---|---|
  | **markhor − pudu** (3e-3 vs 3e-3) | **+0.0334** | **+0.0398** | +0.0316 | **+0.0097** (+0.0127, 55.6 %) | 0.880 / 0.878 |
  | anoa − quoll (range-test lrs) | +0.0167 | +0.0238 | +0.0152 | −0.0003 (+0.0073, 49.8 %) | 0.875 / 0.877 |
  | markhor − quoll (lr-confounded) | +0.0415 | +0.0694 | +0.0362 | +0.0187 (+0.0165, 58.9 %) | 0.880 / 0.877 |

  - **Per label, markhor − pudu:** ACL +0.058, MCL +0.025, Medial Meniscus +0.073, Lateral Meniscus +0.042,
    Medial OA +0.047, Lateral OA +0.020, PF OA +0.060, Effusion −0.001, Synovitis +0.015, Baker's −0.006,
    Contusion +0.008, Fracture +0.062.
  - Compared with anoa − quoll: Effusion (−0.050) and Synovitis (−0.025) are no longer losses, and MCL (−0.006 → +0.025)
    and Fracture (+0.003 → +0.062) now gain.
  - Structural labels (cruciate, menisci, compartments) gain at both lrs.
- **Reading:**
  - At matched lr the lift adds +0.0334 on fold 0, 7.6× the ~0.0044 one-fold noise, and the gain is no longer
    carried by a minority of studies (per-study median positive, 56 % helped).
  - It does not make the model's errors more different from wmil: residual correlation 0.880 vs 0.878.
  - Caveats:
    - One fold and one seed.
    - 3e-3 is not proven optimal for either arm.
    - Both bests are val-selected on the same fold.
- **Fold-2 decision** (logged 02:14:50): 3D arm `markhor-f2` at 3e-3; `quoll-f2` at **3e-3**, because pudu 0.8082 >
  quoll 0.8002. `quoll-f2` therefore has pudu's config; the name was kept as the coordinator specified.
- **GPU sharing:** binturong-f134 fold-4 epochs 7–16 took 415–419 s with pudu running, so the duty cycle stayed off.
  bongo started at 02:14:50 (lr 3e-3, head ×1, init loss 0.5039 = p=0.5 expectation).

**`bongo` fold 0: FINISHED 2026-09-14 03:52.** 60 epochs, patience off, `models/bongo`, campaign `lift3d`, control `markhor`.
- **Config diff vs markhor (two changes):**
  - 16³ readout: stage2 features plus upsampled stage3, top-128 of 4,096 voxels, the same 3.1 % volume as top-16/512.
    Params 3,760,588 vs 3,748,396.
  - Halved regularisation: token drop 0.05 (0.1), slot drop 0.075 (0.15), grid jitter ×0.5.
  - Everything else identical: PCA-128 tokens, OneCycle max_lr 3e-3, pct_start 0.15, head lr ×1, wd 0.02, clip 5,
    batch 16, 4 workers, seed 2026.
- **Result:** best **0.8400 @ep34**, last 0.8206. Hard 0.6735, typical 0.8519, clean train at the best checkpoint
  0.9218. Wall time 5,826 s (96.1 s per epoch).
  - The GPU duty cycle was never applied. binturong finished at 03:45 and the guard exited.
- **vs markhor** (`outputs/lift3d/fold0_compare_bongo_vs_markhor.json`):

  | | overall | hard | typical | per-study median (mean, % helped) | resid. corr with wmil |
  |---|---|---|---|---|---|
  | bongo − markhor | **−0.0016** | **−0.0266** | +0.0012 | +0.0008 (−0.0005, 50.9 %) | 0.883 vs 0.880 |

  - Per label: ACL +0.013, MCL −0.004, Medial Meniscus −0.013, Lateral Meniscus +0.010, Medial OA −0.016,
    Lateral OA −0.010, PF OA −0.016, Effusion +0.004, Synovitis +0.008, Baker's +0.024, Contusion +0.006,
    Fracture −0.025.
  - The largest per-study deltas are symmetric (+0.275 … −0.232) and none of the top 5 in either direction is in
    the hard cohort.
- **Curve (bongo / markhor val):**

  | epoch | 5 | 10 | 15 | 20 | 25 | 30 | 34 | 40 | 42 | 50 | 60 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | bongo | 0.7191 | 0.7699 | 0.7977 | 0.8213 | 0.8321 | 0.8314 | **0.8400** | 0.8306 | 0.8300 | 0.8235 | 0.8206 |
  | markhor | 0.7160 | 0.7434 | 0.7822 | 0.8095 | 0.8243 | 0.8320 | 0.8395 | 0.8396 | **0.8417** | 0.8378 | 0.8365 |

  - bongo learns faster (+0.027 @ep10), peaks earlier and decays 0.019 by ep60; markhor decays 0.005.
  - In-epoch train is higher throughout (0.959 vs 0.933 @ep60).
  - Minimum validation loss is the same (0.4237 @ep34 vs 0.4235 @ep39), but bongo's rises faster afterwards
    (0.4358 vs 0.4286 @ep60).
  - Mean val over ep30–60: 0.8272 vs 0.8375. Epochs ≥ 0.835: 5 vs 29. Mean of the top-5 epochs: 0.8372 vs 0.8403.
  - So bongo's best is a narrower peak, and the val-optimal checkpoint hides a less stable model.
- **Trained properly (nn-forensics):**
  - Init loss equals the p=0.5 expectation.
  - At the best epoch: val logit std 1.15 (min 0.68), close to markhor's 1.17 / 0.71. grad-norm median 0.11
    (p95 0.17), identical to markhor. Clip rate 0. 2 non-finite steps, the same as markhor.
  - It is not collapsed and not undertrained. It fits faster and overfits sooner.
- **Reading:** no gain on fold 0 (−0.0016 overall, inside the ~0.0044 noise), and the hard cohort is worse (−0.027).
  - The earlier peak and faster decay match what halving the regularisation should do. The readout change cannot
    be separated from it in this run.
  - Per the plan, the two changes are not split, because the probe did not help.
  - The next formulation to try, if the coordinator wants the readout question answered, is the 16³ readout alone
    at markhor's full regularisation. It is not queued.
- **Queue:** `markhor-f2` started at 03:52:17 (fold 2, lr 3e-3, init loss 0.4990 = p=0.5 expectation).

**`kagu` launched (coordinator, 2026-09-14 03:5x): markhor with ONLY the 16³ readout.**
- **Config diff vs markhor:** `--readout 16 --topk 128` only. Token drop 0.1, slot drop 0.15, jitter ×1, lr 3e-3,
  head ×1, PCA-128, batch 16, 4 workers, fold 0, 60 epochs, patience 60, seed 2026. **Control: markhor (0.8417).**
- **Why:** bongo (−0.0016, hard −0.027) combined this readout with halved regularisation, and its early peak and decay
  point at the regularisation. The finer readout has its own mechanism (small structures such as menisci and
  ligaments cover a few 4.5 mm voxels), so the question is split rather than left open.
- **Parallel run:** launched 03:56:51, in parallel with markhor-f2, by `outputs/lift3d/launch_kagu.sh` (waits for 3
  markhor-f2 epochs, requires card < 20 GB).
  - Coordinator limits: ≤ 30.5 GB total, markhor-f2 slowdown ≤ ~40 %, otherwise run kagu after quoll-f2.
  - markhor-f2 epoch times: 79 / 79 / 79 s alone → 94 / 108 s during kagu's start-up (verify_fusion_package.py from
    another lane was also using ~12 cores) → 81 / 67 s.
  - kagu: 111 / 100 / 67 / 67 s per epoch. Card 11.2 GB, GPU utilisation 48 %.
  - Kept in parallel.
- **Deviation: kagu runs at nice 15, not 10.**
  - Cause: the launcher shell inherited nice 5 from the tool's background shell, and `nice -n 10` adds to it.
  - `renice -n 10` was denied, because a non-root user cannot lower niceness.
  - Left as is: nice 15 only makes kagu yield CPU to markhor-f2, and it does not change results, since scheduling
    does not enter the seeded computation.
  - ps check at 04:03: markhor-f2 PID 1770318 at NI 10, kagu PID 1774001 at NI 15, 4 DataLoader workers each.

**`markhor-f2` (fold 2): FINISHED 2026-09-14 05:02.** 60 epochs, patience off, `models/markhor-f2`, campaign `lift3d`.
- **Config:** identical to markhor (PCA-128, 32³ grid, top-16/512, OneCycle max_lr 3e-3, pct_start 0.15, head ×1,
  wd 0.02, clip 5, batch 16, slot drop 0.15, token drop 0.1, jitter ×1, seed 2026), on frozen fold 2 (train 3,470 /
  val 937). Wall time 4,198 s (69.1 s per epoch). No duty cycle; it ran in parallel with kagu from ep3.
- **Result:** best **0.8250 @ep55**, last 0.8248 (slope over the last 10 epochs ≈ 0). Hard 0.5990 (86 studies),
  typical 0.8397, clean train at the best checkpoint 0.8689.
- **Against references on the same 937 studies (overall / hard / typical):**

  | run | fold 2 | fold 0 | fold 2 − fold 0 |
  |---|---|---|---|
  | **markhor(-f2)** | **0.8250 / 0.5990 / 0.8397** | 0.8417 / 0.7001 / 0.8507 | **−0.0167** |
  | `wmil-mlp-cv5` | 0.8747 / 0.6865 / 0.8881 | 0.8649 / 0.7394 / 0.8747 | +0.0098 |
  | `v2-dinobase-frozen6` | 0.8697 / 0.6883 / 0.8818 | 0.8505 / 0.6937 / 0.8637 | +0.0192 |

  - The gap to wmil doubles from fold 0 to fold 2: −0.0233 → **−0.0497**. The hard gap goes −0.039 → −0.088.
  - Fold-0/2 mean: markhor 0.8334 vs wmil 0.8698.
  - Per label, fold 2 vs wmil, all negative: ACL −0.073, MCL −0.066, Medial Meniscus −0.071, Lateral Meniscus −0.031,
    Medial OA −0.034, Lateral OA −0.024, PF OA −0.026, Effusion −0.043, Synovitis −0.035, **Baker's −0.156**
    (0.7661; 225 positives, so not a small-count artefact; fold 0 was 0.8539), Contusion −0.031, Fracture −0.009.
  - Error correlation with wmil (pooled residuals): 0.902 on fold 2 vs 0.883 on fold 0.
- **Training dynamics vs fold 0 (same recipe and seed):**

  | epoch | 3 | 5 | 10 | 14 | 20 | 30 | 40 | 55 |
  |---|---|---|---|---|---|---|---|---|
  | fold 2 val | 0.7438 | 0.7508 | 0.7578 | 0.7618 | 0.7977 | 0.8091 | 0.8191 | **0.8250** |
  | fold 0 val | 0.7123 | 0.7160 | 0.7434 | 0.7738 | 0.8095 | 0.8320 | 0.8396 | 0.8371 |

  - Fold 2 left the start faster (0.744 @ep3) and then **stalled at 0.75–0.76 through ep14**, while fold 0 climbed
    steadily from ep8.
  - Over that window the head grad norm was ~30 % lower (0.058 vs 0.088 @ep10) and stage3 grads 2–4× lower.
    Grads caught up only by ep40, when the lr had decayed to 1e-3.
  - It ended underfit relative to fold 0:
    - in-epoch train 0.855 vs 0.933 @ep60; final train loss 0.405 vs 0.360;
    - val loss lowest at ep53 (0.4228) and flat to ep60;
    - best epoch late (55); 16 epochs within 0.003 of the best.
  - Not collapsed and not broken: logit std 1.03 (min 0.67), clip 0, 2 non-finite steps, init loss = the p=0.5
    expectation.
  - This plateau-then-late-climb shape is the one seen at lower lrs (anoa, tamaraw). Together with the non-monotone
    lr sweep, it suggests the 3D trainer's escape from the early plateau varies from run to run.
  - That is a hypothesis. A second seed on fold 2, or a longer horizon / higher lr on fold 2, would test it.
- **Reading:**
  - The fold-0 lead over frozen pangolin (+0.0074) does not come with a fold-2 score anywhere near the 2D systems.
  - The fold-2 **geometry value** (markhor-f2 − quoll-f2) is the actual confirmation question and waits for quoll-f2
    (running, lr 3e-3 = pudu's config).
  - One seed per fold; not a verdict.
- **Queue:** quoll-f2 started at 05:02:42 (init loss 0.4990 = expectation). kagu at ep57/60.

**`kagu` fold 0: FINISHED 2026-09-14 05:06.** 60 epochs, patience off, `models/kagu`, campaign `lift3d`, control `markhor`.
- **Config:** markhor + `--readout 16 --topk 128` only. Token drop 0.1, slot drop 0.15, jitter ×1, lr 3e-3, head ×1,
  seed 2026.
  - Params 3,760,588 vs 3,748,396.
  - Wall time 4,155 s (68.3 s per epoch), in parallel with markhor-f2 and quoll-f2, at nice 15 (see the launch entry).
- **Result:** best **0.8429 @ep43**, last 0.8370. Hard 0.7076, typical 0.8528, clean train at the best checkpoint
  0.9275.
- **vs markhor** (`outputs/lift3d/fold0_compare_kagu_vs_markhor.json`):

  | | overall | hard | typical | per-study median (mean, % helped) | resid. corr with wmil |
  |---|---|---|---|---|---|
  | kagu − markhor | **+0.0012** | +0.0075 | +0.0021 | +0.0026 (+0.0011, 51.6 %) | 0.884 vs 0.880 |
  | bongo − markhor (for reference) | −0.0016 | −0.0266 | +0.0012 | +0.0008 (−0.0005, 50.9 %) | 0.883 vs 0.880 |

  - Per label, kagu − markhor: ACL −0.003, MCL +0.013, Medial Meniscus −0.005, Lateral Meniscus +0.011,
    Medial OA −0.009, Lateral OA −0.010, PF OA −0.006, Effusion +0.017, Synovitis +0.020, **Baker's +0.027**,
    Contusion +0.006, **Fracture −0.044**.
  - Baker's +0.024 / Fracture −0.025 also appeared in bongo, so that pattern belongs to the readout change.
  - bongo's hard-cohort loss is absent here (+0.0075), which attributes it to the halved regularisation.
  - The largest per-study deltas are symmetric (+0.283 … −0.231) and none of them is in the hard cohort.
- **Curve (kagu / markhor val):** 0.7176/0.7160 @ep5, 0.7589/0.7434 @ep10, 0.8106/0.8095 @ep20, 0.8393/0.8320 @ep30,
  0.8396/0.8396 @ep40, **0.8429**/0.8377 @ep43, 0.8389/0.8378 @ep50, 0.8370/0.8365 @ep60.
  - Mean val ep30–60: 0.8389 vs 0.8375. Top-5 epoch mean: 0.8418 vs 0.8403. Epochs ≥ 0.835: 33 vs 29.
  - Validation loss is lowest at ep30 (0.4227), 0.4267 at ep60.
  - Train is the same as markhor (0.904 vs 0.908 @ep43, 0.930 vs 0.933 @ep60), so the finer readout does not add
    overfitting capacity at full regularisation.
- **Trained properly:** logit std at the best epoch 1.17 (min 0.76), grad-norm median 0.12, clip 0, 2 non-finite
  steps (same as markhor), init loss = expectation.
- **Reading:** the 16³ readout alone is neutral to slightly positive on fold 0.
  - +0.0012 overall is inside the ~0.0044 one-fold noise and below the +0.004 bar. It is consistently positive on
    hard, typical, per-study median and plateau mean.
  - The effect is not where the small-structure mechanism predicted: menisci and cruciates are flat.
  - The gains are on fluid / posterior labels (Baker's, Synovitis, Effusion). Fracture is consistently worse in both
    16³ runs, a plausible dilution of focal bone signal when top-128 averages more voxels.
  - Next formulation, if the readout is pursued: keep 16³ but read out per label with a smaller k (e.g. top-32), or
    use per-label k. That targets the Fracture loss without giving up the fluid-label gain. Not queued.

**`markhor-f2-s2` launched (coordinator, 2026-09-14 05:0x): markhor-f2 on a second seed, 2027.**
- **Config:** identical to markhor-f2 except `--seed 2027`. Fold 2, lr 3e-3, head ×1, top-16/512, token drop 0.1,
  slot drop 0.15, jitter ×1, 60 epochs, patience off. Control: markhor-f2 (seed 2026).
- **Why:** it tests whether the fold-2 dip (0.8250, stalled at 0.75–0.76 to ep14) is seed variance in escaping the
  early plateau.
  - An early escape reaching roughly markhor-f0's gap to production → seed variance. The next formulation is then a
    warm-up/plateau fix (longer pct_start or head-lr warm-up).
  - ≈ 0.825 again → the fold-2 gap is real.
- **Logging added:** `scripts/train_lift3d_folds.py` computes the per-epoch median pre-clip gradient norm of every
  module group (`gnorm_<group>_median`: adapter, stem, stage1, down1, stage2, down2, stage3, head) for the curve rows.
  - These are medians of the per-step values already in the steps log; no effect on training or RNG.
  - **Bug, fixed 05:1x:** the first edit computed the dict but did not put it into the curve row. py_compile and the
    fragment test could not catch that, so **markhor-f2-s2's curve rows lack these fields.**
  - The per-step `g__<group>` values are in its steps log, so the per-epoch medians are rebuilt exactly from there.
    The same values are rebuilt for markhor-f2 (seed 2026) and markhor f0. No restart was needed.
  - Runs started after the fix write the fields directly.
- **Launch:** 05:07:54, in parallel with quoll-f2, by `outputs/lift3d/launch_markhor_f2_s2.sh` (waits for kagu's
  exit and the logging flag, card < 20 GB).
  - The launcher compensates the inherited nice 5, so the ps check shows trainer PID 1828972 at NI 10.
- **Parallel policy (coordinator, 05:1x):** binturong is finished, so the 40 % slowdown rule no longer applies. It
  was there to protect binturong.
  - quoll-f2 ran 59–60 s per epoch with kagu and 41 s alone. The +46 % is accepted because two parallel runs finish
    sooner than sequential ones.
  - s2 moves only if quoll-f2 epochs exceed ~85 s or the card exceeds 30.5 GB. A watcher flags quoll-f2 epochs
    > 85 s; the existing watcher covers GPU memory.

**`quoll-f2` (fold 2): FINISHED 2026-09-14 06:02.** 60 epochs, patience off, `models/quoll-f2`, campaign `lift3d`.
- **Config:** quoll arm at OneCycle max_lr **3e-3** (pudu's config; the queue picked 3e-3 because pudu 0.8082 >
  quoll 0.8002). PCA-128 tokens, per-token MLP, top-1.2 % per series → max over slots, wd 0.02, clip 5, batch 16,
  seed 2026, fold 2 (train 3,470 / val 937).
  - Wall time 3,569 s. 58.8 s per epoch in parallel with kagu / markhor-f2-s2 (max 62 s, never near the 85 s
    trigger; 41 s alone).
- **Result:** best **0.8191 @ep31**, last 0.8144. Hard 0.6017, typical 0.8358, clean train at the best checkpoint
  0.8887.
  - +0.0109 over pudu on fold 0: the control scores higher on fold 2, as the 2D systems do (wmil +0.0098).
  - −0.0556 vs `wmil-mlp-cv5` fold 2.
- **Curve:** 0.6363 @ep1, 0.756 @ep5, 0.8055 @ep10, 0.8131 @ep15, 0.8172 @ep22, **0.8191 @ep31**, 0.8165 @ep40,
  0.8144 @ep60.
  - Mean val over ep30–60 is 0.8147. Validation loss is lowest at ep17 (0.4296), 0.4382 at ep60. Train 0.897 @ep60.
  - Mild overfitting on a plateau, the same shape as pudu.
  - Trained properly: logit std at the best epoch 1.02 (min 0.73), grad-norm median 0.19, clip 0, 4 non-finite steps
    handled by the GradScaler.
- **Fold-2 geometry value, first 3D seed** (`outputs/lift3d/fold2_compare_markhor-f2_vs_quoll-f2.json`):

  | comparison | overall | hard | typical | per-study median (mean, % helped) | resid. corr with wmil (3D / control) |
  |---|---|---|---|---|---|
  | **markhor-f2 (seed 2026) − quoll-f2**, fold 2 | **+0.0059** | −0.0028 | +0.0039 | −0.0001 (+0.0027, 49.8 %) | 0.900 / 0.898 |
  | markhor − pudu, fold 0 | +0.0334 | +0.0398 | +0.0316 | +0.0097 (+0.0127, 55.6 %) | 0.880 / 0.878 |

  - Per label, fold 2: ACL +0.033, MCL +0.019, Medial Meniscus +0.006, Lateral Meniscus +0.057, Medial OA +0.015,
    Lateral OA +0.025, PF OA +0.036, Effusion −0.028, Synovitis −0.013, **Baker's −0.105**, Contusion +0.028,
    Fracture −0.002.
  - Structural labels still gain on fold 2 (9 of 12 positive). Almost all of the overall shrinkage comes from Baker's,
    where markhor-f2 is 0.766.
- **Caveat that dominates the reading:** this 3D seed underfit fold 2 (plateau to ep14, train 0.855 @ep60).
  - The second seed `markhor-f2-s2` (seed 2027, still running at ep50) left the plateau early: 0.8145 @ep14 vs
    0.7618, 0.8350 @ep20 vs 0.7977, best so far **0.8499 @ep35**, 0.8415 @ep50.
  - With s2's in-progress best, s2 − quoll-f2 would be about +0.031.
  - Both 3D seeds will be reported side by side against quoll-f2 when s2 finishes. The control has one seed only, so
    control seed variance is unmeasured.
- **Queue:** the fold-2 queue is done. The margay pipeline started at 06:02:33.
  - Parity was already PASS.
  - The LR range test chose 1.41e-4 (median of 5 estimator settings; built-in rule 2.7e-4).
  - margay training (fold 0, 60 epochs, patience off) started at 06:02:51, in parallel with s2.
  - zorilla follows with max_lr = max(3e-3, 3 × 1.41e-4) = 3e-3.

**margay crashed at epoch 8 (06:04:59), fixed and relaunched (2026-09-14 06:1x). Report bug, not a training bug.**
- **What happened:** margay (fold 0, lr 1.41e-4) skipped one non-finite step in epoch 8 ("SKIPPED 1").
  - `train_margay_folds.py` logs such a step with `"loss": null`.
  - `write_report` → `src/lift3d/run_report.py` `verdict()` then ran `math.isfinite(r.get("loss", 0.0))` on it and
    raised `TypeError: must be real number, not NoneType`.
  - The lift3d trainer never logged a null loss, so earlier runs could not hit this.
- **Second process:** the queue's next step, `--probe` on the partial checkpoint (not a training relaunch), crashed at
  the same line at 06:05:31. The main queue then ended.
- **Stopped:** the zorilla waiter (`queue_zorilla.sh`) was killed before it could start zorilla on the same bug.
  `models/zorilla` was never created.
  - Checked with ps: no margay or zorilla process left; markhor-f2-s2 untouched.
  - Mistake while doing this: a `pkill -f` on the probe's command line also matched and killed my own shell. The
    probe had already exited, so nothing else was hit.
- **Fix:** `verdict()` counts a step as non-finite when its row has `"nonfinite": true`, or a `loss` key whose value is
  None, non-numeric or not finite. Rows without a loss key are not counted.
  - Other loss uses in `run_report.py` are the JS charts, which already skip null / non-finite values (`ema`,
    `chart`).
  - Tests:
    - The report was rebuilt from a copy of the crashed run: RED "non-finite loss/predictions (1 events)", the same
      rule the lift3d trainer's `skipped_steps` already triggers.
    - Synthetic rows: None / "x" / nonfinite → RED; a finite loss or a missing key → GREEN.
    - markhor, pudu and kagu keep their GREEN verdicts.
  - No other lift3d run has null-loss step rows (scanned all `models/*/fold*_steps.jsonl`), so no earlier report
    needed rebuilding.
- **Partial run kept:** moved to `outputs/lift3d/margay_crash_ep8/` (`models_margay/` plus `margay.log` and
  `margay_probe.log`). It reached best 0.7461 @ep8.
- **Relaunch:** `outputs/lift3d/queue_margay_zorilla.sh` replaces the margay tail of `queue_after_tamaraw_v2.sh` and
  `queue_zorilla.sh`.
  - Order: parity check (PASS) → margay fold 0 at the same lr 1.41e-4, 60 epochs, patience 60 → probes → zorilla at
    max(3e-3, 3 × 1.41e-4) = 3e-3 → probes.
  - Each arm refuses to append to an existing run dir without `fold_done.json`. zorilla does not start if margay
    fails.
  - Absolute nice 10, in parallel with markhor-f2-s2.

**`markhor-f2-s2` (fold 2, seed 2027): FINISHED 2026-09-14 06:12.** 60 epochs, patience off, `models/markhor-f2-s2`,
campaign `lift3d`.
- **Config:** identical to markhor-f2 except `--seed 2027`. Wall time 3,853 s, in parallel with quoll-f2 / margay.
- **Result:** best **0.8522 @ep36**, last 0.8390. Hard 0.6568, typical 0.8662, clean train at the best checkpoint
  0.9097. Mean val over ep30–60 is 0.8440 (seed 2026: 0.8203). Validation loss lowest at ep35 (0.4147).
  - Trained properly: logit std 1.13 (min 0.74), clip 0, 3 non-finite gradient steps.
- **Both fold-2 seeds side by side (same 937 studies):**

  | run | overall | hard | typical | − quoll-f2 (overall / hard / typical) | per-study median (% helped) | − wmil f2 |
  |---|---|---|---|---|---|---|
  | markhor-f2 (seed 2026) | 0.8250 | 0.5990 | 0.8397 | +0.0059 / −0.0028 / +0.0039 | −0.0001 (49.8 %) | −0.0498 |
  | **markhor-f2-s2 (seed 2027)** | **0.8522** | **0.6568** | **0.8662** | **+0.0331 / +0.0551 / +0.0303** | **+0.0140 (57.4 %)** | **−0.0225** |
  | rank-average of both seeds | 0.8575 | 0.6381 | 0.8712 | +0.0384 / +0.0364 / +0.0354 | – | −0.0172 |
  | quoll-f2 (control, seed 2026) | 0.8191 | 0.6017 | 0.8358 | – | – | −0.0556 |
  | ref: markhor − pudu, fold 0 | – | – | – | +0.0334 / +0.0398 / +0.0316 | +0.0097 (55.6 %) | −0.0233 |

  - s2 − quoll-f2 per label: ACL +0.043, MCL +0.063, Medial Meniscus +0.039, Lateral Meniscus +0.077, Medial OA +0.032,
    Lateral OA +0.048, PF OA +0.044, Effusion +0.018, Synovitis +0.015, Baker's +0.019, Contusion +0.001,
    Fracture −0.002.
  - Baker's is 0.8895 with seed 2027 vs 0.7661 with seed 2026.
  - Error correlation with wmil: 0.901 (control 0.898).
- **Plateau dynamics** (per-epoch medians rebuilt from the steps logs,
  `outputs/lift3d/fold2_seed_gradnorms_per_epoch.json`):

  | epoch | 3 | 5 | 8 | 10 | 12 | 14 | 20 | 30 | 40 |
  |---|---|---|---|---|---|---|---|---|---|
  | val s2 / s1 | .751/.744 | .755/.751 | .761/.755 | .773/.758 | **.798**/.758 | **.815**/.762 | .835/.798 | .849/.809 | .847/.819 |
  | head grad s2 / s1 / f0 | .140/.140/.176 | .103/.106/.143 | .073/.067/.098 | .062/.058/.088 | .059/.051/.083 | .059/.045/.076 | .053/.040/.068 | .052/.042/.063 | .050/.048/.058 |
  | stage3 grad s2 / s1 / f0 | .0057/.0035/.0043 | .0029/.0020/.0031 | .0023/.0015/.0023 | .0027/.0014/.0026 | **.0046**/.0014/.0036 | **.0052**/.0015/.0038 | .0068/.0021/.0047 | .0107/.0033/.0066 | .0156/.0061/.0100 |

  - Both seeds sit at 0.75–0.76 through ep8.
  - s2 escaped between ep10 and ep14. That coincides with its **deepest 3D stage starting to receive gradient**:
    stage3 median 0.0027 → 0.0052, while seed 2026 stayed at 0.0014–0.0015 until ep14 and only rose from ep20.
  - Head grads are similar in both seeds.
  - Fold 0 (markhor, seed 2026) looks like s2: stage3 0.0026 → 0.0038 over ep10–14.
- **Reading (the coordinator's decision rule):**
  - s2 escaped early and sits at markhor-f0's distance from production (−0.0225 vs −0.0233). The fold-2 geometry value
    reproduces (+0.0331 vs +0.0334 on fold 0).
  - So the fold-2 dip was **seed variance in plateau escape, not a real fold-2 gap**.
  - Mechanism, consistent with the gradients: early in OneCycle, the head and adapter can fit a per-token solution
    that stalls around 0.75 AUC. Whether the 3D backbone engages before the lr decays is seed-dependent.
  - Next formulation (not queued): a plateau fix that forces the backbone to engage. Options are a longer pct_start,
    a head-lr warm-up (head frozen or lr ×0.1 for the first ~5 epochs), or deep supervision on stage3.
  - The same stall can hit any seed-2026 promotion fold. A training-signal restart rule would catch it without
    touching validation: stage3 grad median still ≤ ~0.002 at ep14, or train AUC < 0.78 at ep14.
- **Seed ensembling:** between-seed prediction Spearman is only 0.727, and the rank-average adds +0.0053 over the
  better seed (hard is worse than s2 alone). Multi-seed members are a real variance-reduction lever for this family.
- **Per the user rule, the cv5 package uses seed 2026 on every fold.** Picking seed 2027 by its holdout would leak.
  s2 stays a separate replicate, and a fold-2 seed average is reported as a side note once the cv5 sets exist.

**5-fold promotion launched (user decision via coordinator, 2026-09-14 ~06:10): markhor and kagu, top GPU priority.**
- **Jobs**, all seed 2026, 60 epochs, patience off, PCA-128, batch 16, 4 workers, lr 3e-3, head ×1, token drop 0.1,
  slot drop 0.15, jitter ×1:
  - `markhor-f1`, `markhor-f3`, `markhor-f4` (8³ top-16). Fold 0 = `markhor`, fold 2 = `markhor-f2`.
  - `kagu-f1` … `kagu-f4` (`--readout 16 --topk 128`). Fold 0 = `kagu`.
- **Queue:** `outputs/lift3d/queue_promote_cv5.sh` (PID 1879627), started 06:11:44.
  - At most 3 trainers at once, markhor folds first, 90 s between launches.
  - Waits while the card is above 24 GB.
  - Skips jobs that are done and refuses to append to an existing run dir.
  - Absolute nice 10.
- **margay / zorilla:** margay keeps running.
  - `queue_margay_zorilla.sh` was killed; its margay trainer, PID 1875427, continues.
  - It is replaced by `outputs/lift3d/queue_zorilla_gated.sh` (PID 1880366): margay probes, then a throughput gate,
    then zorilla.
  - The gate compares promotion epoch times over the 10 min before margay exits with the first 2 epochs per run after
    the probes. If running with margay was ≥ 10 % slower, zorilla waits for the promotion queue to exit.

**Training-signal stall rule for the promotions (coordinator approval 2026-09-14 ~06:20); calibration and deployment.**
- **Approved rule:** at epoch 14, stage3 grad-norm median ≤ 0.002 OR in-epoch train AUC < 0.78 → stop and restart the
  fold with the next seed (2027, then 2028), at most 2 restarts per fold. Training signals only.
- **Calibration on every finished 3D run at lr ≥ 2.3e-4, epoch 14.** Stage3 medians are rebuilt from the steps logs.
  Best val is context only and was not used to set anything.

  | run | stage3 median | train AUC | approved rule | stage3-only (markhor) | [context] best val |
  |---|---|---|---|---|---|
  | markhor f0 (seed 2026) | 0.0038 | **0.7741** | **FIRE** (train) | pass | 0.8417 |
  | kagu f0 (seed 2026) | **0.0003** | 0.7834 | **FIRE** (stage3) | n/a (kagu) | 0.8429 |
  | bongo f0 | **0.0004** | 0.7984 | **FIRE** (stage3) | n/a (16³) | 0.8400 |
  | anoa f0 (lr 2.3e-4) | 0.0092 | **0.7356** | FIRE (train) | pass | 0.8169 |
  | tamaraw f0 (lr 1e-3) | 0.0041 | **0.7451** | FIRE (train) | pass | 0.8074 |
  | **markhor-f2 (seed 2026)** | **0.0015** | **0.7223** | **FIRE** | **FIRE** | 0.8250 |
  | markhor-f2-s2 (seed 2027) | 0.0052 | 0.7822 | pass | pass | 0.8522 |

  - **The coordinator's expectation that fold 0 would not fire is wrong for both arms.** markhor f0 fires on train AUC
    (0.7741 < 0.78), kagu f0 fires on stage3 (0.0003).
  - With the 16³ readout (stage2 + upsampled stage3), stage3's gradient norm is structurally ~10× smaller: 0.0003–0.0004
    in both healthy 16³ runs. The stage3 criterion would fire on every kagu fold, and every kagu fold would go to
    seed 2028.
  - The train-AUC threshold sits inside the healthy range (0.774 / 0.782 at lr 3e-3).
  - Among the markhor lr-3e-3 runs, **stage3 ≤ 0.002 alone** separates the stalled run (0.0015) from the healthy ones
    (0.0038, 0.0052). That is one stalled example, so the calibration is thin.
- **Deployed** as `scripts/lift3d_promote_supervisor.py` (PID 1886687, started 06:18:49). It replaces
  `queue_promote_cv5.sh`, whose loop was stopped; trainers markhor-f1/f3/f4 were adopted without interruption.
  - **Enforced ("calibrated"): markhor arm, stage3 ≤ 0.002.** This fires on a subset of the approved rule's triggers.
  - For kagu, nothing is enforced.
  - **The approved rule is evaluated and logged at every check** (`STALL-RULE ...` lines in `arm_queue.log`, state in
    `outputs/lift3d/promote_state.json`).
  - Touching `outputs/lift3d/stall_rule_mode_approved` makes the supervisor enforce the approved rule verbatim from
    the next evaluation on.
  - On an enforced trigger: kill the trainer tree, move the run to `outputs/lift3d/stalled/<name>/`, restart the fold
    as `<arm>-f<k>-s2` (seed 2027) or `-s3` (seed 2028). Restarts take priority over pending jobs. Max 3 trainers,
    90 s spacing, card ≤ 24 GB at launch.
  - Self-test before deployment reproduced the table above and found the three running trainers. It did not kill or
    launch anything.
- **Fold 2 (post hoc, for transparency):** the rule fires on markhor-f2 seed 2026 under both versions and passes seed
  2027. So the rule-applied markhor set uses `markhor-f2-s2` on fold 2.
  - At merge, both OOFs will be reported: (a) rule-applied (package) and (b) seed 2026 on every fold.
- **Fold 0 under the approved rule** would have restarted markhor and kagu fold 0. Under the enforced calibrated rule
  both pass, so fold 0 stays seed 2026 in both packages.
- **Not queued:** the plateau fix (warm-up / head-lr warm-up / stage3 deep supervision) and 2-seed ensembles per fold
  (+0.0053 on fold 2). They wait for the 5-fold results and the user's decision.
- **FINAL rule (coordinator decision ~06:25, replaces the draft above):**
  - **markhor:** stage3 grad-norm median ≤ 0.002 at epoch 14.
  - **kagu:** in-epoch train AUC < 0.75 at epoch 14. Stage3 is still logged for later calibration.
  - Why kagu uses train AUC: it separates the one stalled case (0.7223) from every healthy run (0.774–0.798) with margin
    on both sides. The 16³ readout changes stage3 gradient scale, not what train AUC means.
  - The `stall_rule_mode_approved` flag is dropped and never created.
  - **Both thresholds are post hoc, calibrated on ONE stalled example** (markhor-f2 seed 2026). They are unvalidated
    rules of thumb, not measured detectors.
  - At merge, report per fold whether the rule fired, with its numbers, and the seed used.
  - Fold 0 under the final rule: markhor f0 passes (stage3 0.0038), kagu f0 passes (train 0.7834). Fold 2 markhor
    seed 2026 fires (stage3 0.0015).
  - The supervisor was restarted with the final rule before any promotion reached epoch 14 (see its log lines).

**`margay` fold 0: FINISHED 2026-09-14 06:29** (clean relaunch). `models/margay`, campaign `lift3d`.
- **What:** pangolin's window-MIL readout, op-for-op (parity PASS: sampler 0 mismatches, head logit diff 0.0), on the
  frozen DINOv2-B **PCA-128** token cache instead of pangolin's 768-d tokens.
  - Recipe as pangolin: batch 4, drop_last, slot drop 0.2, fp16 train / fp32 eval, AdamW with wd on ≥2-D params except
    slot_emb.
  - OneCycle max_lr **1.41e-4** (median of 5 LR-range estimator settings), 60 epochs, patience off, seed 2026.
  - Wall time 1,324 s, in parallel with the promotions.
- **Result:** best **0.8078 @ep53**, last 0.8075 (slope ≈ 0). Hard 0.6632, typical 0.8192, clean train at the best
  checkpoint 0.8365.
  - Curve: 0.699 @ep5, 0.766 @ep10, 0.795 @ep20, 0.801 @ep30, 0.805 @ep40, 0.808 @ep50.
  - In-epoch train 0.817 @ep60. Validation loss lowest at ep42 (0.4429).
  - Logit std at the best epoch 0.89 (min 0.66), grad-norm median 0.45, clip 0.
  - 19 fp16 skipped steps over 60 epochs (pangolin: 16 over 47).
- **Same 881 studies (overall / hard / typical):** margay 0.8078 / 0.6632 / 0.8192 · pangolin 0.8343 / 0.6919 / 0.8460 ·
  pudu 0.8082 / 0.6602 / 0.8190 · markhor 0.8417 / 0.7001 / 0.8507 · wmil 0.8649 / 0.7394 / 0.8747.
  - margay − pangolin, per label: ACL −0.036, MCL −0.021, Medial Meniscus −0.055, Lateral Meniscus −0.040,
    Medial OA −0.052, Lateral OA −0.034, PF OA −0.038, Effusion −0.003, Synovitis −0.017, Baker's −0.023,
    Contusion −0.004, Fracture +0.004.
  - margay − pudu: −0.0004 overall. Structural labels are lower (Lateral Meniscus −0.029, Lateral OA −0.022); fluid and
    Fracture labels higher (Fracture +0.031, Synovitis +0.023, Effusion +0.015).
- **Tentative reading (not final):**
  - Same readout, PCA-128 vs 768-d tokens: −0.0265. Same PCA-128 tokens, window vs per-token readout: −0.0004.
  - That points at the **token compression** (PCA-128 of frozen DINOv2-B) as the ~0.026 cost behind quoll/pudu's
    ceiling, not the readout.
  - Caveat: margay is underfit (train 0.817, flat val), and the LR-range pick under-shot every lift3d arm. **zorilla**
    (same at max_lr 3e-3) runs next through the gated waiter. The reading uses the better of the two, and both are
    reported.
- **Probes (06:30, `outputs/lift3d/margay_probe.log`):**
  - **Eval path PASS:** reloaded best.pt reproduces 0.8078459 exactly; max |pred diff| vs preds_val.csv is 3.0e-8.
  - **No collapse:** per-label val prediction std 0.126 (MCL) to 0.226 (Medial OA); 0 labels below 1e-3.
  - Geometry shuffle: not applicable (no geometry).
  - **Slot drop** (AUC change without the slot, on the studies that have it):

    | slot | change | studies with slot |
    |---|---|---|
    | AX_FLUID_FS | −0.0180 | 877 |
    | COR_FLUID_FS | −0.0100 | 857 |
    | SAG_FLUID_FS | −0.0037 | 818 |
    | SAG_FLUID_NOFS | −0.0005 | 558 |
    | SAG_T1 | −0.0005 | 369 |
    | COR_T1 | +0.0011 | 581 |

    The model relies on the fluid-sensitive fat-sat planes, axial most. That is the same ordering as the 2D attention
    study, where AX_FLUID_FS cost −0.0266.
  - So margay is trained and evaluated correctly. Its 0.8078 is a real number for this readout at this lr, not a
    plumbing artefact.

**STALL-RULE trigger #1: `markhor-f1` seed 2026 at epoch 14 (06:35:33) → restarted as `markhor-f1-s2` (seed 2027).**
- **Numbers at ep14 (training signals only):** stage3 grad median **0.0019** (threshold ≤ 0.002 → FIRE), in-epoch
  train AUC 0.7356.
- **Trajectory, ep3 → ep14:**

  | epoch | 3 | 6 | 8 | 10 | 12 | 13 | 14 |
  |---|---|---|---|---|---|---|---|
  | stage3 grad median | 0.0053 | 0.0026 | 0.0021 | 0.0018 | 0.0016 | 0.0017 | 0.0019 |
  | train AUC | 0.698 | 0.715 | 0.722 | 0.728 | 0.734 | 0.735 | 0.736 |
  | head grad | 0.125 | 0.091 | 0.072 | 0.057 | 0.049 | 0.049 | 0.048 |

  - This is the same signature as the stalled markhor-f2 seed 2026 (stage3 0.0014–0.0015, train 0.716–0.722 at
    ep12–14).
  - The stage3 value is close to the threshold (0.0019 vs 0.002). Train AUC 0.736 is far below the healthy range
    (0.774–0.782) and would also fire kagu's 0.75 rule, so the trigger is not a threshold-edge accident.
- **Action by the supervisor:** trainer tree stopped (logged exit 143); run moved to
  `outputs/lift3d/stalled/markhor-f1/` (14 epochs, logs kept); `markhor-f1-s2` launched immediately with identical args
  and `--seed 2027` (trainer PID 1901530, nice 10).
  - ps check: markhor-f3 / markhor-f4 (seed 2026) and markhor-f1-s2 (seed 2027) are running; the old trainer is gone.
- **Validation was not used.** For the record only, ep14 val was 0.7133.
- **Stall rate so far at lr 3e-3, markhor, seed 2026:** 2 of 4 folds that reached ep14 (f2, f1); f0 healthy; f3 and
  f4 not yet at ep14. That is high enough to make the plateau fix (warm-up / head-lr warm-up / stage3 deep
  supervision) the main candidate for the next formulation. It is still not queued, per instruction.
- **Cost:** fold 1 restarts about 24 min later; markhor-f1-s2's ETA is about 08:25, so the markhor-cv5 merge moves to
  about 08:30.

**STALL-RULE trigger #2: `markhor-f3` seed 2026 at ep14 (06:37:36) → `markhor-f3-s2` (seed 2027).**
- **Numbers:** stage3 median 0.0019 (FIRE), train AUC 0.7243.
- **Action:** stopped, moved to `outputs/lift3d/stalled/markhor-f3/`, relaunched with `--seed 2027`
  (trainer PID 1903359).
- The trainer seeds init as `seed + fold`, so markhor-f3 seed 2026 and markhor-f2-s2 (seed 2027, fold 2) share init
  seed 2029. f3 stalled and f2-s2 escaped, so the stall is not fixed by the initial weights alone.

**`markhor-f4` seed 2026 at ep14 (evaluated by hand at 06:40:53): PASS.**
- Stage3 median 0.0036, train AUC 0.7624.
- Stage3 went 0.0069 @ep3 → 0.0017 @ep10 → 0.0036 @ep14, a late escape at ep12–13. Train 0.723 @ep10 → 0.762 @ep14.
- **markhor seed-2026 tally at ep14:** f0 pass, f1 FIRE, f2 FIRE (post hoc), f3 FIRE, f4 pass. That is 3 of 5.

**Coordinator pause condition and supervisor v2 (06:4x).**
- **New rule:** if any seed-2027 restart also fires at ep14, or fold 4 fires after the two restarts, stop launching
  seed restarts and report. Seed restarts stay capped because 3 of 4 stalls point at the formulation.
- **Supervisor stops:** supervisor v1 (PID 1889990) was stopped at 06:4x, before markhor-f4's ep14 row was evaluated,
  so that a fold-4 trigger could not auto-launch a restart before the pause logic existed. f4 was evaluated by hand
  (pass).
- **Supervisor v2** (`scripts/lift3d_promote_supervisor.py`, PID 1908774, 06:42:35):
  - It **rebuilds each fold's state** from `models/`, `outputs/lift3d/stalled/` and the running trainers. It skips
    seeds already stalled, adopts `-s2` / `-s3` runs, and treats any run with a logged `STALL-RULE` line as already
    evaluated.
  - It **pauses seed restarts** if a seed-2027+ run fires (or anything fires once paused). The run is left going, no
    restart is launched, and it writes the flag `outputs/lift3d/promote_restarts_paused`.
  - Its state line showed: markhor-f1-s2 / markhor-f3-s2 / markhor-f4 running (f4 already evaluated), kagu f1–f4
    pending, restarts not paused.
- **My mistake with zorilla:**
  - The gated zorilla waiter (PID 1890234) watched v1's PID as "promotions still running". When v1 was stopped, the
    waiter's measurement loop exited with its default HOLD, the hold loop ended at once, and **zorilla started at
    06:40:12 without a measured gate decision**.
  - I stopped zorilla at 06:41 (trainer tree killed and verified; the promotions were untouched). Its partial run is in
    `outputs/lift3d/zorilla_started_early/`.
  - The skipped gate was measured afterwards from the logs:
    - with margay: 107.8 s per epoch (last 10 min before margay exited);
    - without margay: 96.3 s (first 2 epochs per run after the probes, before 06:40:12);
    - that is **+11.9 % → HOLD** under the gate's own ≥ 10 % rule.
  - zorilla is now held by `outputs/lift3d/queue_zorilla_hold.sh` (PID 1909045). It waits for supervisor v2 to exit,
    then re-checks parity and runs zorilla + probes (margay probes are not re-run).
  - Lesson: a waiter's "still running" check must follow the job it protects, not the process that launches it.

**Seed-2027 restarts at ep14 (supervisor v2): both PASS, so the coordinator's pause condition is NOT met.**
- **`markhor-f3-s2`** (07:10:35): stage3 median 0.0044, train AUC 0.7731 → clear pass.
- **`markhor-f1-s2`** (07:08:05): stage3 median **0.0021** (threshold ≤ 0.002), train AUC 0.7512 → **pass by 0.0001**.
  - Trajectory: stage3 0.0034 @ep3, 0.0015 @ep6, 0.0012 @ep8–10, 0.0011 @ep11, 0.0012 @ep12, 0.0015 @ep13,
    0.0021 @ep14. Train AUC 0.720 @ep6 → 0.751 @ep14.
  - From ep6 to ep13 its stage3 gradient sat below the stalled seed-2026 run of the same fold (0.0016–0.0019).
    The ep14 value is either the start of a late escape (like markhor-f4: 0.0017 @ep10 → 0.0036 @ep14) or noise at
    the threshold.
  - The rule is applied as approved (no override). Epochs 15–17 are being watched for information only.
  - **Follow-up, ep15–17: a real late escape, so the pass was right.**

    | epoch | 14 | 15 | 16 | 17 |
    |---|---|---|---|---|
    | stage3 median | 0.0021 | 0.0035 | 0.0038 | 0.0038 |
    | train AUC | 0.751 | 0.754 | 0.762 | 0.774 |

    - This is the markhor-f4 pattern (0.0017 @ep10 → 0.0036 @ep14), about 3 epochs later.
    - Two of the three runs that escaped did so at ep12–15, right at the ep14 decision point. The single-epoch check
      is therefore sensitive to timing. A 2-epoch confirmation (ep14 and ep15 both ≤ 0.002) would have cut the risk of
      a false stop, and would not have changed any decision so far: f1 / f3 seed 2026 were still at 0.0016–0.0019 at
      ep12–14. Not applied; noted for the coordinator.
- **Stall rule refined (coordinator approval ~07:2x; post hoc):** the rule now fires only when the condition holds at
  **BOTH ep14 and ep15**.
  - markhor: stage3 median ≤ 0.002 at ep14 and ep15. kagu: train AUC < 0.75 at ep14 and ep15.
  - Cost: one extra epoch on a true stall. Benefit: fewer stops of runs that are about to escape (f4, f1-s2 escaped at
    ep12–15).
  - Also calibrated after the fact, on the same few runs.
  - **Past decisions are unchanged:** f1 / f3 seed 2026 stops, f4 / f1-s2 / f3-s2 passes, and the fold-2 post-hoc
    seed-2027 choice. For the stopped runs, ep15 was never trained, so the new rule cannot be re-applied to them.
  - Applies from supervisor v3 onward (every kagu fold, and any later restart).
- Package seeds so far: markhor fold 1 → seed 2027, fold 2 → seed 2027 (post hoc), fold 3 → seed 2027,
  folds 0 and 4 → seed 2026.

**Plateau-fix CPU smokes, part 1 (fold 1, 96 train / 48 val, 3 epochs, batch 16, lr 3e-3, seed 2026).**
- **Control (markhor config) is valid:**
  - params 3,748,396; init loss 0.4866 = expectation.
  - Per-group params: adapter 24,960 / stem 12,800 / stage1 443,136 / down1 166,112 / stage2 996,480 /
    down2 332,096 / stage3 1,771,008 / head 1,804.
  - stage3 grad median per epoch 0.00685 / 0.00572 / 0.00360; head 0.278 / 0.209 / 0.213.
  - With 18 total steps, OneCycle peaks at step 3, so ep2–3 are already in decay.
  - Val AUC (0.53–0.55 on 48 studies) means nothing at this size; this is a plumbing check only.
- **The first hoatzin and colugo smokes were INVALID (my mistake).**
  - The loop used `set -- $spec` in zsh, which does not word-split, so the whole spec became the run name
    (`lift3d_plateau_hoatzin --pct-start 0.3`) and **no flag reached the trainer**.
  - hoatzin reproduced control exactly (loss 0.5512 / 0.5092 / 0.4936, val 0.5385 / 0.5499 / 0.5293), which is how
    it was caught.
  - The colugo run was stopped mid-epoch. Both misnamed dirs and logs were deleted (paths quoted).
- **Rerun** under `bash` with array arguments. Each run's `cmd.txt` and meta `config` (`pct_start`, `aux_stage3`,
  `groups` including `aux`) are checked before its numbers are used.

**Plateau-fix CPU smokes, part 2: hoatzin and colugo (valid rerun, 07:11–07:24).**
- **Same setup as control:** fold 1, first 96 train / 48 val studies, 3 epochs of 6 steps, batch 16, lr 3e-3, seed 2026,
  CPU fp32, `CUDA_VISIBLE_DEVICES=""`. Outputs in `outputs/smoke_runs/lift3d_plateau_{control,hoatzin,colugo}/`.
- **Flags verified:** `cmd.txt` and meta `config` show hoatzin `pct_start 0.3`, and colugo `aux_stage3 0.3` with an
  `aux` group in meta.

  | | control (markhor) | **hoatzin** (`--pct-start 0.3`) | **colugo** (`--aux-stage3 0.3`) |
  |---|---|---|---|
  | params | 3,748,396 | 3,748,396 | 3,750,200 (+1,804 aux head) |
  | init loss (main head) / expected | 0.4866 / 0.4866 | 0.4866 / 0.4866 | 0.4866 / 0.4866 |
  | lr at steps 1–3 | 2.0e-3, 3.0e-3, 2.9e-3 | 4.7e-4, 1.4e-3, 2.3e-3 (peak at step 5) | as control |
  | **stage3 grad, step 1** | **0.0** | **0.0** | **0.1228** |
  | stage3 grad median, ep1 / ep2 / ep3 | 0.0069 / 0.0057 / 0.0036 | 0.0103 / 0.0064 / 0.0033 | **0.0233 / 0.0092 / 0.0086** |
  | head grad median, ep1–3 | 0.278 / 0.209 / 0.213 | 0.258 / 0.209 / 0.191 | 0.273 / 0.203 / 0.187 |
  | aux-head grad median, ep1–3 | – | – | 0.075 / 0.053 / 0.056 |
  | train loss, ep1–3 | 0.551 / 0.509 / 0.494 | 0.555 / 0.510 / 0.493 | 0.715 / 0.654 / 0.640 (includes 0.3 × aux BCE) |

- **Reading, plumbing only:**
  - **colugo** does what it was built for. Stage3 receives gradient from the first step (0.12 vs exactly 0 with the
    zero-init main head), and its per-epoch stage3 median is 2.4–3.4× control's.
  - The main head's init loss is untouched. The aux term implies an aux BCE of about 0.55 on train, which is sane.
  - **hoatzin** changes only the lr schedule, as intended (step-1 lr 4.7e-4 vs 2.0e-3). Its stage3 gradient still
    starts at 0 because the zero-init head is unchanged.
  - In an 18-step run, OneCycle with pct 0.3 peaks at step 5 instead of step 3. Nothing about the 60-epoch warm-up
    (peak at ep18 vs ep9) can be seen here.
  - Validation AUC on 48 studies after 18 steps (0.46–0.60) is not interpretable.
  - **Neither smoke can show whether the plateau escape improves.** That needs full GPU runs.
- **Proposed test design (not queued):** run hoatzin and colugo on fold 3 at seed 2026, the configuration that stalled
  (markhor-f3: stage3 0.0019 at ep14).
  - The same seed and fold remove seed variance, so escape or stall by ep14–15 is a direct read of the fix.
  - Stop each at ep20 if only the escape question matters (~35 min per run at the current 3-trainer load), or run to
    60 epochs for a scored comparison against markhor-f3-s2 (seed 2027).

**Plateau-fix stall tests launched (coordinator ~07:3x): `hoatzin-f3-stalltest` and `colugo-f3-stalltest`.**
- **Setup:** the exact stalled configuration, markhor fold 3, seed 2026, PCA-128, lr 3e-3, head ×1, token drop 0.1,
  slot drop 0.15, jitter ×1, batch 16, 4 workers.
  - Differences: `--pct-start 0.3` (hoatzin) or `--aux-stage3 0.3` (colugo).
  - The **60-epoch OneCycle schedule is kept** and training stops after epoch 20 (`--stop-after 20`, a new trainer
    flag; default 0 = off). A plain `--epochs 20` would have compressed the warm-up and broken the comparison.
  - Outputs in `outputs/smoke_runs/{hoatzin,colugo}-f3-stalltest/`, logs in `outputs/lift3d/<name>.log`.
  - Per-epoch stage3 / head grad medians and train AUC are in the curve rows.
  - RNG caveat: colugo's aux head is built last in `__init__`, so the main net's init is identical to markhor-f3 seed
    2026. Its extra init draws still shift the global RNG, which changes slot-drop masks. hoatzin's lr differs from
    step 1. Neither run replays the stalled trajectory exactly; both share its seed, init and fold.
- **Pass criteria (coordinator):** stage3 grad median > 0.002 at ep14 AND ep15, and train AUC ≥ 0.76 by ep15.
  - References: stalled markhor-f3 seed 2026 at ep14 had 0.0019 / 0.7243; markhor-f3-s2 at ep14 had 0.0044 / 0.7731.
  - Val at ep20 is context only.
- **Scheduling:**
  - `outputs/lift3d/queue_stalltest.sh` waits for markhor-f4's trainer to exit (~08:18). It launches both tests
    together if the card has ~5.5 GB each of room under 30.5 GB, otherwise one after the other.
  - **Supervisor v4** (swapped in with the same safe order: zorilla hold waiter first) adds a launch hold. While
    `outputs/lift3d/promote_hold_launches` exists, nothing new launches, so the stall tests run before kagu-f1.
    This delays kagu by about 35 min.
  - When the tests finish, the launcher writes `outputs/lift3d/stalltest_f3_result.json`:
    - if neither fix passes, it removes the hold and kagu continues unchanged;
    - if either passes, it **keeps the hold** and I report to the coordinator before any kagu launch, because kagu
      fold 0 was trained without the fix.

**Plateau-fix stall tests: RESULT (08:40): NEITHER fix passes.** `outputs/lift3d/stalltest_f3_result.json`.
- **Setup:** markhor fold 3, seed 2026 (the stalled configuration), 60-epoch schedule, stopped after ep20.
  hoatzin = `--pct-start 0.3`; colugo = `--aux-stage3 0.3`.
- **Pass criteria (coordinator):** stage3 > 0.002 at ep14 AND ep15, and train AUC ≥ 0.76 by ep15.

  | run | stage3 ep14 / ep15 | train AUC ep14 / ep15 | pass? | stage3 @ep20 | train @ep20 | [context] val @ep20 |
  |---|---|---|---|---|---|---|
  | markhor-f3 seed 2026 (stalled, stopped @ep14) | 0.0019 / – | 0.7243 / – | (FIRED) | – | – | – |
  | **hoatzin-f3-stalltest** | **0.0016 / 0.0015** | 0.7207 / **0.7240** | **no** (both criteria) | 0.0025 | 0.7539 | 0.7562 |
  | **colugo-f3-stalltest** | 0.0026 / 0.0025 | 0.7287 / **0.7332** | **no** (train AUC) | 0.0035 | 0.7638 | 0.7599 |
  | markhor-f3-s2 seed 2027 (healthy) | 0.0044 / 0.0047 | 0.7731 / 0.7849 | – | – | – | – |

- **Trajectories (train AUC, stage3 median):**
  - The stalled run went 0.7170 / 0.0017 @ep10 → 0.7243 / 0.0019 @ep14.
  - hoatzin went 0.7144 / 0.0019 @ep10 → 0.7240 / 0.0015 @ep15 → 0.7539 / 0.0025 @ep20. It is on the stalled
    trajectory, if anything slightly below it, through ep17, and stage3 only starts rising at ep18–20.
  - colugo went 0.7185 / 0.0020 @ep10 → 0.7332 / 0.0025 @ep15 → 0.7638 / 0.0035 @ep20. It is +0.004–0.009 train AUC
    above the stalled run by ep14–15, far below seed 2027 (0.7849 @ep15).
- **Confounds:**
  - **hoatzin:** with pct_start 0.3 the lr peaks at ep18. At ep14–15 it is still in warm-up (2.7e-3 @ep14 vs the
    3.0e-3 peak), so the test window partly measures "not yet at peak lr". The stage3 rise at ep18–20 coincides with
    the lr peak, a possible delayed escape outside the approved window. On these criteria it fails; it does not
    prevent the plateau, at most it shifts it.
  - **colugo:** its stage3 gradient includes the aux head's direct gradient, so **stage3 > 0.002 is not a valid
    stall signal for this arm** (it is inflated by construction). Its passing of that criterion means nothing. Train
    AUC is the clean signal, and it fails (0.7332 < 0.76). The aux head's own gradient decays 0.058 → 0.015 by ep14,
    so its push on stage3 fades as the aux head fits.
- **Reading:**
  - Neither a longer warm-up nor stage3 deep supervision, as parameterised, prevents the plateau on this seed/fold.
    Both stay close to the stalled trajectory for 15 epochs, while a different seed (2027) escapes with the unchanged
    recipe.
  - That points away from "the backbone gets no gradient" (colugo supplies gradient and still plateaus) and towards
    **what the head latches onto early**. With the per-token head at lr 3e-3 from the start, a shallow solution forms
    that the 3D stages then only slowly improve on.
- **Next formulations, ranked, not queued:**
  1. **Head-lr warm-up / delayed head:** head lr ×0.1 (or frozen) for the first ~5 epochs, then ×1, so the early
     signal has to route through the 3D stages. This is the untested option from the original list and targets the
     reading above.
  2. **Non-zero small init of the main head** (std 1e-3): gradient to stage3 from step 1 without an extra loss term.
     colugo suggests gradient alone is insufficient, so this ranks below 1.
  3. **2-seed ensembles per fold** as the pragmatic route: escapes are seed-dependent, averaging seeds is
     variance-reduction (+0.0053 on fold 2), and it is independent of the plateau mechanism.
- **Consequence:** per the launcher rule the launch hold was removed at 08:40:54. Supervisor v4 logged HOLD OFF and
  launched kagu-f1 (08:41:17), kagu-f2 (08:42:49) and kagu-f3 (next), unchanged: seed 2026, stall rule train AUC <
  0.75 at ep14 AND ep15, seed restarts for kagu if it fires.

**`markhor-cv5` MERGED (2026-09-14 08:30), the first 5-fold 3D-lift system.** Campaign `lift3d`.
- **Merge:** new `scripts/lift3d_merge_folds.py`. `wmil_merge_folds.py` refuses because the lift3d `variant` stores the
  run name in `arm`; the new script compares variants with only `arm` ignored, and the five markhor runs are
  identical otherwise. It records per-fold seeds and stall-rule log lines, copies preds and curves, symlinks the
  original `best.pt` files and writes `checkpoints.json`.
  - Registered with `register_folds.py`.
  - Report: new `scripts/lift3d_cv5_report.py` → `outputs/lift3d/cv5_report_markhor.json`.
- **Per fold (package = stall rule applied):**

  | fold | run | seed | stall rule at ep14 (training signals) | best val | best ep | hard (fold) | Δ vs wmil | Δ vs binturong |
  |---|---|---|---|---|---|---|---|---|
  | 0 | markhor | 2026 | ran before the rule; post hoc stage3 0.0038 / 0.0036 (ep14/15) → pass | 0.8417 | 42 | 0.7001 | −0.0233 | −0.0264 |
  | 1 | markhor-f1-s2 | 2027 | seed 2026 FIRED (stage3 0.0019, train 0.7356) → stopped; seed 2027 pass by 0.0001 (0.0021), escaped at ep15 | 0.8128 | 48 | 0.5848 | −0.0357 | −0.0396 |
  | 2 | markhor-f2-s2 | 2027 | post hoc: seed 2026 fires (0.0015 / 0.0017); seed 2027 pass (0.0052) | 0.8522 | 36 | 0.6568 | −0.0225 | −0.0287 |
  | 3 | markhor-f3-s2 | 2027 | seed 2026 FIRED (0.0019, 0.7243) → stopped; seed 2027 pass (0.0044, 0.7731) | 0.8292 | 36 | 0.6623 | −0.0296 | −0.0323 |
  | 4 | markhor-f4 | 2026 | pass (0.0036, 0.7624; evaluated by hand) | 0.8382 | 37 | 0.6913 | −0.0248 | −0.0299 |

- **Summary:**

  | system | CV mean ± sd | OOF (rank-pooled) | hard | typical | resid. corr with markhor-cv5 |
  |---|---|---|---|---|---|
  | **markhor-cv5** (package) | **0.8348 ± 0.0132** | **0.8346** | 0.6583 | 0.8495 | – |
  | markhor-cv5-f2seed2026 | 0.8294 ± 0.0102 | 0.8289 | 0.6478 | 0.8439 | – |
  | wmil-mlp-cv5 | 0.8620 ± 0.0085 | 0.8617 | 0.7049 | 0.8752 | 0.856 |
  | binturong-cv5 | 0.8662 ± 0.0093 | 0.8658 | 0.7148 | 0.8782 | 0.864 |

  - Hard / typical are computed on the rank-pooled OOF against the frozen cohort. `register_folds.py` reports
    hard 0.6584 / typical 0.8480 for markhor-cv5; the small typical difference comes from its pooling.
  - The references' hard / typical are computed by the same script and method on the same 4,407 studies (read back
    from `cv5_report_markhor.json`).
- **Blend with binturong-cv5** (per fold, per label rank average (1−w)·binturong + w·markhor):

  | w | CV | Δ CV | folds up | OOF | Δ OOF | Δ hard | Δ typical |
  |---|---|---|---|---|---|---|---|
  | 0.1 | 0.8699 | +0.0037 | 5/5 | 0.8695 | +0.0037 | +0.0005 | +0.0038 |
  | **0.2** | 0.8721 | **+0.0059** | **5/5** | 0.8717 | +0.0059 | **−0.0008** | +0.0061 |
  | **0.3** | **0.8728** | **+0.0066** | **5/5** | 0.8724 | +0.0066 | −0.0044 | +0.0070 |
  | 0.4 | 0.8719 | +0.0057 | 5/5 | 0.8716 | +0.0057 | −0.0089 | +0.0065 |
  | 0.5 | 0.8693 | +0.0031 | 4/5 | 0.8690 | +0.0031 | −0.0146 | +0.0041 |

  - The same sweep with markhor-cv5-f2seed2026 gives w 0.3: +0.0058 (5/5).
- **Reading:**
  - On its own, markhor-cv5 is 0.027–0.031 below the 2D production systems on every fold, and further behind on the
    hard cohort (−0.047 / −0.057).
  - As a blend member with binturong it adds **+0.006 CV, positive on 5/5 folds at w 0.2–0.4**. The gain is on the
    typical cohort; the hard cohort is flat at w 0.2 and worse from w 0.3.
  - Residual correlation 0.864 is low for this project, compared with 0.88–0.90 between single-fold 3D runs and wmil.
    That is consistent with a different error structure.
- **Caveats (must accompany any submission decision):**
  1. The blend weight is chosen on the same OOF it is scored on, a 5-point sweep, so it is mildly optimistic. w 0.2
     is the conservative choice (hard flat).
  2. CLAUDE.md governing fact #2: **cross-model diversity blends have not transferred to the LB** three times
     (+0.0054 → −0.012, +0.0081 → 0.000, +0.0109 → +0.001); variance reduction does transfer. This is a cross-family
     diversity blend.
  3. Governing fact #1: the proxy→LB offset is family-specific and unmeasured for the 3D-lift family, so no LB number
     can be inferred from this OOF.
  4. The package's seeds were picked by a post-hoc training-signal rule (fold 2 fully post hoc). The f2-seed-2026
     variant bounds that effect: −0.0054 CV, −0.0008 blend gain at w 0.3.
- **Checkpoints for the kit agent** (original paths, not renamed; also in `models/markhor-cv5/checkpoints.json` and
  symlinked as `models/markhor-cv5/fold{k}/best.pt`):
  - `models/markhor/fold0/best.pt`
  - `models/markhor-f1-s2/fold1/best.pt`
  - `models/markhor-f2-s2/fold2/best.pt`
  - `models/markhor-f3-s2/fold3/best.pt`
  - `models/markhor-f4/fold4/best.pt`
  - All are TamarawNet(topk 16, c_tok 128, readout 8); load strictly with the current `src/lift3d/net3d.py` (aux=False).
- **Side note, fold-2 seed average (coordinator item 3; not part of any package):**
  - Rank-averaging markhor-f2 (seed 2026, 0.8250) and markhor-f2-s2 (seed 2027, 0.8522) gives **0.8575** on fold 2
    (hard 0.6381, typical 0.8712).
  - That is +0.0053 over the better seed, with between-seed Spearman 0.727.
  - A 2-seed-per-fold markhor would be a variance-reduction member, the kind of gain that has transferred to LB.
    Not queued.
- **Per-fold runs** markhor-f1-s2 (0.8128 @48, hard 0.5848), markhor-f3-s2 (0.8292 @36, hard 0.6623) and markhor-f4
  (0.8382 @37, hard 0.6913) are registered only through the merge. Their individual run dirs keep report.html and
  scores_folds.json.

**Item 1 DONE: `scripts/lift3d_slot_agreement.py`, the §10 cross-slot agreement metric as a reusable, fold-aware script (2026-09-14 15:0x).**
- **What it computes:** per study, every slot's tokens are lifted with `lift.study_frame` + `lift.lift_study` (the
  trained arms' exact frame and mixed-position rule). For each slot pair, the median over co-covered voxels of:
  - raw cosine;
  - centred cosine (each slot's mean removed);
  - the 18 mm roll control (raw and centred);
  - a **new other-study control**: slot A of this study vs slot B of the previous study at the same grid voxel. This is
    olinguito's criterion (b).
  - Also the 4.5 mm self ceiling and the per-series offset share. Per-pair medians over studies, §10 kind ranges, JSON.
- **Options:**
  - `--select reference` (the §10 set: 3 viewer examples + 37 random six-slot studies, seed 0) or `--select fold
    --fold k --split val|train --n N --min-slots m` (frozen report-hash folds).
  - `--tokens` (any S3-layout cache, e.g. a future addax cache).
  - `--transform file.py:function` (per-slot token map applied before lifting, olinguito's hook).
- **Acceptance test PASS:** reference mode reproduces the original §10 probe's printout on **all 21 pairs, 51 values,
  0 mismatches at 1e-3**: raw same-voxel, centred, 18 mm control, 4.5 mm ceiling.
  - Check script: `check_slot_agreement_acceptance.py`, throwaway, in the session scratchpad.
  - Output: `outputs/lift3d/slot_agreement_reference.json`, 104 s CPU for 40 studies.
- **Finding while building it: the 18 mm control depends on the grid convention.**
  - The §10 probe rolled the viewer's un-mirrored grid, so for right knees its shift points the opposite way on the
    first axis of the model's mirrored grid.
  - Rolled +4 on the model grid, the control reads 0.041–0.089 (cross-plane FS) instead of 0.055–0.117.
  - `--shift-convention viewer` (default) reproduces §10; `model` is available. Both are valid controls and both stay
    far below same-voxel agreement. The model-convention run is kept as `slot_agreement_reference_modelshift.json`.
- **New numbers, other-study same-voxel control (centred, model grid):**

  | pair type | other-study control | same voxel (raw) |
  |---|---|---|
  | same plane, similar contrast | 0.499 | 0.936 |
  | same plane, fat-sat vs not | 0.428–0.461 | 0.698–0.733 |
  | different plane, same sequence (fluid FS) | 0.173–0.267 | 0.249–0.429 |
  | different plane and sequence | 0.141–0.285 | 0.151–0.454 |

  - **A large part of cross-plane "agreement" is positional and anatomical, common to all knees.** The other-study
    control is 0.17–0.27 against 0.25–0.43 same-voxel, so the study-specific cross-plane signal is small.
  - This sets olinguito's criterion (b): its projection must raise same-voxel agreement without raising the
    other-study control in step.
- **Item 5 launched in parallel (14:53–14:54):** `fanaloka-f3-stalltest` (head lr ×0.1 for epochs 1–5) and
  `kinkajou-f3-stalltest` (head frozen for epochs 1–5).
  - Markhor fold 3, seed 2026, 60-epoch schedule stopped at ep20, same pass rule as the hoatzin/colugo tests.
  - Trainer flag `--head-warmup-epochs N --head-warmup-mult m` (default off). Unit-tested against the real
    `make_optimizer` + OneCycleLR: head groups exactly × m during warm-up and unscaled after, body groups never touched,
    defaults identical.
  - Launcher `outputs/lift3d/queue_stalltest_headwarmup.sh` → `outputs/lift3d/stalltest_f3_headwarmup_result.json`.
- **DESIGN BUG, not a result: `kinkajou-f3-stalltest` (`--head-warmup-mult 0`) stopped at ep5 (15:03, coordinator).**
  - The tamaraw main head's last conv is **zero-initialised**. Freezing it keeps the output exactly constant
    (p = 0.5): val and train AUC are 0.5000 at every epoch 1–5, hard 0.5000.
  - With zero weights, the gradient reaching the trunk through the head is exactly zero (`gnorm_stage3_median` 0.0
    for ep1–5). For five epochs nothing learns, and afterwards the run is only a delayed copy of the control.
  - It cannot test "force early learning through the 3D layers". My mistake: I built the freeze option without
    checking it against the zero-init head.
  - Folder `outputs/smoke_runs/kinkajou-f3-stalltest/` and log kept for audit. The trainer tree was stopped by exact
    argv and verified with ps; fanaloka (head lr ×0.1, stage3 grads 0.0006–0.0023, a valid test) continues.
  - **Fix for the freeze test:** new trainer flag `--head-init-std s` (default 0 = zero init, unchanged). It
    re-initialises the main head's last conv to N(0, s²) with bias 0, so the frozen random readout passes gradient to
    stage3 from step 1.
  - **Replacement arm: `zokor-f3-stalltest`** = markhor + `--head-init-std 0.01 --head-warmup-epochs 5
    --head-warmup-mult 0`, fold 3, seed 2026, stop at ep20, same pass rule. The launcher checks at ep1 that stage3 grad
    > 0 and val / train ≠ 0.5 before letting it run.
  - zokor's ep1 gate passed (15:07): stage3 0.0159, val 0.5219, train 0.4973. It is running.

**Item 5: `fanaloka-f3-stalltest` (head lr ×0.1 for ep1–5) FAILS the stall test (15:28).**
`outputs/lift3d/stalltest_f3_headwarmup_result.json`
- stage3 median ep14 / ep15 **0.0011 / 0.0014** (≤ 0.002); max train AUC by ep15 **0.7298** (< 0.76).
- Context: val 0.7584 @ep20, clean train 0.7740.
- Trajectory (train, stage3): ep3 0.486 / 0.0007 → ep5 0.684 / 0.0010 → ep10 0.717 / 0.0010 → ep15 0.730 / 0.0014 →
  ep20 0.758 / 0.0024.
- The slowed head sends LESS gradient into the trunk during the warm-up (stage3 0.0007–0.0010 over ep3–10, vs
  0.0017–0.0027 in the stalled control). The run then follows the stalled trajectory; stage3 only rises from ep17.
- Tally for fold 3 seed 2026, all failing the same rule:

  | fix | stage3 ep14 / ep15 | max train by ep15 |
  |---|---|---|
  | hoatzin (pct_start 0.3) | 0.0016 / 0.0015 | 0.7240 |
  | colugo (aux stage3 head) | 0.0026 / 0.0025, inflated | 0.7332 |
  | fanaloka (head lr ×0.1) | 0.0011 / 0.0014 | 0.7298 |

  | zokor (head frozen at N(0, 0.01²) init, ep1–5) | 0.0025 / 0.0026 | 0.7368 |

  kinkajou was invalid (design bug).
- **zokor result (15:44): FAILS the rule, but it is the only partial mitigation of the four.**
  `outputs/lift3d/stalltest_f3_zokor_result.json`
  - The stage3 criterion passes (0.0025 / 0.0026 > 0.002). This is a valid signal for this arm: no aux path, and
    the gradient flows through the frozen random main head.
  - Train AUC by ep15 is 0.7368 < 0.76 → FAIL.
  - Trajectory (train / stage3 / val):

    | epoch | 3 | 5 | 6 | 7 | 10 | 14 | 15 | 17 | 20 |
    |---|---|---|---|---|---|---|---|---|---|
    | zokor | 0.497 / 0.0057 / 0.542 | 0.548 / 0.0028 / 0.648 | 0.671 / 0.0040 / 0.714 | 0.700 / 0.0024 / 0.728 | 0.719 / 0.0022 / 0.729 | 0.735 / 0.0026 / 0.745 | 0.737 / 0.0026 / 0.751 | 0.752 / 0.0034 / 0.766 | 0.769 / 0.0039 / **0.778** |
    | stalled markhor-f3 (s2026) | – | 0.708 / 0.0026 / 0.727 | – | – | 0.717 / 0.0017 / 0.725 | 0.724 / 0.0019 / 0.733 | – | – | – |
    | healthy markhor-f3-s2 (s2027) | – | 0.708 / 0.0029 / 0.730 | – | – | 0.738 / 0.0027 / 0.758 | 0.773 / 0.0044 / 0.788 | 0.785 / 0.0047 / 0.792 | – | 0.816 / 0.0056 / 0.809 |

  - The frozen head delays learning to ep6. Afterwards stage3 never falls to the stalled level (≥ 0.0022 vs 0.0017),
    and train / val sit about +0.01 above the stalled run at ep14 (0.735 / 0.745 vs 0.724 / 0.733).
  - [context] ep20 val: zokor 0.7783; hoatzin 0.7562, colugo 0.7599, fanaloka 0.7584.
  - It is still far from the escaping seed (ep14 0.773 / 0.788, ep20 val 0.809).
  - **Reading:** forcing the trunk to learn features for a fixed random readout helps a little, but it does not
    reproduce the seed-2027 escape. None of the four plateau fixes passes the approved rule. Seed restarts and
    2-seed ensembles remain the working mitigations.

**Item 2: `olinguito` fold 0, alignment projection (15:08–15:19, 3 epochs, 1,320 steps, 66,112 params).**
`outputs/lift3d/olinguito/fold0/proj.pt`
- **Training:** fold-0 training studies only (3,526), batch 8 studies, 256 anchor voxels per study.
  - InfoNCE τ 0.1 with 32 same-study negatives ≥ 18 mm away plus same-voxel other-study negatives (the other 7
    studies in the batch).
  - VICReg variance weight 1.0, covariance weight 0.1.
  - Val proxy by epoch, 40 held-out six-slot studies (same / 18 mm / other-study): untrained 0.288 / 0.297 / 0.284;
    ep1 0.734 / 0.170 / 0.493; ep2 0.697 / 0.120 / 0.434; ep3 0.694 / 0.117 / 0.419. Raw tokens 0.332 / 0.075 / 0.215.
- **Acceptance (a)/(b)** on held-out fold-0 val, 40 six-slot studies, seed 0.
  `lift3d_slot_agreement.py --select fold --transform scripts/train_olinguito.py:transform`
  → `slot_agreement_f0val40_{raw,olinguito}.json`

  | kind (mean over pairs) | same voxel raw → olinguito | 18 mm (centred) | other-study (raw) | same − other margin |
  |---|---|---|---|---|
  | different plane and sequence | 0.311 → **0.690** | 0.113 → 0.098 | 0.198 → **0.424** | +0.113 → +0.266 |
  | different plane, fluid FS | 0.317 → **0.713** | 0.093 → 0.105 | 0.176 → **0.411** | +0.141 → +0.302 |
  | same plane, fat-sat vs not | 0.712 → 0.820 | 0.183 → 0.103 | 0.426 → 0.440 | +0.285 → +0.379 |
  | same plane, similar contrast | 0.941 → 0.868 | 0.178 → 0.090 | 0.524 → 0.428 | +0.417 → +0.440 |
  | ceiling (4.5 mm self) | 0.936 → 0.943 | – | – | – |

  - **(a) PASS:** cross-plane same-voxel rises to the same-plane level (every cross-plane pair lands at 0.68–0.72).
  - **(b) MIXED:** the 18 mm control stays low (≈ 0.10). The other-study control DOUBLES (0.18–0.20 → 0.41–0.42),
    although the study-specific margin also roughly doubles. Part of the learned agreement is shared anatomy /
    position, despite the type-(b) negatives.
  - The one loss: same-plane similar-contrast drops 0.941 → 0.868.
- **Acceptance (c):** logistic probe on per-slot series means, fold 0.
  - Wide sweep C 0.0005–0.2 (the recorded protocol; the default 3-value sweep undershoots: PCA-128 0.7811).
  - Series means of projected tokens over all 20,130 series: `series_means_d64.npy`, 69 s GPU.
  - Output: `outputs/lift3d/pca_probe_olinguito_widesweep.json`.

  | representation | dim | probe AUC |
  |---|---|---|
  | PCA-128 (floor, reproduces the recorded 0.7832) | 774 | 0.7830 |
  | **olinguito alone** | 390 | **0.7693 (−0.0137, FAIL)** |
  | **olinguito + PCA-128 (concat)** | 1,158 | **0.7860 (+0.0030, ≥ floor)** |
  | full 768-d | 4,614 | 0.7948 |

  - The projection alone erases diagnostic content, as the §10 "known risk" predicted. Concat keeps it.
- **Gate reading:** (a) pass, (b) mixed (other-study control rises), (c) fails alone and passes as concat. Per the
  plan, the next step is markhor on `concat(aligned, raw)`, fold 0, lr 3e-3 + a high-side check, laddered vs 0.8417.
  Awaiting the coordinator's decision because (b) is not clean.
- **Trainer support ready:** `--olinguito-ckpt PATH --olinguito-mode concat|replace` in `scripts/train_lift3d_folds.py`.
  - The frozen projection runs on the GPU inside `forward()` before lifting, on per-call copies of the batch items.
    A first version mutated the items in place and double-projected the init-audit batch; caught by the smoke.
  - CPU smoke: adapter params 37,248 (= 192-channel tokens), init loss = expectation 0.5139, stage3 grad 0.0198.
    Defaults unchanged.

**Item 4: `addax` (i) reslice: GEOMETRY BUG FOUND AND FIXED; the first 40-study result is INVALID (15:2x).**
- The first 40-study run reported cross-plane same-voxel agreement FALLING (fluid FS 0.332 → 0.224, other
  cross-plane 0.310 → 0.232) and same-plane unchanged. Placement was checked before believing it:
  - Lifted intensity of original vs resliced slices of the 8 most oblique series (21–25°): corr only 0.27–0.47.
  - Core test sampling the original and the resliced FLOAT volumes at the same random 3D points: corr 0.38–0.61.
    So the reslice itself was wrong.
- **Cause:** `SeriesGeometry.patient_to_index` assumes all slices share one in-plane origin (slices differ only along
  the normal; the manifest enforces ≤ 0.5 mm in-plane drift). Resliced slice origins were set from each original
  slice centre, which steps along the OLD normal, so every slice after the first was misplaced in-plane by up to
  k · gap · sin θ.
- **Fix:** anchor at the middle slice and keep only the through-plane component along the new normal.
  - Core test after the fix: corr **0.984 / 0.993 / 0.990**, mean |diff| / mean 0.066–0.074 (double trilinear
    interpolation).
  - The untilted reference slots were always correct (token cosine 1.0000).
- The buggy agreement JSON is kept as `outputs/lift3d/slot_agreement_addax_i_BUGGYGEOM.json` (invalid). The 40-study
  cache is being rebuilt and the comparison re-run.
- **Measured on the 40 studies:**
  - Obliquity: sagittal 0° (the reference plane), coronal median 12.2° (p90 20.5°, max 25.4°), axial median 1.1°
    (p90 5.2°).
  - In-plane rotation of the row direction, not captured by the tilt angle: coronal median 11.9°, axial 11.9°.
- **Full-cache estimate:** 678,385 slices; CPU reslice 0.097 s / slice (1.5 h at 12 processes); GPU encode 454 img/s
  (0.4 h); 100 GB of PCA-128 tokens (+77 GB if a resliced slice cache is kept); 539 GB free on disk.
- **CORRECTED 40-study result (15:3x, fixed geometry): addax (i) does NOT raise cross-plane agreement → acceptance
  FAIL.** `outputs/lift3d/slot_agreement_addax_i.json`
  - **Placement validated first:** lifted intensity of original vs resliced slices on the 8 most oblique series
    (21–25°): corr **0.985–0.993** at pixel scale and **0.984–0.995** at token-cell scale. The 18 mm roll control is
    0.15–0.44.
  - **Agreement, §10 reference set (40 studies, same selection), mean over pairs, reference → addax (i):**

    | kind | raw same-voxel | centred | 18 mm (centred) | other-study (centred) |
    |---|---|---|---|---|
    | different plane, fluid FS | 0.332 → 0.321 | 0.388 → 0.373 | 0.093 → 0.086 | 0.235 → 0.229 |
    | different plane and sequence | 0.310 → 0.299 | 0.347 → 0.331 | 0.106 → 0.097 | 0.233 → 0.221 |
    | same plane, fat-sat vs not | 0.710 → 0.706 | 0.731 → 0.726 | 0.177 → 0.174 | 0.440 → 0.441 |
    | same plane, similar contrast | 0.936 → 0.936 | 0.935 → 0.935 | 0.177 → 0.177 | 0.499 → 0.500 |
    | ceiling | 0.935 → 0.935 | 0.928 → 0.928 | – | – |

    - All 11 cross-plane pairs move by −0.005 to −0.021 raw. Sagittal pairs are untouched, because sagittal is the
      reference plane.
  - **Reading:**
    - Removing obliquity does not make tokens of the same point agree across planes. In the §10 table the
      plane-of-cut itself dominates: a sagittal patch and a coronal patch of the same point are different images.
    - Reslicing costs a little: a second trilinear interpolation adds through-plane blur, and the canonical in-plane
      axes rotate coronal and axial images by a median 12° from their native orientation.
    - This measures (i) only. Variant (ii), reslicing every series into all three canonical planes, is the true common
      cut, at the price of the stripe artefacts §10 warns about. It is the remaining formulation if addax is pursued.
  - **Recommendation:** do NOT build the full addax (i) cache (≈ 1.4 h CPU + 0.4 h GPU + 100 GB) on this evidence.
    The code (`scripts/lift3d_addax_reslice.py`, geometry fixed and validated) stays ready for (ii).
  - Timing on this run: 0.089 s / slice CPU, 500 img/s GPU encode.

**`sitatunga` LAUNCHED (15:32:56, coordinator GO on the mixed olinguito gate): markhor on concat(olinguito, raw
PCA-128) tokens, fold 0.**
- **Config diff vs markhor:** `--olinguito-ckpt outputs/lift3d/olinguito/fold0/proj.pt --olinguito-mode concat`.
  - The frozen projection (fold-0 training studies only) is applied per token on the GPU before lifting; c_tok 64 +
    128 = 192.
  - Everything else is markhor: tamaraw, 8³ top-16, lr 3e-3, head ×1, token drop 0.1, slot drop 0.15, jitter ×1,
    batch 16, 60 epochs, patience off, seed 2026.
  - Params 3,760,684 (markhor + 12,288 adapter weights). Init loss 0.5039 = expectation.
- **Stall rule active** (markhor two-epoch form, stage3 ≤ 0.002 at ep14 AND ep15 → seeds 2027 / 2028, ≤ 2
  restarts), via `outputs/lift3d/queue_sitatunga.sh`.
  - Caveat: calibrated on 128-d markhor tokens; the ep14/15 values are logged either way.
- **Ladder:** vs markhor fold 0 = 0.8417 (+0.004). The high-side lr check waits for a gain.
- **To report at finish:** hard / typical; per-label deltas (menisci / ACL / OA vs diffuse labels); residual
  correlation with wmil (markhor-cv5 0.856); and whether any gain tracks the same-voxel − other-study gap.
  - The concat-token agreement row on the same 40 held-out fold-0 studies is running.
- **Coordinator's reasoning for GO:**
  - the study-specific margin doubles;
  - the concat probe passes (0.7860);
  - a shared anatomy/position prior need not hurt a net that already has grid position;
  - only the downstream score can settle (b), for ~1.2 h GPU.
- **Scale concern found after launch (15:3x), flagged to the coordinator; the run is unchanged pending a decision.**
  - Raw PCA-128 tokens have median L2 norm **32.8** (p10 29.0, p90 39.2; 30,000 tokens from 60 fold-0 series). The
    olinguito half is unit-norm.
  - So the projected half is a median **0.09 %** of each concat token's squared norm: per-dim RMS ≈ 0.125 vs ≈ 2.9,
    about 23× smaller.
  - The adapter's `Linear(192 → 32)` initialises every input column alike, so the projected dims start out
    near-silent. AdamW can grow those weights, but sitatunga may behave like markhor with 64 almost-zero inputs, and a
    null result would then not test olinguito.
  - The requested concat agreement row confirms it: plain-cosine same-voxel / other-study on the 40 held-out
    studies is identical to raw to 3 decimals (cross-plane 0.311 / 0.198 and 0.317 / 0.176).
  - **Ready fix:** `--olinguito-scale s` in the trainer (default 1.0 = the running config). s ≈ 23 equalises per-dim
    RMS. Relaunch as a new arm only on the coordinator's decision.
  - A balanced diagnostic row (each half unit-norm) is computing.
  - Epoch time is 138 s (projection on the GPU plus shared card), so the ETA is ~2.3 h, not 1.2 h.
- **Coordinator decision: option 1. sitatunga STOPPED at epoch 2 (15:39:59).**
  - The launcher and trainer tree were stopped by exact argv and verified with ps.
  - Folder `models/sitatunga/` kept with `NOT_A_RESULT.txt` ("scale-imbalanced, stopped at epoch 2, not a result").
  - Epoch 1–2 val was 0.5417 / 0.6851 (markhor 0.5377 / 0.6781).

**`tucotuco` LAUNCHED (15:40:43): sitatunga with a balanced concat, `--olinguito-scale 23`.**
- **Config:** otherwise identical: markhor settings + frozen fold-0 olinguito projection, concat, fold 0, lr 3e-3,
  seed 2026, 60 epochs, patience off, two-epoch stall rule (seeds 2027 / 2028). Ladder vs markhor fold 0 = 0.8417.
  Launcher `outputs/lift3d/queue_tucotuco.sh`.
- **Launch gate PASSED** (logged by the trainer on the first batch, 1.44 M tokens; stored as `olinguito_rms` in
  `fold0_meta.json`):
  - per-channel RMS: projected ×23 **2.875**, raw **3.026**, ratio **0.950** (limit 1.5×);
  - init loss 0.5039 = expectation 0.5039.
- **New trainer option:** `--olinguito-scale s` (default 1.0) plus the first-batch RMS log / meta field, so any later
  olinguito run records its input balance.
- ETA ~2.3 h (≈138 s / epoch on the shared card).
- **Agreement rows for the concat tokens** (coordinator request: does a gain track the same-voxel − other-study gap?).
  Same 40 held-out fold-0 six-slot studies, seed 0, raw cosine, same-voxel / other-study / gap. Files:
  `outputs/lift3d/slot_agreement_f0val40_{raw,olinguito,concat,concatbalanced}.json`

  | kind | raw PCA-128 | olinguito alone | concat as sitatunga saw it (scale 1) | concat, each half unit-norm |
  |---|---|---|---|---|
  | different plane and sequence | 0.311 / 0.198 / +0.113 | 0.690 / 0.424 / +0.266 | 0.311 / 0.198 / +0.113 | 0.496 / 0.308 / **+0.188** |
  | different plane, fluid FS | 0.317 / 0.176 / +0.141 | 0.713 / 0.411 / +0.302 | 0.317 / 0.176 / +0.141 | 0.512 / 0.291 / **+0.220** |
  | same plane, fat-sat vs not | 0.712 / 0.426 / +0.285 | 0.820 / 0.440 / +0.379 | 0.712 / 0.427 / +0.285 | 0.763 / 0.439 / +0.324 |
  | same plane, similar contrast | 0.941 / 0.524 / +0.417 | 0.868 / 0.428 / +0.440 | 0.941 / 0.524 / +0.417 | 0.903 / 0.485 / +0.418 |

  - At scale 1 the concat is numerically the raw token (projected half ~0.09 % of the squared norm), which is why
    sitatunga was stopped.
  - tucotuco's ×23 scaling (per-channel RMS ratio 0.95) is close to the balanced column: its cross-plane gap is
    +0.19–0.22, between raw (+0.11–0.14) and olinguito alone (+0.27–0.30).
  - The balanced column is the reference for "does tucotuco's gain track the gap".

**Item 3: `babirusa` step 1 DONE: every-slice per-patch logits of wmil-mlp-cv5, out of fold (15:00–15:49).**
- **Dump:** `scripts/lift3d_babirusa_dump.py` → `cache/lift3d_babirusa_logits/fold{0..4}/` (logits.f16 [rows, 24, 24, 12],
  series.csv, done.npy, meta.json).
  - Each fold k: the fold-k checkpoint on fold k's VALIDATION studies only, so every study's maps are out of fold.
    Every slice of every geom_ok series.
  - Real `StudyNetV2.forward(return_aux=True)` with one series present, ≤ 48-slice chunks, fp32. Chunking is exact: no
    depth module, no z-smoothing.
  - Triplets (k−1, k, k+1), reversed for right-knee sagittal (the token-dump convention). Meta via `normalise_meta`
    over the 2D cache.
  - Fold 0: 133,909 slices, 1.72 GiB. Runtime per fold: 557 / 646 / 601 / 545 / 512 s (202–264 img/s, shared card).
- **Eval-path checks, 40 random val studies per fold:**

  | fold | model k6 vs recorded preds (max \|dp\|) | k6 rebuilt from dump vs model k6: mean \|dp\| / max / Spearman |
  |---|---|---|
  | 0 | **0.0** | 0.0082 / 0.475 / 0.990 |
  | 1 | **0.0** | 0.0095 / 0.471 / 0.989 |
  | 2 | **0.0** | 0.0054 / 0.332 / 0.991 |
  | 3 | **0.0** | 0.0136 / 0.575 / 0.975 |
  | 4 | **0.0** | 0.0094 / 0.430 / 0.985 |

  - Checkpoint, meta normalisation and slot mapping are exact on every fold.
  - The dump-based rebuild uses DICOM-adjacent triplets at the 2D triplet centres. Production takes its k6 triplets
    from the padded 24-slice band (right-knee sagittal duplicates edge slices), so the rebuild is an approximation.
    Rank agreement 0.975–0.991, a few large cells. This affects only the check, not the dump.
- **Step 2 (running):** `scripts/lift3d_babirusa_consensus.py`.
  - Per study, sigmoid → lift with `lift_study` (same frame and mirror as the 3D arms).
  - Per label: top-16 mean of the cross-slot mean probability, top-16 of the per-voxel min over ≥ 2 covering slots,
    cross-slot std at the top voxels, best single-slot top-16. 48 features in total.
  - Then `gate0_residual.py --view cls` vs the wmil-mlp-cv5 OOF residual with a shuffled control.
  - Smoke test on 20 studies passed (finite, cons_min ≤ cons_mean ≤ best_slot).

**babirusa Gate #0: PASS (15:51), with a real cross-plane consensus component beyond reading more slices.**
- **Consensus features:** 4,407 studies × 48 features in 62 s (8 workers).
  `cache/embeddings/lift3d_babirusa_consensus_{uids.txt,present.npy,cls.npy,features.csv}`
- **Gate #0**: `gate0_residual.py --view cls`, 5-fold on the frozen report-hash folds, vs the wmil-mlp-cv5 OOF residual
  (OOF rank 0.8617) with a row-shuffled control. `outputs/gate0/lift3d_babirusa_consensus_cls.json`
  - Residual R² **+0.0310** (corr +0.180) vs shuffled −0.0039 → **gap +0.0349, PASS**.
  - Probe AUC on the features alone **0.8746**. Nested-weight blend with wmil **0.8776 (+0.0158)**.
  - Shuffled control: probe 0.4993, blend −0.0019.
  - Per-label residual R²: Baker's +0.102, Effusion +0.065, Medial Meniscus +0.059, Medial OA +0.057,
    Lateral OA +0.036, PF OA +0.034, ACL +0.014, Contusion +0.012, MCL +0.012; Lateral Meniscus −0.002,
    Synovitis −0.005, Fracture −0.013.
- **Attribution: consensus vs "more slices"** (the features read every slice, while wmil's eval reads 6 triplets per
  series from the 24-slice band):

  | readout / feature set | trained? | OOF rank AUC | hard | typical | blend with wmil k6 |
  |---|---|---|---|---|---|
  | wmil-mlp-cv5 recorded k6 (production readout) | – | 0.8617 | 0.7049 | 0.8752 | – |
  | every-slice top-32 → max over series, same logits | no | 0.8592 | **0.7164** | 0.8719 | rank-average **0.8688 (+0.0071)** |
  | probe on within-plane features only (best slot, 12) | logistic | 0.8672 | – | – | nested +0.0122 |
  | probe on cross-plane consensus only (mean / min / std across slots, 36) | logistic | **0.8738** | – | – | nested **+0.0159** |
  | probe on all 48 | logistic | 0.8746 | – | – | nested +0.0158 |

  - Every-slice alone, untrained, is not better than the band k6 readout (−0.0025; hard +0.012, typical −0.003). As a
    second view it averages to +0.0071, a readout-TTA effect: rank correlation with k6 is 0.873.
  - **Under the same logistic probe, cross-plane consensus beats within-plane features by +0.0066 AUC**, and residual
    R² 0.028 vs 0.017. Its wmil blend (+0.0159) beats the untrained every-slice TTA (+0.0071) by ~0.009.
  - So agreement across planes at the same 3D point carries signal wmil does not use, beyond coverage. The largest
    gains are on Baker's, Effusion, Medial Meniscus and Medial OA.
- **Caveats:**
  - These are stacked features on wmil's own outputs, with LLM-derived labels in the probe. Every study's maps are
    out of fold (fold-k model on fold-k val), and the probe is fold-aware, so there is no leakage.
  - This is a diagnostic probe, not a system, and is not registered on the leaderboard.
  - Deployment would need every-slice wmil inference at test time: ~154 slices per study × 5 fold models vs 6
    triplets per series today, several times the runtime, which matters for the efficiency track.
  - Proxy→LB transfer is unknown: it is a readout of the same model (TTA-like), not a new family.
- **Next formulations (not queued):**
  - (1) `dhole`, a small 3D CNN on the lifted 12-channel maps. The §10 leakage rule applies: fold-k maps on fold-k
    TRAINING studies are in-sample, so a clean number needs nested inner folds (~4 fine-tunes per outer fold).
    Standard OOF stacking may only be run as a screen labelled LEAKY.
  - (2) Cheaper and clean now: the consensus features as a fold-aware stacking head over wmil. Its OOF is exactly the
    gate's nested blend, 0.8776.
  - (3) An every-slice + consensus readout inside the wmil kit, if runtime allows.

**`tenrec` (coordinator item 1, 16:0x): fold-aware stacking head over wmil + babirusa consensus. STACKING DIAGNOSTIC;
NEEDS every-slice wmil inference at deploy.** `scripts/lift3d_tenrec_stack.py` → `models/tenrec`, `models/tenrec-tta`
(registered, campaign lift3d), `outputs/lift3d/tenrec_tenrec{,-tta}.json`.
- **Model:** per label, a logistic regression on [logit of the production OOF for that label, 48 cross-plane
  consensus features, 6 lifted-slot presence flags] (55 inputs), standardised on the training folds.
  - Trained out of fold on the frozen report-hash folds.
  - **C chosen by nested inner leave-one-fold-out CV** over the four training folds, grid 0.001–1. Chosen C = 0.01 in
    all five outer folds.
  - All inputs are out of fold: the production OOF, and babirusa maps from the fold-k model on fold-k val only.

  | base OOF | head CV ± sd | head OOF (rank) | hard | typical | base CV / OOF / hard / typical | Δ CV | Δ OOF | Δ hard | Δ typical | folds up |
  |---|---|---|---|---|---|---|---|---|---|---|
  | wmil-mlp-cv5 (k6) | **0.8777 ± 0.0070** | **0.8773** | 0.7258 | 0.8899 | 0.8620 / 0.8617 / 0.7049 / 0.8752 | **+0.0157** | **+0.0156** | +0.0210 | +0.0147 | 5/5 |
  | wmil-mlp-cv5-tta (shipped) | **0.8786 ± 0.0068** | **0.8782** | 0.7266 | 0.8908 | 0.8679 / 0.8677 / 0.7121 / 0.8810 | **+0.0106** | **+0.0105** | +0.0144 | +0.0097 | 5/5 |

  - Hard / typical here come from the script's rank pooling; `register_folds.py` reports 0.7222 / 0.8864 (k6) and
    0.7225 / 0.8870 (TTA) with its own pooling.
  - **Per fold:** k6 head − k6 = +0.0145 / +0.0200 / +0.0151 / +0.0164 / +0.0124. TTA head − TTA = +0.0103 / +0.0152 /
    +0.0106 / +0.0099 / +0.0071.
  - **Per label (k6 base):** ACL +0.021, MCL +0.025, Medial Meniscus +0.009, Lateral Meniscus +0.019, Medial OA +0.015,
    Lateral OA +0.026, PF OA +0.017, Effusion +0.012, Synovitis +0.007, Baker's +0.015, Contusion +0.006,
    Fracture +0.016. **All 12 improve.**
  - **Per label (TTA base):** ACL +0.019, MCL +0.019, Medial Meniscus +0.003, Lateral Meniscus +0.006, Medial OA +0.011,
    Lateral OA +0.017, PF OA +0.011, Effusion +0.010, Synovitis +0.004, Baker's +0.010, Contusion +0.002,
    Fracture +0.015. All 12 improve.
  - The head on TTA gains less than on k6 (+0.0105 vs +0.0156): TTA already captures part of the extra-window variance
    reduction. The head outcomes are nearly equal (0.8782 vs 0.8773).
- **Caveats:**
  - A learned stacker over the same model's outputs, not a new family. Proxy→LB transfer is unknown: it sits between
    TTA (which transferred) and cross-family blends (four failures).
  - The LB test is what gates `dhole`.
  - Deploy requires every-slice wmil inference plus lifting. The deploy-cost study (subsampled slices, T4 runtime vs
    the 8 h budget) is running.

**tenrec deploy-cost study (coordinator item 2, 16:1x): consensus features from a SUBSET of slices, same dump, no model
re-run.**
- **Method:** `lift3d_babirusa_consensus.py --slice-step s | --band-only`. The lift uses a geometry cut to the kept
  slices, so interpolation spans the gaps as a sparser acquisition would.
  - Smoke vs full-slice features on 20 studies: corr 0.979 (step 2), 0.941 (band).
  - tenrec rerun with `--no-write` on each variant, both bases. Log: `outputs/lift3d/tenrec_deploycost.log`.

  | slices used | slices / study (wmil images) | tenrec on k6: OOF / Δ vs 0.8617 / hard Δ | tenrec on TTA: OOF / Δ vs 0.8677 / hard Δ | folds up |
  |---|---|---|---|---|
  | every slice | ~154 | **0.8773** / +0.0156 / +0.021 | **0.8782** / +0.0105 / +0.014 | 5/5 |
  | 24-slice band (unique) | 83.3 | **0.8765** / +0.0148 / +0.021 | 0.8771 / +0.0094 / +0.014 | 5/5 |
  | every 2nd | 77.7 | 0.8758 / +0.0141 / +0.017 | 0.8768 / +0.0091 / +0.011 | 5/5 |
  | every 3rd | 52.6 | 0.8744 / +0.0127 / +0.016 | 0.8756 / +0.0079 / +0.012 | 5/5 |
  | every 4th | 40.1 | 0.8725 / +0.0107 / +0.015 | 0.8747 / +0.0070 / +0.013 | 5/5 |

  - Most of the gain survives subsampling. The band keeps 95 % of the full-slice k6 gain at 54 % of the slices;
    every 3rd keeps 81 % at 34 %.
  - Every per-variant head improves all 5 folds.
- **T4 runtime projection** (1,300 studies, 5 members, 8 h budget). Script
  `project_tenrec_runtime.py` (session scratchpad) → `outputs/lift3d/tenrec_runtime_projection.json`.
  - Cost model: members × 23 s ready (measured) + studies × windows × members × **0.163 s**. The 0.163 s is derived from
    the recorded "window-MIL ×5, no TTA ~1.8 h" (itself a projection, not a measured Kaggle wall-clock).
  - One window = one triplet position across the study's ~4.57 series.
  - The consensus pass costs slices / study ÷ 4.57 windows. k6 = 6 windows; shipped TTA = 16.

  | deploy option | windows / study | × today's k6 | projected T4 h | fits 8 h | head OOF |
  |---|---|---|---|---|---|
  | k6 alone (wmil ×5) | 6.0 | 1.00 | 1.80 | yes | 0.8617 |
  | TTA alone (shipped, LB 0.942) | 16.0 | 2.67 | 4.75 | yes | 0.8677 |
  | k6 + every 4th | 14.8 | 2.46 | 4.38 | yes | 0.8725 |
  | **k6 + every 3rd** | 17.5 | 2.92 | **5.19** | yes | **0.8744** |
  | **k6 + every 2nd** | 23.0 | 3.83 | **6.81** | yes | **0.8758** |
  | **k6 + band** | 24.2 | 4.04 | **7.17** | yes (tight) | **0.8765** |
  | TTA + every 4th | 24.8 | 4.13 | 7.33 | yes (tight) | 0.8747 |
  | TTA + every 3rd | 27.5 | 4.58 | 8.14 | no | 0.8756 |
  | TTA + every 2nd / band / all | 33.0 / 34.2 / 49.7 | 5.5 / 5.7 / 8.3 | 9.75 / 10.12 / 14.68 | no | 0.8768 / 0.8771 / 0.8782 |
  | k6 + all slices | 39.7 | 6.62 | 11.73 | no | 0.8773 |

  - **The k6-based head dominates the TTA-based one within budget.** k6 + every 3rd (0.8744, 5.2 h) beats shipped TTA
    (0.8677, 4.75 h) by +0.0067 OOF for ~0.45 h more.
  - k6 + band (0.8765, 7.2 h) is the most accurate option that fits, but the margin to 8 h is thin given the
    constant's uncertainty.
- **Caveats:**
  1. The window-MIL per-window constant is projected, not measured. Measure one wmil member's Kaggle wall-clock before
     picking an option near the budget.
  2. Extra DICOM decode is only roughly modelled: step options read slices outside the band production already
     decodes. The full-slice case adds ~0.06 h on 4 CPUs, so this is small.
  3. **Train / deploy mismatch to avoid:** the head was trained on SINGLE-model (out-of-fold) maps. At deploy, compute
     the features and apply the head PER MEMBER, then average the five members' predictions. Averaging the members'
     maps first would shift the feature distribution. The cost is the same.
  4. Efficiency track (+0.001 AUC ≈ 72 s): +0.0067 for +0.45 h (≈ 1,600 s ≈ +0.022 AUC-equivalent) is a loss there.
     Every option is accuracy-track only.
  5. LB transfer is untested (stacking on the same model's outputs).
- **Numbers for the LB test:** candidate k6 + every 3rd (best accuracy per hour) or k6 + band (best accuracy within
  budget), both vs the shipped TTA 0.942. `dhole` stays unqueued until tenrec's LB is known.

**`tucotuco` fold 0: FINISHED (16:43). Ladder FAIL: 0.8151 vs markhor 0.8417 (−0.0266).** `models/tucotuco` (registered,
campaign lift3d), `outputs/lift3d/fold0_compare_tucotuco_vs_markhor.json`.
- **Config:** markhor + frozen fold-0 olinguito projection, `--olinguito-mode concat --olinguito-scale 23` (first-batch
  per-channel RMS ratio 0.95). Seed 2026, 60 epochs, patience off. Wall time 3,738 s (61.6 s / epoch).
- **Result:** best **0.8151 @ep52**, last 0.8146. Hard 0.6441, typical 0.8277, clean train 0.8967.
  - vs markhor fold 0: **−0.0266 overall, hard −0.0559, typical −0.0230**; per-study median −0.0074, 46 % helped.
  - vs wmil f0: −0.0498.
- **Per label vs markhor (all negative):** ACL −0.030, **MCL −0.101**, Medial Meniscus −0.022, Lateral Meniscus −0.003,
  Medial OA −0.028, Lateral OA −0.021, PF OA −0.030, Effusion −0.015, Synovitis −0.028, Baker's −0.011,
  Contusion −0.006, Fracture −0.025.
  - The structural labels the alignment targeted (menisci / ACL / OA) do not gain.
- **Residual correlation with wmil:** 0.871 vs markhor's 0.880, slightly more decorrelated.
- **Curve (tucotuco / markhor val):**

  | epoch | 5 | 10 | 15 | 20 | 30 | 40 | 52 | 60 |
  |---|---|---|---|---|---|---|---|---|
  | tucotuco | 0.717 | 0.729 | 0.756 | 0.762 | 0.790 | 0.809 | **0.815** | 0.815 |
  | markhor | 0.716 | 0.743 | 0.782 | 0.810 | 0.832 | 0.840 | 0.837 | 0.837 |

  - Train: 0.778 vs 0.822 @ep20, 0.882 vs 0.933 @ep60. Val loss lowest 0.4332 @ep44 (markhor 0.4235 @ep39).
  - **A slower learner, not overfitting:** it lags from ep10 and never catches up.
- **nn-forensics:**
  - init loss = expectation;
  - logit std at best 1.09 (min 0.68), no collapse;
  - clip 0, 2 non-finite steps;
  - stall rule passed at ep14/15 (stage3 0.0031 / 0.0027).
  - stage3 grad median by epoch: 0.0065 @ep1, 0.0020 @ep5, 0.0025 @ep10, 0.0027 @ep15, 0.0034 @ep20, 0.0074 @ep30,
    0.014 @ep60. This is low through ep5–20, the slow-escape signature, below markhor f0's 0.0038 @ep14.
  - **The adapter does use the projected channels:** best.pt column norms 0.65–0.77 for the projected vs 1.18–1.38 for
    the raw columns (default-init mean 0.24). The projected share of weight energy is 10–15 % (uniform would be 33 %).
- **Reading:** on fold 0, seed 2026, adding the aligned channels hurts: −0.027, about 6× the one-fold noise, all labels
  down. Not a kill.
- **Confounds:**
  - (1) One seed, with a slow-escape-like trajectory (stage3 low to ep20). The seed-2026 plateau lottery measured on
    markhor folds 1–3 could explain part of the gap.
  - (2) The olinguito channels carry the shared anatomy / position component flagged by criterion (b). It may compete
    with the study-specific raw features and slow learning.
  - (3) The scale (×23) was set by RMS, not tuned.
- **Next formulations, not queued:**
  - (a) **Zero-init the adapter's projected columns.** The net then starts exactly as markhor and only uses the aligned
    channels if they help. This is the cleanest test of "do they add anything".
  - (b) A seed-2027 replicate of tucotuco and markhor fold 0, to separate the plateau lottery from the channels.
  - (c) Retrain olinguito with more / harder type-(b) negatives to fix the other-study rise before using it.

**`dibbler` LAUNCHED (2026-09-14 16:51:53): option (a). tucotuco with the adapter's 64 olinguito columns zero-initialised.**
Coordinator GO; options (b) and (c) are held until dibbler reports.
- **Config:**
  - markhor on concat(olinguito projection ×23, raw PCA-128) tokens: fold 0, lr 3e-3, seed 2026, 60 epochs, patience
    60 (off), token drop 0.1, slot drop 0.15, jitter 1.0.
  - Flags: `--olinguito-ckpt outputs/lift3d/olinguito/fold0/proj.pt --olinguito-mode concat --olinguito-scale 23
    --olinguito-zero-init`.
  - Stall rule on (markhor two-epoch form: stage3 ≤ 0.002 at ep14 AND ep15 → restart as dibbler-s2 / -s3 with seed
    2027 / 2028).
  - Launcher `outputs/lift3d/queue_dibbler.sh`, log `outputs/lift3d/dibbler.log`.
  - Ladder vs markhor fold 0 0.8417 (+0.004).
- **Mechanism (`build_net` in `scripts/train_lift3d_folds.py`):**
  - The net is built with the same CPU RNG state replayed, so every draw equals markhor's.
  - Adapter weights: the raw-token columns (64: onward) get markhor's; the projected columns (:64) are 0.
  - The aligned channels therefore contribute nothing at step 0 and only get used if the gradient opens those columns.
  - New per-epoch curve field `olinguito_weight_share`: the share of adapter weight energy on the projected columns,
    mean over the 6 slots. It is 0.0 at init; tucotuco sat at 10–15 %.
- **Fix found while building it:** `load_olinguito` constructed `OlinguitoProj` (random init draws, then overwritten by
  the checkpoint) inside the first forward. That advanced the global CPU RNG, so from step 1 on the slot-drop draws
  would have diverged from markhor's. The construction now runs under `torch.random.fork_rng(devices=[])`.
  - tucotuco ran before this fix. Its trajectory was therefore never draw-for-draw comparable to markhor anyway; its
    random init already differed because of the wider first layer.
- **Step-0 identity check: PASS** (CPU fp32, exactly run_fold's order: seeds → build_net → first 16 train studies,
  eval forward).
  - Init loss: dibbler 0.5038855 = markhor 0.5038855 = `models/markhor/fold0/meta` 0.5038855 (|d| 0.0).
  - First-batch logits, max |diff|:
    - 0.0 with the trainer's init head;
    - 0.0 with an identical random head (|logit| mean 0.790), so it is not trivially zero-vs-zero;
    - 0.0 in train mode with slot/token drop on from the same RNG.
  - Global CPU RNG is identical after the init forward. Parameter count 3,760,684 vs markhor's 3,748,396 (+12,288 zero
    weights).
  - Input RMS on the first batch: projected 2.875 vs raw 3.026, ratio 0.95.
  - GPU run caveat: cuDNN / autocast nondeterminism means the GPU trajectory is not bit-identical to markhor's run
    beyond step 0. Data order uses its own seeded generator and matches.
- **Launch gate in the queue:** RMS ratio within 1.5×, init loss = expectation (≤ 1e-4), and init loss = markhor's
  meta (≤ 1e-6).

**`dibbler` fold 0: FINISHED (17:44). Ladder FAIL: 0.8207 vs markhor 0.8417 (−0.0210); +0.0056 vs tucotuco.**
`models/dibbler` (registered, campaign lift3d); `outputs/lift3d/fold0_compare_dibbler_vs_markhor.json`,
`outputs/lift3d/fold0_compare_dibbler_vs_tucotuco.json`.
- **Result:** best **0.8207 @ep41**, last 0.8181. Hard 0.6436, typical 0.8343, clean train 0.8890. Wall time 3,135 s
  (52 s / epoch).
  - The launch gate passed (RMS ratio 0.95, init loss = markhor's to 0.0).
  - The stall rule passed at ep14 / ep15 (stage3 0.0029 / 0.0032).
- **vs markhor fold 0:**
  - −0.0210 overall, hard −0.0565, typical −0.0163.
  - Per-study median −0.0068, 43.8 % of studies helped. Most helped …53505756 +0.261, …65204905 +0.243; worst hurt
    …76179812 −0.260, …50901427 −0.237. None of them in the hard cohort.
  - vs wmil f0: −0.0443.
- **Per label vs markhor:** only 2 labels up. Up: Contusion +0.005, Lateral Meniscus +0.003. Down: **MCL −0.092**,
  Baker's −0.037, PF OA −0.030, Medial OA −0.025, ACL −0.022, Effusion −0.021, Lateral OA −0.019, Medial Meniscus
  −0.005, Synovitis −0.004, Fracture −0.004.
  - Same pattern as tucotuco, with MCL again the largest loss.
- **vs tucotuco:** +0.0056 (about 1.3× the one-fold noise of 0.0044), hard −0.0005, per-study median −0.0008, 49 %
  helped.
  - Mean per-label prediction Spearman: dibbler~tucotuco 0.809 > dibbler~markhor 0.772 > tucotuco~markhor 0.755.
- **Residual correlation with wmil:** 0.878 (markhor 0.880, tucotuco 0.871). Prediction Spearman with wmil 0.708.
- **Curve (val):**

  | epoch | 1 | 5 | 10 | 15 | 20 | 30 | 40 | 50 | 60 |
  |---|---|---|---|---|---|---|---|---|---|
  | dibbler | 0.537 | 0.716 | 0.729 | 0.762 | 0.777 | 0.804 | 0.819 | 0.818 | 0.818 |
  | tucotuco | 0.515 | 0.717 | 0.729 | 0.756 | 0.762 | 0.790 | 0.809 | 0.813 | 0.815 |
  | markhor | 0.538 | 0.716 | 0.743 | 0.782 | 0.809 | 0.832 | 0.840 | 0.838 | 0.836 |

  - Train: 0.792 vs markhor 0.822 @ep20; 0.898 vs 0.933 @ep60. Val loss lowest 0.4301 @ep39 (markhor 0.4235 @ep39).
  - Shape: peaked, then flat. A slower learner, not overfitting.
- **olinguito weight share** (share of adapter weight energy on the projected columns, mean over 6 slots):

  | init | ep1 | ep2 | ep3 | ep5 | ep10 | ep15 | ep20 | ep30 | ep40 | ep60 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 | 0.09 % | 2.9 % | 5.0 % | 7.9 % | 12.1 % | **12.4 %** | 12.2 % | 11.6 % | 11.3 % | 11.2 % |

  - best.pt, per slot: share 9.7–12.8 %; mean column norm 0.64–0.73 for projected vs 1.25–1.37 for raw.
  - tucotuco best.pt: share 10.4–15.3 %; column norms 0.65–0.77 vs 1.18–1.38.
- **Reading:**
  - Starting exactly from markhor did not keep the run on markhor's path. The gradient opened the zero columns to
    tucotuco's level within 10 epochs, and the run then followed tucotuco: val splits from markhor between ep5 (0.716
    both) and ep10 (0.729 vs 0.743), the same window in which the share climbs from 8 % to 12 %.
  - Its predictions end closer to tucotuco's than to markhor's.
  - So tucotuco's deficit was **not caused by its random init of the projected columns**. The training objective
    itself moves weight onto the aligned channels, and on fold 0 / seed 2026 that costs ~0.02 (hard ~0.057).
  - The share sits flat at ~11–12 % from ep10 in both runs, which looks like a stable operating point rather than
    drift.
- **Confounds:**
  - (1) One seed.
  - (2) The GPU run is not bit-identical to markhor after step 0 (cuDNN / autocast nondeterminism).
  - (3) markhor's seed-2026 fold-0 run is itself one draw of the plateau lottery: seed 2026 stalled on markhor folds
    1 and 3 and was slow on fold 2. Both olinguito runs show the slow-escape stage3 signature (dibbler 0.0020 @ep10).
  - Option (b), a seed-2027 replicate of markhor and dibbler on fold 0, is the test that separates "the channels
    hurt" from "both olinguito runs lost the lottery".
- **nn-forensics:**
  - Step-0 identity PASS (init loss = expectation = markhor).
  - Logit std at best 1.06 (min 0.68): no collapse.
  - clip 0; 2 non-finite steps (tucotuco also 2); 0 skipped; 0 non-finite predictions.
  - Stall rule passed.
  - Gradient does flow into the projected columns (share 0 → 12 %).
  - **Not yet run:** an input-shuffle probe on the olinguito half at best.pt (does the net rely on those channels at
    eval?), and a dose check (scale ×23 vs smaller).
  - **Not a kill.**
- **Next formulations (held for the coordinator; (b) and (c) were already listed):**
  - (b) The seed-2027 replicate pair.
  - (c) olinguito with harder other-study negatives.
  - (d) Throttle the channels, not just zero them: lr multiplier ≤ 0.1 or an L2 penalty on the projected columns,
    or a smaller scale. This tests whether a small use helps where a 12 % use hurts.
  - (e) Feed olinguito into a later stage (stage2 / stage3 skip) instead of the input adapter, so it cannot displace
    raw-token features at the first layer.

**Coordinator ~17:5x: every held 3D direction GO** (the verdict stays with the user). GPU lane in order (b) → (d) → (e); (c)
after (b); CPU lane addax (ii); dhole held until tenrec's LB exists. The (c) plan and a noise-floor note are in
`NEXT_STEPS_3d_lift.md` (§10 end, and the dibbler lines in §2).
- **(b) seed replicates, fold 0, seed 2027: LAUNCHED 17:53:33 in parallel.**
  - `markhor-s2` (markhor recipe) and `dibbler-s2` (dibbler recipe); stall restarts `-s3` / `-s4` at seeds 2028 / 2029.
  - Launcher `outputs/lift3d/queue_lift3d_arm.sh` (generic: markhor recipe + extra flags, launch gate, two-epoch stall
    rule).
  - Both launch gates OK: init loss 0.503886 = markhor meta (|d| 0.0); dibbler-s2 RMS ratio 0.95.
  - Two in parallel run at 75–89 s / epoch (52 s alone): +22 % throughput, card 12.8 GB, util 65–94 %.
  - Naming: seed replicates of existing arms keep the `-s2` = seed-2027 convention (`markhor-f2-s2`); they are not new
    arms.
  - Purpose: separate "the olinguito channels hurt" from "one lucky markhor draw". dibbler-s2 is judged against
    markhor-s2.
- **(d) `linsang` (name checked unused) = dibbler + lr ×0.1 on the adapter's 64 projected columns.**
  - Flag `--olinguito-col-lr-mult` in `scripts/train_lift3d_folds.py`.
  - It is not a gradient hook: under Adam a gradient scale cancels. Instead, the columns are snapshotted before each
    `scaler.step` and blended as `old + 0.1·(new − old)` after it. torch AdamW's update, decoupled decay plus moment
    step, is linear in lr and the moments never see lr, so this is exactly a per-column lr multiplier. A step skipped
    by the GradScaler leaves new == old.
  - **Proof, float64:** 20 AdamW steps (wd 0.02) with full-tensor step + throttle vs an oracle with the projected
    columns in their own param group at lr×0.1. Max |diff| 2.5e-16 (columns moved 4.9e-3); raw columns 0.0.
  - In-situ one real step (float32, real batch, perturbed columns): projected update = 0.1 × dibbler's to 7.5e-9, which
    is float32 roundoff on weights ~0.05. Every other entry is identical (0.0).
  - **Step-0 identity PASS:**
    - init loss 0.5038855 = markhor;
    - first-batch logits max |diff| 0.0 in eval and train mode with an identical random head;
    - global RNG identical to markhor after build and after the init forward;
    - olinguito weight share 0; params 3,760,684.
- **(e) `cuscus` (name checked unused) = late injection at stage2.**
  - Flag `--olinguito-inject stage2|stage3`; `TamarawNet(late_d, late_stage)` in `src/lift3d/net3d.py`.
  - The trainer keeps the concat lift; the net splits off the 64 olinguito channels, so token-drop draws match markhor's.
    The per-slot adapter sees only the 128 raw columns.
  - The olinguito channels are averaged over present (kept) slots, avg-pooled to 16³, and added to stage2's input
    through GroupNorm(8, 64) + a zero-init Conv3d(64→96, 1³). The late modules are built under `fork_rng`, so every
    other weight keeps markhor's draws.
  - New curve field `olinguito_late_wnorm` (0 at init).
  - Stage2 was chosen over stage3: 9 mm keeps more of the token-scale alignment than 18 mm. Stage3 is one flag away.
  - **Step-0 identity PASS:**
    - init loss 0.5038855 = markhor;
    - logits max |diff| 0.0 (eval and train mode, random head);
    - RNG identical after build and after the init forward;
    - params 3,754,764 (+6,368).
  - **Wiring checks:** the late conv gets gradient at step 0 (norm 0.150 vs stage2 conv 0.705), and a non-zero late
    conv changes the logits (max |diff| 0.28).
- **Regression:** existing `models/markhor` and `models/dibbler` best.pt load strictly into the edited net. Other
  `TamarawNet` builders (`lift3d_tta_eval.py`, `infer3d.py`) use the defaults, so they are unchanged. Parse rejects
  `--olinguito-col-lr-mult` without concat/adapter, and `--olinguito-inject` together with `--olinguito-zero-init`.
- **Queue:** `outputs/lift3d/queue_plan_chain.sh` waits for both (b) queues, then linsang (fold 0, seed 2026), then
  cuscus (fold 0, seed 2026). Sequential as ordered. Each has a launch gate, the stall rule, and restarts at 2027 / 2028.
  Ladder vs markhor 0.8417, +0.004.
- **addax (ii):** reslice every series of the 40 §10 reference studies into all three canonical planes, re-encode, and
  measure agreement on the common cut. Running on the CPU lane as a separate agent, with the placement validation
  first and a full-cache estimate.

**PAUSE (coordinator ~18:1x, user on a break):**
- Only `markhor-s2` and `dibbler-s2` continue (including a stall restart if one fires).
- The linsang → cuscus chain was stopped before launching anything (ps: no chain process; the two (b) queues and
  trainers still running).
- The addax (ii) agent was told to stop and to kill any processes it started.
- The (d) / (e) code stays as written. It is compiled and passed the checks above; no GPU runs.

**RESUME (2026-09-14 14:45) and FIRST PUBLIC-LB READ ON THE 3D FAMILY (submissions by the coordinator / user).**

| submission | local OOF (rank) | public LB | proxy→LB offset |
|---|---|---|---|
| markhor ×5, no TTA | 0.8346 | **0.899** | **+0.064** |
| markhor ×5 + diag3 TTA | – | **0.899** | TTA gain 0.000 |
| binturong ×5, no TTA | 0.8658 | 0.939 | +0.073 |
| binturong ×5 + TTA | – | 0.935 | TTA −0.004 |
| binturong + markhor blend (w 0.2), no TTA | 0.8717 (OOF blend) | **0.938** | local +0.0059 → LB **−0.001** vs binturong |

- **The 3D-lift family's offset is +0.064.** That is smaller than window-MIL's +0.074 / +0.076 (governing fact #1 holds: the offset is
  family-specific). So markhor's 0.027–0.031 OOF gap to the 2D systems becomes a ~0.040 LB gap.
- **TTA on markhor:** diag3 gains nothing on the LB.
- **The blend did not transfer, the 4th cross-family blend that didn't** (after +0.0054 → −0.012, +0.0081 → 0.000,
  +0.0109 → +0.001). This is consistent with governing fact #2: model-diversity averaging does not reach the LB,
  variance reduction does. The residual correlation of 0.864 was not enough.
- **Plan changes (coordinator):**
  - **kagu promotion paused, not resumed.** The killed partials `models/kagu-f{1,2,3}` stay for audit.
  - **zorilla skipped for now** (listed as open).
  - New order: (1) `scripts/lift3d_slot_agreement.py`; (2) `olinguito` alignment projection; (3) `babirusa` Gate #0;
    (4) `addax` (i) reslice check with a disk/time estimate; (5) plateau fix option 1 (head-lr warm-up) as a stall
    test.

**USER PAUSE (2026-09-14 ~09:50): all lift3d work stopped at the user's request (CPU and GPU needed).**
- **What was stopped:** the coordinator killed every lift3d process: promotion supervisor v4, the zorilla hold waiter,
  the kagu-f1/f2/f3 trainers and their DataLoader workers, and the GPU guard. These exits are **not crashes**. My
  watchers were stopped too.
- **In flight when stopped:**
  - `kagu-f1`, `kagu-f2`, `kagu-f3` (seed 2026) were killed mid-training at epochs ~38 / ~36 / ~35.
  - All three had passed the kagu stall rule at ep14+15: train AUC 0.7766/0.7851, 0.7926/0.8010, 0.7610/0.7642.
    kagu-f3 was the lowest, on the fold where markhor seed 2026 stalled.
  - Their partial dirs `models/kagu-f{1,2,3}/` are kept as they are for audit (no `fold_done.json`).
  - The trainer has no mid-fold resume, so on resume **they rerun from scratch**. The supervisor refuses dirs without
    `fold_done.json`, so move them aside first.
- **Never started:** `kagu-f4`, and `zorilla` (held until the promotions finish; its earlier 1-min start is in
  `outputs/lift3d/zorilla_started_early/`).
- **Complete at pause:**
  - **`markhor-cv5` merged and packaged:** CV 0.8348 ± 0.0132, OOF 0.8346, hard 0.6583, typical 0.8495; blend with
    binturong-cv5 w 0.2 +0.0059 / w 0.3 +0.0066 (5/5 folds).
    - Checkpoints (`models/markhor-cv5/checkpoints.json`): `models/markhor/fold0/best.pt`,
      `models/markhor-f1-s2/fold1/best.pt`, `models/markhor-f2-s2/fold2/best.pt`, `models/markhor-f3-s2/fold3/best.pt`,
      `models/markhor-f4/fold4/best.pt`.
    - Transparency variant `markhor-cv5-f2seed2026`: CV 0.8294.
  - Stall tests (fold 3, seed 2026): neither hoatzin nor colugo passes (`outputs/lift3d/stalltest_f3_result.json`).
  - margay (0.8078, probes done) complete. kagu fold 0 (0.8429) complete.
- **State files to check on resume:**
  - `outputs/lift3d/promote_state.json`
  - the hold flag `outputs/lift3d/promote_hold_launches`: removed at 08:40; should not exist
  - the pause flag `outputs/lift3d/promote_restarts_paused`: never created
  - `outputs/lift3d/arm_queue.log`
- **On resume:**
  1. Move `models/kagu-f{1,2,3}` aside.
  2. Restart `scripts/lift3d_promote_supervisor.py`. It rebuilds its state from disk and will relaunch kagu f1–f4.
  3. Relaunch `outputs/lift3d/queue_zorilla_hold.sh <new supervisor pid>`.
  4. Confirm with the coordinator before starting any GPU work.

Common to both arms: seed 2026, frozen report-hash folds, `load_targets` (LLM v2 labels + gold w=3.0), weighted BCE,
AdamW 1e-3 OneCycle, wd 0.02, clip 5, batch 16 studies, 60 epochs, patience 10, slot dropout 0.15, token dropout 0.1.
tamaraw adds rigid grid jitter.

## 2026-09-15/16 — LB results of the tenrec / blend submissions, bontebok-wmil, and the label-definition finding

**LB (submitted 2026-09-15 09:51 local, user request; kernels v1, gated on Kaggle output):**
- 56248206 wmil ×5 + TTA + markhor ×5 (0.8/0.2, global rank) → **0.942** = 56129528. Fifth cross-family blend with no LB gain (local CV +0.0058).
- 56248116 tenrec step3 → **0.934** (−0.004 vs wmil ×5 no-TTA 0.938; OOF +0.0127).
- 56248157 tenrec band → **0.923** (−0.015; OOF +0.0148). Confound, not resolved:
  - `src/lift3d/infer_tenrec.py:229` stops at TIME_BUDGET and leaves the rest at 0.5.
  - Band was the most expensive (projected 6.3–7.2 h from an unmeasured T4 constant).
  - If tenrec would otherwise score ~0.94, 0.923 matches ~2 % of studies left at 0.5 (arithmetic, hypothesis). Step3 would have needed ~50 % slower than projected, so its −0.004 is more likely genuine.
  - Resolving it needs a Kaggle-T4 timing run.
- Pattern: stackers / readouts fit on derived-label OOF gain locally and lose on the LB (kNN −0.001, label-noise −0.004, tenrec −0.004).

**bontebok-wmil** (xview campaign, CPU, `scripts/xview_bontebok_wmil.py`):
- CV 0.8707 vs k6 0.8620; shuffled-geometry control 0.8689.
- Geometry adds +0.0018 only (5/5 folds). Numbers are in LEADERBOARD. Not submitted.
- The rest of the xview queue is paused (smoke tests killed on user pause 2026-09-14 23:47).

**Labels: the gap is the definition, not report reading** (research: `NEXT_STEPS_labels.md`; memory `label-definition-mismatch`).
- **Host post 733343, confirmed verbatim via `kaggle competitions topics show`:**
  - Image reads by 2 MSK radiologists + adjudicator; borderline = negative.
  - ACL: high-grade partial or complete (>50 % fibres); mild signal change / degeneration negative.
  - MCL: high-grade partial or complete ACUTE; low-grade sprains and chronic changes negative.
  - Meniscus: signal definitely contacting the surface on ≥2 images, or morphologic abnormality.
  - OA: ≥ ~1 cm with >50 % thickness loss.
  - Effusion / Baker's: moderate or large.
  - Synovitis: no threshold.
  - Contusion: without a fracture line.
  - Fracture: acute.
- **The host allows OpenAI and other LLM APIs** for reading reports (733965).
- **Gold-57 vs published v2 levels:** ACL Y1 0/5, Y2 1/5; MCL Y1 0/6; effusion Y1 13/27; contusion Y2 11/24; synovitis UNK 14/41; fracture UNK 4/26.

**oribi** (`scripts/labels_oribi.py` → `cache/labels_oribi/report_labels_oribi.csv`):
- **What it is:** v2 target values remapped per finding × level to a Beta-shrunk P(gold+ | level). Prior = v2's value, k = 4; ordinal NO ≤ Y1 ≤ Y2 ≤ Y3 enforced by weighted PAV; confidences and verdicts unchanged.
- **Label-level AUC cannot judge a per-level remap:**
  - The full-fit table has the same AUC as v2 on every finding except Lateral OA (0.788 → 0.879 in-sample, from an UNK/NO reorder).
  - Leave-one-out (0.796) and 5-fold cross-fit (0.830) are biased DOWN, because studies that share a level get anti-ordered when their own label is held out.
- **Calibration (LOO, conservative):** Brier 0.146 → 0.123, log-loss 0.450 → 0.390. Improvements on ACL / MCL / contusion / OA / Baker's; synovitis and lateral meniscus slightly worse.
- **Next:** its value is testable only through training (LB probe: full-data wmil ×1 vs 56177732 at 0.935), which needs the GPU.

**Qwen3.8-27B rubric extraction** (user: "the free one with qwen"):
- An agent is building a local vLLM / llama.cpp extractor. Per finding × report: evidence quote, mention, 5-level certainty, rubric grade, acuity, all with logprob distributions.
- Prompt developed on non-gold reports and hashed before any gold scoring.
- Output tables `nilgai` / `duiker` / `certainty_soft` in `cache/labels_qwen38_rubric_v1/`.
- GPU is shared with the user's 3dgs viewers (~7 GB), with a total cap of ~30.5 GB.

## 2026-09-16 — oribi LB probe: gold-calibrated label VALUES do not transfer (0.934 vs 0.935)

**Design (pre-registered before the run).** One variable: the training label table. `models/oribi-wmil-full` =
`wmil-mlp-cv5` recipe, `--full-data --swa-start 22 --swa-end 30`, seed 2026, identical to `wmil-full-avg22-30`
(LB 0.935, 56177732), with `--train-label-table cache/labels_oribi/report_labels_oribi.csv`. Bands fixed in advance:
> 0.939 clear win · 0.931–0.939 inconclusive · < 0.931 does not transfer.

**Result: LB 0.934 (56264018), −0.001. Inconclusive band ⇒ no gain.**
- Training 6,726 s, 30 epochs, weight average of epochs 22–30. In-sample fold-0 monitor 0.9417 vs the reference's
  0.9566 — expected and not a quality signal, because the monitor is scored on the OLD labels while the run trained on
  the remapped ones (`3378 cells flip at 0.5`, target mean 0.3491 → 0.2749).
- Package `weights_oribifull` (346 MB, fp.sum −47.1821); CPU path check vs the run's own saved predictions on 40
  studies PASS; Kaggle gate: fingerprint ok, TTA off, 3 rows, 0 nulls.
- **Code confound ruled out first:** `scripts/xview_step0_check.py --mode identity` (CPU, 114 checks) — with the xview
  flags off, both `wmil-mlp-cv5` and `v2-dinobase-frozen6` fold-0 checkpoints load strictly and reproduce 40 recorded
  predictions (max |Δp| 5.1e-6 / 2.5e-6), and every arm's identity setting gives logits identical to the base (0.0).

**Reading (hypothesis, one seed / one model).** oribi changed only the VALUE attached to each report level, and its
targets are demonstrably closer to gold (LOO Brier 0.146 → 0.123, log-loss 0.450 → 0.390). The LB did not move. So
better-calibrated soft targets are not where the label gap costs us; what the rubric changes is **which cells are
positive** (mild ACL/MCL, small effusion, "not mentioned" synovitis), which only the grade-level extraction (`duiker`)
can express. This also matches the pattern that every value/weight-level label intervention so far read ≤ 0 on the LB
(down-weighting −0.004, second-LLM mix −0.001, tenrec stacker −0.004).

**Consequence:** no 5-fold rebuild on oribi (pre-registered rule: rebuild only on a clear win). The Qwen3.8 rubric-grade
extraction stays the live question; it was blocked at its first GPU run by the permission classifier and needs the user.

## 2026-09-16 — Qwen3.8-27B rubric extraction (`labels_qwen38_rubric_v1`): clean extraction, label-level AUC does NOT beat v2

**What ran.** Local Qwen3.8-27B (`RedHatAI/Qwen3.8-27B-INT4`, W4A16, text-only) under vLLM 0.29.0 in a separate venv
`/home/babi/llm-env`; nothing left the machine. One report per call, non-thinking, greedy, output pinned by a regex
grammar. Per finding: verbatim evidence quote → mention → 5-level certainty → rubric grade → acuity, each categorical
field carrying the renormalised distribution over allowed values read from RAW top-20 logprobs (before the grammar
mask) at the value's first token. Prompt frozen BEFORE any gold scoring:
**`3d6c9fef295db61a1f6bbc4013750f454d9e9427d576913300b90c3d0ab976ed`** (p1, schema v1, 10 synthetic multilingual
few-shots, developed on 36 NON-gold reports). Full pass 4,407 reports, 2,742,344 output tokens, 289.9 min, **0 parse
failures**, card peak 29,305 MiB under the 30.5 GB shared-card cap. Artifacts in `cache/labels_qwen38_rubric_v1/`
(`raw.jsonl` 44 MB, `nilgai.csv`, `duiker.csv`, `certainty_soft.csv`, `per_cell_long.parquet`,
`nilgai_mask_cell_weights.csv`); gold check `outputs/labels/qwen38_rubric_v1_gold_check.json`; rerun commands in
`NEXT_STEPS_labels.md`.

**Result — macro AUC on the 57 matched gold studies (2,000 paired bootstrap vs published v2 = 0.8700, reproduced):**

| table | macro | Δ vs v2 | 95 % CI | untied-pair AUC (table vs v2) |
|---|---|---|---|---|
| certainty_soft | 0.8591 | −0.0109 | [−0.0341, +0.0104] **spans 0** | 0.9237 vs 0.9413 |
| nilgai | 0.8258 | −0.0442 | [−0.0655, −0.0237] | 0.9587 vs 0.9617 |
| duiker | 0.7879 | −0.0822 | [−0.1137, −0.0509] | 0.9537 vs 0.9620 |

Diagnostics: soft certainty alone **0.8642**; P(grade ≥ cut-off) alone **0.6873**. κ vs v2 verdicts over all 4,406
covered reports: nilgai 3-class **0.810**, duiker binary 0.570; worst languages hr 0.640, bg 0.711, tr 0.725.

**Reading (hypothesis; label level only, no model trained on these targets yet).** The extraction itself is sound —
zero parse failures, raw allowed-value mass 0.9999, and the states are monotone and well calibrated: duiker POS is
nearly pure (ACL 21/21, PF OA 10/10, Baker's 6/7, Medial Meniscus 23/27), ACL runs INTACT 0/21 → LOW_GRADE 1/6 →
HIGH_GRADE 3/3 → COMPLETE 14/14, MCL runs INTACT 0/32 → GRADE1 0/5 → GRADE2 7/10 → GRADE3 2/2. Two things explain
the deficit, and neither is "the reports can't be read":
1. **Ties, not mis-ranking.** duiker is a hard 0/1 table; on pairs where both tables discriminate it scores 0.9537 vs
   v2's 0.9620, a 0.008 gap. AUC punishes the ties a binary target creates by construction.
2. **The rubric cut-off is stricter than the radiologists' own reads, measurably so.** Effusion graded SMALL is
   **13/22 = 59 % gold-positive** (NONE_OR_PHYSIOLOGIC 1/9), so cutting at "moderate or large" discards real
   positives; duiker NEG still holds 14/31 gold positives for Effusion, 7/33 PF OA, 5/20 Baker's, 4/18 Fracture.
   Unmentioned synovitis is **14/41 = 34 %** gold-positive — reproducing the documented figure, and confirming those
   cells must be masked (`--cell-weights`), never trained as negatives.

**Consequence.** This does not settle the rubric hypothesis: the oribi probe showed label VALUE calibration does not
transfer, and this test measures label ranking, not what a model trained on these targets scores. What it does give
is a measured direction. Ranked next steps (user decides): (1) move the effusion cut-off to SMALL and rebuild duiker
only — no re-extraction needed; (2) **klipspringer** — replace the hard cut with the measured P(gold+ | finding,
state), LOO-shrunk, which attacks the ties and the calibration gap together and whose counts are already in the
gold-check JSON; (3) train on `certainty_soft`, which is statistically indistinguishable from v2 at label level while
still carrying the rubric grades, with the mask applied; (4) only then an LB probe (full-data ×1, 56177732 recipe),
where |Δ| < 0.004 is inconclusive.

**Caveat.** The dev set contained no high-grade MCL tear, so the positive side of that cut-off was never exercised on
a real report before the freeze; MCL POS is 9/12 on gold, on n=12.

## 2026-09-16 — Qwen3.8-27B rubric-grade label extraction: complete, and at LABEL level it does not beat v2

**What ran.** Local `RedHatAI/Qwen3.8-27B-INT4` under vLLM 0.29 (separate venv), frozen prompt
`3d6c9fef295db61a1f6bbc4013750f454d9e9427d576913300b90c3d0ab976ed` (p1/schema v1, 10 synthetic multilingual few-shots,
developed on 36 NON-gold reports and hashed BEFORE any gold scoring; `--all` refuses on hash drift). All 4,407 reports,
2,742,344 output tokens, 289.9 min, **0 parse failures**, card peak 29,305 MiB under the 30.5 GB shared cap.
Per finding it emits evidence quote, mention, 5-level certainty, rubric grade and acuity, each with the renormalised
top-20 logprob distribution.

**Gold check (57 matched studies, 2,000 paired bootstrap; v2 reproduces its documented 0.8700, so the harness is sound):**

| table | macro AUC | Δ vs v2 | 95 % CI |
|---|---|---|---|
| v2 (published) | **0.8700** | — | — |
| certainty_soft | 0.8591 | −0.0109 | [−0.0341, +0.0104] spans 0 |
| nilgai | 0.8258 | −0.0442 | [−0.0655, −0.0237] |
| duiker | 0.7879 | −0.0822 | [−0.1137, −0.0509] |

**The two diagnostics that explain it:** soft certainty ALONE scores 0.8642 (indistinguishable from v2), while
P(grade ≥ rubric cut-off) ALONE scores **0.6873**. The hedge dimension carries the ranking; the rubric-grade dimension
does not — because the host's cut-offs are stricter than the annotators' own reads. Measured: effusion SMALL is
**13/22 = 59 %** gold-positive (NONE_OR_PHYSIOLOGIC 1/9), so cutting at "moderate or large" discards real positives;
duiker NEG still holds 14/31 Effusion gold positives, 7/33 PF OA, 5/20 Baker's, 4/18 Fracture.

**The extraction itself is well calibrated**, so this is a cut-off problem, not a reading problem: duiker POS is nearly
pure (ACL 21/21, PF OA 10/10, Med Men 23/27) and the ladders are monotone (ACL INTACT 0/21 → SPRAIN 1/5 → LOW_GRADE 1/6
→ HIGH_GRADE 3/3 → COMPLETE 14/14; MCL INTACT 0/32 → GRADE1 0/5 → GRADE2 7/10 → GRADE3 2/2). κ vs v2 verdicts over all
4,406 reports: 0.810 (nilgai 3-class), weakest on hr/bg/tr, the languages leaning on Stoller grade numbers.

**Caveats.** Label-level AUC is not the target metric and structurally penalises a hard 0/1 table via ties (on pairs
both tables discriminate, duiker 0.9537 vs v2 0.9620). MCL's positive side was never exercised on a real dev report
before the freeze. 278 cells are hedged POSSIBLE yet carry a cut-off grade (counted positive, grade-driven).

**LB probe started (the arbiter):** `models/certainty_soft-wmil-full`, full-data ×1, 56177732 recipe, only
`--train-label-table certainty_soft.csv --cell-weights nilgai_mask_cell_weights.csv` changed. Mask verified in the log:
`12427 cells scaled (12427 to 0) ... kept-study set unchanged`; target mean 0.3491 → 0.1561, 8,225 cells flip at 0.5.
Reference 0.935 (published labels), oribi 0.934 (value recalibration).

### 2026-09-16 (same day, CPU) — klipspringer: gold-fitted state values do not generalise

`scripts/labels_klipspringer.py`. Keeps the extracted states and changes only the VALUE: state = grade argmax
(NOT_STATED → certainty bucket `NS_ASSERTED`/`NS_HEDGED`/`NS_NEGATED`; `NOT_MENTIONED` its own state), target =
`(k·prior + gold_pos)/(k + n)` with k = 4 and **prior = duiker's hard rubric decision** (0.85 at/above the cut-off,
0.10 below), so the rubric is the prior and gold only moves it. Folds in the effusion finding by measurement rather
than as a separate table: SMALL lands at 0.52 (13/22 gold-positive) instead of being cut to 0.

| estimate | macro AUC | Δ vs v2 (0.8700) | 95 % CI | untied-pair AUC |
|---|---|---|---|---|
| in-sample (fitted on the same 57 gold) | 0.8694 | −0.0007 | [−0.0188, +0.0157] | 0.9382 vs 0.9412 |
| **5-fold cross-fit (headline)** | **0.7980** | −0.0721 | [−0.0959, −0.0484] | 0.8770 vs 0.9357 |
| leave-one-out | 0.7672 | −0.1029 | [−0.1289, −0.0774] | 0.8677 vs 0.9340 |

**Reading.** The in-sample number is circular by construction (fitted and scored on the same 57 studies) and is an
upper bound only. LOO < CV < in-sample reproduces the oribi artifact measured earlier (0.796 / 0.830 / ≈v2): holding a
study out moves its own state's value against its label and anti-orders everyone sharing that state, so both honest
estimates are biased down. Even so, the least distorted one (0.798) is below `certainty_soft` (0.8591) and below v2,
so klipspringer **does not clear the bar** as a probe candidate. The untied-pair column is the diagnostic that matters:
0.877 for klipspringer CV5 against 0.9537 for duiker — held-out fitted values do not merely tie fewer pairs, they
actively mis-order them. Cause is sample size, not principle: ~84 free values from 696 gold cells, with most states at
n = 5–20 (only 27 cells, 3.9 %, sit in states with n ≤ 3). The fit also shows non-monotonicities nothing constrained
(Fracture OLD_OR_HEALED 0.28 at n=1 vs STRESS 0.44 vs ACUTE 0.65; Baker's RUPTURED 0.49 under MODERATE_OR_LARGE 0.84).

**Consequence.** Two independent results now point the same way: oribi recalibrated label VALUES and the LB did not
move (0.934 vs 0.935); klipspringer recalibrates them much more richly and does not survive held-out label scoring.
The value dimension looks exhausted. What is still untested is the STATE dimension — which cells count positive — and
only a training/LB probe can test it, which is what the `certainty_soft` full-data ×1 run is for. If a calibrated
variant is still wanted afterwards, the cheap versions are (a) `duiker` with the effusion cut moved to SMALL — one
threshold informed by one measured number (13/22), versus klipspringer's ~84, and still untested; (b) PAV-enforced
monotone ladders to remove the inversions above; (c) sharing state values across findings to cut the parameter count.

### 2026-09-16 (CPU) — effusion-cut and PAV variants: both negative, and (a) fails for an exact reason

`scripts/labels_label_variants.py` → `duiker_effsmall.csv`, `duiker_effsmall_cv5_gold.csv`, `klipspringer_pav*.csv`,
`label_variants_summary.json`. All scored in the same harness (`outputs/labels/qwen38_rubric_v1_gold_check.json`).

| table | macro | Δ vs v2 (0.8700) | 95 % CI | Effusion AUC |
|---|---|---|---|---|
| duiker (reference) | 0.7879 | −0.0822 | [−0.1137, −0.0509] | 0.7072 |
| duiker_effsmall, in-sample | 0.7875 | −0.0825 | [−0.1139, −0.0506] | 0.7027 |
| duiker_effsmall, cut chosen per fold | 0.7831 | −0.0870 | [−0.1198, −0.0552] | 0.6496 |
| klipspringer_pav, in-sample | 0.8693 | −0.0007 | [−0.0189, +0.0158] | 0.7410 |
| **klipspringer_pav, CV5** | **0.8015** | −0.0685 | [−0.0912, −0.0461] | 0.7410 |
| klipspringer_pav, LOO | 0.7676 | −0.1025 | [−0.1285, −0.0770] | — |

**(a) is dead for a precise reason, and it retires my own recommendation.** Effusion `SMALL` is 13/22 = 59.1 %
gold-positive; effusion prevalence in gold is 34/57 = 59.6 %. A state whose positive rate equals the base rate carries
no discriminative information. Promoting it purifies the negative group (31 cells @ 45 % → 9 @ 11 %) while diluting
the positive group (24 @ 83 % → 46 @ 72 %), and the net rank effect is slightly negative. The threshold-selected
cross-fit, which prices the single degree of freedom by choosing the cut on training folds, picked the **original
rubric cut in 4 of 5 folds**. So "SMALL is 59 % positive" was never evidence of a mis-set threshold — it was the
prevalence, and I over-read it in the previous entry.

**(b) is real but negligible.** Weighted PAV on each finding's ordinal ladder removed every inversion
(Fracture `OLD_OR_HEALED` 0.28 / `STRESS` 0.44 / `ACUTE` 0.65 now ordered; Baker's likewise) at zero parameter cost,
and moved the honest estimate by +0.0035 (CV5 0.7980 → 0.8015). Nowhere near v2 or `certainty_soft`.

**Useful decomposition.** The fitted route helps where states are many-valued and well populated, and hurts where the
fit is degenerate: klipspringer_pav CV5 vs duiker gives Medial OA 0.881/0.798, Baker's 0.888/0.739, PF OA 0.837/0.750,
ACL 0.982/0.957 — but Synovitis 0.559/0.691, Lateral Meniscus 0.744/0.833, Contusion 0.674/0.774.

**Standing:** `certainty_soft` (0.8591, CI spanning zero vs v2) remains the best table at label level; no hard-cut or
fitted refinement beat it. Value-dimension work is now three-for-three negative (oribi on the LB, klipspringer and
these two variants on held-out label scoring). The state dimension is still open and only the running `certainty_soft`
LB probe tests it. No probe queued for any variant.

## 2026-09-16 — VERDICT: rubric-grade relabelling does NOT transfer. certainty_soft LB 0.892 vs 0.935

**56278159 — `certainty_soft` (Qwen3.8-27B rubric labels), window-MIL ×1 full-data, no TTA: LB 0.892.**
Reference 56177732, identical recipe and seed on the published labels: **0.935**. Δ **−0.043**, far outside the
pre-registered "does not transfer" band (< 0.931). Single-variable change: only `--train-label-table` plus the
mandatory `--cell-weights` mask.

**Run was clean, so the result is about the labels, not the plumbing.** Trained 6,312 s; checkpoint = average of epochs
22–30; mask verified (`12427 cells scaled (12427 to 0) ... kept-study set unchanged`); packaged 346 MB; CPU path check
vs the run's own saved predictions on 40 studies max |Δp| 1.51e-5, Spearman 1.000000, PASS; Kaggle gate passed
(fingerprint ok, TTA off, 3 rows, 0 nulls, not the benchmark).

**The whole label campaign, four independent nulls:**

| intervention | dimension | local | LB |
|---|---|---|---|
| oribi (gold-calibrated values) | value | LOO Brier 0.146 → 0.123 | **0.934** vs 0.935 |
| klipspringer (measured P(gold+ \| state)) | value | CV5 0.7980 vs v2 0.8700 | not probed |
| duiker_effsmall (effusion cut at SMALL) | value | 0.7831; cross-fit chose the ORIGINAL cut 4/5 folds | not probed |
| **certainty_soft (rubric grades + certainty)** | **state** | gold 0.8591, CI spans 0 | **0.892** vs 0.935 |

**Reading (hypothesis, one seed / one model).** The extraction itself was good — 0 parse failures, duiker POS nearly
pure, monotone ladders, κ 0.810 vs v2 — so this is not a reading failure. The rubric's stricter definitions cut the
training positive mass from a 0.3491 mean to 0.1561, and a model trained on that sparser target ranks the hidden test
markedly worse. Fewer, purer positives cost more in ranking than the definition alignment gains. The gold check said
certainty_soft ≈ v2 (CI spanning zero); the LB says −0.043. That gap is itself the lesson: **57 gold studies cannot
predict LB transfer**, and label-level AUC is not a proxy for trained-model quality.

**Consequence:** the label direction is closed. Production labels (`report_labels_v2` + gold) stay. No 5-fold rebuild.
The idle GPU should go back to architecture work (the paused xview campaign: tamandua, 7 fold-0 runs, ~12 GPU-h,
smoke-checked, identity checks 114/114).

## 2026-09-17 — Query-token campaign, first arm: bharal-wmil (anchor × add) fold 0 = 0.8666 vs 0.8649

**Plain:** the anatomically-anchored finding queries, added to window-MIL through a zero-initialised gate, land
+0.0017 above the control on fold 0 — a hair under the +0.002 gate the user set, and inside the fold-0 noise floor,
so this run alone neither clears nor fails the idea. The mechanism is real, though: permuting the patch coordinates
at evaluation time (no retraining) costs −0.022, and the learned radii came out exactly as the design predicted
(tight for ACL / MCL / OA / menisci / Baker's, wide for effusion / synovitis / marrow findings).

**Config:** `scripts/train_v2_folds.py` COMMON (DINOv2-B, last 6 blocks @ 8e-6, lr-new 1e-3, k 4/6, batch 4, 60 ep,
patience 10, OneCycle, seed 2026, meta 1) + `--window-mil 1 --window-head mlp --window-topk 32 --xv-lq anchor
--xv-lq-join add`; label set = published `report_labels_v2` + gold (targets identical to the control). Block:
`src/dualstage/queries.py` (d 256, 4 heads, fp32, no dropout), 305k params; anchors from `FINDING_ANCHORS`,
σ init 15 / 40 mm. Wall: 5,861 s on a shared card (two lanes for the first 33 min).

**Result:** fold 0 holdout **0.8666 @ep15** (train 0.9172, hard 0.7286, typical 0.8774; last ep25 0.8588); control
`wmil-mlp-cv5` fold 0 0.8649 → **+0.0017** (gate +0.002; noise floor ≈ 0.002). α at best epoch −0.052 (sign is
arbitrary: the read-out weights are free). Anchor shifts 0.3–1.4 mm (mean 0.5): the anatomical init was not
contradicted. σ: ACL 7.3, MCL 8.1, Lat OA 8.9, Lat Men 9.6, PF OA 9.6, Med OA 10.2, Med Men 10.3, Baker's 11.7,
Synovitis 29.2, Effusion 34.1, Contusion 43.3, Fracture 49.5 mm. Medial/lateral pairs stayed mirror-symmetric to
< 1 mm. `fold0/anchors.json`, `fold0/shuffle_control.json`, explorer campaign `queries`.

**Controls (eval-time, free):** coordinates permuted within study: 0.8446 / 0.8448 / 0.8452 (3 seeds) →
**−0.0217**; slots permuted: 0.8666 ×3 → 0.0000. Reading: the block reads location, not sequence identity. Note the
plain re-score reproduced `preds_val.csv` to 3e-8.

**Next:** `steenbok-wmil` (row D, the same block with the distance bias removed) is running; A − D is the
attribution. Fold 2 for bharal is worth running if steenbok lands below it, gate or no gate.

### 2026-09-17 — steenbok-wmil (free × add): 0.8641, and the gate never opened

**Plain:** the anchor-free twin of bharal scored 0.8641 (control 0.8649), but its gate α stayed at 0.0004 for the
whole run — the block never contributed, so this is not a test of "queries without anatomy"; it is the base
recipe re-run with a slightly perturbed trajectory, which puts the fold-0 noise floor at about 0.001. Bharal's
α opened to −0.052 under identical conditions: an anchored query has a usable signal from the first steps, so
its gate gets a consistent gradient; an unanchored one starts as noise and the zero-initialised gate stays shut.

**Config:** as bharal-wmil with `--xv-lq free --xv-lq-join add` (same seed, labels, block, 305k params minus anchors).
**Result:** fold 0 **0.8641 @ep21** (train 0.9462, hard 0.7425, typical 0.8736; last ep31 0.8544) → −0.0008 vs
control. Slot-permutation control: 0.8641 ×3, delta 0.0 (inert block). α at best epoch 0.0004; attn_max 0.26.
Registered, campaign `queries`.

**Consequences:** (1) A − D = +0.0025 cannot be read as "anatomy adds 0.0025": D never engaged. (2) The zero-init
gate is a trap for arms whose signal is weak at init — the same mechanism the kiang/jerboa res_init 0.1 choice in
xview avoids. (3) D's real test comes from `wisent-wmil` (replace, no gate) and `kea-wmil` (reweight, β zero-init —
watch β). Cheap follow-up after the cross: steenbok with `--xv-lq-alpha-init 0.05` (flag to add; breaks step-0
identity by design, like res_init 0.1).

### 2026-09-17 — tahr-wmil (compartment × add): 0.8673, +0.0024 — first arm over the +0.002 gate

**Plain:** seven anatomical compartment queries (notch, medial, lateral, patellofemoral, posterior, marrow,
capsule), each finding reading only its compartment through the hand-written table, beat the window-MIL control
by +0.0024 on fold 0 and lifted the hard cohort by +0.025 over bharal. The block uses the geometry (permuting
coordinates at eval costs −0.013) and its radii again came out tight for focal compartments and wide for marrow /
capsule. Gate cleared; next rung is fold 2.

**Config:** as bharal-wmil with `--xv-lq compartment --xv-lq-join add` (7 queries, `COMPARTMENTS` init, table
`FINDING_COMPARTMENTS`; 12×7×256 masked read-out weights). Seed 2026, published v2 labels + gold.
**Result:** fold 0 **0.8673 @ep26** (train 0.9649, hard **0.7537**, typical 0.8776; stopped ep36) vs control
0.8649 → **+0.0024**; vs bharal 0.8666 (+0.0007, inside noise). α −0.062. Anchor shifts 0.2–1.2 mm; σ notch 6.8,
lateral 7.9, PF 8.4, medial 9.1, posterior 11.0, capsule 32.5, marrow 44.0 mm.
**Controls:** coords permuted 0.8530 / 0.8528 / 0.8559 → **−0.0134**; slots permuted → +0.0000. Plain re-score
reproduces preds_val to 3e-8. Registered, campaign `queries`.
**Reading:** tying findings to compartments (fewer queries, shared anatomy) did at least as well as one anchor
per finding, with a clearly better tail. Whether the +0.0024 survives fold 2 (control 0.8747) decides promotion.

### 2026-09-17 — dikdik-wmil (series × add): 0.8648 — null; the wmil additive row is complete

**Plain:** per-series queries (one factorised query per finding and sequence, attending within each series in 2D)
were engaged — the gate opened to −0.060 and the attention is very peaked — and changed nothing: 0.8648 vs the
control's 0.8649. With all four rows now scored on the window-MIL base under the additive join, the pattern is
clean: the two rows with 3D anchors sit above the control (+0.0017, +0.0024), the two without sit at or below it.

**Config:** as bharal-wmil with `--xv-lq series --xv-lq-join add`. **Result:** fold 0 **0.8648 @ep33** (train
0.9752, hard 0.7275, typical 0.8748; ran to ep43 on late gains). α −0.0595, attn_max 0.90. Slot-permutation
control 0.8637 / 0.8646 / 0.8636 → −0.0009. Registered, campaign `queries`.

**wmil × add row (all vs 0.8649):** A anchor 0.8666 (+0.0017) · B series 0.8648 (−0.0001) · C compartment 0.8673
(+0.0024 ✓) · D free 0.8641 (−0.0008, gate never opened). Coordinate-shuffle costs: A −0.022, C −0.013.

### 2026-09-17 — bharal-cls (anchor × add, CLS base): 0.8690, +0.0185 — the big one so far

**Plain:** on the plain DINOv2 classifier, the anchored finding queries added 0.0185 on fold 0 — nine times the
gate — and put the cls base ABOVE every window-MIL run in the campaign. The reading is the same one that made
window-MIL work: the CLS readout pools away where things are, and a query anchored at the ACL / the medial
compartment / the patella reads the patch tokens at that place across every series. Permuting the coordinates at
eval costs −0.029, the largest coordinate dependence measured yet.

**Config:** COMMON + `--window-mil 0 --xv-lq anchor --xv-lq-join add`, seed 2026, published v2 labels + gold.
**Result:** fold 0 **0.8690 @ep15** (train 0.9272, hard 0.7378, typical 0.8792; stopped ep25) vs
`v2-dinobase-frozen6` fold 0 0.8505 → **+0.0185**. α −0.070; anchors moved 0.3–1.2 mm; σ ACL 8.6, MCL 8.4,
PF 8.5, menisci / OA 9.5–9.9, Baker's 11.1, effusion 31.9, synovitis 32.1, contusion 32.0, fracture 42.5 mm.
**Controls:** coords permuted 0.8388 / 0.8408 / 0.8416 → **−0.0286**; slots permuted → +0.0000. Registered,
campaign `queries`.

**Caveats:** one fold, one seed; the cls base starts 0.0144 below wmil, so part of the gain is headroom — but
the absolute 0.8690 exceeds wmil's 0.8649, which headroom alone cannot explain. Fold 2 (control 0.8697) is the
test; if it holds, the deploy question (header geometry at inference) becomes worth wiring.

### 2026-09-17 — steenbok-cls (free × add, CLS base): 0.8490 — inert block, second noise-floor measurement

**Plain:** same story as steenbok-wmil: without anchors the query starts as noise, the zero-init gate never opens
(α 0.0007, attention perfectly uniform), and the run is the plain classifier re-trained under a perturbed
trajectory: 0.8490 vs 0.8505. Together with the wmil twin this puts the fold-0 noise floor at 0.001–0.002 — the
scale against which bharal-cls's +0.0185 and tahr-wmil's +0.0024 should be read.

**Config:** COMMON + `--window-mil 0 --xv-lq free --xv-lq-join add`. **Result:** fold 0 **0.8490 @ep22** (train
0.9561, hard 0.7000, typical 0.8610; stopped ep32). Slot control 0.0. Registered, campaign `queries`.
**Consequence:** the D row is only testable through `wisent` (replace) / `kea` (reweight, watch β), or with a
non-zero α init — unchanged from the wmil reading.

### 2026-09-17 — tahr-cls (compartment × add, CLS base): 0.8621, +0.0116; per-finding anchors win here

**Plain:** compartment queries on the classifier gained +0.0116 — a large, clean gain — but less than the 12
per-finding anchors of bharal-cls (0.8690). That flips the window-MIL ordering, where compartments were slightly
ahead. Reading: window-MIL already localises through top-32 patch pooling, so the coarse 7-place prior suffices;
the plain classifier has no spatial readout at all, so it benefits from the finer 12-place one.

**Config:** COMMON + `--window-mil 0 --xv-lq compartment --xv-lq-join add`, seed 2026, published v2 labels.
**Result:** fold 0 **0.8621 @ep16** (train 0.9253, hard 0.7145, typical 0.8753; stopped ep26) vs 0.8505 → **+0.0116**.
α −0.071; anchors moved 0.6–1.1 mm; σ notch 7.3, PF 8.4, lateral 8.5, medial 9.5, posterior 11.5, capsule 29.9,
marrow 40.3 mm. **Controls:** coords permuted 0.8387/0.8382/0.8404 → **−0.0230**; slots → 0.0000. Registered.

**Cross-base summary of the additive row (each vs its own control):**
| row | wmil (ctrl 0.8649) | cls (ctrl 0.8505) |
|---|---|---|
| A anchor (12, 3D) | 0.8666 (+0.0017) | **0.8690 (+0.0185)** |
| C compartment (7, 3D) | **0.8673 (+0.0024)** | 0.8621 (+0.0116) |
| B series (no coords) | 0.8648 (−0.0001) | — |
| D free (no anchors) | 0.8641 (−0.0008, inert) | 0.8490 (−0.0015, inert) |
Coordinate-shuffle cost: wmil −0.013…−0.022, cls −0.023…−0.029. Anchored rows use geometry on both bases; the
unanchored rows never engage.

**Tooling note:** adding the `xv_lq.anchor_anatomical_mm` buffer mid-campaign (for the random/frozen anchor-init
controls) made earlier checkpoints unloadable; `scripts/lq_common.load_state_backfilled` restores that one constant
and still fails loudly on anything else. tahr-cls's control was re-run with it.

### 2026-09-17 — kudu-cls: random anchors do NOT migrate to anatomy (user's question, answered)

**Plain:** the user asked whether the network localises findings without being supervised to. The decisive control
started the 12 query anchors at random positions (uniform ±35 mm, one shared radius, no focal/diffuse hint) and let
them train exactly as bharal-cls did. They did not move: 0.08 mm on average over 30 epochs, and their distance to
the anatomically-correct positions was 38.8 mm at the start and 38.7 mm at the end. The block never engaged
(α 0.0008, attention max 0.0012 = uniform) and scored 0.8502 against the control's 0.8505.

**Answer:** NO, not with this architecture. The coarse "where" in bharal-cls comes from the anatomy we wrote down
from host post 733343; the model exploits it (coordinate shuffle −0.0286) but does not rediscover it. Two
independent arms now show the same failure to bootstrap: `steenbok` (no anchors) and `kudu` (wrong anchors).

**What IS learned without spatial supervision, given the anchors:** the radii (ACL 15 → 8.6 mm, MCL → 8.4,
Baker's → 11.1 vs effusion → 31.9, fracture → 42.5), which series each finding reads (PF OA 46 % axial, MCL 78 %
coronal), and the token-level pattern inside a window. Those come from 12 binary study labels alone.

**Config / result:** COMMON + `--window-mil 0 --xv-lq anchor --xv-lq-join add --xv-lq-anchor-init random`, seed
2026. Fold 0 **0.8502 @ep20** (train 0.9531, hard 0.6818, typical 0.8639). Controls: coords 0.8502 (+4e-7), slots
0.8502 (0.0). Per-anchor migration in `models/kudu-cls/fold0/anchors.json`. Registered, campaign `queries`.

**Caveat on the mechanism, not the verdict:** a zero-initialised gate cannot open on a signal that starts as noise,
so this measures "random anchors do not bootstrap under THIS join", not "3D positions are unlearnable in
principle". A non-zero α init, or the `replace` join (no gate at all), would test the stronger claim. `gaur-cls`
(anatomical anchors FROZEN) is running next and prices the other side: how much the refinement is worth at all.

### 2026-09-17 — bharal-cls fold 0 on the LB: 0.924, ABOVE the pre-registered band

**Plain:** the anchored-query model beat the like-for-like window-MIL single fold on the real leaderboard, 0.924
against 0.918, and beat my own pre-registered expectation of 0.915–0.922. That matters more than the margin: I
predicted the CLS family would give back most of its local gain through a worse proxy→LB offset, and it did not.

**Numbers:** submission 56302512 (duplicate 56302509 — my error, one slot wasted). Local fold-0 holdout 0.8690 →
LB 0.924, i.e. a **single-fold offset of +0.055**, against window-MIL's single-fold +0.053 (0.8649 → 0.918). So
the anchored-query readout's +0.0041 local advantage in absolute terms transferred as +0.006, roughly 1:1, rather
than being eaten by the family offset. This is the first LB measurement of the anchored-query family.

**What it does not yet say:** one fold, one seed. Our production system is still `window-MIL ×5 + TTA` at 0.942,
and a 5-member anchored-query ensemble is unmeasured. The comparison that matters next is fold 2 (local) and, if
it holds, ×5 (LB).

**Deploy note:** this is the first submission that computes per-token 3D patient coordinates at inference time.
The Kaggle log confirms the path worked on the hidden test: fingerprint ok, geometry derived for every present
series, no fallbacks.

### 2026-09-17 — gaur-cls (frozen anchors): 0.8683 vs bharal-cls 0.8690 — the refinement is worth nothing

**Plain:** freezing the anchors and radii at the hand-written anatomical values, so nothing spatial ever trains,
scores the same as letting them train: 0.8683 against 0.8690, a gap of 0.0007 inside the noise floor. Combined with
kudu (random anchors never move and the block stays inert), the mechanism is now fully characterised: **the entire
+0.018 comes from the anatomy we supplied**, not from anything the network works out or refines.

**Config / result:** COMMON + `--window-mil 0 --xv-lq anchor --xv-lq-join add --xv-lq-anchor-init frozen`, seed
2026. Fold 0 **0.8683 @ep18** (train 0.9380, hard 0.7307, typical 0.8796; stopped ep28). Verified frozen: max
anchor shift 0.0 mm, σ still exactly 15 / 40 mm. α −0.074, so the gate opens exactly as in bharal-cls.

**The mechanism trio, all on the CLS base, control 0.8505:**
| arm | anchors | fold 0 | reading |
|---|---|---|---|
| `bharal-cls` | anatomical, trainable | 0.8690 | +0.0185, LB 0.924 |
| `gaur-cls` | anatomical, FROZEN | 0.8683 | refinement worth −0.0007 (noise) |
| `kudu-cls` | random, trainable | 0.8502 | never moves, block inert, = control |
| `steenbok-cls` | none | 0.8490 | gate never opens |

**Consequence for the campaign:** the valuable artefact is the anchor TABLE, not the learned parameters. Two
practical follow-ups, both cheap: (a) ship `frozen` rather than trainable — same score, 36 fewer free parameters
and no risk of drift; (b) the obvious way to improve the arm is a BETTER TABLE (per-finding anisotropy, a second
anchor for elongated structures like the MCL), not more capacity. Also note the earlier σ story is now qualified:
the learned radii (ACL 15 → 8.6 mm) looked like evidence of learned localisation, but freezing σ at the crude
15 / 40 mm costs nothing — the sharpening was real but not load-bearing.

### 2026-09-18 — bharal-cls ×5: CV 0.8691, the first system to beat window-MIL locally

**Plain:** all five folds of the anchored-query arm are in, and it is ahead of our production architecture on the
frozen 5-fold split for the first time in the project: CV 0.8691 against window-MIL's 0.8620, OOF 0.8688 against
0.8617. Every fold is positive against its own control, with a tight spread.

| fold | bharal-cls | control (`v2-dinobase-frozen6`) | delta | best ep |
|---|---|---|---|---|
| 0 | 0.8690 | 0.8505 | +0.0185 | 15 |
| 1 | 0.8587 | 0.8378 | +0.0209 | 22 |
| 2 | 0.8811 | 0.8697 | +0.0114 | 17 |
| 3 | 0.8668 | 0.8546 | +0.0122 | 16 |
| 4 | 0.8700 | 0.8542 | +0.0158 | 21 |
| **CV** | **0.8691 ± 0.0072** | 0.8534 ± 0.0102 | **+0.0157** | — |

OOF(rank) 0.8688, hard 0.7062 (wmil 0.7027), typical 0.8760 (wmil 0.8720). Seed 2026, published v2 labels,
`--window-mil 0 --xv-lq anchor --xv-lq-join add`. Merged with `scripts/wmil_merge_folds.py`; registered, campaign
`queries`.

**What is NOT yet known:** the LB. Fold 0 alone gave 0.924 (offset +0.055) against the window-MIL single fold's
0.918 (+0.053). If the ×5 offset behaves like the ×1 one, 0.8688 + ~0.055 lands near 0.944 vs window-MIL ×5
no-TTA 0.938 — but cross-family offsets have mis-ranked us before (five blends), and TTA is refused for anchored
arms, so 0.942 (wmil ×5 + TTA) is the number to beat overall and it has a tool this arm does not.

**Tooling fix:** `wmil_merge_folds.py` refused the merge because fold 0's record predates the `lq_anchor_init` /
`lq_anchor_spread_mm` flags added on 2026-09-17. Verified the only difference was those two keys at their defaults,
then made the guard compare EFFECTIVE configs (missing keys filled from `XviewConfig` defaults, and logged). A fold
that genuinely used a non-default value is still refused.

### 2026-09-18 — bharal-cls ×5 on the LB: 0.939. Ahead of the like-for-like bar by 0.001, behind the accuracy slot

**Plain:** the 5-member anchored-query ensemble scored 0.939. That edges past window-MIL ×5 no-TTA (0.938) — the
honest like-for-like comparison, since TTA is refused for anchored arms — but sits below our accuracy slot, which
is window-MIL ×5 **with** TTA at 0.942. Locally this system was +0.0071 ahead of window-MIL; on the LB that became
+0.001. The local ranking overstated the transfer, for the sixth time in this project.

**The mechanism, measured:** offset = LB − OOF. bharal-cls ×5: 0.939 − 0.8688 = **+0.070**. window-MIL ×5:
0.938 − 0.8617 = **+0.076**. The anchored-query family's ensemble offset is 0.006 lower, which consumes almost
exactly the local advantage. Note this contradicts the SINGLE-FOLD reading: there the offsets were +0.055 (bharal)
vs +0.053 (wmil), i.e. bharal's was slightly *higher*. Offsets are not stable between ×1 and ×5 within a family —
a new caution for this project, and the reason a ×1 probe cannot license a ×5 expectation.

**Where that leaves the two finals:** unchanged. Accuracy slot stays `window-MIL ×5 + TTA` (0.942); efficiency slot
stays `window-MIL ×1 full-data` (0.935). bharal ×5 is a genuine third system at 0.939 and, being a different
family with a different error structure, is the most promising blend partner we have — but every cross-family
blend so far (5 of 5) failed to transfer, so that has to be measured, not assumed.

**What would actually beat 0.942 from here:** (a) a TTA policy valid under fixed coordinates (shift the anchors
with the pixels, or restrict TTA to k_eval changes which do not move pixels) — window-MIL gets +0.004 from TTA and
this arm currently gets nothing; (b) the anchored-query readout on the window-MIL base at ×5 (fold 0 was only
+0.0024 there, so this is the weaker bet); (c) a bharal ⊕ window-MIL blend, measured on OOF first and then probed.

### 2026-09-18 — tahr-cls ×5: CV 0.8678, statistically the same as bharal ×5

**Plain:** the compartment-query twin finished all five folds at CV 0.8678 / OOF 0.8675, against bharal's
0.8691 / 0.8688. A gap of 0.0013 — inside the noise floor. So at five folds it does not matter whether each
finding gets its own anchor (12) or shares one of seven compartments; on fold 0 alone bharal looked 0.0069 ahead,
which was fold-0 noise, not a real ordering. Both beat window-MIL ×5 locally (+0.0058 and +0.0071).

| fold | tahr-cls | bharal-cls | control | tahr delta |
|---|---|---|---|---|
| 0 | 0.8621 | 0.8690 | 0.8505 | +0.0116 |
| 1 | 0.8590 | 0.8587 | 0.8378 | +0.0212 |
| 2 | 0.8802 | 0.8811 | 0.8697 | +0.0105 |
| 3 | 0.8682 | 0.8668 | 0.8546 | +0.0136 |
| 4 | 0.8697 | 0.8700 | 0.8542 | +0.0155 |
| **CV** | **0.8678 ± 0.0073** | 0.8691 ± 0.0072 | 0.8534 | **+0.0144** |

OOF 0.8675, hard 0.7061 (bharal 0.7062 — identical), typical 0.8748. Registered, campaign `queries`.

**Decision: NOT submitting it.** It is a near-duplicate of a system already measured on the LB at 0.939, and the
expected difference is under the LB's resolution. A slot is better spent on (a) a TTA policy valid under fixed
coordinates, or (b) a bharal ⊕ window-MIL blend probe — the two things that could actually pass 0.942. Recommend
the user decides which; both are cheap.

**Campaign accounting:** the additive row is complete on both bases (8 arms), the mechanism trio is complete
(kudu / gaur / steenbok), and two ×5 promotions are done. Still unrun: the reweight and replace joins (16 arms,
`bash outputs/queries/queue_gpu.sh` resumes and skips what is finished).

### 2026-09-18 — OOF blend probe: bharal ×5 ⊕ window-MIL ×5 = +0.0101, the largest local blend gain measured here

**Plain:** rank-averaging the two ×5 systems gains +0.0101 OOF at w=0.4 (0.8789 vs bharal's 0.8688), positive on
**all five folds and all twelve labels**. That is bigger than any blend we have tried. The catch is that five of
five previous cross-family blends also gained locally and delivered ≤ 0 on the LB — including one at +0.0109,
almost exactly this size, which returned +0.001.

**Why this case is arguably different, stated before the probe:** the project rule is "variance reduction
transfers, model-diversity averaging does not". Every previous blend paired a strong member with a clearly weaker
one (markhor 0.899 against binturong 0.939; the 3D lift; the frozen probes) — diversity-seeking. Here the members
are of near-equal standalone strength (LB 0.939 and 0.938, OOF 0.8688 and 0.8617) and their residual correlation is
**0.866** — high, i.e. the gain is mostly variance reduction rather than new error structure. By our own rule that
is the kind that transfers. This is a prediction, recorded now so it can be scored either way.

**Numbers** (`outputs/queries/blend_probe.json`, `scripts/lq_blend_probe.py`): sweep peaks flat between w=0.4 and
w=0.5 (0.8789 / 0.8786), so the weight is not delicately tuned. Per fold at w=0.4: 0.8814 / 0.8673 / 0.8896 /
0.8761 / 0.8811. Per label, every finding improves; largest MCL +0.0144, Fracture +0.0133, Synovitis +0.0118,
Lateral OA +0.0113, smallest ACL +0.0029.

**Recommendation:** worth a submission slot — the first blend here whose mechanism is variance reduction rather
than diversity. Note TTA is refused for the bharal half, so the blend competes against wmil ×5 + TTA 0.942 without
TTA of its own; the k-only TTA work (item 2) applies to the bharal half and would stack.

### 2026-09-18 — kea-wmil (free × reweight): 0.8655, and a qualification to an earlier conclusion

**Plain:** the anchor-free queries, under the reweight join, reached 0.8655 against the control's 0.8649. Below the
gate, so not a win — but it is the first unanchored arm whose gate genuinely opened (β −0.227, attention max 0.57,
against ~0.001 for the additive twins that stayed inert). That qualifies what I wrote after `steenbok` and
`kudu`: "unanchored queries do nothing" was partly an artefact of the zero-initialised ADDITIVE gate, which cannot
open on a signal that starts as noise. Given a join that engages, they reach parity. They still do not reach the
anchored arms (+0.0017 / +0.0024 on this base), so the anatomy prior remains the source of the gain — but the
mechanism claim is now narrower and more accurate.

**Config / result:** COMMON + `--window-mil 1 --window-head mlp --window-topk 32 --xv-lq free --xv-lq-join
reweight`, seed 2026. Fold 0 **0.8655 @ep17** (train 0.9223, hard **0.7330**, typical 0.8756; stopped ep27).
Slot-permutation control −0.0000. Registered, campaign `queries`.

**One number worth remembering:** hard cohort 0.7330 is the best of any window-MIL arm measured (control 0.7027,
`bharal-wmil` 0.7286, `tenrec` family aside). The overall score is flat but the tail improved, which is the
opposite profile to the anchored arms. If a blend ever wants a tail-focused member, this is the candidate — and it
is a reminder that a flat aggregate can hide a real per-cohort change.

### 2026-09-18 — goral-wmil (compartment × reweight): the join decides whether anatomy is usable

**Plain:** anchored compartment queries under the reweight join scored 0.8665 vs 0.8649 — below gate — but the
informative number is the control: permuting the token coordinates at evaluation costs **0.0007**, essentially
nothing, where the additive anchored arms lose 0.013–0.029. The block is not idle (β 0.343, attention max 0.60);
it has simply learned a window weighting that owes nothing to the anatomy we supplied. Together with `kea-wmil`
(unanchored × reweight, 0.8655) the two reweight arms are within 0.001 of each other and both are geometry-blind.

**Conclusion, which narrows an earlier one:** it is not enough to inject anchors — the JOIN determines whether the
prior can be exploited. Adding a per-finding logit (additive) uses the anatomy; biasing which windows the MIL pool
trusts (reweight) does not, presumably because the top-32 pool can reach the same windows by other means and the
cheaper route wins. The remaining unanchored reweight arms were dropped at this point: `kea` + `goral` already
answer the question, so the cross was trimmed from 16 remaining arms to 6.

**Config / result:** COMMON + `--window-mil 1 --window-head mlp --window-topk 32 --xv-lq compartment --xv-lq-join
reweight`, seed 2026. Fold 0 **0.8665 @ep27** (train 0.9596, hard **0.7469**, typical 0.8759; stopped ep37).
Controls: coords −0.0007, slots −0.0000. σ 11–14 mm focal, 38–49 mm diffuse; anchors moved ≤ 1.16 mm.

**Second observation worth keeping:** both reweight arms have the best hard-cohort numbers of any window-MIL arm
(0.7469 and 0.7330 vs control 0.7027). Flat overall, better tail — the opposite profile to the anchored additive
arms. That is a per-cohort effect an aggregate score hides, and the kind of thing that makes a blend member.

## 2026-09-18 — 🥇 BLEND bharal ×5 ⊕ window-MIL ×5 = LB 0.945. New project best, and the prediction held.

**Plain:** the blend scored 0.945, beating our previous best (window-MIL ×5 + TTA, 0.942) by 0.003 and beating
either member alone by 0.006–0.007. This is the first cross-family blend in the project to transfer at all — the
previous five gained locally and returned ≤ 0 — and the reason recorded BEFORE the submission is the reason it
worked.

**The prediction, as written on 2026-09-18 before submitting:** "every previous blend paired a strong member with a
clearly weaker one (markhor 0.899 with binturong 0.939) — diversity-seeking. Here the members are of near-equal
standalone strength (LB 0.939 and 0.938) and their residual correlation is 0.866 — high, i.e. the gain is mostly
variance reduction rather than new error structure. By our own rule that is the kind that transfers." It did.

**Numbers:** OOF 0.8789 → LB 0.945, blend offset **+0.066**. Members: bharal ×5 OOF 0.8688 → 0.939 (+0.070),
wmil ×5 OOF 0.8617 → 0.938 (+0.076). The local gain of +0.0101 delivered +0.006 on the LB — about 60 % transfer,
where diversity blends delivered 0–10 %.

**🔴 RULE UPDATED.** The old statement in CLAUDE.md — "model-diversity averaging does not transfer; variance
reduction does" — was right in substance but had been applied too bluntly as "cross-family blends do not
transfer" after five failures. The correct rule, now with a positive instance:
- **Blending two members of NEAR-EQUAL standalone strength transfers** (this: 0.939 ⊕ 0.938 → 0.945, ~60 % of the
  local gain).
- **Blending a strong member with a weaker one does not** (markhor 0.899 into 0.939 → 0.938; the frozen probes;
  the kNN and label-noise stackers).
- The diagnostic to run before spending a slot is the pair's standalone LB gap, not the OOF gain.

**Consequence for the two finals:** the accuracy slot should move to this blend (0.945) from wmil ×5 + TTA (0.942).
The efficiency slot is untouched (wmil ×1 full-data, 0.935) — this blend is 10 members and by far our slowest
submission. **Both slot choices are the user's call.**

**What this makes worth trying next:** the blend's bharal half currently gets no TTA at all (refused for anchored
arms), while the wmil half's TTA policy was worth +0.004 standalone. The k-only TTA item — no new code needed — now
stacks on top of a 0.945 rather than a 0.939.

### 2026-09-18 — CNN encoder, the potoroo LR pair: 0.8511 (3e-4) and 0.8496 (1e-3) vs DINOv2 0.8649

**Plain:** an EfficientNet-B3 under the exact window-MIL recipe reaches 0.8511 at its better learning rate, 0.0138
below DINOv2-base. Running two learning rates was the point — a single one would have measured our LR choice
rather than CNNs — and they agree: 3e-4 beats 1e-3 by 0.0015, so the deficit is not an LR artefact.

**What this settles that the old baseline could not.** `cv5-12sl-60ep` (efficientnet_b3, CV 0.8424) differed from
the DINOv2 recipe in four ways at once: 12 slices, lower resolution, pooled-CLS readout, different fine-tune
regime. Holding everything but the encoder fixed: the modern readout lifts efficientnet_b3 to 0.8511 (+0.0087) and
DINOv2 still leads by 0.0138. **The readout explained ~39 % of the old 0.02 gap; the encoder explains the rest.**
The "CNNs are enough on small data" hypothesis is not supported here — at least not for EfficientNet at 10 M
parameters, and note our DINOv2 runs overfit heavily (train 0.93 vs holdout 0.87) yet still generalise better.

**Numbers:** lr 3e-4 → 0.8511 @ep25 (train 0.9321, hard 0.6809, typical 0.8649); lr 1e-3 → 0.8496
@ep41 (train 0.9284). Control `wmil-mlp-cv5` fold 0 = 0.8649, hard 0.7027. Both registered,
campaign `cnn`. Stride-16 tap (441 tokens) so "top-32 windows" stays comparable to DINOv2's 576.

**The half of the acceptance rule that is still unmeasured:** residual correlation. A CNN at 0.851 correlating
0.65 with bharal/wmil would still be a valuable blend member — that is exactly how the 0.945 blend was built — but
correlation needs a 5-fold OOF, i.e. 4 more runs (~6 h) on a member that is 0.014 behind. **Decision put to the
user rather than taken.**

## 2026-09-18 — WEIGHT EMA: +0.0080 on bharal, +0.0059 on the CNN, from one flag

**Plain:** averaging the weights during training — θ_ema(t) = 0.999·θ_ema(t−1) + 0.001·θ(t), shipped instead of the
live weights — lifted bharal-cls fold 0 from 0.8690 to **0.8770** and the EfficientNet arm from 0.8511 to
**0.8570**. Same seeds, same splits, one flag. It costs nothing at inference and one extra eval pass per epoch in
training.

| run | live weights | EMA weights | best | vs no-EMA | EMA won |
|---|---|---|---|---|---|
| `bharal-cls-ema` | 0.8648 @ep16 | **0.8770** @ep16 | 0.8770 | **+0.0080** | 23 / 26 epochs, mean +0.0092, max +0.0205 |
| `potoroo-lr3e4-ema` | 0.8462 @ep28 | **0.8570** @ep28 | 0.8570 | **+0.0059** | 36 / 38 epochs, mean +0.0082, max +0.0157 |

**Both architectures gain by a similar margin**, so this is a general trainer improvement rather than the CNN trick
it is usually described as. My mid-run reading that it favoured the DINOv2 arm was premature — the CNN's advantage
started at +0.001 and grew to +0.006 as training went on.

**Implementation, and the three things that make it honest** (`src/dualstage/ema.py`, `--ema-decay`):
- Buffers are AVERAGED, not copied: for a CNN the BatchNorm running statistics are the model at eval time, and
  pairing averaged weights with the last step's BN stats can score below either.
- Warm-up ramp `min(α, (1+t)/(10+t))`, so the accumulator does not spend its first ~1/(1−α) steps dominated by the
  initialisation.
- Both weight sets are SCORED every epoch and logged (`holdout_live`, `holdout_ema`, `ema_minus_live`,
  `ema_selected`); the checkpoint keeps whichever wins. The gain is measured, not assumed.

**Why this matters more than its size:** `bharal-cls` is one half of the 0.945 blend. A +0.008 on that half, if it
survives 5 folds, is the cheapest available upgrade to our best submission — it competes with nothing and stacks
with the k-only TTA item that is also still unspent.

**Process note (my error, recorded so it is not repeated):** the first launch of `potoroo-lr3e4-ema` silently ran
WITHOUT the flag, because I edited `outputs/cnn/queue.sh` while bash was executing it — bash reads a script
incrementally by byte offset, so the running instance kept the old 4-argument `arm()` and dropped the extra flag.
It cost ~20 min of GPU and was caught only because the per-epoch EMA diagnostics logged zeros. **Never edit a
running shell script; copy it first.**

**Next, in order of value:** (1) EMA on `wmil` fold 0 — if it gains there too, both halves of the blend improve;
(2) 5-fold EMA rebuild of bharal, which would give a new `bharal-cls-cv5` for the blend; (3) k-only TTA, still
unspent and independent of this.

### 2026-09-18 — argali-wmil confirms it: the reweight join cannot use the anatomy, on either anchored row

**Plain:** per-finding anchored queries under the reweight join scored 0.8614 against the control's 0.8649, and
permuting the token coordinates at evaluation costs **0.0006** — nothing. `goral-wmil` (compartment row) gave
−0.0007. Two independent anchored rows, same answer: under reweight the anatomy is inert, while under the additive
join the same anchors cost 0.013–0.029 when shuffled.

**Why, most likely:** the additive join gives each finding its own logit computed from the anchored attention, so
the anatomy has a private channel to the output. The reweight join only biases which windows the top-32 pool
trusts — and that pool can already reach those windows by other means, so the cheaper non-geometric route wins.
The block is not idle in either case (β 0.229 here, 0.343 for goral, attention max 0.18–0.60).

**Numbers:** fold 0 0.8614 @ep19 (train 0.9346, hard 0.7315, typical 0.8719; stopped ep29). Anchors moved ≤ 1.15 mm,
σ mean 19.8 mm. Controls: coords −0.0006, slots −0.0000. Registered, campaign `queries`.

**Consistent side-finding:** both reweight arms improve the HARD cohort over the control (0.7315 and 0.7469 vs
0.7027) while losing on the aggregate. Three arms now show this profile. A tail-focused member is a real thing
this join produces, even though it is not a better model overall.

### 2026-09-18 — bharal full-data ×1 + EMA: LB 0.937, a new best single member

**Plain:** one model trained on all 4,407 studies, with the weights being an average of the EMA weights over
epochs 14–22, scored 0.937. That beats window-MIL's equivalent single member (0.935) and sits 0.002 under the
five-member bharal ensemble (0.939) — so a single model recovered essentially all of the ensemble, at about a
fifth of the inference cost. It is now the strongest candidate for the efficiency slot.

**Two choices that were made blind and appear to have been right:**
1. The averaging window 14–22 came from bharal's OWN 5-fold peak epochs [15, 22, 17, 16, 21] (mean 18). Copying
   wmil's 22–30 (its peaks averaged 26) would have averaged epochs past bharal's peak.
2. The window averaged the EMA weights rather than the live ones, because a full-data run has no holdout to pick a
   stopping epoch with, and the fold experiment had measured EMA at +0.0080.
Neither could be validated before submitting; both are recorded so the next full-data run can reuse or revise them.

**Ensemble recovery, the number worth remembering:** bharal ×1 0.937 / ×5 0.939 = 99.8 %; wmil ×1 0.935 / ×5
0.938 = 99.7 %. For BOTH families a single full-data member recovers ~99.7 % of the five-member ensemble on the
LB — which makes the efficiency slot nearly free, and argues that our ×5 ensembles are buying very little.

**Still pending:** 56338895, the identical weights with k-only TTA, which isolates what TTA is worth on an
anchored arm (wmil's full policy was +0.004).

### 2026-09-19 — k-only TTA on an anchored arm: +0.002, and one member now equals the five-member ensemble

**Plain:** the same full-data weights, submitted twice, differing only in inference policy: 0.937 without TTA,
**0.939 with k-only TTA**. So the geometrically-valid half of our TTA policy is worth **+0.002** on an anchored
arm, against +0.004 for wmil's full two-view policy — about half the gain from half the policy, which is what the
variance-reduction reading predicts and is the cleanest confirmation of it we have.

**The number that changes planning:** bharal full-data ×1 + EMA + k-only TTA = 0.939 = **exactly the 5-member
bharal ensemble** (0.939), at roughly a fifth of the inference cost. Combined with wmil's ×1 0.935 vs ×5 0.938,
our five-fold ensembles are now measured as buying 0.000–0.003 on the LB. That is a strong argument for putting a
single full-data member in the efficiency slot, and a caution against spending ~17 GPU-h rebuilding both ×5
ensembles with EMA before checking whether ×5 is worth anything at all.

**What is still not isolated:** EMA itself has no clean LB measurement — bharal full-data was only ever run WITH
it. The available clean test is `bharal-cls-ema` fold 0 (trained, unsubmitted) against 56302512 (same fold, same
seed, no EMA, LB 0.924).

### 2026-09-19 — wisent-wmil closes the anchor-free question: without anatomy the queries are WORSE

**Plain:** the replace join is the only one with no gate — the query logits ARE the output, so an unanchored query
block cannot hide behind a closed gate. It scored 0.8570 against the control's 0.8649, i.e. −0.0079.

**The three joins for unanchored queries on the wmil base:**
| join | fold 0 | vs control | what the gate did |
|---|---|---|---|
| additive (`steenbok`) | 0.8641 | −0.0008 | α stayed ~0, block inert |
| reweight (`kea`) | 0.8655 | +0.0006 | β −0.227, engaged, reached parity |
| replace (`wisent`) | 0.8570 | **−0.0079** | no gate; forced to carry the prediction |

So the earlier reading — "unanchored queries do nothing" — was too generous. Given freedom they actively hurt.
The anatomy table is not decoration on a mechanism that would work anyway; it is the thing that makes the query
block usable. Together with `kudu` (random anchors never move, inert) and `gaur` (frozen anchors cost nothing),
the mechanism is now fully characterised from three directions.

### 2026-09-19 — EMA does NOT transfer to window-MIL: +0.0004, and the 8.5 h rebuild is cancelled

**Plain:** the gate run came back at 0.8653 against window-MIL's control 0.8649 — a tie inside the
~0.001–0.002 fold-0 noise floor. EMA is worth +0.0080 on bharal and +0.0059 on EfficientNet, and ~nothing here.
This is exactly what the fold-0 check was for: it cost 1.7 GPU-h and saved the 8.5 h a wmil ×5 EMA rebuild would
have taken.

**The mechanism is not broken, it is just not needed:** the EMA weights beat the live weights in 44 of 47
epochs, mean +0.0055. So weight averaging is doing its job; window-MIL simply has little left to gain
from it. **Hypothesis, untested:** window-MIL's readout already averages — top-32 of ~2,300 window probabilities
per series — so the prediction is a mean over many noisy estimates before the loss ever sees it, leaving less
gradient noise for a weight average to remove. bharal's CLS readout has no such internal averaging.

**One loose end recorded rather than pursued:** the EMA peak came at epoch 37 where the non-EMA run
peaked at 33, i.e. EMA delays the optimum. A longer horizon (epochs 80–100) is the only variant that could still
change this verdict, and it is not worth 2 h on current evidence.

**Consequence for the plan:** step 3 shrinks. bharal ×5 EMA proceeds (folds 1–4 running; EMA validated there);
wmil stays as it is, and the EMA blend will pair bharal-EMA ×5 with the EXISTING wmil ×5.

### 2026-09-19 — the blend+TTA timeout, and the two variants that fit: `blendtta-a` and `blendtta-b`

**Plain:** submission 56341143 came back COMPLETE with no score. It did not fail on correctness — it ran out of
the 9-hour notebook clock. I turned TTA on for a ten-member blend without multiplying out what that costs, and
the cost is multiplicative. The fix is not a smaller blend but an uneven triplet budget: spend the TTA on the
half where it is measured to pay, or spend less of it on both halves.

**The cost model, calibrated on our own completed runs.** One **unit** = one member forwarding one triplet.
From wmil ×5 + TTA (5 members × 16 triplets = 80 units) finishing in 4.7 h:

| submission | members × triplets | units | projected | outcome |
|---|---|---|---|---|
| 56323018 blend, no TTA | 10 × 6 | 60 | 3.5 h | **0.945**, our best |
| 56341143 blend, TTA both halves | 10 × 16 | 160 | **9.4 h** | **no score — over the 9 h cap** |
| `blendtta-a` TTA on wmil only | 5×6 + 5×16 | 110 | 6.5 h | pushed 2026-09-19 |
| `blendtta-b` both halves at k=(6,4) | 10 × 10 | 100 | 5.9 h | pushed 2026-09-19 |

Note the shape of the error: the working blend and the timed-out one differ by one keyword argument, and
`tta=True` silently raised the bill **2.67×**. Nothing in the code said so. That is now fixed — the per-system
policy prints its own unit count and projected hours into the Kaggle log before the run spends them.

**Implementation.** `infer_v2.predict_member` takes `tta_views`, an explicit `[(k, transform), …]` list that
overrides the `tta` flag; `kaggle_v2.predict_systems` takes `tta_by_system`, a per-system mapping of the same.
The anchored-arm refusal is preserved on the explicit path: a pixel transform against fixed per-token anchors
still raises rather than scoring a pairing that was never measured.

**What each variant measures**, since two submissions on the same blend should not be two guesses:
- **A** keeps the *exact* policy that took wmil ×5 from 0.938 to 0.942 standalone, on the wmil half only, and
  gives bharal a single k=6 view. Everything in it is a measured quantity.
- **B** halves the triplet budget on both halves to k=(6,4). **k=4 is below the k_eval=6 these members were
  scored at**, and the measured TTA pair is (10, 6) — so B is genuinely uncertain: fewer triplets per view may
  cost more than the second view's averaging returns.

Read together they answer whether the TTA gain on this blend lives in the window-MIL half alone. Both were
dry-run through the shipped code dataset (`scripts/lq_dryrun_kaggle.py --tta-variant a|b`), which now mounts
several packages and exercises the real `predict_systems` blend path rather than a single system.

### 2026-09-19 — `bharal-cls-ema-cv5`: weight EMA holds on all five folds, and it eats half the blend gain

**Config.** Identical to `bharal-cls-cv5` (anchored query tokens, `--xv-lq anchor --xv-lq-join add`, DINOv2-base
last 6/12 @ 8e-6, `--window-mil 0`, k_train 4 / k_eval 6, batch 4, 60 ep, patience 10, OneCycle, seed 2026,
published v2 labels, frozen report-hash split). **One flag added: `--ema-decay 0.999`** with the warm-up ramp.
Trainer scores live and EMA weights every epoch and keeps whichever wins. Folds 0 / 1–2 / 3–4 trained as
`bharal-cls-ema`, `-f12`, `-f34`; merged by `wmil_merge_folds.py` (effective-config guard passed).

**Plain:** weight averaging is a real, reliable improvement to the anchored system — five folds out of five, the
first system here past 0.87 on honest CV. But it does not stack with blending the way two independent gains
would, because it is the same kind of improvement.

| | control `bharal-cls-cv5` | `bharal-cls-ema-cv5` | delta |
|---|---|---|---|
| CV | 0.8691 ± 0.0072 | **0.8749 ± 0.0067** | **+0.0058** |
| OOF(rank) | 0.8688 | **0.8746** | **+0.0058** |
| hard (registry) | 0.7062 | 0.7146 | +0.0084 |
| typical (registry) | 0.8760 | 0.8892 | +0.0132 |
| per fold | 0.8690 / 0.8587 / 0.8811 / 0.8668 / 0.8700 | 0.8770 / 0.8630 / 0.8836 / 0.8741 / 0.8770 | +0.0080 / +0.0043 / +0.0025 / +0.0073 / +0.0070 |

5/5 folds positive; the spread across folds (0.0025 to 0.0080) is about as wide as the mean effect, so the
fold-0 +0.0080 that motivated the promotion was the optimistic end. **Cohort caveat:** the tail gain is
method-sensitive — +0.0084 hard under the registry's rule, +0.0022 if ranks are pooled across folds instead —
but under both methods it is positive and smaller than the typical-cohort gain. Recorded rather than resolved.

**The blend finding is the more important result.** OOF probe of `bharal-cls-ema-cv5` ⊕ `wmil-mlp-cv5`:

| | without EMA | with EMA |
|---|---|---|
| anchored solo | 0.8688 | 0.8746 (+0.0058) |
| blend at w_wmil=0.4 | 0.8789 | 0.8802 (+0.0013) |
| **blend gain over solo** | **+0.0101** | **+0.0056** |
| residual correlation | 0.866 | **0.884** |

**Pre-registered, and it happened.** When the merge chain was armed this morning the note said "EMA smoothing may
raise the 0.866 residual correlation the 0.945 blend was built on and eat part of its gain". It rose to 0.884
and the gain roughly halved. **Mechanism:** EMA averages one model's weights over training time; the blend
averages two models' predictions. Both are variance reduction, so once EMA has removed part of the variance,
there is less left for the blend to remove. The two are partial substitutes, not independent gains. This is the
same project rule that decides which blends transfer, now showing up *between* two variance-reduction tools.

**Per label** 11/12 positive, largest Synovitis +0.0103, Lateral OA +0.0077, Fracture +0.0075. **ACL is now
negative (−0.0024)**: the window-MIL member is much weaker on ACL (0.8419 vs 0.8882), and once the anchored side
is strong enough, averaging in the weaker member costs more than it reduces.

**Deployment.** Packaged as `bharalemacv5` (`weights_bharalemacv5`, Kaggle dataset
`dragoshh1984/rsna-knee-bharalemacv5-weights`). Verified: check A, packaged members reproduce `preds_val.csv`
to 3.0e-8; check B, header-built geometry matches the manifest to 1.5e-5 mm over 435,456 tokens; both dry runs
through the shipped code dataset OK with all fingerprints. Notebooks `rsna-knee-bharalema` (solo, 30 units ≈
1.8 h) and `rsna-knee-bharalemablend` (0.6/0.4, 60 units ≈ 3.5 h) pushed 2026-09-19.

**What to expect on the LB, stated before the scores exist.** The anchored family's ×5 offset was +0.070
(0.8688 → 0.939). At the same offset the EMA solo projects to ~0.945 and the EMA blend to ~0.946. Given that
the blend's local edge over the solo has shrunk to +0.0056 while costing twice the runtime, **the blend may not
beat the solo on the LB at all** — which would be the variance-reduction overlap showing up where it counts.

### 2026-09-19 — `oncilla-lr3e4`: ConvNeXt-tiny does not beat EfficientNet-B3 under the modern readout

**Config.** `--backbone cnn:convnext_tiny.fb_in22k_ft_in1k@16 --unfreeze-last 0 --lr-encoder 3e-4 --lr-new 1e-3
--ema-decay 0.999`, window-MIL readout (`--window-head mlp --window-topk 32`), k_train 4 / k_eval 6, batch 4, 60 ep,
patience 10, OneCycle, fold 0, seed 2026, published v2 labels. Queue `outputs/cnn/queue_convnext.sh`.

**Plain:** a bigger, more modern CNN pretrained on eleven times more images did worse than the small EfficientNet,
not better. The encoder axis has not opened up with a better CNN.

| | fold 0 | hard | typical | train@best |
|---|---|---|---|---|
| window-MIL control (DINOv2-B) | 0.8649 | — | — | — |
| `potoroo-lr3e4-ema` (EfficientNet-B3, 10 M, EMA) | 0.8570 | 0.7082 | 0.8676 | 0.944 |
| **`oncilla-lr3e4` (ConvNeXt-tiny 22k, 28 M, EMA)** | **0.8510** | 0.7107 | 0.8619 | 0.948 |

−0.0060 vs B3 like-for-like (same lr, same EMA, same readout). Hard cohort +0.0025, typical −0.0057, so the loss is
on the typical studies. EMA did its usual job (won 44/45 epochs; live 0.8420 at the best epoch, so +0.009) — the
comparison is fair on that axis. Peak at ep35, last 0.8439, train 0.948: clear overfit after ~ep25.

**Correction logged:** a status tick earlier today stated this run had not had weight EMA. It had; the queue sets
`--ema-decay 0.999` for every arm. The comparison above is therefore EMA vs EMA.

**What it does not yet say.** 3e-4 is EfficientNet's winning rate, not ConvNeXt's; ConvNeXt is AdamW-native and
normally fine-tuned near 1e-4. `oncilla-lr1e4` is running now and is the fair ConvNeXt number. Only if both rates
land ≤ 0.857 is "ConvNeXt no better than B3 here" established. Residual correlation stays unmeasurable on one fold.

### 2026-09-19 — `oncilla-lr1e4`: ConvNeXt at its native rate is the best CNN, and lands on the bar

**Config.** As `oncilla-lr3e4`, only `--lr-encoder 1e-4` (ConvNeXt's usual AdamW fine-tune rate). Weight EMA on.
Fold 0, seed 2026, published v2 labels, window-MIL readout.

**Plain:** lowering the learning rate turned ConvNeXt from the worst CNN into the best one. It now sits exactly on
the acceptance line — one ten-thousandth under 0.860, which is noise.

| | fold 0 | hard | typical | train@best | best ep |
|---|---|---|---|---|---|
| window-MIL control (DINOv2-B) | 0.8649 | — | — | — | — |
| `potoroo-lr3e4-ema` (EffNet-B3) | 0.8570 | 0.7082 | 0.8676 | 0.944 | 28 |
| `oncilla-lr3e4` (ConvNeXt-T, 3e-4) | 0.8510 | 0.7107 | 0.8619 | 0.948 | 35 |
| **`oncilla-lr1e4` (ConvNeXt-T, 1e-4)** | **0.8599** | **0.7191** | 0.8707 | 0.929 | 21 |

- **The learning rate was the whole story this morning:** +0.0089 on the same encoder. The 3e-4 run skipped steps
  and peaked late at higher train fit; the 1e-4 run peaked at epoch 21 with train only 0.929, so it generalised
  better at a lower level of fit — the generalisation gap discussed earlier closed partly.
- **EMA +0.0147 at the best epoch** (live 0.8452), the largest EMA gain measured on any arm.
- **Best hard cohort of any CNN** (0.7191 vs B3 0.7082), so the gain is not only on easy studies.
- **Acceptance:** fold-0 0.8599 vs bar 0.860 — a 0.0001 miss is far inside the ~0.002–0.004 single-fold noise.
  Per project rule a borderline miss is INCONCLUSIVE. The second acceptance number, residual correlation with
  bharal/wmil < 0.80, cannot be computed on one fold. **This is the first CNN where promoting to 5 folds to read
  that correlation is justified on the first number.** Decision is the user's.
- The remaining arms (`tayra` ConvNeXt V2, `colocolo` nano, `grison` CoAtNet) were already moved to 1e-4.

### 2026-09-19 — LB: weight EMA transfers at ~35%; cheap TTA on the blend does not pay

| submission | local | LB | vs |
|---|---|---|---|
| 56356652 bharal ×5 + EMA | OOF 0.8746 | **0.941** | bharal ×5 0.939: **+0.002** (local +0.0058) |
| 56351618 blend + TTA k=(6,4) both halves | — | **0.944** | blend no-TTA 0.945: **−0.001** |
| 56351610 blend + full TTA on wmil half only | — | pending | — |

- **EMA:** +0.0058 local → +0.002 LB, ~35%. Offset fell +0.070 → +0.066: the LB rewards weight averaging less
  than our derived-label CV does. The pre-registered ~0.945 projection (same-offset assumption) was 0.004 too high.
  EMA solo (0.941) stays below the non-EMA blend (0.945).
- **Cheap TTA:** −0.001, inside noise, and in the direction the pre-registered risk named — views at k=4, below
  the k_eval=6 the members were scored at. Spending the triplet budget as (6,4) on both halves buys nothing.
- **Implication for the scheduled EMA blend (23:02):** two effects oppose — EMA adds ~+0.002 LB to the anchored
  half, but raised member residual correlation 0.866 → 0.884, which halved the blend's local edge. 0.945–0.946 is
  the plausible range; below 0.945 would mean the overlap dominates on the LB too.

### 2026-09-19 — LB 0.946, NEW BEST: TTA on the window-MIL half only (`[BLEND+TTA-A]`, 56351610)

| blend bharal ×5 ⊕ wmil ×5 (0.6/0.4) | units | LB |
|---|---|---|
| no TTA (56323018) | 60 | 0.945 |
| TTA both halves, full policy (56341143) | 160 | **no score — timed out** |
| TTA both halves at k=(6,4) (56351618, B) | 100 | 0.944 |
| **full TTA on the wmil half only (56351610, A)** | 110 | **0.946** |

**A vs B answers the question the pair was built for: the TTA gain on this blend lives in the window-MIL half.**
Aiming the measured policy at the half that can take a pixel shift gained +0.001; spreading a cheaper, unmeasured
policy (k=4 below the members' k_eval=6) across both halves lost −0.001. Both are small — a 0.002 spread between
A and B is near the LB's resolution — but they point the same way as the standalone wmil result (TTA +0.004).
Took ~7.7 h to score against a 6.5 h projection: the unit model under-predicts by ~15% at this size, which matters
for anything planned near the 9 h cap.

**Next candidate it implies:** the same policy on the EMA blend (bharal-EMA ×5 single view ⊕ wmil ×5 full TTA),
110 units. Not built.

### 2026-09-19 — `tayra`: ConvNeXt V2 tiny reaches parity with DINOv2-B on fold 0

**Config.** `--backbone cnn:convnextv2_tiny.fcmae_ft_in22k_in1k@16 --unfreeze-last 0 --lr-encoder 1e-4 --lr-new 1e-3
--ema-decay 0.999`, window-MIL readout, k_train 4 / k_eval 6, batch 4, 60 ep, patience 10, OneCycle, fold 0, seed 2026,
published v2 labels. Queue `outputs/cnn/queue_convnext2.sh` (renamed from `margay` after a name collision).

**Plain:** a 28-million-parameter CNN matches the 86-million-parameter DINOv2 on the same readout. That is the
first evidence in this project for the small-model argument the user raised.

| | fold 0 | hard | typical | params |
|---|---|---|---|---|
| window-MIL control, DINOv2-B | 0.8649 | — | — | 86 M |
| **`tayra`, ConvNeXt V2 tiny** | **0.8644** | 0.7130 | 0.8757 | 28 M |
| `oncilla-lr1e4`, ConvNeXt V1 tiny | 0.8599 | 0.7191 | 0.8707 | 28 M |
| `potoroo-lr3e4-ema`, EfficientNet-B3 | 0.8570 | 0.7082 | 0.8676 | 10 M |

- **Pretraining is worth +0.0045 with architecture held fixed** (V2 FCMAE vs V1 supervised) — the first clean
  pretraining-only comparison the encoder axis has had.
- EMA +0.0087 at the best epoch (live 0.8557). Best at ep31 with train 0.963, then overfit (last 0.8548).
- **Hard cohort is NOT better than V1** (0.7130 vs 0.7191): V2's gain is on the typical studies.
- **Acceptance: number 1 passes clearly (≥ 0.860). Number 2 — residual correlation with bharal/wmil < 0.80 —
  needs five folds.** A CNN at parity only earns a blend slot if its errors differ from DINOv2's; promotion
  (~12 GPU-h at 2.5 h/fold) is the user's call.

### 2026-09-19 — `colocolo`: ConvNeXt-nano, the capacity floor — capacity matters

**Config.** `cnn:convnext_nano.in12k_ft_in1k@16`, lr_enc 1e-4, EMA, window-MIL, fold 0, seed 2026, published v2 labels.

**Plain:** halving the network from tiny to nano costs about two hundredths. The small-model argument holds for
tiny (28 M, which matched DINOv2) but does not extend further down.

Fold 0 **0.8400 @ep34** (hard 0.6696, typical 0.8529) vs ConvNeXt V1 tiny 0.8599 at the same lr and a
comparable supervised pretraining: **−0.0199**. A status tick earlier read nano as "about even with V1 tiny" at
epoch 17; that was premature — the gap opened after epoch 20, when tiny kept climbing and nano flattened. EMA
+0.0092 at the best epoch. Caveat: nano's pretraining is ImageNet-12k fine-tuned, V1 tiny's is 22k fine-tuned, so
this is capacity + a small pretraining difference, not capacity alone. ~2× faster per epoch than tiny.

**CNN lane standing after five encoders (fold 0, control 0.8649):** ConvNeXt V2 tiny 0.8644 > V1 tiny @1e-4 0.8599 >
EffNet-B3+EMA 0.8570 > V1 tiny @3e-4 0.8510 > nano 0.8400. CoAtNet (`grison`) running.

### 2026-09-19 — `grison`: CoAtNet clears the bar; the CNN lane closes with two arms at parity-range

**Config.** `cnn:coatnet_rmlp_1_rw_224.sw_in1k@16` built with `img_size=336` (only the relative-MLP variant rebuilds
its position bias for our resolution), lr_enc 1e-4, EMA, window-MIL, fold 0, seed 2026, published v2 labels.

**Result.** Fold 0 **0.8617 @ep34** (hard 0.7211, typical 0.8739), EMA +0.0094 at the best epoch. Past the 0.860 bar;
−0.0032 vs the DINOv2 control, −0.0027 vs ConvNeXt V2 tiny. Learned fastest early (+0.034 over V2 at ep5), lost the
lead by ep15, peaked later. Memory: 27.8 GB in full training vs 17.9 GB in the smoke test (EMA copy + eval pass).

**CNN lane final standing (fold 0, control 0.8649):**
| arm | encoder | params | fold 0 |
|---|---|---|---|
| `tayra` | ConvNeXt V2 tiny (FCMAE) | 28 M | **0.8644** |
| `grison` | CoAtNet-1 rmlp | 41 M | **0.8617** |
| `oncilla-lr1e4` | ConvNeXt V1 tiny | 28 M | 0.8599 |
| `potoroo-lr3e4-ema` | EfficientNet-B3 | 10 M | 0.8570 |
| `oncilla-lr3e4` | ConvNeXt V1 tiny @3e-4 | 28 M | 0.8510 |
| `colocolo` | ConvNeXt-nano | 15 M | 0.8400 |

Two arms pass acceptance number 1. **Number 2 — residual correlation with bharal/wmil < 0.80 — is unmeasured for
every CNN** because it needs five folds. Recommended promotion: `tayra` (highest, fastest per epoch among the two).
Decision is the user's. The queue is empty; the GPU is idle.

### 2026-09-19 — subset-latent rung 0 (probe): subsets drift far, and the loss is mostly NOT linearly recoverable

`scripts/sil_probe.py` on `v2-dinobase-frozen6`, all 5 folds' held-out studies (genuine OOF), studies with ≥3
series. Exact decomposition (no cross-series attention); exactness gate (re-pooled tokens reproduce the model
output to 1e-3) passed on every batch. Ranks per fold before pooling. Drift = ‖z_subset − z_full‖ / median distance
between DIFFERENT studies' full embeddings (same fold model).

| subset rule | n | full | subset | cost | ridge-mapped | recovered | drift med / p90 |
|---|---|---|---|---|---|---|---|
| drop COR_FLUID_FS | 4210 | 0.8555 | 0.8388 | **−0.0167** | 0.8408 | 12% | 0.31 / 0.45 |
| drop AX_FLUID_FS | 4343 | 0.8535 | 0.8376 | **−0.0159** | 0.8415 | 24% | 0.35 / 0.48 |
| drop SAG_FLUID_FS | 4119 | 0.8544 | 0.8494 | −0.0050 | 0.8492 | ~0 | 0.28 / 0.40 |
| drop COR_T1 | 2789 | 0.8509 | 0.8467 | −0.0042 | 0.8474 | (noisy) | 0.27 / 0.36 |
| drop SAG_T1 | 1871 | 0.8485 | 0.8462 | −0.0023 | 0.8474 | (noisy) | 0.29 / 0.41 |
| drop SAG_FLUID_NOFS | 2722 | 0.8501 | 0.8484 | −0.0017 | 0.8475 | (noisy) | 0.27 / 0.44 |
| keep 2 random | 4369 | 0.8533 | 0.8136 | **−0.0397** | 0.8075 | **negative** | 0.65 / 0.84 |
| keep 1 random | 4369 | 0.8533 | 0.7653 | **−0.0880** | 0.7494 | **negative** | **1.08** / 1.45 |

"Recovered" is meaningless where the cost is < ~0.005 (a tiny denominator); marked noisy.

**Plain:**
1. **The objective would have a lot to teach.** Dropping one important series moves the study embedding about a
   third of the way to a *different patient*; keeping two series moves it two thirds; a single series lands as
   far from its own full embedding as another study is. The current model is nowhere near subset-invariant.
2. **But what is lost is mostly not linearly recoverable from what remains.** A cross-fitted ridge map
   subset→full wins back at most a quarter of the cost (axial FS), about nothing for the others, and makes the
   small-subset cases WORSE (overfitting many sparse subset patterns). This is the uniqueness gap the theory
   predicts: the missing series carry task information the others do not.
3. The drop-one costs reproduce the gate (COR/AX FS ≈ −0.016) on all five folds rather than fold 0 alone.

**Caveat that limits the negative:** the ridge is fitted on a FROZEN embedding that was never trained to support
imputation. "Not linearly recoverable from this embedding" is not "absent from the subset's pixels". A student
trained end-to-end (rung 2) could do better; this probe bounds the *cheap* route only.

**Consequence for rung 2 (`phascogale`).** Distillation toward the full-set teacher will mostly teach the student
to hedge where information is genuinely missing, not to recover it. Its value, if any, is therefore NOT on
subsets per se — production feeds every available series — but (a) as a regulariser on the full-set embedding and
(b) on the studies that are *natively* low-K (38 with 2 series, 391 with 3). Rung 2 must therefore be judged on
full-set holdout AUC AND stratified by K, and should be designed to leave the full-set path untouched (asymmetric,
stop-gradient teacher = EMA of the student, CE on sharpened outputs), so it cannot cost the full-input case.

### 2026-09-20 — subset-latent rung 1 `dunnart`: moment pooling is a null (−0.0008)

**Config.** Exact `bharal-cls-ema` fold-0 command + `--series-moments 1`. Zero-init `head_std` on the masked std of
the per-series tokens; smoke-tested step-0 identity (max |diff| 0.00e+00), gradient reaches the new head,
single-series spread = sqrt(1e-6). Seed 2026, published v2 labels, frozen split.

**Result.** fold 0 **0.8762 @ep18** vs control **0.8770** = **−0.0008**. Cohorts, both on the SAME fold-0
holdout (79 hard studies): hard **0.7549 vs 0.7418 = +0.0131**, typical 0.8861 vs 0.8886 = −0.0025.
(Correction: an earlier draft of this entry compared against 0.7146, which is the FIVE-FOLD merged run's hard
figure, not the fold-0 control's. The like-for-like control is 0.7418.)

**The interesting part is the split, not the headline.** Overall is a null, but the gain is concentrated on the
hard cohort (+0.0131) and slightly negative on the typical one. That is the signature you would expect if the
spread across series helps where the series DISAGREE — which is what a hard study looks like — and is dead weight
where they agree. On 79 studies this is one fold and well inside noise, so it is a hypothesis to test, not a
result: the falsifier is the same flag on folds 0 and 2, reporting the hard cohort explicitly.

**Reading.** HeMIS's variance channel is the cheapest thing the subset-latent literature says to beat before
building anything generative, and here it buys nothing. Two honest caveats: (i) this host already has anchored
query tokens that cross-attend all series jointly, so the study-level spread may be redundant with information
the queries already carry — the same flag on a plain CLS host is untested; (ii) one fold, one seed.

**Consequence:** rung 1 does not justify itself. Rung 2 (`phascogale`, subset→full distillation) proceeds because
it tests a different mechanism, not a different pooling statistic.

### 2026-09-20 — LB 0.945: the EMA blend does NOT beat the plain blend. The overlap is real on the LB too.

| submission | anchored half | LB |
|---|---|---|
| 56323018 | bharal ×5 | 0.945 |
| **56370559** | **bharal-EMA ×5** | **0.945** |
| 56356652 | bharal-EMA ×5, solo (no blend) | 0.941 |
| 56351610 | bharal ×5, + full TTA on the wmil half | **0.946** |

**Pre-registered before it scored:** "0.945–0.946 is the plausible range; below 0.945 would mean the overlap
dominates on the LB too." It landed at 0.945, the bottom of the band.

**What is now established end to end.** Weight EMA is worth +0.0058 locally and +0.002 on the LB **as a single
system** (0.939 → 0.941). Put that same system into a blend and the gain becomes **zero**. The mechanism was
measured in advance: EMA raised the members' residual correlation 0.866 → 0.884 and halved the blend's local edge
(+0.0101 → +0.0056). Weight averaging over training time and prediction averaging over models are the same kind of
improvement — variance reduction — so they are substitutes, not additive terms.

**Consequence for the two final slots:** the accuracy slot stays 56351610 (0.946). The EMA work pays only where
the model is shipped ALONE, which is the efficiency slot: bharal-EMA ×5 solo at 0.941 vs bharal ×5 at 0.939, and
the full-data ×1 + EMA + k-only TTA at 0.939 for ~1/5 the runtime.

### 2026-09-20 — subset-latent rung 2 `phascogale`: +0.0049, the first thing in this campaign that pays

**Config.** Exact `wmil-ema` fold-0 command + `--subset-distill 0.5 --subset-keep-p 0.5 --subset-tau 0.5`.
Teacher = `ema.module` on the full present mask under no_grad; student = live model on `subset_mask(m, 0.5)`
(>=1 kept, always strictly smaller when >=2 present). Seed 2026, published v2 labels, frozen split, fold 0.

| | control `wmil-ema` | `phascogale` | delta |
|---|---|---|---|
| fold 0 | 0.8653 @ep37 | **0.8702 @ep28** | **+0.0049** |
| hard | 0.7296 | 0.7323 | +0.0026 |
| typical | 0.8770 | 0.8807 | +0.0037 |
| K<=3 series | 0.8544 (n=78) | 0.8661 | +0.0117 |
| K>=4 series | 0.8664 (n=803) | 0.8704 | +0.0040 |

**Plain:** training the model so that a random subset of a study's series predicts what the full set predicts is
worth about five thousandths on the FULL-input score. It also gets there nine epochs sooner.

**Two things worth recording beyond the headline.**
1. **The live weights beat the EMA copy at the best epoch (0.8702 vs 0.8639)** — the reverse of every other run
   today, where EMA won 28-44 epochs out of ~40. Reading: the distillation term is itself a smoother (the target
   is an EMA teacher), so it supplies what weight averaging usually supplies, and the two overlap — the same
   substitution effect measured between EMA and blending.
2. The stratified rows above are the pre-registered second reading: the redesign predicted the gain should show
   on natively low-K studies. See the numbers; do not over-read n=78.

**Status: ONE FOLD, ONE SEED. Not a result yet.** Fold 2 queued (never fold 1, which reads ~40% hot). The bar for
promotion to 5 folds is the project ladder: a gain on fold 2 as well.

### 2026-09-20 — subset distillation, the two-fold verdict: +0.0049 and +0.0011, mean +0.0030

| fold | control (wmil + EMA, same fold) | `phascogale` | delta |
|---|---|---|---|
| 0 | 0.8653 | 0.8702 | **+0.0049** |
| 2 | 0.8806 | 0.8817 | **+0.0011** |
| mean | | | **+0.0030** |

**Plain:** training the model so a random subset of a study's series predicts what the full set predicts helps on
both folds it has been tried on, but four times more on one than the other. It is a real, small effect.

**Why fold 2 is smaller, stated as a hypothesis not a fact.** Fold 2 is the easy fold (its window-MIL control is
~0.015 above fold 0's) and its control was ALSO much stronger in its own right: weight EMA was worth +0.0059 on
window-MIL fold 2 against +0.0004 on fold 0. Less headroom above a stronger control. The falsifier is fold 3 or 4.

**THE STRATIFIED PREDICTION FAILED ON FOLD 2.** The rung-2 redesign pre-registered that the gain should
concentrate on studies with few series, and fold 0 delivered exactly that (+0.0117 on K<=3). Fold 2 reverses it:

| | K<=3 | K>=4 |
|---|---|---|
| fold 0: control -> phascogale | 0.8544 -> 0.8661 (**+0.0117**, n=78) | 0.8664 -> 0.8704 (+0.0040, n=803) |
| fold 2: control -> phascogale | 0.8388 -> 0.8256 (**−0.0132**, n=88) | 0.8838 -> 0.8862 (+0.0024, n=849) |

The low-K effect is **+0.0117 on one fold and −0.0132 on the other**, on ~80 studies each — i.e. it is noise, and
the mechanism story I attached to fold 0 ("it helps where the model is already working from a subset") is NOT
supported. What survives both folds is the small positive effect on the LARGE-K majority (+0.0040, +0.0024),
which is the opposite of the pre-registered explanation. Hard cohort is positive on both (fold 2: 0.7055 vs
0.7014) but small. **Recorded as a failed prediction; the arm's headline gain stands, its explanation does not.**

**Promotion call.** The project ladder says a gain on fold 2 as well promotes to 5 folds, and this qualifies on
sign. But +0.0011 on the confirming fold is inside the noise this project has measured for single folds
(~0.002-0.004), so 5 folds (~12 GPU-h) buys a mean whose sign is likely but whose size is uncertain. **Recorded as
the user's decision, not taken unilaterally.** The cheaper alternative that would sharpen it: fold 3 or 4 first
(~2.5 h each) to see whether +0.0049 or +0.0011 is the typical case.

### 2026-09-21 — LB 0.946: subset distillation ties our best; the local +0.0024 did not transfer

`phascogale-cv5` (window-MIL + subset distillation) merged at **CV 0.8702** — folds 0.8702 / 0.8554 / 0.8817 /
0.8707 / 0.8733 — against **0.8620** for the `wmil-mlp-cv5` it replaces. Blended with bharal ×5 at an even
weight it scored **OOF 0.8813 vs the shipped blend's 0.8789 (+0.0024)**, which is why the chain's gate let it
through. Submitted as 56410381 with ONE substitution from 56351610 (LB 0.946) so the delta isolates the
distillation. **Result: 0.946, exactly matching.**

**Reading, and it is not a failure of the method.** The per-fold effect was real and measured against matched
controls (+0.0049 fold 0, +0.0011 fold 2). It simply shrank at every stage: ~+0.003 per-fold → +0.0024 in the
blend → 0.000 on the LB. This family transfers about a third to a half of a local gain, and a third of 0.0024
is below the leaderboard's resolution. **The honest conclusion is that the method works and the effect is too
small to buy a leaderboard place, not that the mechanism is wrong.**

**What this rules out:** spending further submissions on refinements of this size. To move 0.946 we need a
change worth ≥0.01 locally, not ≥0.003. The two candidates that could clear that bar are the decorrelated
text-aligned latent (+0.021 local blend, 0/5 precedent for diversity blends) and a genuinely stronger member.

### 2026-09-21 — `tayra-cv5`: the CNN reaches parity and fails the decorrelation test. The encoder axis closes.

**Config.** ConvNeXt V2 tiny (FCMAE, 22k ft), stride-16 tap, full fine-tune @ lr_enc 1e-4, weight EMA 0.999,
window-MIL readout, k_train 4 / k_eval 6, batch 4, 60 ep, patience 10, OneCycle, seed 2026, published v2 labels,
frozen report-hash split. Folds 0.8644 / 0.8493 / 0.8776 / 0.8572 / 0.8641.

| | CV / OOF | corr vs bharal | corr vs wmil | best blend |
|---|---|---|---|---|
| `tayra-cv5` (28 M CNN) | 0.8625 / **0.8622** | **0.872** | **0.886** | 0.8787 w/ bharal |
| `wmil-mlp-cv5` (86 M ViT) | – / 0.8617 | 0.866 | – | shipped blend 0.8789 |
| text-aligned latent (label-free) | 0.8276 | 0.768 | **0.749** | +0.021 local |

**Acceptance, both numbers: (1) CV 0.8622 ≥ the 0.860 bar — PASSED, and at parity with a model 3× its size.
(2) residual correlation 0.872 / 0.886, bar < 0.80 — FAILED, decisively.** Its blend with bharal (0.8787) does
not even reach the blend we already ship (0.8789).

**This closes the question the CNN campaign was opened for.** Five encoders were tried (EfficientNet-B3,
ConvNeXt V1/V2 tiny, ConvNeXt-nano, CoAtNet). The best reaches parity; none is decorrelated. **Architecture
family, pretraining corpus and parameter count do not buy independent errors on this task** — every model that
is trained on the same labels with the same readout converges on the same mistakes. The only thing that HAS
produced a decorrelated member is changing the training signal itself: the label-free latent supervised by the
radiologist's report correlates at 0.749 while scoring 0.035 lower.

**Merge-guard fix required to get here:** `tayra` fold 0 predates `--series-moments` / `--subset-distill`, so
those keys were absent from its record while folds 1-4 carried them at their off values, and the guard compared
raw records rather than effective configs. Extended `_fill_top_level_defaults` alongside the existing
`_fill_xview_defaults`. A fold that genuinely used a non-default value is still refused.

### 2026-09-21 — LB 0.912: the decorrelated member FAILS, and the rule is now about OFFSET, not diversity

| | local | LB | implied offset |
|---|---|---|---|
| shipped blend (bharal ⊕ wmil + TTA) | 0.8789 | **0.946** | +0.067 |
| bharal ⊕ phascogale | 0.8813 | 0.946 | +0.065 |
| **bharal ⊕ antechinus (0.35)** | **0.8932** | **0.912** | **+0.019** |

**This was the cleanest test of the diversity rule we could construct and it failed hardest.** The member was
genuinely decorrelated (0.747–0.755 against both production systems, where five different CNN encoders all
landed at 0.87+, i.e. no more independent than our own two systems are from each other). The weight was fitted
fold-honestly. The strength gap was the narrowest of any cross-family blend we have tried (0.8505 vs 0.8688,
against the 0.899-vs-0.939 gaps of the five earlier failures). It lost **0.034**.

**The mechanism, and it re-reads the whole history.** Our local metric scores agreement with LLM-derived labels;
the LB scores radiologist annotations. The offset between them is a property of the FAMILY. Every DINOv2-trained
member has shown ~+0.066. This member is trained on REPORT TEXT — the same source the local labels were derived
from — so it is unusually well aligned with the local target and unusually poorly aligned with the LB target.
Its local score is inflated by construction. **A +0.0143 local blend gain was worth −0.034 on the LB.**

**Consequences, stated plainly:**
1. **Do NOT submit the 0.8990 report-only version.** It is the same family with the same defect; a larger local
   gain from the same source predicts a larger LB loss, not a smaller one.
2. **Local blend gains are not comparable across families, and this is now measured six times.** The only
   blends that have ever transferred here paired members of the SAME family (variance reduction).
3. **The report-text supervision direction is closed as a SUBMISSION route.** It remains the most interesting
   research result of the campaign (+0.0636 from the report target alone, a label-free member beating a 5-fold
   CNN ensemble) but its local numbers cannot be trusted against the LB.

### 2026-09-21 — seed averaging passes its gate: +0.0031 at correlation 0.950

`bharal-seed777-f0` is `bharal-cls-ema` fold 0 with seed 777 instead of 2026; every other flag identical.
Seed 2026 0.8770 | seed 777 0.8746 | averaged (w=0.45) **0.8801** (+0.0031) | seed-to-seed correlation **0.950**.
Cohorts: hard 0.7394, typical 0.8854.

**Two things worth carrying forward.**
1. **The seed noise floor on this system is 0.0024.** Several single-fold deltas reported today are smaller,
   including the +0.0011 fold-2 result for subset distillation. Single-fold margins under ~0.0025 are not signal.
2. **Diversity is not required for a blend to pay, and may not be what matters at all.** Two runs differing only
   in initialisation correlate at 0.950 — far above the 0.80 "decorrelation bar" — and still gain +0.0031.
   Contrast today's genuinely decorrelated member (0.747), which gained +0.0143 locally and LOST 0.034 on the LB.
   **The bar was measuring the wrong thing: what matters is whether members share the same local->LB offset, not
   whether their errors differ.** That reinterpretation covers all six diversity failures and every
   variance-reduction success in one rule.

Gate passed (pre-registered falsifier < 0.002). Folds 1-4 running, ~10 GPU-h.

---

## 2026-09-22 — `aardwolf`: CORAL ordinal supervision on the published grades (NEGATIVE, mechanism rejected)

**Origin.** User question, 2026-09-21: *"how about predicting levels per abnormality? And supervise
it like that instead of hard labels?"*

**The correction that reframed it.** We were never training on hard labels. `report_labels_v2`
carries five graded values per finding — 0.08 / 0.28 / 0.68 / 0.82 / 0.94 — and
`src/dualstage/data.py:70-82` feeds them to soft-target BCE verbatim (`w = 0.25 + 0.75·conf`;
gold overrides with 0/1 at weight 3.0). So the open question was which objective reads the grades.

**Evidence that motivated the arm** (measured 2026-09-21, against the 57 usable gold studies):

| ranking score | macro AUC vs gold |
|---|---|
| oracle binarised grade (a hard label) | 0.8056 |
| oracle 5-grade value | **0.8700** (+0.0644) |
| `wmil-mlp-cv5` OOF | 0.8785 |

P(gold=1) per grade, 684 cells: 0.041 / 0.136 / **0.378** / 0.688 / 0.958 — monotone, but mild
mentions are trained toward 0.68 against a true rubric rate of 0.378.

**Why recalibration cannot fix that, and why `oribi` was null.** Soft BCE has a unique minimiser,
`sigmoid(z) → y`. Every study at one grade is pulled to the same probability, so a monotone
rescaling of the grade values moves all those fixed points together and preserves the ordering.
AUC reads order only, so it is **structurally blind to a recalibration of shared soft targets**.
That explains `oribi` (56264018, 0.934 vs 0.935) mechanically rather than merely recording it.

**Config.** Identical to `wmil-mlp-cv5` in every respect (DINOv2-B, unfreeze 6 @ lr 8e-6,
lr_new 1e-3, k_train 4 / k_eval 6, batch 4, 60 epochs, patience 10, seed 2026, cache
`dualstage_24sl_336px`, label set **published v2 + gold**) except `--ordinal 1`. Code:
`src/dualstage/ordinal.py` (new), `scripts/train_v2_folds.py`. CORAL (Cao, Mirjalili & Raschka
2020): one logit per finding, `K−1 = 4` monotone thresholds per finding, `P(grade > k) =
sigmoid(z − b_k)` with hard 0/1 targets. Thresholds are training-only — `Σ_k sigmoid(z − b_k)` is
strictly increasing in `z`, so ranking is unchanged and the deploy path is byte-identical.

**Result, fold 0: 0.8566 @ep26 vs control 0.8649 = −0.0083.** Hard 0.7214, typical 0.8683,
train 0.9451. Stopped ep36, last 0.8474.

**The pre-registered mechanism test REJECTS the claim.** It was registered before the run:
severity ordering should rise above 0.467 and the gains should land where the fixed point
compresses hardest, i.e. `Spearman(control ρ, ΔAUC)` clearly negative.

- severity ordering (Spearman grade↔prediction rank, within report-positives): **0.473 → 0.470**,
  flat. The entire case for the arm was that freeing the grade→score mapping improves this.
- `Spearman(control ρ, ΔAUC) = +0.196` — near zero, not negative.
- 2/12 labels improved. **Fracture**, the most compressed label and the strongest predicted gain,
  lost the most ordering (ρ 0.224 → 0.209, ΔAUC −0.0144).

**Not an overfitting failure** (nn-forensics, train-metric check): train–holdout gap 0.0926 vs the
control's 0.0950, in-sample 0.9432 vs 0.9541. It fits the training set *less* hard too, so
"add regularisation" is not the fix; the threshold parameterisation or its learning rate would be.

**Not closed — the user decides.** Follow-up `onager` (running) isolates the other half of the
idea: `--grade-weight 1.0` keeps the soft targets and scales each cell's BCE weight by
`1 + γ·|grade − label mean|`, renormalised per label so the mean training weight is unchanged
(0.7765 → 0.7765 exactly; the first launch leaked a 3% effective-LR rise and was relaunched).
That separates gradient DENSITY from CORAL's calibration-freedom claim.

**Tooling built alongside** (all validated on known cases): `scripts/ordinal_mechanism_probe.py`,
`scripts/curve_compare.py` (best-so-far + train gap vs epoch noise), `scripts/seed_blend_probe.py`,
`scripts/submission_cost.py` (reproduces the 56341143 timeout at 160 units / 9.44 h),
`scripts/offset_predict.py` (reproduces the shipped blend at 0.952 predicted vs 0.946 actual, and
refuses to predict when a weighted member has no solo offset).

---

## 2026-09-22 — Seed averaging on the strongest member: +0.0045, 3/3 folds (POSITIVE)

**Origin.** `NEXT_STEPS_after_0912.md` item 2, written after `antechblend` lost 0.034. The reasoning
was that within-family variance reduction is the only blending mechanism with a clean LB transfer
record here (diversity blending is 0/6), so the cheapest remaining lever is a second seed of the
member we already trust most.

**Config.** `bharal-seed777-f{0..4}`: identical to `bharal-cls-ema-cv5` in every respect —
DINOv2-B, unfreeze 6 @ lr 8e-6, lr_new 1e-3, k_train 4 / k_eval 6, batch 4, 60 epochs, patience 10,
anchored query tokens (`--xv-lq anchor --xv-lq-join add`), weight EMA 0.999, cache
`dualstage_24sl_336px`, label set **published v2 + gold** — except `--seed 777` instead of 2026.

**Result on the 3 folds finished so far** (`scripts/seed_blend_probe.py`, rank-averaged per fold
before pooling, the project's standing rule):

| fold | seed 2026 | seed 777 | 50/50 | best w | Δ(50/50) | residual corr |
|---|---|---|---|---|---|---|
| 0 | 0.8770 | 0.8746 | 0.8801 | 0.4 | **+0.0030** | 0.927 |
| 1 | 0.8630 | 0.8623 | 0.8682 | 0.5 | **+0.0052** | 0.899 |
| 2 | 0.8836 | 0.8863 | 0.8888 | 0.6 | **+0.0025** | 0.927 |
| mean | 0.8745 | 0.8744 | **0.8790** | — | **+0.0045** | 0.918 |

Pooled over those folds: OOF 0.8789, hard **0.7137** (255 studies), typical **0.8938**.
Discounting fold 1 for its known ~40% hot read, folds 0 and 2 give **+0.0028**.

**Pre-registered falsifier CLEARED.** It was registered as "if the two seeds' blend gains < 0.002,
seed variance is already below the noise floor and the direction closes." It reads +0.0045 on
3/3 folds, above that on every fold individually.

**The mechanism is identified, not assumed.** The second seed is **not a better model**: the two
solos are tied at 0.8745 vs 0.8744 mean, and seed 777 is individually WORSE on folds 0 and 1
(−0.0024, −0.0007) and better only on fold 2 (+0.0027). A blend of two equally-good models that
gains on every fold is variance reduction over independent optimisation noise, not diversity.

**This retires the residual-correlation bar.** These two members correlate at **0.918** — far above
the old "< 0.80 to be worth blending" threshold — and gain on 3/3 folds. That same bar accepted
`antechinus` at 0.747, which then cost 0.034 LB. The offset rule explains both outcomes; the
correlation bar explains neither. Correlation measures how similar two members' errors are; it says
nothing about whether their LOCAL scores translate to the hidden test at the same rate, which is
what actually decides a blend here.

**Shipping cost, priced before building anything** (`scripts/submission_cost.py`): a 10-member
anchored system inside the existing three-way blend is 20 members x 6 triplets = **120 units =
7.08 h**, under the 9 h cap with ~16 units of headroom — so it fits, but no half can take TTA.

**Status.** Folds 3 and 4 running (~8 h). Merge verified end to end on folds 0,1 into
`outputs/smoke_runs/seed777-merge-dryrun` (CV 0.8684 ± 0.0062); the merge only succeeds because
`"ordinal"` was added to `_TOP_LEVEL_DEFAULTS`, since folds 0-1 predate that flag and folds 2-4
record it — the `tayra` failure mode, caught before it cost a day.

---

## 2026-09-22 — `blend-tri` scores 0.946: the third consecutive tie, and what it costs the seed lane

**Submission 56443375.** Three-way same-family blend, `bharal-cls-cv5` (0.40) ⊕ `phascogale-cv5`
(0.40) ⊕ `wmil-mlp-cv5` (0.20), rank-mean with `rank_scope="all"`, **no TTA**, 15 members × 6
triplets = 90 units ≈ 5.3 h projected (9.1 h wall to score, queue included). Label set: published
v2 + gold throughout; every member is DINOv2-B on the same split and labels.

**Result: LB 0.946, ±0.000 against 56351610.** Fold-honest local 0.8834 vs the shipped blend's
0.8789, i.e. **+0.0045 local delivered +0.000**.

### The pattern this completes

| ref | blend | local | LB | implied offset |
|---|---|---|---|---|
| 56351610 | bharal ⊕ wmil, TTA on the wmil half | 0.8789 | 0.946 | **+0.0671** |
| 56410381 | bharal ⊕ phascogale, TTA on the phascogale half | 0.8813 | 0.946 | **+0.0647** |
| 56443375 | bharal ⊕ phascogale ⊕ wmil, no TTA | 0.8834 | 0.946 | **+0.0626** |

Local rose +0.0045 across the three. The LB moved **+0.000**. The implied offset fell **−0.0045**,
absorbing the gain exactly, each time.

### Why this is a different finding from the six diversity failures

Every earlier failure had an available explanation: the members were diverse rather than
variance-reducing, or a member's offset had never been measured. **None of those apply here.** All
three blends are the same architecture family, the same labels, the same split, and the mechanism
is variance reduction — the one this project had measured as transferring (TTA +0.004, ×1→×5
+0.017). It still returned nothing, three times.

So the operative constraint is no longer "diversity does not transfer, variance reduction does."
It is that **this family's LB has stopped responding to local gains of this size**. A ~+0.005 local
improvement built from more members of the same family is currently worth 0.000.

### What it implies for the seed-averaging lane (stated before that lane finishes)

Seed averaging measures **+0.0045 on 3/3 folds** — the same size of local gain, in the same family,
by the same mechanism, as the three ties above. On this evidence its expected LB gain is **~0.000**,
not the +0.002–0.003 a naive read of "variance reduction transfers" would suggest. Recording that
now so the 5-fold result is not read as more promising than the record supports. It remains worth
finishing — the members are also the cheapest route to a *shared-trunk* system, which changes
inference cost rather than local score — but it should not be expected to move the LB by itself.

### `phascogale`'s offset, and the value of refusing to predict

`phascogale-cv5` has still never been submitted solo. Before this scored, `scripts/offset_predict.py`
**refused to predict** and reported the back-solved range **+0.0592 to +0.0710** (the two ends being
the raw and bias-corrected readings, which one blend cannot separate). The raw end is what
reproduces the outcome: 0.8834 + weighted offset using +0.0592 − bias 0.0059 = **0.9446** vs actual
**0.946**, within 0.0014. My own earlier prose projection of "~0.953" was wrong by 0.007, and it was
wrong precisely because it used the family offset for an unmeasured member. The tool's refusal was
correct and the prose was not.

Note the two blends containing `phascogale` cannot be solved simultaneously for its offset: they
used different TTA policies (56410381 ran full TTA on the phascogale half, 56443375 none), and the
LB reports 3 decimals, so with weights differing by only 0.1 the rounding alone propagates to
±0.005 on the implied offset. The system is not identifiable; only a solo submission settles it.

---

## 2026-09-22 — Trunk soup FAILS, and the eval path verifies itself (NEXT_STEPS_soup.md direction 1)

**Motivation.** The three-tie plateau means local gains from more same-family members buy nothing.
TTA is the one lever with a near-1:1 transfer record (+0.0059 local → +0.004 LB), but we cannot
afford it on more than one half of a blend because each member costs a full backbone pass. If two
seeds could **share a trunk**, a 2-seed system would cost ~1.05 members instead of 2 and the freed
budget would pay for TTA. That, not the +0.0045, was the prize.

**Precondition, measured first** (`scripts/encoder_linearity_probe.py`, 1152 triplets): the two
seeds' encoders are *mildly nonlinear*. `||f(mean w) − mean f(w)|| / ||mean f(w)|| = 0.1443`,
cosine 0.9881, against the seeds' own feature cosine of only 0.7627. Read as "worth the full test,
expect it to cost something." Weight drift decomposed as encoder **0.0062** vs heads **0.9812**,
so only the encoder was ever a candidate for averaging.

**Measured on fold 0's full 881 held-out studies**, all four scored through the trainer's own
`predict` + xaux path via `--eval-ckpt` (published v2 + gold, `bharal` config, seed 2026):

| configuration | fold-0 AUC | vs best single | vs 2-head ensemble |
|---|---|---|---|
| seed 2026 alone | 0.8770 | — | — |
| seed 777 alone | 0.8746 | −0.0024 | — |
| 2-head rank ensemble (the bar) | **0.8801** | +0.0031 | — |
| **trunk soup** (encoder averaged, heads kept) | **0.8737** | **−0.0033** | **−0.0064** |
| full soup (everything averaged) — control | **0.7406** | −0.1364 | −0.1395 |

**Direction 1 closes.** The trunk soup is worse than either seed it is made from. The cost argument
required it to land within ~0.001 of the ensemble; it lands 0.0064 below, which is larger than the
+0.004 of TTA the saving was meant to buy. The encoder's 0.0062 weight drift was small but the
function is not linear over it, exactly as the 0.1443 precondition warned.

**The full-soup control behaved as pre-registered**, collapsing to 0.7406 and reproducing the
2026-08-17 whole-model failure (−0.0405 there, −0.1364 here on a stronger base). So the earlier
result was not an artifact of different data shards after all: averaging heads at ~1.0 relative
drift is destructive regardless of whether the members saw the same data.

**Eval-path verification (nn-forensics).** `seedA` re-scored to **0.8770** and `seedB` to **0.8746**
— identical to the numbers their own training runs recorded. The `--eval-ckpt` path therefore
reproduces training's scoring exactly, which is what makes the soup numbers comparable at all.
That check is the reason the comparison was run inside `train_v2_folds.py` rather than in a
separate probe script.

---

## 2026-09-22 — `onager` fold 2 closes the grade-weighting arm: a WASH across two folds

**Config.** Identical to `wmil-mlp-cv5` except `--grade-weight 1.0` (published v2 + gold, seed
2026, DINOv2-B unfreeze 6 @ 8e-6, k_train 4 / k_eval 6, batch 4, 60 epochs, patience 10). Each
cell's BCE weight scales by `1 + gamma*|grade - label mean|`, renormalised **per label so the mean
training weight is identical to the control's** — the first launch leaked a 3% effective-LR rise
(0.7765 -> 0.8004) and was relaunched; the shipped runs log 0.7765 -> 0.7765 exactly.

| fold | onager | control `wmil-mlp-cv5` | delta | hard | typical |
|---|---|---|---|---|---|
| 0 | 0.8629 @ep27 | 0.8649 | **−0.0020** | 0.7377 (+0.0081) | 0.8732 |
| 2 | 0.8757 @ep21 | 0.8747 | **+0.0010** | 0.6951 | 0.8897 |
| mean | — | — | **−0.0005** | — | — |

**Verdict: a wash.** Two folds, opposite signs, mean −0.0005 — well inside the 0.0024 seed noise
floor. Neither fold clears the +0.004 promotion gate, so the arm stops at two folds.

**The fold-0 hard-cohort signal did not repeat.** Fold 0 showed hard 0.7377 vs the control's
0.7296 (+0.0081) and I flagged it as the arm's one clear effect. Fold 2's hard cohort is 0.6951
with no matching gain. On one fold it looked like "up-weighting confident grades helps the tail";
across two it is noise. Recording that explicitly because the fold-0 reading was reported to the
user as a real signal, and it was not.

**Both halves of the levels idea are now measured.** The user's question was whether to supervise
on severity levels instead of hard labels. The answer has two parts, and neither supports it:

- **Calibration freedom** (`aardwolf`, CORAL ordinal): −0.0083, and its pre-registered mechanism
  test was **rejected** — severity ordering stayed flat at 0.473 -> 0.470 where the whole premise
  was that it would rise.
- **Gradient density** (`onager`, grade-weighted BCE): −0.0005 across two folds, a wash.

The premise that survived is the one that was already true: the published targets ARE graded, and
that grading is worth +0.064 over hard binary labels against gold (0.8700 vs 0.8056). We were
already getting that benefit; neither reformulation extracted more.

**Not closed by me.** Per CLAUDE.md the terminal verdict is the user's. The next formulations if it
is pursued are listed in `NEXT_STEPS_ordinal.md`: a threshold-free pairwise ranking loss on the
grade ordering, and per-label ordinal on only the labels with the worst severity ordering.

---

## 2026-09-22 — `k_eval` was under-set on the anchored arm (+0.0018 OOF, free at inference)

**What.** `bharal-cls-ema-cv5` ships with `k_eval=6`. Scoring the SAME frozen checkpoints at k=8
through `train_v2_folds.py --eval-ckpt` (published v2 + gold, no retraining, no new weights):

| fold | k=6 | k=8 | delta |
|---|---|---|---|
| 0 | 0.8770 | 0.8797 | +0.0027 |
| 1 (hot) | 0.8630 | 0.8646 | +0.0016 |
| 2 | 0.8836 | 0.8867 | +0.0031 |
| 3 | 0.8741 | 0.8761 | +0.0020 |
| 4 | 0.8770 | 0.8763 | −0.0007 |

Pooled 5-fold OOF **0.8746 → 0.8763 (+0.0018)**, positive on 4/5. At blend level with
`wmil-mlp-cv5`: 0.8802 → 0.8815 at the fitted weight, i.e. **+0.0013**.

**Why the anchored arm and not window-MIL.** `wmil` (fold 0) goes 0.8649 → 0.8653 at k=8: it takes
a top-32 mean over ~2,300 windows per series, so extra triplets add instances to a saturated pool.
`bharal` pools per-triplet readouts through query attention, so each triplet is a distinct evidence
unit. The arm that REFUSES pixel-shift TTA — its query tokens are fixed in patient mm — is exactly
the one that gains from seeing more triplets. `k_eval=6` was inherited from the early campaign and
never re-examined for this readout.

**Cost.** 5 members × 6 → 8 triplets = 30 → 40 units; the best blend goes 110 → 120 units,
6.49 h → 7.08 h. Inside TIME_BUDGET. k=10 adds only +0.0007 more for another 10 units, so **k=8 is
the buy** — runtime is scored twice here because of the Efficiency Prize.

**Expected LB ~+0.0005**, below single-submission resolution. A fold-in, not a slot.

### Reporting error worth recording

This was first reported to the user on folds 0 and 2 (+0.0027, +0.0031) as "near-identical size",
treated as replication, and described as the day's actionable finding. Those happened to be the two
largest deltas; fold 4 is mildly negative and the 5-fold mean is ~40% smaller. This is the second
two-fold over-read of the day — `onager`'s hard-cohort +0.0081 on fold 0 also vanished on fold 2.
The project's ≥3-fold rule exists precisely for this, and a two-fold agreement is not replication.

### The same session's other readout probes, all negative — the readout is well-tuned

* `window_topk` sweep on a frozen checkpoint: 8 → 0.8583, 16 → 0.8625, 24 → 0.8643,
  **32 → 0.8649**, 48 → 0.8644, 64 → 0.8633. Single-peaked **at the shipped value**.
* Per-triplet diversity cap (`--window-tri-cap`), motivated by the pool probe finding that 52% of
  the top-32 windows come from ONE triplet vs 17% if spread: uncapped 0.8649, cap 12 → 0.8618,
  cap 8 → 0.8557, cap 6 → 0.8509. **Monotonically worse.** The concentration is the model working —
  a real finding occupies adjacent patches on the slice that shows it best — not a defect.
* `serpool-top2` −0.0010 and `serpool-lse` −0.0006 (separate entries).

Five interventions on the window-MIL readout, all neutral or negative. The headroom is not there.

---

## 2026-09-22 (addendum) — the k_eval recommendation, withdrawn

The entry above measured `k_eval 6 -> 8` on `bharal-cls-ema-cv5`. **The best blend (56351610, LB
0.946) uses `bharal-cls-cv5`, the non-EMA variant**; `bharalemacv5` appears only in 56370559 at
0.945. The measurement and the deployment target were different models.

Re-measured on `bharal-cls-cv5`, five folds: +0.0004 / +0.0010 / +0.0028 / +0.0015 / **-0.0002**,
**mean +0.0011** (vs +0.0018 on the EMA variant). Projects to ~+0.0004 LB for 10 extra units
(6.49 h -> 7.08 h). **Recommendation withdrawn**: below LB resolution, and the runtime is scored
against us on the Efficiency Prize.

**Four corrections in one session, all overstating a positive.** (1) `onager`'s hard-cohort +0.0081
on fold 0, gone on fold 2. (2) k_eval reported as "+0.0027/+0.0031, near-identical" on two folds;
five-fold truth 40% lower with a negative fold. (3) Measured on the wrong checkpoint. (4) The final
size itself. Common cause: reporting at the first encouraging reading rather than at the >=3-fold
standard the project sets. The two folds tested first (0 and 2) bracket the extremes on BOTH
checkpoints, so a 0+2 agreement is structurally the most flattering pair available and must not be
treated as replication.

---

## 2026-09-23 — SWA on a fold: the WINDOW, not the averaging, was the loss

**Why this was run.** The only remaining candidate at a ~+0.01 scale is training members on 100% of
studies. Its prior is the +0.017 between 56174562 (window-MIL fold ×1, 0.918) and 56177732
(window-MIL full-data ×1, 0.935). But those two differ in **two** ways, not one: 80% → 100% of
studies, AND `best.pt` → a uniform weight average of epochs 22–30. `train_v2_folds.py` gated the
SWA window entirely on `--full-data`, so the two had never been separated. `--swa-only` (new) runs
the window on a normal fold with a real holdout and scores BOTH checkpoints on it.

**Config.** `wmil-mlp-cv5` recipe (published v2 + gold, seed 2026, DINOv2-B unfreeze 6, k_train 4 /
k_eval 6), batch 2, `--patience 99` so early stopping cannot truncate the window. No `--ema-decay`,
matching `wmil-full-avg22-30`, whose `scores_folds.json` confirms `ema_decay` absent — that run
predates weight EMA on this project.

| run | window | SWA AUC | val-optimal `best.pt` | delta |
|---|---|---|---|---|
| `swaonly` | 22–30 (inherited default) | 0.8596 | 0.8629 @ep17 | **−0.0033** |
| `swapeak` | 13–21 (centred on the peak) | 0.8581 | 0.8589 @ep17 | **−0.0009** |

**The first result was an artifact of window placement.** That fold peaked at epoch 17 and the
inherited 22–30 window sat entirely past it — holdout 0.8608 / 0.8592 / 0.8581 at epochs 22 / 26 /
30, every one below the peak. Averaging epochs that are all worse than the best epoch must lose.
Re-centred, the loss is −0.0009: **weight averaging is roughly neutral on a fold**, not harmful.

**What this does to the full-data prior.** Averaging contributes ~nothing, so essentially all of
the +0.017 is the extra DATA — the bet is cleaner than it was. But the structural cost is now
quantified: a full-data run **has no holdout, so it can never place its window on a peak it cannot
see**. It must inherit a guess, and on this fold a misplaced guess cost **0.0024**. That tax was
never measured before and should be subtracted from the +0.017 prior.

**Window audit across the production systems** (per-fold best epochs):

| system | best epochs | mean |
|---|---|---|
| `wmil-mlp-cv5` | 33, 25, 17, 31, 24 | **26.0** |
| `bharal-cls-cv5` | 15, 22, 17, 16, 21 | 18.2 |
| `bharal-cls-ema-cv5` | 16, 23, 14, 17, 15 | **17.0** |

The 22–30 default fits `wmil` and is badly wrong for the anchored arm. I flagged this as a possible
defect in the shipped `bharal-cls-full-ema` (56337863, LB 0.937) — **it is not**: that run used
`swa_start 14, swa_end 22, epochs 22`, correctly overridden for its family. Candidate withdrawn.
The standing lesson is that the window must be set per family; the defaults are wrong for bharal.

**Next.** `--train-frac` (new) measures the score-vs-data slope on points that DO have a holdout
(20/40/60% of the fold's training studies, holdout untouched, nested subsamples). Queued as
`huemul`; the reading rule is pre-registered in `scripts/datafrac_curve.py` before any point exists.

---

## 2026-09-23 — `zorse`: deeper unfreezing, 5 folds, sub-gate (+0.0022)

**Config.** Identical to `bharal-cls-ema-cv5` (DINOv2-B, anchored query tokens, weight EMA 0.999,
lr_enc 8e-6 / lr_new 1e-3, k_train 4 / k_eval 6, batch 4, 60 epochs, patience 10, seed 2026,
published v2 + gold, frozen report-hash split) except **`--unfreeze-last 9` instead of 6** — 63.81M
trainable vs 42.54M.

**Motivation, and the limit it exposed.** A block-gradient probe (`scripts/block_gradient_probe.py`)
unfroze all 12 blocks and measured the gradient each WOULD receive, as `||grad||/||weight||`:

| blocks | wmil | bharal |
|---|---|---|
| 0-5 (frozen) | **1.27e-02** | **1.85e-02** |
| 6-11 (trainable) | 7.94e-03 | 1.33e-02 |

The frozen blocks would receive MORE relative gradient than the trainable ones, peaking at blocks
4-5, on both readouts. The probe was **right that the 6/12 cut is arbitrary with respect to
gradient, and wrong that moving it helps**: `quagga` (same change on window-MIL) returned +0.0004
and `zorse` +0.0022. **Where signal reaches is not where capacity is useful** — that is the
transferable lesson, and it bounds what that probe can be used to argue.

**Result.**

| fold | zorse | `bharal-cls-ema-cv5` | delta |
|---|---|---|---|
| 0 | 0.8778 | 0.8770 | +0.0008 |
| 1 (hot) | 0.8652 | 0.8630 | +0.0022 |
| 2 | 0.8908 | 0.8836 | **+0.0072** |
| 3 | 0.8759 | 0.8741 | +0.0018 |
| 4 | 0.8764 | 0.8770 | −0.0006 |

CV **0.8772 ± 0.0082**, OOF(rank) 0.8768, hard 0.7172, typical 0.8914. **Mean +0.0022 — under the
+0.004 gate.**

**Acceptance numbers.** vs `bharal-cls-cv5`: 0.8806 @w=0.4, residual correlation **0.918**. vs
`wmil-mlp-cv5`: 0.8818 @w=0.3, correlation **0.885**. vs the control it would replace: +0.0039 on
5/5 folds at 0.912. All far above the retired <0.80 decorrelation bar, as expected for the same
architecture with three more blocks unfrozen.

### The fold pattern was predicted in advance

After folds 0 and 2 read +0.0008 and +0.0072 (mean +0.0040, on the gate), the fold-representativeness
analysis predicted f3 would land near the true mean and f4 would be pessimistic. Both held: f3
+0.0018, f4 −0.0006. **Screened the standard way (f0 → f2) this arm reads +0.0040 and promotes; the
honest 5-fold figure is +0.0022.** Third confirmation of the f0+f2 screening bias and the first
where the prediction preceded the measurement. See the 2026-09-23 note in the
`screen-promotion-ladder` memory: fold 3 is the best single screen (mean abs error 0.00039 vs the
5-fold truth) and f0+f3 the best pair; f0+f2 ranks 9th of 10.

**Submitted** (user authorised up to 4 slots, 3 used): 56487422 zorse solo — the offset
measurement, without which the blends are uninterpretable; 56487649 zorse⊕wmil+TTA — 56351610 with
one variable changed; 56488108 zorse⊕phascogale⊕wmil — highest local (0.8844) but pre-registered as
expected to LOSE, since a 3-system blend must beat the best 2-system one by >0.0033 locally to
cover its larger size bias and this beats it by 0.0027.

### 2026-09-23 — zorse submissions scored: both blends **0.947** (new best, tied)

| submission | what | local | public LB | implied offset | rule prediction |
|---|---|---|---|---|---|
| 56487422 | zorse ×5 solo, no TTA | OOF 0.8768 | **0.943** | **+0.0662** (measured) | inside family range +0.0644…+0.0763 |
| 56487649 | zorse ×5 (0.6) ⊕ wmil ×5 (0.4), full TTA on wmil half, 110 units | blend OOF 0.8817 (no-TTA) | **0.947** | +0.0653 | 0.9460 (bias 0.0059) |
| 56488108 | zorse (0.4) ⊕ phascogale (0.3) ⊕ wmil (0.3), no TTA, 90 units | blend OOF 0.8844 | **0.947** | +0.0626 | 0.9459 (bias 0.0092) |

- **Substitution worked, at the expected rate.** 56487649 is 56351610 (0.946) with bharal → zorse
  and nothing else: local +0.0028 → LB +0.001 (~36%, inside the 0.3–0.7 within-family transfer band).
  First LB improvement since 2026-09-19 after three consecutive 0.946s.
- **Size-bias rule: second 3-system point.** The tri-blend was pre-registered to land at or below
  the 2-system build; it tied at 0.947. At 3-decimal LB resolution that is consistent with the rule,
  not a refutation. Implied biases: 2-system +0.0049 (5th point, mean ≈ +0.0057), 3-system +0.0081
  (vs +0.0092 on 56443375). The tri-blend's implied offset +0.0626 equals the bharal 3-way's exactly.
- **Cost.** The tri-blend matches the 2-system build at 90 vs 110 units (~5.3 h vs ~6.5 h) — the
  cheaper of the two 0.947s, which matters for the efficiency track (+0.001 AUC ≈ 72 s).
- Final-slot choice between the two remains the user's.

---

## 2026-10-03 — `kouprey`: raw-pixel canonical-volume 3D reader, fold-0 plumbing run (0.7920)

**What and why.** A new family, proposed by an independent research pass (`NEXT_STEPS_kouprey.md`) as a full
replacement for the 2D slice-bag formulation. Each study is resampled into one isotropic multi-contrast volume by
DICOM geometry, so sagittal, coronal and axial evidence for the same tissue share a voxel. This run is the
`kouprey-whole` stage, with no anatomical routing yet. Two deviations from the spec: the frame comes from DICOM
headers (`lift.study_frame`), not TotalSegmentator bone masks, whose tibia/fibula/patella task needs a licence key;
and fastMRI+ is dropped (external-data eligibility uncertain, see NEXT_STEPS_hirola.md).

**Config.** `scripts/train_lift3d_folds.py --arm kouprey --folds 0 --epochs 60 --patience 12 --batch 8`
(`models/kouprey/cmd.txt`). Input: S2 slice cache `cache/lift3d_slices_336`, 2× in-plane average pool, 128³ @ 1.0 mm,
12 channels. Net: `src/lift3d/kouprey.py::KoupreyNet`, width 32, 2 pre-act ResBlocks per stage, GAP‖GMP → MLP,
zero-init output, 10.7 M params, from scratch. AdamW OneCycle max lr 1e-3, wd 0.02, clip 5, AMP fp16. Aug: rigid
jitter ±8°/±4 mm/±5 %, slot drop 0.15. Labels `report_labels_v2` + gold (w 3.0), seed 2026, frozen report-hash split.

**Verification before the run.** GPU coordinates reproduce `lift.token_coords` to 1.2e-4 px and the lifted volume
reproduces `lift.lift_study` to 2.7e-4 (L and R knees, jitter on). Init loss 0.5139 equals the analytic p=0.5 value.

**Result.** Fold 0 holdout **0.7920 @ep23** (last 0.7794 @ep35, early stop), clean train 0.8881, hard 0.6298,
typical 0.8059. 72 s per epoch (slice cache in page cache).

| label | kouprey | zorse | wmil | markhor |
|---|---|---|---|---|
| ACL | 0.8216 | 0.8884 | 0.8243 | 0.8198 |
| MCL | 0.7672 | 0.8576 | 0.8361 | 0.7979 |
| Medial Meniscus | 0.8146 | 0.8935 | 0.8904 | 0.8617 |
| Lateral Meniscus | 0.7740 | 0.8950 | 0.8733 | 0.8330 |
| Medial OA | 0.8186 | 0.8934 | 0.8838 | 0.8797 |
| Lateral OA | 0.7708 | 0.8516 | 0.8550 | 0.8347 |
| PF OA | 0.7356 | 0.8367 | 0.8337 | 0.8173 |
| Effusion | 0.8281 | 0.8447 | 0.8366 | 0.8287 |
| Synovitis | 0.8175 | 0.8807 | 0.8719 | 0.8387 |
| Baker's | 0.8599 | 0.9001 | 0.9016 | 0.8539 |
| Contusion | 0.7182 | 0.8666 | 0.8484 | 0.8313 |
| Fracture | 0.7778 | 0.9249 | 0.9239 | 0.9034 |
| **macro** | **0.7920** | 0.8778 | 0.8649 | 0.8417 |

Pre-registered gate (within −0.005 of 0.8778 and ≥ on MM/LM/ACL/MCL/Baker's): **missed by 0.086**.

**nn-forensics, and which check cleared what.**
- Component overfit (16 studies, no aug): 0.914 at 60 epochs, still rising when the schedule ended; **1.000 at 200
  epochs** (≥ 0.99 from ~ep86). The pipeline can fit, so wiring is cleared (`outputs/smoke_runs/kouprey_overfit16_e200`).
- Eval path: reproduced 0.7920 exactly. Collapse: no label with prediction std < 1e-3.
- Geometry shuffle (another study's geometry): **0.6968, −0.095**. The registered 3D anatomy is used.
- Slot drop: −0.0016 (SAG_FLUID_FS) to −0.0060 (COR_T1). No single series carries it.
- Curve: val peaks at ep23 while lr is still 8.3e-4; train AUC keeps rising (0.84 → 0.94 by ep35) as val falls.

**Reading.** This is the first measurement of the family, and it is a plumbing test, not a verdict on the idea. It
says that a 10.7 M-parameter 3D CNN trained from scratch on 3,526 studies overfits before it learns enough. The
gap to `markhor` (frozen DINOv2 tokens lifted to 3D, −0.050) is the clearest evidence of that: pretrained features
are worth more here than voxelwise raw-pixel fusion learnt from scratch.

**Next, in order:** (1) a pretrained 3D encoder (Triad PlainConvUNet-MAE, MIT, public checkpoint), the spec's own
mitigation for this exact risk; (2) stronger regularisation (intensity aug, larger jitter, weight EMA, higher wd);
(3) anatomical-crop routing at higher resolution, the spec's core mechanism, which this run did not test.

### 2026-10-03 — `chevrotain`: kouprey-whole + regularisation, fold 0 = 0.8074 (+0.0154)

**Config.** As `kouprey`, plus `--width 16 --ema 0.999 --int-aug 0.3 --jitter-scale 2` (`models/chevrotain/cmd.txt`).
2.8 M params. Weight EMA (`dualstage.ema.ModelEma`, warm-up ramp; validation, selection and `best.pt` use the EMA
weights), per-series gamma/contrast/bias jitter, rigid jitter ±16°/±8 mm/±10 %.

**Result.** Best **0.8074 @ep31** (early stop ep43, last 0.8006); clean train 0.8808; hard 0.6463, typical 0.8203.
**+0.0154 vs `kouprey`**, up on 11/12 labels (Effusion 0.8280 vs 0.8281). Per label: ACL 0.8555, MCL 0.7933,
MM 0.8255, LM 0.7830, MOA 0.8234, LOA 0.7941, PF OA 0.7590, Effusion 0.8280, Synovitis 0.8348, Baker's 0.8737,
Contusion 0.7327, Fracture 0.7861.

**Reading.** Regularisation did what it was meant to: the validation peak moved from ep23 to ep31, and the
train−val gap at the peak is 0.07. The width-32 twin `dibatag` (same bundle) peaked lower (0.7994 by ep44), so the
smaller network is better at this data size. The family is still −0.070 behind `zorse` and −0.034 behind
`markhor` on the same fold. **ACL is the exception:** 0.8555 beats `wmil` (0.8243) and `markhor` (0.8198), the
first label where the volumetric reader beats a production system (`zorse` 0.8884). That fits the hypothesis that
voxelwise cross-plane fusion helps an oblique structure that no single acquisition plane shows end to end.

**Pending:** forensics probes. The first attempt OOM'd while the card held four jobs plus the voxel-slice cache build.

### 2026-10-03 — `dibatag`: the regularisation bundle at width 32, fold 0 = 0.7994

Same as `chevrotain` (EMA 0.999, int-aug 0.3, 2× jitter) but width 32 (10.7 M params). Best **0.7994 @ep37** (early
stop ep49), clean train 0.8973, hard 0.6401, typical 0.8124. +0.0074 over `kouprey`, −0.0080 under `chevrotain`.
It under-fit for the first ~15 epochs, then the train−val gap reached 0.10 at the peak. At this data size, capacity
hurts once regularised; width 16 is the better whole-volume base.

### 2026-10-04 — `gerenuk`: Triad-pretrained 3D encoder, fold 0 = 0.7770

**Config.** `--encoder triad` (Triad PlainConvUNet-MAE, MIT, https://github.com/wangshansong1/Triad; the released
state dict loads key-for-key into `kouprey.TriadNet`, 48/48 tensors). First conv inflated 1→12 channels: pretrained
kernel/6 on the 6 intensity channels, zero on the 6 coverage channels. lr 2e-4, head ×5, batch 8, 60 epochs; data
and aug as `kouprey`. 14.4 M params.

**Result.** Best **0.7770 @ep50** (ran all 60), clean train 0.9099, hard 0.6046, typical 0.7891. It led the from-
scratch `kouprey` by +0.02–0.03 over epochs 1–9 (0.651 vs 0.629 at ep1; 0.727 vs 0.696 at ep6), was level by ep13,
then plateaued at ~0.77 from ep16 while train AUC rose to 0.91. **−0.015 vs `kouprey`, −0.030 vs `chevrotain`.**

**Forensics.** Eval path reproduced exactly (0.7770); no collapse; geometry shuffle −0.091; slot drop −0.0044 to +0.0001.
Trained, uses geometry, does not collapse. The weakness is generalisation, not plumbing.

**Reading.** The pretraining sped up the start and then stopped helping. The likeliest cause is fine-tuning every
layer of a 1-channel MRI model on 12-channel inflated input at lr 2e-4, which overwrites the prior. Next Triad
variant, already implemented: `--freeze-stages N` (stem + first N stages frozen, the inflated first conv still
trainable). It sits behind the DINOv2-crop arms in the queue, because those are much closer to the 0.82 bar.

### 2026-10-04 — `chevrotain` forensics (deferred probes)

Eval path exact, no collapse, **geometry shuffle −0.111** (0.8074 → 0.6963), slot drop −0.0006 (SAG_FLUID_NOFS) to
−0.0076 (SAG_T1). It relies on the registered anatomy more than `kouprey` did (−0.095).

### 2026-10-04 — `pygmyhog`: anatomical-crop routing on raw pixels, fold 0 = 0.8130 (routing bar missed)

**Config.** `--route` (8 ROI crops at 64³, `kouprey.ROIS`; centres = per-finding anatomical anchors in the shared
canonical frame, as used by the anchored-query arms), shared `KoupreyNet` w16 encoder, `RoutedNet` heads; the
`chevrotain` regularisation (EMA 0.999, int-aug 0.3, 2× jitter) + ±4 mm per-ROI jitter. 2.8 M params.

**Result.** Best **0.8130 @ep31** (stop ep43), clean train 0.8875, hard 0.6612, typical 0.8251. Against its exact
twin `chevrotain` (same everything, whole volume): **+0.0056**, under the user's pre-registered +0.01 bar, so routing
**on raw pixels** is not counted as a true improvement. The lead was +0.03–0.04 at ep 4–6 and +0.013 by ep 15–17.

**Per label vs `chevrotain`:** ACL +0.039, Baker's +0.015, MCL +0.012, PF OA +0.011, Contusion +0.011, Fracture
+0.008, LM +0.007, MOA +0.001 | Synovitis −0.004, Effusion −0.009, MM −0.010, LOA −0.014. Routing helps where the
anatomical box is unambiguous (notch, fossa, MCL corridor, PF) and hurts on the medial/lateral compartments. The
±22 mm compartment boxes are the first thing to sweep (size, centre) on the token arms.

**Forensics.** Eval path exact, no collapse, geometry shuffle −0.100, slot drop −0.007 (SAG_T1) to +0.0008.

**Consequence (per the user's rule):** pixel routing stops. Routing continues on DINOv2 tokens, where `mangabey`
(original-slice tokens) is at 0.835 on fold 0 and is being promoted to 5 folds.

### 2026-10-04 — `beira`: voxel-slice DINOv2 tokens in the anatomical crops (user's idea), fold 0 = 0.8240

**What.** The user's "take the voxels, slice each channel, pass it through DINO" idea. For every study, ROI and
present slot, the registered ROI crop is sliced in that contrast's OWN acquisition plane (sagittal along U,
coronal along V, axial along W) at 224 px over the ROI side. That is 0.25 mm/px for a 56 mm ROI against 0.39 mm
native, so every anatomical region is magnified. Frozen DINOv2-B runs on (j−1, j, j+1) triplets, then PCA-128
(fit on 120 studies, 78 % of variance), giving a 16³ token grid per ROI in canonical (U, V, W) order. Cache
`cache/kouprey_slicetok_dinob_pca128` (158 GB, 908 img/s build). Net: `kouprey.TokenRoutedNet` (per-slot
adapter → 3D CNN per ROI → per-finding heads), lr 3e-3, batch 16, EMA 0.999, token drop 0.1, slot drop 0.15.
No rigid or ROI jitter: the cache geometry is fixed.

**Result.** Best **0.8240 @ep16** (stop ep28), clean train 0.8982, hard 0.6732, typical 0.8386. Fastest start
of any kouprey arm (0.717 at ep1), past 0.82 by ep14, then overfit (train 0.96 by ep28 while val fell to 0.805).

**Per label.** vs `mangabey` (original-slice tokens in the same crops, same net; preds from its best epoch so far):
ACL +0.002, MCL +0.006, MOA +0.011, LOA 0.000, LM −0.006, PF −0.009, MM −0.020, Baker's −0.017, Contusion −0.018,
Synovitis −0.025, Effusion −0.026, Fracture −0.034. vs `markhor` (same frozen DINOv2-B, no routing): **ACL +0.062**,
LM +0.005, MCL −0.005, … Fracture −0.077.

**Reading.** Magnified, registered crops help focal structures (ACL above all) and lose the context the diffuse
findings need (effusion, synovitis, contusion, fracture). The two token sources look complementary, which is
exactly what `hangul` (fusion of both, no jitter) tests. Early overfitting suggests that fixed geometry, with no
jitter possible, removes the main augmentation. Remedies to try: token drop up, cache built with a jittered
second view.

**Forensics.** Geometry shuffle is undefined on a fixed-geometry cache, so the probe suite was not run. The eval
path is the trainer's own; collapse is ruled out by per-label AUCs of 0.76–0.88.

### 2026-10-04 — `mangabey`: routed original-slice DINOv2 tokens, fold 0 = 0.8352 (promoted to 5 folds)

**Config.** `--arm kouprey --route --features tokens --lr 3e-3 --batch 16 --ema 0.999 --roi-jit-mm 4` (+ rigid
jitter, token drop 0.1, slot drop 0.15). Input: markhor's frozen DINOv2-B PCA-128 token cache, sampled by DICOM
geometry into the 8 anatomical ROI crops (`kouprey.lift_token_rois`, 16³ each); net `kouprey.TokenRoutedNet` (3.9 M).

**Result.** Best **0.8352 @ep34** (stop ep46), clean train 0.9261, **hard 0.7135**, typical 0.8443. Crossed the
user's 0.82 bar at ep17, so per the rule it is promoted to all 5 folds (f2 launched first, then f1, f3; f4 queued).
vs `markhor` (same tokens, whole-volume 32³ lift, no routing; 0.8417 / hard 0.7001 / typical 0.8507): −0.0065
overall, **+0.0134 on the hard cohort**, −0.0064 typical.

**Deploy parity (`scripts/verify_lift3d_package.py --family kouprey`).** On 16 held-out fold-0 studies, the packaged
path (raw DICOM → decode → DINOv2 + PCA → ROI crops → net) against `preds_val.csv`: manifests, frames and pixels
exact; tokens bit-identical; probabilities mean |Δ| **4.7e-9**, max 2.9e-8, Pearson 1 − 1.4e-15. **PASS.** Getting
there exposed two numerics facts, now encoded in `KoupreySystem`: (1) the token cache was dumped with matmul TF32
ON and the trainer evaluated with it OFF (PyTorch default), so encode and net each run under their own setting
(TF32 globally on: max |Δp| 3.4e-3; globally off: tokens drift, rel L2 2.7e-4); (2) fp16 conv kernels depend on
batch size, so the net runs at the trainer's eval batch of 16 (at 4: mean |Δp| 1.4e-5). The T4 has no TF32, so (1)
matters only for verification on this GPU.

Timing on the 5090 (16 studies, 1 member): decode 5.0 CPU-s per study (8 workers → 0.63 s wall), encode 0.40 s,
lift + net 0.087 s per member. The encoder cost is markhor's; the per-member cost is small.

### 2026-10-04 — `hangul`: fusion of both DINOv2 token sources, fold 0 = 0.8355 (+0.0003, not promoted)

**Why.** `beira` (voxel-slice tokens) beat `mangabey` (original-slice tokens) on focal labels and lost on diffuse
ones, which suggested complementarity. `hangul` concatenates both per ROI voxel (256 ch; coverage masks IoU 1.000 =
grids aligned), same `TokenRoutedNet`, lr 3e-3, batch 16, EMA. No rigid or ROI jitter (fixed-geometry cache).

**Result.** Best **0.8355 @ep20** (stop ep32), clean train 0.9135, hard 0.7025, typical 0.8480. It led `mangabey`
by +0.013–0.016 over epochs 10–16 and reached `mangabey`'s final level by ep18, then plateaued and overfit (train
0.956 by ep32). **+0.0003 at the peak**, against the +0.005 promotion bar fixed before the peak. Not promoted;
`mangabey` remains the submission arm. Same "faster, not higher" pattern as `gerenuk`. The missing jitter (the
fixed cache rules it out) is the likeliest reason it overfits early. A version whose voxel-slice tokens are rebuilt
under jitter is the next form of this idea, if it is revisited.

## 2026-10-04 — `mangabey-cv5`: kouprey's best arm at 5 folds, CV 0.8388 ± 0.0118 — submitted solo

**Folds** (all seed 2026, identical config: `--arm kouprey --route --features tokens --lr 3e-3 --batch 16 --ema 0.999
--roi-jit-mm 4`): f0 0.8352 @ep34, f1 0.8259 @ep20, f2 0.8610 @ep31, f3 0.8384 @ep24, f4 0.8332 @ep38. **CV 0.8388 ±
0.0118, OOF(rank) 0.8384, hard 0.6826, typical 0.8508**; clean train mean 0.9115. Merged with
`scripts/lift3d_merge_folds.py` into `models/mangabey-cv5`, registered with `register_folds.py`.

**vs `markhor-cv5`** (same frozen DINOv2-B PCA-128 tokens, whole-volume 32³ lift, TamarawNet): CV 0.8348 → 0.8388
(+0.0040), OOF 0.8346 → 0.8384 (+0.0038), **hard 0.6584 → 0.6826 (+0.0242)**, typical 0.8480 → 0.8508. Anatomical routing of
pretrained tokens mostly helps the tail. Still well below the 2D production family (`zorse` CV 0.8772, wmil 0.8620).

**Improvement attempts on fold 0, none promoted (bar +0.005 over 0.8352, set before the peaks):** `hangul` (fusion
with voxel-slice tokens) 0.8355; `tamarau` (ROI sides ×1.3) 0.8311; `kodkod` (token drop 0.2, slot drop 0.25) and the seed
replicate `mangabey-s2027` (noise floor) still running.

**Deploy.** `src/lift3d/infer_kouprey.py` (`KoupreySystem`, markhor's decode + encoder, kouprey routing + nets),
`scripts/package_kouprey_weights.py`, `scripts/verify_lift3d_package.py --family kouprey`,
`scripts/make_kouprey_submission_kit.py`. Parity on 16 held-out studies per fold: folds 0/1/2/4 PASS (mean |Δp| ≤ 6e-9,
tokens bit-identical, pixels exact). Fold 3 fails max |Δp| by 1.4e-4 vs the 1e-4 threshold, reproducibly, on ONE study.
That study was scored by the trainer in its last partial eval batch (885 = 55×16 + 5), and fp16 kernels depend on batch
size. None of the other folds' samples contains a partial-batch study, and a 48-study fold-3 sample without one passes at
4.8e-9. Shipped under a documented exception that is written into the notebook. A local dry run of the notebook's exact
entry point on the 3 local test studies wrote a valid submission (0 nulls, 7 s).

**Runtime (T4, projected, not measured):** markhor's 3D path anchor 62–75 min + routed nets → ~1.6–2.1 h for 5
members, against the 9 h cap (TIME_BUDGET 8 h). The lift is shared across members; local cost 0.068 s/study for all
five.

**Submission:** weights dataset `dragoshh1984/rsna-knee-mangabey-weights`, code dataset version "kouprey token-routed
inference", kernel `dragoshh1984/rsna-knee-mangabey` v1. Solo, by the offset rule: a new family needs its own
local→LB offset measured before any blend weight.
- 2026-10-04 `tamarau` (mangabey + ROI ×1.3): fold 0 0.8311 @ep26, −0.0041 vs mangabey — bigger anatomical boxes do not help token routing.

**Submitted 2026-10-04 02:51 UTC as 56812385** (one submission, confirmed by presence in the submissions list, count 1).
Kaggle T4 public-test run (3 studies): every fingerprint OK, submission.csv byte-identical to the local dry run; measured
per study 2.7 s decode wait + 1.33 s encode + 0.17 s routed nets (5 members) ≈ 4.2 s → ~1.5 h for 1,322 studies. LB pending.
- 2026-10-04 `mangabey-s2027` (seed replicate, fold 0): 0.8374 @ep28 vs seed 2026's 0.8352 → **fold-0 seed noise ≈ 0.002**. The +0.005 promotion bar is ~2× noise; `hangul` +0.0003 is noise, `tamarau` −0.0041 is ~2× noise below.

**LB: 56812385 (mangabey ×5 solo) = 0.919.** Offset = 0.919 − OOF 0.8384 = **+0.0806, the largest local→LB offset of any
family measured** (window-MIL +0.0763, phascogale +0.0711, bharal-cls +0.0702, bharal-EMA +0.0664, zorse +0.0662,
markhor +0.064, baseline +0.042). Against markhor ×5 (identical frozen DINOv2-B PCA-128 tokens, whole-volume lift, no
routing; LB 0.899): **+0.020 on the LB from +0.0038 OOF.** Anatomical routing transfers to the radiologist-read
public LB at about 5× its local gain. This fits the label-mismatch story: report-derived local labels reward global
cues, while image reads reward looking at the right structure. As a solo system it sits 0.028 under the best blends
(0.947), but under the offset rule its offset is now MEASURED, so it is the first 3D member eligible for blend weight.
A local check of what it adds to the zorse⊕wmil blend (blend OOF, predicted LB = local + weighted offsets − size
bias) is the next analysis. No submission without the user's go-ahead.

**Blend check (local only, no submission), 2026-10-04.** Fold-honest rank blends on all 4,407 studies; predicted
LB = blend OOF + Σ wᵢ·offsetᵢ − size bias (2-system 0.0057, 3-system 0.0087), offsets zorse +0.0662, wmil +0.0763,
mangabey +0.0806. Reference zorse 0.6 ⊕ wmil 0.4: local 0.8819 (LB 0.947). Adding mangabey at w = 0.10/0.15/0.20/0.30/0.40:
local +0.0010/+0.0010/+0.0007/−0.0009/−0.0037, **predicted LB 0.9455/0.9460/0.9462/0.9457/0.9439**, none above 0.947, because
the third system's size bias eats the offset gain. 2-system pairs: zorse⊕mangabey ≤ 0.9431, wmil⊕mangabey ≤ 0.9430. **By the
offset rule, mangabey does not lift the best blend.** Its value is as a measured high-offset family. What would change
this: a kouprey arm with higher local AUC at the same offset; each +0.01 OOF at w=0.2 is worth ~+0.002 predicted LB.
- 2026-10-04 `kodkod` (mangabey + token drop 0.2, slot drop 0.25): fold 0 0.8377 @ep33, +0.0025 = seed noise; not promoted.

### 2026-10-04 — `vicuna`: no-PCA, single-channel voxel-slice tokens (user idea), fold 0 = 0.8120

The user's "no PCA, every channel of the voxel as an image". Per study, ROI and present contrast, 8 slices of the
registered ROI crop in the contrast's own plane, each fed to DINOv2-B as ONE slice replicated to RGB at 224 px;
full 768-d tokens stored as int8 with a per-token scale (`scripts/kouprey_slice_tokens_raw.py`; present slots only,
~265 GB). The slice axis is interpolated to 16 on the GPU and read by `TokenRoutedNet` (768→32 adapter), batch 16,
lr 3e-3, EMA. Best **0.8120 @ep25** (stop ep37), clean train 0.9244, hard 0.6756, typical 0.8253. **−0.012 vs `beira`**
(PCA-128, triplets, 16 slices), −0.023 vs `mangabey`. It learned slowly (0.80 by ep15 vs ep10 for `beira`) and overfit
hard (train 0.946 at ep35). In this routed setting the PCA compression acts as a regulariser, which reverses the
whole-volume reading (margay vs pangolin: PCA-128 cost −0.026). Two confounds remain: single vs triplet input (`agouti`
isolates it, but runs at batch 8) and 8 vs 16 slices. Follow-up `kultarr` tests the other direction, PCA-64 on
`mangabey`'s tokens.

### 2026-10-04 — frozen-token sweeps stopped (user decision), fine-tuned routing next

The user stopped the frozen-token sweeps after the blend analysis showed kouprey cannot lift the 0.947 blend at its
current local level. A plausible gain needs +0.02–0.03 OOF, about ten times what the sweeps were moving. State at stop
(fold 0, best so far, partial runs): `agouti` (no-PCA triplet, batch 8, lr 1.5e-3) **0.8124 @ep20 of 29**, essentially
complete and level with single-channel `vicuna` 0.8120, so the input type does not matter once PCA is gone; `kultarr`
(PCA-64) 0.7851 @ep8, `kodkod-s2027` 0.7551 @ep6, `mulgara` (lr 1.5e-3) 0.7366 @ep4. All three were stopped too early to
read. 32 orphaned DataLoader forkserver processes from killed runs were cleaned up (RAM 28 → 7 GB).
Next: route FINE-TUNED DINOv2 tokens (bharal's recipe, last 6 blocks, 4 triplets/series) into the anatomical ROI crops
inside `train_v2_folds.py`.

### 2026-10-04 — `ningaui` first launch: plumbing restart (alpha bootstrap), kept as `ningaui-v1-alpha0`

The first `--xv-lq roigrid` launch used the row's inherited `add` join (out = base + α·route, α learned from 0) with a
small default-initialised route head. After 3 epochs: α 0.0016 → 0.0025 → 0.0020, gradient norm into the new module
0.10/0.17/0.07, val 0.7225/0.7503/0.7677 against bharal-cls-ema's 0.7233/0.7543/0.7746. bharal's anchor row had α at
**−0.028 by epoch 3** (−0.07 by ep16). Diagnosis: a product of two near-zero factors, each starving the other of
gradient, so the branch was being ignored, not tested. Restart allowed (plumbing). Fix for `roigrid` only: α fixed at
1 (not trainable) and the last route-head layer zero-initialised, so step 0 still equals the base exactly. Overfit
smoke after the fix: gradient norm into the new module 0.93/0.61/0.50 (5–9× higher). Relaunched as `ningaui`; the
aborted run is kept in `models/ningaui-v1-alpha0` for audit.

### 2026-10-04 — `ningaui`: ROI grids REPLACING bharal's anchor queries (fine-tuned), fold 0 = 0.8565

bharal-cls-ema's exact recipe (last 6 blocks @ 8e-6, EMA 0.999, k 4/6, batch 4, OneCycle) with `--xv-lq roigrid`
instead of `--xv-lq anchor`. Best **0.8565 @ep17**; stopped by the user at ep20 because it was overfitting. Hard 0.6813,
typical 0.8718 (bharal-cls-ema fold 0: 0.8770 / 0.7418 / 0.8886). **−0.0205**, behind on all 12 labels, most on the focal
labels: ACL −0.047, PF OA −0.049, LM −0.029, LOA −0.023, MCL −0.022, MOA −0.021. **Train vs val**, the user's diagnostic,
against bharal at matched epochs: epochs 1–13 behind on train (−0.018…−0.023) as much as on val, so it FITS WORSE.
From ep14 train caught up (−0.010 → −0.006 by ep18) while val held at −0.019; the train−val gap went from +0.039 (ep13)
to +0.091 (ep20) against bharal's +0.035 → +0.064, so it then OVERFITS. Gradient into the ROI branch decayed from 0.57
(ep1) to 0.05 (ep10+). **Reading:** mean-pooling tokens into coarse 7 mm voxels is a worse readout than anchor
attention with a learned radius, and the branch settles into a weak solution the encoder does not follow.
Coords-shuffle control not run (user stopped the run; the loss is uniform across labels). Next is the version the
user chose: `antilopine`, which KEEPS bharal's queries and adds the grid on top, frozen then fine-tuned.

### 2026-10-04 — `antilopine-A` (phase A, frozen bharal + ROI-grid head): a measured no-op, stopped after 3 epochs

Init from bharal-cls-ema fold-0 `best.pt` (anchor queries kept), `--train-only xv_lq2.` (2.93 M of 89.7 M trainable),
cosine, lr_new 1e-3. Epochs 1–3: **train 0.9405, val 0.8770 to 4 decimals, identical each epoch** (val = bharal's own
fold-0 best). The head did train (last-layer |w| sum 0 → 0.12, biases 0.36) with gradient norm only 0.048 → 0.031. This is
the predicted in-sample stacking problem in its plainest form: the frozen bharal features fit their own training
studies (train AUC 0.94), so there is almost no residual for a new head to learn from. What it learns goes mostly
into per-label biases, which cannot move AUC. Stopped by me at ep3 to save ~20 min, since phase A cannot change
anything at this residual level. Phase B (`antilopine`) starts from this checkpoint (279 tensors loaded, 0 missing):
in practice bharal plus a near-zero head. Lesson: frozen-then-fine-tune on a backbone trained on the SAME folds gives
the new head no signal in the frozen phase. A head-only phase would need out-of-fold features (nested CV).

### 2026-10-04 — `antilopine` (phase B): bharal + ROI grid, full fine-tune, fold 0 = 0.8755 (−0.0015), overfits

Phase B from `antilopine-A` best (bharal fold 0 + a near-zero ROI head; 279 tensors, 0 missing): last 6 DINOv2 blocks
@ 8e-6 + every head @ 1e-3, cosine, EMA 0.999, k 4/6, batch 4, 40 epochs, patience 10. Best **0.8755 @ep2** (early stop
ep12); hard 0.7404, typical 0.8864 (bharal fold 0: 0.8770 / 0.7418 / 0.8886). In the user's format, train | val per epoch:
ep1 0.9309 | 0.8721, ep2 0.9364 | **0.8755**, ep4 0.9436 | 0.8746, ep6 0.9514 | 0.8737, ep8 0.9593 | 0.8714, ep10 0.9669 | 0.8710.
**Train climbs +0.036 above bharal's level while val drifts down, and the train−val gap widens +0.059 → +0.096: the
extra capacity (the ROI head plus continued fine-tuning of an already-converged encoder) goes into memorising
training studies.** Gradient into the ROI head ~0.35 (it trains). Not promoted (bar 0.8828). The direct test of the
user's fix is `planigale` (same phase B + slice jitter ±3 from epoch 1). If it still overfits, the next variants are
gentler fine-tuning (last 3 blocks, or encoder lr 2e-6).

### 2026-10-04 — `planigale`: antilopine phase B + scheduled slice augmentation (user's fix), fold 0 = 0.8791

Identical to `antilopine` phase B (same phase-A checkpoint, last 6 blocks @ 8e-6, heads @ 1e-3, cosine, EMA) plus
`--slice-aug-from-epoch 1 --slice-jitter 3`: training triplet centres jittered by up to ±3 slices instead of ±1, so each
study's slice set and the ROI head's voxel coverage change between epochs. Evaluation is unchanged (fixed 6-slice spread).
Best **0.8791 @ep6** (early stop ep16), hard **0.7478**, typical 0.8894. bharal fold 0: 0.8770 / 0.7418 / 0.8886;
antilopine: 0.8755 / 0.7404 / 0.8864.

**Does slice augmentation reduce overfitting? Yes, partially.** Train−val gap, planigale vs antilopine at matched
epochs: ep2 +0.054 vs +0.061, ep4 +0.067 vs +0.069, ep6 +0.062 vs +0.078, ep8 +0.082 vs +0.088, ep10 +0.088 vs +0.096,
ep12 +0.096 vs +0.107, i.e. consistently ~0.005–0.016 smaller. The peak came later (ep6 vs ep2) and higher (+0.0036).
But training still ran away (0.980 by ep16) and val fell from the peak to 0.869. **Net vs bharal: +0.0021 overall
(≈ the 0.002 seed noise), +0.0060 hard.** Not promoted (bar 0.8828). Reading: the augmentation is a real but partial
regulariser, and continued fine-tuning of an already-converged encoder is what memorises. Next: `wambenger` (this
recipe with only the last 3 blocks trainable), running since 15:42.

### 2026-10-04 — `wambenger`: planigale with only the last 3 blocks trainable, fold 0 = 0.8756

Same as `planigale` (phase-A start, slice jitter ±3 from ep1, cosine, EMA) except `--unfreeze-last 3`. Best **0.8756 @ep6**
(early stop ep16). **−0.0035 vs planigale, −0.0014 vs bharal.** Train−val gap vs planigale at matched epochs: ep2 +0.062 vs
+0.054, ep4 +0.076 vs +0.067, ep6 +0.074 vs +0.062, ep8 +0.085 vs +0.082, ep10 +0.095 vs +0.088, ep12 +0.101 vs +0.096,
i.e. **wider, not narrower.** Train climbed just as fast (0.973 by ep13). **Does freezing more blocks reduce overfitting? No.**
The memorisation is not in the encoder. It is in the heads (new ROI grid, bharal's anchor queries, CLS head), which
train at lr 1e-3, 125× the encoder's 8e-6, and freezing encoder blocks leaves them untouched. Next lever (proposed to
the user, not launched): regularise the heads instead (lower head lr, dropout / weight decay on the ROI head) and
keep the slice augmentation.

### 2026-10-04 — `kaluta`: zorse + scheduled slice augmentation ±3 (user's idea on the production recipe), fold 0 = 0.8791

Exact `zorse-f0` command (DINOv2-B, last 9 blocks @ 8e-6, heads 1e-3, onecycle 60 ep / patience 10, anchor queries add,
EMA 0.999, k_train 4 / k_eval 6, seed 2026) plus `--slice-aug-from-epoch 1 --slice-jitter 3`: the training triplet
centres are jittered by up to ±3 slices instead of ±1. Eval unchanged. Label set report_labels_v2. Queue
`outputs/kouprey/queue_slicejitter_sweep.sh`.

Result: best **0.8791 @ep15** (early stop ep25, last 0.8764), hard **0.7401**, typical 0.8915, train@best 0.9203.
`zorse-f0`: 0.8778 @ep15, hard 0.7354, typical 0.8897. **Peak +0.0013 (inside the ~0.002 seed noise), hard +0.0047.**
Not promoted (bar 0.8828).

Train−val gap: level with zorse to ep12, then consistently narrower (ep15 +0.041 vs +0.051, ep20 +0.066 vs +0.077, ep24
+0.083 vs +0.097), with train ~0.008 lower at matched epochs. **The visible effect is a flatter plateau, not a higher
peak**: mean val over ep15–24 is 0.8787 vs zorse's 0.8749 (+0.0038), because zorse decays after its peak and kaluta
does not. Reading: the augmentation is a real regulariser on the production recipe, too, but on its own it does not lift
the best checkpoint. Where it might still pay: EMA weight averaging and full-data epoch-window averaging, both of which
average over the plateau (untested hypothesis). One fold, one seed. Next: `pademelon` (±2) and `tammar` (±5).

### 2026-10-04 — `pademelon`: zorse + slice jitter ±2, fold 0 = 0.8788

Same as `kaluta` but `--slice-jitter 2`. Best **0.8788 @ep20** (early stop ep30), hard **0.7481**, typical 0.8900,
train@best 0.9465. vs `zorse-f0` 0.8778 / 0.7354 / 0.8897: peak +0.0010 (noise), **hard +0.0127** (the largest hard-cohort
lift of the sweep, but single fold and single seed). Not promoted.

Curve shape: level with zorse to ep16, then keeps climbing while zorse decays (ep18 0.8770 vs 0.8743, ep20 0.8788 vs 0.8741),
then falls to zorse's level by ep24 (0.8725 both). **±2 shifts the peak ~5 epochs later; ±3 (`kaluta`) instead held a
plateau.** Mean val ep15–24: pademelon 0.8757, kaluta 0.8787, zorse 0.8749. Train−val gap at ep15/18/20/22/24: pademelon
+0.048/+0.058/+0.068/+0.079/+0.089, kaluta +0.041/+0.060/+0.066/+0.069/+0.083, zorse +0.051/+0.073/+0.077/+0.082/+0.097.
Reading: the regularising strength scales with the jitter, and ±2 is too weak to stop the post-peak decay. `tammar` (±5) next.

### 2026-10-04 — AnyMC3D arms queued (`ratel`, `zorro`, `yapok`), code added, nothing scored yet

Plan: `NEXT_STEPS_anymc3d.md` §0 (second reading: the paper's training PACKAGE — frozen backbone + LoRA, strong nnU-Net
augmentation, long schedule — differs from ours even though the skeleton matches). Queue
`outputs/kouprey/queue_anymc3d.sh` starts after the plateau-averaging queue. Every arm = zorse's command except:
`ratel` frozen DINOv2-B + LoRA r8/α16 (plain scaling, no LoRA+, dropout 0) on qkv+attn-proj, LoRA lr 1e-4 / wd 1e-5;
`zorro` `--paper-aug` on the unchanged encoder; `yapok` = ratel + `--paper-aug` + slice jitter ±3 + 100 epochs / patience 20.

Code (all defaults bit-identical, verified):
- `train_v2_folds.py`: `--paper-aug` (rot ±30° p0.2, zoom 0.7–1.4 p0.2, new `paper_intensity_bag`: per-series noise
  p0.25 / blur p0.2 / brightness p0.15 / contrast p0.15 / low-res p0.25 / gamma ± inversion p0.1+0.3; **no flips**:
  laterality is normalised and the anchors encode anatomy), `--lora-wd`, `--grad-ckpt`, `--swa-windows`. LoRA is now
  allowed with the plain query rows (the xview guard was narrowed; teacher / tail / anchor arms stay refused).
- `rsna_baseline/train/augment.py` + `xview.replay_affine_theta`: `AUG_SCALE_LO`, `AUG_P_ROT`, `AUG_P_SCALE`
  (extra draws only when < 1).
- `v2model.py`: `param_groups(encoder_weight_decay=)`, `set_grad_ckpt()`.
Checks: `xview_step0_check.py --mode synthetic` PASS (defaults); the replay is bit-exact with the paper-aug settings too
(generator untouched; 21 % rotated up to 28°, 25 % rescaled 0.71–1.23); `paper_intensity_bag` 18/24 series augmented
(78 % expected), constant within a series; LoRA + anchored queries build with 24 wrapped layers and 0.44 M trainable
(paper Table 7, ViT-B: 0.46 M), LoRA group lr 1e-4 / wd 1e-5; checkpointed vs plain LoRA gradients identical (max |Δ| 0.0).
Deviations from the paper: no LoRA on the patch-embed conv (`apply_lora` wraps Linear only), head weight decay stays 0.02,
2D in-plane augmentation (not 3D), no flips, ViT-B (not ViT-L), BCE on soft labels (not focal).

### 2026-10-04 23:00 — AnyMC3D reimplemented faithfully (`viscacha` ViT-S, `falanouc` ViT-B) + conditional jitter ±10/±15; queue v2

User asked that the paper be matched, not mapped onto our recipe. Component audit: `NEXT_STEPS_anymc3d.md` §00. The arms
`ratel`/`zorro`/`yapok` change one component each on top of zorse's pipeline, so they are ablations of OUR recipe. They
stay queued, after the faithful arms.

New code: `src/dualstage/anymc3d.py` (per-view LoRA on patch-embed conv + qkv + attn-proj of a frozen ViT, class-token
slice embeddings, Eq. 5 query pooling over slices and over views with a task query, linear head, focal loss on soft
labels × the published label weights, nnU-Net augmentation in its anisotropic form: per-volume in-plane rotation, zoom
and translation, flips per study per ANATOMICAL axis consistent across views with a medial/lateral label swap, then
noise/blur/brightness/contrast/low-res/gamma with nnU-Net's probabilities) and `scripts/train_anymc3d_folds.py`. It
reads every slice from `cache/lift3d_slices_336`, resampled to 28 along the slice axis; R sagittal stacks are reversed
to the left convention. Per-volume z-score then ImageNet normalisation; batch 2; constant lr (LoRA 1e-4/1e-5, head
1e-3/1e-4); bf16; eval contract shared with every arm.
Checks: flips act on the right array axis for every plane, and side labels swap with the ML flip; CPU smoke run
(ViT-S, 4 slices, 16 studies, 2 epochs) end to end: loss 0.148 → 0.081, artifacts + report.html, register_folds reads it.
**Incident:** the first smoke run was OOM-killed (main RSS 102 GB). The Dataset held the 76 GB slice memmap, and
DataLoader pickled it to the workers. Fixed by opening the memmap lazily per worker (state now 450 KB). The global OOM
killer could have hit the GPU job; it did not (tammar kept training).
Also fixed in `paper_intensity_bag` (zorro/yapok, not yet run): noise std U(0, 0.1) (batchgenerators uses
`noise_variance` as the std), low-res p 0.2 (was 3× and 0.25).
Queue v2 (`outputs/kouprey/queue_anymc3d_v2.sh`, replaces queue_anymc3d.sh before anything ran): [pacarana ±10,
cacomistle ±15 only if tammar wins: best >= 0.8791 or mean ep15–24 >= 0.8787] → viscacha → falanouc → ratel → zorro → yapok.

### 2026-10-04 — `tammar`: zorse + slice jitter ±5, fold 0 = 0.8784; slice-jitter sweep complete

Best **0.8784 @ep18** (early stop ep28), hard 0.7448, typical 0.8891, train@best 0.9323. Plateau ~0.878 ep15–22, then decay
(0.8725 @ep27).

| arm | jitter | best | hard | typical | mean val ep15–24 | train−val gap @ep20 |
|---|---|---|---|---|---|---|
| zorse-f0 | ±1 | 0.8778 @15 | 0.7354 | 0.8897 | 0.8749 | +0.077 |
| pademelon | ±2 | 0.8788 @20 | **0.7481** | 0.8900 | 0.8757 | +0.068 |
| kaluta | ±3 | **0.8791** @15 | 0.7401 | **0.8915** | **0.8787** | +0.066 |
| tammar | ±5 | 0.8784 @18 | 0.7448 | 0.8891 | 0.8777 | **+0.065** |

Reading: every jitter setting regularises (gap −0.010 to −0.013 vs zorse at ep20) and all lift the hard cohort (+0.005 to
+0.013), but **none moves the peak beyond seed noise** (+0.0006 to +0.0013 vs the ~0.002 floor). ±3 has the best peak and
plateau. ±5 regularises slightly more and scores slightly lower, so the dose curve flattens past ±3. User rule: ±10/±15 only
if ±5 beats ±3 → **not run** (the v2 queue applies the same thresholds automatically). One fold, one seed per arm. Whether the
plateau pays in weight averaging is next (`ningbing` vs `langur`, queue 2).

### 2026-10-05 — `woylie`: planigale with head lr 2e-4, fold 0 = 0.8782

Same as `planigale` (antilopine-A warm start, bharal anchors + ROI grid, last 6 blocks @ 8e-6, cosine, EMA, slice jitter ±3)
except `--lr-new 2e-4` (was 1e-3). Best **0.8782 @ep3** (early stop ep13), hard 0.7382, typical 0.8897, train@best 0.9402.
vs planigale 0.8791 / 0.7478 / 0.8894: −0.0009 (noise), hard −0.010. vs bharal 0.8770: +0.0012 (noise).
**The hypothesis (memorisation lives in the heads, so slow them) is not supported:** train AUC ran HIGHER than planigale's at
every epoch (ep2/6/10/12: 0.939/0.956/0.972/0.979 vs 0.929/0.941/0.963/0.969), and the gap was wider (ep6 +0.079 vs +0.062).
With the heads slowed, the encoder (unchanged lr) absorbs more of the fit; with the encoder partly frozen (wambenger), the
heads did. Reading: the warm-started bharal model memorises through whichever part can move; neither knob alone removes it.
Fine-tuned routing on top of bharal is now 0 for 5 beyond seed noise (ningbing 0.8565, antilopine 0.8755, planigale 0.8791,
wambenger 0.8756, woylie 0.8782). The kouprey queue is finished; the ROI grid adds nothing measurable over bharal's anchor
queries. Next formulations that attack memorisation are the AnyMC3D arms (frozen backbone + LoRA + strong augmentation), queued.

### 2026-10-05 — `ningbing`: zorse replay + four weight-averaging windows (control for `langur`)

Exact zorse-f0 command (seed 2026) plus `--swa-windows 11-19,12-20,16-24,20-28` (EMA-weight running averages, early stopping
off, stop at ep28). First use of the flag: works end to end; `swa_windows_fold0.json` written.
- **Replay check:** best 0.8760 @ep13 vs zorse-f0 0.8778 @ep15: −0.0018. Same command and seed, so this is GPU
  non-determinism. It is a direct measurement of the fold-0 run-to-run noise (~0.002), which every +0.001 jitter-arm peak
  sits inside. The curves tracked within ±0.002 most epochs, with one transient +0.008 at ep4.
- **Windows** (held-out AUC of the averaged weights vs the val-optimal checkpoint 0.8760): 11–19 0.8771 (+0.0011),
  12–20 0.8771 (+0.0011), 16–24 0.8759 (−0.0001), 20–28 0.8718 (**−0.0042**).
Reading: on plain zorse, averaging around the peak is mildly positive (consistent with the earlier wmil `swapeak`
−0.0009 being ~neutral), and a late window costs ~0.004. That late-window cost is what a full-data member risks when its
window is placed from fold peaks it cannot validate. `langur` (±3 jitter recipe) tests whether the jitter plateau shrinks it.

### 2026-10-05 — `langur` vs `ningbing`: does the jitter plateau make weight averaging better? Yes, at every window

Matched pair, same session, same seed, same `--swa-windows 11-19,12-20,16-24,20-28` (EMA-weight running averages, fixed 28
epochs). `ningbing` = zorse recipe; `langur` = zorse + slice jitter ±3 (= `kaluta`'s recipe).

| window | ningbing (zorse) | langur (+jitter ±3) | Δ |
|---|---|---|---|
| best single checkpoint | 0.8760 @ep13 | 0.8804 @ep18 | +0.0044 |
| 11–19 (on the peak) | 0.8771 | 0.8802 | +0.0031 |
| 12–20 (the full-data shipping window, centred on zorse's 5-fold peak mean 16) | 0.8771 | **0.8808** | **+0.0037** |
| 16–24 (4 epochs late) | 0.8759 | 0.8802 | +0.0043 |
| 20–28 (8 epochs late) | 0.8718 | 0.8775 | **+0.0057** |

langur hard 0.7422 / typical 0.8921 (ningbing 0.7269 / 0.8885).

Reading: the jitter arm is better at EVERY window, and the advantage GROWS as the window moves past the peak (+0.003 →
+0.006). A full-data member must place its window blind, so jitter's flatter plateau is worth most exactly there.
Within langur, the late window costs −0.0029 against its own best (ningbing −0.0042).
**Caution on size:** the best-checkpoint gap in this pair (+0.0044) is larger than in the earlier pair (kaluta vs zorse-f0,
+0.0013), and the replay itself moved −0.0018. The run-to-run noise on fold 0 is ~0.002 per run, so a single pair's
difference is uncertain by ~0.003. The two pairs agree in sign at every measured point (peak, plateau, gap, all four
windows), and that consistency is the evidence, not the magnitude. Promotion bar (0.8828 fold 0) is not met. The direct
next use is a jitter ±3 variant of the FULL-DATA member (bharal/zorse full-data + EMA + window), where this effect is
expected to pay. That needs a solo LB measurement before any blend weight (offset rule).

### 2026-10-05 06:15 — `viscacha` (faithful AnyMC3D, ViT-S) STOPPED at epoch 5: optimisation instability (plumbing, not a verdict)

First GPU run of `scripts/train_anymc3d_folds.py`. Startup checks passed (4407/4407 studies, view-LoRA on 25 layers × 6
views, 1.381 M trainable, 609 s/epoch, peak 5.3 GB). Curve: val 0.6809 → 0.7063 → **0.6551 → 0.6538**; train AUC fell with
it (0.7246 → 0.6563). Epoch-mean training loss ROSE every epoch (0.0706 → 0.0712 → 0.0720; epoch-5 steps 0.0775). Nothing
non-finite. Training AUC falling together with val means an optimisation failure, not overfitting.
Stopped (queue v2 killed first so `falanouc`, same trainer, did not start on the bug). Suspects, all choices the paper
leaves unstated: constant lr with no warmup (queries/head at 1e-3 from step 0), no gradient clipping, and Eq.-5 pooling
with no normalisation (a growing query norm can collapse the slice softmax). nn-forensics probe in progress:
per-group gradient norms, query norms, slice/view attention entropy, logit spread, (A) as run vs (B) warmup + clip.
Not registered on the leaderboard (not a result). Run dir `models/viscacha` kept for audit; the name is not reused.

**06:20 — root cause found and fixed (nn-forensics: eval-path/gradient check).** `AnyMC3DNet` selected the per-view LoRA
adapter through module state (`set_view`), and used timm's PER-BLOCK activation checkpointing. During backward a
checkpointed block is RECOMPUTED, and at that moment the adapter state still points at the LAST view encoded. So views
0..4 were recomputed through view 5's adapter, and their gradients were computed for the wrong function. Direct test
(2 views, CPU, non-zero B): max relative gradient difference, checkpointing on vs off = **1.77** before the fix, **0.0**
after. The CPU smoke test missed it because it ran with `--no-grad-ckpt`. Fix (`src/dualstage/anymc3d.py`): no timm block
checkpointing; checkpoint once PER VIEW with the view index passed into the checkpointed call, so recomputation selects
the same adapter. The forensics probe also showed the slice-attention entropy at ≈0.999 through step 225 (query
gradients ~0.01 vs LoRA ~2–4): early on, Eq. 5 pooling behaves as a near-uniform mean over slices. That is the paper's
formula, logged for interpretation, not changed. `viscacha` is void (corrupted gradients); rerun as **`springhare`**
(identical config, fixed code) via `outputs/kouprey/queue_anymc3d_v3.sh` (springhare → falanouc → ratel → zorro → yapok),
started 06:17.

### 2026-10-05 09:30 — PROMOTED by the user: zorse + slice jitter ±3 → 5 folds (`kaluta-cv5`)

User decision ("I want this promoted") after the matched pair langur 0.8804 vs ningbing 0.8760 (+0.0044, which also clears
the +0.004 screen step) and the averaging result (better at every window). Recipe = `kaluta` exactly (zorse command +
`--slice-aug-from-epoch 1 --slice-jitter 3`, EMA 0.999 confirmed in kaluta's curve, normal early stopping); `kaluta` is
fold 0, and folds 1–4 train as `kaluta-f1..f4` (one dir per fold), then `wmil_merge_folds.py` → `kaluta-cv5` →
`register_folds.py`. Control: `zorse-cv5` CV 0.8772 ± 0.0082 (0.8778 / 0.8652 / 0.8908 / 0.8759 / 0.8764), OOF 0.8768.
Queue `outputs/kouprey/queue_v4.sh` (replaces v3; springhare keeps running on its own): springhare → kaluta-f1..f4
(~8 h) → merge → falanouc → ratel → zorro → yapok. Read on all 5 folds with per-fold deltas vs zorse; noise per fold ~0.002.

### 2026-10-05 10:40 — AnyMC3D "made to learn" (`degu`) + LoRA-vs-fine-tuning control (`tuco-tuco`), queued (user agreed)

Diagnosis from `springhare` (faithful ViT-S, best 0.8187 @ep21): (1) underfitting: train AUC ~0.89 vs zorse ~0.95 at a
similar train−val gap; (2) the paper's Eq. 5 slice pooling barely selects. From best.pt on 8 fold-0 studies: slice-attention
normalised entropy **0.983** (1 = uniform), mean max slice weight 0.058 vs uniform 0.036, view-attention entropy 0.916; the
query norms grew (1.4–7.5) but the per-slice CLS tokens barely differ along them. So the model averages 28 slices, while
knee findings sit on a few slices.
New opt-in options in `src/dualstage/anymc3d.py` / `scripts/train_anymc3d_folds.py` (defaults unchanged = faithful):
`--per-finding` (12 slice queries per view + 12 task queries + a per-finding linear readout: the paper's per-task design
inside one multi-label model), `--temperature` (learnable log-scale on both pooling softmaxes, init = the paper's),
`--lora-mlp` (LoRA also on mlp.fc1/fc2), `--finetune-last N` (no LoRA; last N blocks trainable, `--lr-ft`).
Checks (CPU, ViT-S, checkpointing ON): faithful config still 1.381 M trainable; made-to-learn 14.4 M (49 wrapped layers);
fine-tune control 16.0 M (blocks 0–2 + patch-embed frozen); grads checkpointing on vs off identical (0.0) for all three;
trainer smoke runs end to end for both new configs.
Arms (ViT-B, fold 0, depth 28, batch 2, 100 ep / patience 10, queued after `falanouc` in `outputs/kouprey/queue_v5.sh`):
- `degu` = per-finding + temperature + LoRA r32/α64 on attn+MLP @ lr 3e-4.
- `tuco-tuco` = degu's pipeline with the last 9 blocks fine-tuned @ 8e-6 (as zorse) instead of LoRA: isolates LoRA vs FT.

### 2026-10-05 14:20 — `springhare` (faithful AnyMC3D, ViT-S) done: fold 0 = 0.8277

Identical to the void `viscacha` except for the per-view checkpointing fix. Best **0.8277 @ep36** (early stop ep46),
hard 0.6616, typical 0.8423, train AUC at best 0.9337; 626 s/epoch, peak 5.2 GB; 46 epochs = 8.0 h. Curve: steady
climb to ~0.80 by ep9, then a slow noisy rise (0.81–0.83) with the train−val gap widening to +0.12. vs zorse fold 0
0.8778 (hard 0.7354): **−0.050**; vs the broken viscacha (peak 0.7063): the fix is confirmed in training.
Diagnosis (logged at 10:40): underfitting relative to zorse (≈1.4 M trainable vs 60 M), and the paper's Eq. 5 slice
pooling stays near-uniform (entropy 0.983 at the best checkpoint). That is the paper's formula, not a bug. This is
the faithful ViT-S reference, a plumbing-cleared first run, not a verdict on the method: the ViT-B reference
(`falanouc`) and the "made to learn" variant aimed at both measured failures (`degu`) are queued, with the LoRA-vs-FT
control (`tuco-tuco`).
- 2026-10-05 16:19 `kaluta-f1` (promoted ±3 jitter, fold 1): **0.8690 @ep16** vs zorse fold 1 0.8652 @ep18 (**+0.0038**);
  train at best 0.9267 vs 0.9365, train−val gap +0.058 vs +0.071; validation held about +0.003 above zorse through ep24.
  Folds so far: f0 +0.0013, f1 +0.0038. kaluta-f2 started.

### 2026-10-05 18:30 — `pika` queued (user): zorse with the centre slice in all 3 channels (`--mono-slice`), fold 0

Question: do the k−1 / k+1 neighbour channels of the (k−1, k, k+1) RGB triplet help, or is a single slice (the
AnyMC3D paper's input: "comparable" per its App. A2) as good? `--mono-slice` in `train_v2_folds.py` overwrites the
neighbour channels with the centre slice after loading, in training AND evaluation (`mono_slice()`; identity when off,
verified). Triplet centres, augmentation, geometry and everything else are unchanged, so `pika` = the exact zorse-f0
command + one flag. Control **zorse-f0 0.8778** (same-recipe replay ningbing 0.8760, so ~0.002 noise). Queue v7
(`outputs/kouprey/queue_v7.sh`) runs it right after the running kaluta-f2, then kaluta-f3/f4 and the rest of v6.
Deploy note: if it were adopted, `infer_v2` needs the same switch (not added yet).
- 2026-10-05 18:45 `kaluta-f2` (promoted ±3 jitter, fold 2): **0.8912 @ep20** vs zorse fold 2 0.8908 @ep16 (**+0.0004**);
  train at best 0.9333 vs 0.9377, gap +0.042 vs +0.047; it held ~+0.005–0.007 above zorse at matched epochs 19–26 (plateau).
  Folds so far: f0 +0.0013, f1 +0.0038, f2 +0.0004 (3/3 positive, mean +0.0018). `pika` (mono-slice) started next.

## 2026-10-05 — `pika`: centre slice in all 3 channels instead of the k−1/k/k+1 triplet (user request)
- **What / why:** the user asked whether the RGB triplet (slices k−1, k, k+1 into the 3 channels) matters, or whether the
  same image in all 3 channels does as well. `pika` = the exact zorse fold-0 command (DINOv2-B, last 9 blocks @ 8e-6,
  anchored queries, EMA 0.999, seed 2026, published v2 labels, frozen report-hash fold 0) + `--mono-slice`
  (`train_v2_folds.mono_slice`: channel 1 of each triplet expanded to 3, train AND eval). Control: `zorse` fold 0.
- **Result:** best **0.8771 @ep18** (train 0.9330, gap 0.0559), early stop ep28 (last 0.8663). zorse fold 0: 0.8778 @ep15
  (train 0.9283, gap 0.0506). **Δ −0.0007**, inside the ~0.002 same-recipe noise (ningbing replay −0.0018). Hard
  0.7425 vs 0.7354 (+0.0071), typical 0.8878 vs 0.8897 (−0.0019). Curves tracked within 0.003 from ep13 on; pika
  trailed by ~0.009 at ep7–9 and caught up.
- **Reading:** on fold 0 the model does not measurably use the neighbouring-slice channels: a single slice per triplet
  position carries the same ranking. Not a gain, so not promoted; one fold, one seed. If wanted, the cheap follow-up is
  using the 2 freed channels for something else (e.g. a different series or a wider slice spacing) rather than a 5-fold
  replication of a null.
- Registered: `models/pika/` (scores.json, preds_val.csv, report.html).

## 2026-10-05 — `zebu` (grouped series adapters, NEXT_STEPS_series_adapters.md): COLLAPSED — adapter lr too high; rerun as `dorcopsis`
- **Config:** exact zorse fold-0 command + `--factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-4
  --factor-lora-lr-ratio 16` (plan §4.6 starting values, flagged there as untuned). Seed 2026, published v2 labels.
- **What happened:** ep1 val 0.7265 / train 0.7770 (zorse ep1 0.7257 / 0.7569), ep2 0.6909 / 0.5653, ep3 0.5695 /
  0.5958 (zorse ep3 0.7775 / 0.8037). Step grad norm decayed to ~0.3 (zorse ~3-5 at the same steps). Killed at ep3 to
  free the GPU. One allocator OOM-retry was logged at 21:10 (non-fatal; zorse already peaks ~31.6 of 32.6 GB).
- **Forensics (CPU, ep1 best.pt, one study x 6 slots):** ‖ΔW·x‖/‖W·x‖ per wrapped layer = 0.9-13%, typically 3-5% on
  qkv/fc1/fc2 and 7-13% on proj, after ONE warm-up epoch (lr at ~0.3 of peak). The B lr 1.6e-3 is 200x the encoder's
  8e-6 and the update is further scaled by alpha/sqrt(r) = 5.66, so as warm-up proceeds the adapters overwhelm the
  pretrained representation. Smoke tests (step-0 identity, ckpt grads, wrong-tag probe) had all passed: the wiring is
  right, the step size is wrong.
- **Verdict:** none — plumbing. Next: `dorcopsis` = zebu at adapter lr 1e-5 (B 1.6e-4), queued right after
  `reedbuck`; `tapeti` re-queued at the same lower lr. If dorcopsis still drifts, the next lever is scale (alpha 16 ->
  4) or B lr ratio 16 -> 1.
- Also: `reedbuck` / `tapeti` training cap lowered 8 -> 6 series per study per step (memory: cap 8 = 1.33x zorse's
  activations on a card zorse already nearly fills); eval uses every series.

## 2026-10-05 — `reedbuck`: zorse on every series (all-series cache, tag embeddings, no adapters)
- **Config:** exact zorse fold-0 command + `--cache cache/dualstage_allseries_336px --series-set all --series-cap 6`
  (cap lowered from the plan's 8: memory). Series identity = plane_emb + contrast_emb from `series_tags_v1`; base
  readout = mean within (plane, contrast) cell then mean over cells; anchored queries read every series by geometry
  (`cache/lift3d_manifest_allseries`, 41 of 24,371 series without usable pose). Seed 2026, published v2 labels.
- **Result:** best **0.8778 @ep14** (train 0.9265, gap 0.0486), early stop ep24 (patience 10). zorse fold 0: 0.8778
  @ep15 (train 0.9283, gap 0.0506). **Δ 0.0000.** Hard 0.7386 vs 0.7354 (+0.0032), typical 0.8889 vs 0.8897
  (−0.0008). Val tracked zorse within ~0.0015 at every epoch 1-23.
- **Stratified (plan §5):** fold-0 holdout studies that GAINED at least one series (420): reedbuck 0.8677 vs zorse
  0.8682 (−0.0005); studies with none (461): 0.8828 vs 0.8820 (+0.0008). The extra series do not help the studies
  that have them, so this is not a gain hidden by averaging.
- **Reading:** feeding the extra 4,241 series through the same encoder + shared readout neither helps nor hurts on
  fold 0. Consistent with the prior Gate #0 (trained models lean little on non-FS series). It ran clean (no OOM, no
  instability). Next on this axis: `tapeti` (every series + grouped adapters, so the encoder can treat contrasts
  differently) and `petaurus` (same as reedbuck at patience 20, user request).

## 2026-10-06 — `dorcopsis`: grouped series adapters at 10x lower lr — trains cleanly, matches/edges zorse, PROMOTED
- **Config:** exact zorse fold-0 command + `--factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5
  --factor-lora-lr-ratio 16 --patience 20 --resume`, run under the queue's collapse watchdog. Seed 2026, v2 labels.
- **Result:** best **0.8791 @ep18** (train 0.9095, gap 0.0303; EMA weights selected), stopped at ep38 (last 0.8682).
  zorse fold 0: 0.8778 @ep15 (train 0.9283, gap 0.0506). **Δ +0.0013** (noise ~0.002). Hard 0.7351 vs 0.7354,
  typical 0.8909 vs 0.8897.
- **Curve:** ahead of zorse at ep1-6 (+0.004 to +0.029), behind at ep7-14 (−0.002 to −0.005), level at ep16 and
  ahead from ep17; at zorse's last logged epoch (25) 0.8787 vs 0.8695. Train AUC rose more slowly than zorse's
  throughout, so the train/val gap stayed ~2/3 of zorse's: the adapters act like a mild regulariser on fold 0.
- **Adapter health:** B RMS grew smoothly 0.0003 (ep1) -> ~0.012 (ep18) for all six groups, step grad norm matched
  zorse's; no watchdog trigger. Contrast with `zebu` (lr 1e-4): collapsed at ep2-3. The fix was the step size only.
- **Decision:** within noise of zorse -> PROMOTED per the user's rule ("if dorcopsis is even close to zorse promote it
  to submission"): dorcopsis-f1..f4 (same flags) -> `dorcopsis-cv5` -> `outputs/smoke_runs/adapter_submit_chain.sh`
  (package, CPU parity, code-dataset refresh, push, gate, submit once). Deploy path verified: `infer_v2.build_member`
  rebuilds the factor-LoRA member from the checkpoint recipe, CPU parity max|Δp| 4.2e-6 on 20 holdout studies.
  Not a gain claim: that needs the 5-fold OOF vs zorse-cv5 (0.8768).
- **2026-10-06 07:51 `dorcopsis-f1` (fold 1, promoted ladder):** best **0.8684 @ep23** vs zorse fold 1 0.8652 @ep18
  (**+0.0032**; fold 1 is the known hot fold, ~40% inflation of deltas). Stopped ep43 (patience 20). Same shape as fold 0:
  ahead early, −0.004 at ep9-12, level at ep15, ahead from ep16; at zorse's last logged epoch (28) 0.8647 vs 0.8544.
  Fold 2 started 07:52.
- **2026-10-06 12:13 `dorcopsis-f2` (fold 2):** best **0.8921 @ep22** vs zorse fold 2 0.8908 @ep16 (**+0.0013**),
  stopped ep42. Same shape again: ahead early (+0.017 to +0.027 at ep2-4), −0.002 to −0.004 at ep8-15, level at ep16-17,
  new bests through ep22 while zorse fell (ep26: 0.8898 vs 0.8805). Three folds now +0.0013 / +0.0032 / +0.0013 —
  same sign every fold, each inside the ~0.002 noise. Fold 3 started 12:14.
- **2026-10-06 ~16:10 `dorcopsis-f3` (fold 3):** best **0.8798 @ep18** vs zorse fold 3 0.8759 @ep15 (**+0.0039**),
  stopped ep38. Same shape: ahead early, −0.002 to −0.004 at ep9-10, ahead from ep12; at zorse's last logged epoch (25)
  0.8759 vs 0.8657. Four folds now +0.0013 / +0.0032 / +0.0013 / +0.0039 (mean +0.0024, 4/4 positive). Fold 4 started.

## 2026-10-06 20:38 — `dorcopsis-cv5`: 5-fold result — +0.0026 OOF over zorse-cv5, 5/5 folds, +0.0100 on the hard cohort
| fold | dorcopsis | zorse | Δ |
|---|---|---|---|
| 0 | 0.8791 | 0.8778 | +0.0014 |
| 1 | 0.8684 | 0.8652 | +0.0032 |
| 2 | 0.8921 | 0.8908 | +0.0013 |
| 3 | 0.8798 | 0.8759 | +0.0039 |
| 4 | 0.8793 | 0.8764 | +0.0029 |
| **CV mean ± sd** | **0.8797 ± 0.0075** | 0.8772 ± 0.0082 | **+0.0025** |
| **OOF (rank-pooled)** | **0.8794** | 0.8768 | **+0.0026** |
| hard cohort (441) | 0.7272 | 0.7172 | **+0.0100** |
| typical | 0.8926 | 0.8914 | +0.0012 |
- **Statistics:** paired t over the 5 fold deltas = 4.9 (df 4); with the Nadeau–Bengio correction for overlapping
  training sets (variance × (1/5 + 0.25)) t ≈ 3.3, p ≈ 0.03 two-sided. One seed per arm, so seed noise (~0.002 per fold
  measured on fold 0) is inside these per-fold deltas but not separately estimated.
- **Patience confounder: RESOLVED (20:50).** Replaying every dorcopsis fold curve with patience 10 selects the SAME best
  epoch and score as patience 20 on 5/5 folds (bests at 18/23/22/18/25; patience 10 would have stopped at 28/33/32/28/35).
  So patience 20 bought nothing and cost ~10 epochs (~1 h) per fold; the +0.0026 OOF is not a horizon effect on
  dorcopsis' side. (zorse's own curves end at its patience-10 stop, so a later zorse peak cannot be excluded from data.)
- **Mechanism read:** consistently slower overfitting (train/val gap ~1/2-2/3 of zorse's at matching epochs on every
  fold) and later, higher peaks; the gain concentrates in the hard cohort (+0.0100 vs +0.0012 typical).
- **Next:** adapter submission chain fired at 20:38 (package / CPU parity / code refresh / push / gate / submit once).
  Pre-registered LB = 0.8794 + 0.0662 (zorse's offset) = **0.9456**; zorse x5 solo scored 0.943.

## 2026-10-06 20:50 — patience back to 10 (user: "Was it worth to raise early stopping to 20? If not go back to 10")
Answer: not worth it — identical selected checkpoint on 5/5 dorcopsis folds, +10 epochs each. desman (running, epoch 2,
`--patience 20 --resume`) switched to patience 10 via `outputs/kouprey/queue_v17.sh`: waits for the next resume.pt,
kills the python by PID, lets v16 exit (desman was its last item), relaunches the identical command with `--patience 10`
appended (argparse last-wins), appending to `outputs/kouprey/desman.log`. Default for new arms: patience 10.


## 2026-10-06 21:22 — dorcopsis follow-up submissions (user: "submit those 2 without waiting for the lb score")
Chain `outputs/smoke_runs/dorcopsis_followup_chain.sh` (log `outputs/dorcopsis_followup.log`); both notebooks built from
`notebook_dorcopsissolo`, each gated on its own Kaggle log, each submitted once and confirmed in the list.
| tag | what | cost | gate | submitted | pre-registered |
|---|---|---|---|---|---|
| [DORCOPSIS-SOLO] 56887588 | dorcopsis x5, no TTA | 30 units ~1.8 h | 5 members, 5 fp, 0 nulls | 20:54 | 0.9456 (vs zorse x5 solo 0.943) |
| [DORCOPSIS-TTA] | same weights, k-only TTA [(10,none),(6,none)] | 80 units ~4.7 h | + policy line present | 21:07 | ~0.947-0.948 |
| [DORCOPSIS-TRI] | dorcopsis .40 + phascogale .30 + wmil .30, no TTA (= ZORSE-TRI with zorse->dorcopsis) | 90 units ~5.3 h | 5 dorcopsis members, 15 fp, 0 nulls | 21:22 | 0.9475 (vs ZORSE-TRI 0.947); OOF 0.8855 vs 0.8844, 5/5 folds |
TRI was submitted BEFORE dorcopsis' own offset was measured (deliberate, user time constraint) - read it together with the solo.

## 2026-10-06 22:43 — `desman`: zorse recipe on the MRI-CORE backbone, fold 0 — 0.8393 vs zorse 0.8778 (first run)
Command: queue v16 → v17 (`--backbone mricore:cache/external/mri_core/mricore_vitb16_timm.pt --unfreeze-last 9 --lr-encoder 8e-6
--epochs 60 --resume --folds 0`, patience 20 → 10 at epoch 3 via resume). Seed 2026, labels report_labels_v2, 24-slice 336 px cache.
- Best **0.8393 @ep17** (train 0.9556, gap 0.1162); hard 0.6664 / typical 0.8535.
  zorse f0: 0.8778 @ep15 (train 0.9283), hard 0.7354 / typical 0.8897. Δ −0.0385 overall.
- Curve: level with zorse to epoch 3 (0.7771 vs 0.7775), then falls behind from epoch 4; train AUC matched or exceeded zorse's at
  every epoch while val plateaued ~0.838 from epoch 13 — fits the training studies as well, transfers worse. Last val 0.8323 @ep27.
- 322 s/epoch; 15-23.5 GB GPU; 1 skipped step at epoch 1/3 (zorse also skips 1 at epoch 1); no NaN/OOM.
- Checks cleared: backbone loaded (63.79M trainable / 22.30M frozen); input normalisation = ImageNet on [0,1], MRI-CORE's own
  fine-tune convention (`src/dualstage/mricore_encoder.py`). NOT yet checked: encoder lr (8e-6 was tuned for DINOv2; parked
  `ocelot` = same at 2e-5), gradient flow per block, layer-wise lr decay. Plumbing measurement, not a verdict on the backbone.

## 2026-10-06 23:40 — queue v18: ideas from the d4-blend analysis (`docs/analysis_d4_blend.md`) + DINOv3 / CoAtNet backbones
User: "take the next step from the analysis and queue some stuff ... newer families of models and backbones and other
tricks ... a dorcopsis with the jitter regularization compared on fold0 with dorcopsis and zorse" + "We should also try
dinov3 b with dorcopsis as well". All fold 0, seed 2026, report_labels_v2, patience 10, collapse watchdog, smoke-gated.
| arm | what (diff vs control) | control(s) | why |
|---|---|---|---|
| `huemul` | dorcopsis + `--slice-aug-from-epoch 1 --slice-jitter 3` | dorcopsis f0 0.8791, zorse f0 0.8778, kaluta (zorse+jitter) f0 0.8791 | user; jitter flattened zorse's plateau |
| `shapo` | dorcopsis recipe on **DINOv3-B** (`vit_base_patch16_dinov3.lvd1689m`) at `--encoder-img 384` | dorcopsis f0 0.8791 | user; new backbone under the adapters |
| `shou` | zorse recipe on DINOv3-B @384 | zorse f0 0.8778 | isolates the backbone without adapters. Retests v3-dinobase-frozen6 (CLS family, -0.021 vs DINOv2-B at 336 px / 441 tokens) with the untested **token-pitch** fix: 384 px -> 24x24 = the same grid and tissue per token as DINOv2-14 @336 |
| `dama` | zorse readout (anchored queries, EMA) on **CoAtNet-RMLP-2 @384, in12k** (`cnn:...@16`, 24x24 stride-16 tokens), full FT @3e-5 (their recipe), `--grad-ckpt` | zorse f0 0.8778; grison (CoAtNet-1 @336, window-MIL) 0.8617 | the family that carries the public 0.943 stack (single model 0.924 public) |
| `mara` | dorcopsis with `--xv-lq-join reweight` = per-finding triplet attention (beta-init-0 bias from the anchored token scores) | dorcopsis f0 0.8791 | our analogue of Raptor's per-finding attention ("matters more than anything else" per its author) |
Eval-only, before the arms: `scripts/view_probe.py` on zorse f0 and dorcopsis f0 through the DEPLOY path (k6 must reproduce
preds_val.csv): k=6/10/16/22 (dense) and reversed-triplet TTA (`infer_v2.reverse_triplet`, geometry-safe), all combos.

Code changes (all default-off / byte-identical for existing models unless noted):
- `v2model.StudyNetV2(encoder_img=)` + `--encoder-img`: bilinear resize right before the encoder; hand-rolled block loop now
  supports timm Eva (DINOv3: `_pos_embed` -> (tokens, rope), `blk(t, rope=)`), verified bit-exact vs `forward_features`
  (max diff 0.0, DINOv3 @384 and DINOv2 @336). Carried in best.pt / config / manifest; `build_member` reads it.
- `CnnPatchEncoder.set_grad_checkpointing`; `--grad-ckpt` now honoured outside the LoRA path (it was silently ignored).
- `infer_v2.reverse_triplet` (geometry-safe view; refusals for anchored arms now exempt geometry-safe transforms).
- **Time optimisation, default ON**: `kaggle_v2.predict_systems(devices=None)` deals members round-robin over every visible
  CUDA device and runs them in concurrent threads (Kaggle T4 x2); logs the device count. Parity script
  `scripts/multidevice_parity.py` (cuda:0 vs cuda:0+cpu on the 3 sample studies) runs in the queue. NOT yet in the Kaggle
  code dataset (rsna-knee-code) -- needs a refresh + dry run before the next submission.
- Zorse view probe regression check: k6 reproduced the recorded fold-0 score exactly (0.8778).

## 2026-10-06 23:19 — LB: [DORCOPSIS-SOLO] 56887588 = 0.943 (zorse x5 solo 0.943)
- Pre-registered 0.9456 (OOF 0.8794 + zorse offset 0.0662); actual **0.943**. **Measured dorcopsis offset +0.0636**
  (zorse +0.0662, family range +0.0626...+0.0806). The +0.0026 OOF gain over zorse did not reach the LB: the offset fell by
  the same 0.0026, the lockstep seen across 56351610 -> 56410381 -> 56443375 (local +0.0045, LB +0.000).
- Re-predictions with the measured offset: [DORCOPSIS-TTA] ~0.943 + ~0.002 = ~0.945; [DORCOPSIS-TRI]
  0.8855 + (0.4*0.0636 + 0.3*0.0711 + 0.3*0.0763) - 0.0087 = **0.9465** (pre-registered 0.9475 with the assumed offset).
- Plain reading: adapters are a real local gain (5/5 folds, p~0.03) that the radiologist-read LB cannot see at 0.001
  resolution. Not a reason to drop the architecture (user's direction); the LB test that can resolve it is the blend.

## 2026-10-07 03:21 — `huemul` (dorcopsis + slice jitter ±3), fold 0: 0.8816 @ep24 vs dorcopsis 0.8791
Command: queue v18 -> v20, `$BASE $V2B $FT $FL1 --xv-lq-join add --epochs 60 --patience 10 --resume --folds 0 --slice-aug-from-epoch 1
--slice-jitter 3` (= dorcopsis fold-0 command + the jitter flags; patience 10 vs dorcopsis' 20, shown not to matter).
- Best **0.8816 @ep24** (train 0.9318, gap 0.0503); hard 0.7407 / typical 0.8942.
  dorcopsis f0: 0.8791 @ep18 (hard 0.7351 / typical 0.8909). Δ +0.0025 overall, +0.0056 hard.
  zorse f0 0.8778 (+0.0038); kaluta = zorse + jitter f0 0.8791 (+0.0025).
- Curve: lagged dorcopsis by ~0.005 at ep5-6 (harder train signal: train 0.855 vs 0.867), level by ep9, ahead at every epoch from ep12
  (+0.0009 ... +0.0049 at ep22); val flat 0.880-0.882 over ep16-24 while dorcopsis peaked at ep18 and declined. Same "flatter plateau"
  signature jitter gave zorse (kaluta), now on top of the adapters.
- Reading: one fold, one seed. +0.0025 is above the ~0.002 same-recipe noise and below the +0.004 ladder bar. Promotion is the user's call.

## 2026-10-07 03:24 — LB: [DORCOPSIS-TTA] 56887884 = 0.944 (solo 0.943)
k-only TTA [(10,none),(6,none)], same weights. +0.001 LB over the solo; implied offset vs no-TTA OOF +0.0646. Fold-0 view probe had k10
at +0.0015 over k6 locally, so ~2/3 of the local view gain shows at LB resolution (one 0.001 step; not separable from noise).

## 2026-10-07 04:13 — LB: [DORCOPSIS-TRI] 56888158 = 0.947 (ties ZORSE-TRI 56488108)
- dorcopsis .40 + phascogale .30 + wmil .30, no TTA. Blend OOF 0.8855 (+0.0011 over ZORSE-TRI, 5/5 folds). Pre-registered 0.9475
  (assumed zorse offset), re-predicted 0.9465 after the solo measured dorcopsis at +0.0636. Actual **0.947**.
- Size-corrected rule check: weighted member offsets 0.0697 -> implied 3-system bias **+0.0082** (earlier 3-system points
  +0.0092, +0.0081). The rule keeps holding to ~0.001.
- Day summary (all three dorcopsis submissions): solo 0.943 (= zorse solo), +TTA 0.944, TRI 0.947 (= best). The adapters' local
  gain (+0.0026 solo OOF, +0.0011 blend OOF) does not show on the LB; nothing lost either.

## 2026-10-07 06:07 — `shapo` (dorcopsis recipe on DINOv3-B @384), fold 0: 0.8678 @ep14 vs dorcopsis 0.8791
- Best **0.8678 @ep14** (train 0.9494, gap 0.0816); hard 0.7187 / typical 0.8809
  (dorcopsis f0 0.7351 / 0.8909). Δ −0.0113 overall, −0.0164 hard. 426 s/epoch (~20% slower), 21.8-23.8 GB (29 GB peak at start).
- Curve: train identical to dorcopsis for 3 epochs, then fitting faster every epoch (0.885 vs 0.867 @ep6, 0.949 vs 0.899 @ep14); val
  0.005-0.019 behind throughout; peak @ep14 then steady decline to 0.858 while train reached 0.983. Same signature as the 336 px DINOv3
  run (v3-dinobase-frozen6: "same fit, worse transfer"), at half its deficit (-0.0113 vs -0.021 vs its control).
- Checks cleared: bit-exact Eva block loop vs forward_features; smoke passed; adapters attached (36 layers, 3.373M); no NaN/OOM.
- Reading: the token-pitch hypothesis explains about half the old gap; the remainder looks like overfitting / forgetting of the
  pretrained features under 9 unfrozen blocks at 8e-6. Next formulations: unfreeze-last 6 or lr-encoder 4e-6 (DINOv3 at 384), or
  DINOv3 frozen + adapters only. shou (zorse recipe, no adapters) running next isolates the backbone.

## 2026-10-07 08:48 — `shou` (zorse recipe on DINOv3-B @384, no adapters), fold 0: 0.8564 @ep19 vs zorse 0.8778
- Best **0.8564 @ep19** (train 0.9605, gap 0.1041); hard 0.7104 / typical 0.8689
  vs zorse f0 0.8778 (hard 0.7354 / typical 0.8897). Δ −0.0214. 345 s/epoch, 25-31 GB (allocator cache).
- Level with zorse for 2 epochs, behind from ep3 (~0.02-0.025 throughout), train matched then ahead; peak ep19, slow decline.
- **2x2 read (fold 0, one seed each):** DINOv2 -> DINOv3 costs −0.0214 without adapters (shou vs zorse) and −0.0113 with them
  (shapo vs dorcopsis). The old 336 px CLS-family run cost −0.021, so **token pitch (384 px) explains none of the gap on its own**;
  the grouped adapters halve it, consistent with them limiting how far the shared weights drift from pretraining.
- Next DINOv3 formulation (not queued; user's call): adapters + `--unfreeze-last 6` or `--lr-encoder 4e-6`, or frozen encoder +
  adapters only. First runs = measurements, not verdicts.

## 2026-10-07 12:21 — `mara` (dorcopsis, `--xv-lq-join reweight`), fold 0: 0.8715 @ep25 vs dorcopsis 0.8791
- Best **0.8715 @ep25** (train 0.9517); hard 0.7275 / typical 0.8823. Δ −0.0076 vs dorcopsis.
- Identical to dorcopsis for 2 epochs (beta init 0), behind from ep3 (−0.012 @ep4), then a steady −0.005..−0.009 at matching epochs;
  later peak (ep25 vs 18). One skipped step at ep33.
- Confound to name: reweight REPLACES the additive anchored-query join (dorcopsis uses `add`), so this arm swaps two things - it adds
  per-finding triplet attention AND drops the query-logit term. The cleaner test is add + per-finding attention together (needs a
  join that keeps both; not implemented). First run = measurement, not a verdict.
- dama (next) halted at its v20 smoke on a second `encoder.blocks` lookup (train_v2_folds xv grad-norm diagnostic); fixed, resumed.

## 2026-10-07 12:39 — dama unblocked (queue v20 HALT -> fixed -> resumed, 3 fixes)
1. `train_v2_folds.py` xv grad-norm diagnostic read `model.encoder.blocks` -> cnn: encoders count the whole trainable encoder.
2. Eval OOM (fp32, all triplets, CoAtNet-2 @384 next to optimizer + EMA): `StudyNetV2._encode` now encodes cnn: inputs in
   24-image chunks under no-grad (verified chunked == single pass, max diff 0.0, for CoAtNet / DINOv2 / DINOv3); `predict`
   halves a batch on OOM and retries outside the except block (the live exception pinned the failed batch's tensors).
   New `--eval-batch` flag (default = --batch). All three change memory only.
3. Smoke try 4 OK: epoch-1 val 0.5453 / train 0.5931 on 5% data (smoke, not a score), 3 skipped steps (non-finite grad
   norm, fp16 autocast) -- watch in the full run. dama started 12:39.
- 2026-10-07 13:22 dama HALT (v20): OOM in backward at epoch 5 (21.4 GiB allocated, 8.25 GiB reserved-unallocated = fragmentation,
  card at 31.35 GiB). Fix: `train_v2_folds.py` now defaults `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (allocator layout
  only; an explicit env value wins). Resumed 13:25 from resume.pt at epoch 4 (best 0.8179 @ep4, EMA step 3518); no epochs lost.

## 2026-10-07 17:39 — `dama` (zorse readout on CoAtNet-RMLP-2 @384 in12k), fold 0: 0.8778 @ep18 = zorse 0.8778
- Best **0.8778 @ep18** (train 0.9429, gap 0.0651); hard 0.7405 / typical 0.8882
  vs zorse f0 0.8778 @ep15 (hard 0.7354 / typical 0.8897). Δ ±0.0000 overall, +0.0051 hard.
- Curve: −0.02 at ep1, ahead at ep3-4, level ep5-18 (within ±0.003 at matching epochs), flatter after its peak than zorse
  (0.8766-0.8778 over ep16-19 while zorse fell to 0.8743). 655 s/epoch, 29-31 GB with expandable_segments; 5 skipped steps at ep1,
  0-1 after.
- Reading: CoAtNet-2 (the backbone carrying the public 0.943 stack) matches the DINOv2-B recipe on fold 0 within noise - the first
  non-DINOv2 encoder to do so here, after DINOv3 (−0.021 / −0.011 with adapters), MRI-CORE (−0.039) and CoAtNet-1 @336 under wmil.
  Parity, not a gain. Its LB value is unknown: a new family's local->LB offset must be measured solo before any blend weight
  (rule after antechblend). Natural follow-ups (not queued; user's call): dama + grouped adapters (dorcopsis on CoAtNet), dama x5.

## 2026-10-07 18:27 — dense-eval view probe, dorcopsis, ALL 5 folds (`scripts/view_probe.py`, deploy path, k6 reproduces every fold to 3e-8)
Per-fold macro AUC deltas vs each fold's own k6 (the selection view); mean of per-fold AUCs (not pooled OOF):
| views | units/member | mean Δ | per fold (f0..f4) |
|---|---|---|---|
| k10 | 10 | +0.0020 | +0.0015 +0.0031 +0.0032 +0.0007 +0.0018 |
| k16 | 16 | +0.0022 | +0.0016 +0.0033 +0.0026 +0.0015 +0.0019 |
| k22 | 22 | +0.0022 | +0.0016 +0.0033 +0.0029 +0.0014 +0.0017 |
| **k6+k10 (shipped TTA, LB 0.944)** | 16 | **+0.0023** | +0.0019 +0.0030 +0.0031 +0.0012 +0.0022 |
| k6+k22 | 28 | +0.0024 | +0.0020 +0.0032 +0.0029 +0.0016 +0.0022 |
| k10+k16 / k6+k10+k16 | 26 / 32 | +0.0026 | +0.0020 +0.0038 +0.0033 +0.0015 +0.0023 / +0.0022 +0.0035 +0.0033 +0.0015 +0.0024 |
Reading: 5/5 folds positive for every multi-view policy; the k6->k10 step carries ~85% of the effect. The best dense policy
adds +0.0003 over the shipped k6+k10 at 1.6-2x the inference cost - below LB resolution, so no dense-TTA submission is
warranted for dorcopsis (decision held for the user; this supersedes the fold-0-only reading). On zorse fold 0 the dense gain
was larger (k22 +0.0022 vs k10 +0.0012) - densification is model-dependent; probe each family before shipping.
- 2026-10-07 22:02 `huemul-f1` (fold 1): BEST **0.8686 @ep26** (train 0.9385; hard 0.6716 / typical 0.8886) vs dorcopsis f1 0.8684 @ep23
  (+0.0002), zorse f1 0.8652. Same signature as fold 0: lags to ~ep20, passes dorcopsis after its peak, smaller train/val gap
  throughout (0.070 vs 0.076 at the bests). Running tally vs dorcopsis: f0 +0.0025, f1 +0.0002. Folds 2-4 + merge in queue v21.
- 2026-10-08 01:53 `huemul-f2` (fold 2): BEST **0.8945 @ep27** (train 0.9362; hard 0.7253 / typical 0.9073) vs dorcopsis f2 0.8921 @ep22
  (+0.0024), zorse f2 0.8908. Ahead of dorcopsis at matching epochs from ep11; after dorcopsis' peak it held ~0.892 while dorcopsis
  fell to 0.876 (ep37). Running tally vs dorcopsis: f0 +0.0025, f1 +0.0002, f2 +0.0024 (3/3 positive, each within seed noise).
- 2026-10-08 04:44 `huemul-f3` (fold 3): BEST **0.8804 @ep18** (train 0.9177; hard 0.7254 / typical 0.8947) vs dorcopsis f3 0.8798 @ep18
  (+0.0006), zorse f3 0.8759. Same peak epoch as dorcopsis; afterwards held 0.878-0.880 while dorcopsis fell to 0.874 (ep28).
  Tally vs dorcopsis: f0 +0.0025, f1 +0.0002, f2 +0.0024, f3 +0.0006 (4/4 non-negative, each within seed noise; mean +0.0014).
- 2026-10-08 08:10 `huemul-f4` (fold 4): BEST **0.8836 @ep24** (train 0.9248; hard 0.7440 / typical 0.8962) vs dorcopsis f4 0.8793 @ep25 (+0.0043),
  zorse f4 0.8764. Held 0.882-0.884 over ep23-30 while dorcopsis fell to 0.871 by ep33.
- **2026-10-08 08:10 `huemul-cv5` MERGED** (queue v21; seed 2026, labels report_labels_v2, frozen report-hash folds):
  CV **0.8817 ± 0.0083**, OOF(rank) **0.8814**, hard **0.7199**, typical **0.8958**.
  vs `dorcopsis-cv5` (0.8797 ± 0.0075 / 0.8794 / 0.7272 / 0.8926): +0.0020 CV, +0.0020 OOF, **−0.0073 hard**, +0.0032 typical;
  per-fold +0.0025/+0.0002/+0.0024/+0.0006/+0.0043 (5/5 ≥ 0). Paired t=2.73 df4; Nadeau–Bengio t≈1.82 (p≈0.14): NOT significant.
  Reading: jitter is a consistent but small typical-cohort gain that costs the hard cohort; the regulariser's visible effect
  (later, flatter peak, smaller gap) reproduced on all 5 folds. vs zorse-cv5 OOF 0.8768: +0.0046.
  Promotion chain (user standing approval) started at merge: solo → k-only TTA → TRI (0.4 huemul + 0.3 phascogale + 0.3 wmil),
  offset ref = dorcopsis' measured +0.0636 → pre-registered solo LB ≈ 0.8814 + 0.0636 = 0.9450.
- 2026-10-08 08:55 **`taruca` queued** (queue v23, after dama-f1): exact zorse fold-0 recipe (DINOv2-B, unfreeze 9 @8e-6, anchored
  queries, EMA 0.999, seed 2026, patience 10) with `--train-label-table cache/labels_jev_hybrid/report_labels_jev_hybrid.csv`
  (riadmohamed42 JEV hybrid labels, credited by the 0.949 thread 746792; see cache/labels_jev_hybrid/README.md). USER: "if there
  are new labels we should use them ... run a zorse on them one fold to compare with the other zorse one fold". Control: zorse-f0
  0.8778. CAVEAT: the local holdout is scored on v2 + gold, so a label change toward a different target is biased AGAINST taruca
  locally (oribi/qwen precedent); the LB is the arbiter. Queue v22 stopped by PID (dama-f1 kept running); v23 resumes dama-f2..f4.
- 2026-10-08 09:09 **labels pair chain armed** (`outputs/smoke_runs/labels_pair_submit_chain.sh`, log `outputs/labels_pair_submit.log`;
  USER 09:05 "Yes we should have zorse f0 old vs zorse f0 new labels"): on "done taruca" -> package taruca f0 + CPU deploy parity ->
  `rsna-knee-taruca-weights` -> two 1-member no-TTA notebooks (6 units each): [ZORSE-F0-V2] = existing zorse weights with
  only_folds=[0] (holdout 0.8778, pre-registered LB ~0.933 at the +0.055 single-fold offset) and [TARUCA-F0-JEV]. Gate: package
  found, fold-0 fingerprint only, 0 nulls, no traceback; submit ONCE each. Decision rule (pre-registered): taruca >= control +0.003
  on LB = the JEV labels transfer; within +-0.002 = inconclusive at LB resolution.
- 2026-10-08 11:14 **LB [HUEMUL-SOLO] 56938888 = 0.944** (pre-registered 0.9450). vs dorcopsis ×5 solo 0.943: +0.001 from +0.0020 OOF.
  Measured offset **+0.0626** (dorcopsis +0.0636, zorse +0.0662): the adapter+jitter line keeps trading a little offset for each
  local gain, ~50% transfer here. TTA (56939004) and TRI (56939552) still scoring.
- 2026-10-08 12:12 **`gelada` started** (queue v24; USER 12:05 "I want this asap" = our labels + JEV): exact zorse fold-0 recipe with
  `--train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv` = per-cell mean of v2 and JEV (gold-58 0.899 as
  scores, vs v2 0.870, JEV 0.904; optimistic as JEV was tuned on gold). Runs BEFORE taruca (JEV only). dama-f1 paused by PID after
  its epoch-23 resume.pt (best 0.8683 @21, +0.0031 over zorse f1 0.8652; --resume restores best/patience), resumes after taruca.
  Submit chain rebuilt: [ZORSE-F0-V2] + [GELADA-F0-MIX] today (slots 4-5), [TARUCA-F0-JEV] next UTC day.
- 2026-10-08 12:47 [ZORSE-F0-V2] control pushed NOW (user 12:45) instead of waiting for gelada; kernel rsna-knee-zorsef0v2 v1, submits once its log passes the gate. The labels chain skips it when it finds the tag listed.
- 2026-10-08 13:2x **LB [HUEMUL-TTA] 56939004 = 0.945** (+0.001 over its solo 0.944; pre-registered 0.9460). k-only TTA again worth +0.001 (dorcopsis 0.943 -> 0.944). TRI 56939552 still pending.
- 2026-10-08 13:4x **LB [HUEMUL-TRI] 56939552 = 0.947** — ties the best (ZORSE-TRI / DORCOPSIS-TRI). The 0.40 member's solo LB went 0.943 -> 0.943 -> 0.944 and the TRI stayed 0.947 throughout: below LB resolution.
- 2026-10-08 14:0x **LB [ZORSE-F0-V2] 56947957 = 0.938** (control of the labels test; pre-registered 0.933). Single-fold offset +0.0602 (holdout 0.8778). Bar for gelada/taruca: >= 0.941 = labels transfer, 0.936-0.940 = inconclusive.
- 2026-10-08 14:16 **`gelada` (fold 0) done**: BEST **0.8796 @ep16** (train 0.9370; hard 0.7427 / typical 0.8914), stopped ep26, last 0.8683.
  vs zorse f0 0.8778 @ep15 (hard 0.7354 / typical 0.8897): **+0.0018 on a holdout scored on v2 + gold** (the target it moved
  away from), +0.0073 hard. Single fold, inside seed noise. Submitted [GELADA-F0-MIX] 14:23 (today's 5th slot) vs control 0.938.
  taruca (JEV only) started 14:16.
- 2026-10-08 14:5x **Re-grading fold 0 against each label set** (user: "the comparison is not 1:1?"). All arms' holdout + checkpoint
  selection use v2 + gold. Same preds_val, different truth (gold rows always gold, >0.5 binarised):
  zorse f0 / gelada f0 = v2 0.8778 / 0.8796; JEV 0.8827 / 0.8878; mix 0.8819 / 0.8838; gold-only (11 studies) 0.9107 / 0.9301.
  gelada leads under every yardstick; the gap widens toward JEV (+0.0018 -> +0.0051). Checkpoint still chosen on v2 for both.
- 2026-10-08 15:3x **LB [GELADA-F0-MIX] 56951235 = 0.940** vs control [ZORSE-F0-V2] 0.938: +0.002 = top edge of the pre-registered inconclusive band (+-0.002); +0.003 needed to call it. Offset +0.0604 vs +0.0602 (unchanged). Direction agrees with every local yardstick (v2 +0.0018, JEV +0.0051, gold-11 +0.019). taruca (JEV only) submits after the UTC reset.
- 2026-10-08 15:45 **`indri` PROMOTION queued** (queue v25; USER 15:4x after gelada LB 0.940 vs control 0.938: "train huemul 5 folds
  on labels mix and submit all 3 variants"): EXACT huemul recipe + `--train-label-table cache/labels_v2jev_mean` (v2/JEV per-cell
  mean), folds 0-4 -> indri-cv5, ~18 h on one GPU (merge ~10:30 Oct 9). Promotion chain armed (offset ref = huemul's measured
  +0.0626): solo -> k-only TTA -> TRI (0.4 indri + 0.3 phascogale + 0.3 wmil). Control for the local read: huemul-cv5 (OOF 0.8814);
  local holdouts stay on v2 + gold (biased against indri; re-grade on JEV/gold too). Queue v24 killed by PID; taruca keeps running
  under v25's watchdog; dama-f1..f4 + merge moved after indri.
- 2026-10-08 15:5x USER: indri (mix labels x5) keeps running; when [TARUCA-F0-JEV] scores (~04:00 Oct 9) the USER decides whether to interrupt indri for a JEV-only x5 -- do NOT interrupt on my own.
- 2026-10-08 16:43 **`taruca` (fold 0, JEV-only labels) done**: BEST **0.8733 @ep21** on v2+gold (hard 0.7394 / typical 0.8840),
  stopped ep31. Re-grade of the three fold-0 arms (zorse / gelada / taruca): v2+gold 0.8778 / 0.8796 / 0.8733; JEV+gold
  0.8827 / 0.8878 / 0.8847; mix+gold 0.8819 / 0.8838 / 0.8771; gold-11 0.9107 / 0.9301 / 0.9035. gelada (mix) is best under
  every yardstick, even JEV's own; taruca beats zorse only on JEV grading. [TARUCA-F0-JEV] submits after the UTC reset.
- 2026-10-08 18:40 **FULL STOP (user: "stop for now, we'll continue later")**. Killed by PID: queue v25, labels chain (incl. its
  midnight sleep), indri + dama + kaluta promotion chains, indri trainer; status cron deleted. GPU idle. State to resume:
  * indri fold 0 at epoch 19 (best 0.8824 @19 so far vs huemul f0 0.8816), resume.pt 18:40 -> rerun queue with --resume.
  * dama-f1 paused at ep23 (best 0.8683 @21), resume.pt intact.
  * [TARUCA-F0-JEV] kernel rsna-knee-tarucaf0jev v1 passed the gate but is NOT submitted (daily limit) -> submit it on resume.
  * Restart order on "continue": taruca submit -> queue (indri f0..f4 resume, merge) + indri promotion chain -> dama f1..f4 + chain.
- 2026-10-08 23:21 **RESUMED** (user "continue"): queue v26 (indri f0 --resume from ep19 best 0.8824 -> f1..f4 -> merge -> dama f1 resume..f4 -> merge); indri + dama promotion chains re-armed; taruca_submit_after_reset.sh submits [TARUCA-F0-JEV] at 00:05 UTC; 10-min status cron e74b725b. Kaluta chain left stopped.
- 2026-10-09 00:43 `indri` (fold 0, huemul recipe + v2/JEV mean labels) done: BEST **0.8827 @ep22** (train 0.9371; hard 0.7536 / typical 0.8944) vs huemul f0 0.8816 @ep24 (+0.0011; hard 0.7407 -> 0.7536). Scored on v2+gold. indri-f1 started 00:43.
- 2026-10-09 03:32 [TARUCA-F0-JEV] SUBMITTED (kernel tarucaf0jev v2, gate OK, confirmed in the submissions list). LB pending; decision on interrupting indri is the user's.
- 2026-10-09 04:2x **LB [TARUCA-F0-JEV] 56981263 = 0.934**. Labels test on one fold, one recipe: v2 0.938 / v2+JEV mean 0.940 / JEV only 0.934. JEV-only loses (−0.004 vs control); the MIX is best locally (every yardstick) and on the LB. indri (mix labels x5) is the right promotion; recommendation: do not interrupt it (user decides).
- 2026-10-09 04:47 `indri-f1` done: BEST **0.8720 @ep31** (train 0.9655; hard 0.6959 / typical 0.8892) vs huemul f1 0.8686 @ep26 (+0.0034). Tally vs huemul: f0 +0.0011, f1 +0.0034. indri-f2 started 04:47.
- 2026-10-09 08:18 `indri-f2` done: BEST **0.8948 @ep24** (train 0.9358; hard 0.7287 / typical 0.9075) vs huemul f2 0.8945 @ep27 (+0.0003). Tally vs huemul: f0 +0.0011, f1 +0.0034, f2 +0.0003 (3/3 >= 0, each inside noise). indri-f3 started 08:18.
- 2026-10-09 10:05 **FULL STOP (user: "stop everything, we'll continue later")**. Killed by PID: queue v26, indri + dama promotion
  chains, indri-f3 trainer, an orphan chain sleep; status cron e74b725b deleted. GPU idle. State to resume:
  * indri f0 0.8827, f1 0.8720, f2 0.8948 DONE; indri-f3 at epoch 17 (best 0.8746 @17), resume.pt 10:01 -> --resume.
  * then indri-f4, merge indri-cv5, promotion chain (solo -> TTA -> TRI); then dama-f1 resume (ep23) .. f4 + chain.
  * Labels test complete: v2 0.938 / mix 0.940 / JEV 0.934 (fold 0 each). Open user question: keep indri on mix (recommended).
- 2026-10-09 23:35 **RESUMED** (user "continue"): queue v27 (indri-f3 --resume from ep17 -> f4 -> merge -> dama f1..f4 -> merge); indri + dama promotion chains re-armed; status loop restarted.
- 2026-10-10 00:5x USER: "keep on mixed for now" -> indri continues on the v2/JEV mean labels; open question closed.
- 2026-10-10 01:20 `indri-f3` done: BEST **0.8783 @ep24** (train 0.9291; hard 0.7304 / typical 0.8917) vs huemul f3 0.8804 @ep18 (−0.0021). Tally vs huemul: f0 +0.0011, f1 +0.0034, f2 +0.0003, f3 −0.0021. indri-f4 started 01:20.
- 2026-10-10 04:51 `indri-f4` done: BEST **0.8841 @ep25** vs huemul f4 0.8836 (+0.0005).
- **2026-10-10 04:51 `indri-cv5` MERGED** (queue v27; huemul recipe, seed 2026, frozen report-hash folds, TRAIN labels = v2/JEV per-cell
  mean, holdout scored on v2 + gold): CV **0.8824 ± 0.0075**, OOF(rank) **0.8820**, hard **0.7291**, typical **0.8956**.
  vs huemul-cv5 (0.8817 ± 0.0083 / 0.8814 / 0.7199 / 0.8958): +0.0007 CV, +0.0006 OOF, +0.0092 hard, −0.0002 typical;
  per fold +0.0011/+0.0034/+0.0003/−0.0021/+0.0005 (4/5); paired t 0.72, Nadeau-Bengio t 0.48 -> NOT significant on the v2 yardstick.
  Same OOFs re-graded: JEV+gold 0.8880 vs 0.8843 (+0.0037), mix+gold 0.8850 vs 0.8840 (+0.0010), gold-58 only 0.8947 vs 0.8957 (−0.0010, n=58).
  Reading: on our own (v2) labels the mix is a wash locally, with a real hard-cohort gain; the evidence for it is the fold-0 LB pair
  (mix 0.940 vs v2 0.938). The LB of indri ×5 is the test. Promotion chain fired at merge: solo pre-registered ~0.8820 + 0.0626 = 0.9446.
- 2026-10-10 06:17 `dama-f1` done (queue v27, resumed from the ep23 pause via --resume): BEST **0.8683 @ep21** (hard 0.6874, typical 0.8874),
  stopped ep31, vs zorse f1 0.8652 @18 (+0.0031). dama so far: f0 0.8778 (= zorse 0.8778), f1 +0.0031. dama-f2 started 06:17.
- 2026-10-10 ~06:50 LB: **[INDRI-SOLO] 57027942 = 0.945** (indri ×5, no TTA). vs huemul ×5 solo 0.944 (same recipe, v2 labels): **+0.001**.
  Pre-registered 0.9446 (OOF 0.8820 + huemul offset 0.0626). Measured offset **+0.0630** (huemul +0.0626) -> the mix labels did not change
  the offset; the +0.0006 local edge plus +0.0004 offset gave +0.001 on the LB, the same as the fold-0 labels pair (mix 0.940 vs v2 0.938 = +0.002).
  TTA 57028216 and TRI 57028319 still pending.
- 2026-10-10 ~09:10 LB: **[INDRI-TTA] 57028216 = 0.946** (indri ×5, k-only TTA, 80 units). vs indri solo 0.945 (+0.001, same TTA step as
  huemul/dorcopsis) and vs huemul + TTA 0.945 (+0.001, identical policy, v2 labels). Pre-registered 0.9456. Offset vs no-TTA OOF +0.0640.
  Best non-blend LB. TRI 57028319 pending.
- 2026-10-10 ~09:20 LB: **[INDRI-TRI] 57028319 = 0.948 — NEW BEST** (was 0.947 x4). indri .40 + phascogale .30 + wmil .30, rank_scope=all,
  no TTA. Local blend OOF (per-fold rank, weighted mean, v2+gold truth): 0.8864 vs HUEMUL-TRI 0.8862 (+0.0002). Implied offset +0.0616 vs
  +0.0608. Pre-registered 0.9470. All three indri steps beat their v2-label counterparts by exactly +0.001 (solo 0.945/0.944, TTA 0.946/0.945,
  TRI 0.948/0.947) while the local deltas were +0.0006 / – / +0.0002: the mixed labels transfer to the LB slightly more than they show locally.
- 2026-10-10 10:06 **queue v28 launched** (PID 742153, `outputs/kouprey/queue_v28.sh`, log `queue_v28.log`). USER: retrain the other
  TRI members on the new labels so the ensemble benefits. Starts when queue v27 (dama-f2..f4 + merge) exits; one GPU job at a time.
  `potto` = exact phascogale recipe + `--train-label-table cache/labels_v2jev_mean` (control phascogale-cv5, OOF 0.8699, LB solo 0.941);
  `galago` = exact wmil-mlp-cv5 recipe + same table + `--resume` (control wmil-mlp-cv5, OOF 0.8617, LB solo 0.938). 5 folds each,
  merged to models/potto-cv5 and models/galago-cv5. Planned read-out: per-fold vs control, OOF, hard/typical, JEV+gold re-grade; then
  per the promotion policy potto solo, galago solo (offsets), and TRI-MIX = indri .40 + potto .30 + galago .30 vs INDRI-TRI 0.948.
- 2026-10-10 10:11 **USER RULE: train on the mix only from now on.** queue v27 (dama on v2) + v28 killed by PID (dama-f2 was in its
  patience tail, best 0.8926 @15, fold kept on disk; dama chain 13704 killed too, dama v2 will not be submitted). **queue v29**
  (PID 748459) = loris ×5 (EXACT dama recipe + mix; trainer log confirms the table: 450 cells flip at 0.5, target mean 0.3491 -> 0.3440)
  -> potto ×5 -> galago ×5. Gate set by the user: if loris beats zorse-on-mix, train indri (huemul recipe on mix) with the CoAtNet
  backbone. Fold-0 control = gelada 0.8796 @16 (zorse fold 0 on mix). Partial dama v2 record: f0 0.8778 (= zorse), f1 0.8683 (+0.0031),
  f2 0.8926 (+0.0018 vs zorse f2 0.8908).
- 2026-10-10 11:1x USER clarified: "MRI backbone" = **MRI-CORE**, not CoAtNet. Gate as stated: if loris (dama recipe on mix) beats
  zorse-on-mix (gelada f0 0.8796), train indri (huemul recipe on mix) with `--backbone mricore:cache/external/mri_core/mricore_vitb16_timm.pt`.
  Feasibility: MRI-CORE loads as a timm ViT (src/dualstage/mricore_encoder.py) with `.blocks`, which is what apply_factor_lora wraps, so
  the series adapters should attach; needs a smoke test with prod flags before queueing. Prior: desman (zorse + MRI-CORE, v2) f0 0.8393 (−0.0385).
- 2026-10-10 15:17 `loris` fold 0 done (queue v29; dama recipe = CoAtNet-RMLP-2 @384 in12k + zorse readout, EMA; MIX labels; seed 2026):
  BEST **0.8767 @ep19** (hard 0.7427, typical 0.8871), stopped ep29, train at best 0.9506.
  vs gelada (zorse fold 0 on the mix) 0.8796 @16 (hard 0.7427, typical 0.8914): **−0.0029**, hard ±0.0000, typical −0.0043.
  (v2 pair for reference: dama 0.8778 = zorse 0.8778.) User gate "loris beats zorse-on-mix -> indri with MRI-CORE": NOT met on fold 0;
  margin is inside the ~0.002-0.004 single-fold noise, so inconclusive, not a verdict on CoAtNet. loris-f1 started 15:17 (no mix
  control exists for folds 1-4; references there = dama v2 and zorse v2 same fold, label sets differ).
- 2026-10-10 ~19:30 PC RESTART killed queue v29 + the loris-f1 trainer (at epoch 22; resume.pt written 19:08). 19:59 **queue v30**
  (PID 53283) launched: loris-f1 --resume (log: "RESUMED fold 1 from epoch 22 (best 0.8690 @ep17)", EMA restored) -> loris-f2..f4 ->
  merge -> potto x5 -> galago x5, identical recipes/flags to v29. No results lost.
- 2026-10-10 20:31 **queue v31** (`outputs/kouprey/queue_v31.sh`) queued after no reply to the MRI-CORE options (1 leave / 2 add after
  loris / 3 replace loris). Default per CLAUDE.md (cover the presented directions, respect promotion priority): v30 (loris, potto,
  galago) untouched, THEN `serval` fold 0 = exact indri recipe on the mix with the MRI-CORE ViT-B/16 encoder; control indri f0 0.8827.
  User can cancel by killing the v31 PID before v30 finishes (~2 days).
- 2026-10-10 20:56 `loris-f1` done (queue v30, resumed from ep22 after the PC restart): BEST **0.8690 @ep17** (hard 0.6855, typical 0.8877),
  stopped ep27. vs dama-f1 (same recipe, v2 labels) 0.8683 @21: +0.0007 (label sets differ; no zorse-on-mix fold-1 control exists).
  loris so far: f0 0.8767 (−0.0029 vs gelada), f1 0.8690. loris-f2 started 20:56.
- 2026-10-11 00:16 **[LORIS-F0-MIX] SUBMITTED** (user: "quick submission with loris f0 ... free slots that will expire today, high prio").
  loris fold 0 only (dama recipe: CoAtNet-RMLP-2 @384 in12k + zorse readout, EMA; mix labels), no TTA. Chain
  outputs/smoke_runs/loris_f0_submit_chain.sh: package -> CPU deploy parity PASS (max |d| 0.0006, spearman 1.0, n=20; geometry
  identical) -> dataset rsna-knee-loris-weights -> kernel rsna-knee-lorisf0mix v1 COMPLETE in ~8 min -> gate OK (fold-0 fingerprint,
  0 nulls) -> submitted. Holdout 0.8767 vs gelada 0.8796 (LB 0.940). Pre-registered: at the zorse-family single-fold offset +0.060
  -> ~0.937; it is the FIRST LB read of the CoAtNet family offset.
- 2026-10-11 02:22 `loris-f2` done (queue v30): BEST **0.8906 @ep20** (hard 0.7290, typical 0.9036), stopped ep30. vs dama-f2 (same
  recipe, v2 labels) 0.8926 @15: −0.0020 (label sets differ). loris so far: f0 0.8767, f1 0.8690, f2 0.8906. loris-f3 started 02:22;
  dama v2 never reached folds 3-4, so the reference there is zorse (v2) same fold (zorse-f3 0.8759 @15).
- 2026-10-11 04:27 LB: **[LORIS-F0-MIX] 57052807 = 0.941** (loris fold 0 only, CoAtNet-RMLP-2 + zorse readout, mix labels, no TTA).
  vs the same-fold same-labels DINOv2 twin gelada 0.940: **+0.001**, although locally loris was −0.0029 (0.8767 vs 0.8796).
  Pre-registered ~0.937; beat by +0.004. **Single-fold offset +0.0643** vs gelada +0.0604 / zorse-f0 +0.0602 / bharal-f0 +0.055:
  the CoAtNet family's local->LB offset is ~+0.004 larger than DINOv2's, i.e. local CV under-ranks it. The offset is now measured, so by
  the blend rule loris is eligible for blend weight once loris ×5 merges. Took ~3.2 h from submit to score (kernel itself 8 min).
- 2026-10-11 06:56 `loris-f3` done (queue v30): BEST **0.8744 @ep16** (hard 0.7205, typical 0.8887), stopped ep26. vs zorse-f3 (DINOv2-B,
  v2 labels; encoder AND labels differ) 0.8759 @15: −0.0015. loris so far: f0 0.8767, f1 0.8690, f2 0.8906, f3 0.8744 — every fold within
  ±0.003 of its reference. loris-f4 started 06:56 (reference zorse-f4 0.8764 @17).
- 2026-10-11 10:05 USER: "Submit the loris when done all 5 folds." Launched promotion_submit_chain.sh loris (PID 690051, log
  outputs/promotion_loris.log), waiting for "merged loris-cv5" in queue_v30.log. Order per the pre-approved policy: SOLO ×5 (60 units at
  cost factor 2, ~3.5 h) -> k-only TTA (160 units ~9.4 h on one T4: the chain only submits it if the Kaggle log shows 2 GPUs) -> TRI
  (loris .40 + phascogale .30 + wmil .30, 120 units ~7.1 h). Offset ref 0.070 (= single-fold +0.0643 + the ~+0.006 single->×5 step
  seen on zorse). Cost factor 2 is the dama chain's assumption, not measured on Kaggle.
- 2026-10-11 11:40 queue v30 HALT at "merge loris-cv5": folds 3-4 record the new `mirror_swap` key (added to train_v2_folds.py by the
  other session between loris folds 2 and 3) at its default 1; folds 0-2 predate it. With mirror_p 0.0 it never executes, so the configs
  are effectively identical. FIX: scripts/wmil_merge_folds.py fills `mirror_swap: 1` (top level and inside `aug`) when absent, the same
  pattern as the existing late-added-flag defaults. Dry-run merge OK -> resume marker -> 11:42 merged.
- **2026-10-11 11:42 `loris-cv5` MERGED** (dama recipe = CoAtNet-RMLP-2 @384 in12k + zorse readout, EMA; MIX labels; seed 2026):
  CV **0.8780 ± 0.0072**, OOF(rank) **0.8777**, hard **0.7233**, typical **0.8916**; per fold 0.8767/0.8690/0.8906/0.8744/0.8795.
  vs zorse-cv5 (DINOv2-B, v2 labels; 0.8772 / 0.8768 / 0.7172 / 0.8914): +0.0008 CV, +0.0009 OOF, +0.0061 hard, 2/5 folds, NB t 0.50 = tie.
  vs indri-cv5 (huemul recipe on mix; 0.8824 / 0.8820 / 0.7291): −0.0043 OOF, 0/5 folds, NB t −5.9 (indri carries adapters + jitter).
  Re-graded OOF: JEV+gold 0.8844 (zorse 0.8807, indri 0.8880); **gold-58 only 0.9036** (zorse 0.8890, indri 0.8947) — best of the three on
  the radiologist reads, n=58 (noisy), consistent with its larger LB offset. Promotion chain fired: solo pre-registered 0.8777+0.070 ≈ 0.948.
- 2026-10-11 11:45 USER: "stop the queue after doing the submission for this ... before starting training on the GPU and wait for my
  command." Killed by PID: queue v30 (53283) and the potto fold-0 trainer (764399/764403, ~2 min in, no epoch). GPU now free.
  queue v31 (serval) HALTED as designed ("v30 exited without 'queue v30 done'") and blocks on outputs/kouprey/queue_v31.resume; queue v32
  (other session) waits on v31, so no GPU job can start. The loris promotion chain (CPU) keeps running: merge seen, 5 members packaged.
  On restart: remove the partial models/potto (v30's ABORT guard refuses an existing dir) or resume it.
- 2026-10-11 12:04 USER: "try out these as of right now on zorse and wmil ... the main goal: adding more gains from reading the input."
  Killed by PID queue v31 (82004, serval, halted) and queue v32 (265761, other session's raptor-reading queue). Removed the empty
  models/potto left by the 11:45 stop. **queue v33** (PID 785020, log outputs/kouprey/queue_v33.log, registered in monitor.py): READING
  ARMS FIRST — kulan (gelada f0 re-scored k_eval 6/10/16/22; k6 must reproduce 0.8796) -> tolai (zorse f0 + mix on the band-2-98%/32-slice
  cache) + k 10/16/30 -> saki (tolai + 140 mm crop) + k 10/16/30 -> galago f0 (wmil recipe on mix; uakari's control) -> uakari (galago +
  mirror aug p0.5, no label swap) + mirror-TTA evals -> mazama (labels_mix3) -> potto ×5 -> galago f1-f4 -> serval. Fixed v32's cache_ok,
  which called system python3 without numpy (would have halted forever). Both band0298 caches verified complete (4407/4407).
- 2026-10-11 12:14 loris SOLO NOT submitted: promotion_submit_chain.sh's wait loop (`status | grep -qvE "RUNNING|QUEUED"`) read a Kaggle
  API ConnectionError as "kernel finished", fetched no log, failed the gate, and moved on to push TTA (rsna-knee-loristta v1). The solo
  kernel was still RUNNING. Old chain (690051) killed; **outputs/smoke_runs/loris_submit_fix.sh** (same gate/submit code) now waits for an
  explicit COMPLETE/ERROR/CANCEL, retries the log fetch, and does not re-push kernels already pushed (solo v1, tta v1). Same latent bug in
  promotion_submit_chain.sh for future chains.
- 2026-10-11 12:15 `kulan` done (EVAL ONLY, queue v33): gelada fold-0 best.pt (zorse recipe on mix) re-scored with the trainer's own
  --eval-ckpt path at k_eval 6 / 10 / 16 / 22 = **0.8796 (parity, = gelada) / 0.8808 / 0.8826 / 0.8828** on 881 studies.
  More eval windows on the SAME model: +0.0012 / +0.0030 / +0.0032; saturates by k16 (+0.0002 for k16->k22). One fold; below the
  +0.004 ladder bar; same mechanism as the k-only TTA that gave +0.001 on the LB. Cost: k16 = 2.7x the k6 inference units.
- 2026-10-11 13:56 loris SOLO still NOT submitted — a second, real defect: dataset dragoshh1984/rsna-knee-loris-weights still held the
  FOLD-0-ONLY package from the 00:05 LORIS-F0 submission. promotion_submit_chain.sh runs `kaggle datasets create`, a silent no-op when
  the dataset exists, then reads status "ready" off the OLD version. The v2 kernel log: "loris: 1 member(s) ... CV 0.8767"; the gate
  (5 members / 5 fingerprints) correctly refused. Fixed: `datasets version` with the 5-member package (verified: 5 x 294 MB + manifest).
  Re-push blocked by Kaggle's "Maximum batch GPU session count of 2" (stuck solo v1 + stale tta v1 queued); outputs/smoke_runs/loris_repush.sh
  retries every 2 min, then execs loris_submit_fix.sh. LESSON: chains must `datasets version` when the dataset exists.
- 2026-10-11 14:20 **[LORIS-SOLO] 57072226 SUBMITTED** (loris ×5, no TTA; kernel rsna-knee-lorissolo v3 on the re-versioned 5-fold dataset;
  gate: 5 members, 5 fingerprints, 0 nulls). **[LORIS-TTA] 57072258 SUBMITTED** 11:20 UTC (k-only TTA [(10,none),(6,none)], loristta v2;
  Kaggle gave 2 GPUs). Pre-registered solo ~0.948 (OOF 0.8777 + 0.070). TRI (loris .40 + phascogale .30 + wmil .30) next in the chain.
- 2026-10-11 14:27 **[LORIS-TRI] 57072366 SUBMITTED** (loris ×5 .40 + phascogale ×5 .30 + wmil ×5 .30, no TTA). 3 loris submissions now pending (solo 57072226, TTA 57072258, TRI 57072366).
- 2026-10-11 14:41 `tolai` done (queue v33; gelada recipe = zorse f0 + mix labels, on the WIDE+DENSE cache band 0.02-0.98 / 32 sl/series,
  k_train 4, k_eval 6): BEST **0.8704 @ep20** (train 0.9208), last ep30 0.8603, hard 0.7379, typical 0.8809.
  vs gelada 0.8796 @16 (train 0.9370, hard 0.7427, typical 0.8914): **−0.0092**, hard −0.0048, typical −0.0105.
  Curve: slower train fit throughout (train plateaued ~0.895 at ep13-15 while gelada reached 0.937), peak 4 epochs later, then overfit.
  Per-label: losses concentrated on the focal findings — Fracture −0.0234, Contusion −0.0192, ACL −0.0179, **MCL −0.0179**,
  **Lateral Meniscus −0.0139**; small gains Synovitis +0.0064, Medial Meniscus +0.0017. Per-study (rank error): 353 better / 386 worse
  of 881, mean −0.0031 -> a broad shift, not one catastrophic study. Reading (hypothesis): with k_train 4 the 4 training windows are
  spread over a ~1.6x wider stack, so focal lesions are sampled less often per step — same mechanism as the −0.0134 fixed-12-slice prior.
  k_eval 10/16/30 sweep running. Inconclusive/negative at k6 by −0.0092; next formulation if the sweep does not recover it:
  wide band with k_train scaled up (e.g. 8) so training density matches.
- 2026-10-11 14:52 `tolai-eval` k_eval sweep (tolai f0 best.pt, eval-only): k6 0.8704 / k10 0.8717 / k16 0.8748 / **k30 0.8756**.
  gelada (kulan): k6 0.8796 / k10 0.8808 / k16 0.8826 / k22 0.8828. tolai gains +0.0052 from more windows (gelada +0.0032),
  so the wide+dense stack carries extra readable signal, but at its best read it is still −0.0072 vs gelada's best (k30 vs k22).
  The gap sits in TRAINING (k_train 4 windows over a ~1.6x wider stack), not the inference read. Next formulation (not queued; user's
  call): tolai with k_train scaled to match training density (k_train 8) — or a narrower band at 32 slices (density without width).
- 2026-10-11 16:1x **[LORIS-SOLO] 57072226 = LB 0.947** (pre-registered ~0.948 = OOF 0.8777 + 0.070). Offset **+0.0693** vs indri ×5 +0.0630: loris is −0.0043 OOF behind indri but +0.002 ahead on the LB. Best non-blend LB of the project; ties the 0.947 blends, −0.001 vs INDRI-TRI 0.948. TTA (57072258) and TRI (57072366) still pending. Implication: the CoAtNet member carries a larger offset, so a TRI with loris at 0.40 should land at or above INDRI-TRI if the size bias holds.
- 2026-10-11 16:52 `saki` done (queue v33; tolai + 140 mm field of view, cache dualstage_32sl_336px_band0298_crop140; zorse f0 recipe, mix labels):
  BEST **0.8686 @ep15** (train 0.9019), last ep25, hard 0.7280, typical 0.8803. vs tolai 0.8704 (hard 0.7379): **−0.0018** (hard −0.0099);
  vs gelada 0.8796: **−0.0110**. Curve tracked tolai within ±0.002 all run (crop changes nothing on the training dynamics).
  Per-label vs tolai: Synovitis −0.0118, PF OA −0.0081, ACL −0.0071, MCL −0.0031, Lateral Meniscus −0.0011, Fracture +0.0002;
  Contusion +0.0079, Lateral OA +0.0048, Effusion +0.0039. vs gelada: ACL −0.0250, Fracture −0.0233, MCL −0.0210, LatMen −0.0150.
  Per-study vs tolai 340 better / 363 worse, mean −0.0006 (symmetric noise); vs gelada 342/385, mean −0.0037.
  k_eval: k6 0.8686 / k10 0.8730 / k16 0.8746 / k30 0.8754 (tolai k30 0.8756, gelada best k22 0.8828). Reading: the 140 mm crop is neutral at 336 px on the wide band; the
  wide-band training deficit dominates both arms. Not tested: crop on the NORMAL band cache (crop alone vs gelada) and 392 px.
- 2026-10-11 18:3x **[LORIS-TTA] 57072258 = LB 0.948** — ties the best LB (INDRI-TRI 0.948) with ONE system, no blend. +0.001 over the loris solo (0.947), the standard k-only-TTA step. Offset vs no-TTA OOF +0.0703. [LORIS-TRI] 57072366 still pending; by the offset rule it should land >= 0.948.
- 2026-10-11 18:39 **[LORIS-TRI] 57072366 = LB 0.949 — NEW BEST** (+0.001 over INDRI-TRI 0.948). Blend OOF 0.8848 (INDRI-TRI 0.8864): a LOWER
  local blend scored HIGHER on the LB; implied blend offset +0.0642 vs +0.0616. Pre-registered 0.9483. All three loris promotion
  submissions landed: solo 0.947 / TTA 0.948 / TRI 0.949, each +0.002/+0.002/+0.001 over the indri twin. Chain complete.
- 2026-10-11 18:36 `galago` done (queue v33; wmil-mlp-cv5 recipe + mix labels, fold 0; uakari's control): BEST **0.8629 @ep20** (train 0.9394),
  last ep30 0.8596, hard 0.7256, typical 0.8738. vs wmil-mlp-cv5 fold 0 (same recipe, v2 labels) 0.8649 @33 (train 0.9708): **−0.0020**
  (the cv5 scores.json gives hard 0.7027 / typical 0.8720 over the 5-fold OOF, not fold 0 alone). Curve: level with the v2 twin within
  ±0.005 at every epoch, peaked 13 epochs earlier, faster train fit (gap 0.110 vs 0.106 at ep30). Per-label vs the v2 twin: Synovitis
  −0.0166, Fracture −0.0133, Lateral Meniscus −0.0100, ACL −0.0067; Baker's +0.0155, Contusion +0.0116, **MCL +0.0089**, Effusion +0.0079.
  Per-study 366 better / 390 worse, mean −0.0003 (symmetric). Fold-0 label swap on wmil = inconclusive (−0.0020, inside fold noise);
  the label decision is the LB's (mix labels +0.001..0.002 on every LB pair). galago f1-f4 follow later in the queue.
- 2026-10-11 18:54 **queue v34** (PID 1089463) replaces v33 (bash PID 785020 stopped; uakari trainer 1074039 left running). USER: "yes do
  all in the order u want". Order: uakari -> uakari mirror evals -> `loris-keval` (eval-only, 5 folds x k 6/10/16/22 -> LORIS-K16
  submit decision vs the TTA prob-mean of k10+k6; k22 rejected on cost: 220 units vs the proven 160) -> indri/phascogale/wmil k10/k16
  fold-0 evals -> potto x5 + merge -> galago f1-4 + merge -> mazama -> `kowari` (gelada + k_train 8, grad-ckpt) -> `bettong`
  (tolai + k_train 8, grad-ckpt) -> serval. Prior wmil k-sweep (wmil-mlp-cv5-keval): k8 0.8639 vs k6 0.8620 5-fold mean (+0.0019).
- 2026-10-11 20:12 **queue v35 (spirit)** launched, PID 1161146, waits for queue v34 (PID 1089463). NEXT_STEPS_spirit_compartment.md: kouprey
  token-routed net (mangabey recipe, fold 0, mix labels): `drill` (roi head, mix control) -> `douroucouli` (per-finding head; fixes the
  same-ROI identical-ranking bug, mangabey f0 Spearman 1.0000 on 4 finding pairs) -> `angwantibo` (Spirit-Bomb compartment head, lateral
  mirrored to medial) -> `mohol` (+ anywhere-max for Contusion/Fracture). Code unchanged (CPU-smoked by its author). Registered in monitor.py.
- 2026-10-11 20:18 **k_eval 22 is the reported read from now on** (USER: "i want that to be the norm now"). Evidence so far is ONE fold
  of one recipe (gelada f0: k6 0.8796 -> k16 0.8826 -> k22 0.8828) plus wmil 5-fold k8 vs k6 +0.0019; loris-keval (5 folds) is the
  first multi-fold check. Code: `train_v2_folds.py --final-k-eval` (default 22): after each fold the val-optimal best.pt is re-scored
  at k22 -> `fold{k}/preds_val_k22.csv`, `best_holdout_k22` in the fold summary, `cv_mean_k22` + `final_k_eval` at the TOP level of
  scores_folds.json (not in `variant`, so old folds still merge). Selection stays at k_eval 6 (per-epoch cost unchanged); studies per
  forward scaled to keep the k22 pass at the per-epoch triplet count; failure is logged, never loses the fold. Not GPU-smoked: first
  exercised by potto fold 0. Queue v34 (PID 1089463) and v35 (1161146) stopped by PID before running anything; **queue v34b**
  (PID 1168128) = v34 + k22 re-scores of every control (uakari, galago, tolai, saki, indri f0, phascogale f0-4, wmil-mlp f0-4);
  **v35 spirit** relaunched unchanged as PID 1168171, waiting on v34b. Kaggle cost: k22 = 22/6 = 3.7x per member; loris x5 k22 =
  220 units (> the proven 160), so submissions take k16 unless 2 GPUs are confirmed.
- 2026-10-11 20:27 USER: "lets evaluate at 16 as well". `--final-k-eval` is now a comma list, default **16,22** (helper `_final_ks`):
  each fold writes preds_val_k16.csv + preds_val_k22.csv, best_holdout_k16/k22, top-level cv_mean_k16/k22. Queue v34b (PID 1168128)
  and v35 (1168171) stopped by PID before running anything; **queue v34c** (PID 1175155) = v34b + k16 re-scores of uakari, galago,
  phascogale f1-4, wmil-mlp f1-4 (fold-0 k16 already in the plan; gelada/tolai/saki k16 exist). **v35 spirit** relaunched unchanged,
  PID 1175183, waiting on v34c. Raptor step-0 CPU audit (MONOCHROME1, empty slots vs plane fallback, band fractions, pos_weight)
  started on the CPU lane.

## 2026-10-11 raptor step-0 CPU audit

CPU only, headers only (`stop_before_pixels=True`), `nice -n 15`, 4 threads. Selection = our own `walk` → `annotate` →
`pick_slots` (RULES_NATIVE, `SLOTS_RECOVERED`), i.e. exactly the series the 24-slice dualstage cache reads. For item 1 each
selected series was probed at its first, middle and last slice (60,390 headers train, 36 test). Train = 4407 studies /
24,371 series / 20,130 selected; local test = 3 studies / 15 series / 12 selected. Throwaway scripts in the session scratchpad.

| check | train (4407 studies) | local test (3) | verdict |
|---|---|---|---|
| selected series `PhotometricInterpretation == MONOCHROME1` | **0 / 20,130** (all 60,390 probed headers MONOCHROME2) | 0 / 12 | no inversion bug |
| `VOILUTSequence` / `ModalityLUTSequence` / non-LINEAR `VOILUTFunction` / `PresentationLUTShape INVERSE` | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | nothing non-linear ignored |
| `WindowCenter` present | 20,130 / 20,130 (100 %) | 12 / 12 | linear display window only; we use a 1–99 percentile window, so ignoring it is harmless |
| empty slot, strict match → any same-plane series exists / same-plane series **unused by our other slots** | SAG_FLUID_FS **288** (6.54 %) → 288 / 282; COR_FLUID_FS **197** (4.47 %) → 197 / 193; AX_FLUID_FS **64** (1.45 %) → 64 / 64; SAG_FLUID_NOFS 1647 (37.4 %) → 1647 / 435; COR_T1 1580 (35.9 %) → 1580 / 613; SAG_T1 2536 (57.5 %) → 2536 / 506 | SAG_FLUID_FS 1 → 1/1; SAG_FLUID_NOFS 1 → 1/1; COR_T1 2 → 2/0; SAG_T1 2 → 2/1 | every empty cell has a same-plane series in the study |
| studies with ≥ 1 FLUID_FS slot empty | **473 (10.73 %)** | 1 / 3 | non-trivial |
| studies where an acquired plane is **entirely unused** by us (Raptor would read it) | **218 (4.95 %)**: Coronal 154 (155 unused series: 153 non-FS PD, 2 FS UNK), Axial 64 (65 non-FS PD, 1 FS T1), Sagittal 0 | 0 | non-trivial: real anatomy discarded |
| native slices per selected series, median [IQR] | Sag 30 [25–33], Cor 30 [25–32], Ax 32 [29–38] | 27.5 [24–30.8] | — |
| fraction of the stack inside 20–80 % (ours) vs 2–98 % (Raptor), median [IQR] | Sag 0.618 [0.606–0.629] vs 0.966 [0.960–0.970]; Cor 0.618 [0.607–0.633] vs 0.967 [0.960–0.969]; Ax 0.615 [0.606–0.632] vs 0.967 [0.963–0.972] | 0.625 vs 0.960 | we drop ~38 % of every stack |
| distinct native slices actually read: 20–80 % @ 24 (zorse cache) vs 2–98 % @ 32 (`band0298` cache) | Sag 19 [16–20] vs 29 [24–32]; Cor 19 [16–19] vs 29 [24–31]; Ax 19 [18–23] vs 31 [28–32]; all 19 [16–21] vs 29 [25–32] (2–98 % @ 24: 24 [24–24]) | 17.5 vs 26.5 | 24 cached slots hold only 19 distinct slices: ~5 are repeats |
| soft-BCE `pos_weight` in `scripts/train_v2_folds.py` | **No.** Main loss `binary_cross_entropy_with_logits(z, y, reduction="none") * w` at `scripts/train_v2_folds.py:1128-1129` (also `:1117`, `:1144`); no `pos_weight` anywhere in the file. `w` (`:1083`, `Wfit = W` at `:906`) is a per-cell **confidence** weight from `src/dualstage/data.py:75,80` (gold 3.0, else 0.25 + 0.75·conf), not a class-balance weight | — | Raptor's pos_weight is an untested difference |

Conclusion:
1. No intensity bug: zero MONOCHROME1, zero VOI LUT / inverse presentation in selected series, train or local test; Step 0's inversion hypothesis is falsified for the training corpus (hidden test unverifiable, but the 3 local examples agree).
2. Empty slots are non-trivial: 10.73 % of studies miss ≥ 1 fluid-FS slot and **4.95 % (218) have a whole acquired coronal/axial plane we never read** (almost all non-FS PD). **Recommended new arm: plane-fallback slot fill** (fill an empty FLUID_FS slot from an unused same-plane series, presence mask / slot meta carrying the true contrast), ahead of or alongside tolai; not implemented.
3. The band gap is the big one: 20–80 % keeps 61.8 % of each stack and 19 distinct slices vs 96.7 % / 29 for 2–98 % @ 32 (already queued as `tolai`); our trainer uses no `pos_weight`, a second untested Raptor difference.
- 2026-10-11 20:33 `uakari` done (galago = wmil-mlp-cv5 recipe on mix + anatomical mirror aug p0.5, NO label swap; fold 0):
  BEST **0.8623 @ep27** (train 0.9490), last ep37 0.8595, hard 0.7456, typical 0.8712. vs galago 0.8629 @20 (hard 0.7256,
  typical 0.8738): plain −0.0006, hard +0.0200. Curve: slower fit, peaked 7 epochs later, smaller train/val gap.
  Mirror TTA (prob-mean plain + mirror, labels unswapped): **uakari 0.8656** (+0.0033 over its plain read; **+0.0027 vs galago plain**);
  galago with mirror TTA 0.8586 (−0.0043: mirror views are out of distribution for a model never trained on them, as expected).
  Per-label uakari-mTTA vs galago: ACL +0.0223, **Lateral Meniscus +0.0215**, Synovitis +0.0287, Medial OA +0.0124, Medial Meniscus
  +0.0090, **MCL +0.0043**; **Fracture −0.0316**, Lateral OA −0.0158, PF OA −0.0151, Baker's −0.0122. Per-study 416 better / 361 worse,
  mean +0.0014. Ladder: +0.0027 < +0.004 -> INCONCLUSIVE (positive); hard +0.020 at plain read. Kaggle note: mirror TTA = 2 views
  = 2x cost. k16/k22 reads of uakari + galago follow in v34c.
- 2026-10-11 20:53 **queue v34d** (PID 1196494) replaces v34c (PID 1175155, stopped by PID mid loris-keval; the in-flight eval finishes
  and v34d waits for it). USER: prioritise zorse on the 0.949's 3-source labels, "because if we get better there we should redo
  everything". Order: rest of loris-keval (evalf now skips evals whose csv exists) -> **mazama** (gelada recipe on labels_mix3 =
  per-cell mean of v2 + JEV hybrid + stevenleehans v4_blend; first run to exercise --final-k-eval 16,22) -> k16/k22 control
  re-scores -> potto x5 -> galago f1-4 -> galidia (was `kowari`, renamed: --xv-kowari flag collision; gelada + k_train 8) -> bettong
  -> serval. v35 spirit relaunched unchanged, PID 1196550. Planned (not yet queued): stack-safe / stack-all (+fallback) on gelada
  once the anchored-mirror code and the plane-fallback caches land (two CPU agents building them).
  CAVEAT for mazama: local eval is on v2+gold, which favours v2-like targets; the mix (v2+JEV) beat v2 by only +0.0018 locally but
  +0.002 on the LB. A fold-0 LB pair (mazama f0 vs gelada f0 LB 0.940, 6 units each) is the decisive label test — needs the user's go.
- 2026-10-11 21:0x mazama f0 LB submission chain armed (outputs/smoke_runs/mazama_f0_submit_chain.sh, PID 1199461; USER said yes): waits for 'done mazama' in queue_v34d.log -> package -> CPU deploy parity -> rsna-knee-mazama-weights -> notebook mazamaf0 [MAZAMA-F0-MIX3], k6, 6 units -> gate -> submit once. Control [GELADA-F0-MIX] LB 0.940.
- 2026-10-11 21:0x **anchored-arm mirror** landed (CPU agent): src/dualstage/xview.py `mirror_token_geometry` (:473) + `XviewAux.prepare(mirror=)`;
  train_v2_folds.py allows --mirror-p / --eval-mirror for query-row slot-cache arms (zorse/gelada/indri); cor/ax width flip -> token
  columns reordered + U negated, sagittal slice reversal -> triplets reordered + U negated. CPU checks: image vs geometry flip agree to
  <=3.8e-6 mm on real manifest geometry (all planes, both knees, +/- affine); train step finite with gradients; gelada plain eval
  reproduces preds_val to 3.4e-6. Risk: U-negation puts medial anatomy at the lateral anchor while the label stays medial (that is the
  side-shortcut break, but it fights the anchors' location prior); control "reorder without U-negation" is a one-line variant.
  Deploy (xview_deploy / infer_v2 mirror view) NOT yet wired. **queue v34e** (PID 1204710, logs into queue_v34d.log) = v34d + stacks after
  mazama: **kokako** (gelada + mirror aug, stack-safe) and **hihi** (wide band + k_train 8 + mirror aug, stack-all), each read at k16/k22
  and mirror-TTA k6/k16/k22; gelada mirror-TTA re-scored as control. v35 relaunched unchanged, PID 1204740.
- 2026-10-11 21:1x **plane-fallback slots** landed (CPU agent). src/rsna_baseline/data/slots.py `pick_slots(plane_fallback=)` (default OFF,
  strict path byte-identical): empty FLUID_FS slots filled from an UNUSED same-plane series (prefer same weighting, then fat-sat, then
  most slices, UID tie-break), slot meta = the real series header. New caches: cache/dualstage_24sl_336px_fallback (+ lift3d_manifest_fallback),
  cache/dualstage_32sl_336px_band0298_fallback (+ lift3d_manifest_32sl_band0298_fallback); 156 GB; built by copy + re-decode of the 539
  filled tiles. Verified: fills 282/193/64 = audit; 463 studies changed, unused acquired planes 218 -> 0; untouched tiles byte-identical;
  manifests 20669/20669 geom_ok; deploy picker == builder on 488 train + 3 local test studies. Deploy needs the code dataset re-synced
  (slots.py, config.py, package.py, dicom_read.py; src/rsna_baseline/data/ is gitignored by the 'data' rule). Note: strict picker's
  n_slices tie-break is order-sensitive (39/300 studies change under row shuffles) — pre-existing, not changed.
  **queue v34f** (PID 1212084, logs into queue_v34d.log) = v34e + **tieke** (kokako on fallback), **weka** (hihi on fallback) after the stacks
  (+ mirror-TTA k6/16/22), **pukeko** (gelada on fallback, component) before galidia. v35 relaunched unchanged, PID 1212113.
- 2026-10-11 21:49 **loris-keval done** (eval only, loris x5, eval-batch 1; k6 reproduced all 5 fold bests exactly). 5-fold OOF(rank) / CV / hard / typical:
  k6 0.8777 / 0.8780 / 0.7221 / 0.8914 · k10 0.8802 / 0.8806 / 0.7241 / 0.8941 · **k16 0.8807 / 0.8810 / 0.7255 / 0.8945** ·
  **k22 0.8811 / 0.8814 / 0.7262 / 0.8948** · TTA k10+k6 (LORIS-TTA's policy) 0.8804 / 0.8807 / 0.7246 / 0.8942 · k16+k10 0.8810 ·
  k22+k16 0.8810. More windows help on 5/5 folds (k16-k6 +0.0021..+0.0039); k10 holds most of it; k22 adds +0.0004 over k16.
  Written to models/loris-keval/keval_sweep.json. DECISION (pre-approved rule k16 OOF > TTA OOF): 0.8807 > 0.8804 (+0.0003, below LB
  resolution) -> **LORIS-K16 solo** chain launched (outputs/smoke_runs/lorisk16_submit_chain.sh, PID 1252179; 160 units = LORIS-TTA's,
  gate requires 2 CUDA devices). What it measures: whether k16's +0.0030 OOF over the k6 solo (LB 0.947) transfers. LORIS-TRI-K16 not
  built (needs 220 units + 2 GPUs; decide after K16's LB).
- 2026-10-11 21:58 **[LORIS-K16] SUBMITTED** (kernel rsna-knee-lorisk16 v1; gate: 5 members, 5 fingerprints, 0 nulls, no traceback, 2 CUDA devices). Pending LB; compare vs LORIS-SOLO 0.947 (k6) and LORIS-TTA 0.948 (k10+k6).
- 2026-10-12 00:11 `mazama` done (gelada recipe = zorse f0 on labels_mix3 = per-cell mean of v2 + JEV hybrid + stevenleehans v4_blend;
  eval on v2 + gold): BEST **0.8773 @ep18** (train 0.9501), last ep28, hard 0.7410, typical 0.8899; **k16 0.8811, k22 0.8816** (first run
  of --final-k-eval: code works, +0.0038 / +0.0043 over its k6). vs gelada (v2/JEV mix) k6 0.8796 / k16 0.8826 / k22 0.8828:
  **−0.0023 / −0.0015 / −0.0012**. Curve tracked gelada within ±0.003 at every epoch, peaked 2 epochs later, decayed more slowly.
  Per-label (k22): MCL +0.0060, Fracture +0.0091, Synovitis +0.0036; Contusion −0.0193, Baker's −0.0051, Lateral Meniscus −0.0036.
  Per-study 319 better / 350 worse, mean −0.0008 (symmetric). Local read: neutral-to-slightly-negative, as expected when grading a
  3-source-trained model against v2 labels. Decisive test = LB pair [MAZAMA-F0-MIX3] vs [GELADA-F0-MIX] 0.940 (chain packaging now).
- 2026-10-12 00:22 **[MAZAMA-F0-MIX3] 57085797 SUBMITTED** (kernel rsna-knee-mazamaf0 v1; deploy parity PASS; gate OK). Control [GELADA-F0-MIX] 0.940. Today's 5th slot (UTC day 2026-10-11).
- 2026-10-12 01:2x **[MAZAMA-F0-MIX3] 57085797 = LB 0.935** vs control [GELADA-F0-MIX] 0.940: **−0.005, below the pre-registered inconclusive band (0.938–0.942) -> labels_mix3 does NOT transfer; every later arm stays on the v2/JEV mix** (no queue change needed). Single-fold offset +0.0577 vs gelada +0.0604. Fold-0 LB ladder of label sets (zorse recipe): v2/JEV mix 0.940 > v2 0.938 > mix3 0.935 > JEV-only 0.934. The local read (−0.0023 k6 / −0.0012 k22) had the right sign but understated the LB loss.
- 2026-10-12 02:0x **[LORIS-K16] 57083316 = LB 0.949** — ties the best LB (LORIS-TRI) with ONE system. vs LORIS-SOLO k6 0.947: +0.002 (local OOF +0.0030); vs LORIS-TTA k10+k6 0.948: +0.001 (local +0.0003). **The more-eval-windows gain TRANSFERS (~2/3 of the local gain)**, confirming the k16/k22 norm. Offset vs k16 OOF +0.0683. Next: the TRI with loris read at k16 (220 units: loris 160 + phascogale 30 + wmil 30) — over the proven 160-unit budget; a k10 variant (160 units, OOF 0.8802) stays inside it. Needs the user's pick.
- 2026-10-12 02:41 `kokako` done (stack-safe = gelada recipe + anatomical mirror aug p0.5, NO label swap, anchored-arm mirror with
  token geometry U-negated; fold 0, mix): BEST **0.8716 @ep20** (train 0.9371), last ep30, hard 0.7414, typical 0.8824;
  **k16 0.8753, k22 0.8748**. vs gelada k6 0.8796 / k16 0.8826 / k22 0.8828: **−0.0080 / −0.0073 / −0.0080**. Curve: slower fit
  (train −0.02 vs gelada through ep 20), peaked 4 epochs later, smaller train/val gap. Per-label (k22 vs gelada k22): **Lateral
  Meniscus −0.0294**, Lateral OA −0.0196, PF OA −0.0161, Contusion −0.0167, **Fracture −0.0118**, ACL −0.0052, **MCL −0.0035**;
  Effusion +0.0078, Medial Meniscus +0.0030. Per-study 330 better / 400 worse, mean −0.0028. Mirror-TTA reads (k6/16/22) follow hihi.
  READING: the loss is concentrated on LATERAL-side findings, which is what the anchor conflict predicts (U-negation moves the
  mirrored anatomy onto the opposite side's learned anchors while the side label is kept). Contrast: uakari (window-MIL, no anchors)
  ended level with its control. Next formulation: mirror the IMAGE but keep token geometry un-negated (reorder only) — the
  one-line `mirror_token_geometry` variant the implementing agent flagged — or mirror only the non-anchored path.
- 2026-10-12 06:5x `hihi` done (stack-all = gelada recipe on the wide band 2-98% / 32 sl cache + k_train 8 (grad-ckpt) + anchored mirror aug
  p0.5 no swap; fold 0, mix): BEST **0.8704 @ep22** (train 0.9225), last ep32 0.8625, hard 0.7421, typical 0.8801;
  **k16 0.8786, k22 0.8782** (+0.0083 / +0.0078 over its k6 — the biggest windows gain of any arm: the wide/dense stack pays at read).
  vs gelada k6 0.8796 / k16 0.8826 / k22 0.8828: **−0.0092 / −0.0040 / −0.0046**. vs tolai (wide band, k_train 4, no mirror)
  k6 0.8704 / k16 0.8748: **±0.0000 / +0.0038**. Curve: slow fit (train −0.03 vs gelada at peak), peaked ep22, decayed slowest of all.
  Per-label (k22 vs gelada k22): Lateral OA −0.0269, Lateral Meniscus −0.0197, **MCL −0.0143**; **Fracture +0.0095**, Medial Meniscus
  +0.0030. Per-study 339 better / 380 worse, mean −0.0018. Lateral-side losses again (same anchor-conflict signature as kokako).
  READING: k_train 8 + mirror on the wide band closes ~half of tolai's k16 gap (−0.0078 -> −0.0040). The mirror component is the
  suspect for the lateral losses; galidia (k_train 8 only) and bettong (wide + k_train 8, no mirror) isolate it later in the queue.
  kokako mirror-TTA k6 = 0.8729 (+0.0013 over its plain k6 0.8716); hihi/gelada mirror-TTA and k16/k22 mirror-TTA running.
- 2026-10-12 07:41 USER: "I want indri with 16 submitted and with tta"; "focus on pushing indri to 0.95+" (loris ensemble later; loris TRI
  at more windows DEFERRED). **[INDRI-K16]** (indri x5, one k16 view, 80 units) and **[INDRI-TTA-K16]** (k-only TTA [(16),(10)], 130 units,
  gate requires 2 GPUs) pushed via outputs/smoke_runs/one_kernel_submit_chain.sh (generic: name/tag/need2/msg/system; explicit
  COMPLETE wait, push-success check). Controls: INDRI-SOLO 0.945 (k6), INDRI-TTA 0.946 (k10+k6). Local hint: loris k16+k10 OOF
  0.8810 vs k16 0.8807 (TTA adds ~nothing over k16) — the TTA slot is a measurement.
  USER: "I want the variants with X as well tried out" = every not-yet-tried 0.949-notebook trick: (1) image-only mirror
  (`--mirror-geom reorder`, no U-negation), (2) BCE pos_weight, (3) top-3-epoch weight averaging, (4) per-series 2-98% intensity
  window cache, (5) 392 px cache, (6) bonobo (their trainer on our folds, later). Two CPU agents building (1-3) in the trainer and
  (4-5) caches under a hard storage floor (never < 220 GB free; 412 GB free at start, 89% used). Arms queue on gelada once built.
- 2026-10-12 07:5x USER: try "the indri adapters implemented over coatnet. Indri over loris basically". Plan: two loris fold-0 arms vs loris f0 (k6 0.8767; k16 0.8800 / k22 0.8802 from loris-keval): (A) loris + slice jitter ±3 (flags only — huemul's step on CoAtNet), (B) loris + jitter + grouped series adapters (factor-LoRA per-plane/per-contrast B on the CoAtNet transformer stages; needs code — CPU agent building, grad-ckpt parity required). Each ~5.1 h (loris f0 took 18,312 s).
- 2026-10-12 07:52 **[INDRI-K16] and [INDRI-TTA-K16] SUBMITTED** (gates OK). Pending LB. Mirror-TTA evals complete: kokako mTTA k6/k16/k22
  0.8729/0.8761/0.8757 (plain 0.8716/0.8753/0.8748, +0.001); hihi mTTA 0.8715/0.8789/0.8786 (plain 0.8704/0.8786/0.8782, +0.0003..0.0011);
  gelada (never mirror-trained) mTTA 0.8668/0.8701/0.8701 (plain 0.8796/0.8826/0.8828, −0.013). Mirror TTA on anchored models ~+0.001.
  tieke (kokako on the plane-fallback cache) started 07:50.
- 2026-10-12 08:0x **[INDRI-K16] 57095936 and [INDRI-TTA-K16] 57095938 = 0.500 each — FAILED RUNS, not model scores.** The notebook writes the 0.5 benchmark first; the hidden-test rerun crashed ~10 min in. The 3-study Kaggle run passed every gate (5 members, fingerprints, 0 nulls). Differences vs the working indri submissions (0.945/0.946): code dataset re-versioned 2026-10-11 08:55 (loris K16 works on it) and k16 views. CPU debug agent reproducing the deploy path on many train studies. LESSON pending: a 3-study gate cannot see hidden-scale failures (multi-chunk, missing slots, memory).
- 2026-10-12 08:1x USER: try three new encoders "with the indri format and best tricks (when we know them)": (1) DINOv3 ConvNeXt-B
  (timm `convnext_base.dinov3_lvd1689m`, 87.6M, stride-16 tap = 512ch 24x24 at 384 — verified on CPU; DINOv3 weights were used here
  before, the earlier DINOv3 ViT lost −0.021/−0.011 but this is a different architecture), (2) ConvNeXtV2-B @384
  (`convnextv2_base.fcmae_ft_in22k_in1k_384`, Apache, 87.7M, same tap shape), (3) ViT-Adapter on DINOv2 (conv side branch; bigger code).
  Both CNNs fit the existing `cnn:<timm>@16` CnnPatchEncoder path (loris format = zorse readout + EMA + grad-ckpt at 384). Arms:
  `saddleback` (DINOv3 ConvNeXt-B, loris format), `okarito` (ConvNeXtV2-B, loris format), then their indri-format variants
  (+ slice jitter ±3 + grouped series adapters — the CoAtNet-adapter agent's scope was extended to ConvNeXt). ViT-Adapter: after the
  trainer agents finish (no concurrent trainer edits). Memory risk: CoAtNet-2@384 needed grad-ckpt to fit; check < 29 GB on first epoch.
- 2026-10-12 08:3x trainer tricks landed (CPU agent; flags off = byte-identical on eval and tiny-train): `--mirror-geom reorder`
  (image mirrored, token geometry reordered but U NOT negated; unit check ≤3.8e-6 mm), `--pos-weight 1` (+`--pos-weight-clip`, per-fold
  n_neg/n_pos, main BCE only), `--topk-avg K` (top-K epoch average scored at k_eval + final-k -> preds_val_topk*.csv, best_holdout_topk*).
  **queue v34g** (PID 1719490, logs into queue_v34d.log) replaces v34f during tieke: after tieke -> **kotuku** (gelada + mirror reorder,
  + mTTA k6/16/22), **mohua** (gelada + pos_weight), **karearea** (gelada + topk-avg 3) -> weka -> rest unchanged. v35 relaunched, PID 1719522.
- 2026-10-12 08:30 **ROOT CAUSE of the indri 0.500s (CPU debug agent): CUDA OOM on the hidden test, not a code regression.** Live
  rsna-knee-code src == local code_dataset src; loris (same deploy/geometry/chunking path, CNN encoder chunks 24 images) scored 0.949 on
  it. The factor-LoRA ViT forward holds ~38 MB/image (vs 24 MB without adapters: `FactorLoRALinear.forward` keeps ~4 fc1-sized
  tensors alive) and the ViT `_encode` path does not chunk images: at k16 a batch of 4 studies x up to 6 series = 384 images ->
  ~14 GB > T4. The 3-study Kaggle sample peaks at 192 images, so the gate cannot see it; indri at k6/k10 (<=240 images) was fine.
  CPU repro of the shipped path on 20 multi-chunk train studies runs clean at k16 and k6 (no Python error). Batch-size invariance
  4 vs 2 vs 1: max |dp| 4.5e-8. FIX: `predict_systems(..., batch=2)` (192 images max) — no code-dataset re-version.
  **[INDRI-K16-B2] resubmitted** (kernel indrik16 v2, chain PID 1722712). TTA-K16 (130 units ~7.7 h, near the 8 h TIME_BUDGET and
  slower at batch 2 -> the time guard may shed members) NOT resubmitted yet. Later robust fix: chunk the ViT encode over images at eval.
- 2026-10-12 08:4x **grouped series adapters on cnn: backbones** landed (CPU agent): lora.py FactorLoRAConv1x1 + channels-last branch,
  apply_factor_lora_cnn (CoAtNet: transformer stage stages_2, 56 layers, 3.46M; ConvNeXt: stages 0-2 fc1/fc2, 66 layers, 4.19M);
  CnnPatchEncoder per-stage non-reentrant checkpoint carrying the row tags (parity ~1e-7; negative control raises); loris best.pt strict
  load reproduces preds (|dp| <= 1.1e-4 CPU vs GPU); build_member rebuilds adapted members; ViT path tests pass. Risk: adapters on a FULL
  fine-tune (base lr 3e-5, B lr 1.6e-4) — watch flora_B norms. Activation memory per image vs loris: ConvNeXt-B DINOv3 0.45x, V2 0.61x.
  **queue v34h** (PID 1723985) = v34g + after karearea: **kaki** (loris + jitter), **matuku** (loris + jitter + adapters = indri over loris),
  **saddleback** (DINOv3 ConvNeXt-B, loris format), **okarito** (ConvNeXtV2-B@384, loris format), **toutouwai** / **titipounamu**
  (their indri-format variants) — each ~5 h. v35 relaunched, PID 1724014.
- 2026-10-12 09:0x **caches landed** (CPU agent; disk 412 -> 290 GB free, floor 220 held): cache/dualstage_24sl_336px_win0298
  (+lift3d_manifest_win0298; per-series 2-98 percentile window, 51 GB) and cache/dualstage_24sl_392px (+lift3d_manifest_392px, 70 GB,
  28x28 token grid, 4.64 mm pitch). Default-path build byte-identical; Kaggle deploy decode reproduces both caches byte for byte on 8 train
  studies; 392 geometry centres coincide with 336 to 0.0002 mm. Code: config RULES_OPT_IN intensity_pct, dicom_read.intensity_percentiles,
  cache_memmap --intensity-pct/--threads/--drop-page-cache, lift3d_manifest --img/--intensity-pct, xview.set_image_size, xview_deploy
  img from bconfig.IMG. Trainer change still pending (read img from cache meta); 392 arm uses --encoder-img 392 meanwhile.
  **queue v34i** (PID 1730095) = v34h + after karearea: **hoiho** (gelada on win0298) and **pateke** (gelada on 392 px, grad-ckpt). v35 PID 1730124.
- 2026-10-12 09:1x ViT-Adapter on DINOv2 build started (CPU agent; zero-init injector, standard cross-attention instead of deformable, rebuild in build_member; arms gelada+ViT-Adapter and indri+ViT-Adapter).
- 2026-10-12 08:42 **[INDRI-K16-B2] SUBMITTED** (kernel indrik16 v2, batch=2; gate OK). 3 of today's 5 slots used (2 were the OOM 0.500s).
- 2026-10-12 10:52 `tieke` done (kokako = gelada + anchored mirror aug p0.5 no swap, on the PLANE-FALLBACK cache; fold 0, mix): BEST
  **0.8728 @ep22** (train 0.9511), last ep32, hard 0.7318, typical 0.8838; **k16 0.8754, k22 0.8757**. vs kokako (same recipe, normal
  cache) 0.8716 / 0.8753 / 0.8748: **+0.0012 / +0.0001 / +0.0009**. Curve tracked kokako within ±0.003 all run, peaked 2 epochs later.
  Per-label (k22 vs kokako k22): Fracture +0.0265, Lateral Meniscus +0.0195, PF OA +0.0049; ACL −0.0124, Baker's −0.0111, Lateral OA −0.0089.
  Per-study overall 360 better / 351 worse (mean −0.0004 rank error) — BUT on the **84 fold-0 studies whose slots the fallback actually
  filled, mean rank-error improvement +0.0125** vs −0.0017 on the other 797 (noise). The fallback helps exactly the studies it changes;
  the overall AUC barely moves because they are ~10% of the fold. Clean component test (fallback without mirror) = pukeko, later.
- 2026-10-12 12:5x **[INDRI-K16-B2] 57097024 = LB 0.947** — best indri LB: +0.002 over INDRI-SOLO 0.945 (k6) and +0.001 over INDRI-TTA 0.946 (k10+k6); the batch=2 OOM fix worked (scored after ~4 h, no fallback). The k16 read now transfers on BOTH families (loris 0.947->0.949, indri 0.945->0.947). Indri path to 0.95: +0.003 more from a stacked reading/architecture change on the indri recipe, read at k16.
- 2026-10-12 13:08 `kotuku` done (gelada + mirror aug p0.5 no swap with `--mirror-geom reorder` = image mirrored, anchors' U NOT negated;
  fold 0, mix): BEST **0.8798 @ep17** (train 0.9365), last ep27 0.8730, hard 0.7477, typical 0.8906; **k16 0.8828, k22 0.8827**.
  vs gelada 0.8796 / 0.8826 / 0.8828: **+0.0002 / +0.0002 / −0.0001** (level). vs kokako (U-negated mirror) 0.8716 / 0.8753 / 0.8748:
  **+0.0082 / +0.0075 / +0.0079** — the anchor-conflict diagnosis is CONFIRMED: removing the U-negation recovers the whole kokako loss.
  Per-label (k22 vs gelada): lateral findings now even (Lateral Meniscus −0.0020, Lateral OA +0.0036; kokako was −0.029/−0.020);
  MCL +0.0035, Fracture +0.0001, Synovitis +0.0081, Medial OA +0.0061; ACL −0.0081, Contusion −0.0076. Per-study 338/340, mean −0.0002.
  Curve: same peak epoch as gelada, much slower decay after it (+0.005 at ep26), hard cohort +0.0050 vs gelada.
  Mirror-TTA (reorder) reads k6/k16/k22 running — the only place mirror can add on top of level.
  kotuku mirror-TTA (reorder) k6 / k16 / k22 = 0.8815 / 0.8838 / 0.8840 vs gelada plain 0.8796 / 0.8826 / 0.8828: +0.0019 / +0.0012 / +0.0012 (fold-0 noise ~0.002). Image-only mirror aug + mirror TTA = small positive stacking component; TTA doubles Kaggle cost.
- 2026-10-12 15:21 `mohua` done (gelada + BCE pos_weight per finding = n_neg/n_pos on the fold's train targets, clip 10; weights 0.89-3.90;
  fold 0, mix): BEST **0.8756 @ep13** (train 0.9242), last ep23, hard 0.7335, typical 0.8875; **k16 0.8794, k22 0.8794**.
  vs gelada 0.8796 / 0.8826 / 0.8828: **−0.0040 / −0.0032 / −0.0034**. Curve: peaked 3 epochs earlier, wider train/val gap from ep10
  (faster overfit — pos_weight raises the effective lr on positives). Per-label (k22): PF OA −0.0139, ACL −0.0100, Contusion −0.0075,
  Lateral OA −0.0068; Fracture +0.0043, MCL +0.0019, Lateral Meniscus +0.0019. Per-study 329/353, mean −0.0016. Negative as tried
  (inconclusive-to-negative, ~1.6x fold-0 noise). Next formulation if revisited: sqrt(n_neg/n_pos) or clip 3, and/or lr x0.7 with it.
- 2026-10-12 17:40 `karearea` done (gelada + `--topk-avg 3` = average of the 3 best epochs' val predictions; fold 0, mix): single best
  **0.8781 @ep16** (train 0.9392), early stop ep26, hard 0.7402, typical 0.8897; k16 0.8803 / k22 0.8810. **Top-3 (eps 16,17,18):
  k6 0.8784 / k16 0.8806 / k22 0.8814** (hard 0.7436, typical 0.8895) = **+0.0003 / +0.0003 / +0.0004 over its own single best** —
  within noise. Per-label (k22, top-3 vs single): Medial OA +0.0022, Fracture +0.0021, Effusion +0.0015, LatMen +0.0009, MCL −0.0003,
  Contusion −0.0027; per-study 152/152, mean +0.0001. Seed-replica note: karearea's single best vs gelada (same recipe/seed) is
  −0.0015 / −0.0023 / −0.0018 at k6/k16/k22 — a measured run-to-run floor of ~0.002 on fold 0. Tail held better than gelada (ep25
  0.8750 vs 0.8698). Verdict: neutral as a prediction average (top-3 epochs are adjacent and near-identical). Next formulation if
  revisited: weight-space average (SWA over the top-k checkpoints) or spaced epochs.
- 2026-10-12 17:49 indri fold-0 re-score (indri-keval, batch 2): k16 **0.8833**, k22 **0.8835** (k6 0.8827 @ep22). Only +0.0006/+0.0008 from more windows on indri (gelada +0.0030/+0.0032, loris +0.003 OOF). Control for korimako.
- 2026-10-12 21:25 `korimako` done = **indri-plus v1** (indri recipe + `--mirror-p 0.5 --mirror-swap 0 --mirror-geom reorder` + plane-fallback
  cache `dualstage_24sl_336px_fallback`; fold 0, mix): BEST **0.8803 @ep20** (train 0.9227), early stop ep30; k16 **0.8826**, k22 **0.8823**;
  mirror-TTA k16 **0.8831**, k22 **0.8828**. vs indri f0 (same-day re-score) 0.8827 / 0.8833 / 0.8835: **−0.0024 / −0.0007 / −0.0012**;
  mirror-TTA vs plain indri −0.0002 / −0.0007 (at 2x inference cost). hard(79)/typical(802) at k16 0.7447/0.8946 vs 0.7555/0.8949.
  Per-label k16: Synovitis +0.0071, Baker's +0.0062, Contusion +0.0053, Medial OA +0.0017, MCL +0.0009; Fracture −0.0089, PF OA −0.0097,
  ACL −0.0082, Lateral Meniscus −0.0020. Per-study 318/330, mean −0.0002. Curve: slower fit (train lower throughout), caught up by ep20,
  flatter tail. Auto-gate HOLD (k16 0.8826 < 0.8833). Reading: on indri (already slice-jittered), mirror + fallback is a fold-0 tie, unlike
  on gelada (kotuku level, hard +0.005). Not promoted; components stay available. Next: ruru (indri + ViT-Adapter).
- 2026-10-12 21:56 **[PUBBLEND-INDRI-W02] pushed** (user OK 21:5x "im ok go"): kernel `dragoshh1984/rsna-knee-pubblend-indri` v1 =
  public `heliosli/rsna-knee-blend-gold-old-dataset` cells 0-7 UNCHANGED (Raptor CoAtNet + S6 ConvNeXt-s, rank 0.5/0.5, LB 0.956) + stage 4:
  INDRI x5 at k6 (subprocess, TIME_BUDGET = 8.6 h − elapsed − 10 min, member-shedding time guard), per-finding
  `0.8*rank(stage-3) + 0.2*rank(INDRI)`, INDRI-unscored studies keep the base rank, any failure restores the stage-3 file.
  Builder: scratchpad build_pubblend.py; chain `outputs/smoke_runs/pubblend_submit_chain.sh` (gate: Raptor/S6/stage-3 markers, 5 INDRI
  members + fingerprints, rank file 0 nulls, STAGE4 mode=blend, no traceback, 2 GPUs). Research: docs/public_blend_research_2026-10-12.md.
  Pre-registered read: base 0.956; >= 0.957 = INDRI adds; 0.956 = inconclusive; < 0.956 = hurts at w=0.2.
- 2026-10-12 22:31 **[PUBBLEND-INDRI-W02] SUBMITTED** (kernel v4, confirmed in the submissions list). Fixes on the way: v1/v2 submit refused
  (400 FAILED_PRECONDITION "non-versioned datasets [heliosli/rsna-knee-compact-r6cnxfsss]"; a `/2` pin in kernel-metadata is silently
  dropped by the server); v3 swapped C_SLUG to `heliosli/rsna-knee-compact-v1` (byte-identical bundle 209a32c8b50a6b1c) but cell 2's mount
  check still named r6 -> ERROR; v4 renamed every code reference -> gate OK -> submitted. 4th slot of 2026-10-12 UTC. LB pending.
- 2026-10-13 00:1x **Plan change (user: "rethink the plan and do it more faithfully")**: the Spirit-Bomb port moves from mangabey
  (frozen PCA tokens; queue v35 stopped before any arm ran) to a faithful version on the indri encoder — fixed-mm per-compartment
  crops from raw DICOM + query-token aggregator with XYZ tokens + lateral→medial sharing. Plan, arms (huia / kokopu / piopio) and
  status: `NEXT_STEPS_spirit_faithful.md`. Found while designing: the study frame is FOV-centred and indri's learned anchors moved
  < ~1 mm from the anatomical init, so no per-study localisation existed in our pipeline.
- 2026-10-13 00:1x **Disk cleanup** (user request; 282 GB → 1.2 TB free). Deleted caches with no reference in the live queues, deploy
  notebooks or shipped runs: kouprey_slicetok_raw_s8_{triplet,single} (agouti/vicuna), kouprey_slicetok_dinob_pca128 (agouti/vicuna),
  vjepa_tokens (V-JEPA probe), dualstage_24sl_336px_crop95 (unreferenced), dualstage_allseries_336px (reedbuck), lift3d_tokens_dinob_pca64
  (kultarr), lift3d_babirusa_logits. Kept: every cache the v34j queue reads, dualstage_24sl_336px (main), lift3d_tokens_dinob_pca128 +
  lift3d_slices_336 (mangabey family, if v35 is ever relaunched). Rebuild scripts for the deleted ones remain in scripts/.
- 2026-10-13 00:25 **[PUBBLEND-LORIS-W02] SUBMITTED** (kernel `dragoshh1984/rsna-knee-pubblend-loris` v1, gate OK first try): public
  blend-gold (Raptor+S6, 0.956, compact-v1 bundle) + LORIS x5 k6 at w=0.2 (stage 4, same code as INDRI-W02). 5th slot of UTC Oct 12.
  Pre-registered: >= 0.957 adds, 0.956 inconclusive, < 0.956 hurts. Note LORIS shares the CoAtNet-RMLP-2 family with Raptor.
- 2026-10-13 02:58 `ruru` done = indri + ViT-Adapter (conv side branch: SPM stem, injectors before blocks 0/3/6/9 with zero-init gamma,
  extractors after 2/5/8; 4.386M params; `--vit-adapter 1 --vit-adapter-lr 1e-4 --grad-ckpt`; fold 0, mix): BEST **0.8835 @ep23**
  (train 0.9400), early stop ep33; **k16 0.8865, k22 0.8867** vs indri f0 0.8827 / 0.8833 / 0.8835 = **+0.0008 / +0.0032 / +0.0032**.
  Window gain k6→k16 +0.0030 (indri only +0.0006). hard(79)/typical(802) at k22 0.7504/0.8983 vs indri 0.7555/0.8950 (hard −0.005).
  Per-label k22: Synovitis +0.0105, Baker's +0.0097, Medial Meniscus +0.0088, Effusion +0.0046, Lateral Meniscus +0.0044, Medial OA +0.0041,
  MCL +0.0015; ACL −0.0031, Fracture −0.0030, Lateral OA −0.0017. Per-study 353 better / 300 worse, mean +0.0013. Curve: led indri
  epochs 2-12, lagged 13-20, passed it at 21-23, slower tail decline. Adapter injection settled ~12-14% (block 0). First indri-family
  change above the ~0.002 fold-0 floor at the reported reads. Recommend: 5 folds (ruru f1-4, ~22 h GPU) — queued decision for the user
  (GPU now on huia x5 per "push Spirit faster").
- 2026-10-13 03:48 **[PUBBLEND-INDRI-W02] LB 0.955** (57117101) = **−0.001 vs the public base 0.956**. Pre-registered read: < 0.956 = hurts
  (at LB resolution possibly rounding). INDRI (our best DINOv2 system, LB 0.947 alone at k16) does NOT add to Raptor+S6 at w=0.2, despite
  being the most architecture-different member we have. Per the plan, [PUBBLEND-INDRI-W03] and [PUBBLEND-IL-W02] are CANCELLED; slots held.
  [PUBBLEND-LORIS-W02] still pending. Reading: a 0.947 member is ~0.009 weaker than the 0.956 base — the strength gap, not diversity, binds
  (same pattern as our own 0/6 diversity blends). Implication: our members need to be within ~0.003-0.005 of the base before blending pays.
- 2026-10-13 05:51 **[PUBBLEND-LORIS-W02] LB 0.956** (57119141) = the public base: pre-registered 'inconclusive'. With INDRI-W02 0.955, neither of
  our two best systems adds to Raptor+S6 at w=0.2. Consistent reading: a member ~0.007-0.009 weaker than the base cannot lift it at LB
  resolution (strength gap binds). No further public-blend variants (plan rule). Today's slots stay held for: ruru-f0 vs indri-f0 matched pair
  (staged, needs the user's OK + code-dataset refresh) and SADDLEBACK-F0-MIX (after training).
- 2026-10-13 06:04 `huia` fold 0 done (faithful Spirit: 6 compartments x 64 mm crops @224 from raw DICOM, anatomical-anchor centres,
  lateral mirrored to medial, indri encoder (DINOv2-B last 9 + factor-LoRA) shared over crops, 12-query 2-layer aggregator with XYZ +
  compartment + series tags, learnable finding->compartment bias, contusion/fracture max-over-compartments; mix labels): BEST **0.8592 @ep27**
  (train 0.9424), early stop ep37; **k8 0.8600**. ~5 min/epoch, peak 3.6 GB. vs indri f0 (k16 0.8833): **−0.0233**; hard(79) 0.7191 vs
  0.7555, typical 0.8721 vs 0.8949. Per-label (k8 vs indri k16): Fracture −0.054, Synovitis −0.047, Contusion −0.041, ACL −0.038,
  MCL −0.032, Lateral Meniscus −0.026, Medial OA −0.014; Effusion +0.001, Medial Meniscus −0.006. Per-study 314 better / 417 worse.
  Routing works (ACL→NOTCH 0.51, LatMen→LAT_TF 0.61, MedMen→MED_TF 0.55, Baker's→POST 0.39; learned biases 1.1-1.5 on the intended pairs).
  Curve: underfit early (train 0.84 vs 0.88 at ep8), plateau ~0.857 from ep20. Blend check (fold 0, rank): indri + huia w0.2 0.8840
  (+0.0007 vs indri), Spearman 0.87 — decorrelated but too weak. Reading: the crops lose findings that need context beyond 64 mm
  (fracture/contusion/synovitis/ACL/MCL all large losses); crop placement 15-20 mm high in ~40% of studies (frame is FOV-centred).
  Next formulations: piopio (+ whole-knee tokens; built + CPU-smoked, staged), kokopu (per-study localisation), larger crops (96 mm).
  huia folds 1-4 started 06:04 under the launch script (decision on swapping to piopio is the user's at ~07:00).
- 2026-10-13 07:22 Queue change (no user reply to the 07:00 decision prompt; CLAUDE.md "take a plan covering all directions"): huia-f1
  paused at epoch 15 (best 0.8350; resume.pt kept), queue v34m = piopio f0 (huia + whole-knee context) -> ruru f1-4 + merge ->
  huia folds 1-4 resume + merge -> saddleback f0 -> fillers. piopio f0 started 07:23 (4.4 GB). No Kaggle submissions after 07:00.
- 2026-10-13 11:43 `piopio` fold 0 done = huia + WHOLE context (full-FOV dualstage_24sl_336px triplets resized to 224 as a 7th compartment,
  xview XYZ, learnable bias init 0; `--whole-context 1 --whole-jitter 3`): BEST **0.8641 @ep29** (train 0.9539), early stop ep39; **k8 0.8649**.
  ~6.6 min/epoch, 3.7 GB. vs huia f0 (k8 0.8600) **+0.0049**; vs indri f0 k16 0.8833 **−0.0184**. hard(79)/typical(802) 0.7256/0.8771
  (huia 0.7191/0.8721; indri 0.7555/0.8949). vs huia per-label: Fracture +0.042, Synovitis +0.020, Contusion +0.011, Lateral OA +0.009,
  Lateral Meniscus +0.008, MCL +0.002; **ACL −0.026**, PF OA −0.010, Baker's −0.004 — the predicted global findings improved, but ACL (the
  notch-routed finding) got worse with whole-knee tokens available. Per-study vs huia 361/352 (+0.0007); vs indri 307/419. Blend check
  (fold 0, rank): indri + piopio w0.2 0.8849 (+0.0016 vs indri), w0.3 0.8845. Same underfit signature as huia early (train≈val at ep7).
  Next: ACL bias toward NOTCH stronger / exclude WHOLE from ACL's query; the nn-forensics component-overfit test (can the Spirit model
  overfit 64 studies?) to separate optimisation from information; kokopu localisation; larger crops.
- 2026-10-13 15:48/15:54 **[RURU-F0-K16] (57144096) and [INDRI-F0-K16] (57144267) SUBMITTED** (user OK ~15:40): matched single-fold pair, one
  k16 view, batch=2; both 3-study gates OK (member found, fingerprint ok, 0 nulls, no traceback). Code dataset re-versioned 15:44 with the
  ViT-Adapter deploy path; new dataset rsna-knee-ruru-weights. Read: ruru − indri on the same fold (local holdout k16 0.8865 vs 0.8833).
  Chain bug fixed: listed() grepped the tag anywhere in descriptions, so the RURU message ("Pair with [INDRI-F0-K16]") made the indri chain
  report 'already listed'; indri submitted manually; listed() now matches the tag at the start of the description only.
- 2026-10-13 ~17:00 **Spirit diagnosis (CPU forensics; no GPU, no scores)** — full write-up in NEXT_STEPS_spirit_faithful.md "Diagnosis
  2026-10-13". huia/piopio are not underfit: train AUC at the val peak 0.942 (huia) vs indri 0.937; the "train≈val at ep7" read compares
  live-train with EMA-holdout (live gaps 0.035 vs indri 0.041). Ranked causes: (1) information budget — 64 mm crops = 24 % of indri's
  in-plane field at only 1.35x its pixel density, 6.8k vs 10.4k tokens/study; losses sit on context findings (Fracture/Synovitis/
  Contusion/ACL/MCL); (2) crop placement — FOV-centred frame puts the joint line at W −16.0 mm (sd 7.9) vs TF centres −2.6: centres above
  the joint in 96 % of studies (median 12.4 mm), tibia in crop median 19.6 mm; per-study Contusion+Fracture loss rises with the offset
  (Spearman +0.065, p 0.04), other labels not; (3) optimisation/capacity cleared (lr groups = indri's, grad norms/clipping alike;
  aggregator memorises 32 studies — and permuted labels — to the soft-target floor on frozen tokens); input sanity cleared.
  Built: joint-line localisation (`--localise jointline`, cache `spirit_crops_v2jl`, 392 s), SpiritNet `--encoder-img/--whole-img 336`,
  `--init-encoder` (indri fold-matched), `--whole-k-train/eval`, `--whole-mask-findings`, `--no-crops`, paired `--final-k-eval 8:16`.
  Defaults byte-identical (data, init, forward, variant vs huia/huia-f1/piopio resume.pt). Staged (NOT launched), priority order:
  `guina` (hybrid: indri input at 336 + localised crops, indri-initialised) > `almiqui` (huia + localisation) > `kiwa` (guina without
  crops, readout control) > `tapir` (guina + ACL barred from WHOLE, conditional). Scripts `outputs/kouprey/<arm>_launch.sh.staged`.
- 2026-10-13 16:2x Spirit diagnosis (agent, verified by me: best-epoch train 0.9424 huia vs 0.9371 indri; both EMA-selected; v2jl cache present):
  underfit = less knee per study (64 mm crops = 24% of indri's FOV) + crops ~12 mm superior to the joint (detector: centre above joint in
  96% of studies, median 12.4 mm); optimisation/capacity/inputs ruled out (aggregator memorises 32 studies). Fixes behind flags; cache
  spirit_crops_v2jl (joint-line localisation). Queue v34n (option A, no user reply ~10 min): guina f0 (hybrid: indri full-FOV 336 + localised
  crops, init indri f0 — note selection leak: indri f0 ckpt was picked on the f0 holdout) after ruru-f1, then ruru f2-4, almiqui, kiwa.
- 2026-10-13 17:19 `ruru-f1` done (ruru recipe, fold 1): BEST **0.8689 @ep24**, early stop ep34; **k16 0.8720, k22 0.8721** (+0.0031/+0.0032 window
  gain, same as fold 0). vs indri-f1 k6 0.8720 @31: **−0.0031 at k6**; indri-f1 k16/k22 not yet measured (queued filler) — matched-k
  comparison pending. Curve: led indri-f1 ep3-19 by +0.001..0.003, then indri kept climbing to ep31 while ruru plateaued at ~0.867.
  Folds so far: f0 +0.0008 (k6) / +0.0032 (k16); f1 −0.0031 (k6). Not a gain claim either way until 5 folds.
- 2026-10-13 17:38 **[INDRI-F0-K16] LB 0.939** (57144267): single-fold offset vs its k16 holdout 0.8833 = +0.0557. Waiting for [RURU-F0-K16]
  (ruru f0 k16 holdout 0.8865): the pair reads ruru − indri on the same fold and view.
- 2026-10-13 17:48 **[RURU-F0-K16] LB 0.943** (57144096) vs **[INDRI-F0-K16] 0.939**: **+0.004 LB on the same fold and view** (local k16 +0.0032).
  First indri-family architecture change that transfers to the LB at single-fold resolution. Offset +0.0565 vs indri's +0.0557.
  Consequence: ruru is a PROMOTION -> ruru folds 2-4 + merge move ahead of the guina screen (CLAUDE.md promotion-priority rule).
- 2026-10-13 18:2x Queue v34p: + kahu (galago wmil-mlp-on-mix recipe + ViT-Adapter, fold 0; ctrl galago f0 0.8629) after the ruru-cv5 merge (user request).
- 2026-10-13 19:4x **Crop-size extensions built + queued (v34q)**: caches `spirit_crops_v3sz` (per-compartment sizes: NOTCH 96 / POST 90 / PF 100 mm @336, MCL coronal strip 64x120 mm), `v3ms` (+128 mm scale), `v3bone` (176 mm coronal+sagittal FS bone views); header-only parity 10/10, old arms byte-identical, CPU smokes pass.
  Knee-size scaling NOT built: T1 vs FS width measures disagree (median 11 mm, r=0.42) by more than the spread they would correct. Arms after saddleback: douc (sizes, hybrid) -> avahi (bone, hybrid) -> guigna (sizes, crop-only) -> mirza (2-scale, crop-only) -> cusimanse (bone, crop-only) -> mhorr (128 mm, hybrid). Controls guina / almiqui. guigna/cusimanse confound: 336 dynamic pos-embed vs almiqui's 224 static.
- 2026-10-13 23:2x **Tonight's 3 submissions (user-approved), pushed before the 03:00 EEST reset:**
  [LOIND-K16] loris x5 k16 (0.5) + indri x5 k10 (0.5), 210 units T4x2, pre-reg 0.949-0.952 (two strongest singles, near-equal offsets: variance-reduction blend);
  [INDRI-TRI-K16] INDRI-TRI with indri at k16 (batch 2), 140 units, pre-reg 0.948-0.950;
  [RURU-X3-K16] ruru folds 0,1,2 at k16 batch 2, 48 units, pre-reg 0.945-0.947 (first multi-member ruru).
  k22 NOT submitted: k16->k22 is +0.0002..+0.0004 local on every model measured (below LB resolution). Queue v34r adds ruru-full (full-data x1, SWA 19-27) after the ruru-cv5 merge.
- 2026-10-13 23:39 **ruru fold 2 done** (indri + ViT-Adapter, mix labels, seed 2026): best k6 **0.8943 @ep23** (train 0.9273), last ep33, curve peaked 23 then slid in step with indri;
  k16 **0.8969** / k22 **0.8971**; hard 0.7297 / typical 0.9070 (k6). Control indri-f2 k6 0.8948 @24, hard 0.7287, typical 0.9075 (indri-f2 k16/k22 not yet measured; queued).
  Per-label k6 ruru vs indri: MCL 0.8662 vs 0.8630, Lateral Meniscus 0.8724 vs 0.8812, Fracture 0.9263 vs 0.9256, ACL 0.9129 vs 0.9032. Per-study rank-error: 359 helped / 362 hurt.
  Read: k6 tie (−0.0005); k6->k16 +0.0026 on ruru (fold 0 +0.0030; indri f0 +0.0006), i.e. ruru gains more from extra windows again. 3/5 folds: k6 f0 +0.0008, f1 −0.0031, f2 −0.0005.
- 2026-10-13 23:29 / 23:35 **[INDRI-TRI-K16]** and **[LOIND-K16]** SUBMITTED (gates OK). [RURU-X3-K16] packaged (3 members, fingerprints), dataset versioned, kernel pushed 23:41.
- 2026-10-14 02:50 **[RURU-X3-K16] LB 0.948** (ruru folds 0-2, one k16 view, batch 2, 48 units): above the pre-registered 0.945-0.947 band, +0.001 over INDRI-K16 x5 (0.947) with 3 of 5 members.
  3-fold pooled rank OOF at k16 0.8851 -> implied offset +0.0629. The single-fold step (ruru f0 0.943 vs indri f0 0.939) survives averaging. ruru x5 (folds 3-4 training, merge ~11:30) is next on the promotion chain.
- 2026-10-14 05:06 **ruru fold 3 done**: best k6 **0.8803 @ep23** (train 0.9263), last ep33; k16 **0.8830** / k22 **0.8837**; hard 0.7298 / typical 0.8941 (k6).
  Control indri-f3 k6 0.8783 @24, hard 0.7304, typical 0.8917. Per-label k6 ruru vs indri: MCL 0.8753 vs 0.8606, Lateral Meniscus 0.8650 vs 0.8841, Fracture 0.8748 vs 0.8713.
  4/5 folds k6 deltas: +0.0008 / −0.0031 / −0.0005 / +0.0020 (mean −0.0002). k6->k16 on ruru: +0.0030 / +0.0031 / +0.0026 / +0.0027. Lateral Meniscus is lower on ruru on 3 of 4 folds (f2 −0.009, f3 −0.019): a consistent per-label cost to look at.
- 2026-10-14 05:2x **[RURU-X5-K16] armed** (promotion slot 1): rx5 waits for ruru-f4, packages folds 0-4 (fingerprints), versions rsna-knee-ruru-weights, gated submit. ONE k16 view, batch 2, 80 units on T4x2 (~2.4 h). PRE-REGISTERED LB 0.949-0.951 (x3 = 0.948; x5 adds ~+0.001..0.003). TTA/ensemble slots chosen after LOIND-K16 lands.
- 2026-10-14 05:35 **[INDRI-TRI-K16] LB 0.949** (indri x5 k16 0.40 + phascogale 0.30 + wmil 0.30, batch 2, 140 units): +0.001 over INDRI-TRI (k6 indri, 0.948), inside the pre-registered 0.948-0.950; ties the best LB (LORIS-TRI 0.949, LORIS-K16 0.949). The k16 read transfers inside a blend too.
- 2026-10-14 06:06 **[LOIND-K16] LB 0.949** (loris x5 k16 0.5 + indri x5 k10 0.5): bottom of the pre-registered 0.949-0.952; equals LORIS-K16 solo. Now four distinct systems sit at 0.949 (LORIS-TRI, LORIS-K16, INDRI-TRI-K16, LOIND-K16): blends of what we have are not moving past 0.949 at LB resolution. The next lever is a stronger MEMBER (ruru x5; RURU-X3-K16 already 0.948 with 3 folds), not another blend.
  Ensemble slot for ruru x5: TRI template with ruru at k16 (INDRI-TRI-K16's recipe with indri -> ruru), since k16-in-TRI was +0.001 for indri.
- 2026-10-14 09:3x **[RURU-TRI-K16] armed** (promotion ensemble slot): ruru x5 k16 0.40 + phascogale 0.30 + wmil 0.30, batch 2, 140 units; starts when the ruru x5 dataset is ready (parallel to the solo). PRE-REGISTERED 0.949-0.951.
- 2026-10-14 11:09 **ruru-cv5 merged (5/5 folds)**: CV 0.8823 ± 0.0082, **OOF(rank) k6 0.8820 = indri x5 k6 OOF 0.8820** (hard 0.7255 vs 0.7294, typical 0.8956 vs 0.8957). Best epochs [23,24,23,23,27].
  **k16 OOF 0.8845 / k22 0.8846** (hard 0.7292 / 0.7299). indri x5 k16 OOF still unmeasured (indri f1-4 k16 evals queued) -> the matched k16 comparison is pending; only indri f0 has k16 (0.8833 vs ruru f0 0.8865).
  Per-fold k6 delta vs indri: +0.0008 / −0.0031 / −0.0005 / +0.0020 / +0.0002 (mean −0.0001): **no local k6 gain on 5-fold OOF**. ruru gains more from extra windows (k6->k16 +0.0025 OOF; indri f0 +0.0006).
  Per-label at k6 (ruru vs indri): PF OA +0.0023, Medial Meniscus +0.0022, Fracture +0.0022, Lateral Meniscus −0.0025, Synovitis −0.0026, MCL −0.0020.
  LB so far: RURU-F0-K16 0.943 vs INDRI-F0-K16 0.939; RURU-X3-K16 0.948 vs INDRI-K16 x5 0.947. [RURU-X5-K16] pushed 11:11; [RURU-TRI-K16] follows.
- 2026-10-14 11:3x [RURU-X5-K16] SUBMITTED 11:22, [RURU-TRI-K16] SUBMITTED 11:29. **[RURU-X5-TTA]** (promotion slot 2): ruru x5 k-only TTA [(16),(10)], batch 2, 130 units T4x2; PRE-REGISTERED 0.949-0.951.
- 2026-10-14 11:4x Queue v34s: after the Spirit arms (user: 'queue it after spirit bomb') -> window-MIL on mix x5 (kahu x5 if kahu f0 > galago f0 0.8629, else galago f1-4) -> potto x5 (phascogale recipe on mix). Purpose: retrain the 0.60 of the TRI template still on v2 labels (mix twins beat v2 twins by +0.001..0.002 on the LB).
- 2026-10-14 15:2x **[RURU-FULL-K16] armed** (slot 4): ruru full-data x1 (SWA EMA 19-27), new dataset rsna-knee-rurufull-weights, ONE k16 view, batch 2, 16 units; PRE-REGISTERED 0.946-0.949 (full-data x1 ≈ x5 − 0.002..0.003 on wmil/bharal).
- 2026-10-14 15:48 **[RURU-X5-K16] LB 0.948** (pre-reg 0.949-0.951, MISSED by 0.001): = RURU-X3-K16 (0.948), +0.001 over INDRI-K16 x5 (0.947). Offset vs ruru-cv5 k16 OOF 0.8845 = +0.0635; vs k6 OOF 0.8820 = +0.0660 (indri K16 vs its k6 OOF +0.0650).
  Read: the adapter is worth ~+0.001 on the LB at x5 (0.948 vs 0.947), consistent with the 5-fold local tie at k6; folds 3-4 added nothing over x3. RURU-TRI-K16 and RURU-X5-TTA still pending.
- 2026-10-14 17:30 **[RURU-TRI-K16] LB 0.949** (ruru k16 0.40 + phascogale 0.30 + wmil 0.30): bottom of the pre-registered 0.949-0.951; = INDRI-TRI-K16. Fifth distinct system at 0.949. The ruru-for-indri swap is invisible inside the TRI, as the solo's +0.001 predicted.
  Read: the 0.40 member is no longer the binding constraint of the TRI; the 0.60 still on v2 labels (phascogale, wmil) is the untested part -> the queued mix retrains (wmil-mix x5, potto x5) are the next TRI lever.
- 2026-10-14 18:21 **[RURU-FULL-K16] LB 0.947** (ruru full-data x1, SWA EMA 19-27, k16, 16 units): inside the pre-registered 0.946-0.949. −0.001 vs ruru x5 (0.948), = indri x5 k16 (0.947). Best single-model LB; full-data x1 recovers all but 0.001 of x5 here (wmil −0.003, bharal −0.002). Efficiency-prize candidate (1 member, 16 triplets).
- 2026-10-14 18:28 **[RURU-X5-TTA] LB 0.946** (ruru x5, views k16 + k10, 130 units): below the pre-registered 0.949-0.951, **−0.002 vs the single k16 view (RURU-X5-K16 0.948)**. Mixing a lower-k view into k16 dilutes it. Consistent with LORIS: K16 0.949 > TTA k10+k6 0.948. Rule: at k16, ship one k16 view (more windows in ONE view, not more views).
- 2026-10-14 20:0x **kahu fold 0 done** (galago window-MIL recipe on mix + ViT-Adapter): best k6 **0.8609 @ep25** (train 0.9576), last ep35; k16 0.8651 / k22 0.8642; hard 0.7300 / typical 0.8717. Control galago f0 k6 0.8629 @20 (hard 0.7256 / typ 0.8738; galago has no k16 read).
  Per-label k6 kahu vs galago: MCL 0.8254 vs 0.8450 (−0.020), Lateral Meniscus 0.8729 vs 0.8633 (+0.010), Fracture 0.9134 vs 0.9106, ACL 0.8249 vs 0.8176. Same trade pattern as ruru vs indri (MCL down, LatMen / hard up).
  Gate (k6 > 0.8629) NOT met -> WMIL-MIX x5 = galago f1-4 (plain window-MIL on mix). Not a verdict on the adapter for wmil: k16 unmatched, one fold.
- 2026-10-14 20:07 indri-f1 k16 0.8757 (ruru-f1 k16 0.8720: −0.0037 on fold 1 at matched k16).
- 2026-10-14 20:4x **Matched k16/k22 5-fold OOF, ruru vs indri** (indri-keval f0-4 done): **k16 OOF ruru 0.8845 vs indri 0.8842 (+0.0003)**; k22 0.8846 vs 0.8845 (+0.0001). Hard cohort ruru 0.7292 vs indri 0.7331 (−0.0039 at k16). Per-fold k16 ruru−indri: +0.0033 / −0.0037 / −0.0010 / +0.0029 / −0.0007 (2/5 positive).
  **Verdict on local 5-fold OOF: the ViT-Adapter is a tie with indri at k6, k16 and k22**, with a slightly worse hard cohort. LB: +0.001 (x5 0.948 vs 0.947). Indri's own k6->k16 OOF gain is +0.0022 (0.8820 -> 0.8842), ruru's +0.0025 — the "ruru gains more from windows" reading from fold 0 does not hold on 5 folds.
- 2026-10-14 22:0x guina f0 DIVERGING at the one-cycle LR peak (loss 0.354->0.519, clipped 21/36, train 0.935->0.845); best.pt kept @ep5 0.8753. Plumbing failure, not a verdict; retry with no re-warm + encoder LR/5 staged in NEXT_STEPS_spirit_faithful.md.
- 2026-10-14 22:4x **Queue v34t + no-re-warm schedule**: train_spirit_folds.py gains `--lr-schedule {onecycle (default, unchanged; configs byte-identical), cosine}` + `--lr-start-frac` (cosine = no warmup, start at lr*frac, decay to 0). New arm **kakariki** = guina + `--lr-schedule cosine --lr-start-frac 0.3` (runs right after guina). kiwa/douc/avahi/mhorr (all init from indri) switched to the same schedule so they compare against kakariki, not against a diverged guina. huia/piopio/almiqui/guigna/mirza/cusimanse (scratch-init) keep onecycle.
- 2026-10-14 23:3x **[LORIS-TRI-K16] armed** (Oct 14 slot 5, user: 'promote one last submission for today'): LORIS-TRI with loris at ONE k16 view (0.40) + phascogale (0.30) + wmil (0.30), 220 units T4x2 (~6.5 h projected). PRE-REGISTERED 0.949-0.951 (INDRI-TRI 0.948 -> INDRI-TRI-K16 0.949).
- 2026-10-14 23:24 **guina fold 0 done** (Spirit hybrid, one-cycle; DIVERGED from ep7): best **0.8753 @ep5** (train 0.9209), last ep15 (val 0.7755, train 0.6092); final reads on the ep5 checkpoint: k8w16 **0.8766**, k8w22 **0.8771**; hard 0.7545 / typical 0.8855.
  Control indri f0: k6 0.8827 / k16 0.8833 (hard 0.7536 / typ 0.8944). Delta at k16-equivalent −0.0067; hard +0.0009.
  Per-label (k4) guina vs indri k6: ACL 0.8931 vs 0.9116 (−0.018), MCL 0.8507 vs 0.8590, Lateral Meniscus 0.8856 vs 0.8943, Fracture 0.8876 vs 0.9200 (−0.032), Contusion 0.8673 vs 0.8768, Synovitis 0.8475 vs 0.8776 (−0.030).
  Read: an under-trained ep5 snapshot of a run that then diverged -> NOT a verdict on the hybrid. ACL trails by > 0.01 (tapir trigger) but every label trails, consistent with the encoder being disturbed rather than ACL-specific; tapir decision deferred to kakariki (same model, no-re-warm schedule). Selection-leak caveat (indri f0 ckpt picked on f0) makes any guina>indri result optimistic.
- 2026-10-14 23:29 **[LORIS-TRI-K16] SUBMITTED** (Oct 14 slot 5; gate OK; pre-reg 0.949-0.951).
- 2026-10-15 02:30 **kakariki fold 0 done** (= guina + cosine-from-0.3x, no LR re-warm): STABLE (no divergence) but best **0.8758 @ep5** (train 0.9495), last ep15 (val 0.8680, train 0.9772, gap 0.109); k8w16 **0.8766** / k8w22 **0.8767**; hard 0.7458 / typical 0.8865.
  = guina at k16 (0.8766) to 4 decimals; −0.0067 vs indri f0 k16 0.8833. Per-label k8w16 vs indri k16: ACL 0.8946 vs 0.9116 (−0.017), MCL 0.8452 vs 0.8596, Lateral Meniscus 0.8950 vs 0.8974, Fracture 0.9046 vs 0.9190, Contusion 0.8686 vs 0.8761, Synovitis 0.8444 vs 0.8777 (−0.033).
  Read: the schedule fix removed the divergence but not the plateau; the hybrid peaks at ep5 and then memorises (train 0.98). Both runs land at 0.8766, so the ceiling is the formulation, not the LR. kiwa (same init + schedule, NO crops) decides whether the crops cost the ~0.007 or the re-training of indri's head does. ACL tapir trigger (> 0.01 deficit) deferred to kiwa: if kiwa also loses ACL/Synovitis, the deficit is re-training, not crops.
- 2026-10-15 05:21 **almiqui fold 0 done** (crop-only Spirit = huia + joint-line localisation, one-cycle): best **0.8617 @ep24** (train 0.9168), last ep34; k8 **0.8619**; hard 0.7229 / typical 0.8732 (k8).
  Control huia f0: 0.8592 @27 / k8 0.8600 (hard 0.7191 / typ 0.8721). Delta k8 **+0.0019** (inside the ~0.002 fold-0 floor).
  Per-label k8 almiqui vs huia: Lateral Meniscus 0.8950 vs 0.8710 (+0.024), Fracture 0.9055 vs 0.8645 (+0.041), Contusion 0.8529 vs 0.8347 (+0.018), ACL 0.8497 vs 0.8740 (−0.024), MCL 0.8327 vs 0.8279, Synovitis 0.8262 vs 0.8308.
  Read: moving the crops onto the joint line helps exactly the labels the old crops cut off (tibial plateau: Lateral Meniscus, Fracture, Contusion) and costs ACL (notch crop now sits lower). Macro tie on one fold; the per-label shift is the real signal. Crop-only remains far below indri (0.8827).
- 2026-10-15 06:00 **[LORIS-TRI-K16] LB 0.950 — NEW BEST** (loris x5 k16 0.40 + phascogale 0.30 + wmil 0.30, 220 units T4x2): inside the pre-registered 0.949-0.951; +0.001 over LORIS-TRI (0.949). Second time the k16 read inside the TRI added +0.001 (INDRI-TRI 0.948 -> 0.949). 220 units completed within the 9 h cap.
  Next: mix-retrained phascogale/wmil (potto x5, galago x5) in this template -> LORIS-TRI-K16-MIX; also the 0.40 slot could take ruru k16 (tied with indri) or loris+ruru.
- 2026-10-15 06:51 **kiwa fold 0 done** (= kakariki WITHOUT crops: indri-init full view 336 in the Spirit pipeline, cosine no-re-warm): best **0.8732 @ep2** (train 0.9336), last ep12 (val 0.8675, train 0.9768); k4w16 **0.8755** / k4w22 **0.8757**; hard 0.7519 / typical 0.8867 (w16).
  vs kakariki (with crops) k8w16 0.8766: crops = +0.0011 (noise floor). vs indri f0 k16 0.8833: **−0.0078**. Per-label w16 kiwa vs indri: ACL 0.9021 vs 0.9116, MCL 0.8554 vs 0.8596, Lateral Meniscus 0.8939 vs 0.8974, Fracture 0.9009 vs 0.9190, Contusion 0.8580 vs 0.8761, Synovitis 0.8405 vs 0.8777 (−0.037).
  **Verdict on the decomposition: the hybrid's ~0.007 deficit is NOT the crops — it is re-training indri's converged encoder inside the Spirit pipeline (new aggregator/head, peaks at ep2 then memorises).** Crops add ~+0.001 (and cost ACL −0.0075 vs kiwa). tapir (ACL masking) NOT run: the ACL deficit is mostly re-training (kiwa ACL also −0.010 vs indri).
  Next formulation (staged, not built): FREEZE indri (encoder + its own head) and add only a zero-init residual crop branch on its logits, so the model starts at indri exactly and the crops can only add (Spirit-as-residual).
- 2026-10-15 08:4x **muriqui armed (user OK)**: Spirit-as-residual fold 0 (frozen indri f0 logits + zero-init gated crop branch on v2jl crops, mix labels; CPU-verified init == indri bitwise). Runs inside douc's queue step BEFORE douc (douc_launch.sh wrapper; original douc_launch.orig.sh), i.e. right after saddleback. Controls: indri f0 k16 0.8833 / k22 0.8835; kakariki k8w16 0.8766. surili (v3sz) stays staged pending muriqui's gate behaviour.
- 2026-10-15 10:03 **saddleback fold 0 done** (DINOv3 ConvNeXt-B @384 on the CNN recipe (CNNB+CNX3 = loris recipe with the CoAtNet encoder swapped), mix labels, seed 2026): best **0.8757 @ep19** (train 0.9513), last ep29 val 0.8645 / train 0.9855 (early stop); k16 **0.8776**, k22 **0.8781**; hard/typical k6 0.7439/0.8863, k16 0.7418/0.8888.
  vs loris f0 (CoAtNet, same recipe): k6 0.8767 / k16 0.8800 / k22 0.8802, hard k16 0.7449 -> saddleback −0.0010 (k6) / −0.0024 (k16) / −0.0021 (k22), inside the ~0.002 fold-0 replica floor at k6. Curves track epoch-for-epoch (both peak ep19). Per-label k16 vs loris k16: MCL +0.015, ACL +0.005, PF OA +0.005, Lateral Meniscus +0.003; Baker's −0.018, Contusion −0.014, Synovitis −0.012, Medial Meniscus −0.010.
  Reading: a pure-conv DINOv3 backbone matches CoAtNet locally on fold 0 (one fold, no gain claim). Value = a THIRD encoder family whose LB offset is unmeasured -> [SADDLEBACK-F0-MIX] (approved).
  **PRE-REGISTERED [SADDLEBACK-F0-MIX]** (1 member, ONE k16 view, batch 2, est. 19-32 units ~1.1-1.9 h): loris f0 k6 LB 0.941 (single-fold offset +0.0643); saddleback is −0.0010 at k6 and k16 adds ~+0.002 locally -> point **0.941**, band **0.938-0.944**. >= 0.943 = ConvNeXt offset >= CoAtNet's (blend/x5 candidate); <= 0.938 = smaller offset.
- 2026-10-15 11:3x **muriqui fold 0 done** (Spirit-as-residual: frozen indri f0 logits + zero-init per-finding gate x crop branch on v2jl crops, base on TRAIN studies = indri f0's own member = in-sample (cache mode), mix labels): best 0.8827 @ep4 (train 0.9482), early stop ep14; k8w16 **0.8833** / k8w22 **0.8835** = indri f0 k16/k22 exactly (0.8833 / 0.8835); hard 0.7536. Gate mean 0.0019 -> ~0.001 throughout (absmax ~0.02-0.027).
  **Plumbing finding, not a verdict on crops:** the residual never opened because the train base is in-sample: indri f0 member on fold-0 train studies AUC 0.9316 vs indri's genuine OOF on the same studies 0.8823 (models/indri-cv5/oof.csv) -> residual target carries ~no signal. nn-forensics: init-equivalence (bitwise), gradient isolation (indri 0 grad), eval-path (deploy predict = holdout) all cleared on CPU; failure = target/base leakage of the training signal.
  Next formulation (staged, needs user OK to queue): **whio** = muriqui with --residual-base-train oof (each train study's base from the indri member of the fold that holds it out; holdout base unchanged), outputs/kouprey/whio_launch.sh.staged, ~6 min cache + ~5 min/epoch.
- 2026-10-15 11:59 **[SADDLEBACK-F0-MIX] LB 0.942** (saddleback fold 0 only, DINOv3 ConvNeXt-B on loris's CNN recipe, mix labels, one k16 view, batch 2): inside the pre-registered 0.938-0.944 (point 0.941). Single-fold offset +0.0644 vs the k16 holdout (0.8776), +0.0663 vs k6 (0.8757). Compare: loris f0 0.941 (+0.0643 vs k6), indri f0 k16 0.939 (+0.0557), ruru f0 k16 0.943 (+0.0565).
  Reading: the pure-conv DINOv3 encoder has a CNN-family offset (~CoAtNet's), ~0.008 above DINOv2's -> it reaches 0.942 from a holdout 0.0057 below ruru's. With the offset measured it is blend-eligible. Natural next: saddleback x5 (4 more folds ~4 h each) -> solo/k16 and a TRI/QUAD with loris (two CNN-family members, same offset class).
- 2026-10-15 15:02 **douc fold 0 done** (kakariki recipe — indri-init hybrid full view + crops, cosine 0.3x no re-warm — with the v3sz per-compartment-size crops instead of v2jl): best 0.8764 @ep3 (train 0.9382), early stop ep13 (val 0.8697, train 0.9770); k8w16 **0.8779** / k8w22 **0.8781**; hard/typical (w16) 0.7488/0.8896.
  vs kakariki (v2jl) k8w16 0.8766: +0.0013 (inside fold-0 replica floor ~0.002); vs indri f0 k16 0.8833: −0.0054. Per-label w16 vs kakariki: MCL +0.018, ACL +0.008, Contusion +0.005, LatMen +0.003, Synovitis −0.007, Fracture −0.010; vs indri: Synovitis −0.040, Fracture −0.024, ACL −0.009 (the re-training signature seen in kiwa/kakariki).
  Reading: compartment-sized crops are the best hybrid crop layout so far (MCL/ACL up) but cannot lift the re-training ceiling (kiwa no-crops 0.8755 / kakariki 0.8766 / douc 0.8779 vs indri 0.8833). Best use of v3sz = whio/surili-style frozen-indri residual with an OOF base (staged, user decision pending).
- 2026-10-15 15:3x **whio armed (user OK)**: Spirit-as-residual fold 0 with --residual-base-train oof (each train study's base = indri member of the fold that holds it out; holdout base = indri f0), v2jl crops, mix labels; runs inside guigna's queue step BEFORE guigna (guigna_launch.sh wrapper, original guigna_launch.orig.sh), i.e. right after avahi (~18:00). Pass read: gate mean >> 0.001 and k8w16 > indri f0 k16 0.8833 by >= ~0.002. ruru-base port being built on CPU (user OK) for the follow-up.
- 2026-10-15 16:3x **Label-trust tables built (CPU, user request; NOT trained, NOT queued)** — `scripts/build_label_trust_tables.py`:
  `cache/labels_dsimg_v1` = Dawid-Skene, text = ONE joint rater over (v2 grade x JEV bin) so the two correlated LLM reads are not two votes,
  image = indri-cv5 OOF deciles; `cache/labels_softboot_b08` = 0.8 mix + 0.2 isotonic(OOF rank). Built for holdout fold 0 (fold-0 rows = mix,
  fit on folds 1-4). dsimg vs mix: mean |d| 0.161, 31 % cells moved > 0.2, target mean 0.3445 -> 0.2957, bimodal posterior; softboot |d| 0.030.
  Gold-46 (not used): mix 0.8955, dsimg 0.916, softboot 0.912. Leak: indri-cv5 members 1-4 trained on fold 0 -> fold-0 holdout read optimistic,
  LB unaffected. Staged arms tsessebe (dsimg) / beisa (softboot), gelada command, LB bar vs 0.940 at +0.003. Plan: NEXT_STEPS_label_trust.md.
- 2026-10-15 ~17:00 **Model-gate signal check (user plan item 1; docs/gate_signal_2026-10-15.md)**: TRI k16 (loris 0.40 / phascogale 0.30 / wmil 0.30) OOF 0.8859 (folds 0.8872/0.8738/0.8982/0.8844/0.8876; hard 0.7280). Step 0 "which model is right" (per-cell AUC contribution, GBM nested over frozen folds vs 20 study-level shuffles): metadata = SIGNAL but weak (weighted AUC 0.549-0.570 vs shuffled 0.533-0.538, p=1/21, max MI ~0.007 bits); disagreement proxies (k-view spread, |loris−indri|, confidence) = NO SIGNAL as a gate (label-from-score leakage when weighted; test-time 5-member spread is a different quantity). Arms vs TRI: C disagreement weighting −0.0001..−0.0086, 0/5 folds; A per-finding shrunk weights +0.0009 5/5 (paired t p=0.013, Wilcoxon 0.062; global reweight alone +0.0008 -> per-finding part ~+0.0001); B metadata gate +0.0006..+0.0017 (metadata-shuffled control still +0.0003..+0.0012 -> metadata worth ~+0.0005..0.0009; mostly 'more loris weight', static 0.50/0.30/0.20 = +0.0008); F = same as A/B (96% of cells agree). None clears the bar (5/5 and >= +0.002) -> no gate built (user rule). Note: D/E were scoped from an assumed definition, not the user's (D = model x series gate / cross-model attention; E = head on concatenated OOF features). DICOM PatientID unique per study (no patient leak).
- 2026-10-15 18:47 **avahi fold 0 done** (kakariki/douc hybrid recipe with v3bone bone-sized crops): best 0.8745 @ep6 (train 0.9547), early stop ep16 (val 0.8652, train 0.9792); k8w16 **0.8757** / k8w22 **0.8761**; hard/typical (w16) 0.7514/0.8854.
  vs douc (v3sz) k8w16 0.8779: −0.0022; vs kakariki 0.8766: −0.0009; vs indri f0 k16 0.8833: −0.0076. Per-label w16 vs douc: MCL −0.022, Fracture −0.013, LatMen −0.007, Synovitis +0.013, ACL +0.001.
  Reading: the three crop layouts on the re-trained hybrid land in a 0.002 band (douc 0.8779 > kakariki 0.8766 > avahi 0.8757 > kiwa no-crops 0.8755); compartment-sized crops are the best layout (MCL), bone-sized lose MCL. Ceiling remains re-training (−0.005..−0.008 vs indri). Next lever is the frozen-base residual (whio running 18:48, OOF base).
  Queue: handoff v34t -> v34u at 18:48 clean (v34t loop + guigna wrapper killed by PID, whio_launch kept, guigna never started).
- 2026-10-15 21:09 **whio fold 0 done** (Spirit-as-residual with OOF indri base on train studies, gate init 0 = 'gate0'): best 0.8827 @ep16 (train 0.89995), early stop ep26; k8w16 **0.8833** / k8w22 **0.8835** = indri f0 exactly; hard 0.7553 (k8w16). Train AUC flat 0.8996-0.9001 for 26 epochs; gate mean drifted −0.004..−0.007, absmax 0.026 -> 0.038.
  OOF base worked as intended (train 0.90 vs muriqui's in-sample 0.948 -> real residual signal), but learning is SECOND-ORDER under gate0 (dL/d delta ∝ g≈0, g's gradient has no consistent sign) -> logits never move. nn-forensics: grad-flow check cleared the diagnosis (CPU: step-0 grads only on res_gate 0.012; encoder 1.8e-4 at step 1). Plumbing result, not a verdict on crops.
  Fix staged: **tuturuatu** = whio + --residual-init head0 (gate=1, delta last layer zero -> still bitwise = indri at step 0, encoder grad 9.0e-3 at step 1, CPU smoke train AUC moves); karure = same on ruru base. Placement awaits user OK.
- 2026-10-15 23:17 **galago fold 1 done** (window-MIL wmil-mlp recipe on v2/JEV mix, promotion for the mix-retrained TRI): best 0.8502 @ep30 (train 0.9682), early stop ep40 (val 0.8437, train 0.9838); k16 0.8543 / k22 0.8536; hard/typical k6 0.6676/0.8684 (k16 0.6823/0.8708). vs wmil-mlp-cv5 fold 1 k6 0.8485 (hard 0.6609 / typ 0.8677): +0.0017 / hard +0.0067 — one fold, inside window-MIL's ±0.005 epoch noise; merge decides.
- 2026-10-16 00:4x **PRE-REGISTERED reweight pair of LORIS-TRI-K16 (0.950)** (user: "use today's slots for something useful, I approve everything"; same weights datasets/views/220 units, only blend weights change):
  [LORIS-TRI-K16-W532] loris 0.50 / phascogale 0.30 / wmil 0.20 — the direction the local gate analysis favoured (static 0.50/0.30/0.20 = +0.0008 OOF vs TRI). [LORIS-TRI-K16-W3525] loris 0.35 / phascogale 0.25 / wmil 0.40 — the direction the offset rule favours (wmil offset +0.0763 > loris ~+0.068).
  Expectation: both 0.949-0.951 (LB resolution 0.001; blends have been insensitive to member swaps). Read: whichever differs from 0.950 by >= 0.001 tells which way blend weight should move for the final; equal = weights are flat at this resolution.
- 2026-10-16 00:5x **tuturuatu armed (user: 'I approve everything from now')**: whio + --residual-init head0 (gate=1, zero last delta layer; first-order learning), OOF indri base, v2jl crops, mix labels; runs inside the label-test step BEFORE tsessebe (labeltest_launch.sh wrapper, original labeltest_launch.orig.sh), i.e. after galago x5 + potto x5. PASS = train AUC moving + k8w16 >= 0.8853 (indri f0 k16 0.8833 + 0.002). Also: Bayesian HPO harness (Optuna TPE + ASHA) on the indri recipe being built (staged), NEXT_STEPS_hpo.md.
- 2026-10-16 01:27 **galago fold 2 done**: best 0.8749 @ep29 (train 0.9619), early stop ep39; k16 0.8761 / k22 0.8748; hard/typical k6 0.6906/0.8885 (k16 0.7068/0.8895). vs wmil-mlp-cv5 fold 2 k6 0.8747 (hard 0.6865 / typ 0.8881): +0.0002 / hard +0.0041. Two folds: f1 +0.0017, f2 +0.0002 vs v2 control (tie, as mix retrains usually read locally).
- 2026-10-16 02:1x **HPO zacatuche armed** (Bayesian search, scripts/hpo_indri.py; NEXT_STEPS_hpo.md): appended to the label-test step after tuturuatu + tsessebe; 30 GPU-h, k_train {4,6}, SHA rungs 4/8/16/32, n_startup 6, top-2 re-run on fold 3; ctrl indri f0 0.8827 (k16 0.8833). Note optuna 5.0 added (uv add --no-sync; uv sync --inexact to keep unlocked packages).
- 2026-10-16 03:19 **galago fold 3 done**: best 0.8647 @ep24 (train 0.9384), early stop ep34; k16 0.8686 / k22 0.8671; hard/typical k6 0.7205/0.8761 (k16 0.7428/0.8787). vs wmil-mlp-cv5 fold 3 k6 0.8587 (hard 0.7182 / typ 0.8722): +0.0060 / hard +0.0023. Folds 1-3 vs v2 control: +0.0017 / +0.0002 / +0.0060 (fold 4 + merge decide).
- 2026-10-16 05:13 **galago-cv5 merged** (window-MIL wmil-mlp recipe on v2/JEV mix): CV **0.8632 ± 0.0079**, OOF(rank) **0.8629**, hard 0.7036 / typical 0.8765; per fold 0.8629/0.8502/0.8749/0.8647/0.8632; best epochs [20,24,25,29,30]. vs wmil-mlp-cv5 (v2): OOF 0.8617, CV 0.8620 ± 0.0085, hard 0.7049 -> **ΔOOF +0.0012, 4/5 folds > 0 (f0 −0.0020, f1 +0.0017, f2 +0.0002, f3 +0.0060, f4 +0.0002)**, hard −0.0013. Inside the noise locally, as every mix retrain has been (they gained +0.001..+0.002 on the LB).
  **PRE-REGISTERED [GALAGO-X5]** (galago x5, k6 single view, 30 units ~1.8 h): offset rule 0.8629 + 0.0763 = 0.9392; v2 twin wmil x5 no-TTA = 0.938 -> point **0.939-0.940**, band 0.937-0.942. >= 0.940 = mix retrain transfers on window-MIL too (feeds LORIS-TRI-K16-MIX).
- 2026-10-16 06:33 **[LORIS-TRI-K16-W532] LB 0.951 — NEW BEST** (loris .50 / phascogale .30 / wmil .20; otherwise identical to LORIS-TRI-K16 0.950): +0.001, top of the pre-registered 0.949-0.951. The reweight toward loris (local gate analysis: +0.0008 OOF) transferred ~1:1 at LB resolution; the offset-rule prediction (favour wmil) did not. W3525 (toward wmil) pending -> if <= 0.950 the direction is confirmed; next: loris 0.60 (W622) and the mix-retrained TRI at 0.50/0.30/0.20.
- 2026-10-16 06:4x **PRE-REGISTERED [LORIS-TRI-K16-W622]** (loris .60 / phasc .25 / wmil .15, same 220 units): follows the W532 +0.001 step. Expectation 0.950-0.952: >= 0.952 = keep moving toward loris; 0.951 = plateau (W532 region optimal at LB resolution); <= 0.950 = overshoot.
- 2026-10-16 06:57 **[LORIS-TRI-K16-W3525] LB 0.949** (loris .35 / phasc .25 / wmil .40): −0.001 vs 0.950 and −0.002 vs W532 (0.951). The pair is monotone: loris weight .35 -> 0.949, .40 -> 0.950, .50 -> 0.951. W622 (.60) pending tests whether it keeps climbing.
- 2026-10-16 07:02 **[GALAGO-X5] LB 0.942** (galago x5 = wmil-mlp recipe on v2/JEV mix, k6, 30 units): top of the pre-registered band; **+0.004 over the v2 twin wmil x5 (0.938)** from +0.0012 OOF -> offset +0.0791 (wmil +0.0763). Largest mix-retrain LB step so far.
  **PRE-REGISTERED [LORIS-TRI-K16-W532-GAL]** (W532 with wmil -> galago: loris .50 / phascogale .30 / galago .20, 220 units): W532 0.951 + galago's +0.004 solo step x 0.20 weight (~+0.001) -> point 0.951-0.952, band 0.950-0.953. >= 0.952 = galago carries into the blend (then the full mix TRI with potto).
- 2026-10-16 09:0x **matuku armed (user: 'I'd move it up yes')**: loris + slice jitter ±3 + grouped series adapters (factor-LoRA r8 on all CoAtNet token-wise blocks; --unfreeze-last 0 = all) on mix labels, fold 0; runs after potto x5, before tuturuatu. Control loris f0 0.8767 / k16 0.8800 / k22 0.8802. Two changes at once (jitter + adapters = 'indri over loris'); kaki (loris + jitter only) is the follow-up to split them if matuku moves. Gate for x5: >= +0.004 at k16.
- 2026-10-16 09:11 **potto fold 0 done** (phascogale recipe on mix): best 0.8715 @ep31, early stop ep41; k16 0.8739 / k22 0.8726; hard/typical k6 0.7401/0.8818. vs phascogale-cv5 fold 0 k6 0.8702 (hard 0.7323 / typ 0.8807): +0.0013 / hard +0.0078. One fold; potto-f1 started 09:11.
- 2026-10-16 (scored while paused) **[LORIS-TRI-K16-W622] LB 0.951** (loris .60 / phasc .25 / wmil .15) = W532 0.951 -> plateau: loris weight .35/.40/.50/.60 -> 0.949/0.950/0.951/0.951. Keep ~.50 for the mix TRI. W532-GAL still pending.
- 2026-10-16 **[LORIS-TRI-K16-W532-GAL] LB 0.951** (loris .50 / phasc .30 / galago .20) = W532 0.951: galago's +0.004 solo gain is invisible at 0.20 weight (expected ~+0.001). Three 0.951s now (W532, W622, W532-GAL). Next lever = potto in phascogale's 0.30 slot (full mix TRI), then the all-in-one / matuku arms. Last Oct 16 slot left unused (no informative candidate before 03:00).
- 2026-10-16 ~15:30 **ALL-IN-ONE arms staged (user: "one network: kahu wmil + adapters + the 3D things", per backbone)** -- ibisbill (DINOv2-B), sunbittern (CoAtNet-RMLP-2 @384), picathartes (DINOv3 ConvNeXt-B @384). Fold 0, 60 ep / patience 10 / --resume, EMA 0.999, v2/JEV mix labels, holdout on v2+gold. Queued in `outputs/kouprey/labeltest_launch.sh` right after matuku, in that order (`outputs/kouprey/<name>_launch.sh`; each aborts if `models/<name>` exists without scores, falls back to batch 2 as `<name>-b2` on OOM, greps Traceback/OOM and that roigrid / adapters were built).
  Composition (all three): window-MIL readout (`--window-mil 1 --window-head mlp --window-topk 32`) + anchored 3D finding queries (`--xv-lq anchor --xv-lq-join add`, alpha learned from 0; geometry from the xv manifest the anchored arms use) + ROI-grid second head (`--xv-lq2 roigrid`, alpha fixed 1, last layer + read_b zero-init) + adapter + EMA + mix. Adapter per backbone: ibisbill = ViT-Adapter (kahu flags: `--vit-adapter 1 --vit-adapter-lr 1e-4 --grad-ckpt`, injectors 0/3/6/9, gamma zero-init) on the galago base (`--unfreeze-last 6 --lr-encoder 8e-6`); sunbittern / picathartes = grouped series adapters (`--factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16`, B zero-init; CoAtNet 56 layers / 3.46M params on the 14 stage-2 TransformerBlock2d, ConvNeXt 66 fc1/fc2 / 4.19M on 33 blocks) on the loris / saddleback recipe (`--encoder-img 384 --unfreeze-last 0 --lr-encoder 3e-5 --grad-ckpt`).
  Plumbing: `apply_factor_lora_adapters` refused window-MIL for every encoder; relaxed to refuse only the ViT block loop (one-condition guard change in `src/dualstage/v2model.py`): on a cnn: encoder the adapters run entirely inside `encoder.forward_tokens`, with row tags built in `forward()` before the readout dispatch. Configs that ran before are unaffected. **Dropped: nothing.** Not added: slice jitter (none of the controls used it; matuku tests it on loris), and factor-LoRA on DINOv2 (ViT-Adapter fills the adapter slot; ViT factor-LoRA + window-MIL stays refused, untested).
  CPU smokes (`--subset-n 8`, 2 ep, production flags incl. grad-ckpt; `outputs/smoke_runs/{ibisbill,sunbittern,picathartes}_smoke`, all registered with `register_folds.py`, memorisation scores only): train AUC moves (ibisbill 0.709->0.716, sunbittern 0.750->0.754, picathartes 0.690->0.727); best.pt + k16/k22 preds written. Probe (scratch, not kept): `infer_v2.build_member` strict-loads every checkpoint and forwards with deploy geometry (predict path OK); with every join reset to init (lq alpha 0, roigrid last layer + read_b 0, VITA gamma 0, factor-LoRA B 0) the logits equal the plain window-MIL model with lq/lq2/VITA ablated **to 0.0 max |dlogit|** on all three. Grad norms (trained smoke weights, synthetic batch): ibisbill encoder 2.0, VITA gamma 2.3e-2 / rest 2.5e-4, win_head 0.26, proj 0.22, lq 8.7e-3, lq alpha 9.9e-2, roigrid 1.5; sunbittern encoder 3.2, flora A 1.1e-2 / B 0.44, win_head 0.23, lq 8.1e-3, lq alpha 1.4e-2, roigrid 1.3; picathartes encoder 0.65, flora A 1.4e-3 / B 6.4e-2, win_head 0.30, lq 7.2e-3, lq alpha 0.15, roigrid 2.0. At init the lq internals and flora A get exactly 0 grad (gated by alpha = 0 / B = 0; first-order alpha / B grads are nonzero, so they open from step 1 -- the bharal recipe, not the residual-gate trap). grad-ckpt on vs off (CNN + factor-LoRA, memory stateful-adapter-checkpointing): max relative grad diff 7.4e-8 / 8.6e-8 on adapter params (one 3e-10-magnitude rel-pos bias aside).
  Memory (CPU fwd/bwd proxy, batch 4, grad-ckpt; absolute GPU peaks of the controls were never logged): activations +2.2% vs kahu, +0.4% vs loris, +1.6% vs saddleback; each arm ~= its control's GPU peak + <0.5 GB. sunbittern is closest to the card limit (loris needs expandable_segments); b2 fallback in place. Epoch estimates: ibisbill ~6.2 min, sunbittern ~11.5 min, picathartes ~7-8.5 min -> fold 0 ~3-3.5 h / 5-6.5 h / 4-5 h.
  Controls and gate (>= +0.004 at k16 over the backbone's control, k22 reported): ibisbill vs galago f0 0.8629 / potto f0 0.8715 / indri f0 k16 0.8833 (also kahu f0 k6 0.8609 / k16 0.8651, the VITA-wmil base); sunbittern vs loris f0 0.8767 / k16 0.8800; picathartes vs saddleback f0 0.8757 / k16 0.8776. Several components change at once, so a pass says "the bundle works", not which part; a miss is a plumbing-test first read (nn-forensics), not a verdict. Watch `xv_lq_alpha` and the roigrid/VITA/flora norms in each curve.
  Kaggle: deployable through `kaggle_v2` / `infer_v2.build_member` (window-MIL, anchor + roigrid share the deploy `xyz/ok` geometry, ViT-Adapter and CNN eval chunking, factor-LoRA wrapped before load) -- needs the code dataset refreshed with today's `v2model.py` guard change for sunbittern / picathartes, and batch=2 at k16. Cost at one k16 view: ibisbill x1 16 / x5 80 units (ruru-class), sunbittern x1 ~32 / x5 ~160 (loris-equivalent, 2xT4), picathartes x1 16 / x5 80; the added heads are negligible next to the encoder.
- 2026-10-16 17:00 **potto fold 1 done** (resumed after the break): best 0.8570 @ep29, early stop ep39; k16 0.8589 / k22 0.8570; hard/typical k6 0.6703/0.8753. vs phascogale-cv5 fold 1 k6 0.8554 (hard 0.6702 / typ 0.8739): +0.0016 / hard +0.0001. Folds 0-1: +0.0013 / +0.0016. potto-f2 started 17:00.
- 2026-10-16 20:10 **potto fold 2 done**: best 0.8844 @ep22, early stop ep32 (last 0.8832); k16 0.8851 / k22 0.8830; hard/typical k6 0.7026/0.8986. vs phascogale-cv5 fold 2 k6 0.8817 (hard 0.7055 / typ 0.8959): +0.0027 / hard −0.0029. Folds 0-2: +0.0013 / +0.0016 / +0.0027 (5-fold verdict pending).
- 2026-10-16 23:30 **potto fold 3 done**: best 0.8691 @ep25, early stop ep35 (last 0.8680); k16 0.8735 / k22 0.8729; hard/typical k6 0.7154/0.8828. vs phascogale-cv5 fold 3 k6 0.8707 (hard 0.7138 / typ 0.8850): −0.0016 / hard +0.0016. Folds 0-3: +0.0013 / +0.0016 / +0.0027 / −0.0016.
- 2026-10-17 03:07 **potto fold 4 done**: best 0.8756 @ep27, early stop ep37 (last 0.8729); vs phascogale-cv5 fold 4 0.8733: +0.0023.
- 2026-10-17 03:07 **MERGED potto-cv5** (phascogale recipe = window-MIL + subset distillation + EMA, retrained on the v2/JEV mix labels; seed/config as phascogale-cv5, `--train-label-table cache/labels_v2jev_mean/...`; eval v2+gold): CV **0.8715 ± 0.0089**, OOF(rank) **0.8712**, hard 0.7115, typical 0.8853, train@best mean 0.9513, best epochs [22,25,27,29,31]. Control phascogale-cv5: CV 0.8702, OOF 0.8699, hard 0.7105, typical 0.8838 -> **+0.0013 OOF, 4/5 folds (fold 3 −0.0016)**; hard +0.0010. Same size as galago's +0.0012 over wmil; not significant at this fold spread. Pre-reg POTTO-X5 solo (offset rule 0.8712 + 0.0711) 0.9423, mix prior 0.942-0.943. TRI-mix (loris k16 .50 + potto .30 + galago .20) blend OOF 0.8868 = W532 blend OOF 0.8868 (delta +0.0000) -> pre-reg 0.951 (prior 0.951-0.953). rpotto.sh launched 03:11.
- 2026-10-17 05:50 **POTTO-X5 (57288693) = LB 0.946** — above the pre-registered 0.942-0.943; +0.005 over the v2 twin phascogale x5 solo (56456903, 0.941). Offset +0.0748 (phascogale +0.0711). Second window-MIL-family mix retrain whose offset rose (galago +0.0791 vs wmil +0.0763): the mix labels transfer beyond their local OOF gain (+0.0013 local -> +0.005 LB). TRI-mix (57289316) still pending; with potto's offset +0.0037 above phascogale's at weight 0.30, the offset rule adds ~+0.001 over the 0.951 pre-reg.
- 2026-10-17 06:25 TRI-mix weight scan (CPU, rank OOF on loris k16 + potto-cv5 + galago-cv5, n=4407): .50/.30/.20 0.8868; .45/.40/.15 0.8865; .40/.40/.20 0.8862; .50/.50/0 0.8854; .40/.50/.10 0.8855; .60/.30/.10 0.8867; .50/.35/.15 0.8868. All reweightings within ±0.0014 locally and within ±0.001 by the raw offset rule -> a potto-heavier reweight is a LOW-information slot; not queued unless TRI-mix (57289316) moves.
- 2026-10-17 09:50 **matuku f0** (loris recipe + slice jitter ±3 + factor-LoRA r8 series adapters, CoAtNet-RMLP-2 @384, mix labels): best 0.8813 @ep22 (train 0.9499), early stop ep32 (last 0.8703, train 0.9864); **k16 0.8835** / k22 0.8837 (loris 0.8802, +0.0035); hard/typical k6 0.7468/0.8931, k16 0.7510/0.8951. vs loris f0: k6 0.8767 (+0.0046), k16 0.8800 (**+0.0035**, gate +0.004 -> BORDERLINE, inconclusive not failed), hard k16 +0.0061, typical +0.0045. Overfits much slower (val@ep24 0.8813 vs loris 0.8720). Next: k22 read, then decide fold-3 replication.
- 2026-10-17 11:00 **LORIS-TRI-K16-MIX (57289316) = LB 0.952 — NEW BEST** (+0.001 over the three 0.951s). Pre-registered 0.951 (prior 0.951-0.953; offset rule ~0.952 after POTTO-X5). Local blend OOF 0.8868 = W532's 0.8868, so the whole step came through the members' larger LB offsets on the mix labels. Code dataset re-version now permitted; deferred until an all-in-one arm passes its gate (nothing to deploy yet).
- 2026-10-17 13:50 **ibisbill f0** (ALL-IN-ONE on DINOv2-B: window-MIL mlp top-32 + anchored 3D queries + ROI-grid second head + ViT-Adapter lr 1e-4 + EMA, mix labels, NO slice jitter / mirror): best 0.8754 @ep19 (train 0.9550), early stop ep29 (last 0.8627, train 0.9835); **k16 0.8784** / k22 0.8780; hard/typical k6 0.7494/0.8846, k16 0.7500/0.8890. vs potto f0 (window-MIL control) 0.8715 (+0.0039 k6); vs indri f0 k6 0.8827 / k16 0.8833 (**−0.0049 at k16**, gate needs +0.004 -> below). Diagnosis (not a verdict): overfits ~2x faster than indri (gap 0.12 vs 0.07 at ep27) and trains without the jitter/mirror augmentations indri/kotuku use -> regularised re-run takahe (adapter lr 1e-5 + jitter ±3 + mirror reorder) queued next.
- 2026-10-17 18:10 **takahe f0** (= ibisbill + ViT-Adapter lr 1e-5 + slice jitter ±3 from ep1 + mirror p0.5 geom reorder; all live in the trainer process): best 0.8779 @ep22 (train 0.9370), early stop ep32 (last 0.8730, train 0.9722); **k16 0.8793** / k22 0.8790; hard/typical k16 0.7507/0.8897. vs ibisbill f0: k6 +0.0025, k16 +0.0009 (≈ tie); train-val gap 0.059 vs 0.092 at ep21-22 and val held a plateau (+0.013 vs ibisbill at ep27-29). vs indri f0 k16 0.8833: −0.0040 -> below gate. Reading: the regularisers fixed the OVERFITTING but not the CEILING -> the all-in-one head stack on DINOv2-B tops out ~0.879 locally; the gap to indri is architectural (window-MIL-based readout; galago/potto 0.863-0.872 vs indri 0.883), not overfitting. Next angle (not killed): offset measurement would be the only way to rank it vs indri (window-MIL offsets are larger), and a CLS-readout variant of the all-in-one stack.
- 2026-10-17 23:55 **PRE-REGISTRATION, Oct 17 slots 3-5** (user: "use our submissions left for today"): three reweights of LORIS-TRI-K16-MIX (0.952; .50/.30/.20 blend OOF 0.8868), same weights datasets, 220 units T4x2 each. Local blend OOF (rank, n=4407): **MIXW442** loris .40 / potto .40 / galago .20 = 0.8862; **MIXW631** .60 / .30 / .10 = 0.8867; **MIXW433** .40 / .30 / .30 = 0.8860. Raw offset rule (loris +0.0683, potto +0.0748, galago +0.0791) moves each by <= +0.001 vs the base; pre-registered **0.951-0.952 for all three** (read-outs at LB resolution: W442/W433 test whether shifting weight onto the larger-offset window-MIL members pays; W631 re-tests the loris plateau with mix partners). Low-information by the 06:25 scan (all within ±0.001); submitted because the slots expire at 03:00 and the user asked.
- 2026-10-18 00:00 **sunbittern f0** (ALL-IN-ONE on CoAtNet-RMLP-2: loris recipe + window-MIL readout + anchored queries + ROI-grid + factor-LoRA + EMA, mix labels, no jitter): best 0.8757 @ep17 (train 0.9434), early stop ep27 (last 0.8660, train 0.9794); **k16 0.8766** / k22 0.8763; hard/typical k16 0.7510/0.8867. vs loris f0 k6 0.8767 (−0.0010), **k16 0.8800 (−0.0034)**, hard k16 +0.0061, typical −0.0039 -> below gate. Components verified training (factor-LoRA B 0.0007->0.0108, lq alpha 0.029->0.067, anchors moved 0.56 mm) -> not a dead-branch bug: on CoAtNet the extra heads add nothing over loris except on the hard cohort. Same finding as ibisbill/takahe: the all-in-one head stack does not beat its single-readout control at fold 0.
- 2026-10-18 04:10 **picathartes f0** (ALL-IN-ONE on DINOv3 ConvNeXt-B: saddleback recipe + window-MIL + anchored queries + ROI-grid + factor-LoRA + EMA, mix, no jitter): best 0.8719 @ep15 (train 0.9272), early stop ep25 (ep24 0.8612, train 0.9789); **k16 0.8733 / k22 0.8731**; hard/typical k16 0.7397/0.8846. vs saddleback f0 k6 0.8757 (−0.0038), **k16 0.8776 (−0.0043)**, k22 0.8781 (−0.0050); hard k16 −0.0042 vs saddleback's 0.7439 k6. Overfits faster than control (gap 0.118 vs 0.099 at ep24). ALL-IN-ONE SUMMARY (fold 0, k16 vs own control): ibisbill −0.0049 (vs indri), takahe −0.0040 (vs indri), sunbittern −0.0034 (vs loris), picathartes −0.0043 (vs saddleback). The window-MIL + anchors + ROI-grid head stack does not beat its single-readout control on any backbone; next angles (not killed): CLS-readout all-in-one; jitter/mirror on CNN variants; LB offset measurement.
- 2026-10-18 05:34 **tuturuatu f0** (= whio with --residual-init head0: frozen indri + residual head on OOF base, gate=1 + zero last layer, mix labels): best 0.8827 @ep6, early stop ep16; **k8w16 0.8833 / k8w22 0.8835**; hard 0.7536, typical 0.8944. = indri f0 exactly (0.8827 / k16 0.8833). Step-0 check exact (max |dp| 1.2e-7). PASS criterion (train moving AND k8w16 >= 0.8853) NOT met: train flat 0.8996-0.8997 all 16 epochs. Mechanism diagnosed: the residual DID get gradient (g_res_gate 0.0046) and the optimizer drove the gate 1.0 -> 0.85, i.e. it actively suppressed the residual -> the head0 fix works, the residual carries no useful signal beyond indri on these inputs (consistent with Gate #0: indri already contains the information). Next angle: a residual on a DIFFERENT input (e.g. the ROI crops / other-family features) rather than the same tokens.
- 2026-10-18 06:40 LB reads: **MIXW442 (57325736; loris .40 / potto .40 / galago .20) = 0.952** (= TRI-MIX 0.952; inside pre-reg 0.951-0.952); **MIXW433 (57326026; .40 / .30 / .30) = 0.951** (−0.001 vs base: more galago weight does not pay). MIXW631 (57325737; .60 / .30 / .10) = 0.952. Plateau at 0.952 at LB resolution (3 of 4 weightings); weight moved toward potto (offset +0.0748) holds, toward galago (+0.0791) loses 0.001 — the offset rule's ordering does not hold at this resolution.
- 2026-10-18 09:50 **PRE-REGISTRATION TSESSEBE-F0** (single member, k6, 6 units, Oct 18 slot 1): tsessebe f0 = gelada recipe (zorse f0) on labels_dsimg_v1 (Dawid-Skene posterior over v2 + JEV + image-OOF raters). Holdout (v2+gold) best 0.8873 @ep45 (like-for-like <=ep26: 0.8838) vs gelada 0.8796 @ep16 -> LB 0.940 (single-fold offset +0.0604). Offset rule at gelada's offset: 0.8873 + 0.0604 = 0.948; label-set changes have moved the offset both ways (mix3 lowered it to +0.0577), so pre-registered band **0.940-0.947, point 0.944**. Read: >= 0.943 = trust labels transfer (promote toward x5 on DS labels); 0.940-0.942 = inconclusive; < 0.940 = DS labels do not transfer. Confound noted: tsessebe's checkpoint trained 45 epochs vs gelada's 16 (onecycle 60, patience 10).
- 2026-10-18 10:00 **tsessebe f0 done** (early stop ep55; best 0.8873 @ep45, train 0.9983; last 0.8862, train 0.9990): **k16 0.8886** (k22 pending); hard/typical k6 0.7437/0.9001, k16 0.7489/0.9004. vs gelada f0 k6 0.8796 (+0.0077; like-for-like <=ep26 +0.0042), k16 0.8826 (+0.0060), hard k6 0.7427 (+0.0010), typical 0.8914 (+0.0087). Gain is in the typical cohort. LB pair (TSESSEBE-F0) firing via waiter.
- 2026-10-18 10:20 TSESSEBE-F0 pushed (rsna-knee-tsessebef0 v1, 10:14). NOTE: its Kaggle description tag reads '[TSESSEBE-F0-MIX3]', a leftover from the mazama template; the body is correct (labels_dsimg_v1, Dawid-Skene). It is NOT a mix3 run.
- 2026-10-18 11:42 **TSESSEBE-F0 LB = 0.938** (Oct 18 slot 1). Pre-registered 0.940-0.947 (point 0.944); rule "< 0.940 = DS labels do not transfer" -> **does not transfer at this formulation**: −0.002 vs the identical-recipe control [GELADA-F0-MIX] 0.940 despite +0.0077 holdout (k16 +0.0060). **Single-fold offset +0.0507** vs gelada +0.0604 / zorse-f0 +0.0602 / mazama(mix3) +0.0577: the Dawid-Skene posterior raised agreement with the v2-derived local labels and LOWERED agreement with the radiologist reads, by about the same amount. Same pattern as mix3 (third label source -> lower offset). Confound: tsessebe's checkpoint is ep45 vs gelada's ep16 (onecycle 60, patience 10). Not closed; next formulations: (a) DS without the image-OOF rater (it may pull targets toward what the image model already predicts), (b) DS posterior blended 50/50 with the mix rather than replacing it.
- 2026-10-18 12:00 **PRE-REGISTRATION RURU-TRI-MIX** (Oct 18 slot 2): ruru x5 ONE k16 view (0.50) + potto x5 (0.30) + galago x5 (0.20), rank_scope=all, batch 2, 140 units T4x2 (= RURU-TRI-K16's cost, which finished). = LORIS-TRI-K16-MIX (0.952) with loris -> ruru. All three offsets measured (ruru x5 k16 0.948, potto 0.946, galago 0.942). Prior: loris->ruru swaps have been LB-neutral or −0.001 (RURU-TRI-K16 0.949 = INDRI-TRI-K16; LORIS-TRI-K16 0.950). Band **0.950-0.952, point 0.951**. Why spend the slot: answers whether the 0.952 needs the CoAtNet member or is carried by the mix-retrained window-MIL partners, at 140 instead of 220 units (final-selection / efficiency relevance).
- 2026-10-18 15:45 **Plan change (user: "probe fold0 ideas with submission and see what is worth promoting; and also what you said")**: HPO zacatuche PAUSED by SIGTERM to the harness (PID 3002788) during trial 5 epoch 0 (interrupted, resumable from outputs/hpo/zacatuche.db; queue v34v HALTed on labeltest, resume marker NOT touched). Trials so far: t1 collapsed ep5 (best 0.8201), t2 pruned ep4 (0.7992), t3 pruned ep4 (0.8166), t4 completed best 0.8795 @ep14 (unfreeze 12 + EMA: fast early, overfits; −0.0032 vs indri f0 peak). GPU -> **matuku fold 3** (outputs/kouprey/matuku_f3_launch.sh, ~6.8 h; also one of matuku's x5 folds). LB lane: fold-0 probes of already-trained arms via outputs/smoke_runs/gen_f0_chain.py.
- 2026-10-18 15:45 **PRE-REGISTRATION MATUKU-F0-MIX** (Oct 18 slot 3): matuku fold-0 member alone, k6, no TTA, vs [LORIS-F0-MIX] 0.941 (same template/view). matuku f0 k6 0.8813 vs loris f0 0.8767 (+0.0046; k16 +0.0035; hard +0.0061). loris single-fold offset +0.0643 -> raw 0.9456; adapters/jitter lowered the offset on DINOv2 (dorcopsis −0.0026, huemul −0.0010), so band **0.941-0.946, point 0.944**. Read: >= 0.944 transfers (promote matuku to x5 with fold 3 already running); 0.942-0.943 inconclusive (let fold 3 decide); <= 0.941 does not transfer.
- 2026-10-18 15:50 **PRE-REGISTRATION TAKAHE-F0-K16** (Oct 18 slot 4): takahe fold 0 (DINOv2-B all-in-one: window-MIL + anchored queries + ROI-grid + ViT-Adapter, regularised), ONE k16 view, batch 2, ~16 units, vs [INDRI-F0-K16] 0.939 (k16 0.8833) and [RURU-F0-K16] 0.943 (k16 0.8865). Local k6 0.8779 / k16 0.8793 (−0.0040 vs indri). Parity PASS (max abs 5.3e-6). Hypothesis tested: the ROI-grid/anchor routing carries a LARGER local->LB offset (mangabey +0.0806) that the local deficit hides. At indri's offset (+0.0557): 0.935; band **0.932-0.940, point 0.935**. Read: >= 0.942 = offset hypothesis supported (all-in-one family deserves x5 / a blend slot despite local); 0.936-0.941 = partial/inconclusive; <= 0.935 = transfers like the local number.
- 2026-10-18 15:50 **PRE-REGISTRATION SUNBITTERN-F0-MIX** (Oct 18 slot 5, after the rsna-knee-code refresh — v2model factor-LoRA guard relaxed for CNN+window-MIL; backward compatible, only removes a raise): sunbittern fold 0 (CoAtNet all-in-one + factor-LoRA), k6, ~12 units, vs [LORIS-F0-MIX] 0.941 (k6 0.8767). Local k6 0.8757 / k16 0.8766, hard +0.0061 vs loris. Parity PASS (3.5e-4). At loris's offset (+0.0643): 0.940; band **0.937-0.944, point 0.940**. Read: >= 0.944 = offset hypothesis supported; 0.941-0.943 = inconclusive; <= 0.940 = no extra offset.
- 2026-10-18 15:44 rsna-knee-code re-versioned (outputs/smoke_runs/codeds_refresh_then_sunbittern.sh). Uploaded src/dualstage = Kaggle's previous version + (a) v2model factor-LoRA guard relaxed for CNN+window-MIL, (b) the slice-combiner stem agent's in-progress, default-off edits (infer_v2 slice_stem / in_slices, v2data load_triplets width=3 default, triplet branch unchanged). Both backward compatible by construction; every submission still passes the per-member fingerprint gate on Kaggle. matukuf0 pushed 15:38 (previous code), takahef0 15:49 and sunbittern (new code).
- 2026-10-18 16:10 **queue v35p** (PID 3440287, outputs/kouprey/queue_v35p.sh): waits for matuku f3 -> matuku gate (f3 − loris-f3 0.8744 >= +0.004, or >= +0.002 with [MATUKU-F0-MIX] LB >= 0.944) -> PROMOTE: matuku f1/f2/f4 + merge matuku-cv5 -> fold-0 screens on indri: hoiho (2-98 window) -> hispid-hare (learned slice stem, --slice-stem 5, step 0 bit-identical to indri) -> pateke (392 px) -> galidia (k_train 8). Each screen gets a hand-fired fold-0 LB probe after it scores. Staged by the stem agent; flag-off parity verified byte-equal on 29 arrays + lq_verify_deploy takahe PASS.
- 2026-10-18 18:19 **RURU-TRI-MIX LB = 0.951** (57348103, Oct 18 slot 2). Pre-registered 0.950-0.952, point 0.951 -> on the point. −0.001 vs LORIS-TRI-K16-MIX (0.952) with the same partners and weights: the CoAtNet member is worth ~+0.001 over the DINOv2+ViT-Adapter member in the 0.50 slot (at LB resolution), so the 0.952 is not carried by the mix-retrained partners alone. Cheaper: 140 vs 220 units (efficiency-final candidate at 0.951).
- 2026-10-18 18:47 User: 'cancel and queue them again'. matukuf0 + takahef0 had sat KernelWorkerStatus.QUEUED ~3 h (pushed 15:38 / 15:49). Kaggle CLI 2.2.3 has no cancel -> deleted both (unsubmitted) notebooks with 'kernels delete -y', killed their local chains (PIDs 3389853 / 3407246) and the sunbittern waiter, re-pushed with outputs/smoke_runs/{matuku,takahe}_f0_resubmit.sh (same notebooks + weights datasets, no repackaging; same gate + pre-registrations). Both pushed 18:47 v1. sunbittern waiter relaunched (PID 3636895).
- 2026-10-18 22:02 **matuku fold 3 done** (replication; early stop ep30, best k6 **0.8781 @ep20**, train 0.9332 at best / 0.9779 last; k16 **0.8807**, k22 **0.8809**; hard 0.7247, typical 0.8928) vs loris-f3 (k6 0.8744 @16, k16 0.8783, k22 0.8781, hard 0.7205, typical 0.8887): **+0.0037 k6 / +0.0024 k16 / +0.0028 k22, hard +0.0042, typical +0.0041.** Fold 0 was +0.0046 / +0.0035 / +0.0035. Both folds positive, both below the +0.004 k16 bar: consistent small gain, size not established on 2 folds. Overfits much more slowly than loris (loris f3 at ep26 0.8664 vs matuku 0.8768). Queue v35p gate: delta 0.0037, f0 LB pending -> HOLD -> hoiho started 22:02. matuku x5 remains one decision away (f0 LB >= 0.944 or user call; f1/f2/f4 ~20 GPU-h).
- 2026-10-19 00:20 **MATUKU-F0-MIX LB = 0.944** (57367400, Oct 18 slot 3). Pre-registered 0.941-0.946, point 0.944, rule '>= 0.944 transfers' -> **TRANSFERS: +0.003 over [LORIS-F0-MIX] 0.941** (same fold, template, view). Single-fold offset +0.0627 (k6 0.8813) vs loris f0 +0.0643. With fold 3 +0.0037 k6 / +0.0024 k16 -> **matuku PROMOTED to x5**. Queue v35p stopped by PID 3440287 (hoiho trainer untouched, PID 3902549); queue v35q (outputs/kouprey/queue_v35q.sh) waits for hoiho, then matuku f1/f2/f4 + merge matuku-cv5, then hispid-hare -> pateke -> galidia. Promotion submissions after merge: matuku x5 k16 solo, then the mix TRI with matuku in the 0.50 slot.
- 2026-10-19 01:00 **TAKAHE-F0-K16 LB = 0.942** (57367576, Oct 18 slot 4). Pre-registered 0.932-0.940 (point 0.935) with rule '>= 0.942 = offset hypothesis supported' -> **SUPPORTED (at the bar)**: +0.003 over [INDRI-F0-K16] 0.939 despite −0.0040 local (k16 0.8793 vs 0.8833); −0.001 vs [RURU-F0-K16] 0.943. **Single-fold offset vs k16 holdout +0.0627** vs indri f0 +0.0557 / ruru f0 +0.0565: the all-in-one DINOv2 head (window-MIL + anchored queries + ROI-grid + ViT-Adapter) carries ~+0.007 more offset, i.e. local CV under-ranks it, like the CoAtNet (+0.064) and kouprey ROI (+0.081) families. Candidate for x5 / a blend slot; ordering decision after SUNBITTERN-F0-MIX scores.
- 2026-10-19 01:20 User: 'promote what makes sense if lb looks good. Make sure we finish in time'. Deadline confirmed 2026-10-22 23:59 UTC. queue v35q stopped by PID 4090758 (was waiting); **queue v35r** (PID 4153585): hoiho -> matuku f1/f2/f4 + merge -> **takahe f1-f4 + merge (promoted on f0 LB 0.942 / offset)** -> sunbittern f1-f4 + merge only if its LB >= 0.944 and each fold ends by Oct 21 20:00 -> hispid-hare filler. pateke/galidia/HPO dropped for time. Plan + submission calendar: NEXT_STEPS_finish.md.
- 2026-10-19 01:30 **SUNBITTERN-F0-MIX LB = 0.942** (57369047, Oct 18 slot 5). Pre-registered 0.937-0.944 (point 0.940); rule >= 0.944 supported / 0.941-0.943 inconclusive -> **INCONCLUSIVE: +0.001 over [LORIS-F0-MIX] 0.941** with local k6 −0.0010 (0.8757 vs 0.8767). Single-fold offset +0.0663 (k6) vs loris +0.0643: the CoAtNet all-in-one head carries ~+0.002 more offset (takahe on DINOv2: +0.007). Below the x5 bar -> queue v35r skips sunbittern x5 (pre-registered rule); matuku (0.944) is the CoAtNet-family promotion. Not closed: the all-in-one offset effect is real on DINOv2 (takahe) and small on CoAtNet.
- 2026-10-19 01:51 **hoiho f0 done** (indri recipe + 2-98% intensity window, cache dualstage_24sl_336px_win0298; early stop ep35, best k6 **0.8781 @ep25**, train 0.9383 at best / 0.9751 last; k16 **0.8809**, k22 **0.8809**; hard 0.7469, typical 0.8883) vs indri f0 (k6 0.8827 @22, k16 0.8833, k22 0.8835, hard 0.7536, typical 0.8944): **−0.0046 k6 / −0.0024 k16 / −0.0026 k22, hard −0.0067.** The 0.949 public notebook's 2-98% window does not help the indri recipe on fold 0 (peaks later and lower). One fold; not pursued further before the deadline (no LB probe: a local deficit on a non-routing change is not the takahe pattern).
- 2026-10-19 03:35 **matuku promotion chain armed** (outputs/smoke_runs/matuku_promotion_chain.sh, log outputs/matuku_promotion_chain.log): waits for models/matuku-cv5 (5 folds) -> k6/k16/k22 rank-OOF + hard/typical vs loris x5 (readout helper reproduces loris-keval exactly) -> pre-registration line (solo = OOF k16 + 0.0683; TRI = 0.952 + 0.5 x (matuku k16 − 0.8807); ±0.002) -> package 5 folds + per-fold deploy parity (refuses on failure) -> new rsna-knee-matuku-weights version verified by remote manifest sha256 -> [MATUKU-X5-K16] (k16, batch 2) and [MATUKU-TRI-MIX] (matuku .50 k16 + potto .30 + galago .20, batch 2) via blend_submit_chain. Dry-checked on folds 0+3 in scratch (no upload). batch 2 deliberate (k16 OOM history).
- 2026-10-19 07:47 **matuku fold 1 done** (x5 promotion; early stop ep28, best k6 **0.8696 @ep18**, train 0.9345 at best / 0.9719 last; k16 **0.8710**, k22 **0.8713**; hard 0.6893, typical 0.8879) vs loris-f1 (k6 0.8690 @17, k16 0.8719, k22 0.8728, hard 0.6855, typical 0.8877): **+0.0006 k6 / −0.0009 k16 / −0.0015 k22, hard +0.0038.** Fold 1 (historically hot) is level. matuku vs loris so far: f0 +0.0046/+0.0035, f3 +0.0037/+0.0024, f1 +0.0006/−0.0009 (k6/k16). Overfits more slowly (ep27: 0.8680 vs 0.8610). f2 started 07:47.
- 2026-10-19 14:25 **matuku fold 2 done** (x5 promotion; early stop ep31, best k6 **0.8969 @ep21**, train 0.9423 at best / 0.9792 last; k16 **0.8977**, k22 **0.8979**; hard 0.7333, typical 0.9095) vs loris-f2 (k6 0.8906, k16 0.8927, k22 0.8930, hard 0.7290, typical 0.9036): **+0.0063 k6 / +0.0050 k16 / +0.0049 k22, hard +0.0043.** matuku vs loris per fold (k6/k16): f0 +0.0046/+0.0035, f1 +0.0006/−0.0009, f2 +0.0063/+0.0050, f3 +0.0037/+0.0024. f4 started 14:25; merge + promotion chain after.
- 2026-10-19 20:49 **PRE-REGISTRATION MATUKU-X5-K16 + MATUKU-TRI-MIX** (matuku promotion, outputs/smoke_runs/matuku_promotion_chain.sh; read-out models/matuku-cv5/keval_sweep.json). matuku x5 OOF(rank) k6 0.8820 / k16 0.8837 / k22 0.8839 (loris x5 0.8777 / 0.8807 / 0.8811; k16 +0.0030, folds up 4/5 [+0.0035/-0.0009/+0.0050/+0.0024/+0.0050]); CV k6 0.8823+-0.0090; hard k16 0.7314 (+0.0058), typical k16 0.8973 (+0.0029). (1) [MATUKU-X5-K16] matuku x5, ONE k16 view, batch 2, 160 units T4x2: predicted = OOF k16 0.8837 + LORIS-K16 offset +0.0683 (57083316) = **0.9520, band 0.950-0.954**. (2) [MATUKU-TRI-MIX] LORIS-TRI-K16-MIX with loris -> matuku only (0.50/0.30/0.20, 220 units T4x2): predicted = 0.952 + 0.5 x (0.8837 - 0.8807) = **0.9535, band 0.952-0.956**. Caveat: matuku's single-fold offset (+0.0627 at k6, MATUKU-F0-MIX) ran 0.0016 below loris f0's (+0.0643), so the lower half of each band is the likelier landing if that carries to x5.


### 2026-10-19 20:50 — matuku fold 4 + matuku-cv5 (x5 promotion complete)
- **matuku-f4** (fold 4, same recipe/seed 2026 as matuku f0: loris + slice jitter ±3 + factor-LoRA r8 series adapters, mix labels `labels_v2jev_mean`, eval v2+gold): best k6 **0.8856 @ep20** (train 0.9390 at best), early stop @30 (last val 0.8771, train 0.9729); k16 0.8871 / k22 0.8872; hard (k6, single fold) 0.7588, typical 0.8961. vs loris-f4 (loris-keval per_fold[4]): k6 +0.0061, k16 +0.0050.
- **matuku-cv5** (merge of matuku, -f1..-f4; `models/matuku-cv5/keval_sweep.json`): CV k6 0.8823 ± 0.0090, rank-OOF **k6 0.8820 / k16 0.8837 / k22 0.8839**; hard k16 0.7314, typical k16 0.8973. vs loris-cv5 (0.8777 / 0.8807 / 0.8811): **k6 +0.0043, folds up 5/5** (+0.0046/+0.0005/+0.0062/+0.0037/+0.0061); **k16 +0.0030, 4/5** (+0.0035/−0.0009/+0.0050/+0.0024/+0.0050); k22 +0.0028, 4/5; hard k16 +0.0058, typical k16 +0.0029. Verdict (local, 5-fold): a real but small gain — clears the +0.004 gate at k6 (5/5), not at the k16 we ship (+0.0030). Fold 1 is the only fold not gaining (fold 1 reads hot elsewhere). LB read: MATUKU-X5-K16 / MATUKU-TRI-MIX via `outputs/smoke_runs/matuku_promotion_chain.sh` (pre-registration above).


### 2026-10-20 06:30 — LB: MATUKU-X5-K16 = 0.950, MATUKU-TRI-MIX = 0.952; takahe f1/f2
- **[MATUKU-X5-K16] 57405550 = 0.950** (pre-registered 0.952, band 0.950-0.954): bottom edge of the band; +0.001 over LORIS-K16 (0.949), best single-system LB. Offset vs k16 OOF 0.8837 = **+0.0663** (loris-cv5 +0.0683): the series adapters + jitter lowered the CoAtNet offset by 0.0020 at x5, absorbing ~2/3 of the +0.0030 local gain (single-fold offset gap was −0.0016, so the f0 probe predicted this). Same lockstep pattern as dorcopsis/huemul on DINOv2.
- **[MATUKU-TRI-MIX] 57408504 = 0.952** (pre-registered 0.9535, band 0.952-0.956): bottom of the band; = LORIS-TRI-K16-MIX 0.952. The blend plateau at 0.952 holds (W442, W631, TRI-MIX, now matuku TRI). The pre-registration under-weighted the offset caveat it stated.
- Lesson: on the matched-pair probe, a member's single-fold offset shift predicted its x5 offset shift (−0.0016 vs −0.0020); use the f0 offset delta, not the parent's offset, when pre-registering x5.
- **takahe-f1** (takahe recipe, fold 1 of x5, seed 2026, mix labels): best k6 0.8663 @21 (train 0.9424), k16 0.8672, k22 0.8662, hard 0.6820, typical 0.8835; last ep31 0.8599. vs indri-f1 k6 0.8720: −0.0057.
- **takahe-f2**: best k6 0.8898 @22 (train 0.9343), k16 0.8910, k22 0.8909, hard 0.7176, typical 0.9016; last ep32 0.8841. vs indri-f2 k6 0.8948: −0.0050. takahe trails indri locally on every fold so far (f0 −0.004 k16), as expected; it was promoted on its larger LB offset (f0 0.942 vs indri 0.939), so its value is judged by TAKAHE-X5-K16 and as a blend member.

### 2026-10-20 06:40 — input-reading review: grade-vs-rank check, wide-band LB probe, galidia queued, deploy geometry fix
- **Grade-vs-rank check** (`scripts/grade_rank_check.py`, CPU, `docs/grade_rank_check_2026-10-19.md`; loris-cv5 / ruru-cv5 / indri-cv5 rank-OOF vs published v2 grades + gold-58). Hypothesis tested: size-thresholded findings (Effusion, OA) are weak because sparse-slice pooling cannot see extent. Spearman(v2 grade, OOF rank) within report-positives (grade >= mild): ACL 0.69-0.72, **Effusion 0.62-0.64 (2nd best)**, Baker's 0.57-0.61, Med Men 0.59-0.60, Medial OA 0.53-0.54, Lat Men 0.49-0.51, PF OA 0.45-0.47, Contusion 0.44-0.45, MCL 0.43-0.44, Synovitis 0.40-0.41, **Lateral OA 0.37-0.38**, Fracture 0.14-0.22 (314 positives). Gold AUC within report-positives (n 16-50, very noisy): Lateral OA 0.64-0.75, MCL 0.64-0.69, Effusion 0.84-0.91. **Read: NOT supported for Effusion** (the most extent-defined finding tracks grade well); Lateral OA / PF OA / MCL track grade poorly, but MCL is an acuity/grade call, not extent, so "pooling can't see extent" does not explain the weak set as a whole. Three families agree to ~0.03 per label: it is a property of the input/labels, not the encoder. Limitation: v2 grades are themselves report text, so a low Spearman can be grade noise.
- **Deploy bug found + fixed (wide-band packages only):** `xview_deploy.geometry_for_chunk` called `band_indices(n)` with lift3d.manifest's 24-slice module default while `adopt_config_globals` sets `config.CACHE_SLICES` from the package (32 for `dualstage_32sl_336px_band0298`). Any anchored-query member trained on a 32-slice cache would have shipped with token geometry for the wrong slices (silent: shapes agree). Fix: `n_slice=config.CACHE_SLICES`. 24-slice packages byte-identical (takahe re-verified, max|d| 5.1e-6). `lq_verify_deploy.py` gained `--cache/--manifest` (it had hard-coded the 24-slice cache, which is why the first hihi parity read FAIL max|d| 0.40) and now adopts the package pixel group before check B. hihi parity on its own cache: **A PASS max|d| 8.1e-6, B PASS 1.5e-5 mm**. rsna-knee-code re-versioned with only this file (`outputs/smoke_runs/codeds_refresh_then_hihi.sh`).
- **PRE-REGISTRATION [HIHI-F0-K16]** (Oct 20 slot, `outputs/smoke_runs/hihi_f0_submit_chain.sh`): hihi fold 0 = gelada recipe on band 2-98% / 32-slice cache + k_train 8 + anchored mirror aug (no swap), mix labels, ONE k16 view, batch 2, ~16 units. Local k16 0.8786 (gelada k16 0.8826, −0.0040; indri f0 k16 0.8833). Question: do the wide/dense input variants killed on local CV (tolai −0.009, saki −0.011, hihi −0.004 at k16) lose on the LB too, or carry a larger offset as every "reads the knee differently" change has (CoAtNet +0.064, ROI +0.081)? At the DINOv2 single-fold offsets (+0.0557..+0.0604): point **0.934**, band 0.930-0.938. **>= 0.940 = the wide reading carries a larger offset (local under-ranks it; rerun wide band on indri, x5 candidate); 0.939 = inconclusive; <= 0.938 = transfers like local.** Confound: mirror aug is baked in (it cost lateral findings locally).
- **galidia** (indri + k_train 8 + grad-ckpt, normal band; staged launcher) inserted into the GPU queue after the takahe x5 merge: `queue_v35t.sh` = v35s + `screen galidia 9`. Isolates training-time slice coverage (hihi confounded it with band and mirror). Control indri f0 k16 0.8833.
- 2026-10-20 06:40 **Forum gap review** (`docs/kaggle_discussions_gap_2026-10-19.md`; 211 threads, 47 new + 21 updated since 10-07). Top ignored lever: soft-blending fold-honest image-model OOF into the report labels at ~50/50 (735304 / 743148 / 748011; 0.949-0.959 single models). tsessebe tested a SHARPENED Dawid-Skene replacement (lost), beisa (0.2 image) never ran. Agreement-only cells (745861): v2 vs JEV disagree on only 3.8 % of cells -> not run. mix3 (mazama) likely averaged steven v4's 0.25 "not addressed" marker (19.1 % of cells) as a probability. Public LB sd ~0.003. Plan: `NEXT_STEPS_forum_gap.md`.
- **Label table `cache/labels_softboot_b05`** (`build_label_trust_tables.py --alpha 0.5 --teacher-oof indri-cv5 loris-cv5 ruru-cv5 --holdout-fold 0`): target = 0.5 mix + 0.5 isotonic(teacher rank), folds 1-4; fold-0 rows = mix. Same second-order teacher leak into the fold-0 holdout as tsessebe (LB unaffected).
- **PRE-REGISTRATION [SELADANG-F0-B05]**: `seladang` = gelada recipe on labels_softboot_b05, fold 0, 1 member, k6, 6 units (queue_v35u after the takahe merge; chain `outputs/smoke_runs/seladang_f0_submit_chain.sh`). Control GELADA-F0-MIX 0.940. Point 0.940, band 0.937-0.944. >= 0.943 = transfers (-> full-data x1 on a full-table b05); <= 0.938 = does not.
- Queue: `queue_v35t` replaced by `queue_v35u` (takahe-f3 running untouched): takahe f3/f4 -> merge -> seladang -> galidia -> coypu/paca/... as before.

### 2026-10-20 08:32 — RESULT [HIHI-F0-K16] = LB 0.935 (57420374)
- Pre-registered point 0.934, band 0.930-0.938 -> **"transfers like local"** branch. Single-fold offset vs k16 holdout 0.8786 = **+0.0564** (gelada f0: 0.940 vs k16 0.8826 = +0.0574; indri f0 +0.0557). The wide 2-98% / 32-slice reading does NOT carry the extra offset that CoAtNet / ROI changes did; its −0.004 local deficit shows up as −0.005 on the LB vs gelada f0 (0.940).
- Consequence: the local CV kills of tolai / saki / hihi are consistent with the LB at single-fold resolution. Not re-running wide band on indri. Confound kept open: mirror aug baked in (costs lateral findings locally). Next formulation if wanted: wide band as a *separate* extra view/series channel alongside the 20-80% band (coverage without diluting the central slices), rather than replacing it.

### 2026-10-20 17:05 — restart after the user stop (09:35 -> 17:05)
- Peer session killed queue v35u, takahe-f3 (at epoch 30, best 0.8799 @ep21), takahe_promotion_chain and seladang chain at 09:35. On "continue": queue **v35v** (= v35u, takahe-f3 via `outputs/kouprey/takahe_f3_resume_launch.sh`, `--resume` from fold3/resume.pt, verified "RESUMED fold 3 from epoch 30") -> takahe-f4 -> merge takahe-cv5 -> seladang -> galidia -> SOTA screens. takahe_promotion_chain and seladang_f0_submit_chain re-armed (the peer session has exited, so this session owns both).
- Slot plan: TAKAHE-X5-K16 and SELADANG-F0-B05 should both submit before the 03:00 EEST Kaggle day reset if f4 runs ~3.5 h.
- 2026-10-20 22:26 **PRE-REGISTRATION TAKAHE-X5-K16** (takahe promotion, outputs/smoke_runs/takahe_promotion_chain.sh; read-out models/takahe-cv5/keval_sweep.json, indri reference models/indri-keval/keval_sweep.json). takahe x5 OOF(rank) k6 0.8783 / k16 0.8800 / k22 0.8796 (indri x5 0.8820 / 0.8842 / 0.8845; k16 -0.0042, folds up 1/5 [-0.0040/-0.0085/-0.0068/+0.0017/-0.0035]); CV k6 0.8787+-0.0075; hard k16 0.7263 (-0.0069), typical k16 0.8931 (-0.0046). [TAKAHE-X5-K16] takahe x5, ONE k16 view, batch 2, 80 units T4x2: predicted = OOF k16 0.8800 + indri x5 k16 offset (0.947 - 0.8842 = +0.0628, INDRI-K16-B2 57097024) + all-in-one head premium (takahe f0 +0.0627 - indri f0 +0.0557 = +0.0070; TAKAHE-F0-K16 57367576 / INDRI-F0-K16 57144267) = **0.9498, band 0.948-0.952**. Solo only: no blend weight until this measures takahe's own x5 offset (CLAUDE.md offset rule). Caveat: the head premium is a single-fold difference; ruru's single-fold +0.004 became +0.001 at x5 (memory single-fold-lb-overread), so the lower half of the band is the likelier landing if that shrinkage repeats.

### 2026-10-21 03:10 — RESULTS [TAKAHE-X5-K16] = LB 0.949 (57451405), [SELADANG-F0-B05] = LB 0.943 (57455648)
- **TAKAHE-X5-K16 0.949**: inside the pre-registered 0.948-0.952, lower half (point 0.9498), as the single-fold-overread caveat said. Offset vs x5 k16 OOF 0.8800 = **+0.0690** vs indri x5 +0.0628: the all-in-one head premium survived x5 almost whole (+0.0062 vs +0.0070 single-fold), unlike ruru's adapter premium (+0.004 -> +0.001). Rank: −0.001 vs MATUKU-X5-K16 (0.950), +0.002 vs INDRI-K16 (0.947), +0.001 vs RURU-X5-K16 (0.948). Offset now measured -> takahe eligible for TRI/QUAD blend weight (takahe_build_notebooks.py --which quad).
- **SELADANG-F0-B05 0.943**: pre-registered >= 0.943 = transfers -> **transfers (at the bar, +0.003 vs GELADA-F0-MIX 0.940)**. Local f0 k6 0.8882 vs 0.8796 (+0.0086); single-fold offset +0.0548 vs +0.0604, so ~35% of the local gain reached the LB (tsessebe/Dawid-Skene: +0.0077 local -> −0.002 LB). Caveats: LB sd ~0.003, one fold; the fold-0 holdout carries the documented second-order teacher leak (LB unaffected). Best epoch 35 vs gelada 16: the soft targets move the peak later.
- **Action (pre-registered follow-up)**: `cache/labels_softboot_b05_full` built (`build_label_trust_tables.py --alpha 0.5 --teacher-oof indri-cv5 loris-cv5 ruru-cv5 --holdout-fold -1`; 2586 cells flip at 0.5 vs the v2 defaults, target mean 0.3442). **takhi** = ruru-full recipe (indri + ViT-Adapter, full-data, SWA EMA 19-27, seed 2026) with only the label table changed; `outputs/kouprey/takhi_full_launch.sh`, queue **v35w** (takhi PREEMPTS the galidia screen per the promotion-priority rule; galidia was at epoch ~7 and resumes from its resume.pt after takhi). Control RURU-FULL-K16 0.947.
- **PRE-REGISTRATION [TAKHI-FULL-K16]** (submit after training, ~09:30): takhi x1, ONE k16 view, batch 2, 16 units. Point **0.949** (= ruru-full 0.947 + ~2/3 of seladang's +0.003, single-fold LB deltas have shrunk at x5/full before), band 0.946-0.951. >= 0.949 = b05 transfers to the strongest recipe (-> TRI with takhi in a slot, and b05 for the remaining promotions); 0.948 = inconclusive; <= 0.947 = no gain over the mix on ruru. Note: SWA window 19-27 kept from ruru (only labels change), though seladang peaked later (ep35, plateau ep21-35).
- **PRE-REGISTRATION [TAKAHE-QUAD]** (2026-10-21 03:5x, promotion ensemble slot per the standing promotion chain; no TTA slot since one k16 view beats k16+k10 TTA, ruru 0.948 vs 0.946): notebook_takahequad (takahe_build_notebooks.py --which quad), matuku x5 ONE k16 view .45 + takahe x5 k6 .15 + potto x5 k6 .25 + galago x5 k6 .15, rank_scope=all, batch 2, **250 units T4x2** (MATUKU-TRI-MIX at 220 scored inside the cap; cost model 250 x 0.059 / 2 GPUs ≈ 7.4 h < 8 h TIME_BUDGET — the tightest blend yet). Local: blend OOF (per-fold rank, pooled, v2+gold) **0.8892 vs the TRI 0.8880 (+0.0012, 5/5 folds**: 0.8893/0.8763/0.9026/0.8876/0.8915 vs 0.8879/0.8749/0.9018/0.8860/0.8903); matuku k16 0.8837, takahe k6 0.8783 alone. takahe offset (+0.0707 vs k6 OOF) sits between matuku's +0.0663 and the window-MIL pair's +0.075..0.079, so the weight shift is offset-neutral and the size bias grows (4 systems). **Point 0.953, band 0.951-0.955; >= 0.954 = takahe adds, 0.952-0.953 = plateau (as every TRI member swap since 0.952), <= 0.951 = hurts.** Submit chain: blend_submit_chain.sh takahequad (gate: 4 systems x 5 fingerprints, 2 CUDA devices).

### 2026-10-21 10:36 — [TAKHI-FULL-K16] LB 0.948 (57467917): b05 labels on the full-data recipe = inconclusive (+0.001)
- **What**: takhi = ruru-full recipe (indri + ViT-Adapter, full-data x1, SWA over EMA weights epochs 19-27, seed 2026) trained on `cache/labels_softboot_b05_full` instead of the v2/JEV mix; nothing else changed. Eval on the hidden test only (full-data has no held-out; in-sample fold-0 monitor 0.9202, ruru-full 0.9282 — not comparable, different targets). 1 member, ONE k16 view, batch 2, 16 units; 3-study gate passed. Trained 03:24-08:33 (18559 s).
- **Result**: **LB 0.948** vs control RURU-FULL-K16 0.947 -> **+0.001, the pre-registered inconclusive slot** (point 0.949, band 0.946-0.951). Inside the band, below the transfer bar.
- **Reading**: the label change helps in the same direction on both recipes (seladang f0 +0.003, takhi full +0.001), but the full-data step is at LB resolution. The shrink matches the earlier pattern of single-fold LB deltas shrinking at x5/full (ruru f0 +0.004 -> x5 +0.001). takhi x1 now ties ruru x5 (0.948) at 1/5 the cost: best single model on the efficiency track (16 units).
- **Confound**: the SWA window 19-27 was copied from ruru; seladang on b05 peaked later (ep35, plateau ep21-35). Softer targets may want a later window.
- **Next formulations** (not run; ranked): (1) b05 on a promotion where the slot is cheap: a TRI with takhi as an extra member is NOT eligible on this read alone (its own offset is unmeasurable without held-out; LB solo 0.948 is the measured anchor); (2) takhi with a later SWA window (27-35, epochs 60 budget) to remove the confound; (3) b05 for the remaining x5 promotions (seladang x5 = gelada recipe).

### 2026-10-21 11:20 — [TAKAHE-QUAD] LB 0.952 (57459366): plateau, = MATUKU-TRI-MIX
- **What**: matuku x5 k16 .45 + takahe x5 k6 .15 + potto x5 .25 + galago x5 .15, rank_scope=all, 250 units T4x2 (finished inside the 9 h cap; submitted 03:58, scored 11:20). Local blend OOF 0.8892 vs the TRI .50/.30/.20 0.8880 (+0.0012, 5/5 folds: 0.8893/0.8763/0.9026/0.8876/0.8915).
- **Result**: **LB 0.952 = MATUKU-TRI-MIX (0.952)**; pre-registered point 0.953, band 0.951-0.955, 0.952-0.953 = plateau -> **plateau**.
- **Reading**: the fourth system's +0.0012 local gain (expected ~+0.001 on LB) is below LB resolution, as with every same-template member swap since LORIS-TRI-K16-MIX (MIXW442/631, MATUKU-TRI all 0.952). The 4-member size bias (3-sys +0.009) likely absorbs it. takahe's offset (+0.069 vs k16 OOF) is high, yet a 0.15 slot moves the blend only ~+0.0005 by the offset rule.
- **Next formulation** (not run): takahe at a larger weight replacing part of matuku (both are the strongest offset carriers), or a TRI with takahe in the window-MIL slot instead of a 4th member; both cheaper than 250 units.

### 2026-10-21 12:00 — Blend TYPES, local only (no submission): fusion rule + per-finding weights
- **Setup**: frozen report-hash 5-fold OOF, v2 truth >=0.5, n=4407, hard cohort 441. Members: matuku x5 k16, takahe x5 (k16 or k6), ruru x5 k16, potto-cv5, galago-cv5; per-fold rank normalisation. Per-finding weights fitted NESTED (simplex grid step 0.1, fit on 4 folds' OOF, score the 5th), shrunk toward the global fit: W = lam*W_finding + (1-lam)*W_global. Scripts + output: `outputs/smoke_runs/blend_types_2026-10-21/`.
- **(3) Fusion rule on TRI .50/.30/.20**: rank-mean 0.8880 (hard 0.7303) | prob-mean 0.8874 | raw logit-mean 0.8879 | z-logit-mean 0.8879 (hard 0.7312) | rank power p=0.5 0.8878, p=2 0.8880. **All within ±0.0006 -> the fusion rule is not a lever; rank-mean stays.**
- **(2) Per-finding weights, lam=0.5 vs the nested global fit** (5/5 folds positive in every pool):
  - TRI pool (220 units): global 0.8880 -> **0.8887 (+0.0007)**, hard 0.7308 -> 0.7320.
  - QUAD pool, takahe k6 (250 units): global 0.8894 -> **0.8902 (+0.0008)**, hard 0.7333 -> 0.7342.
  - 5-pool + ruru k16 (~380 units, OVER the 9 h cap): global 0.8913 -> **0.8922 (+0.0009)**; logit 0.8923.
  - lam=1 = lam=0.5 within 0.0002 everywhere. Interpretable weights: ACL -> ruru 0.70; Fracture -> potto 0.50; menisci -> matuku 0.42-0.58; Lateral OA / Synovitis -> takahe 0.42-0.48.
- **Reading**: per-finding weighting is a real but small local gain (+0.0007..+0.0009, 5/5 folds). Past transfer of small blend-level local gains is ~0-1/2 -> expected LB <= +0.0005, below resolution. The larger +0.0033 of the 5-pool comes from adding ruru+takahe, but by the offset rule it is cancelled: the OOF-optimal global weights (.3/.2/.3/.1/.1) move weight from window-MIL (offsets +0.075/+0.079) to DINOv2 (+0.064/+0.069), weighted offset 0.0714 -> 0.0681 (-0.0033). Same arithmetic for QUAD (+0.0014 local, -0.0016 offset). **This is a candidate mechanism for the 0.952 plateau: OOF-fit weights systematically under-weight the high-offset members.** Counter-evidence: W3525 (toward wmil) scored 0.949 < W532 0.951.
- **2026-10-21 PRE-REGISTRATION [TRI-PF]** (user-approved): MATUKU-TRI-MIX members/views/units unchanged (220 units T4x2), blend weights per finding = 0.5*per-finding argmax + 0.5*global argmax (0.6/0.2/0.2), fit on all 5 folds' OOF; weights in `outputs/kaggle_submission/notebook_tripf`. Nested local +0.0007 (5/5 folds). **Point 0.952, band 0.951-0.953; >= 0.953 = per-finding weights transfer, 0.952 = below LB resolution, <= 0.951 = hurts.**
- **RESULT [TRI-PF] 57474793 = LB 0.952** (scored 2026-10-21 19:31): on the pre-registered point -> **below LB resolution**. = MATUKU-TRI-MIX / LORIS-TRI-K16-MIX / MIXW442 / MIXW631 / TAKAHE-QUAD (all 0.952). Per-finding weights are a +0.0007 local lever, i.e. invisible at 0.001 LB resolution; not harmful. Next formulation: per-finding weights only matter in a pool where members differ strongly per finding (e.g. a member that is best on ACL/MCL, as ruru is locally); QUAD-PF (takahe in the pool) is that test.
- **TRI-OFFSET dropped before building**: the offset-aware argmax within the TRI pool (max OOF + sum w*offset) is .40/.30/.30 = MIXW433, already scored **0.951**. The rule's within-pool ranking is also contradicted by W631 (ranked last, scored 0.952). Offset-aware weighting is only testable in a pool with different-offset families (needs ruru/takahe) -> next formulation, not a slot today.

### 2026-10-21 13:33 — galidia fold 0 (local screen): k_train 8 ties indri at k16, below the screen bar
- **Config**: indri recipe (DINOv2-B, unfreeze 9, mix labels, slice jitter +-3, factor-LoRA, EMA, seed 2026) with `--k-train 8` (indri 4) + `--grad-ckpt`, normal band; fold 0 of the frozen report-hash split. Preempted at epoch ~7 by takhi (promotion priority), resumed from resume.pt; 18012 s.
- **Result** (n=881, hard 79): k6 **0.8784** @ep25 (indri f0 0.8827, −0.0043) | **k16 0.8833 = indri 0.8833** | k22 0.8833. Hard k16 0.7435 vs 0.7555 (−0.0120), typical 0.8944 vs 0.8949. Train at best epoch 0.9517; peak ep25, overfit to 0.8697 by ep35 (early stop).
- **Reading**: training on twice the slice triplets does not add held-out signal at the k16 read we ship; the k6 deficit is a train/eval-k mismatch (trained at 8, selected and read at 6). Hard-cohort loss is on 79 studies, inside noise for one fold. Below the +0.004 bar -> not promoted (screen ladder). Not dead: the next formulation is **select the checkpoint at k16** (the shipped read) instead of k6, and pair k_train 8 with a later-peaking recipe; a k_train-matched eval (k8) would also separate mismatch from no-signal.
- **Queue bug found at the same time**: queue_v35w's `fits()` did bash integer arithmetic on fractional hours (1.5, 3.5) -> arithmetic syntax error -> `screen` returned without logging -> **coypu, paca (and the PACA gate), aardvark, wallaroo were silently skipped**; nailtail had started. Killed v35w + nailtail (1 min in, verified by ps, partial dir removed), relaunched as **queue_v35x** (= v35w from coypu on, `fits()` via awk; verified fits 1.5 -> true, 30 -> false). coypu started 13:35.

### 2026-10-21 14:20 — coypu fold 0 (paca control): extra BCE epochs on indri only decay
- **Config**: init from indri fold-0 checkpoint, identical schedule to paca, plain BCE, 12 epochs, patience 5, mix labels, seed 2026 (`outputs/kouprey/coypu_f0_launch.sh.staged`). 2711 s.
- **Result** (n=881): k6 0.8810 @ep1 (decay to 0.8764 by ep4, early stop ep6) | **k16 0.8822** | k22 0.8821; hard k16 0.7521, typical 0.8935 (indri f0 k16 0.8833 / hard 0.7555 / typ 0.8949). Train 0.9528 at the best epoch, rising to 0.9655.
- **Reading**: as a control should, it shows the extra stage-2 epochs alone cost ~−0.001 at k16 (overfitting a converged model). PACA gate (in queue): paca k16 − coypu k16 >= +0.002 -> promote paca x5.

### 2026-10-21 15:06 — paca fold 0: pure AUC-M stage-2 fine-tune, gate HOLD (−0.0033 vs coypu at k16)
- **Config**: init from indri fold-0 checkpoint; `--loss aucm --aucm-margin 1.0` (bce mix 0.0), a/b AdamW lr 0.01, alpha SGD lr 0.1 clamped >= 0, per-label prevalence from this fold's TRAIN soft targets; lr-encoder 2.4e-6, lr-new 3e-4, cosine, 12 epochs, patience 5; identical schedule to coypu. 2724 s.
- **Result** (n=881): k6 0.8786 @ep1 -> 0.8712 @ep6 (early stop) | **k16 0.8789** | k22 0.8791; hard k16 0.7492, typical 0.8904. Control coypu k16 0.8822 / hard 0.7521 / typ 0.8935. **PACA gate: HOLD, −0.0033** (pre-registered bar paca − coypu >= +0.002). Not promoted; paca/coypu x5 not run.
- **nn-forensics (plumbing, not a verdict)**: loss scale sane (aucm 0.010 at step 0 -> 0.11 by step 50, BCE reference 0.31 not in the loss); gradient reaches the shared encoder (g blocks6-11 0.33-0.60, readout 0.05-0.17, no clipping); objective decreases (0.1107 -> 0.1051 ep1-3) and train AUC rises (0.9494 -> 0.9644) -> the loss IS optimised. alpha stays 0.30-0.90 (not collapsed). The BCE reference rises 0.31 -> 0.48: AUC-M re-scales the logits away from BCE calibration, which costs nothing by itself (AUC is rank-only) but shows the head moved far in one epoch. Cleared: loss scale, gradient flow, optimizer state, eval path (same as coypu). Not run: weight sweep, overfit test.
- **Reading**: on this converged indri, pure AUC-M moves the model faster than BCE and in a direction that generalises worse (−0.0024 vs coypu already after epoch 1). **Next formulations**: (1) AUC-M mixed with BCE (`--aucm-bce-mix` 0.5) so calibration anchors it; (2) margin 0.6 and a/b lr 1e-3 (smaller first step); (3) AUC-M from epoch 0 of a fresh run instead of a stage-2 on a converged model.

## aardvark (2026-10-21) — manifold mixup on the query features, fold-0 screen (queue v35x)
- **What/why**: indri recipe trained from scratch (DINOv2-B, unfreeze 9, factor-LoRA series adapters r8, anchored queries, slice jitter ±3, EMA 0.999, onecycle, 60 ep / patience 10, seed 2026, mix labels `cache/labels_v2jev_mean`) + `--query-mixup-alpha 0.4 --query-mixup-p 0.5`: on 50% of batches, lam ~ Beta(0.4,0.4) mixes base-readout study features + per-finding query outputs, targets and cell weights with the same lam (training only). Hypothesis: a regulariser on the readout delays the ep~25 overfit and lifts the peak. Control: indri f0 (same recipe, no mixup). Eval v2 labels, report-hash fold 0 (n=881), hard cohort ∩ fold 0 = 79.
- **Result**: best k6 **0.8827 @ep28** (= indri 0.8827) | **k16 0.8848** (indri 0.8833, **+0.0015**) | k22 0.8852 (indri 0.8835, +0.0017); hard k16 0.7504 (indri 0.7555, −0.0051), typical k16 0.8965 (indri 0.8949, +0.0016). Train 0.9468 at best, 0.9804 at ep38.
- **Curve**: rises to the ep28 peak, then held-out falls (0.8815 @ep30, 0.8754 @ep35, 0.8718 @ep38) while train climbs -> early stop ep38. Mixup did NOT delay the overfit point (indri also peaks mid-20s); its gain, if real, is at higher k_eval, not at the selection k.
- **Verdict**: below the +0.004 screen bar -> not promoted. +0.0015 at k16 is inside ~2x the single-seed noise floor: **inconclusive, not negative**; the hard cohort moved the wrong way (79 studies, high variance). mixup objective terms confirm it was applied (obj_qmix_frac_batches 0.51, mean lam 0.51) — plumbing cleared by the log check + objective terms; no weight sweep run.
- **Next formulations**: (1) stronger mixing, alpha 1.0 on every batch; (2) mixup at the input/slice-triplet level instead of the readout; (3) mixup as a stage-2 regulariser on the converged indri (cheap, ~1.5 h) — the time budget before the 2026-10-22 12:00 screen cut-off rules out a 5-fold promotion for any of these.

## quetzal / quetzal-full (pre-registered 2026-10-21 ~19:30, queue v35z) — stack the classification-SOTA pieces onto the best single model
- **User ask**: "put them all at once under our best model"; nailtail (SAM) "on the last stretch". Cut-offs: screens end by 2026-10-22 20:00 (user-approved, was 12:00), quetzal training ends by 2026-10-22 22:00 (close 2026-10-23 02:59 EEST).
- **Compatibility (measured on CPU, trainer flag validation)**: mixup and ELR are refused together by design (mixup mixes studies, ELR keeps a per-study target); GCE / ASL / AUC-M are alternative MAIN losses (one `--loss`). Every legal combo with ViT-Adapter validated (mix/ELR x BCE/GCE/ASL, fold-0 and full-data). SAM excluded from the final model (2x step cost, ~13 h full-data); slice stem excluded (needs a Kaggle code re-version on the last day).
- **PIECES gate**: add-on = the better of {aardvark mixup, wallaroo ELR} if k16 − indri f0 0.8833 >= +0.001; main loss = the better of {mala GCE, genet ASL} if >= +0.001, else BCE; none -> no combo. Written to `outputs/kouprey/quetzal_pieces.txt`. So far: aardvark +0.0015 qualifies.
- **quetzal f0** = ruru recipe (indri + ViT-Adapter, mix labels) + pieces, patience 6. **Safety gate: k16 >= ruru f0 0.8865** -> quetzal-full. (Mix labels on f0 so the comparison with ruru f0 is label-clean.)
- **quetzal-full** = takhi recipe (b05_full labels, full-data x1) + pieces, SWA over EMA weights at quetzal f0 best epoch ±4 (fixes takhi's 19-27 window confound). Submit chain `outputs/smoke_runs/quetzal_full_submit_chain.sh` (deploy-parity check, kernel-log gate, 16 units). **LB pre-registration: point 0.949, band 0.947-0.951; >= 0.949 the stack beats takhi (0.948), 0.948 inconclusive, <= 0.947 the stack hurts.**
- Confounds named up front: two-plus changes at once (no attribution per piece); pieces were screened on indri, not ruru (the f0 check covers interaction only at one seed).

## 2026-10-21 ~20:40 — fold-0 LB probes of the current screens (user: "submit single models from what we try; ensembles at the end")
- Today's 2 remaining slots (reset 03:00 EEST) go to single-member fold-0 probes instead of QUAD-PF (expected 0.952 = plateau). Gated chains (deploy parity, kernel-log gate), 16 units each, control [INDRI-F0-K16] 0.939 (holdout k16 0.8833).
- **[AARDVARK-F0-K16] PRE-REG**: holdout k16 0.8848 (+0.0015) -> point 0.940, band 0.939-0.942; >= 0.941 mixup transfers (supports the quetzal stack), 0.939-0.940 inconclusive, <= 0.938 hurts. Chain `outputs/smoke_runs/aardvark_f0_submit_chain.sh`.
  - **RESULT 57492916 = LB 0.941** (23:01): **transfers** (+0.002 vs [INDRI-F0-K16] 0.939). Single-fold offset vs k16 holdout +0.0562 (indri +0.0557) — mixup did not lower the offset, unlike the adapter/jitter steps. Caveat: single fold at LB resolution (ruru's f0 +0.004 became +0.001 at x5), so this supports stacking mixup into quetzal, not a standalone x5 claim.
- **[WALLAROO-F0-K16] PRE-REG** (submitted automatically once wallaroo f0 finishes, ~23:30): point = 0.939 + its k16 holdout delta vs indri f0; >= 0.941 ELR transfers, 0.939-0.940 inconclusive, <= 0.938 hurts.
- Plan from here: every finished screen gets a fold-0 LB probe in the next free slot; blends move to the END (after quetzal-full), since six blends sit at 0.952 and only a better member can move them.
- **[TRTAKHI] PRE-REG** (safety blend, user-approved 2026-10-21 ~21:00; chain starts 03:05 EEST Oct 22 to use the last day's slots): MATUKU-TRI-MIX + takhi full-data x1 k16, matuku .40 / takhi .20 / potto .25 / galago .15, 236 units T4x2. Local with ruru-cv5 as takhi's OOF proxy (same architecture; takhi has none): 0.8900 vs TRI 0.8880 (+0.0020, 5/5 folds); nested argmax ~.33/.37/.18/.12 (0.8904). Weighted offset −0.0016 (ruru +0.0635 is the lowest offset in the pool) -> offset rule ~+0.000. **Point 0.952, band 0.951-0.953; >= 0.953 takhi adds, 0.952 plateau (safety net holds), <= 0.951 hurts.** End-of-day small blend with quetzal-full (~76 units: quetzal-full .5 + potto x5 .3 + galago x5 .2, the RURU-TRI template) decided after quetzal-full scores.
- **[TRTAKHI] RESULT** (57502233, scored ~09:45 Oct 22): **LB 0.952** — on the pre-registered point; plateau. Fifth distinct blend at 0.952 (MATUKU-TRI-MIX, LORIS-TRI-K16-MIX, TAKAHE-QUAD, TRI-PF, TRTAKHI). The +0.0020 local blend gain from adding takhi (via the ruru proxy) did not show, consistent with the offset rule (weighted offset −0.0016). Next formulation: a member with a HIGHER offset than the pool (CoAtNet/ConvNeXt ~+0.066, ELR-trained quetzal if its offset is high), not another DINOv2-adapter variant.

## wallaroo (2026-10-21) — ELR early-learning regularisation, fold-0 screen (queue v35x -> v35z)
- **What/why**: indri recipe from scratch (same flags as aardvark minus mixup; seed 2026, mix labels, 60 ep / patience 10) + `--elr-lambda 0.12 --elr-beta 0.7`: per-study, per-label EMA target of the model's own detached predictions; term lambda*mean(w*log(1-(s t + (1-s)(1-t)))) pulls predictions toward their early-learning trajectory so late epochs memorise noisy labels less (Liu et al. NeurIPS 2020, binary form). Control indri f0.
- **Result** (n=881): best k6 0.8818 @ep24 (indri 0.8827, −0.0009) | **k16 0.8842 (+0.0009)** | k22 0.8847 (+0.0012); hard k16 0.7390 (indri 0.7555, −0.0165), typical 0.8967 (+0.0018). Train 0.9443 at best. Early stop ep34.
- **Forensics (plumbing)**: ELR applied (log line + objective terms); |term| grew 0.19 -> 0.39 of BCE from ep1 to ep24 (the target sharpens as predictions do); buffer coverage 0.80 = the training rows (fold 0 held out), i.e. no holdout leakage into the buffer. Not run: lambda sweep.
- **Verdict**: inconclusive, slightly positive at k16/k22 and typical, worse on the 79-study hard cohort (the opposite of what a noisy-label regulariser is meant to do; hard cohort is high-variance). Below the +0.004 screen bar and the +0.001 quetzal pieces bar -> **not stacked**; mixup (aardvark, +0.0015) is the add-on. **Next formulations**: lambda 0.3 (the term was only ~20-40% of BCE), ELR warm-started late (from ep15, when memorisation begins), or ELR on the hard cohort's labels only.
- LB probe [WALLAROO-F0-K16] pre-registered: point 0.940 (0.939 + 0.0009), band 0.939-0.941; >= 0.941 transfers.
- **RESULT [WALLAROO-F0-K16] = LB 0.943** (2026-10-22 00:30): **transfers, above the band** — +0.004 vs [INDRI-F0-K16] 0.939, +0.002 vs [AARDVARK-F0-K16] 0.941. Single-fold offset +0.0588 vs indri +0.0557: ELR raised the local->LB offset by ~0.003, so the local +0.0009 (and the HOLD at the quetzal pieces gate) under-ranked it. Mechanism consistent with the label-source reading of the offset: ELR stops the model memorising the report-derived (LLM) label noise late in training, which costs agreement with those labels locally but helps on radiologist labels. Caveat: single fold at LB resolution. **Consequence: ELR is LB-supported; it cannot be combined with mixup in the trainer, so it gets its own takhi-plus candidate.**

## 2026-10-21 ~23:20 — queue v36: takhi + mixup + GCE / ASL candidates (user: "hard cohort / hard classes are a big issue")
- **Weak findings** (ruru-cv5 OOF k16, the takhi architecture): Lateral OA 0.846 (hard 0.606), MCL 0.855, Effusion 0.857 (hard 0.680), PF OA 0.872 (hard 0.665), Medial OA hard 0.682. The weak classes are the GRADED / borderline findings, not the rare ones (Fracture, 7% prevalence, 0.908) -> label noise (GCE) is the more direct mechanism than imbalance (ASL). Both tested.
- Trainer takes ONE `--loss`: GCE and ASL cannot be combined in one model -> two full-data candidates. Mixup (aardvark) is in both (f0 LB 0.941 vs 0.939). NOTE: locally mixup did NOT help the hard cohort (hard −0.0052, weak-4 −0.0014 at k16); its LB gain came through the typical studies.
- **LOSS GATE (pre-registered)** vs indri f0 k16 (0.8833, hard 0.7555): PASS if delta >= +0.001, or (delta >= −0.0005 and hard delta >= +0.005). Dry-run: aardvark PASS (+0.0015 / hard −0.0052), wallaroo HOLD, coypu HOLD.
- **quetzal-full** (after mala, ~03:00 -> ~09:00) = takhi + mixup [+ GCE if mala passes]. **potoo-full** (after genet, ~13:15 -> ~19:15) = takhi + mixup + ASL if genet passes; else mixup only if quetzal has GCE; else mixup + the loss with the better hard-cohort delta. SWA 22-30 (mixup peaked ep28 vs indri ~23). Both auto-submit (16 units). **LB pre-registration for each: point 0.949, band 0.947-0.951; >= 0.949 beats takhi 0.948.** The quetzal fold-0 stack check is dropped for time; LB is the readout. No local hard-cohort read exists for full-data runs — only the mala/genet fold-0 screens measure it.

## mala (2026-10-21) — pure GCE (q 0.7, bce mix 0.0), STOPPED at ep11 by the user (underfit) -> sungrebe
- Curve (held-out k6 / train) vs aardvark (same indri recipe): ep4 0.8037/0.8164 vs 0.8205/0.8546; ep7 0.8188/0.8428 vs 0.8483/0.8694; ep11 **0.8183/0.8337 vs 0.8645/0.8919**. Flat on BOTH held-out and train from ep7 = underfitting, not overfitting.
- Forensics: loss wired (GCE term falls 0.337 -> 0.283) while the BCE reference RISES 0.59 -> 0.82: q=0.7 GCE down-weights the confidently-wrong cells, so they stop being learned (the documented risk of GCE at high q; the launcher's own header named the fallback `--gce-bce-mix 0.5`). Not a verdict on GCE as an idea: the formulation that would be stacked is the mix, which mala could not test.
- Kept on disk as a partial run (models/mala: best.pt/resume.pt at ep11, no scores_folds.json).
- **sungrebe** (started 2026-10-21 23:56, queue v36b) = mala + `--gce-bce-mix 0.5` (main = 0.5 GCE + 0.5 BCE), same seed/flags; step-0 scales: GCE 0.471, BCE 0.525. Feeds the quetzal LOSS GATE in place of mala.
- **2026-10-22 00:31 queue v36c** (default, user may override): quetzal-full = takhi + **ELR** [+ GCE-mix if sungrebe passes], SWA 20-28; potoo-full = takhi + **mixup** [+ ASL if genet passes; elif GCE passed -> GCE; else the loss with the better hard delta], SWA 22-30. Each LB-supported add-on (ELR 0.943, mixup 0.941 on fold 0) gets its own full-data candidate because the trainer cannot hold both. Same LB pre-registration for each: point 0.949, band 0.947-0.951 vs takhi 0.948.

## sungrebe (2026-10-22) — indri + GCE/BCE 0.5 mix, fold 0: LOSS GATE HOLD
- Config: `outputs/kouprey/sungrebe_f0_launch.sh.staged` = mala + `--gce-bce-mix 0.5` (`--loss gce --gce-q 0.7`), mix labels, seed 2026, fold 0, wall 13,678 s.
- Result: k6 **0.8767** @ep26 / k16 **0.8796** / k22 0.8800 vs indri f0 0.8827 / 0.8833 / 0.8835 -> **−0.0037 at k16**. Hard k16 0.7463 (−0.0092), typical 0.8897 (−0.0052), weak-4 (Lateral OA / MCL / Effusion / PF OA) −0.0019. Train @best 0.9346 (indri ~0.93): fits the training set about as well and generalises worse.
- Forensics: loss wired (log line `LOSS GCE: q 0.7, bce mix 0.5`; step-0 scales GCE 0.471 / BCE 0.525); it trains (train AUC 0.96 by ep35, no collapse). Curve: 0.013 behind indri at ep12, 0.007 at ep23, then flat: the GCE half slows learning without buying robustness that shows up on v2 labels. The hard cohort got WORSE (−0.0092), against the hypothesis that a noise-robust loss helps the tail.
- Gate (v36c, PASS if k16 >= +0.001 or [k16 >= −0.0005 and hard >= +0.005]): **HOLD** -> quetzal-full = takhi + ELR only (started 03:45).
- Caveat: local CV scores agreement with the noisy LLM labels, the same thing ELR's +0.004 LB showed local CV under-ranks. A noise-robust loss could in principle look like this locally and still transfer; no LB probe was spent on it (no slot). Not a verdict on GCE; next formulations: q 0.3, or GCE switched on after the early-learning phase (~ep10).

### quetzal-full — training done 2026-10-22 09:06
takhi recipe + ELR (λ 0.12, β 0.7), full data ×1, mix labels, seed 2026; weights = uniform average of EMA weights epochs 20-28 (QBE 24).
In-sample (trained on these studies, NOT held-out) k6 0.9232 / k16 0.9234 vs takhi-full 0.9202 / 0.9207. No Traceback/OOM; 1 skipped fp16 step/epoch typical.
Packaged to outputs/kaggle_submission/weights_quetzal (378 MB); submit chain outputs/quetzal_full_submit.log launched 09:06.
Pre-registered [QUETZAL-FULL-K16]: point 0.949, band 0.947-0.951 vs takhi-full 0.948.
**RESULT (57512844, scored 11:14): LB 0.946 — below the band, −0.002 vs TAKHI-FULL-K16 0.948.** ELR (+0.004 on the indri fold-0 pair) does NOT stack on takhi. Most likely mechanism: takhi's softboot b05 labels already pull targets toward an image teacher, which is ELR's job too (ELR = EMA of the model's own early predictions as a target), so the two are substitutes, the same overlap pattern as EMA x model averaging (56370559). Not a final-blend member. Next formulation: ELR on the PLAIN mix labels at full data (ruru-full + ELR), where the label noise ELR targets has not already been absorbed.

## ili-pika (2026-10-22) — ruru fold 0 with the WHOLE DINOv2-B stack trainable (queue v36d)
- **What/why (user ~10:15)**: "one try with fold0 with best we have so far with fully trained backbone". Never run on DINOv2 before:
  every DINOv2 arm since zorse trains the last 9/12 blocks (6->9 was +0.0022 OOF / +0.002 LB); the Oct 3 block-gradient probe
  unfroze all 12 only to MEASURE gradients (blocks 0-5 get more relative gradient than 6-11). Recipe = ruru f0 exactly (indri +
  ViT-Adapter, mix labels, seed 2026) with `--unfreeze-last 12` (85.07M trainable, 0.90M frozen = patch/pos embed + cls; factor-LoRA
  now wraps 48 layers of 12 blocks, 4.50M) and `--patience 6` (ruru peaked ep23) to fit the day. Control ruru f0 k6 0.8835 @ep23 /
  k16 0.8865, [RURU-F0-K16] LB 0.943. GPU ~8.5 GB with --grad-ckpt.
- **Queue change**: v36c stopped by PID with genet (ASL, fold 0) at ep11 (held 0.8559 vs indri 0.8689, killed, not a result — user
  chose to free the GPU). Queue v36d: ili-pika -> potoo-full = takhi + query mixup ONLY (no loss piece; ASL never gated) -> nothing else fits.
- **PRE-REG [ILIPIKA-F0-K16]** (chain outputs/smoke_runs/ili-pika_f0_submit_chain.sh, 16 units): LB = ili-pika f0 holdout k16 + 0.0565
  (ruru f0 offset), band +-0.002; >= 0.945 = the 12-block encoder transfers vs [RURU-F0-K16] 0.943. Result: LB pending.
- **LOCAL RESULT (fold 0, 16:23)**: best k6 **0.8760 @ep33** (k16 **0.8794**, k22 0.8792; train 0.9551 @ep33), hard k16 0.7360,
  typical k16 0.8915. ruru f0: k6 0.8835 @ep23 / k16 **0.8865** / hard 0.7486 / typical 0.8984 -> **−0.0075 k6, −0.0071 k16,
  −0.0126 hard**, behind at EVERY epoch (max gap −0.0136 at ep11, at the OneCycle peak; narrowest −0.0069 ep13). Train AUC also
  trailed ruru at matched epochs (−0.01..−0.03), so this is slower optimisation, not overfitting. Curve: slow monotone creep
  0.8730 (ep18) -> 0.8760 (ep33), still inching up when stopped. **Stopped by hand at ep32 (15:50)** to keep potoo-full inside
  its 16:36 start deadline (announced 14:48); resumed with --patience 1, closed at ep34 (ep33 = new best). Not a natural
  early-stop: a longer run might add ~+0.001, not the ~0.007 gap. Pre-reg re-stated with the measured holdout:
  **LB point 0.8794 + 0.0565 = 0.936, band 0.934-0.938**; below the 0.945 bar is expected.
- **LB RESULT [ILIPIKA-F0-K16] 57527296 = 0.930** (submitted 17:00, scored 21:32 -- 4.5 h Kaggle queue on deadline day). BELOW the
  band: −0.013 vs [RURU-F0-K16] 0.943 against a −0.0071 local k16 gap. **Single-fold offset +0.0506 vs ruru +0.0565**: unfreezing
  the early blocks lost locally AND lowered the offset, the same lockstep seen when label/encoder changes overfit the report
  labels (tsessebe +0.0507, mazama +0.0577). Reading: updating blocks 0-2 fits the report-derived target at the expense of
  radiologist-read transfer. Next formulation unchanged: layer-wise lr decay (early blocks ~10x slower).
- Reading: unfreezing blocks 0-2 (and LoRA on them) at the same lr 8e-6 + ViT-Adapter injection at block 0 HURTS on fold 0.
  Next formulation (not run, no time before the deadline): layer-wise lr decay (e.g. 0.75/block from the top) so the early
  blocks move ~10x less, or unfreeze 12 with the adapter lr lowered; neither is a flag in train_v2_folds.py yet.
  Registered: `models/ili-pika` (register_folds.py).

## Shake-up simulation (2026-10-22 ~13:00) — `scripts/shakeup_sim.py`
Fake hidden tests of 1300 studies drawn from the 4407-study OOF (v2 truth), 30% public / 70% private, 4000 draws, members
rank-normalised per fold then blended as shipped. Levels for the private half: random; per-label prevalence tilt (log-odds
N(0,0.4)); hard cohort x2.
- **Absolute shake-up**: private macro-AUC sd 0.0039-0.0040 (random), 0.0055 (prevalence); private-minus-public sd 0.008-0.009.
  Hard x2 lowers EVERY candidate by ~0.009 together.
- **Relative shake-up ~nil**: candidates move together; TAKAHE-QUAD minus MATUKU-X5 private diff +0.0055, sd 0.0011, solo beats
  QUAD in 0.0% of draws, public->private order flips 0.1%. Local ordering is stable under all three levels:
  TRTAKHI(ruru proxy) 0.8900 > QUAD 0.8892 > MATUKU-TRI-MIX 0.8880 > LORIS-TRI 0.8869 > MATUKU solo 0.8837 > LORIS 0.8807 > TAKAHE 0.8801.
- **Pair value**: E[max private] of QUAD + any solo = QUAD alone (+0.0000); QUAD + TRTAKHI +0.0008 (local labels only).
- **Blind spot**: the sim cannot see the label-source offset (report-derived local labels vs radiologist reads), which differs by
  family by ~0.002-0.008 and is what actually separated these candidates on the public LB. TRTAKHI's lead rests on ruru as a
  proxy for takhi (no takhi OOF exists).

## potoo-full (2026-10-22 16:23 -> 21:54) — takhi recipe + query mixup, full data x1 (queue v36d)
- Config: takhi recipe (ruru + softboot b05_full labels, all 4407 studies) + `--query-mixup-alpha 0.4 --query-mixup-p 0.5`
  (aardvark, f0 LB 0.941 vs indri 0.939), SWA uniform average of EMA weights over epochs 22-30, seed 2026; no loss piece (the
  ASL screen genet was stopped for ili-pika, so ASL never gated). Script `outputs/kouprey/takhiplus_full_launch.sh`
  (N=potoo-full, PFILE=outputs/kouprey/potoo_pieces.txt).
- Training: 30 epochs at ~661 s/epoch, 0 Traceback/OOM; in-sample monitor (trained on these studies, NOT a score) 0.9223 k6 /
  0.9221 k16 @ep30 (takhi-full in-sample 0.9202, quetzal-full 0.9234). Loss 0.4681 (ep1) -> 0.3838 (ep30), monotone. No held-out
  score by construction.
- **PRE-REG [POTOO-FULL-K16]** (chain `outputs/smoke_runs/potoo_full_submit_chain.sh`, ONE k16 view, batch 2, 16 units):
  point 0.949, band 0.947-0.951; >= 0.949 the stack beats takhi-full (0.948), 0.948 inconclusive, <= 0.947 mixup hurts on
  softboot labels (as ELR did: quetzal-full 0.946). Chain launched 22:06. Deadline risk: ILIPIKA-F0-K16 took 4.5 h to score
  today, so this score may land after the 02:59 final-selection deadline. Submitted 22:14 as 57535866 (gate OK, fold-0 fingerprint ok).
- **LB RESULT [POTOO-FULL-K16] = 0.948** (scored 00:25, 2.2 h queue): inside the pre-registered band, **= takhi-full 0.948 ->
  inconclusive** by the pre-registered rule. Query mixup, which was +0.002 on the fold-0 LB pair on mix labels (aardvark 0.941 vs
  indri 0.939), does not add on top of softboot labels at LB resolution; unlike ELR (quetzal-full 0.946) it does not hurt either.
  Reading: softboot labels already supply the regularisation that mixup/ELR target (soft image-teacher targets), so the two
  are near-substitutes. Next formulation: mixup on plain mix labels at full data (ruru-full + mixup), the setting where its
  fold-0 gain was measured. Final picks unchanged (needed >= 0.951).
