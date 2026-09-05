# NEXT STEPS — submission, stage-2 stacking head, report-embedding distillation

Written 2026-08-16, after a grilling session. Every decision below was taken explicitly;
where a decision was *deferred*, this doc says so rather than assuming.

**Sequencing is strictly serial.** Step 2 does not start until step 1's numbers are in;
step 3 does not start until step 2's numbers are read together and step 3 is re-confirmed.
One experiment at a time.

```
step 1   finish 5-fold -> register -> OOF -> blend -> submit v2 alone -> submit 5-blend
   |
step 2   bank v1 (frozen encoders) -> rank head variants -> winner
   |
  <-- STOP. read numbers together. decide whether step 3 runs at all. -->
   |
step 3   Gate #0 -> distilled stage-1 -> bank v2 -> re-run winning head
```

---

## 0. State at the time of writing

`models/v2-dino-frozen6` — DINOv2-small, last 6 of 12 blocks trainable (10.65 M) at
lr 8e-6, 11.10 M frozen; 3-slice triplets through the **unmodified** patch embed; gated
attention pooling over triplets; slot embedding + metadata MLP (TR, TE, pixel spacing,
slice count); masked mean across slots; linear head. Seed 2026, patience 10.

```
PYTHONPATH=src uv run python scripts/train_v2_folds.py \
  --backbone vit_small_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 \
  --folds 0,1,2,3,4 --out models/v2-dino-frozen6
```

| fold | v2-dino-frozen6 | best ep | baseline `cv5-12sl-60ep` | Δ |
|---|---|---|---|---|
| 0 | 0.8475 | 15 | 0.8390 | +0.0085 |
| 1 | 0.8372 | 18 | 0.8325 | +0.0047 |
| 2 | 0.8658 | 20 | 0.8596 | +0.0062 |
| 3 | 0.8445 | 21 | 0.8374 | +0.0071 |
| 4 | *running* | — | 0.8438 | — |
| mean (f0-f3) | **0.8488** | | 0.8421 | **+0.0066** |

Reference points: baseline CV 0.8424 / OOF 0.8421 · `kernel-baseline-oof` OOF 0.8486 ·
**4-system blend OOF 0.8530** · public LB 0.894 with a measured proxy→true offset of
**+0.052** for the baseline family.

### Caveat to carry forward, not to forget
Fold 3's best epoch (21, 0.8445) is a **single +0.0099 excursion out of a five-epoch
plateau at ~0.836 that reverted immediately** (ep22 0.8333, ep23 0.8295). It is more
consistent with the top of the eval noise band than with a real improvement, and
val-optimal checkpoint selection banks it regardless. The fold-3 number — and therefore
the CV mean — carries a mild upward selection bias. Do not treat +0.0071 on fold 3 as a
clean effect size.

---

## 1. Finish, register, blend, submit

### 1.1 Finish and register
1. Wait for fold 4 (patience 10). Artifacts save on every new best, so a kill costs at
   most the epochs since the last improvement.
2. `LEADERBOARD.md` row: per-fold, CV mean ± sd, OOF, **hard / typical cohorts**
   (`cache/hard_cohort_ids.json`, 441 studies).
3. `EXPERIMENTS.md` entry: config, seed 2026, label set, what changed vs the dual-stage
   arms and why, **including the negative history** (regularisation arms −0.0152…+0.0040,
   SlotHead 0.7723 < linear 0.7799, 3-channel groups 0.7785 ≈ 12ch 0.7799).
4. Run directory contract in `models/v2-dino-frozen6/`: `config.json`, `scores.json`,
   `preds_val.csv`, `preds_train.csv`, `report.html`. Register in the eval explorer at
   http://localhost:8871/eval_dashboard/ and **state the run ID and URL in chat**.
5. **Train AUC** is reported per epoch by this script (unlike `train_folds.py`, which logs
   `"train": null`). Record best-epoch train alongside best-epoch val.

### 1.2 OOF and blend
- Pool OOF with the established rule: **rank-normalise per fold before pooling**
  (measured 0.8421 vs 0.8378 raw — fold models have different score scales and AUC reads
  order).
- Spearman rank correlation of v2's OOF against each of the 4 existing systems. This is
  the number that predicts blend value, not v2's standalone score — a member earns its
  place by decorrelation. Existing reference: ours vs kernel baseline ρ = 0.922, and that
  pair blends to 0.8496 from 0.8421 / 0.8486.
- 5-system rank-mean blend. Compare against **OOF 0.8530**.
- Equal weights first. Fitted weights on 4407 OOF studies overfit the OOF; if fitted
  weights are tried at all, report both and say which is being submitted.

### 1.3 Kaggle — two submissions, in this order
Building the v2 inference path is new work, not a config change to the existing kit:
triplet sampling instead of 12-channel stacking, DICOM header extraction at test time for
the metadata MLP (TR / TE / pixel spacing / slice count — all present in `test_series`),
attention pooling, and a new weights dataset (5 × DINOv2-small).

**Submission A — v2 alone (5 fold-models, rank-mean).**
Purpose is diagnostic: **measure v2's own proxy→LB offset.** The +0.052 we have is a
property of the baseline family, and CLAUDE.md's own rule is that the offset differs per
family. Without this, a 5-system blend tuned on OOF is being trusted on the LB with no
evidence that the two families' offsets are comparable.

**Submission B — the 5-system blend.**

Deployment constants that are *measured* and must not be re-derived by guessing:
- Mount is `/kaggle/input/datasets/<owner>/<slug>/`. **Never hardcode it** — rglob for the
  package, walk for `manifest.json`.
- `kaggle datasets create` skips bare subdirectories → ship a **zip**; Kaggle re-extracts
  into a folder named after the archive, adding a level.
- Pin `"machine_shape": "NvidiaTeslaT4"` or a P100 (sm_60) may be assigned, for which
  current torch has no kernels.
- A kernel's slug comes from its **title**, not the metadata `id`.
- T4: 23 s to ready a member, 83 ms per study-window — **but that constant was measured on
  12-channel slot passes.** v2 does 6 slots × 6 triplets = 36 encoder passes per study per
  fold model, i.e. 180 DINOv2-small passes per study across 5 fold-models. **Measure it,
  do not project from the old constant.** Runtime limit is still unverified; `TIME_BUDGET`
  is set to 8 h.
- Score locally *exactly* as submitted — AUC is rank-based and any global scaling that
  differs between CV and submission changes the metric.

> Submissions require explicit authorisation each time. This doc plans them; it does not
> authorise them.

---

## 2. Stage 2 — permanent stacking layer on frozen encoders

**Decision: the final system is genuinely two-stage.** The 5 `v2-dino-frozen6` encoders
freeze at their val-optimal checkpoints; stage 2 is a separate module, retrainable in
minutes forever. Chosen over "shortlist on the bank, retrain end-to-end" deliberately.

What this buys: stage-2 epochs take seconds, so **every variant gets 5 seeds × 5 folds**
and the noise floor gets *measured* instead of assumed — the first time that has been
affordable in this project. What it costs: the encoder never adapts to the new head, and
whatever ceiling those encoders impose is now the system's ceiling until step 3.

### 2.1 The bank — cross-fit, and why it must be
```
cache/featbank_v2dino_v1/
  feats.npy      (4407, 6 slots, 16 triplets, 384)  fp16   ~487 MB
  mask.npy       (4407, 6)                          bool
  meta.npy       (4407, 6, 5)                       float32   (reuse slot_meta.npy)
  producer.npy   (4407,)                            int8      which encoder made each row
  manifest.json  encoder checkpoints + fingerprints, split file, K, dtype
```

**Cross-fit is not optional.** For each fold *k*, features for the studies *in* fold *k*
are produced by encoder *k* — the one that never trained on them. Using encoder *k* for
all studies would give fold *k*'s training rows memorised features (those encoders sit at
train AUC 0.96–0.98) and stage 2 would learn on an unrealistically easy set. This is
stacking, built correctly from the start.

**K = 16 cached, 6 sampled per epoch.** Freezing the encoder destroys every image-space
augmentation we have — no affine warp, no intensity jitter, no coarse dropout. Sampling 6
of 16 triplet positions is the only real augmentation left; without it the head memorises
in a handful of epochs. Additional regularisation available in feature space: feature
dropout, Gaussian noise, mixup, label smoothing.

**Honest caveat.** Stage-2 model *k* trains on rows produced by four different encoders and
validates on rows produced by encoder *k*. All five share architecture and recipe and
differ only in training fold, so the shift is mild — but it is a shift, and it should be
checked (e.g. per-producer feature mean/std) rather than assumed away.

**Split discipline.** The bank is built against `cache/folds_k5_reporthash.csv` and is
honest **only** under that split. CLAUDE.md records a measured case of exactly this failure
(12.92 → 14.10 when a cached fold-aware channel was reused under a different split). Never
reuse this bank under a different split.

### 2.2 Acceptance gate — decided
1. **Run 0 is the reference.** Reproduce today's head (masked mean over slots + linear)
   *on the bank*. That number — call it **R** — is the comparison target, **not the live
   0.8488.** Frozen features with no image augmentation will score differently, and
   comparing a bank number to a live-training number would attribute that difference to
   the head design.
2. Run 0 across **5 seeds** to measure the actual seed spread **s**.
3. A variant counts if `mean(5 seeds × 5 folds) > R + 2s` **and ≥4/5 folds positive**.
4. Blend value against the other systems is **measured and reported but does not gate**.
   Whether the improved v2 earns its place in the ensemble is a separate question, asked
   after the head is settled.
5. Report **overall / hard / typical** on every variant, and train AUC on every variant.

### 2.3 Variants to rank
`R0` is the reference; the rest are ordered roughly by how much they change.

| id | head | what it tests |
|---|---|---|
| R0 | masked mean over slots → linear | reference (reproduces the current model) |
| H1 | masked mean → **2-layer MLP** | **control**: is any gain just capacity/nonlinearity, not attention? |
| H2 | 12 finding queries cross-attend over **6 slot tokens** | per-finding slot selection only |
| H3 | 12 finding queries cross-attend over **6 × 16 = 96 triplet tokens** | per-finding slot **and** depth selection — the main hypothesis |
| H4 | 2-layer transformer encoder over 6 slot tokens → mean → linear | slot–slot interaction without per-finding queries |
| H5 | 1D conv / BiGRU over the triplet axis per slot, then slot attention | order-aware depth; today's pooling is order-blind by construction |
| H6 | H3 + per-finding readout with a shared trunk | parameter sharing across the 12 findings |

H3 is ~0.3 M params (12×256 queries + a 4-head MHA at d=256 + 12 readouts).

**H1 is not optional.** It is the control that separates "attention helps" from "the linear
head was simply too small", and without it a win by H2/H3 is uninterpretable.

**Prior worth stating, and why it is weak.** A per-diagnosis `SlotHead` was measured *worse*
here — 0.7723 vs 0.7799 for a linear head. That was under the EfficientNet full-finetune
regime where everything was broken (train 0.95 / val 0.78). It is not a clean prior against
H2/H3 and should not be treated as one.

### 2.4 Test-time composition — decided by construction, must be verified
Test studies have no fold, so all 5 encoders run and all 5 stage-2 models run; predictions
are rank-mean pooled, the same rule used everywhere else. This must be **scored locally in
exactly that configuration** before it is submitted.

### 2.5 Files to create
- `src/dualstage/featbank.py` — build / load / sample.
- `scripts/build_featbank.py` — one pass per fold encoder over its own val studies.
- `src/dualstage/stage2.py` — the head variants above, one class each.
- `scripts/train_stage2.py` — 5 folds × 5 seeds, incremental JSONL, artifacts on best.

Import `src/thread_guard.py` first in every entry script. Register the entrypoint with
`monitor.py`. Every run emits `report.html`.

---

## 3. Report-embedding distillation — FULLY SPECIFIED, NOT STARTED

**Do not start this until step 2's numbers have been read together and step 3 is
re-confirmed.**

### 3.1 Why it is worth considering
The pipeline currently compresses a full multilingual radiology report into **12 bits**.
Measured label quality against the 58 gold-annotated studies:

| label source | vs gold-58 |
|---|---|
| lexicon extractor (`cache/labels_lexicon_v1/`) | 0.8138 |
| LLM-derived table (what we train on) | 0.8700 |
| our model on the public LB, vs real radiologist labels | 0.894 |

The student appears to beat its own teacher's agreement with gold, consistent with the
label noise being largely random and the model averaging over it. **58 studies is a
terrible sample** — CLAUDE.md already records a gold-58 per-fold spread of 0.699 to 0.961 —
so these numbers *order* the label sources, they do not measure them.

### 3.2 Decision: labels stay frozen
The embeddings are an **auxiliary distillation target**, not a new label set. Re-deriving
labels would invalidate every row in `LEADERBOARD.md` and require dual-reporting through a
transition. Not now.

`Report` remains **train-time only**. The inference path never touches text — that is a
hard validity rule, not a preference.

### 3.3 Artifact
Multilingual **alignment-trained** encoder (BGE-M3 or multilingual-e5-large), so a German
and an English report of the same finding land in the same region — that is literally what
"language agnostic" has to mean here. One pass over 4407 reports, minutes on GPU, no
generation step and therefore nothing to hallucinate.

```
cache/report_emb_v1/
  emb.npy        (4407, D)  float32, L2-normalised
  uids.npy       (4407,)    aligned to the cache's uid order
  manifest.json  model id + revision, pooling, max_len, preprocessing
```

Known weakness, accepted: general-domain, so it may not separate "grade 2 chondromalacia"
from "grade 3" as sharply as a biomedical encoder would. The documented alternative if
Gate #0 comes back weak is: local LLM translates to English (cached, inspectable) → a
biomedical encoder (MedCPT / BioLORD).

### 3.4 Gate #0 — run this BEFORE any GPU time

CLAUDE.md's rule: regress the production model's residual on the candidate signal, with a
shuffled control, **first** — one campaign produced 13 consecutive nulls because this was
run last.

The naive version does not work here: the labels are *derived from* the report, so the
embedding predicts the labels trivially and the gate would pass for free. The question that
actually matters is different, and step 2's bank answers it directly:

1. Fit `emb ≈ ridge(labels_12)` and take the residual `emb_resid` — the part of the report
   that the 12 labels do **not** carry.
2. From bank v1, mean-pool each study's image features. Fit
   `emb_resid ≈ ridge(image_features)` under the frozen 5-fold split, cross-validated R².
3. Compare against a **label-shuffled control**.

Reading: if image features cannot predict `emb_resid` above the control, the extra report
content is **not visible in the images**, and a distillation loss would be asking the
encoder to fit noise. That is a kill signal for this formulation — and it costs minutes of
CPU, no training.

### 3.5 If Gate #0 clears
New stage-1 run, v2 recipe unchanged plus one term:

```python
loss = bce(head(pooled), labels_v2) \
     + lam * (1.0 - F.cosine_similarity(text_proj(pooled), emb_NOLANG, dim=-1)).mean()

# CORRECTED 2026-08-17: the target is the LANGUAGE-RESIDUALISED embedding
# (`emb_nolang.npy`), not the raw one. Images predict report language at 0.854 accuracy, and
# the raw embedding encodes language at 0.964 — so the raw target lets the encoder satisfy
# this term by identifying the acquisition site instead of the finding. Residualising drops
# language predictability to chance (0.500) and leaves label AUC unchanged (0.9051 -> 0.9071).
# Measured Gate #0 falls from R2 0.183 to 0.081 once language is removed, i.e. MORE THAN HALF
# of the apparent signal was the shortcut.
```

- `text_proj`: `Linear(d_model, D)`, new parameters, `lr_new`.
- Sweep `lam ∈ {0.05, 0.2, 0.5}`. Report the loss-scale audit — the two terms must be
  compared in the same units before any conclusion, per `nn-forensics`.
- First run is a **plumbing test, never a verdict**: gradient flow into the *shared*
  encoder parameters, a `lam` sweep, an input-shuffle probe (shuffle the report↔study
  pairing; the aux loss must get worse), and eval-path verification that text is absent at
  inference.
- Judged on the full 5 folds against `v2-dino-frozen6`.

### 3.6 Then
Rebuild the bank (`featbank_v2dino_v2`) from the distilled encoders and re-run step 2's
winning head on it. The stage-2 tooling and the head design both carry over unchanged —
that is why step 2 comes first even though its encoders are the ones step 3 replaces.

---

## 4. Deliberately not decided

- **Widening the bank to other systems** (cv5-12sl-60ep, kernel-baseline members) to make
  stage 2 a learned ensembler over representations rather than a rank-mean over
  predictions. Genuinely the bigger prize, deferred on purpose: doing it at the same time
  as the head redesign confounds "better head" with "learned ensembling", and a null result
  would be uninterpretable. It is a strict superset of the same infrastructure, so nothing
  built in step 2 is wasted if we go there.
- **Spatial granularity in the bank** (a 4×4 pooled grid per triplet, ~1.95 GB) — would let
  the head attend to medial vs lateral compartment. ~36× the overfit surface with no
  spatial augmentation to hold it back.
- **Modification 2, change 4** — the variable-size series set that would recover the 4,241
  discarded series (17% of 24,371). Needs a series-indexed cache, not the current
  `(4407, 6, 24, 336, 336)` slot memmap.
- **Re-deriving labels as `labels_v3`** with a local LLM. Highest ceiling of anything in
  this doc, and the one that breaks leaderboard comparability.
- **The baseline's train AUC** — still never measured; `train_folds.py` logs
  `"train": null`. A ~3 min job on a saved checkpoint, deferred because it starved the
  dataloader when run concurrently. Run it when the GPU is idle.

## 5. Standing rules that apply to all of the above
- Never commit. Never submit to Kaggle without explicit authorisation, each time.
- Full 5-fold is the standard; a single-fold number is not a result.
- Report **overall / hard / typical** and **train alongside val** on every scored run.
- After every scored experiment: `LEADERBOARD.md` → `EXPERIMENTS.md` → eval explorer →
  durable memory if a lesson emerged.
- Verify kills before relaunch (`pkill` exiting non-zero killed nothing — confirm with `ps`).
- Visualize before killing: per-study deltas vs the base with most-helped and worst-hurt
  studies named.
- Nothing here is a kill verdict. Numbers and a recommendation go to the user; the terminal
  call is theirs.

---

# NEXT STEPS — localization by cropping (agreed 2026-08-17)

Ordered as agreed. Item 4b (SAM→DINOv2 latent distillation) is **explicitly dropped**.

| # | step | cost | gated on |
|---|---|---|---|
| 1 | Inspect existing attention maps | mins | — (queued) |
| 2 | Finish distillation: 5 folds at the winning λ | ~7 h | λ sweep |
| 3 | Depth-position auxiliary head | ~1.5 h | — |
| 4 | **Crop to the joint** — the RSNA-winner pattern | see below | 1 |
| 4a | Contour-enhancement probe view | ~30 min | — |
| 4c | MedSAM as an annotation multiplier | days | 1, 4 |
| ~~4b~~ | ~~SAM→DINOv2 latent distillation~~ | — | **DROPPED** |

## Why cropping, and why it is the right pick from the SAM discussion

`SAM` is **class-agnostic**: it proposes regions without naming them. Our deficit is
**class-specific** localization — not "there is a boundary" but "this is the medial meniscus and
it is torn". DINOv2 already carries boundary/region structure (its patch features support
segmentation from a linear head), so a SAM *latent* target would mostly duplicate what the
encoder has. Vanilla SAM is also documented to transfer poorly to MRI zero-shot, which is why
MedSAM exists. Hence 4b is dropped and SAM is demoted to an annotation tool (4c).

What past RSNA winners actually did is **localize-then-classify**: 2022 cervical spine fed
segmentation masks as extra input channels; 2024 lumbar spine localized levels in 3D and then
classified multi-view crops. Cropping is the cheap end of that pattern and needs no external
labels at all.

## 4 — Crop to the joint: TWO benefits, only ONE is cheap

Current pixel path: 130 mm crop, 336 px, band 0.20-0.80, cached as
`cache/dualstage_24sl_336px` (66.7 GB, `(4407, 6, 24, 336, 336)`).

**(i) Framing** — the model stops spending capacity on femoral/tibial shaft. Testable on the
EXISTING cache: crop the cached 336 px image vertically and resize back to 336. No re-decode.
~30 min via the `tta_probe.py` view library, all 5 folds, leak-free.

**(ii) Effective resolution** — the joint occupies more pixels. This **cannot** be obtained from
the cache: cropping cached pixels and upsampling adds no detail. It requires a full re-decode at
a tighter crop (a second 66.7 GB cache, or a smaller one at reduced `k_cache`).

**So: run (i) first.** If framing alone helps, that justifies the rebuild for (ii). If it does
not, a 66.7 GB re-decode has been avoided. Start at ~20% off the height axis as proposed, and
sweep 10/20/30% since the probe machinery makes extra views nearly free.

Caveat to check while probing: laterality is normalised and the crop is centred on the joint by
`CROP_MM`, so a *symmetric* vertical crop is the safe default. An asymmetric one risks clipping
the patella (superior) or the tibial plateau (inferior) differently across studies, and slot 2
(AX_FLUID_FS) is the most information-dense slot — dropping it cost −0.0266 on fold 1 — so watch
its per-slot delta specifically rather than only the aggregate.

## 3 — Depth-position auxiliary head (no external data, no compliance question)

Predict each triplet's normalised slice position from its own features. Motivation is measured,
not assumed: on the frozen-feature bank the **depth-order conv H5 won (+0.0015, best of 7)**
while per-finding attention heads *lost* (H2 −0.0059, H3 −0.0028). The spatial axis that pays is
depth, and the attention heads most likely failed for lack of signal to learn from rather than
being the wrong architecture — which is exactly what step 1 tests.

Reuses the `text_dim` plumbing added for text distillation: a second small head on the
per-triplet features, same loss-scale audit, same shuffle probe.

## 4a — Contour enhancement (the cheap version of the SAM augmentation idea)

Add an unsharp-mask / Sobel-boosted view to the `tta_probe.py` library and measure it on 5 folds.
If plain edge enhancement helps, contour emphasis has legs and better contours might do more. If
it behaves like `blur` — our **worst** single view at −0.0071 — then pushing the input off
DINOv2's pretraining distribution costs more than the edges are worth, and no amount of SAM
quality fixes that. Prior is not encouraging: every intensity transform we measured was
inert-to-negative while geometric ones helped.

## 4c — MedSAM as an annotation multiplier

Not as a teacher — as a way to make class-specific labels cheaply:
hand-annotate 50-100 studies with a few clicks per structure (ACL, medial/lateral meniscus) →
expand clicks to masks with **MedSAM** → train a small segmentor → pseudo-label all 4,407 → use
masks for cropping or as extra input channels. Sidesteps the external-dataset licensing question
entirely because the annotations are ours.

**Step 1 ran 2026-08-18 and the gate as written was wrong.** The attention pool operates over
**depth** (which triplet), whereas cropping and masks address **in-plane** localization — two
different things, so step 1 cannot gate step 4. What step 1 actually found: attention is
study-specific where the signal is (AX_FLUID_FS 92%, COR_FLUID_FS 80%) and collapses to a fixed
"last triplet" habit on the two slots that matter least (SAG_FLUID_NOFS 29%, SAG_T1 33%).

Consequences: **step 3 (depth-position aux head) is DEMOTED** — depth localization already works
where it counts. **Step 4 (cropping) is unaffected** and proceeds on its own merits. 4c remains
open, because nothing measured so far says whether the model finds the right *structures within* a
slice.
