# Experiment journal — RSNA Knee Abnormality 2026

One entry per scored run, including negatives: config path, seed, code/label-set version,
what & why, result. Newest first.

---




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
