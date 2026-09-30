# Subset-invariant latent representation — brainstorm + literature (2026-09-19)

**Status: DISCUSSION ONLY. Nothing implemented.** User's idea: *"train a sort of VAE such that giving 1 2 3 4 5
and so on series should learn in a contrastive way to represent them the same — the goal would be to have the 3
series output same embeddings as the 6 series. And then work on the latent representation."*

---

## 1. The central tension — CONFIRMED by three independent theorems

Training `f(subset) ≈ f(full set)` with a **symmetric** invariance objective provably discards exactly the
task-relevant information unique to the withheld views. It is zero **if and only if** the views are mutually
redundant for the labels.

- Tsai et al., ICLR 2021, *Self-supervised Learning from a Multi-view Perspective* — Thm 1: the SSL
  representation loses **at most, and in the worst case exactly, `ε_info = I(X;T|S)`**.
- Wang et al., CVPR 2022 (oral), *Rethinking Minimal Sufficient Representation in Contrastive Learning* —
  Thm 1: the minimal sufficient representation has a gap of `I(v₁,T|v₂)` to the upper bound; Thm 2: the Bayes
  error floor is set by the **three-way** shared information alone.
- Liang et al., NeurIPS 2023, *Factorized Contrastive Learning* — names it the **uniqueness gap**,
  `I(X₁,X₂;Y) − I(Z₁,Z₂;Y) = U₁ + U₂`.

**We have already measured our own non-redundancy, this morning** (`outputs/variable_input/ablate_wmil.json`):
withholding the coronal fluid-sensitive fat-suppressed series costs **−0.0130** fold-0 AUC; axial FS −0.0120;
sagittal FS −0.0062. So the series are **not** mutually redundant, and a naive symmetric objective would forfeit
approximately that much by construction. **This is the single most important constraint on the design.**

There is also a directly comparable medical number: **CoPAS (Nat Commun 2024)** on 12 knee-MRI abnormalities
drops **0.812 → 0.721** macro AUC when only PDW remains, bone contusion **0.821 → 0.698** (confounded with a
centre shift, per the authors).

---

## 2. The fix is ASYMMETRY, and it removes the collapse risk entirely

With a **frozen full-set teacher** `T(·)`, a constant student `c` incurs loss `E‖T(x) − c‖²`, minimised at
`c = E[T(x)]` with value `tr Var(T(x)) > 0`. **Collapse is not a stationary point at all** — no predictor head,
no negatives, no centering needed *for that purpose*. Contrast with the symmetric case, where BYOL/SimSiam show
the constant map IS a global minimiser and stop-gradient is what prevents it (SimSiam: ImageNet linear
**67.7 → 0.1** without stop-grad).

**DINO is the closest structural analogue to our setup**: the student sees local crops, the teacher sees global
views, same modality, "encouraging local-to-global correspondences". Replace crops with series subsets and it is
our problem exactly.

**DINO's loss ablation should decide ours (Table 14, identical setup):**
| loss | linear | k-NN |
|---|---|---|
| cross-entropy on a sharpened softmax | **76.1** | **72.8** |
| MSE on ℓ2-normalised outputs | 62.4 | 52.6 |

A 14-point gap for the same architecture. **Do not default to MSE between embeddings**, which is the obvious
first implementation and the wrong one.

---

## 3. The VAE part: right instinct, one specific flaw for OUR data

Product-of-Experts (**MVAE**, Wu & Goodman NeurIPS 2018) is the principled version of the user's idea:
`q(z|X) ∝ p(z)·Π_{i∈X} q̃(z|xᵢ)`, closed form `μ = (Σ μᵢTᵢ)(Σ Tᵢ)⁻¹`, `V = (Σ Tᵢ)⁻¹`. A missing series simply
drops out of the product — **variable K is free, not engineered**. Precision grows exactly:
`T_joint = T₀ + Σ_{observed} Tᵢ`, so "same embedding" becomes "same location, tighter posterior", which
**dissolves the tension in §1**.

**But that is the correct Bayesian update only if the experts are conditionally independent given z.** Our
experts are sagittal, axial and coronal acquisitions of *the same knee at the same moment*. They are about as
far from conditionally independent as multimodal data gets, so a PoE would report precision growing ~linearly in
series count when the true information gain is heavily sub-linear. **Consequence:** if we only use the posterior
*mean* and feed it to a classifier, the miscalibration is mostly harmless — but then we were never using the
distribution, and the VAE framing bought us nothing. If we use the *width* for uncertainty, weighting or
abstention, it will be wrong in a systematic, subset-size-dependent direction.
(Mancisidor et al. 2025 propose CoDE, modelling `σᵢⱼ = ρσᵢσⱼ`, reducing to PoE at ρ=0.)

**The documented PoE pathology we would inherit:** a PoE trained on mostly-complete data leaves the rarely
decisive series' encoder nearly untrained, and it is then useless exactly when needed. Measured — MoPoE Table 2,
latent linear probe: MVAE M-only 0.90 / **S-only 0.44** / all-three 0.96. Mixture-of-Experts has the opposite
failure: MMVAE **degrades** with more inputs, 0.95 (one view) → 0.86 (three), because a mixture "is not able to
learn a distribution that is sharper than any of its experts".

---

## 4. The decoder is NOT the mechanism — four independent confirmations

| system | the alignment term | effect |
|---|---|---|
| **MVTCAE** (NeurIPS 2021) vs MVAE | forward-KL from the joint posterior to each view posterior | same PoE encoder, same decoders; the KL gets the entire gain. Forward KL is **mode-covering**, deliberately against over-confidence |
| **GMC** (ICML 2022) | InfoNCE with the **complete representation as anchor**, no decoder at all | sound-only **93.04** vs MVAE 61.75, MMVAE 69.43; 68% fewer params than MMVAE |
| **Relating by Contrasting** (ICLR 2021) | contrastive term added to MVAE | SVHN latent accuracy **64.12 → 81.07** |
| **KD-Net** (MICCAI 2020) | bottleneck KL, frozen multi-modal teacher | mono-modal student |

**Honest counterweight (MAE, CVPR 2022):** linear probes systematically understate reconstruction. MAE linear
probe 73.5 vs MoCo v3 77.6, but fine-tuned MAE 85.9 vs 84.1, and **tuning one block takes MAE 73.5 → 81.0**.
If our downstream head is a full trainable classifier rather than a linear probe, this literature is the wrong
guide. Also: no paper runs a controlled head-to-head of a multimodal VAE vs a multimodal contrastive encoder
with identical encoders, data and probe. **That comparison does not exist.**

---

## 5. The baseline we must beat FIRST — HeMIS

**Havaei, Guizard, Chapados, Bengio, MICCAI 2016, "HeMIS: Hetero-Modal Image Segmentation"** is the canonical
medical answer to this exact problem statement, and it predates Deep Sets by a year. Embed each modality into a
**shared latent space where arithmetic is well defined**, then pool **mean AND variance** across whatever is
present: `φ = [Ê(φ(x)), V̂ar(φ(x))]`. Any subset works, no combinatorial imputation models, "degrades remarkably
gracefully when modalities are removed". Trained with random modality zeroing.

**The variance channel is the part worth stealing.** It encodes how many series are present and how much they
agree — exactly the information a plain mean throws away, and exactly what our masked mean currently discards.
**This is a cheap experiment on our existing stack and the literature says it is the thing to beat before
building anything generative.**

Also relevant: **PIMMS** (MICCAI-W 2018) does HeMIS when modality labels are unknown (we have plane / fluid /
fat-sat tags, so we likely do not need it); **U-HVED** (MICCAI 2019) is the PoE version in 3D medical imaging;
**ShaSpec** (CVPR 2023) splits shared vs modality-specific encoders and imputes a missing embedding as the mean
of the available shared features; **mmFormer** (MICCAI 2022) notes distillation needs `2^N−2` student models
while a dropout-trained transformer "only learns once".

---

## 6. Where I would still push back, on OUR evidence

1. **Compression runs against our own best result.** Window-MIL's entire **+0.019 LB** came from *refusing* to
   compress — score every patch, top-32 per series, max across series. A single study-level latent is the
   opposite move. Any latent should ride **alongside** the patch readout, not replace it.
2. **A new family means an unknown proxy→LB offset.** Ours span +0.042 to +0.076 and local ranking has misled us
   across families six times.
3. **GMC's published form does not cover intermediate subsets** — singletons plus the complete set only. For a
   variable series set we would have to close that gap ourselves.
4. **What the idea buys that nothing else does:** it needs **no labels**. Only **58** studies carry real host
   annotations; the other 4,349 are trained against LLM-derived report labels, and that axis has produced four
   consecutive LB nulls. Subsets are also a **26x augmentation**: 115,481 (study, subset) pairs against 4,407
   studies, 95,351 of them with ≥2 series.

---

## 7. Proposed ladder (not yet named as arms, not queued)

0. **FREE PROBE, no training.** Embed each study under several subsets with an existing checkpoint. Measure how
   far the pooled representation moves, and whether a linear map recovers the full-set embedding from a
   3-series one. If it is already nearly recoverable, the objective has little to teach — we learn that in an
   afternoon, inference-only. Same shape as the ablation gate that demoted the axial-T1 arm.
1. **HeMIS moment pooling** — replace the masked mean with `[mean, variance]` across present series. Cheapest
   possible change, literature says beat this first.
2. **Frozen-teacher alignment** — full-set teacher, subset student, cross-entropy on sharpened softmax (NOT
   MSE). No decoder, no collapse risk.
3. **PoE posterior** — only if step 2 works AND we actually want the uncertainty; carry the dependent-expert
   caveat from §3.
4. **Decoder** — last, and only if something demands it.

Names to be assigned when these become arms. Nothing queued; GPU is full with the CNN and EMA lanes.

---

## 2026-09-19 23:00 — STARTED (user: "Subset-invariant latent let's go with this")

**Rung 0 — probe, running** (`scripts/sil_probe.py`, log `outputs/subset_latent/probe_v2dinobase.log`).
On `v2-dinobase-frozen6` the classifier path is exactly decomposable (no slot_attn / label_q): per-series tokens
are independent, the study embedding is their masked mean, output = `head(pooled)`. One forward per study gives
every subset's embedding and prediction analytically. **Exactness gate:** the captured tokens, re-pooled and
re-headed, must reproduce the model's own output to 1e-3 — passed on every batch so far. Measures per subset rule
(drop each slot; keep 2; keep 1): drift vs between-study distance, AUC cost, and the fraction of the cost a
cross-fitted ridge map subset→full wins back.

**Rung 1 — `dunnart`, training** (`outputs/subset_latent/queue.sh`). HeMIS moment pooling: `--series-moments 1`
adds a zero-initialised `head_std` on the masked std of the series tokens. Smoke-tested: step-0 output
bit-identical to mean pooling (max |diff| 0.00e+00); gradient reaches `head_std`; single-series spread = sqrt(1e-6).
Put on the EXACT `bharal-cls-ema` fold-0 command + one flag (a same-code control; the plain CLS control
`v2-dinobase-frozen6` predates the current trainer and does not record its schedule). **Control 0.8770.**
Plumbed through `infer_v2.build_member` so a winner can ship.

**Names (checked in bash against models/, configs, logs, docs; `kinkajou` used as the positive control):**
`dunnart` (rung 1), `phascogale` (rung 2, frozen-teacher distillation), `antechinus` (rung 3, PoE posterior).
Spares: `ningaui`, `planigale`, `kultarr`, `mulgara`.

**Rung 2 is not built yet.** It needs: a frozen full-set teacher forward, a subset sampler over present series,
and a sharpened-softmax cross-entropy between student(subset) and teacher(full) outputs (DINO's CE, not MSE).
Its design should be set by the rung-0 numbers: a high recovered fraction means a cheap map suffices; a low one
means the missing information is genuinely absent and distillation will mostly teach hedging.

### Rung 0 RESULT (2026-09-19 23:10) — see EXPERIMENTS.md
Drift is large (drop one FS series ≈ 0.3 of the between-study distance; keep-1 ≈ 1.0), but a linear map recovers
≤ 24% of the loss, and negative for small subsets. The objective has work to do; most of it is information that
is genuinely absent. **Rung 2 redesign:** teacher = EMA of the student on the full set (stop-grad), student sees a
random subset, CE on sharpened outputs, weight λ; judged on FULL-SET holdout AUC + stratified by native K. Goal
reframed: a regulariser that helps low-K studies without costing full-input ones.

### Rung 2 `phascogale` — BUILT and QUEUED (2026-09-19 23:30), `outputs/subset_latent/queue_rung2.sh`
`--subset-distill λ --subset-keep-p p --subset-tau τ` in `train_v2_folds.py`. Teacher = `ema.module` on the full
present set under no_grad; student = live model on `subset_mask(m, p)` (each present series kept w.p. p, ≥1 kept,
always a strict subset when ≥2 present — unit-tested over 6,000 draws: never keeps an absent series, never empty,
never the full set). Loss `λ·BCE(student_logits, sigmoid(teacher_logits/τ))`. Guards: requires `--ema-decay`;
refused on xview/anchored arms (their geometry is prepared against the present mask).
Host = window-MIL + EMA; exact `wmil-ema` fold-0 command + one flag; **control 0.8653**. Plumbing run: term at
34% of the BCE at step 0 with λ 0.5. **Memory ~18 GB — cannot share the card with dunnart (OOM'd), so it waits.**
Judge on: full-set fold-0 holdout vs 0.8653, AND AUC stratified by native K (2–3 vs 4–6 series) from preds_val.

---

## 2026-09-20 01:20 — `antechinus`, the STANDALONE model: built, runs, DOES NOT WORK YET

User pushed back that rungs 1–2 are bolt-ons, not the idea. Correct. `src/dualstage/sil.py` +
`scripts/sil_train.py` are the separate, label-free model: per-series Gaussian experts fused by a PRODUCT, so a
missing series drops out of the product and variable K is free; subset posterior pulled toward a stop-gradient
full-set posterior; the subset's latent must also reconstruct the summaries of series it was NOT shown. Trains on
the frozen DINOv2-B bank (4407×6×16×768) in ~2 min, so it is iterable.

**Measured, with a TRUE baseline (masked mean of the RAW bank features): raw 0.7838 vs learned latent 0.4822 —
chance. The model is broken, not merely weak.** Four bugs found and fixed so far, each exposing the next:

| # | symptom | cause | fix |
|---|---|---|---|
| 1 | probe at chance, KL 7,635 | unbounded expert precision; KL summed over 128 dims | clamp logvar to [-2,2]; KL per-dim |
| 2 | "baseline" also at chance | the baseline used the model's OWN untrained layers | added raw-bank-feature reference |
| 3 | align 0.08 → 4.5e6, divergence | unbounded posterior means | LayerNorm before the mu/logvar heads |
| 4 | recon → 0.0048, latent carries nothing | reconstruction TARGET was the model's own learnable summary, so the pair collapsed | target = frozen raw bank features |

**Open, and the reason it still fails:** the alignment term keeps growing (16 → 384 over 40 epochs). Diagnosis:
PoE precision is the SUM over present experts, so the teacher is necessarily sharper than any subset student;
a KL (or a Mahalanobis under the teacher's variance) asks the student to match a precision it cannot reach, and
as the experts sharpen the denominator shrinks and the term inflates. **The objective is fighting the fusion
rule.** beta=0.001 is also too weak to hold the mean norms down.

**Next step, concrete:** build the DETERMINISTIC version first — per-series encoder → masked mean/attention fuse
→ one vector; align subset to full by cosine on L2-normalised embeddings (no variance anywhere); keep the
held-out-series reconstruction. Prove the latent beats raw 0.7838 and that subset drift falls below the frozen
classifier's 0.31 / 0.65 / 1.08. ONLY then re-introduce the posterior, with the alignment on centres and the
width left free to follow the expert count. Do not iterate further on the variational version until the
deterministic one clears the baseline.

---

## 2026-09-20 13:30 — `antechinus-text` WORKS. The report embedding was the missing ingredient.

User's idea: make the VAE also output the latent of the report text. Built as the deterministic rung (no variance:
the variational version was fighting its own fusion rule, see above) with THREE decoder targets from one latent —
the report embedding, the summaries of series NOT shown to the encoder, and agreement with the full-set latent.
Trained label-free on the frozen DINOv2-B bank, 40 epochs, ~2 min. Training healthy for the first time: align
0.019 -> 0.003, recon 0.93 -> 0.12, text 1.00 -> 0.44, no divergence, no collapse (z_std 0.02).

**Linear probe on the latent (OOF, 12 labels), and drift = distance to the SAME study's full-set vector in units
of the median distance between DIFFERENT studies:**

| input | latent AUC | raw-feature baseline | latent drift | raw drift |
|---|---|---|---|---|
| all series | **0.8167** | 0.7838 | — | — |
| 2 series | **0.7911** | 0.7155 | **0.246** | 0.748 |
| 1 series | **0.7521** | 0.6612 | **0.416** | 1.175 |

**Three readings.**
1. **It beats the do-nothing baseline by +0.033 on full input.** Every earlier version of this model scored 0.4822
   (chance). The difference is the report target; nothing else about the architecture changed.
2. **It is genuinely subset-invariant.** Drift from 2 series is 0.246 vs 0.748 for raw features and 0.65 for the
   frozen classifier embedding. **From TWO series it scores 0.7911 — higher than the raw features manage with ALL
   series (0.7838).** That is the user's original constraint working.
3. The gain is not just the projection: the model's own mean-pool column (0.8010 / 0.7521 / 0.7012) sits between
   raw and latent everywhere, so the encoder helps and the PoE-free pooled latent helps further.

**Honest placement.** 0.8167 is far below the supervised systems (~0.87), as expected — this never sees the 12
labels. Its value is not as a standalone classifier.

**Next, in order.**
1. **Gate #0 for a blend member:** residual correlation between this latent's probe predictions and
   `bharal-cls-ema-cv5` / `wmil-mlp-cv5`. A label-free representation with a genuinely different error structure
   is exactly the decorrelated peer the ensembling rule says we lack. Cheap: predictions already exist.
2. Feed the latent to the supervised head as an extra input (or blend the probe), measure on fold 0.
3. Only then revisit the variational version, and only if the uncertainty is wanted for its own sake.

### GATE #0 RESULT (2026-09-20 13:45) — the latent CLEARS the decorrelation bar, first time in this project

| vs | latent OOF | system OOF | residual correlation | best blend | gain |
|---|---|---|---|---|---|
| `bharal-cls-ema-cv5` | 0.8166 | 0.8746 | **0.793** | 0.8827 @ w=0.25 | **+0.0082** |
| `wmil-mlp-cv5` | 0.8166 | 0.8617 | **0.776** | 0.8753 @ w=0.35 | **+0.0136** |

Reference: bharal vs wmil correlate at 0.866 (0.884 once both carry EMA). The standing bar for a genuinely
decorrelated peer is < 0.80. **Both pairings clear it** — and this is the first member in the project that does.
A label-free representation trained on a different objective has, as hoped, a different error structure.

**THE CAVEAT THAT DECIDES WHETHER THIS IS REAL.** This project has measured, five times, that
*model-diversity* blends do not transfer to the LB while *variance-reduction* blends do — and the failed ones
were all exactly this shape: a strong member paired with a clearly weaker one (markhor 0.899, radio 0.901 against
~0.939 systems). **This pairing is 0.8166 against 0.8746, a 0.058 gap — the widest we have ever blended.** The
local +0.0082/+0.0136 is therefore the LEAST trustworthy kind of local gain we know of. The blend weight is also
chosen on the same OOF it is scored on, so it is optimistic.

**What would settle it, cheapest first.**
1. Raise the latent's own strength before blending: it is label-free by design, so a supervised fine-tune of the
   same encoder (or a bigger dz / more epochs) costs minutes and directly attacks the "weak member" objection.
2. Fold-wise honesty: refit the blend weight on 4 folds, score the 5th.
3. Only then a submission, and only with the pre-registered expectation that diversity blends have failed 5/5
   here — i.e. this is a test of the RULE as much as of the member.

### 2026-09-20 14:05 — adding SUPERVISION to the latent made it worse on BOTH axes

Attacked the "weak member" objection the obvious way: same encoder, same three self-supervised targets, plus a
supervised head on the latent, trained once per fold on that fold's training studies only (every loss included)
and scored on its held-out fold. ~2 min/fold. `scripts/sil_sup.py`.

| latent | OOF | corr vs bharal-EMA | corr vs wmil | blend gain (bharal / wmil) |
|---|---|---|---|---|
| label-free | **0.8166** | **0.793** | **0.776** | **+0.0082 / +0.0136** |
| + supervised head | 0.8117 | 0.808 | 0.788 | +0.0055 / +0.0107 |

**It got weaker (−0.0049) AND more correlated (+0.015 / +0.012), so the blend gain fell by a third.** Both axes
moved the wrong way at once.

**This is the project's own ensembling law reproducing itself**, and it was written down before this ran:
*"Improving a weak-but-diverse member's standalone score raises its correlation to the others and makes the blend
worse."* Here supervision did not even buy standalone strength — it pulled the latent toward the same labels the
production systems already fit, which is precisely what destroys the decorrelation that made it interesting.

**Consequence: STOP trying to close the strength gap with labels.** The label-free latent at 0.8166 / 0.776 is
the better member, and the way to make it a legitimate blend candidate is to make it stronger WITHOUT pointing it
at the 12 labels — bigger dz, more epochs, more of the report signal, a stronger per-series encoder, or the
pixel/volume decoder the user originally asked for. That is also the honest version of the user's VAE idea.

### 2026-09-20 15:50 — ABLATION: the report target is the mechanism, not a contributor

Identical model, identical settings (dz 256, 120 ep, gamma 5), report term switched off:

| version | OOF probe |
|---|---|
| with the report target | **0.8535** |
| **without it** | **0.7899** |
| raw bank features, no model | 0.7838 |

**Without the report, the whole apparatus is worth +0.0061 over doing nothing.** Subset-agreement and
held-out-series reconstruction — the two objectives this campaign was built around — contribute essentially
nothing on their own. The report target is worth **+0.0636**.

This also re-explains the earlier failures. The variational versions scored 0.4822 and I attributed it to the
PoE/alignment machinery (four bugs found and fixed there, all real). But the deeper cause was that NOTHING in the
objective carried semantic information; the latent had nothing worth encoding. The user's suggestion supplied it.

**Consequence for the direction:** the interesting axis is now the TEXT side, not the subset side.
Cheap next probes, in order: (1) the other report embedding (`report_emb_qwen3-0.6b`) as a second view;
(2) more text weight / text-only objective — does subset-agreement add anything at all on top of it?;
(3) per-finding text targets rather than one whole-report vector.

### 2026-09-20 16:50 — DEPLOYABILITY: the latent is strong at 16 windows and too expensive; cheap at 6 and weaker

| windows/series | latent | raw baseline | latent − raw | projected cost of 1 member |
|---|---|---|---|---|
| 16 (as trained) | **0.8535** | 0.7838 | +0.0697 | 96 triplets/study ≈ **5.7 h** of the 9 h cap |
| 6 | 0.8091 | 0.7508 | +0.0583 | 36 triplets/study ≈ **2.1 h** |

Cutting to 6 windows costs **−0.0444**. About a third of that is simply less input (the raw baseline also falls,
−0.0330); the rest is the model. The mechanism survives the cut (+0.058 over its own baseline) but the member
lands back near where it was this morning, i.e. inside the "strong + much weaker" shape that has failed 5/5 on
the LB. **At 16 windows it cannot be blended (5.7 h leaves no room for the systems it is meant to join).**

Intermediate widths are untested and are the obvious next probe: 10 or 12 windows may keep most of the accuracy
at ~3.5-4.2 h. Do not assume the curve is linear — measure it.

### 2026-09-20 21:50 — WINDOW DISTILLATION removes the cost blocker, and keeps the decorrelation

The latent's strength was bought with input width, which made it unaffordable to blend. Fix: the same mechanism
that worked across series, applied to the WINDOW axis — a student that sees only the first 6 of 16 windows is
pulled (cosine) toward the detached full-width latent, during the same training run. `--win-k 6 --win-lambda 2`.

| six-window model | OOF | cost of 1 member | corr vs wmil | blend gain vs wmil |
|---|---|---|---|---|
| plain | 0.8091 | 2.1 h | – | – |
| **distilled from the 16-window teacher** | **0.8276** | **2.1 h** | **0.749** | **+0.0211** |
| (16-window teacher, for reference) | 0.8535 | 5.7 h | 0.755 | +0.0291 |

**+0.0185 for free at inference.** The distilled 6-window student matches what 10 windows scored unaided (0.8318)
while costing what 6 do. It recovers ~42% of what width was providing.

**It did NOT drag the errors toward the supervised systems** — correlation 0.749, marginally BELOW the teacher's
0.755 and well under the 0.80 bar. So the affordable version keeps the property that made the member interesting.

**Third time this mechanism has paid today**: across series (`phascogale`, +0.0049/+0.0011 on two folds), across
windows (here), and it is the same asymmetric stop-gradient construction in both.

**Status of the user's idea:** it now has a version that is decorrelated (0.749), affordable (2.1 h), and worth
+0.021 in a local blend. **What it still lacks is a deployment path** — it runs off the cached feature bank, not
the packaged inference path, so shipping means building `build_member`-equivalent plumbing for a frozen
DINOv2-B + the sil encoder + the probe head, then the usual verification. And the standing caveat: this is a
DIVERSITY blend, 0/5 of which have transferred to the LB here, and the blend weight is tuned on the OOF it is
scored on. Fold-honest weighting is the cheap next check.

### 2026-09-21 19:05 — capacity is NOT the lever: dz 512 is WORSE than dz 256

Report-only + qwen3, win_k 6 spread, 240 epochs, dz 512: **0.8563** vs **0.8620** at dz 256/120 ep = **−0.0057**.
Doubling the latent and the horizon costs accuracy. Read with the earlier sweeps this is consistent: what has
moved this member is the SIGNAL (report target +0.0636; qwen3 over bge-m3 +0.0040; dropping the subset terms
+0.0075) and what has not is SIZE (dz 128 -> 256 helped only alongside more text weight; 256 -> 512 hurts).

**Consequence:** stop widening. The remaining untried levers are all about the target or the encoder path, not
capacity: a deeper per-series encoder at the same dz, per-finding text targets instead of one whole-report
vector, and the window count under the new report-only objective (never re-swept since the objective changed).

### 2026-09-21 19:30 — what actually moves this member, after a full day of probes

| change | delta | note |
|---|---|---|
| report target (vs none) | **+0.0636** | the mechanism, not a contributor |
| drop subset-agreement + held-out reconstruction | **+0.0075** | the campaign's own premise was COSTING accuracy |
| spread the windows instead of taking the first k | **+0.0229** | my subsampling bug, not a property of width |
| depth 2 in the per-series encoder | **+0.0033** | processing per series, before pooling |
| qwen3 report encoder over bge-m3 | +0.0040 | free: the report is train-time only |
| second report encoder as a joint target | +0.0009 | inside noise, not worth the complexity |
| dz 256 -> 512 | **−0.0057** | capacity in the LATENT is a dead end |
| supervised head on the latent | −0.0049 and correlation +0.015 | pointing it at the 12 labels destroys the decorrelation |

**Standing: 0.8653 label-free, correlation 0.747, blends fold-honestly to 0.8990 vs the shipped 0.8789.**
It now exceeds `tayra-cv5` (0.8622), a 5-fold CNN ensemble costing ~12 GPU-h, while training in a minute on
cached features and never seeing a label.

**The rule that has emerged:** strength comes from the SIGNAL and the PATH (what the model is asked to predict,
and how much processing each series gets before pooling), never from the SIZE of the representation, and never
from the task labels. Every intervention that pointed the member at the 12 labels made it both weaker and more
correlated.

**Next, in order:** (1) the larger frozen tower (DINOv2-L bank, building) — the only untried source of strength
that keeps the member label-free; (2) re-measure correlation on the stacked improvements, since the whole value
rests on it staying near 0.75; (3) per-finding text targets instead of one whole-report vector.
