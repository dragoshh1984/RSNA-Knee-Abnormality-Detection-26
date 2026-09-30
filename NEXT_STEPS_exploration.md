# Exploration campaign — one frozen axis per arm. Plan (2026-09-18)

**Status: SPEC ONLY. Nothing implemented, nothing run.** Written after the user observed that every experiment in
this project has been a READOUT change on one frozen stack.

## What has been constant in every experiment so far
| axis | what it has always been | ever varied? |
|---|---|---|
| encoder | DINOv2 (small / base), ImageNet-scale natural-image pretraining | only as weak probes: RADIO OOF 0.8446, V-JEPA-L, TIPSv2 (fusion) |
| input | 3 adjacent slices as RGB, 336 px, 130 mm crop, slice band 0.20–0.80, 6 canonical slots | no |
| objective | per-label BCE on `report_labels_v2` soft targets (+ optional text-cosine aux) | label VALUES varied (campaign closed); the LOSS never |
| aggregation | per-series pool → study | yes — this is the only axis we have explored (wmil, tenrec, xview, queries) |
| inference | fixed weights, no adaptation to the test distribution | no |

## The economics that decide what is worth running
The `bharal ⊕ wmil` OOF probe gained **+0.0101** from two readouts whose residuals still correlate at **0.866**,
by variance reduction (near-equal members), not diversity. So:

- **What we need is a DECORRELATED PEER, not a better single model.**
- **Hard bar, from our own failures:** `markhor` (3D lift) OOF 0.8346 → LB 0.899 and `radio` 0.8446 → 0.901 were
  genuinely different families and blended to nothing, because they were 0.02–0.03 weaker. **A new flow earns a
  slot only if it reaches ≈ 0.86 OOF.** Below that it is decoration.
- **Two acceptance numbers per arm**, both required: its own fold-0 holdout ≥ its control, AND residual
  correlation with `bharal-cls-cv5` / `wmil-mlp-cv5` **< 0.80** (current pair: 0.866). An arm that is strong but
  correlated adds nothing; an arm that is decorrelated but weak adds nothing.
- Screen on fold 0, never fold 1. Same frozen split, same seed 2026, same published v2 labels.

## The arms — exactly one axis unfrozen each

### 1. `serow` — OBJECTIVE. Ranking loss instead of BCE.
- **Frozen:** encoder, input, aggregation (`wmil-mlp-cv5` recipe exactly), labels, split, seed.
- **Unfrozen:** the loss. The competition metric is macro ROC-AUC — pure ranking — and we have always trained a
  calibration objective. Options, in order: per-label pairwise logistic (RankNet) over positive/negative pairs
  within a batch; or a soft-AUC surrogate. Batch 4 is too small for in-batch pairs, so this needs either gradient
  accumulation with a pair buffer or a much larger effective batch — **that is the main implementation risk and
  the first thing to check.** Blend with BCE (λ) rather than replacing it outright.
- **Why it could decorrelate:** BCE is dominated by confident negatives; a ranking loss weights the decision
  boundary. Different errors, same features.
- **Cost:** 1 fold-0 run ≈ 1.7 h. **Cheapest genuinely-different thing available.**
- **Falsifier:** if λ→0 is optimal, or the arm matches BCE to < 0.002 with residual correlation > 0.95, the
  objective is not a live axis and we say so.

### 2. `linsang` — ENCODER. Domain-pretrained tower instead of DINOv2.
- **Frozen:** input, objective, aggregation (window-MIL), labels, split, seed. Only `--backbone` changes.
- **Unfrozen:** pretraining distribution. Candidates: RadImageNet (ResNet/DenseNet, 1.35 M radiology images),
  BiomedCLIP (PubMed figures), or a CT/MR foundation ViT. Must be a timm-compatible ViT or wrapped like
  `tips:` / `radio:` already are — `_make_encoder` + `resolve_encoder_spec` are the two touch points, and weights
  must ship inside the package (Kaggle is offline).
- **Why it could decorrelate:** the most likely route to a genuinely low-correlation peer at full strength —
  different features, identical readout, so the comparison is clean.
- **Cost:** 1 fold-0 run per candidate ≈ 1.5–2 h, plus vendoring the weights.
- **Risk, stated:** RADIO already tried this axis and reached only 0.8446. A CNN tower also cannot use the
  window-MIL patch readout unchanged (no patch tokens in the same layout), which would confound encoder with
  readout — prefer a ViT.

### 3. `zorilla` — INFERENCE. Test-time adaptation, training unchanged.
- **Frozen:** everything about training. The shipped weights are `wmil-mlp-cv5` / `bharal-cls-cv5` as they are.
- **Unfrozen:** what happens at inference. Two rungs: (a) BN/LayerNorm statistic adaptation on the test batch;
  (b) entropy minimisation over a few steps per chunk. Both fit inside the 9 h budget and need no new training.
- **Why it could help:** it is the only lever that uses the test distribution at all, and prevalence is explicitly
  *not* guaranteed equal across train/public/private.
- **Cost:** CPU/GPU inference only, but **it cannot be validated locally in the usual way** — the honest local
  proxy is adaptation on a held-out fold treated as an unseen distribution. Expect a noisy read; this is the arm
  most likely to look fine locally and misbehave on the LB, so it needs its own pre-registered band.
- **Hard constraint:** any adaptation must be per-chunk deterministic and must not make predictions depend on
  chunk composition, or local scoring and submission scoring diverge (the AUC-is-ranking trap in CLAUDE.md).

### 4. `cuscus` — INPUT. Isotropic volume instead of slice triplets.
- **Frozen:** encoder family, objective, labels, split. Readout necessarily adapts (a volume has no "triplet").
- **Unfrozen:** the input representation — resample each series to an isotropic mm grid and feed a volume, rather
  than 3-slice RGB stacks at native anisotropic spacing.
- **Why it could decorrelate:** the strongest structural difference available; our `markhor` 3D lift used FROZEN
  features, so a *trained* 3D path has never been measured.
- **Cost:** high — new cache, new data path, likely 2–3 days. **Do not start it before 1–3 report**, and only if
  at least one of them shows the exploration budget is paying.

### 5. `hirola` — SUPERVISION. In-domain SSL before fine-tuning.
- **Frozen:** encoder architecture, input, split.
- **Unfrozen:** initialisation — self-supervised pretraining on all 4,407 studies (DINO/iBOT-style on our own
  slices) before the supervised stage.
- **Cost:** highest ceiling, worst cost, hardest to falsify cheaply. **Not scheduled.** Recorded so it is not
  re-invented.

## Budget and order
- **Exploration gets one third of remaining GPU time; two thirds finishes what is already measured** (the trimmed
  cross, the TTA items, the anchor-table work). Exploration must not quietly consume the campaign.
- Order: `serow` (objective) → `linsang` (encoder) → `zorilla` (TTA) → re-assess. `cuscus` and `hirola` only on
  evidence from the first three.
- **Every arm reports both numbers** — fold-0 holdout vs its control, and residual correlation with the two
  incumbents (`scripts/lq_blend_probe.py` already prints the latter). An arm that clears both goes straight to a
  blend probe, not to a solo submission.

## Names
`serow`, `linsang`, `zorilla`, `cuscus`, `hirola` — checked unused 2026-09-18. Rare-animal rule, never reused.
