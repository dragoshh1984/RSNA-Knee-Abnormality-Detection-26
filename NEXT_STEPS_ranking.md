# NEXT STEPS — pairwise ranking loss (`kipunji`)

User question, 2026-09-22: *"Is there a way — maybe an auxiliary loss or a postprocessing step —
that we can use to better match the competition metric?"*

## Postprocessing is ruled out by the metric's own structure (measured)

Macro AUC is rank-based **per label, independently**, so any per-label monotone transform is a
no-op. Measured on `wmil-mlp-cv5`'s OOF, baseline 0.861714:

| postprocessing | macro AUC | delta |
|---|---|---|
| per-label temperature (x³) | 0.861714 | **+0.000000** |
| per-label logit shift +2 | 0.861714 | **+0.000000** |
| per-label rank→z | 0.861714 | **+0.000000** |
| global ×0.1 | 0.861714 | **+0.000000** |

Exactly zero to six decimals. That closes calibration, temperature scaling, per-label thresholds
and prevalence matching in one go, and explains the earlier per-label blend-weight result of
exactly 0.0000.

The only postprocessing that is *not* a no-op mixes information across labels. Gate #0 for that,
fold-honest with a shuffled control: macro **0.8620 → 0.8635 (+0.0015)** against a shuffled control
at 0.8603, concentrated in Fracture (+0.0066) and PF OA (+0.0052) with four labels negative. Below
the ±0.0058 the LB resolves, and this shape has failed twice already (`tenrec` stacker 0.934 vs
0.938; kNN readout 0.941 vs 0.942, both fitted on derived-label OOF).

Also checked and rejected: rebalancing the loss so rare labels get equal gradient.
`spearman(n_positives, per-label AUC) = −0.042` — Fracture has the fewest positives (313) and the
second-best AUC (0.8942). There is no prevalence deficit to fix.

## The arm — `kipunji`

`src/dualstage/ranking.py`. Per label, `softplus(−(s_hi − s_lo))` over pairs whose published
**grades** differ, live batch against a detached FIFO bank of the last 256 studies.

**Mechanism.** AUC *is* `P(s_pos > s_neg)`. Soft-target BCE is pointwise and has a fixed point:
every study at grade 0.68 is pulled to the same probability, so the loss resists separating a bad
mild tear from a trivial one. A pairwise loss has no fixed point — it constrains order only, which
is the only thing the metric reads. Neither neighbouring arm removed that fixed point: `aardwolf`
(CORAL) replaced one pointwise target with four (−0.0083, mechanism rejected), `onager` only
reweighted the same pointwise loss (−0.0005, a wash).

**Pairs come from grades, not binary labels**, so mild-vs-severe is a valid constraint between two
positives. This is the levels idea re-expressed in the form the metric reads.

**Why the bank.** Batch is 4 studies: at most six pairs per label, and none at all when a batch has
no grade variation for that label. The bank is detached, so only the live side carries gradient —
the same asymmetry the subset-distillation teacher uses.

**λ = 0.1, chosen from the measured scale, not guessed.** The loss-scale audit originally fired
only at step 0, where the bank is empty and the term reads exactly 0.0000 — uninformative. A second
audit at step 50 was added, and showed the raw ranking term is **1.51× the BCE**:

| λ | share of BCE |
|---|---|
| 0.05 | 7.5% |
| **0.1** | **15.1%** |
| 0.2 | 30.2% |
| 0.5 | **75.5% — co-dominant, not auxiliary** |

15% is the band the text- and subset-distillation terms were tuned in.

## Pre-registered, before any number exists

- **Gate:** ≥ +0.004 on fold 0 vs `wmil-mlp-cv5`'s 0.8649 promotes to folds 0,2. Never fold 1.
- **Expected size:** the same ~0.005 band as everything else lately, i.e. likely below what one
  submission resolves. Worth running because it is a LOSS-level change — the class that produced
  +0.019 here — not because a submission will show it.
- **Mechanism falsifier:** if the term is at a sane scale (15%) with gradient reaching the trunk,
  and fold 0 still lands within ±0.002, the metric-matching argument is wrong for this model.
- **CONFOUND CONTROL — `--rank-shuffle`.** Permutes grades across studies, independently per label,
  so the marginal grade distribution, the pair count, the loss scale and the gradient path are all
  preserved and only the correspondence to the image is destroyed. **If the arm gains with shuffled
  grades, it is regularisation, not ranking.** This is the control that proved report-text
  distillation was content rather than noise (shuffled sat 0.0042 *below* no-distillation). Run it
  whenever `kipunji` shows a gain — a gain without this control is not a result.

## Status

`kipunji` (λ=0.1, bank 256) armed; fires when `bharal-seed777` fold 4 frees its lane. The shuffled
control is implemented but NOT queued — it only needs to run if the main arm gains.
