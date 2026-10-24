# Learned gate over the TRI blend: signal check (2026-10-15)

**Plain answer.** Scan metadata does carry real information about which model to trust. It beats
every shuffled control. But it is small, and once you build a gate from it, the gain over the fixed
0.40/0.30/0.30 TRI is +0.0006 at the pre-declared setting. At best it is +0.0017. Most of that
+0.0017 comes from "give loris a bit more weight everywhere", not from where or when. No arm clears
the bar of 5/5 folds and an OOF gain of at least 0.002, so this note does not build a gate. Weighting by disagreement,
in either direction, loses on every fold.

Script: `$SCRATCHPAD/gate_signal.py` (step 0, arms C1/C2/A/F/A-global), `gate_arm_b.py` (B, BF,
controls), `gate_arm_c3.py`. JSON outputs are in `gate_full/`, `gate_b*/` and `gate_c3/` beside them.
Scratchpad = `/tmp/claude-1000/-home-babi-projects-rsna-knee-abnormality-2026/1268fafd-aefe-446b-9f95-5370391501c9/scratchpad`.
CPU only. No GPU, queue, commit or Kaggle action.

## Setup

- OOF for all 4407 studies on the frozen report-hash folds. Truth = the `true__` columns, which are v2+gold
  binarised. All files have identical truth and folds (asserted). Scores are ranked per (fold, label) and then
  pooled, as in `scripts/blend_oof.py`.
- Systems: loris ×5 @k16 (`models/loris-keval/eval_k16_fold*.csv`), phascogale ×5 (`models/phascogale-cv5/oof.csv`),
  wmil ×5 k6 (`models/wmil-mlp-cv5/oof.csv`), indri ×5 @k16 (`models/indri-keval/eval_k16_fold*.csv`).
  Extra views come from the same OOF member: loris k6/k10/k22, indri k6 (`indri-cv5`)/k22.
- **TRI 0.40/0.30/0.30 baseline: OOF 0.8859**, per-fold 0.8872 / 0.8738 / 0.8982 / 0.8844 / 0.8876,
  hard 0.7280, typical 0.8992. This is the first k16 blend OOF; LORIS-TRI k6 was 0.8848.
  Singles: loris16 0.8807, indri16 0.8842, phas 0.8699, wmil 0.8617.
- Metadata: one DICOM header per series (24,371 series), read fresh:
  manufacturer, model (top 15 + other), field strength, sex, number of series, presence of each plane×contrast,
  per-plane median pixel spacing, slice thickness and slice count, and TR/TE of the FS-fluid series.
  `field` and TR/TE are missing for about 5–6% of studies. All of this exists at test time.
  Side check: the DICOM `PatientID` is unique per study (4407/4407), so there is no patient grouping to
  fix in the split.

## Step 0: is there signal for "which model is right"?

**Target.** For each cell I compute a per-cell AUC contribution inside its (fold, label):
- a positive cell scores the fraction of negatives ranked below it;
- a negative cell scores the fraction of positives ranked above it;
- ties count 0.5.

The mean over a fold's positives is exactly that fold's AUC. So this is the cell's own share of the
metric we optimise, and "A is right" means c_A > c_B. I chose it over |rank − y| because AUC only sees
order against the opposite class. A cell's absolute rank is not what the metric rewards.

**Predictor.** Finding id plus the feature set, fed to a small HistGBM with fixed hyperparameters (no tuning),
trained on 4 folds and scored on the 5th. Exact ties (|d| = 0) are dropped. I report AUC weighted by |d|,
which is primary because cells with tiny d cannot move a blend, and plain AUC.

**Null.** Targets are permuted at study level within each fold, 20 times, which gives a minimum p of
1/21 = 0.048. The finding id is not permuted, so the null already includes any per-finding effect. The
test therefore asks what the features add *beyond* finding.

| pair | features | AUC_w real | null mean ± sd (max) | p_w | AUC real | null | p |
|---|---|---|---|---|---|---|---|
| loris vs indri | metadata | **0.550** | 0.538 ± 0.003 (0.549) | 0.048 | 0.530 | 0.525 | 0.048 |
| loris vs indri | disagreement¹ | 0.634 | 0.536 ± 0.004 (0.544) | 0.048 | **0.470** | 0.523 | 1.00 |
| loris vs indri | scores (stacker) | 0.755 | 0.538 ± 0.003 | 0.048 | 0.695 | 0.525 | 0.048 |
| loris vs phas | metadata | **0.570** | 0.533 ± 0.004 (0.541) | 0.048 | 0.543 | 0.519 | 0.048 |
| loris vs phas | disagreement | 0.633 | 0.534 ± 0.002 | 0.048 | 0.504 | 0.520 | 1.00 |
| loris vs wmil | metadata | **0.549** | 0.533 ± 0.003 (0.540) | 0.048 | 0.525 | 0.517 | 0.048 |
| loris vs wmil | disagreement | 0.644 | 0.536 ± 0.002 | 0.048 | 0.534 | 0.518 | 0.048 |

¹ The disagreement features are proxies from a single OOF member: loris k-view spread (std over k6/10/16/22),
indri k-view spread (k6/16/22), |r_A − r_B|, and |r − 0.5| per system.

**Mutual information (MI).** MI measures how much knowing a feature reduces uncertainty about the target, in bits.
Here it is MI(metadata bin × finding ; sign d) − MI(finding ; sign d), with 200 study-level permutations.
24 of 25 columns sit above every permutation (p = 0.005), but the effects are tiny. The largest is scanner
model at 0.0070 bits against a null of 0.0025. Manufacturer is 0.0018 against 0.0012 bits.

**Per finding, loris vs indri** (mean d = the AUC gap): loris loses on ACL by −0.020 and on MCL by −0.016,
both on 0/5 folds. Every other finding is within ±0.006 with mixed fold signs.

Reading:
- **Metadata: SIGNAL, but weak.** On all three pairs it beats every one of 20 permutations, by +0.012 to
  +0.038 AUC_w over the null mean.
- **Disagreement proxies: no usable gate signal.** The |d|-weighted AUC is high, but the unweighted AUC is
  at or below the null for 2 of 3 pairs. The signal exists only in cells where the systems disagree
  strongly, and there it is largely mechanical: whichever side the label falls on, the system nearer that
  side "wins". In other words it is predicting the label from the scores. That is also why the stacker
  row reaches 0.75.
- **Proxy vs test time.** At test time all 5 members see every study, so the natural quantity is spread
  across members. Locally only one member per study is honest, so I used spread across k-views of that
  member. That is a different kind of variation: input subsampling, not weight disagreement. It would also
  cost extra views at inference; loris at k6+k10+k22 on top of k16 is about 3.4× the loris triplets.
  |r_A − r_B| and |r − 0.5| match test time exactly and cost nothing. Arms C1 and C3 use only these.

## Arms on the TRI (5-fold OOF, Δ vs TRI 0.8859)

Paired tests on the 5 per-fold deltas: a **paired t-test** and a **Wilcoxon signed-rank test**. With n = 5 the
smallest two-sided Wilcoxon p is 0.0625, so it cannot reach 0.05. Noise floor: fold-0 replica ≈ 0.002.

| arm | OOF | ΔOOF | Δ per fold | folds+ | t p | Wilc p | Δhard | Δtyp |
|---|---|---|---|---|---|---|---|---|
| C1 down-weight deviation from the other two, τ=1 (declared) | 0.8830 | −0.0028 | −.0035 −.0040 −.0031 −.0020 −.0018 | 0/5 | 0.002 | 0.062 | −0.0029 | −0.0028 |
| C1 τ=4 (mildest) | 0.8851 | −0.0008 | all < 0 | 0/5 | 0.016 | 0.062 | −0.0006 | −0.0007 |
| C2 down-weight loris by k-spread, τ=1 (declared) | 0.8807 | −0.0052 | all < 0 | 0/5 | <0.001 | 0.062 | −0.0068 | −0.0051 |
| C2 τ=4 | 0.8841 | −0.0018 | all < 0 | 0/5 | 0.002 | 0.062 | −0.0025 | −0.0018 |
| C3 up-weight the confident system \|r−0.5\|, τ=1 | 0.8846 | −0.0013 | all < 0 | 0/5 | 0.003 | 0.062 | +0.0004 | −0.0014 |
| C3 τ=4 | 0.8857 | −0.0001 | all ≤ 0 | 0/5 | 0.036 | 0.062 | +0.0004 | −0.0002 |
| **A** per-finding 12×3, nested-λ | 0.8867 | +0.0009 | +.0007 +.0015 +.0002 +.0010 +.0009 | 5/5 | 0.013 | 0.062 | +0.0019 | +0.0009 |
| A λ=0.1 | 0.8864 | +0.0005 | | 5/5 | 0.001 | 0.062 | +0.0010 | +0.0005 |
| A λ=0 (no shrink) | 0.8869 | +0.0010 | +.0007 +.0026 +.0001 +.0008 +.0011 | 5/5 | 0.061 | 0.062 | +0.0027 | +0.0010 |
| *control:* one global 3-weight vector, nested-λ | 0.8867 | +0.0008 | +.0005 +.0015 +.0009 +.0007 +.0004 | 5/5 | 0.016 | 0.062 | +0.0011 | +0.0009 |
| *control:* static 0.50/0.30/0.20 (no fit) | 0.8867 | +0.0008 | | 5/5 | | | +0.0014 | |
| **B** metadata GBM → weights, τ=1 (declared) | 0.8865 | +0.0006 | −.0003 +.0022 −.0002 +.0003 +.0010 | 3/5 | 0.249 | 0.312 | +0.0043 | +0.0006 |
| B τ=0.5 | 0.8847 | −0.0011 | | 1/5 | 0.108 | 0.125 | +0.0033 | −0.0011 |
| B τ=2 | 0.8875 | +0.0017 | +.0015 +.0028 +.0007 +.0013 +.0019 | 5/5 | 0.008 | 0.062 | +0.0043 | +0.0016 |
| B τ=4 | 0.8875 | +0.0016 | +.0017 +.0022 +.0008 +.0014 +.0018 | 5/5 | 0.002 | 0.062 | +0.0032 | +0.0015 |
| *control:* B with **metadata rows shuffled** (3 seeds), τ=2 / τ=4 | — | +0.0003…+0.0009 / +0.0009…+0.0012 | | 2–5/5 / 5/5 | | | | |
| *control:* B with **finding only**, τ=2 / τ=4 | — | +0.0004 / +0.0011 | | 2/5 / 5/5 | | | | |
| **F** = A refit on v2/JEV-agreeing cells, nested | 0.8868 | +0.0009 | +.0010 +.0014 +.0003 +.0010 +.0009 | 5/5 | 0.006 | 0.062 | +0.0022 | +0.0009 |
| F = B refit on agreeing cells, τ=1 / τ=2 | 0.8865 / 0.8875 | +0.0006 / +0.0016 | | 3/5 / 5/5 | | | +0.0044 / +0.0043 | |

Notes:
- **τ is pre-declared at 1 for every arm; the other τ values are a sensitivity, not a selection.**
  - C1, C2, C3 use w_m = w0_m · exp(∓u_m / (τ · median u_m)).
  - B uses w_m = w0_m · exp(pred_m / (τ · s_m)), where s_m is the sd of the GBM's predictions on its own
    training folds.
  - B's GBM regresses the cell's contribution relative to the 3-system mean.
- **A's shrinkage.** A searches a 0.05 simplex grid per finding and maximises mean training-fold AUC
  − λ‖w − w0‖². λ is picked by inner CV on the 4 training folds; the chosen values were 0.003, 0.03, 0.01, 0.01, 0.003.
  - All-fold weights at λ = 0.1 move loris to 0.45–0.50 on 7 of 12 findings and change nothing else
    much.
  - Per-label Δ is driven by ACL +0.0039, Lateral Meniscus +0.0038 and PF OA +0.0026; Fracture is −0.0012.
- v2 and JEV(≥0.5) agree on 96.0% of cells, which is why F ≈ A/B. JEV is missing for 1 study (12 cells),
  and those cells are excluded from F.

## Verdict per arm (no terminal calls; the user decides)

| arm | verdict | why |
|---|---|---|
| Step 0, metadata | **SIGNAL** (weak) | beats 20/20 permutations on 3/3 pairs; MI ≤ 0.007 bits |
| Step 0, disagreement | **NO SIGNAL** (as a gate) | unweighted AUC at or below null on 2/3 pairs; the weighted signal is label-from-scores |
| C1 / C2 / C3 disagreement weighting | **NO SIGNAL** | 0/5 folds at every τ, in both directions; plain averaging is the best of them |
| A per-finding weights | **INCONCLUSIVE** | 5/5 folds but +0.0009, under half the 0.002 floor. A global reweight gets +0.0008, so per-finding adds about +0.0001 |
| B metadata gate | **INCONCLUSIVE** | declared τ=1: +0.0006, 3/5. τ=2/4: +0.0017 / +0.0016, 5/5, still under 0.002. Shuffled-metadata controls get +0.0003…+0.0012, so metadata itself is worth about +0.0005…0.0009. Hard cohort +0.0043 at τ=1–2, but the shuffled and finding-only controls already get +0.0023…+0.0033 hard |
| F agree-only refit | **INCONCLUSIVE** | same as A/B to ±0.0001 |

**Nothing cleared** (5/5 folds and ΔOOF ≥ +0.002), so there is no submission spec. Two points matter if one
is revisited:

1. **Offset rule.** Under the measured offset rule, a blend-local +0.001…0.002 has transferred at about
   0.3–0.5× or not at all. A static 0.50/0.30/0.20 reweight, which captures most of A and B with no inference
   change, would be invisible at LB resolution.
2. **B's hard-cohort gain is mostly not metadata.** B gets +0.0043 hard at τ=1 and τ=2. The controls with
   shuffled metadata and with finding only already get +0.0023…+0.0033 hard, so about +0.001 is
   attributable to metadata. If B were ever revisited, shipping it would need header extraction plus a
   ~40 kB GBM in the kernel. The runtime cost is negligible, since only headers are read. The test that
   would justify it is the same B gain on a second blend that does not include loris.

## Research arms D / E (not built)

The brief names arms D and E without defining them. Below I assume D is a "where" gate: per region or slice.
I assume E is a mixture-of-experts gate trained end to end with the members.

- **D** needs per-region outputs from every member. These would be window/slice logits, kept as OOF caches;
  today only study-level scores are saved. It also needs honest per-region targets, which we do not have:
  the labels are study-level.
- **E** needs joint training of the members or of frozen-member heads with a gating network, all under the
  5-fold contract. That means GPU time and a fresh offset measurement before it could take blend weight.

Step 0 argues against either being high-yield: what metadata carries about who is right is at most a few
thousandths of a bit.
