# After the third 0.946 — what is still worth a slot (2026-09-22)

## The finding that reframes the campaign

Three consecutive blends scored **exactly 0.946** while their local scores climbed:

| ref | blend | local | LB | implied offset |
|---|---|---|---|---|
| 56351610 | bharal ⊕ wmil, TTA on the wmil half | 0.8789 | 0.946 | +0.0671 |
| 56410381 | bharal ⊕ phascogale, TTA on the phascogale half | 0.8813 | 0.946 | +0.0647 |
| 56443375 | bharal ⊕ phascogale ⊕ wmil, no TTA | 0.8834 | 0.946 | **+0.0626** |

**+0.0045 of local gain bought +0.000**, and the implied offset fell −0.0045 in lockstep each time.

This is not the diversity failure again. All three are the same family, same labels, same split, and
the mechanism is variance reduction — the one thing measured as transferring here (TTA +0.004,
×1→×5 +0.017). It returned nothing anyway. **Adding same-family members is now 0 for 3.**

Operative rule going forward: *this family's LB has stopped responding to local gains of ~0.005
built from more members of the same kind.* Something structurally different is needed.

## What this costs the lanes currently running

- **Seed averaging** (+0.0045 on 3/3 folds) is the same size of gain, same family, same mechanism
  as the three ties. Expected LB gain **~0.000**. Finish it for the shared-trunk cost argument, not
  for the score. Recorded in EXPERIMENTS.md before the 5-fold result lands.
- **`onager` / ordinal** are single-member local experiments; even a +0.005 local win would, on this
  evidence, be worth ~0.000 on the LB unless it changes the member's *offset*.

## Priced options (`scripts/submission_cost.py`, 9 h cap / 8 h TIME_BUDGET)

| option | units | hours | evidence |
|---|---|---|---|
| current best 56351610 (bharal no TTA ⊕ wmil full policy) | 110 | 6.49 | **LB 0.946** |
| + k-only TTA on the bharal half at k=(6,4) | 130 | 7.67 | k-only TTA measured **+0.002** solo (56338895); the (6,4) pair on BOTH halves measured −0.002 (56351618), but pairing it with wmil's *measured* policy is untested |
| tri-blend + full TTA on the wmil third | 140 | 8.26 | **over TIME_BUDGET** by 0.26 h, under the 9 h cap — the configuration that produced an empty score once (56341143) |

## The three things that could still move it

### 1. Buy TTA back by making members cheaper — SHARED-TRUNK SOUP (implemented, queued)
TTA is the only lever with a near-1:1 transfer record (+0.0059 local → +0.004 LB). We cannot
afford it on more than one half because members cost a full backbone pass each. Measured
precondition (`scripts/encoder_linearity_probe.py`): the two seeds' encoders are **mildly
nonlinear** — `||f(mean w) − mean f(w)|| / ||mean f(w)|| = 0.1443`, cosine 0.9881, against the
seeds' own feature cosine of 0.7627. Worth the full test, expected to cost something.
**Test is built and armed**: `train_v2_folds.py --eval-ckpt A --soup-encoder B` (trunk) and
`--soup-all` (the control that should reproduce the 2026-08-17 −0.0405 failure). Runs through the
trainer's own eval path. Waiting only on a free GPU slot.

### 2. Measure `phascogale`'s offset with a SOLO submission
It carries 0.40 weight in a shipped blend and its offset has never been measured. Back-solve gives
**+0.0592 to +0.0710**; the raw end reproduces 56443375 to 0.0014. Everything downstream — including
option 3 — is limited by that ±0.005. One slot converts an assumption into a number.

### 3. Re-weight for the LB instead of the local score (`scripts/blend_weight_lb.py`)
Weights have always been fitted to maximise local OOF, but `wmil` is the **weakest member locally
(0.8617) with the best offset (+0.0763)** and the shipped three-way gave it only 0.20. The optima
genuinely differ: max-local picks 0.40/0.35/0.25, max-predicted-LB picks **0.45/0.15/0.40**, costing
−0.0017 local and buying +0.0014 predicted LB (LB_hat 0.9469 vs 0.9455).
**Do not spend a slot on this yet**: the gain is +0.0009 over what we have, while `phascogale`'s
back-solved offset is worth ±0.005 — the uncertainty is five times the effect. It becomes real
after option 2.

## Order

2 → 1 → 3. Option 2 is a slot and the user's call; it unblocks the arithmetic behind both others.
Option 1 is minutes of GPU and is the only one that changes the cost structure rather than
shuffling it.

## What is NOT worth retrying (each has a measured null)

- More same-family members at ~+0.005 local: 0/3.
- Diversity blending: 0/6, worst case −0.034.
- Label / target redefinition: 5 nulls (`oribi` 0.934, `certainty_soft` 0.892, label-noise 0.938,
  Qwen-mix 0.937/0.941, `aardwolf` −0.0083 local with its mechanism explicitly rejected).
- CNN encoders as a decorrelation source: 5 architectures, best reaches parity, none below 0.87
  correlation.

---

## Gate #0 for the series-pooling readout (measured 2026-09-22, CPU only)

**Hypothesis.** `max_over_series` takes the single best series and discards the rest, so its value
can only rise as more series are added — a positive bias that grows with the number of present
series. If real, studies with many series should be systematically over-ranked.

**Signal: residual vs number of present series** (`resid = y − rank`, per label, rank-normalised
per fold). Present-series distribution: 2→38, 3→391, 4→1350, 5→2287, 6→341 studies.

| system | mean \|rho(resid, n_series)\| | sign |
|---|---|---|
| `wmil-mlp-cv5` (MAX over series) | **0.0489** | negative on 10/12 labels |
| shuffled control | 0.0118 | — |
| `bharal-cls-cv5` (CLS readout, **no** max over series) | 0.0357 | negative on 11/12 labels |

Negative means over-ranked, i.e. the prediction sits above what the label justifies — the
predicted direction. The signal is 4× the shuffled control, so it is not noise.

**But the control only PARTIALLY confirms it.** `bharal`, which has no max-over-series at all,
shows the same sign and a similar magnitude. So part of the effect is that studies with more series
are simply harder, not that the max is biased. What separates the two is the DIFFERENTIAL:

| n_series | studies | wmil AUC | bharal AUC | wmil − bharal |
|---|---|---|---|---|
| 3 | 391 | 0.8438 | 0.8383 | **+0.0055** |
| 4 | 1350 | 0.8739 | 0.8790 | −0.0051 |
| 5 | 2287 | 0.8601 | 0.8670 | −0.0070 |
| 6 | 341 | 0.8243 | 0.8453 | **−0.0209** |

wmil's disadvantage against bharal is **monotone in the number of series**, from +0.0055 ahead at
n=3 to 0.0209 behind at n=6. That gradient is the max's signature and bharal does not have it.

**Size estimate, stated before the arm runs.** The deficit is concentrated where it is smallest in
population: n=6 is 7.7% of studies, n=5 is 52% at −0.0070. Fully closing both would be worth
roughly **+0.005 overall** — which this morning's resolution work says is at or below what a single
submission can distinguish from zero. So `--series-pool` is justified as a local experiment with a
measured mechanism, and it is **not** on its own a submission-mover. Run it, but do not expect the
LB to show it.


---

## 2026-09-22, afternoon — the exchange rate, corrected, and what it leaves

### Local gains do not transfer at one rate; it depends on WHAT improved

Two questions were conflated in an earlier note here and the correction matters.

**Cross-sectional** (comparing different systems, 5 solo-measured): `LB = 0.247*OOF + 0.725`,
R² 0.784, p 0.046. Local spans 0.0129 across those systems while LB spans 0.0030 — ranking is
preserved (Spearman +0.949) but magnitude is compressed 4×.

**Longitudinal** (same system, one lever changed) is the question that actually governs work:

| change | Δ local | Δ LB | ratio |
|---|---|---|---|
| wmil ×5: no TTA → +TTA | +0.0060 | +0.004 | **0.67** |
| bharal ×5: no EMA → +EMA | +0.0058 | +0.002 | **0.34** |
| blend: 2-way → 3-way | +0.0045 | +0.000 | **0.00** |
| blend: swap wmil → phascogale | +0.0024 | +0.000 | **0.00** |

**A real improvement to one system transfers at ~0.3–0.7. Enlarging a blend transfers at 0.00.**
The cross-sectional 0.247 is not the bar for improving a system — using it would have set the
target at +0.024 local, roughly double the truth.

**Revised bar: ~+0.012 local from a within-system change moves the LB by ~0.006**, which is what
one submission can resolve. That is demanding but inside this project's historical range (window-MIL
+0.019, anchored queries +0.0157, slices 3→12 +0.021).

### Blending is closed as a source of gains

`scripts/blend_search.py` enumerated every 1-, 2- and 3-system combination of the six solo-measured
systems, fitting weights locally and ranking by predicted LB under the size-corrected bias. The top
twelve span **0.9448–0.9464** against our 0.946 — every one a predicted tie. The best,
`bharal+phascogale+wmil` at 0.4/0.3/0.3, is +0.0004. There is no reweighting hiding here.

### What is left, with a mechanism and a cheapest falsifier each

**1. Resolution 336 → 448 on the window-MIL system.** Measured +0.0021 on the BASELINE family, but
that family used the CLS readout and the mechanism here is different: window-MIL scores every patch,
so 336px/patch14 gives 24×24 = 576 windows and 448px gives 32×32 = 1024 — a 78% larger instance set
for the top-32 pool to select from. For a MIL model the instance count is a first-class quantity,
not a resolution detail. *Cheapest falsifier:* dump the top-32 window probabilities for a fold and
check whether the 32nd is far below the 1st. If the pool is already saturated (32nd ≈ 1st) more
windows cannot help; if the 32nd is much lower, the pool is starved and resolution should pay.
Needs one inference pass through the existing `--eval-ckpt` path. **Do this before the 12 GPU-h run.**

**2. Deeper unfreezing: 6/12 blocks → 9/12 or full, at a lower encoder lr.** `unfreeze_last 6 @
8e-6` was chosen early in the campaign and never re-swept for the window-MIL readout, which asks a
genuinely different question of the encoder (per-patch abnormality rather than a study summary).
*Cheapest falsifier:* per-block gradient norms in the currently-trainable 6 — if the earliest
trainable block (block 6) still carries substantial gradient, the frozen half below it is likely
being asked to do work it cannot; if gradient has decayed to near zero by block 6, unfreezing more
will not help. Readable from one training run's existing step logs.

**3. k_train 4 → 8 (all available triplets per slot).** The cache holds 24 slices = 8 triplets per
slot and training samples only 4. More triplets per bag is more instances per gradient step and
better coverage of the series. *Cheapest falsifier:* k_eval is already 6 vs k_train 4, and TTA at
k=10 measured +0.004 on the LB — so instance count demonstrably matters at inference. If a k_eval
sweep on a FIXED checkpoint (free, `--eval-ckpt`) shows the score still climbing at k=8, then
training with more triplets is worth a run; if it has flattened by k=6, it is not.

### Order

Falsifiers first, all three are cheap: **1** (one inference pass), **3** (a k_eval sweep on an
existing checkpoint, free), **2** (read gradient norms already being logged). Only then spend the
12 GPU-h on whichever survives.

---

## 2026-09-22, evening — k_eval was under-set on the anchored half (CORRECTED to 5 folds)

**This section was first written on TWO folds and overstated the effect. The 5-fold numbers are
below and they are roughly 40% smaller.** Measured on FROZEN checkpoints through `--eval-ckpt`:
no retraining, no new weights.

### `bharal-cls-ema-cv5`, k_eval 6 -> 8, all five folds

| fold | k=6 | k=8 | delta |
|---|---|---|---|
| 0 | 0.8770 | 0.8797 | +0.0027 |
| 1 (reads ~40% hot) | 0.8630 | 0.8646 | +0.0016 |
| 2 | 0.8836 | 0.8867 | +0.0031 |
| 3 | 0.8741 | 0.8761 | +0.0020 |
| **4** | 0.8770 | 0.8763 | **-0.0007** |
| **mean** | — | — | **+0.0017**, positive on **4/5** |

Pooled 5-fold OOF: **0.8746 -> 0.8763, +0.0018**.

The first report of this used folds 0 and 2 only — which happened to be the two LARGEST deltas —
and described them as "near-identical size", treating that as replication. Fold 4 is mildly
negative. Second time in one day a two-fold reading looked stronger than the five-fold truth
(`onager`'s hard-cohort +0.0081 was the first). The >=3-fold rule exists for this.

### Carried through to the blend (CPU only, from the saved eval CSVs)

| w_wmil | blend @ bharal k=6 | blend @ bharal k=8 | delta |
|---|---|---|---|
| 0.2 | 0.8791 | 0.8807 | +0.0016 |
| **0.3** | 0.8801 | **0.8815** | +0.0014 |
| 0.4 | 0.8802 | 0.8815 | +0.0013 |
| 1.0 | 0.8617 | 0.8617 | +0.0000 |

The gain decays to zero as `wmil`'s weight rises, as it must — the change touches only the
`bharal` half. Against the SHIPPED blend's 0.8789 the k=8 version is +0.0026 at its fitted weight,
but about half of that is simply refitting w from 0.4 to 0.3, which is available at k=6 too.
**The k-change itself is worth +0.0013 at blend level.** Keep w=0.4 unless the extra 0.0004 is
wanted: refitting the weight is exactly the local overfitting the size-dependent blend bias
quantifies.

### `wmil-mlp-cv5` for comparison (fold 0)

k=4 0.8557 | k=6 **0.8649** | k=8 0.8653 | k=10 0.8671 — `wmil` gains almost nothing by k=8 and
already takes k=10 as one of its TTA views, so there is nothing to reclaim there.

**Mechanism for the asymmetry.** `wmil` takes a top-32 mean over ~2,300 windows per series, so
extra triplets add instances to a saturated pool. `bharal` pools per-triplet readouts through query
attention, so each added triplet is a distinct evidence unit. The arm that REFUSES pixel-shift TTA
(query tokens fixed in patient mm) is the one that gains from simply seeing more triplets.

### ⚠️ RECOMMENDATION WITHDRAWN — measured on the WRONG CHECKPOINT

Everything above was measured on `bharal-cls-ema-cv5`. **Our best blend (56351610) uses
`bharal-cls-cv5`, the NON-EMA variant.** `bharalemacv5` appears only in 56370559, which scored
0.945, not our 0.946. The whole case was built on a model that is not in the blend it was being
recommended for.

Re-measured on the checkpoint that actually ships, all five folds:

| fold | k=6 | k=8 | delta |
|---|---|---|---|
| 0 | 0.8690 | 0.8694 | +0.0004 |
| 1 (hot) | 0.8587 | 0.8597 | +0.0010 |
| 2 | 0.8811 | 0.8839 | +0.0028 |
| 3 | 0.8668 | 0.8683 | +0.0015 |
| 4 | 0.8700 | 0.8698 | **-0.0002** |
| **mean** | — | — | **+0.0011**, positive on 4/5 |

**+0.0011, not +0.0018.** At the within-system transfer rate (0.3-0.7) that is **~+0.0004 on the
LB** — a quarter of what one submission resolves — for 10 extra units (110 -> 120, 6.49 -> 7.08 h).

**DO NOT fold this in.** The runtime costs more on the Efficiency Prize than the accuracy gain is
worth, and the accuracy gain is indistinguishable from zero. It stands only for a blend built on
`bharalemacv5`, which is not our best.

Note both checkpoints share the same shape — four positive folds, fold 4 slightly negative, and
folds 0 and 2 bracketing the extremes. Testing those two first and calling it replication is what
produced the overstatement, twice.


---

## 2026-09-22, night — after 9 nulls, the one candidate left at the right scale

**Session tally: nine arms, no accepted gain.** Five readout interventions (top2, lse, triplet cap,
window_topk sweep, pool probe) neutral or negative; ordinal (CORAL) −0.0083 with its mechanism
rejected; grade-weighted BCE −0.0005; pairwise ranking −0.0037; deeper unfreeze +0.0004 on wmil
(`quagga`) and heading for ~+0.0008 on bharal (`zorse`). Seed averaging is real locally (+0.0042,
5/5) but predicts LB ~0.000. The k_eval finding was withdrawn after re-measurement on the shipped
checkpoint (+0.0011, ~+0.0004 LB).

Five candidate mechanisms were measured ABSENT before any GPU was spent — pool starvation, triplet
concentration, window_topk mis-set, gradient-below-the-cut, and the n_distinct data bug. That
discipline is working even though the arms are not.

### The remaining candidate: FULL-DATA members at multiple seeds

Every member we ship is a fold model trained on 80% of the studies. The record already prices what
the missing 20% costs, on the SAME system and recipe:

| submission | system | LB |
|---|---|---|
| 56174562 | window-MIL, **fold-0 ×1** (80% of data) | 0.918 |
| 56177732 | window-MIL, **full-data ×1** (100%) | **0.935** |
| 56129452 | window-MIL, **fold ×5** | 0.938 |

**Full-data training is worth +0.017 per member**, and a single full-data member (0.935) nearly
matches the whole 5-fold ensemble (0.938). The same holds on the anchored arm: bharal full-data ×1
+ EMA + k-only TTA scored 0.939, equal to bharal ×5.

Nothing has ever shipped **five full-data members at different seeds**. Each would see 25% more
data than a fold member, and seed averaging — the one mechanism with a clean 5/5 local record
(+0.0042) — supplies the ensembling on top. This is the only untested configuration whose
mechanism is already measured at the ~+0.017 scale rather than the ~+0.005 scale everything else
today operated at.

**Cost: ~60 GPU-h** (5 × ~12 h), plus packaging. Inference cost is unchanged at 5 members.

**The catch, stated plainly: it CANNOT be validated locally.** A full-data member has no holdout by
construction — that is the whole point. The 58 gold studies are far too noisy to arbitrate (mean
95% CI width 0.190, measured this session). So this is a pure LB play: 60 GPU-h and a submission
slot, with the prior resting on the +0.017 per-member figure above rather than on a local screen.

**That makes it the user's call, not mine.** It is the only direction left with a plausible +0.01,
and it is also the only one that cannot be de-risked with a falsifier first. Everything cheaper has
now been measured.

### If the answer is no

The honest alternative is that this model family is saturated at ~0.865 fold-0 / 0.946 LB, and the
remaining levers are outside it: a genuinely different encoder (DINOv2-L measured −0.0064, five CNN
families closed), or a different problem formulation. Both are large bets.

---

## 2026-09-23 — the fourth slot: decision rule fixed BEFORE the three scores land

Three of four authorised slots are spent and pending. The rule for the fourth is written here now,
while all three outcomes are still unknown, because this session has already produced five
corrections that all came from reading a number the most favourable way after seeing it.

**The three in flight**

| ref | build | local | pre-registered read |
|---|---|---|---|
| 56487422 | `zorse` ×5 solo, no TTA, 30 units | 0.8768 | 0.941-0.946 ⇒ offset family-normal; <0.938 ⇒ unfreezing CHANGES the offset |
| 56487649 | zorse .6 ⊕ wmil .4 + wmil TTA, 110 units | 0.8817 | 0.945-0.947 ⇒ substitution neutral-to-positive; <0.943 ⇒ harmful |
| 56488108 | zorse .4 ⊕ phascogale .3 ⊕ wmil .3, no TTA, 90 units | 0.8844 | expected to LOSE to 56487649 on the size-bias arithmetic |

**The rule**

1. **If `zorse` solo lands below 0.938** — its offset is not family-normal. Both blends are then
   uninterpretable as tests of the substitution, and `zorse` comes out of every blend. Spend the
   fourth slot on NOTHING; the finding (three extra unfrozen blocks shift the local→LB offset) is
   more valuable than another guess and needs no further submission to establish.

2. **If `zorse` solo is 0.941-0.946 AND 56487649 > 0.946** — the substitution works. Spend the
   fourth on the same build with the `bharal` half ALSO getting its k-only TTA at k=(6,4):
   130 units = 7.67 h, inside TIME_BUDGET. k-only TTA measured +0.002 solo on an anchored arm
   (56338895) and has never been combined with the wmil full policy.

3. **If `zorse` solo is 0.941-0.946 AND both blends tie 0.946** — the most likely outcome by the
   transfer arithmetic (+0.0028 local ⇒ ~+0.001 LB, under the ~0.006 the LB resolves). Then the
   fourth slot buys nothing at this scale and should be **held**, not spent. Ten arms have now
   returned no accepted gain; the constraint is the ~+0.012 local needed to move the LB, and no
   available build is close.

4. **If 56488108 beats 56487649** — the size-bias slope (+0.0059 for 2 systems, +0.0092 for 3) is
   wrong, it rests on a single observation, and 3-system blends are back on the table. Spend the
   fourth on a 4-system blend (zorse ⊕ phascogale ⊕ wmil ⊕ binturong, all offsets measured except
   zorse) to get the n=4 point and pin the slope.

**Default if none of these fire cleanly: hold the slot.** An unspent slot costs nothing; a slot
spent on a build predicted to tie costs the chance to spend it on something informed tomorrow.
