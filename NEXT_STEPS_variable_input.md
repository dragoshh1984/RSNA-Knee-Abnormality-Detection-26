# Variable-cardinality input — plan (2026-09-19)

**Status: SPEC + GATE. `scripts/vi_ablate_series.py` written and running; no arm implemented, nothing trained.**

User's idea, in their words: *"what if we were to make the input completely variable. let's say I give you as
input K series and for each series I have Ni number of images... Right now I think we give all K series and a
fixed number per each series N. can we make it such that K can vary."*

---

## 1. What is already variable, and what the real constraint is

Audited in `src/dualstage/v2model.py`, `src/rsna_baseline/data/slots.py`, `src/dualstage/v2data.py`.

**K is already variable.** `present.nonzero()` gathers only present (study, slot) rows, so the backbone batch is
genuinely ragged and data-dependent — an absent series is never encoded, not even as zeros. The across-series
step is a true masked mean (classifier path, `v2model.py:774`) or a masked max (window-MIL,
`window_mil.py:109`). Training already varies K continuously via 20% slot dropout. Observed K in the corpus: 2–6.

**The triplet count is already flexible BETWEEN passes.** One checkpoint runs at k=4 (train), 6 (eval) and 10
(TTA). The position encoding resamples to whatever k arrives and the depth operators take k as an argument.
What has never been possible is a *different k per series inside one pass*, and `xview.py` asserts against it.

**So the constraint is not the number 6. It is `pick_slots`: six hand-written predicates over
(plane, fluid-sensitive, fat-suppressed), and within each, ONE series survives — `sort_values("n_slices").iloc[0]`.**

### What that rule costs us, measured
| | |
|---|---|
| series in the dataset | 24,371 |
| series the model can ever see | 20,130 |
| **discarded** | **4,241 (17.4%)** |
| studies losing ≥1 series | 2,217 of 4,407 (**50.3%**) |
| of the discarded: duplicate a kind already used | 2,033 (47.9%) → killed by "one per slot" |
| of the discarded: **no slot describes them** | 2,208 (52.1%) → killed by the predicate table |
| — of those, **Axial T1** | **1,179, discarded at a rate of 100%** |

### Storage is NOT the obstacle — the opposite
| layout | size |
|---|---|
| current dense 6-slot cache | **71.6 GB** (24% structural zeros) |
| ragged, all 20,130 selected series | 54.5 GB (**−24%**) |
| **ragged, ALL 24,371 series** | **66.0 GB (−8%)** |
| dense 10-slot | 119 GB |
| dense 14-slot (the observed max) | 167 GB |

A ragged cache holding **every series in the dataset is smaller than what we already store**, because we stop
padding absent slots. 450 GB free. This removes the main reason the layout was fixed in the first place.

---

## 2. GATE #0 — run this BEFORE any arm

`uv run python scripts/vi_ablate_series.py --run models/wmil-mlp-cv5 --pkg outputs/kaggle_submission/weights_wmil`

**Why a causal test and not a correlational one.** Studies whose series we discard DO score worse (0.8532 vs
0.8667 on `bharal-cls-cv5` OOF) — but they also carry higher prevalence (0.334 vs 0.273), because sicker
patients get more sequences ordered, and ROC AUC moves with prevalence. **That comparison cannot answer the
question and must not be cited as if it could.** The script instead withholds one series at inference from the
same studies with the same weights, which has no prevalence confound by construction.

**Pre-registered decision rule:**
- Withholding a series costs **< 0.002** on the studies that had it → series are redundant, **admitting more
  cannot help**, and the whole direction closes on one cheap inference run. Say so and stop.
- Costs **> 0.005** → the 17.4% we discard is carrying signal; ideas A and B are justified.
- In between → inconclusive; report the margin, do not promote on it.

**Second, independent reading — which pooling is fragile.** The set-learning literature says max pooling is
corrupted by a single high-scoring outlier while mean dilutes rare evidence. So the max-pooled window-MIL system
should be MORE sensitive to which series it is handed than the mean-pooled classifier path. Run the gate on
both. **If max is the fragile one, then naive K expansion HURTS window-MIL**, and arm A3 (which averages
duplicates before they reach the max) is not an optional refinement, it is the fix.

---

## 3. IDEA A — admit duplicate acquisitions of the same kind  (recovers 2,033 series)

Cheapest of the three: the pooling already accepts any number of present entries, so nothing about the
aggregation changes. Mechanism = **averaging repeated acquisitions of the same sequence = variance reduction**,
which is the one blending mechanism this project has measured to transfer to the LB (56323018, +0.007).

**Shared implementation** (one task, all three arms depend on it):
`slot_emb` becomes a **type** embedding indexed by kind rather than by position; `WindowHead`'s per-series
weight is indexed the same way; the cache becomes ragged with a per-study series index; `xview` stops indexing
tokens by a constant slot count.

| arm | rule | isolates |
|---|---|---|
| **`nyala`** | at most **2** series per kind, second one admitted only if it exists | the minimal, safest version — most studies gain 0 or 1 series |
| **`lechwe`** | **all** series matching a kind, capped at 4 | whether more duplicates keep helping or the extra correlated members start hurting |
| **`puku`** | as `nyala`, but duplicates are **averaged within their kind BEFORE the across-kind pool** | separates "more members" from "more entries in the top-level pool". Protects the masked max from outlier corruption, which the gate's second reading predicts is the real risk |

Control: `wmil-mlp-cv5` fold 0 = **0.8649** and `bharal-cls-cv5` fold 0 = **0.8690**, each arm against its own.

---

## 4. IDEA B — drop the predicates  (recovers 2,208 series, incl. all 1,179 Axial T1)

The plane, fluid-sensitivity and fat-suppression flags are in `test_series.csv`, i.e. **available at inference**,
so the hand-written table can be replaced by a learned embedding of the attributes themselves. This is the
literal "K is variable" change.

| arm | rule | isolates |
|---|---|---|
| **`blesbok`** | add a **7th slot, `AX_T1`**, and nothing else | the single biggest discarded bucket, at near-zero risk. If a whole plane/contrast the model has never seen is worth nothing, B2 is not worth building |
| **`reedbuck`** | **no predicates at all** — every series is admitted, its identity carried by a learned embedding of (plane, fluid, fatsat) plus its slice count | the full idea |
| **`vicuna`** | `reedbuck` + **PNA-style aggregation**: several aggregators concatenated (mean, max, min, std) with an explicit **log-cardinality scaler** | the aggregator, on the arm whose K distribution moves most. Published finding: one aggregator is provably not enough for multisets of varying size, and the model should be TOLD the count rather than inferring it from magnitude |

**Why `vicuna` exists as its own arm.** The size-generalization literature is unambiguous that the pooling
operator, not the architecture, decides whether a set model survives an unseen cardinality — and that a model
fitting a training mixture of sizes perfectly can still converge to a minimum that fails on sizes it did not
see. `reedbuck` alone would confound "more input" with "aggregator that cannot handle more input".

---

## 5. IDEA C — variable token count per series  (the expensive one; GATED)

**Do not start before A and B report.** This is where the real breakage is: `xview.batch_geometry` allocates
`(N, k, 576, 3)` with a scalar k and `queries.py:214` *asserts* the token count against the model, so a per-series
k breaks the anchored arms outright. The 78.9% of series that exceed the 24-slice cache also mean the cache
itself must change, not just the sampler.

| arm | rule | the specific risk it tests |
|---|---|---|
| **`guanaco`** | per-series `k_i = clip(round(N_i / 4), 4, 12)` — thick series get more triplets | the straightforward version |
| **`aoudad`** | fixed **total token budget per study**, distributed across series by slice count | keeps inference cost constant per study, which the 9 h submission cap actually requires |
| **`mouflon`** | top-k as a **fraction** of the bag instead of a constant 32 | **the thing that silently breaks.** Today every series contributes exactly k×576 windows, so top-32 is always the same 0.93% of each series. Make the count vary and top-32 of a thin series and of a 300-slice series become different statistics |

---

## 6. Acceptance, order and budget

**Acceptance is two numbers, as everywhere else in this project:** fold-0 holdout ≥ its own control, AND — for
anything proposed as a blend member — residual correlation with `bharal`/`wmil` < 0.80. An arm that merely
matches its control while consuming 17% more input has *failed*, because the extra input was free signal.

**Additional pre-registered check, specific to this campaign.** Every arm reports its score **stratified by K**.
A gain concentrated on the 2,217 studies that currently lose series is the mechanism working. A uniform gain
across all studies is something else — probably the extra parameters — and should be treated as a confound.

**Order:** Gate #0 → `blesbok` (cheapest real test, one extra slot) → `nyala` → `puku` → `lechwe` → `reedbuck`
→ `vicuna` → re-assess before C. The ragged-cache build is the CPU lane and can run under the GPU arms.

**Known blockers, in the order they bite:** ragged cache builder; type-indexed `slot_emb` and `WindowHead`;
`xview` constant-slot indexing; then, for C only, the uniform-k assertion.

Names `nyala`, `lechwe`, `puku`, `blesbok`, `reedbuck`, `vicuna`, `guanaco`, `aoudad`, `mouflon` checked unused
2026-09-19. Spare: `zebu`.

---

## 7. GATE #0 RESULT — window-MIL (masked max), fold 0, 2026-09-19

803 holdout studies with ≥4 present series. Full input macro AUC **0.8642**. One series withheld at inference,
same studies, same weights, scored on the studies that actually had it:

| withheld series | n | delta |
|---|---|---|
| COR_FLUID_FS | 802 | **−0.0130** |
| AX_FLUID_FS | 802 | **−0.0120** |
| SAG_FLUID_FS | 797 | **−0.0062** |
| COR_T1 | 578 | −0.0019 |
| SAG_T1 | 369 | +0.0002 |
| SAG_FLUID_NOFS | 481 | **+0.0004** (dropping it is free) |

**The gate does not give one answer, it gives two, and they point in opposite directions.**

1. **Series are NOT redundant — but only the fluid-sensitive fat-suppressed ones.** The three FS series clear
   the pre-registered +0.005 bar decisively (0.0062 to 0.0130). Ideas A and B are therefore justified *in
   principle*: the model genuinely relies on the series it is given.
2. **The T1 and non-fat-suppressed series are worth ~nothing** (−0.0019 to +0.0004, i.e. at or below the
   pre-registered 0.002 "redundant" threshold, and one of them is very slightly *better* withheld).

### This REORDERS the plan, and demotes the arm that looked most attractive

`blesbok` was going to be first because Axial T1 is the largest single discarded bucket (1,179 series, dropped
at a rate of 100%). **The gate says T1 is the contrast the model relies on least.** Adding a 7th slot for a
contrast worth ~0.001 when present is unlikely to pay, so `blesbok` drops down the order.

Conversely, splitting the 2,033 discarded duplicates by kind:

| duplicates of | count |
|---|---|
| **fluid-sensitive fat-suppressed kinds** (worth 0.006–0.013 each) | **1,171** |
| everything else (worth ≤0.002) | 862 |

**1,171 of the discarded duplicates are second acquisitions of exactly the sequences that carry the score.**
That is what idea A should target, and it is now the best-supported arm on the board.

**Revised order:** `nyala` → `puku` → `lechwe` → `reedbuck` → `blesbok` → `vicuna` → re-assess before C.

### Caveat that must travel with this result
The ablation measures **marginal reliance of a trained model**, not **potential value**. A series can have near-
zero marginal value because the model learned to ignore it and still be useful to a model trained to use it.
This is first-order evidence for ordering the work, not proof that T1 is uninformative. What would falsify the
demotion: an arm trained with T1 weighted up, or the same ablation on a model trained WITHOUT the FS series.

### Still outstanding
The same gate on **`v2dinobase` (masked MEAN)** is queued (`outputs/variable_input/queue_gate.sh`, waits for
4.5 GB free). The prediction under test: max pooling should be MORE sensitive to which series it is handed than
mean pooling, because max is corrupted by a single high-scoring outlier. If that holds, `puku` (average
duplicates before the top-level pool) is the fix rather than a refinement.

---

## 8. GATE #0, SECOND HALF — the mean/max prediction FAILED. Correcting §7.

`v2-dinobase-frozen6` (across-series masked **MEAN**), fold 0, same 803 studies. Full input **0.8527**.

| withheld | MEAN (v2dinobase) | MAX (wmil) |
|---|---|---|
| AX_FLUID_FS | −0.0133 | −0.0120 |
| COR_FLUID_FS | −0.0129 | −0.0130 |
| SAG_FLUID_FS | **−0.0023** | **−0.0062** |
| SAG_FLUID_NOFS | −0.0032 | +0.0004 |
| COR_T1 | −0.0032 | −0.0019 |
| SAG_T1 | −0.0026 | +0.0002 |

**I predicted max pooling would be MORE sensitive to which series it is handed, because max is documented to be
corrupted by a single high-scoring outlier. That is not what happened.** On the two series that carry the score
the two rules are indistinguishable (−0.013 both). Where they differ, the direction is the OPPOSITE of the
prediction: the MEAN-pooled system leans mildly on all three weak series (−0.0026 to −0.0032) while the
MAX-pooled one ignores them (+0.0004 to −0.0019).

**Consequence for the plan: the stated justification for prioritising `puku` (average duplicates before the
top-level pool) does NOT hold.** It was "max is fragile, so protect it". The measurement says max is not
fragile here. `puku` remains a reasonable arm — averaging repeated acquisitions is still variance reduction —
but it no longer has a mechanism argument ahead of `nyala`, and the revised order in §7 should be read as
`nyala` first on cost grounds alone.

**What the pair DOES establish, and it is the more useful finding:** the two readouts agree, across a different
architecture and a different pooling rule, on WHICH series matter. Axial and coronal fluid-sensitive
fat-suppressed carry ~0.013 each under both; T1 carries ≤0.003 under both. That is a property of the DATA, not
of one model's quirk, which is much stronger evidence for demoting `blesbok` than the single-system result was.

One asymmetry worth noting rather than explaining away: sagittal FS costs the MEAN system only −0.0023 but the
MAX system −0.0062. Unexplained; three sagittal-plane slots exist, so substitutability within plane is the
obvious hypothesis and it is untested.
