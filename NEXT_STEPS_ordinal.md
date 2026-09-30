# NEXT STEPS — ordinal (grade) supervision

User's idea, 2026-09-21: *"how about predicting levels per abnormality? And supervise it like that
instead of hard labels?"*

## The correction that reframes it

**We never trained on hard labels.** `report_labels_v2` carries five graded values per finding —
`0.08 / 0.28 / 0.68 / 0.82 / 0.94` (no / unclear / mild / moderate / severe) — and
`src/dualstage/data.py:70-82` feeds them to soft-target BCE verbatim, with
`w = 0.25 + 0.75·conf`. Gold studies override with hard 0/1 at weight 3.0.

So the question is not *should we use grades* (we do) but *what objective should read them*.

## Measured evidence (2026-09-21)

**1. Grades are worth a lot on the REAL target.** Macro AUC against the 57 gold studies:

| ranking score | macro AUC vs gold |
|---|---|
| oracle **binarised** grade (what a hard label would be) | 0.8056 |
| oracle **5-grade** value | **0.8700** (+0.0644) |
| `wmil-mlp-cv5` OOF prediction | **0.8785** |

The grade ordering carries +0.064 over a binary label *against radiologist annotations*, not
against our own derived labels. This is the first label-side quantity in the project with
independent evidence of transfer. Our model already exceeds the oracle-grade ceiling, because it
has been trained on the grades all along.

**2. The grade→rubric calibration we train toward is wrong.** P(gold = 1) per grade, 684 cells:

| grade | n | P(gold=1) | our soft-BCE target |
|---|---|---|---|
| 0.08 | 196 | 0.041 | 0.08 |
| 0.28 | 177 | 0.136 | 0.28 |
| 0.68 | 98 | **0.378** | **0.68** |
| 0.82 | 141 | 0.688 | 0.82 |
| 0.94 | 72 | 0.958 | 0.94 |

Strictly monotone, but mild mentions are pinned at nearly 2× their true rubric rate.

**3. Why fixing the numbers cannot work — and why `oribi` was null.** Soft BCE has a unique
minimiser: `sigmoid(z) → y`. Every study at one grade is pulled to the *same* probability, so a
monotone rescaling of the grade values moves all of their fixed points together and leaves the
ordering untouched. AUC reads order only, therefore **it is structurally blind to a recalibration
of shared soft targets.** `oribi` (56264018) remapped the grades to gold-calibrated
`P(rubric+ | grade)` with Beta shrinkage and ordinal PAV and scored 0.934 vs 0.935 — the null is
now explained rather than merely recorded.

**4. Gate #0 — how much severity ordering does the model already have?** Spearman ρ between grade
and fold-rank-normalised OOF prediction, within report-positive studies:

mean **ρ = 0.467**, monotone in 12/12 labels. Per label: Effusion 0.615, ACL 0.604, Baker's 0.597,
Medial Meniscus 0.584, Medial OA 0.515, Lateral Meniscus 0.458, Contusion 0.456, MCL 0.445,
PF OA 0.437, Lateral OA 0.376, Synovitis 0.348, **Fracture 0.171** (314 positives, prediction
range compressed 0.836→0.910 — the fixed point biting hardest where positives are rarest).

Signal is being extracted, but not saturated.

## The arm — `aardwolf` (launched 2026-09-21 ~23:20 local, fold 0)

CORAL (Cao, Mirjalili & Raschka 2020). The model keeps **one** logit per finding; `K-1 = 4`
learned monotone thresholds per finding supervise `P(grade > k) = sigmoid(z − b_k)` with **hard**
0/1 targets.

What this changes vs the control: the grade→score mapping becomes a free learned parameter, so the
objective constrains the **order** of the grades and nothing else — exactly what macro AUC
measures — instead of also forcing a calibration we measured to be wrong. Secondary: 4 gradient
terms per cell instead of 1, which should matter most where positives are rare (Fracture).

What this does **not** change: nothing on the inference path. `Σ_k sigmoid(z − b_k)` is strictly
increasing in `z`, so ranking by expected grade is identical to ranking by the logit. The
thresholds are a training-only parameter; the packaged checkpoint, `infer_v2`, `kaggle_v2` and
every manifest are byte-identical to the control's. **This is a pure loss swap.**

Code: `src/dualstage/ordinal.py` (new), `--ordinal 1` in `scripts/train_v2_folds.py`.

Smoke checks passed: grades recover the 5 levels exactly and gold 0.0/1.0 snap to the ends;
thresholds strictly increasing; base-rate init reproduces the empirical survival function to
5.2e-08; loss is in the same units as the BCE it replaces (0.3716 vs 0.6931 at z=0, the gap being
the base-rate init); expected-grade readout strictly increasing in z.

Command:

```
uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 \
  --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 \
  --epochs 60 --patience 10 --folds 0 --seed 2026 --meta 1 --lr-schedule onecycle \
  --window-mil 1 --window-head mlp --window-topk 32 \
  --ordinal 1 --out models/aardwolf-f0
```

**Control: `wmil-mlp-cv5` fold 0 = 0.8649** (CV 0.8620, hard 0.7027, typical 0.8720).
Promotion ladder: ≥ +0.004 on fold 0 → folds 0,2 → 5 folds. Never screen on fold 1.

### Pre-registered reading

- **Local gain is not evidence of LB transfer.** Per the offset rule, this member's own offset must
  be measured by a solo submission before it is given any blend weight.
- The mechanism claim is falsifiable: if CORAL helps, ρ within positives should rise above 0.467
  and the largest per-label gains should land where the fixed point compresses hardest
  (Fracture 0.171, Synovitis 0.348, Lateral OA 0.376). A uniform gain across labels would mean
  the improvement is *not* coming from the mechanism claimed here.
- The 57-study gold table gives the 0.8700 / 0.8056 / 0.8785 comparison wide error bars. It ranks
  the direction; it does not settle it.

## ⚠️ Before merging `aardwolf` folds — one manual step

`aardwolf-f0` was launched **before** `"ordinal"` was added to the `variant` dict that
`wmil_merge_folds.py` compares (added 2026-09-22 alongside `_TOP_LEVEL_DEFAULTS["ordinal"]`).
Fold 0's record therefore has the key absent, fills to `False`, and will not match fold 2's
`True` — the merge guard will **refuse**, which is the safe direction but blocks the promotion.

Fix at promotion time, before merging:

```
uv run python - <<'PY'
import json, pathlib
p = pathlib.Path("models/aardwolf-f0/scores_folds.json")
j = json.loads(p.read_text()); j["variant"]["ordinal"] = True
p.write_text(json.dumps(j, indent=2))
PY
```

This is the `tayra` failure mode (2026-09-20), caught before it cost a day rather than after.

## If `aardwolf` gates

1. Folds 0,2 → 5 folds, then a **solo** submission to measure this member's offset.
2. Same swap on the anchored family (`bharal`), whose head is a different readout — tells whether
   the effect is objective-level or readout-specific.
3. Ordinal + weight EMA: EMA was +0.0058 on bharal and +0.0059 on CNN, and is a substitute for
   blending, not for a loss change, so the two should compose.

## If `aardwolf` does not gate

The next formulation, in order of cost:

1. **Threshold-free ranking loss**: pairwise/listwise (e.g. a soft Spearman surrogate) on the grade
   ordering, which drops even the cumulative-link assumption. Same argument, weaker parameterisation.
2. **Grade-weighted BCE**: keep soft BCE but weight each cell by |grade − mean grade| so the
   confident extremes drive the gradient. A cheaper half-measure that isolates gradient density
   from the calibration-freedom claim.
3. **Per-label ordinal only where it should help**: fit CORAL on the five labels with the lowest
   ρ and keep soft BCE elsewhere. If the mechanism is real this should recover most of the gain at
   a fraction of the change.
