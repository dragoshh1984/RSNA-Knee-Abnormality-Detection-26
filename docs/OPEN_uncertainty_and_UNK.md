# OPEN RESEARCH — uncertainty / the UNK class

**Status: PARKED 2026-08-18 by user decision.** Not a knob for the labelling campaign; it needs a
proper research pass on how to model and exploit uncertainty. Everything below is measured, so the
future track can start here instead of re-deriving it.

## The scale of it

**27.3% of all label cells are UNK** — 14,445 of 52,872 in `report_labels_v2`.

| finding | UNK cells | corpus UNK% | P(gold=1 \| UNK) | n in gold |
|---|---:|---:|---:|---:|
| Synovitis | 3712 | **84.2%** | **0.341** | 41 |
| Fracture | 2486 | 56.4% | 0.154 | 26 |
| Baker's | 2023 | 45.9% | 0.034 | 29 |
| Lateral OA | 1457 | 33.1% | 0.000 | 22 |
| Medial OA | 1125 | 25.5% | 0.000 | 14 |
| Contusion | 916 | 20.8% | 0.100 | 10 |
| PF OA | 815 | 18.5% | 0.214 | 14 |
| Lateral Meniscus | 442 | 10.0% | 0.143 | 7 |
| Effusion | 434 | 9.9% | 0.000 | 2 |
| MCL | 430 | 9.8% | 0.000 | 6 |
| ACL | 355 | 8.1% | 0.000 | 4 |
| Medial Meniscus | 250 | 5.7% | 0.000 | 2 |
| **pooled** | **14445** | **27.3%** | **0.136** | 177 |

## The three findings that should govern the future track

1. **UNK is currently trained as a weak negative** — target 0.280, weight 0.287 — for every one of
   those 14,445 cells. Pooled truth is **0.136**, so they are trained roughly **2× too positive**.

2. **UNK is not P(YES)=0.5.** It is a *missing* label (epistemic) rather than a *borderline* finding
   (aleatoric). Feeding 0.28 conflates them.

3. **The missingness is MNAR** (missing not at random) — a finding is written into the report
   *because* it was noteworthy, so unmentioned cells are not exchangeable with mentioned ones.
   Measured: imputing UNK from the prevalence among *mentioned* cells lands **further from truth
   than the status quo** on the three highest-UNK labels —

   | finding | corpus prior | status quo | truth |
   |---|---:|---:|---:|
   | Synovitis | 0.836 | 0.28 | **0.341** |
   | Baker's | 0.467 | 0.28 | **0.034** |
   | Lateral OA | 0.369 | 0.28 | **0.000** |

   Only Fracture (0.164 vs truth 0.154) is well estimated that way. **Do not impute UNK from
   observed-cell prevalence.**

## Directions worth researching (none tested)
- **Masking** UNK from the loss (weight 0) — the only gold-free, MNAR-immune option.
- **Pseudo-labelling** masked cells from the image model's own OOF predictions; self-training.
- A separate **assessability head**: predict "is this finding determinable from this study" as its
  own target, then condition the finding head on it.
- **Positive-unlabeled (PU) learning** — UNK cells are unlabeled, not negative.
- Per-cell **learned uncertainty** / heteroscedastic loss.
- Estimating the MNAR mechanism explicitly (selection model / Heckman-style correction).

## The validation trap that blocked a quick fix
Setting per-label UNK targets from gold is the only *correct* option measured, but it fits the same
58 studies used to validate, and 9 of 12 labels rest on <30 UNK cells. Any future treatment needs a
validation route that is not the 58 gold studies — most likely an LB submission, or a masking
variant that needs no prior at all.
