# NEXT STEPS — shared-trunk souping, and two other variance-reduction levers

Brainstorm, 2026-09-22, written because every previously documented next step is running or done.
Everything here is chosen to be **variance reduction**, the only blending mechanism that has ever
transferred on this project (diversity blending is 0/6; `antechblend` cost 0.034).

## The measurement that opened this

Seed averaging gains **+0.0045 on 3/3 folds** but costs **2× inference** — and inference is the
binding constraint: a 10-member anchored system inside the three-way blend prices at 120 units /
7.08 h against a 9 h cap, leaving no room for TTA.

The 2026-08-17 soup probe found weight-averaging **fails** (−0.0405, worse than any member), and
its own write-up named the reason and the untested case: *"Training on different data shards makes
this federated averaging, not a model soup, and that distinction turned out to be the whole story."*
Those members were trained on different 3-of-4 fold subsets. **`bharal-cls-ema-cv5` fold 0 and
`bharal-seed777` fold 0 share their training data exactly and differ only in seed** — the actual
model-soup regime, which has never been tested here.

**Measured (free, CPU only, 212 tensors):**

| parameter group | lr | mean relative drift between the two seeds |
|---|---|---|
| encoder, last 6 of 12 blocks trainable | 8e-6 | **0.0062** |
| new heads / query tokens | 1e-3 | **0.9812** |
| all tensors | — | 0.1810 (median 0.0005) |

The mean of 0.18 looks like the old failing case, but it is **entirely carried by 38 head tensors**.
The encoder is effectively linearly connected between seeds; the heads are nearly orthogonal.

## 1. SHARED-TRUNK SOUP — average the encoder, ensemble the heads (cheapest, start here)

**Mechanism.** Average the two seeds' encoder weights (drift 0.0062, inside a linearly-connected
basin) and keep both heads separate, ensembling only their outputs. A full soup should fail exactly
as before, because the heads are at ~1.0 drift; a trunk-only soup avoids that entirely.

**Why it matters more than the +0.0045.** The backbone is the overwhelming majority of inference
cost. If the trunk is shared, a 2-seed system runs the encoder **once** and two cheap heads, so it
costs ~1.05 members rather than 2. That would take the 10-member anchored system from 120 units
(7.08 h) to roughly **63 units (3.7 h)** — which pays for the measured TTA policy on top, instead of
forcing a choice between them.

**Cheapest falsifying test** (one inference pass on fold 0's 881 held-out studies, ~3 GB, minutes):
score four configurations on the same studies —
single seed · 2-head ensemble (the +0.0045 baseline) · **trunk-soup + 2 heads** · full soup.
If trunk-soup lands within ~0.001 of the 2-head ensemble, the direction is real and the cost
argument follows. If it lands near the full soup, the encoder drift of 0.0062 is still too much and
the direction closes with a number.

**Pre-registered:** the full-soup arm is the control that reproduces the 2026-08-17 failure. If it
does *not* fail here, the earlier result was about data shards, not souping, and that is worth
knowing on its own.

## 2. GEOMETRY-CONSISTENT TTA for the anchored family

**Mechanism.** TTA is variance reduction and transfers at roughly 70% here (wmil +0.0059 local →
+0.004 LB). The anchored arm currently gets only k-only TTA (+0.002) because `predict_member`
**refuses pixel transforms** — the per-token anchors are fixed in patient millimetres, so shifting
pixels breaks the correspondence. But rotating the *patient frame and the anchors together* is
consistent by construction, and averaging over nuisance pose is exactly the variance the wmil
pixel-shift view is averaging over.

**Cheapest falsifying test:** apply a small rotation to the deploy geometry at inference only (no
retraining) on fold 0, average with the unrotated view, and compare to the single view. Free of
training; one extra inference pass. If a ±5° rotation averages to < +0.001, the anchored family has
no pose variance left to average out.

## 3. A THIRD SEED

**Mechanism.** Variance reduction scales ~1/n, so seed 3 should add less than seed 2's +0.0045 —
perhaps +0.002. Known-good mechanism, no novelty risk.

**Cost:** ~12 GPU-h for 5 folds. **Falsifier:** already partly answered — run it only if direction 1
fails, because if trunk-souping works the same budget buys more seeds at a fraction of the inference
cost.

## Order

1 → 2 → 3. Direction 1 is minutes of GPU and changes the cost structure of everything else; it
should be settled before more seeds are trained.

**Queued, not launched:** the card is at 25.3 GB and `bharal-seed777` fold 3 will grow back to
~16.5 GB as it did on folds 1–2, projecting ~28.4 GB against the 30.5 GB ceiling. The ~3 GB probe
would breach it. Launch when `onager` fold 0 finishes (~10:00) and frees 11.2 GB.
