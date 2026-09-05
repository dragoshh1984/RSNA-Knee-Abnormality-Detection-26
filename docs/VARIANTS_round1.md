# Variant round 1 — coverage, resolution, augmentation

Status: **designed and implemented, nothing launched.** Agreed 2026-08-14 with the user via a
full decision grilling; every choice below has its reason attached so it can be picked up cold.
Launch when the user says so — see "Before launching".

---

## What we already know (the evidence these variants respond to)

| observation | number | source |
|---|---|---|
| slices 3 → 12 | **+0.021 … +0.028** | `kernel-baseline-repro-train-12sl` |
| resolution 224 → 336 | +0.009 (3 sl), **+0.002 (12 sl)** | same |
| same-seed run-to-run noise | ~0.002 | `kernel-baseline-repro-train-3sl` |
| seed noise across shipped fold-0 members | ~0.002 | package manifest |
| **fold-to-fold sd** | **0.0101** | package + our `cv5-12sl-60ep` |
| headroom to the label ceiling | ~0.03 | teacher 0.870 vs ensemble 0.840 on gold-58 |

Read together: coverage is the axis that pays, resolution is close to exhausted, and the thing
that will fool us is fold variance, not seed variance — hence paired per-fold judging below.

## The arms

Reference is **V0 = `models/cv5-12sl-60ep`** (336 px, 12 slices, band 0.20–0.80, 60 epochs, no
augmentation beyond the kernel's jitter, all 5 folds).

| arm | **run name** (`models/…`) | model px | cache px | slices | band | erase | slot-drop | cache RAM | est. |
|---|---|---|---|---|---|---|---|---|---|
| **V1a** extent | `v1a-extent-12sl-band0595` | 336 | 336 | 12 | **0.05–0.95** | — | — | 33.4 GB | 2.2 h |
| **V3** erase | `v3-erase025-12sl` | 336 | 336 | 12 | 0.20–0.80 | **p=0.25** | — | 33.4 GB | 2.2 h |
| **V4** slot-drop | `v4-slotdrop015-12sl` | 336 | 336 | 12 | 0.20–0.80 | — | **p=0.15** | 33.4 GB | 2.2 h |
| **V1b** density | `v1b-density-18sl-band0595` | 336 | 336 | **18** | 0.05–0.95 | — | — | 50.0 GB | 2.8 h |
| **V2** resolution | `v2-res448-12sl` | **448** | **448** | 12 | 0.20–0.80 | — | — | 59.3 GB | 4 h |

Run names are explicit and self-describing: every arm's directory states its own configuration,
so a leaderboard row or an explorer entry never has to be traced back to a command line. RAM
figures are the planner's actual output, verified before launch. Reference V0 =
`models/cv5-12sl-60ep` (CV 0.8424 ± 0.0093, OOF 0.8421, LB 0.894).

Launch all five in order with `bash scripts/run_variants_round1.sh`, or a subset by name:
`bash scripts/run_variants_round1.sh v1a v3`. Each arm registers itself on completion and the
batch prints the comparison table at the end. Re-running skips arms that already have
`scores_folds.json`, so an interrupted batch resumes rather than repeats.

Held constant everywhere: 60 epochs, seed 2026, all 5 folds of the frozen report-hash split
(`cache/folds_k5_reporthash.csv`), gold weight 3.0, AdamW + OneCycleLR, the kernel's rigid
jitter. One factor moves per arm.

**Run order (agreed): V1a → V3 → V4 → V1b → V2.** Cheap-and-informative first; three answers land
within ~7 h, and the expensive least-promising arm is last so it can be cancelled for free.
V1a must precede V1b — density is judged against extent, not against V0.

## Why the coverage arm is split in two

The obvious variant, "24 slices", is **not achievable at the current band** and would have been
silently degraded. Measured over the 20,142 cached slot-series:

| band | 12 slices | 18 | 24 |
|---|---|---|---|
| 0.20–0.80 (V0) | 4.2% padded | 35.7% | **90.6%** |
| 0.05–0.95 | 0.0% | **4.2%** | 27.8% |
| 0.00–1.00 | 0.0% | 2.0% | 16.8% |

("padded" = the series has fewer distinct slices inside the band than requested; `read_slot`
then repeats the last index, so whole groups of 3 become the *same slice three times*, which
training draws ~1/N_GROUP of the time and `predict` averages in.)

So slice count and band are coupled: raising one requires raising the other. That is why
coverage became two arms — and it exposed a free experiment, since **12 slices at 0.05–0.95
costs exactly what V0 costs** (zero padding, same RAM, same compute) and isolates *anatomical
extent* from *sampling density*. Series slice counts: p10 = 20, median = 30, p90 = 38.

## Decision rule (agreed)

Judge on **paired per-fold deltas** against V0 (V1b against V1a), never on independent means —
fold difficulty dominates and cancels when paired.

An arm counts as a win when **both** hold:
1. mean paired delta exceeds the **~0.004** noise floor (≈2× same-seed run-to-run noise), and
2. the sign holds on **≥4 of 5 folds**.

Report alongside it a **Nadeau–Bengio corrected paired t** (the ordinary paired t is
anti-conservative on CV folds because training sets overlap). Note that with 5 pairs a Wilcoxon
signed-rank cannot reach p<0.05 two-sided by construction — do not treat its p as the gate.

**The winner gets a second seed before anything is believed.**

Horizon guard: if **V1b's best epoch lands at 58–60 on any fold**, that arm is horizon-limited,
not judged — re-run it longer. (At 12 slices the folds peaked at epochs 19/32/37 of 60, so 60 is
not currently binding; 18 slices means 6 groups instead of 4, so each group is seen less often.)

## Commands

Run from a fresh directory per arm, from the project root:

```bash
mkdir -p models/v1a-extent && cd models/v1a-extent
uv run --project ../.. python ../../scripts/train_folds.py \
    --epochs 60 --img 336 --slices 12 --band 0.05,0.95 \
    --test-share 0 --cache-gb 60 > run.log 2>&1

# V3 erase
    --epochs 60 --img 336 --slices 12 --erase 0.25 --test-share 0 --cache-gb 60
# V4 slot-drop
    --epochs 60 --img 336 --slices 12 --slot-drop 0.15 --test-share 0 --cache-gb 60
# V1b density
    --epochs 60 --img 336 --slices 18 --band 0.05,0.95 --test-share 0 --cache-gb 60
# V2 resolution
    --epochs 60 --img 448 --cache-img 448 --slices 12 --test-share 0 --cache-gb 72
```

`--test-share 0` is **required**, not cosmetic: the cache planner otherwise reserves 30% of the
budget for a hidden test set that locally is 3 studies, and the run then aborts with
"asked for N slices, planner chose M".

`--cache-img` is separate from `--img` on purpose. `--img` is only what the model downsamples the
cache to — the kernel's r224-vs-r336 comparison reads one 336 cache through two sampling grids.
Only V2 needs a decode of its own. **Do not tie them together**; an earlier draft of this change
did, which would have silently re-cached at 224 and broken comparability with the recorded r224
numbers.

## Implementation status

Done and smoke-tested:

- `src/rsna_baseline/train/augment.py` — `coarse_dropout()` (torch-native, no albumentations, runs
  on the GPU bag with no CPU round-trip) and `drop_slots()`.
- `src/rsna_baseline/config.py` — `AUG_ERASE_P/HOLES/H/W`, `AUG_SLOT_DROP_P`, **all defaulting to
  off**, so every previously recorded run reproduces unchanged.
- `scripts/train_folds.py` — `--erase --slot-drop --band --cache-gb --cache-img --test-share`,
  and `drop_slots` wired into the training loop's mask.

Smoke test results: defaults erase nothing; p=0.25 produces holes; the hole is the **same box in
all three slices** (verified by equal per-slice erased area); slot-drop never empties a bag
(min 1 slot over 400 draws) and never adds a slot that was absent.

Also done (2026-08-15):

- `scripts/run_variants_round1.sh` — the five named arms, sequential, resumable, self-registering.
- `scripts/register_folds.py` — turns a `train_folds.py` output into the explorer contract
  (OOF pooled by rank within fold, plus overall / hard / typical against the frozen cohort),
  and prints a **horizon-limited warning** when any fold peaks at epoch ≥58.
- `scripts/compare_variants.py` — the agreed gate: paired per-fold deltas, ≥4/5 sign
  consistency, 0.004 floor, with a Nadeau–Bengio corrected t reported alongside (and Wilcoxon
  printed only with the caveat that its floor is p=0.0625 at n=5).
- `train_folds.py` now records the full variant definition into `scores_folds.json`, so a
  registered run carries its own configuration rather than depending on the command being
  remembered.

Planner verified for all five arms before launch (12 sl @336 → 33.4 GB, 18 sl @336 → 50.0 GB,
12 sl @448 → 59.3 GB, against 170 GB available).

## Parameter definitions

**Coarse dropout** (user's albumentations params, reimplemented in torch): 1–6 holes per
slot-image, height 0.05–0.15 and width 0.10–0.25 as fractions of the image, fill 0 (darkest),
p=0.25 per slot-image, training only. The hole covers the **same rectangle in all 3 slices** of a
group — they are adjacent slices, not colour channels, so an independent hole per slice would let
the model read the occluded structure off its neighbour. Applied *after* the affine warp, because
`border` padding would smear an erased box outward into a streak.

**Slot dropout**: uniform p=0.15 over *present* slots, never emptying a bag (an all-zero mask makes
the head's softmax denominator zero). Rationale: studies already average **4.57 of 6 slots present**
(20,130 filled slot-series over 4,407 studies), i.e. ~24% genuinely absent; p=0.15 moves that to
~35%, the same regime rather than a distribution shift. It is the only augmentation that exercises
the head's masked softmax — every other one is pixel-level.

## Before launching

1. **V0 must have finished** (`models/cv5-12sl-60ep`) — it is the reference every delta is measured
   against. Folds 0–3 gave 0.8390 / 0.8325 / 0.8596 / …
2. **Only one branch may launch GPU work.** This plan was written in a second session while the
   first was running V0; both share one RTX 5090.
3. Check free RAM: V1b needs ~120 GB *available* to pass the planner, V2 ~142 GB. Box has 182 GB.
4. Register every finished arm per `CLAUDE.md` — leaderboard row, journal entry, eval-explorer
   registration, overall/hard/typical cohorts.

## Deliberately deferred

The bigger architecture question — replacing "3 slices as RGB channels" with a per-slice CNN plus a
sequence aggregator over the stack (the canonical RSNA design) — is **not** in this round. It was
discussed at length and parked because these cheap arms first establish whether coverage,
resolution or regularization is the binding constraint. Notes from that discussion worth keeping:

- Every past RSNA competition that used the two-stage CNN+sequence recipe had **stage-1
  supervision we lack** (per-slice labels, segmentations, or coordinates). Ours would have to be
  end-to-end attention-MIL.
- Laterality normalisation reverses *slice order* for sagittal series, so a sequence model makes
  the ~unresolved-laterality studies a new failure mode that does not exist today.
- Positional encoding should probably be **physical** (mm) rather than slice index, since slice
  thickness varies 2.5–3.5 mm even within one study.
- Once an encoder is trained end-to-end once, freeze it and cache per-slice embeddings — then
  aggregator variants (attention pooling vs GRU vs transformer) cost minutes, not hours.
