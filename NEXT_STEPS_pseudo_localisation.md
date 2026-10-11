# NEXT_STEPS_pseudo_localisation — teach indri "where to look" from a teacher's confident localisation

Written 2026-10-10. **Status: plan only. No code written, nothing run, no cache built.**
The GPU was busy when this was written (96 %, 30.5 GB, a `train_v2_folds.py` job) — at the
gpu-limit-deadlock threshold, so nothing GPU-side may co-run until it frees.

Origin: user question "is Inverse RL applicable?" (2026-10-10). Answer: not as IRL — we have no reading
trajectories, and one-step max-ent IRL reduces to logistic regression. The useful part of the idea is
**imitating where the expert looks**, which is behavioural cloning of attention, i.e. an auxiliary
attention loss. Two arms come out of it:

| arm | what it is | control |
|---|---|---|
| **`tenkile`** | indri + auxiliary loss pulling each finding query's attention onto a **teacher's** per-label localisation, on the teacher's confident positives only | indri fold 0 (mix labels) |
| **`vontsira`** | fallback if the Gate #0 below says indri already looks where the teacher looks: **two-stage zoom** — stage 1 localises, stage 2 re-reads a crop around it at higher resolution / more slices | indri fold 0 (mix labels) |

Promotion work always runs first (CLAUDE.md, 2026-10-07). Neither arm may push a promotion's submissions
into a later day.

---

## 1. In plain words

- Our best model gives a probability per finding. Some models also say **which slices** made them say so.
- Pick the model that localises best, judged against the **doctor's own slice pointers** in 113 reports.
- Take that teacher's most confident **positive** cases per finding, and train indri with a small extra loss:
  "for this finding, look where the teacher looked".
- It only helps if indri does **not already** look there. That gets checked before any training.
- If indri already agrees, the "where" is still useful in a different way: crop there and look closer
  (`vontsira`).

## 2. What the data offers (measured 2026-10-10, regex over 4,407 training reports)

| trace of "where the doctor looked" | reports | share |
|---|---|---|
| explicit slice pointer ("Serie 6/ Image 11", "se9 im17") | **113** | 2.6 % |
| sub-region named (posterior horn / Hinterhorn / corno posteriore / cuerno posterior / corne post) | 1,221 | 27.7 % |
| side named (`medial` / `lateral`, English-stem regex) | 3,464 | 78.6 % |

Caveats, all unverified:
- The regexes are rough. **Precision has not been measured**; hand-check ~30 hits before relying on the counts.
- `medial|lateral` is an English stem (it also catches German "medial"). It undercounts other languages.
- **`train_series.csv` has no `SeriesNumber`** (columns: Study/SeriesInstanceUID, Fluid_Sensitive,
  Fat_Suppression, Anatomical_Plane). Mapping "Serie 6 / Image 11" to a series and slice needs DICOM headers
  (`SeriesNumber`, `InstanceNumber`). Whether the report's numbering matches those tags is **unknown**.

The 113 pointers are the only ground truth for "where" in the competition data. They validate the teacher;
they are too few to be the training signal themselves.

## 3. Teacher candidates

| model | localisation it exposes | fit as teacher |
|---|---|---|
| **wmil** (`wmil-mlp-cv5`) | per-window logits shaped `(N, windows, T=12)` before `topk_prob_pool` (`src/dualstage/window_mil.py:93`) → per-label, per-slice-triplet, per-patch scores | natural slice-level localiser. **Catch:** eval samples `k_eval=6` triplets per series, so the doctor's slice is often not seen → needs a **dense pass over every triplet** for localisation |
| **markhor** (3D lift, 32³ grid) | voxel-level scores in the knee frame; map back to slices via DICOM geometry | coarse (grid cell ≈ several mm); worth scoring, likely second |
| mangabey / kouprey | 8 **fixed** anatomical ROI crops | not a teacher: its "where" is a hand rule, not learned |

Choose the teacher by **slice-hit rate on the 113**, not by AUC.

## 4. Design decisions (and why)

1. **Fold-matched teacher — mandatory.** Targets for indri fold *k* come from the teacher's **fold-*k*** model
   (trained without fold *k*'s val studies), applied in-sample to fold *k*'s train studies. **Not** the teacher's
   OOF maps: fold *j*'s teacher (*j* ≠ *k*) was trained on fold *k*'s val studies, so distilling its attention
   leaks their labels into student *k*. Same failure as the "cached fold-aware channel" rule (12.92 → 14.10).
2. **Positives only, per label.** "Where is the tear" is undefined on a negative study. Select per label:
   training label positive (mix label ≥ 0.5) **and** teacher probability in that label's top 40 % among those
   positives. The label filter drops confidently-wrong teacher cases. 40 % is a starting point; sweep 20/40/70.
3. **Loss.** Each indri finding query *i* produces an attention distribution over patch tokens. Project the
   teacher's label-*i* window heatmap onto the same tokens (same series, same triplets, same patch grid, or via
   3D position for markhor), softmax-normalise, and add
   `λ · KL(teacher_i ‖ attn_i)` on the selected (study, label) pairs. Val studies never get the aux loss.
   Inference is unchanged, so deploy cost is zero.
4. **Labels.** Train on `cache/labels_v2jev_mean` (standing rule 2026-10-10). Evaluate on v2 + gold only.
5. **Known risk from our own data.** `models/attention-inspect/attn_fold1.json`: the most concentrated slots are
   the least study-specific (SAG_T1, SAG_FLUID_NOFS), and the score is carried by near-uniform slots.
   Localisation supervision may land on slots that do not carry the score. Step 3 measures this directly.
6. **Confidence selects easy cases.** The hard cohort (`cache/hard_cohort_ids.json`) will be under-represented
   in the selected set. Report the selected fraction per cohort; if hard studies are < ~half their share,
   that is expected and the hard-cohort delta is the number to watch.

## 5. Steps

### Step 1 — CPU, header-only, no GPU (can run any time)
- Extract the 113 pointers into `(StudyInstanceUID, finding text, series number, image range, language)`.
  Map finding text → TARGETS label (rules first; flag ambiguous ones, do not guess).
- Read `SeriesNumber` + `InstanceNumber` from DICOM headers for those studies only (`stop_before_pixels`).
  Map pointer → (SeriesInstanceUID, slice index in the cache's slice order).
- **Report:** how many pointers map cleanly, how many are ambiguous, how many series numbers do not exist.
  If < ~60 map cleanly, the validation set is too thin; fall back to sub-region names (§2 row 2) at compartment
  resolution, scored against markhor / indri anchors.
- Output: `cache/report_slice_pointers_v1.csv`. Hand-check 30 rows.

### Step 2 — GPU, small (113 studies), when the card is free
- Dense wmil pass (every triplet of the pointed series) with the **fold model that held that study out**
  (for validation of the teacher, OOF is correct — it is not training anything yet). Same for markhor.
- Metric: **slice-hit rate** = fraction of pointers where the teacher's argmax slice for that label lies within
  ±2 slices of the pointed range. Report against a **random-slice baseline** (≈ 5 / n_slices per series) and
  split by teacher confidence (top 40 % vs rest).
- **Pre-registered read:** teacher credible if hit rate ≥ 2× random **and** confident cases hit more often than
  non-confident ones. Below that, the teacher's "where" is a shortcut and `tenkile` does not start;
  report the numbers and go to `vontsira`'s formulation question instead.
- Viz: per-pointer strip (slice axis, teacher heatmap, doctor's range), most-hit and worst-missed studies named.

### Step 3 — Gate #0: does indri already look there?
- On fold 0 train studies selected by §4.2, measure agreement between indri fold-0 query attention and the
  fold-0 teacher heatmap (KL and top-slice overlap), with a **shuffled control** (teacher map from another
  study with the same series layout).
- High agreement (indri ≈ teacher, far from shuffled) → little to transfer → go to `vontsira`.
- Low agreement, especially on studies indri gets wrong → `tenkile` has headroom.

### Step 4 — `tenkile` fold-0 screen
- indri recipe + `--loc-distill-lambda λ --loc-teacher <run> --loc-topfrac 0.4`, λ ∈ {0.05, 0.2} first.
- Controls: indri f0 (λ = 0), and **shuffled-teacher-target** at the best λ (content vs regularisation,
  same logic as the report-distillation shuffled control).
- Pre-flight `nn-forensics`: aux-loss scale vs BCE at step 0, gradient reaching the query attention and the
  shared blocks, attention-entropy curve per epoch (collapse probe), eval path unchanged.
- Train past the overfit point, validate every epoch, ship the val-optimal checkpoint, `report.html`.
- Ladder (`screen-promotion-ladder`): ≥ +0.004 over indri f0 → folds 0,2 → 5 folds → promotion chain.
  A miss within ~2× the noise floor is inconclusive, not dead.

### Step 5 — `vontsira` (if Step 3 says no headroom, or as a parallel formulation)
- Stage 1 = the chosen teacher's (or indri's own) per-label localisation; stage 2 = a crop around it re-read at
  336–448 px and/or more slices, fused into the finding's logit. Resolution was a measured lever
  (+0.002…+0.009 at 336 px, +0.0021 at 448) when paid globally; this pays it only where the finding is.
- Needs its own design note before code: crop size in mm, per-label vs per-compartment crops, the deploy cost
  (count it in units with the cost model before anything ships).

## 6. Code that will need touching (not yet written)

- `src/dualstage/window_mil.py` — expose pre-pool per-window logits + a dense-triplet eval mode.
- `src/dualstage/queries.py` (`LabelQueries`, line 115) — return per-query attention weights.
- `scripts/train_v2_folds.py` — `--loc-*` flags, fold-matched teacher cache, aux loss, per-epoch attention
  diagnostics in the curve.
- New: `scripts/extract_report_slice_pointers.py` (Step 1), `scripts/score_teacher_localisation.py` (Step 2).
  `src/thread_guard.py` imported first; register long runs with `monitor.py`.

## 7. What would falsify the whole direction

- Step 2: no teacher beats 2× random slice-hit → the models' "where" is not anatomical, so neither arm has a
  credible target.
- Step 4: `tenkile` ≈ its shuffled-target control → the aux loss acts as a regulariser, not as localisation
  information. Next formulation then is `vontsira`, not a λ sweep.
