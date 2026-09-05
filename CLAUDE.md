# CLAUDE.md — RSNA Knee Abnormality Detection 2026 operating rules (auto-loaded every prompt)

Kaggle: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection
Task: per-**study** probability for 12 binary knee findings from multi-series knee MRI (DICOM),
with the original radiology **report text available at train time only**.

---

## 🔥 PURSUE IDEAS — don't kill them
Be **honest** about what the numbers say — never fake a win, always report the real result. But the
default behavior when a direction underperforms is to **find a new angle, a new formulation, a new way
to make it work**, not to close it. One failed variant is not a failed idea; it is information about
which variant to try next. Especially when the mechanism is sound but the implementation was naive:
that means implement it *better*, not abandon it. Report honest numbers **plus the next thing being
tried**, every time.

## 🏗️ ARCHITECTURE & FORMULATION ARE THE LEVER
Never frame a result as "the data is the ceiling" / "the signal isn't there" / "it's irreducible".
**Model architecture and problem formulation are where essentially all the gains come from.** A weak
result *ranks which architecture to try next*; it never proves the task is capped. If you genuinely
believe a limit has been measured, say what would falsify it.

---

## The metric & the data

- **Real metric**: macro-averaged ROC AUC over the 12 labels, on the hidden Kaggle test set
  (~1300 studies; public LB is a subset, final eval a disjoint one; prevalence **not guaranteed
  equal** across train/public/private). Observable only via Kaggle submissions (limited/day).
- **🔴 FULL OOF IS THE STANDARD — user directive, 2026-08-14.** A single-fold holdout is
  **not** an acceptable result for this project, no matter how convenient. Every scored
  experiment runs **all 5 folds** and reports **per-fold scores, the CV mean and spread, and a
  genuine OOF over all 4407 studies**, with predictions saved to disk (`oof.csv`, per-fold
  `preds_val.csv`/`preds_test.csv`, and the val-optimal `best.pt`). Use
  `scripts/train_folds.py`, never the kernel's single-split `main()`, for anything that will
  be compared against anything. Why it matters here specifically: the package's per-fold means
  run 0.8307 (fold 1) to 0.8587 (fold 2), **sd 0.0101 — five times the seed noise**, so a
  one-fold number can be ~±0.03 off the truth.
- **Local proxy**: grouped k-fold CV, k=5, **FROZEN** at `cache/folds_k5_reporthash.csv`.
  Grouping is by **hash of the report text**, not by `StudyInstanceUID`: 131 studies share a
  byte-identical report (template reads) and therefore share one derived target vector, so a
  study-level split would score a model on a target whose source it trained on. Rule:
  `fold = int(md5(report)[:8], 16) % 5` — the kernel's own holdout rule generalised to five
  folds, so **fold 0 is exactly the baseline kernel's holdout** and is directly comparable to
  the `holdout` figures in its manifest. md5 takes no seed, so the split is reproducible from
  the rule alone (no seed to record). Fold sizes 881/834/937/885/870. Per-fold macro AUC,
  judged on ≥3 folds with spread. **This is a proxy, not the final word.**
- **Proxy→true offset: MEASURED 2026-08-14 = +0.052** (public LB 0.894 vs CV 0.8424). The LB
  is *higher* than our CV, and the sign is structural rather than luck: **our CV scores
  agreement with LLM-derived labels, the LB scores agreement with real radiologist
  annotations**, which are a different (and evidently easier to rank) target. Do not read a
  CV number as an LB estimate — add ~0.05, and re-check the offset on every submission, since
  it is a property of the label source and will move if the label set changes.
  The tiny gold-annotation check (mean 0.8254) tracked LB *worse* than the derived-label CV,
  and its per-fold spread is absurd (0.699 to 0.961 on ~11-20 studies) — it stays reported and
  never arbitrates, exactly as the kernel's own commentary argues.
- **Fold variance**: unmeasured yet — establish with the first baseline and record here.
- **Frozen hard cohort**: `cache/hard_cohort_ids.json` — to be frozen as the worst-decile studies by
  per-study mean AUC-contribution/error from the first credible reference run. Every experiment
  reports **overall / hard / typical**.
- **Label structure trap**: only a **small subset** of training studies carry the 12 per-condition
  labels; the rest have only the free-text `Report` (multiple languages). Label derivation from
  reports (rules / multilingual LLM / distillation) is itself a modelling decision — version every
  derived-label set as an artifact in `cache/labels_<version>/` and record which one each run used.
- **Leakage traps specific to this data**:
  - `Report` **does not exist at test time**. It may supervise (pseudo-labels, distillation,
    text-teacher) but must never be an inference input. Any pipeline whose inference path touches
    `Report` is invalid.
  - CV must be grouped by `StudyInstanceUID` at minimum; **check DICOM tags for patient-level
    identifiers** (86 allowlisted tags) — if any patient/site key exists, group by that instead, and
    check for site/scanner fingerprints that could leak identity across folds.
  - Report-derived pseudo-labels for unlabeled studies must be generated **fold-aware** if the
    deriver is itself fitted on labeled studies; a static rule/LLM deriver is split-independent and
    safe.
  - AUC is ranking-based: any global scaling trick that differs between CV and submission (e.g.
    per-batch normalization over the test set) changes the metric — score locally exactly as
    submitted.
- **What the local sample is NOT**: `test.csv`/`test_series/` here are **3 example studies only**,
  replaced at scoring time. Never score on them, never infer distribution from them; they exist only
  to validate the inference contract (I/O schema, DICOM decoding paths).
- **DICOM notes**: mixed transfer syntaxes (uncompressed ExplicitVR, JPEG Lossless, JPEG2000,
  ImplicitVR) — decoder stack must handle all four; intensities/orientations/resolutions vary;
  series median 30 slices, tail to a few hundred. Per-series metadata: `Fluid_Sensitive`,
  `Fat_Suppression`, `Anatomical_Plane` (available for test too via `test_series.csv`).

## ⚠️ After EVERY scored experiment (no exceptions)

1. **`LEADERBOARD.md`** — metric + cohorts + one-line note.
2. **`EXPERIMENTS.md`** — config, seed, dataset/code/label-set version, what and why, result
   including negatives.
3. **Register in the eval explorer** (`models/<run>/` contract below) so per-study, per-label
   predictions are inspectable.
4. **Train metric alongside the held-out metric** — every run, including dev probes.
5. **Report the hard cohort.** A change that improves the average but not the tail is cosmetic.
6. Update durable memory if a lesson emerged.

## 🔬 NN work — no verdict until PROVEN TRAINED
The first run of a substantive NN change is a plumbing test, never a verdict. Before any negative
conclusion, run and report the `nn-forensics` checks (loss-scale audit, gradient flow into shared
parameters, weight sweep, collapse/input-sensitivity probes, batching effects, component overfit
test, optimizer/EMA/schedule interaction, eval-path verification) and say which check cleared it.
"One variant → aggregate metric → kill" is banned.

## 🔑 Train long, validate every epoch, select the checkpoint
Train well past the overfit point; compute validation macro-AUC **every epoch**; ship the
val-optimal checkpoint; report best-epoch, best-val, last-epoch val, and the curve shape. Val still
falling at the end ⇒ horizon too short. Applies to finetunes and phase-2 heads too.

## 📊 Every NN run emits `report.html`
Per the `vizu` skill's run-report spec, JSONL logged incrementally so crashed runs still report.
A run without its report is not analyzable and not done.

## Run directory contract (explorer discovers by scanning — never a hand list)
```
models/<run_name>/
  config.json            # everything needed to rerun by path
  scores.json            # {train, cv_overall, cv_per_fold, cv_per_label, hard, typical}
  preds_val.csv          # StudyInstanceUID, fold, + 12 pred cols + 12 truth cols (held-out)
  preds_train.csv        # same schema, in-sample
  report.html            # NN runs
```

## Deployment envelope — MEASURED 2026-08-14 (submissions 55513030 / 55513035)

Kaggle **code competition**: the notebook is rerun against the hidden test (~1300 studies),
offline. Everything below was measured on a real submission run, not assumed.

- **Mount layout is `/kaggle/input/datasets/<owner>/<slug>/`**, not `/kaggle/input/<slug>/`.
  **Never hardcode a mount path.** Discover: rglob for the package, walk for `manifest.json`.
  Cost two failed pushes to learn.
- **`kaggle datasets create` skips bare subdirectories** — ship a zip; Kaggle re-extracts it
  into a folder *named after the archive*, adding one more level.
- **Pin `"machine_shape": "NvidiaTeslaT4"`.** Unpinned, Kaggle may assign a P100 (sm_60) that
  current torch has no kernels for → `no kernel image is available for execution on the device`.
- **A kernel's slug comes from its title**, not the metadata `id`; if they differ, `push`
  updates a different kernel than `status` reports on. Make the title slugify to the id.
- **Measured GPU constants (T4)**: **23 s to ready a member** (build + load + fingerprint),
  **83 ms per study-window**. Project as `n_members × 23 s + 0.083 × n_studies × n_windows ×
  n_members`. At 1300 studies: 5 members ≈ 1.5 h, 25 members ≈ 7.7 h at 10 TTA windows.
- **Runtime limit CONFIRMED = 32400 s (9 h)** from the rules page, 2026-08-17. `TIME_BUDGET`
  is set to 8 h in the notebooks, i.e. conservative and safe.
- When timing to fit a budget, **price the fixed per-member cost separately from the
  per-window cost**. Dividing total member time by window count inflates the estimate and
  silently throws away TTA (it cost us a 116-minutes-for-3-studies estimate).
- All weights ship as a Kaggle dataset; kit + generators in `outputs/kaggle_submission/`
  (`scripts/make_submission_kit.py`, `scripts/package_our_weights.py`).

## ⚡ Efficiency track — check it ON REQUEST, not by default

There is a second leaderboard: the **Efficiency Prize**. It is a side objective — it must never
change what the main-metric work does, and it is not something to optimise for unprompted.

**When the user asks to check efficiency**, pull the live standings and say where we are:

```bash
cd /tmp && uv run --project <repo> kaggle kernels output \
  ryanholbrook/rsna-knee-abnormalities-efficiency-lb -p .   # -> full_leaderboard.csv
grep -n -i "dragoshh1984" full_leaderboard.csv
```

Source notebook: https://www.kaggle.com/code/ryanholbrook/rsna-knee-abnormalities-efficiency-lb
It only renders the top 100; **the full standings are in its output `full_leaderboard.csv`**, so
pull the output rather than reading the rendered page.

**The rules page is JS-rendered** — a plain fetch returns only the page title. It renders through
`https://r.jina.ai/<url>`; that is the route that works.

### The formula — CONFIRMED verbatim from the rules page, 2026-08-17

```
Efficiency = AUC / (Benchmark − maxAUC)  +  RuntimeSeconds / 32400      # MINIMISE
```
- `AUC` — the submission's main-metric score. `Benchmark` — the score of `sample_submission.csv`
  (that file is constant 0.5, so its macro AUC is 0.5 by construction — *inferred*, not stated).
- `maxAUC` — best private-LB AUC across all submissions; unknown until the competition closes.
- The denominator is **negative** (≈ 0.5 − 0.95), so the accuracy term is negative and gets more
  negative as AUC rises. That is what makes "minimise" coherent — do not read it as a ratio.
- **`RuntimeSeconds` is the FULL notebook wall-clock** — host-confirmed (discussion 733475,
  `ryanholbrook`): "the time from when execution of the submitted notebook begins to the time
  when execution ends… installing packages, loading models, and reading DICOMs" all count.
  Training done outside the notebook (weights shipped as a dataset) does not.
- **MaxRuntime = 32400 s = 9 h.** This retires the "runtime limit UNVERIFIED" note below: the real
  cap is 9 h, so our `TIME_BUDGET = 8 h` is conservative and safe.
- Ranked **on the private test data**. The daily notebook is public-test and shows rank only.
- Prizes: 1st $7,000 / 2nd $6,000 / 3rd $5,000. **No separate efficiency submission** — it uses the
  same two finals you select, and it must beat the `sample_submission.csv` benchmark.

**Trade rate** (derived, assuming maxAUC ≈ 0.95): one AUC unit is worth
`32400 / (maxAUC − Benchmark)` ≈ 72,000 s, i.e. **+0.001 AUC buys ~72 s of runtime.**
Concretely: the 5-member v2dino path (~29 min at 1.33 s/study) versus a 25-member blend (~7.7 h)
costs ~7.2 h extra, which would need **+0.36 AUC** to justify. The efficiency track therefore
overwhelmingly favours the cheap path — and v2dino is currently both the cheapest *and* the best
on the LB.

**Measured 2026-08-17** — `full_leaderboard.csv` has columns
`EfficiencyRank, TeamName, PublicScore, DateSubmitted`, 1506 teams. We sit at
**rank 108, PublicScore 0.894, dated Fri Aug 14** — i.e. it is keyed to the *first* submission
(`55513030`), not the newest, so **the table lags our latest submissions** and a fresh check is
needed after anything new scores.

**Rank is not score order** — rank 1 scores 0.936 while rank 2 scores 0.943 — so runtime is
carrying real weight in the ranking. Do not report an efficiency position as if it followed
from accuracy alone.

Reporting rule when asked: give **our rank, our PublicScore, the date the entry is keyed to,
and whether that date is stale relative to our latest submission**. If the exact formula and its
constants have not been confirmed from the rules page, say so rather than reciting the
general-form Kaggle efficiency formula as if it were this competition's.

Practical consequence for submissions we already build: runtime is a resource with a second
payoff, so record the measured notebook wall-clock for every submission alongside its LB score.
The v2dino path is cheap by construction (no TTA, `k_eval=6`, fp32, one pass) — 1.33 s/study for
five members — whereas the 25-member 5-system blend is far more expensive for what is, on the
LB, a *worse* result. That trade now matters twice.

## Working rules
- **Never commit. Never submit to Kaggle. The user decides both.**
- Don't block waiting on the user for more than a few minutes: when presented options and no reply
  comes, take a plan that covers **all** presented directions and execute; report per direction.
- Keep both compute lanes busy (CPU-bound ∥ GPU-bound) — DICOM decode/preprocess caching is the CPU
  lane, training the GPU lane. Never leave one idle waiting on the other. Assume the box may be busy
  with the user's own jobs — check `nvidia-smi`/`monitor.py` before launching heavy work.
- Import `src/thread_guard.py` **first** in every entry script; never hard-code `n_jobs=-1`.
- Register every new long-running entrypoint with `monitor.py`.
- **Verify kills before relaunch** — `pkill` exit non-zero means nothing died; confirm with `ps`.
- Cache aggressively (`cache/`): decoded/resampled volumes, derived label sets, fold arrays. Never
  rebuild a full leaderboard/feature set to add one row.
- **Visualize before killing**: per-study deltas vs the base with most-helped / worst-hurt studies
  named, *then* discuss the verdict.
- Lint + tests before declaring done.

## Current best  (updated 2026-08-18)

### Submissions — LB is the truth, OOF mis-ranks across families
| ref | submission | local | public LB | runtime |
|---|---|---|---|---|
| **55576730** | **base ×5 + TTA** (k_eval=10 ⊕ 5% shift) | CV 0.8561 | **0.923** 🥇 | ~4.7 h |
| 55571657 | base ×5 | CV 0.8534 | 0.921 | – |
| 55571658 | DINOv2 blend small+base, 10 members | OOF **0.8613** | 0.921 | – |
| 55561942 | small ×5 | OOF 0.8486 | 0.915 | – |
| 55561969 | 5-system blend, 25 members | OOF 0.8584 | 0.903 | ~7.7 h |
| 55572058 | **small ×1, fold 4** | 0.8502 | 0.899 | **~36 min** |
| 55647621 | **RADIOv4-H ×1, fold 1** (check) | 0.8446 | **0.901** | ~1.9 h |
| 55543624 | 4-system blend, 20 members | OOF 0.8530 | 0.895 | – |

**Two final slots serve BOTH prize tracks.** Current pair: accuracy = `base ×5 + TTA` (0.923);
efficiency = `small ×1` (0.899, local efficiency score −1.9307).

### 🔴 The three governing facts
1. **Never rank across architecture families on OOF.** Measured twice: DINOv2 offset
   **+0.066/+0.068**, baseline family **+0.042**. The 5-system blend had the *best* OOF and the
   *second-worst* LB. Rule that held to 0.002: `LB ≈ OOF + Σ wᵢ·offsetᵢ`. **Ensemble only within
   the DINOv2 family** until another family's offset is measured.
2. **Model-diversity averaging does not transfer; variance reduction does.** Three blends gained
   locally and delivered ≤0 on LB (+0.0054→−0.012, +0.0081→0.000, +0.0109→+0.001). TTA gained
   +0.0027 locally → **+0.002** LB, near 1:1. Ask which mechanism a new idea is.
3. **Fold 1 reads ~40% hot** (gave TTA +0.0057 vs a 5-fold mean +0.0041). Discount fold-1 numbers.

### Best single systems
- **`v2-dinobase-frozen6`** — DINOv2-**base**, last 6/12 trainable @ lr 8e-6. **CV 0.8534 ± 0.0102**,
  OOF 0.8532, hard 0.6695. Best single system on OOF. 7.5 h for 5 folds.
- **`v2-dino-frozen6`** — DINOv2-small, same recipe. **CV 0.8490 ± 0.0095**, OOF 0.8486,
  hard 0.6523, **LB 0.915**. 2.75 h for 5 folds. 3-slice triplets through the **unmodified** patch
  embed, gated attention pooling over triplets, slot embedding + metadata MLP. Δ +0.0066 vs V0, 5/5.
- **`cv5-12sl-60ep` (V0)** — the old baseline-family reference: CV 0.8424 ± 0.0093, OOF 0.8421,
  hard 0.6335, LB 0.894. Still the control every baseline-family arm is measured against.

### Standing rules & measured levers
- **OOF pooling**: rank-normalise per fold *before* pooling (0.8421 vs 0.8378 raw) — fold models
  have different score scales and AUC reads order.
- Hard cohort frozen: `cache/hard_cohort_ids.json` (441 studies).
- **Attention localises where it matters, collapses where it does not**
  (`models/attention-inspect/attn_fold1.json`). Aggregate reads STUDY-SPECIFIC (0.840 of the
  deviation from uniform, mean max 0.520 vs 0.167) — but the **per-slot breakdown overturns the
  headline**: the 84% is carried by the near-uniform slots. The two most *concentrated* slots are
  the least study-specific (SAG_FLUID_NOFS w=0.767 / 29%, SAG_T1 w=0.736 / 33%) — a fixed
  "take the last triplet" habit — and they are the slots that matter least (dropping SAG_T1 costs
  −0.0011). AX_FLUID_FS is 92% study-specific and costs **−0.0266** to drop.
  ⇒ localization supervision has **no target on the slots that carry the score**; crop-to-joint is
  not justified *as localization*. Framing (capacity spent on shaft) is a separate hypothesis.
- **Report-text distillation is real signal**: aux `λ·(1 − cos(text_proj(pooled), emb_nolang))`,
  base fold 1 +0.0070 @ λ=0.05, and the **shuffled-report control sits BELOW no-distillation**
  (−0.0042), so it is content, not regularisation. Always use `emb_nolang.npy` — images predict
  report *language* at 0.854 acc, and the raw embedding lets the encoder cheat via site/scanner.
- **Known levers** (baseline family): slices 3→12 ≈ +0.021…+0.028; 12→18 only +0.0013 (saturated);
  band 0.20–0.80 → 0.05–0.95 is **−0.0134, 0/5 folds** (rejected); resolution 224→336 ≈ +0.002…+0.009;
  448 px +0.0021; epochs 10→60 +0.0139 (+0.0347 on the hard cohort); slot dropout p=0.15 +0.0026.
- Baseline code in `src/rsna_baseline/` — reproduction proven end to end (20/20 member fingerprints;
  `member-44128e3ff3-repro` to −0.0014 vs a ~0.002 seed floor). Ensembling ≈ +0.0085 over one member.

## Viewers
- Eval explorer: http://localhost:8871/eval_dashboard/ · Run reports: `models/<run>/report.html` ·
  Monitor: `uv run python monitor.py`
- Auto-started by the `SessionStart` hook in `.claude/settings.json`
  (`scripts/start_servers.sh`, idempotent).

## Data
- `data/` → symlink to `/kaggle/input/competitions/rsna-knee-abnormality-detection/` (247 GB).
- Full docs: `docs/competition_overview.md`, `docs/dataset_description.md`.
