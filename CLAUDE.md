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
- **COST MODEL — multiply it out BEFORE every push (learned the expensive way, 2026-09-18).**
  `cost_hours = n_members x sum(k for each TTA view) x 0.059`, where **1 unit = one member forwarding one
  triplet**, calibrated on wmil x5 + TTA (5 x 16 = 80 units in 4.7 h). A view list `[(10,none),(6,shift)]` is
  **16 triplets, not 2 views** — count triplets. Submission 56341143 flipped `tta=True` on a 10-member blend,
  which is a **2.67x** cost change (60 -> 160 units, 3.5 h -> 9.4 h), overran the cap and returned an **empty
  score**, spending a daily slot for nothing. `kaggle_v2.predict_systems(tta_by_system={...})` spends the budget
  unevenly across a blend's halves and logs each system's units and projected hours before running.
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
grep -n -i -E "kakapo|dragoshh1984" full_leaderboard.csv   # team renamed to Kakapo 2026-09-11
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

**Re-measured 2026-09-11 01:47** — kernel last ran 2026-09-10 22:32 and the table grew 3,339 → 3,396 teams, so the data DID refresh — yet we sit at **rank 824, PublicScore 0.921, keyed to Mon Aug 17 05:43:20 = 55571657** (v2dinobase ×5), not to 56129528 (0.942) or 56129452 (0.938), which had scored well before that refresh. So the lag explanation is ruled out. Two readings remain, and the CLI cannot separate them (it exposes neither the final-selection flag nor hidden-run runtimes): (a) the table uses the team's **selected** final submissions; (b) it uses the team's best *efficiency* over all submissions, and the window-MIL runs were slow enough on the hidden test to lose on it (0.938 vs 0.921 buys only ~20 min at maxAUC≈0.954). Check on My Submissions: which two are ticked, and each run's runtime.

**Re-checked 2026-09-11 15:15 after the team rename to `Kakapo`** — efficiency kernel still on its 2026-09-10 22:32 run, so the table predates the rename: no `Kakapo` row; still `dragoshh1984` rank 824 / 3,396, 0.921, keyed Aug 17 (55571657). Main public LB (downloaded 2026-09-11 12:12 UTC) already shows **Kakapo, rank 102 / 3,515, 0.942, 20 submissions**.

**Re-checked 2026-09-13 00:01** — table 3,448 teams, newest `DateSubmitted` in it **2026-09-10 21:31**, so nothing from Sep 11–12 is in yet (still listed as `dragoshh1984`). We sit at **rank 654, PublicScore 0.938, keyed to Wed Sep 9 18:55:36 = 56129452** (window-MIL ×5, no TTA) — up from 824. It is keyed to the no-TTA run although 56129528 (0.942, +TTA, 7 minutes later) and 56149885 (kNN, Sep 10 18:36) were both inside the snapshot: that favours reading **(b)** above (best efficiency over all submissions — TTA and kNN add runtime) over (a). Stale relative to our newest efficiency candidates 56177732 (full-data ×1, 0.935) and 56174562 (fold-0 ×1, 0.918). Neighbours at 651–657 score 0.82–0.89: runtime is weighing heavily on our position. 374 teams have PublicScore ≥ 0.938.

**Re-checked 2026-09-13 05:45** — kernel last ran 2026-09-12 22:28; 3,522 teams; newest `DateSubmitted` **2026-09-11 21:38**. The rename has landed (**`Kakapo`**) but we still sit on the same entry: **rank 658, 0.938, keyed Sep 9 18:55 = 56129452** (the 4-place drop is table growth, +74 teams). Our Sep 11 daytime runs are now inside the window (56158545 label-noise +TTA 0.938, 56167458 Qwen-mix no-TTA 0.937) and were not picked either — still consistent with reading (b), best efficiency. The single-model efficiency candidates 56174562 (Sep 12 00:05) and 56177732 (Sep 12 03:36) are **still after the snapshot**, so the table has not yet seen them. Rank 1 is now 0.955 (Scott Willis, Sep 11).

**Re-checked 2026-10-05** — kernel last ran 2026-10-04 21:59; 4,992 teams; newest `DateSubmitted` **2026-10-03 21:15**. **Kakapo rank 873, 0.943, keyed Sep 23 07:54 = 56487422** (zorse ×5 solo, no TTA, ~1.8 h projected) — NOT the two 0.947 blends submitted 10–30 min later (56487649 ~6.5 h, 56488108 ~5.3 h). Third time the cheaper entry was picked over a higher-scoring one: strong support for reading (b). Percentile roughly flat (658/3,522 = 18.7% → 873/4,992 = 17.5%). Stale only vs 56812385 (mangabey 0.919, Oct 4), which is unlikely to displace it. 962 teams have PublicScore ≥ 0.943; rank 1 is 0.959.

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
- **PROMOTION IS ALWAYS PRIORITY — it is time-dependent.** User rule, 2026-10-07. We get **5 Kaggle submissions per day** and
  want to fill as many as possible **in time** before the deadline. So: the 5-fold training of a promoted arm, its merge and
  its submissions always run BEFORE new fold-0 screens and probes; a new screen may never push a promotion's submissions into
  a later day. Every promotion submits **x5 SOLO -> TTA -> ensemble** (user-approved standing authorisation, chain
  `outputs/smoke_runs/promotion_submit_chain.sh`), gated on each kernel's Kaggle log. When planning a queue, check which day's
  submission slots each promotion lands in and order the queue to use today's slots first.
- **BUILD THE ENHANCED INDRI — user rule, 2026-10-12.** `INDRI_PLUS.md` is the decision record: every arm that could feed indri gets a
  row (verdict + whether it is in the successor recipe), updated after every scored arm. Successor versions are queued with an
  auto-gate to 5 folds (korimako = v1). Nothing may live only in a log.
- **"Perf gain" means LOCAL, honest 5-fold CV/OOF — unless the user explicitly says LB.** User rule,
  2026-09-10. When asked "is this a gain / did it improve / better or not", answer on the frozen
  report-hash 5-fold CV (per-fold, CV mean ± sd, OOF, hard/typical) against the right local
  control. Mention LB only when the question names the LB, or as a clearly separated second line.
- **TRAIN ON THE MIX — user rule, 2026-10-10.** Every new training run uses `--train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv` (per-cell mean of v2 and the riadmohamed42 JEV hybrid) unless the user says otherwise; controls for new arms are mix-trained too. Evaluation is unchanged (next rule). Evidence: every mix-trained submission beat its v2 twin on the LB by +0.001..+0.002.
- **Evaluate and report on the PUBLISHED labels only** (`report_labels_v2` + gold). User rule, 2026-09-12: the Qwen-mix
  label set is bad — do not score against it, do not train toward it, and do not mention it in reports.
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
| **MATUKU-TRI-MIX** (57408504) | **LORIS-TRI-K16-MIX with loris -> matuku: matuku x5 ONE k16 view (0.50) + potto x5 (0.30) + galago x5 (0.20)**, batch 2, 220 units T4x2 | matuku-cv5 OOF k16 0.8837 (loris 0.8807) | **0.952** — **= LORIS-TRI-K16-MIX (0.952)**, bottom of the pre-registered 0.952-0.956 (point 0.9535). matuku's +0.0030 k16 OOF over loris does not move the blend at LB resolution: the 0.952 plateau holds (MIXW442/MIXW631 also 0.952) | 220 units T4x2 |
| **MATUKU-X5-K16** (57405550) | **matuku x5 solo** = loris + slice jitter ±3 + grouped series adapters (factor-LoRA r8), mix labels, ONE k16 view, batch 2, 160 units | 5-fold OOF k6 0.8820 / **k16 0.8837** / k22 0.8839 (loris-cv5 0.8777 / 0.8807 / 0.8811; +0.0043 k6 5/5 folds, +0.0030 k16 4/5); hard k16 0.7314 | **0.950** — **best single-system LB**, +0.001 over LORIS-K16 (0.949); bottom edge of the pre-registered 0.950-0.954 (point 0.952). **Offset vs k16 OOF +0.0663** vs loris +0.0683: the adapters/jitter lowered the offset by 0.002 at x5 (single-fold: −0.0016), absorbing two thirds of the +0.0030 local gain — the same lockstep as dorcopsis/huemul on DINOv2 | 160 units T4x2 |
| **SUNBITTERN-F0-MIX** (57369047) | **sunbittern fold-0 member only** = CoAtNet all-in-one (window-MIL + anchored queries + ROI-grid + factor-LoRA), mix labels, k6 | fold-0 holdout k6 0.8757 / k16 0.8766 (loris f0 0.8767 / 0.8800) | **0.942** — +0.001 over [LORIS-F0-MIX] 0.941 (inconclusive band 0.941-0.943). Offset +0.0663 vs loris +0.0643: small extra offset on CoAtNet (DINOv2 takahe got +0.007). Not promoted (bar 0.944); matuku is the CoAtNet promotion | ~12 units |
| **TAKAHE-F0-K16** (57367576) | **takahe fold-0 member only** = DINOv2-B all-in-one (window-MIL + anchored 3D queries + ROI-grid + ViT-Adapter, regularised: adapter lr 1e-5, jitter, mirror), mix labels, ONE k16 view, batch 2 | fold-0 holdout k6 0.8779 / k16 0.8793 (indri f0 k16 0.8833, −0.0040) | **0.942** — **+0.003 over [INDRI-F0-K16] 0.939 despite the −0.004 local deficit**; −0.001 vs ruru f0 0.943. **Single-fold offset +0.0627 vs indri +0.0557**: the all-in-one head carries a larger offset, local CV under-ranks it. At the pre-registered "supported" bar | 16 units |
| **MATUKU-F0-MIX** (57367400) | **matuku fold-0 member only** = loris + slice jitter ±3 + grouped series adapters (factor-LoRA r8), mix labels, k6, 1 member | fold-0 holdout k6 0.8813 / k16 0.8835 (loris f0 0.8767 / 0.8800); fold 3 +0.0037 k6 / +0.0024 k16 vs loris-f3 | **0.944** — **+0.003 over [LORIS-F0-MIX] 0.941**, on the pre-registered point (0.941-0.946); single-fold offset +0.0627 (loris +0.0643). Transfers -> **matuku promoted to x5** | ~12 units |
| **RURU-TRI-MIX** (57348103) | **LORIS-TRI-K16-MIX with loris -> ruru: ruru x5 ONE k16 view (0.50) + potto x5 (0.30) + galago x5 (0.20)**, batch 2, 140 units T4x2 | — | **0.951** — on the pre-registered point (0.950-0.952); −0.001 vs the loris version (0.952). The CoAtNet member is worth ~+0.001 in the 0.50 slot; 0.951 at 140 vs 220 units | 140 units T4x2 |
| **TSESSEBE-F0** (Oct 18) | **TSESSEBE-F0: gelada recipe (zorse f0) trained on labels_dsimg_v1** = Dawid-Skene posterior over v2 + JEV + image-OOF raters, 1 member, k6, 6 units — label-trust test | fold-0 holdout 0.8873 @ep45 (k16 0.8886) vs gelada 0.8796 @ep16 (k16 0.8826) | **0.938** — **−0.002 vs [GELADA-F0-MIX] 0.940**, below the pre-registered 0.940-0.947 -> does not transfer as formulated. **Single-fold offset +0.0507** vs gelada +0.0604: the local gain was more than eaten by a lower offset (like mix3). Confound: ep45 vs ep16 checkpoint | ~20 min |
| MIXW442 (57325736) / MIXW433 (57326026) | reweights of LORIS-TRI-K16-MIX: loris .40 / potto .40 / galago .20 and .40 / .30 / .30, 220 units | blend OOF 0.8862 / 0.8860 (base 0.8868) | **0.952 / 0.951** — W442 ties the best; W433 (more galago) −0.001. Plateau at LB resolution; MIXW631 (.60/.30/.10) also 0.952 | 220 units T4x2 |
| **LORIS-TRI-K16-MIX** (57289316) | **W532 with BOTH window-MIL partners mix-retrained: loris x5 k16 (0.50) + potto x5 (0.30) + galago x5 (0.20)**, rank_scope=all, 220 units T4x2 | blend OOF 0.8868 (= W532 blend OOF 0.8868) | **0.952** 🥇 **NEW BEST** — +0.001 over W532 / W622 / W532-GAL (0.951), top of the pre-registered 0.951 (offset-rule ~0.952 after potto solo). Zero local blend gain: the +0.001 came entirely through the members' offsets (potto +0.0748 vs phascogale +0.0711, galago +0.0791 vs wmil +0.0763) — the mix labels transfer through the offset, as in every mix-retrain step | 220 units T4x2 |
| **POTTO-X5** (57288693) | **potto x5 solo = phascogale recipe (window-MIL + subset distillation + EMA) retrained on the v2/JEV mix labels**, k6 single view, 30 units | CV 0.8715 ± 0.0089, OOF 0.8712 (phascogale-cv5 0.8699; +0.0013, 4/5 folds) | **0.946** — **above the pre-registered 0.942-0.943; +0.005 over its v2 twin phascogale x5 solo (0.941)**, the largest mix-retrain step yet (galago +0.004). **Offset +0.0748** vs phascogale +0.0711: like galago (+0.0791 vs +0.0763), the mix labels RAISE the window-MIL family offset. Offset measured -> eligible for blend weight | 30 units |
| LORIS-TRI-K16-W532-GAL | **W532 with wmil -> galago (wmil recipe on mix, solo 0.942): loris (0.50) + phascogale (0.30) + galago (0.20)**, 220 units | — | **0.951** — **= W532 (0.951)**, bottom of the pre-registered 0.951-0.952. galago's +0.004 solo step does not show at 0.20 weight (expected ~+0.001, below LB resolution). Three distinct systems now at 0.951 (W532, W622, W532-GAL) | 220 units T4x2 |
| LORIS-TRI-K16-W622 | **LORIS-TRI-K16 reweighted further toward loris: loris (0.60) + phascogale (0.25) + wmil (0.15)**, same weights/views, 220 units | — | **0.951** — **= W532 (0.951)**: plateau. Loris weight .35/.40/.50/.60 -> 0.949/0.950/0.951/0.951; the gain saturates at ~0.50 at LB resolution | 220 units T4x2 |
| **GALAGO-X5** | **GALAGO-X5: galago x5 = window-MIL (wmil-mlp recipe) retrained on the v2/JEV mix labels**, k6 single view, 30 units — mix twin of wmil x5 (56129452, 0.938) | CV 0.8632 ± 0.0079, OOF 0.8629 (wmil-mlp-cv5 OOF 0.8617; +0.0012, 4/5 folds) | **0.942** — top of the pre-registered 0.937-0.942 (point 0.939-0.940); **+0.004 over its v2 twin** (0.938), the largest mix-retrain step yet (indri/huemul +0.001, gelada/zorse-f0 +0.002). **Offset +0.0791** vs wmil +0.0763: the mix labels raised window-MIL's offset. Offset now measured -> eligible to replace wmil in the TRI | 30 units |
| **LORIS-TRI-K16-W532** | **LORIS-TRI-K16 reweighted toward loris: loris x5 k16 (0.50) + phascogale x5 (0.30) + wmil x5 (0.20)**, rank_scope=all, 220 units T4x2 — same weights/views as LORIS-TRI-K16, only blend weights changed (pair with W3525) | static 0.50/0.30/0.20 = +0.0008 OOF vs 0.40/0.30/0.30 (gate analysis, docs/gate_signal_2026-10-15.md) | **0.951** 🥇 **NEW BEST** — +0.001 over LORIS-TRI-K16 (0.950), top of the pre-registered 0.949-0.951. Moving 0.10 weight from window-MIL to the CoAtNet member helped, the direction the LOCAL gate analysis favoured (the offset rule had predicted the opposite: wmil offset +0.0763 > loris ~+0.068). W3525 (toward wmil) pending | 220 units T4x2 |
| LORIS-TRI-K16-W3525 | **LORIS-TRI-K16 reweighted toward window-MIL: loris (0.35) + phascogale (0.25) + wmil (0.40)**, same weights/views, 220 units — the other half of the W532 pair | — | **0.949** — **−0.001 vs LORIS-TRI-K16 (0.950), −0.002 vs W532 (0.951)**. Direction confirmed at LB resolution: weight toward loris helps, toward wmil hurts (the offset rule's prediction was wrong here) | 220 units T4x2 |
| **SADDLEBACK-F0-MIX** | **SADDLEBACK-F0-MIX: saddleback fold-0 member ONLY** = loris recipe with the CoAtNet encoder swapped for **DINOv3 ConvNeXt-B @384** (convnext_base.dinov3_lvd1689m), mix labels, EMA, ONE k16 view, batch 2 — first LB read of the ConvNeXt family | fold-0 holdout k6 0.8757 / **k16 0.8776** / k22 0.8781 (loris f0 0.8767 / 0.8800 / 0.8802) | **0.942** — inside the pre-registered 0.938-0.944 (point 0.941); +0.001 over LORIS-F0-MIX (0.941, read at k6). **Single-fold offset vs k16 holdout +0.0644, vs k6 +0.0663** (loris f0 +0.0643 vs k6; indri f0 k16 +0.0557; ruru f0 k16 +0.0565): the **ConvNeXt family transfers like CoAtNet (~+0.064), ~+0.008 more than DINOv2 per local point** — local CV under-ranks it the same way. Offset now measured -> eligible for blend weight / x5 | 1 member, 16 units T4 |
| **RURU-X5-TTA** | **RURU-X5-TTA: ruru x5, k-only TTA views [(16),(10)]**, batch 2, 130 units — promotion TTA slot | same weights as RURU-X5-K16 | **0.946** — **below the pre-registered 0.949-0.951 and −0.002 vs the single k16 view (0.948)**. Averaging a k10 view into the k16 view LOWERS the score: the k-only TTA that was +0.001 at k6/k10 hurts once the base view is k16. Rule: at k16 ship ONE k16 view; do not mix in lower-k views | 130 units T4x2 |
| **RURU-FULL-K16** | **RURU-FULL-K16: ruru full-data x1** (all 4407 studies, uniform average of EMA weights epochs 19-27), ONE k16 view, batch 2, **16 units** — efficiency candidate | no held-out score (in-sample 0.9282) | **0.947** — inside the pre-registered 0.946-0.949; **one model at 1/5 the inference cost scores −0.001 vs ruru x5 (0.948) and = indri x5 k16 (0.947)**. Same pattern as wmil-full (0.935 vs x5 0.938) and bharal-full (0.937 vs 0.939), but closer. **Best single-model LB ever; strongest efficiency-slot candidate** | 16 units (~1 h projected) |
| **RURU-TRI-K16** | **RURU-TRI-K16: ruru x5 at ONE k16 view (0.40) + phascogale x5 (0.30) + wmil x5 (0.30)**, batch 2, 140 units — promotion ensemble slot | ruru-cv5 OOF k16 0.8845 (blend OOF not computed) | **0.949** — bottom of the pre-registered 0.949-0.951; **= INDRI-TRI-K16 (0.949)**: swapping indri -> ruru in the 0.40 slot did not move the blend at LB resolution, exactly like the ruru solo's +0.001 over indri. **Fifth distinct system at 0.949** (LORIS-TRI, LORIS-K16, INDRI-TRI-K16, LOIND-K16, RURU-TRI-K16) | 140 units T4x2 |
| **RURU-X5-K16** | **RURU-X5-K16: ruru x5 (all folds) = indri + ViT-Adapter, ONE k16 view, batch 2**, 80 units — promotion slot 1 | 5-fold OOF(rank) k6 0.8820 (= indri x5 0.8820), **k16 0.8845**, k22 0.8846; hard 0.7255 | **0.948** — **below the pre-registered 0.949-0.951**; = RURU-X3-K16 (0.948, 3 folds) and +0.001 over INDRI-K16 x5 (0.947). Offset vs its k16 OOF **+0.0635**, vs k6 OOF +0.0660 (indri k16 LB vs k6 OOF +0.0650). Folds 3-4 added nothing at LB resolution; ruru solo ties the 0.949 blends minus 0.001 | 80 units T4x2 |
| **LORIS-TRI-K16** | **LORIS-TRI-K16: loris x5 at ONE k16 view (0.40) + phascogale x5 (0.30) + wmil x5 (0.30)**, rank_scope=all, 220 units T4x2 — Oct 14 slot 5 (user: 'promote one last submission for today') | blend OOF not re-measured at k16 (LORIS-TRI k6 blend OOF 0.8848) | **0.950** 🥇 **NEW BEST — first entry above 0.949**; inside the pre-registered 0.949-0.951. +0.001 over LORIS-TRI (k6 loris, 0.949): the same +0.001 k16-inside-TRI step indri took (INDRI-TRI 0.948 -> INDRI-TRI-K16 0.949). Implied offset vs the k6 blend OOF +0.0652 (not like-for-like). Ran inside the 9 h cap at 220 units | 220 units T4x2 |
| **LOIND-K16** | **LOIND-K16: loris x5 at ONE k16 view (0.5) + indri x5 at ONE k10 view (0.5)**, rank-mean, rank_scope=all, 210 units T4x2 | members: loris k16 OOF 0.8807, indri k6 OOF 0.8820 (k10 OOF not measured) | **0.949** — **= LORIS-K16 alone (0.949)**, the bottom edge of the pre-registered 0.949-0.952. Blending our two strongest single systems (near-equal LB, similar offsets) did not move the LB at its resolution: the same 0.949 as LORIS-TRI, LORIS-K16 and INDRI-TRI-K16. Four different systems now sit at 0.949 | 210 units T4x2 |
| **INDRI-TRI-K16** | **INDRI-TRI-K16: indri x5 at ONE k16 view (0.40) + phascogale x5 (0.30) + wmil x5 (0.30)**, batch 2, rank_scope=all, 140 units | blend OOF not re-measured at k16 (INDRI-TRI k6 blend OOF 0.8864) | **0.949** 🥇 **ties the best LB** (LORIS-TRI, LORIS-K16) — **+0.001 over INDRI-TRI k6 (0.948)**, inside the pre-registered 0.948-0.950. The same +0.001..0.002 k16 step indri and loris took solo also lands inside the 3-way blend. Implied offset vs the k6 blend OOF +0.0626 (not like-for-like) | 140 units, T4x2 |
| **RURU-X3-K16** | **RURU-X3-K16: ruru folds 0,1,2 ONLY (x3 of the promotion), ONE k16 view, batch=2**, 48 units | 3-fold pooled rank OOF at k16 **0.8851** (n=2652); k6 per fold 0.8835/0.8689/0.8943 vs indri 0.8827/0.8720/0.8948 | **0.948** — **above the pre-registered 0.945-0.947 band; +0.001 over indri x5 at k16 (0.947) with 3 members instead of 5**, ties LORIS-TTA / INDRI-TRI. Implied offset vs the 3-fold k16 OOF +0.0629 (not like-for-like with x5 OOF offsets). ruru x5 is the promotion (folds 3-4 training) | 48 units ~2.8 h projected |
| **57144096** | **RURU-F0-K16: ruru fold-0 member ONLY** = indri + ViT-Adapter (conv side branch into DINOv2 blocks 0/3/6/9), mix labels, one k16 view, batch=2 — matched pair with [INDRI-F0-K16] | fold-0 holdout k16 0.8865 (indri f0 0.8833, +0.0032) | **0.943** — **+0.004 over the matched indri fold-0 control (0.939)**: the local +0.0032 transferred ~1:1. Single-fold offset +0.0565 (indri +0.0557): the adapter does not shrink the offset. Ties zorse x5 solo (0.943) with ONE member. ruru x5 is the promotion (fold 1 k6 −0.0031 vs indri-f1, k16 0.8720; folds 2-4 pending) | ~20 min |
| 57144267 | **INDRI-F0-K16: indri fold-0 member ONLY, one k16 view, batch=2** — control of the matched single-fold pair with [RURU-F0-K16] | fold-0 holdout k16 0.8833 (k6 0.8827) | **0.939** — single-fold offset vs k16 holdout **+0.0557** (gelada f0 k6 0.940 / +0.0604; loris f0 k6 0.941). indri x5 at k16 scored 0.947, so the x5 ensemble is worth ~+0.008 here | ~20 min |
| 57119141 | **PUBBLEND-LORIS-W02: the same public Raptor+S6 blend (0.956) + Kakapo LORIS x5 k6 rank-blended at w=0.2** (stage 4, fallback to base) | — | **0.956** — **= the base**: inside the pre-registered 'inconclusive' band (0.956). LORIS (CoAtNet, same family as Raptor) neither helps nor hurts at w=0.2; INDRI the same night gave 0.955. Neither of our members moves the public blend at LB resolution | ~4 h base + loris k6 (2xT4) |
| 57117101 | **PUBBLEND-INDRI-W02: public `heliosli/rsna-knee-blend-gold-old-dataset` (Raptor CoAtNet + S6 ConvNeXt-s, rank 0.5/0.5, LB 0.956) UNCHANGED + Kakapo INDRI x5 k6 rank-blended at w=0.2** (stage 4, fallback to base; S6 bundle via compact-v1, byte-identical 209a32c8b50a6b1c) | — (no local score: the public models trained on all of train) | **0.955** — **−0.001 vs the base 0.956**: below the pre-registered >= 0.957 'adds' bar, so INDRI does NOT add on top of Raptor+S6 at w=0.2. Follow-ups W03 / IL cancelled by the pre-registered rule. At LB resolution −0.001 can be rounding (e.g. 0.9555 vs 0.9564) — the honest read is 'no gain, possibly a small loss' | ~4 h base + ~1.8 h INDRI projected (2xT4) |
| **57097024** | **INDRI-K16-B2: indri ×5, ONE view at k_eval=16, batch=2** — same weights as INDRI-SOLO; batch=2 is the OOM fix (adapter ViT at k16 x 4 studies crashed the hidden run, 57095936/38 = 0.500) | OOF 0.8820 at k6 (k16 OOF not yet measured; indri-keval queued) | **0.947** — **best indri LB**: +0.002 over INDRI-SOLO k6 (0.945), +0.001 over INDRI-TTA k10+k6 (0.946); the same +0.002 k16 step loris took (0.947 -> 0.949). Offset vs the k6 OOF +0.0650. Indri successor needs ~+0.003 more for 0.950 | 80 units ~4.7 h projected (batch 2) |
| 57095936 / 57095938 | **[INDRI-K16] / [INDRI-TTA-K16]** — indri ×5 at one k16 view (80 units) / k16+k10 TTA (130 units) | OOF 0.8820 (k6) | **0.500 / 0.500 — FAILED**: the benchmark file the notebook writes first; the hidden rerun crashed ~10 min in, although both kernels passed the 3-study gate. First indri runs on the code dataset re-versioned 2026-10-11 08:55 (loris K16 on it scored 0.949). Root cause under investigation | — |
| **57083316** | **LORIS-K16: loris ×5, ONE view at k_eval=16** (no k6/k10 mix), 160 units, 2×T4 — same weights as LORIS-SOLO/TTA | 5-fold OOF(rank) **0.8807** at k16 (k6 0.8777, TTA k10+k6 0.8804, k22 0.8811) | **0.949** 🥇 **ties the best LB (LORIS-TRI 0.949) as a SINGLE system** — +0.002 over the k6 solo (0.947), +0.001 over k10+k6 TTA (0.948). **More eval windows transfer**: local +0.0030 (k16 vs k6) -> LB +0.002 (~2/3). Offset vs its own k16 OOF **+0.0683** (k6 solo +0.0693) | 160 units ~ same as LORIS-TTA |
| **57085797** | **MAZAMA-F0-MIX3: gelada recipe (zorse f0) trained on labels_mix3** = per-cell mean of v2 + JEV hybrid + stevenleehans v4_blend (the 0.949 notebook's public label blend), 1 member, no TTA, k6, 6 units | fold-0 holdout 0.8773 (k16 0.8811 / k22 0.8816) vs gelada 0.8796 (k16 0.8826 / k22 0.8828) | **0.935** — **−0.005 vs the identical-recipe control [GELADA-F0-MIX] 0.940**, below the pre-registered 0.938–0.942 inconclusive band -> **does not transfer; keep the v2/JEV mix**. Single-fold offset **+0.0577** vs gelada +0.0604: adding the third label source LOWERED the offset as well as the local score. Label sets on the zorse f0 recipe now read: v2/JEV mix 0.940 > v2 0.938 > mix3 0.935 > JEV-only 0.934 | ~20 min |
| **57072366** | **LORIS-TRI: loris ×5 (0.40) ⊕ phascogale ×5 (0.30) ⊕ wmil ×5 (0.30)**, rank_scope=all, NO TTA, 120 units — the TRI template with indri → loris (CoAtNet encoder, mix labels) only | blend OOF **0.8848** (INDRI-TRI 0.8864, −0.0016) | **0.949** 🥇 **NEW BEST** — +0.001 over INDRI-TRI (0.948) and LORIS-TTA (0.948), despite −0.0016 lower blend OOF; pre-registered 0.9483. **Implied blend offset +0.0642** vs INDRI-TRI +0.0616: the CoAtNet member's larger offset (+0.0693 solo) carries into the blend, as the offset rule predicts | ~5.3 h × CoAtNet factor projected |
| **57072258** | **LORIS ×5 + k-ONLY TTA** [(k=10,none),(k=6,none)] — same weights as 57072226; 2×T4 | OOF 0.8777 (no-TTA) | **0.948** 🥇 **ties the best LB** (INDRI-TRI 57028319) as a SINGLE system — no blend. +0.001 over the loris solo (0.947), the same +0.001 TTA step as indri/huemul/dorcopsis; +0.002 over indri + TTA (0.946). Offset vs the no-TTA OOF **+0.0703** (indri + TTA +0.0640) | ~4.7 h × CoAtNet factor projected (2 GPUs) |
| **57072226** | **LORIS ×5 SOLO, no TTA** — dama recipe (CoAtNet-RMLP-2 @384 in12k encoder + zorse anchored-query readout, EMA) on the v2/JEV mix labels, 5 members; promotion chain (solo → TTA → TRI); first ×5 LB read of the CoAtNet family | CV **0.8780 ± 0.0072**, OOF **0.8777**, hard 0.7233 (indri ×5 OOF 0.8820, −0.0043) | **0.947** — **best NON-BLEND LB ever**, +0.002 over the indri solo (0.945) and +0.001 over indri + TTA (0.946) despite −0.0043 OOF; ties the four 0.947 blends, −0.001 vs INDRI-TRI 0.948. **Measured offset +0.0693** vs indri +0.0630 / zorse +0.0662: the CoAtNet family's larger offset (single-fold +0.0643 vs DINOv2 +0.060) holds at ×5 and is wider (+0.006). Local CV under-ranks this family; never rank it against DINOv2 on OOF | kernel ~2 min on 2×T4 for 3 studies; projected ~1.8 h × CoAtNet factor (unmeasured) |
| **57052807** | **LORIS-F0-MIX: loris fold-0 member ONLY** — dama recipe (CoAtNet-RMLP-2 @384 in12k encoder + zorse readout, EMA) on the v2/JEV mix labels, no TTA, 1 member; quick slot-filler (user 2026-10-11) and the FIRST LB read of the CoAtNet family | fold-0 holdout 0.8767 (gelada = zorse f0 on mix: 0.8796, −0.0029) | **0.941** — **+0.001 over gelada (0.940)** despite the −0.0029 local deficit; pre-registered ~0.937 (zorse single-fold offset +0.060), beat by +0.004. **Single-fold offset +0.0643** vs gelada +0.0604 / zorse-f0 +0.0602: **the CoAtNet family transfers ~+0.004 more** than DINOv2 per local point, so local CV under-ranks it (same pattern as kouprey +0.081). Offset now measured -> eligible for blend weight once loris ×5 merges | ~1 h on Kaggle (kernel 8 min; scored after ~3.2 h queue) |
| **57028319** | **INDRI-TRI: indri ×5 (0.40) ⊕ phascogale ×5 (0.30) ⊕ wmil ×5 (0.30)**, rank_scope=all, NO TTA, 90 units — the TRI template with huemul → indri (mixed labels) only | blend OOF **0.8864** (HUEMUL-TRI same recipe 0.8862, +0.0002) | **0.948** 🥇 **NEW BEST** — +0.001 over the four 0.947 blends (ZORSE-/DORCOPSIS-/HUEMUL-TRI, ZORSE-BLEND); pre-registered 0.9470. Implied blend offset **+0.0616** vs HUEMUL-TRI +0.0608: the local blend gain is +0.0002, so most of the +0.001 came through the offset, i.e. through the label change in the 0.40 member, consistent with the fold-0 labels pair (+0.002) and the solo/TTA steps (+0.001 each) | ~5.3 h projected |
| **57028216** | **INDRI ×5 + k-ONLY TTA** [(k=10,none),(k=6,none)], 80 units — same weights as 57027942 | OOF 0.8820 (no-TTA) | **0.946** — **+0.001 over the indri solo (0.945) and +0.001 over the identical-policy v2 control huemul + TTA (0.945)**; = the pre-registered 0.9456. Offset vs the no-TTA OOF **+0.0640**. **Best non-blend LB so far**; the same +0.001 TTA step as huemul and dorcopsis | ~4.7 h projected |
| **57027942** | **INDRI ×5 SOLO, no TTA** — huemul recipe (dorcopsis + slice jitter ±3) trained on the v2/JEV per-cell MEAN labels (`cache/labels_v2jev_mean`, train targets only); promotion chain (solo → TTA → TRI) | CV **0.8824 ± 0.0075**, OOF **0.8820**, hard 0.7291 (huemul ×5: 0.8817 / 0.8814 / 0.7199; +0.0006 OOF, 4/5 folds, not significant) | **0.945** — **+0.001 over the identical-recipe v2 control huemul ×5 solo (0.944)**, = the pre-registered 0.9446. **Measured offset +0.0630** vs huemul +0.0626: the label change did not move the offset; ties the best non-blend LB (huemul + TTA 0.945) without TTA | ~1.8 h projected |
| **56981263** | **TARUCA-F0-JEV: zorse fold-0 recipe trained on riadmohamed42 JEV hybrid labels ONLY**, 1 member, no TTA, 6 units — third arm of the labels test | fold-0 holdout 0.8733 on v2 (−0.0045 vs zorse f0); JEV-graded 0.8847 | **0.934** — **−0.004 vs the control [ZORSE-F0-V2] 0.938 and −0.006 vs the mix [GELADA-F0-MIX] 0.940.** Swapping fully to JEV does NOT transfer; the v2/JEV per-cell mean is the best of the three label sets on every local yardstick AND on the LB. Single-fold offset +0.0607 (unchanged) | ~20 min |
| **56951235** | **GELADA-F0-MIX: zorse fold-0 recipe trained on the per-cell MEAN of v2 and JEV hybrid labels**, 1 member, no TTA, 6 units | fold-0 holdout 0.8796 on v2 (+0.0018 vs zorse f0); JEV-graded 0.8878 vs 0.8827 | **0.940** — **+0.002 vs the identical-recipe control [ZORSE-F0-V2] 0.938**. Pre-registered rule: >= +0.003 = transfers, within +-0.002 = inconclusive -> **at the top edge of inconclusive**. Single-fold offset +0.0604 (control +0.0602): the label change did not shift the offset | ~20 min |
| **56947957** | **ZORSE-F0-V2: zorse fold-0 member ONLY**, published v2 labels, no TTA, 6 units — the CONTROL of the labels test (vs [GELADA-F0-MIX] v2+JEV mean and [TARUCA-F0-JEV] JEV only, same recipe) | fold-0 holdout 0.8778 | **0.938** — above the pre-registered ~0.933; **single-fold offset +0.0602** (bharal f0 +0.055). 0.005 below zorse ×5 solo (0.943): the ×5 ensemble is worth ~+0.005 here | ~20 min |
| **56939552** | **HUEMUL-TRI: huemul ×5 (0.40) ⊕ phascogale ×5 (0.30) ⊕ wmil ×5 (0.30)**, rank_scope=all, NO TTA, 90 units — the TRI template with huemul | blend OOF see promotion log | **0.947** 🥇 **ties the best** (ZORSE-TRI 56488108, DORCOPSIS-TRI 56888158). Third TRI at 0.947: swapping the 0.40 member zorse → dorcopsis → huemul (+0.0046 OOF solo across the line) does not move the blend at LB resolution | ~5.3 h projected |
| **56939004** | **HUEMUL ×5 + k-ONLY TTA** [(k=10,none),(k=6,none)], 80 units — same weights as 56938888 | OOF 0.8814 (no-TTA) | **0.945** — **+0.001 over the huemul solo (0.944)**, = the pre-registered 0.9460 −0.001; same +0.001 TTA step as dorcopsis (0.943→0.944). Best non-blend LB so far | ~4.7 h projected |
| **56938888** | **HUEMUL ×5 SOLO, no TTA** — dorcopsis + slice jitter ±3 from epoch 1 (`--slice-aug-from-epoch 1 --slice-jitter 3`); promotion chain (solo → TTA → TRI) | CV **0.8817 ± 0.0083**, OOF **0.8814**, hard 0.7199 (dorcopsis ×5: 0.8797 / 0.8794 / 0.7272; +0.0020 OOF, 5/5 folds ≥ 0, NB p≈0.14) | **0.944** — **+0.001 over dorcopsis ×5 solo (0.943)**; pre-registered 0.9450 (dorcopsis' offset). **Measured offset +0.0626** vs dorcopsis +0.0636: the +0.0020 local gain transferred as +0.001, again partly absorbed by a smaller offset | ~1.8 h projected |
| **56888158** | **DORCOPSIS-TRI: dorcopsis ×5 (0.40) ⊕ phascogale ×5 (0.30) ⊕ wmil ×5 (0.30)**, rank_scope=all, NO TTA, 90 units — ZORSE-TRI (56488108) with zorse → dorcopsis only | blend OOF **0.8855** vs ZORSE-TRI 0.8844 (+0.0011, 5/5 folds) | **0.947** 🥇 **ties the best** (= ZORSE-TRI 0.947). Pre-registered 0.9475, re-predicted 0.9465 with dorcopsis' measured offset; implied blend offset +0.0615, implied 3-system bias +0.0082 (3rd point: +0.0092, +0.0081). The member swap that is +0.0011 locally is invisible at LB resolution, as the solo was | ~5.3 h projected |
| **56887884** | **DORCOPSIS ×5 + k-ONLY TTA** [(k=10,none),(k=6,none)], 80 units — same weights as 56887588; `dorcopsis_followup_chain.sh` | OOF 0.8794 (no-TTA); fold-0 view probe: k10 +0.0015 over k6 | **0.944** — **+0.001 over the solo (0.943)**, inside the pre-registered ~0.945 (re-predicted after the solo). k-only TTA worth +0.001 here vs +0.002 on bharal-full: the variance-reduction transfer holds but is small | ~4.7 h projected |
| **56887588** | **DORCOPSIS ×5 SOLO, no TTA** — zorse + grouped series adapters (factor-LoRA r8, per-plane + per-contrast B on the 9 trainable blocks, lr 1e-5 / B×16); `adapter_submit_chain.sh` | CV **0.8797 ± 0.0075**, OOF **0.8794**, hard 0.7272 (zorse ×5: 0.8772 / 0.8768 / 0.7172; +0.0026 OOF, 5/5 folds) | **0.943** — **= zorse ×5 solo 0.943**. Pre-registered 0.9456 (zorse's offset); landed at the bottom of the read-out band. **Measured offset +0.0636** vs zorse's +0.0662: the +0.0026 local gain was absorbed by a 0.0026 smaller offset, the same lockstep pattern as the three 0.946 blends. Below LB resolution, not a loss | ~1.8 h projected |
| **56812385** | **MANGABEY ×5 SOLO (kouprey), no TTA** — first kouprey-family submission: markhor's frozen DINOv2-B PCA-128 tokens sampled by DICOM geometry into 8 anatomical ROI crops, `TokenRoutedNet` per-finding heads; `lift3d.infer_kouprey`; a MEASUREMENT of a new family's offset (user-authorised: ≥0.82 fold 0 → 5 folds → solo) | CV **0.8388 ± 0.0118**, OOF 0.8384, hard 0.6826 (markhor ×5: 0.8348 / 0.8346 / 0.6584) | **0.919** — **offset +0.0806, the LARGEST of any family measured** (wmil +0.0763, phascogale +0.0711, bharal +0.0702, zorse +0.0662, markhor +0.064). **+0.020 LB over markhor ×5 (0.899) from only +0.0038 OOF**: anatomical routing of the SAME frozen tokens transfers ~5× more to the radiologist-read LB than to the report-derived local labels. Below the 0.947 blends as a solo system, but by the offset rule its offset is now MEASURED, so it is eligible for blend weight | T4 measured ~4.2 s/study → ~1.5 h |
| **56488108** | **ZORSE-TRI: zorse ×5 (0.40) ⊕ phascogale ×5 (0.30) ⊕ wmil ×5 (0.30)**, rank_scope=all, NO TTA, 90 units | blend OOF **0.8844** (highest local of any blend) | **0.947** 🥇 **NEW BEST (tied)** — pre-registered to land at or below 56487649 and tied it: consistent with the size-bias rule at LB resolution. Implied offset **+0.0626** (= the bharal 3-way's), implied 3-system bias **+0.0081** (2nd point; first was +0.0092). **The cheaper of the two 0.947s** | ~5.3 h projected |
| **56487649** | **ZORSE-BLEND: zorse ×5 (0.6) ⊕ wmil ×5 (0.4), full TTA on the wmil half only** — 56351610 with bharal → zorse and nothing else | blend OOF **0.8817** vs 0.8789 (+0.0028, weights not refitted) | **0.947** 🥇 **NEW BEST (tied)**, +0.001 over 56351610: the first LB gain after three 0.946s. ~36% transfer of the local gain, inside the 0.3–0.7 band. Rule predicted 0.9460 (weighted offsets +0.0702 − bias 0.0059); implied offset **+0.0653**, implied 2-system bias **+0.0049** | ~6.5 h projected |
| 56487422 | **ZORSE ×5 SOLO, no TTA** (30 units ~1.8 h) — `bharal-cls-ema` with `--unfreeze-last 9` instead of 6; a MEASUREMENT of its offset, spent so the two zorse blends would be interpretable | OOF **0.8768** (CV 0.8772 ± 0.0082; +0.0022 over its control, which does NOT clear the +0.004 gate) | **0.943** — inside the pre-registered 0.941–0.946 family-normal band. **Measured offset +0.0662**, inside the family range +0.0644…+0.0763 (mean +0.0703). **So unfreezing 3 more encoder blocks does NOT change the local→LB offset** — the substitution is a fair test and both blends are interpretable. Note zorse's offset is the second LOWEST of seven measured systems, just above `markhor`; its +0.0022 local edge over `bharal-cls-ema` is partly given back by a 0.0002 lower offset | ~1.8 h |
| 56456903 | **PHASCOGALE ×5 SOLO, no TTA** (5 members × 6 triplets = 30 units ~1.8 h) — a MEASUREMENT, not a score attempt: this member carried weight 0.40 and 0.50 in two shipped blends with an offset that had never been measured | OOF **0.8699** | **0.941** — lands at the TOP of the pre-registered 0.929–0.941 band. **Measured offset +0.0711**, squarely inside the family (bharal +0.0702, bharal-EMA +0.0664, wmil +0.0763). The back-solve range was +0.0592 to +0.0710 and the truth is the BIAS-CORRECTED end, not the raw end I had favoured. **Consequence: the rule's bias is not a constant — it grows with blend size**, +0.0059 on four 2-member blends but **+0.0092** on the 3-member one, so each added member is worth less than the rule implies | ~1.8 h projected |
| 56443375 | **THREE-WAY SAME-FAMILY BLEND: bharal-cls ×5 (0.40) ⊕ phascogale ×5 (0.40) ⊕ wmil ×5 (0.20)**, rank-mean, rank_scope=all, NO TTA, 15 members × 6 triplets = 90 units ~5.3 h | fold-honest blend OOF **0.8834** vs the shipped 2-way 0.8789 (+0.0045) | **0.946** — **±0.000 vs 56351610. THIRD CONSECUTIVE BLEND AT 0.946.** Implied offset **+0.0626** vs the 2-way's +0.0671: the local gain was absorbed EXACTLY by a lower offset. Across 56351610 → 56410381 → 56443375 local rose +0.0045 and the LB moved **+0.000**, with the implied offset falling −0.0045 in lockstep. **Adding same-family members is now 0 for 3 on the LB.** Every mechanism here was the one that is supposed to transfer (variance reduction, same family, same labels, same offset) and it still returned nothing — so the constraint is not diversity-vs-variance, it is that this family's LB score has stopped responding to local gains of this size. `phascogale`'s offset was never measured solo; back-solving gave +0.059 to +0.071, and the RAW end (+0.059) is what reproduces this result (predicted 0.9446 vs actual 0.946) | ~5.3 h projected, ~9.1 h to score |
| 56431363 | **BLEND bharal ×5 (0.65) ⊕ ANTECHINUS (0.35)** — the label-free, report-supervised latent on a FROZEN DINOv2-B; the only member ever measured under the 0.80 decorrelation bar (0.755 / 0.751) | latent solo OOF 0.8505; **fold-honest blend 0.8932 vs the shipped blend's 0.8789 = +0.0143** | **0.912** — **−0.034 vs 0.946. CATASTROPHIC.** The implied offset for this blend is **+0.019** against the +0.066 every DINOv2-family blend has shown, i.e. the latent's own family offset is far worse and a 0.35 weight on it dragged the blend down. **Diversity blending is now 0 for 6 here, and this was the strongest possible test of it**: genuinely decorrelated (0.747–0.755, where five CNN encoders all sat at 0.87+), fold-honest weighting, a narrow strength gap (0.8505 vs 0.8688). It still lost 0.034 | ~2.1 h |
| 56410381 | **BLEND bharal ×5 ⊕ PHASCOGALE ×5** (window-MIL + SUBSET DISTILLATION), rank-mean 0.5/0.5, rank_scope=all, full TTA on the phascogale half only, 110 units | phascogale CV **0.8702** (0.8702/0.8554/0.8817/0.8707/0.8733) vs the wmil it replaces 0.8620; **blend OOF 0.8813 vs the shipped blend's 0.8789 = +0.0024** | **0.946** — **±0.000 vs 56351610**. The 0.0024 local gain did NOT transfer. Subset distillation was +0.0049 (fold 0) and +0.0011 (fold 2) against matched controls, i.e. ~+0.003 mean, and ~0.0024 of that survived into the blend locally but nothing reached the LB. Consistent with the measured pattern that this family transfers roughly a third to a half of a local gain — a +0.0024 blend delta is simply below the LB's resolution | ~6.5 h projected |
| 56370559 | **BLEND bharal-EMA ×5 ⊕ wmil ×5** (0.6/0.4, rank_scope=all, no TTA, 10 members) — the 0.945 blend with its anchored half replaced by the weight-EMA version | blend OOF **0.8802** (+0.0056 over the EMA solo; the same blend without EMA gained +0.0101) | **0.945** — **±0.000 vs the non-EMA blend 0.945**, −0.001 vs the best 0.946. Landed at the BOTTOM of the pre-registered 0.945–0.946 band. **EMA's +0.002 on the solo (0.939→0.941) did not survive into the blend**: residual correlation rose 0.866 → 0.884, and the overlap between weight averaging and model averaging ate the gain on the LB exactly as it did locally. Both are variance reduction; they are substitutes, not additive | ~3.5 h projected, ~7.5 h to score |
| 56351610 | **BLEND bharal ×5 ⊕ wmil ×5 + FULL TTA ON THE WMIL HALF ONLY** (`[BLEND+TTA-A]`; bharal single k=6 view, wmil [(k=10,none),(k=6,shift)], 0.6/0.4, rank_scope=all) | — (every component measured: blend OOF 0.8789, wmil TTA +0.004 LB standalone) | **0.946** 🥇 **NEW BEST** (+0.001 vs the same blend without TTA 0.945; +0.002 vs cheap TTA on both halves 0.944). TTA pays on the blend only when it is the measured full policy aimed at the half that can take it; spreading a cheaper policy across both halves lost. 110 units, finished inside the 9 h cap after the 160-unit version (56341143) timed out | ~6.5 h projected, ~7.7 h to score |
| 56356652 | **BHARAL ×5 + WEIGHT EMA** (5 members, no TTA) — `bharal-cls-ema-cv5`, one flag added to bharal ×5 | CV 0.8749 ± 0.0067, **OOF 0.8746** (+0.0058 vs non-EMA 0.8688, 5/5 folds) | **0.941** (**+0.002** vs bharal ×5 0.939). EMA transfers but at ~35% of its local gain; offset **+0.066** vs non-EMA +0.070. Below the pre-registered ~0.945 projection, and below the 0.945 blend, so blending remains the stronger lever | ~1.8 h projected |
| 56351618 | **BLEND + TTA both halves at k=(6,4)** (`[BLEND+TTA-B]`) — rebuild of the timed-out 56341143 | — | **0.944** (**−0.001** vs the same blend without TTA 0.945). The cheap policy does not pay: k=4 is below the k_eval=6 these members were scored at, the pre-registered risk. Completed inside the cap (100 units) | ~5.9 h projected |
| 56338895 | **BHARAL FULL-DATA ×1 + WEIGHT EMA + k-ONLY TTA** — IDENTICAL WEIGHTS to 56337863; the only difference is the inference policy, so the pair isolates TTA on an anchored arm | same model; k-only views [(k=10, none), (k=6, none)] (the pixel-shift view is refused: anchors are fixed in patient mm) | **0.939** (**+0.002** over the same weights without TTA, 0.937). **First measurement of TTA on an anchored arm: the k-only half is worth +0.002, against +0.004 for wmil's FULL two-view policy — i.e. roughly half the gain from half the policy, which is what the variance-reduction reading predicts.** Also: a single full-data member with EMA + k-only TTA now MATCHES the 5-member bharal ensemble (0.939), at ~1/5 the runtime | ~1 h projected |
| 56337863 | **BHARAL FULL-DATA ×1 + WEIGHT EMA, no TTA** (1 member) — anchored query tokens on the DINOv2-CLS readout, all 4407 studies, weights = uniform average of the EMA (0.999) weights over epochs 14–22; window from bharal's own 5-fold peaks [15,22,17,16,21] (mean 18), NOT wmil's 22–30 | in-sample monitor 0.9394 (trained on these studies); EMA measured on fold 0 = 0.8770 vs 0.8690 live (+0.0080) | **0.937** (+0.002 vs wmil's full-data ×1 **0.935**, the like-for-like single-member reference; −0.002 vs bharal ×5 0.939, i.e. one member recovered 0.998 of the five-member ensemble, against wmil's 0.997). **Efficiency-slot candidate: 0.937 at ~1/5 the runtime of the ×5.** Offset unknown (no held-out score by construction) | ~45 min projected |
| 56323018 | **BLEND: anchored queries ×5 ⊕ window-MIL ×5** (10 members, rank-mean 0.6/0.4, `rank_scope="all"`, no TTA) | OOF-blend 0.8789 at w=0.4 (+0.0101 vs bharal 0.8688, 5/5 folds, 12/12 labels); members' residual correlation 0.866 | **0.945** 🥇 **NEW BEST — the first cross-family blend in this project to transfer, and the pre-registered reason held.** +0.003 vs the previous best (wmil ×5 + TTA 0.942), +0.006 vs bharal ×5 alone (0.939), +0.007 vs wmil ×5 no-TTA (0.938). Blend offset **+0.066** (0.8789 → 0.945). The five earlier cross-family blends all paired a strong member with a weaker one (diversity-seeking) and returned ≤ 0; this one paired near-equal members (LB 0.939 / 0.938) so the mechanism was VARIANCE REDUCTION, which this project had already measured to transfer. **Rule updated: it is not "cross-family blends do not transfer" — it is "diversity blends do not, variance-reduction blends do"** | projected ~5 h |
| 56313705 | **ANCHORED QUERY TOKENS ×5 (`bharal-cls-cv5`), DINOv2-CLS base, 5 folds, no TTA** — 12 per-finding learned 3D anchors + radii (anatomical init, discussion 733343); per-token geometry rebuilt at inference from DICOM headers | **CV 0.8691 ± 0.0072, OOF(rank) 0.8688**, hard 0.7062; control `v2-dinobase-frozen6` CV 0.8534 (+0.0157, 5/5); window-MIL ×5 OOF 0.8617 | **0.939** (+0.001 vs window-MIL ×5 no-TTA **0.938**, the like-for-like bar; −0.003 vs the accuracy slot 0.942 which uses TTA). **Offset +0.070** (0.8688 → 0.939) vs window-MIL ×5's +0.076 — so the +0.0071 local edge shrank to +0.001 on the LB: a cross-family offset gap again, the 6th time local ranking overstated LB transfer. First anchored-query ×5 measurement | ~2.5 h |
| 56302512 | **ANCHORED QUERY TOKENS (`bharal-cls`), DINOv2-CLS base ×1 fold 0, no TTA** — 12 learned query tokens, one per finding, each with a learned 3D anchor + radius in the knee frame (anatomical init from discussion 733343), cross-attending every series' patch tokens with a distance bias; zero-init gate onto the classifier logits. First submission needing per-token 3D geometry at inference (`dualstage/xview_deploy.py`, rebuilt from DICOM headers) | fold-0 holdout 0.8690 (control `v2-dinobase-frozen6` fold 0 0.8505, +0.0185); coord-permutation control −0.0286 | **0.924** (+0.006 vs `56174562` window-MIL fold 0 = 0.918, the like-for-like single-fold comparator; **above the pre-registered 0.915–0.922 band**). CLS-family single-fold offset = **+0.055** (0.8690 → 0.924) vs window-MIL single-fold +0.053 — so the anchored-query gain transfers roughly 1:1 rather than being headroom. NOTE: duplicated as 56302509 (same run, wasted slot) | ~30 min |
| 56278159 | **QWEN3.8 RUBRIC LABELS (`certainty_soft`), window-MIL ×1 full-data, no TTA** — locally-extracted rubric-grade labels (frozen prompt 3d6c9fef, 4,407 reports, 0 parse failures), 12,427 unmentioned cells masked; identical recipe/seed to 56177732 | in-sample 0.8129 (monitor, OLD labels); gold label-level 0.8591 vs v2 0.8700 (CI spans 0) | **0.892** (−0.043 vs 0.935 — far below the pre-registered <0.931 "does not transfer" band. **The label direction is closed: 4 independent nulls.** Targets went 0.3491 → 0.1561 mean; sparser positives rank the hidden test much worse) | ~45 min |
| 56264018 | **ORIBI LABELS, window-MIL ×1 full-data, no TTA** — identical recipe/seed to 56177732; only the training label table changed (v2 report levels remapped per finding to gold-calibrated P(rubric+ \| level), Beta-shrunk k=4, ordinal PAV) | in-sample 0.9417 (monitor, scored on the OLD labels; reference 0.9566) | **0.934** (−0.001 vs 56177732's 0.935 — inside the inconclusive band; the calibration-only relabel does NOT transfer) | ~45 min |
| 56248206 | **wmil ×5 + TTA + markhor ×5 blend** (0.8/0.2 rank, global ranking `rank_scope="all"`) | CV 0.8737 vs wmil+TTA 0.8679 (+0.0058, 5/5) | **0.942** (±0.000 vs 56129528: 5th cross-family blend without LB gain, even with the +~0.001 global-ranking fix) | projected ~4.7 h |
| 56248157 | **tenrec band** (wmil ×5 k6 + cross-plane consensus stacker on band slices), no TTA | OOF 0.8765 (+0.0148 vs k6) | **0.923** (−0.015 vs wmil ×5 no-TTA 0.938). CONFOUND: `infer_tenrec` leaves studies unprocessed after TIME_BUDGET at 0.5; band was the costliest (projected 6.3–7.2 h, T4 speed never measured) | projected 6.3–7.2 h |
| 56248116 | **tenrec step3** (same, every 3rd slice), no TTA | OOF 0.8744 (+0.0127 vs k6) | **0.934** (−0.004 vs 0.938; stackers fit on derived-label OOF lose on LB, like kNN / label-noise) | projected ~5.1 h |
| 56223754 | **binturong ×5 + markhor ×5 blend** (rank avg, w3D 0.2), no TTA | OOF-blend CV 0.8721 (+0.0059 vs binturong, 5/5) | **0.938** (−0.001 vs binturong: 4th cross-family blend that did not transfer) | projected ~3.6–3.8 h |
| 56223850 | **markhor ×5 (3D lift) + diag3 grid TTA** | no-TTA OOF 0.8346 | **0.899** (TTA +0.000) | projected ~1.2–1.4 h |
| 56223710 | **markhor ×5 (3D lift)**, no TTA — frozen DINOv2-B PCA-128 tokens lifted to a 32³ grid by DICOM geometry, 3D CNN | OOF 0.8346 (CV 0.8348) | **0.899** (offset +0.064; the 3D family offset is smaller than window-MIL's +0.074) | projected ~1.0–1.2 h |
| 56220154 | **binturong ×5 + TTA** (wmil TTA policy) | no-TTA OOF 0.8658 | **0.935** (TTA −0.004 on this system) | projected ~7.5 h |
| 56220130 | **binturong ×5** (DINOv2-B + TIPSv2-B window-MIL fusion), no TTA | OOF 0.8658 (CV 0.8662, 5/5 over wmil) | **0.939** (+0.001 vs wmil ×5 no-TTA 0.938; offset +0.073) | projected ~3.1 h |
| 56177732 | **window-MIL ×1 FULL-DATA** (all 4407 studies, weight average of epochs 22–30), no TTA — efficiency candidate | no held-out score (in-sample 0.9566) | **0.935** (+0.017 vs single fold 0.918; −0.003 vs ×5 0.938) | same as ×1 (~45 min projected) |
| 56174562 | **window-MIL ×1 (fold 0 of the 56129452 package), no TTA** — efficiency candidate | fold-0 holdout 0.8649 | **0.918** (−0.020 vs ×5 0.938) | projected ~45 min vs ~1.8 h |
| 56173040 | window-MIL + TTA **report-text distillation** λ=0.05, **2 members only** (folds 0,2) | folds 0,2 mean 0.8698 (= control); TTA local not measured | **0.926** (−0.016 vs 56129528's 0.942 — confounded: 2 vs 5 members; TTA +0.005 over 56173031) | — |
| 56173031 | window-MIL, no TTA, **report-text distillation** λ=0.05, **2 members only** (folds 0,2) | folds 0,2 mean 0.8698 (= control) | **0.921** (−0.017 vs 56129452's 0.938 — confounded: 2 vs 5 members) | — |
| 56167461 | window-MIL ×5 + TTA **trained on Qwen-mix labels** (0.7 published + 0.3 Qwen3-14B) | OOF+TTA 0.8699 (CV 0.8701) | **0.941** (−0.001 vs 56129528's 0.942; offset +0.071 vs +0.074) | — |
| 56167458 | window-MIL ×5, no TTA, **trained on Qwen-mix labels** | OOF 0.8644 (CV 0.8646) | **0.937** (−0.001 vs 56129452's 0.938; offset +0.073 vs +0.076) | — |
| 56158545 | window-MIL ×5 + TTA **retrained with label-noise down-weighting** (2,646 flagged cells) | OOF+TTA 0.8696 (CV 0.8654) | **0.938** (−0.004 vs 0.942 despite +0.0019 OOF, 5/5 folds; offset +0.068 vs +0.074) | — |
| 56149885 | window-MIL ×5 + TTA + **kNN memory readout** (25 % memory, rank-blend w=1) | OOF 0.8789 | **0.941** (−0.001 vs 0.942; offset +0.062) | — |
| 56144072 | window-MIL ×5 + TTA + frozen **V-JEPA-L** probe blend, w=0.2 | OOF 0.8737 | **0.937** (−0.005 vs 0.942; offset +0.063) | — |
| 56144071 | window-MIL ×5 + TTA + frozen **DINOv2-L** probe blend, w=0.2 | OOF 0.8730 | **0.937** (−0.005 vs 0.942; offset +0.064) | — |
| **56129528** | **window-MIL ×5 + TTA** (mlp head, top-32→max; k10 ⊕ k6-shift) | OOF 0.8677 | **0.942** 🥇 | measure on next check |
| **56129452** | **window-MIL ×5, no TTA** (k_eval=6) | OOF 0.8617 | **0.938** | ~2.7× cheaper than +TTA |
| 55576730 | base ×5 + TTA (k_eval=10 ⊕ 5% shift) | CV 0.8561 | 0.923 | ~4.7 h |
| 55571657 | base ×5 | CV 0.8534 | 0.921 | – |
| 55571658 | DINOv2 blend small+base, 10 members | OOF **0.8613** | 0.921 | – |
| 55561942 | small ×5 | OOF 0.8486 | 0.915 | – |
| 55561969 | 5-system blend, 25 members | OOF 0.8584 | 0.903 | ~7.7 h |
| 55572058 | **small ×1, fold 4** | 0.8502 | 0.899 | **~36 min** |
| 55647621 | **RADIOv4-H ×1, fold 1** (check) | 0.8446 | **0.901** | ~1.9 h |
| 55543624 | 4-system blend, 20 members | OOF 0.8530 | 0.895 | – |

**Two final slots serve BOTH prize tracks.** _(2026-10-03: best public LB is now **0.947**, held by both 56487649 and 56488108; the cheaper is 56488108 at 90 units. The pair text below predates them; the final choice is the user's.)_ Current pair: accuracy = `window-MIL ×5 + TTA`
(**0.942**); efficiency candidate = **`window-MIL ×1 FULL-DATA, no TTA` (56177732, 0.935, ~45 min projected)** — recovers 0.017 of the 0.020 single-model loss at single-model runtime; supersedes `window-MIL ×5, no TTA` (0.938, ~1.8 h) and `small ×1` (0.899) — decide
once the wmil notebooks' wall-clocks are read off Kaggle (+0.001 AUC ≈ 72 s on that track).

### 🔴 2026-09-10 — window-MIL is the new best system, +0.019 LB over the previous best
Window-MIL (score every DINOv2 patch → top-32 mean of window probabilities per series → MAX
over series; replaces the CLS readout) measured **OOF 0.8617 → LB 0.938** and with TTA
**0.8677 → 0.942**. Its proxy→LB offset is **+0.076 / +0.074** — larger than the DINOv2-CLS
family's +0.066/+0.068. TTA's local +0.0059 delivered **+0.004 on the LB** (~70%), consistent
with the "variance reduction transfers, diversity does not" rule. Control for all
3D-aggregation arms: `wmil-mlp-cv5`.

### 🔴 OFFSET, NOT DIVERSITY — measured 2026-09-21, supersedes the decorrelation framing
Every member has a stable local→LB **offset** (LB minus its own OOF), and it is a property of what the member was
trained on: `bharal-cls-cv5` **+0.0702**, `wmil-mlp-cv5` **+0.0763**, `bharal-cls-ema-cv5` **+0.0664**.
**A blend's LB ≈ its local score + the weighted mean of its members' offsets, MINUS a bias that grows with the
number of members** (measured 2026-09-22 once `phascogale`'s offset was finally measured solo at +0.0711):
**+0.0059 over four 2-member blends, +0.0092 over the 3-member blend.** Adding members buys less than the
raw rule says, which is the arithmetic behind three consecutive 0.946s. The earlier note that it predicts both blends whose
answer we know to within +0.006 (shipped blend: predicted 0.952 vs actual 0.946; EMA blend: 0.951 vs 0.945; it
overpredicts consistently).

**This is why `antechblend` lost 0.034** (local 0.8932 → LB 0.912). The label-free latent is supervised by REPORT
TEXT, and our local labels were DERIVED from report text, so it agrees with the local target by construction and
with the radiologist annotations much less: implied offset **+0.019** against the family's +0.066. It had never
been submitted alone, so its offset was never measured before it was given weight 0.35.

**RULE: never give blend weight to a member whose own offset has not been measured by a solo submission.**
The old "residual correlation < 0.80" bar was measuring the wrong thing — two seeds of the SAME model correlate
at **0.950** and still blend to +0.0031, while a genuinely decorrelated member (0.747) lost 0.034. Diversity
blending is 0/6 here; same-offset variance reduction has transferred every time.

### 🔴 The three governing facts
1. **Never rank across architecture families on OOF.** Measured three times: window-MIL
   **+0.076/+0.074**, DINOv2-CLS **+0.066/+0.068**, baseline family **+0.042**. The 5-system blend had the *best* OOF and the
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
