# NEXT_STEPS — 3D lift branch: `tamaraw` (3D only) → `serow` / `takahe` (fusion with 2.5D window-MIL)

Status **2026-09-12**: planned. Geometry module, alignment viewer and walkthrough video exist; nothing
trained, nothing cached. GPU was at 97–99 % with other jobs when this was written → CPU steps first.
Arm names changed 2026-09-13 (`saola`→`tamaraw`, `numbat`→`quoll`, `hirola`→`sifaka`, `kouprey` K2→`serow`,
`kouprey` K1→`takahe`, `olm`→`hutia`, `solenodon`→`babirusa`): the originals were already used by other arms
(`models/saola-*`, `models/numbat-*`, `models/solenodon`; hirola/olm/kouprey in EXPERIMENTS.md) and a name is never reused.

### Status 2026-09-13 — CPU steps S1, S2, S4, S9 done and verified (nothing trained, nothing scored)
- **S1 manifest** `cache/lift3d_manifest/` = `series.csv` + `arrays.npz` + `files.txt` + `meta.json`
  (**deviation: no parquet**, pyarrow is not in the venv and a dep change was not made while a GPU job
  holds it). 69 s (walk 29 s + every slice header 38 s, 12 processes). Accept, all PASS:
  20,130 slot-series, 0 missing from `slice_order.json`; geometry order == 2D order **20,130/20,130**
  (replicated `order_slices` rule also 20,130); geometry valid 20,130/20,130; `lat_of` line identical
  to `outputs/dualstage_memmap_build.log` (2203 tag / 2132 geometry / 72 unresolved / 30 disagree);
  studies R 2292 / L 2043 / None 72. 678,385 slices; crop skipped on 1.7 % of series; 1,646 non-square.
- **S2 slices** `cache/lift3d_slices_336/slices.u8` [678,385, 336, 336] uint8, 71.3 GiB, resumable
  (`done.npy` written only after fdatasync). Storage: DICOM order; right cor/ax h-flipped; right
  sagittal **not** reversed (applied where consumed, §3.3). Speed: 100 studies 23 s (709 slices/s);
  full build **805 s, 822 slices/s**, 12 processes. Absent 0; decode failures 2 slices (both DICOM
  index 0, outside the band); shape-zeroed 0; decoded shape == header 20,130/20,130.
  Parity vs `dualstage_24sl_336px`, all **bit-identical**: 50 random studies / 227 slot-series (615 M px,
  0 differ); +30 studies with crop-skipped series (149); +30 with non-square matrices (126); +2 with
  decode failures (10). JSON in `outputs/lift3d/parity*.json`.
- **S4 lift** `src/lift3d/lift.py` (`canonical_frame`, `voxel_centres`, `token_coords`, `lift`,
  `lift_study`, `RigidJitter`). Choice the plan left open: `grid_sample` padding `border`. Coordinate
  round trip ≤ 0.0098 px on the 336 grid (≈ 4 µm; header in-plane drift ≤ 0.003 mm, |r·c| ≤ 2.6e-5).
  Intensity-lift test (the exact token path on 14×14 area-pooled S2 pixels), 200 random cached studies:
  true > wrong-study control on **199/199** valid (**PASS**, ≥ 95 % required); NMI median 1.272 vs
  1.057. The 200th has 0 SAG∩COR voxels — a mixed-position study (see below), not a lift bug.
  Diagnostics: pixel path 199/199; COR-grid shift scan (±4.5/±9 mm on U, V, W): zero shift is the
  NMI max in 192/200. Mirror: `outputs/lift3d/mirror_check.png` (8 L + 8 R; SAG / COR / COR +20 mm
  posterior / AX cuts at 1 mm). All 16 have anterior left and head up. The fibular head is at +U
  wherever the posterior cut shows it, and the MCL at −U; the cut does not show every fibular head,
  so give the PNG a human look. Mean COR volume corr(L, mirrored R) 0.954 vs 0.879 with the
  mirror undone.
- **S9 window → patient → grid** `src/lift3d/window_coords.py`, PASS: triplet map == `load_triplets`
  for n_distinct 1..24; 20 stratified windows (R/L × sag/cor-ax) re-rendered from DICOM bit-identical
  to the 2D cache; continuous resample ≤ 1 grey level; patient round trip ≤ 7e-5 token; grid
  consistency 3e-10; 99.7 % of k_eval=6 window centres fall inside the 32³ grid (AX 99.0 %). Not
  done: plotting window centres in the viewer.
- **Found, pre-existing, NOT fixed (read-only code):** `n_distinct.npy` and deploy-time
  `infer_v2.distinct_counts` count trailing repeats, but after the right-sagittal slice reversal the
  padding sits at the FRONT. Result: 24 on 4,203 of 4,544 right-sagittal slot-images (true mean 18.0).
  Train and deploy share it, so it is not a train/test mismatch, but right-sagittal triplets
  include ~6 duplicate edge slices that left knees never get.
- **Found: mixed-position studies.** 8 studies have slot-series centres > 100 mm apart (7 > 150 mm,
  max 237 mm), e.g. …2455084: SAG_FLUID_FS/AX at x≈+122 mm, COR/SAG_NOFS/COR_T1 at x≈−108 mm, i.e.
  series from both knees. The mean-centre frame covers neither. List: `outputs/lift3d/mixed_position_studies.json`.
  Separately, 151 slot-series in 35 studies have their own centre-x side (20 mm dead zone) opposite
  to the study side the 2D cache mirrored them by; 16 of those are in the 8 studies above. Unverified
  whether the rest are near-midline noise. Before S6: decide the frame rule for these studies (e.g.
  centre on the reference slot's cluster and mask series > 100 mm away).

### Decisions 2026-09-13 (coordinator) and S3 measurements
- **Mixed-position studies:** implemented in `lift.study_frame`, which every trained arm and Gate #0
  use. If any slot's crop centre is more than 100 mm from the reference slot's, those slots are
  ABSENT and the canonical centre is the reference slot's crop centre. tamaraw and quoll therefore
  see identical slot presence. Every other study keeps the S4-validated frame (mean crop centre).
  Measured: the rule catches exactly the same 8 studies as the pairwise-spread list and drops 18
  slots. In 50 normal studies the frame centre is identical to S4's.
- **Opposite-side slot-series (151 in 35 studies): keep the study-side mirroring** of the 2D cache,
  unchanged. Measured: all 151 have |centre x| > 40 mm, so none is in or near the 20 mm midline
  dead zone; they really are on the other side of the midline. 16 of them are in the 8 mixed
  studies. Separately, 250 slot-series in 78 studies sit inside the dead zone
  (|x| ≤ 20 mm) while their study has a resolved side.
- **Manifest** stays CSV/npz.
- **S3 timing** (card shared with binturong-f134): 5,040 images in 8.5 s = **593 img/s** at batch 48,
  my process 1.42 GB reserved. Projection 19.1 min dump + 1.8 min PCA pass. Actual: the PCA pass
  took 106 s; the dump runs at **525 img/s** alongside binturong, 2.0 GB on the card.
- **PCA** (label-free, fixed at deployment): 2,030,325 tokens from 400 random studies (seed 2026),
  exact covariance. Explained variance: **64 comps 0.730**, 128 comps 0.825, 32 comps 0.618; top
  component 0.121. `pca.npz` keeps 128 components, so PCA-128 needs no refit.
- **S3 acceptance: FAIL for PCA-64, and PCA-128 does not pass either.** Setup: a logistic probe on the
  per-slot mean token, fold 0, C swept 0.0005–0.2, each representation at its own best C:

  | representation | features | best C | AUC | gap to 768-d |
  |---|---|---|---|---|
  | 768-d | 4,614 | 0.003 | **0.7962** | — |
  | PCA-128 | 774 | 0.003 | **0.7832** | 0.0130 |
  | PCA-64 | 390 | 0.01 | **0.7751** | 0.0211 |

  Stronger regularisation widened the gap rather than closing it, so this is not a C-grid artefact.
  Per the plan, S7 moves to **PCA-128**: re-dumped to `cache/lift3d_tokens_dinob_pca128/` (100 GB)
  with the same PCA fit, so its first 64 channels equal PCA-64. The 0.013 gap stays open.
  PCA-128 dump measured: 1,305 s at 520 img/s alongside binturong-f134, no headroom pauses, 1.42 GB.
  Its first 64 channels are **bit-identical** to the PCA-64 cache (max |Δ| 0.0 on 300 sampled images),
  and `series_mean768` matches exactly. The encoder pass is deterministic, and the 50 GB PCA-64 cache
  is redundant: tokens64 = tokens128[..., :64]. The PCA-64 cache is still read by the 200-epoch
  overfit tests; it can be deleted afterwards. Disk free after both dumps: 548 GB. After the dump,
  the 72 GB slice cache was evicted from the page cache (`posix_fadvise DONTNEED`, 2 → 47 GB free)
  so PCA-128 token reads do not push binturong's 2D cache out of RAM.
  GPU queue (`outputs/lift3d/gpu_queue.log`), one arm at a time for the +25 % rule: tamaraw 200-epoch
  overfit → `chain_s7.sh` (tamaraw fold 0 → probes → quoll fold 0 → probes → comparison) → quoll
  200-epoch overfit.
  Caveat: this proxy measures what a LINEAR model on the MEAN token loses. A token-level 3D model
  may lose less or more. Next formulations if the lift looks representation-limited: PCA-256 (a
  refit needs the covariance again, 106 s of GPU), or a learned 768→C projection trained end to
  end on a token subset.
- **S6 init-loss finding (fixed).** With default init, the top-k / max readouts started biased
  high: tamaraw mean init probability 0.638, loss +17 %; quoll 0.802, loss **+59 %** over the
  p=0.5 expectation. Both output layers are now zero-initialised (the `dualstage.window_mil` idiom).
  Measured after the fix: init loss 0.5778 = expectation 0.5778, init probability 0.500.
- **S5 Gate #0 — both views PASS, and geometry pooling adds nothing a linear gate can see.**
  Setup: `scripts/gate0_residual.py` against wmil-mlp-cv5 OOF (0.8617), ridge α swept 1e2–1e7 in
  two runs so the candidate optimum is interior; embeddings in `cache/embeddings/lift3d_dinob_pca64_*`.

  | view | features | residual R² (best α) | shuffled control | gap | probe AUC | nested blend |
  |---|---|---|---|---|---|---|
  | (b) no geometry: per-slot mean PCA-64 token | 390 | +0.0291 (1e4) | −0.0041 | **+0.0331** | 0.7773 | 0.8698 (+0.0081) |
  | (a) geometry: lifted 32³ → masked 4³ pool | 24,582 | +0.0290 (1e5) | −0.0042 | **+0.0332** | 0.7813 | 0.8699 (+0.0082) |

  Reading: frozen DINOv2-B tokens carry information the fine-tuned window-MIL lacks (gap 3× the
  0.01 PASS line). The coarse spatial layout adds no residual R² on top of the mean token under a
  ridge. The first run's larger (a) gap (+0.0533) came from an under-regularised shuffled control
  at α ≤ 1e5, not from signal; it is superseded. Not a kill gate (plan S5): a 3D CNN can use
  cross-plane co-location that a 4³ average feeding a ridge cannot. Blend-type decorrelation has
  not transferred to the LB in this project, so read the blend as information content, not an LB
  estimate.

Research brief and sources: `docs/research_3d_lifting.md`. Previous 3D campaign (depth aggregation
inside one series, three nulls): `NEXT_STEPS_3d.md` — a different hypothesis, see §0.

---

## 0. Hypothesis — what this branch tests that nothing before did

The production model (window-MIL) scores every patch of every series independently and takes a MAX
over series. Planes never see each other. Depth modelling *within* a series was null three times
(GRU scratch −0.0006, GRU warm +0.0015, post-hoc z-filters 0/5). This branch tests **cross-plane
correspondence at the same point of the knee**: "SAG-FS and COR-FS both show fluid signal at this
voxel". It needs the series placed in one aligned 3D frame — which §1 shows is available for free.

## 1. Established facts (measured, not assumed)

| fact | value | source |
|---|---|---|
| geometry tags present | IPP, IOP, PixelSpacing, SliceThickness; no SpacingBetweenSlices | scratch probe, 25 studies |
| header pose registers content | best NMI shift 0 mm 11/16, 2–2.8 mm 4/16; NMI 1.110 vs 1.037 wrong-study | scratch probe, sag↔cor |
| video study …21593805727 | SAG↔COR 0.0 mm, COR↔AX 1.0 mm, AX↔SAG 1.4 mm | `outputs/viz/alignment_93805727.mp4` |
| FrameOfReferenceUID | differs for every series (anonymiser) — unusable as a test | scratch probe |
| orthogonal overlap | median 0.76–0.80 of the smaller box, 0/454 pairs < 0.10 | scratch probe, 40 studies |
| obliquity | median 5–8°, max 36° | same |
| slot series (6-slot scheme) | 20,130 series, **678,385 slices**, median 30, p95 44, max 320; ≈154 slices/study | `cache/slice_order.json` |
| 2D token pitch | 130 mm crop / 336 px × 14 = **5.42 mm** in-plane; slice gap 3.3–3.6 mm (tail to 7.7) | config |
| control `wmil-mlp-cv5` | folds 0.8649 / 0.8485 / 0.8747 / 0.8587 / 0.8630; CV 0.8620 ± 0.0085; OOF 0.8617; hard 0.7027; typical 0.8720 | LEADERBOARD.md |
| one-fold same-seed noise (wmil) | ~0.0044 | memory `screen-promotion-ladder` |
| disk free | 774 GB | `df` 2026-09-12 |

Done code: `src/lift3d/geometry.py` (pixel↔patient, slice ordering, crop square, laterality; round
trip 8e-6 px; `geometry_from_headers` split out 2026-09-13 for the manifest, viewer path unchanged),
`scripts/viz_alignment_viser.py`, `scripts/record_alignment_video.py`.
Added 2026-09-13 (S1/S2/S4/S9, see Status above): `src/lift3d/{manifest,slice_cache,lift,window_coords}.py`,
`scripts/lift3d_manifest.py`, `scripts/cache_lift3d_slices.py`, `scripts/lift3d_parity.py`,
`scripts/lift3d_intensity_check.py`, `scripts/lift3d_window_coords_check.py`; outputs in `outputs/lift3d/`.

## 2. Arms (rare-animal names; journal maps each to its config diff)

| arm | what | its control | promotion |
|---|---|---|---|
| **`quoll`** | no-geometry control: SAME frozen tokens, per-slot token-MIL (top-k → max over slots), no lift | — | runs beside `tamaraw` on every fold `tamaraw` runs |
| **`tamaraw`** | 3D only: frozen DINOv2-B tokens of ALL slot slices, lifted into a 32³ canonical grid, small 3D CNN, voxel top-k MIL | `quoll` (value of geometry); wmil-mlp reported for context | fold 0 ≥ +0.005 over `quoll` → folds 0,2 → 5 folds |
| **`sifaka`** | `tamaraw` on tokens from the FINE-TUNED wmil-mlp-cv5 encoders (per-fold caches) | `tamaraw`, same folds | after `tamaraw` plumbing is proven |
| **`serow`** (K2) | fusion, cheap: `tamaraw` voxel logits as a 7th bag member in wmil's max | wmil-mlp fold 0 **0.8649** | ladder vs wmil-mlp |
| **`takahe`** (K1) | fusion, main: every 2D window samples the 3D feature volume at its own patient position (zero-init residual) | wmil-mlp fold 0 **0.8649**, fold 2 **0.8747** | ladder vs wmil-mlp |

**Underfitting retry, user direction 2026-09-13.** The first fold-0 `tamaraw` run (PCA-128, lr 1e-3) was
underfitting: train ≈ val ≈ 0.74, hard ~0.53, versus the frozen window-MIL `pangolin` at 0.834. It was stopped at
epoch 14 (best 0.7394 @ep14) and registered as the PARTIAL lr-1e-3 reference, not a verdict. New arms, names checked
unused:

| arm | what | its control | role |
|---|---|---|---|
| **`anoa`** | tamaraw with ONLY OneCycle max_lr changed, to the LR-range-test value | tamaraw (lr 1e-3, partial) | the user's retry; pure LR change |
| **`quoll`** (fold 0) | no-geometry control at ITS OWN range-tested LR | — | diagnostic. Near pangolin (~0.83) → the 3D network is the bottleneck. Also ~0.73 → the token pipeline (PCA-128 loss, triplets, readout) is, and no 3D change will fix it |
| **`bongo`** | anoa + 16³ readout (9 mm; stage2 + upsampled stage3; top-128 of 4,096 = the same 3.1 % volume as top-16 of 512) + regularisation halved (token drop 0.05, slot drop 0.075, grid jitter ×0.5) + head lr group ×10 | anoa | "does anything fix underfitting" probe: several changes at once, to be split ONLY if it helps |

The head lr ×10 group went into `bongo`, not `anoa`. Reason: in tamaraw the head's update/weight ratio sat at
~7e-4 while the trunk ran at 4e-3–1e-2, but putting it into `anoa` would break "LR is the only change".
Order: LR range tests (tamaraw, quoll) → anoa → quoll → bongo, one GPU job at a time, under nice 10 / ionice 7
and the +25 % binturong-epoch limit.

**LR range tests, 2026-09-13 — the data do NOT support a higher learning rate for tamaraw.**
- Setup: fold-0 train split, batch 16, training augmentation, fresh model, lr swept log-uniformly 1e-5 → 1e-1 over
  400 steps.
- The trainer's built-in rule was unusable. Its "steepest descent" (1.8e-5) came from EMA warm-up. Its loss
  minimum, and so "minimum ÷ 10", fell on a high-lr plateau where tamaraw's gradient norm had dropped to about a
  quarter of its earlier level. Low gradients plus a flat loss there look like predictions settling at the label
  prior, not like learning; prediction spread was not logged, so this reading is not directly verified.
- Replaced by `scripts/lift3d_lr_range_analyze.py`:
  - raw loss smoothed with a 41-step moving average, after skipping 60 warm-up steps;
  - local slope against log lr;
  - instability onset = the loss rising 0.015 above its running minimum, a 3× gradient-norm spike, or a
    non-finite gradient;
  - suggested max_lr = max(steepest, min(onset/2, 3 × steepest)).
- Sensitivity: 5 estimator settings (window 41–81, rise 0.015–0.025, gradient-norm spike ×3–4). The chosen lr is
  the median of the 5 suggestions.

| arm | steepest descent | instability onset | suggested (5 settings) | **chosen max_lr** | built-in rule | curves |
|---|---|---|---|---|---|---|
| tamaraw | 4e-5 – 1e-4 | 9.4e-4 – 1.9e-3 (grad norm jumps 0.2 → 0.9 at 2–3e-3) | 1.2e-4 – 2.9e-4 | **2.3e-4** | 6.9e-3 | `outputs/lift3d/lr_range_tamaraw{,_analysis}.png` |
| quoll | 3e-4 – 5e-4 | 1.3e-3 – 4.4e-2 (loss 0.62 at 0.1, 2 non-finite gradients at ≥ 6.4e-2) | 6.4e-4 – 1.0e-3 | **8.9e-4** | 5.7e-4 | `outputs/lift3d/lr_range_quoll{,_analysis}.png` |

**Correction:** quoll's 5 suggestions (6.4 / 9.7 / 10 / 10 / 8.9e-4) have median **9.7e-4**, not the 8.9e-4
used. That was an arithmetic slip, caught when the rule was automated (`lift3d_lr_range_analyze.py --sensitivity`
→ 9.65e-4). quoll fold 0 ran 8 % below the rule, inside the suggestion spread. quoll-f2 keeps 8.9e-4 for fold
consistency. tamaraw's 2.3e-4 is the correct median.

Reading: the first tamaraw run at 1e-3 sat at its instability onset, not below a useful lr. So `anoa` tests a
~4× LOWER max_lr, per the spec "only max_lr changed, to the range-test value". The user's "higher lr" hypothesis
is contraindicated by the sweep, so it was not run.

Caveats:
- A 400-step sweep confounds lr with training progress.
- Batch-16 loss noise is about ±0.05.
- If `anoa` does not beat 1e-3, a direct 3e-3 arm would settle the high side.

**CORRECTION 2026-09-13 23:1x — the range-test reading above was WRONG for tamaraw.** The direct high-lr run
settled it: `markhor` (max_lr **3e-3**) reached **0.8417** @ep42 (hard 0.7001) vs `anoa` (2.3e-4, the range-test
value) 0.8169 @ep55 (hard 0.6545): **+0.0247 overall, +0.0456 hard**.
- **What went wrong:** the short sweep flagged "instability" at ~1–3e-3 from a gradient-norm spike and a loss
  bump. Over a full 60-epoch OneCycle that lr is the best tested so far: no collapse (val logit std 1.17 at
  best), 0 non-finite steps, 0 clips.
- **Lesson:** a 400-step LR range test on this architecture under-picks max_lr; it confounds lr with early
  training progress. Treat its suggestion as a floor, not a choice, and settle the high side with a direct run.
- **Consequence 1:** the fold-2 3D run becomes **`markhor-f2` at 3e-3** under the waiter's rule
  (≥ anoa + 0.004), unless the tamaraw rerun (1e-3) ends above markhor.
- **Consequence 2:** `quoll` (the no-geometry control) ran at ITS range-tested lr (8.9e-4), which may be too low
  by the same mechanism.
  - So the geometry gain markhor − quoll (+0.0415) is **confounded by lr**.
  - A quoll run at a higher max_lr (e.g. 3e-3) is needed before quoting a geometry value at the best lr.
  - anoa − quoll (+0.0167) compared two range-tested lrs and is the cleaner, if smaller, number.

`bongo` keeps anoa's body lr (2.3e-4) and gets head lr ×10 (2.3e-3); no separate sweep, since it is anoa plus changes.
Queue launched 17:50 (`outputs/lift3d/arm_queue.log`): `anoa` (lr 2.3e-4) → `quoll` fold 0 (8.9e-4) → `bongo`.

**High side added (coordinator, 2026-09-13).** The user asked for a HIGHER-lr retry, so the high side is settled
by a direct run, not by the range test alone:

| arm | what | its control |
|---|---|---|
| **`markhor`** | tamaraw with ONLY OneCycle max_lr = **3e-3** (same pct_start 0.15, clip 5, everything else as tamaraw) | tamaraw (1e-3, partial) and anoa (2.3e-4) |

Names checked unused: markhor, gerenuk, dibatag.

New queue (replaced 17:54, anoa kept running): `anoa` → **`markhor`** → `quoll` → `bongo`.

**Reordered at 18:05 (coordinator): `anoa` → `quoll` → `markhor` → `bongo`.** anoa (2.3e-4) is tracking
tamaraw (1e-3) almost exactly: ep7 0.7183 vs 0.7176, ep8 0.7198 vs 0.7207. A 4× lr change has not moved the ~0.72
plateau, so quoll runs next. It says whether the ceiling sits in the 3D network or in the PCA-128 token / readout
pipeline. markhor stays in the queue because the user asked for the high-lr retry.

**tamaraw lr 1e-3 is finished properly (coordinator, 18:4x): the epoch-14 stop was our mistake, not a result.**
anoa sat on the same ~0.72 plateau at ep14 (0.7289), then climbed to 0.80+ by ep31 as OneCycle decayed, so the
stopped tamaraw run leaves a hole in the lr sweep.
- Resume vs rerun: **RERUN.** `train_lift3d_folds.py` has only fold-level resume, and `fold0/best.pt` holds the
  network weights and config only, with no optimizer, OneCycle, GradScaler or RNG state. Resuming would
  restart the lr schedule and AdamW moments, which is a different run.
- The partial run is preserved as **`models/tamaraw-partial-ep14/`** (moved, relabelled, re-registered, LEADERBOARD
  row renamed).
- The rerun goes to `models/tamaraw`: same config and seed (lr 1e-3, batch 16, slot drop 0.15, token drop 0.1,
  full jitter, 8³ top-16, 4 workers, 60 epochs, patience 10, seed 2026).
  - Not bit-identical: the trainer now puts the head in its own AdamW param group at ×1 (same lr, different
    grouping), and cuDNN is nondeterministic.
  - It also gets the new collapse diagnostics.
- **Queue: `anoa` (running) → `quoll` → `markhor` (3e-3) → `tamaraw` (1e-3 rerun) → `bongo`.** That gives three
  complete lrs on fold 0: 2.3e-4 / 1e-3 / 3e-3.

**One-cycle arms run the full horizon; patience off; val-optimal checkpoint still shipped** (coordinator,
2026-09-13).
- All queued arms use `--patience 60` over 60 epochs, so early stopping is effectively off.
- quoll was restarted after epoch 21 of a patience-10 run (best 0.7952 @ep21); the partial is at
  `outputs/lift3d/quoll_patience10_partial{/,.log}`.
- Queue now: `quoll` → `markhor` → `tamaraw` → `bongo` (anoa finished).

**Fold-0 results so far (2026-09-13), single fold, not verdicts:**

| arm | what | best val | hard | typical | clean train |
|---|---|---|---|---|---|
| **`markhor`** | 3D lift, lr **3e-3**, 60 ep (8 s/60 s GPU duty cycle from ~ep12) | **0.8417** @42 | **0.7001** | 0.8507 | 0.9296 |
| `bongo` | markhor + 16³ readout (top-128) + halved reg, lr 3e-3 | **0.8400** @34 (last 0.8206) | 0.6735 | 0.8519 | 0.9218 |
| `anoa` | 3D lift, lr 2.3e-4, 60 ep | **0.8169** @55 | 0.6545 | 0.8297 | 0.8852 |
| `tamaraw` | 3D lift, lr 1e-3, 60 ep (full rerun; 8 s/60 s duty cycle from ep17) | **0.8074** @52 | 0.6387 | 0.8225 | 0.8889 |
| `pudu` | no geometry, lr **3e-3**, 60 ep (tuned-alike control) | **0.8082** @22 | 0.6602 | 0.8190 | 0.8731 |
| `quoll` | no geometry, lr 8.9e-4, 60 ep | **0.8002** @44 | 0.6307 | 0.8145 | 0.8823 |
| `tamaraw-partial-ep14` | 3D lift, lr 1e-3, stopped ep14 (audit only) | 0.7394 @14 | 0.5352 | 0.7527 | – |
| ref `pangolin` | frozen DINOv2-B window-MIL (768-d) | 0.8343 | – | – | – |
| ref `wmil-mlp-cv5` f0 | fine-tuned window-MIL | 0.8649 | – | – | – |

- **Geometry value (anoa − quoll): +0.0167 overall, +0.0238 hard.** That clears the +0.004 promotion bar at 3.8×
  noise, so it qualifies for fold 2, but fold 2 is **not launched**; the coordinator decides.
  - Gains: cruciate / menisci / compartment labels (+0.03…+0.05).
  - Losses: Effusion −0.050, Synovitis −0.025.
  - Per study: symmetric (median −0.0003).
  - Residual correlation with wmil is unchanged (0.875 vs 0.877).
- **Ceiling diagnosis:** quoll at 0.80 is −0.034 below pangolin, so the frozen PCA-128 token pipeline + per-token
  readout costs ~0.03 by itself. The lift recovers about half of it.
  - Next levers, in order: fine-tuned tokens (`sifaka`, S8); a wider token cache; pangolin's window readout on
    the same tokens, which separates PCA loss from readout loss.
- **lr sweep closed (2026-09-14):** 2.3e-4 → 0.8169, 1e-3 → 0.8074, 3e-3 → 0.8417. One seed each, so the order is
  not monotonic (the 1e-3 dip is −0.0095, about 2× noise). 3e-3 wins by ≥ +0.025, so the 3D lr stays **3e-3**
  (bongo, `markhor-f2`).
- **Geometry value at matched lr (2026-09-14): markhor − pudu = +0.0334 overall, +0.0398 hard, +0.0316 typical.**
  Both arms ran at 3e-3.
  - Per-study median is +0.0097, with 56 % of studies helped. anoa − quoll had −0.0003 and 50 %.
  - 10 of 12 labels go up: Medial Meniscus +0.073, PF OA +0.060, Fracture +0.062, ACL +0.058. Effusion −0.001 and
    Baker's −0.006 are flat.
  - Double anoa − quoll (+0.0167), and the Effusion / Synovitis losses are gone.
  - Residual correlation with wmil is still unchanged (0.880 vs 0.878).
  - pudu − quoll = +0.0080: the higher lr helps the no-geometry control much less than the 3D net (+0.0247).
  - One fold and one seed. The fold-2 pair checks it.
- **bongo − markhor (2026-09-14): −0.0016 overall, −0.0266 hard, +0.0012 typical.** That is within noise and below
  the +0.004 bar, so there is no gain.
  - Per study it is a wash: median +0.0008, 51 % of studies helped.
  - bongo learns faster (+0.027 @ep10) but peaks earlier (ep34) and decays to 0.8206 by ep60 (markhor 0.8365).
    Mean val over ep30–60 is 0.8272 vs 0.8375. This matches the halved regularisation letting it overfit sooner.
  - The two changes are not separated. If the readout question matters, the next formulation is the 16³ readout
    alone at markhor's regularisation (not queued).
- **`markhor-f2` (fold 2, 2026-09-14): 0.8250 @ep55, hard 0.5990, typical 0.8397.** This is −0.0167 below its
  fold 0, while the 2D systems gain on fold 2.
  - Gap to `wmil-mlp-cv5`: −0.0233 on fold 0 → **−0.0497 on fold 2**. Fold-0/2 mean 0.8334 vs wmil 0.8698.
  - All labels are below wmil on fold 2. Baker's −0.156 is the largest gap.
  - It underfit on fold 2: stalled at 0.75–0.76 from ep3 to ep14 with lower head/stage3 grads, train 0.855 vs 0.933
    @ep60, val loss lowest at ep53.
  - Hypothesis: run-to-run variance in escaping the early plateau (the same shape as anoa/tamaraw). Test it with a
    second seed or a longer horizon on fold 2.
  - **Fold-2 geometry value, first seed (2026-09-14): markhor-f2 − quoll-f2 = +0.0059 overall**, hard −0.0028,
    typical +0.0039, per-study median −0.0001. Fold 0 was +0.0334.
    - quoll-f2 scored 0.8191 @ep31 (lr 3e-3), +0.0109 over pudu f0, so the control scores higher on fold 2 as the 2D
      systems do.
    - Structural labels still gain (Lateral Meniscus +0.057, PF OA +0.036, ACL +0.033). Baker's −0.105 carries most
      of the shrinkage.
    - This reading uses the 3D seed that underfit. The second seed (s2, below) was at 0.8499 @ep35, which would give
      about +0.031.
    - Both seeds will be reported together against quoll-f2. Control seed variance is unmeasured (one seed).
- **`markhor-f2-s2` (coordinator, 2026-09-14 05:0x) = markhor-f2 on seed 2027, identical config.** It tests the
  variable-plateau hypothesis.
  - Launched 05:07:54 at nice 10, in parallel with quoll-f2, by `outputs/lift3d/launch_markhor_f2_s2.sh`.
  - Per-epoch median gradient norms per module (head, stage3, ...) come from its steps log. A bug in the first
    trainer edit left them out of s2's curve rows; it is fixed for later runs.
  - **How to read the pair:**
    - If s2 escapes the plateau early and reaches roughly markhor-f0's gap to production, the fold-2 dip is seed
      variance in plateau escape. The next formulation is then a warm-up/plateau fix (longer pct_start, head-lr
      warm-up), not dropping the branch.
    - If s2 also lands at ≈ 0.825, the fold-2 gap is real.
  - Reported with both seeds side by side.
  - **RESULT (06:12): s2 = 0.8522 @ep36** (hard 0.6568, typical 0.8662), +0.0272 over seed 2026.
    - **s2 − quoll-f2 = +0.0331** (hard +0.0551, per-study median +0.014, 57 % helped), against fold 0's +0.0334.
    - **s2 − wmil f2 = −0.0225**, against markhor f0's −0.0233.
    - **The fold-2 dip was seed variance in plateau escape, not a real fold-2 gap.**
    - s2 escaped at ep10–14, when its stage3 grads rose (0.0027 → 0.0052). Seed 2026 stayed at 0.0015 until ep14.
      Head grads were similar.
    - The seed rank-average is 0.8575; between-seed Spearman is 0.727, so multi-seed members are a real lever.
    - Next formulation (not queued): a plateau fix that makes the backbone engage early (longer pct_start, head-lr
      warm-up, stage3 deep supervision).
    - A restart rule on training signals only (stage3 grad ≤ ~0.002 or train AUC < 0.78 at ep14) would catch stalled
      folds without touching validation.
    - The cv5 package still uses seed 2026 on fold 2 (user rule: no seed picking by holdout).
- **kagu − markhor (fold 0, 2026-09-14): +0.0012 overall, +0.0075 hard, +0.0021 typical.** kagu scored 0.8429 @ep43.
  - Below the +0.004 bar, but positive on every summary: per-study median +0.0026, plateau mean ep30–60 0.8389 vs
    0.8375.
  - Labels: Baker's +0.027, Synovitis +0.020, Effusion +0.017; Fracture −0.044. Menisci and ACL are flat, so the
    small-structure mechanism is not where it shows.
  - bongo's hard-cohort loss came from the halved regularisation, not from the readout.
  - Next, if pursued: 16³ with a smaller or per-label k (targets the Fracture dilution). Not queued.
- **5-fold promotion (user decision 2026-09-14 ~06:10, top GPU priority):** `markhor` folds 1/3/4 and `kagu` folds
  1/2/3/4, seed 2026, same configs.
  - Queue: `scripts/lift3d_promote_supervisor.py` (from 06:18:49; replaced `queue_promote_cv5.sh` and adopted
    markhor-f1/f3/f4). 3 in parallel, markhor first, restarts first.
  - **Stall rule (training signals only, epoch 14; approved 06:2x):** stage3 grad median ≤ 0.002 OR train AUC < 0.78
    → restart with seed 2027 / 2028, at most 2 restarts per fold.
    - Calibration showed it fires on healthy markhor f0 (train 0.7741) and kagu f0 (stage3 0.0003; the 16³ readout's
      stage3 grads are structurally ~10× smaller).
    - **FINAL rule (coordinator ~06:25):**
      - markhor: stage3 grad median ≤ 0.002.
      - kagu: train AUC < 0.75. Stage3 is still logged for later calibration.
      - No approved-mode flag.
    - **Both thresholds are post hoc, calibrated on ONE stalled example** (markhor-f2 seed 2026: stage3 0.0015, train
      0.7223). Healthy runs: stage3 0.0038–0.0052 for markhor, train 0.774–0.798.
    - At merge, report per fold whether the rule fired (with its numbers) and the seed used.
    - Fold 2: the rule fires on markhor-f2 seed 2026 (post hoc) → the markhor package uses `markhor-f2-s2`. At merge,
      report both OOFs: (a) rule-applied, packaged; (b) seed 2026 everywhere.
  - Next formulations, **not queued** until the 5-fold results and the user decide: the plateau fix (warm-up / head-lr
    warm-up / stage3 deep supervision) and 2-seed ensembles per fold (+0.0053 on fold 2).
  - **Seed-restart cap (coordinator ~06:40):** if any seed-2027 restart also fires at ep14, or fold 4 fires after the
    two restarts, stop launching restarts and report. Supervisor v2 enforces this (flag
    `outputs/lift3d/promote_restarts_paused`).
    - Tally at ep14 for markhor seed 2026: f0 pass, f1 FIRE, f2 FIRE (post hoc), f3 FIRE, **f4 pass** (stage3 0.0036).
    - The two seed-2027 restarts (f1-s2, f3-s2) reach ep14 at about 07:05–07:10.
    - **Result:** both passed. f3-s2: stage3 0.0044. f1-s2: stage3 0.0021 (by 0.0001), then escaped (0.0035–0.0038 at
      ep15–17). Pause condition not met.
  - **Rule refinement (post hoc, coordinator ~07:2x):** fire only when the condition holds at BOTH ep14 and ep15.
    - markhor: stage3 ≤ 0.002 at both. kagu: train AUC < 0.75 at both.
    - Past decisions unchanged. Applies from supervisor v3 (all kagu folds, later restarts).
  - **Plateau-fix arms, prepared as ready replacements (CPU smoke only, NOT queued on GPU):**
    - **`hoatzin`** (fix a) = markhor with ONLY `--pct-start 0.3` (OneCycle warm-up 15 % → 30 % of 60 epochs, i.e.
      lr peaks at ep18 instead of ep9).
      - Why: the backbone gets more low-lr steps before the peak, while the head's early per-token solution is still
        forming.
    - **`colugo`** (fix b) = markhor with ONLY `--aux-stage3 0.3`: an auxiliary BCE head on the stage3 (8³) features
      (GroupNorm → GELU → 1³ conv 128 → 12, weight init std 1e-2), pooled like the main readout (masked top-16 of 512
      mean probability), loss weight 0.3, same targets and weights, **training only** (eval mode computes nothing
      extra, so checkpoints load into the plain net apart from the aux keys).
      - Caveat for markhor: the 8³ main head already reads stage3. The auxiliary head's non-zero init is what gives
        stage3 gradient from step 1 (the zero-init main head gives none).
      - On kagu (16³ readout from stage2 + upsampled stage3) it is true deep supervision.
    - **Code** (backward compatible, defaults unchanged):
      - `scripts/train_lift3d_folds.py`: `--pct-start` (default 0.15), `--aux-stage3` (default 0), `--device cpu`
        (smoke), `--limit-val`.
      - `src/lift3d/net3d.py`: `TamarawNet(aux=...)`.
      - Checks: markhor / kagu fold-0 checkpoints load strictly into the edited net; eval outputs are identical with
        and without the aux head.
      - The trainer's own predict on markhor f0 best.pt (16 val studies, CPU fp32) matches the recorded GPU fp16
        predictions: max |dp| 2.0e-4, Spearman 1.0.
    - **Smoke DONE (07:24; the first hoatzin/colugo attempt was invalid, a zsh arg-splitting mistake, and was rerun):**
      - init loss 0.4866 = expectation for all three.
      - params: 3,748,396 for control and hoatzin; 3,750,200 for colugo.
      - Stage3 grad at step 1: 0.0 for control and hoatzin, **0.123 for colugo**.
      - Stage3 grad median, ep1–3: control 0.0069 / 0.0057 / 0.0036; hoatzin 0.0103 / 0.0064 / 0.0033;
        **colugo 0.0233 / 0.0092 / 0.0086**.
      - This checks the wiring only; an 18-step smoke cannot show plateau escape.
    - **Ready, NOT queued.** Proposed direct test: hoatzin and colugo on **fold 3, seed 2026** (the stalled
      configuration). Read escape or stall at ep14–15 (the ep20 cut costs ~35 min per run); or run to 60 epochs for
      scores vs markhor-f3-s2.
    - **Stall tests APPROVED and scheduled (coordinator ~07:3x):** `hoatzin-f3-stalltest` and `colugo-f3-stalltest`.
      - Fold 3, seed 2026, 60-epoch schedule stopped after ep20 (`--stop-after 20`).
      - They take markhor-f4's slot (~08:18), together if memory allows, **before kagu-f1** (supervisor v4 launch hold).
      - **Pass:** stage3 > 0.002 at ep14 AND ep15, and train AUC ≥ 0.76 by ep15. References: stalled 0.0019 / 0.7243;
        markhor-f3-s2 0.0044 / 0.7731. Val at ep20 is context only.
      - Neither passes → the hold is removed automatically and kagu proceeds unchanged.
      - Either passes → the hold is kept and the coordinator decides whether kagu folds use the fix (kagu f0 was
        trained without it).
      - **RESULT (08:40): neither passes.**
        - hoatzin: stage3 0.0016 / 0.0015, train 0.7240. On the stalled trajectory; its lr only peaks at ep18.
        - colugo: stage3 0.0026 / 0.0025, but that is inflated by the aux gradient and not a valid signal for this
          arm; train 0.7332 < 0.76. Seed 2027 with the unchanged recipe: 0.0047 / 0.7849.
        - The hold was removed automatically and kagu f1–f3 launched at 08:41–08:44, unchanged.
        - Next formulation to try (not queued): **head-lr warm-up / delayed head** (head ×0.1 or frozen for ~5 epochs).
          Colugo shows that extra gradient alone does not break the plateau.
        - Pragmatic alternative: 2-seed ensembles per fold.
  - **USER PAUSE (~09:50): all lift3d processes killed by the coordinator at the user's request. Not crashes.**
    - kagu-f1/f2/f3 were killed mid-training at ep ~38/36/35, after passing the stall rule. Their partial dirs are kept
      for audit; no mid-fold resume, so they **rerun from scratch** (move `models/kagu-f{1,2,3}` aside first).
    - kagu-f4 and zorilla never started.
    - Complete: markhor-cv5 (packaged; checkpoints in `models/markhor-cv5/checkpoints.json`), markhor-cv5-f2seed2026,
      stall tests (no fix passes), margay, kagu f0.
    - **Resume:** restart the supervisor, which rebuilds its state from disk, then the zorilla hold waiter, only after
      the coordinator says so.
  - **RESUME (14:45), coordinator plan after the first 3D LB read:**
    - LB reads: markhor ×5 **0.899** (offset +0.064; window-MIL family +0.074 / +0.076); +diag3 TTA 0.899, no gain;
      binturong + markhor w 0.2 → **0.938** vs binturong 0.939. The local +0.0059 did not transfer, the 4th
      cross-family blend that didn't.
    - **kagu promotion paused** (partials kept for audit). **zorilla skipped for now** (open).
    - Plan, in order (ladder +0.004, fold 0 first):
      1. `scripts/lift3d_slot_agreement.py` → **DONE**, acceptance PASS (21/21 pairs reproduce §10). New
         other-study control: cross-plane 0.14–0.29 vs same-voxel 0.15–0.45, so most cross-plane agreement is
         shared anatomy.
      2. `olinguito` (alignment projection on the PCA-128 tokens). Accept on held-out studies: (a) cross-plane
         same-voxel cosine up; (b) the 18 mm and other-study controls stay low; (c) the per-slot mean-token probe
         ≥ 0.7832. If it passes, markhor on aligned tokens (concat with raw if the probe drops), fold 0, lr 3e-3 plus
         a high-side check, ladder vs 0.8417.
      3. `babirusa` Gate #0: `scripts/lift3d_babirusa_dump.py`, every-slice val-only per-patch logits, fold-k model on
         fold-k val studies.
         - **Dump DONE (15:49):** all 5 folds; each fold's model matches its recorded preds exactly (max |dp| 0.0);
           k6 rebuilt from the dump has Spearman 0.975–0.991.
         - Lifted cross-plane consensus features (`scripts/lift3d_babirusa_consensus.py`) → `gate0_residual.py` vs
           the wmil OOF residual with a shuffled control.
         - **Gate #0 PASS (15:51):** residual R² +0.0310 vs shuffled −0.0039; probe AUC 0.8746 (wmil OOF 0.8617);
           nested blend +0.0158.
         - **Attribution:** under the same probe, consensus-only beats within-plane-only 0.8738 vs 0.8672 (+0.0066).
           The untrained every-slice readout alone is 0.8592; as a TTA view with k6 it is 0.8688.
         - So the cross-plane agreement signal is real beyond coverage. Largest on Baker's / Effusion / Medial
           Meniscus / Medial OA.
         - Next (not queued): `dhole` needs nested inner folds for a clean number; a fold-aware stacking head on the
           48 features is clean now (its OOF = the gate's blend). Deployment cost: every-slice wmil inference.
         - **`tenrec` DONE (16:1x):** fold-aware per-label logistic stacker with nested C.
           - On k6: CV 0.8777 ± 0.0070, OOF 0.8773 (+0.0156, 5/5, hard +0.021).
           - On the shipped TTA: CV 0.8786, OOF 0.8782 (+0.0105, 5/5).
           - All labels up. Registered as `tenrec` / `tenrec-tta` (stacking diagnostics, every-slice deploy).
         - **Deploy-cost study:**

           | option | OOF | projected T4 h | fits 8 h |
           |---|---|---|---|
           | k6 + every 3rd slice | 0.8744 | 5.2 | yes |
           | k6 + every 2nd | 0.8758 | 6.8 | yes |
           | k6 + band | 0.8765 | 7.2 | yes, tight |
           | shipped TTA alone | 0.8677 | 4.75 | yes |
           | TTA-based + anything beyond every 4th | – | > 8 | no |

           - Apply the head per member, not to averaged maps (the head was trained on single-model maps).
           - The wmil per-window constant is projected; measure it before choosing a near-budget option.
         - `dhole` stays unqueued until tenrec's LB is known.
      4. `addax` (i) (reslice into the nearest canonical plane): implement + a token-agreement check on ~40 studies;
         disk/time estimate before any full cache.
         - **FAIL (15:3x):** after fixing a reslice geometry bug (placement now validated, corr 0.985–0.995),
           cross-plane same-voxel agreement moves 0.332 → 0.321 (fluid FS) and 0.310 → 0.299 (other cross-plane).
         - Obliquity is not what separates the planes. Full cache NOT built (estimate 1.4 h CPU + 0.4 h GPU + 100 GB).
         - Variant (ii), all three canonical planes, remains open.
      5. Plateau fix option 1:
         - `fanaloka-f3-stalltest` (head lr ×0.1, ep1–5) **FAILS**: stage3 0.0011 / 0.0014, train 0.7298.
         - `kinkajou` was a design bug (a zero-init head frozen gives a constant output); replaced by `zokor`
           (frozen head at a small random init).
         - **zokor FAILS the rule** (stage3 0.0025 / 0.0026 passes; train AUC by ep15 0.7368 < 0.76). It is the only
           partial mitigation: stage3 stays ≥ 0.0022, ep14 train / val +0.01 over the stalled run, ep20 val 0.778
           vs 0.756–0.760 for the other fixes, still far from seed 2027 (0.809).
         - **All four plateau fixes fail** on fold 3 seed 2026. Seed restarts and 2-seed ensembles remain the
           mitigation.
      - Item 2 gate **MIXED**:
        - (a) cross-plane same-voxel 0.31 → 0.69–0.71 on held-out studies;
        - (b) 18 mm control stays ≈ 0.10, but the other-study control doubles, 0.18–0.20 → 0.41–0.42;
        - (c) probe: olinguito alone 0.7693 < 0.7832, olinguito + PCA-128 0.7860.
        - Markhor on the concatenated tokens: GO.
          - `sitatunga` (scale 1) was stopped as scale-imbalanced.
          - **`tucotuco` (×23): 0.8151 vs markhor 0.8417, ladder FAIL** (−0.0266, hard −0.056, all labels down;
            residual corr with wmil 0.871 vs 0.880).
          - A slower learner: stage3 low to ep20, train 0.882 vs 0.933. The adapter does use the projected channels
            (10–15 % of weight energy).
          - Single seed, not a kill.
          - Next (not queued): zero-init the projected adapter columns (starts as markhor); seed-2027 replicate;
            olinguito with harder other-study negatives.
          - **Option (a) GO (coordinator ~16:5x):** zero-init projected columns, step-0 identical to markhor. Options
            (b) and (c) are held until (a) reports.
          - **`dibbler` = option (a), LAUNCHED 16:51:53:** fold 0, lr 3e-3, seed 2026, 60 ep, stall rule, seeds 2027 / 2028.
            - Launcher `outputs/lift3d/queue_dibbler.sh`.
            - Step-0 identity PASS: init loss 0.5038855 = markhor; logits max |diff| 0.0 (random head and train mode
              too); RNG in step.
            - Per-epoch curve field `olinguito_weight_share`.
            - `load_olinguito` now forks the RNG (it used to shift the slot-drop draws).
            - **RESULT 17:44: 0.8207 @ep41 vs markhor 0.8417, ladder FAIL** (−0.0210, hard −0.0565, typical −0.0163;
              10/12 labels down, MCL −0.092); +0.0056 vs tucotuco.
            - The zero columns reopened to tucotuco's share (0 → 12.1 % by ep10, flat ~11–12 % after). The run then
              tracked tucotuco: its predictions are closer to tucotuco's (Spearman 0.809) than to markhor's (0.772).
            - Residual corr with wmil 0.878. Single seed, not a kill.
            - Options (b) seed-2027 pair, (c) harder negatives, and new (d) throttled channels / (e) late injection
              are held for the coordinator.
          - **Coordinator ~17:5x: every held direction GO.**
            - **(b)** `markhor-s2` + `dibbler-s2` (seed 2027, restarts -s3 / -s4 at 2028 / 2029) RUNNING in parallel
              since 17:5x (`outputs/lift3d/queue_lift3d_arm.sh`).
            - **(d)** `linsang`: zero-init + lr ×0.1 on the projected columns; fold 0, seed 2026, vs markhor 0.8417.
            - **(e)** `cuscus`: olinguito slot-mean injected at stage2 (16³) through a zero-init conv; queued after (d).
            - **(c)** after (b) only; plan in §10.
            - **addax (ii)** on the CPU lane. **dhole** held until tenrec's LB exists.
          - **PAUSED (coordinator ~18:1x, user on a break):**
            - Only the two running (b) replicates finish, including a stall restart if one fires.
            - Nothing launches after them: the linsang / cuscus chain (`queue_plan_chain.sh`) was stopped (verified with
              ps) and the addax (ii) agent was told to stop.
            - The (d) / (e) code is saved as-is. It is compiled and passed its CPU step-0 identity and mechanism checks
              (EXPERIMENTS), with no GPU runs.
            - **On resume:** `nohup setsid bash outputs/lift3d/queue_plan_chain.sh` (no PIDs once (b) is done) launches
              linsang, then cuscus.
            - **addax (ii) state at pause:** nothing was run.
              - `scripts/lift3d_addax_ii_reslice.py` is written but NEVER run.
              - `scripts/lift3d_slot_agreement.py` got an additive refactor (study_stats / accumulate / summarise,
                defaults meant unchanged). It compiles, but **its §10 acceptance (21 pairs, 51 values, 0 mismatches) has
                NOT been re-run.**
              - On resume, run the acceptance before using the script for any number. The pre-refactor version is saved
                at `outputs/lift3d/lift3d_slot_agreement_pre_addax_ii.py.bak`; restore it if the acceptance fails.
              - **Resume order:**
                1. `lift3d_slot_agreement.py --select reference --per-study`, compared exactly against
                   `outputs/lift3d/slot_agreement_reference_pre_addax_ii.json` (the unedited script's output) and the
                   21-pair check.
                2. 2-study smoke: `lift3d_addax_ii_reslice.py --stage reslice --limit-studies 2 --check-i`. Go only if
                   on-plane placement corr is ≥ ~0.98 and the native cut matches (i).
                3. The 40-study `--stage all`.
              - **Design** (script docstring; not yet checked on pixels):
                - one shared grid per study and cut, taken from the plane's highest-priority fluid-FS series (its (i)
                  grid), so all 6 slots share origin, spacing and the 130 mm crop;
                - trilinear across slice gaps; out-of-slab pixels black;
                - right knees flipped by the cut plane.
              - **Manifest probe (no pixels):**
                - image conventions are uniform per plane on the 40 studies;
                - 218 / 4407 studies lack at least one plane (they need a fallback grid);
                - 343 / 20130 series skip the 130 mm crop.
          - **Noise-floor note (pending (b)):**
            - Every olinguito verdict so far is fold 0 / seed 2026 against ONE markhor draw.
            - The same-seed one-fold floor is ~0.0044, but markhor's own seed-to-seed spread on fold 0 is unmeasured. On
              fold 2, seeds 2026 and 2027 differed by 0.0272 (plateau lottery).
            - Until `markhor-s2` reports, a delta vs 0.8417 smaller than ~0.03 is not separable from seed variance.
            - Judge `dibbler-s2` against `markhor-s2`, not against 0.8417.
    - **OPEN items (coordinator ~16:5x):**
      - **`addax` (ii):** reslice every series into ALL THREE canonical planes (the true common cut, with stripe
        artefacts). addax (i) failed; the code and the validated reslice geometry are in
        `scripts/lift3d_addax_reslice.py`.
      - **`dhole` waits for tenrec's LB** (trained 3D head on lifted wmil maps; needs nested inner folds).
      - `zorilla` (margay at 3e-3) and the kagu promotion remain paused.
  - Then merge into `models/markhor-cv5` / `models/kagu-cv5` (rank-pooled OOF). Report vs `wmil-mlp-cv5` and
    `binturong-cv5`, plus the OOF blend with binturong-cv5 (weights 0.1–0.5) and the residual correlation.
  - **markhor-cv5 MERGED (08:30):** CV **0.8348 ± 0.0132**, OOF 0.8346, hard 0.6583, typical 0.8495.
    - Seeds: f0 2026, f1 / f2 / f3 2027 (stall rule; f2 post hoc), f4 2026.
    - vs wmil −0.0272 and vs binturong −0.0314, below on all 5 folds. Residual correlation with binturong 0.864.
    - **Blend with binturong-cv5:** w 0.2 +0.0059 CV (5/5 folds, hard −0.0008); w 0.3 +0.0066 (5/5, hard −0.0044).
    - Transparency variant `markhor-cv5-f2seed2026`: CV 0.8294; blend w 0.3 +0.0058.
    - Caveat: cross-family diversity blends have not transferred to LB before, and the 3D-family proxy→LB offset is
      unmeasured.
    - Checkpoints: `models/markhor-cv5/checkpoints.json`. `kagu-cv5` follows the stall tests.
  - The kit agent builds Kaggle inference from `src/lift3d/*` + token-cache meta/`pca.npz` + the `best.pt` files.
    Checkpoint paths must not be renamed.
- Running: promotions ∥ `margay` (fold 0, lr 1.41e-4) → gated `zorilla` (margay at 3e-3; held until the promotions
  finish if margay slowed them ≥ 10 %). quoll-f2 finished 06:02, markhor-f2-s2 06:12.
  - The first margay launch crashed at ep8 on a report bug (`run_report.verdict()` on a null-loss skipped-step row).
    It is fixed, the partial run is at `outputs/lift3d/margay_crash_ep8/`, and margay was relaunched cleanly at 06:07
    by `outputs/lift3d/queue_margay_zorilla.sh` (zorilla after it).
- **`kagu` (coordinator, 2026-09-14 03:5x) = markhor with ONLY the 16³ readout (top-128 of 4,096).**
  - Settings: markhor's full regularisation (token drop 0.1, slot drop 0.15, jitter ×1), lr 3e-3, head ×1, fold 0,
    60 epochs, patience off, seed 2026. **Control: `markhor`.**
  - Why: it splits bongo, which tangled the readout change with the halved regularisation.
  - It runs **in parallel with markhor-f2**, launched 03:56:51 by `outputs/lift3d/launch_kagu.sh`, log
    `outputs/lift3d/kagu.log`.
  - Contention check after 4 kagu epochs:
    - markhor-f2 took 79 s per epoch alone, then 94 / 108 s while kagu started up and `verify_fusion_package.py`
      (another lane, ~12 cores) was running, then 81 / 67 s.
    - kagu itself runs at 67 s per epoch; the card is at 11.2 GB.
    - No degradation beyond the 40 % limit once start-up ended, so both keep running.
  - kagu runs at nice 15, not 10: the launcher shell inherited nice 5, and a non-root renice back to 10 was denied.
    This does not affect results. Restart it at 10 only if asked.

**Tuned-alike control + queue consolidation (coordinator, 2026-09-13 23:1x; user can veto):**
- **`pudu` = quoll with ONLY OneCycle max_lr 3e-3.** Fold 0, 60 epochs, patience off, seed 2026. It exists because
  markhor showed the range test under-picks max_lr, so the geometry control has to be tuned the same way before a
  geometry value is quoted.
- **Queue:** one waiter, `outputs/lift3d/queue_after_tamaraw.sh` (PID 1552284). It replaces the three chained waiters
  (1385911 / 1449967 / 1457770, all verified killed) and runs
  `tamaraw` rerun (running) → **`pudu`** → `bongo` → fold-2 pair → `margay` pipeline.
  - Each arm is skipped if its `fold_done.json` exists, so nothing launches twice.
  - It refuses to overwrite `tamaraw-partial-ep14`.
- **Fold-2 lr rules, decided at launch and logged in `arm_queue.log`:**
  - 3D fold-2 arm = the best of markhor (3e-3) / tamaraw (1e-3) if it is ≥ anoa + 0.004 (so `markhor-f2` unless
    tamaraw beats 0.8417).
  - `quoll-f2` lr = whichever of quoll (8.9e-4) / pudu (3e-3) scored higher on fold 0, any margin.
- **When pudu finishes:** geometry value = best 3D arm − best quoll-family arm (overall / hard / per-study median /
  per label), next to anoa − quoll (+0.0167). **DONE 2026-09-14: +0.0334** (see the fold-0 results block).
  Decision logged 02:14:50: `markhor-f2` at 3e-3, `quoll-f2` at 3e-3.
- **GPU guard:** `scripts/lift3d_gpu_guard.py` restarted (PID 1552438) with `--match` covering every lift3d / margay
  trainer, so pudu, quoll-f2 and margay get the same 470 s rule (8/60 → 15/60) as the 3D arms.
  - **Exited 2026-09-14 03:45:29**, because binturong-f134 finished (CV 0.8607 ± 0.0064). No trainer was paused at
    exit. The remaining arms run without a duty cycle unless a new GPU job needs protecting.
- **margay's lr** still comes from its own range test; by the lesson above, treat that as a floor.
- **`zorilla` = margay with ONLY max_lr = max(3e-3, 3 × margay's range-test lr)** (coordinator, 2026-09-13 23:2x).
  - The direct high-side run for margay: fold 0, 60 epochs, patience off, same guard, then probes.
  - Queued by a second waiter, `outputs/lift3d/queue_zorilla.sh`. It waits for the main queue to exit (margay is its
    last step), re-checks margay parity, computes the lr from `lr_range_margay_analysis.json`, logs it, and skips
    with a reason if margay never reached its lr analysis.
  - **margay's reading (PCA loss vs readout loss) uses the better of margay / zorilla; both are reported.**
- **`bongo` REDEFINED before it ran** (coordinator, 2026-09-13 23:4x). The original was anoa + fixes at anoa's lr
  2.3e-4, which markhor showed is too low, so it would have measured changes against a mistuned base.
  - **New bongo** = **markhor + 16³ readout (top-128 of 4,096) + regularisation halved** (token drop 0.05, slot
    drop 0.075, grid jitter ×0.5).
  - max_lr 3e-3, pct_start 0.15, **head lr ×1**. The ×10 head group was a low-lr fix and would put the head at 3e-2.
  - **Control: `markhor` (0.8417).**
  - It is still a "does anything beyond lr help" probe with two changes; split only if it helps.
  - Its lr follows the 3D lr decision (markhor 3e-3 unless the tamaraw rerun beats it → 1e-3), computed right after
    pudu and logged.
  - The queue waiter was replaced, not edited: `queue_after_tamaraw_v2.sh`, with zorilla re-chained on the new PID.
  - **Finished 2026-09-14:** 0.8400 @ep34, −0.0016 vs markhor, hard −0.0266. Not split (it did not help); see the
    fold-0 results block.

**Next steps approved by the coordinator 2026-09-13 21:3x (user can veto before ~02:00):**
1. **Fold-2 confirmation**, queued by a waiter (PID 1449967) that starts after `bongo`.
   - `anoa-f2` (3D lift, lr 2.3e-4), then `quoll-f2` (no geometry, lr 8.9e-4). Same configs, seed 2026, 60
     epochs, patience off, same GPU rules.
   - The waiter's lr rule: if `markhor` (3e-3) or `tamaraw` (1e-3) beats anoa's fold-0 0.8169 by ≥ 0.004, the 3D
     fold-2 run uses the best such lr and is named `<arm>-f2`. The decision is logged in
     `outputs/lift3d/arm_queue.log`.
   - It tests whether the fold-0 geometry gain (+0.0167, hard +0.0238) holds on fold 2.
2. **`margay` = PCA-128 tokens through pangolin's window-MIL readout** (separates PCA loss from readout loss).
   - Pangolin's head exactly: LayerNorm → Linear(C→256) → GELU; slot embedding; meta MLP (4 → 64 → 256);
     Dropout 0.2; mlp window head (256 → 256 → 12); top-32 mean window probability; max over series. Windows are
     k_train 4 (jittered) / k_eval 6 triplets, sampled by pangolin's own `load_triplets` rule over the production
     `n_distinct`. Each window's centre 2D-cache index → DICOM slice (`lift3d.window_coords`) → that slice's
     24×24 PCA-128 tokens.
   - Only the token source changes: C = 128 PCA vs 768 frozen tokens.
   - **Parity gate before any training:** margay's head, loaded with pangolin's `best.pt` weights and fed
     pangolin's own 768-d patch tokens (hooked from pangolin's forward on a small val subset), must reproduce
     pangolin's outputs.
   - Then an LR range test, then fold 0 at its own lr, queued after `quoll-f2`.
   - **Reading:** near pangolin (0.834) → the per-token top-k readout (quoll's) is the loss. Near quoll (0.80) → the
     PCA compression is.
   - **Known confounds, stated up front:**
     - (a) pangolin trained with image-level affine augmentation; cached tokens cannot be augmented that way.
     - (b) pangolin's triplets are adjacent 2D-cache band slices (they can skip a DICOM slice on long series),
       while the PCA tokens come from DICOM-adjacent triplets.
     - (c) the PCA-128 tokens were dumped with no augmentation.
   - **Parity gate: PASS** (2026-09-13, `scripts/lift3d_margay_parity.py`, `outputs/lift3d/margay_parity.json`).
     - (a) Window sampler == `load_triplets` centre channel: 0 mismatches over n_distinct 1–24, k 4/6, jitter
       off/on.
     - (b) `WindowReadoutNet(768)`, loaded with pangolin's `best.pt` head and fed pangolin's own patch tokens
       (4 fold-0 val studies, 18 series × 6 triplets), reproduces pangolin's study logits with max |diff| **0.0**.
     - (c) Diagnostic: pangolin's live 768-d tokens projected with the PCA basis vs the cached PCA-128 tokens at
       the mapped DICOM slices: cosine median **1.0000** (p05 0.9999), relative L2 median 0.3 %.
     - 98.2 % of pangolin's 2D triplets are DICOM-adjacent, so confound (b) is small. Confound (c) is nil beyond
       the PCA projection itself.
     - Remaining real difference besides the token width: no image augmentation.
   - Trainer: `scripts/train_margay_folds.py`, a separate script so the queued lift3d arms keep an untouched
     trainer file. Queued after `quoll-f2`: LR range test → `lift3d_lr_range_analyze.py --sensitivity` (median of
     5 settings) → fold 0 at that lr, 60 epochs, patience off → probes.

From markhor on, every epoch row in `fold0_curve.jsonl` also logs collapse diagnostics:
- `val_logit_std_mean` / `_min` / `_per_label`: std of the val logits per label. It shrinks toward 0 if the model
  settles at the label mean.
- `gnorm_median` / `gnorm_p95` / `gnorm_nonfinite` / `clip_rate`: pre-clip gradient norms of that epoch.

anoa predates this: its gradient norms are in `fold0_steps.jsonl`, and its spread is only `pred_std`
(probabilities), so its logit spread is computed post hoc from `preds_val.csv` for the comparison.

Deferred, named so they are not re-proposed as new: **`hutia`** (PETR-style patient-coordinate embedding
on window tokens), **`babirusa`** (training-free lift of wmil window logits, cross-plane consensus
score → Gate #0).

Every arm: seed 2026, frozen `cache/folds_k5_reporthash.csv`, targets `report_labels_v2` + gold via
`dualstage.data.load_targets` (gold w=3.0, else 0.25 + 0.75·conf). No Qwen-mix labels anywhere.

## 3. Conventions — the contract every step shares

### 3.1 Series, slots, side
- Slot series = `rsna_baseline.data.pick_slots(annotate(walk("train_series")), plane_map)` under
  `RULES_NATIVE` (no slot fallback). Side = `lat_of(hdr)` (tag first, geometry fallback, 20 mm dead
  zone). **Never recompute side elsewhere** — `lift3d.geometry.study_laterality` is viewer-only and can
  differ near the dead zone.
- Unresolved side (`None`) → not mirrored, in both branches, exactly as the 2D cache does.

### 3.2 Image preprocessing (must match `read_slot` so both branches see the same pixels)
Per series: rescale slope/intercept → decode failures filled from the nearest decoded slice →
**percentile window computed over the SAME padded 24-slice index list `read_slot` uses**
(`np.unique(linspace(lo, hi, 24))` + repeat-last padding, band 0.20–0.80) → 130 mm pixel-centre crop
(`want = round(130/px)`, `px = PixelSpacing[0]`, applied only if `16 < want < min(R, C)`; otherwise the
whole, possibly non-square image is resized) → bilinear resize to 336² (`align_corners=False`) → uint8.
Laterality: right knee → coronal/axial horizontal flip; sagittal slice order reversed.

### 3.3 Encoder input
Triplet centred on every DICOM slice k: channels `(k−1, k, k+1)`, edge-replicated; for a right-knee
sagittal series `(k+1, k, k−1)` (= the 2D rule's reversal). Tokens are stored **indexed by the
original DICOM slice k** (never reversed), so geometry lookups stay in DICOM order.

### 3.4 Canonical grid
- Reference slot priority: SAG_FLUID_FS, SAG_FLUID_NOFS, SAG_T1, COR_FLUID_FS, COR_T1, AX_FLUID_FS.
- Axes: the reference series' `(r, c, n)`, assigned to `U≈+x (L)`, `V≈+y (P)`, `W≈+z (H)` by the
  largest |dot| with the patient axes (3×3 assignment), sign so the dot is positive; `W = U × V`.
- Centre: mean over present slots of each series' crop centre `P(mid slice, R//2, C//2)`.
- 32³ voxels at 4.5 mm → 144 mm cube (covers the 130 mm crop). Voxel centre
  `P(i,j,k) = centre + ((i,j,k) − 15.5)·4.5·(U,V,W)`.
- **Mirror**: right knee → flip the voxel array along the U index. Derivation (M = diag(−1,1,1),
  `M(a)×M(b) = −M(a×b)`): the canonical frame of the mirrored knee is `(M(−U), MV, MW)`, so sampled
  points are `centre − i·U + j·V + k·W`, i.e. the U index reversed. Exact at any obliquity for placement.
  Known residual: a flipped oblique coronal/axial image is mirrored about its own column axis, not
  the patient sagittal plane — token CONTENT is rotated by 2θ in-plane (θ median ~8°); placement is exact.

### 3.5 Voxel → token coordinates (per slot)
1. `(s, row, col) = geom.patient_to_index(P)` — `s` fractional DICOM index (uneven spacing honoured).
2. Crop/resize: `y = (row − r0 + 0.5)·336/h − 0.5`, `x = (col − c0 + 0.5)·336/w − 0.5`
   with `r0 = R//2 − want//2`, `h = 2·(want//2)` (or `r0 = 0, h = R` when the crop is skipped); same for x.
3. Right knee and plane ∈ {Coronal, Axial}: `x = 335 − x`.
4. Token units: `ty = (y + 0.5)/14 − 0.5`, `tx = (x + 0.5)/14 − 0.5` (valid −0.5…23.5).
5. `F.grid_sample` on the `(64, S, 24, 24)` token volume, trilinear, `align_corners=False`,
   normalised `g = (t + 0.5)/N·2 − 1` for `t ∈ {s, ty, tx}`, `N ∈ {S, 24, 24}`. Valid mask = all three in [−1, 1].

## 4. Steps

### S1 — Manifest (CPU, ~10 min est.)
- Code: `src/lift3d/manifest.py`, `scripts/lift3d_manifest.py`.
- Output `cache/lift3d_manifest/`: `series.parquet` (study, slot, series_uid, side, plane, ordered
  files, n_slices, r/c/n, IPP per slice, spacing, R, C, want/r0/c0/h/w, band index list) + `meta.json`.
- **Accept**: the 20,130 slot-series match the keys of `cache/slice_order.json`, and orders match that
  file on 100 % of series; side counts match the `lat_of` log line of the 2D cache build.

### S2 — Preprocessed slice cache (CPU lane, decode is the long pole)
- Code: `scripts/cache_lift3d_slices.py` → `cache/lift3d_slices_336/slices.u8` memmap
  `[678,385, 336, 336]` = **76.6 GB**, per-series row offsets in the manifest. Laterality applied (§3.2).
  Decoded ONCE, shared by `tamaraw` and `sifaka` dumps.
- Measure first on 100 studies, extrapolate, then run all (est. 1–2 h with threads; unmeasured).
- **Accept (parity)**: for 50 studies × 6 slots, the 24 band slices taken from this cache and ordered as
  the 2D cache orders them are **bit-identical** to `cache/dualstage_24sl_336px` (≤1 grey level allowed
  only if bilinear-resize numerics differ; any larger diff = bug, stop).

### S3 — Frozen token dump + PCA (GPU, when free)
- Encoder: timm `vit_base_patch14_dinov2.lvd142m`, `img_size=336`, pretrained, eval, fp16 autocast;
  patch tokens from `forward_features(x)[:, 1:]` (24×24×768; no register tokens in lvd142m).
- PCA: fit on 2 M tokens sampled from 400 training studies (seed 2026) → 64 components; save
  `pca.npz` + explained variance. Label-free, fixed at deployment → no label leakage; stated.
- Output `cache/lift3d_tokens_dinob_pca64/tokens.f16` `[678,385, 24, 24, 64]` = **50.0 GB** + meta.
  Also keep the 768-d per-series token MEAN (`series_mean768.npy`) for the PCA-loss check.
- Compute est.: 678 k images, ~15–25 min on a free RTX 5090 (unmeasured — time 5,000 first).
- **Accept**: explained variance reported; logistic probe on per-slot mean tokens, 64-d vs 768-d, fold 0:
  gap ≤ 0.005 AUC, else raise to PCA-128 (100 GB).

### S4 — Lift module + geometry validation BEFORE any learning (CPU)
- Code: `src/lift3d/lift.py`: `canonical_frame(manifest_study)`, `voxel_centres()`,
  `token_coords(slot, P)` (§3.5), `lift(tokens_by_slot, coords) -> (C, 32,32,32), mask`, plus rigid
  jitter for training (rotation about W ±8°, translation ±4 mm, scale ±5 %).
- **Intensity-lift test**: run the SAME `lift` on raw S2 pixels (1 channel) instead of tokens.
  - Numeric: NMI between SAG_FLUID_FS and COR_FLUID_FS lifted volumes (voxels both cover) at the true
    geometry vs a wrong-study control, 200 studies. **Accept**: true > control on ≥ 95 % of studies.
  - Mirror: in the viewer/video, render the 3 central canonical cuts for 8 left + 8 right knees;
    fibular head and MCL must sit on the same side of the volume for all 16.
  - Extend `scripts/viz_alignment_viser.py` with a "lifted volume" layer (canonical cuts in the scene)
    rather than a new page.
- A failure here is a pipeline bug, never evidence against the idea.

### S5 — Gate #0 on lifted features (CPU, minutes)
- Embeddings, no training: (a) **geometry**: per slot, PCA-64 tokens lifted then 4³ adaptive average
  pool → 6 × 64 × 64 = 24,576-d; (b) **no geometry**: per-slot mean token → 384-d.
- Run `scripts/gate0_residual.py` (ridge on wmil-mlp-cv5 OOF residual, fold-aware, shuffled control;
  thresholds as NEXT_STEPS_3d: PASS gap > 0.01, borderline 0.003–0.01) on both; write embeddings in the
  format its loader reads.
- Use: ranks S6/S7 effort and tells whether spatial pooling adds residual signal over (b). **Not a kill
  gate** — a 3D CNN can extract structure a ridge on pooled features cannot; report and continue.

### S6 — Trainers + plumbing / forensics (GPU, small)
- Code: `src/lift3d/net3d.py`, `scripts/train_lift3d_folds.py` — fork of the `train_vjepa_folds.py`
  contract: weighted BCE-with-logits, AdamW lr 1e-3 onecycle, wd 0.02, AMP + GradScaler, clip 5, val
  macro AUC every epoch, val-optimal `fold{k}/best.pt`, patience 10, 60 epochs, batch 16 studies,
  `fold{k}_curve.jsonl` appended per epoch, `fold{k}/preds_val.csv`, `oof.csv`, `scores_folds.json`,
  fold-level resume via `fold_done.json`, imports `thread_guard` then `monitor_hook`.
- `tamaraw` net: per-slot `Linear(64→32)` + slot embedding (32, added) → concat 6×32 + 6 masks + coverage
  count = 199 ch @32³ → Conv 1³ →64 → 2×ResBlock3d(64) → stride-2 →96@16³ 2×RB → stride-2 →128@8³ 2×RB
  (GroupNorm 8, GELU) → Conv 1³ →12 voxel logits → masked top-16 of 512 mean per label. ≈3.4 M params;
  activations ~4 MB/study at stage 1 (fp16). Aug: grid jitter (S4), slot dropout p 0.15, token dropout 0.1.
- `quoll` net: same adapter + slot embedding → per-token MLP(32→64→12) → per-slot top-k mean
  (k = 1.2 % of the slot's tokens) → max over slots. Aug: slot dropout 0.15, token dropout 0.1.
- `report.html` per the vizu run-report spec from the curve JSONL (note: `wmil-mlp-cv5` has none — this
  trainer must emit its own).
- **nn-forensics before any verdict, each reported with which check cleared it**:
  component overfit (64 studies → train AUC ≥ 0.98), gradient norm into adapter + stem each step,
  loss scale vs label weights, collapse probe (per-label prediction std on val), **geometry-shuffle
  probe** (eval with another study's coordinates: `tamaraw` should drop, `quoll` unchanged),
  slot-drop probe per slot, eval-path check (val preds through the exact inference function).

### S7 — `tamaraw` + `quoll` screens (GPU)
- Fold 0 both → report train / val / best-epoch / last-epoch / curve shape / hard / typical.
- Promotion: `tamaraw − quoll ≥ +0.005` on fold 0 → folds 0,2; positive on fold 2 → 5 folds (both arms).
  Borderline (within 2× the 0.0044 noise) = inconclusive, not dead.
- Always also report `tamaraw` vs wmil-mlp and the residual correlation of `tamaraw` OOF with wmil OOF
  (decorrelation = its value for `serow` / `takahe`).
- Est. epoch cost unmeasured; guess 1–2 min/epoch (token read ~11 MB/study + lift + CNN).

### S8 — `sifaka` (after `tamaraw` plumbing is proven)
- For each fold k: encoder = DINOv2-B with `models/wmil-mlp-cv5/fold{k}/best.pt` weights, all 4407
  studies, same S2 slices, PCA-64 fit on fold-k TRAIN studies only → `cache/lift3d_tokens_wmilf{k}_pca64/`
  (5 × 50 GB = 250 GB; PCA-32 halves it). **A fold-k cache is used only by the fold-k model** (its
  train studies were seen by that encoder → train metric inflated, val honest). Same net/protocol as `tamaraw`.

### S9 — Window → patient coordinates for the 2D branch (CPU; needed by `takahe`)
- Code: `src/lift3d/window_coords.py`: (study, slot, cache index t, triplet, patch r,c) → DICOM
  (s, row, col) → patient → canonical grid coordinates. Read `dualstage/v2data.load_triplets` and
  `dualstage/data.sample_indices` for the exact triplet → cache-slice map at k_eval=6; cache index →
  DICOM index via the padded band list, reversed for right-knee sagittal; patch → pixel by inverting §3.5.
- **Accept**: for 20 random windows, re-render the window's 14×14 pixels from DICOM via this mapping
  and match the 2D cache crop (bit-identical after the same resize); plot window centres in the viewer.

### S10 — `serow` (K2) → `takahe` (K1) (GPU)
- **`serow` = K2 (cheap first)**: warm start wmil-mlp fold k + `tamaraw` fold k; `tamaraw`'s masked voxel logits join
  the bag as a 7th member of the max; train head + 3D branch 10 epochs, encoder frozen.
- **`takahe` = K1 (main)**: each window token `h` (after `proj`, d_model) gets `h + Linear_zero(f)`, where `f` =
  trilinear sample of `tamaraw` stage-2 features (96 ch @16³) at the window's canonical position (S9).
  Init 2D from `wmil-mlp/fold{k}/best.pt` (bit-exact start), 3D from `tamaraw/fold{k}/best.pt`.
  Phase A 10 epochs: fusion linear + window head only. Phase B 30 epochs: + encoder last 6 @ 8e-6,
  3D branch @ 1e-4. Screen fold 0 vs **0.8649**, then fold 2 vs **0.8747**.
- Forensics specific to fusion (DPT-style "ignore the new stream" risk): fusion-linear weight norm and
  gradient per epoch, **3D-swap probe** (feed another study's volume at eval → Δ AUC), **3D-zero probe**,
  and per-study deltas vs wmil with most-helped / worst-hurt studies named before any verdict.
- Precedent to keep in mind: warm-started `T1b-warm` read +0.0015 (inside noise) — a warm start that
  stays near the control is expected in phase A; phase B is the real test.

### S11 — Deployment cost (before anything is proposed for submission; user submits)
- Extra encoder load: ≈154 triplets/study (all slot slices) vs 36 for wmil at k_eval=6 → ~4.3× encoder
  images, plus decoding all slices instead of 24/slot. Measure per-study wall-clock locally, project to T4
  with the measured constants in CLAUDE.md (23 s/member ready, 83 ms/study-window).
- Efficiency track: +0.001 AUC ≈ 72 s of total runtime. Cheaper variants to cost out: every 2nd slice
  (≈77/study), 224 px tokens (8.1 mm pitch). Accuracy track: must stay well under the 9 h limit.

## 5. Per scored run (no exceptions)
`LEADERBOARD.md` row (train / per-fold / CV ± sd / OOF rank-pooled / hard / typical) → `EXPERIMENTS.md`
entry (arm name ↔ config diff, token cache + PCA version, label set, seed, code) →
`uv run python scripts/register_folds.py models/<arm> --campaign lift3d --note "..."` → `report.html` →
exact run ID + URL in chat → memory if a lesson emerged. Neutral and negative runs stay registered.

## 6. What would change the plan (falsifiers → next formulation, not kills)
- S4 intensity-lift fails → geometry/mapping bug; fix before any training.
- `tamaraw ≤ quoll` on folds 0 and 2 with forensics cleared → lifting frozen pretrained tokens adds no
  spatial signal. Next: `sifaka` (task-tuned tokens), then **resliced input** (resample images into the
  canonical frame before encoding so token content is also canonically oriented — removes the 2θ residual).
- `takahe` (K1) flat with fusion weights ≈ 0 and 3D-swap Δ ≈ 0 → the 2D branch ignores the stream. Next:
  auxiliary BCE on the 3D branch's own study logits during fusion, or scheduled 2D-window dropout.

## 7. Budget
| item | disk | compute (est. unless marked) |
|---|---|---|
| S2 slices u8 | 76.6 GB (71.3 GiB) | **measured 2026-09-13: 13.4 min** full build, 12 CPU processes, 822 slices/s |
| S3 tokens PCA-64 (`tamaraw`/`quoll`) | 50.0 GB | 15–25 min GPU |
| S8 tokens ×5 (`sifaka`) | 250 GB (125 at PCA-32) | 5 × S3 GPU |
| training | — | fold screen ~1–2 h per arm |
Disk free 774 GB → everything fits; `sifaka` caches can be deleted after its verdict.

## 8. Lanes / order
- **CPU now**: S1 → S2 (measure 100 studies first) → S4 intensity-lift test → S9.
- **GPU when free** (check `nvidia-smi` / `monitor.py`, shared with the user's other jobs): S3 → S5 (CPU)
  → S6 forensics → S7 fold 0 `tamaraw` ∥ `quoll` → ladder → S8 → S10 `serow` (K2) → `takahe` (K1) → S11.

## 9. Open decisions (defaults above apply unless the user overrides)
1. Token source order: frozen first (`tamaraw`), fine-tuned second (`sifaka`) — both are in the plan.
2. PCA-64 (default) vs 128 — decided by the S3 probe gap.
3. All slices (default) vs every 2nd slice — decided after S11 costs.
4. Keep `quoll` as the geometry control (recommended; without it `tamaraw` vs wmil is a cross-family,
   frozen-vs-finetuned comparison that cannot isolate what the lift adds).

## Submission kit — markhor / kagu standalone + binturong blend (built 2026-09-14; NOT uploaded, NOT submitted)

In short: the 3D arms can now run on Kaggle straight from DICOM. On fold 0 the packaged path reproduces the cached
tokens bit for bit and training's predictions to about 1e-5. The kit is ready for the 5-fold checkpoints:
re-package, re-verify, rebuild.

**Code** (additive; `models/*` and the lift3d training modules / trainers untouched)
- `src/lift3d/infer3d.py` (test-time path) imports the training modules:
  - `manifest.read_series_headers` / `_native_order` / `band_indices` / `crop_params`: the manifest row rule, with the
    2D order rule standing in for `slice_order.json`;
  - `slice_cache.process_series`;
  - `data3d.build_index` (the `study_frame` mixed-position rule) and `StudyTokens(train=False)` over an in-memory
    token array;
  - `net3d.lift_batch` + `TamarawNet`, with autocast fp16 on CUDA.
- Only `triplet_index` and the encoder call are re-stated, because they live in `scripts/lift3d_dump_tokens.py`. The
  verifier asserts `triplet_index` equals the script's and that the tokens are bit-identical.
- Deviation: a slot-series whose pixels are absent is dropped from the lift. There were 0 such series in training.
- Members are averaged as per-member pct ranks over the whole test set.
- `src/dualstage/kaggle_v2.py`: `predict_systems(cache_builder=None)`. None keeps `build_cache`, unchanged.
  `Lift3DSystem.cache_builder` cuts the 2D cache from the 3D decode.
- `scripts/package_lift3d_weights.py`, `scripts/verify_lift3d_package.py`, `scripts/make_lift3d_submission_kit.py`.

**Weights datasets** `outputs/kaggle_submission/weights_{markhor,kagu}/`: fold 0 now, 0.36 GB each; about 0.42 GB with
five folds.
- `<arm>_fold{k}.pt`: 15 MB each.
- `dinov2_vitb14_336.safetensors`: 344 MB. timm lvd142m created at img_size 336, loaded with `pretrained=False`.
- `pca.npz`, `NOTICE.txt`.
- `manifest.json` (kind `lift3d`): pixel rules and lift constants, checked against the code at runtime; encoder and
  member fingerprints.

**Parity gate, fold 0** (`verify_lift3d_package.py --device cuda --enc-batch 48 --tf32 1`; 16 seeded held-out
studies; torch peak 1.42 GB, 2.02 GB per nvidia-smi including the CUDA context):

| check | markhor | kagu |
|---|---|---|
| manifest rows vs `cache/lift3d_manifest` (71 series: uid, side, crop, order, IPP, axes, band) | exact | exact |
| frames (slots kept / dropped, centre, axes, side) vs `build_index` on the cache | exact | exact |
| decoded pixels vs S2 cache | 0 of 271,853,568 differ | 0 differ |
| 2D cache from the shared decode vs `dualstage_24sl_336px` (+ mask, n_distinct) | 0 bytes differ, equal | same |
| tokens vs PCA-128 cache (2,408 slices) | bit-identical | bit-identical |
| probabilities vs `preds_val.csv`: mean / max \|Δp\|, Pearson | 8.6e-6 / 5.8e-5, 0.9999999988 | 1.3e-6 / 7.2e-6, 0.99999999997 |

- Both preds files pair with their checkpoints: AUC 0.8417 / 0.8429 equals the holdout.
- Manifest scalars match the values the build wrote. Training read them with pandas' default float parser, which is
  at most 2.2e-16 relative off (one ulp on `slice_gap`).
- markhor's larger max (5.8e-5), with bit-identical tokens, comes from the net path. The likely cause is lift batch 4
  here vs eval batch 16 in the trainer; not measured.
- JSON: `outputs/kaggle_submission/verify_{markhor,kagu}_cuda.json`.

**Numerics findings** (they explain the residuals and set the defaults; diagnostics in `verify_lift3d_diagnostics/`)
- fp16 GPU kernels depend on batch size. Rebuilding the dump's exact batches of 48:
  - with TF32 (the dump's setting): tokens bit-identical;
  - TF32 off: relative L2 2.8e-4;
  - batch 16: 2.5e-3 to 6e-3.
  So `infer3d` encodes in batches of 48 and pads the last partial batch. A study's tokens then don't depend on its
  neighbours.
- At batch 16, kagu's probabilities moved mean 1.5e-4 / max 9.2e-4 (Pearson 0.9999996), while the lift+net control
  stayed at 1.3e-6. That is the order of deviation to expect from a T4's own fp16 kernels. It is not measured on a
  T4.
- CPU fp32, 2 studies: mean 5.6e-4 (token precision; control 5.8e-5). CPU is a fallback, never the deploy path.
- The encoder fingerprint is computed with TF32 forced off. TF32 moves the fp32 sum by 3.7e-4 relative.

**Notebook smoke** (code-dataset copy, CPU, the 3 local test studies)
- Standalone markhor: 3 rows, 0 nulls.
- Shared decode == `build_cache` byte for byte: 48.8 M bytes, mask and n_distinct equal.
- binturong ×5 ranks via the shared decode are identical to those via `build_cache`.
- `predict_blend` equals the manual blend; submission 3 rows, 0 nulls.

**Notebooks** (T4 pinned, discovery mounts, no internet, titles slugify to ids)
- `notebook_markhor` and `notebook_kagu`: the arm alone, no TTA.
- `notebook_binturong-kagu`: blend = (1 − W3D) · binturong member-rank mean + W3D · 3D member-rank mean.
  - W3D = 0.5 until the OOF sweep reports.
  - A study without a 3D prediction keeps its binturong rank.
  - `--blend-arm` defaults to the higher shipped-fold cv_mean: kagu on fold 0 by +0.0012, which is inside noise.
    Re-pick after five folds.
  - No blend + TTA notebook (budget, below).

**Runtime projection** (T4, 1,322 studies; NOT measured on Kaggle). Kaggle anchors: full 2D decode ≈ 1,758 s; wmil T4
fp32 ≈ 19.9 ms/image; 5090→T4 ≈ ×5.0. Local measurements were taken on a card shared with three markhor folds and
margay.

| component | local | T4 projection |
|---|---|---|
| decode every slot slice + headers | 3D/2D work 1.20 (1 thread each, 55 series interleaved) | 1.20 × 1,758 s ≈ 35 min |
| DINOv2-B fp16, 150.5 images/study | 732 img/s fp16 vs 218 fp32 (×3.36) | 19.9 ms ÷ 2–3.4 → 20–33 min |
| coordinates (CPU) | 35 ms/study | ~1.5 min |
| lift + 5 nets (GPU) | 19 + 16 ms/study | ×5 → ~4 min |

- **3D ×5:** ≈ 1.0–1.25 h. ×1 costs almost the same, because decode and encoder dominate.
- **binturong ×5 no-TTA + 3D ×5 blend:** ≈ 3.6–3.8 h with the shared decode; 4.1–4.3 h without.
- **Blend + binturong TTA:** ≈ 8.0–8.3 h. Over TIME_BUDGET 8 h, so not shipped.
- **T4 GPU memory for the blend:** about 10–11 GB of 15 (binturong ×5 fp32 + encoder at batch 48 fp16 + nets).
  Projected, not measured.
- **Efficiency track:** 3D ×5 costs about 15–30 min more than wmil ×1.

**3D TTA: tested 2026-09-14 (coordinator-approved), SHIPS as `diag3`.** Script: `scripts/lift3d_tta_eval.py`; result:
`outputs/lift3d/tta_eval.json`.
- **Views** (`infer3d.TTA_VIEWS`, the code the notebooks run): identity, +2.25 mm and −2.25 mm (half a voxel) along the
  canonical (U, V, W) diagonal. Same tokens, grid moved; probabilities averaged.
- **Rule, fixed before running:** ship `diag3` only if its macro AUC beats no-TTA on markhor f0, markhor-f2-s2 f2 and
  kagu f0. Evaluated on cached tokens over the full val folds, with the trainer's eval.
- **Sanity:** the identity view reproduces `preds_val` to ≤ 9.1e-5.

| run | no TTA | diag2 (id, +h) | diag3 (id, ±h) | diag3 hard / typical |
|---|---|---|---|---|
| markhor fold 0 | 0.8417 | 0.8418 (+0.0002) | 0.8421 (**+0.0004**) | +0.0012 / +0.0003 |
| kagu fold 0 | 0.8429 | 0.8435 (+0.0006) | 0.8437 (**+0.0008**) | +0.0010 / +0.0010 |
| markhor-f2-s2 fold 2 | 0.8522 | 0.8528 (+0.0006) | 0.8533 (**+0.0011**) | +0.0011 / +0.0013 |

- **Reading:**
  - The gains are small but positive on every run and on both cohorts.
  - Three views beat two on every run, which is the variance-reduction pattern. That is the mechanism that has
    transferred to this LB before; model diversity has not.
  - Each gain is well inside the ~0.0044 between-seed noise for one fold. The evidence is the paired comparison on the
    same model, not the size of any one number.
  - kagu has one fold.
- **Notebooks:** `notebook_markhor-tta`, `notebook_kagu-tta`, and `notebook_binturong-kagu-tta` (binturong no-TTA +
  kagu diag3).
- **CPU smoke** (code-dataset copy, 3 test studies): diag3 vs none mean |Δp| 8.8e-3, Pearson 0.9992; submission 3
  rows, 0 nulls.
- **Runtime:** two extra views add lift + 5 nets on the GPU and coordinates on the CPU, about +0.45 s/study on a T4,
  i.e. **+~10 min**.
  - 3D ×5 + TTA ≈ 1.2–1.4 h.
  - binturong ×5 no-TTA + 3D ×5 TTA ≈ 3.8–4.0 h, under the 8 h budget.
  - Projected, not measured on Kaggle.

**When the five folds finish** (`models/markhor-f{1,3,4}`, `models/kagu-f{1..4}` from `queue_promote_cv5.sh`):
```
PYTHONPATH=src uv run python scripts/package_lift3d_weights.py --system markhor --fold-ckpt 0=models/markhor/fold0/best.pt \
    1=models/markhor-f1-s2/fold1/best.pt 2=models/markhor-f2-s2/fold2/best.pt 3=models/markhor-f3-s2/fold3/best.pt 4=models/markhor-f4/fold4/best.pt
PYTHONPATH=src uv run python scripts/package_lift3d_weights.py --system kagu --fold-ckpt 0=models/kagu/fold0/best.pt \
    1=models/kagu-f1/fold1/best.pt 2=models/kagu-f2/fold2/best.pt 3=models/kagu-f3/fold3/best.pt 4=models/kagu-f4/fold4/best.pt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/verify_lift3d_package.py --pkg outputs/kaggle_submission/weights_markhor --device cuda --enc-batch 48 --tf32 1
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/verify_lift3d_package.py --pkg outputs/kaggle_submission/weights_kagu --device cuda --enc-batch 48 --tf32 1
uv run python scripts/make_lift3d_submission_kit.py --blend-arm <better 5-fold arm> --w3d <OOF sweep weight>
```
- Verification is per fold, about 40 s of GPU each. Then `kaggle datasets version` if fold 0 was already uploaded.
- markhor fold list, coordinator 2026-09-14: folds 0 and 4 on seed 2026 (`models/markhor`, `models/markhor-f4`); folds
  1, 2 and 3 on seed 2027 (`-s2`). The training-signal stall rule restarted folds 1 and 3; fold 2 is `markhor-f2-s2`
  (0.8522). **Build the final command from the list the 3D agent confirms at merge** (~08:35 markhor, ~11:40 kagu),
  not from the lines above.
- Uploads and submissions: the coordinator, after the 5-fold packages verify.

### markhor ×5 — packaged, verified and smoked (2026-09-14, NOT uploaded)
- **Package** `outputs/kaggle_submission/weights_markhor/` (0.42 GB), from the merge list in
  `models/markhor-cv5/checkpoints.json`: f0 `models/markhor`, f1 `markhor-f1-s2`, f2 `markhor-f2-s2`,
  f3 `markhor-f3-s2`, f4 `markhor-f4`. All are TamarawNet topk 16, readout 8, c_tok 128, loaded strictly.
  Holdouts 0.8417 / 0.8128 / 0.8522 / 0.8292 / 0.8382.
- **Parity, all five folds** (`verify_lift3d_package.py --device cuda --enc-batch 48 --tf32 1`; 16 held-out studies
  per fold vs that fold's own `preds_val.csv`; gates mean < 1e-5, max < 1e-4; torch peak 1.42 GB):

| fold | mean \|Δp\| | max \|Δp\| | Pearson | tokens | manifest / frames / pixels / 2D cache | pass |
|---|---|---|---|---|---|---|
| 0 | 8.6e-6 | 5.8e-5 | 0.9999999988 | bit-identical (2,408 slices) | exact (272 M px) | ✅ |
| 1 | 5.7e-6 | 2.5e-5 | 0.9999999995 | bit-identical (2,597) | exact (293 M px) | ✅ |
| 2 | 8.4e-6 | 6.1e-5 | 0.9999999987 | bit-identical (2,354) | exact (266 M px) | ✅ |
| 3 | 6.0e-6 | 3.3e-5 | 0.9999999993 | bit-identical (2,399) | exact (271 M px) | ✅ |
| 4 | 8.5e-6 | 3.6e-5 | 0.9999999989 | bit-identical (2,376) | exact (268 M px) | ✅ |

  Every fold's `preds_val.csv` pairs with its checkpoint and was unchanged during the run. JSON:
  `outputs/kaggle_submission/verify_markhor_cuda.json`.
- **Notebooks** (coordinator spec):

| notebook | what | projected T4 (1,322 studies, NOT measured) |
|---|---|---|
| `notebook_markhor` | markhor ×5, no TTA | ~1.0–1.2 h |
| `notebook_markhor-tta` | markhor ×5, diag3 | ~1.2–1.4 h |
| `notebook_binturong-markhor` | binturong ×5 no-TTA + markhor ×5 no-TTA, W3D 0.2 | ~3.6–3.8 h |
| `notebook_binturong-markhor-tta` | binturong ×5 no-TTA + markhor ×5 diag3, W3D 0.2 | ~3.8–4.0 h |

- **W3D = 0.2 comes from the OOF sweep** (`outputs/lift3d/cv5_report_markhor.json`): CV 0.8721, +0.0059 over binturong
  on 5/5 folds, hard cohort −0.0008 (flat). w0.3 gains +0.0066 but costs the hard cohort −0.0044.
- **Blend arithmetic matches the OOF definition** (`lift3d_cv5_report.py`: per label, (1−w)·rank(binturong) +
  w·rank(markhor), pandas pct ranks over the scored studies):
  - Every member is pct-ranked per label over ALL test studies.
  - Ranks are averaged within each system, then weighted.
  - The system means are not re-ranked.
  - **Fixed on the way:** binturong's `kaggle_v2` path ranked each member within 384-study chunks, which is a different
    ranking on the hidden test's four chunks. `predict_systems(rank_scope="all")` now keeps raw probabilities and ranks
    once. The default stays "chunk", so earlier notebooks are unchanged. `predict_blend` passes "all".
  - Checked: binturong ranks identical at chunk = 1 and chunk = 384 under "all"; under "chunk" at chunk = 1 every rank
    collapses to 1.0.
- **Smoke:** each notebook's own cell was executed on CPU on the 3 local test studies. The only edits were the local
  mount base. `markhor` 3 rows / 0 nulls (283 s); `markhor-tta` 3 / 0 (265 s); `binturong-markhor` 3 / 0 (829 s);
  `binturong-markhor-tta` 3 / 0 (1,054 s). None was the 0.5 benchmark.
- **Stale on disk:** `weights_kagu` (fold 0 only), `notebook_kagu*` and `notebook_binturong-kagu*` date from the fold-0
  build. Do not push them; rebuild when kagu ×5 merges
  (`make_lift3d_submission_kit.py --arms kagu --blend-arm kagu ...`).

### `notebook_wmil-tta-markhor` — best-LB 2D + markhor ×5 (built 2026-09-14, user request via coordinator; NOT uploaded)
- **What:** wmil ×5 + TTA, the same `rsna-knee-wmil-weights` dataset and `kaggle_v2` TTA policy as `notebook_wmil-tta`
  (56129528, LB 0.942), plus markhor ×5 without TTA.
- **Blend:** 0.8 · wmil-TTA member-rank mean + 0.2 · markhor member-rank mean, every member ranked over all test studies
  (`predict_blend(..., tta=True)`, `rank_scope="all"`).
  - W3D 0.2 is the coordinator's OOF sweep: CV 0.8737 vs 0.8679, +0.0058, 5/5 folds, hard +0.0005.
  - Unlike the 0.942 submission, which ranked per chunk, ranking is global: the audit expects about +0.001 from that
    alone.
- **Built by:** `make_lift3d_submission_kit.py --arms markhor --blend-arm markhor --blend-2d wmil --blend-2d-tta
  --blend-2d-hours 4.1 --only-blend --w3d 0.2`. The pushed markhor notebooks were not rewritten (mtimes checked).
- **Checks** (code-dataset copy, CPU, 3 local test studies):
  - the wmil path's 2D inputs from the shared decode == its own `build_cache` (0 of 48,771,072 bytes differ; mask and
    n_distinct equal, under wmil's pixel group);
  - 5/5 wmil member fingerprints ok;
  - `wmil: TTA on -> 2 views [k=10/none, k=6/shift_uint8]`;
  - executing the notebook cell gives 3 rows, 0 nulls, not the benchmark (642 s CPU).
- **Projected T4 runtime** (1,322 studies, NOT measured): **~4.6–4.8 h**, under TIME_BUDGET 8 h.
  - wmil ×5 + TTA ≈ 4.1 h: 1.8 h no-TTA, of which ~0.49 h is decode; model part 1.31 h × 2.75.
  - Shared decode +0.1 h.
  - markhor encoder + lift + nets 0.43–0.64 h.

### tenrec notebooks — `notebook_wmil-tenrec3`, `notebook_wmil-tenrec-band` (built 2026-09-14; NOT uploaded)
- **Path** (`src/lift3d/infer_tenrec.py`), per wmil member k:
  - k6 readout;
  - per-patch logits on the variant's slices (every 3rd / band) via the babirusa dump's forward;
  - `lift3d_babirusa_consensus.study_features`;
  - fold-k tenrec head (C = 0.01).
  Then per-member pct ranks over all test studies, averaged.
- **Datasets:** `rsna-knee-wmil-weights` (unchanged), `rsna-knee-tenrec-weights` (`weights_tenrec/`: heads_step3.npz,
  heads_band.npz, manifest; 165 kB), `rsna-knee-code`. The code dataset now carries `infer_tenrec.py` plus verbatim
  copies of the consensus and stack scripts at `src/`.
- **Head choice: per-fold heads, head k ↔ member k.**
  - It is the exact scored predictor, so it can be gated against the OOF.
  - All heads were fit on single-model out-of-fold maps, matching a member on unseen studies.
  - A full-data refit is unscored (it could be screened later as a variant).
  - The step3 / band heads were refit and reproduce the recorded per-fold AUCs exactly.
- **Parity, 5/5 folds × both variants** (16 held-out studies per fold): head vs tenrec OOF mean |Δp| 4.9e-8 – 2.0e-7,
  max ≤ 5.4e-6.
  - The residual comes entirely from per-slice logits: fp32 at another batch size, stored fp16.
  - k6 input ≤ 1.8e-7. Features ≤ 1.6e-5. Presence identical.
  - JSON: `outputs/kaggle_submission/verify_tenrec_cuda.json`.
  - The GPU runs went above the 2 GB limit (1.99 GB torch reserved; 2.95 GB per nvidia-smi during timing).
- **Projected T4:** step3 **~5.1 h**, band **~6.3 h**, both under 8 h (`outputs/kaggle_submission/tenrec_timing.json`).
  - Local member cost: k6 0.084–0.093 s/study, step3 dump 0.195 s, band dump 0.300 s.
  - The k6 T4 anchor (0.714 s/study-member) is itself a projection.
  - Local dumps ran at chunk 8, deploy uses chunk 48, so the dump share is likely overstated.
- **Smoke:** both notebooks give 3 rows / 0 nulls, 5/5 wmil fingerprints.
- **Caveats:**
  - Proxy→LB transfer for a stacker over the same model's outputs is unknown.
  - Efficiency track: both variants cost several hours.

## 10. Further next steps: make the slots' tokens agree (user-requested 2026-09-13, NOT started)

### Measured motivation: frozen tokens of the same point disagree across planes
The viewer is `scripts/viz_lift3d_tokens_viser.py` (native token maps at their DICOM pose + lifted 32³ cuts,
per slot). The metric is the median per-voxel cosine of two slots' 128-d lifted tokens over voxels both cover.
- Setup: 40 six-slot studies (the 3 viewer examples + 37 random, seed 0), frozen PCA-128 cache, `lift.study_frame` + `lift.lift_study`, right knees un-mirrored.
- Control: slot B's volume rolled 4 voxels (18 mm) on all axes. Ceiling: a slot vs itself 1 voxel (4.5 mm) apart.

| pair type | pairs | same voxel | 18 mm-shift control |
|---|---|---|---|
| same series, 4.5 mm apart (ceiling) | each slot | 0.924–0.933 | – |
| same plane, similar contrast | SAG_FLUID_NOFS–SAG_T1 | **0.935** | 0.177 |
| same plane, fat-sat vs not | SAG_FLUID_FS–SAG_{FLUID_NOFS,T1}, COR_FLUID_FS–COR_T1 | 0.698–0.733 | 0.163–0.198 |
| **different plane, same sequence (fluid FS)** | SAG–COR, SAG–AX, COR–AX FLUID_FS | **0.249–0.429** | 0.055–0.117 |
| different plane and sequence | e.g. AX_FLUID_FS–SAG_T1 | 0.151–0.454 | 0.072–0.131 |

- **Reading:**
  - **Placement is right:** same-voxel agreement is 3–4× the shifted control.
  - **Plane is the dominant difference:** a token describes a patch cut in its own plane, and ViT tokens carry context from the whole slice.
  - **Fat-sat contrast is second.**
  - The 3D CNN therefore has to learn cross-plane correspondence; it cannot simply read agreement.
- **Not an offset:** a per-series constant explains 8 % of lifted-token variance (IQR 7–8 %), and per-series centring moves the cross-plane mean only 0.33 → 0.39.
- **Not duplicate series:** no slot pair shares a `series_uid` (e.g. 0 of 377 SAG_FLUID_NOFS–SAG_T1).
- **The metric becomes a reusable script:** turn it into `scripts/lift3d_slot_agreement.py` (fold-aware study selection, JSON out). It is the acceptance test of every arm below, so a scratch probe is not enough.

### Arms (names checked unused 2026-09-13)
| arm | what | its control | cost |
|---|---|---|---|
| **`olinguito`** | label-free cross-plane alignment: a small projection trained so the same voxel from different slots maps to similar vectors (contrastive) | anoa / quoll on the raw PCA-128 tokens | cached tokens only; minutes to ~1 h GPU |
| **`addax`** | reslice before encoding: resample each series into canonical-grid planes, then DINOv2, so tokens of a point describe the same cut | anoa on the current cache | new slice + token caches (≈ S2 + S3 again, larger) |
| **`dhole`** | trained 3D head on the lifted 12-label window-MIL patch-probability maps (trained successor of the deferred `babirusa`) | wmil-mlp-cv5 fold k; `babirusa` Gate #0 first | ~9.4 GB map cache; fine-tuning cost set by the leakage rule below |
| `sifaka` (already §2/S8) | fine-tuned tokens | tamaraw | S8 |

**`olinguito` — label-free cross-plane alignment.**
- **Model:** per-slot `Linear(128→d)` + a shared MLP, d = 64, output L2-normalised. Lift unchanged.
- **Loss:** InfoNCE over voxels covered by ≥ 2 slots.
  - Positive: the same voxel from another slot of the same study.
  - Negatives, both needed:
    - (a) the other slot ≥ 18 mm away in the same study, which stops smooth-local-texture matching;
    - (b) the same grid voxel in a DIFFERENT study, which blocks a positional shortcut ("where in the grid/image am I").
  - Add a VICReg-style variance + covariance term so the projection cannot collapse.
- **Fit data:** fold-k training studies only (label-free, but this mirrors deployment on unseen test images).
- **Acceptance, all on held-out studies:**
  - (1) cross-plane same-voxel cosine up from 0.25–0.43 toward the same-plane level (~0.7);
  - (2) the 18 mm-shift control stays ≤ ~0.2 and same-voxel-other-study stays low;
  - (3) the diagnostic content survives: the S3 logistic probe on per-slot mean tokens must not drop below PCA-128's 0.7832 on fold 0.
- **Known risk:** alignment can erase contrast information that is diagnostic (effusion on fat-sat). If probe (3) drops, feed `concat(aligned, raw)` to the 3D net instead of replacing.
- **Then:** anoa and quoll on the aligned tokens, fold 0, same lr protocol → ladder.

**`addax` — reslice before encoding** (was the unnamed "resliced input" in §6; now motivated by the plane effect above).
- **Method:** resample each series' preprocessed volume into slices parallel to the canonical U, V and W planes (the grid's own orientation), then run DINOv2 and lift as today.
- **Trade-off:** through-plane resolution. Slices are 3.3–3.6 mm apart (tail 7.7 mm), so a sagittal series resliced coronally shows interpolation stripes that are out of distribution for DINOv2.
- **Variants, cheapest first:**
  - (i) reslice only into each series' NEAREST canonical plane. This removes obliquity (the 2θ residual, median ~8°) with little blur.
  - (ii) reslice into all three canonical planes: a true common cut, with stripe artefacts.
- **Acceptance:** the §10 agreement table rises for cross-plane pairs; then anoa on addax tokens vs anoa.

**`dhole` — lift the fine-tuned model's 12-label patch-probability maps.**
- **Why:** "probability of finding X here" should mean the same in every plane, which the frozen tokens do not.
- **Order:**
  - (1) `babirusa` first (already deferred in §2): dump the wmil-mlp-cv5 fold-k per-patch 12-label logits for every slice. That is ≈ 678 k × 576 × 12 × fp16 ≈ 9.4 GB, about 20 min per fold on a free GPU. Lift them, compute a training-free cross-plane consensus score, and run Gate #0 on the wmil OOF residual.
  - (2) Only if that passes: a small 3D CNN on the lifted 12-channel maps.
- **Stacking-leakage rule, decide before running:** fold-k maps on fold-k training studies are in-sample (train AUC ~0.95), unlike its held-out maps.
  - Clean: nested inner folds, ~4 fine-tunes per outer fold. This is required for any number compared against anything.
  - Allowed only as a screen labelled LEAKY: standard OOF stacking.
  - Alternative that lowers overconfidence: lift the penultimate 256-d window features (compressed) with noise.
- **Expect** a higher residual correlation with wmil than anoa (0.875), since these are its own outputs. The value would come from cross-plane consensus, not from a new error structure.

**Order (proposal):**
1. `lift3d_slot_agreement.py` (CPU)
2. `olinguito` (cheap, existing cache)
3. `babirusa` Gate #0
4. `addax` (i)
5. `dhole` / `addax` (ii), depending on the results above

### (c) `olinguito` retrain with harder negatives — PLAN (coordinator 2026-09-14 ~17:5x)
Runs only after the (b) seed-2027 replicates report, and only if (b) says the channels are not simply noise.
- **Why:**
  - olinguito's criterion (b) moved the wrong way. Same-voxel OTHER-study cosine rose 0.18–0.20 → 0.41–0.42, while
    same-study same-voxel rose 0.31 → 0.69–0.71. Part of what it aligns is shared anatomy / grid position ("where in
    the knee am I"), not study-specific content.
  - tucotuco and dibbler (concat, 11–15 % of adapter weight energy) lost 0.027 / 0.021 on fold 0 seed 2026. MCL was
    the worst label both times.
- **Gate from (b) (proposal):** compare dibbler-s2 − markhor-s2 (seed 2027) with dibbler − markhor (seed 2026, −0.0210).
  - Both ≤ −0.004 → the channels hurt consistently and the representation is the suspect → run (c).
  - The seed-2027 pair within ±0.004 of 0, or positive → the seed-2026 loss is not separable from plateau-lottery
    noise → (c) is not motivated by these runs; report and ask.
- **Change (one variable vs olinguito fold 0):** make type-(b) negatives (same voxel, different study) harder and more
  numerous.
  - (1) Memory bank of the previous N = 8 batches, giving ~8× the other-study negatives. Draw them at the same grid
    voxel AND its ±1-voxel neighbours (hard: same anatomy, different knee).
  - (2) Type-(b) negatives weighted ×2 in the InfoNCE denominator, or a margin term (other-study cosine ≤ 0.2).
  - (3) Optional, as a separate sub-variant: centre the projected tokens by the batch mean at each grid voxel before the
    loss, so a shared positional component cannot lower it.
  - Kept: type-(a) negatives (same study, ≥ 18 mm), VICReg, d = 64, τ = 0.1; fit on fold-0 train studies only.
- **Acceptance before any 3D run** (held-out studies, `scripts/lift3d_slot_agreement.py --transform`):
  - (a) cross-plane same-voxel ≥ 0.6 (olinguito 0.69–0.71);
  - (b) other-study same-voxel ≤ 0.25 (olinguito 0.41–0.42, raw 0.18–0.20);
  - 18 mm control ≤ 0.2;
  - (c) S3 probe with concat ≥ 0.7832 (olinguito concat 0.7860).
- **Then:** the dibbler recipe (zero-init concat, ×23, fold 0) on the new projection, at seed 2026 and 2027. Ladder vs
  the same-seed markhor (0.8417 / markhor-s2), +0.004.
- **Name:** a fresh rare-animal name at launch, checked against models/, outputs/smoke_runs/ and the docs.
- **Cost:** ~1 h GPU for the projection retrain and ~1 h per 3D run.
