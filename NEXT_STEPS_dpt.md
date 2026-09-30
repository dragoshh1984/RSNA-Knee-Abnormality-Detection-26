# NEXT_STEPS — Dense Prediction Transformer as a neck (2.5D + DINOv2)

> **CAMPAIGN CLOSED 2026-09-08.** DPT does not help this task, and the mechanism is measured
> rather than assumed. The one apparent positive lead was falsified by its own 5-fold OOF.
> Full record below; everything after section 0 is the original pre-run design doc, left intact.

---

## 0. FINAL RESULT — everything negative

### 0.1 DPT is a SUBSTITUTE for the CLS readout, not an addition

| run | fold-0 | note |
|---|---|---|
| base control (2 seeds) | 0.8481 | reproduced the reference to -0.0017 at the identical peak epoch |
| **DPT decoder ALONE** (phase A, `--cls-off 1`) | **0.8473** | **matches the baseline with the CLS token switched off entirely** |
| m1-attn (DPT + CLS, 2 seeds) | 0.8488 | +0.0007 |
| phase B (pre-trained DPT + CLS) | 0.8514 | +0.0026 vs base |
| **phase B, NO DPT — same 2nd phase** | **0.8528** | **+0.0040** — the control that killed it |

DPT's measured contribution against its own control: **-0.0014**. The +0.0026 was the second
fine-tuning phase, not the decoder — its control scored higher on overall, hard AND typical.

**Why:** the decoder standing alone equals the whole model. Both paths read the same information
out of the same encoder, so keeping both costs parameters and buys nothing.

### 0.2 The nulls were a COLD-START artefact, not redundancy-by-construction

`f = f + dpt_gate * branch_proj(decoder_out)` — one learnable scalar.

| decoder at init | scalar outcome |
|---|---|
| random (m1-attn x2 seeds, 60 ep) | ~0.001 throughout |
| random, forced to 0.1 on live taps 9-12 | 0.100 -> 0.017 -> 0.005 -> **0.002** in THREE epochs |
| **pre-trained** (phase B, 3 independent runs) | **held at 0.57-0.82** |

A randomly initialised branch gets muted before it can become useful. Fix that and the optimiser
keeps it. It still does not help — but for the better-understood reason in 0.1.

### 0.3 Tap ablation: a ~1-minute check that predicted a ~6-hour result

Post-hoc zeroing on the branch-alone checkpoint (`dpt_tap_ablation.py`, no retraining):

| arm | tap6 | tap8 | tap10 | tap12 |
|---|---|---|---|---|
| m1-attn | -0.0003 | +0.0004 | -0.0042 | **-0.0273** |
| m1-lse | -0.0018 | -0.0022 | -0.0030 | **-0.0129** |
| m1-mean | -0.0002 | -0.0000 | -0.0067 | **-0.0084** |

3/3 arms: only the deepest tap matters. Multi-layer fusion -- DPT's entire premise -- was never
used. The prediction "decoder arms land near a0 (+0.0008)" was recorded BEFORE they ran;
m1-attn came in at **+0.0007**. **Run this before any future dense-neck idea.**

### 0.4 The one apparent lead — FALSIFIED by its own 5-fold OOF

Second-phase fine-tune (`models/v2dinobase-phase2-cosine/`): reload each fold's
`v2-dinobase-frozen6` checkpoint, train again with a decay-only cosine schedule at `lr_new 3e-4`.

Fold-0 2-seed screen said **+0.0040 / +0.0044** — both seeds agreeing. The 5-fold OOF:

| | baseline | phase-2 | delta |
|---|---|---|---|
| CV | 0.8534 +- 0.0102 | **0.8526 +- 0.0084** | -0.0008 |
| **OOF (4407)** | 0.8532 | **0.8523** | **-0.0009** |
| hard (441) | 0.6760 | **0.6813** | +0.0053 |
| typical | 0.8684 | 0.8689 | +0.0005 |

Both OOFs recomputed with identical rank-normalisation. **The baseline hard recomputes to 0.6760,
not the 0.6695 quoted in CLAUDE.md** -- that older figure used a different method, and using it
would have inflated the tail delta to +0.0118.

**Per-fold delta is perfectly monotone in starting-checkpoint quality:**

| fold | start | after | delta |
|---|---|---|---|
| 1 | 0.8378 | 0.8398 | **+0.0020** |
| 0 | 0.8505 | 0.8516 | +0.0011 |
| 4 | 0.8542 | 0.8535 | -0.0007 |
| 3 | 0.8546 | 0.8518 | -0.0028 |
| 2 | **0.8697** | 0.8663 | **-0.0034** |

It rescues under-trained checkpoints and damages well-trained ones -- a diagnostic that some fold
models are slightly under-trained, not a technique. **A two-seed single-fold screen with BOTH
seeds agreeing gave the wrong sign.** Fold 0 simply had the most room. Strongest justification yet
for the full-OOF rule.

### 0.5 Cheap-arm screen results (14-run screen, 9 completed before priorities changed)

| arm | s2026 | s2027 | mean | delta | hard mean | delta hard |
|---|---|---|---|---|---|---|
| base control | 0.8488 | 0.8473 | 0.8481 | -- | 0.6732 | -- |
| a0-spatial-attn | 0.8521 | 0.8455 | 0.8488 | +0.0008 | 0.6823 | +0.0091 |
| a1-multicls | 0.8506 | 0.8482 | 0.8494 | +0.0013 | **0.6919** | **+0.0186** |
| a2-posk | 0.8465 | not run | -- | -0.0023 (s1) | 0.6726 | -0.0006 |
| m1-attn (full DPT) | 0.8490 | 0.8485 | 0.8488 | +0.0007 | 0.6862 | +0.0130 |

Nothing cleared the +0.003 bar. **`a1-multicls`'s hard-cohort gain (+0.0186, both seeds above both
control seeds, spread 0.0017 vs the control's 0.0085) is still unexplained** -- its gate sat at
~0.002 throughout, so a branch contributing nothing moved the hardest studies by 0.019. The
shuffled-tap control (same architecture, intermediate taps replaced by noise) would separate
content from regularisation. Not run.

Also note the hard-cohort numbers split largely **by seed, not by arm** -- every s2026 arm lands
at ~0.691, s2027 arms scatter 0.674-0.691 -- so 79 studies is too few to arbitrate. `a1` is the
only arm high on both.

---

## 0.6 THREE LEARNING-RATE FAILURES, ALL OURS -- the most transferable lesson

Twice a project default was on the verge of being recorded as a negative result about the idea.

1. **`lr_new 1e-3` collapsed phase A.** Loss 0.4607 -> 0.4843, train AUC 0.7916 -> 0.5922,
   held-out 0.7552 -> **0.5904**, all worsening together, at exactly the OneCycle peak
   (881 steps/epoch x 60 epochs x pct_start 0.15 = **epoch 9.0**). At 3e-4 the same run reached
   **0.8473**. We nearly concluded "the DPT decoder cannot solve this task alone".
2. **OneCycle is the wrong SHAPE for `--init-from`.** It ramps the LR *up* from an already-converged
   checkpoint. Phase B degraded at both 1e-3 and 3e-4; epoch 1 (the untouched checkpoint) stayed
   the best epoch in both runs. Added `--lr-schedule {onecycle,cosine,flat}`.
3. **`cosine` still starts at full LR.** OneCycle divides the peak by 25 at step 0, so it happens
   to start gently; cosine applies 3e-4 immediately and cost 0.022 of loss on epoch 1. Both point
   at the same number: the LR that preserves a converged checkpoint here is **~1e-5**, not 3e-4.

**Rule for CLAUDE.md:** `lr_new 1e-3` is calibrated for small new heads. It is wrong for (a) a
multi-million-parameter decoder that is load-bearing, and (b) fine-tuning any converged checkpoint.
Evidence preserved on disk: `models/dpt-twophase/*-COLLAPSED/`, `*-DEGRADED/`.

## 0.7 Four harness bugs found and fixed during the run

1. **Tap ablation measured nothing** -- it retrained with a tap zeroed, in the stage-2 config where
   train AUC is pinned at 1.0000 by the CLS shortcut. First two runs returned delta 0.0000 and the
   other 38 would have too (~2.8 h for forty zeros). Retraining also asks the wrong question: the
   decoder reroutes through the remaining taps. Replaced with post-hoc zeroing on the stage-1
   checkpoint, ~1 min for all four taps.
2. **Hard cohort silently empty.** `cache/hard_cohort_ids.json` is a DICT (`{"ids": [...441...],
   "source_run", "rule", "frozen"}`); `set(json.load(...))` yielded the four KEY names, `.isin()`
   matched nothing, and the hard column would have been blank for all 14 runs with no error.
3. **Curve files concatenate.** The trainer opens `fold<N>_curve.jsonl` in APPEND mode, so a re-run
   into an existing dir merges runs and epoch numbers restart at 1 -- it read "97 epochs, best
   0.9463@53" for 40 stale + 57 live epochs. `_last_run()` now splits on the final `epoch == 1`.
4. **Resume detection keyed on the wrong file.** `preds_val.csv` is rewritten on every new best, so
   a run killed at epoch 2 looked complete. Now keys on `scores_folds.json`, written once at the end.

## 0.8 Methodology notes worth carrying forward

* **Peak-vs-peak is a noisy statistic; report the epoch-matched mean beside it.** `a1`'s provisional
  delta moved +0.0018 -> -0.0010 -> +0.0004 -> +0.0013 across four checks of the SAME two runs,
  purely from which epoch won the max. That swing is the entire promotion bar.
* **Late-epoch epoch-matched deltas flatter every arm**, because the control degrades faster
  post-peak than the arms do. Seen in all four arms at ~ep22.
* **Patience can be gamed by noise:** `a1-s2027` ran 40 epochs at train 0.9868+ because late
  held-out jitter kept manufacturing marginal new bests. A minimum-improvement threshold
  (e.g. 0.0005) would fix it. NOT applied mid-campaign -- changing the stopping rule would break
  comparability with runs already banked.
* **Pairing verified empirically:** gated arms reproduce the control to 4 decimals for their first
  1-2 epochs (gate starts at 0), so any later difference is attributable. `a2-posk` has no gate and
  diverges from epoch 1, as expected.
* **Run the potentially-falsifying control BEFORE the confirming one.** The no-DPT second-phase
  control took 10 minutes to invalidate a result that would otherwise have cost 3.5 h to "confirm".

---

> **PAUSED 2026-09-07 09:55 at the user's request.** All jobs killed, GPU free. Resume with the
> commands in §0. 7 of 14 screen trainings done; 11 gate trainings + 3 tap ablations banked.

---

## 0. RESUME HERE

```bash
# finish the screen (7 runs left: a2-posk s2027, m1-attn x2, m1-lse x2, m1-mean x2) ~9 h
uv run python scripts/dpt_screen.py --arms a0-spatial-attn,a1-multicls,a2-posk,m1-attn,m1-lse,m1-mean
# completed runs are auto-reused; --dry-run first to confirm what would run
uv run python scripts/dpt_screen.py --report-only   # re-table what is already on disk

# then finish the plumbing gate for the M2/M3 arms (~2 h, reuses the 11 banked runs)
uv run python scripts/dpt_gate.py
```

## 0.1 RESULTS SO FAR — fold 0, 2 seeds, paired against a re-run control

Control reproduces the reference to **-0.0024** (0.8481 vs 0.8505), peak epoch 15 both times.
Baseline is intact, so every delta below is trustworthy. **Seed floor measured: 0.0015.**
Promotion bar +0.003. **Nothing has cleared it.**

| arm | s2026 | s2027 | mean | delta | hard (s2026/s2027) | delta hard | verdict |
|---|---|---|---|---|---|---|---|
| `base` control | 0.8488 | 0.8473 | **0.8481** | - | 0.6775 / 0.6690 = 0.6732 | - | reference |
| `a0-spatial-attn` | 0.8521 | 0.8455 | 0.8488 | **+0.0008** | 0.6911 / 0.6736 = 0.6823 | **+0.0091** | inconclusive |
| `a1-multicls` | 0.8506 | 0.8482 | 0.8494 | **+0.0013** | 0.6927 / 0.6910 = 0.6919 | **+0.0186** | inconclusive; TAIL REPRODUCED |
| `a2-posk` | 0.8465 | (pending) | - | -0.0023 (s1) | 0.6726 (s1) | -0.0006 | inconclusive |

**The one signal that reproduced: `a1-multicls` on the hard cohort.** Both its seeds (0.6927,
0.6910) are the top two of all seven completed runs and sit above BOTH control seeds, with a
tighter spread (0.0017) than the control's own (0.0085). `a2-posk` did NOT move the tail
(0.6726 vs control 0.6732), which rules out "any perturbation moves a noisy 79-study metric".

Caveats that keep it suggestive rather than established: n=79 (fold 0 holds 18% of the
441-study cohort), and the mechanism is unexplained -- `a1`'s gate sat at ~0.002 all run, so a
branch contributing almost nothing shifted the hardest studies by 0.019. **Regularisation is
the live alternative; the shuffled-tap control separates it.**

**OPEN DECISION FOR THE USER:** promote `a1-multicls` to a full 5-fold + OOF run on TAIL
grounds (~7 h) despite a flat +0.0013 overall? That is the only way to see all 441 hard studies.

## 0.2 Gate findings (plumbing, not results)

* **Tap ablation, 3/3 arms agree: taps 6 and 8 contribute NOTHING.** Post-hoc zeroing on the
  branch-alone checkpoints: `m1-attn` tap6 -0.0003 / tap8 +0.0004 / tap10 -0.0042 /
  **tap12 -0.0273**; `m1-lse` -0.0018 / -0.0022 / -0.0030 / **-0.0129**; `m1-mean` -0.0002 /
  -0.0000 / -0.0067 / **-0.0084**. Multi-layer fusion -- the thing DPT exists to provide -- is
  not being used. Next placements to try: `--dpt-taps 9,10,11,12` (all deep) or
  `--dpt-taps 0,2,4` (frozen early blocks, where DINOv2's SSL features are untouched).
* **Gate collapse is universal on 32 studies** (a0 -0.000, a1 +0.003, m1-attn +0.000) -- expected,
  since the CLS shortcut memorises the subset outright. Meaningful only in the screen.
* **Branch-alone fitting capacity ordered as the mechanism predicts**: lse 0.9889 > attn 0.9847 >
  mean 0.9489 (all 120 ep). Memorisation capacity, NOT generalisation.
* **The 0.99 gate bar was miscalibrated for decoder arms** -- set on `a0`, which pools 768-d
  PRETRAINED tokens through 1.2M params, vs a 128-d randomly-initialised decoder bottleneck.
  Both decoder arms ran the full horizon and landed under it; the correct reading is "plainly
  trained", not "failed". Bar not retro-fitted.

## 0.3 PREDICTION ON RECORD (made before the decoder arms ran)

The tap ablations predict `m1-attn` / `m1-lse` / `m1-mean` will land **close to `a0`**, because
only tap 12 carries weight and the fusion is unused. `a1-multicls` -- built from exactly the dead
intermediate layers -- was predicted weakest of the cheap three and came in at +0.0013 overall
with a gate pinned at ~0.002 across both seeds. If the decoder arms also land flat, tap ablation
is validated as a **~1-minute post-hoc screen predicting a ~3-hour two-seed result**, which is
worth more to the campaign than any single arm.

## 0.4 Harness bugs found and fixed during the run

1. **Tap ablation measured nothing** -- it retrained with a tap zeroed, in the stage-2 config
   where train AUC is pinned at 1.0000 by the CLS shortcut. First two runs returned delta
   0.0000, and the other 38 would have too (~2.8 h for forty zeros). Retraining also asks the
   wrong question: the decoder reroutes through the remaining taps, hiding the tap's
   contribution. Replaced by `scripts/dpt_tap_ablation.py` -- post-hoc zeroing on the stage-1
   branch-alone checkpoint, ~1 min for all four taps.
2. **Hard cohort silently empty.** `cache/hard_cohort_ids.json` is a DICT (`{"ids": [...441...],
   "source_run", "rule", "frozen"}`); `set(json.load(...))` yielded the four KEY names, `.isin()`
   matched nothing, and the hard column would have been blank for all 14 runs with no error.
3. **Curve files concatenate.** `train_v2_folds` opens `fold<N>_curve.jsonl` in APPEND mode, so
   re-running into an existing dir merges runs and epoch numbers restart at 1. A `_last_run()`
   helper now splits on the final `epoch == 1`, and `launch()` deletes stale curves.
4. **Resume detection was wrong** (fixed at pause): `launch()` treated `preds_val.csv` as the
   completion marker, but `save_fold_artifacts()` rewrites it on every new best, so a run killed
   at epoch 2 looked finished. Now keys on `scores_folds.json`, written once at the end.
   The partial `a2-posk-s2027` (2 epochs) was deleted so it re-runs clean.

## 0.5 Methodology notes worth carrying forward

* **Peak-vs-peak is noisy; report the epoch-matched mean beside it.** `a1`'s provisional delta
  moved +0.0018 -> -0.0010 -> +0.0004 -> +0.0013 across four checks on the SAME two runs, purely
  from which epoch won the max. That swing is the entire promotion bar.
* **Late-epoch epoch-matched deltas are biased upward for every arm**, because the control
  degrades faster post-peak than the arms do. Seen in all three cheap arms at ~ep22.
* **Patience can be gamed by noise**: `a1-s2027` ran 40 epochs at train 0.9868+ because late
  held-out jitter kept manufacturing marginal new bests. A minimum-improvement threshold
  (e.g. 0.0005) would fix it -- NOT applied mid-campaign, since changing the stopping rule would
  make later arms non-comparable with the ones already run.
* **The pairing is verified empirically**: arms with a gate reproduce the control to 4 decimals
  for their first 1-2 epochs (gate starts at 0), so any later difference is attributable.
  `a2-posk` has no gate and diverges from epoch 1, as expected.

---

Status **2026-09-06**: fully implemented, CPU-smoke-verified, **nothing has been run on GPU**.
The box was busy (11.8 GB of 32.6 GB on the RTX 5090 held by four of the user's own processes),
and the user's instruction was "implement only, I'll tell you when the PC is free".

Resume by running the gate, then the screen. Both are launchers; both take `--dry-run`.

```bash
uv run python scripts/dpt_gate.py   --dry-run     # print every command, run nothing
uv run python scripts/dpt_gate.py                 # ~4 h: plumbing gate, all 13 arms
uv run python scripts/dpt_screen.py --arms a0-spatial-attn,a1-multicls,a2-posk   # ~10 h
uv run python scripts/dpt_screen.py               # ~44 h: every arm, 2 seeds, fold 0
uv run python scripts/dpt_screen.py --report-only # re-table whatever is already on disk
```

---

## 1. What this is, and what it is not

DPT (Ranftl et al., ICCV 2021) exists to turn ViT tokens into a **per-pixel** map. This task has
12 binary labels per **study** and no dense target at all, so the decoder cannot do the job it
was designed for. It is used here as a **neck**, for one concrete reason:

> `v2model.StudyNetV2` keeps only the **final-layer CLS token**. `self.encoder(x)` is timm's
> `forward_head` with `global_pool='token'`, so all **576 patch tokens are discarded** and no
> intermediate layer is ever touched (`v2model.py:229`, and a repo-wide grep for
> `get_intermediate_layers` hits only the old EfficientNet path).

So there is an unused spatial channel and an unused set of depths. Reassemble+Fusion consumes
both at once. That is a **weaker claim than the paper's**, which is why the cheap
single-ingredient controls exist and screen first.

### Two facts that reframed the design

* **The existing attention is over DEPTH, not space.** `TripletAttentionPool` softmaxes over the
  K triplets (`attn` is `(N, K)`), so the `attention-inspect` finding — that the most
  concentrated slots are the least study-specific, "a fixed take-the-last-triplet habit" —
  measures *slice selection*, not in-plane localisation. **It does not rule out localisation
  arms.** An earlier claim in this session that it did was wrong in kind.
* **The triplet pool is ORDER-BLIND.** `pos_k=0`, `pool.pos` absent from the checkpoint. Nothing
  in the head knows the slice order or spacing. "2.5D" is currently 2D-with-extra-samples. That
  hole is arm `a2-posk`, costs nothing, and is arguably bigger than anything DPT fixes.

---

## 2. Settled design (grilling session, 2026-09-06)

| decision | value | why |
|---|---|---|
| Scope | all 4 mechanisms, all viable integrations | user chose breadth at every fork |
| Arms | **13** after collapses | see §3 |
| Taps | **6/8/10/12** | all inside `unfreeze_last(6)`'s trainable region (`blocks[6..11]` + `encoder.norm`), so every level co-adapts instead of one being a frozen extractor |
| Decoder | width **128**, pyramid **48/24/12/6** | finest level capped at 2× the 24×24 token grid; the head pools to a scalar, so finer levels interpolate rather than inform, and the 96×96 level was 75% of the memory |
| Pooling | **attn / mean / lse**, three separate arms | the operator *is* the hypothesis; `mean` is the deliberate null control |
| Join | gated side-branch, gate init **0** | gate 0 reproduces `v2-dinobase-frozen6` to 1 ULP, so the gate sweep is a clean control and gate collapse is readable |
| Plumbing gate | two-stage: branch-alone → full + per-tap ablation | see §4 |
| Screen | **2-seed paired fold-0**, promote at **≥ +0.003** | see §5 |
| Confirm | full 5-fold + genuine OOF | only these go in `LEADERBOARD.md` |
| M4 | no mask supervision | collapsed into `m1-labelq`; localisation is *evaluated*, not trained |

### Collapses found during design (16 nominal cells → 13 arms)

* **"Replace CLS" is dominated by the gated branch.** A gate that learns to open fully while
  suppressing CLS *is* "replace CLS", reached by gradient descent instead of by fiat. Running it
  separately costs a run and buys a worse-conditioned optimisation.
* **M2 ≡ "aux head only".** "Dense auxiliary supervision" and "aux head, main path untouched"
  are one experiment, not two.
* **M4 without masks ≡ M1 × per-label queries.** Same architecture, same code. M4's unique
  contribution is an *evaluation* of `m1-labelq`'s attention maps, not an arm.
* **M3's "skip the pos table" option was a scheduling choice**, overruled by running `a2-posk`
  as its own arm.

### Deviations from the settled decisions — flagged, not silent

1. **Four pyramid levels, not three.** Four taps require four levels. The binding constraint was
   capping the *finest* level at 48 (never 96); that is honoured. One-line config change.
2. **MiDaS depth teacher replaced by masked-token reconstruction** — approved by the user. A
   monocular-depth model trained on natural photographs emits confident nonsense on an MR slice
   stacked into RGB; supervising against it is supervising against noise.
3. **`m1-labelq` routes per-label queries over SPACE** (`SpatialLabelPool`), entering as a gated
   residual on the logits. This is the arm that was chosen; note the *existing* `--label-q`
   routes per label over the six slot tokens and measured **worse** (0.7723 vs 0.7799).
4. **`dpt_join` defaults to `add`, not `concat`.** `concat` is implemented and available. `add`
   is the default because gate 0 then reproduces the baseline to 1 ULP; under `concat`, `proj`'s
   fan-in changes and the initialisation shifts.

---

## 3. The 13 arms

Defined once in **`scripts/dpt_arms.py`** — the gate runner, the screen runner and this document
all read from it, so a flag cannot drift between plan and run. `BASE` is the frozen
`v2-dinobase-frozen6` recipe (CV 0.8534 ± 0.0102, OOF 0.8532, hard 0.6695).

| arm | tier | claim | flags beyond BASE |
|---|---|---|---|
| `a0-spatial-attn` | cheap | the **spatial** half alone | `--spatial-pool attn` |
| `a1-multicls` | cheap | the **depth** half alone | `--multi-cls 1` |
| `a2-posk` | cheap | **slice order** alone | `--pos-k 12` |
| `m1-attn` | dpt | primary arm | `--dpt 1 --dpt-pool attn` |
| `m1-mean` | dpt | **null control**: uniform pooling cannot be selective | `--dpt 1 --dpt-pool mean` |
| `m1-lse` | dpt | strongest localisation prior; learned τ is a diagnostic | `--dpt 1 --dpt-pool lse` |
| `m1-labelq` | dpt | one query per label over space | `--dpt 1 --dpt-label-q 1` |
| `m2-recon-token` | dpt | masked-token reconstruction, 40% of positions | `--dpt 1 --dpt-recon 1 --dpt-mask-mode token` |
| `m2-recon-slice` | dpt | through-plane inpainting: whole triplets blanked | `--dpt 1 --dpt-recon 1 --dpt-mask-mode slice --dpt-axial 4` |
| `m3-axial` | dpt | attention along the slice axis — the literal 2.5D→3D step | `--dpt 1 --dpt-axial 4` |
| `m3-consist` | dpt | adjacent-triplet cosine consistency; parameter-free | `--dpt 1 --dpt-consist 1` |
| `m3-film` | dpt | FiLM on relative depth `k/(K-1)` | `--dpt 1 --dpt-film 1` |
| `m3-corr` | dpt | dense offset + warp agreement | `--dpt 1 --dpt-corr 1` |

**K-agnosticism is mandatory, not optional.** `k_train=4` but `k_eval=6` (TTA uses 10), and
triplet centres are `linspace`-spread over the 0.20–0.80 band, so index *i* maps to depth
`i/(k-1)`, which **depends on k**. Every depth-aware mechanism here is indexed by *relative*
depth and resampled to whatever K arrives. A per-index table would train on 4 positions,
evaluate on 6, and leave indices 4–5 without gradient.

---

## 4. The plumbing gate — `scripts/dpt_gate.py` (~4 h)

**Stage 1 — branch alone** (`--cls-off 1 --dpt-gate-init 1.0 --subset-n 32`).
The model already carries a fully pre-trained CLS pathway that can memorise 32 studies **by
itself**. A plain "overfit a tiny subset" test therefore passes whether or not the decoder is
wired up — it would certify a corpse. Zeroing the CLS contribution makes the branch the only
route to the loss. Pass: train macro AUC → ~1.0.
Skipped for `a1-multicls` and `a2-posk`, which have no separable branch (`--cls-off` correctly
raises); their wiring is one `Linear` / one resampled table and is covered by the CPU smoke test.

**Stage 2 — full model, then per-tap ablation** (`--dpt-zero-tap i`).
Different question: when the shortcut *is* available, does the branch get used? On 32 studies the
answer is usually "barely" — that is the known hazard, not a failure, and the per-epoch gate log
is what lets it be told apart later from "the idea does not help". A tap whose removal costs
nothing was not being used, which is a different bug with a different fix (tap placement, not
plumbing).

Outputs land in `outputs/smoke_runs/dpt-gate/<arm>/` (debug runs, kept out of `models/`).
**A gate FAIL is a wiring bug, never a verdict on the idea.**

---

## 5. The screen — `scripts/dpt_screen.py` (~44 h)

Fold 0 alone, and here is why that is defensible against the project's full-OOF directive:

The across-fold sd is **0.0101**. That is the number that makes a one-fold *score* untrustworthy.
It is **not** the number governing a one-fold *delta*. Comparing an arm against the control on
the **same fold** cancels the fold-specific component — both terms carry it — leaving
seed/optimisation noise, measured at **~0.002** in this repo (`member-44128e3ff3-repro` landed
−0.0014 against a stated ~0.002 floor). Two seeds bring that to **~0.0014**, so a **+0.003** bar
sits at ~2× noise and can resolve the effect sizes this project actually produces:
DINOv2-frozen6 over V0 **+0.0066**, report distillation **+0.0070**, TTA **+0.0027**.

Two caveats, stated rather than buried:

* The ~0.002 floor was measured **reproducing one architecture**. A paired delta between two
  *different* architectures also carries a seed×architecture interaction, which is larger and
  unmeasured. Treat a margin inside ~2× the floor as **inconclusive, never dead**.
* **Screens are screens.** They do not enter `LEADERBOARD.md`. Only the 5-fold + genuine OOF
  confirmation run does.

Pairing requires the control to be **re-run** under the same seeds, data order and epoch budget —
never read off the manifest, which is a different code revision. `dpt_screen.py` runs `base`
first, in the same session, for exactly this reason.

Every arm reports **train / held-out / hard / typical** and the final gate values. On fold 0 only
~1/5 of the 441-study hard cohort is present, so the hard column is context with a wide error
bar, not an arbiter.

Promoted arms then get:
```bash
uv run python scripts/train_v2_folds.py <arm flags> --folds 0,1,2,3,4 --out models/<run_name>
```

---

## 6. What was implemented, and what was verified on CPU

**New**: `src/dualstage/dpt.py` — `Reassemble`, `ResidualConvUnit`, `FeatureFusionBlock`,
`DPTNeck`, `SpatialPool` (attn/mean/lse), `SpatialLabelPool`, `DepthFiLM`, `AxialKFusion`,
`CorrespondenceHead`, `MaskedTokenRecon`, `through_plane_consistency`.
`scripts/dpt_arms.py`, `scripts/dpt_gate.py`, `scripts/dpt_screen.py`.

**Edited**: `src/dualstage/v2model.py` (tapped encode, branch wiring, `f_dim`, `has_dense_aux`,
`_build_dense_branch`, tap ablation) and `scripts/train_v2_folds.py` (CLI, unified aux-loss
handling, `gate_report`, subset gate, provenance in `scores_folds.json`).

Verified on CPU with `pretrained=False` at 112 px (no GPU used):

* **The tapped forward is bit-exact** against `self.encoder(x)` for the CLS output, so taps cost
  **one** forward pass, not two, and the baseline path is unperturbed.
* **gate 0 reproduces the baseline to 1 ULP (1.19e-07)** for all three branch families. Fully
  diagnosed and *not* a parameter difference: all 189 shared tensors are identical and the pool
  returns bit-identical results for a shared input. The baseline hands the pool a
  **non-contiguous view** (stride `(149760, 49920, 1)`, a slice of the 577-token sequence) while
  the branch addition yields a contiguous tensor, and `nn.Linear` picks a different BLAS
  reduction order for each. 1 ULP cannot reorder a ranking, so the baseline's numerics were left
  alone rather than "fixed".
* All three pooling backends finite; `concat` join widens `f_dim` correctly; `cls_off` works;
  K=3-train / K=5-eval both run.
* Gradients reach every new module **and** the shared `encoder.blocks.11`.
* `unfreeze_last(6)` still yields **42.54M trainable / 43.04M frozen**, matching the reference
  run's recorded split.

### Two real bugs the smoke test caught (both fixed)

1. **The reconstruction head was fed the pre-axial map**, so `aux["recon"]` gave the axial block
   and the shared encoder **exactly zero gradient**. Under masked-*slice* that makes the pretext
   unlearnable by construction — the arm would have trained a term that tests nothing. Now
   consumes the post-FiLM/post-axial maps.
2. **`AxialKFusion`'s gate started at 0**, closing the only cross-slice path at step 0, so
   masked-slice *still* reached no encoder parameter. `dpt_axial_gate_init` is now forced to 1.0
   when `--dpt-mask-mode slice`, recorded in the run config so the override is visible in
   provenance rather than silent. Verified: encoder gradient now flows for both pretexts.

### Numerical hazards already handled

* `dpt.py` computes the neck **and** the pooling in **fp32 regardless of autocast**. Training
  runs under autocast but evaluation is hard-pinned to fp32 because *autocast eval produced ~6%
  non-finite logits on this data* (`train_v2_folds.predict`, line 148). LSE is built on `exp`;
  a naive fp16 implementation would overflow. `torch.logsumexp` on an upcast tensor, normalised
  by `log(HW)`, so τ→0 is the mean and τ→∞ is the max.
* **GroupNorm, not BatchNorm**, in the fusion units: the decoder's effective batch is `N*K`,
  which varies with slot presence, and BN running statistics across an autocast-train /
  fp32-eval split are not auditable.
* `m3-corr` is **zero-initialised**, so it starts as *exactly* `m3-consist` (both read 0.51932 at
  init in the smoke test) and must earn any deviation from it.

### Memory budget

At batch 4, up to `4 studies × 6 slots × 4 triplets = 96` ViT forward images per step — roughly
10× a typical DPT batch, which is why the lean decoder matters. Under autocast the lean config
adds **~500 MB** of activations (4 tapped token tensors at 576×768, plus a 391k-float pyramid per
image, plus ~3× that in fusion intermediates). The faithful `C=256` / 96×96 config would be
~4–5 GB and would need gradient checkpointing to be safe alongside the user's other jobs.

---

## 7. Obligations once anything actually runs

Per `CLAUDE.md`, for every **scored** run (screens excluded from 1–3):

1. `LEADERBOARD.md` row — metric + cohorts + one-line note.
2. `EXPERIMENTS.md` entry — config, seed, label-set version, what/why, result **including
   negatives**.
3. Register in the eval explorer (`models/<run>/` contract) — per-study, per-label predictions
   inspectable, and state the run ID and URL in chat.
4. Train metric beside the held-out metric — already emitted every epoch.
5. Report **overall / hard / typical** — `dpt_screen.py` does this automatically.
6. Durable memory if a lesson emerges.

Also: **visualize before killing.** Per-study deltas vs the control with the most-helped and
worst-hurt studies named. And `m1-labelq`'s per-label spatial attention (`aux["label_attn"]`,
shape `(N, K, 12, H, W)`) is what answers the localisation question empirically — feed it through
`scripts/inspect_attention.py` and compare against report-derived compartment terms. That is M4's
real contribution and it needs no pseudo-mask pipeline.

## 8. Open items

* Nothing has been GPU-verified. The first real run of any arm is a **plumbing test, not a
  verdict** — that is what §4 is for.
* The `48/24/12/6` pyramid and `width=128` are choices, not measurements. If `m1-attn` clears the
  bar, the faithful `C=256` + 96×96 config is the obvious follow-up sweep.
* `--dpt-recon-lambda 0.1`, `--dpt-consist-lambda 0.05`, `--dpt-corr-lambda 0.05` are untuned
  guesses. The step-0 loss-scale audit prints each term as a % of the BCE; a term at 0.1% is not
  being tested and one at 300% is not an auxiliary. Read that line before trusting any M2/M3 arm.
* Efficiency track: the decoder adds runtime to the inference path. Not yet costed. Only relevant
  if an arm reaches a submission, and only checked on request.
