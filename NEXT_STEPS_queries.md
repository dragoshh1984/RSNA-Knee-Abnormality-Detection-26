# Learned anatomical query tokens — 24 fold-0 screens. Resume doc (2026-09-16)

**Status 2026-09-18: PAUSED after 14 scored arms + two ×5 promotions + 4 submissions. See "CAMPAIGN PAUSED" below for what is left and how to resume. The original spec follows it, unchanged, for provenance.** The
user's design tree was settled in a grilling session (2026-09-16); every node below is a decision the user made,
not an assumption. The GPU stages (`identity`, `gpu`) and `outputs/queries/queue_gpu.sh` run only after the user
has reviewed the anchor table below and given the signal. This campaign runs BEFORE xview
(`NEXT_STEPS_xview_pairs.md`); xview's `hellbender` is dropped as subsumed by row A.

## The idea (user's, from DETR)
DETR's object queries are learned tokens that each come to "own" a kind of object. Here a small set of learned
queries reads the patch tokens of every window of every series and emits one logit per finding, so the model
carries an **inductive learned prior of where and in which sequence each finding lives**. The earlier
`v2base-labelq4` (12 label queries over the six POOLED slot tokens) was null (−0.0002) because the queries acted
after within-slot pooling had destroyed the spatial information; window-MIL keeps patch granularity and the xview
plumbing gives every patch a 3D knee-frame coordinate, so the queries can now act at token granularity and be
anchored in anatomy. Host post 733343 gives the anatomy: 3 compartments (medial, lateral, patellofemoral), cruciates
in the notch, MCL along the inner side, menisci between femur and tibia, marrow of femur/tibia/patella, Baker's in
the soft tissue behind the knee; cruciates + menisci on sagittal/coronal, patellofemoral cartilage on axial, fluid-
sensitive series central. Our slot-drop ablation agrees (AX_FLUID_FS −0.0266 to drop; 29/72 significant
slot×label cells).

## Design tree (settled)
| node | decision |
|---|---|
| keys | final-layer DINOv2 patch tokens post-LayerNorm, every window, every present series (xview tap); one read-only cross-attention layer, d 256, 4 heads; no dropout (no RNG in forward) |
| bases | both, as xview: `-wmil` (control `wmil-mlp-cv5`, fold 0 **0.8649** / fold 2 0.8747) and `-cls` (control `v2-dinobase-frozen6`, fold 0 **0.8505** / fold 2 0.8697) |
| rows (what a query is) | **A anchor**: 12 finding queries, learned 3D anchor + isotropic radius σ, attention over ALL series' tokens with bias −‖p−a‖²/2σ², slot embedding on the keys (q·e_s is already a per-(finding, slot) bias; no separate gate). **B series**: 6×12 factorised queries q = e_f + e_s, attention within each series only (2D); per-series logits → max over series. **C compartment**: 7 anchored compartment queries; hard finding→compartment table from 733343. **D free**: A without the distance bias (anchor-free reference; the same block, so the comparison is exact) |
| joins | **add**: `out = base + α·q`, α scalar init 0 (step 0 ≡ base). **reweight**: standardised pre-softmax token score into the window logits before top-32 (odds × exp(β·s)) / per-label triplet attention on cls, β init 0 (step 0 ≡ base). **replace**: `out = q` |
| crossing | full 4 rows × 3 joins × 2 bases = **24 fold-0 runs** |
| anchor init | anatomical, from 733343 (table below); trainable; random / frozen-anatomical retrains only for gate-clearers |
| anchor shape | point + learned isotropic σ; init 15 mm focal, 40 mm diffuse (effusion, synovitis, contusion, fracture) |
| C mapping | hard table: ACL→notch; MCL, medial meniscus, medial OA→medial; lateral pair→lateral; PF OA→patellofemoral; effusion, synovitis→capsule; Baker's→posterior; contusion, fracture→marrow |
| B queries | factorised e_f + e_s (18 embeddings, not 72 free vectors) |
| controls | free eval-time permutation on EVERY arm (`scripts/lq_eval_shuffle.py`: coordinates within study for A/C, slot identities for all rows); retrained random-anchor / frozen-anatomical after the gate |
| mechanism controls (user asked 2026-09-17: *is the model localising without being supervised to?*) | **`kudu-cls`** = bharal-cls with `--xv-lq-anchor-init random` (anchors uniform in ±35 mm, ONE shared radius: no anatomy, not even focal-vs-diffuse). Migration diagnostic `xv_lq_dist_to_anatomy_mm_mean` starts at ~36 mm; if it falls, the model finds the anatomy itself. **`gaur-cls`** = `--xv-lq-anchor-init frozen` (anatomical positions and radii never train): isolates how much the ≤1.4 mm refinement and the learned σ are worth. Both fold 0, CLS base, seed 2026; references bharal-cls 0.8690, control 0.8505, steenbok-cls 0.8490 |
| ordering | queries first, then xview; hellbender dropped |
| gate | **fold 0 ≥ +0.002 over the base's own control (user relaxed it from +0.004 on 2026-09-16 23:55)** → folds 0,2 → 5 folds; fold 1 never screens; best epoch vs best epoch. Report the margin against the ~0.002 fold-0 noise floor either way |

**Interpretation contract:** A > D ⇒ anatomy does the work; A ≈ D ⇒ generic attention pooling; learned σ large for
effusion/synovitis, small for ACL/Baker's; medial/lateral anchors end mirror-symmetric in U; the coordinate
permutation collapses A/C toward the base and leaves D unchanged.

## Anchor table (canonical knee frame; INITIAL values, the model moves them)
Frame (`lift3d.lift.canonical_frame`, mirrored so every knee is a LEFT knee): **+U lateral / −U medial, +V posterior /
−V anterior, +W superior (femur) / −W inferior (tibia)**, origin = mean crop centre ≈ joint. 32³ grid at 4.5 mm
spans ±72 mm.

| finding (row A) | U | V | W | σ₀ mm | anatomy (733343) |
|---|---|---|---|---|---|
| ACL | 0 | +8 | 0 | 15 | intercondylar notch, inside the joint |
| MCL | −42 | 0 | 0 | 15 | along the inner (medial) side |
| Medial Meniscus | −22 | 0 | −4 | 15 | between medial femoral condyle and medial tibial plateau |
| Lateral Meniscus | +22 | 0 | −4 | 15 | lateral counterpart |
| Medial OA | −22 | 0 | 0 | 15 | medial tibiofemoral compartment |
| Lateral OA | +22 | 0 | 0 | 15 | lateral compartment |
| PF OA | 0 | −38 | +15 | 15 | patella ↔ femoral trochlea, front of the femur |
| Effusion | 0 | −12 | +12 | 40 | joint capsule / suprapatellar recess (diffuse) |
| Synovitis | 0 | −12 | +12 | 40 | synovial lining (diffuse) |
| Baker's | −12 | +38 | −8 | 15 | soft tissue behind the knee, medial side |
| Contusion | 0 | 0 | 0 | 40 | marrow of femur / tibia / patella (diffuse) |
| Fracture | 0 | 0 | 0 | 40 | any bone (diffuse) |

| compartment (row C) | U | V | W | σ₀ mm |
|---|---|---|---|---|
| notch | 0 | +8 | 0 | 15 |
| medial | −22 | 0 | 0 | 15 |
| lateral | +22 | 0 | 0 | 15 |
| patellofemoral | 0 | −38 | +15 | 15 |
| posterior | −12 | +38 | −8 | 15 |
| marrow | 0 | 0 | 0 | 40 |
| capsule | 0 | −12 | +12 | 40 |

Uncertainties, stated: the frame origin is the mean crop centre, not a landmark, so every anchor may be off by
~10 mm; the MCL and menisci are elongated but start isotropic; "lateral = +U" follows from U = +x (patient left)
with right knees mirrored — if the mirror were wrong, medial and lateral anchors would train AWAY from symmetry,
which the shift diagnostics would show.

## Arms and flags
`COMMON = --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --folds 0 --seed 2026 --meta 1 --lr-schedule onecycle --resume`
`-wmil = --window-mil 1 --window-head mlp --window-topk 32` · `-cls = --window-mil 0`

| row \ join | add | reweight | replace |
|---|---|---|---|
| A anchor | `bharal` | `argali` | `urial` |
| B series | `dikdik` | `suni` | `grysbok` |
| C compartment | `tahr` | `goral` | `chiru` |
| D free | `steenbok` | `kea` | `wisent` |

Run dir `models/<name>-<base>`; flags `--xv-lq <row> --xv-lq-join <join>` (+ `--xv-lq-d 256 --xv-lq-heads 4
--xv-lq-sigma-focal-mm 15 --xv-lq-sigma-diffuse-mm 40` defaults). Names checked unused 2026-09-16.

```
uv run python scripts/train_v2_folds.py $COMMON $WMIL --xv-lq anchor --xv-lq-join add --out models/bharal-wmil
uv run python scripts/lq_eval_shuffle.py models/bharal-wmil --fold 0      # free control -> fold0/shuffle_control.json
```

## 🔴 CAMPAIGN PAUSED 2026-09-18 13:5x — resume doc for what is LEFT

The user stopped this campaign to start the CNN-encoder campaign (`NEXT_STEPS_cnn.md`). Nothing was running when
it stopped; `argali-wmil` was killed mid-run with `models/argali-wmil/fold0/resume.pt` saved at ~epoch 20
(best 0.8559 so far, control 0.8649). **To resume everything:**
`ONLY="argali-wmil argali-cls goral-cls urial-cls chiru-cls wisent-wmil" bash outputs/queries/queue_gpu.sh`
(the queue skips any arm that already has `scores_folds.json`; `argali-wmil` picks up from its checkpoint).

### What this campaign established (do not re-run these)
| finding | evidence |
|---|---|
| Anchored query tokens work, and transfer | `bharal-cls` ×5 CV 0.8691 / OOF 0.8688 → **LB 0.939**; first system ahead of window-MIL (0.8620/0.8617) on honest 5-fold CV |
| The gain is the ANATOMY TABLE we wrote, not learned localisation | `kudu-cls` random anchors move 0.08 mm in 30 epochs and stay inert (0.8502 = control); `gaur-cls` with anchors AND radii frozen scores 0.8683 vs trainable 0.8690 (−0.0007) |
| Anchors are used at inference | coordinate-permutation control −0.0286 (bharal-cls), −0.0230 (tahr-cls), −0.0134 (tahr-wmil); slot permutation always 0.0000 |
| 12 per-finding anchors ≈ 7 compartments at ×5 | `bharal-cls-cv5` 0.8691 vs `tahr-cls-cv5` 0.8678; the 0.0069 fold-0 gap was fold-0 noise |
| The JOIN decides whether anatomy can be used | additive: coords control −0.013…−0.029. reweight: `goral-wmil` −0.0007 with β 0.343 — fully engaged, geometry-blind |
| Unanchored queries reach parity only under a join that engages | `steenbok`/`dikdik` (additive) inert, α≈0; `kea-wmil` (reweight) β −0.227, 0.8655 vs 0.8649 |
| Offsets are NOT stable between ×1 and ×5 | bharal ×1 offset +0.055 vs wmil ×1 +0.053, but ×5 gives +0.070 vs +0.076 — a ×1 probe cannot license a ×5 expectation |
| Blending the two families gains locally | `bharal ⊕ wmil` at w=0.4 → OOF 0.8789, +0.0101, 5/5 folds, 12/12 labels, residual correlation 0.866 |

### LEFT TO DO, in the order I would resume them
1. **The blend's LB score** (`56323018`, submitted 2026-09-18 09:33, kernel COMPLETE, awaiting Kaggle scoring).
   This is the open question that matters most: it tests whether variance-reduction blending transfers where five
   diversity blends did not. **Read it before spending anything else on blends.**
2. **k-only TTA on `bharal-cls-cv5`** — NO NEW CODE NEEDED. `infer_v2.predict_member` already recomputes geometry
   per view and only refuses when a *pixel transform* is present, so a views list of `[(10, None), (6, None)]`
   works today. wmil gains +0.004 from its full TTA policy; this is the free half. Measure on the 5 holdouts
   first, then submit if it gains.
3. **The 6 remaining cross arms** (command above): `argali-wmil` (resume), `argali-cls`, `goral-cls`, `urial-cls`,
   `chiru-cls`, `wisent-wmil`. The cls arms matter most — `bharal`'s win is on the CLS base, and these are the
   other two joins of the winning configuration. `wisent-wmil` is the only no-gate test of unanchored queries.
   *Everything else from the original 24-arm grid was deliberately dropped* — see the trim note below.
4. **Anisotropic anchor table** — the mechanism evidence says the table is the whole effect, so the lever is a
   BETTER table, not more capacity: per-query covariance instead of one isotropic σ (the MCL is a band, menisci
   are discs), or a second anchor for elongated structures. This is the highest-value remaining idea in this
   campaign.
5. **`bharal` full-data ×1** for the efficiency slot (~45 min; wmil's equivalent recovered 0.935 of 0.938).
6. **Shift-TTA with moving coordinates** — apply the TTA translation to the token coordinates as well; ~1 h of
   work, unlocks the other half of the TTA policy.
7. Per-patient deformation field / cross-series correction field — discussed 2026-09-18, **Gate #0 first**:
   regress `bharal`'s OOF residual on crude anatomy scalars (femoral width from PixelSpacing, joint-line height,
   flexion) with a shuffled control. Our σ of 8–11 mm and `gaur`'s null suggest the model is NOT precision-limited,
   so this could be closed for an hour of CPU instead of a week of GPU.

### Arms deliberately DROPPED from the original 24 (do not resurrect without a reason)
`suni-wmil/cls`, `kea-cls`, `grysbok-wmil/cls`, `wisent-cls`, plus the unanchored reweight/replace twins — 10 arms,
~17 GPU-h. Reason: `kea-wmil` + `goral-wmil` already showed the reweight join is geometry-blind and unanchored
queries reach only parity, so the remaining unanchored arms re-confirm a closed question.

### Housekeeping state
- `models/argali-wmil/` holds a partial fold-0 run (resume.pt, no scores_folds.json) — the queue will redo it.
- Submitted from this campaign: `56302512` bharal ×1 fold 0 = **0.924**; `56313705` bharal ×5 = **0.939**;
  `56302509` a duplicate of the first (my error); `56323018` the blend, pending.
- Finals unchanged: accuracy `window-MIL ×5 + TTA` **0.942**, efficiency `window-MIL ×1 full-data` **0.935**.

## PROMOTION TO 5 FOLDS (user go, 2026-09-17, after the first LB result)

`bharal-cls` fold 0 scored **LB 0.924** against the like-for-like window-MIL single fold (`56174562`, 0.918), and
above the pre-registered 0.915–0.922 band. Single-fold proxy→LB offset **+0.055** vs window-MIL's +0.053, i.e. the
anchored-query gain transfers ~1:1 rather than being CLS-family headroom. The user promoted BOTH CLS gate-clearers
to five folds for a submission:

| arm | row × join | fold 0 | control | still to train |
|---|---|---|---|---|
| `bharal-cls` | anchor × add | 0.8690 (+0.0185) | 0.8505 | folds 1,2,3,4 |
| `tahr-cls` | compartment × add | 0.8621 (+0.0116) | 0.8505 | folds 1,2,3,4 |

- Folds 1–4 train into `models/<arm>-f12` / `-f34` (two lanes), because `train_v2_folds` rewrites
  `oof.csv` / `scores_folds.json` from only the folds it ran; `scripts/wmil_merge_folds.py` stitches them with the
  existing fold 0 into `models/<arm>-cv5`, then `register_folds.py` scores and registers. Same route `wmil-mlp-cv5`
  took. Driver: `outputs/queries/queue_promote.sh`, chained behind the in-flight fold-0 runs.
- 8 runs ≈ 14 GPU-h, ~7 h on two lanes. **The remaining cross (reweight ×8, replace ×8) is PAUSED**: its queue
  shell was stopped by hand at 2026-09-17 14:44; `bash outputs/queries/queue_gpu.sh` resumes it and skips
  everything already finished.
- Then: package ×5, dry-run (`scripts/lq_dryrun_kaggle.py`), submit each. The comparison that matters is against
  `window-MIL ×5 + TTA` = **0.942**, our production best; `window-MIL ×5 no TTA` = 0.938 is the closer control.

## Order once the user gives the signal
0. `bash outputs/queries/queue_smoke.sh` — `static` and `synthetic` (CPU) already run; `identity` (real fold-0 batch,
   pretrained DINOv2-B: add/reweight arms ≡ base in eval and train mode, same generator consumption) and `gpu`
   (peak memory per arm, decides card sharing) need the card (~30 min).
1. `bash outputs/queries/queue_gpu.sh` — additive join first (8 runs), then reweight (8), then replace (8); each run
   is followed by its eval-time control and registration (`--campaign queries`).
2. Per scored run: LEADERBOARD row, EXPERIMENTS entry, explorer registration, best/last epoch, hard/typical,
   report.html, `fold0/anchors.json` (learned anchors + σ), `fold0/shuffle_control.json`.
3. Budget: ~1.7 GPU-h per fold-0 run ⇒ ~41 GPU-h; one run at a time until `gpu_batch.json` says two fit under
   30.5 GB with the user's 3dgs processes (~7 GB) resident.

## Implementation status (2026-09-16)
| file | change |
|---|---|
| `src/dualstage/queries.py` (new) | anchor / compartment tables, `LabelQueries` (rows, joins, eval-time controls, `report()`, `anchor_state()`) |
| `src/dualstage/xview.py` | `XviewConfig.lq*` fields, `in_model`, `validate`, `prepare` passes xyz/ok for anchored rows, `epoch_report` reads `xv_lq` |
| `src/dualstage/v2model.py` | kwargs `xv_lq*`; block built last via `build_fresh(seed+4)`; wmil path: reweight into window logits, add/replace after max-over-series; cls path: `_cls_reweight` (per-label triplet attention, one shared dropout draw), add/replace after the head; `TripletAttentionPool.logits`; anchors/σ excluded from weight decay |
| `scripts/train_v2_folds.py` | `--xv-lq`, `--xv-lq-join`, `--xv-lq-d`, `--xv-lq-heads`, `--xv-lq-sigma-*`; `fold{k}/anchors.json` next to best.pt |
| `scripts/lq_step0_check.py` (new) | `--mode synthetic / identity / gpu-batch` for all 24 arms |
| `scripts/lq_eval_shuffle.py` (new) | eval-time coords / slots permutation control on a finished run |
| `outputs/queries/queue_smoke.sh`, `queue_gpu.sh` (new) | written; smoke `static` + `synthetic` executed 2026-09-16: **PASS, 197 checks OK / 0 failed / 10 deferred** (`outputs/smoke_runs/queries/synthetic.json`). Deferred = the gradient / control tests of the four cls-reweight arms (`argali/goral/suni/kea-cls`): a random-init encoder gives every triplet the same CLS vector (diff 3e-4 vs norm 19.6), so re-weighting triplet attention cannot move the output there; `--mode identity` runs those on pretrained DINOv2-B + the real batch |

### Readings of the spec (each was a choice; review)
- **Row D is the same block with the bias off**, not the old `m1-labelq` (`--dpt-label-q`), which lives on the DPT
  decoder and would change the base. This makes A vs D a one-flag comparison.
- **Tokens without geometry** (outside the image after the affine augment; the 8 mixed-position studies) get the
  study's least favourable distance bias for that query, so lacking a coordinate can never make a token attractive.
- **Reweight on wmil** adds β·score to the window LOGITS (odds × exp(β·s)) — boosts and suppresses, identity at β = 0.
  A multiplicative gate on probabilities could only suppress.
- **Reweight on cls** biases the triplet attention per label: `softmax(a + β·z(mean_patches(score)))`, where z re-standardises per (study, label) over all the study's triplets (the mean of 576 z-scores is ~1/24 of one; measured gradient 4e-8 before this), one pooled vector per
  label, the head's row t applied to vector t; the dropout mask is drawn once on (B, d) exactly like the base and
  shared across labels, so train-mode logits and RNG consumption equal the base at β = 0.
- **Zero-init gates block the block's gradient at step 0** (∂/∂q ∝ α). α/β move first (lr_new 1e-3, no decay); the
  step-0 check opens the gate to 0.1 for its gradient test.
- **Series row pools across series in probability space** through the same `max_over_series` as window-MIL.
- **Deploy**: like kiang/hellbender, these checkpoints are trainer-evaluated only; `infer_v2.build_member` does not
  build the block yet. Anchored rows need header geometry at deploy time (available in `test_series`).
