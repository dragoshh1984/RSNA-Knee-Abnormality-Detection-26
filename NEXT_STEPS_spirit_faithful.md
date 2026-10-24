# NEXT_STEPS_spirit_faithful — a faithful Spirit-Bomb port onto the indri recipe

Written 2026-10-13 (user: "rethink the plan and do it more faithfully, and prepare everything for it").
Supersedes the mangabey port (`NEXT_STEPS_spirit_compartment.md`, queue v35), which kept only Spirit's head-sharing
and put it on FROZEN PCA-128 tokens — the part of Spirit that wins (fine-tuning on fixed-mm crops) was missing.

Source: RSNA-2024 lumbar 13th place "Spirit Bomb"
(https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/spirit-bomb-13th-place-solution):
localise → crop raw pixels at a fixed physical scale → ONE model shared across the left/right sides, fine-tuned on
the crops → per-disease query vectors over the crop tokens (transformer aggregator with XYZ tokens) → max over sides.

## Why (measured facts, 2026-10-12/13)
- Our study frame is centred on the scan field of view (mean series crop centre, `lift3d.lift.canonical_frame`),
  not on the joint. indri's learned anchors moved < ~1 mm from the anatomical init (`models/indri/fold*/anchors.json`),
  so nothing in the pipeline localises structures per study; indri spends 336 px on a ~130 mm FOV (0.39 mm/px).
- The public leaders localise and crop: S6 renders knee-centred views from an SKM-TEA segmentation checkpoint;
  Raptor crops 140 mm. Our only crop probe (saki, 140 mm whole-knee crop @336) was neutral — not a test of
  per-compartment high-resolution crops.
- mangabey (anatomical ROI routing on frozen tokens) has the largest local→LB offset measured (+0.081): routing by
  anatomy transfers to radiologist labels. It was capped by frozen features, not by the routing.

## Design
**Stage A — localisation (per study, per compartment centre, patient mm).**
- v1 (`huia`): frame centre + indri's anatomical anchor offsets (mirrored to the canonical left knee), crops sized
  generously (64 mm) to absorb per-study position error. No new supervision.
- v2 (`kokopu`): study-specific centres = indri attention centroids per finding (fold-honest: the fold model that did
  not train on the study; test = 5-fold mean). Measure first how study-specific the centroids are (spread, and
  whether they track visible anatomy) before using them.
- NOT used: SKM-TEA / fastMRI-derived localisers — external data needing a research-use agreement, the eligibility
  risk that already dropped hirola (memory `hirola-fastmri-boxes`). The user decides if that changes.

**Stage B — crop cache (`cache/spirit_crops_v1`, CPU lane, built from raw DICOM).**
Compartments (centre = anchor of the named findings, knee frame, left-canonical):

| compartment | centre (anchors) | series used | findings it serves |
|---|---|---|---|
| MED_TF | Medial Meniscus / Medial OA | COR_FLUID_FS, SAG_FLUID_FS, COR_T1 | Medial Meniscus, Medial OA, Contusion, Fracture |
| LAT_TF | Lateral Meniscus / Lateral OA | COR_FLUID_FS, SAG_FLUID_FS, COR_T1 | Lateral Meniscus, Lateral OA, Contusion, Fracture |
| PF | PF OA | AX_FLUID_FS, SAG_FLUID_FS | PF OA, Effusion, Contusion |
| NOTCH | ACL | SAG_FLUID_FS, SAG_FLUID_NOFS, COR_FLUID_FS | ACL |
| MCL | MCL | COR_FLUID_FS, AX_FLUID_FS | MCL |
| POST | Baker's | AX_FLUID_FS, SAG_FLUID_FS | Baker's, Effusion, Synovitis |

Per (study, compartment, series): the slices whose plane passes within ±SLAB mm of the centre (SLAB 24 mm, stored
up to S=12 slices, evenly spaced), each resampled to a CROP×CROP mm window (64 mm) at R px (224 → 0.29 mm/px, ~1.35×
indri's pixel density) centred on the projection of the centre onto that slice; intensity = the package's own
per-series percentile window. LAT_TF crops are stored mirrored along U onto the medial orientation (lateral→medial
sharing, as Spirit shares one model across sides), with a flag. Stored: uint8 memmap [N_study, n_comp, n_ser, S, R, R]
+ a mask + per-slice patient-mm centre and the in-plane axes (for XYZ tokens) + `meta.json`. Size estimate:
4407 × ~14 crop-series × 12 × 224² ≈ 37 GB.

**Stage C — model (`dualstage`, indri recipe as the encoder).**
DINOv2-B, last 9 blocks fine-tuned at 8e-6 + grouped series LoRA adapters (indri), on triplets of adjacent crop
slices; ONE encoder shared across all compartments (lateral already mirrored). Each patch token gets
[XYZ in knee-frame mm (sin/cos), compartment embedding, series/plane tag]. 12 per-finding query tokens, 2-layer
transformer aggregator over all crop tokens of the study; Contusion/Fracture = max over compartments; MCL/ACL read
their own compartment first (attention bias). k_train 2 triplets per crop-series (≈ indri's image budget), k_eval
4 / 8 reported. Mix labels; holdout on v2 + gold; EMA 0.999; slice jitter ±1 within the crop stack.

## Arms (fold 0 first; control indri f0 k6/k16/k22 = 0.8827 / 0.8833 / 0.8835)
| arm | what | control |
|---|---|---|
| `huia` | Spirit v1: anatomical-anchor crops (64 mm, 224 px), indri encoder on crops, query aggregator with XYZ tokens, lateral→medial sharing | indri f0 |
| `kokopu` | huia with per-study attention-centroid localisation (Stage A v2) | huia |
| `piopio` | huia + indri's full-FOV tokens as an extra context compartment (global + local) | huia |

Read per-label (MCL, Lateral Meniscus, Fracture, plus Medial/Lateral pairs), hard/typical, per-study; never call
dead; promote on the user's reading-trick rule (no hard +0.004 gate). It is ALSO a blend member: if the public-blend
test (`[PUBBLEND-INDRI-W02]`) shows our systems add on top of Raptor+S6, a strong-and-different huia is the member
to add.

## Build status / owners
- [x] Stage B DONE 2026-10-13 00:14: `src/spirit/crops.py` (deployable: numpy/pydicom/lift3d.geometry only) + `scripts/build_spirit_crops.py`;
  `cache/spirit_crops_v1` built for all 4407 studies in 325 s (34 GB on disk), order == dualstage_24sl_336px. Verified by me: done 4407/4407,
  mask↔pixels consistent on samples, QA sheet `outputs/smoke_runs/spirit_crops_qa.png` shows the named anatomy (L and R knee), lateral
  mirrored to medial. Header-only (Kaggle) path byte-identical to the manifest path on 10 studies. Anchors = 5-fold mean of indri anchor_mm.
  Known weakness: centres ~15-20 mm superior to the joint line in ~8/20 smoke studies (FOV-centred frame) -> kokopu's localisation.
  Notes: training slot series are all uncompressed (no JPEG2000 seen); 72 unknown-laterality studies unmirrored (as indri).
- [x] Stage C code + CPU smoke DONE 2026-10-13: `src/spirit/data.py` (lazy memmap reader, triplet sampling, affine aug that
  returns theta), `src/spirit/model.py` (`SpiritNet`, `build_spirit_model`, `load_spirit_checkpoint`, `predict_study_crops`),
  `scripts/train_spirit_folds.py` (train_v2_folds artifact contract; NEW trainer, train_v2_folds/dualstage untouched).
  Model: DINOv2-B @224 (16x16 tokens), last 9 blocks @8e-6 + factor-LoRA r8/a16 (lr 1e-5, B x16) keyed by each stack's
  (plane, contrast); tokens = proj(768->256) + MLP(Fourier XYZ, 4-256 mm) + compartment/plane/contrast embeddings, XYZ follows
  the augmentation affine; 12 finding queries x 2 decoder layers (8 heads); learnable (finding x compartment) attention bias init
  1.0 on ACL->NOTCH, MCL->MCL, Medial*->MED_TF, Lateral*->LAT_TF, PF OA->PF, Baker's->POST (0 elsewhere, no decay);
  Contusion/Fracture + zero-init gate x max over compartments of the per-compartment top-16 token-logit mean. EMA 0.999,
  grad-ckpt, stack dropout 0.2, slice jitter +-1. Params 91.5M (encoder 85.7M incl. 63.8M trainable, adapters 3.37M,
  aggregator+heads 2.39M). Budget: 13.35 stacks/study (full cache) x k_train 2 x batch 4 ~ 107 images/forward at 257 tokens;
  estimated 2.8-3.4 GB GPU (state 1.6 GB + activations at indri's 26-38 MB/img scaled by 257/577 tokens) -- an estimate, the
  run logs the measured `peak_mem_gb` per epoch. Smoke (`outputs/smoke_runs/huia_cpu_smoke`, CPU, subset 8, 2 epochs): grads
  reach blocks 4-11, flora B (A after one step), aggregator, gate; all artifacts written; register_folds + wmil_merge_folds
  accept them; best.pt reloads strict; `predict_study_crops` reproduces preds_val to 9e-8 and the logged holdout exactly;
  `--resume` of a finished fold re-scores k8 identically.
  **Fold-0 launch (GPU; NOT launched -- queue it after the running item, one GPU job):**
  ```
  cd /home/babi/projects/rsna-knee-abnormality-2026 && uv run python scripts/train_spirit_folds.py \
    --spirit-crops cache/spirit_crops_v1 --folds 0 --out models/huia \
    --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
    --epochs 60 --patience 10 --seed 2026 --batch 4 --k-train 2 --k-eval 4 --final-k-eval 8 \
    --unfreeze-last 9 --lr-encoder 8e-6 --lr-new 1e-3 --factor-lora-r 8 --factor-lora-alpha 16 \
    --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --ema-decay 0.999 --grad-ckpt 1 --slice-jitter 1 \
    --workers 6 --resume
  ```
  Read: `models/huia/fold0_curve.jsonl` (holdout k4, hard/typical, `attn_own__*`, `peak_mem_gb`), `fold0_attn.jsonl`
  (attention mass per finding x compartment), `scores_folds.json` (`best_holdout`, `best_holdout_k8`). Compare to indri f0
  0.8827 (k6). GPU epoch time is unmeasured.
- [x] `piopio` code + CPU smoke DONE 2026-10-13 (`--whole-context 1`; default 0 keeps huia byte-identical: verified data batch,
  init state_dict, forward logits/attention equal to the pre-change code, the running huia resume.pt variant and config equal,
  huia smoke best.pt strict-reloads). WHOLE = 7th context compartment from `cache/dualstage_24sl_336px` (6 slots, k triplets per
  present slot by the v2data triplet rule, jitter +-3 as indri), 336 px resized to 224 (antialiased) in the model so the same
  encoder / 16x16 grid / factor-LoRA (slot series tags) apply; 336 would need a dynamic-pos-embed encoder (changes huia's build).
  Tokens: proj + MLP(Fourier XYZ) + learned WHOLE embedding + plane/contrast embeddings; XYZ from the indri xview geometry
  (`spirit.data.whole_geometry` on `XviewGeometry.from_manifest`, 6 s; matches `xview.batch_geometry` to 2e-6 mm; 18 slots
  without geometry get no position term), following the augmentation affine. Finding->WHOLE bias init 0 for every query;
  Contusion/Fracture max-over-compartments stays over the 6 anatomical compartments. Budget: ~4.25-4.57 slots/study x 2 x 4 =
  +34-37 images/forward (huia 107 -> ~144); est. ~4.2 GB from huia's measured 3.5-3.6 GB (+~18 MB/img). CPU smoke
  (`outputs/smoke_runs/piopio_cpu_smoke`): grads into whole_emb / whole_bias / encoder / flora B; 2-epoch subset-8 run writes all
  artifacts, register_folds + wmil_merge_folds accept them, best.pt strict reload, `predict_study_crops(..., whole=)` reproduces
  preds to 8.5e-8 and the holdout exactly. Deploy needs, per study: the `build_cache` 2D slot row (6x24x336x336, same decode as the
  training cache), mask, n_distinct, and `whole_geometry(xview_deploy.geometry_for_chunk(...), rows, 6, 24, 336)` -- the inputs
  indri's anchored deploy already builds.
  **piopio fold-0 launch (GPU; NOT launched):**
  ```
  cd /home/babi/projects/rsna-knee-abnormality-2026 && uv run python scripts/train_spirit_folds.py \
    --spirit-crops cache/spirit_crops_v1 --whole-context 1 --whole-cache cache/dualstage_24sl_336px --whole-jitter 3 \
    --folds 0 --out models/piopio \
    --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
    --epochs 60 --patience 10 --seed 2026 --batch 4 --k-train 2 --k-eval 4 --final-k-eval 8 \
    --unfreeze-last 9 --lr-encoder 8e-6 --lr-new 1e-3 --factor-lora-r 8 --factor-lora-alpha 16 \
    --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --ema-decay 0.999 --grad-ckpt 1 --slice-jitter 1 \
    --workers 6 --resume
  ```
  Read `attn_whole__<finding>` in fold0_curve.jsonl (WHOLE attention mass per finding) next to `attn_own__*`.
- [ ] Deploy: the same builder on test DICOMs inside the Kaggle kernel (headers + decode only; no training data).
- [ ] Queue the arms after the v34j item that is running when Stage B/C are verified (one GPU job).

## Timeline vs deadline (2026-10-22)
Build B+C ~2 days (parallel), fold-0 huia ~4 h, 5 folds ~14–18 h, deploy + submissions ~1 day → lands ~Oct 17–18.

- 2026-10-13 00:3x: Stage C verified by me (thread_guard effectively first; unfreeze-last 9 = blocks 3-11, 63.8M trainable; smoke artifacts present; attention-mass log works).
  **Launch ARMED**: `outputs/kouprey/spirit_launch.sh` (huia f0 -> f1-4 -> merge huia-cv5); queue v34l runs it as soon as ruru ends (~03:00), before the fillers.

- 2026-10-13 06:04 **huia fold 0: 0.8592 (k8 0.8600) vs indri f0 k16 0.8833 = −0.023**; losses concentrated in Fracture/Synovitis/Contusion/ACL/MCL (context beyond 64 mm). Routing works. Next: piopio (staged `outputs/kouprey/piopio_launch.sh.staged`), kokopu, 96 mm crops.
- 2026-10-13 11:43 **piopio f0: 0.8641 (k8 0.8649)**: +0.005 vs huia, −0.018 vs indri. Fracture +0.042 / Synovitis +0.020 / Contusion +0.011 vs huia; ACL −0.026. Blend indri+piopio w0.2 fold 0 0.8849 (+0.0016). Next: protect ACL's notch routing, component-overfit test, kokopu.

## Diagnosis 2026-10-13 — why huia / piopio trail indri (CPU forensics only; GPU untouched)

**Plain version.** The Spirit arms are not underfitting in the usual sense. At their best epoch they fit the training
set as well as indri (train AUC 0.942 vs 0.937); they generalise worse because each study shows them much less of the
knee, and the crops were also placed ~13 mm too high, cutting off most of the tibial plateau. The machinery (learning
rates, gradients, aggregator capacity, EMA, input normalisation) is healthy. The formulation most likely to beat indri
keeps indri's whole-knee input exactly, starts from indri's trained encoder, and adds correctly placed crops as a zoom
pathway (`guina`), with a no-crops twin (`kiwa`) to say what the crops add.

**Ranked causes, the forensic check behind each, and what would falsify it.**

1. **Information budget — PRIMARY.** Per study huia sees 13.35 crop stacks x k2 = 26.7 images x 256 tokens = 6.8k
   tokens of 64 x 64 mm windows (4,096 mm^2 each, 24 % of indri's 130 x 130 mm in-plane field) at only 1.35x indri's
   pixel density (0.286 vs 0.387 mm/px); indri sees 4.5 present slots x k4 = 18 images x 576 = 10.4k tokens of the full
   field in training, 15.6k at k6. Checks: (a) *matched-fit comparison* (curves): at train AUC ~0.94 indri holds out
   0.8827 and huia 0.8592 — train-holdout gap 0.054 vs 0.083, so the deficit is generalisation per unit of fit, not fit;
   (b) *per-label read*: the large losses are the findings whose evidence extends beyond a 64 mm window (Fracture
   −0.054, Synovitis −0.047, Contusion −0.041, ACL −0.038, MCL −0.032) while in-window findings sit near parity
   (Effusion +0.001, Medial Meniscus −0.006, Lateral OA ~0); (c) *context ablation already run*: piopio's whole-knee
   tokens recovered Fracture +0.042 / Synovitis +0.020 / Contusion +0.011 — and piopio's WHOLE pathway is itself below
   indri's (resized 336->224 = 0.58 mm/px, 256 instead of 576 tokens/img, k2 instead of k4), which is why it still
   trails indri by 0.018. *Falsifiers*: `kiwa` (indri's exact input + indri's encoder, Spirit readout, no crops) far
   below indri => the readout, not information, binds; `guina` ~= `kiwa` => crops add nothing even with context restored.
2. **"Underfit early" is mostly a metric artefact — cleared as a cause.** Both trainers score `train` with the LIVE model
   but report `holdout` = max(live, EMA). At ep7 huia's holdout 0.8254 is the EMA; its live holdout is 0.7991. Live-train
   minus live-holdout at ep7: huia 0.8336 − 0.7991 = 0.035, indri 0.8852 − 0.8439 = 0.041 — the same gap. huia does fit
   more slowly in epochs 1-10 (live train 0.834 vs 0.885 at ep7), as expected with less learnable signal per study
   (cause 1), then passes indri's train AUC by ep27 (0.942) and reaches 0.975 at ep37. *Falsifier*: a longer or
   higher-lr schedule that raises BOTH train and holdout.
3. **Crop placement bias — SECONDARY, measured, now fixed.** Joint-line detector (central coronal slices over the
   condyles; T1 dark band, FS bright band; checked by eye on 20 studies `outputs/smoke_runs/spirit_crops_v2jl_qa.png`,
   FS vs T1 agree <= 4 mm on 86 % of 300 studies): knee-frame joint line W median −16.0 mm (sd 7.9, 3,975 detected
   studies) against TF crop centres at W −2.6 => the v1 TF crop centre is above the joint in 96.3 % of studies (median
   12.4 mm); the 64 mm crop held a median 19.6 mm of tibia, < 10 mm in 13.5 %, joint outside the crop in 1.4 %.
   *Per-study test* (881 fold-0 holdout studies, permutation null): Contusion+Fracture ΔBCE (huia − indri) rises with
   the offset (Spearman +0.065, p 0.04) and the Contusion AUC gap is −0.057 in the high-offset half vs −0.024 low; but
   Fracture/ACL gaps are larger in the LOW-offset half and the all-label correlation is −0.017 (p 0.62). A real lever,
   small, concentrated on tibial findings (bone-bruise pattern). *Falsifier*: `almiqui` <= huia on Contusion/Fracture.
4. **Optimisation / capacity — cleared.** Optimizer groups identical to indri (encoder 8e-6, LoRA A 1e-5 / B 1.6e-4,
   new 1e-3; onecycle from max/25; 876 steps/epoch both). Encoder grad-norm median 2-3 in both; clipping (> 5) on 6-20 %
   of logged steps in both; aggregator grad 0.75 -> 0.13 over training; max-over-compartment gate opens to 0.13-0.17.
   *Component overfit test* (frozen pretrained DINOv2 tokens cached for 32 studies, aggregator + heads only, lr 3e-4):
   train AUC 1.000 by step 300, loss 0.2381 vs the soft-target floor 0.2363; with labels permuted across studies it
   memorises just as fast (1.000 by step 250) => capacity far exceeds the data; not the bottleneck. EMA (0.999 ~ 1.1
   epochs) is selected every epoch and adds +0.010-0.026: it helps, it does not lag. Minor flag: at the onecycle peak
   (ep7-9) huia's live holdout dips 0.8175 -> 0.7991 and live-EMA is 0.026 vs indri's 0.010 — a noisier aggregator at
   lr 1e-3, absorbed by EMA. *Falsifier*: `--lr-new 3e-4` improving holdout by > 0.004.
5. **Input sanity — cleared.** Crops use the package's per-series 1-99 % window like the 2D cache (centre-slice means
   74-133 vs 62-113 in the 2D cache, which carries more background; saturation 0.1-3.9 %); valid_frac ~1.0 (MCL COR 5 %
   of slices < 0.9, PF/POST <= 1 %); 11.1-11.6 slices per stack at 3.5-4.4 mm, so triplets are physically adjacent;
   LAT_TF mirroring consistent (columns run periphery -> notch in both TF compartments; XYZ stays physical, centre X
   +22.8 vs −22.5). Gap noted, not acted on: SAG_T1 is never cropped (indri uses it; guina gets it via WHOLE).

**Fixes built (CPU-verified; every flag defaults to the huia/piopio behaviour).**
- `spirit.crops.joint_line_w` + `crops_from_geometries(localise="jointline")`, builder `--localise jointline`
  (`--crop-mm` also exposed): every compartment centre moves along W by (detected joint line − mean W of the MED/LAT TF
  anchor centres); sources COR_T1 dark band -> COR_FLUID_FS bright band -> population median (−16.0). Deployable
  (numpy/pydicom). **`cache/spirit_crops_v2jl`** built for all 4407 studies in 392 s (sources T1 63.9 %, FS 26.3 %,
  fallback 9.8 %; shift median −13.5 mm; `jl.npy` = [w, shift, source, contrast]). Raw-DICOM detector vs the 2D-cache
  detector: median |d| 1.0 mm, 98 % <= 3 mm (60 studies); FS path with T1 hidden: 89 % <= 4 mm of the T1 answer.
  Default path reproduces `spirit_crops_v1` byte-for-byte (4 studies: masks, pixels, centres).
- `SpiritNet(encoder_img=336)` (dynamic pos-embed; equal to a static 336 encoder to 0.0 at native size),
  `whole_img=336` (WHOLE at native resolution, 576 tokens/img), `whole_mask=[...]` (finding queries barred from WHOLE;
  ACL mass on WHOLE measured exactly 0), `no_crops=True` (WHOLE-only control; gate untouched), `init_encoder_from()`
  (strict on `encoder.*` incl. factor-LoRA; indri fold 0 copies with max |diff| 0; refuses mis-shaped sources).
- Trainer: `--encoder-img --whole-img --whole-k-train --whole-k-eval --whole-mask-findings --no-crops --init-encoder`
  (`{fold}`/`{fsuf}` template; refuses a checkpoint of another fold), `--final-k-eval 8:16` (crops 8 / WHOLE 16, label
  `k8w16`). `predict_study_crops(..., whole_k=)` for deploy.
- **Verification**: defaults byte-identical to the pre-change code (snapshot) — data batches (huia, piopio; train and
  eval), init state_dicts (350 / 352 tensors), forward logits and attention (|d| = 0); trainer `variant()` /
  `spirit_cfg()` equal the stored `resume.pt` / `best.pt` of huia f0, **huia-f1 (the paused fold `spirit_launch.sh`
  resumes)** and piopio f0; huia/piopio best.pt strict-reload. CPU smokes (`outputs/smoke_runs/{guina,kiwa,almiqui,tapir}_cpu_smoke`,
  subset 4): forward/backward, grads into encoder blocks 3-11 / LoRA A+B / aggregator / gate (guina) and WHOLE embedding,
  all artifacts, `wmil_merge_folds` + `register_folds` accept them, best.pt strict reload, `predict_study_crops`
  reproduces preds_val to <= 2.6e-8 and the logged holdout exactly.

**Arms (fold 0; NOT launched; staged `outputs/kouprey/<arm>_launch.sh.staged`; priority by expected value).**

| # | arm | what it tests | control | est. GPU |
|---|---|---|---|---|
| 1 | `guina` | HYBRID: indri's exact WHOLE input (6 slots, 336 px, k4 train / k6 select, jitter 3) + localised 64 mm crops (k2) as a zoom pathway, one encoder initialised from indri's fold-matched best.pt, Spirit query aggregator over both; reads k8w16 / k8w22 | indri f0 0.8827 / k16 0.8833 / k22 0.8835; `kiwa` | ~11 min/epoch (indri ~6 + huia ~5), ~25-30 epochs => ~5 h; memory unmeasured (est. 5-7 GB) |
| 2 | `almiqui` | huia + per-study joint-line localisation (cache v2jl), nothing else | huia f0 0.8592 (k8 0.8600) | ~5 min/epoch, ~3 h |
| 3 | `kiwa` | guina with `--no-crops 1`: the readout control. guina − kiwa = what crops add; kiwa − indri = Spirit readout vs indri's anchored-query readout on the same input | indri f0; guina | ~6-7 min/epoch, ~3 h |
| 4 | `tapir` | guina + ACL barred from WHOLE (`--whole-mask-findings ACL`). CONDITIONAL: run only if guina's ACL AUC trails indri's by > 0.01 | guina | as guina |

Why this order: guina is the only arm aimed at beating indri (it starts from indri's input and weights); almiqui is cheap
and decides whether the queued huia x5 resume (v1 crops) should switch to v2jl crops; kiwa makes guina interpretable.
Caveat (selection leak, small): the init checkpoint was itself chosen at indri's val-optimal epoch on the same fold-0
holdout — the same kind of bias as any val-optimal checkpoint, carried once more; flag it when comparing guina to indri.

Launch commands (fold 0; identical text in the staged scripts):
```
# 1 guina
uv run python scripts/train_spirit_folds.py \
  --spirit-crops cache/spirit_crops_v2jl --whole-context 1 --whole-cache cache/dualstage_24sl_336px --whole-jitter 3 \
  --whole-img 336 --encoder-img 336 --whole-k-train 4 --whole-k-eval 6 \
  --init-encoder 'models/indri{fsuf}/fold{fold}/best.pt' \
  --final-k-eval 8:16,8:22 --folds 0 --out models/guina \
  --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
  --epochs 60 --patience 10 --seed 2026 --batch 4 --k-train 2 --k-eval 4 \
  --unfreeze-last 9 --lr-encoder 8e-6 --lr-new 1e-3 --factor-lora-r 8 --factor-lora-alpha 16 \
  --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --ema-decay 0.999 --grad-ckpt 1 --slice-jitter 1 --workers 6 --resume
# 2 almiqui = the huia command with  --spirit-crops cache/spirit_crops_v2jl --final-k-eval 8 --out models/almiqui
# 3 kiwa    = guina with  --no-crops 1 --final-k-eval 4:16,4:22 --out models/kiwa
# 4 tapir   = guina with  --whole-mask-findings ACL --out models/tapir
```
Read for each: `fold0_curve.jsonl` (holdout, `holdout_live`, train, hard/typical, `attn_own__*`, `attn_whole__*`,
`peak_mem_gb`), `scores_folds.json` (`best_holdout_k8w16` / `_k8w22` for guina/tapir), per-label vs indri
(Fracture, Contusion, ACL, MCL, Synovitis first), and per-study deltas vs indri before any verdict.

Not verified: GPU memory and epoch time of guina/kiwa (estimates above; the run logs `peak_mem_gb`); whether indri's
encoder, re-warmed through a full onecycle, drifts from its optimum before the crops pathway pays (watch guina's
first 5 epochs: holdout should start near indri's level, not at 0.73); the fallback 9.8 % of studies keep a ~6-8 mm
placement error; the Kaggle deploy of the hybrid (needs indri's 2D slot row + geometry, as piopio, plus the v2jl
builder in the kernel).

## Crop-size extensions 2026-10-13 (CPU-built and CPU-verified; NOT launched)

**Plain version.** The 64 mm crops lose on findings bigger than the crop or with no fixed position (fracture,
synovitis, contusion, ACL, MCL). Three new crop sets now exist on disk: (1) a different size per compartment (bigger
notch / posterior / patellofemoral crops, a tall MCL strip), (2) every crop again at 128 mm as a context level, and
(3) whole-bone coronal + sagittal views for contusion/fracture. Each comes as a crop-only arm (control `almiqui`) and
a hybrid on `guina` (control `guina`). Knee-size-scaled crops were NOT built: the size measure I could make is
noisier than the knee-size differences it would correct.

**Format.** A *view* (`cache/spirit_crops_v3*`) is a multipart directory: `meta.json` lists *parts*. Each part is
the v1 layout with its own pixel shape (S, H, W), a scale id, and `extent_mm.npy` [N, C, J, 2] (each stack's
w x h mm). A part can also be a read-only reference to `spirit_crops_v2jl`, optionally restricted (`keep`). Every
built part reuses v2jl's per-study joint line (`jl.npy`) and per-series intensity windows (`info.jsonl`), so all
scales of a series have identical localisation and intensities. Builder: `scripts/build_spirit_parts.py --view <v>`;
specs: `spirit.crops.PART_SPECS` / `VIEWS`; core: `spirit.crops.crops_from_spec` (+ `build_study_part`, header-only
Kaggle path). v1/v2jl code and caches are untouched.

| view | parts (compartment: box mm, px, mm/px, slab, S) | on disk | build |
|---|---|---|---|
| `v3sz` | v2jl{MED_TF, LAT_TF, MCL axial} 64 mm @224 (0.286) + `big336`: NOTCH 96 (0.286, slab 24), POST 90 (0.268, slab 30), PF 100 (0.298, slab 30) @336, S16 + `mclcor`: MCL coronal 64 (ML) x 120 (SI) mm @196x364 px (0.33), S12 | 47 GB | 739 s |
| `v3ms` | v2jl (all 64 mm stacks, scale 0) + `ctx128`: the same centres / slab / slices at 128 mm @224 (0.571, scale 1) | 34 GB | 388 s |
| `v3bone` | v2jl + `bone`: BONE = one coronal + one sagittal FS stack, 176 x 176 mm @336 (0.524), FOV-centred (no joint-line shift: the acquisition FOV, median 160 mm, p75 170, is the binding limit), slab +-56 mm, S24, scale 2 | 21 GB | 396 s |

mm/px choice: <= 0.33 wherever fine structure is read (ACL, menisci, MCL, cartilage), i.e. 336 px for the
90-100 mm crops. The bone view trades detail (0.52 mm/px) for field because bone bruises and fractures are large,
diffuse signals. MCL is a non-square 196 x 364 strip: no padding, because the encoder's dynamic pos-embed takes it as
is. The affine augmentation acts in normalised coordinates, so on this strip a rotation is slightly sheared
physically; the XYZ tokens follow it exactly either way.
Build stats: frame failures 0, decode failures 0; valid_frac NOTCH 0.999, POST 0.961, PF 0.914, MCL-cor 0.976,
ctx128 0.81-0.98, BONE 0.846 (corners outside the FOV are 0); mean slices/stack 13.2-14.8 (big336), 23.2 (BONE).
QA (looked at): `outputs/smoke_runs/spirit_crops_{v3sz,v3ms,v3bone}_qa.png`, 6 studies (L+R), all tiles at one mm
scale with the 64 mm window outlined. NOTCH shows the notch with ACL/PCL (sag) and both condyles (cor); PF shows
patella + trochlea; POST shows the posterior condyles + popliteal soft tissue; the MCL strip runs from distal femur to
proximal tibia along the medial edge; ctx128 frames the whole joint around each 64 mm window; BONE shows distal
femur -> proximal tibia in both planes.
Checks: ctx128 vs v2jl on 28 studies: identical masks / centres / inplane, and the ctx crop's centre equals the 64 mm
crop 2x-downsampled to 0.98 grey levels mean. **Header-only parity** (manifest vs `build_study_part` from DICOM headers,
10 studies L+R, every view): 0 pixel / mask / centre / extent differences. Re-detecting the joint line from pixels (as
the kernel would) reproduces v2jl's jl to 0.0 mm.

**Knee-size scaling (item 3): NOT built.** `spirit.crops.plateau_width` measures the tibial-plateau width at the
detected joint line, using columns where a dark (T1) / bright (FS) joint band sits between marrow above and below.
On 240 random studies (`outputs/smoke_runs/spirit_v3_ks_probe.json`): T1 median 70.0 mm, sd 9.3; FS median 59.0,
sd 8.5. On the 110 studies with both, T1 - FS has median +11.0 mm, only 17 % agree within 5 mm, and r = 0.42. The
noise (~9 mm) is larger than the anatomical spread a scale factor would correct (~6 mm on ~75 mm, +-8 %), so scaling
would mostly inject noise. A learned bone mask would be the robust measure; `CompSpec.size_scale` + `size_factor`
are already plumbed for that.

**Model / trainer (all new paths; flags default to the old behaviour).** `--spirit-crops <view>` selects the
multipart path automatically. `SpiritNet(parts=...)` encodes each part through the ONE encoder; a part whose shape is
not the crop size needs `--encoder-img` (dynamic pos-embed; 336 for v3sz / v3bone, and for every hybrid because of
indri's init). Tokens = proj + Fourier(XYZ, using each stack's own w/h extent) + compartment + plane + contrast +
**scale embedding** (`scale_emb`, 3 x 256, own RNG, no decay). One compartment seen at two scales is ONE compartment:
it shares the PREFERRED attention bias and the max read. The **Contusion/Fracture max read runs over every
compartment of every part**, including the 128 mm level and BONE. Stack dropout is one bag across all parts. Hybrids
add WHOLE exactly as guina does. `predict_study_crops(model, [part dicts], ...)` is the deploy entry (one dict per
part: v2jl `build_study_crops(localise="jointline")` output, then `build_study_part(..., jl_w=, windows=)` with that
study's v2jl jl / windows). `--no-crops` is refused for views.

**Verification (CPU).**
- Defaults byte-identical, old snapshot vs new code (`outputs/smoke_runs/spirit_v3_defaults_identity.json`), for huia /
  piopio / almiqui / guina / kiwa: trainer `variant()`, `spirit_cfg()`, `model_kwargs()` equal; train + eval batches
  equal; init state_dicts equal (keys and values); forward logits and attention |d| = 0.
- Smokes `outputs/smoke_runs/{douc,guigna,avahi,mirza,cusimanse,mhorr}_cpu_smoke` (subset 8, 2 epochs, batch 2,
  k 1/2, random encoder; hybrids init from indri f0): forward/backward OK; grads > 0 into encoder blocks 3/7/11,
  factor-LoRA A and B, aggregator, comp/scale embeddings, pos MLP, gate, tok_head (+ whole_emb / whole_bias);
  blocks 0-2 exactly 0 (frozen). scale_emb rows with grad = the scales present ([0] v3sz, [0,1] v3ms, [0,2] v3bone).
  best.pt strict reload; `predict_study_crops` (deploy path) reproduces preds_val to <= 2.9e-8 and the logged holdout
  exactly; `wmil_merge_folds` + `register_folds` accept the artifacts; `--resume` of a finished fold matches
  `variant()` and re-scores k3 identically (|d| = 0). (`verify.json` in each smoke dir.)

**Arms (fold 0; mix labels; staged `outputs/kouprey/<arm>_launch.sh.staged`; ordered by expected value).**
GPU estimates scale the measured huia (290 s/epoch, 6.9k train tokens/study, 3.5-3.6 GB) and guina (712 s/epoch,
17.2k tokens) linearly by training tokens per study (~42 s per 1k); memory = 1.6 GB state + activations scaled the
same way. Not measured: the run logs `peak_mem_gb`.

| # | arm | view | what it tests | control | tokens/study | est. epoch / mem / total |
|---|---|---|---|---|---|---|
| 1 | `douc` | v3sz + WHOLE, indri init | right-sized crops for ACL/MCL/POST/PF on top of the hybrid | guina; indri f0 | 21.5k | ~15 min / ~7.7 GB / ~6.5-7.5 h |
| 2 | `avahi` | v3bone + WHOLE, indri init | whole-bone views for Contusion/Fracture on top of the hybrid | guina | 19.4k | ~14 min / ~7.1 GB / ~6-7 h |
| 3 | `guigna` | v3sz crop-only | crop sizes in isolation (same 64 mm TF/MCL-ax stacks as almiqui) | almiqui | 11.1k | ~8 min / ~4.8 GB / ~4.5-5.5 h |
| 4 | `mirza` | v3ms crop-only | two-scale pyramid: crops get their own context | almiqui | 13.7k | ~10 min / ~5.5 GB / ~5.5-6.5 h |
| 5 | `cusimanse` | v3bone crop-only | bone views in isolation | almiqui | 9.0k | ~6.5 min / ~4.2 GB / ~4 h |
| 6 | `mhorr` | v3ms + WHOLE, indri init | context level on top of WHOLE. LOWEST: ctx128 (0.57 mm/px) mostly duplicates WHOLE (130 mm @0.39) | guina | 24.1k | ~17 min / ~8.5 GB / ~7-8.5 h |

Why this order: guina is the arm aimed at beating indri (k4 holdout 0.8734 at its epoch 2), so the hybrids that fix
its two measured weaknesses come first. douc is first because its target findings carry the larger losses (ACL
-0.038, MCL -0.032, Synovitis -0.047 vs indri) and guina's WHOLE already covers part of the bone signal that avahi
adds. The crop-only arms are cheaper and attribute each change cleanly against almiqui.

Launch commands (fold 0; identical text in the staged scripts):
```
# common tail (= guina's):  --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
#   --epochs 60 --patience 10 --seed 2026 --batch 4 --k-train 2 --k-eval 4 --unfreeze-last 9 --lr-encoder 8e-6 \
#   --lr-new 1e-3 --factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 \
#   --ema-decay 0.999 --grad-ckpt 1 --slice-jitter 1 --workers 6 --resume
# HYB = --whole-context 1 --whole-cache cache/dualstage_24sl_336px --whole-jitter 3 --whole-img 336 --encoder-img 336 \
#       --whole-k-train 4 --whole-k-eval 6 --init-encoder 'models/indri{fsuf}/fold{fold}/best.pt' --final-k-eval 8:16,8:22
1 douc      : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3sz   HYB --folds 0 --out models/douc      <tail>
2 avahi     : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3bone HYB --folds 0 --out models/avahi     <tail>
3 guigna    : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3sz   --encoder-img 336 --final-k-eval 8 --folds 0 --out models/guigna <tail>
4 mirza     : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3ms   --final-k-eval 8 --folds 0 --out models/mirza <tail>
5 cusimanse : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3bone --encoder-img 336 --final-k-eval 8 --folds 0 --out models/cusimanse <tail>
6 mhorr     : uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v3ms   HYB --folds 0 --out models/mhorr     <tail>
```
Read for each: `fold0_curve.jsonl` (holdout, `holdout_live`, train, hard/typical, `attn_own__*`, `attn_whole__*`,
`peak_mem_gb`), `fold0_attn.jsonl` (attention mass per finding x compartment, where BONE / the merged scales show up),
`scores_folds.json` (k8 / k8w16 / k8w22), per-label vs the control (Fracture, Contusion, ACL, MCL, Synovitis first), and
per-study deltas before any verdict.

Not verified: GPU memory and epoch time (estimates above); the crop-only arms build the encoder at 336 with a dynamic
pos-embed while almiqui builds it statically at 224. 224-px inputs are then resampled from a 24x24 pos grid instead of
16x16, a small confound against almiqui (mirza has no 336 part, so it keeps almiqui's static build). Not done: the
Kaggle kernel wiring for multipart members (the builders are deployable and parity-checked; the kernel must run the
v2jl builder first and pass its jl / windows on).

## guina fold 0 — divergence at peak LR (2026-10-14 22:0x, while running)
- Resumed from ep2 (0.8734). Best k6 **0.8753 @ep5**; val then fell 0.8732 -> 0.8730 -> 0.8670 -> 0.8501 (ep9) while TRAIN fell 0.9349 -> 0.8445.
- Step log: loss 0.354 (ep5-6) -> 0.383 (ep8) -> 0.428 (ep9) -> 0.519; grad-norm median 2.6 -> 5.5, max 25.6; clipped 2/35 -> 21/36 batches; onecycle LR reached its peak (1e-5 printed group) at ep9.
- Diagnosis: optimisation divergence as the one-cycle warmup hits peak LR on an encoder that STARTS from indri's converged weights (indri's own schedule never re-warmed a trained encoder). Not a verdict on the hybrid (nn-forensics: plumbing failure; checked: loss scale, grad norm/clipping, schedule position).
- Next formulation (staged, not run): same guina, but (a) no LR re-warm: constant low LR or cosine from 0.3x peak, (b) encoder + LoRA LR /5 (init from a trained model), (c) grad-clip unchanged. Control indri f0 0.8827 (selection-leak caveat).

- guina FINAL (23:24): best 0.8753 @ep5; k8w16 0.8766 / k8w22 0.8771 vs indri f0 k16 0.8833; every label trails (ACL −0.018, Fracture −0.032, Synovitis −0.030). Under-trained + diverged; kakariki (cosine, no re-warm) is the fair test; tapir deferred until kakariki reads.

- kakariki FINAL (02:30): stable; best 0.8758 @ep5; k8w16 0.8766 / k8w22 0.8767 = guina; −0.0067 vs indri k16; ACL −0.017, Synovitis −0.033, Fracture −0.014. Plateau is formulation, not LR. kiwa decides crops vs re-training; tapir deferred to kiwa. Next formulations if kiwa ≈ indri: freeze the encoder + full-view head (train only the crop branch + fusion), or residual crop logits added to indri's frozen logits (zero-init gate).

- almiqui FINAL (05:21): 0.8617 @24 / k8 0.8619 vs huia 0.8592 / k8 0.8600 (+0.0019, floor). Joint-line crops: LatMen +0.024, Fracture +0.041, Contusion +0.018, ACL −0.024 (notch crop lower). The localisation fix works per label; the ACL loss suggests the NOTCH crop centre needs its own offset above the joint line.

## Decomposition result (2026-10-15)
- kiwa (no crops) w16 0.8755 vs kakariki (crops) 0.8766 vs indri 0.8833: crops +0.001, re-training indri in this pipeline −0.008. Synovitis −0.037 in BOTH => re-training, not crops.
- tapir not run (ACL deficit is re-training).
- NEXT: Spirit-as-residual = frozen indri (encoder + indri head, logits l_indri) + crop branch producing delta logits, gate zero-init: logit = l_indri + g * delta. Starts exactly at indri. Needs: load indri's full model (infer_v2.build_member), crop branch from src/spirit/model.py, gate param, train only crop branch + gate. Name it on build. douc/avahi/mhorr (hybrid crop-size arms) inherit the same re-training ceiling -> recommend switching them to the residual formulation before they run.

## Spirit-as-residual (2026-10-15)

**Plain version.** Keep indri exactly as it is, frozen, and let the crop branch learn only a correction on top of
indri's logits. A per-finding gate starts at 0, so on step 0 the model *is* indri (checked bitwise). If the crops carry
information indri lacks, the gate opens. If not, the run stays at indri's score and indri itself is never damaged.
This targets the measured problem: crops are worth about +0.001, while re-training indri's converged encoder inside
the Spirit pipeline costs about −0.008 (kakariki k8w16 0.8766, kiwa 0.8755, indri f0 k16 0.8833).

**Design.** `logit = l_indri(study) + g ⊙ delta(study)`.
- `l_indri`: indri's fold-matched `best.pt` (`--residual-base 'models/indri{fsuf}/fold{fold}/best.pt'`, other folds
  refused), built by `infer_v2.build_member` (the Kaggle loader), eval mode, no grad, every parameter frozen. Same input
  as indri's training and scoring: `cache/dualstage_24sl_336px` + `normalise_meta(slot_meta)` + xview geometry
  (`xview_deploy.DeployXgeo` on the lift3d manifest), deterministic centres, fp32 (`spirit/residual.py: indri_logits`).
- **Base cache (exact).** At jitter=False eval-mode indri draws no randomness, so its logits are a pure function of
  (checkpoint, study, k). `BaseLogitCache` stores them per (checkpoint sha256, k) in `cache/residual_base/<sha16>/k<k>.npz`
  and computes rows only when missing. A fold needs k6 for train + holdout (training base + selection + train metric),
  plus k16 / k22 for the holdout only (finals). Every residual arm on that fold reuses the cache. During training indri
  never runs, so per step the cost is the crop branch alone.
- `--residual-base-train live` (option, not staged): frozen indri runs every step on indri's *training* windowing
  (k4 centres, jitter ±3, own RNG stream per (seed, epoch, batch), autocast, no affine aug / slot dropout). This gives
  a noisier, less in-sample training base. Selection and finals still use the exact cached base.
- `delta`: `SpiritNet(residual=True)` = the existing crop branch (crop-only, no WHOLE: indri supplies the full view).
  Encoder initialised from indri's fold-matched encoder + factor-LoRA (`--init-encoder`, `--encoder-img 336`). Last 9
  blocks @8e-6 + LoRA (kakariki's recipe, cosine from 0.3×, no re-warm). `--freeze-encoder 1` = cheaper option where
  only the aggregator, embeddings, heads and gates train (2.39M params). I chose the trainable version: the crop-only
  recipe at this size has been measured (almiqui: 3.65 GB, ~5 min/epoch), so it fits <12 GB, and only a trainable
  encoder can adapt to the 64 mm / 0.29 mm/px crops.
- `g = SpiritNet.res_gate` (12,), init `--residual-gate-init 0`, no weight decay, lr_new. It is built last with a
  constant init, so `residual=False` leaves every parameter, the init RNG stream and state_dict keys unchanged.
- Finals: `--final-k-eval 8:16,8:22` = crops k8 + indri k16 / k22 (labels `k8w16` / `k8w22`; for residual arms "w"
  means indri's full view). Selection is crops k4 + indri k6.
- Logged: `res_gate_mean / res_gate_absmax / res_gate{finding}` per epoch, `g__res_gate` and `res_gate` per step,
  "indri ALONE" holdout at k6/k16/k22 at fold start, and `fold{f}_meta.json["residual_init"]` (init check).
- Refused combinations: `--residual-base` with `--whole-context` / `--no-crops`, and `--residual-base-*` without
  `--residual-base`.

**Verification (CPU; `outputs/smoke_runs/{muriqui,surili}_cpu_smoke/verify.json`).**
- Defaults are byte-identical to the pre-change code (snapshot vs new). Trainer `variant()` / `spirit_cfg()` /
  `model_kwargs()` match for huia, piopio, almiqui, guina, kakariki and kiwa (from their config.json), and for the staged
  douc / avahi / mhorr / guigna command lines. The stored `scores_folds.json` variants match. Stored best.pt
  `spirit` blocks match for huia, piopio and almiqui; for guina / kakariki / kiwa only `final_k_eval` differs, a
  config.json artifact that the old code shows too. SpiritNet init state_dict keys and values match, and forward logits
  and attention match with |d| = 0. `src/spirit/data.py` / `crops.py` are untouched, so data batches cannot change.
- The indri path reproduces indri. On 12 fold-0 holdout studies, `indri_logits` (CPU) vs indri's stored GPU
  predictions gives max |Δp| 6.2e-6 at k6 (`models/indri/fold0/preds_val.csv`) and 3.1e-6 at k16
  (`models/indri-keval/eval_k16_fold0.csv`). This is CPU-vs-GPU fp32 noise.
- Init equivalence. With g = 0 the residual logits are **bitwise equal** to indri's (`torch.equal`, while delta is
  O(1)). The smoke's step-0 holdout equals indri-alone exactly (0.898214 = 0.898214 on the 8-study subset); max |Δp|
  is 6e-8, which is float32 sigmoid rounding (the same 6e-8 appears for an identical input computed in a different
  block shape).
- Gradient flow. Gate at 0: the gradient reaches only `res_gate`; encoder, LoRA and aggregator gradients are exactly 0
  (expected). After one step: blocks 3-11, LoRA A/B, aggregator and gate all get gradient; blocks 0-2 get 0 (frozen).
  Live base: `requires_grad False`, no grad_fn, 0 indri params requiring grad, indri in eval mode, 0 indri `.grad`
  after backward. Live k4-jitter vs cached k6 logits differ by up to 0.65 (different windows, as intended).
- 2-epoch `--subset-n 8` smokes. muriqui (v2jl) and surili (v3sz multipart, `forward_multi`) pass, and so does a
  live-base + `--freeze-encoder` smoke. All write every artifact. `wmil_merge_folds` and `register_folds` accept them
  (`*_cpu_smoke_merged`). best.pt reloads strictly. `predict_study_crops(..., base_logits=)` (the deploy path)
  reproduces preds_val to ≤ 2.9e-8 and preds_val_k2w16 to ≤ 3.0e-8, and reproduces the logged holdouts exactly.
  `--resume` of the finished fold passes the variant check and re-scores identically. The 8-study holdout stays at
  0.8982 because the gate is still ~1e-3 after 8 steps: a plumbing check, not a score.

**GPU estimates (unmeasured; the run logs `peak_mem_gb`).**
- muriqui ≈ almiqui (same crops and token budget; the encoder is built at 336 with a dynamic pos-embed, crops stay
  224 px / 257 tokens): ~296 s/epoch (141 s train), peak ~3.7 GB, ~25-35 epochs, about 2.5-3 h.
- First residual arm on fold 0: one-off base cache ≈ 19 min (k6 × 4407 + k16 / k22 × 881, scaled from indri-keval's
  290 s for 870 studies at k16).
- surili ≈ guigna's estimate: ~8 min/epoch, ~4.8 GB, ~4-5 h.
- Live base: about +2 min/epoch and +1-1.5 GB. Frozen encoder: roughly ⅓ of the epoch time and <2 GB.

**Deploy (Kaggle, header-only; kernel wiring NOT done).** For each study:
1. The indri member's logits come from the existing anchored path (`build_cache` slot row, `apply_meta` with the
   manifest's frozen stats, `xview_deploy.geometry_for_chunk` → `DeployXgeo`) run through `spirit.residual.indri_logits`
   at the base k. Use logits, not `predict_member`'s probabilities.
2. The crop branch uses the existing header-only builders (v2jl `build_study_crops(localise="jointline")`; v3sz adds
   `build_study_part`).
3. Combine with `predict_study_crops(model, crops, k, base_logits=...)`.

Extra cost over indri ×5 at k16 (80 units ≈ 4.7 h), from tokens per window (crop k-window vs indri window: v2jl 1.32×,
v3sz ≈ 2.1×):
- muriqui ×5 at crop k8: +~53 units → ~7.8 h. At crop k4: +~27 units → ~6.3 h.
- surili ×5 at crop k8: +~85 units → ~9.7 h, **over the 9 h cap**. At crop k4: ~7.2 h.

Plus the CPU crop build. The 336-px crops have quadratic attention, so the v3sz figure is a lower bound. Deploy
residual members at crop k4 unless k8 is measured to be worth the time.

**Staged (NOT launched): `outputs/kouprey/muriqui_launch.sh.staged`, `outputs/kouprey/surili_launch.sh.staged`.**
```
uv run python scripts/train_spirit_folds.py --spirit-crops cache/spirit_crops_v2jl --encoder-img 336 \
  --init-encoder 'models/indri{fsuf}/fold{fold}/best.pt' \
  --residual-base 'models/indri{fsuf}/fold{fold}/best.pt' --residual-base-k-eval 6 --residual-base-train cache \
  --lr-schedule cosine --lr-start-frac 0.3 --final-k-eval 8:16,8:22 --folds 0 --out models/muriqui \
  --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
  --epochs 60 --patience 10 --seed 2026 --batch 4 --k-train 2 --k-eval 4 \
  --unfreeze-last 9 --lr-encoder 8e-6 --lr-new 1e-3 --factor-lora-r 8 --factor-lora-alpha 16 \
  --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --ema-decay 0.999 --grad-ckpt 1 --slice-jitter 1 --workers 6 --resume
# surili = the same with  --spirit-crops cache/spirit_crops_v3sz --out models/surili
```
Controls: indri f0 k6 0.8827 / **k16 0.8833** / k22 0.8835 (the run prints "indri ALONE" itself) and kakariki k8w16
0.8766. What to read: `best_holdout_k8w16` / `_k8w22` against indri k16 / k22. Also the per-finding `res_gate` (which
findings open the gate), per-label deltas against indri (Fracture, Contusion, Lateral Meniscus first, where almiqui's
joint-line crops gained), and per-study deltas against indri before any verdict. Selection-leak caveat as for guina:
indri's checkpoint was chosen on this same fold-0 holdout.

**Known risks / not verified.**
- In-sample training base: on training studies indri's eval logits are in-sample (train AUC ~0.937 vs holdout 0.883),
  so delta is fit against a base that is more confident than it is on the holdout. If the gate stays ~0, try `live`
  next. An OOF training base (each training study's base from its own fold model) is not built: indri-f{j} trained on
  fold 0, which is a second-order leak into the fold-0 read.
- Slow start: gate 0 × a small head (std 0.02). The gate moves ~lr per step (~0.25 per epoch at 3e-4), so it should
  open within the first epochs. If it does not, `--residual-gate-init 0.05` breaks exact init only by 0.05·delta.
- Not measured: GPU memory, epoch time and base-cache time (above); the Kaggle kernel wiring.

**Recommendation for douc / avahi / mhorr: re-base them on the residual formulation before they run.** All three
re-train indri's encoder through the WHOLE pathway, which kakariki / kiwa measured to cost ~−0.008. On the residual,
WHOLE is redundant (indri is the full view), so each becomes a crop-only residual arm:
- douc = v3sz + WHOLE → **surili** (staged above).
- avahi = v3bone + WHOLE → `--spirit-crops cache/spirit_crops_v3bone` with the muriqui command (name it on build).
- mhorr = v3ms + WHOLE → `--spirit-crops cache/spirit_crops_v3ms` (lowest priority, as before).

Suggested order: muriqui first (cheapest, cleanest test of the formulation, ~3 h), then surili, then the v3bone
residual. The queue (`queue_v34t.sh`, which still lists douc / avahi / mhorr) was not edited; swapping them is the
user's call.

### OOF base (2026-10-15)

**Plain version.** muriqui cannot learn because, on its training studies, indri has already seen the answers: the
base it corrects is indri fold-0's member scoring the studies it trained on, which it ranks almost perfectly. The
residual therefore gets a near-empty target, and its gate shrinks instead of opening. The fix is to give every
training study the score of the indri member that never saw it (the member of the fold where that study is held out).
Then the crop branch trains against the same kind of errors it will meet on the holdout and on the test set.

**Measured (CPU, no GPU used).** On the 3526 fold-0 training studies, the in-sample fold-0 member (muriqui's train
base, `cache/residual_base/4c84a4feca030957/k6.npz`) scores macro AUC **0.9316**. indri's genuine OOF on the same
studies (`models/indri-cv5/oof.csv`) scores **0.8823**, and the two correlate at Spearman 0.926 over the pooled cells.
That gap is muriqui's missing training signal. Live run, epochs 1-4: holdout fixed at 0.88268, gate mean
0.0019 → 0.0014, train 0.948. `--residual-base-train live` does not help, because it is still the fold-0 member,
still in-sample.

**Flag.** `--residual-base-train oof` (`scripts/train_spirit_folds.py`; `spirit.residual.oof_base_logits`). For a
training study i of outer fold f: base = `--residual-base` formatted with j = fold(i) (report-hash folds), i.e.
`models/indri{fsuf}/fold{j}/best.pt` (indri, indri-f1..f4; `models/indri-cv5/fold*/best.pt` are symlinks to them).
This is the same deterministic k-window logit routine, through the same exact `BaseLogitCache` (one file per member
sha256 and k). Each member's checkpoint `fold` must equal j, the outer fold may not appear among the training
studies, and the template must contain `{fold}`. The holdout base is unchanged: the fold-f member, k6 for selection
and k16 / k22 for the finals. In oof mode the fold-f member is computed on the holdout only. The train metric is
scored with the oof base, i.e. the base the model trains on. A log line compares the oof base AUC with the in-sample
member AUC on the training studies, using cached values only.
- Saved `preds_val.csv` are probabilities. The cached logits were computed fresh, not inverted from them. The saved
  preds *are* the same windowing: the GPU k6 cache matches `models/indri/fold0/preds_val.csv` on all 881 studies to
  max |Δp| 3.5e-7.
- Defaults are byte-identical. `variant()` / `spirit_cfg()` / `model_kwargs()` were not edited. Re-parsing the
  muriqui / kakariki / kiwa / douc command lines with the new code reproduces muriqui's config.json `spirit` and
  resume.pt variant, plus kakariki / kiwa best.pt `spirit`, resume.pt and scores_folds variants (all True). In
  non-oof modes the base construction and the train-metric kwargs are unchanged expressions. No existing cache file
  was written.

**Verification.**
- `scripts/build_residual_oof_base.py --folds 1,2 --limit 4 --compare` on CPU with a scratch cache: members f1 and f2
  on 4 of their own holdout studies each vs their stored GPU `preds_val.csv` gives Spearman 1.000000 and max |Δp|
  3.9e-6 / 4.2e-6 (CPU-vs-GPU fp32).
- Smoke `outputs/smoke_runs/whio_cpu_smoke` (CPU, `--subset-n 8`, 2 epochs, batch 2, k1/k2, final 2:6): the 8
  training studies took their base from members f1 (1), f2 (2), f3 (3) and f4 (2). On those studies the oof base
  scores 0.8270 against 0.8982 for the in-sample member. RESIDUAL INIT CHECK: step-0 holdout 0.898214 = indri alone
  0.898214, max |Δp| 1.2e-7. Every artifact was written. `wmil_merge_folds` + `register_folds` accept it
  (`whio_cpu_smoke_merged`). Plumbing only, not a score.

**Staged (NOT launched): `outputs/kouprey/whio_launch.sh.staged`.** muriqui's command with
`--residual-base-train oof`, out `models/whio`, log `outputs/kouprey/whio.log`. Step 1 runs
`build_residual_oof_base.py --folds 0,1,2,3,4 --k 6`, which builds the OOF cache when the launch runs (GPU free).
- Fold 0 rows are already cached, so step 1 computes members f1-f4 on their own holdouts: 3526 studies. Scaled from
  muriqui's measured 4407 studies at k6 in ~6 min, that is **~5-6 min GPU** plus ~4 member loads.
- After that build, the OOF base for every outer fold (1-4) is already cached. Each fold then needs only its own
  holdout at k16 / k22 (fold-f member; ~2 × 5 min for folds whose k16/k22 are not cached).
- Training cost = muriqui's (~5 min/epoch); the base is read from the cache.
- Read: the gate should grow (muriqui's shrank), holdout vs indri f0 0.8827 / k16 0.8833.

**Deploy implication (not wired).**
- Training (oof): base = a single indri member that never saw the study.
- Holdout: base = the fold-f member, again unseen. Consistent.
- Test, option A, fold-f member as base: also a single unseen member. **This is the closest match to training.**
  Ship each residual member f paired with its own indri fold-f member, then average the five residual outputs.
  Cost = indri ×5 + 5 crop branches, the same as the "muriqui ×5" estimate above.
- Test, option B, the indri ×5 average as base: a better base (×5 ≈ +0.008 LB over one member), but the delta was
  learned against single-member errors, and averaging shrinks logit spread. delta may over-correct errors the
  average has already removed. Mismatch, unmeasured. It could be measured locally only by scoring a holdout with
  the ×4 OOF-member average, which is not cached.
- A smaller residual mismatch remains: the train base mixes four members (four slightly different logit scales);
  the holdout and test bases come from one member.

**Gate learning rate (reported, not implemented).** `res_gate` sits in the `new_nd` group (lr_new 1e-3 × 0.3 =
3e-4 at start, cosine, no weight decay), the same lr as the heads. The gate's movement is limited by its gradient,
not by its lr. With an in-sample base that gradient carries almost no signal, so a multiplier would only amplify
noise. If whio's gate still stalls with the honest base, add `--residual-gate-lr-mult`. That means a separate
param group for `res_gate`, created only when mult ≠ 1 so default optimizer state and resume stay identical. It is a
~10-line change.

- 2026-10-15 douc (v3sz hybrid) k8w16 0.8779 / k8w22 0.8781: best hybrid so far, +0.0013 vs kakariki, still −0.0054 vs indri. Ceiling = re-training. muriqui (frozen residual, in-sample base) = indri exactly. Next: whio (OOF base, v2jl) then a v3sz OOF-base residual (surili with --residual-base-train oof).

### ruru base (2026-10-15)

**Plain version.** The same residual (frozen base + gated crop correction, honest OOF training base) can now sit on
**ruru** (indri + ViT-Adapter) instead of indri, so if whio shows the crops add, the stronger base is ready. Nothing
about the trainer's defaults changed. The ruru-base arm is staged as **tawaki**, not launched.

**Flags.** No new flag was needed. ruru's folder naming fits the existing `{fsuf}` template exactly:
`--residual-base 'models/ruru{fsuf}/fold{fold}/best.pt'` resolves to `ruru/fold0`, `ruru-f1/fold1` … `ruru-f4/fold4`
(the `models/ruru-cv5/fold{fold}/best.pt` symlinks point to the same files, and the cache is keyed by sha256, so
either path hits the same cache). The same template goes to `build_residual_oof_base.py --base`. A
`--residual-base-paths` list was not added because the template already covers ruru.
- Code changes (behaviour-neutral): the trainer resolves the fold-f base through `spirit.residual.member_path` (the
  same rule the OOF builder already used, instead of a duplicated inline `format`), and the help text names
  ruru. `load_indri_member` docs and errors now say "anchored-query v2 member": `infer_v2.build_member` already
  rebuilds `vit_adapter` / `factor_lora` / `xview` from the checkpoint header. `BaseLogitCache` logs the base's
  architecture (fold, lq, LoRA r, ViT-Adapter blocks, stored holdout). `build_residual_oof_base.py --compare`
  checks against `preds_val_k{k}.csv` when k ≠ 6.
- Names left as they were: the log line "holdout of indri ALONE" and the `residual.deploy` text in `variant()`
  still say "indri". Changing the variant text would change muriqui/whio configs and break `--resume`. For a ruru
  run, read "indri" as "the base".
- ruru base shas (sha16): f0 `bb1b10396328b368`, f1 `e585d9a83a7611d1`, f2 `bf674a3386a888cb`, f3 `8460d168a5a3d01d`,
  f4 `13c90e467e8c460d`. Nothing is cached under `cache/residual_base/` yet; the CPU checks used a scratch cache,
  which has since been deleted.

**Verification (CPU, `outputs/smoke_runs/tawaki_cpu_smoke/verify.json`).**
- The base reproduces ruru. With `build_residual_oof_base.py --base 'models/ruru{fsuf}/fold{fold}/best.pt' --folds 0,1
  --limit 8 --compare`, on 8 holdout studies per fold, the logits match ruru's stored GPU predictions:
  - k6 vs `preds_val.csv`: Spearman 1.000000, max |Δp| 2.42e-6 (f0) / 2.34e-6 (f1)
  - k16 vs `preds_val_k16.csv`: Spearman 1.000000, max |Δp| 1.93e-6 / 2.24e-6

  This is CPU-vs-GPU fp32 noise, the same size as indri's (3-6e-6).
- Init. With the gate at 0, the residual logits are **bitwise equal** to ruru's logits (`torch.equal`, 8/8 studies).
  The trainer's RESIDUAL INIT CHECK gives step-0 holdout 0.881349 = ruru alone 0.881349 (max |Δp| 3.0e-8).
- Defaults byte-identical. Re-parsing the muriqui / whio / kakariki / tawaki command lines with the pre-change and
  new trainer gives identical `variant()` / `model_kwargs()` / `spirit_cfg()`, and muriqui / kakariki also match
  their stored config.json.
- Smoke: OOF mode, ruru base, `--subset-n 8`, 2 epochs, batch 2, k1/k2, final 2:16. The 8 training studies took
  their base from ruru f1 (1), f2 (2), f3 (3) and f4 (2). The oof base scores 0.8093 against 0.8813 for the
  in-sample f0 member, the same in-sample gap whio exists to remove. Every artifact was written.
  `predict_study_crops(..., base_logits=)` (the deploy path) reproduces preds_val to 2.7e-8 and preds_val_k2w16 to
  3.0e-8. `wmil_merge_folds` + `register_folds` accept it (`tawaki_cpu_smoke_merged`). This is plumbing only, not
  a score.

**Staged (NOT launched): `outputs/kouprey/tawaki_launch.sh.staged`.** It is whio's command with exactly one
change: the base is ruru, in both the OOF build (`--base`) and `--residual-base`. The crop branch is still
initialised from indri's encoder (`--init-encoder indri`, as in whio), so tawaki vs whio isolates the base swap.
The rest is unchanged: OOF mode, v2jl crops, mix labels, finals `8:16,8:22` (k8w16 / k8w22, where w is the ruru
base k), log `outputs/kouprey/tawaki.log`. Step 1 builds ruru's OOF k6 cache for all 4407 studies.
Controls: ruru f0 alone at k6 0.8835 / **k16 0.8865** / k22 0.8867 (the run prints this itself), and whio (the same
recipe on the indri base).

**GPU estimate (unmeasured).** These assume ruru's forward costs 1.1-1.3× indri's.
- OOF k6 build: 4407 studies, ~7-8 min.
- Fold-0 holdout at k16 / k22: 881 studies, ~15 min.
- Training: the base is cached, so this equals whio (~5 min/epoch, ~3.7 GB, 25-35 epochs, ~2.5-3 h).
- Total ~3-3.5 h. After the build, folds 1-4 need only their own holdout at k16 / k22.

**Deploy cost.** The ruru base must run at **batch 2** at k16, because the adapter ViT at k16 batch 4 OOM'd on the
T4 (0.500 LB). Locally, `BaseLogitCache` uses 32 // 16 = 2, which matches. Under option A (each residual member
paired with its own ruru fold-f member):
- Base alone: ruru ×5 at one k16 view is 80 units ≈ 4.7 h (RURU-X5-K16 ran inside the cap).
- Plus crop branches at k8: +~53 units ≈ 7.8 h, close to the 9 h cap.
- Plus crop branches at k4: +~27 units ≈ 6.3 h.

Deploy at crop k4 unless k8 is measured to be worth the time, and add the CPU crop build on top. The kernel
wiring is not done (as for indri).
- 2026-10-15 avahi (v3bone hybrid) k8w16 0.8757 / k8w22 0.8761: crop layouts within 0.002 (douc 0.8779 best). whio started 18:48.

### First-order residual init (2026-10-15)

**Plain version.** whio cannot start learning, and the cause is the way the correction is switched on, not the
data. The output is `indri + g × correction`, with g starting at exactly 0 and the correction head random. While g
is 0 the correction has no effect on the loss, so nothing in the crop branch receives a useful signal, and g
itself only drifts noisily around 0 because a random correction has nothing consistent to say. The fix keeps
step 0 identical to indri but swaps which factor is zero: g starts at 1 and the correction's last layer starts at
zero (the standard "zero-init the last layer" trick). Then the last layer learns immediately, and the rest of the
branch gets gradient from the second step on.

**Measured (whio, `models/whio/fold0_curve.jsonl`, `fold0_steps.jsonl`, `outputs/kouprey/whio.log`).**
- Train AUC 0.89967 → 0.89963 over 5 epochs (OOF base, so it is not saturated); holdout 0.88265 → 0.88266
  = indri f0 alone; `res_gate` mean ≈ −0.005, absmax 0.026 → 0.030.
- Optimizer groups (log line `groups`): flora_A 3e-6, flora_B 4.8e-5, encoder 2.4e-6, `new` 3e-4, `new_nd` 3e-4
  (lr_new 1e-3 × lr-start-frac 0.3). `res_gate` is a 1-D parameter, so it sits in `new_nd` at 3e-4, no decay.
- Init: `res_gate` = 0 (`--residual-gate-init 0`); delta's last layer `head_w` ~ N(0, 0.02²), `head_b` = 0,
  `maxcomp_gate` = 0 (tok_head random).
- Step grads over 212 logged steps (median): total 0.124, of which `res_gate` 0.124; aggregator 7.0e-3;
  encoder 2.9e-4. No step clipped. The gradient is almost all on the gate.
- Nuance: AdamW normalises per-parameter step sizes, so the crop branch's weights DO move at ~lr per step even when
  their gradient is scaled by g ≈ 0.03. The problem is the product: the logit change is g × delta, and g has no
  consistent gradient sign while delta is random, so it stays ≈ 0 and so does the logit change.

**Flags (`scripts/train_spirit_folds.py`, `spirit.model.SpiritNet`).** Defaults leave every earlier arm unchanged.
- `--residual-init {gate0,head0}` (default gate0 = current behaviour). head0: `res_gate` = 1 and, in place after
  the normal random draws (init RNG stream unchanged), `head_w`, `head_b` and `maxcomp_gate` = 0 → delta ≡ 0 and the
  logits equal the base **bitwise** at step 0. `model_kwargs` gains `"residual_init": "head0"` only when set, so
  `build_spirit_model` / strict reload / deploy rebuild it from best.pt. head0 refuses `--residual-gate-init` ≠ 0.
- `--residual-gate-lr-mult` (default 1): ≠ 1 moves `res_gate` from `new_nd` into its own LAST group "res_gate" at
  lr_new × mult (verified: 18532 → 18520 + 12 params, lr 1.2e-3 at mult 4). At 1 the group layout is unchanged,
  so optimizer state / `--resume` are unaffected. Recorded in `variant()` only when ≠ 1. Not used by the staged arms.
- Both need `--residual-base`.

**Verification (CPU only; GPU untouched).**
- Defaults byte-identical. Re-parsing the muriqui / whio / tawaki / kakariki / kiwa / douc command lines with the
  pre-change and new trainer gives identical `variant()` / `model_kwargs()` / `spirit_cfg()`. They also match
  whio's config.json `spirit`, and the stored resume.pt `variant` and best.pt `spirit` of muriqui / whio / kakariki
  / kiwa / douc (all True).
- Model init, gate0, old vs new `spirit/model.py`, same seed, whio's spirit config + indri f0 encoder: identical
  state_dict, bitwise-identical logits (at g = 0 and with the gate forced to 0.37), logits == base bitwise.
- head0 init: logits == base bitwise (4-study batch, max |Δ| 0.0); the smoke's RESIDUAL INIT CHECK gives step-0
  holdout 0.898214 = indri alone 0.898214 (max |Δp| 1.2e-7, the float32 sigmoid).
- Gradient norms, same real batch (4 fold-1 studies, their OOF indri-f1 base, mix labels, whio's lrs, AdamW, clip 5):

  | step | arm | encoder | flora_A | aggregator | delta head (head_w, head_b) | res_gate | max \|Δlogit\| | loss |
  |---|---|---|---|---|---|---|---|---|
  | 0 | gate0 | 0 | 0 | 0 | 0 | 1.2e-2 | 0 | 0.53224 |
  | 0 | head0 | 0 | 0 | 0 | **0.526** | 0 | 0 | 0.53224 |
  | 1 | gate0 | 1.8e-4 | 5.7e-5 | 2.2e-4 | 1.6e-4 | 8.6e-3 | 1.7e-4 | 0.53223 |
  | 1 | head0 | **9.0e-3** | 3.0e-3 | 1.1e-2 | 0.500 | 1.7e-3 | 0.056 | 0.52787 |
  | 3 | gate0 | 3.2e-4 | 1.2e-4 | 3.5e-4 | 4.0e-4 | 6.8e-2 | 2.3e-3 | 0.53213 |
  | 3 | head0 | 1.3e-2 | 4.9e-3 | 1.4e-2 | 0.451 | 5.0e-3 | 0.186 | 0.51860 |

  At step 0 under head0 only the last layer (and maxcomp, 0.018) has gradient. That is inherent to a zero last
  layer: dL/dh = head_w = 0. From step 1 the encoder / aggregator gradients are ~50× gate0's. After 3 steps the
  logits have moved 80× more and the loss has fallen 0.0136 against gate0's 0.0001.
- Smoke `outputs/smoke_runs/tuturuatu_cpu_smoke` (whio's smoke recipe: `--subset-n 8`, 2 epochs, batch 2, k1/k2,
  final 2:6, OOF base, head0): epoch loss 0.3780 → 0.3752 (gate0 smoke `whio_cpu_smoke`: 0.37605 → 0.37602). Train AUC
  0.8248 at both epochs; gate0 holds 0.8367, which is the base itself. So it moved off the base in epoch 1. With 8
  studies the AUC moves in coarse steps. Every artifact was written. `wmil_merge_folds` + `register_folds` accept it
  (`tuturuatu_cpu_smoke_merged`). best.pt strict-reloads with `residual_init = head0`. `predict_study_crops(...,
  base_logits=)` reproduces preds_val and preds_val_k2w6 to 2.9e-8. Trained gate ≈ 1 ± 6e-4.
- 8-epoch matched pair, same recipe with `--train-metric-n 8` (`outputs/smoke_runs/tuturuatu_cpu_smoke_8ep_{head0,gate0}`,
  32 steps):

  | arm | epoch loss, epochs 1 → 8 | train AUC, epochs 1-8 | holdout (fold-0 base) |
  |---|---|---|---|
  | head0 | 0.3781 → 0.3625, falls every epoch | 0.8248, 0.8248, 0.8367, 0.8367, 0.8423, 0.8304, 0.8304, 0.8304 | 0.8982 → 0.8863 → 0.8744 |
  | gate0 | 0.3761 → 0.3759 | 0.8367 every epoch (= the base) | 0.8982 every epoch |

  head0 learns: the loss falls 0.016 and the train / holdout AUCs move. gate0 reproduces whio's flat line on CPU.
  These are plumbing reads on 8 studies, not a score. The holdout here uses the in-sample fold-0 base on the same 8
  studies, so its drop says nothing about generalisation.

**Staged (NOT launched).**
- `outputs/kouprey/tuturuatu_launch.sh.staged` = whio's exact command + `--residual-init head0` (indri base, OOF
  train base, v2jl crops, mix labels, finals 8:16,8:22, `models/tuturuatu`, log `outputs/kouprey/tuturuatu.log`).
  Step 1 (OOF base build) is a no-op once whio's cache exists. Cost = whio (~5 min/epoch).
- `outputs/kouprey/karure_launch.sh.staged` = tawaki's command + `--residual-init head0` (ruru base). Run it after
  tuturuatu, if the crops add on the indri base. `tawaki_launch.sh.staged` is untouched.
- Read: the train AUC must move off the OOF-base value (whio: 0.8997 flat). Compare the holdout and finals with indri
  f0 k6 0.8827 / k16 0.8833 / k22 0.8835 (ruru 0.8835 / 0.8865 / 0.8867 for karure). Per-finding `res_gate`
  starts at 1: a gate shrinking towards 0 means the loss is switching the branch off. A climbing train AUC with a
  falling holdout means the branch overfits the OOF residual. The next variants then are `--freeze-encoder 1`
  (aggregator-only branch) or a lower `--lr-new`, not a plumbing fix.
- Risk: with g = 1 the branch is at full strength from the start, so early noisy head updates hit the holdout
  directly. gate0 hid this behind g ≈ 0. EMA (0.999) and val-optimal checkpointing bound the damage. Step 0 is
  still exactly indri.
