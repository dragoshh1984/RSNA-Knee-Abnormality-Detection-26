# NEXT_STEPS_kouprey — anatomy-frame volumetric knee reader

**Arm name:** `kouprey` (fallback: `kouprey-whole`). Written 2026-10-03 as an independent, from-first-principles
design. Deliberately *not* derived from the existing 2D-encoder pipeline; it treats that pipeline only as the bar
(public LB 0.947). Final submission deadline is 2026-10-22 (19 days), which shapes the schedule below.

## 0. The one-paragraph version

Stop reading the knee as a bag of 2D slices. Reconstruct every study as **one multi-channel isotropic volume in a
canonical knee coordinate frame**, using the DICOM geometry that all same-session series share, with one channel per
contrast class (sag-FS fluid, sag-nonFS, cor-FS, cor-nonFS, ax-FS) plus a coverage mask. Then cut **fixed anatomical
sub-volumes** out of that frame — the medial meniscus, the lateral meniscus, the notch (ACL), the medial collateral
corridor, the two tibiofemoral compartments, the patellofemoral joint, the suprapatellar pouch, the popliteal fossa,
and a low-res whole-joint cube — and classify each of the 12 findings with a **native 3D CNN on the sub-volume where
that finding lives**. The frame comes from three bone landmarks (distal femur, proximal tibia, patella) predicted by a
tiny 2 mm 3D U-Net, which is trained once from pseudo-labels produced offline by TotalSegmentator-MR. This is the
localize → crop → classify formulation that won RSNA 2022 (cervical spine), 2023 (abdominal trauma) and placed top-3
in 2024 (lumbar spine), but done in 3D with cross-plane *voxelwise* fusion, which none of those did and which this
competition's three-plane protocol makes possible.

## 1. What the literature says, and what it leaves open

- **Knee MRI classifiers since MRNet** fuse planes *late*: MRNet trains one 2D CNN per plane and combines with
  logistic regression ([Bien et al. 2018](https://journals.plos.org/plosmedicine/article?id=10.1371%2Fjournal.pmed.1002699));
  ELNet and the DCU comparative study keep the per-plane 2D design
  ([ELNet](https://arxiv.org/pdf/2005.02706), [Azcona et al.](https://arxiv.org/pdf/2010.01947)); the new 3,000-exam
  MeniMV benchmark is still "sagittal + coronal as two views" ([MeniMV, 2025](https://arxiv.org/pdf/2512.18437)).
  Nobody in this line fuses the planes at the voxel, although the radiologist does exactly that (confirm a tear on the
  orthogonal plane at the same location).
- **Orthogonal anisotropic stacks fuse into one isotropic volume.** This is a mature MR-reconstruction topic:
  wavelet fusion of orthogonal scans, gradient-guided isotropic reconstruction, 3D-CNN fusion of orthogonal brain
  scans, and INR-based multi-view SR ([PMC8896514](https://pmc.ncbi.nlm.nih.gov/articles/PMC8896514/),
  [PMC11510828](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11510828/), [arXiv 2603.22627](https://arxiv.org/pdf/2603.22627)),
  with knee-specific pipelines that "re-slice and register image stacks" then fuse three orthogonal 2D-TSE stacks
  ([PMC11154235](https://pmc.ncbi.nlm.nih.gov/articles/PMC11154235)). We do not need the SR reconstruction itself —
  only the registration-and-resampling step; the network consumes the stacked channels and learns the fusion.
- **Localize → crop → classify is the winning RSNA recipe.** Cervical 2022 1st: 3D U-Net vertebra masks → per-vertebra
  crops → classifier ([writeup](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection/writeups/qishen-ha-1st-place-solution)).
  Abdominal 2023 1st: TotalSegmentator organ masks → organ crops with margins → per-organ models
  ([repo](https://github.com/Nischaydnk/RSNA-2023-1st-place-solution)). Lumbar 2024 2nd/3rd: keypoint
  localisation, crops around each level, **sagittal coordinates mapped into the axial plane via DICOM geometry**
  ([2nd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/ianpan-kevin-yuji-bartley-2nd-place-solution),
  [3rd](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/discussion/539453)).
  The knee has not had this treatment on Kaggle; the 12 findings map almost one-to-one onto anatomical compartments,
  which is the precondition for it to work.
- **Landmarking is available off the shelf.** TotalSegmentator-MR segments the femur (`total_mr`) and tibia,
  fibula, patella (`appendicular_bones_mr`) ([repo](https://github.com/wasserth/totalsegmentator),
  [paper](https://arxiv.org/pdf/2405.19492v1)). An independent knee-MRI study measured TotalSegmentator femur Dice
  0.897 on clinical axial PD-FS, against 0.940 for a purpose-trained SegResNet
  ([arXiv 2508.06076](https://arxiv.org/html/2508.06076)) — far more than a landmark frame needs.
- **3D MRI encoders with public weights exist now.** Triad (131k MRI volumes, MAE/SimMIM, Swin-B and PlainConvUNet
  encoders, MIT licence; beats CT-pretrained VoCo on MRI tasks) ([paper](https://arxiv.org/pdf/2502.14064),
  [weights](https://github.com/wangshansong1/Triad)). Decipher-MR (GE, 200k series incl. **knee**, 3D ViT-B with
  8³ patches, DINOv2 + image–report contrastive) is the ideal init but has no public weights as of this search
  ([paper](https://www.alphaxiv.org/abs/2509.21249)). Counter-evidence to weigh honestly: AnyMC3D argues frozen 2D
  foundation models with ~1M-param plugins beat native 3D on 12 classification tasks
  ([arXiv 2512.12887](https://arxiv.org/abs/2512.12887)) — in the *whole-volume, low-data* regime. Our design
  side-steps that regime: 3D is applied to small anatomically normalised crops, where the 3D prior is strongest and
  the nuisance variation (FOV, pose, scale, laterality) has been removed before the network sees anything.
- **External data is allowed** ("publicly available and equally accessible … at no cost", competition rules) and a
  directly relevant set exists: **fastMRI+** — 1,172 coronal PD/PD-FS knee studies with 16k radiologist bounding boxes:
  meniscus tear 5,658, cartilage defects 3,600, effusion 1,311, bone contusion/fracture 1,060, subchondral oedema
  986, ACL sprain 1,443, MCL sprain 285, periarticular cysts 864; CC-BY 4.0
  ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8983757/), [labels](https://github.com/microsoft/fastmri-plus)).
  It is single-plane, which the coverage-mask channel of this design absorbs natively. Phase-2 booster, not core.

## 2. The system

### 2.1 Input representation — the canonical knee volume
1. **Decode every series** and keep `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing`, slice spacing.
   Each voxel of each series then has a known position in the scanner patient frame (LPS mm). Same-session series share
   that frame up to patient motion between acquisitions (knee coil, a few minutes apart).
2. **Bone landmarks** (stage A): a 3D U-Net (≈1M params, 2 mm isotropic, 96³ input ≈ 19 cm cube) on the sagittal or
   coronal non-FS series predicts femur / tibia / patella / fibula masks. Training labels: TotalSegmentator-MR run
   offline on the training set, QC'd. From the masks:
   - origin = centroid of the most proximal 10 mm of the tibia mask (tibial plateau);
   - z = long axis of the femur mask (PCA);  y = direction from origin to the patella centroid, orthogonalised;
     x = y × z;
   - scale = femoral bicondylar width measured 1–2 cm above the plateau, normalised to 80 mm;
   - **laterality from anatomy, not headers**: the fibula lies lateral; if it sits on the +x side, mirror x so every
     knee is a left knee with the medial side on a fixed side. (Header laterality is kept only as a QC cross-check.)
3. **Canonical multi-channel volume**: resample every series with `grid_sample` (GPU, trilinear) into a 0.7 mm grid
   in the canonical frame. Channels: `sag_fs`, `sag_nofs`, `cor_fs`, `cor_nofs`, `ax_fs`, chosen by the given
   per-series metadata (`Anatomical_Plane`, `Fat_Suppression`, `Fluid_Sensitive`); duplicates within a class are
   averaged; a sixth channel block is the per-class coverage mask (1 where that series actually sampled). Intensity:
   per-series robust normalisation (p1–p99 within the series' body mask → [0, 1]).
4. **Anatomical sub-volumes** (fixed boxes in canonical mm, cut from the same volume, so every crop is multi-plane
   and multi-contrast by construction):

   | ROI | box (mm) | grid | findings routed to it |
   |---|---|---|---|
   | medial meniscus / medial compartment | 60×60×45 centred on medial plateau | 96×96×72 @0.63 | Medial Meniscus, Medial OA |
   | lateral meniscus / lateral compartment | same, lateral | same | Lateral Meniscus, Lateral OA |
   | intercondylar notch | 45×45×50 | 72×72×80 | ACL |
   | medial collateral corridor | 35×50×80 along joint line | 56×80×128 | MCL |
   | patellofemoral joint | 70×60×60 | 112×96×96 | PF OA |
   | suprapatellar pouch + joint cavity | 90×90×90 | 96³ @0.94 | Effusion, Synovitis |
   | popliteal fossa (posteromedial) | 70×70×70 | 80³ @0.88 | Baker's |
   | whole joint | 160³ | 128³ @1.25 | Contusion, Fracture; context input to every head |

   Box centres/sizes are initialised from knee atlas anatomy and QC'd visually on 20 studies; they are then
   **jittered ±6 mm / ±6° at train time** (free augmentation, and robustness to landmark error).

### 2.2 Architecture
- One **shared 3D encoder** (3D ResNet-18/-34 with anisotropy-agnostic 3×3×3 stems, ~33M params; or the Triad
  PlainConvUNet-MAE encoder once plumbing is proven), input = 6 contrast channels + 6 coverage channels (12 ch).
  ROI identity enters as a FiLM vector (learned per-ROI scale/shift after each stage) so the single encoder can
  specialise without 8 separate networks.
- **Per-finding heads**: finding *f* reads `concat(GAP(feat(ROI_f)), GAP(feat(whole)))` → 2-layer MLP → logit.
  Findings that share an ROI share the encoder pass, not the head.
- Output: 12 logits per study. Nothing in the inference path touches text.

### 2.3 Training signal
- Standard multi-label BCE on the project's canonical published label table (soft where the labels are graded);
  this proposal changes nothing about label derivation. Cells without a label are masked.
- 3D augmentation: frame jitter (above), random channel dropout (simulates missing series — the mask channel tells the
  network), intensity gamma/bias-field, left-right **not** flipped (laterality is semantic here).
- Weight EMA, AdamW, cosine, 40 epochs, validation macro-AUC every epoch, ship the val-optimal checkpoint, run past
  the overfit point and report the curve.
- Optional phase 2 (only if phase 1 clears its gate): fastMRI+ pre-training of the encoder with a box-heatmap
  auxiliary head on coronal-only canonical volumes (other channels zero, mask zero) — radiologist-localised meniscus,
  cartilage, oedema, effusion and ligament signal that our report-derived labels never give us.

### 2.4 Inference path (Kaggle notebook, T4)
decode series → stage-A landmark net (2 mm) → frame → `grid_sample` all series into the 8 crops directly (never
materialise the full 0.7 mm cube) → one encoder pass per crop → 12 logits. Five fold models share decoding, landmarks
and resampling; only the encoder passes multiply.

## 3. Why it should beat the bar on this data and metric
1. **Resolution where the finding is.** A whole-slice 2D encoder at 224–518 px sees a meniscal tear as a few pixels;
   a 0.63 mm crop of the meniscus gives it ~100 px across. Meniscus (×2), ACL, MCL, Baker's and PF OA are
   compartment-local findings — half the macro average.
2. **Voxelwise cross-plane evidence.** A tear visible on one sagittal slice and the matching coronal slice is one
   voxel neighbourhood here, not two independent pooled scores. Thick-slice partial-volume gaps in one plane are
   filled by the orthogonal plane — that is the entire premise of the orthogonal-stack SR literature.
3. **Nuisance removed before learning.** Pose, FOV, scale, laterality and series ordering are normalised away by
   the frame; at ~4,400 studies, capacity spent learning invariances is capacity not spent on pathology.
4. **Macro AUC rewards the weak labels.** Fracture, contusion and MCL are rare; anatomical routing gives their heads
   a small, consistent input instead of a whole-study bag, which is where rare-label AUC is usually lost.
5. **Different failure structure.** Everything in the current ensemble shares 2D-encoder failure modes; a volumetric
   anatomy-routed reader fails elsewhere — but per the project's own rule it must earn blend weight by a *solo*
   submission that measures its own local→LB offset first.

## 4. T4 inference-cost estimate (per study, single fold model)
- DICOM decode, 5 series × ~30 slices, mixed JPEG2000/JPEG-LS: ~1.0–1.5 s CPU (4 workers → ~0.4 s effective).
- Landmark net, 96³ at 2 mm, fp16: ~20 ms. Resampling to 8 crops via `grid_sample`: ~50 ms.
- Encoder: crops total ≈ 4.5 M voxels + whole-joint 2.1 M; 3D ResNet-18 ≈ 0.2 GFLOP/kvoxel → ~1.3 TFLOP/study →
  ~70–100 ms fp16 on T4 at realistic utilisation.
- **≈ 0.6 s/study for ×1, ≈ 1.0 s/study for ×5 (encoder-only multiplies) → 1,300 studies in 15–25 min.** Budget
  ≤ 1 h with a 2× safety factor. Efficiency-prize relevant: this is ~a quarter of the cheapest competitive path's cost.
- Training: ~3× forward → ~4 TFLOP/study/epoch; 3,500 studies × 40 epochs ≈ 5.6e14 FLOP → ~2 h/fold on the 5090 if
  the input pipeline keeps up (cache per-series volumes at 256 px in-plane, uint8, ≈ 20 MB/study ≈ 90 GB total; all
  resampling/augmentation on GPU).

## 5. Cheapest falsifying experiment (fold 0 first)
0. **Geometry sanity (day 1–2, CPU lane, no training).** For 50 studies: project the sagittal FS series into the
   coronal FS frame via headers; normalised cross-correlation of the overlap at the header pose vs ±3/±6 mm shifts.
   *Pass:* header pose is the NCC maximum for ≥ 90 % of pairs. Run TotalSegmentator-MR on 200 studies; visually QC 20;
   femur-centroid agreement between the sagittal- and coronal-derived masks ≤ 3 mm median. *Fail here = stop*, fall
   back to §6.
1. **Cache + landmark net (day 3–5).** Decode/cache all 4,407 studies (CPU lane); train stage A on the pseudo-masks;
   report landmark error on 50 held-out TotalSegmentator masks and the frame reproducibility across series.
2. **Fold-0 training (day 5–7, GPU lane).** 3D ResNet-18 from scratch, 40 epochs, the project's frozen split.
   Pre-registered gate: fold-0 macro AUC within −0.005 of the best single-fold number the existing system posts on
   fold 0 *and* ≥ it on the five compartment-local labels (MM, LM, ACL, MCL, Baker's). Clearing it → folds 0,2 → 5
   folds with per-fold, OOF, hard/typical. Also report train AUC and the curve.
3. **Mechanism controls, run with the fold-0 model, not after:** (a) *wrong-ROI routing* — feed each head a random
   other ROI: should fall sharply, proving the anatomy carries the score; (b) *single-plane ablation* — zero all
   but the sagittal channels: the gap to full is the cross-plane fusion gain; (c) *header-pose jitter at test* —
   ±4 mm: measures sensitivity to registration error.
4. If the gate is missed: `nn-forensics` first (loss scale, gradient reaching the shared encoder from every head,
   overfit-one-batch, ROI overlay QC), then the Triad-initialised encoder, then the fallback. Not a verdict before
   those.

## 6. Fallback — `kouprey-whole`
Same canonical multi-contrast volume, no anatomical routing: 160³ at 1.0 mm (12 channels) into the **Triad
PlainConvUNet-MAE encoder** (or Swin-B) with a 12-way head, trained with the same recipe. Fewer failure points (no
ROI boxes to mis-place), keeps the two mechanisms most likely to matter (voxelwise fusion, pose/scale/laterality
normalisation), costs ~2–3× the encoder FLOPs of the routed version but still ≪ 1 s/study.

## 7. Risks, honestly ranked
1. **Inter-series motion breaks header registration** on some studies (patient repositioned, flexion changed). The
   stage-0 NCC test measures it; mitigation is a 3-DoF translation refinement by NCC per series (~50 ms).
2. **Landmark failures** on unusual FOVs, metal, paediatric or post-operative knees. Mitigation: confidence from
   mask volume/shape; on failure fall back to the series' own FOV centre as the frame (degrades gracefully to
   `kouprey-whole` behaviour).
3. **ROI boxes mis-specified or too tight** (e.g. a Baker's cyst outside the fossa box, MCL high-grade with
   proximal extension). Mitigation: generous margins, whole-joint context in every head, overlay QC, and the
   wrong-ROI control to confirm routing is doing work.
4. **3D CNN from scratch at n≈4,400 underfits.** Mitigation: multi-task over 12 heads, heavy geometric
   augmentation, Triad init, fastMRI+ phase 2.
5. **Missing series classes** (no axial, no T1): the coverage mask and channel-dropout training are designed for it;
   measure AUC stratified by series-class availability.
6. **Offset unknown.** This family's local→LB offset has never been measured; a solo submission is mandatory before
   any blend weight — the project's own rule.
7. **Schedule.** 19 days to the final: stage 0–2 must finish by ~day 7 or the fallback is the only path. Cache
   construction and TotalSegmentator pseudo-labelling are CPU-lane and should start first.

---

## Implementation status — 2026-10-03 (user: "go with this approach")

**Order changed: `kouprey-whole` first, anatomical routing second.** Both need the same canonical multi-contrast
volume, and whole-volume is the version with no landmark dependency. Routing is added on top once the
whole-volume reader is shown to train. Reasons: the 19-day schedule, and the next point.

**Frame from DICOM headers, not TotalSegmentator.** The spec's tibia/fibula/patella masks come from
TotalSegmentator `appendicular_bones_mr`, which needs a licence key requested through a web form. After the fastMRI
review (discussions 734109 / 741819 / 737950), this project declines any data or model whose access goes beyond an
open download. The frame is `lift3d.lift.study_frame`: patient-aligned axes, centre = mean crop centre, right knees
mirrored. Laterality comes from headers. Header geometry registers sagittal↔coronal to ≤ 2 mm in 15/16 studies
(measured 2026-09-12, `docs/research_3d_lifting.md`), which answers most of stage 0. If routing needs a joint-line
landmark later, `total_mr` (Apache-2.0) has the femur and the distal femur end gives it.

**fastMRI+ phase 2 removed** (eligibility uncertain, see NEXT_STEPS_hirola.md).

**Built:**
| piece | where |
|---|---|
| raw-pixel dataset, exact GPU coordinate map, multi-contrast lift, 3D ResNet | `src/lift3d/kouprey.py` |
| trainer arm | `scripts/train_lift3d_folds.py --arm kouprey` (`--grid-n`, `--voxel-mm`, `--pool`, `--width`) — same folds, targets, weighting, per-epoch val AUC, val-optimal checkpoint, probes (eval path, collapse, geometry shuffle, slot drop), `report.html` as the markhor family |

Input: the S2 slice cache (`cache/lift3d_slices_336`, every slice of every slot-series at `read_slot` intensity).
Each study becomes a 12-channel 128³ grid at 1.0 mm: 6 slot intensities + 6 coverage masks. Slices are 2× average-pooled
before sampling. Augmentation: rigid grid jitter (±8° about W, ±4 mm, ±5 %) and slot drop 0.15 (zeroes intensity
and coverage together). Net: stem stride 2 → 32/64/128/256 channels at 64³/32³/16³/8³, 2 pre-activation ResBlocks
per stage (GroupNorm, GELU), GAP‖GMP → MLP → 12; zero-initialised output layer. 10.7 M params.

**Verified:**
- GPU coordinates reproduce `lift.token_coords` to **1.2e-4 px** and the lifted volume reproduces `lift.lift_study`
  to 2.7e-4 (fp16 storage), on L and R knees with jitter on. Lifting costs 4 ms per study at 128³; slot coverage of
  the 128 mm cube is 0.81–0.99.
- Smoke run: initial loss 0.5139 = analytic p=0.5 value; 5.1 GB at batch 8; ~1 s per step of 8 → ~8 min per epoch on a
  full fold.

**Fold-0 run and gate** (§5.2, adapted): comparator = best existing fold-0 single system, `zorse` fold 0 = 0.8778,
and window-MIL fold 0 = 0.8649. Gate: within −0.005 of 0.8778, *and* ≥ on the compartment-local labels
(MM, LM, ACL, MCL, Baker's). The first run is a plumbing test, never a verdict (nn-forensics before any negative).
```bash
PYTHONPATH=src nice -n 10 uv run python scripts/train_lift3d_folds.py --arm kouprey --folds 0 \
  --epochs 60 --patience 12 --batch 8 --eval-batch 8 --workers 6 --out models/kouprey
```

---

## Phase 2 — fine-tuned routing (user decision 2026-10-04)

**Why.** `mangabey` ×5 (routed FROZEN tokens) scored LB 0.919 with the largest offset measured (+0.0806), +0.020 over
markhor on identical frozen tokens. The routing transfers, but at OOF 0.838 it cannot lift the 0.947 blend (offset-rule
prediction ≤ 0.9462). It needs ~+0.02–0.03 OOF. The frozen encoder is the cap; the 2D production family fine-tunes it.

**What.** A new `LabelQueries` row, `--xv-lq roigrid` (`src/dualstage/queries.py`), inside `train_v2_folds.py`:
the fine-tuned final-layer DINOv2 patch tokens (`bharal` recipe: last 6 blocks @ 8e-6, 4 triplets per series,
EMA 0.999) are scatter-averaged by their canonical 3D position (`xgeo["xyz"]`, the frame of the ROI table) into
kouprey's 8 anatomical ROI grids (8³ each + a coverage channel), embedded by a shared 3D CNN, and read by
per-finding heads [own ROI ‖ whole joint ‖ ROI embedding]. The logits join the CLS readout through `add` with
α initialised at 0, so step 0 equals the base. As a query row it inherits bharal's flags, checkpoint metadata and
VERIFIED deploy path; `GEOMETRY_ROWS` now gives it per-token coordinates at train and deploy time
(`xview.py`, `xview_deploy.py`).

**Smoke (overfit gate, 32 studies, 3 epochs).** Runs; +2.93 M params; α moves off 0; gradient norm into the new module
0.30 against 2.69 in the fine-tuned blocks; geometry 1.7 ms per batch.

**Run.** `ningaui` = bharal-cls-ema's exact command with `--xv-lq roigrid` instead of `anchor`, fold 0.
Comparators: bharal-cls-ema fold 0 **0.8770**, zorse fold 0 **0.8778**. **Bar: ≥ 0.8828** (zorse + 0.005; seed noise ≈ 0.002).

## Phase 2b — `antilopine`: bharal (anchor queries KEPT) + ROI-grid head, frozen-then-fine-tune (user, 2026-10-04)

**Code.** `StudyNetV2(xv_lq2="roigrid")` / `--xv-lq2 roigrid`: a SECOND, additive `LabelQueries` head on the same
fine-tuned tokens, on top of `--xv-lq anchor`. It is constructed with its own seed, uses α fixed at 1 and a zero-init
last layer, so at step 0 the model IS bharal fold k. `XviewConfig.lq2` travels in the checkpoint's `xview` dict and
`infer_v2.build_member` rebuilds it, so deploy follows bharal's verified path. `--train-only xv_lq2.` is the one
`--train-only` + xview combination allowed. **Verified:** bharal-cls-ema fold-0 `best.pt` loads with exactly the 65
`xv_lq2.*` keys missing and none unexpected; α_anchor restored (−0.0689); phase-A smoke trains 2.93 M of 89.7 M.
**Recipe** (`outputs/kouprey/queue_antilopine.sh`, starts when `ningaui` exits), fold 0:
- **phase A** `models/antilopine-A`: `--init-from models/bharal-cls-ema-cv5/fold{fold}/best.pt --train-only xv_lq2.`,
  8 epochs, cosine. Encoder and bharal's queries frozen.
- **phase B** `models/antilopine`: `--init-from models/antilopine-A/fold{fold}/best.pt`, full fine-tune (last 6 blocks
  @ 8e-6, heads @ 1e-3), 40 epochs, patience 10, cosine (no OneCycle warm-up on a warm start).
**Risk to watch:** in phase A the frozen bharal features are fit IN-SAMPLE (train AUC ≫ val), so the head learns from
small training residuals (the stacking-leak pattern). Track phase A's train−val gap; phase B is where the encoder moves.
**Bar:** fold 0 ≥ 0.8828 (zorse + 0.005), and its comparator is bharal-cls-ema fold 0 = 0.8770, its own starting point.
