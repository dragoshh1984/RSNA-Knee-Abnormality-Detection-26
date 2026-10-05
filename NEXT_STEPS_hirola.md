> **🛑 DROPPED 2026-10-03 — external-data eligibility is uncertain (user rule: uncertain ⇒ drop).**
> Host position (Po-Hao "Howard" Chen, discussions 733965 / 741819 / 734109): external data is allowed if it is
> free and accessible through a "straightforward registration or click-through" agreement. Data needing
> "institution-specific approvals, negotiated written agreements … or other substantial administrative steps"
> may be excluded, and KneeCoT was banned for requiring a formal data agreement. fastMRI needs an emailed
> data-sharing agreement approved by NYU. The host was asked about fastMRI specifically (737950, 2026-09-06;
> 743416, 2026-09-26) and has **not answered**. A second open question (743420) is whether winners may publish
> weights trained on fastMRI, whose agreement forbids distributing derived files. Neither is settled before
> the 2026-10-22 deadline. The code below is kept, unused, in case the host rules fastMRI eligible.

# NEXT_STEPS_hirola — radiologist-drawn lesion boxes as a second supervision stream for the patch scorer

*Written 2026-10-03 by an outside pass that deliberately did not read the repo's code, journals or leaderboard; the
only repo inputs were the high-level brief and `ls models/` for the name check. Arm name: `hirola` (not in `models/`).*

## The idea in one paragraph

Our training labels are what a report *says*; the hidden test is scored on what a radiologist *sees*. There is a public
dataset whose labels are exactly the second kind, for the knee, with spatial grounding: **fastMRI+** — 1,172 coronal knee
MRI volumes in which a board-certified MSK radiologist annotated **every slice** with pathology bounding boxes
(16,167 boxes on 9,594 slices in 974 volumes; the other ~200 volumes carry no box at all). `hirola` feeds those boxes to the
window-MIL **patch scorer** as patch-level targets — the same head that today learns "which patch is positive" only by
credit assignment from a study-level, report-derived label. Inference is unchanged: same DINOv2-B triplet encoder, same
head, same k_eval. **Zero additional T4 seconds**, so it serves the efficiency slot as well as the accuracy slot.

## Why this should move the LB specifically (and not only the local CV)

1. **Label kind matches the test target.** VisualCheXbert measured that radiologists labelling *reports* and radiologists
   labelling *images* disagree substantially (0.12–0.21 F1 across conditions) and that a model pulled toward image labels
   agrees better with image readers than the report readers themselves do
   ([Jain et al. 2021](https://arxiv.org/abs/2102.11467)). Our local→LB offset of ~+0.065 that varies by model family is
   the same phenomenon seen from the other side. fastMRI+ boxes are image reads with strict visual criteria
   ([Zhao et al. 2022, Sci Data](https://www.nature.com/articles/s41597-022-01255-z); annotator and protocol in the
   [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8983757/)). Training the scorer on them pulls the decision
   function toward "is there visible pathology here", which is the criterion the LB applies.
2. **Explicit localization supervision is what RSNA winners add, every time.** Lumbar 2024 1st place: keypoint stage →
   crops → attention-MIL, and the single biggest gain was the MIL head once instances were localized
   ([Avengers writeup](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/avengers-1st-place-solution)).
   Cervical 2022 1st place: 3D segmentation → per-vertebra crops → 2.5D CNN-LSTM
   ([Qishen Ha writeup](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection/writeups/qishen-ha-1st-place-solution)).
   We cannot build a localizer because we have no spatial labels — fastMRI+ supplies them, and mixed image-level +
   box-level training of one network is a known, working recipe
   ([Li et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Li_Thoracic_Disease_Identification_CVPR_2018_paper.pdf)):
   a small box-annotated subset improved both classification and localization over image-level labels alone.
3. **Cleaner-label initialization resists systematic label noise.** Our noise is not random: it is "mentioned in report"
   vs "visible in image", the structured-noise case the CXR literature warns about
   ([arXiv 2509.15107](https://arxiv.org/pdf/2509.15107)). Pretraining on cleaner targets before fitting noisy ones
   measurably reduces memorization of the noise across medical datasets
   ([arXiv 2401.07990](https://arxiv.org/abs/2401.07990)).
4. **Dense negatives.** Because every slice of every volume was reviewed, a patch outside all boxes of category c on an
   annotated slice is a genuine negative for c — the kind of negative our study-level labels can never give the scorer.
5. **A new site.** NYU, 1.5 T/3 T, k-space-reconstructed images: an additional acquisition domain the encoder must
   survive, which works against site/scanner shortcuts that correlate with report style but not with image reads.

## Category mapping (fastMRI+ → competition heads)

Counts are boxes, tabulated from `Annotations/knee.csv` of
[microsoft/fastmri-plus](https://github.com/microsoft/fastmri-plus) (MIT-licensed annotations).

| competition head | fastMRI+ categories (boxes) | note |
|---|---|---|
| ACL | ACL Low Grade sprain (765), ACL High Grade Sprain (678) | graded → soft target 0.5/1.0 possible |
| MCL | MCL Low-Mod (285), MCL High (11) | |
| Medial / Lateral Meniscus | Meniscus Tear (5,658), Displaced Meniscal Tissue (232) | side from box x vs joint midline **plus** per-volume laterality (fibula side); if laterality is unreliable, supervise a merged "meniscus-any" target shared by both heads |
| Medial / Lateral OA | Cartilage Partial (2,985) / Full Thickness loss (615), Subchondral edema (986), Joint Bodies (38) | compartment from box x, same laterality caveat |
| PF OA | — (patellofemoral compartment is poorly seen coronally) | mask |
| Effusion | Joint Effusion (1,311) | |
| Synovitis | — | mask |
| Baker's | Periarticular cysts (864) | partial overlap only; weight low or mask |
| Contusion | Bone-Fracture/Contusion/dislocation (1,060), Subchondral edema (986) | |
| Fracture | Bone-Fracture/Contusion/dislocation (1,060), Bone Lesion (183) | |

Unmapped heads are ignored in the auxiliary loss (no gradient), not treated as negative.

## How it plugs into the DINOv2-B triplet / window-MIL pipeline

- **Data.** fastMRI knee images (320×320 coronal, one series per exam: PD or PD-FS) → same intensity normalization,
  resize and triplet construction (s−1, s, s+1) as a competition coronal series; `Fluid_Sensitive`/`Fat_Suppression`
  flags set from the sequence (PD → 0/0, PD-FS → 1/1); plane = Coronal; slot = the coronal slot. Volumes split by
  file id, never by slice.
- **Targets.** Boxes rasterised onto the DINOv2 patch grid (14-px patches, so 16×16 at 224 or 24×24 at 336): target for
  (patch, head) = fraction of the patch covered by a box of a mapped category, thresholded at 0.5 (or kept soft).
  Patches on annotated slices with no covering box are negatives for every mapped head.
- **Loss.** The existing patch/window logits get a per-patch BCE on fastMRI+ batches; the competition batches keep the
  study-level MIL loss unchanged. Total = L_MIL + λ·L_patch, with the two streams interleaved per step (Li et al. 2018).
  λ swept over {0.1, 0.3, 1.0}.
- **Two staging options, cheapest first.**
  - **Stage-A (pretrain-then-finetune):** train encoder (same unfreeze depth) + patch head on fastMRI+ only for ~10 epochs
    (≈42 k triplets → ~1–2 GPU-hours), then run the standard competition recipe from those weights. One line changes in
    the competition run: the init checkpoint.
  - **Stage-B (joint multi-task):** interleaved batches throughout competition training. More knobs; try only if A shows
    signal.
- **Inference.** Identical graph and weights layout. **Cost delta on T4: 0 s.** The arm is a drop-in replacement for any
  window-MIL member in an existing blend, and same-architecture/same-local-labels, so by the project's own blending
  lesson its offset should stay in family — with the pre-registered expectation that it moves *up*, not down.

## Cheapest falsifying experiment

0. **No-training probe (≈30 min):** run the current fold-0 window-MIL member on fastMRI+ coronal slices; report the
   fraction of its top-k patches that fall inside a box of the matching category, against a shuffled-box control. Low
   hit-rate ⇒ large localization headroom; high hit-rate ⇒ the gain, if any, must come from the label-criterion effect.
   Either way it tells us which mechanism we are testing.
1. **Fold 0, Stage-A vs control** (control = identical recipe initialised from vanilla DINOv2-B, same seed). Report
   overall macro-AUC, per-label AUC, and the train metric.
2. **Pre-registered dose-response check:** the per-label gain should be larger on the boxed heads
   (menisci, MCL, medial/lateral OA, contusion, fracture, effusion) than on the masked heads (PF OA, synovitis). If the
   gain is uniform across heads it is "more data", not the mechanism — still useful, but a different claim.
3. Promotion: fold-0 gain ≥ +0.004 over the control → folds 0,2 → all 5 folds → one **solo** LB submission so the offset
   is measured before it ever receives blend weight. Mechanism signature on the LB: offset vs the same-recipe control
   ≥ 0 (a cheaper member with a higher offset is the best possible outcome for both prize tracks).

## Risks and how each is handled

- **Rules.** External data must be "publicly available and equally accessible to all Participants at no cost"
  ([competition rules](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/rules)). fastMRI is free but
  requires registration and a Data Sharing Agreement with NYU ([fastmri.med.nyu.edu](https://fastmri.med.nyu.edu/));
  the agreement forbids redistribution, so **ship only weights, never images**. Post the dataset on the forum before
  the final and, if in doubt, ask the host — the user decides.
- **Coronal-only, one series per exam, one site, one annotator with no inter-rater study.** The supervision touches
  the coronal slot only; sagittal/axial slots are trained as today. Single-annotator boxes are themselves noisy, but it
  is image-read noise rather than report noise, which is the point.
- **Laterality.** Medial/lateral assignment needs the knee side; fastMRI metadata may not carry it (unverified). Fallback
  is the merged meniscus/OA target in the table — it still supervises *where* a lesion is, just not which compartment.
- **Negative transfer / loss-scale mismatch.** Patch-BCE over ~256–576 patches per triplet can dwarf the MIL loss; audit
  the loss scales and gradient norms into the shared encoder before reading any result (nn-forensics), and sweep λ.
- **Prevalence shift.** 974/1,172 fastMRI+ volumes carry at least one box; the competition test will not. AUC is
  rank-based and the competition fine-tune sets the calibration, so this mostly matters for Stage-B weighting.
- **It may simply be small.** The window-MIL scorer may already localize well (probe 0 tells us). Even then the
  label-criterion mechanism remains, and the cost of finding out is one fold-0 run plus a 1–2 h pretrain.

## Fallback (same spirit, zero inference cost): domain-adaptive self-supervised continued pretraining

If the external-data route is refused, continue DINOv2/iBOT-style self-supervised pretraining of the DINOv2-B encoder on
every competition slice (~4,400 studies × ~5 series × ~30 slices ≈ 600 k images) — no labels of either kind are used, so
report noise cannot enter — then run the standard recipe. Evidence that SSL initialisation specifically improves
robustness to noisy labels in medical classification: [arXiv 2401.07990](https://arxiv.org/abs/2401.07990),
[Khanal et al. 2023](https://link.springer.com/chapter/10.1007/978-3-031-44992-5_8). Public knee MRI (MRNet, 1,370 exams;
fastMRI's unannotated multi-plane DICOM knee set) could join the SSL corpus under the same rules check. Falsifier is the
same fold-0 init-swap as above. Risk: partial unfreezing already adapts the encoder, so the delta could be within seed
noise; the experiment is cheap enough (one pretrain, one fold) to price that.

## Sources

- fastMRI+: [Sci Data 2022](https://www.nature.com/articles/s41597-022-01255-z) · [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8983757/) · [annotations repo](https://github.com/microsoft/fastmri-plus) · [arXiv 2109.03812](https://arxiv.org/abs/2109.03812)
- fastMRI access terms and knee composition: [fastmri.med.nyu.edu](https://fastmri.med.nyu.edu/)
- Report vs image label discrepancy: [VisualCheXbert, arXiv 2102.11467](https://arxiv.org/abs/2102.11467); structured label noise in CXR datasets: [arXiv 2509.15107](https://arxiv.org/pdf/2509.15107); LLM-label noise biases measured performance: [arXiv 2506.07273](https://arxiv.org/abs/2506.07273)
- Mixed image-level + box-level supervision: [Li et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Li_Thoracic_Disease_Identification_CVPR_2018_paper.pdf)
- SSL and noisy labels: [arXiv 2401.07990](https://arxiv.org/abs/2401.07990) · [Khanal et al. 2023](https://link.springer.com/chapter/10.1007/978-3-031-44992-5_8)
- RSNA winners with explicit localization: [Lumbar 2024 1st](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/avengers-1st-place-solution) · [Cervical 2022 1st](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection/writeups/qishen-ha-1st-place-solution)
- Knee MRI multi-label SOTA for context: [CoPAS, Nat Commun 2024](https://www.nature.com/articles/s41467-024-51888-4) (12 abnormalities, image+arthroscopy labels, AUC 0.812) · [multi-centre 9-abnormality system, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12508577/) (attention-guided localization module, labels by radiologist consensus on images+reports)
- 2D foundation models beat 3D nets on 3D medical classification, with auxiliary pixel-level supervision: [AnyMC3D, arXiv 2512.12887](https://arxiv.org/abs/2512.12887)
- Competition rules (external data clause): [rules page](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/rules)

---

## Implementation status — 2026-10-03

**Built and smoke-tested; blocked only on the fastMRI images.** Final submission deadline is
**2026-10-22** (verified on the overview page), so the schedule below has to fit in ~19 days.

| piece | file | status |
|---|---|---|
| groups, box rasterisation, per-patch forward, loss, eval | `src/dualstage/hirola.py` | done |
| cache builder (h5 → competition-identical uint8 + patch coverage) | `scripts/hirola_build_cache.py` | done |
| probe 0 (no training) | `scripts/hirola_probe.py` | done, ran on the real `wmil-mlp-cv5` fold-0 checkpoint |
| Stage-A pretrain | `scripts/hirola_pretrain.py` | done; `best.pt` loads into the window-MIL net with 0 missing / 0 unexpected keys |
| fastMRI+ annotations (MIT) | `cache/external/fastmri_plus/{knee.csv,knee_file_list.csv,LICENSE}` | downloaded |
| fastMRI single-coil knee images | — | **NOT on disk: needs the user to sign the NYU data-sharing agreement** |

**Verified on synthetic h5 files carrying real fastMRI+ file ids and boxes:**
- The per-patch path reproduces the real model forward (top-32 over patch logits vs `model(...)`)
  to **1.5e-08**, so pretraining trains exactly the modules the competition run uses.
- Cache build, probe and a 2-epoch pretrain all run end to end. The smoke numbers are meaningless
  (noise images) and are not reported.

**Decisions made while implementing (vs the section above):**
- Merged targets, not per-side ones: Meniscus = max(Medial, Lateral), TF_OA = max(Medial OA, Lateral OA),
  Contusion_Fracture = max(Contusion, Fracture). fastMRI has no laterality, and fastMRI+ has one
  joint fracture/contusion category. Subchondral edema and bone lesion are *ignored* for the
  groups they overlap rather than counted as positive. PF OA and Synovitis get no gradient.
- Boxes were drawn on up/down-flipped slices (fastmri-plus README), so volumes are flipped first.
- PD-FS → `COR_FLUID_FS` slot, PD → `COR_T1` slot (the only non-FS coronal slot); `--acq pdfs` restricts
  pretraining to the fat-suppressed half.
- Metadata is normalised with the *competition* statistics, so `meta_mlp` sees the scale it was trained on.
- fastMRI+ volume split: `md5(file) % 10 == 0` → val (~10%), by volume.

**Data needed (~107 GB, 1.5 TB free):** `knee_singlecoil_train` (973 volumes) + `knee_singlecoil_val`
(199 volumes), which together are exactly the 1,172 annotated volumes. Register at
https://fastmri.med.nyu.edu/, then download both tarballs and extract them to e.g. `/data/fastmri/`.

**Licence:** the NYU agreement restricts use and forbids redistribution. **Read its wording
on competition use before downloading.** If acceptable, ship only weights and never images. The
competition rules allow external data that is "publicly available and equally accessible … at no
cost"; whether a free-with-agreement dataset qualifies is the user's call (consider a forum post).

**Run order once the data is on disk:**
```bash
# 1. cache (CPU, ~20-40 min)
uv run python scripts/hirola_build_cache.py --h5 /data/fastmri/singlecoil_train /data/fastmri/singlecoil_val
# 2. probe 0, no training (~10 min GPU)
uv run python scripts/hirola_probe.py --ckpt models/wmil-mlp-cv5/fold0/best.pt
# 3. Stage-A pretrain (~1-2 GPU-h)
uv run python scripts/hirola_pretrain.py --epochs 10 --out cache/hirola_pretrain
# 4. fold 0 vs wmil-mlp-cv5 fold 0 (0.8649): the wmil-mlp recipe, ONLY --init-from added
uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch14_dinov2.lvd142m --meta 1 --unfreeze-last 6 \
  --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 \
  --window-mil 1 --window-head mlp --window-topk 32 --seed 2026 \
  --init-from cache/hirola_pretrain/best.pt --folds 0 --out models/hirola
```
Promotion follows the screen ladder: ≥ +0.004 on fold 0 → fold 3 (the most representative screen), then
all 5 folds → a solo LB submission to measure the offset. **Watch for:** `--init-from` also loads
the pretrained `win_head`/`slot_emb`, so it changes the starting point of every module, not only
the encoder. That is intended, but if fold 0 is flat, an encoder-only init is the next variant
to try before drawing any conclusion.
