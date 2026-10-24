# NEXT_STEPS_beyond_0950 — getting past the ~0.950 plateau

Written 2026-10-17. **Status: discussion only, nothing built or queued.** Best LB 0.951 (LORIS-TRI-K16-W532).
Public blend base 0.956 (nartaa Raptor CoAtNet + heliosli S6 ConvNeXt-s, anatomy-anchored crops;
`docs/public_blend_research_2026-10-12.md`).

## Diagnosis

- Every system at 0.947-0.951 is one formulation: a strong 2D encoder on slice triplets plus a readout. Encoder,
  label, readout and blend-weight swaps inside it now move the public LB by ~0.001 per step, at the edge of what it
  can resolve.
- **LB resolution.** Public test is a subset of ~1300 studies (likely ~500). With 12 labels, some rare, noise is
  roughly ±0.002-0.004 (estimate, not measured). Five distinct systems sit at 0.949: the LB cannot order them.
- **The gap to 0.956 is structural.** Adding our members to the public blend at w=0.2 did nothing
  (INDRI 0.955, LORIS 0.956 vs base 0.956). What we lack is S6's anatomy-crop view, not another member of our family.

## Directions, ranked

### 1. Strong anatomical-ROI family (biggest lever)
- Evidence: mangabey (frozen DINOv2 PCA tokens routed into 8 anatomical crops) has the **largest offset ever
  measured, +0.0806**, vs +0.063..+0.069 for our best. Its local was low (OOF 0.8384) because its tokens were
  frozen PCA-128 features.
- Arithmetic: crop-routed model at loris-level local (~0.878) keeping ≥ +0.075 offset → **~0.953 solo**, and a
  different error structure to blend with the 0.949s.
- Known trap: indri-init Spirit arms lost ~0.008 by retraining a converged model
  (memory `retraining-converged-model-cost`). Build the crop branch as a **frozen-base, zero-init residual** on
  indri/loris (gate=1 + zero last layer, per `residual-gate-zero-init-trap`).
- Related docs: `NEXT_STEPS_spirit_faithful.md`, `NEXT_STEPS_spirit_compartment.md`, `NEXT_STEPS_kouprey.md`.

### 2. Reproduce S6 as our own member
- Port heliosli S6's crop pipeline and train it on our frozen 5 folds with mix labels, so we get its OOF, its
  offset, and a fittable blend weight instead of a black-box public blend.
- Side benefit: separates the effect of S6's crops from its training recipe.

### 3. Find where the score is lost, then target it
- Macro AUC weights the 12 findings equally, so the weakest findings hold the most headroom.
- Cheap check (CPU, existing OOF): per-label OOF and gold AUC for loris / indri / ruru. If 2-3 findings sit well
  below the rest, give them dedicated treatment (specialist head, specific series, specific crop).
  Guess, unchecked: Contusion / Fracture.

**Direction 3 checked 2026-10-18 (5-fold rank OOF, v2+gold labels).** The guess was wrong: the weakest findings are
**MCL (loris 0.839 / ruru 0.852), Lateral OA (0.841 / 0.845), Effusion (0.854 / 0.855), PF OA (0.860 / 0.865)**;
Contusion 0.880 and Fracture 0.904 are mid/high. Biggest family split: **ACL ruru 0.903 vs loris 0.880 (+0.023)**,
galago 0.834. Next angles: wide-FOV / joint-space view for the OA findings and Effusion; coronal fluid-sensitive
emphasis for MCL; per-finding blend weights (ACL from the DINOv2 member) as a cheap LB probe.

### 4. Label semantics with the image model as a rater
- Test = radiologist image reads, strict rubric, borderline negative; our labels = report text, where mild mentions
  often read positive (memory `label-definition-mismatch`).
- Dawid-Skene with v2, JEV and honest 5-fold image OOF as raters (`NEXT_STEPS_label_trust.md`,
  memory `gate-and-label-trust-plan`). Judge each label table with the gelada protocol: zorse f0 recipe, 1 member,
  ~20 min, one slot, vs 0.940; pre-registered ≥ +0.003 = transfers.

### 5. More data: OAI
- MOAKS labels are radiologist image reads, the LB's kind of target. Only lever that changes what the model can
  learn. Slow; eligibility/geo risk still open (memory `oai-external-data`). No OAI-trained weights in a
  submission without the user's go.

### 6. Final selection strategy
- 711 teams tie at 0.954 public; the private LB will reshuffle them.
- Finals: the public blend + our most robust system (same-family variance reduction, many members, k16), not
  whichever run read +0.001 higher on public.

## Stop spending slots on
- Encoder swaps, reweights and member swaps inside the TRI (five systems at 0.949, no clear ordering).
- Adding our members to the public blend at small weights (measured twice, zero effect).

## Open question
- Deadline: memory notes 2026-10-22 (from the hirola entry). Unconfirmed whether that is the final-submission date
  or the external-data cutoff. If final: direction 1 is a stretch; 3 and 6 matter most.

## 7. Learned slice combiner before the backbone (added 2026-10-17)

Learn how to fold N neighbouring slices into the 3 input channels, instead of feeding a fixed triplet.
**Status (2026-10-18): idea 1 BUILT** — `--slice-stem N` (+ `--slice-stem-lr`, default 3e-5, wd 0) in
`scripts/train_v2_folds.py`, `v2model.SliceCombiner`, `v2data.load_triplets(width=N)`, deploy via `infer_v2` (reads
`slice_stem` from best.pt). CPU smoke: step 0 bitwise == flag off. Fold-0 arm staged: `outputs/kouprey/hispid-hare_f0_launch.sh.staged`.
Ideas 2-5 not built.

**Why.** pika (memory `mono-slice-null`): centre slice x3 channels = triplet on fold 0 (0.8771 vs 0.8778), so the
backbone does not use the two neighbour channels today; they are free capacity. Efficiency angle: k16 beat k6 on
the LB (+0.002) at ~2.7x inference cost; a combiner that packs more depth per backbone pass could get k16-like
coverage at k6-like cost.

**Prior art (2026-10-17 search).**
- Closest: XAG-Net cross-slice attention, a per-pixel softmax over slices at the input
  (https://arxiv.org/pdf/2508.06258).
- Feature-level slice attention: CSAM (WACV 2024), MOSformer (https://arxiv.org/pdf/2401.11856v2),
  PET/CT slice interaction (https://arxiv.org/pdf/2509.22841).
- Deformable: D-LKA Net (WACV 2024), in-network and in-plane only.
- MIP: differentiable MIP used as a loss (https://arxiv.org/pdf/1811.10508), not as an input layer.
- Knee oblique planes: deep-learning ACL / Blumensaat scan-plane prescription
  (https://archive.ismrm.org/2020/3567.html, https://archive.ismrm.org/2023/0981.html), used for scanning,
  not for classification.
- No learned depth-surface front-end for a pretrained 2D classifier found.

**Ideas, simplest first.**
1. **1x1xN conv stem** (control). One fixed linear mix of N slices into 3 channels; init = current triplet.
   Shows whether any learned mixing helps.
2. **Learned slab.** A tiny 3D conv outputs per-pixel softmax weights over N (7-9) slices per output channel,
   with a learned temperature, spanning mean, MIP (bright fluid / edema) and MinIP (dark tears / low signal),
   i.e. thick-slab reformats. Init one-hot on z-1, z, z+1, so day 1 equals loris/indri.
3. **Deformable depth surface.** Predict Δz(x,y) per output channel, sampled with `grid_sample`, i.e. a learned
   curved planar reformat that can follow the C-shaped menisci and curved cartilage. Init Δz=0; predict at low
   resolution and upsample to keep it smooth.
4. **Learned oblique plane per finding** (spatial transformer). One rigid rotation per finding through its
   anchored-query 3D anchor (DICOM geometry registers to ~2 mm), e.g. ACL oblique-sagittal. Most novel; ties to
   direction 1 (the anatomical family). Highest inference cost (one resample per finding).
5. **Cross-slice attention inside the backbone** (CSAM style). Overlaps with the adapters; lowest priority.

**Test protocol.**
- Arms: loris (or indri) f0 recipe, mix labels, scored at k6/k16/k22. Order 1 → 2 → 3.
- Key comparison: combiner at k6 vs baseline at k16 (the efficiency payoff), as well as same-k.
- nn-forensics checks before any verdict:
  - movement from the identity init (slice-weight entropy, Δz distribution);
  - slice-order shuffle probe (no drop = depth unused);
  - centre-slice ablation (the pika check);
  - small combiner lr, measuring ‖ΔWx‖/‖Wx‖ (memory `adapter-lr-on-finetune`).
- Deploy: each window reads N slices instead of 3; time the DICOM decode on Kaggle once.
- A changed input layer may shift the offset: fold-0 solo LB read before any blend weight.
- Arm names: pick fresh rare animals and run the `arm-name-check` before building.
