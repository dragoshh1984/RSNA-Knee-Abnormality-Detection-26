# Using cross-view 3D consistency in one solution — research synthesis (2026-09-14)

**Question:** How can the known cross-plane geometry be exploited without a separate 3D branch at inference? The lift3d
branch trails production by 0.022, and the binturong+markhor blend (+0.0059 local) scored −0.001 on the LB, which is the
4th cross-family blend in a row that did not transfer.

**Method:** three parallel literature passes, with no compute run:
1. in-network fusion;
2. consistency used only as a training signal;
3. medical multi-view work.

This extends `docs/research_3d_lifting.md` and does not repeat it. **[F]** marks a fact measured by a source or by us;
**[H]** marks a hypothesis. Predicted deltas are the researchers' guesses and are to be scored, not relied on.

## Three findings all passes agree on
1. **Geometry used as a consistency signal wins more often than geometry used as a fusion architecture.**
   - [F] Clear geometry-aware wins in medicine are dense tasks with cross-view consistency losses or plane masks:
     - MulViMotion's slice-back loss: Dice 0.713 → 0.820;
     - prostate 3-plane fusion: Dice +0.008.
   - [F] In medical classification, learned cross-view fusion (no geometry) gives +0.005…+0.03 AUC and shrinks with data:
     - CBIS-DDSM, 708 breasts: +0.013;
     - CheXpert, 23.6k: +0.005 (≈1–2 sd);
     - NYU mammography, 200k: *latest* fusion won;
     - OrthoDiffusion knee: concat ≥ cross-attention.
   - [H] The realistic ceiling for fusion alone at 4.4k studies is ≈ +0.005 OOF.
2. **Features must not be forced to be contrast-invariant.**
   - [F] Daunhawer et al. (ICLR 2023): contrastive learning across views from different generating processes provably recovers only the shared latent block.
   - [F] FactorCL: contrastive learning degrades when task information is unique to one view.
   - [F] DDMS: a correspondence loss alone dropped DINOv2 segmentation 56.95 → 47.39, and an anchor to the original features restored it to 60.46.
   - [F] Ours: olinguito raised other-study same-voxel similarity 0.18 → 0.42 (it learned "where in the knee"), and its probe fell 0.7830 → 0.7693.
   - [H] That is why tucotuco/dibbler lost: MCL −0.09 on both, and MCL is read on coronal images.
3. **Our geometry is exact, so camera-style methods do not fit.**
   - [H] GTA, PRoPE, CaPE, Plücker rays and epipolar attention all solve depth ambiguity along a ray.
   - [H] With a known slice pose, an "epipolar line" collapses to the few tokens within a slab, so the correct primitive is attention by 3D distance. Examples: ODIN kNN 3D attention, STRING / 3D RoPE on patient mm, DETR3D-style 3D queries.
   - [F] ODIN on ScanNet:
     - alternating 2D/3D fusion helped instance mAP 39.3 → 47.8;
     - **semantic mIoU did not move** (73.2 → 73.3), a warning for per-study labels.

## What we already have that fits the winning pattern
- **tenrec** is a cross-plane consensus readout: a logistic head over wmil's k6 logit plus 48 consensus features of wmil's own per-patch logits lifted into 3D.
  - [F] k6: OOF 0.8773 vs 0.8617, 5/5 folds.
  - [F] Shipped TTA: OOF 0.8782 vs 0.8677.
  - [F] The deployable every-3rd-slice variant: OOF 0.8744, ~5.2 h projected.
  - This is the medical pass's rank-1 idea (a noisy-AND "lights up in every covering plane" readout), already built and verified.
  - [H] It is a readout change on one model, like the kNN readout (+0.0167 OOF → −0.001 LB), not a cross-family blend.
  - Its LB transfer is **unknown**. The kit is ready, and submitting is the user's decision.

## Shortlist, mapped onto window-MIL (names checked unused)

| rank | arm | where consistency enters | inference cost | cheapest falsifier (fold 0 unless CPU) | predicted |
|---|---|---|---|---|---|
| 0 | **bontebok** | tenrec's consensus features restricted to the k6 windows production already computes | ≈ zero extra encoder passes | CPU only: restrict the existing babirusa dump to k6 triplet centres and refit tenrec. It gives tenrec's deployable ceiling at near-production runtime | +0.005…+0.009 OOF [H] |
| 1 | **tamandua** | training-only loss: each patch's 12-label probability at 3D point X is pulled toward a stop-grad consensus (EMA teacher) of the other series covering X. Only where some view is in its top-32; symmetric and one-sided (push down only) variants | zero | λ ∈ {0.1, 0.3} + an 18 mm-shifted-partner control. Pass: ≥ +0.004 over 0.8649 AND above the control. Mechanism check: tenrec's gain on top of the new model shrinks | +0.003…+0.008 [H] |
| 2 | **kiang** | one cross-series block after DINOv2 block 11: each token attends to ≤ 16 tokens of *other* series within 8 mm (through-plane scaled by slab), 3D RoPE on patient mm, copy-init from block 11, residual scale 0.1. Blocks 6–11 recipe untouched | one sparse attention layer | kiang vs **bettong** (neighbours from another study's geometry) vs **jerboa** (3D position encoding only, no cross-series attention). Geometry is real only if kiang − bettong ≥ 0.002. Log attention mass on real neighbours. First run = plumbing test | +0.006 (0…+0.012) [H] |
| 3 | **hellbender** | ~256 anchors on the 32³ grid sample the *fine-tuned* 256-d tokens of every series (no PCA, gradients reach the encoder); 2 refinement layers → 12 logits joining the series max | small | vs markhor and vs production. Risk [F]: optional members/branches get ignored (DPT gates → 0.001) | +0.003 (−0.003…+0.008) [H] |
| 4 | **kowari** | olinguito reformulated: *predict* series B's token at X from series A's tokens + slot embedding + pose offset, so the contrast mapping lives in the predictor. Anchor loss to frozen DINOv2 | zero (predictor dropped) | CPU ridge on cached PCA-128 tokens: R² at the true voxel > other-study control; then Gate #0 of cross-view prediction error on the wmil residual | 0…+0.004 [H] |
| 5 | **ringtail** | SmoothAP correspondence fine-tune (MEF/FiT3D style), **same contrast family only** (fluid-FS ↔ fluid-FS), per-voxel batch mean removed, separate 64-d head + anchor | zero | `lift3d_slot_agreement.py` on the tuned tokens: the other-study control must stay ≤ 0.25 (olinguito hit 0.42) | 0…+0.003 [H] |
| — | pika | PTv3/Sonata aggregator over token points | — | parked: a random-init 3D net on 4.4k studies, the same stall risk as lift3d | — |
| — | not recommended | GTA / PRoPE / Plücker / content epipolar matching; dense global cross-view attention (36× attention cost); isotropic reconstruction then classify (no downstream evidence, planes differ in contrast); distilling markhor into wmil (imports non-transferring diversity; MMPKD null) | | | |

## Order proposed when compute resumes
1. **Decision, user:** submit `notebook_wmil-tenrec3`. It is the only direct LB test of "cross-plane consensus transfers". Every other arm's value depends on that answer.
2. **CPU gates (hours, no GPU):**
   - bontebok;
   - Gate #0 of same-voxel cross-series *token-pair* features against **tenrec's** residual, not wmil's. This decides whether in-network fusion (kiang, hellbender) can add anything beyond logit consensus;
   - kowari's ridge probe.
3. **GPU, fold 0:**
   - tamandua (2 λ + shifted control);
   - then kiang + bettong + jerboa, only if the token-pair Gate #0 passes.
4. hellbender / ringtail only if 3 shows the geometry is being used.

## Risks named by the passes
- **Anisotropy:** a token covers ~5.4 × 5.4 × 10.5 mm, and K = 4 at train vs K = 6 at deploy changes cross-series neighbour counts.
- **Single-plane findings:** Baker's cyst and MCL get averaged down by consensus. Use one-sided targets or per-label contrast masks.
- **Geometry at deploy:** per-token patient coordinates are needed at test time, mirrored the same way as `normalise_laterality`.
- **Unknown offset:** any single new model has its own CV → LB offset, which must be measured.

## Sources (selection; full lists in the three agent reports)
- **In-network fusion:**
  - ODIN https://arxiv.org/html/2401.02416v2
  - STRING https://arxiv.org/html/2502.02562
  - VGGT https://arxiv.org/html/2503.11651
  - AVGGT https://arxiv.org/html/2512.02541
  - MV-Adapter https://arxiv.org/abs/2412.03632
  - DETR3D https://arxiv.org/abs/2110.06922
  - Sparse4D https://arxiv.org/abs/2211.10581
  - PTv3 https://arxiv.org/abs/2312.10035
  - PRoPE https://arxiv.org/html/2507.10496
  - GTA https://arxiv.org/abs/2310.10375
  - Chen 2022 mammography local/global blocks https://pmc.ncbi.nlm.nih.gov/articles/PMC9320758/
- **Training signal:**
  - FiT3D https://arxiv.org/abs/2407.20229
  - MEF https://arxiv.org/abs/2411.19458
  - Probe3D https://arxiv.org/abs/2404.08636
  - Pri3D https://arxiv.org/abs/2104.11225
  - CroCo v2 https://arxiv.org/abs/2211.10408
  - MuM https://arxiv.org/abs/2511.17309
  - SIE https://arxiv.org/abs/2302.10283
  - DDMS https://arxiv.org/html/2608.23850
  - UMCT https://arxiv.org/abs/2006.16806
  - Daunhawer 2023 https://arxiv.org/pdf/2303.09166
  - FactorCL https://arxiv.org/abs/2306.05268
  - InfoMin https://arxiv.org/pdf/2005.10243
  - MMPKD https://arxiv.org/html/2508.06558
- **Medical:**
  - van Tulder 2021 https://arxiv.org/abs/2103.11390
  - BRAIxMVCCL https://arxiv.org/abs/2209.10478
  - Wu 2019 https://arxiv.org/abs/1903.08297
  - MulViMotion https://arxiv.org/abs/2208.00034
  - anatomy-planes SSL (knee) https://arxiv.org/html/2403.16499v1
  - OrthoDiffusion https://arxiv.org/html/2602.20752
  - two-slice-touch rule https://pubmed.ncbi.nlm.nih.gov/16985134/
  - PA+lateral CXR https://arxiv.org/abs/2002.02582
