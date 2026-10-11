# Analysis: `pjmathematician/rsna-knee-d4-blend` (public LB 0.943 lineage)

Written 2026-10-06. Sources: the notebook pulled via the Kaggle CLI (26 code cells, 7 markdown
cells; cell numbers below are the notebook's), its latest run's saved output
(`kaggle kernels output`, a 3-study local run), the two parent notebooks it copies
(`jiweiliu/rsna-knee-fast-2xt4-inference` v9–v11, `mattiaangeli/bend-the-knee-to-speedy-raptors-the-original` v34),
and the code/manifests inside the model datasets it mounts (no weights downloaded). The Kaggle web
page itself was not reachable from this box (jina relay blocked, direct fetch returns the JS shell),
so **version history, per-version public scores and comments could not be read** — see §7.

Legend: **[fact]** = read in code/manifests/logs; **[inferred]** = my reading; **[unverified]** = claimed by
the notebook author but not checkable offline.

---

## 1. TL;DR

- **What it is.** A verbatim copy of Jiwei Liu's "fast 2×T4 inference" notebook (23 of its 26 code cells are
  byte-identical to Jiwei's v11 [fact]), which itself re-implements Mattia Angeli's "Bend the Knee to Speedy
  Raptors" v34 recipe. It is a **five-family, ~40-member, inference-only stack**: 20 DINOv2-S slot models
  (= our V0 baseline package) + 5 DINOv3-S cross-series folds + frozen-RadImageNet heads (transformer branch)
  ⊕ 4 CoAtNet "Raptor" views + 4 CoAtNet "reader" packages with 10 checkpoints (CoAtNet branch). Final
  per-label rank blend with CoAtNet weight 0.60–1.00.
- **Score.** The header's "0.943" is the *parent's* v34 public score [unverified for this notebook]. Jiwei's
  changelog states his own copy "is the upstream score, not a guarantee" [fact]. pjmathematician changed two
  things: (i) RadImageNet now also votes on Fracture (`_RAD_EXCLUDE` lost `'Fracture'`, cell 25) and (ii) three
  appended cells blend in a **private 8-model "student fleet"** (ConvNeXt-L ×2, CoAtNet ×2, EffNetV2-S ×4;
  private datasets `rsna-knee-eff6-assets` / `rsna-knee-ens14-assets`, shown as `""` in `kernel-metadata.json`)
  at **rank weight 0.45** (cells 30–32). The saved run log confirms the fleet ran and was blended
  (`[ours] final: ours blended in at w=0.45`, rank correlation to the public output 0.708) [fact]. Whether that
  version scored above 0.943 is unknown.
- **"D4" is not dihedral TTA.** It is the name of one arm (`d4_zones`) in a five-arm depth-adapter ablation
  ladder (D1 radial prior, D2 spline, D3 content router, **D4 three depth zones per slot**, D5 BiMamba). It is a
  **3,255-parameter adapter** on a frozen CoAtNet parent that splits each anatomical slot token into
  low/centre/high soft depth-zone keys for the finding→slot cross-attention [fact, `coatnet_slice_depth_adapters.py`].
  Its gain over its parent on the 58 gold studies is +0.0014 (0.9288 → 0.9302) [fact, manifest].
- **No flips or rotations anywhere.** Laterality is handled three different ways by the three families
  (pixel mirror for right knees in the DINOv2 stage; slice-order reversal of right-knee sagittal series in the
  CoAtNet readers; nothing at all in Raptor). The only TTA is Raptor's **channel-reversed triplet view**
  (`windows.flip(1)`, weight 0.10) [fact, cell 27].
- **The CoAtNet family is the score.** Raptor alone = 0.924 public (single model, no TTA) [fact, dread's
  notebook]; the whole transformer branch (DINOv2 20 + DINOv3 + RadImageNet) is ≈ 0.90–0.92 territory
  [inferred from the public lineage]; blending gave 0.941 → 0.943 as more CoAtNet readers were added.
- **Most transferable ideas for us (ranked, details in §5):**
  1. **Use both T4s.** Kaggle's T4×2 machine has two GPUs; this notebook splits members/studies across
     `cuda:0`/`cuda:1`. Our `kaggle_v2.predict_systems(dev, …)` runs on one. This is a near-2× wall-clock cut
     for every blend we ship, at zero accuracy risk — directly relevant to the 9 h cap and the efficiency track.
  2. **Shared frozen prefix across fold members.** Our ×5 systems share blocks 0–2 (zorse, last 9 trainable)
     or 0–5 (wmil, last 6) bit-identically; computing the frozen prefix once per batch saves 25 %/50 % of
     encoder FLOPs. Same trick as their 20-member DINO stage.
  3. **Gold-58 as a *second* local proxy, computed from OOF for every registered run.** Their entire CoAtNet
     family selects checkpoints on the 58 image-read studies; their Raptor single model's gold AUC (0.917) sits
     within 0.007 of its LB (0.924), whereas our report-label CV sits 0.066 below LB. Zero-GPU analysis:
     correlate gold-58 OOF AUC vs LB over our ~25 submissions.
  4. **Per-finding window attention over a global cross-series bag** (Raptor head; "matters more than anything
     else" per its author) and **dense all-window evaluation** (94 windows/study). We evaluate 6 triplets per
     series and pool with fixed statistics (top-k mean → max over series).
  5. **Channel-reversed-triplet TTA** — a slice-order view that does not touch laterality pixels; eval-only test.
  6. **Per-label window-pooling statistic** (max for focal findings, top-2 for ACL/MCL, mean for diffuse) in
     their DINO stage — an inference-only knob for our window-MIL, chosen a priori, not tuned.
- **Not worth copying:** D4 itself (our anchored 3D queries already carry richer geometry), the RadImageNet arm
  as shipped (CC-BY-NC-SA weights; check rules first), the protocol-feature calibrator, cross-plane boundary
  triplets, the per-label blend weights, the "<30 min" runtime claim.

---

## 2. Inventory — every model in the blend

Weights below are the *shipped* code values (cells 22, 25, 27, 32 and the four reader manifests).
"Gold58" = macro AUC on the 58 fully-annotated training studies, which the CoAtNet packages used for
checkpoint *selection* (so those numbers are optimistic).

| # | Member (owner) | Backbone / pretrain | Input (planes, slices, px, crop) | Architecture | Labels / loss | Folds / members | Weight in blend | Own score |
|---|---|---|---|---|---|---|---|---|
| T1 | **DINO-20** (pilkwang `rsna-knee-weights`) — *identical to our V0 baseline package* | DINOv2-**small**, last 6/12 blocks tuned @ 8e-6 | 6 fixed slots (SAG/COR/AX fluid-FS, SAG fluid-noFS, COR T1, SAG T1), 12-slice band 0.2–0.8, 336 px, 130 mm crop; right knees mirrored (cor/ax h-flip, sag slice-order flip) | 3-slice triplet through unmodified patch embed; CLS⊕mean-patch; `SlotHead` per-target query attention over slots; **10 overlapping triplet windows per slot**, per-label window pool (max / top2 / mean, cell 15) | pilkwang `report_labels_v2` (= ours); BCE (training not in this nb) | 4 seeds × 5 folds = 20, equal rank-mean | base of transformer branch | fold holdouts 0.828–0.860, mean ≈ 0.840 [manifest]; package alone ≈ 0.899 public [file name `submission_public_0899.csv`, cell 15] |
| T2 | **A5** (mattiaangeli `knee-mri-fold-weights`) | `vit_small_patch16_dinov3.lvd1689m`, **16-channel patch embed** (`in_chans = n_slice = 16`, cell 21) | 6 slots = plane × `Fat_Suppression` flag from `test_series.csv`, **16 slices per series stacked as channels**, band 0.12–0.88, 336 px, 130 mm; non-sagittal series h-flipped when `ImagePositionPatient[0] < 0` | one 16-ch image per series → DINOv3 tokens with a prepended slot token (`cond=token`); `xcodex` readout = linear on [mean, max of per-series CLS] + presence emb **+ gated delta from 12 finding queries cross-attending all patch tokens of all series** (6 heads) | unknown (trained in a private kernel) | 5 folds, per-fold `rank01` then mean | **0.52** vs DINO-20 (rank space, cell 22 `A5_W`) | not stated |
| T3 | **RadImageNet E10** (antoinegg1 v15 heads, marwanmath encoder) | **frozen** ResNet-50 RadImageNet, GAP 2048-d per slice | 3 FS planes × 8 slices, 224 px, **full frame** (CROP_MM=10 000), legacy ordering/laterality rules | per-slice tokens + plane/position emb → 12 label queries MHA(8 heads) + masked mean → fuse → per-label linear (`_RadHead`, cell 25) | 3 public report-label tables (stevenleehans, lixin73, pilkwang) with gold-58 override; confidence-weighted BCE; AdamW 2e-4, wd 3e-3, 24 ep [fact, E13 kernel cell 31] | 5 heads (GroupKFold by report), prob-mean then rank | α = **0.55** on all labels except Baker's (parent also excluded Fracture) | gold-58 OOF: base 0.840 → 0.850 at α 0.2, nested 0.862–0.873 at α 0.6–0.7 [`e10_contract.json`] |
| T4 | **RadImageNet E13** (sofiaanjenje `rsna-knee-e13-train` output) | same frozen encoder | 4 slots (SAG/COR/AX **FS** + SAG noFS), 8 slices, 224 px, 130 mm crop | same head | same recipe | 5 heads | 0.50 inside the Rad vote; the same E13 heads re-run on the **E11 layout** (3 noFS planes + SAG FS) as a "second pass" at 0.20 (BTKD legacy quirk, kept because the calibrator was fitted with it) | not stated |
| T5 | **Calibrator** (base64 payload `_RAD_CAL_PAYLOAD`, cell 25) | ridge/linear on ranks | inputs: base rank, Rad rank, second-pass rank, differences, group means, **protocol counts** (n_series, n per plane, n FS / fluid per plane) | linear | fitted upstream (where/how not visible) | – | 0.40 on a gated label subset | – |
| C1 | **Raptor maxspan-v5** (dreaddevelopment) | `coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k` (timm ImageNet-12k→1k), full fine-tune | 5 slots: SAG fluid 18, SAG non-fluid 14, COR fluid 12, COR non-fluid 8, AX 12 (= 64), span 0.02–0.98, **140 mm** crop, 336 px → resized to 384; 2–98 percentile per study bag; **no laterality handling, no flips** | 2.5D triplets of adjacent stack positions; **per-finding attention MIL** over windows (`att`: LN→Linear(768→256)→tanh→drop 0.2→Linear(→12)→softmax over windows; per-label pooled feature → per-label linear) | LLM **soft** probabilities (hedged→≈0.8), BCEWithLogits pos_weight clip(1,10), AdamW bb 3e-5 / head 1e-3, OneCycle 15 %, bf16, k=12 train, 16 ep, **SWA of top-3 epochs** [public trainer] | 1 model (SWA) | 0.60 of Raptor prob-blend | widedense sibling: **0.924 public**, gold-58 0.9167 [dread's notebook] |
| C2 | **Raptor maxspan-v5-reverse** | same weights | same windows with **channel order reversed** (`windows.flip(1)`) | = slice-order TTA | – | – | 0.10 | – |
| C3 | **Raptor native384dense-v10** | same arch, non-SWA | same 64-layout at native 384 | – | – | 1 | 0.10 | – |
| C4 | **Raptor native384-v8** | same arch, SWA | **44-layout** 12/10/8/6/8, span 0.06–0.94, 384 px | – | – | 1 | 0.20 | – |
| R1 | **resgated ep10 top-3** (mattiaangeli) | same CoAtNet | 6-slot smart cache (SAG/COR/AX × FS/structural), per-slot budgets 20/12/12/8/16/8 → notebook patches to **94 unique native centres**; 384 px, 130 mm, canonical sagittal (right-knee sagittal order reversed) | `ResidualGatedSpatialPool` (gated-attention over the 12×12 CoAt map per finding, logit cap 2, **50/50 mix with GAP**, slot-conditioned) + window router (256-d, slot emb + 2-d depth conditioner, slot log-count normalisation) | all 4,349 report studies; "DualSharp" confidence-weighted BCE + macro **rank loss** (w 0.05, pos > 0.6 / neg < 0.4); K32 × 2 draws/study/epoch; eff. batch 24; bb 3e-5 / spatial 1e-4 / head 1e-3; wd 0.02; study-shared intensity jitter 0.10; bf16 | epochs 4/6/8 selected on gold-58, mean of per-ckpt ranks | 0.25 of CoAt family | gold-58 0.9005 / 0.8976 / 0.8969; rank-ens 0.9095 |
| R2 | **Global96 top-3** | same CoAtNet | **5-block 96-slice stack** 27/21/18/12/18 ("inferred96"), band 0.02–0.98, all **94 adjacent triplets** incl. cross-slot boundary triplets, 384 px, 130 mm | `ControlledResidualSpatialPool` (12 free 1024-d queries, **85/15** attention/GAP) + full-width 1024-d gated router with A/B/C channel-slot embeddings + depth conditioner | same loss family, rank_w 0.075; K12 train / K94 eval; bb 3e-5, spatial/head 1e-3; 24 ep | epochs 16/23/18, **prob-mean then rank** | 0.25 | gold-58 0.9274/0.9267/0.9250; prob-mean 0.9305 (rank-mean 0.9290) |
| R3 | **D4 depth-zone SWA3** | same CoAtNet, **frozen** "rank-8" FSX-FiLM parent (SWA of ep 15+16 + BN recalibration) | same Global96 stack | parent = Global96 path + 5 tied slot readers + finding→slot cosine cross-attention (rank-8 query adapter) + bounded FiLM delta (cap 0.5 train / 0.3 serve); **D4 adapter** = 3 soft depth zones per slot → 15 slot×zone keys, 3,255 params (`zone_identity` 3×1024, `zone_bias` 12×5×3, `zone_residual_gate` 3) | adapter-only training; SWA of adapter epochs 11/9/5 | 1 pass/study | 0.25 | parent 0.9288 → D4 0.9302 |
| R4 | **Repair-v1 top-3** | same CoAtNet | 6-slot budgets like R1 | not downloaded (manifest `rsna_coatnet_repairv1_e18_top3…`) | – | epochs 12/7/11, terminal ep 18 early-stopped | 0.25 | gold-58 prob-mean 0.9104 |
| P | **"Student fleet"** (pjmathematician, private) | ConvNeXt-L 384 ×2 folds, CoAtNet-RMLP-2 384 ×2, EffNetV2-S 384 ×4 | 5 slots, T=96 stack, MAX_WIN 54 [run log] | unknown (`infer_kernel.py` in a private dataset) | unknown | 8 weights | **0.45** of the final rank blend | unknown |

Blend algebra (all rank-percentile space unless noted) [fact]:

```
T  = rank( 0.48·rank(DINO-20) + 0.52·rank(A5) )                                 cell 22
T  = (1-0.55)·rank(T) + 0.55·rank( 0.5·rank(E10) + 0.5·rank(E13) )  (not Baker's)   cell 25
T  = rank( 0.8·rank(T) + 0.2·rank(E13 on E11 layout) )
T  = rank( 0.6·T + 0.4·calibrator(T, Rad ranks, protocol counts) )  on gated labels
C  = rank( 0.6·rank(prob-blend 0.6/0.1/0.1/0.2 of 4 Raptor views)                  cell 27
         + 0.4·rank( mean_prob(resgated, global96, D4, repairv1) ) )
F  = rank( (1-w_l)·rank(T) + w_l·rank(C) ),  w_l = 0.60 default;
     ACL .75, Medial Meniscus .80, Lateral Meniscus 1.00, Lateral OA .75, Fracture .75
F' = rank( 0.55·rank(F) + 0.45·rank(fleet) )                                        cell 32
```

So the CoAtNet family carries ≥ 0.60 of the public part on every label and 100 % of Lateral Meniscus, and
the author's own leg takes another 0.45 on top.

---

## 3. Pipeline details

### 3.1 Preprocessing and series selection (three different conventions in one notebook)

- **DINO-20 stage (cells 7–11)**: header pass with pydicom (`SeriesDescription`, `ScanOptions`, TR/TE…),
  regex contrast typing (`_FATSAT_RX`, `_T1_RX`, …), slot = plane × fluid × fat-sat; slice order by
  `IPP · (IOP_r × IOP_c)`; band 0.2–0.8 of the ordered series, 12 slices; 130 mm centre crop from
  `PixelSpacing`; 1–99 percentile per volume; `normalise_laterality`: right knee → h-flip coronal/axial,
  **flip the slice axis** for sagittal (cell 10). This is our `rsna_baseline` code.
- **A5 (cells 19–21)**: slots from `test_series.csv` (`Anatomical_Plane` × `Fat_Suppression`), first series
  per slot, `InstanceNumber` order, band 0.12–0.88, 16 slices, 130 mm, per-slice 1–99 percentile; flip
  non-sagittal if `ImagePositionPatient[0] < 0`.
- **RadImageNet (cell 25)**: the DINO header pass with `RULES_LEGACY` (dominant-axis ordering, corner-x
  laterality, zero fill), 8 slices, 224 px, full frame (E10) or 130 mm (E13/E11); pixels `/127.5 − 1`
  replicated to 3 channels.
- **Raptor (cell 27, `_KE_SRC`)**: `_pick_series_for_slot` by plane + `Fluid_Sensitive` flag with
  *same-plane unused-series fallback*; capacity-aware allocation of **96 unique source slices across the 5
  slots** (`_dense_allocate`, proportional to 18/14/12/8/12), span 0.02–0.98; `apply_modality_lut`,
  MONOCHROME1 inversion; 2–98 percentile computed over the *original* linspace picks of the whole study bag;
  140 mm centre crop; `INTER_AREA` resize to 336/384; ImageNet normalisation; **no laterality handling**.
- **CoAtNet readers (child processes)**: `raptor_light224.py` 6-slot smart cache (per-slot unique centres,
  adaptive channel stride) for resgated/repair-v1; `raptor_global_stack_smart336.py` fixed 5-block 96-slice
  stack for Global96/D4, built from the same cache with `canonical_sagittal=True` (right-knee sagittal
  blocks reversed, depths mirrored). Training used a "common physical triplet frame" renderer
  (`triplet_physical_crop.py`: resample the three channels into one shared mm frame); serving uses
  `native_cached_slice_channels` with a byte-exact parity receipt on gold-58.

### 3.2 Architectures (2.5D everywhere, three kinds of aggregation)

- **Triplet encoders.** Every CoAtNet member takes RGB = three *adjacent* slices (stride 1 in the stack,
  adaptive stride in the 6-slot cache). The DINO-20 members take 3 consecutive cached slices of a 12-slice
  band (so stride ≈ 1/11 of the band). None of the models is 3D.
- **Spatial pooling inside a window.** Raptor: timm `global_pool='avg'`. CoAt readers: a per-finding
  attention over the 12×12 feature map, bounded (`logit_cap=2`) and mixed with GAP (50 % resgated,
  85 % Global96/D4) — a "safe start" that is exactly GAP at init.
- **Window → study.** Raptor: softmax attention per finding over all windows of the global bag. CoAt readers:
  gated MIL router per finding, conditioned on slot embedding + (depth, stride), with **slot log-count
  normalisation** (`attention_logits − log(#windows in that slot)`), so a slot with 27 windows does not
  out-vote one with 12. D4 additionally pools slot tokens into depth zones and lets each finding cross-attend
  15 slot×zone keys with a count correction.
- **DINO-20 / A5.** Study-level attention over *slot tokens* (one per series) with per-target queries
  (DINO-20) or per-target queries over *all patch tokens of all series* (A5 `xcodex`).

### 3.3 Training recipes (what is visible)

| Family | Data | Loss | Schedule | Selection |
|---|---|---|---|---|
| Raptor (public trainer `knee-mri-training-the-twelve-finding-model`) | all 4,349 report studies, **LLM soft labels** (parquet not published), gold-58 held out | `BCEWithLogits(pos_weight = clip((1−p)/p, 1, 10))` on soft targets | AdamW bb 3e-5 / head 1e-3, wd 0.02, OneCycle pct 0.15, grad-clip 3, bf16, bs 8, k=12 windows, k_eval 24, 16 ep; light intensity jitter ±10 %; **no flips ("laterality is signal")** | best gold-58 epoch + **uniform weight average of top-3 epochs** (`_swa.pt`) |
| CoAt readers (`train_coatnet_global96_exact.py`, `trainer_h100_epochs07_10.py`) | all 4,349, gold-58 for selection only; label table + per-cell **confidence weights** (`labels_sha256`/`weights_sha256`, source not visible) | "DualSharp" confidence-weighted BCE with a shared confidence-mass denominator per effective batch **+ macro pairwise rank loss** (w 0.05–0.075, positives > 0.6, negatives < 0.4, replayed on detached CoAt features so it reaches only head/spatial params) | AdamW bb 3e-5 / spatial 1e-4–1e-3 / head 1e-3, wd 0.02, warmup 15 %, clip 5, eff. batch 23–24, K12 or K32×2 windows/study/epoch, 24 ep, bf16 | top-3 gold-58 epochs; prob-mean then rank (Global96/D4/repair) or rank-mean (resgated); D4 parent = SWA(15,16) + BN recalibration |
| RadImageNet heads (`rsna-knee-e13-train` cell 31) | frozen encoder features; 3 report teachers + gold override | weighted BCE | AdamW 2e-4, wd 3e-3, 24 ep, GroupKFold(5) by report group | per-fold best weak-val AUC |
| DINO-20, A5, fleet | not in this notebook | – | – | – |

Gold-58 curves [fact, histories]: Global96 climbs 0.705 (ep 1) → 0.927 (ep 16) and plateaus 0.92–0.927
to ep 24; resgated peaks at ep 4 (0.9005) and drifts down to 0.884 by ep 10 (its snapshot was taken at
epoch 10 of 24, and the three best of the first ten were shipped).

### 3.4 Inference, TTA and what "D4" means

- **Windows evaluated per study**: DINO-20: 10 overlapping triplets × 6 slots × 20 members (shared 6-block
  prefix, 20 tails). A5: one 16-ch image per series × 5 folds. Rad: 24–32 slices × 1 encoder, 15 heads
  (3 layouts). Raptor: ≤ 94 windows × 4 views (reverse shares the decode). CoAt: ≤ 94 windows × 10
  checkpoints (3 + 3 + 1 + 3). Order of 1,300 CoAtNet-384 forwards per study in total.
- **TTA**: only `maxspan-v5-reverse` (channel-reversed triplets, 0.10). No pixel shift, no flips, no
  multi-scale. The DINO-20 jitter path exists but is disabled (`plans = [(member, False)]`, cell 15).
- **"D4"** [fact, `executed_CODEX_SLICE_CENTER_DEPTH_5_ABLATIONS_20260909.md`, `coatnet_slice_depth_adapters.py`]:
  arm "A4/D4 — slot × depth cross-attention". Source coordinate `u = 2·(depth − 0.5) ∈ [−1, 1]` per window;
  triangular memberships low = clip(−u), centre = clip(1−|u|), high = clip(u). Parent slot values are pooled
  per zone; `tokens = anchor + tanh(gate)·(pooled − anchor)`; a zone identity vector is added; the frozen
  parent's finding→slot cross-attention runs over 15 keys with `extra_bias` (12×15, capped at ln 2) and a
  `−log(#supported zones)` key-count correction. For slots 3–5 (coronal/axial, "no trusted direction") the
  low/high identities and biases are tied so reversing slice order only permutes keys. Only "pure" triplets
  (all three channels from the same slot) feed the zones. Adapter parameters: 3,255. Gain on gold-58: +0.0014
  over the frozen parent; the family's A1/A2 radial/spline priors were 60/360-parameter alternatives.
- **Ranking**: every family is ranked once over the whole test set (`rank(pct=True)` on the full frame) —
  equivalent to our `rank_scope="all"`. Within the CoAt family they switched from mean-of-ranks to
  rank-of-mean-probabilities in v9 (+0.0015 gold-58 for Global96 [manifest]).

### 3.5 Runtime (measured on the 3-study local run, 2 × T4) [fact, `phase_events.jsonl`]

| Stage | Wall-clock | Notes |
|---|---|---|
| imports + GPU preflight | 7.7 s | |
| DINO-20 | 59 s | shared prefix, 20 tails, both GPUs |
| A5 | 16 s | |
| RadImageNet | 8 s | |
| Raptor 4 views | 30 s | |
| resgated ∥ D4 | 56 s | two child processes, pairs on both GPUs |
| Global96 ∥ Repair-v1 | 66 s | |
| **public pipeline total** | **257 s** | includes ~18 s model loads per child |
| fleet leg (8 models, 54 windows) | 88 s | **29 s/study** on 3 studies, log says "projected 0.02 h" |

Per-study marginal costs read off the child receipts: resgated ≈ 15 s/study/GPU (3 ckpts), repair-v1
≈ 14 s, Global96 ≈ 15–20 s, D4 ≈ 7 s (one pass) — all on 1–2 studies with cold caches, so upper bounds. A
1,300-study hidden set at those rates is **several hours on 2 T4s, not "< 30 min"** [inferred]; Mattia's
own note is "comfortably in less than 9 hrs" and Jiwei's v10 serialises the CoAt readers above 48 studies
specifically because of RAM/GPU pressure. The fleet leg at 29 s/study would need ~10 h alone; its
`_leg_ok` tie-fraction gate falls back to the public output if its budget runs out (cell 32), so on the hidden
set the fleet may or may not actually be in the scored submission [unverified].

---

## 4. Side-by-side vs ours

| Axis | This notebook | Ours (zorse / dorcopsis / wmil / blends) |
|---|---|---|
| Backbones | CoAtNet-RMLP-2 @384 (×14 checkpoints), DINOv2-S ×20, DINOv3-S ×5, RadImageNet ResNet-50 (frozen), + private ConvNeXt-L / EffNetV2-S | DINOv2-**B** fine-tuned (last 9/12), 336 px; TIPSv2 fusion (binturong); frozen DINOv2 tokens for markhor/kouprey |
| Slice input | adjacent-slice triplets (stride 1) over 64–96-slice flat stacks; DINO-20: 12-slice band | triplets from a 24-slice cache, k_eval = 6 per series (TTA k = 10) |
| Series handling | 5 "nominal" slots with same-plane fallback (Raptor/CoAt); 6 slots plane×FS (A5); 6 contrast slots (DINO) | 6 contrast slots; dorcopsis moves to every-series + plane/contrast adapters |
| Laterality | mixed: pixel mirror (DINO-20, A5 non-sag), slice-order reversal of right-knee sagittal (CoAt), **none** (Raptor) | all knees mirrored to left from headers (pixels + 3D frame) |
| Geometry | 1-D depth (normalised slice index) + stride as router conditioning; D4 depth zones | full 3D DICOM geometry; 12 learned 3D anchors + radii per finding (bharal/zorse); ROI crops (kouprey) |
| Per-finding aggregation | per-finding attention over **all windows of the whole study** (Raptor, CoAt router) with slot count normalisation | gated attention over triplets per series, masked mean over slots, anchored label queries (zorse); top-32-mean → max over series (wmil) |
| Spatial pooling | GAP (Raptor); bounded per-finding attention ⊕ GAP (CoAt) | CLS/mean-patch readout; window-MIL scores every patch window |
| Labels | LLM soft probabilities (Raptor), 3 report teachers + confidence weights (CoAt, Rad), gold override | `report_labels_v2` graded soft labels (same pilkwang table as their DINO-20) |
| Loss | BCE (+pos_weight) / confidence-weighted BCE + pairwise macro rank loss | soft BCE; `--rank-lambda` exists in `scripts/train_v2_folds.py` but is not in the production recipe |
| Validation | **no CV**: train on all 4,349, select epochs on gold-58 | frozen 5-fold report-hash CV + OOF on 4,407; gold reported but never arbitrates |
| Checkpointing | top-3 epochs (prob-mean) or SWA of top-k; BN recalibration | val-optimal checkpoint + weight EMA 0.999; full-data epoch soup for ×1 members |
| TTA | channel-reversed triplets (Raptor, 0.10) | k-only (10 ⊕ 6) and 5 % pixel shift for non-anchored members |
| Blending | nested rank blends, per-label CoAt weights 0.6–1.0, rank-of-mean-prob inside families | rank-mean across systems, weights from OOF, `rank_scope=all`; member must have a measured solo LB offset |
| Compute | 2 × T4 used in parallel; frozen-prefix sharing; child processes per reader | single device in `kaggle_v2.predict_systems`; cost model members × triplets × 0.059 h |
| Public LB | 0.943 (parent v34) [unverified for this copy] | **0.947** (ZORSE-TRI / ZORSE-BLEND), zorse ×5 solo 0.943 |

---

## 5. Transferable ideas, ranked by expected value / cost

Each item: what, mechanism, which of our systems, where in our code, cheapest honest test (fold 0 on the
frozen report-hash split, control named), risks and runtime cost in units (1 unit = one member forwarding one
triplet ≈ 0.059 h / 1,300 studies on one T4).

### 5.1 Use both T4s in the submission notebook — engineering, very high value, zero accuracy risk
- **What.** `machine_shape: NvidiaTeslaT4` is the T4×2 accelerator; this notebook asserts
  `torch.cuda.device_count() == 2` and splits DINO members, A5 micro-batches, Rad encoder replicas and CoAt
  study shards across `cuda:0`/`cuda:1` (cells 2, 15, 22, 25, 27).
- **Why for us.** Our 9 h cap and the efficiency formula (+0.001 AUC ≈ 72 s) both price wall-clock. If our
  notebooks drive one GPU, every blend we ship is ~2× slower than it needs to be; ZORSE-TRI (90 units,
  ~5.3 h) would fit in ~2.7 h and the 160-unit TTA blend that timed out (56341143) would have fit.
- **Where.** `src/dualstage/kaggle_v2.py::predict_systems(dev, want, …)` takes one device; the natural
  split is **by member** (each ×5 system's folds alternate devices, as `_run_shared_dino_group` does with
  `plans[index::len(DEVS)]`) with one DICOM cache shared in host RAM, or by study chunk.
- **Test.** No GPU here: read `nvidia-smi` in the next Kaggle interactive session to confirm two devices,
  then time one ×5 member set on 1 vs 2 devices on the 3 local studies. Verify per-member outputs are
  bit-identical to the single-device path before any submission.
- **Risks.** Host RAM (Kaggle gives ~29 GB; this notebook caps caches and serialises CoAt readers above 48
  studies for that reason); two processes decoding DICOMs compete for CPU. Measure, do not assume 2×.

### 5.2 Share the frozen encoder prefix across fold members — engineering, high value
- **What.** All 20 DINO members have the same frozen first 6 blocks; the notebook hashes that prefix
  (`SHARED_DINO_PREFIX_SHA256`), runs it once per batch and applies 20 tails (`_shared_dino_prefix` /
  `_shared_dino_tail`, cell 15), with a parity check against the full forward (`_check_shared_dino_path`,
  atol 2e-5).
- **Why for us.** zorse/dorcopsis fine-tune the last 9 of 12 blocks → blocks 0–2 (+ patch embed) are the
  pretrained weights in all 5 folds; wmil/phascogale fine-tune the last 6 → blocks 0–5 shared. For a ×5 system
  that saves 25 % (zorse) or 50 % (wmil) of encoder FLOPs; for ZORSE-TRI roughly 35 % overall. With 5.1 this
  compounds.
- **Where.** `src/dualstage/infer_v2.py::predict_member` loads and runs one member at a time; a
  `predict_members_shared(models, …)` that runs `backbone.embeddings` + `encoder.layer[:k]` once and the
  tails per member. Check with a fingerprint that the shared prefix is identical across the 5 checkpoints
  (dorcopsis' factor-LoRA adapters may live in all blocks — verify in `src/dualstage/lora.py` before assuming;
  if adapters touch blocks 0–2 the shared part is only the frozen matmuls, not the adapter term).
- **Test.** CPU parity test on 2 studies (max |Δlogit| < 1e-4 fp32), then timing on Kaggle.
- **Risk.** Weight EMA members: the EMA of a frozen block is the frozen block, fine; but confirm EMA did not
  track the whole state dict with any drift.

### 5.3 Gold-58 as a second proxy, measured from our existing OOF — analysis, high value, no GPU
- **What.** Every CoAtNet package in this blend was selected on the 58 image-read studies, and their
  gold-58 numbers track the LB far more tightly than report labels do: Raptor single 0.917 gold → 0.924 public
  (+0.007) [fact], versus our zorse 0.877 OOF → 0.943 LB (+0.066).
- **Why for us.** CLAUDE.md already notes the LB scores radiologist reads while our CV scores LLM reads.
  We have ~25 scored submissions with OOF on disk; computing macro AUC restricted to the 58 gold UIDs from
  each run's `oof.csv` is free, and our OOF estimate on gold is *honest* (held-out by construction) whereas
  theirs is selection-biased. If gold-58 OOF correlates with LB better than full OOF across our 7 measured
  families, it becomes the tie-breaker for cross-family decisions — the exact gap the offset rule papers over.
- **Where.** `scripts/` has the OOF loaders used for `LEADERBOARD.md`; add a `--gold-only` AUC column;
  gold UIDs = `train.csv` rows with all 12 labels present.
- **Caveats (say them loudly).** n = 58, several labels have < 6 positives; expect ±0.02 noise per run, so
  this ranks *families*, not variants. The per-fold spread we measured (0.699–0.961 on 11–20 studies) is why
  it "never arbitrates" today; pooling all 58 from the OOF is the fix, a per-fold number is not.
- **Cost.** Zero.

### 5.4 Per-finding window attention over a global cross-series bag + dense evaluation — modelling, medium-high value
- **What.** Raptor: every window in the study (all series, all positions) is one instance; a 12-way
  attention head gives each finding its own distribution over instances (`RaptorClassifier.head`, cell 27).
  CoAt readers add slot/depth conditioning and `−log(count per slot)` so dense slots do not dominate. At
  inference all 94 windows are scored (training samples 12–32).
- **Why for us.** Our zorse pools triplets *within a series* with one gated attention shared by all 12
  findings, then combines slots by a masked mean / anchored queries; wmil uses a fixed statistic (top-32 mean
  → max over series). Dread's note: per-finding attention "matters more than anything else" (his
  single model, no ensemble, 0.924). Our own attention-inspect showed the shared pool collapses to "take the
  last triplet" on two slots; a per-finding router cannot be forced into one habit. Dense evaluation is the
  same mechanism as our measured k-only TTA (k 6 → 10 gave +0.002 LB).
- **Where.** `src/dualstage/window_mil.py::WindowHead` + `pool_over_series` for wmil (replace the
  statistic with a learned per-label softmax over all windows of all series, with a slot log-count term);
  `src/dualstage/v2model.py::TripletAttentionPool` for zorse (make `att` output 12 logits, pool per label,
  keep the anchored-query path on top). Dense eval: `v2data.triplet_centres(n_distinct, k, …)` with
  `k = n_distinct − 2` and stride 1 in `infer_v2.predict_member` (eval-only, no retrain).
- **Tests.** (a) Eval-only first: zorse fold 0 `best.pt` with k_eval = 22 vs 6 vs the measured 10 —
  control `zorse` fold 0 = 0.8778. (b) Then the per-label router on `wmil-mlp-cv5` fold 0 (0.8649) and on
  zorse fold 0, same seed, same epochs; promote at ≥ +0.004 per the screen ladder.
- **Risks / cost.** Dense eval multiplies units: k 6 → 22 is 3.7× (zorse ×5 1.8 h → 6.6 h single-GPU;
  with 5.1+5.2 ≈ 2.5 h). A per-label router adds a second attention map to inspect (`attention-inspect`
  must be re-run; a 12-way softmax over ~130 windows can collapse — CoAt bounds its logits at ±2 for that
  reason; copy the cap).

### 5.5 Channel-reversed-triplet TTA — inference-only, low cost, small expected gain
- **What.** `outputs[2] = model(windows.flip(1))` (cell 27): the same triplet with slices in order
  (c+1, c, c−1); weight 0.10 inside Raptor's probability blend (Jiwei v3 moved it from 0.15 to 0.10).
- **Why for us.** It is a slice-order symmetry the encoder has arguably seen only one way (the patch embed
  takes the three slices as RGB), it does not mirror pixels, so **laterality is untouched**, and for our
  sagittal series — whose slice *order* encodes medial↔lateral after `normalise_laterality` — a 3-slice
  local reversal does not change which slices are in the window, only their channel assignment. Same
  variance-reduction mechanism as our k-only TTA, which transferred ~70 %.
- **Where.** `src/dualstage/infer_v2.py`: add a transform `lambda x: x.flip(dim=channel)` to the view list
  next to `shift_uint8`; anchored arms can take it (no pixel geometry changes), unlike the shift view.
- **Test.** Eval-only on zorse fold 0 and wmil fold 0 checkpoints: views [(6, none), (6, rev)] vs
  [(6, none)] and vs the measured [(10, none), (6, shift)]; 5 folds only if fold 0 ≥ +0.002 (it is a TTA, so
  the bar is the TTA bar, not +0.004).
- **Cost.** One extra view = +1× units (zorse ×5: 30 → 60). Only worth shipping if it beats the k = 10 view
  at equal cost or stacks with it.

### 5.6 Per-label window-pooling statistic chosen a priori — inference-only
- **What.** The DINO-20 stage pools its 10 windows per slot differently per finding:
  `max` for Fracture, Contusion, Medial/Lateral Meniscus, Baker's; `top2` for ACL, MCL; `mean` for the
  rest (`PUBLIC_FRONTIER_TARGET_POOL`, cell 15). The disabled `legacy_fold_soft_window_pool` is a softmax-β
  version of the same idea.
- **Why for us.** wmil's `--series-pool max|lse|top2` and top-k are *global*; focal findings (fracture,
  contusion, meniscal tears) plausibly want max-like pooling, diffuse ones (OA, effusion, synovitis) want
  mean-like. We have the per-window scores on disk for wmil OOF, so this is a CPU re-pool.
- **Where.** `src/dualstage/window_mil.py::pool_over_series(kind=…)` → per-label `kind`; the OOF window
  dumps if they were saved, else a fold-0 eval with `--window-topk-eval`.
- **Test / risk.** Decide the focal/diffuse split from anatomy **before** looking at the numbers (12 free
  choices on 881 studies is exactly the in-sample tuning pjmathematician's own comment in cell 32 warns
  claimed +0.0026 from noise). Report per-label deltas on all 5 folds. Expected gain small (≤ 0.003).

### 5.7 Pairwise macro rank loss alongside BCE — training, medium cost, uncertain
- **What.** CoAt trainers add `rank_w · pairwise-rank-loss` over the effective batch, pairs = (target > 0.6,
  target < 0.4) per finding, with the rank term replayed on detached features so only the head/spatial
  parameters get its gradient.
- **Why for us.** The metric is AUC; soft BCE on graded labels makes AUC blind to recalibration (our
  `labels-are-graded` memory). We already have `--rank-lambda/--rank-bank` flags in
  `scripts/train_v2_folds.py` (lines 1424–1435) — if that arm was never run to 5 folds it is a cheap
  completion; if it was and lost, this is a null, note it.
- **Test.** zorse fold 0 with `--rank-lambda 0.075` and thresholds 0.6/0.4, head-only gradient, vs zorse
  fold 0; nn-forensics loss-scale audit first (their rank term is ~0.26 vs BCE 0.53 at w 0.075).

### 5.8 Checkpoint policy: top-3 prob-mean vs our EMA — low priority
- We already ship EMA 0.999 and epoch soups; their measured delta between rank-of-prob-mean and
  mean-of-ranks within a family was +0.0015 on 58 studies (noise). Nothing to adopt beyond: when we average
  folds we already rank first (`rank_scope=all`), which matches their fold handling.

### 5.9 New blend members — only under our offset rule
- **CoAtNet-RMLP-2 @384 fine-tune on our cache** (the family that carries their score) is the obvious new
  member *family*; its local→LB offset would have to be measured solo before any blend weight (the rule that
  cost us 0.034 on antechblend). Dread's public trainer is a complete recipe (BCE + pos_weight, soft labels,
  k = 12, 16 ep, top-3 SWA) and his single model reached 0.924 with no ensembling; on our 5-fold split it is
  a ~3 h/fold job at 384 px on a 24 GB card. Diversity blends are 0/6 here, so the honest expectation is
  "measure the offset, then variance-reduce within whichever family is stronger", not "blend because it is
  different".
- **Frozen RadImageNet ResNet-50 + light head** is cheap (seconds per study) and their gold-58 nested gain
  was real-looking (0.840 → 0.862–0.873), but see §6 on licence, and it is a frozen-feature probe — our frozen
  DINOv2 probes sat at 0.80 OOF.

---

## 6. Things NOT to copy, and why

1. **D4 itself.** A 1-D depth prior on a frozen parent, +0.0014 on 58 studies. Our anchored queries already
   use full 3D positions with learned per-finding anchors/radii (bharal → +0.0157 CV over its control, 5/5);
   the D4 "zones" are a strictly weaker version of what we have.
2. **Gold-58 as the *only* validation / selection set.** Their top-3 epochs, SWA members and even the
   Rad α were chosen on it, so every gold number in §2 is optimistic and their family has no honest OOF. Use
   gold as a *reported* second proxy from our OOF (5.3), never as the selector.
3. **RadImageNet ResNet-50 weights** are released CC-BY-NC-SA-4.0 (stated in antoinegg1's READMEs). Check the
   competition's external-data/pretrained-model rules before any use; the fleet of public notebooks using it
   is not evidence it is allowed for prize eligibility.
4. **The protocol-feature calibrator** (cell 25): ridge on ranks plus *counts of series per plane / FS / fluid
   flags per study*. Those are site/protocol fingerprints; CLAUDE.md flags exactly this as a leakage trap, and
   prevalence is "not guaranteed equal" across public/private. It was fitted upstream on an unknown set.
5. **Cross-plane boundary triplets** (Global96/D4 keep windows whose three channels come from two different
   series, tagged by A/B/C slot ids). Byte-level diversity, anatomically meaningless; our 24-slice per-series
   cache does not even allow it.
6. **Per-label outer blend weights** (0.60 default, LM 1.00, MM 0.80, …) and the three nested Rad α's. No
   provenance; pjmathematician's own cell-32 comment explains why 12 weights on < 1,000 studies is noise.
7. **The private "fleet" leg and the "<30 min" claim.** Unverifiable; the leg's budget/tie-fraction fallback
   means the scored output of this exact notebook may be the public pipeline alone.
8. **Hash-pinned, dual-process, cv2/timm-wheel-pinned runtime.** Fragile for us (it refuses to run on
   anything but exactly 2 T4s); our fail-closed fingerprinting already covers the real risk.
9. **Report text at inference**: none used anywhere in this notebook [fact] — nothing to flag there.

---

## 7. Open questions / what could not be verified

- **This notebook's own public score and version history** (web blocked). The header says 0.943 (the
  parent's); cell 30's comment says the fallback is "the public 0.941"; the log shows the fleet leg blended in
  at 0.45 on the local 3 studies. Whether the scored hidden run included the fleet, and what it scored, is
  unknown. `kaggle kernels list` only reports 241 votes and a last run of 2026-09-28.
- **The fleet leg** (8 of 51 private weights; `infer_kernel.py` unseen): architectures and 5-slot/T=96 layout
  are visible only in its log lines.
- **Raptor v5/v8/v10 training specifics** (which k, epochs, label parquet): only the public trainer's
  defaults and the inference-side layouts are known; the soft-label parquet was never published.
- **The CoAt label table and confidence weights** (`labels_sha256 3b360a6a…`, `weights_sha256 cc1f5012…`):
  source not in any mounted dataset; the E13 kernel's `_grade()` (score, confidence) construction from three
  report teachers is the likely template [inferred].
- **A5 training recipe** (DINOv3-S with a 16-channel patch embed, cross-series label queries): weights only;
  how the 16-channel stem was initialised is not visible.
- **Repair-v1 architecture**: only its manifest fields (e18, top-3 of 12/7/11, prob-mean 0.9104) were read.
- **Hidden-set wall-clock and private LB** for any of the parents.
- **Whether Kaggle's `NvidiaTeslaT4` shape always provides two devices** for our pushes (this notebook hard-fails
  if not; our notebooks have never checked `device_count()`).

### Scratch artefacts (outside the repo)
`/tmp/claude-1000/-home-babi-projects-rsna-knee-abnormality-2026/1268fafd-aefe-446b-9f95-5370391501c9/scratchpad/d4blend/`
— `rsna-knee-d4-blend.ipynb`, `d4blend_cells.txt` (flattened), `output/` (run receipts, logs, per-stage
prediction npz for the 3 local studies), `ds/` (manifests, inference/training sources, D4 adapter code),
`up2/`, `up3/` (parent and training kernels). No weight files were downloaded.
