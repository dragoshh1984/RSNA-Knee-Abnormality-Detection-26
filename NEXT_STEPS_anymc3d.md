# NEXT_STEPS_anymc3d — "Revisiting 2D Foundation Models for Scalable 3D Medical Image Classification" (AnyMC3D)

Paper: arXiv 2512.12887 v3 (Liu et al., Siemens Healthineers; CVPR 2026). Read 2026-10-04 from the PDF.
Status: **plan only — nothing trained, no code edited.** GPU was busy with the user's runs.

---

## 00. Component audit — what `ratel` / `zorro` / `yapok` REUSE from our recipe vs the paper (2026-10-04, third pass)

The user asked whether things we reuse should instead be reimplemented to match the paper. They should: the three
queued arms change ONE paper component each, on top of `zorse`'s whole pipeline. That makes them **ablations of our
recipe, not AnyMC3D.** Line by line (paper references are to arXiv 2512.12887 v3):

| component | paper | ours, inherited by ratel / zorro / yapok | verdict |
|---|---|---|---|
| slices seen | **every slice** of the volume, resized to a fixed depth (App. A2, B1; shoulder MRI 28) | 4 train / 6 eval **triplets** from the **middle 60 %** of each stack (`SLICE_BAND` 0.2–0.8) | **reimplement** |
| slice input | one slice ×3 channels, ImageNet norm (A2) | 3 adjacent slices as RGB | reimplement (paper: "comparable") |
| intensity norm | per-volume **z-score** for MRI (B1) | uint8 window from the cache, no z-score | reimplement |
| encoder | **frozen** + LoRA r8/α16 on patch-embed + qkv + attn-proj (A1) | ratel: same minus patch-embed; zorro: 9 blocks full FT | reimplement (add patch-embed) |
| per-view adaptation | **view-specific LoRA + query** per view (Sec. 3.3, Fig. 2b) | one shared encoder, slot embedding | **reimplement** |
| slice embedding | last block **class token** (Eq. 4) | CLS through gated attention pool (Ilse) + metadata MLP | reimplement |
| slice fusion | `softmax(Hq/√d)ᵀH`, **no projections** (Eq. 5) | gated attention pooling with learned projections | reimplement |
| view fusion | same pooling with a **task query** (Alg. 1) | masked mean over slots + anchored per-finding queries (12 tokens, 3D anchors, distance bias) | reimplement (anchors are ours, not the paper's) |
| head | **one linear layer**, sigmoid (A1) | CLS head + query logits added (α) | reimplement |
| loss | **focal** γ2 α0.25 (A3) | weighted BCE on soft labels | reimplement (keep the label weights) |
| optimiser | LoRA lr 1e-4 / wd 1e-5; query+head lr 1e-3 / wd 1e-4; **batch 2**; no schedule stated (A3) | onecycle 60 ep, batch 4, wd 0.02 | reimplement |
| EMA / metadata / slot dropout | **none** | EMA 0.999, metadata MLP, slot dropout 0.2 | drop |
| augmentation | nnU-Net 3D list **incl. flips**, applied per volume (A3) | ±8° rot, 0–8 % zoom-in, per IMAGE (each triplet its own jitter), no flips | reimplement per volume; flips per anatomical axis with medial/lateral label swap |
| schedule | 100 epochs, best-val checkpoint (A3) | 60 ep, patience 10 | 100 ep, patience 10 |
| eval contract (folds, labels, metric, cohorts) | — | frozen report-hash folds, published labels, macro AUC | **keep** (comparability) |
| pixels (DICOM decode, 130 mm knee crop, laterality) | crops the organ region for its CT tasks (B2) | `cache/lift3d_slices_336`: every slice, knee crop | keep (same practice; whole stack, not the band) |

**New arms (faithful reimplementation; `src/dualstage/anymc3d.py` + `scripts/train_anymc3d_folds.py`):**
- `viscacha`: AnyMC3D as specified, **ViT-S** (the paper's recommended starting size, Table 7 / App. F2): the cheap
  faithful falsifier.
- `falanouc`: AnyMC3D as specified, **ViT-B** (Table 7 row; same backbone as `zorse`, so the comparison isolates
  the recipe).
Both: depth 28, batch 2, 100 epochs / patience 10, constant lr, bf16 autocast. They run BEFORE `ratel`/`zorro`/
`yapok`, which stay queued as single-component ablations of our recipe (useful to locate WHICH part matters).
Deviations kept on purpose: 12 findings in one model (the paper's multi-label mode), label weights in the loss, 336 px
(ViT/14), in-plane spatial augmentation (nnU-Net's own rule at this anisotropy), ViT-S/B instead of ViT-L.

## 000. Status 2026-10-05 10:40
- `viscacha` void (gradient bug, fixed). `springhare` = faithful ViT-S: best 0.8187 @ep21, underfits (train ~0.89), and its slice attention is near-uniform (entropy 0.983).
- Queue v5: springhare → kaluta-f1..f4 (user-promoted jitter ±3, 5 folds) → falanouc (faithful ViT-B) → **degu** (per-finding queries + temperature + LoRA r32 attn+MLP) → **tuco-tuco** (same pipeline, partial fine-tuning: LoRA-vs-FT control) → ratel → zorro → yapok.

## 0. Second reading (2026-10-04, main session, after the user asked whether the first pass mapped real differences away)

I re-read the full paper (all 19 pages, including the appendix) and checked our side in the code
(`scripts/train_v2_folds.py`, `src/rsna_baseline/config.py`, `models/zorse-f0/config.json`,
`docs/NEXT_STEPS_augmentation.md`). **The first pass was right that the skeleton matches ours (2D FM per slice → query
pooling → view fusion) and wrong to call the recipe "the same".** The skeleton is the part that matters least: the
paper's own ablation (Table 6) shows the pooling choice moves AUC by only 0.004. What produced its numbers is a
training **package**, and on four counts that package differs from ours:

| # | paper (App. A1–A3, B1) | ours (`zorse`) | tested here? |
|---|---|---|---|
| 1 | **Backbone completely frozen**; only LoRA r=8 on patch-embed + qkv + attn-proj (~1.2 M trainable on ViT-L) | last **9 of 12 blocks fully trainable** (~60 M), lr 8e-6 | **no** (LoRA code exists, never run) |
| 2 | **Strong 3D nnU-Net augmentation** on every method: flips on all 3 axes (p 0.5 each), rotation **±30°**/axis (p 0.2), zoom **0.7–1.4×** (p 0.2), translation ±10 vox, Gaussian noise (p 0.25), blur σ 0.5–1 (p 0.2), brightness ×0.75–1.25, contrast, **low-resolution simulation** (zoom 0.5–1, p 0.2), gamma 0.7–1.5 with/without inversion | rotation **±8°**, zoom-in only **0–8 %**, shift ±5 %, intensity ×0.9–1.1; **no flips, no noise/blur/gamma/low-res, intensity aug off** (`intensity_p 0`) | **partly, weakly**: `aug-affine-strong` (rot 20°, scale 0.15) SAME on 2 folds of wmil; `aug-intensity05` SAME on fold 0, fold 2 unfinished; the screen was paused 2026-09-12 and never run on the anchored-query (`zorse`) recipe. The paper-strength package has never run here |
| 3 | **Long schedule made possible by 1+2**: 100 epochs, batch 2, best-val checkpoint | onecycle 60 ep, peak ~ep15, then memorises (train 0.93 → 0.97) | no |
| 4 | **Encoder adaptation is per task and per view**: T1–T10 are separate models (their MRI tasks: one finding per model), and multi-view uses view-specific LoRA + query | one encoder adaptation shared by 12 findings and all 6 slots (slot embedding only) | no |
| 5 | backbone **ViT-L** in all headline numbers; Table 7: ViT-L beats ViT-S by +0.008…+0.029 | ViT-B. Our ViT-L test (`wmil3d-dinoL`, 0.8599 f0) was **full fine-tuning**, i.e. the combination that overfits (train 0.9658), not LoRA | ViT-L+LoRA: no |
| 6 | every slice over the **whole volume**, resampled by median spacing (320×320×28 for shoulder MRI), one slice ×3 channels (2.5D triplets "comparable") | 4 train / 6 eval triplets from the **middle 60 %** of each stack (`SLICE_BAND` 0.2–0.8), 336 px crop | partly: band widening was −0.0134 in the OLD baseline family only; k_eval 10 TTA gave +0.004 LB here |

**Why 1–3 are the ones that count most for us:** our single measured failure mode is memorisation. Train AUC runs
0.93–0.97 while val peaks at ~0.878 around epoch 15 on every recipe, and tonight's slice-jitter runs show that even a
weak input perturbation changes the curve shape. The paper attacks exactly this with three coupled choices: a frozen
backbone (low capacity to memorise), much stronger augmentation, and a schedule long enough to use both. Our
experiments have changed **one** of these at a time **on a model with 60 M trainable parameters**, where a single
regulariser gets swamped. The package has never been tested.

**Honest limits of the evidence.**
- The paper never isolates LoRA vs full fine-tuning on a 2D FM. MST (full-FT DINOv2) uses **ViT-S**, so its −0.025 average
  gap is confounded with backbone size (Table 7). Its one like-for-like LoRA-vs-full test is on 3D FMs, where full FT won (Table 4).
- The augmentation was applied to **all** methods, so the paper does not show it is what makes AnyMC3D win. It shows it is
  part of the recipe that produced every number in Table 2.
- Its MRI tasks have ~11k subjects per task, with labels of unstated provenance (private). We have 4.4k studies and
  report-derived labels. T11/T12 are LLM/report-derived like ours, and there it beat CT-CLIP and DeepCNTD.
- Per-finding adapters (row 4) multiply inference cost: each adapter set needs its own encoder pass. 12 findings would
  cost ~12× on T4, so only **grouped** adapters (e.g. 3–4 anatomical groups) fit the 9 h cap.

**Revised arm order (supersedes §5's order; arms there keep their names):**
1. `ratel`: the paper's LoRA on the frozen backbone, `zorse` recipe otherwise (as in §5). Cost ~2–2.5 h fold 0.
2. **`zorro`: the paper's augmentation package on the unchanged `zorse` recipe.** Implement the missing pieces in 2D
   per series: flips (in-plane; through-plane = reverse slice order; laterality is already normalised, so mirror only
   with the medial/lateral label swap, or not at all), rotation ±30°, zoom 0.7–1.4, noise, blur, gamma ± inversion,
   low-res simulation. Apply with the paper's probabilities. ~1 day of code, ~2 h fold 0. This tests row 2 alone.
3. **`yapok`: the full package** = `ratel` + `zorro` + 100 epochs (patience ≥ 20). The arm the paper actually
   describes, and the one most likely to differ from everything run here. ~5–6 h fold 0.
4. `culpeo`: `yapok` on DINOv2-**L** (LoRA, not full FT). Only if `yapok` ≥ `zorse`. T4 ~3.3 s/study/member.
5. `olingo` (per-slot LoRA, §5) and **`bandicoot`: per-anatomical-group LoRA** (e.g. menisci / ligaments /
   cartilage+bone / effusion+other). Each group's adapter shares the frozen backbone and runs its own forward. Inference
   cost ×(number of groups), so it must be costed against the 9 h cap before training.
Pass bar unchanged: fold 0 ≥ 0.8828, then fold 3, then 5 folds, then a solo submission before any blend weight.

**Status 2026-10-04 ~22:45: `ratel`, `zorro`, `yapok` QUEUED** (`outputs/kouprey/queue_anymc3d.sh`, after the slice-jitter and plateau-averaging queues; ETA ratel ~08:30, zorro ~10:30, yapok ~17:00 on 2026-10-05). Code and checks: EXPERIMENTS.md, same date. `culpeo`, `olingo`, `bandicoot` not queued: `culpeo` waits on `yapok` and needs a memory check for ViT-L; the other two need new code.

---

## 1. TL;DR

**Plain.** The paper takes a frozen 2D foundation model (DINOv2/v3 or a medical ViT), bolts small LoRA
adapters onto it, encodes every slice of a volume, pools the slice embeddings with one learned query, and
late-fuses multiple MRI views with a second learned query. It reports that this beats every 3D network and
every medical 3D foundation model it tried, with ~1M trainable parameters per task. That is, almost line for
line, the architecture family this project already runs (fine-tuned DINOv2-B on slices, attention pooling,
multi-series fusion, LB 0.947). So the paper is mostly **confirmation that we are in the right family** — it
does not hand us a new system. What it does hand us is **one recipe component we built but never measured:
LoRA adaptation instead of unfreezing the last 6–9 blocks** — with a published learning rate for it — and
**two variants of that component we have never had: per-view (per-slot) adapters, and a LoRA-trained ViT-L.**

Could it beat what we have? Honestly uncertain. The paper never compares LoRA against full fine-tuning on
the *same* 2D backbone (its only such comparison is on 3D FMs, where full fine-tuning won — App. C). Our
own data says capacity is not the lever (unfreezing 9 vs 6 blocks: +0.0008 / +0.0004, `zorse` / `quagga`)
but regularisation of the adaptation might be (train 0.93 vs val 0.878; weight EMA transferred +0.002 LB).
LoRA is exactly a regulariser on the adaptation. It is the cheapest unmeasured arm in the repo: the code is
in `src/dualstage/lora.py`, the flags are in `scripts/train_v2_folds.py`, and no `models/*/config.json` has
`lora_r > 0`.

**Precise.** AnyMC3D = frozen 2D FM + LoRA (r=8, α=16) on patch-embed, q/k/v and attention out-proj in
every block + per-slice CLS token + query-based attention pooling over slices (Eq. 5) + per-view adapters and
queries with a second attention-pool over view embeddings (Fig. 2b) + linear head, focal loss (γ=2, α=0.25),
lr 1e-4 (LoRA) / 1e-3 (query+head), batch 2, 100 epochs, val-AUC checkpointing, nnU-Net-style 3D
augmentation (App. A3). Average AUROC over 10 tasks 0.894 for both AnyMC3D(MII) and AnyMC3D(DINOv3 ViT-L)
vs 0.869 for MST (fully fine-tuned DINOv2 slice transformer, 23.05M trainable) and 0.833 for the best 3D
net (DenseNet) — Table 2. On the three *multi-view shoulder-MRI* tasks (the closest analogue to ours):
AnyMC3D(DINOv3) 0.856 / 0.892 / 0.793 vs MST 0.852 / 0.859 / 0.778 (T8/T9/T10). Backbone size matters
(Table 7: ViT-L − ViT-S = +0.008 / +0.029 / +0.022 on T3/T5/T7), DINO version does not (Table 8). Query
pooling beats mean pooling by 0.004 on T5 (Table 6: 0.962 vs 0.958) — within what we would call noise.

Proposed arms, cheapest falsifier first: `ratel` (paper-recipe LoRA on `zorse`, ~2–2.5 GPU-h fold 0) →
`sengi` (LoRA lr/rank sweep, only if `ratel` is within noise) → `olingo` (per-slot LoRA banks, new code) →
`culpeo` (DINOv2-L + LoRA) → optional `moonrat` (focal loss). Pass bar for every arm: fold-0 macro AUC
**≥ 0.8828** vs `zorse` 0.8778 (seed noise ~0.002), then fold 3, then 5 folds.

---

## 2. Paper summary

### Method (Sec. 3.2–3.3, App. A)
- **Backbone frozen; LoRA adapters** on (1) the patch-embedding layer, (2) q, k, v projections, (3) the
  attention output projection — in every block. r = 8, α = 16 (plain α/r scaling, B zero-init). Not on the
  MLP (fc1/fc2). App. A1: "We apply LoRA adapters to three components: (1) the patch embedding layer, (2)
  query, key, and value projection layers in self-attention, and (3) the output projection layer in
  self-attention."
- **Slice encoding**: each slice replicated to 3 channels, ImageNet-normalised, encoded independently; slice
  embedding = CLS token of the last block (Eq. 3). App. A2: "We also explored stacking three consecutive
  slices as a 2.5D input but found it performed comparably to single-slice replication."
- **Slice fusion**: single learned task query qₜ (trunc-normal σ=0.02), softmax(H qₜ / √d), weighted sum
  (Eq. 5). Permutation-invariant by design; they argue sequence models are "overly prescriptive and
  sensitive to acquisition variability".
- **Multi-view**: "encode each view separately with view-specific LoRA adapters and queries, then aggregate
  the resulting view embeddings … stacked and fused with task query qₜ by attention pooling" (Sec. 3.3,
  Fig. 2b, Alg. 1).
- **Head**: one linear layer; sigmoid for multi-label.
- **Optional pixel-level supervision**: patch tokens reshaped to a pseudo-3D volume, nnU-Net-style 3D
  decoder, Dice+CE, λ_seg-weighted (Eq. 6–8, App. A4). Needs masks. +0.011 AUC on PDAC (0.962 → 0.973).
- **Heatmaps**: class-to-patch attention of the last block, weighted by the task-query slice weights.

### Training recipe (App. A3 — quoted)
"we employ focal loss … γ … to 2 and α … to 0.25. The batch size is 2 for all tasks except T10 … We use a
learning rate of 1e-4 with weight decay of 1e-5 for LoRA layers, and a learning rate of 1e-3 with weight
decay of 1e-4 for the task query and classification head. The maximum number of training epochs is set to
100, and we select the best checkpoint based on validation AUC." Augmentation adapted from nnU-Net, applied
in 3D: flips (p=0.5/axis), rotation ±30° (p=0.2), zoom 0.7–1.4× (p=0.2), translation ±10 vox (p=0.2),
Gaussian noise (p=0.25), blur σ 0.5–1.0 (p=0.2), brightness 0.75–1.25× (p=0.15), contrast (p=0.15),
low-res simulation (p=0.2), gamma 0.7–1.5 (p=0.2–0.3). Optimizer not named. **Compute not stated anywhere
in the paper** (no GPU type, hours, or memory).

### Data (Table 1, Table 3, App. B)
12 tasks: RSNA abdominal trauma CT ×4 (public), PANORAMA PDAC CT (public), two private lung-nodule CT sets,
**three private shoulder-MRI sets (T8 biceps tear, T9 bursa fluid, T10 labrum tear; 10,978–12,191 subjects;
2–3 fat-sat views each; resized to 320×320×28; z-score / percentile-clip normalisation)**, CT-RATE (public,
50,188 vols, 18 report-derived labels), private head CT (29,476 studies, 75 LLM-extracted labels verified by
radiologists). MRI preprocessing: "z-score normalization to T8 and T10 … percentile clipping (0.5th to
99.5th) followed by rescaling to [0, 1] for T9."

### Key numbers
| source | result |
|---|---|
| Table 2, 10-task avg AUROC | 3D ResNet 0.809 · 3D DenseNet 0.833 · M3T 0.805 · **MST (DINOv2 full FT, 23.05M) 0.869** · RSNA-Kaggle 2023 winner recipe 0.810 · MedicalNet 0.783 · VoCo 0.793 · frozen MII + their pooling 0.785 · frozen MedGemma 0.690 · **AnyMC3D(MII) 0.894 (1.32M)** · **AnyMC3D(DINOv3-L) 0.894 (1.20M)** |
| Table 2, shoulder MRI T8/T9/T10 | MST 0.852/0.859/0.778 · AnyMC3D(MII) 0.865/0.889/0.795 · AnyMC3D(DINOv3) 0.856/0.892/0.793 |
| Table 6 (slice fusion, T5) | avg 0.958 · max 0.946 · median 0.944 · LSTM 0.903 (5.5M) · Transformer 0.950 (7.0M) · **query 0.962 (0.001M)** |
| Table 7 (DINOv3 size; T3/T5/T7) | ViT-S 0.980/0.933/0.881 · ViT-B 0.975/0.943/0.902 · ViT-L 0.988/0.962/0.903 |
| Table 8 (DINOv2 vs v3, T1–T4) | 0.956/0.914/0.988/0.957 vs 0.954/0.922/0.984/0.953 — "negligible differences" |
| Fig. 6a (adaptation, T5) | frozen MII ~0.72 → adapted 0.89 (as summarised in Sec. 4.2 D1: MII 0.785 → 0.894 avg; MedGemma 0.690 → 0.866) |
| Fig. 6b (data regime, T3) | 20 % data (39 positives): AnyMC3D 0.924 vs DenseNet 0.741 |
| App. D (VLM3D challenge, CT-RATE) | 1st of 118 with **DINOv2 ViT-B**, ~0.5M trainable, mean AUC 0.884; final = **10 plugins (LoRA + query + head) sharing one frozen backbone**, trained on different splits, calibrated logits averaged; Platt scaling for F1/CRG only ("All calibration strategies preserve AUC at 0.888") |
| App. C (3D FMs) | full FT > LoRA > linear probe for MedicalNet/VoCo — i.e. the paper's *only* LoRA-vs-full comparison goes to full fine-tuning |

### Ablations that matter for us
- Query pooling vs mean: +0.004 (Table 6). Our own `v2base-flatpool` (gated attention → mean) was
  +0.0011 ± 0.0047 — consistent: pooling choice is a noise-level lever.
- Sequential slice models hurt or do nothing (Table 6). Matches our `wmil3d-depth-gru` / zsmooth nulls.
- Backbone size: L > B by 0.013–0.019 on two of three tasks (Table 7).
- DINOv3 ≈ DINOv2 after adaptation (Table 8). Note our *full-fine-tune* DINOv3-B was −0.021 vs DINOv2-B on
  4/4 folds (`NEXT_STEPS_dinov3_lora.md`) — the paper's parity holds under **LoRA**, not under our recipe.
  That is itself weak evidence that the adaptation method, not the backbone, drove our DINOv3 loss.
- 2.5D triplets vs single slice: "performed comparably" (App. A2). We use triplets; no reason to change.

### Code / weights / licence
- **No official code or weights.** The arXiv page lists none; the paper's only URLs are baselines'. The
  paper text carries a Siemens disclaimer ("For research purposes only … not yet commercially available").
  arXiv licence CC BY 4.0 covers the *paper text*, not code.
- The first author's homepage links **https://github.com/AaronC-BME/anymc3d-repro** — a **third-party
  reproduction** ("This repository aims to reproduce CVPR2026 AnyMC3D"), 5 stars, **no licence file**
  (default = all rights reserved; do not copy code from it). It ships a DINOv2 ViT-B/14 checkpoint
  fine-tuned on a pancreas-CT dataset (HF `aaronchoi6/anymc3d-vitb14-pdcad`) — CT, not knee MRI, no use here.
- Backbones the paper uses: DINOv2 (Apache-2.0; what we already run), DINOv3 (Meta "DINOv3 License",
  gated acceptance on HF; the timm weights `vit_base_patch16_dinov3.lvd1689m` are **already in the local
  cache** from the August run), MedImageInsight (HF `lion-ai/MedImageInsights`, a community re-upload of a
  Microsoft model — **licence uncertain**), MedSigLIP (HF `google/medsiglip-448`, gated under Google's
  Health AI Developer Foundations terms — **registration-gated, treat as uncertain**).

---

## 3. Fit to this competition

### What transfers directly (and is already here)
| paper component | our equivalent | status |
|---|---|---|
| 2D FM on slices, not 3D | DINOv2-B on 3-slice triplets | **done**; paper's Sec. 4.2 G ("2D methods surpass 3D") is exactly our measured kouprey/markhor result (3D: 0.79–0.835 fold 0 vs 0.878) |
| query attention pooling over slices | `TripletAttentionPool` (gated attention, Ilse) per series; 12 per-finding anchored queries over all series' patch tokens (`LabelQueries`, row `anchor`) | **done, and ours is stronger** (per-finding, geometry-aware) |
| multi-view late fusion by attention | masked mean over 6 slot tokens; `v2base-slotattn1` (−0.0014 ± 0.0047) and `v2base-labelq4` (−0.0002) tested attention fusion → null | **tested, null** — do not re-propose |
| every slice encoded | k_eval=6 triplets (18 slices) + TTA at k=10 | slice count saturates here (12→18 slices +0.0013) — do not re-propose |
| val-AUC checkpointing, strong aug | checkpointing yes; **augmentation NO** — see §0, the paper's 3D nnU-Net augmentation is far stronger than ours and was never tested here | **corrected 2026-10-04: NOT done** |
| heatmaps from last-block attention | `models/attention-inspect/` | done |
| pixel-level supervision | no masks in this competition | **not applicable** |

### What is genuinely untested here — the only parts worth borrowing
1. **LoRA adaptation of the whole encoder instead of full-rank unfreezing of the last 6–9 blocks.**
   Built and unit-verified (`src/dualstage/lora.py`: LoRA / rsLoRA / DoRA / LoRA+; `StudyNetV2.apply_lora_adapters`;
   `infer_v2.build_member` re-applies adapters from `best.pt["lora"]`), **never trained** — zero configs with
   `lora_r > 0`. The August plan stalled on one open question, the adapter learning rate; the paper gives a
   published answer (1e-4 for LoRA, 1e-3 for query/head). Mechanism: our runs overfit (train 0.93–0.97 vs val
   0.878 at ep15) and more capacity returned nothing (`zorse`, `quagga`); LoRA constrains the update to a
   low-rank subspace ("learns less, forgets less") — it is a regulariser on the adaptation, the same change
   class as weight EMA, which did transfer to the LB (+0.002).
2. **Per-view (per-slot) adapters.** We replaced the baseline's six unshared stems with one shared encoder
   + a slot embedding, and never tried a middle ground. Six LoRA banks (≈0.6M params each at r=8 on
   qkv+proj) give each series type (SAG_FLUID_FS, AX_FLUID_FS, COR_T1, …) its own low-rank specialisation
   while all 20k slot-images still train the shared base. New code, moderate size.
3. **ViT-L made affordable to train by LoRA.** `wmil3d-dinoL` (full fine-tune, batch 2) was queued in
   September and has no leaderboard row; under LoRA there are no Adam states for 300M params, so ViT-L at
   batch 4 fits the 5090. Table 7 says L − B ≈ +0.013…+0.019 on two of three tasks.
4. (minor) **Focal loss** γ=2 α=0.25 — never run here. AUC is threshold-free and our labels are soft
   grades, so the prior is low; one flag's worth of test at most.

### Why this would differ from what was already tried
- The project's two "deeper unfreeze" nulls tested *more* full-rank capacity. LoRA tests *less, differently
  shaped* capacity over *all* blocks — including blocks 4–5, which the block-gradient probe found receive
  the most gradient and which are frozen in every production run.
- The DINOv3 loss (−0.021) was measured under full fine-tuning only; the paper's DINOv3 ≈ DINOv2 parity is
  under LoRA. `ratel` on DINOv2 first; a DINOv3 LoRA leg is a sub-variant, not a separate arm.

### Honest risks
- **The paper does not show LoRA > full fine-tune on a 2D FM.** Its headline comparison (AnyMC3D DINOv3-L
  LoRA 0.894 vs MST 0.869) is confounded by backbone size: MST's 23.05M trainable parameters are consistent
  with a fully fine-tuned ViT-S (the paper does not state MST's backbone size). Its only like-for-like
  LoRA-vs-full comparison is on 3D FMs and **full fine-tuning won** (App. C). So the mechanism is plausible,
  the evidence for it is not from this paper.
- Our overfitting may not be *encoder* overfitting. `zorse`'s train−val gap is carried partly by the heads
  and queries; LoRA will not touch that.
- Per-slot LoRA splits the adaptation data six ways; the worst slot has 1,871 studies. r=8 is small enough
  that this is probably fine, but it is a risk on the sparse slots.
- Every arm here is same-family. By the offset rule it would enter as a **variance-reduction substitute**
  for `zorse` in the blends (offset must be measured solo before blend weight), not as a new family.
- ViT-L costs ~3.3× per member on the T4 (see §5) — fine for the accuracy slot, bad for the efficiency slot.

---

## 4. Eligibility

| item | terms | verdict |
|---|---|---|
| The method (LoRA + query pooling + per-view adapters) | ideas only; our own implementation | **usable** |
| Paper's code | not released | n/a |
| `AaronC-BME/anymc3d-repro` | third-party, **no licence file** → do not copy code; nothing in it we need | **not needed** |
| DINOv2 weights (timm `vit_base_patch14_dinov2.lvd142m`, `vit_large_patch14_dinov2.lvd142m`) | Apache-2.0, already in use | **usable** |
| DINOv3 weights | Meta DINOv3 License (click-through, gated on HF); already downloaded locally in August and used in `v3-dinobase-frozen6`; the competition allows "openly downloadable" weights — a click-through licence is not a formal DUA, but it is a licence with use restrictions | **uncertain — ask the user before shipping a DINOv3 member**; not needed for the primary arms |
| MedImageInsight (`lion-ai/MedImageInsights`) | community re-upload; licence provenance unclear | **uncertain — do not use**; paper shows DINO matches it anyway |
| MedSigLIP (`google/medsiglip-448`) | HAI-DEF terms, gated | **uncertain — do not use**; AnyMC3D(MedGemma) was the weakest adapted FM (0.866) |
| Paper's datasets | 7 of 12 private; public ones are CT | irrelevant |

Net: **the primary plan uses nothing we do not already have the right to use.**

---

## 5. Concrete plan

Common to all arms: `scripts/train_v2_folds.py`, cache `cache/dualstage_24sl_336px`, published labels
(v2 + gold), seed 2026, `--meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10
--ema-decay 0.999 --xv-lq anchor`, i.e. the `zorse` recipe with only the adaptation changed. Control =
`zorse` fold 0 **0.8778** (hard 0.7354, typical 0.8897). Gate **≥ 0.8828** on fold 0 → fold 3 (the most
representative fold) → 5 folds → solo submission to measure the offset before any blend weight.
Report train AUC, best epoch, last-epoch val and the train−val gap for every run (diagnostic, not objective).
Every run gets `report.html`, a LEADERBOARD row and an EXPERIMENTS entry; register in the eval explorer.

Cost basis: `zorse` fold 0 ≈ 2 h on the RTX 5090 (25 epochs, ~5 min/epoch). T4 basis: 5 anchored
DINOv2-B members ≈ 1 unit = 1 member × 1 triplet, 0.059 h per unit per 1300 studies, 30 units ≈ 1.8 h.

### Arm 1 — `ratel`: paper-recipe LoRA on the zorse recipe (the falsifying test)
- **Change vs zorse**: drop `--unfreeze-last 9`; add
  `--lora-r 8 --lora-alpha 16 --lora-plain-scaling --lora-targets qkv,proj --lora-dropout 0.0
  --lora-lr-ratio 1 --lr-encoder 1e-4 --lr-new 1e-3`.
  (`--lora-plain-scaling` gives the paper's α/r = 2; `--lora-lr-ratio 1` turns LoRA+ off so A and B share
  the paper's 1e-4; qkv+proj = the paper's attention targets; `--lora-r` + `--unfreeze-last` is a hard error
  by design, so the flag must be removed, not zeroed.)
- **Files**: no code change for the first run. One small optional addition: a `LoRAConv2d` for
  `patch_embed.proj` so the paper's third target is covered (`src/dualstage/lora.py`, ~30 lines; add
  `patch_embed` to `--lora-targets`). Run the no-patch-embed version first; add it as `ratel-pe` only if
  `ratel` is within noise of the gate.
- **Checks before reading a verdict** (nn-forensics): log wrapped-layer count (expect 24: qkv+proj × 12)
  and trainable params (expect ≈0.6M encoder + heads/queries); confirm `max|Δ| = 0` at step 0 vs the frozen
  encoder (already unit-verified in August); loss-scale and grad-norm into the LoRA params at step 1–2
  (B zero-init means A gets no gradient until B moves — expected, not a bug).
- **Known plumbing mismatch (checked 2026-10-04)**: `StudyNetV2.param_groups` gives the `lora_A` / `lora_B`
  groups `config.WEIGHT_DECAY = 0.02` (`src/dualstage/v2model.py` lines 1137–1139); the paper uses **1e-5**
  on LoRA and 1e-4 on query/head. Under AdamW's decoupled decay at lr 1e-4 that is a ~10 % shrink of the
  adapters over a 25-epoch run — modest, but it is a recipe difference, not a mechanism test. Add a
  `--lora-wd` flag (default 1e-5, ~5 lines in `train_v2_folds.py` + `param_groups`) before launching
  `ratel`, so the first run follows the paper and the decay question does not confound it.
- **Cost**: ~2–2.5 GPU-h fold 0 (backward through all 12 blocks' activations; no base-weight gradients,
  no Adam states for the encoder — memory drops, wall-clock roughly zorse's). Val still rising at ep25 ⇒
  horizon too short; LoRA may peak later than ep15.
- **Pass bar**: fold 0 ≥ 0.8828. Also report whether the train−val gap narrowed (expected if the mechanism
  is right) — but held-out arbitrates.
- **T4 cost**: identical to zorse once merged (W' = W + (α/r)BA, a one-off step in
  `scripts/package_our_weights.py`); unmerged adds ~3 % FLOPs per wrapped layer. ~1 s/study/member.
- **Sub-variants, only if `ratel` lands within ±0.003 of the gate**: `ratel-pe` (+patch-embed LoRA),
  `ratel-v3` (same recipe on `vit_base_patch16_dinov3.lvd1689m` at 384 px so the token pitch matches
  DINOv2/14 at 336 — see `NEXT_STEPS_dinov3_lora.md`; eligibility question above applies).

### Arm 2 — `sengi`: adapter weight sweep (the nn-forensics "weight sweep", run only if `ratel` ≠ clear win or clear loss)
- Three fold-0 runs, changing one thing each from `ratel`:
  `sengi-lr3e4` (`--lr-encoder 3e-4`), `sengi-r16` (`--lora-r 16 --lora-alpha 32`, still plain scaling),
  `sengi-mlp` (`--lora-targets qkv,proj,fc1,fc2`, the project's wired default; ≈2.4M trainable).
  A fourth, `sengi-dora` (`--lora-dora`, rsLoRA default), only if the first three are monotone upward.
- **Cost**: ~2–2.5 GPU-h each; run sequentially on fold 0, ~7–10 GPU-h total.
- **Reading**: the best cell replaces `ratel` for promotion. If no cell clears 0.8828 and all sit within
  ±0.004 of zorse, LoRA is a *substitute* for partial unfreezing here, not an improvement — report that with
  per-label and per-study deltas, and the arm is then still interesting for `culpeo` (ViT-L) where it buys
  trainability, and for efficiency (smaller shipped weights do not change runtime, so no efficiency gain —
  say so).

### Arm 3 — `olingo`: per-slot LoRA banks (the paper's view-specific adapters)
- **Change**: each wrapped Linear holds `A_bank (S=6, d_in, r)`, `B_bank (6, r, d_out)`; the forward gathers
  the bank by each sample's slot id and applies `x + (x @ A[slot]) @ B[slot]` with a batched matmul, so
  mixed-slot batches stay one forward. Shared base weights, shared heads/queries (slot embedding stays).
  Optional: per-slot query vector in `TripletAttentionPool` (paper's "view queries").
- **Files**: `src/dualstage/lora.py` (new `SlotLoRALinear`, ~80 lines; needs the slot id plumbed to the
  encoder — simplest is a context variable set in `StudyNetV2.forward` before the encoder call, mirroring how
  `window_mil` passes slot to `WindowHead`), `v2model.py` (`apply_lora_adapters(..., per_slot=True)`),
  `train_v2_folds.py` (`--lora-per-slot`), `infer_v2.build_member` (rebuild path), `xview_deploy.py` /
  `kaggle_v2.py` unaffected if the forward signature is unchanged.
- **Prerequisite**: `ratel` or a `sengi` cell at or above zorse (if shared LoRA is clearly worse than
  unfreezing, six copies of it will not fix that).
- **Cost**: ~1 day of implementation; ~2.5 GPU-h fold 0. Params ×6 on the adapters only (≈3.6M at r=8).
- **Pass bar**: ≥ 0.8828 **and** ≥ the shared-LoRA cell it extends (the paired control). Visualise
  per-slot: which slot's adapters moved most (‖BA‖ per slot) against the slot-drop ablation (AX_FLUID_FS is
  the slot that matters most).
- **T4 cost**: adapters cannot be merged into one weight set; run unmerged (~3 % extra FLOPs) or ship six
  merged encoder copies (6 × 172 MB fp16 ≈ 1 GB per member — fits, but five members = 5 GB; unmerged is
  simpler). ≈1.03 s/study/member.

### Arm 4 — `culpeo`: DINOv2-L with LoRA (Table 7's size lever, made trainable)
- **Change vs the best LoRA cell**: `--backbone vit_large_patch14_dinov2.lvd142m` (1024-d; `proj`, slot
  embedding and queries resize automatically from `num_features`), same r/α/lr. `--batch 4` should fit on
  the 5090 without optimizer states for the encoder; fall back to `--batch 2` + grad-accumulation if not
  (check `train_v2_folds.py` has accumulation; if not, batch 2 is the honest fallback and must be noted).
- **Prior is LOW — the full-fine-tune ViT-L already lost here (checked 2026-10-04).** `models/wmil3d-dinoL`
  (DINOv2-L, `wmil-mlp-cv5` recipe, batch 2): fold 0 best **0.8599 @ep30** (train 0.9658 — the heaviest
  overfit in the family), last 0.8538; fold 2 aborted at ep5 (0.8234). That is **−0.0050 vs the ViT-B
  `wmil-mlp-cv5` fold 0 (0.8649)**. It never received a LEADERBOARD row — add one. So Table 7's size gain
  did not appear under *our* adaptation; the only reason to revisit size is if LoRA changes that (the
  paper's size scaling is measured under LoRA). `wmil3d-dinoL` is the paired full-fine-tune control
  (note: wmil readout, not zorse's anchor readout — compare like for like or re-run it on zorse's recipe).
- **Prerequisite**: a LoRA cell on ViT-B at or above zorse. Otherwise the result confounds size with
  adaptation.
- **Cost**: ~3.3× ViT-B FLOPs → **~6–7 GPU-h fold 0**; 5 folds ~35 GPU-h. Check `nvidia-smi` and the
  user's queue first.
- **Pass bar**: ≥ 0.8828 and ≥ the ViT-B LoRA cell by > 0.004 (it must pay for its runtime).
- **T4 cost**: ~3.3 s/study/member no TTA → ×5 ≈ 6 h for 1300 studies (**inside 9 h but with no room for a
  blend partner**); ×3 folds ≈ 3.6 h; ×1 full-data ≈ 1.2 h. Efficiency-track negative: 0.001 AUC buys ~72 s,
  so ×5 ViT-L would need ≈ +0.21 AUC over ×5 ViT-B to break even there — it is an accuracy-slot candidate
  only. Verify the 3.3× on a T4-shaped measurement (fp16, `k_eval=6`) before any push.

### Arm 5 (optional, lowest prior) — `moonrat`: focal loss γ=2, α=0.25
- **Change**: add `--focal-gamma 2 --focal-alpha 0.25` to the BCE in `train_v2_folds.py` (soft-target
  form: p_t = p·y + (1−p)(1−y) with the graded y; ~15 lines), everything else = the best LoRA cell.
- **Why low prior**: AUC is threshold-free; the paper itself needed Platt scaling to undo focal loss's
  operating-point shift and reports "All calibration strategies preserve AUC". Our `grade-weight` / ordinal
  arms already probed the loss weighting direction. Run only if a GPU slot is idle.
- **Cost**: ~2 GPU-h fold 0. T4: none.

### Order and stop rules
`ratel` → (if within ±0.003 of 0.8828) `sengi` → best cell to fold 3 → 5 folds → solo submission for offset
→ `olingo` → `culpeo`. Each arm is reported with overall / hard / typical, per-label deltas vs zorse and the
most-helped / worst-hurt studies before any verdict. No arm is called dead by this plan; a miss within ~2×
noise is inconclusive and goes to the user.

---

## 6. Arm names (checked unused in `models/`, LEADERBOARD.md, EXPERIMENTS.md, CLAUDE.md, NEXT_STEPS_*, docs/, src/, scripts/ on 2026-10-04)
| arm | what |
|---|---|
| `ratel` | paper-recipe LoRA (r=8, α=16, qkv+proj, lr 1e-4) on the zorse recipe |
| `sengi` | LoRA lr / rank / target / DoRA sweep around `ratel` |
| `olingo` | per-slot LoRA banks (view-specific adapters) |
| `culpeo` | DINOv2-L + LoRA |
| `moonrat` | focal loss on the best LoRA cell |
(`chiru` was considered and rejected: it already appears in docs.)

---

## 7. Open questions that would change the plan
1. **Does the user want LoRA tested on `zorse` (anchor queries) or on `wmil` first?** Both readouts are
   production; zorse is the stronger solo, wmil carries the larger offset (+0.0763). This plan picks zorse.
2. ~~Is `wmil3d-dinoL` finished?~~ **Resolved**: fold 0 0.8599 @ep30 (−0.005 vs ViT-B), fold 2 aborted at
   ep5, no `scores.json`, no LEADERBOARD row. Size did not pay under full fine-tuning; `culpeo` stays last.
3. **DINOv3 licence**: the weights are local and were already trained with in August. Whether a
   click-through Meta licence counts as "openly downloadable without a formal agreement" for the competition
   is the user's call; it only matters if `ratel-v3` is run and wins.
4. **Horizon**: LoRA may peak later than zorse's ep15; if fold 0 is still rising at ep25 under patience 10,
   `--epochs` and `--patience` need raising before the arm is judged (the paper trains 100 epochs).
5. **Blend role**: if a LoRA member matches zorse locally with a *different* error structure, it is still a
   same-offset family member (substitution test), and by the offset rule needs a solo submission before any
   blend weight. Does the user want to spend a daily slot on that measurement if the local gain is < +0.004?
6. ~~Weight decay on adapters~~ **Resolved**: the LoRA groups currently get 0.02 (paper: 1e-5). Add
   `--lora-wd` before `ratel` (see Arm 1); whether to also try the project's 0.02 as a `sengi` cell is the
   user's call.
