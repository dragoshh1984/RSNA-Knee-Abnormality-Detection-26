# Research pass — mixing information between series in `zorse` (adapters, experts, missing series)

Date: 2026-10-05. Literature only: no code, no training, no GPU. Baseline to build on: `zorse`
(DINOv2 ViT-B/14 @336, last 9 blocks fine-tuned, one shared encoder, readout A = CLS/gated pool, readout B =
12 anchored finding queries, one cross-attention over final-layer tokens).

**Plain summary.** The literature does not support "one independent adapter per series slot" for a dataset our
size; it supports *shared weights plus a small specialised part*, with the specialisation keyed on metadata we
already have (contrast, plane) rather than on a learned router. The larger opportunities are elsewhere:
(1) stop throwing away 17.4 % of series by replacing the fixed 6-slot layout with a set of series described by
attributes, (2) let series talk *inside* the encoder through a handful of tokens at about two-thirds depth instead
of only once at the end, and (3) treat the protocol-shaped missingness as a shortcut risk to be measured before
anything is made pattern-aware. Nothing below is declared dead; the ranking orders work.

**How to read the verification tags.**
- `[V]` = I opened the arXiv/publisher page (or the PDF) in this pass and the statement is taken from it.
- `[V-abs]` = the paper's existence, authors and abstract are verified, but the specific mechanism detail is from my
  memory of the paper, not re-read here.
- `[snippet]` = seen only in a search-result summary; the page was not opened or did not load. Treat as unverified.
- `[unverified]` = could not confirm; stated as such.

Arm names are deliberately not assigned here (the rare-animal name must be checked against `models/` at launch).

---

## 0. What the AnyMC3D paper does and does not establish (context for everything below)

Liu et al., "Revisiting 2D Foundation Models for Scalable 3D Medical Image Classification",
[arXiv 2512.12887](https://arxiv.org/abs/2512.12887) (CVPR 2026) `[V]`.

- Mechanism `[V]`: frozen 2D FM; LoRA r=8, alpha=16 on patch-embed + q/k/v + attention out-proj; each view gets its
  own LoRA and its own slice query; view embeddings fused by attention pooling with a task query.
- Data regime `[V]`: 12 tasks, training sets from 1,140 (nodule malignancy) to 50,188 volumes; the MRI tasks are
  ~11-12k volumes (bicep tear 12,159). We have 4,407 studies with 12 findings in one model.
- **Not shown** `[V, HTML version; the appendix may have been truncated by the fetch]`: an ablation of
  view-specific versus shared adapters, or LoRA versus full/partial fine-tuning on a 2D FM. The reported ablation is
  on slice-fusion operators. Missing views are not discussed beyond "adaptive to an arbitrary number of views".
  So "per-view specialisation matters" is a design choice of the paper, not a measured effect in it.
- **Follow-ups / critiques (Q6)**: I found none. Searches returned the paper itself, review blogs, and the earlier
  related works (MST; the DINOv3 medical benchmark). I cannot verify that any 2026 paper replicates or disputes the
  per-view-LoRA claim.

Why six independent per-slot LoRAs plausibly underfit here (hypothesis, consistent with `springhare` 0.8277 and its
near-uniform slice attention, not proven): each adapter sees only the studies that carry its slot (SAG_T1: 42.5 % of
~3.5k training studies ≈ 1.5k), on a frozen ViT-S, at rank 8, for 12 findings at once. The paper's regime is one
finding per model with ~3-10x more volumes per adapter. HydraLoRA's own diagnostic (below) says the A matrices of
independently trained per-domain LoRAs converge to the same thing anyway, i.e. independent adapters spend their data
re-learning a common part.

---

## 1. Candidate mechanisms

### M1 — Slot-free series set with attribute-composed embeddings (uses the discarded 17.4 %)

**(a) Mechanism.** Replace "6 fixed slots, one series each" with "a variable-length set of series, each tagged by
attributes". The slot embedding (on readout A's per-series vector and on readout B's keys) becomes
`e(series) = e_plane[p] + e_contrast[c]` (+ optional small residual for the 6 legacy combinations, zero-init), with
`p ∈ {SAG, COR, AX}` and `c ∈ {FS-fluid, nonFS-PD/T2, T1}` — all read from `Fluid_Sensitive`, `Fat_Suppression`,
`Anatomical_Plane`, which exist at test time. Because the embedding is a sum of parts, a combination never given its
own slot (coronal non-FS, axial non-FS) is representable on day one, and SAG PD-nonFS / SAG T1 (substitutes) share
the plane part. "Second" series of the same attributes are not tie-broken away: at training one candidate is
sampled per (plane, contrast) cell each epoch; at inference either one is used (1.0x) or all are (≈1.2x).

**(b) Evidence.**
- ChannelViT, [arXiv 2309.16108](https://arxiv.org/abs/2309.16108) `[V]`: one token set per channel plus a learned
  channel embedding; Hierarchical Channel Sampling (sample the *number* of channels uniformly, then which ones)
  makes single-channel ImageNet accuracy go 29.4 % → 68.9 % for a plain ViT, i.e. the sampling scheme, not the
  architecture, carries the robustness. Large-data evidence (ImageNet, JUMP-CP).
- MM-DINOv2, [arXiv 2509.06617](https://arxiv.org/abs/2509.06617) (MICCAI 2025) `[V, PDF read]`: DINOv2 ViT-B/14,
  **fully fine-tuned, 2,661 subjects (1,162 labelled)** — our regime. Per-sequence token sets, pretrained positional
  embedding applied per sequence, plus a learned sequence embedding added to every patch token
  (`z = z_patch + z_pos + z_modality`). Table 3 (semi-supervised, MCC internal / external): concat tokens 0.40/0.29 →
  + per-image pos-emb 0.63/0.36 → + sequence embedding 0.74/0.49 → + full-sequence masking 0.74/0.57. Stacking
  sequences as RGB channels was worse than this in every row of Table 1 (supervised MCC 0.55 vs 0.68 internal).
- DiChaViT, [arXiv 2405.16419](https://arxiv.org/abs/2405.16419) (NeurIPS 2024) `[V-abs]`: sampling *dissimilar*
  channel combinations and regularising channel tokens to be distinct adds 1.5-5.0 % over ChannelViT-style models.
- MAD-X, [arXiv 2005.00052](https://arxiv.org/abs/2005.00052) `[V-abs]`: the precedent for composing two
  independently indexed modules (language + task) and getting sensible behaviour on unseen pairs.

**(c) Attachment to `zorse`.** No encoder change. Re-initialise from the trained slot embeddings: solve
`e_plane + e_contrast ≈ e_slot` by least squares over the 6 slots and keep the residual as a zero-decayed term, so
step 0 reproduces `zorse` on legacy slots. This fits the measured fact that the trained slot embeddings already
cluster by contrast (cos +0.72 SAG PD-nonFS ↔ COR_T1). Missing series: simply absent from the set (masked mean /
key mask, as now).

**(d) Inference cost.** 1.0x if one series per cell is used; ≈1.21x if every series is used (1 / 0.826).

**(e) Cheapest falsifier (no training).** On the 1,820 "second" series: run the existing `zorse` folds with the
*other* candidate swapped into the slot and compare (i) per-study prediction agreement and (ii) AUC of the
swap-average versus the default, on the affected studies only, against a shuffled control (swap in a second forward
of the *same* series with a different triplet draw). If swap-averaging beats same-series re-draw averaging, the
discarded series carry independent information. Then train with random tie-break (zero inference cost).
Predicted: +0.002…+0.005 OOF from random tie-break + attribute embeddings; the discarded coronal/axial non-FS
cells are the uncertain part (their legacy siblings' leave-one-out value is only 0.003-0.004 each).

**(f) Failure mode.** More series per study = more label-specific harm of the kind already measured (Fracture
+0.013 *without* SAG PD-nonFS). Remedy: the per-finding readout B already weights keys per finding; keep the extra
series out of readout A's masked mean at first (keys only), and widen once the readout shows it uses them.

---

### M2 — Label-independent protocol resampling + subset distillation (missingness as a shortcut to be controlled)

**(a) Mechanism.** Two parts. *Diagnostic*: measure how much of `zorse`'s score is the presence pattern itself.
*Training*: when series are dropped, do not drop uniformly per slot; sample a **target presence pattern** from the
empirical pattern distribution (restricted to subsets of what the study has), independently of the study's labels,
and keep the already-positive subset-distillation loss (teacher sees everything, student sees the sampled
pattern). A complete ACL-positive study then appears under the "ACL-poor" protocol pattern as often as any other
study does, which breaks pattern→label for the synthetic share while keeping the pattern distribution realistic.

**(b) Evidence.**
- Zhou, Balakrishnan, Lipton, "Domain Adaptation under Missingness Shift",
  [arXiv 2211.02093](https://arxiv.org/abs/2211.02093) `[V]`: when missingness rates change between source and
  target, the source-optimal predictor can be arbitrarily bad on the target; with missingness *indicators*
  available the problem reduces to covariate shift. Theory + synthetic/semi-synthetic only.
- ICYM2I, [arXiv 2505.16953](https://arxiv.org/abs/2505.16953) `[V]`: under non-random missingness, naive estimates
  of a modality's value are biased; inverse-propensity weighting by P(pattern | covariates) corrects it under MAR.
  Their clinical example (98,397 patients, CXR present in 12.8 %) cut CXR's apparent unique information from 5 % to
  1.8 %. **Direct consequence for us: our leave-one-slot-out table is this kind of naive estimate** — it is computed
  on studies that have the slot, which are a protocol-selected population.
- Lee et al., "Multimodal Prompting with Missing Modalities", [arXiv 2303.03369](https://arxiv.org/abs/2303.03369)
  (CVPR 2023) `[V]`: one learned prompt per missing *pattern* (2^M−1), 16 tokens, best in the early half of the
  layers, 0.2 % of parameters on a frozen ViLT. Train/test missing-rate mismatch matters: models trained mostly on
  complete data are better on complete tests, models trained at 90 % missing hold up at high missing rates.
- Flex-MoE, [arXiv 2410.08245](https://arxiv.org/abs/2410.08245) (NeurIPS 2024 spotlight) `[V]`: a bank of learned
  substitutes for a missing modality indexed by the *observed combination*, and a router trained with cross-entropy
  to send each sample to the expert of its combination. ADNI (4 modalities, 15 combinations) and MIMIC-IV. The paper
  **does not discuss missingness that correlates with the label**.
- Reza et al., [arXiv 2310.03986](https://arxiv.org/abs/2310.03986) (TPAMI) `[V]`: frozen multimodal net + per-
  combination scale/shift (SSF) after each layer, <1 % parameters; scale+shift beat shift-only and low-rank variants.
- MoRA, [arXiv 2408.09064](https://arxiv.org/abs/2408.09064) (MICCAI 2024) `[V-abs]`: shared down-projection,
  modality-aware up-projections, first block only.
- ShaSpec, [arXiv 2307.14126](https://arxiv.org/abs/2307.14126) (CVPR 2023) `[V-abs]`; HeMIS,
  [arXiv 1607.05194](https://arxiv.org/abs/1607.05194) `[V-abs]` (mean over available modality embeddings — which is
  what readout A's masked mean already is); mmFormer [arXiv 2206.02425](https://arxiv.org/abs/2206.02425) `[V-abs]`;
  M3AE [arXiv 2303.05302](https://arxiv.org/abs/2303.05302) `[V-abs]` (modality+patch masking pretrain, then
  self-distillation between full and missing views — the published version of our subset distillation).
- MM-DINOv2 Table 2 `[V]`: full-sequence masking during training, tested with one sequence missing: MCC 0.46 → 0.57
  internal, 0.41 → 0.46 external.
- Ma et al., [arXiv 2204.05454](https://arxiv.org/abs/2204.05454) (CVPR 2022) `[V-abs]`: transformer robustness to a
  missing modality depends on the fusion layer and the best layer is dataset-dependent.
- **Gap, stated plainly:** I found no paper that directly compares *realistic-pattern* against *uniform* modality
  dropout when missingness is label-correlated. The survey [arXiv 2409.07825](https://arxiv.org/pdf/2409.07825)
  `[snippet]` notes most work uses random missing rates. The proposal above is reasoned from DAMS + HCS, not copied
  from a result.

**Which mechanism fits "few fixed patterns that predict labels".** Pattern-indexed parameters (missing-aware
prompts, Flex-MoE's combination experts, per-combination SSF) are statistically affordable here (4 patterns cover
81 %) and are *exactly* the parameters that can store P(label | protocol). On our CV, where folds share the site
mix, they will look like a gain. On the LB they pay only if the test set has the same protocol→prevalence map,
which CLAUDE.md says is not guaranteed. So the pattern-aware family should be run as an explicit A/B against the
pattern-invariant one, judged on a metric that cannot see the shortcut (below), not assumed either way.

**(c) Attachment.** No architecture change. Replace uniform slot dropout p=0.2 with: with probability q, sample a
target pattern (HCS-style: first the number of series, then a pattern of that size from the empirical table) and
mask to it; distil from the EMA teacher's full-set logits. Optional pattern-aware arm: 8 pattern prompts (4-8
tokens) into blocks 3-7, zero-init.

**(d) Cost.** 1.0x.

**(e) Cheapest falsifier (no training).** From existing `oof.csv`:
1. **Within-pattern macro AUC** — compute AUC inside each of the top-8 presence patterns and average weighted by
   size. This is the score with the 0.584 presence signal removed. Report it beside the pooled AUC from now on.
2. **Counterfactual masking** — take studies with all three FS + both a sagittal non-FS and COR_T1; mask them down
   to each common pattern; measure the shift in mean predicted probability per finding. If masking to the
   "ACL-poor" pattern lowers predicted ACL on the *same pixels*, the model has learned the protocol prior.
Predicted: pooled OOF change −0.002…+0.002 (it may go *down* locally — that is the shortcut being removed);
within-pattern AUC +0.002…+0.004; LB effect unknown and the reason to do it.

**(f) Failure mode.** Removing a shortcut that the hidden test set shares costs score. Remedy: keep both arms; the
LB decides, and by the offset rule a pattern-aware arm needs its own solo submission before any blend weight.

---

### M3 — Mid-encoder query write-back (bottleneck exchange between series, geometry-aware)

**(a) Mechanism.** Today the 12 anchored queries read the final-layer tokens once and nothing flows back, so no
series' features are ever computed in the light of another series. Move one exchange into the encoder: at one or
two intermediate blocks, the 12 queries cross-attend all series' tokens *at that depth* (same Gaussian anchor bias,
same key embedding), and the updated queries are then written back into every triplet's token stream for the
remaining blocks. The queries are the bottleneck: 12 vectors carry everything that crosses between series, so the
sequence length never grows beyond 577+12.

**(b) Evidence.**
- MBT, Nagrani et al., [arXiv 2107.00135](https://arxiv.org/abs/2107.00135) (NeurIPS 2021) `[V]`: restricting
  cross-modal flow to bottleneck tokens beats full pairwise attention; **mid fusion best (L_f = 8 of 12; 43.9 mAP vs
  41.8 for late fusion at layer 12)**; **B = 4 tokens**, and B ∈ {4…1024} all within 0.5 mAP. Large-data
  (AudioSet).
- Pirsoltan et al., "Token-Based Dual-view Fusion…", [arXiv 2607.06309](https://arxiv.org/abs/2607.06309) `[V]`:
  frozen MedSigLIP, fusion tokens produced by bidirectional cross-attention and re-inserted into both views;
  VinDr-Mammo (5,000 exams) — our scale. **Two fusion blocks 0.859 AUC > one 0.844 > four 0.831**; mean pooling
  into the fusion tokens beat attention pooling (77.9 vs 69.9 F1). Single group, preprint.
- Guarrasi et al., "Timing Is Everything", [arXiv 2505.02467](https://arxiv.org/abs/2505.02467) `[V]`: a forward
  search over fusion positions repeatedly selects a **single intermediate** fusion point (170 and 847 subjects,
  T1 + FLAIR / T1 + T2). Tiny data, CNN-style — indicative only.
- van Tulder et al., [arXiv 2103.11390](https://arxiv.org/abs/2103.11390) (MICCAI 2021) `[V-abs]`: cross-view
  attention at the feature-map level beats global-feature fusion for unregistered mammography / CXR views.
- Mask2Former, [arXiv 2112.01527](https://arxiv.org/abs/2112.01527) `[V-abs]` (queries refined over several decoder
  layers with attention restricted to their predicted region — the template for anchor-restricted iterative
  queries); Perceiver IO [arXiv 2107.14795](https://arxiv.org/abs/2107.14795) `[V-abs]`; BLIP-2 Q-Former
  [arXiv 2301.12597](https://arxiv.org/abs/2301.12597) `[V-abs]` (32 queries per my memory — not re-verified);
  Flamingo [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) `[V-abs]` (tanh-gated cross-attention initialised
  at zero so the pretrained path is untouched at step 0 — from memory, the abstract page does not state it).
- Registers, [arXiv 2309.16588](https://arxiv.org/abs/2309.16588) `[V-abs]`: extra tokens are absorbed by ViTs as
  global scratch space — but that result is for tokens present during *pretraining*; DINOv2 without registers has
  never seen extra tokens, hence the gate below.
- CoPAS, [Nat. Commun. 2024](https://www.nature.com/articles/s41467-024-51888-4)
  ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11368947)) `[V via PMC]`: 12 knee abnormalities, 1,748 patients,
  5 centres, shared 3D ResNet-18 encoder across PDW sag/cor/ax + T1W cor + T2W sag, with cross-plane attention and
  co-plane cross-sequence attention inside the network. Ablation numbers were not retrievable from the accessible
  text; the paper says each module contributes.

**(c) Attachment.** `zorse` has 12 blocks, 0-2 frozen. Read at the output of block 7 (and optionally block 9), write
into blocks 8-11. Write-back as a **gated cross-attention from patch tokens to the 12 queries**:
`x ← x + tanh(g)·CrossAttn(q=x, kv=Q + e_series)`, `g = 0` at init, so step 0 is exactly `zorse` (appending tokens
instead would perturb the softmax even with zero content). The final readout B stays, initialised as now, and takes
the mid-layer queries as its starting queries through a zero-init residual. Missing series contribute no keys; the
queries are whatever the present series wrote — no imputation. Use the mean-style aggregation in the read (their
ablation), i.e. keep the existing softmax-with-distance-bias but do not add a second learned pooling.
Implementation hazard already paid for once here: per-view state + gradient checkpointing gave wrong gradients
(memory: stateful adapter + checkpointing) — the exchange couples all triplets of a study, so checkpoint per
block across the whole study batch, not per view, and smoke-test with production flags.

**(d) Cost.** One 12×(≤20k) cross-attention per read and a 577×12 cross-attention per triplet per written block:
≈1.03-1.06x encoder time (estimate, not measured). No extra encoder forwards.

**(e) Cheapest falsifier.** Warm-start A/B on fold 0: load `zorse-f0` best weights, (A) continue 10 epochs at low
lr with the zero-init module, (B) continue 10 epochs identically without it. The control removes "more training"
as the explanation. Report the gate values `tanh(g)` per block, and the input-shuffle probe (write back queries
from a *different study*): if the shuffled write-back scores the same, the channel carries no study content.
Predicted: +0.003…+0.008 fold 0 over control (B); the +0.016 of readout B is the upper reference for what
cross-series reading has bought here.

**(f) Failure mode.** Gate stays at 0 / tokens ignored (the usual fate of zero-init side paths at lr 8e-6).
Remedy: separate, higher lr for the new parameters (the project already uses head-vs-encoder lr split), and the
nn-forensics gradient-flow check into `g`. Second failure: the bottleneck broadcasts the presence pattern to every
series, strengthening the M2 shortcut — judge on within-pattern AUC as well.

---

### M4 — Multi-depth iterative query decoder (read-only; the cheap half of M3)

**(a) Mechanism.** Keep the encoder untouched; replace the single final-layer cross-attention with 3 decoder steps
that read tokens from blocks 6, 9 and 12 in turn, with self-attention among the 12 queries between steps (so the
ACL query can see what the contusion and effusion queries found — the co-occurrence structure the labels have).
Later steps are residual and zero-init.

**(b) Evidence.** Mask2Former `[V-abs]` (round-robin over feature levels, per-layer query refinement); MBT's mid-
vs-late result `[V]` (information useful for fusion is present at depth 8 and partly gone by 12); AnyMC3D's own
Table on fusion operators `[V via project notes]` moved AUC by only ~0.004 — a caution that *pooling-operator*
changes alone are small.

**(c) Attachment.** Readout B only. Step 3 = the current layer (unchanged init); steps 1-2 feed it through a
zero-init residual. Missing series: key mask as now.

**(d) Cost.** ≈1.0x (two more 12×20k cross-attentions per study).

**(e) Cheapest falsifier.** Encoder frozen at `zorse-f0` weights, train only the decoder (no encoder backward →
fast), against the same frozen-encoder retrain of the 1-step readout. Predicted +0.001…+0.004.

**(f) Failure mode.** Already-measured pattern "routing after pooling is too late" may extend to "reading without
writing is too late". If M4 is flat and M3 is positive, that localises the gain to write-back.

---

### M5 — Shared + attribute-factorised low-rank deltas on the fine-tuned encoder (the AnyMC3D idea, re-shaped)

**(a) Mechanism.** Keep `zorse`'s shared, partially fine-tuned weights as the common part. Add a low-rank delta
whose *down*-projection is shared and whose *up*-projection is selected by metadata and composed additively:
`ΔW(series) = (B_contrast[c] + B_plane[p]) · A`, all `B` zero-init. Routing is hard and known (DICOM-derived
metadata), so there is no router to collapse. A cheaper sibling is conditional scale/shift on the LayerNorms
(`γ, β` per attribute, init 1 and 0).

**(b) Evidence.**
- HydraLoRA, [arXiv 2404.19245](https://arxiv.org/abs/2404.19245) `[V, HTML]`: when separate LoRAs are trained per
  sub-domain, **the A matrices converge and the B matrices differ**; hence one shared A, several B's, softmax
  gate on the token representation. r=8 Hydra beats r=32 LoRA at half the parameters (MMLU 47.22 vs 46.59). LLM
  evidence, instance router.
- MTLoRA, [arXiv 2403.20320](https://arxiv.org/abs/2403.20320) (CVPR 2024) `[V, HTML]`: task-agnostic LoRA in all
  blocks + task-specific LoRA (rank 4) only in the last block of each stage, **single shared forward**; PASCAL-MTL,
  4,998 training images (our scale); +2.55 % Δm over single-task with 3.6x fewer trainable parameters than full FT.
- Polytropon, [arXiv 2202.13914](https://arxiv.org/abs/2202.13914) `[V-abs]`: a small inventory of low-rank
  "skills" and a learned binary task×skill allocation; better few-shot generalisation than fully-shared,
  fully task-specific, or hypernetwork-generated parameters. NLP, 160 tasks.
- Hyperformer, [arXiv 2106.04489](https://arxiv.org/abs/2106.04489) `[V-abs]`: adapters generated by a shared
  hypernetwork conditioned on task, layer id and position; gains in few-shot domain transfer.
- MAD-X `[V-abs]` (stack language and task adapters; compose unseen pairs); FacT
  [arXiv 2212.03145](https://arxiv.org/abs/2212.03145) (AAAI 2023) `[V-abs]` and LoRTA
  [arXiv 2410.04060](https://arxiv.org/abs/2410.04060) `[V-abs]`: tensor-factorised deltas share factors across
  layers/heads; FacT reports the best few-shot results among PETL baselines at the smallest parameter count.
- Sequence conditioning in MRI encoders: MM-DINOv2 (input-level sequence embedding, full FT) `[V]`; Luu & Tuchinov,
  [arXiv 2511.03014](https://arxiv.org/abs/2511.03014) `[V]`: one encoder + text-derived modality embeddings
  injected through **conditional LayerNorm at every layer** — but **no ablation** of CLN vs embeddings-only and only
  a 10-case preliminary result; it is a design precedent, not evidence.
- LoRA vs fine-tuning (Q6): Dutt et al., [arXiv 2305.08252](https://arxiv.org/abs/2305.08252) (MIDL 2024) `[V-abs]`:
  17 PEFT methods, 6 medical datasets, >700 runs — PEFT gains are largest in low-data settings (up to 22 %).
  Shuttleworth et al., [arXiv 2410.21228](https://arxiv.org/abs/2410.21228) `[V-abs]`: LoRA and full fine-tuning
  reach different solutions ("intruder dimensions"). DinoDental [arXiv 2603.28297](https://arxiv.org/pdf/2603.28297)
  and the MIDOG-2025 DINOv3 LoRA entry [arXiv 2508.21041](https://arxiv.org/pdf/2508.21041) `[snippet]` — LoRA
  matching or beating full FT on small sets; pages not opened (PDF too large / not fetched), so numbers unverified.
  MM-DINOv2 `[V]` is the counter-weight: at 1,162 labelled subjects full fine-tuning of ViT-B beat frozen by a wide
  margin (MCC 0.40 → 0.55 for the RGB variant).
- Hard, attribute-factorised (plane ⊗ contrast) adapters for imaging specifically: **I found no paper.** The
  composition evidence is from NLP (MAD-X, Polytropon, Hyperformer).

**(c) Attachment.** Blocks 3-11 (the trainable ones), on q/v and attention out-proj, rank 8, shared `A`
(Kaiming), `B_contrast[3]` and `B_plane[3]` zero → step 0 equals `zorse`. An unseen cell (coronal non-FS) is
composed from its parts, which is what makes M1 and M5 fit together. A missing series simply never invokes its
delta — unlike per-slot LoRAs, every `B` is trained by ≥ 2 slots (`B_FS` by three slots at 93-98 % presence).
Implementation: group the batch by (contrast, plane) or apply the delta with a per-sample index; do not use module
state with block checkpointing (known bug here).

**(d) Cost.** ≈1.0x if merged per group (≤ 9 groups), a few % unmerged.

**(e) Cheapest falsifier.** Before any training, the Gate-#0-style question is *whether the shared encoder is
losing anything by not being specialised*: (i) linear-probe the frozen `zorse` CLS for contrast and plane — if
≈100 %, the encoder already conditions itself from pixels and an input embedding is redundant (MRI-CORE,
[arXiv 2506.12186](https://arxiv.org/abs/2506.12186) `[V]`, reports sequence type is among the easiest things to
linearly decode from an MRI encoder); (ii) per-slot linear probes of per-series features against the findings: if
the non-FS slots are *relatively* weaker than their leave-one-out value suggests, that is interference to recover.
Then the warm-start A/B of M3(e). Predicted +0.001…+0.004; honest prior is modest because capacity was measured
not to be the constraint (9 vs 6 blocks null), so the gain has to come from reduced interference between the dark
FS and bright non-FS regimes, not from extra parameters.

**(f) Failure mode.** `B` stays ~0 (shared path already suffices) — that is an informative null about
interference, not about mixing. With a learned instead of hard router: collapse onto one expert (see M8).

---

### M6 — Geometry-gated paired-contrast exchange (FS ↔ non-FS over the same voxels)

**(a) Mechanism.** Same-plane FS and non-FS series image the same tissue with opposite contrast, registered to
~2 mm by the headers. Let each patch token of one series attend only to the partner series' tokens within a small
physical radius (≈1 patch + 1 slice), at a mid block, through a zero-gated residual. This gives the encoder the
radiologist's comparison (bright on FS *and* dark on T1 = marrow oedema/contusion; a dark T1 line = fracture) at
token level instead of leaving it to the final pooled readout.

**(b) Evidence.**
- CoPAS `[V via PMC]`: "co-plane" cross-sequence attention (T1W/T2W as contrast reference for PDW) for 12 knee
  abnormalities, 1,748 patients; reports AUC 0.812 internal; per-module ablation numbers not retrieved.
- MM-DINOv2 `[V]`: token-level multi-sequence (shared positional embedding per sequence = co-located tokens can
  find each other) > RGB channel stacking, at ~2.7k subjects.
- ChannelViT `[V]`: same conclusion for multi-channel microscopy/satellite (per-channel tokens sharing positions
  beat early channel fusion), 1.6x inference from the longer sequence — the cost this design avoids by gating
  attention to a local neighbourhood.
- Random Token Fusion, [arXiv 2410.15847](https://arxiv.org/abs/2410.15847) `[V]`: during training only, randomly
  take each spatial token from either view before the shared "global" blocks; **zero inference cost**, +0.012 AUC
  on CBIS-DDSM (708 exams), +0.006 on CheXpert. Their views are unregistered; with registered pairs the swap is
  better-posed.
- Early channel stacking is the default in 3D multi-parametric models (BrainSegFounder,
  [arXiv 2406.10395](https://arxiv.org/abs/2406.10395) `[V-abs]`; that it stacks the 4 BraTS sequences as input
  channels is from memory, `[unverified]` here). It requires all channels or zero-filling and gives up the
  pretrained RGB patch embed — a poor fit for a DINOv2 stem and 42-64 % partner presence.
- I found no paper using explicit *difference* features between FS and non-FS knee images for classification.

**(c) Attachment.** Pairs available: SAG_FS ↔ SAG non-FS (PD or T1; partner present in roughly 90 % of studies),
COR_FS ↔ COR_T1 (64 %), AX_FS ↔ axial non-FS only if M1 brings those series back. Block 8 input, local
cross-attention with a hard distance mask (the anchor-distance machinery already computes token mm coordinates),
`tanh(g)=0` init. Partner missing → empty key set → residual is zero → the series is processed exactly as today;
train with partner dropout so the unpaired path stays calibrated.

**(d) Cost.** ≈1.03-1.05x (sparse local attention on ≤ 2 pairs).

**(e) Cheapest falsifier (no training of the encoder).** Residual regression, per CLAUDE.md gate #0: from frozen
`zorse` final-layer tokens build, per finding anchor neighbourhood, the pooled product and difference of FS tokens
and their geometrically nearest partner tokens; regress `zorse`'s OOF residual for contusion, fracture and the three
OA labels on it, against a control where the partner tokens come from the *same slot of another study*. If true
partner ≈ shuffled partner, the paired information is already inside the model or not there.
Predicted (if the gate passes): +0.003…+0.008 on contusion/fracture, ≈ +0.001 macro.

**(f) Failure mode.** Mis-registration (patient motion between series; header pose is rigid-scanner, not
anatomy) makes the local window miss; remedy: radius as a learned per-layer scalar initialised at ~4 mm. Second:
it deepens dependence on the non-FS series that are absent in 36-58 % of slots; remedy: partner dropout + M2.

---

### M7 — Per-finding low-rank specialisation of the last block (task-specific LoRA, one forward) `[SPECULATIVE]`

**(a) Mechanism.** The 12 findings want different things from the same tokens (Baker's cyst loses 0.072 without
AX_FS; fracture gains without SAG PD-nonFS). Give each finding (or 4 anatomical groups: ligament, meniscus,
cartilage/OA, fluid/bone) its own low-rank view of the final tokens used as *keys/values* for its query:
`K_f = X + B_f A X`, `B_f = 0` at init. One encoder pass; specialisation happens after it.

**(b) Evidence.** MTLoRA `[V]` — exactly this placement (task-specific rank-4 modules only at stage ends, shared
forward), at 5k images. AnyMC3D `[V]` — one adapter set per task, but paid for with one encoder pass per task,
which the 9 h cap forbids for 12 findings.

**(c)-(d)** Readout B keys only; ≈1.0x.

**(e) Falsifier.** Frozen-encoder retrain of readout B with and without `B_f` (same harness as M4).
Predicted 0…+0.003.

**(f) Failure mode.** It is "per-series heads" in another coat, and that did not replicate (+0.004 fold 0 only).
It earns its place only because it specialises *token-level keys before pooling* rather than pooled vectors.

---

### M8 — Learned-router mixture of LoRA experts (instance-routed) — lowest prior here, not closed

**(a) Mechanism.** N LoRA experts per layer and a gate computed from the token/hidden state (soft or top-k).

**(b) Evidence and what is known to collapse.**
- LoRAMoE [arXiv 2312.09979](https://arxiv.org/abs/2312.09979) `[V-abs]` (router over LoRA experts; a "localized
  balancing constraint" to keep expert groups in use — the constraint detail is from memory); MixLoRA
  [arXiv 2404.15159](https://arxiv.org/abs/2404.15159) `[V-abs]` (top-k router, FFN-block experts); MoLE
  [arXiv 2404.13628](https://arxiv.org/abs/2404.13628) `[V-abs]` (gating over *pre-trained* LoRAs); X-LoRA
  [arXiv 2402.07148](https://arxiv.org/abs/2402.07148) `[V-abs]` (hidden-state gate over pre-trained adapters);
  MoRAL [arXiv 2402.11260](https://arxiv.org/abs/2402.11260) `[V-abs]`; MoE-Adapters
  [arXiv 2403.11549](https://arxiv.org/abs/2403.11549) (CVPR 2024) `[V-abs]`. All LLM / VLM, large or
  multi-task data; **none is a low-data single-task vision result.**
- AdaMix [arXiv 2205.12410](https://arxiv.org/abs/2205.12410) (EMNLP 2022) `[V-abs]`: *random* routing among
  adapter copies during training + weight-averaging them for inference (1.0x cost), with few-shot results. From
  memory it also uses a consistency loss between two random routes `[unverified here]`. It is a regulariser, and in
  this project weight-EMA and ensembling were measured to be substitutes — expect overlap with EMA.
- Collapse remedies on record: load/importance balancing losses (Flex-MoE uses them for the non-specialised
  experts `[V]`); supervising the router with a known index (Flex-MoE's cross-entropy to the combination id `[V]`);
  curriculum — train experts on their own modality first, then the gate (MoME,
  [arXiv 2405.10246](https://arxiv.org/abs/2405.10246), MICCAI 2024 `[V-abs]`); FuseMoE
  [arXiv 2402.03226](https://arxiv.org/abs/2402.03226) (NeurIPS 2024) `[V-abs]` (a modified gating function for
  better convergence); MoMKE (ACM MM 2024, [ACM DL](https://dl.acm.org/doi/10.1145/3664647.3681683)) `[snippet]`
  (train unimodal experts first, then a soft router mixing unimodal and joint representations).

**Routing input used across the literature.** Task id: MTLoRA, Polytropon, Hyperformer, AnyMC3D (task + view id).
Modality / combination id: MoRA, Reza et al., missing-aware prompts, Flex-MoE's S-router. Instance (hidden
state): HydraLoRA, LoRAMoE, MixLoRA, X-LoRA, MoE-Adapters, FuseMoE. In our setting the informative routing
variable (contrast × plane) is *given* and the trained slot embeddings already recover it, so a learned instance
router would mostly spend 4.4k studies rediscovering it; that is why M5 uses the hard route. The version of M8 that
could add something M5 cannot is a router keyed on *content* (e.g. "this slice shows the notch"), which is M3/M7
territory.

**(c)-(f)** Same attachment as M5 with a softmax gate; ≈1.0-1.05x; falsifier = M5's A/B with gate entropy logged
per layer; failure = collapse to one expert → supervise the gate with the contrast id for the first epochs
(Flex-MoE / MoME recipe), which converges to M5.

---

## 2. Answers to the six questions, compressed

1. **Adapter structure.** Shared + specific beats fully independent wherever it was compared at small scale
   (MTLoRA 5k images; Polytropon few-shot; HydraLoRA's A-converges observation). Fully independent per-view adapters
   are evidenced only at ≥ 1.1k-50k volumes per single-task model (AnyMC3D) and without an ablation. Learned
   routers have no low-data vision evidence and a known collapse mode. Compositional (attribute-sum) adapters:
   NLP evidence only; no imaging paper found.
2. **Multi-sequence MRI.** Three camps. (i) Channel stacking: 3D segmentation FMs (BrainSegFounder — stacking is
   from memory) and CNN-era classifiers. (ii) Sequence-blind single-series encoders with late fusion: MRNet
   ([PLOS Med 2018](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699) `[V]`: one CNN
   per series, logistic regression over three probabilities, 1,370 exams); ELNet
   ([arXiv 2005.02706](https://arxiv.org/abs/2005.02706) `[V-abs]`, single plane); MRI-CORE `[V]` (2D slices, no
   sequence conditioning, 110k volumes); Decipher-MR ([arXiv 2509.21249](https://arxiv.org/abs/2509.21249) `[V-abs]`,
   frozen encoder + light decoders; sequence handling not stated in the abstract); Triad
   ([arXiv 2502.14064](https://arxiv.org/abs/2502.14064) `[V-abs]`, 131k volumes, text-constrained autoencoder;
   sequence handling not stated); MST ([arXiv 2411.15802](https://arxiv.org/abs/2411.15802) `[V-abs]`, DINOv2 per
   slice + transformer, knee MRI 1,199 patients). (iii) Sequence embeddings + per-sequence token sets in one ViT,
   with sequence masking: MM-DINOv2 `[V]`, BrainFM-style CLN `[V]`, UniME
   ([arXiv 2604.22177](https://arxiv.org/abs/2604.22177) `[V-abs]`, shared ViT uni-encoder + modality-specific CNN
   encoders). Per-sequence *adapters* inside a shared ViT: only AnyMC3D. Camp (iii) is the one with a like-for-like
   ablation at our data scale, and it favours embeddings + masking over stacking.
3. **Missingness.** See M2. Pattern-indexed parameters fit the statistics and are the shortcut; no paper I found
   tests them under label-correlated missingness.
4. **Token-level exchange.** Mid depth (≈ block 8 of 12), 1-2 exchange points, 4-12 bottleneck tokens; more points
   were worse in the one small-data ablation. See M3/M4.
5. **Paired contrast.** Token-level with shared positions > channel stacking (MM-DINOv2, ChannelViT); no
   difference-feature evidence found; RTF is a zero-cost training-time alternative. See M6.
6. **AnyMC3D follow-ups; LoRA vs partial FT.** No follow-ups/critiques found. LoRA-vs-FT evidence at small scale
   points both ways (Dutt et al. and two snippet-level DINOv3 reports for LoRA; MM-DINOv2 for full FT) and none of
   it is multi-view. Our own `tuco-tuco` control (same pipeline, partial FT instead of LoRA) is a better answer than
   anything published.

---

## 3. Ranking for this data regime

| rank | mechanism | why here | inference | predicted Δ (fold 0 vs matched control) | first test needs training? |
|---|---|---|---|---|---|
| 1 | **M1** slot-free attribute set + random tie-break | 17.4 % of series unused; substitutes merge; embeddings already cluster by contrast | 1.0x (1.21x all series) | +0.002…+0.005 | no (swap test) |
| 2 | **M2** label-independent protocol resampling + distillation; within-pattern AUC | presence predicts labels at 0.584; subset distillation already +0.003; protects against prevalence shift | 1.0x | pooled −0.002…+0.002; within-pattern +0.002…+0.004 | no (two diagnostics) |
| 3 | **M3** mid-encoder query write-back | the only candidate where one series changes how another is encoded; builds on the +0.016 readout | ≈1.03-1.06x | +0.003…+0.008 | yes (10-epoch warm-start A/B) |
| 4 | **M4** multi-depth iterative queries | cheap half of M3; separates "read earlier" from "write back" | ≈1.0x | +0.001…+0.004 | frozen-encoder only |
| 5 | **M5** shared + (contrast ⊕ plane) low-rank deltas | the re-shaped AnyMC3D idea; pairs with M1 for unseen cells | ≈1.0x | +0.001…+0.004 | probes first, then A/B |
| 6 | **M6** geometry-gated paired-contrast exchange | sound radiological mechanism for contusion/fracture; partner missing in 36-58 % of slots | ≈1.03-1.05x | +0.003…+0.008 on 2 labels, ≈ +0.001 macro | no (residual regression) |
| 7 | **M7** per-finding low-rank keys `[SPECULATIVE]` | label-specific slot value is large; close to a non-replicated idea | ≈1.0x | 0…+0.003 | frozen-encoder only |
| 8 | **M8** learned-router MoLE / AdaMix | no low-data vision evidence; route variable is already known | ≈1.0-1.05x | 0…+0.002 | yes |

Deltas are predictions to be held against; one-fold noise here is ~0.004, so only M3 and the label-level part of M6
are predicted to clear the +0.004 promotion gate on their own. M1+M2 are ranked first because their first tests are
free and their mechanism (more data per study, variance reduction, shortcut control) is the kind this project has
seen transfer to the LB; M3 is the highest-ceiling architectural change.

All zero-init designs (M3-M7) allow a **warm-start A/B from the `zorse` fold checkpoints** — ~10 epochs instead of
60 — with a continue-training control. That control is not optional: EMA + more epochs alone can move 0.002.

---

## 4. What I am unsure of — for the Expert to attack

1. **Is there any interference to recover (M5)?** Capacity was null (9 vs 6 blocks). I have no measurement showing
   the shared encoder serves non-FS series worse than it could. If the per-slot probes show none, M5's prior drops
   to ~0 and it survives only as the enabler for M1's unseen cells.
2. **Does the within-pattern AUC move differently from the pooled AUC at all?** If `zorse`'s within-pattern AUC is
   within noise of pooled, the shortcut is small in practice and M2 is insurance, not a gain.
3. **M1's discarded series may be near-duplicates** (T2 vs PD of the same plane). The swap test separates
   "independent information" from "another draw of the same information"; I do not know which it is.
4. **M3 at lr 8e-6 with zero gates** — the realistic outcome of a first run is a gate that never opens. Whether a
   10-epoch warm start is long enough for a new cross-attention to train is unknown; the frozen-encoder M4 harness
   is partly there to de-risk this.
5. **Leave-one-slot-out values are confounded by protocol** (ICYM2I). The label-specific numbers I leaned on
   (Baker's −0.072, Fracture +0.013) are computed on slot-present studies only; a pattern-stratified or
   IPW-corrected version could change which pairs M6 should target.
6. **Offsets.** Every candidate that changes what the model conditions on (especially a pattern-aware M2 arm and
   M1 with new series) may carry a different local→LB offset; none of the local deltas above should be read as LB.
7. **Unverified details** are tagged inline. The ones that carry weight in an argument: AnyMC3D's appendix may
   contain a view-specific ablation my fetch missed; CoPAS per-module ablation numbers; DinoDental / MIDOG LoRA
   numbers (search snippets only); BrainSegFounder channel stacking and AdaMix's consistency loss (memory).
