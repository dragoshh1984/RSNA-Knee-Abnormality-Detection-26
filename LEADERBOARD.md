# Leaderboard — RSNA Knee Abnormality 2026

Metric: macro ROC AUC over 12 labels. CV = 5-fold grouped by **report-text hash**, frozen at
`cache/folds_k5_reporthash.csv` (fold 0 = the baseline kernel's own holdout). Hard cohort:
`cache/hard_cohort_ids.json`, **frozen** (441 studies). Every row states the label-set version
it trained on. Log (CV, public LB) pairs — the offset is measured at **+0.052**, see below.

> ⚠️ **Read the metric column carefully.** Only `kernel-baseline-oof` is a true OOF/CV number.
> Every one of our training runs is a **single-fold holdout (fold 0 only, 881 studies)** — the
> kernel's `main()` has no fold loop, it hard-codes `grp == 0`, so reproducing it gives one fold
> by construction. Per the contract a single-fold result is **not** a result: the package's own
> per-fold means run 0.8307 (fold 1) to 0.8587 (fold 2), **sd 0.0101 across folds** — 5× the seed
> noise. Fold 0 happens to sit near the package's overall mean, but that is luck, not evidence.

> 🔴 **2026-08-17 — OOF AND LB ARE ANTI-CORRELATED ACROSS FAMILIES. CONFIRMED TWICE.**
>
> | submission | OOF | public LB | offset |
> |---|---|---|---|
> | **v2-dino-frozen6 alone** | 0.8486 | **0.915** | **+0.066** |
> | 5-system blend (+v2dino) | **0.8584** (best OOF) | 0.903 | +0.045 |
> | 4-system blend | 0.8530 | 0.895 | +0.042 |
> | ours, 5-fold | 0.8421 | 0.894 | +0.052 |
>
> **The best OOF is the second-worst LB.** Ranking these four by OOF gives almost exactly the
> reverse of ranking them by LB. Adding four baseline-family systems to v2dino *raised* OOF by
> 0.0098 and *lowered* LB by 0.012.
>
> **The offset is a property of the model family and mixes linearly with the blend weights.**
> Predicted for the 5-system blend: 0.2(+0.066) + 0.8(+0.042) = **+0.047**; observed **+0.045**.
> That gives a usable rule: `LB ≈ OOF + Σ wᵢ·offsetᵢ`, so diluting the DINOv2 family with
> anything else is *arithmetically* a bad trade at current offsets.
>
> **Operating rules from here.** (1) Never rank across architecture families on OOF. (2) Ensemble
> only *within* the DINOv2 family until another family's offset is measured. (3) An OOF gain of
> the size stage-2 produces (+0.0015) is below the resolution of what matters — treat it as
> ordering evidence, not as a result. (4) Our best submission is also our cheapest, which is a
> free win in the efficiency track.

| run | date | label set | train | metric (see ⚠️ — fold0 holdout unless stated) | hard | typical | gold-58 | public LB | note |
|---|---|---|---|---|---|---|---|---|---|
| **aye-aye-mpatch-cv5** | 2026-09-12 | LLM v2 | 0.8472 | **CV 0.8085 ± 0.0110** · OOF 0.8083 *(frozen-feature probe, 5 seeds)* | 0.6166 | 0.8232 | – | – | TIPSv2 fusion campaign, phase 1. Frozen **DINOv2-B + TIPSv2-B mean-patch** bank, learned per-triplet gate + per-branch loss 0.5 + branch dropout 0.2. **Δ +0.0131 vs `saola-mpatch-cv5`, 5/5 folds** (paired sd 0.0025); hard +0.0098, typical +0.0135. Gate 0.53 on DINOv2; removing either encoder costs ~0.01. **Probe level only** — frozen encoders + R0 pooling, not a production model. Journal 2026-09-12 |
| **fossa-mpatch-cv5** | 2026-09-12 | LLM v2 | 0.8547 | **CV 0.8082 ± 0.0113** · OOF 0.8080 *(probe)* | 0.6184 | 0.8227 | – | – | Same gate, no per-branch loss / dropout. **Δ +0.0128, 5/5**; **hard +0.0116** (gain reaches the tail). Streams co-adapted: removing either costs ~0.05 |
| axolotl-mpatch-cv5 | 2026-09-12 | LLM v2 | 0.8671 | CV 0.8070 ± 0.0110 · OOF 0.8067 *(probe)* | 0.6217 | 0.8198 | – | – | TIPSv2 FiLM-modulates DINOv2 (identity at init). Δ +0.0116, 5/5; largest hard gain (+0.0149) but highest train AUC, seed sd 0.0010 (2–3× the gates), and without DINOv2 it collapses to 0.599 |
| numbat-mpatch-cv5 | 2026-09-12 | LLM v2 | 0.8371 | CV 0.8032 ± 0.0108 · OOF 0.8029 *(probe)* | 0.6125 | 0.8173 | – | – | Plain concatenation of both mean-patch streams, R0 head (no gate). Δ +0.0078, 5/5 |
| tuatara-mpatch-cv5 | 2026-09-12 | LLM v2 | 0.8332 | CV 0.8027 ± 0.0109 · OOF 0.8025 *(probe)* | 0.6118 | 0.8173 | – | – | Per-stream LN+proj, fixed 0.5 average. Δ +0.0073, 5/5; both streams equally relied on (ablations 0.780 / 0.778) |
| fossa-cls-cv5 | 2026-09-12 | LLM v2 | 0.8605 | CV 0.8081 ± 0.0110 · OOF 0.8078 *(probe)* | 0.6180 | 0.8219 | – | – | CLS streams, learned gate, no per-branch loss. Δ +0.0066 vs `saola-cls-cv5`, 5/5; hard +0.0039 |
| aye-aye-cls-cv5 | 2026-09-12 | LLM v2 | 0.8554 | CV 0.8077 ± 0.0111 · OOF 0.8074 *(probe)* | 0.6178 | 0.8218 | – | – | CLS streams, gate + per-branch loss + dropout. Δ +0.0063, 5/5; hard +0.0037. Gate 0.72 on DINOv2 |
| saola-mpatch-cv5 | 2026-09-12 | LLM v2 | 0.8257 | CV 0.7954 ± 0.0102 · OOF 0.7952 *(probe)* | 0.6068 | 0.8097 | – | – | control: frozen DINOv2-B mean patch token, R0 head |
| saola-cls-cv5 | 2026-09-12 | LLM v2 | 0.8420 | CV 0.8014 ± 0.0111 · OOF 0.8012 *(probe)* | 0.6141 | 0.8162 | – | – | control: frozen DINOv2-B CLS, R0 head. Supersedes `probe-dinov2s-pretrained-R0` (small, 0.7929) as the pretrained-frozen reference |
| TIPSv2 fold-0 screens (not promoted) | 2026-09-12 | LLM v2 | – | fold 0, 5 seeds: vaquita-cls 0.7850 (−0.0084) · numbat-cls +0.0025 · tuatara-cls +0.0011 · axolotl-cls +0.0033 · vaquita-mpatch 0.7919 (+0.0041) | – | – | – | – | below the +0.005 promotion bar. **TIPSv2 alone loses on CLS but wins on mean-patch** vs DINOv2-B. Gate #0: TIPSv2 − DINOv2 residual-R² gap −0.0012 (CLS) / −0.0005 (mpatch) |
| pangolin | 2026-09-12 | LLM v2 | 0.9227 (ep47) | fold 0 holdout **0.8343 @ep37** (47 ep, early stop) | 0.6919 | 0.8460 | – | – | Phase-2 control: **frozen** DINOv2-B (pretrained), window-MIL mlp head only (`--train-only proj,slot_emb,meta_mlp,win_head`), `wmil-mlp-cv5` recipe otherwise. −0.0306 vs the fine-tuned `wmil-mlp-cv5` fold 0 (0.8649) |
| solenodon | 2026-09-12 | LLM v2 | 0.9140 (ep53) | fold 0 holdout **0.8299 @ep43** (53 ep, early stop) | 0.6792 | 0.8409 | – | – | Phase 2: **frozen TIPSv2-B** (pretrained), window-MIL mlp head only, same recipe as `pangolin`. **−0.0044 vs pangolin** (hard −0.0127, typical −0.0051). Started −0.059 at epoch 6 and closed to near-par — TIPSv2 patch tokens are a competitive frozen window-MIL input, weaker on the tail |
| **binturong** | 2026-09-13 | LLM v2 | 0.9564 (ep25) | fold 0 holdout **0.8680 @ep25** (35 ep, early stop) | 0.7516 | 0.8768 | – | – | Phase 3, **fine-tuned fusion**: DINOv2-B + TIPSv2-B window-MIL, last 6/12 blocks of BOTH @ 8e-6, learned per-window gate + per-branch loss 0.5 + branch dropout 0.2, both from pretrained; `wmil-mlp-cv5` recipe otherwise. **+0.0031 vs `wmil-mlp-cv5` fold 0 (0.8649)**; hard +0.0123 (79 studies), typical +0.0021. 0.0009 under the +0.004 promotion bar, inside one-fold seed noise (0.0044) — not promoted. 9/12 labels up (ACL +0.021, Lateral Meniscus +0.017, Contusion +0.011); PF OA −0.017, Baker's −0.014, Medial Meniscus −0.007. Peaked ep25 (control ep33); gate settled 0.35–0.38 on DINOv2. ~2× inference cost, 365 s/epoch, 12.8 k s |
| tarsier | 2026-09-13 | LLM v2 | 0.9576 (ep36) | fold 0 holdout **0.8430 @ep36** (46 ep, early stop) | 0.7086 | 0.8540 | – | – | Phase 3: **TIPSv2-B alone**, window-MIL, last 6/12 blocks fine-tuned @ 8e-6, `wmil-mlp-cv5` recipe otherwise. **−0.0220 vs `wmil-mlp-cv5` fold 0**; hard −0.0308, typical −0.0207; 10/12 labels down (Fracture −0.055, MCL −0.038, Lateral Meniscus −0.033), Effusion +0.007, Contusion +0.003. Weaker standalone backbone than DINOv2-B. Errors decorrelated from the control (mean per-label Spearman 0.776; binturong 0.836): an **equal rank-average of tarsier + `wmil-mlp-cv5` on fold 0 reads 0.8705 (+0.0056)**, above binturong — post-hoc fold-0 diagnostic of a cross-family blend, LB transfer unproven (blends are 0-for-5 on LB). 188 s/epoch, 8.6 k s |
| dugong | 2026-09-13 | LLM v2 | 0.9756 (ep33) | fold 0 holdout **0.8641 @ep33** (43 ep, early stop) | 0.7483 | 0.8728 | – | – | Phase 3: binturong **without** per-branch loss / branch dropout (both encoders fine-tuned, learned per-window gate). **−0.0008 vs `wmil-mlp-cv5` fold 0**; hard +0.0089, typical −0.0019; **−0.0039 vs binturong** on all three cohorts. Gate settled at 0.58 on DINOv2 (binturong 0.35–0.38): without the per-branch losses the gate leans back on DINOv2 and the overall gain disappears. Fold-0 rank-average with the control 0.8762 (binturong 0.8766, tarsier 0.8705) — largely generic 2-model ensembling (≈ +0.0085 measured per extra member), not shown to be TIPSv2-specific. 365 s/epoch, 15.6 k s |
| okapi | 2026-09-13 | LLM v2 | 0.9721 (ep33) | fold 0 holdout **0.8648 @ep33** (43 ep, early stop) | 0.7344 | 0.8750 | – | – | Phase 3: TIPSv2 **FiLM-modulates** DINOv2 per window (identity at init), both encoders fine-tuned, no per-branch loss. **−0.0001 vs `wmil-mlp-cv5` fold 0 (level)**; hard −0.0050, typical +0.0003; **−0.0032 vs binturong, hard −0.0172**. Labels: ACL +0.016, Medial OA +0.010, MCL +0.009; Fracture −0.016, Baker's −0.011. Spearman to control 0.830; fold-0 rank-average with the control 0.8758 (≈ generic ensembling). 365 s/epoch, 15.5 k s |
| **binturong-f2** | 2026-09-13 | LLM v2 | 0.9508 (ep25) | fold 2 holdout **0.8809 @ep25** (35 ep, early stop) | 0.7018 | 0.8942 | – | – | binturong recipe on **fold 2**. **+0.0062 vs `wmil-mlp-cv5` fold 2 (0.8747)** — clears the +0.004 bar; hard +0.0153 (86 studies), typical +0.0061. Side by side with fold 0: overall +0.0031 / **+0.0062**, hard +0.0123 / **+0.0153**, typical +0.0021 / **+0.0061** — same sign on both folds and every cohort. 8/12 labels up (Lateral OA +0.034, Fracture +0.022, Baker's +0.016); ACL −0.009, MCL −0.009 (both were up on fold 0). Gate 0.34 on DINOv2 at best (fold 0: 0.38). **Promoted to 5 folds** (`binturong-f134` running; merge → `binturong-cv5`); submission kit in `NEXT_STEPS_tips_fusion.md`. 13.2 k s |
| **binturong-cv5** | 2026-09-14 | LLM v2 | 0.9434 (in-epoch at best ep, mean of 5 folds) | **CV 0.8662 ± 0.0093** · OOF 0.8658 (rank; raw 0.8614) | **0.7102** | 0.8741 | – | – | **5-fold binturong** (DINOv2-B + TIPSv2-B window-MIL, last 6/12 of both @ 8e-6, learned gate + per-branch loss 0.5 + branch dropout 0.2, seed 2026), merged from `binturong` (f0) + `binturong-f2` + `binturong-f134`. **vs `wmil-mlp-cv5` (CV 0.8620 · OOF 0.8617 · hard 0.7027 · typical 0.8720): CV +0.0042, OOF +0.0041, hard +0.0075, typical +0.0021, 5/5 folds** (+0.0031 / +0.0039 / +0.0062 / +0.0028 / +0.0051; paired sd 0.0014; Nadeau–Bengio corrected t 4.42, p 0.012; Wilcoxon p 0.0625 = the minimum possible at n = 5). Labels 8/12 up (Lateral Meniscus +0.013, Fracture +0.012, Effusion +0.012, ACL +0.009); PF OA −0.007, Synovitis −0.006, MCL −0.004, Medial OA −0.003. Per-study gain small and broad (mean +0.0016, median +0.0013, 51 % helped). Best epochs 18–25; 67.8 k s training. ~2× inference (×5 no-TTA ≈ 3.1 h, +TTA ≈ 7.5 h, projected T4) — accuracy slot only. LB not measured; window-MIL no-TTA offset (+0.076) would put it near 0.942, unverified for this fusion |
| **BLEND 5-system (+ v2-dino-frozen6)** | 2026-08-16 | LLM v2 | – | **OOF 0.8584** (rank-mean of 5 systems) | 0.6512 | 0.8749 | – | **0.903** 🔴 | **best result to date: +0.0054 over the 4-system blend.** Best of all 31 subsets is 0.8590 (v4+v2-res448+v2-dino), i.e. subset choice is worth 0.0006 — not a selection artifact. **Every one of the top 10 subsets contains v2-dino-frozen6.** Cohort figures rank-pooled (`scripts/blend_oof.py`) |
| **v2dinobase ×5 + TTA** 🥇 | 2026-08-17 | LLM v2 | – | **CV 0.8561** (k_eval=10 ⊕ 5% shift, 2 views prob-avg) | – | – | – | **0.923** | **BEST LB. The first local gain that TRANSFERRED**: +0.0027 CV → +0.002 LB, near 1:1. Distinct from the three blend gains that transferred at ≤0 — TTA reduces variance in a nuisance the model already saw jittered in training, rather than adding model diversity. Policy chosen from 19 tricks × 5 folds, re-confirmed on base. **~4.7 h runtime, so accuracy-slot only** — the efficiency metric charges ~156 min for a 0.002 gain worth 144 s |
| **BLEND DINOv2-only (small + base)** | 2026-08-17 | LLM v2 | – | **OOF 0.8613** (rank-mean, 10 members) | 0.6741 | 0.8770 | – | – | **best OOF to date, and it beats the 25-member 5-system blend (0.8584) with 10 members.** Both members are the family with the +0.066 offset, so unlike the 5-system blend nothing dilutes it. Spearman 0.838 between the two — decorrelated despite sharing a backbone family. **Not yet submitted** |
| **v2-dinobase-frozen6** | 2026-08-17 | LLM v2 | 0.9276 (0.8988–0.9568 at best epoch) | **CV 0.8534 ± 0.0102** · OOF 0.8532 | 0.6695 | 0.8618 | – | – | DINOv2-**base**, last 6/12 blocks trainable (42.54M) @ lr 8e-6, 43.43M frozen; recipe otherwise identical to `v2-dino-frozen6`. **Δ +0.0044 vs small, 5/5 folds.** Best single system on OOF. 7.0 h for 5 folds |
| **v2dinobase-phase2-cosine** | 2026-09-08 | LLM v2 | – | **CV 0.8526 ± 0.0084** · OOF 0.8523 | 0.6813 | 0.8689 | – | – | ❌ **NULL (−0.0009 OOF).** Second-phase fine-tune: reload each fold's `v2-dinobase-frozen6` checkpoint, train again with a decay-only cosine schedule at lr_new 3e-4. Looked like **+0.0042 on a 2-seed fold-0 screen with both seeds agreeing** — and was wrong. Per-fold delta is **monotone in starting-checkpoint quality**: +0.0020 from 0.8378 → −0.0034 from 0.8697. It rescues under-trained checkpoints and hurts good ones; a diagnostic, not a technique. Hard cohort +0.0053 (baseline recomputed the same way = 0.6760, **not** the 0.6695 quoted elsewhere). `models/v2dinobase-phase2-cosine/` |
| **DPT neck (m1-attn, 14-run campaign)** | 2026-09-07 | LLM v2 | – | fold-0 2-seed 0.8488 (+0.0007 vs paired control) | 0.6862 | 0.8611 | – | – | ❌ **NEGATIVE, mechanism measured.** DPT decoder **alone** (CLS zeroed) scores **0.8473** — it is a *substitute* for the CLS readout, not an addition, so both paths read the same information. Against its own control the decoder is **−0.0014** (0.8514 with vs 0.8528 without). Cheap single-ingredient arms: a0 +0.0008, a1 +0.0013, a2 −0.0023. **Tap ablation (~1 min/arm) predicted this**: only tap 12 matters, 3/3 arms. Full record in EXPERIMENTS.md 2026-09-07/08 |
| distil-small-lam0.05-5fold | 2026-08-18 | LLM v2 | – | **CV 0.8488 ± 0.0094** · OOF 0.8484 | 0.6652 | 0.8642 | – | – | `v2-dino-frozen6` + report-text distillation (λ=0.05, Qwen3-0.6B `emb_nolang`). **Δ −0.0003, 3/5 folds — FLAT.** Base fold 1 gave +0.0070; small fold 1 gives +0.0001, so the effect is **backbone-dependent, not fold noise**. Decorrelated though (Spearman 0.834 to base, *below* small-to-base 0.838) and lifts the DINOv2 blend 0.8613 → **0.8636**; not shipped, see the transfer note. Hard cohort **+0.0068** vs control while flat overall |
| v2dino-qwencomb-labels | 2026-08-19 | **combined 0.7 published / 0.3 Qwen3-14B** | – | CV 0.8672 ± 0.0088 *(vs its OWN labels — not comparable)* · **gold-58 OOF 0.8534** · full OOF vs published 0.8548 | – | – | – | – | **NEGATIVE.** Identical `v2-dino-frozen6` recipe, only the target values differ (weights held identical, mean 0.7759). Real-target gate **−0.0068 vs control 0.8602** — wrong direction. Label triage had said +0.0188 on gold-57, so better-agreeing labels produced a *worse* model. Provenance logged in-run (`LABEL SET:`) |
| v2radio-v4h (fold 1) | 2026-08-20 | LLM v2 | – | **fold1 holdout 0.8446 @ep22** (control 0.8372, **+0.0074**) · fold0 0.8503 @ep18 partial (+0.0028) | – | – | – | **0.901** 🆕 | NVIDIA **C-RADIOv4-H** (651.6M, 118.06M trainable, last 6 of 32 blocks, full-rank not LoRA), otherwise the `v2-dino-frozen6` recipe. **LB 0.901 beats v2dinosolo's 0.899 while scoring 0.0056 LOWER locally, from the hardest fold** — implied offset **+0.0564** vs DINOv2's +0.0488. First new family to transfer. 6.1 h/fold; folds 2/3/4 not run |
| **v2-dino-frozen6** | 2026-08-16 | LLM v2 | **0.9280** (0.9116–0.9453 at best epoch; gap 0.061–0.097) | **CV 0.8490 ± 0.0095** · OOF 0.8486 | 0.6523 | 0.8607 | – | **0.915** 🔴 | **best single system.** Redesign: DINOv2-small, last 6/12 blocks trainable @ lr 8e-6, 3-slice triplets through the **unmodified** patch embed, attention pooling over triplets, slot embedding + metadata MLP. **Δ +0.0066 vs V0, 5/5 folds**, above the 0.004 floor. Spearman ~0.82 to all four older systems (they sit at 0.898–0.906 with each other) — **decorrelation is the point** |
| **BLEND V0+V4+V1b+V2** | 2026-08-16 | LLM v2 | – | **OOF 0.8530** (rank-mean of 4 systems) | 0.6434 | 0.8697 | – | – | superseded by the 5-system row. All-but-V1a = 0.8528, all six = 0.8518 — the subset choice is worth ~nothing, so this is not a selection artifact |
| v4-slotdrop015-12sl | 2026-08-16 | LLM v2 | – | **CV 0.8450 ± 0.0095** · OOF 0.8447 | 0.6342 | 0.8600 | – | – | V0 + slot dropout p=0.15. Δ +0.0026, **5/5 folds**, NB p=0.014 — below the 0.004 floor, seed-7 confirmation running |
| v2-res448-12sl | 2026-08-16 | LLM v2 | – | CV 0.8446 ± 0.0108 · OOF 0.8443 | 0.6375 | 0.8577 | – | – | V0 at 448 px model+cache. Δ +0.0021, 5/5 folds, below floor |
| v1b-density-18sl-band0208 | 2026-08-16 | LLM v2 | – | CV 0.8438 ± 0.0102 · OOF 0.8435 | 0.6380 | 0.8591 | – | – | V0 with 12→18 slices/slot, band unchanged. Δ +0.0013, 3/5. Coverage saturated (3→12 was +0.021…+0.028) |
| v3-erase025-12sl | 2026-08-16 | LLM v2 | – | CV 0.8417 ± 0.0093 · OOF 0.8413 | 0.6268 | 0.8544 | – | – | V0 + coarse dropout p=0.25. Δ −0.0007, 2/5. **Not overfitting-limited** — val optimum unmoved |
| v1a-extent-12sl-band0595 | 2026-08-16 | LLM v2 | – | CV 0.8291 ± 0.0104 · OOF 0.8289 | 0.6035 | 0.8425 | – | – | V0 with band 0.20–0.80 → 0.05–0.95. **Δ −0.0134, 0/5 folds, tail −0.0300 — REJECTED** |
| kernel-baseline-oof | 2026-08-14 | LLM v2 | – | 0.8486 (vs derived; fold ids n/a) | 0.6133 | 0.8672 | 0.8400 | – | imported OOF of pilkwang baseline: 20 members, dinov2-small 336px/12sl, rank-avg |
| **cv5-12sl-60ep** | 2026-08-14 | LLM v2 | – | **CV 0.8424 ± 0.0093** · OOF 0.8421 | 0.6335 | 0.8590 | 0.8254 | **0.894** | **first real 5-fold CV + OOF (4407 studies).** 12sl/336px/60ep. Beats the package's implied CV 0.8398 on all 5 folds |
| member-44128e3ff3-repro | 2026-08-14 | LLM v2 | – | **0.8367** (fold 0 only) | 0.6387 | 0.8525 | 0.8291 | – | **reproduces shipped member 44128e3ff3 (0.8381) to −0.0014, inside the ~0.002 seed noise floor**; 12sl/336px/60ep, best epoch 29 |
| kernel-baseline-repro-train-12sl | 2026-08-14 | LLM v2 | – | 0.8228 (fold 0 only) | 0.6040 | 0.8372 | 0.8393 | – | our training at the shipped-weights config (12sl, 336px) but only 10 epochs; **still rising at the horizon** |
| kernel-baseline-repro-train-3sl | 2026-08-14 | LLM v2 | – | 0.8015 (fold 0 only) | 0.5958 | 0.8162 | 0.7753 | – | notebook DEFAULT config (3sl, 336px), 10 epochs, recorder-enabled; r224 arm 0.7939 |
| kernel-baseline-repro-train | 2026-08-14 | LLM v2 | – | 0.8014 (fold 0 only) | – | – | 0.7669 | – | superseded by `-3sl` (same config+seed, no per-study preds); r224 arm 0.7922 |
| tamaraw-partial-ep14 | 2026-09-13 | LLM v2 | 0.7451 (ep14, in-epoch) | fold 0 holdout **0.7394 @ep14** (stopped at ep14 of 60 by user decision: underfitting) | 0.5352 | 0.7527 | – | – | 3D lift branch: frozen DINOv2-B PCA-128 tokens of all slot slices lifted to a 32³ canonical grid, 3D CNN, top-16/512 readout, lr 1e-3 OneCycle. **lr-1e-3 reference, NOT a verdict**: train ≈ val (underfit). −0.1255 vs `wmil-mlp-cv5` fold 0 (0.8649), −0.0949 vs frozen `pangolin` (0.8343). Kept for audit: stopping at ep14 was a mistake, not a result (anoa at 2.3e-4 was still on the same plateau at ep14 and climbed past 0.80 later). Full lr-1e-3 rerun queued as `tamaraw` (same config, seed 2026) |
| anoa | 2026-09-13 | LLM v2 | 0.8852 (clean, best ckpt) | fold 0 holdout **0.8169 @ep55** (60 ep, full horizon; last 0.8167) | 0.6545 | 0.8297 | – | – | 3D lift branch: tamaraw with ONLY OneCycle max_lr **2.3e-4** (LR-range-test value, ~4× below 1e-3). Frozen DINOv2-B PCA-128 tokens → 32³ canonical grid → 3D CNN → top-16/512. Plateau ~0.72 to ep14, then climbed through the lr decay (0.77 @ep20, 0.80 @ep31), flat from ep50. **−0.0480 vs `wmil-mlp-cv5` fold 0 (0.8649), −0.0174 vs frozen `pangolin` (0.8343)**; beats pangolin on Lateral Meniscus +0.030 / ACL +0.018, loses most on Effusion −0.075, MCL −0.058, Synovitis −0.056. Single fold, not a verdict; lr-1e-3 rerun + 3e-3 (`markhor`) queued |
| quoll | 2026-09-13 | LLM v2 | 0.8823 (clean, best ckpt) | fold 0 holdout **0.8002 @ep44** (60 ep, patience off; last 0.7990) | 0.6307 | 0.8145 | – | – | 3D-lift branch **no-geometry control**: the SAME frozen DINOv2-B PCA-128 tokens as anoa, per-slot adapter + per-token MLP, top-1.2 % per series → max over slots, lr 8.9e-4 (range-tested). Fast start (0.79 by ep15), flat after ep29. **anoa − quoll = +0.0167** (3.8× the ~0.0044 one-fold noise; above the +0.004 bar; fold 2 NOT launched, awaiting decision). Geometry helps ACL +0.052, Medial Men +0.052, Lateral Men +0.043, Medial/PF/Lateral OA +0.031…+0.037; hurts Effusion −0.050, Synovitis −0.025. **−0.0341 vs frozen `pangolin` (0.8343)**, −0.0647 vs `wmil-mlp-cv5` f0 |
| markhor | 2026-09-13 | LLM v2 | 0.9296 (clean, best ckpt) | fold 0 holdout **0.8417 @ep42** (60 ep, patience off; last 0.8365) | **0.7001** | 0.8507 | – | – | 3D-lift branch: tamaraw with ONLY OneCycle max_lr **3e-3** (the user's higher-lr retry). **Best 3D arm so far: +0.0247 vs anoa (2.3e-4, range-tested), +0.0415 vs quoll, +0.0074 vs frozen `pangolin` (0.8343)**, −0.0233 vs `wmil-mlp-cv5` f0. Hard +0.0456 vs anoa. Contradicts the LR-range reading (see EXPERIMENTS). Ran under an 8 s/60 s GPU duty cycle from ~ep12 for binturong sharing (744 s paused of 6,808 s wall). Single fold, not a verdict |
| tamaraw | 2026-09-14 | LLM v2 | 0.8889 (clean, best ckpt) | fold 0 holdout **0.8074 @ep52** (60 ep, patience off; last 0.8068) | 0.6387 | 0.8225 | – | – | 3D-lift branch: the full lr-**1e-3** run of the original arm (same config and seed as `tamaraw-partial-ep14`, bit-identical to it through ep14). Completes the fold-0 lr sweep: 2.3e-4 → 0.8169, **1e-3 → 0.8074**, 3e-3 → 0.8417. **Not monotonic**: −0.0095 vs anoa, −0.0342 vs markhor, +0.0072 vs quoll, −0.0269 vs frozen `pangolin`. Biggest losses vs markhor: MCL −0.110, Fracture −0.065. One seed per lr, so the dip may be seed noise. Slow climb (0.72 @ep10, 0.78 @ep30, 0.80 @ep40), flat from ep50. The 3D lr decision is unchanged: `markhor` 3e-3 (bongo, markhor-f2). 8 s/60 s GPU duty cycle from ep17 (656 s paused, 82 cycles, 6,653 s wall). Single fold, not a verdict |
| pudu | 2026-09-14 | LLM v2 | 0.8731 (clean, best ckpt) | fold 0 holdout **0.8082 @ep22** (60 ep, patience off; last 0.8052) | 0.6602 | 0.8190 | – | – | 3D-lift branch **no-geometry control at the same lr as markhor**: quoll with ONLY OneCycle max_lr **3e-3** (quoll 8.9e-4). +0.0080 vs quoll (hard +0.0296), so the higher lr helps the control much less than the 3D net (+0.0247). Reached 0.79 by ep10, peaked at ep22, then flat at 0.802–0.806 while train rose to 0.90. **Geometry value at matched lr, markhor − pudu = +0.0334** (hard +0.0398, typical +0.0316, per-study median +0.0097, 56 % of studies helped, 10/12 labels up). That is double anoa − quoll (+0.0167). −0.0261 vs frozen `pangolin`. No duty cycle needed (binturong 415–419 s per epoch). Single fold, not a verdict; fold-2 pair (`markhor-f2`, `quoll-f2` at 3e-3) queued |
| bongo | 2026-09-14 | LLM v2 | 0.9218 (clean, best ckpt) | fold 0 holdout **0.8400 @ep34** (60 ep, patience off; last 0.8206) | 0.6735 | 0.8519 | – | – | 3D-lift branch, **two-change probe on `markhor`**: 16³ readout (stage2 + upsampled stage3, top-128 of 4,096) **+ halved regularisation** (token drop 0.05, slot drop 0.075, grid jitter ×0.5). lr 3e-3, head ×1. **−0.0016 vs markhor** (inside noise, below the +0.004 bar), **hard −0.0266**, typical +0.0012. Per study it is a wash (median +0.0008, 51 % helped). Labels are mixed: Baker's +0.024, ACL +0.013; Fracture −0.025, Medial OA −0.016, PF OA −0.016. Its curve leads markhor early (+0.027 @ep10, +0.012 @ep20) but peaks earlier and drops 0.019 by ep60 (markhor −0.005). Train is higher (0.959 vs 0.933 @ep60), consistent with the halved regularisation letting it overfit sooner. Mean val ep30–60: 0.8272 vs 0.8375. The two changes are not separated. No gain on fold 0, single fold, not a verdict |
| markhor-f2 | 2026-09-14 | LLM v2 | 0.8689 (clean, best ckpt) | **fold 2** holdout **0.8250 @ep55** (60 ep, patience off; last 0.8248) | 0.5990 | 0.8397 | – | – | 3D-lift branch, **fold-2 confirmation of `markhor`** (identical config: lr 3e-3, head ×1, top-16/512, seed 2026). **−0.0167 below its own fold 0 (0.8417)**, although fold 2 is the easy fold for the 2D models (wmil 0.8747, +0.0098 over its fold 0). **−0.0497 vs `wmil-mlp-cv5` fold 2** (fold 0 gap −0.0233), −0.0447 vs `v2-dinobase-frozen6` fold 2. Hard 0.5990 vs wmil 0.6865. All 12 labels below wmil; Baker's −0.156 (0.766, 225 positives), ACL −0.073, Medial Meniscus −0.071, MCL −0.066. Error correlation with wmil 0.902 (fold 0 0.883). It fit slower than fold 0: stalled at 0.75–0.76 from ep3 to ep14 with head grad norms ~30 % lower, train 0.855 vs 0.933 @ep60, final loss 0.405 vs 0.360, val loss lowest at ep53, so it underfit on this fold. Fold-0/2 mean 0.8334. The fold-2 geometry value waits for `quoll-f2` (running). Ran in parallel with kagu, no GPU duty cycle |
| kagu | 2026-09-14 | LLM v2 | 0.9275 (clean, best ckpt) | fold 0 holdout **0.8429 @ep43** (60 ep, patience off; last 0.8370) | 0.7076 | 0.8528 | – | – | 3D-lift branch: **markhor with ONLY the 16³ readout** (stage2 + upsampled stage3, top-128 of 4,096), markhor's full regularisation, lr 3e-3, head ×1, seed 2026. Splits bongo. **+0.0012 vs markhor** (below the +0.004 bar), hard +0.0075, typical +0.0021. Per study it is slightly positive (median +0.0026, 52 % helped). Its plateau is a touch higher and steadier: mean val ep30–60 0.8389 vs 0.8375, 33 vs 29 epochs ≥ 0.835, last 0.8370 vs 0.8365. Train curve is the same as markhor's. Labels: Baker's +0.027, Synovitis +0.020, Effusion +0.017, MCL +0.013; Fracture −0.044, Lateral OA −0.010. Baker's up and Fracture down match bongo, so that pattern belongs to the readout; bongo's hard −0.027 came from the halved regularisation. The menisci/ACL small-structure mechanism is not where the change shows (Medial Meniscus −0.005, ACL −0.003). −0.0221 vs `wmil-mlp-cv5` f0. Single fold, not a verdict |
| quoll-f2 | 2026-09-14 | LLM v2 | 0.8887 (clean, best ckpt) | **fold 2** holdout **0.8191 @ep31** (60 ep, patience off; last 0.8144) | 0.6017 | 0.8358 | – | – | 3D-lift branch, **fold-2 no-geometry control** at lr 3e-3 (pudu's config; the name quoll-f2 was set by the queue rule). +0.0109 over pudu on fold 0 (0.8082), so like the 2D systems it scores higher on fold 2. **Fold-2 geometry value, markhor-f2 (seed 2026) − quoll-f2 = +0.0059** (hard −0.0028, typical +0.0039, per-study median −0.0001, 50 % helped) vs **+0.0334 on fold 0**. Structural labels still gain (Lateral Meniscus +0.057, PF OA +0.036, ACL +0.033, Contusion +0.028); Baker's −0.105, Effusion −0.028, Synovitis −0.013 lose. That seed-2026 3D run underfit fold 2. The second seed `markhor-f2-s2` (running) left the plateau early and was at 0.8499 @ep35. −0.0556 vs `wmil-mlp-cv5` f2. Fast rise (0.806 @ep10), val loss lowest at ep17, flat at 0.815 after ep30. Ran in parallel with kagu / s2, 58.8 s per epoch. One seed per arm, not a verdict |
| markhor-f2-s2 | 2026-09-14 | LLM v2 | 0.9097 (clean, best ckpt) | **fold 2** holdout **0.8522 @ep36** (60 ep, patience off; last 0.8390) | 0.6568 | 0.8662 | – | – | 3D-lift branch: **seed replicate (2027) of markhor-f2**, identical config. It tests the variable-plateau hypothesis and is **not part of the seed-2026 cv5 package**. It left the 0.75 plateau at ep10–14 (0.8145 @ep14 vs 0.7618 for seed 2026), with stage3 grad norms 2–3.5× seed 2026's from ep10 (0.0052 vs 0.0015 @ep14) and similar head grads. **+0.0272 over seed 2026** (0.8250). **s2 − quoll-f2 = +0.0331** (hard +0.0551, typical +0.0303, per-study median +0.014, 57 % helped, 11/12 labels up) vs seed 2026 +0.0059 and fold 0 +0.0334. **−0.0225 vs `wmil-mlp-cv5` f2**, the same as markhor f0's −0.0233. So the fold-2 dip was seed variance in plateau escape. Rank-averaging the two seeds gives 0.8575 (hard 0.6381); between-seed prediction Spearman is 0.727. Two seeds on one fold |
| margay | 2026-09-14 | LLM v2 | 0.8365 (clean, best ckpt) | fold 0 holdout **0.8078 @ep53** (60 ep, patience off; last 0.8075) | 0.6632 | 0.8192 | – | – | 3D-lift branch diagnostic: **pangolin's window-MIL readout (op-for-op, parity PASS) on the frozen PCA-128 token cache**, pangolin recipe (batch 4, slot drop 0.2, fp16 train), OneCycle max_lr **1.41e-4** (LR-range median). **−0.0265 vs `pangolin`** (same readout on 768-d tokens; hard −0.0287), **−0.0004 vs `pudu`** (per-token readout on the same PCA-128 tokens). The tentative reading is that PCA-128 token loss is ~0.026 and readout loss ~0. It is underfit (train 0.817 @ep60, val flat from ep40), and the range-test lr under-picked every lift3d arm, so the reading waits for `zorilla` (same at 3e-3) and uses the better of the two. Labels vs pangolin: Medial Meniscus −0.055, Medial OA −0.052, Lateral Meniscus −0.040; Fracture +0.004, Effusion −0.003. 19 fp16 skipped steps (pangolin rate). Relaunched cleanly after a report-bug crash at ep8. Single fold, not a verdict |
| **markhor-cv5** | 2026-09-14 | LLM v2 | – | **CV 0.8348 ± 0.0132** (5 folds: 0.8417 / 0.8128 / 0.8522 / 0.8292 / 0.8382) · OOF(rank) 0.8346 | 0.6583 | 0.8495 | – | **0.899** (offset +0.064; +diag3 TTA 0.899; blend w 0.2 into binturong ×5 0.938 vs binturong alone 0.939: the local +0.0059 did NOT transfer, 4th cross-family blend) | **3D-lift branch, first 5-fold system: markhor** (frozen DINOv2-B PCA-128 tokens → 32³ canonical grid → 3D CNN → top-16/512; lr 3e-3). **Package = training-signal stall rule applied**: seeds f0 2026, f1 2027, f2 2027 (rule applied post hoc), f3 2027, f4 2026. **−0.0272 vs `wmil-mlp-cv5`** (5/5 folds below; hard −0.047) and **−0.0314 vs `binturong-cv5`** (hard −0.057). Residual correlation 0.856 with wmil, 0.864 with binturong. **OOF blend with binturong-cv5** (per-fold rank average): w 0.1 +0.0037 · w 0.2 **+0.0059** (5/5 folds, hard −0.0008) · w 0.3 **+0.0066** (5/5 folds, hard −0.0044) · w 0.5 +0.0031. Weights chosen on the same OOF; cross-family blends have not transferred to LB before (see CLAUDE.md governing facts). Checkpoints: `models/markhor-cv5/checkpoints.json` |
| markhor-cv5-f2seed2026 | 2026-09-14 | LLM v2 | – | CV 0.8294 ± 0.0102 · OOF(rank) 0.8289 | 0.6478 | 0.8439 | – | – | Transparency variant of markhor-cv5: **fold 2 on seed 2026** (the stalled run, 0.8250). Folds 1 and 3 have no finished seed-2026 run (stopped at ep14 by the stall rule), so "seed 2026 on every fold" cannot be built; this is the only fold where the post-hoc seed choice changes the package. −0.0054 CV vs the package. Blend with binturong-cv5: w 0.3 +0.0058 (5/5 folds). Not the package |
| **certainty_soft-wmil-full** | 2026-09-16 | **Qwen3.8-27B rubric grades + certainty** (frozen prompt 3d6c9fef; 12,427 unmentioned cells masked) | 0.9617 (ep30) | in-sample fold-0 0.8129 @ep30 — NOT held out (full-data run; monitor on the OLD labels) | – | – | – | **0.892** | **VERDICT RUN: the label direction is closed.** Full-data ×1, average of epochs 22–30, 6,312 s; identical recipe/seed to `wmil-full-avg22-30` (LB 0.935). **LB −0.043, far outside the pre-registered <0.931 "does not transfer" band.** Gold label-level said 0.8591 vs v2 0.8700 with a CI spanning zero — i.e. the 57-study check could not predict a −0.043 LB move. Extraction was clean (0 parse failures, κ 0.810 vs v2, monotone ladders), so this is the labels, not the reading: rubric definitions cut training positive mass 0.3491 → 0.1561 mean. Package path check max \|Δp\| 1.5e-5, Spearman 1.000000 |
| **bharal-wmil** | 2026-09-17 | LLM v2 | 0.9172 @ep15 | fold 0 holdout **0.8666 @ep15** (stopped ep25, last 0.8588) | 0.7286 | 0.8774 | – | – | **Query-token campaign (NEXT_STEPS_queries.md), row A anchor × join add, wmil base: +0.0017 vs control 0.8649 — 0.0003 short of the +0.002 gate, inside the ~0.002 fold-0 noise floor: inconclusive, not negative.** 12 finding queries with learned 3D anchors (anatomical init) + σ over all series' patch tokens; α zero-init → −0.052 at best epoch. Mechanism checks: coordinate-permutation control **0.8449 (−0.0217, 3 seeds ±0.0003)** → the anchors are used; slot-permutation 0.8666 (±0.0000) → slot identity on the keys is ignored. σ learned as predicted: ACL 7.3, MCL 8.1, OA/menisci 9–10, Baker's 11.7 mm vs effusion 34, synovitis 29, contusion 43, fracture 50 mm (init 15 / 40); anchors moved ≤ 1.4 mm. Next: `steenbok-wmil` (same block, no anchors) decides whether the +0.0017 is anatomy or attention pooling |
| **steenbok-wmil** | 2026-09-17 | LLM v2 | 0.9462 @ep21 | fold 0 holdout **0.8641 @ep21** (stopped ep31, last 0.8544) | 0.7425 | 0.8736 | – | – | **Query-token row D (free = same block, no anchors) × add, wmil base: −0.0008 vs control 0.8649 — but the gate never opened: α = 0.0004 at the best epoch (bharal's reached −0.052), so the block contributed nothing and this run is effectively the base re-run under a perturbed trajectory: it MEASURES the fold-0 noise floor (≈0.001) rather than testing the anchor-free query.** Slot-permutation control 0.8641 exactly (block inert). Reading of A vs D: with anchors the query logit carries a consistent signal from step 1 and α opens; without them the logit is noise and the zero-init gate stays shut (the zero-init trap). D's honest test is `wisent-wmil` (replace join, no gate) / `kea-wmil` (reweight); an `--xv-lq-alpha-init 0.05` rerun of steenbok is the cheap follow-up |
| **tahr-wmil** | 2026-09-17 | LLM v2 | 0.9649 @ep26 | fold 0 holdout **0.8673 @ep26** (stopped ep36) | **0.7537** | 0.8776 | – | – | **Query-token row C (7 anchored compartment queries, hard finding→compartment table from 733343) × add, wmil base: +0.0024 vs control 0.8649 — FIRST GATE-CLEARER (+0.002 gate); hard cohort 0.7537 vs bharal 0.7286.** α −0.062 at best epoch. Coordinate-permutation control 0.8539 (−0.0134, seeds 0.8530/0.8528/0.8559); slot-permutation +0.0000 (slot identity ignored, as in bharal). σ learned: notch 6.8, lateral 7.9, PF 8.4, medial 9.1, posterior 11.0 mm vs capsule 32.5, marrow 44.0 (init 15 / 40); anchors moved ≤ 1.2 mm. Promotion → fold 2 (`tahr-wmil-f2`, control 0.8747) pending the user's go |
| **dikdik-wmil** | 2026-09-17 | LLM v2 | 0.9752 @ep33 | fold 0 holdout **0.8648 @ep33** (stopped ep43, last 0.8611) | 0.7275 | 0.8748 | – | – | **Query-token row B (6×12 factorised per-series queries, 2D, no coordinates) × add, wmil base: −0.0001 vs control 0.8649 — null.** Gate opened (α −0.060) and attention is sharply peaked within each series (attn_max 0.90), so the block was engaged and simply added nothing; slot-permutation control −0.0009 (slot embedding on the query barely used). Completes the wmil additive row: anchored rows +0.0017 (A) / +0.0024 (C, gate ✓) vs unanchored 0.0000 (B) / −0.0008 (D, inert) — on this base, per-finding 3D anchoring is what carries the signal, not extra attention capacity |
| **bharal-cls** | 2026-09-17 | LLM v2 | 0.9272 @ep15 | fold 0 holdout **0.8690 @ep15** (stopped ep25, last 0.8628) | 0.7378 | 0.8792 | – | **0.924** | **Query-token row A (12 finding queries, learned 3D anchors + σ, anatomical init) × add on the CLS base: +0.0185 vs control 0.8505 — GATE CLEARED by 9×; above every window-MIL arm so far (wmil control 0.8649, bharal-wmil 0.8666, tahr-wmil 0.8673) and closes the cls→wmil gap (−0.0144) and then some.** α −0.070. Coordinate-permutation control 0.8404 (−0.0286; seeds 0.8388/0.8408/0.8416); slot-permutation +0.0000. σ: ACL 8.6, MCL 8.4, PF 8.5, menisci/OA 9.5–9.9, Baker's 11.1 vs effusion 31.9, synovitis 32.1, contusion 32.0, fracture 42.5 mm; anchors moved ≤ 1.2 mm. Pair reading: the classifier had no spatial readout, so the anchored queries give it one — the same lever window-MIL pulled; caveat: single fold, cls starts 0.014 lower (headroom). Fold 2 (`bharal-cls-f2`, control 0.8697) pending the user's go |
| **steenbok-cls** | 2026-09-17 | LLM v2 | 0.9561 @ep22 | fold 0 holdout **0.8490 @ep22** (stopped ep32, last 0.8460) | 0.7000 | 0.8610 | – | – | **Query-token row D (free, no anchors) × add on the CLS base: −0.0015 vs control 0.8505; gate inert again (α 0.0007, attn_max 0.0001 = uniform attention) — a second base re-run, not a test of the anchor-free query.** Slot-permutation control exactly 0.0. Two inert D runs (wmil −0.0008, cls −0.0015) bracket the fold-0 noise floor at ~0.001–0.002 |
| **tahr-cls** | 2026-09-17 | LLM v2 | 0.9253 @ep16 | fold 0 holdout **0.8621 @ep16** (stopped ep26) | 0.7145 | 0.8753 | – | – | **Query-token row C (7 anchored compartment queries, hard table) × add on the CLS base: +0.0116 vs control 0.8505 — gate cleared 6×, but BELOW bharal-cls's 0.8690 (12 per-finding anchors), reversing the wmil ordering where compartments won (0.8673 vs 0.8666).** α −0.071. Coordinate-permutation control 0.8391 (−0.0230, seeds 0.8387/0.8382/0.8404); slot-permutation 0.0000. σ: notch 7.3, patellofemoral 8.4, lateral 8.5, medial 9.5, posterior 11.5 vs capsule 29.9, marrow 40.3 mm; anchors moved ≤ 1.1 mm. Reading: on a base with no spatial readout at all, per-FINDING anchors beat per-compartment ones (+0.0069) — tying 12 findings to 7 places costs resolution |
| **kudu-cls** | 2026-09-17 | LLM v2 | 0.9531 @ep20 | fold 0 holdout **0.8502 @ep20** (stopped ep30) | 0.6818 | 0.8639 | – | – | **MECHANISM CONTROL for "does the model localise on its own?" — bharal-cls with `--xv-lq-anchor-init random` (anchors uniform in ±35 mm, one shared radius). VERDICT: NO. In 30 epochs the anchors moved 0.08 mm on average (max 0.23) and their mean distance to the anatomical positions went 38.8 → 38.7 mm; α stayed at 0.0008, attention max 0.0012 (uniform). Score 0.8502 ≈ control 0.8505, and both eval-time controls are exactly 0.0 (inert block).** So bharal-cls's +0.0185 rests on the anatomy WE supplied from discussion 733343, not on anatomy the model discovered. What it does learn unsupervised, given the anchors: the radii (ACL 15 → 8.6 mm), which series to read, and the token pattern inside a window |
| **gaur-cls** | 2026-09-17 | LLM v2 | 0.9380 @ep18 | fold 0 holdout **0.8683 @ep18** (stopped ep28) | 0.7307 | 0.8796 | – | – | **MECHANISM CONTROL: bharal-cls with `--xv-lq-anchor-init frozen` — anchors AND radii never train (verified: max shift 0.0 mm, σ still exactly 15/40).** 0.8683 vs trainable bharal-cls 0.8690 = **−0.0007, inside the ~0.001 noise floor: the learned refinement is worth nothing.** +0.0178 over control 0.8505, α −0.074 (the gate opens normally). With `kudu-cls` (random anchors, inert, 0.8502) this closes the trio: the hand-written anatomy from discussion 733343 carries the whole effect — the model exploits a correct spatial prior but neither discovers one nor improves one |
| **bharal-cls-cv5** | 2026-09-18 | LLM v2 | 0.9272–0.938 per fold | **CV 0.8691 ± 0.0072** (0.8690 / 0.8587 / 0.8811 / 0.8668 / 0.8700), OOF(rank) 0.8688 | 0.7062 | 0.8760 | – | **0.939** | **ANCHORED QUERY TOKENS ×5 on the CLS base — the first system in the project to beat window-MIL on honest 5-fold CV: +0.0071 vs `wmil-mlp-cv5` 0.8620 (OOF 0.8688 vs 0.8617), and +0.0157 vs its own control `v2-dinobase-frozen6` 0.8534, 5/5 folds (+0.0114…+0.0209).** Best epochs 15–22. Hard cohort 0.7062 vs wmil 0.7027. Merged from `bharal-cls` (f0) + `-f12` + `-f34` via `wmil_merge_folds.py`. Fold 0 alone scored **LB 0.924** (56302512) vs the window-MIL single fold 0.918. Mechanism (fold 0): coord-permutation −0.0286, slot-permutation 0.0000; the gain is the ANATOMY TABLE, not learned localisation (`kudu-cls` random anchors inert, `gaur-cls` frozen anchors −0.0007). TTA is refused for anchored arms, so the LB bar is window-MIL ×5 **no-TTA 0.938** (0.942 with TTA) |
| **blend-bharal-wmil** | 2026-09-18 | LLM v2 | – | **OOF(rank) 0.8789** at w_wmil=0.4 (per fold 0.8814 / 0.8673 / 0.8896 / 0.8761 / 0.8811) | – | – | – | **0.945** 🥇 | **NEW PROJECT BEST.** Rank-mean of `bharal-cls-cv5` (0.8688) and `wmil-mlp-cv5` (0.8617), 10 members, no TTA. +0.0101 OOF over the better member, 5/5 folds, 12/12 labels; residual correlation 0.866. LB 0.945 vs 0.942 (wmil ×5 + TTA), 0.939 (bharal ×5), 0.938 (wmil ×5 no-TTA). Blend offset +0.066. First cross-family blend here to transfer — because the members were of near-equal strength, so the mechanism was variance reduction, not diversity |
| **potoroo-lr3e4** | 2026-09-18 | LLM v2 | 0.9321 @ep25 | fold 0 holdout **0.8511 @ep25** (stopped ep35) | 0.6809 | 0.8649 | – | – | **CNN campaign, arm 1: `efficientnet_b3` (10.1 M) at stride-16 (441 tokens) under the EXACT window-MIL recipe, full fine-tune @ lr 3e-4. −0.0138 vs the DINOv2 control 0.8649.** First confound-free CNN-vs-ViT comparison in this project: the old baseline's 0.8424 also differed in slices (12 vs 24), resolution and readout, so it could not separate encoder from readout. Now it can: the modern readout lifts efficientnet_b3 from 0.8424 to 0.8511 (+0.0087), and DINOv2 still leads by 0.0138 — **so the readout explained about 39 % of the old gap and the ENCODER the rest.** Hard cohort 0.6809 is well below the control's 0.7027. Second LR (1e-3) running before any verdict |
| **potoroo-lr1e3** | 2026-09-18 | LLM v2 | 0.9284 @ep41 | fold 0 holdout **0.8496 @ep41** (stopped ep51) | – | – | – | – | **CNN campaign, arm 1 second learning rate: `efficientnet_b3` full fine-tune @ lr 1e-3. −0.0153 vs the DINOv2 control 0.8649, and −0.0015 vs the 3e-4 run — so 3e-4 is the better of the pair and the CNN deficit is NOT a learning-rate artefact.** Pair verdict: best CNN 0.8511 vs DINOv2 0.8649; the ≥0.860 acceptance bar is missed by 0.009 at both learning rates |
| **bharal-cls-ema** | 2026-09-18 | LLM v2 | – | fold 0 holdout **0.8770 @ep16** (stopped ep26) | – | – | – | – | **WEIGHT EMA (θ_ema = 0.999·θ_ema + 0.001·θ) on the exact bharal-cls fold-0 config — one flag added, same seed, same split: 0.8770 vs 0.8690 = +0.0080.** The EMA weights beat the live weights in **23 of 26 epochs**, mean +0.0092, max +0.0205; at the best epoch live was 0.8648 and EMA 0.8770. Costs nothing at inference (the EMA copy IS the shipped checkpoint) and nothing in training but one extra eval pass per epoch. **This is the half of the 0.945 blend, so it is the cheapest upgrade path we have.** One fold, one seed — 5-fold repeat needed before it is a result |
| **grison** | 2026-09-19 | LLM v2 | 0.9440 @ep34 | fold 0 holdout **0.8617 @ep34** (stopped ep44, last 0.8566) | 0.7211 | 0.8739 | – | – | **CoAtNet-1 rmlp (conv stages + relative self-attention; Dai et al. 2021), `img_size=336`, lr_enc 1e-4, weight EMA** (live 0.8523 at best → EMA +0.0094). **Second CNN-family arm past the 0.860 bar**; −0.0032 vs control 0.8649, −0.0027 vs ConvNeXt V2 tiny (0.8644). Fastest early learner in the lane (0.7754 @ep5 vs V2's 0.7418), then fell behind V2 from ep15; peaked later (ep34). 41 M params, ~27.8 GB training memory (runs alone). 3.1 h. Correlation needs 5 folds |
| **colocolo** | 2026-09-19 | LLM v2 | 0.9358 @ep34 | fold 0 holdout **0.8400 @ep34** (stopped ep44, last 0.8346) | 0.6696 | 0.8529 | – | – | **ConvNeXt-nano (15 M, supervised in12k), lr_enc 1e-4, weight EMA** (live 0.8308 at best → EMA +0.0092). The capacity floor. **−0.0199 vs ConvNeXt V1 tiny (0.8599, 28 M, same supervised pretraining family, same lr)** — halving capacity costs ~0.02, so the task IS capacity-sensitive going down from tiny. −0.0249 vs control 0.8649. Below the 0.860 bar. 1.0 h (~2× faster per epoch than tiny) |
| kaluta | 2026-10-04 | LLM v2 | 0.9203 @ep15 (in-epoch) | fold 0 holdout **0.8791 @ep15** (early stop ep25, last 0.8764) | 0.7401 | 0.8915 | – | – | **`zorse` + the user's scheduled slice augmentation** (triplet-centre jitter ±3 slices from epoch 1; eval unchanged). vs `zorse` fold 0 (0.8778 / hard 0.7354 / typical 0.8897): **+0.0013 peak (≈ seed noise 0.002), +0.0047 hard, +0.0018 typical**; bar 0.8828 NOT met. What it does change: a FLATTER PLATEAU, mean val ep15–24 **0.8787 vs 0.8749** (+0.0038), as train runs ~0.008 lower and the train−val gap ~0.010–0.014 narrower from ep13 on. Sweep continues: `pademelon` ±2, `tammar` ±5 |
| pika | 2026-10-05 | LLM v2 | 0.9330 @ep18 | fold 0 holdout **0.8771 @ep18** (early stop ep28, last 0.8663) | 0.7425 | 0.8878 | – | – | **`zorse` with the centre slice copied into all 3 channels** (`--mono-slice`, train and eval) instead of the (k−1, k, k+1) triplet; otherwise the exact zorse fold-0 command. vs `zorse` fold 0 (0.8778 / hard 0.7354 / typical 0.8897): **−0.0007 peak (inside the ~0.002 noise), +0.0071 hard, −0.0019 typical**; gap at best 0.0559 vs 0.0506. Fold 0, one seed: the neighbouring-slice channels are not measurably used. Not promoted (no gain to promote). |
| zebu | 2026-10-05 | LLM v2 | 0.7770 @ep1 | fold 0 holdout 0.7265 @ep1 — **COLLAPSED, killed at ep3** (val 0.5695 / train 0.5958 vs zorse ep3 0.7775 / 0.8037) | – | – | – | – | **VOID (plumbing), not a verdict.** zorse + grouped series adapters (factor-LoRA r8 a16, plane+contrast B on the 9 trainable blocks), adapter lr A 1e-4 / B x16 = 1.6e-3 (scale 5.66). Forensics on the ep1 checkpoint: the adapters already shift every wrapped layer's output by 3-13% (‖ΔWx‖/‖Wx‖) after one warm-up epoch; grad norm fell to 0.3 vs zorse ~4. Rerun at 10x lower adapter lr = `dorcopsis`. |
| reedbuck | 2026-10-05 | LLM v2 | 0.9265 @ep14 | fold 0 holdout **0.8778 @ep14** (early stop ep24 at patience 10, last 0.8708-ish) | 0.7386 | 0.8889 | – | – | **zorse on EVERY series** (NEXT_STEPS_series_adapters.md): all-series cache (24,371 series, 4,241 never used before), plane+contrast tag embeddings instead of slot embeddings, cell-mean readout, training cap 6 series/study/step, eval on all series; no adapters. vs `zorse` fold 0 (0.8778 / hard 0.7354 / typical 0.8897): **±0.0000 peak, +0.0032 hard, −0.0008 typical**. Stratified (plan §5): studies that GAINED series (420 in fold 0) 0.8677 vs zorse 0.8682 (−0.0005); studies with no extra series (461) 0.8828 vs 0.8820 (+0.0008) — the extra series add nothing measurable where they exist. Fold 0, one seed. Patience-20 rerun queued as `petaurus`. |
| dorcopsis | 2026-10-06 | LLM v2 | 0.9095 @ep18 | fold 0 holdout **0.8791 @ep18** (patience 20, stopped ep38, last 0.8682) | 0.7351 | 0.8909 | – | – | **zebu redone at 10x lower adapter lr**: zorse + grouped series adapters (factor-LoRA r8 a16, per-plane + per-contrast B on the 9 trainable blocks, adapter lr 1e-5 / B x16), patience 20, collapse watchdog. vs `zorse` fold 0 (0.8778 / hard 0.7354 / typical 0.8897): **+0.0013 peak (inside the ~0.002 noise), −0.0003 hard, +0.0012 typical**; gap at best 0.0303 vs 0.0506 — the adapter run overfits more slowly (ep25: 0.8787 vs zorse 0.8695). Adapter B RMS at best ~0.012 for all six groups (vs zebu 0.005 at ep2 before collapse). **PROMOTED (user rule: within noise of zorse) -> dorcopsis-f1..f4 -> dorcopsis-cv5 -> solo submission chain.** |
| **dorcopsis-cv5** | 2026-10-06 | LLM v2 | – | **CV 0.8797 ± 0.0075, OOF(rank) 0.8794** (per fold 0.8791 / 0.8684 / 0.8921 / 0.8798 / 0.8793, best epochs 18/18/22/23/25) | **0.7272** | **0.8926** | – | – | **zorse + grouped series adapters (factor-LoRA r8 a16, lr 1e-5 / B x16), patience 20, 5 folds.** vs `zorse-cv5` (CV 0.8772 ± 0.0082, OOF 0.8768, hard 0.7172, typical 0.8914): **+0.0025 CV, +0.0026 OOF, +0.0100 hard, +0.0012 typical, 5/5 folds improved** (+0.0014/+0.0032/+0.0013/+0.0039/+0.0029). Paired over folds: t=4.9 (df 4); Nadeau–Bengio-corrected t≈3.3, p≈0.03. One seed per arm. Patience 20 vs zorse's 10 is NOT a confounder: replaying each dorcopsis curve with patience 10 selects the identical best epoch and score on 5/5 folds (it only cost +10 epochs/fold). Adapter submission chain fired 20:38 (pre-registered LB = 0.8794 + 0.0662 = 0.9456). **LB 0.943 (56887588) = zorse ×5 solo; offset +0.0636 vs zorse +0.0662.** |
| huemul | 2026-10-07 | LLM v2 | 0.9318 | fold 0 only: **0.8816 @ep24** (stopped ep34, patience 10) | 0.7407 | 0.8942 | – | – | **dorcopsis + slice jitter ±3 from epoch 1.** vs dorcopsis f0 0.8791 (+0.0025), zorse f0 0.8778 (+0.0038), kaluta (zorse+jitter) 0.8791 (+0.0025). Led dorcopsis at matching epochs from ep12 to the end; flatter plateau (0.880–0.882 over ep16–24 while dorcopsis peaked at ep18 and fell). Below the +0.004 promotion bar, above ~0.002 seed noise: user's call. |
| **huemul-cv5** | 2026-10-08 | LLM v2 | – | **CV 0.8817 ± 0.0083, OOF(rank) 0.8814** (per fold 0.8816 / 0.8686 / 0.8945 / 0.8804 / 0.8836, best epochs 24/26/27/18/24) | **0.7199** | **0.8958** | – | – | **dorcopsis + slice jitter ±3 from epoch 1, 5 folds.** vs `dorcopsis-cv5` (CV 0.8797, OOF 0.8794, hard 0.7272, typical 0.8926): **+0.0020 CV, +0.0020 OOF, −0.0073 hard, +0.0032 typical, 5/5 folds ≥ 0** (+0.0025/+0.0002/+0.0024/+0.0006/+0.0043). Paired t=2.73 (df 4); Nadeau–Bengio-corrected t≈1.82 (p≈0.14) — not significant, one seed per arm. Gain is on the typical cohort; the hard cohort is WORSE. Consistent shape on every fold: later, flatter peak and smaller train/val gap. vs zorse-cv5: +0.0046 OOF. Promotion chain (solo→TTA→TRI) fired at merge 08:10. **LB SOLO 0.944 (56938888) = +0.001 vs dorcopsis solo 0.943; offset +0.0626 vs +0.0636. TTA 0.945 (56939004). TRI 0.947 (56939552) = ties best.** |
| shapo | 2026-10-07 | LLM v2 | 0.9494 | fold 0 only: **0.8678 @ep14** (stopped ep24) | 0.7187 | 0.8809 | – | – | **dorcopsis recipe on DINOv3-B @384** (`vit_base_patch16_dinov3.lvd1689m --encoder-img 384`, 24x24 tokens). vs dorcopsis f0 0.8791: **−0.0113** (hard −0.0164). Fits much faster (train 0.95 @ep14 vs 0.91 @ep18), peaks 4 epochs earlier, gap 2.7x. Old 336 px DINOv3 (CLS family) was −0.021: the token-pitch fix halves the deficit, overfitting remains. First run = measurement; next formulation: fewer unfrozen blocks / lower encoder lr. |
| shou | 2026-10-07 | LLM v2 | 0.9605 | fold 0 only: **0.8564 @ep19** (stopped ep29) | 0.7104 | 0.8689 | – | – | **zorse recipe on DINOv3-B @384** (no adapters). vs zorse f0 0.8778: **−0.0214** (hard −0.0250) = the 336 px DINOv3 deficit (−0.021): the token-pitch fix alone changes nothing. With adapters (shapo) the deficit halves (−0.0113), so the adapters, not the resolution, carry DINOv3's improvement. Same signature: train matched/ahead, gap 2× zorse's. |
| mara | 2026-10-07 | LLM v2 | 0.9517 | fold 0 only: **0.8715 @ep25** (stopped ep35) | 0.7275 | 0.8823 | – | – | **dorcopsis with `--xv-lq-join reweight`** = per-finding triplet attention biased by the anchored token scores (our analogue of the Raptor per-finding window attention, docs/analysis_d4_blend.md 5.4). vs dorcopsis f0 0.8791: **−0.0076**. Slower start (−0.012 @ep4), steady −0.006..−0.009 at matching epochs, peak later (ep25). First run = measurement; note it REPLACES the add join, so the anchored-query additive term is gone too. |
| dama | 2026-10-07 | LLM v2 | 0.9429 | fold 0 only: **0.8778 @ep18** (stopped ep28) | 0.7405 | 0.8882 | – | – | **zorse readout (anchored queries, EMA) on CoAtNet-RMLP-2 @384, in12k** (`cnn:coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k@16 --encoder-img 384`, full FT @3e-5, --grad-ckpt). vs zorse f0 0.8778: **±0.0000** (hard +0.0051, typical -0.0014). **First non-DINOv2 backbone to reach parity with our best recipe** (DINOv3 −0.021/−0.011, MRI-CORE −0.039, CoAtNet-1 @336 wmil −0.003 vs its control). Flatter plateau than zorse ep16-21. 655 s/epoch (~2x zorse), 29-31 GB. Candidate family: next = +adapters / ×5 + solo LB (offset unmeasured). |
| desman | 2026-10-06 | LLM v2 | 0.9556 | fold 0 only: **0.8393 @ep17** (stopped ep27, patience 10 after resume) | 0.6664 | 0.8535 | – | – | **zorse recipe with the MRI-CORE ViT-B/16 backbone** (`--backbone mricore:...`, last 9 blocks @8e-6). vs zorse f0 0.8778 (hard 0.7354, typical 0.8897): **−0.0385**. Same train AUC as zorse at matching epochs, val ~0.04 lower, gap 2× zorse's: fits as well, generalises worse. FIRST RUN = plumbing measurement, not a verdict; input norm verified (ImageNet, MRI-CORE's own convention); untested: encoder lr (parked `ocelot` @2e-5). |
| pademelon | 2026-10-04 | LLM v2 | 0.9465 @ep20 (in-epoch) | fold 0 holdout **0.8788 @ep20** (early stop ep30) | **0.7481** | 0.8900 | – | – | `zorse` + slice jitter **±2** from epoch 1. vs `zorse-f0` (0.8778 / 0.7354 / 0.8897): **+0.0010 peak (noise), +0.0127 hard**; bar 0.8828 not met. ±2 DELAYS the peak (ep20 vs ep15) but holds no plateau: mean val ep15–24 0.8757 vs `kaluta` (±3) 0.8787 and zorse 0.8749; back to zorse's level by ep24. Gap narrower than zorse only around the peak (ep18 +0.058 vs +0.073) |
| tammar | 2026-10-04 | LLM v2 | 0.9323 @ep18 (in-epoch) | fold 0 holdout **0.8784 @ep18** (early stop ep28) | 0.7448 | 0.8891 | – | – | `zorse` + slice jitter **±5** from epoch 1. vs zorse-f0 0.8778 / 0.7354 / 0.8897: +0.0006 peak (noise), +0.0094 hard. vs ±3 `kaluta` (0.8791 / 0.7401 / 0.8915): **lower peak (−0.0007) and plateau (mean ep15–24 0.8777 vs 0.8787)**, higher hard (+0.0047), narrowest gap of the sweep (+0.065 @ep20). By the user's rule (±10/±15 only if ±5 beats ±3) the larger jitters are NOT run |
| ningbing | 2026-10-05 | LLM v2 | 0.9177 @ep13 (in-epoch) | fold 0 holdout **0.8760 @ep13** (fixed 28 ep, no early stop) | 0.7269 | 0.8885 | – | – | **Replay of zorse-f0** (identical command + seed) with `--swa-windows`: control for `langur`. Replay check: 0.8760 vs 0.8778 = **−0.0018, the same-recipe run-to-run noise on fold 0** (GPU non-determinism). EMA-weight averages: 11–19 **0.8771** (+0.0011 vs best ckpt), 12–20 **0.8771** (+0.0011), 16–24 0.8759 (−0.0001), 20–28 **0.8718 (−0.0042)**: a window placed 8 epochs late costs 0.004 on plain zorse |
| langur | 2026-10-05 | LLM v2 | 0.9361 @ep18 (in-epoch) | fold 0 holdout **0.8804 @ep18** (fixed 28 ep) | 0.7422 | 0.8921 | – | – | `kaluta`'s recipe (zorse + jitter ±3) with `--swa-windows`; matched pair with `ningbing` (same session, same seed). Best ckpt **+0.0044** vs ningbing. EMA-weight averages: 11–19 0.8802, **12–20 0.8808** (the full-data shipping window; +0.0037 vs ningbing's 0.8771), 16–24 0.8802 (+0.0043), 20–28 0.8775 (**+0.0057**; own late-window cost −0.0029 vs ningbing −0.0042). Jitter's plateau makes the averaged weights robust to window placement. Fold-0 bar 0.8828 not met |
| springhare | 2026-10-05 | LLM v2 | 0.9337 @ep36 (eval-mode subset) | fold 0 holdout **0.8277 @ep36** (early stop ep46) | 0.6616 | 0.8423 | – | – | **Faithful AnyMC3D reimplementation (arXiv 2512.12887)**, DINOv2 **ViT-S**: frozen backbone + per-view LoRA r8 (patch-embed + qkv + proj, 6 views, 1.38 M trainable), every slice (depth 28), Eq. 5 query pooling over slices and views, linear head, focal loss, batch 2, constant lr. **−0.050 vs zorse (0.8778).** Diagnosis: underfits (train ~0.93 at its peak vs zorse 0.95 with 60 M trainable) AND the slice pooling averages (attention entropy 0.983): knee findings sit on a few slices. Replaces the void `viscacha` (gradient bug). Next: `falanouc` (same on ViT-B), `degu` (per-finding queries + temperature + LoRA r32 attn+MLP), `tuco-tuco` (fine-tune control) |
| planigale | 2026-10-04 | LLM v2 | 0.9406 @ep6 (in-epoch) | fold 0 holdout **0.8791 @ep6** (early stop ep16) | **0.7478** | 0.8894 | – | – | **`antilopine` phase B + the user's scheduled slice augmentation** (triplet-centre jitter ±3 slices from epoch 1, eval unchanged); same phase-A start. **+0.0021 vs bharal (0.8770), +0.0036 vs `antilopine` (0.8755)**; hard 0.748 vs bharal 0.742. Train−val gap smaller than antilopine at every epoch (ep6 +0.062 vs +0.078; ep12 +0.096 vs +0.107): **the augmentation slows overfitting (~0.010–0.016) but does not stop it**: val peaked ep6 then fell to 0.869 by ep16 as train reached 0.980. +0.0021 ≈ seed noise (0.002); bar 0.8828 not met. Next: `wambenger` = this + only the last 3 blocks trainable |
| wambenger | 2026-10-04 | LLM v2 | 0.9495 @ep6 (in-epoch) | fold 0 holdout **0.8756 @ep6** (early stop ep16) | 0.7471 | 0.8860 | – | – | `planigale` with **only the last 3 DINOv2 blocks trainable** (`--unfreeze-last 3`). **−0.0035 vs planigale, −0.0014 vs bharal**; train−val gap WIDER than planigale at every epoch (ep4 +0.076 vs +0.067; ep10 +0.095 vs +0.088). Freezing more of the encoder does NOT reduce overfitting: the memorisation lives in the heads (ROI grid + anchor queries + CLS head at lr 1e-3, 125× the encoder lr) |
| woylie | 2026-10-05 | LLM v2 | 0.9402 @ep3 (in-epoch) | fold 0 holdout **0.8782 @ep3** (early stop ep13) | 0.7382 | 0.8897 | – | – | `planigale` with head lr **2e-4** instead of 1e-3 (encoder unchanged at 8e-6). **−0.0009 vs planigale, +0.0012 vs bharal** (noise). Counter to the hypothesis, training ran HIGHER than planigale at every epoch (ep6 0.956 vs 0.941) and the gap was wider (ep6 +0.079 vs +0.062): slowing the heads did not slow memorisation. Fine-tuned routing is now 0/5 against bharal beyond noise (ningbing, antilopine, planigale, wambenger, woylie) |
| antilopine | 2026-10-04 | LLM v2 | 0.9364 @ep2 (in-epoch) | fold 0 holdout **0.8755 @ep2** (early stop ep12) | 0.7404 | 0.8864 | – | – | **bharal + ROI grid, frozen-then-fine-tune (user's design):** `--xv-lq anchor --xv-lq2 roigrid`, init from bharal-cls-ema fold-0 `best.pt` (anchor queries KEPT). Phase A (head-only, frozen) = measured no-op (train 0.9405 / val 0.8770 to 4 dp for 3 epochs: frozen bharal already fits its own training studies). Phase B (last 6 blocks @ 8e-6 + all heads, cosine): **−0.0015 vs bharal (0.8770)**, best at ep2 then down; **train rose 0.931 → 0.968 while val fell 0.8755 → 0.871: train−val gap +0.059 → +0.096 = overfitting**, as the user predicted. Slice-augmented twin `planigale` running |
| ningaui | 2026-10-04 | LLM v2 | 0.9246 @ep17 (in-epoch) | fold 0 holdout **0.8565 @ep17** (stopped by user at ep20) | 0.6813 | 0.8718 | – | – | **Fine-tuned ROUTING replacing bharal's anchor queries:** bharal-cls-ema's exact recipe with `--xv-lq roigrid` (fine-tuned tokens scatter-averaged into kouprey's 8 ROI grids, 8³ + coverage, 3D CNN; α fixed 1, zero-init head after the α-bootstrap restart `ningaui-v1-alpha0`). **−0.0205 vs bharal-cls-ema (0.8770)**, behind on all 12 labels, worst on the focal ones (ACL −0.047, PF OA −0.049); hard 0.681 vs 0.742. Train-vs-val (user's diagnostic): epochs 1–13 behind on TRAIN too (−0.018…−0.023) = fits worse; from ep14 train caught up (−0.006 at ep18) while val stayed −0.019 → train−val gap +0.091 vs bharal +0.064 by ep20 = then overfits. Coarse 7 mm voxel pooling is a worse readout than anchor attention. Not explorer-registered (killed before scores_folds.json; best.pt + preds_val.csv kept) |
| **mangabey-cv5** | 2026-10-04 | LLM v2 | 0.9115 (clean, mean of folds) | **CV 0.8388 ± 0.0118** (0.8352 / 0.8259 / 0.8610 / 0.8384 / 0.8332), OOF(rank) **0.8384** | **0.6826** | 0.8508 | – | **0.919** (56812385; offset **+0.0806**, largest measured) | **kouprey's best arm, 5 folds** (user rule: ≥ 0.82 fold 0 → improve → 5 folds → solo submission). Routed original-slice DINOv2-B PCA-128 tokens in 8 anatomical ROI crops, `TokenRoutedNet`, seed 2026 every fold. **vs `markhor-cv5` (same frozen tokens, whole-volume lift, no routing): CV +0.0040, OOF +0.0038, hard cohort +0.0242 (0.6826 vs 0.6584), typical +0.0028.** Improvement attempts on fold 0 (none promoted): fusion with voxel-slice tokens `hangul` 0.8355 (+0.0003), ROI ×1.3 `tamarau` 0.8311 (−0.004); `kodkod` (stronger dropout) and the seed replicate `mangabey-s2027` still running. Deploy parity PASS on folds 0/1/2/4 (≤ 6e-9) and fold 3 by documented exception (one study scored in the trainer's last partial eval batch). Package `outputs/kaggle_submission/weights_mangabey` (0.42 GB) |
| **mangabey** | 2026-10-04 | LLM v2 | 0.9261 (clean) | fold 0 holdout **0.8352 @ep34** (stopped ep46) | **0.7135** | 0.8443 | – | – | **ROUTED ORIGINAL-SLICE DINOv2 TOKENS — best kouprey arm, PROMOTED to 5 folds (user rule ≥ 0.82):** markhor's frozen DINOv2-B PCA-128 tokens (`cache/lift3d_tokens_dinob_pca128`) sampled into the 8 anatomical ROI crops (16³ each), `TokenRoutedNet` (3.9 M), lr 3e-3, batch 16, EMA 0.999, rigid + ±4 mm ROI jitter. vs `markhor` (same tokens, whole-volume 32³ lift, no routing): −0.0065 overall but **hard cohort 0.7135 vs 0.7001**. Folds 1/2/3 running (f2 at 0.86 by ep27). **Deploy parity PASS:** packaged DICOM→prediction path (`lift3d.infer_kouprey`) reproduces preds_val to 4.7e-9 on 16 held-out studies (tokens bit-identical; needs encoder TF32 on, net TF32 off, lift batch 16) |
| mangabey-s2027 | 2026-10-04 | LLM v2 | – | fold 0 holdout **0.8374 @ep28** (stopped ep40) | – | – | – | – | **Seed replicate** of `mangabey` fold 0 (seed 2027 vs 2026, identical config): **+0.0022** → fold-0 seed noise ≈ 0.002, so the +0.005 promotion bar is ~2× the noise floor. `hangul` (+0.0003) and `tamarau` (−0.0041) read against it: fusion = noise, ROI ×1.3 = ~2× noise below |
| hangul | 2026-10-04 | LLM v2 | 0.9135 (clean) | fold 0 holdout **0.8355 @ep20** (stopped ep32) | 0.7025 | 0.8480 | – | – | **Routed token FUSION:** `mangabey`'s original-slice tokens ‖ `beira`'s voxel-slice tokens (PCA-128 each, 256 ch per ROI voxel; masks IoU 1.000), `TokenRoutedNet`, no rigid/ROI jitter (the voxel-slice cache is fixed-geometry). Led `mangabey` by +0.013–0.016 at ep 10–16, then plateaued: **+0.0003 vs `mangabey` at the peak, below the pre-set +0.005 promotion bar**, so `mangabey` stays the submission candidate. The lead was speed, not level (same pattern as Triad's `gerenuk`) |
| tamarau | 2026-10-04 | LLM v2 | 0.9065 (clean) | fold 0 holdout **0.8311 @ep26** (stopped ep38) | 0.676 | – | – | – | `mangabey` with every ROI side ×1.3 except `whole` (centres unchanged), testing whether `pygmyhog`'s compartment losses meant the boxes were too tight. **−0.0041 vs `mangabey`**: larger boxes do not help on tokens |
| kodkod | 2026-10-04 | LLM v2 | 0.9046 (clean) | fold 0 holdout **0.8377 @ep33** (stopped ep45) | 0.7027 | 0.8487 | – | – | `mangabey` + stronger dropout (token drop 0.1→0.2, slot drop 0.15→0.25). **+0.0025 vs `mangabey`**, the size of the seed noise (0.0022, `mangabey-s2027`); under the +0.005 bar. Peak epoch 33 vs 34: the extra dropout did not delay overfitting |
| **beira** | 2026-10-04 | LLM v2 | 0.8982 (clean) | fold 0 holdout **0.8240 @ep16** (stopped ep28) | 0.6732 | 0.8386 | – | – | **VOXEL-SLICE DINOv2 TOKENS, routed (user's idea):** each anatomical ROI crop resampled in every contrast's OWN acquisition plane at 224 px (a 56 mm ROI → 0.25 mm/px, 3.5 mm tokens), frozen DINOv2-B triplets → PCA-128 (78 % var) → 16³ per ROI (`cache/kouprey_slicetok_dinob_pca128`), `TokenRoutedNet`, lr 3e-3, batch 16, EMA; fixed geometry so no jitter. Cleared the 0.82 bar at ep14 (fastest arm: 0.717 at ep1). Peaked early (ep16) and overfit (train 0.96 by ep28). vs `mangabey` (original-slice tokens, same net): level on ACL/MCL/Medial OA (+0.002/+0.006/+0.011), worse on diffuse labels (Fracture −0.034, Effusion −0.026, Synovitis −0.025, Contusion −0.018): magnification sharpens small structures and loses context. **vs `markhor`: ACL +0.062.** Probes: geometry shuffle undefined on a fixed-geometry cache (not run) |
| vicuna | 2026-10-04 | LLM v2 | 0.9244 (clean) | fold 0 holdout **0.8120 @ep25** (stopped ep37) | 0.6756 | 0.8253 | – | – | **NO-PCA voxel-slice tokens, every channel as an image (user idea):** each contrast of the registered ROI crop fed to DINOv2-B as a SINGLE replicated slice, 8 slices/ROI (slice axis interpolated to 16), full 768-d tokens stored int8 (`cache/kouprey_slicetok_raw_s8_single`, ~265 GB), `TokenRoutedNet`. **−0.012 vs `beira`** (PCA-128 triplets, 16 slices) and −0.023 vs `mangabey`; train 0.94 by ep35, so the 768-d adapter overfits 3.5k studies faster. Contrary to markhor's margay/pangolin reading (PCA-128 cost −0.026 there): with routed crops, compression REGULARISES. Triplet twin `agouti` running |
| pygmyhog | 2026-10-04 | LLM v2 | 0.8875 (clean) | fold 0 holdout **0.8130 @ep31** (stopped ep43) | 0.6612 | 0.8251 | – | – | **Anatomical-crop ROUTING on raw pixels**: 8 ROI crops at 64³ (centres = the anchored-query arms' anatomical anchors), shared ResNet w16, per-finding heads reading [own ROI ‖ whole joint ‖ ROI embedding]; `chevrotain` regularisation. **+0.0056 vs `chevrotain` (0.8074): below the user's +0.01 routing bar, so pixel routing is not a true improvement.** Per label vs `chevrotain`: ACL +0.039, Baker's +0.015, MCL +0.012, PF OA +0.011, Contusion +0.011; Lateral OA −0.014, Medial Meniscus −0.010, Effusion −0.009, i.e. routing helps where the box is unambiguous and hurts the compartment labels (the ±22 mm boxes are a suspect, to sweep). Led `chevrotain` by +0.03–0.04 at ep 4–6, narrowing to +0.013 by ep 15. Probes: eval path exact, no collapse, geometry shuffle −0.100, slot drop ≤ −0.007 |
| **chevrotain** | 2026-10-03 | LLM v2 | 0.8808 (clean) | fold 0 holdout **0.8074 @ep31** (stopped ep43, last 0.8006) | 0.6463 | 0.8203 | – | – | **kouprey-whole + REGULARISATION, fold 0:** width 16 (2.8 M vs 10.7 M), weight EMA 0.999, intensity aug 0.3, 2× rigid jitter; else = `kouprey`. **+0.0154 vs `kouprey` (0.7920)**, up on 11/12 labels (Effusion flat). Overfitting moved later (val peak ep31 vs ep23; train−val gap 0.07 at peak). Still −0.070 vs `zorse` fold 0 (0.8778) and −0.034 vs `markhor` (0.8417). **ACL 0.8555 beats `wmil` (0.8243) and `markhor` (0.8198)** on the same 881 studies — the first label where the volumetric reader beats a production system (zorse 0.8884). Twin `dibatag` (same bundle at width 32) peaked lower (0.7994): smaller is better here. **Probes:** eval path exact, no collapse, geometry shuffle **−0.111**, slot drop ≤ −0.008 each |
| dibatag | 2026-10-03 | LLM v2 | 0.8973 (clean) | fold 0 holdout **0.7994 @ep37** (stopped ep49, last 0.7887) | 0.6401 | 0.8124 | – | – | kouprey-whole + the `chevrotain` regularisation bundle at **width 32** (10.7 M). +0.0074 vs `kouprey`, −0.0080 vs width-16 twin `chevrotain`: the bundle helps, and the smaller net helps more (under-fit early, overfit later; train−val gap 0.10 at the peak) |
| gerenuk | 2026-10-04 | LLM v2 | 0.9099 (clean) | fold 0 holdout **0.7770 @ep50** (60 epochs, last 0.7744) | 0.6046 | 0.7891 | – | – | kouprey-whole with the **Triad PlainConvUNet-MAE pretrained 3D MRI encoder** (MIT, 131k MRI volumes), first conv inflated 1→12 ch (pretrained kernel/6 on intensities, zero on masks), lr 2e-4, head ×5; else = `kouprey`. Led `kouprey` by +0.02–0.03 for the first ~10 epochs, then plateaued at ~0.77 from ep16 while train rose to 0.91: **−0.015 vs from-scratch `kouprey`**. Probes: eval path exact, no collapse, geometry shuffle −0.091. Reading: fine-tuning all of a 1-channel pretrained net on 12-ch input at this lr erased the prior; next Triad variant = frozen early stages (`--freeze-stages`) |
| **kouprey** | 2026-10-03 | LLM v2 | 0.8881 (clean, best ckpt) | fold 0 holdout **0.7920 @ep23** (stopped ep35, last 0.7794) | 0.6298 | 0.8059 | – | – | **NEW FAMILY, PLUMBING RUN, NOT A VERDICT: `kouprey-whole`** (NEXT_STEPS_kouprey.md) — every slot-series' RAW pixels resampled by DICOM geometry into one 12-ch 128³ @1 mm canonical volume (6 slot intensities + 6 coverage masks), 3D ResNet w32 (10.7 M) **from scratch**, rigid jitter + slot drop 0.15, OneCycle 1e-3, batch 8. −0.0858 vs `zorse` fold 0 (0.8778), −0.0729 vs `wmil` (0.8649), −0.0497 vs `markhor` (0.8417): behind on all 12 labels; closest on ACL (0.822 = wmil 0.824), Effusion, Baker's; furthest on Contusion/Fracture/LM/PF OA. **Forensics:** overfit-16 test PASS (1.000 @ep95 on a 200-epoch schedule; 0.914 at 60 epochs was horizon-limited); eval path reproduced exactly; no collapse; **geometry-shuffle −0.095** (the registered anatomy carries signal); slot drop −0.002…−0.006 each (series redundant). **Diagnosis: data-limited overfitting of a from-scratch 3D net** — val peaks ep23 at lr 8.3e-4 while train climbs to 0.94. Next: pretrained 3D init (Triad, MIT), stronger regularisation, then the anatomical-crop routing |
| **blend-zorse-wmil-tta** | 2026-09-23 | LLM v2 | – | **OOF(rank) 0.8817** at the fixed 0.6/0.4 weights (no-TTA local; shipped blend 0.8789) | – | – | – | **0.947** 🥇 | **NEW PROJECT BEST (tied), submission 56487649.** 56351610 (0.946) with ONE change: the anchored half is `zorse-cv5` instead of `bharal-cls-cv5`; same 0.6/0.4 weights, rank_scope=all, full wmil-half TTA, 110 units ~6.5 h. Local +0.0028 → LB **+0.001** (~36% transfer, inside the measured 0.3–0.7 band). Top of the pre-registered 0.945–0.947 band. Offset rule: weighted member offsets +0.0702 (zorse +0.0662, wmil +0.0763) − 2-system bias 0.0059 predicts **0.9460**; actual 0.947, implied offset **+0.0653**, implied bias **+0.0049** (5th 2-system point; mean now ~+0.0057) |
| **blend-zorse-tri** | 2026-09-23 | LLM v2 | – | **OOF(rank) 0.8844** (zorse 0.40 / phascogale 0.30 / wmil 0.30) — highest local of any blend | – | – | – | **0.947** 🥇 | **NEW PROJECT BEST (tied), submission 56488108**, NO TTA, 90 units ~5.3 h — **ties the 2-system build at ~20% fewer units**, so it is the cheaper of the two 0.947s. Pre-registered to land AT OR BELOW 56487649 (a 3-system blend must beat the best 2-system one by >0.0033 locally to cover its larger size bias; this beats it by 0.0027) — it tied, which is consistent at 3-decimal LB resolution and does NOT refute the size-bias slope. Offset rule: weighted offsets +0.0707 − 3-system bias 0.0092 predicts **0.9459**; actual 0.947, implied offset **+0.0626** (identical to the bharal 3-way 56443375), implied bias **+0.0081** — second 3-system point, vs +0.0092 on the first |
| **zorse solo LB** | 2026-09-23 | LLM v2 | – | OOF 0.8768 | 0.7172 | 0.8914 | – | **0.943** | **OFFSET MEASUREMENT, submission 56487422.** Spent a slot on a sub-gate arm precisely so the two zorse blends would be interpretable — an unmeasured member carrying blend weight is what cost 56431363 0.034. **Measured offset +0.0662**, inside the family range +0.0644…+0.0763 (mean +0.0703), and inside the pre-registered 0.941–0.946 band. **Unfreezing 3 more encoder blocks does NOT change the local→LB offset**, so the substitution is a fair test. Sting in the detail: zorse's offset is the SECOND LOWEST of seven measured systems — its +0.0022 local edge over `bharal-cls-ema` is partly handed back by a 0.0002 lower offset, and with the measurement in hand both pending blends now predict **0.946**, a tie |
| **zorse-cv5** | 2026-09-23 | LLM v2 | – | **CV 0.8772 ± 0.0082** (0.8778 / 0.8652 / 0.8908 / 0.8759 / 0.8764), OOF(rank) **0.8768** | 0.7172 | 0.8914 | – | **0.943** (56487422) | **DEEPER UNFREEZING, 5 folds: 9 of DINOv2-B's 12 blocks trainable instead of 6** (63.81M vs 42.54M), otherwise identical to `bharal-cls-ema-cv5`. **0.8768 vs 0.8746 = +0.0022 — does NOT clear the +0.004 gate**, and fold 2 (+0.0072) is a 4× outlier against the other four. Acceptance numbers: vs `bharal-cls-cv5` **0.8806 @w=0.4, residual corr 0.918**; vs `wmil-mlp-cv5` **0.8818 @w=0.3, corr 0.885**; vs the control it replaces +0.0039 on 5/5 folds at corr 0.912. Correlations far above the old <0.80 bar, as expected for the same architecture with more blocks unfrozen — that bar is retired. **The whole fold pattern was PREDICTED before folds 3/4/1 ran**: f2 most optimistic, f3 most representative, f4 pessimistic. Screened the standard way (f0→f2) it reads +0.0040 and promotes; the honest figure is half that. Blends scored 2026-09-23: 56487649 (zorse⊕wmil+TTA) **0.947**, 56488108 (zorse⊕phascogale⊕wmil) **0.947**; solo offset **+0.0662** (56487422) |
| **zorse-f4** | 2026-09-23 | LLM v2 | 0.9319 @ep17 | fold 4 holdout **0.8764 @ep17** (stopped ep27) | 0.7250 | 0.8912 | – | – | **Deeper unfreezing (9/12), fold-4 leg. 0.8764 vs `bharal-cls-ema-cv5` fold 4 0.8770 = −0.0006.** Four folds: +0.0008 / +0.0072 / +0.0018 / −0.0006, **mean +0.0023 — well under the +0.004 gate**. **This was PREDICTED three ticks before the data arrived**: the fold-representativeness analysis ranked fold 2 the most optimistic fold, fold 3 the most representative, and fold 4 the pessimistic one, and all three held. Screened the standard way (fold 0 → fold 2) this arm reads +0.0040 and promotes; the honest four-fold figure is ~half that. Third confirmation of the f0+f2 screening bias, and the first where the prediction preceded the measurement |
| **zorse-f3** | 2026-09-23 | LLM v2 | 0.9248 @ep15 | fold 3 holdout **0.8759 @ep15** (stopped ep25) | 0.7322 | 0.8900 | – | – | **Deeper unfreezing (9/12), fold-3 leg. 0.8759 vs `bharal-cls-ema-cv5` fold 3 0.8741 = +0.0018.** Three folds now +0.0008 / +0.0072 / +0.0018, **mean +0.0033 — BELOW the +0.004 gate**, with fold 2 alone at 4x the other two. This is the outcome the fold-representativeness analysis predicted: fold 2 is the most optimistic fold on every effect with complete 5-fold data, and fold 3 (the most representative single fold, mean abs error 0.00039 vs the 5-fold truth against fold 2's 0.00138) landed near the running mean. Fold 4 running — it has been the PESSIMISTIC fold on both prior complete effects |
| **swapeak** | 2026-09-23 | LLM v2 | – | fold 0 SWA **0.8581** vs val-optimal 0.8589 | – | – | – | – | **SWA WINDOW PLACEMENT, not averaging, was the earlier loss.** `swaonly` averaged the INHERITED 22-30 window on a fold peaking at ep17 — every epoch in it scored below the peak (0.8608 / 0.8592 / 0.8581 at 22/26/30) — and lost 0.0033. Re-centred on the measured peak (13-21) the loss is **−0.0009**, i.e. averaging is roughly NEUTRAL. Consequence for the full-data direction: essentially all of its +0.017 is the extra DATA, not the averaged checkpoint — but a full-data run cannot see its own peak, so it is permanently stuck with an inherited window guess, worth **0.0024** on this fold. A quantified structural tax on that design that had never been measured |
| **zorse-f2** | 2026-09-23 | LLM v2 | 0.9377 @ep16 | fold 2 holdout **0.8908 @ep16** (stopped ep26) | 0.7449 | 0.9038 | – | – | **Deeper unfreezing (9/12 blocks), fold-2 leg. 0.8908 vs `bharal-cls-ema-cv5` fold 2 0.8836 = +0.0072**, 3.1x its own epoch noise and past the 0.8876 gate. **First arm in this campaign to clear a gate.** With fold 0 at +0.0008 the two-fold mean is +0.0040 — exactly ON the gate, and the SPREAD (0.0064) exceeds the mean, so this is promoted for measurement, not accepted. Precedent for caution: `bharal` k_eval looked like +0.0029 on folds 0+2 and settled at +0.0011 over five, with fold 4 negative. Not overfitting: train-holdout gap 0.0320 vs the control's 0.0400. Folds 3,4,1 launched (~15 GPU-h) by the armed chain after the peak re-cleared the gate |
| **zorse** | 2026-09-22 | LLM v2 | 0.9314 @ep15 | fold 0 holdout **0.8778 @ep15** (stopped ep25) | – | – | – | – | **DEEPER UNFREEZING on the ANCHORED arm: 9 of 12 blocks instead of 6**, otherwise identical to `bharal-cls-ema-cv5`. **0.8778 vs control 0.8770 = +0.0008**, gate 0.8810 — null. Paired with `quagga` (+0.0004 on window-MIL), so **the deeper-unfreeze direction is now null on BOTH readouts**, not half-tested. The block-gradient probe that motivated both was RIGHT that the 6/12 cut is arbitrary with respect to gradient (frozen blocks 4-5 carry the most on both arms) and WRONG that moving it helps: where signal REACHES is not where capacity is USEFUL. `bharal` had the steeper asymmetry (1.85e-02 frozen vs 1.33e-02 trainable) and still returned nothing |
| **quagga** | 2026-09-22 | LLM v2 | 0.9852 @ep33 | fold 0 holdout **0.8653 @ep33** (stopped ep43) | – | – | – | – | **DEEPER UNFREEZING: 9 of 12 encoder blocks trainable instead of 6** (63.81M vs 42.54M), otherwise identical to `wmil-mlp-cv5`. **0.8653 vs control 0.8649 = +0.0004** — 0.1x its own epoch noise, does not clear the +0.004 gate. Motivated by the block-gradient probe, which found the FROZEN blocks would receive MORE relative gradient than the trainable ones (1.27e-02 vs 7.94e-03 on wmil, 1.85e-02 vs 1.33e-02 on bharal, peaking at blocks 4-5 which are frozen). **The probe was right that the 6/12 cut is arbitrary with respect to gradient, and wrong that moving it would help** — where signal reaches is not the same as where capacity is useful. Not overfitting: in-sample 0.9702 vs the control's 0.9762, it fits the training set LESS hard. Follow-up `zorse` tests the same change on the anchored arm, whose gradient asymmetry was steeper |
| **kipunji** | 2026-09-22 | LLM v2 | 0.9814 @ep36 | fold 0 holdout **0.8612 @ep36** (stopped ep46) | 0.7169 | 0.8731 | – | – | **PAIRWISE RANKING LOSS — the direct surrogate for macro AUC.** `softplus(-(s_hi - s_lo))` over pairs whose published GRADES differ, live batch vs a detached FIFO bank of 256 studies (batch 4 gives at most 6 pairs/label alone). lambda 0.1 set from the MEASURED loss scale: the raw term is 1.51x the BCE, so 0.1 puts it at 16.0% (logged at step 50; the step-0 audit reads 0.0000 because the bank is empty, which is why a second audit was added). **0.8612 vs control 0.8649 = −0.0037.** Gate #0 had already weakened the premise: only 46.1% of prediction variance is BETWEEN grades and 53.9% WITHIN, so BCE's fixed point is not binding — the model already spreads studies inside a grade. Epoch noise 0.0115 vs the control's 0.0029: pairing against a moving bank makes training markedly noisier. `--rank-shuffle` control implemented but NOT run — it is only needed if an arm gains |
| **serpool-lse** | 2026-09-22 | LLM v2 | 0.9420 @ep20 | fold 0 holdout **0.8643 @ep20** (stopped ep30) | 0.7223 | 0.8753 | – | – | **SERIES POOLING with a LEARNED temperature** (log-sum-exp; tau→0 is the max, tau→inf the mean). Init tau=0.02 near the max end, strictly inside the clamp — an earlier init exactly AT the clamp bound gave `series_tau` an exactly-zero gradient and would have produced a false null. Verified moving: tau 0.0200 → 0.0251 by ep6, i.e. drifting AWAY from the hard max as Gate #0 predicted, but slowly. **0.8643 vs control 0.8649 = −0.0006**, matching `top2`'s −0.0010. **The series-pooling readout is neutral on both parameterisations**, against Gate #0's ~+0.005 ceiling |
| **serpool-top2** | 2026-09-22 | LLM v2 | 0.9269 @ep16 | fold 0 holdout **0.8639 @ep16** (stopped ep26) | **0.7307** | 0.8750 | – | – | **SERIES-POOLING READOUT: mean of the TWO best present series instead of the hard MAX.** Parameter-free; the only change from `wmil-mlp-cv5`. **0.8639 vs control 0.8649 = −0.0010**, inside both the 0.0048 epoch noise and the 0.0024 seed floor — INCONCLUSIVE, and it does not clear the +0.004 gate. Reached its peak at ep16 where the control needed ep33. Gate #0 had measured the mechanism and sized it: the residual correlates with the number of present series at 4× the shuffled control, and wmil's deficit vs bharal is monotone in that count (+0.0055 at 3 series to −0.0209 at 6), but the deficit sits where the population is thin so the ceiling was ~+0.005. **Hard cohort 0.7307 vs the control's 0.7296 = +0.0011**, not the tail effect `onager` fold 0 seemed to show and then lost. `lse` (learned temperature) running |
| **onager-f2** | 2026-09-22 | LLM v2 | 0.9368 @ep21 | fold 2 holdout **0.8757 @ep21** (stopped ep31) | 0.6951 | 0.8897 | – | – | **Grade-weighted BCE, fold-2 leg. 0.8757 vs wmil-mlp-cv5 fold 2 0.8747 = +0.0010**, against fold 0's −0.0020. **Two folds, opposite signs, mean −0.0005 — the arm is a WASH, not a loss and not a gain.** Neither fold clears the +0.004 promotion gate. The fold-0 hard-cohort signal did NOT repeat: hard 0.6951 vs the control's fold-2 hard, against +0.0081 on fold 0, so that was one fold's noise rather than 'confident grades help the tail'. Taken with `aardwolf` (−0.0083, mechanism rejected), both halves of the levels idea are now measured: calibration freedom is refuted, gradient density is neutral |
| **trunk-soup** | 2026-09-22 | LLM v2 | – | fold 0 **0.8737** (881 studies, scored through the trainer's own eval path) | – | – | – | – | **SHARED-TRUNK SOUP FAILS.** Encoder weights of two seeds averaged, heads kept separate. vs seed 2026 alone 0.8770 = **−0.0033**; vs the 2-head ensemble 0.8801 = **−0.0064**. The prize was inference cost, not score — a shared trunk would have cost ~1.05 members instead of 2 and bought back the +0.004 of TTA we cannot currently afford — but it loses more than that. Full-soup control **0.7406**, reproducing the 2026-08-17 whole-model failure, so averaging heads at ~1.0 relative drift is destructive even when the members share training data. Precondition had warned it: `||f(mean w) − mean f(w)||/||mean f(w)|| = 0.1443`. **Eval path verified**: seed A and seed B re-scored to 0.8770 / 0.8746, identical to their own training records |
| **onager** | 2026-09-22 | LLM v2 | 0.9584 @ep27 | fold 0 holdout **0.8629 @ep27** (stopped ep37) | **0.7377** | 0.8732 | – | – | **GRADE-WEIGHTED BCE — the other half of the levels idea.** Soft targets untouched; each cell's BCE weight scaled by `1 + 1.0*|grade - label mean|`, renormalised per label so the mean training weight is UNCHANGED (0.7765 -> 0.7765; a first launch leaked a 3% effective-LR rise and was relaunched). Isolates gradient DENSITY from CORAL's calibration-freedom claim. **0.8629 vs wmil-mlp-cv5 fold 0 0.8649 = −0.0020** — inside the 0.0024 seed noise floor, so INCONCLUSIVE, not a loss. Tracked its control far closer than `aardwolf` did (−0.0083) and led it for most of epochs 8-32. **Hard cohort 0.7377 vs the control's 0.7296 = +0.0081, its one clear signal** — up-weighting confident grades helps the tail while costing the average. Not overfitting: train-holdout gap 0.1084 vs 0.1089 at matched epochs |
| **blend-tri** | 2026-09-22 | LLM v2 | – | fold-honest blend OOF **0.8834** (weights fitted on 4 folds, applied to the 5th) | – | – | – | **0.946** | **THREE-WAY SAME-FAMILY BLEND** bharal-cls ×5 (0.40) ⊕ phascogale ×5 (0.40) ⊕ wmil ×5 (0.20), rank_scope=all, no TTA, 90 units. **±0.000 vs the 2-way blend's 0.946 despite +0.0045 local.** Implied offset +0.0626 vs +0.0671 — the gain was absorbed exactly. Third 0.946 in a row from this family; adding same-family members is 0/3 on the LB even though variance reduction is the mechanism that used to transfer |
| **blend-bharal-2seed** | 2026-09-22 | LLM v2 | – | **5-fold: CV 0.8791, OOF(rank) 0.8788 @w=0.4** (per fold 0.8801 / 0.8682 / 0.8888 / 0.8785 / 0.8801) | 0.7140 | 0.8882 | – | – | **SEED AVERAGING, COMPLETE. `bharal-cls-ema-cv5` (seed 2026) rank-blended with `bharal-seed777-cv5` (seed 777), identical config otherwise. +0.0042 at 50/50 and +0.0048 at the fitted w=0.4, POSITIVE ON 5/5 FOLDS** (+0.0030/+0.0052/+0.0025/+0.0041/+0.0031). Clears the pre-registered falsifier (<0.002 would have closed it). **The second seed is not better — solo means 0.8749 vs 0.8744** — so the gain is pure VARIANCE REDUCTION over optimisation noise. Acceptance numbers: vs `bharal-cls-cv5` 0.8788 at residual corr **0.919**; vs `wmil-mlp-cv5` 0.8799 at corr **0.885**. Both far above the old <0.80 decorrelation bar, which this retires: that bar accepted `antechinus` at 0.747 and it cost 0.034. **Expected LB ~0.000** — +0.0042 is below the ±0.0058 a single submission resolves |
| **aardwolf** | 2026-09-22 | LLM v2 | 0.9451 @ep26 | fold 0 holdout **0.8566 @ep26** (stopped ep36, last 0.8474) | 0.7214 | 0.8683 | – | – | **CORAL ORDINAL SUPERVISION on the 5 published report GRADES, replacing soft-target BCE on their numeric values.** One logit per finding kept; 4 learned monotone thresholds per finding supervise P(grade>k) with HARD targets, so the loss constrains the ORDER of the grades and not their calibration — which is measurably wrong (grade 0.68 has a gold positive rate of 0.378). Training-only: ranking by the logit is unchanged, so the deploy path is byte-identical to the control's. **0.8566 vs wmil-mlp-cv5 fold 0 0.8649 = −0.0083**, 2/12 labels improved. **The PRE-REGISTERED mechanism test REJECTS the claim**: severity ordering (Spearman between grade and prediction rank within report-positives) went 0.473 → 0.470, i.e. FLAT, and Spearman(control ρ, ΔAUC) = +0.196 (predicted: clearly negative). Fracture, the most compressed label and the strongest predicted gain, LOST the most in ρ (0.224 → 0.209). Not an overfitting failure: train–holdout gap 0.0926 vs the control's 0.0950, in-sample 0.9432 vs 0.9541 — it fits the training set LESS hard too. Follow-up `onager` isolates the gradient-density half of the idea |
| **tayra-cv5** | 2026-09-21 | LLM v2 | – | **CV 0.8625 ± 0.0094** (0.8644 / 0.8493 / 0.8776 / 0.8572 / 0.8641), OOF(rank) 0.8622 | 0.7029 | 0.8756 | – | – | **ConvNeXt V2 tiny ×5 (28 M) vs DINOv2-B window-MIL ×5 (86 M): 0.8622 vs 0.8617, +0.0005 — PARITY at a third of the parameters.** But the promotion existed for the SECOND acceptance number, and it FAILS it: **residual correlation 0.872 vs bharal, 0.886 vs wmil** (bar < 0.80; our two production systems correlate at 0.866 with each other). Blend with bharal 0.8787 — BELOW the shipped blend's 0.8789. **A different architecture family, different pretraining and a third the size still makes the same mistakes.** Contrast the label-free text-aligned latent: weaker (0.8276) but correlation 0.749. Decorrelation came from changing the TRAINING SIGNAL, not the architecture |
| **tayra** | 2026-09-19 | LLM v2 | 0.9634 @ep31 | fold 0 holdout **0.8644 @ep31** (stopped ep41, last 0.8548) | 0.7130 | 0.8757 | – | – | **ConvNeXt V2 tiny (FCMAE pretraining, 22k ft), lr_enc 1e-4, weight EMA** (won 36/41; live 0.8557 at best → EMA +0.0087). **FIRST CNN TO CLEAR THE 0.860 BAR, and at parity with the DINOv2-B window-MIL control 0.8649 (−0.0005, noise)** with 28 M vs 86 M params. Same architecture as `oncilla-lr1e4` (0.8599); only pretraining differs → masked-autoencoder pretraining +0.0045. +0.0074 over EfficientNet-B3+EMA. Hard 0.7130 (below oncilla-lr1e4's 0.7191), typical 0.8757. 14 skipped steps. 2.5 h. **Acceptance number 1 PASSED; number 2 (residual corr < 0.80) needs 5 folds — promotion is the user's call** |
| **oncilla-lr1e4** | 2026-09-19 | LLM v2 | 0.9288 @ep21 | fold 0 holdout **0.8599 @ep21** (stopped ep31, last 0.8553) | **0.7191** | 0.8707 | – | – | **ConvNeXt-tiny (22k) at its native fine-tune rate, lr_enc 1e-4, weight EMA** (won 28/31 epochs; live 0.8452 at the best epoch, so EMA +0.0147). **Best CNN so far: +0.0029 over EfficientNet-B3+EMA (0.8570), +0.0089 over the same encoder at 3e-4 (0.8510)** — this morning's ConvNeXt deficit was the learning rate, not the encoder. **−0.0050 vs window-MIL control 0.8649; misses the 0.860 bar by 0.0001, i.e. inside noise: INCONCLUSIVE, not a miss.** Hard 0.7191 is the best hard-cohort number of any CNN arm (B3 0.7082). 9 skipped steps total. Peaked early (ep21) and train only 0.929 at the peak, so it overfit less than the 3e-4 run. 0.9 h. Correlation needs 5 folds |
| **oncilla-lr3e4** | 2026-09-19 | LLM v2 | 0.9482 @ep35 | fold 0 holdout **0.8510 @ep35** (stopped ep45, last 0.8439) | 0.7107 | 0.8619 | – | – | **ConvNeXt-tiny (22k), stride-16 tap (441 tokens), full fine-tune @ lr_enc 3e-4, WITH weight EMA** (EMA won 44/45 epochs; live weights at the best epoch 0.8420). Window-MIL readout, same recipe as potoroo. **−0.0139 vs window-MIL control 0.8649. Like-for-like vs EfficientNet-B3 + EMA at the same lr (`potoroo-lr3e4-ema` 0.8570): −0.0060** — a larger, 22k-pretrained modern CNN is WORSE than B3 here, not better. Hard 0.7107 vs 0.7082 (+0.0025), typical 0.8619 vs 0.8676 (−0.0057). Train 0.948 vs holdout 0.851: overfitting from ~ep25. Below the 0.860 bar; correlation unmeasurable on one fold. The 1e-4 arm (ConvNeXt's native fine-tune rate) is running |
| **potoroo-lr3e4-ema** | 2026-09-18 | LLM v2 | – | fold 0 holdout **0.8570 @ep28** (stopped ep38) | – | – | – | – | **Weight EMA on the CNN arm: 0.8570 vs 0.8511 = +0.0059**, EMA selected in 36/38 epochs, mean +0.0082. So EMA helps BOTH architectures by a similar margin (+0.008 DINOv2, +0.006 CNN) — it is a general trainer improvement, not an architecture quirk, and the earlier reading that it favoured the ViT arm was premature. Still 0.008 under the 0.860 acceptance bar, so it does not revive the CNN encoder axis on its own |
| **tahr-cls-cv5** | 2026-09-18 | LLM v2 | per fold, ep 16–22 | **CV 0.8678 ± 0.0073** (0.8621 / 0.8590 / 0.8802 / 0.8682 / 0.8697), OOF(rank) 0.8675 | 0.7061 | 0.8748 | – | – | **7 anchored COMPARTMENT queries ×5 (hard finding→compartment table) on the CLS base: +0.0144 vs its control 0.8534, 5/5 folds; also above window-MIL ×5 (0.8620/0.8617) by +0.0058.** −0.0013 vs its per-finding twin `bharal-cls-cv5` (0.8691/0.8688) — inside noise, so 12 anchors and 7 compartments are locally equivalent at ×5, unlike fold 0 where bharal led by 0.0069. NOT submitted: it is a near-duplicate of a system already measured at LB 0.939, and a submission slot buys more as a blend probe or a TTA-policy test |
| **kea-wmil** | 2026-09-18 | LLM v2 | 0.9223 @ep17 | fold 0 holdout **0.8655 @ep17** (stopped ep27) | **0.7330** | 0.8756 | – | – | **Query-token row D (free, NO anchors) × REWEIGHT, wmil base: 0.8655 vs control 0.8649 = +0.0006, below the +0.002 gate — but the first unanchored arm whose gate actually OPENED (β −0.227, attn_max 0.57 vs ~0.001 for the additive twins).** So the earlier 'unanchored queries do nothing' reading was partly an artefact of the zero-init additive gate: given a join that engages, anchor-free queries reach parity, not harm. They still do not reach the anchored arms (+0.0017…+0.0024 on this base). Hard cohort 0.7330 is the best of any wmil arm (control 0.7027, bharal-wmil 0.7286) — worth noting if a tail-focused member is ever wanted. Slot-permutation control −0.0000 |
| **goral-wmil** | 2026-09-18 | LLM v2 | 0.9596 @ep27 | fold 0 holdout **0.8665 @ep27** (stopped ep37) | **0.7469** | 0.8759 | – | – | **7 anchored compartment queries × REWEIGHT, wmil base: +0.0016 (below gate) — and the coordinate-permutation control is only −0.0007, i.e. the ANATOMY IS NOT USED under this join**, against −0.013…−0.029 for the additive anchored arms. β grew to 0.343 and attention max to 0.60, so the block is fully engaged; it simply learns a non-geometric window weighting. With `kea-wmil` (unanchored × reweight, 0.8655, +0.0006) the two reweight arms sit within 0.001 of each other: **the JOIN decides whether the anatomical prior can be used, not merely whether queries help.** Hard cohort **0.7469 is the best of any window-MIL arm measured** (control 0.7027, kea 0.7330, bharal-wmil 0.7286) — flat aggregate, markedly better tail |
| **argali-wmil** | 2026-09-18 | LLM v2 | 0.9346 @ep19 | fold 0 holdout **0.8614 @ep19** (stopped ep29) | 0.7315 | 0.8719 | – | – | **12 anchored per-finding queries × REWEIGHT, wmil base: −0.0035 vs control 0.8649, and the coordinate-permutation control is −0.0006 — geometry unused, exactly as `goral-wmil` (−0.0007) showed for the compartment row.** β reached 0.229 and anchors moved ≤ 1.15 mm, so the block is engaged and the anchors are present; the join simply cannot exploit them. **This confirms across BOTH anchored rows: the additive join uses the anatomy (coords −0.013…−0.029), the reweight join never does (−0.0006, −0.0007).** Hard cohort 0.7315, again above the control's 0.7027 — the reweight arms consistently trade aggregate for tail |
| **wisent-wmil** | 2026-09-19 | LLM v2 | 0.9193 @ep17 | fold 0 holdout **0.8570 @ep17** (stopped ep27) | 0.7217 | 0.8687 | – | – | **Row D (free, NO anchors) × REPLACE, wmil base — the one join with NO gate, so the queries must carry the prediction alone: 0.8570 vs control 0.8649 = −0.0079.** This closes the anchor-free question across all three joins: additive 0.8641 (gate never opened), reweight 0.8655 (gate opened, parity), replace 0.8570 (no gate, clearly worse). Unanchored queries are not merely unhelpful — given full freedom they are worse than the base readout. The anatomy prior is what makes the query block work at all |
| **phascogale-f2** | 2026-09-20 | LLM v2 | – | **fold 2** holdout **0.8817 @ep31** (stopped ep41) | 0.7055 | 0.8959 | – | – | **Subset-distillation, fold-2 leg of the gate. 0.8817 vs its own fold-2 control wmil-ema-f2 0.8806 = +0.0011** (fold 0 was +0.0049). Hard 0.7055 vs 0.7014, typical 0.8959 vs 0.8945; K<=3 series 0.8256 vs 0.8388 = **−0.0132**, REVERSING fold 0's +0.0117 on the same cohort — the 'helps low-K studies' story is not supported across folds; what survives is a small gain on the K>=4 majority. **Two folds, both positive, mean +0.0030** — the sign repeats, the size does not. Fold 2 is the easy fold and its control was already strong (EMA worth +0.0059 there vs +0.0004 on fold 0), so there was less headroom |
| **wmil-ema-f2** | 2026-09-20 | LLM v2 | – | **fold 2** holdout **0.8806 @ep19** (stopped ep29) | 0.7014 | 0.8945 | – | – | **The missing control for the subset-distillation gate**: window-MIL + weight EMA on fold 2. It did not exist, so the fold-2 gate had to train it rather than compare against fold 0's number. **+0.0059 over non-EMA wmil-mlp-cv5 fold 2 (0.8747)** — note EMA was worth only +0.0004 on window-MIL fold 0, so its value on this readout is fold-dependent, and borrowing the fold-0 figure would have set the bar ~0.006 too low |
| **phascogale** | 2026-09-20 | LLM v2 | 0.9533 @ep28 | fold 0 holdout **0.8702 @ep28** (stopped ep38, last 0.8676) | 0.7323 | 0.8807 | – | – | **Subset-latent rung 2: subset->full DISTILLATION.** Teacher = the weight-EMA copy on the full present set (no grad); student = live model on a random strict subset; loss + 0.5*BCE(student, sigmoid(teacher/0.5)). One flag on the exact wmil-ema fold-0 command. **0.8702 vs control 0.8653 = +0.0049**, and it peaked at ep28 where the control needed ep37. Hard 0.7323 vs 0.7296, typical 0.8807 vs 0.8770. NOTE: on this arm the LIVE weights beat the EMA copy at the best epoch (0.8702 vs 0.8639) - the opposite of every other run, consistent with the distillation term already doing the smoothing EMA usually provides. One fold, one seed: fold 2 queued |
| **dunnart** | 2026-09-20 | LLM v2 | 0.9382 @ep18 | fold 0 holdout **0.8762 @ep18** (stopped ep28) | 0.7549 | 0.8861 | – | – | **Subset-latent rung 1 (HeMIS moment pooling)**: the across-series masked mean gains a second channel, the masked STD of the series tokens, through a ZERO-INIT head (step-0 output bit-identical to the control, verified). One flag on the exact bharal-cls-ema fold-0 command. **0.8762 vs control 0.8770 = −0.0008 overall: a NULL on the headline** — but hard cohort **0.7549 vs 0.7418 = +0.0131** and typical −0.0025 (same fold-0 holdout, 79 hard studies), i.e. the variance channel helps where the series disagree and costs where they agree. One fold, 79 studies: a hypothesis, not a result. The spread across series -- how many series are present and how much they agree -- adds nothing on top of their mean for this model. HeMIS (MICCAI 2016) is the baseline the subset-latent literature says to beat first; it is beaten by doing nothing |
| **bharal-seed777-f0** | 2026-09-21 | LLM v2 | – | fold 0 holdout **0.8746 @ep14** (stopped ep24) | 0.7394 | 0.8854 | – | – | **SEED REPLICATE of bharal-cls-ema fold 0 (seed 777 vs 2026), everything else identical.** 0.8746 vs 0.8770 = **the seed noise floor on this system is 0.0024** — larger than several single-fold deltas reported today. **Averaging the two seeds: 0.8801 at w=0.45, +0.0031 over the better seed**, seed-to-seed residual correlation **0.950** (our two production systems sit at 0.866). Near-zero diversity, real gain: variance reduction, the one mechanism with a perfect transfer record here. Pre-registered falsifier was < 0.002 — passed; folds 1-4 running |
| **bharal-cls-ema-cv5** | 2026-09-19 | LLM v2 | per fold, best ep 14–23 | **CV 0.8749 ± 0.0067** (0.8770 / 0.8630 / 0.8836 / 0.8741 / 0.8770), **OOF(rank) 0.8746** | **0.7146** | **0.8892** | – | – | **WEIGHT EMA (decay 0.999) on bharal, all five folds — the promotion the fold-0 result asked for.** Against the non-EMA `bharal-cls-cv5` (CV 0.8691, OOF 0.8688, hard 0.7062, typical 0.8760): **+0.0058 CV, +0.0058 OOF, 5/5 folds** (+0.0080 / +0.0043 / +0.0025 / +0.0073 / +0.0070). **Hard +0.0084, typical +0.0132** — positive on the tail, larger on the typical cohort. Method note: pooling ranks across folds instead gives hard +0.0022 / typical +0.0070, so the SIZE of the tail gain is method-sensitive while its sign and the typical>hard ordering are not. **The first system in this project to clear 0.87 on honest 5-fold CV.** **LB 0.941 (56356652), +0.002 vs non-EMA ×5 0.939; offset +0.066.** BUT see the blend row: EMA and model-blending turn out to be partial substitutes |
| **blend-bharalema-wmil** | 2026-09-19 | LLM v2 | – | **OOF(rank) 0.8802** at w_wmil=0.4 (per fold 0.8836 / 0.8680 / 0.8889 / 0.8791 / 0.8830) | – | – | – | – | **The blend gain SHRANK: +0.0056 over the EMA solo, against +0.0101 for the same blend without EMA.** Residual correlation between the members **rose 0.866 → 0.884**, exactly the risk pre-registered when the chain was armed. So EMA bought +0.0058 on the solo but only +0.0013 on the blend (0.8789 → 0.8802): **weight averaging over time and averaging over models are both variance reduction, and they overlap.** 11/12 labels positive; ACL now goes NEGATIVE in the blend (−0.0024), since the window-MIL member is much weaker there (0.8419 vs 0.8882). Weight 0.4 re-chosen by the probe, unchanged from the non-EMA blend |
| **bharal-cls-ema-f12** | 2026-09-19 | LLM v2 | – | fold 1 **0.8630 @ep23**, fold 2 **0.8836 @ep14** | – | – | – | – | **WEIGHT EMA on bharal, folds 1 and 2 — the 5-fold repeat the fold-0 result asked for.** Against the non-EMA `bharal-cls-cv5` on the same folds: fold 1 0.8630 vs 0.8587 (**+0.0043**), fold 2 0.8836 vs 0.8811 (**+0.0025**). With fold 0 (+0.0080) that is **3 of 3 folds positive, mean +0.0049**, but the spread across folds (0.0025 to 0.0080) is as wide as the effect, so the fold-0 +0.0080 was the optimistic end and not the typical one. Folds 3 and 4 running; the merge into `bharal-cls-ema-cv5` and the blend probe against wmil ×5 are queued behind them |
| **wmil-ema** | 2026-09-19 | LLM v2 | 0.9794 @ep37 | fold 0 holdout **0.8653 @ep37** (stopped ep47) | – | – | – | – | **WEIGHT EMA on the window-MIL config: +0.0004 vs control 0.8649 — a TIE, against +0.0080 on bharal and +0.0059 on the CNN.** The EMA still beat its own live weights in 44 of 47 epochs (mean +0.0055), so the mechanism works; it just buys window-MIL nothing. Plausible reason (hypothesis, untested): window-MIL's top-32-of-~2300 pooling is already an averaging operation, so weight averaging has less gradient noise left to remove. **Decision: do NOT spend 8.5 GPU-h on a wmil ×5 EMA rebuild.** The peak also moved late (ep 37 vs 33 without EMA), so a longer horizon is the only untested variant |
| **oribi-wmil-full** | 2026-09-16 | **oribi** (v2 levels remapped per finding to gold-calibrated P(rubric+ \| level)) | 0.9712 (ep30) | in-sample fold-0 0.9417 @ep30 — NOT a held-out score (full-data run; monitor scored on the OLD labels) | – | – | – | **0.934** | **LB PROBE OF THE LABEL DEFINITION, NEGATIVE/NEUTRAL.** Full-data ×1, average of epochs 22–30, 6,726 s; identical recipe and seed to `wmil-full-avg22-30` (in-sample 0.9566, **LB 0.935**), only `--train-label-table` changed. LB −0.001 = inside the inconclusive band (|Δ| < 0.004). Targets moved measurably closer to gold (LOO Brier 0.146 → 0.123, log-loss 0.450 → 0.390) and the LB did not move: soft-value calibration alone does not transfer. Next formulation is the rubric-GRADE extraction (which cells are positive), not the values. Packaged `weights_oribifull`, path check vs saved preds PASS |
| **bontebok-wmil** | 2026-09-14 | LLM v2 | 0.8778 | CV 0.8707 (0.8734 / 0.8598 / 0.8835 / 0.8667 / 0.8700) | 0.7143 | 0.8837 | – | – | tenrec-style stacker using ONLY the k6 windows production already computes (babirusa dump restricted to k6 centres) → +0.0087 CV vs k6 0.8620 at ≈ zero extra inference. **Geometry control `bontebok-wmil-shufgeom` (features lifted with another study's pose) = CV 0.8689 (hard 0.7112, typical 0.8817, train 0.8763): correct geometry adds only +0.0018 (5/5 folds, +0.0003…+0.0032); most of the gain is non-geometric summary statistics of wmil's own patch logits.** Stacker family lost on LB (tenrec step3 −0.004), so not submitted |
| **tenrec** | 2026-09-14 | LLM v2 | – | **CV 0.8777 ± 0.0070** (0.8794 / 0.8685 / 0.8898 / 0.8752 / 0.8754) · OOF(rank) 0.8773 | 0.7258 | 0.8899 | – | – | **STACKING DIAGNOSTIC, NEEDS EVERY-SLICE WMIL AT DEPLOY.** Fold-aware per-label logistic (C nested by inner CV, chosen 0.01 on all folds) over [wmil-mlp-cv5 k6 OOF logit + 48 babirusa cross-plane consensus features (wmil's own per-patch logits on EVERY slice, fold-k model on fold-k val, lifted to the 32³ grid) + slot presence]. **+0.0156 OOF / +0.0157 CV vs `wmil-mlp-cv5` (0.8617), 5/5 folds (+0.012…+0.020), hard +0.021, all 12 labels up** (Lateral OA +0.026, MCL +0.025, ACL +0.021). Same model's outputs re-read, not a new family, so LB transfer is untested. Deploy-cost study (slice subsampling vs T4 8 h budget) in EXPERIMENTS. `register_folds.py` pooling: hard 0.7222 / typical 0.8864 |
| **tenrec-tta** | 2026-09-14 | LLM v2 | – | **CV 0.8786 ± 0.0068** (0.8797 / 0.8698 / 0.8905 / 0.8764 / 0.8764) · OOF(rank) 0.8782 | 0.7266 | 0.8908 | – | – | Same head on the SHIPPED `wmil-mlp-cv5-tta` OOF (0.8677, LB 0.942). **+0.0105 OOF / +0.0106 CV, 5/5 folds (+0.007…+0.015), hard +0.014, all 12 labels up.** Smaller gain than on k6 because TTA already takes part of the extra-window variance reduction; head outcomes nearly equal (0.8782 vs 0.8773). STACKING DIAGNOSTIC, needs every-slice wmil at deploy. `register_folds.py` pooling: hard 0.7225 / typical 0.8870 |
| tucotuco | 2026-09-14 | LLM v2 | 0.8967 (clean, best ckpt) | fold 0 holdout **0.8151 @ep52** (60 ep, patience off; last 0.8146) | 0.6441 | 0.8277 | – | – | 3D-lift branch: **markhor on concat(olinguito projection ×23, raw PCA-128) tokens** (olinguito: label-free cross-plane alignment fit on fold-0 train studies; ×23 balances per-channel RMS, first-batch ratio 0.95). **−0.0266 vs markhor fold 0 (0.8417): ladder FAIL**, hard −0.056, typical −0.023, per-study median −0.0074 (46 % helped), all 12 labels down (MCL −0.101, ACL / PF OA −0.030, Synovitis / Medial OA −0.028). Slower learner, not overfit: val 0.762 vs 0.810 @ep20, train 0.882 vs 0.933 @ep60. Stage3 grads low through ep10–20 (0.0025–0.0034), then rise; the ep14/15 stall rule passed. Adapter uses the projected channels (10–15 % of weight energy, column norms ~3× init). Residual corr with wmil 0.871 vs markhor 0.880. Single seed, not a verdict. Stopped predecessor `sitatunga` (scale 1, not a result) |
| dibbler | 2026-09-14 | LLM v2 | 0.8890 (clean, best ckpt) | fold 0 holdout **0.8207 @ep41** (60 ep, patience off; last 0.8181) | 0.6436 | 0.8343 | – | – | 3D-lift branch, option (a): **tucotuco with the adapter's 64 olinguito columns ZERO-INITIALISED** (RNG replay, so step 0 is numerically identical to markhor: init loss 0.5038855 = markhor, first-batch logits max \|diff\| 0.0). **−0.0210 vs markhor fold 0 (0.8417): ladder FAIL**, hard −0.0565, typical −0.0163, per-study median −0.0068 (44 % helped); 10/12 labels down (MCL −0.092, Baker's −0.037, PF OA −0.030). +0.0056 vs tucotuco (≈1.3× one-fold noise). The zero columns reopened: olinguito weight share 0 → 7.9 % @ep5 → 12.1 % @ep10, then flat at 11–12 % (tucotuco 10–15 %). Val splits from markhor in the same ep5–10 window (0.729 vs 0.743 @ep10). Predictions end closer to tucotuco's (Spearman 0.809) than to markhor's (0.772). So the deficit is not an init artefact: training itself puts weight on the aligned channels. Residual corr with wmil 0.878 vs markhor 0.880. Stall rule passed (stage3 0.0029/0.0032). Single seed, not a verdict |

**Noise floors on this fold (use these before calling any delta real):** same-seed run-to-run
≤ ~0.002 (GPU nondeterminism, measured above); across seeds ~0.002 sd (the four fold-0
members). Treat < ~0.004 on one fold as nothing.

## 🎯 First real-metric observations (2026-08-14)

| submission | ref | public LB | local CV |
|---|---|---|---|
| ours — 5 folds rank-mean | 55513030 | **0.894** | 0.8424 |
| blend — ours + package 50/50 | 55513035 | **0.894** | OOF 0.8496 |

Rank 536 / 1545 teams; leaderboard top is 0.946.

**Proxy→true offset = +0.052** (LB above CV). Structural, not noise: the CV scores agreement
with LLM-*derived* labels while the LB scores agreement with real radiologist annotations.
Add ~0.05 when reading a CV as an LB estimate, and re-measure whenever the label set changes.

**The blend and the single system are indistinguishable on the LB** — the leaderboard reports
3 decimals and both are 0.894, so the OOF-predicted +0.0075 for blending is below the
resolution of the public score. It is not evidence the blend failed, and not evidence it
helped. A cleaner test would need either more LB precision or a private-LB comparison.

**Package reference, per fold (4 seeds each) — what a real CV would be compared against:**

| fold | member holdouts | mean | seed sd |
|---|---|---|---|
| 0 | 0.8381 / 0.8335 / 0.8383 / 0.8375 | **0.8369** | 0.0020 |
| 1 | 0.8305 / 0.8325 / 0.8320 / 0.8279 | 0.8307 | 0.0018 |
| 2 | 0.8600 / 0.8595 / 0.8570 / 0.8583 | 0.8587 | 0.0012 |
| 3 | 0.8314 / 0.8314 / 0.8285 / 0.8380 | 0.8323 | 0.0035 |
| 4 | 0.8438 / 0.8423 / 0.8432 / 0.8330 | 0.8406 | 0.0044 |

Mean of the five fold means = **0.8398** — the closest thing to a CV the package has.
**Fold-to-fold sd 0.0101**, i.e. which fold you hold out matters 5× more than which seed you
use. True OOF of the 20-member rank-mean ensemble over all 4407 studies = **0.8486**.
| v2radio-v4h ×5 | C-RADIOv4-H, unfreeze 6/32 @ lr 8e-6, k_eval 6, fp16 | **0.8528 ± 0.0097** | OOF-rank 0.8524 | hard 0.6717 | typical 0.8678 | LB pending (55685363); fp32 attempt 55682799 timed out → 0.500 |
| v3-dinobase-frozen6 (4 folds) | DINOv3-base, unfreeze 6/12 @ lr 8e-6, identical recipe | 0.8318 ± 0.0132 | OOF-rank 0.8317 | hard 0.6320 | typical 0.8493 | 4/4 folds negative vs DINOv2-small; ≈ −0.021 vs DINOv2-base; paused fold 4 ep22 |
| v2base-slotattn1 (arm B) | DINOv2-base + cross-slot attention ×1 over the 6 slot tokens, otherwise identical to v2-dinobase-frozen6 | 4-fold Δ **−0.0014 ± 0.0047** (f0 −0.0016, f1 +0.0048, f2 −0.0023, f3 −0.0065) | not pooled (fold 4 partial) | not computed | not computed | null — not promoted; fold 4 stopped at ep12 by user decision once the mean was unambiguously flat |
| v2base-mirror05 | DINOv2-base + mirror-to-opposite-knee aug (p=0.5) with medial/lateral label swap | 3-fold Δ **+0.0018** (f0 −0.0005, f1 +0.0056, f2 +0.0002) | not pooled | not computed | not computed | null — stated mechanism disproven (med/lat pred correlation rose) |
| v2base-labelq4 | DINOv2-base + 12 label queries cross-attending the 6 slot tokens (4 heads, residual) | 3-fold Δ **−0.0002** (f0 −0.0026, f1 +0.0055, f2 −0.0036) | not pooled | not computed | not computed | null — routing after within-slot pooling is too late |
| v2base-flatpool | DINOv2-base, gated attention pool over triplets REPLACED by a parameter-free mean (−197K params) | **CV 0.8545 ± 0.0099** (Δ +0.0011 ± 0.0047 vs control, 4/5 folds positive) | not pooled | not computed | not computed | accuracy at noise floor; strictly simpler+faster at equal accuracy — better model on efficiency grounds |

## 🥇 Window-MIL + TTA — best local numbers on this project — 2026-09-09

Same five checkpoints as the row below, re-scored under the established TTA policy
`infer_v2.TTA_VIEWS` = [(k_eval=10, no transform), (k_eval=6, 5% shift)], probabilities
averaged. **Re-measured on these weights, not assumed** — `outputs/wmil_tta.log`,
`models/wmil-mlp-cv5-tta/tta_scores.json`.

| | control `v2-dinobase-frozen6` | wmil-mlp | **wmil-mlp + TTA** |
|---|---|---|---|
| CV | 0.8534 ± 0.0102 | 0.8620 ± 0.0085 | **0.8679** |
| OOF (rank-pooled, 4407) | 0.8532 | 0.8617 | **0.8677** |
| **hard** (441) | 0.6695 | 0.7027 | **0.7121** |
| typical | 0.8618 | 0.8720 | **0.8810** |
| Δ vs control | — | +0.0086 | **+0.0145** |

| fold | 0 | 1 | 2 | 3 | 4 | mean |
|---|---|---|---|---|---|---|
| no TTA | 0.8649 | 0.8485 | 0.8747 | 0.8587 | 0.8630 | 0.8620 |
| **TTA** | 0.8694 | 0.8547 | 0.8799 | 0.8664 | 0.8693 | **0.8679** |
| Δ | +0.0044 | +0.0062 | +0.0052 | +0.0077 | +0.0062 | **+0.0059** |

**5/5 folds positive**, and +0.0059 is *larger* than the +0.0041 the same policy gave the
CLS-readout family. Cumulative hard-cohort gain over the control is **+0.0426**.

**Eval-path check, asserted not eyeballed**: the no-TTA column reproduces each fold's recorded
`best_holdout` to <1e-4 (0.8649/0.8485/0.8747/0.8587/0.8630 exactly), and the script aborts if
it does not — a TTA delta measured on top of a drifted eval path would be meaningless. The eval
path is also bit-reproducible across runs (identical numbers on two independent invocations),
unlike training, which is not.

⚠️ **One thing this TTA policy does that it did not do for a mean-pooled readout.** View 1 uses
`k_eval=10`, so a series offers 10×576 = 5760 candidate windows instead of 6×576 = 3456, while
top-k stays fixed at 32 — the effective quantile moves from the top 0.93% to the top 0.56%
between the two views. For a top-k readout that is a real distribution shift, not just a
different crop. It is working (5/5 folds), but it means the k-sweep next step is now also a
question about TTA, and a k proportional to the candidate count may do better than either.

Runtime cost: TTA is ~2.7× the inference time (66 s → 176 s per fold locally). The efficiency
track charges the full notebook wall-clock and **+0.001 AUC buys ~72 s**, so on that leaderboard
the TTA variant needs its LB gain to be worth roughly an extra hour at 1300 studies.

## 🥇 Window-MIL `mlp` — FULL 5-FOLD OOF — 2026-09-09 — best single system on OOF

**`models/wmil-mlp-cv5/`, campaign `window-mil`, registered.** All 4407 studies, all 5 folds,
seed 2026. Control `v2-dinobase-frozen6`: same backbone, recipe, label set and folds — the only
difference is window-MIL replacing the CLS readout.

| | control | **wmil-mlp** | Δ |
|---|---|---|---|
| **CV** | 0.8534 ± 0.0102 | **0.8620 ± 0.0085** | **+0.0086** |
| **OOF (rank-pooled, 4407)** | 0.8532 | **0.8617** | **+0.0085** |
| **hard (441 frozen)** | 0.6695 | **0.7027** | **+0.0332** |
| typical (3966) | 0.8618 | **0.8720** | +0.0102 |

| fold | control | wmil-mlp | Δ | best ep |
|---|---|---|---|---|
| 0 | 0.8505 | **0.8649** | +0.0144 | 33 |
| 1 | 0.8378 | **0.8485** | +0.0107 | 25 |
| 2 | 0.8697 | **0.8747** | +0.0050 | 17 |
| 3 | 0.8546 | **0.8587** | +0.0041 | 31 |
| 4 | 0.8542 | **0.8630** | +0.0088 | 24 |

**5/5 folds positive**, and the spread TIGHTENS (0.0102 → 0.0085). **The hard-cohort gain is
+0.0332 — 3.9× the average gain**; scores here are tail-driven, so this is the direction that
matters. This is the largest single-system gain over `v2-dinobase-frozen6` measured on this
project, and it beats the previous best single-system OOF (0.8532) by +0.0085.

Per-label, sorted by delta — the gain is concentrated in the labels the control was WORST at:

| label | control | wmil | Δ |
|---|---|---|---|
| PF OA | 0.8014 | 0.8310 | **+0.0297** |
| Lateral Meniscus | 0.8151 | 0.8445 | **+0.0294** |
| Baker's | 0.8848 | 0.9055 | +0.0208 |
| Lateral OA | 0.8113 | 0.8274 | +0.0161 |
| Contusion | 0.8536 | 0.8648 | +0.0112 |
| Synovitis | 0.8651 | 0.8762 | +0.0112 |
| MCL | 0.8115 | 0.8211 | +0.0096 |
| Fracture | 0.8754 | 0.8838 | +0.0084 |
| Effusion | 0.8328 | 0.8382 | +0.0054 |
| Medial OA | 0.8734 | 0.8754 | +0.0021 |
| ACL | 0.8393 | 0.8365 | −0.0029 |
| Medial Meniscus | 0.8971 | 0.8928 | −0.0043 |

The control's three weakest labels (PF OA 0.8014, Lateral OA 0.8113, MCL 0.8115) gain
+0.0297/+0.0161/+0.0096; its two strongest (Medial Meniscus 0.8971, ACL 0.8393) are the only two
that regress, both by <0.005. Consistent with the MIL hypothesis: finding a small positive region
helps most where the finding is focal and the global readout was diluting it.

⚠️ **NO LB NUMBER.** DINOv2-family proxy→LB offset is +0.066/+0.068 — 0.8620 is not an LB
estimate, and per governing fact #1 this must not be ranked against another family on OOF.
Untested: whether it survives blending (a member's blend value is decorrelation, not accuracy).

**Measured caveat on per-fold deltas.** A same-seed, same-flag rerun of fold 4 (the killed
ep16 run vs this one) diverged by up to 0.018 at matched epoch, mean absolute 0.0044 — training
here is not bit-reproducible (cuDNN autotuning, non-deterministic backward scatter-adds, fp16
grad-guard skipping different steps). So single-fold deltas of +0.004–0.005 (folds 2, 3) are
NOT individually resolved; the 5-fold mean averages five draws and is the sound number.
Val-optimal selection over ~30 noisy epochs also flatters absolute levels by roughly the
per-epoch noise — applied identically to control and variant, so the comparison is fair.

## Window-MIL — 4-fold result for the `mlp` head — 2026-09-09

**`models/wmil-mlp-cv4/`, campaign `window-mil`, registered.** Control `v2-dinobase-frozen6`,
same backbone / recipe / label set / folds; the only difference is window-MIL replacing the CLS
readout. Fold 4 was killed mid-training at the user's request and is EXCLUDED (see below); it is
being retrained.

| fold | control | **wmil-mlp** | Δ |
|---|---|---|---|
| 0 | 0.8505 | **0.8649** @ep33 | **+0.0144** |
| 1 | 0.8378 | **0.8485** @ep25 | **+0.0107** |
| 2 | 0.8697 | **0.8747** @ep17 | **+0.0050** |
| 3 | 0.8546 | **0.8587** @ep31 | **+0.0041** |
| **CV (4 folds)** | **0.8531 ± 0.0114** | **0.8617 ± 0.0095** | **+0.0086** |

Cohorts, both restricted to the same 3537 studies (folds 0–3) so they are comparable:

| | control | wmil-mlp | Δ |
|---|---|---|---|
| OOF (rank-pooled) | 0.8531 | **0.8615** | **+0.0084** |
| **hard** (360 of the 441 frozen) | 0.6753 | **0.7014** | **+0.0261** |
| typical | 0.8686 | **0.8754** | +0.0068 |

**The tail gain is 3× the average gain.** Per §"After EVERY scored experiment" rule 5, a change
that improves the average but not the tail is cosmetic; this is the opposite pattern.

Per-fold deltas run **inversely to control strength** — the control's two weakest folds (0.8378,
0.8505) give +0.0107/+0.0144, its strongest (0.8697) gives +0.0050. A method lifting the floor,
and the inverse of the phase-2 fine-tune whose fold-0 gain reversed on fold 2.

⚠️ **4 folds, not 5.** Above the project's ≥3-fold rule but short of the FULL-OOF standard, so
this is not yet a headline number. Fold 4 (control 0.8542) was killed at ep16 reading 0.8637;
that is a mid-training checkpoint, not a val-optimal one — every other fold peaked between ep17
and ep33 and then decayed (fold 3 fell 0.8587 → ~0.851 over its last ten epochs) — so counting it
would inflate the CV and break the ship-the-val-optimal-checkpoint rule. Retraining from scratch
(`train_v2_folds.py` has no per-fold resume); the killed artefacts are kept at
`models/wmil-mlp-f134/fold4_KILLED_ep16/`.

**No LB number.** The DINOv2-family proxy→LB offset is +0.066/+0.068, so 0.8617 is not an LB
estimate.

## Window-MIL (patch-level prediction + hierarchical top-k / max) — 2026-09-09

**2-fold SCREEN, folds 0 and 2 only, seed 2026.** Below the project's ≥3-fold rule, so these rows
**rank the three head variants; they do not conclude.** Folds 0 and 2 are the extremes of baseline
quality (0.8505 / 0.8697) and fold 2 is where the phase-2 fine-tune's fold-0 gain reversed, so a
fold-0-only screen structurally cannot see that failure mode. Control = `v2-dinobase-frozen6`
(same backbone, same recipe, CLS pooling): fold 0 **0.8505**, fold 2 **0.8697**, mean 0.8601.

| variant | head params | fold 0 | fold 2 | 2-fold mean | sd | wall | note |
|---|---|---|---|---|---|---|---|
| `v2-dinobase-frozen6` (control) | 3.1K study head | 0.8505 | 0.8697 | 0.8601 | 0.0136 | 7.5 h (5 folds) | CLS pooling, no per-window prediction |
| dpt m1-attn (for contrast) | — | 0.8488 | — | — | — | — | −0.0017; decoder substitutes for the CLS readout |
| **wmil-linear** | 3.1K | 0.8584 @ep17 | 0.8745 @ep18 | **0.8664** (+0.0064) | 0.0081 | 3.00 h | 2/2 folds over the +0.003 bar |
| **wmil-per_series** | 6.2K (6 slot heads) | 0.8582 @ep25 | 0.8707 @ep23 | **0.8644** (+0.0044) | 0.0062 | 3.62 h | fold-0 gain did NOT transfer (+0.0010 on fold 2) |
| **wmil-mlp** | 68.9K | **0.8649** @ep33 | **0.8747** @ep17 | **0.8698** (+0.0097) | **0.0049** | 3.57 h | best on both folds, tightest spread → promoted to 5 folds |

Partial pool over folds 0+2 for `wmil-mlp`
(`outputs/smoke_runs/wmil_merge_smoke/scores.json`, via the canonical
`wmil_merge_folds.py` → `register_folds.py` path): OOF-rank **0.8694**
(raw-pooled 0.8668 — rank-normalisation is worth +0.0026 here),
**hard 0.7152** on the 165 of 441 frozen hard studies that fall in folds 0+2, typical 0.8784.
The hard figure is a PARTIAL cohort and is not comparable to a 5-fold hard number.
Weakest labels: PF OA 0.8336, Lateral OA 0.8348, MCL 0.8401. Strongest: Fracture 0.9167,
Baker's 0.9113.

**Head capacity is irrelevant across a 22× range** (3.1K → 68.9K gives +0.0064 / +0.0044 / +0.0097,
a spread smaller than the fold-to-fold sd). The mechanism is the AGGREGATOR: top-32 mean over
per-window probabilities, then max over present series. That non-linearity is what the DPT
campaign's `a0-spatial-attn` lacked — attention over patch features with a linear head is
prediction-pooling in disguise (`mean(W·x) == W·mean(x)`) and measured +0.0008.

### Uncertainty weighting of windows — 3 schemes, all NEGATIVE (fold 0, `wmil-linear` ckpt)

Post-hoc, inference only, `outputs/wmil_probe.log`. Plain top-32 reproduces the checkpoint to
0.8584/0.8584, so the eval path is verified.

| scheme | AUC | Δ |
|---|---|---|
| plain top-32, canonical view | 0.8584 | — |
| **ordinary TTA, mean of 8 slice-jittered views** | **0.8624** | **+0.0041** |
| MC-dropout precision weighting, w = 1/σ² (8 passes) | 0.8535 | −0.0048 |
| jitter precision weighting, w = 1/σ² (8 views) | 0.8433 | −0.0150 |
| ↳ **shuffled-σ control** (same weights, permuted over windows) | 0.8458 | −0.0126 |

**The shuffled control kills the mechanism, not the signal.** Randomly permuting σ across windows
scores 0.8458, i.e. **BETTER than the real σ's 0.8433** — real per-window uncertainty is worse than
random at deciding which windows to trust. Mean jitter σ is 0.0043, so 1/σ² hands nearly all mass
to windows whose variance is ~0, and a window that does not move under input perturbation is
usually a saturated background patch. The scheme systematically upweights the least informative
windows; shuffling breaks that adverse coupling, which is why it helps. Per-slot σ is sensibly
ordered (COR_FLUID_FS least stable 0.0685, SAG_FLUID_NOFS most stable 0.0449), so the information
exists — `1/σ²` is the wrong way to spend it. **Ordinary TTA over the same 8 passes is the one
positive result, and TTA is the mechanism that has transferred ~1:1 to LB before (+0.0027 local →
+0.002 LB).**

### Where the top-32 windows land (artefact check, `NEXT_STEPS_windowmil.md` §6)

Central 12×12 holds **46.8%** of picks vs 25% uniform (1.87×) — the model looks at the joint, not
the background. Per-slot share tracks the slot-drop ablation: AX_FLUID_FS 21.6% (costliest to
drop, −0.0266), COR_FLUID_FS 21.1%, SAG_FLUID_FS 20.1%, COR_T1 14.3%, SAG_FLUID_NOFS 13.7%,
SAG_T1 9.1% (cheapest to drop, −0.0011).

**But one cell — the (0,0) corner — takes 8.85% of all top-32 picks, 52× uniform.** Row 0 is at
3.04× and col 0 at 2.95× while row/col 23 are near zero; the full outer ring is only 1.07×, which
is why a ring-wide test misses it. Its high-σ fraction is **0.40 vs 0.56 in the central 12×12**,
i.e. the corner is MORE stable than the joint region — the signature of a saturated
padding/normalisation response, not anatomy. ~9% of the window budget is spent on a cell that
cannot contain a knee. Untested fix: mask the border ring from the top-k candidate set (one flag).

## 3D-aggregation campaign, Tier 1c — read ALL 24 slices at inference — 2026-09-10

Post-hoc on the finished `wmil-mlp-cv5` checkpoints (`scripts/wmil_keval_sweep.py`,
`models/wmil-mlp-cv5-keval/keval_sweep.json`), no retraining. The (k_eval=6, top-32) cell
reproduces every fold's recorded score exactly and the script aborts otherwise.

| cell | k_eval | top-k | z-filter | CV | Δ | folds+ |
|---|---|---|---|---|---|---|
| control | 6 | 32 | none | 0.8620 | — | — |
| **all 24 slices** | **8** | **32** | none | **0.8639** | **+0.0019** | **5/5** |
| all 24, quantile-matched | 8 | 43 | none | 0.8639 | +0.0020 | 5/5 |
| sharper selection only | 6 | 43 | none | 0.8615 | −0.0005 | 1/5 |
| post-hoc z-smooth | 6 / 8 | 32 | [.25,.5,.25] | 0.8441 / 0.8503 | −0.018 / −0.012 | 0/5 |
| post-hoc z-pair | 6 / 8 | 32 | adjacent-pair MIN | 0.8336 / 0.8446 | −0.028 / −0.017 | 0/5 |

Per-fold Δ for k8/top-32: +0.0004 / +0.0019 / +0.0024 / +0.0035 / +0.0014 — not one negative cell
in 10. **A free +0.0019 at inference, ~33% more forward passes.** The quantile-matched top-k was
the right control and does not matter (0.8639 both ways), so the effect is the extra slices, not
the selection sharpness — confirmed by k6/top-43 being flat.

**Fixed depth priors imposed post-hoc on a flat-trained model are strongly negative, 0/5.** That
settles one thing only: a depth prior has to be trained in or not used. Whether a trained-in one
helps is what the T1a/T1b screens measure. The size of the damage (pair −0.028) also says that at
this triplet spacing many top windows are NOT corroborated by their z-neighbour — consistent with
1–2-slice-thick findings living in a single triplet, which is why the learned GRU (no fixed prior)
was moved to the front of the training queue.

## Tier 2, Gate #0 — frozen Raptor-style DINOv2-L PASSES — 2026-09-10 01:30

`scripts/embed_raptor.py` (all 24 slices × 6 slots, frozen `vit_large_patch14_dinov2`, 28.8 min
for 4407 studies) + `scripts/gate0_residual.py` (fold-aware ridge on `wmil-mlp`'s OOF residual vs
a row-shuffled control; probe; rank-blend). `outputs/gate0/`.

| view | resid R² cand / shuf (α swept) | resid corr cand / shuf | probe AUC cand / shuf | rank-blend Δ cand / shuf |
|---|---|---|---|---|
| CLS (6×1024) | **+0.030** / −0.010 | **+0.169** / −0.028 | 0.7615 / 0.4931 | **+0.0065** / −0.0023 |
| mean-patch (6×1024) | **+0.031** / −0.010 | **+0.172** / −0.021 | 0.7659 / 0.4996 | **+0.0070** / −0.0020 |
| rproj K=16 (pooled) | +0.018 / −0.004 | +0.138 / −0.076 | 0.7269 / 0.5004 | +0.0045 / −0.0019 |

**A frozen DINOv2-L that has read every slice knows things the fine-tuned DINOv2-B does not.** The
shuffled control sits at chance on every statistic, so this is content, not regularisation. The
blend gain (+0.0065–0.0070, in-sample weight) is the decorrelation value — the only reason to add a
member — and it is the size of the TTA gain. Nested-weight blend figure: see EXPERIMENTS.

**Statistic corrected mid-run.** The first pass used ridge α=100 on 6,150 features × ~3,500 rows
and produced NEGATIVE held-out R² on both arms (−0.49 vs −0.59); a gap between two overfit fits is
not evidence. Re-run with α ∈ {1e2..1e5}, best per arm: candidate peaks at α=1e5 (+0.030),
shuffled never leaves ≤0. Correlation and blend value never depended on the fit and were unchanged.

**Consequence queued:** Tier 3 — fine-tune DINOv2-L in the identical window-MIL recipe
(`models/wmil3d-dinoL`, batch 2), 4th in the training lane.

## TTA with the k=6 view moved to k=8 — does NOT stack on TTA — 2026-09-10

`wmil_tta_eval.py --views 10:none,8:shift`, all 5 folds: 0.8694 / 0.8552 / 0.8802 / 0.8665 / 0.8680 vs the shipped policy's
0.8694 / 0.8547 / 0.8799 / 0.8664 / 0.8693. **CV 0.8679 vs 0.8679 — identical to 4 dp; OOF 0.8677 vs 0.8677**
(hard 0.7149 vs 0.7121). The k=10 view already reads all 24 slices and the
probability average dilutes the second view. k_eval=8 is the win for the NO-TTA path (cheap /
efficiency-track); TTA already captures it. Nothing to ship here.

## Tier 2, Gate #0 — frozen V-JEPA 2 ViT-L (slices-as-frames) PASSES — 2026-09-10 01:37

`scripts/embed_vjepa.py`: 16 of 24 slices as a 16-frame clip @256, `facebook/vjepa2-vitl-fpc64-256`,
2048×1024 tokens mean-pooled per slot, 10.2 min for 4407 studies. Same gate as Raptor.

| candidate | resid R² cand / shuf | resid corr cand / shuf | probe AUC | blend Δ in-sample / **nested-w** |
|---|---|---|---|---|
| Raptor DINOv2-L, CLS | +0.030 / −0.010 | +0.169 / −0.028 | 0.7615 | +0.0065 / **+0.0060** |
| **V-JEPA 2 ViT-L** | **+0.031** / −0.011 | **+0.171** / −0.023 | **0.7688** | **+0.0076 / +0.0076** |

The video model — the only candidate whose pretraining explicitly learned how content changes
along the stacking axis — is marginally the stronger frozen member: higher probe AUC and the
larger blend gain, and its nested-weight blend equals its in-sample one (the weight choice is
stable across folds). Shuffled controls at chance on every statistic for both.

**Family note.** Raptor is DINOv2 — within the family whose proxy→LB offset is measured
(+0.066/+0.068), so a blend with `wmil-mlp` is admissible under governing fact #1. V-JEPA is a
NEW family with no measured offset; a blend that includes it cannot be ranked on OOF against
anything and needs its own LB observation first.

**Raptor + V-JEPA combined (L2-normalised per slot, concatenated, 12,294 dims):** resid R²
+0.034 vs −0.015 shuffled, corr +0.182, probe 0.7675, nested blend **+0.0072**. Against +0.0060
(Raptor) and +0.0076 (V-JEPA) alone: **the two are largely redundant in what they add to
`wmil-mlp`.** Their raw embeddings barely correlate (0.015 on a crude per-study proxy), so the
overlap is specifically in the residual-relevant subspace — both encoders are seeing the same
thing the fine-tuned -B misses, most plausibly "the other 6 slices" plus the frozen-vs-fine-tuned
generalisation gap. Practical consequence: one frozen member, not two; and the Tier-3 `dinoL`
fine-tune is the attempt to put that information INSIDE a single model with a known-family offset.
Probe OOFs saved to `outputs/gate0/*_probe_oof.csv` so the blends can be registered and audited.

**Blends registered** (`scripts/register_probe_blend.py`, nested weight, explorer campaign `3d-aggregation`):

| run | OOF (rank) | CV | hard (441) | typical | Δ OOF / Δ hard vs wmil-mlp |
|---|---|---|---|---|---|
| wmil-mlp-cv5 | 0.8617 | 0.8620 ± 0.0085 | 0.7027 | 0.8720 | — |
| **blend-wmil-vjepa** | **0.8693** | 0.8695 ± 0.0076 | 0.7058 | 0.8830 | **+0.0076 / +0.0031** |
| blend-wmil-raptor | 0.8677 | 0.8681 ± 0.0071 | 0.7045 | 0.8813 | +0.0060 / +0.0018 |

⚠️ **The blend gain is mostly on the TYPICAL cohort** (+0.011) and only +0.002–0.003 on the hard
cohort — the opposite shape from window-MIL itself (+0.033 hard vs +0.010 typical). Per rule 5
that is closer to cosmetic than the headline suggests: the frozen members are helping on studies
the model already gets mostly right. Combined with governing fact #2 (three local blend gains,
≤0 on LB), this is a candidate to *measure* on the LB, not a candidate to ship on OOF.

## Tier 1b — trained-in depth GRU: NULL — 2026-09-10 05:24

`models/wmil3d-depth-gru/` (`--window-depth gru`): per-patch bidirectional GRU along the triplet
axis, residual, zero-init output (bit-exact the control at step 0; gradient unblocks at step 1 —
both verified before launch). 362K params, +11% epoch time. Screen folds 0 and 2, seed 2026,
recipe otherwise byte-identical to `wmil-mlp`. 3.7 h.

| | fold 0 | fold 2 | 2-fold mean |
|---|---|---|---|
| wmil-mlp (control) | 0.8649 @ep33 | 0.8747 @ep17 | 0.8698 |
| **wmil3d-depth-gru** | 0.8620 @ep27 | 0.8765 @ep25 | **0.8692** |
| Δ | −0.0029 | +0.0018 | **−0.0006** |

Both deltas inside the 0.0044 same-seed run-to-run noise measured on fold 4. Curve shape: the
GRU never led the control by more than jitter at matched epochs on either fold (running mean
of the delta −0.003 on f0, +0.001 on f2), and its train AUC ran ~0.01 HIGHER than the control's
at matched epochs — the extra capacity fit the training set and found nothing on held-out. Both
"gains" (f2 ep25) and "losses" (f0 ep33) are single-epoch spikes of the kind every run here shows.

**Read together with the post-hoc z-filters (0/5 folds, −0.012…−0.028):** a learned, unconstrained
depth model and two fixed depth priors, attacked from opposite directions, agree that at THIS
triplet spacing (k_train=4 over the 0.2–0.8 band ≈ 3 slices apart) there is no exploitable
structure along z beyond what the flat top-k bag already captures. The one depth lever that DID
pay was simply reading all 24 slices (+0.0019, 5/5).

Not a kill of "3D": it is a measurement that the depth AXIS of the current representation is
exhausted. Untested reformulations that change the representation rather than the aggregator:
denser triplets (k_train 6–8, adjacent triplets ~1–2 slices apart, where a GRU has neighbours
that actually overlap); or a 3D window (z, r, c) at the PATCH-EMBED level rather than after the
2D encoder.

## 🥇 LB RESULT — window-MIL is the new best system — 2026-09-10 08:17

| ref | submission | local OOF | **public LB** | offset | Δ vs prev best 0.923 |
|---|---|---|---|---|---|
| **56129528** | window-MIL ×5 **+ TTA** | 0.8677 | **0.942** | +0.074 | **+0.019** |
| **56129452** | window-MIL ×5, no TTA | 0.8617 | **0.938** | +0.076 | **+0.015** |

The pair isolated one variable (same 5 checkpoints, same dataset, `tta` flag only): TTA's local
+0.0059 became **+0.004 on the LB** — ~70% transfer, in line with the prior +0.0027 → +0.002.
**The window-MIL family's proxy→LB offset is +0.074/+0.076**, the largest measured on this project
(DINOv2-CLS +0.066/+0.068, baseline +0.042) — so window-MIL's advantage on the real metric is
LARGER than its OOF advantage suggested (+0.0085 OOF → +0.017 LB vs v2dinobase's 0.921).
Consistent with the mechanism: top-k→max helps most on focal findings, and the radiologist
labels the LB scores against are presumably cleaner on exactly those than the LLM-derived
training labels the OOF scores against.

Runtime: read both notebooks' wall-clocks off Kaggle before choosing the efficiency-track slot.

**Tier 1a `zsmooth smooth` — NEGATIVE, stopped (2026-09-10 08:43):** f0 0.8588 vs 0.8649
(−0.0061, 44 ep, outside the 0.0044 run noise; 23 of its last 24 matched-epoch deltas negative);
f2 stopped at ep17 by user decision at 0.8684 vs 0.8747 (−0.0063 at the control's peak epoch,
mean of the last 8 deltas −0.003). Trained in, the fixed [.25,.5,.25] depth prior costs about a
third of what it cost post-hoc (−0.012…−0.018) — the model adapts, not all the way. `pair` (the
strictly harder prior, 0/5 post-hoc) skipped. Three depth arms (learned GRU null, smooth
negative, fixed priors 0/5 post-hoc) now agree; `dinoL` started in their place.

## Tier 1b-warm — depth GRU added ON TOP of the trained checkpoint: FLAT — 2026-09-10 11:24

`models/wmil3d-gru-warm/`: `--init-from models/wmil-mlp/fold{fold}/best.pt --window-depth gru
--train-only depth`. Encoder and every head frozen at the shipped weights; only the 362K zero-init
GRU trains (cosine 1e-4, patience 10). Starts BIT-EXACT at the control's peak (verified before
launch), so the delta is purely what a depth model can add to the converged representation. 2.9 h
for both folds, sharing the GPU.

| | fold 0 | fold 2 | 2-fold mean |
|---|---|---|---|
| wmil-mlp (control = the starting point) | 0.8649 | 0.8747 | 0.8698 |
| **wmil3d-gru-warm** | 0.8655 @ep1 | 0.8771 @ep15 | **0.8713** |
| Δ | +0.0006 | +0.0024 | **+0.0015** |

Fold 0: best epoch is epoch 1, i.e. the starting point; epochs 2–11 sat in 0.8639–0.8655. Fold 2:
a slow monotone creep 0.8749 → 0.8757 → 0.8764 → 0.8771 over 15 epochs, then a flat shelf at
0.8754–0.8762. That creep is the one thing in the depth work that does not look like jitter; against
it, the identical setup on fold 0 produced exactly zero, and +0.0015 is inside the 0.0044
same-seed run noise. Verdict: **not negative, not a result** — the depth axis has at most ~0.001
to give on top of the converged model.

**Three independent measurements of the depth axis now agree** (joint-trained GRU −0.0006;
GRU-on-top +0.0015; fixed z-priors −0.006 trained-in and 0/5 post-hoc). The only depth lever that
paid is reading all 24 slices (+0.0019, 5/5). Untested reformulations that change the
REPRESENTATION rather than the aggregator remain: denser triplets (k_train 6–8, so z-neighbours
overlap) and 3D windows at the patch-embed.

## Frozen-probe blends promoted to submissions — 2026-09-10 14:40 (user decision)

Shipped configuration = `wmil-mlp-cv5 + TTA` (the LB 0.942 run, unchanged) rank-blended at
**fixed w = 0.2** with one frozen-encoder 5-fold linear probe. Re-registered at the fixed weight:

| run | OOF (rank) | CV | hard (441) | typical | Δ OOF vs wmil+TTA 0.8677 |
|---|---|---|---|---|---|
| **blend-wmiltta-raptor** | **0.8730** | 0.8733 ± 0.0070 | 0.7131 | 0.8864 | +0.0053 |
| **blend-wmiltta-vjepa2** | **0.8737** | 0.8738 ± 0.0075 | 0.7135 | 0.8871 | +0.0060 |

Hard cohort moves +0.001 in both; the gain is typical-cohort. Package
`outputs/kaggle_submission/weights_frozen/` (2.5 GB: DINOv2-L state_dict, V-JEPA-L HF snapshot,
10 probe npz, fingerprints). Probes exported as plain arrays and re-scored from the arrays:
reproduce the Gate #0 probe OOF exactly (0.7615 / 0.7688). `scripts/verify_frozen_package.py`
proves the packaged path reproduces the fold-0 blend before anything is pushed; the submit chain
(`outputs/frozen_submit.log`) is gated on that, on the Kaggle fingerprint checks, and on the
Kaggle image having `transformers >= 4.53` (VJEPA2). Each submission isolates ONE variable vs
56129528: the blended-in probe. Purpose: measure whether a frozen member transfers where trained
members did not.

**Submitted 2026-09-10 15:21** — 56144071 = `blend-wmiltta-raptor` (OOF 0.8730), 56144072 =
`blend-wmiltta-vjepa2` (OOF 0.8737). Both kernels cleared gate 3 on Kaggle (all 5 wmil
fingerprints + probe fingerprint ok, 0 nulls, no traceback). Each isolates one variable vs
56129528 (LB 0.942). LB pending.

**Tier 3 `dinoL` fold 0 — NEGATIVE (2026-09-10 15:20):** 0.8599 @ep30 vs 0.8649 = −0.0050,
40 epochs, 6.6 h (batch 2, ViT-L). Train AUC matched the -B control within 0.005 at every
matched epoch, so the larger encoder fit the training set identically and generalised no
better; the control's ep33 step (0.8588 → 0.8649) did not reproduce. Fold 2 stopped at ep5 by user decision. Read
together with Gate #0 (a FROZEN -L carries information -B lacks): fine-tuning -L in the
-B-tuned recipe (lr_encoder 8e-6, batch 2) does not cash that in — an -L-specific LR/batch
sweep is the open question, not a kill.

## V-JEPA arm 1a — window-MIL over FROZEN V-JEPA 2 tokens — 2026-09-10 17:14

`models/vjepa-wmil-frozen/` (cached tokens, top-24 → max, mlp head, 2-fold screen). Reference for a
member is the frozen linear mean probe it replaces, and the value that matters is the BLEND with
wmil+TTA at the shipped w=0.2.

| fold | 1a standalone | linear probe | Δ standalone | wmil+TTA + 1a | wmil+TTA + probe | Δ blend | resid corr 1a / probe |
|---|---|---|---|---|---|---|---|
| 0 | **0.7759** | 0.7656 | **+0.0103** | 0.8712 | **0.8748** | **−0.0036** | 0.807 / 0.737 |
| 2 | **0.8080** | 0.7782 | **+0.0298** | 0.8815 | **0.8853** | **−0.0038** | 0.826 / 0.725 |

**Standalone BETTER on both folds; as a blend member WORSE on both folds (−0.0036 / −0.0038).** The nonlinear top-k readout uses the
3D tokens' depth structure that a linear probe cannot (arm 3: all 8 depth positions flat = +0.001).
But training a head on the same labels with the same readout as wmil pulls its errors toward wmil's
(residual correlation 0.74 → 0.81), and decorrelation is the only thing a member is paid for. Arm 1b
(unfreeze-6, warm from 1a: epoch-0 = 0.7759, bit-exact warm start) and arm 2 will push correlation
further up; they answer the standalone question, not the member one.

## kNN memory readout on window-MIL — 2026-09-10 20:45 — 5-fold, registered `models/knn-memory-wmil/`

User's idea (memory / clustering post-hoc), tested as a label-specific kNN first. The window-MIL head
already names the windows that made each call (per-label top-32 per series). Dump them per fold in the
head's own 256-d space (`scripts/wmil_dump_windows.py`, eval-path check exact on all 5 folds), then
for every held-out window vote with the mean label of its k=30 nearest TRAIN-fold windows (cosine);
mean over the 32 windows, mean over series (`scripts/knn_memory_gate.py`, readout `knn_mean`).

| fold | wmil-mlp (head) | kNN memory | Δ | rank-blend w=1 | Δ |
|---|---|---|---|---|---|
| 0 | 0.8649 | **0.8775** | +0.0126 | 0.8778 | +0.0129 |
| 1 | 0.8485 | **0.8686** | +0.0202 | 0.8648 | +0.0164 |
| 2 | 0.8747 | **0.8885** | +0.0138 | 0.8883 | +0.0136 |
| 3 | 0.8587 | **0.8778** | +0.0191 | 0.8761 | +0.0173 |
| 4 | 0.8630 | **0.8813** | +0.0183 | 0.8786 | +0.0156 |
| **CV** | 0.8620 ± 0.0095 | **0.8787 ± 0.0072** | **+0.0167, 5/5** | | |
| **OOF** | 0.8617 | **0.8784** | +0.0167 | 0.8769 | +0.0152 |
| hard / typical | 0.7049 / 0.8752 | **0.7172 / 0.8915** | +0.0123 / +0.0163 | 0.7174 | |

Every label improves (+0.006 Synovitis … +0.028 MCL). Against the SUBMITTED path (wmil+TTA) on folds
0,2: 0.8742 → 0.8854 (+0.0112) — stacks on TTA. Gate #0: residual-R² gap +0.039 (candidate +0.032 vs
shuffled −0.006); residual correlation with the head 0.95, i.e. **a better readout of the same
features, not a decorrelated member** — same mechanism class as top-k→max, which transferred to the LB
at ~2× the OOF gain. Its own offset is unmeasured until submitted.

**Duplicate check PASSED** (`scripts/knn_memory_diag.py`): no held-out study has a majority of its
neighbours from one training study (median share 3–5 %, p90 7–12 %, zero > 0.5); dropping the modal
training study changes nothing (0.8772 / 0.8885); dropping cos > 0.98 windows keeps +0.008 / +0.010; the
gain is present in every neighbour-concentration tercile. k-insensitive (k=10/30/100 within 0.001).
**Memory size** (folds 0,2 pooled, raw 0.8826): random 25 % 0.8816, 10 % 0.8804; k-means prototypes
16k / 4k / 1k per label 0.8783 / 0.8760 / 0.8729 — random subsampling beats prototypes; ship 25 %
(~300 MB/fold). `knn_max` (max over series) only +0.005 — the mean readout is the one that works.

**LB 2026-09-10 21:18 — 56144072 (wmil×5+TTA + frozen V-JEPA-L probe, w=0.2) = 0.937**, vs 0.942 for the
same wmil+TTA alone (56129528). Local blend OOF 0.8737 vs 0.8677 (+0.0060) → LB −0.005; blend offset
+0.063 vs the wmil family's +0.074. Fourth diversity blend that gained locally and lost on the LB,
now with a FROZEN, decorrelated member (resid corr 0.73) — the "frozen transfers where trained did
not" hypothesis is not supported by this one. 56144071 (DINOv2-L probe) still pending.

**HDBSCAN prototypes as the kNN memory (user's clustering idea) — folds 0,2 pooled, CPU, 2026-09-10 21:35.**
`scripts/knn_memory_hdbscan.py`: per label, HDBSCAN fitted on a seeded 15k-window subsample (2.9 % of
the ~514k memory windows) in a 16-d PCA space; every memory window assigned to its nearest centroid
(cosine, 256-d), prototype label = mean over all its windows; same `knn_mean` readout and gate.
Structure found: median 50 / 7 / 5 clusters at min_cluster_size 5 / 25 / 100, **56–60 % noise at
every setting and on every label**. Standalone, head = 0.8694, raw memory = 0.8826:

| memory | prototypes / label | alone | Δ vs raw | blend w/ head | hard (blend) |
|---|---|---|---|---|---|
| raw windows (k=30) | ~514k | **0.8826** | — | 0.8827 | 0.7240 |
| k-means 16k / 4k / 1k | 16k / 4k / 1k | 0.8783 / 0.8760 / 0.8729 | −0.004 / −0.007 / −0.010 | 0.8793 / 0.8782 / 0.8768 | 0.7216 / 0.7211 / 0.7193 |
| HDBSCAN clusters only, best (mcs5, k=5) | ~50 | 0.8571 | −0.026 | 0.8741 | 0.7117 |
| HDBSCAN clusters only, mcs25/100 | 5–7 | 0.50–0.76 | collapsed | 0.8687–0.8706 | ~0.714 |
| HDBSCAN clusters + noise singletons, best (mcs25, k=30) | ~8.4k | 0.8733 | −0.009 | 0.8780 | 0.7192 |

**WORSE than the raw memory in every configuration, and no better than k-means at a matched size.**
The window features do not form dense modes — more than half of every subsample is density noise —
so the evidence lives in individual neighbourhoods and every compression that replaces windows with
centroids loses it; the "+noise" variant works only because it is mostly a small random sample of raw
windows. Consistent with the random-subsample result (25 % keeps the gain, 10 % −0.002). Limits of
this test, stated so it is not over-read: the fit saw 2.9 % of the windows in 16 PCA dims; a full-set
fit in the 256-d space could find different structure — not run (CPU-infeasible).

**LB 2026-09-10 21:30 — 56144071 (wmil×5+TTA + frozen DINOv2-L probe, w=0.2) = 0.937**, identical to the
V-JEPA blend and 0.005 below wmil+TTA alone. Local +0.0053 → LB −0.005. Both frozen-encoder blends lost
the same amount: diversity blends on this LB are **0-for-5** (three trained members, two frozen).

**Submitted 2026-09-10 21:36 — 56149885: wmil×5+TTA + kNN memory readout (25 % memory, w=1).** Local OOF
0.8789 vs 0.8677; kNN alone 0.8770. Kaggle 3-study run passed all gates (5 fingerprints, 5 memory
hashes, kNN for 5 members, 0 nulls). Isolates one variable vs 56129528 (0.942). LB pending.

## Idea #1 — learned kNN vote (nested fold-aware stacker) — 2026-09-10 21:55 — SAME overall, hard +0.006

`scripts/knn_stack_gate.py`: per-label logistic over fold-ranked head logits + kNN votes (knn/soft × mean/max,
k=30), C chosen by inner leave-one-fold-out, outer leave-one-fold-out on the frozen folds. Registered
`models/knn-stack-wmil/` ("all votes, all labels" variant). 5 folds, 4407 studies:

| head | readout | OOF | Δ vs fixed kNN | hard | typical |
|---|---|---|---|---|---|
| wmil-mlp | fixed kNN mean k30 | 0.8784 | — | 0.7172 | 0.8915 |
| wmil-mlp | stack, own label | 0.8793 | +0.0009 | 0.7201 | 0.8922 |
| wmil-mlp | stack, all 12 labels | 0.8787 | +0.0004 | **0.7232** | 0.8918 |
| wmil+TTA | rank blend head+kNN w=1 (submitted arithmetic) | 0.8800 | — | 0.7209 | 0.8929 |
| wmil+TTA | stack, own label | 0.8811 | +0.0011 | 0.7219 | 0.8940 |
| wmil+TTA | stack, all 12 labels | 0.8804 | +0.0004 | **0.7253** | 0.8935 |

**SAME on overall OOF (+0.0004…+0.0011, inside the 0.0044 noise floor).** It does what it was built for —
multi-finding studies stop regressing (4 positives: kNN −0.006/−0.007 → stack +0.003) — but pays for it
on near-normal studies (0 positives: +0.031 → +0.019), so the average does not move; the hard cohort
gains +0.004…+0.006. Two-fold cross-fitting (folds 0,2 only) collapses the 12-label variant (0.8710: ~60
features fitted on one ~900-study fold) — only the 5-fold nested numbers are trustworthy. k=10/100
votes add nothing over k=30.

**Idea #5 step 1 (label-noise flags, CPU) — diagnostic, not a scored model.** Top-5 % OOF-evidence flags
disagree with the independent lexicon labeler 21.4 % vs 12.1 % unflagged (ratio 1.76, +0.092 ± 0.008);
qwen ratio 2.29. Real signal, but 79 % of flagged cells still agree with the lexicon. Strongest on derived
negatives for Contusion / PF OA / MCL / Lateral OA (3.4–4.4×). See EXPERIMENTS.md; flags in
`outputs/knn_memory/label_flags_v2.csv`.

## Idea #2 — kNN memory over the TTA views — folds 0,2 — 2026-09-10 22:55 — SAME (+0.003 alone, +0.001 in the blend)

`outputs/smoke_runs/knn_tta_chain.sh`: window dumps for the two TTA views (k_eval=10 untransformed, k_eval=6
5 % shift; `wmil_dump_windows.py --k-eval/--shift`), each view's held-out windows voted against the shipped
untransformed memory and against a same-view memory (`knn_memory_gate.py --query-win/--mem-win`), then
averaged across views (`--avg-tags`). Raw memory, k=30, `knn_mean`. Patched gate reproduces the cached
single-view scores exactly (max |Δ| 0.0).

| kNN readout | alone f0 | alone f2 | pooled | hard | + wmil+TTA head f0 | f2 | pooled | hard |
|---|---|---|---|---|---|---|---|---|
| single view (as submitted, raw memory) | 0.8775 | 0.8885 | 0.8826 | 0.7188 | 0.8803 | 0.8912 | 0.8854 | 0.7274 |
| k10 view only | 0.8792 | 0.8916 | 0.8850 | 0.7224 | 0.8807 | 0.8922 | 0.8862 | 0.7285 |
| shift view only | 0.8755 | 0.8887 | 0.8817 | 0.7206 | 0.8788 | 0.8911 | 0.8846 | 0.7269 |
| **3 views, shipped memory** | **0.8803** | **0.8919** | **0.8857** | 0.7237 | 0.8807 | 0.8922 | 0.8861 | 0.7285 |
| 3 views, same-view memories | 0.8809 | 0.8922 | 0.8862 | 0.7240 | 0.8808 | 0.8922 | 0.8862 | 0.7290 |
| 2 TTA views only, shipped memory | 0.8802 | 0.8922 | 0.8858 | 0.7237 | 0.8804 | 0.8922 | 0.8860 | 0.7276 |

**SAME.** Averaging the kNN vote over views helps the kNN alone by +0.0028 / +0.0034 (both folds, same
direction, under the 0.0044 floor), but inside the submitted blend with the TTA head only +0.0004 / +0.0010 —
the head's TTA already carries most of that variance reduction. Same-view memories are not needed (+0.0005).
One practical finding: the kNN on the two TTA views alone matches the single-view blend (0.8804 / 0.8922 vs
0.8803 / 0.8912) and could reuse the TTA passes' features, dropping the notebook's extra forward pass — a
runtime saving for the efficiency track, not an accuracy gain.

**LB 2026-09-11 03:45 — 56149885 (wmil×5+TTA + kNN memory readout, 25 % memory, rank-blend w=1) = 0.941**, vs 0.942
for wmil+TTA alone (56129528). Local OOF +0.0112 (0.8789 vs 0.8677) → LB −0.001: the gain did not transfer.
Offset +0.062 vs the wmil family's +0.074 — the same shrink the diversity blends showed. It lost far less than the
frozen-probe blends (−0.005 each) but it is not a gain. Blends on this LB: 0-for-6. Reading: delivered as a rank
blend, a readout change behaves like a blend; the "readout, not member" distinction (resid corr 0.94) did not
protect it.

## #5 step 2 — window-MIL retrained with label-noise down-weighting — 5-fold — 2026-09-11 07:00 — SAME (+0.0033 OOF, 4/5 folds)

`models/wmil-relabel-cv5/` (registered): the wmil-mlp-cv5 recipe exactly, seed 2026, with
`--cell-weights cache/cell_weights_flags_v2.csv` (2,646 flagged cells: ×0 where the lexicon also disagrees,
×0.5 otherwise). Holdout scored against the ORIGINAL derived labels, same as the control.

| fold | relabel | wmil-mlp-cv5 | Δ |
|---|---|---|---|
| 0 | 0.8633 | 0.8649 | −0.0016 |
| 1 | 0.8532 | 0.8485 | +0.0047 |
| 2 | 0.8774 | 0.8747 | +0.0027 |
| 3 | 0.8660 | 0.8587 | +0.0073 |
| 4 | 0.8669 | 0.8630 | +0.0039 |
| **CV** | **0.8654 ± 0.0078** | 0.8620 ± 0.0085 | **+0.0034** |
| OOF (rank) | 0.8650 | 0.8617 | +0.0033 |
| hard / typical | 0.7113 / 0.8780 | 0.7049 / 0.8752 | +0.0065 / +0.0028 |
| gold-58 (radiologist labels) | 0.8950 | 0.8843 | +0.0107 |

**SAME by the 0.0044 rule, but consistently positive: 4/5 folds up, hard cohort +0.0065, and the gold-58
check +0.0107** (n=58, bootstrap sd ≈ 0.017 from the Qwen campaign, so ~0.6σ — direction only). This is the
first label intervention that is not negative on gold-58 (the Qwen-mix labels were −0.0068 there). Per label:
Lateral Meniscus +0.017, MCL +0.009, Effusion +0.008; Synovitis −0.007 (the label the labelers disagree on
most). Caveat on one diagnostic: flagged cells look less extreme under the relabel model (−0.302 vs −0.356
rank toward the derived label) — uninterpretable, because the flags were SELECTED on the control's OOF, so
any other run regresses toward the mean on them. TTA eval + package + verify + submit chain running.

**#5 step 2 + TTA (2026-09-11 07:16)** — `models/wmil-relabel-cv5-tta`: per fold 0.8697 / 0.8571 / 0.8821 / 0.8696 / 0.8711
vs wmil+TTA 0.8694 / 0.8547 / 0.8799 / 0.8664 / 0.8693 (**5/5 folds up**, +0.0003…+0.0032); **OOF 0.8696 vs 0.8677
(+0.0019)**, hard 0.7189 vs 0.7121 (+0.0068), typical 0.8822 vs 0.8810 (+0.0012). No-TTA path reproduced every
recorded fold exactly. SAME by the 0.0044 rule; the hard-cohort gain is the largest piece. Packaged as `wmilrw`
(1,729 MB); verify running, submit chain follows.

**Submitted 2026-09-11 07:36 — 56158545: wmil×5+TTA retrained with label-noise down-weighting** (`weights_wmilrw`,
notebook `rsna-knee-wmilrw-tta`). Verify PASS with |Δ| 0.00000 on all 5 folds; Kaggle 3-study run passed all gates
(5 fingerprints, TTA on, 5 members, 0 nulls). Local OOF+TTA 0.8696 vs 0.8677, 5/5 folds up. Differs from 56129528
(0.942) in the training labels only. **LB 0.938 (scored 2026-09-11 ~13:05): −0.004 vs 56129528**, despite OOF+TTA +0.0019 and 5/5 folds up locally. Offset +0.068 vs window-MIL's +0.074. First non-blend, same-architecture retrain to lose on the LB; apart from TTA, locally positive changes are now 0-for-7 on the LB (6 blends + this retrain).

## Two label sets, same folds — old (published report_labels_v2) vs new (Qwen mix 0.7/0.3) — 2026-09-11 09:00

`scripts/score_two_labelsets.py` (CPU, from saved OOF predictions; gold studies use gold labels in both; rank within
fold). 2,028 of 52,884 label cells differ at 0.5. Fair comparison requested by the user: every model on both sets.

| run | f0 old | f0 new | f1 old | f1 new | f2 old | f2 new | f3 old | f3 new | f4 old | f4 new | CV old | CV new |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wmil-mlp-cv5 (best, no TTA) | 0.8649 | 0.8777 | 0.8485 | 0.8562 | 0.8747 | 0.8855 | 0.8587 | 0.8707 | 0.8630 | 0.8736 | 0.8620 | 0.8728 |
| wmil-mlp-cv5 + TTA (LB 0.942) | 0.8694 | 0.8805 | 0.8547 | 0.8619 | 0.8799 | 0.8907 | 0.8664 | 0.8768 | 0.8693 | 0.8793 | 0.8679 | 0.8778 |
| wmil-relabel-cv5 | 0.8633 | 0.8757 | 0.8532 | 0.8639 | 0.8774 | 0.8868 | 0.8660 | 0.8755 | 0.8669 | 0.8777 | 0.8654 | 0.8759 |
| wmil-relabel-cv5 + TTA (56158545) | 0.8697 | 0.8821 | 0.8571 | 0.8675 | 0.8821 | 0.8925 | 0.8696 | 0.8803 | 0.8711 | 0.8820 | 0.8699 | 0.8809 |
| wmil-qwencomb-cv5 (5 folds, 16:26) | 0.8641 | 0.8786 | 0.8514 | 0.8607 | 0.8763 | 0.8868 | 0.8656 | 0.8774 | 0.8655 | 0.8813 | 0.8646 | 0.8770 |

Readings: (1) every model scores ~+0.010 higher against the new labels — the Qwen mix is easier to rank for all
of them, so absolute numbers across label sets are not comparable, only rows within a column. (2) The label-noise
retrain's gain holds on BOTH sets (+0.0034 old, +0.0031 new; with TTA +0.0020 / +0.0031), so it is not an artefact
of the label set it is scored on. (3) The Qwen-trained model's fold 0 so far is −0.0022 on old and −0.0001 on new —
not better than the best model even on the labels it is trained toward (one fold, still training).

**2026-09-11 16:26 — wmil-qwencomb-cv5 closed: window-MIL trained on the Qwen-mix labels (0.7 published + 0.3 Qwen)**
Training targets from `cache/qwen_labels/combined_070pub_030qwen.csv` (`--train-label-table`); holdout on the published
labels. Rank-within-fold pooled OOF, same basis as the relabel row. Train AUC is at each fold's best epoch; the Qwen
run's is against its own training targets.

| variant | training labels | train | CV old ± sd | CV new | OOF | hard | typical | gold-58 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| wmil-mlp-cv5 (control) | published | 0.9498 | 0.8620 ± 0.0085 | 0.8728 | 0.8617 | 0.7049 | 0.8752 | 0.8843 | — |
| wmil-relabel-cv5 | published, 2,646 cells down-weighted | 0.9300 | 0.8654 ± 0.0078 | 0.8759 | 0.8650 | 0.7113 | 0.8780 | 0.8950 | SAME; +TTA LB 0.938 (−0.004) |
| wmil-qwencomb-cv5 | Qwen mix 0.7/0.3 | 0.9577 | 0.8646 ± 0.0079 | 0.8770 | 0.8644 | 0.7069 | 0.8776 | 0.8946 | SAME (+0.0026, 4/5 folds) |

Per-fold Δ old labels −0.0008 / +0.0029 / +0.0016 / +0.0069 / +0.0025; new +0.0009 / +0.0045 / +0.0013 / +0.0067 / +0.0077.
Paired t p=0.10, Nadeau–Bengio corrected p=0.23, Wilcoxon p=0.125 (the minimum attainable with 4/5 positive folds).
Per-study delta vs control correlates **0.505** with the label-noise retrain's — the two label interventions move
the same studies, and that retrain lost 0.004 on the LB.

**+TTA (k10 ⊕ k6-shift, 16:47)** — `models/wmil-qwencomb-cv5-tta`; TTA gain 5/5 folds (+0.0069 / +0.0011 / +0.0076 / +0.0076 / +0.0044).

| variant | f0 old | f1 old | f2 old | f3 old | f4 old | CV old | CV new | OOF | hard | typical |
|---|---|---|---|---|---|---|---|---|---|---|
| wmil-mlp-cv5 + TTA (LB 0.942) | 0.8694 | 0.8547 | 0.8799 | 0.8664 | 0.8693 | 0.8679 | 0.8778 | 0.8677 | 0.7121 | 0.8810 |
| wmil-relabel-cv5 + TTA (LB 0.938) | 0.8697 | 0.8571 | 0.8821 | 0.8696 | 0.8711 | 0.8699 | 0.8809 | 0.8696 | 0.7189 | 0.8822 |
| wmil-qwencomb-cv5 + TTA | 0.8710 | 0.8525 | 0.8840 | 0.8732 | 0.8698 | **0.8701** | **0.8826** | **0.8699** | 0.7127 | 0.8830 |

Qwen+TTA vs wmil+TTA: per fold old +0.0016 / −0.0022 / +0.0041 / +0.0068 / +0.0005 (4/5, mean +0.0022), new 5/5
(mean +0.0048). SAME by the 0.0044 rule on old labels; level with the relabel+TTA submission (+0.0002 old, +0.0017
new) and below it on the hard cohort (0.7127 vs 0.7189). Fold 1's TTA gain (+0.0011) is the smallest of any fold on
these three runs.

**Submitted 2026-09-11 17:46 — Qwen-mix label pair (user request): 56167458 no TTA, 56167461 + TTA.** Weights
`weights_wmilqw` / dataset `rsna-knee-wmilqw-weights`, notebooks `rsna-knee-wmilqw` and `rsna-knee-wmilqw-tta`,
code dataset unchanged from 56158545. Packaged on CPU (GPU held by #3); CPU verify: packaged path reproduces the
run's saved OOF predictions on 40 holdout studies per fold, ΔAUC 0.00000 and min Spearman 1.00000 on all 5 folds.
Kaggle 3-study runs passed all gates (5 fingerprints, TTA off / on, 5 members, 0 nulls). Controls on LB: 56129452
(0.938, no TTA) and 56129528 (0.942, TTA). **LB 56167458 (no TTA) = 0.937** (scored by 2026-09-11 20:00): −0.001 vs
its control 56129452 despite OOF +0.0027 (4/5 folds); offset +0.073 vs +0.076. **LB 56167461 (TTA) = 0.941** (scored by 23:30): −0.001 vs its control 56129528 (0.942)
despite OOF+TTA +0.0022 (4/5 folds); offset +0.071 vs +0.074. TTA delivered +0.004 on the LB for these weights, the same
as for the published-label weights (0.938 → 0.942). Both Qwen-label submissions sit exactly 0.001 below their controls.

**2026-09-11 20:57 — wmil-distil-lam0.05 (report-text distillation on window-MIL, λ=0.05, Qwen3-Embedding-0.6B emb_nolang), folds 0,2 screen**

| variant | train@best f0 / f2 | f0 old / new | f2 old / new | 2-fold mean old / new | pooled f0+f2 | hard | typical | verdict |
|---|---|---|---|---|---|---|---|---|
| wmil-mlp-cv5 (control) | 0.9708 / 0.9119 | 0.8649 / 0.8777 | 0.8747 / 0.8855 | 0.8698 / 0.8816 | 0.8694 | 0.7155 | 0.8810 | — |
| wmil-distil-lam0.05 | 0.9606 / 0.9597 | 0.8605 / 0.8723 | 0.8790 / 0.8860 | 0.8698 / 0.8792 | 0.8693 | 0.7069 | 0.8825 | SAME (±0.0000 old; hard −0.0086) |

**Submitted 2026-09-12 00:47 / 00:49 — report-text distillation pair (user request): 56173031 no TTA, 56173040 + TTA.**
Weights `weights_wmildt` / dataset `rsna-knee-wmildt-weights`, notebooks `rsna-knee-wmildt` / `rsna-knee-wmildt-tta`.
**2 members only (folds 0,2)** — the LB controls 56129452 (0.938) / 56129528 (0.942) have 5, so any LB difference mixes
distillation with member count. `text_proj.*` dropped at packaging (new `package_v2_weights.py --drop-prefix`); CPU verify
vs saved OOF ΔAUC 0.00000 / Spearman 1.00000 on both folds; Kaggle gates passed (2 fingerprints, TTA off/on, 2 members,
0 nulls). **LB 56173031 (no TTA, 2 members) = 0.921** (scored by 2026-09-12 02:00): −0.017 vs 56129452 (5 members,
0.938). Member count and distillation are confounded; the pending single-fold (fold 0, no distillation) submission is
the calibration point. **LB 56173040 (TTA, 2 members) = 0.926** (scored by 03:30): −0.016 vs 56129528 (×5 + TTA, 0.942);
TTA added +0.005 on these weights (0.921 → 0.926), in line with +0.004 on the 5-member and Qwen-label pairs.

**Submitted 2026-09-12 03:05 — 56174562: window-MIL ×1 (fold 0), no TTA** — efficiency candidate; notebook
`rsna-knee-wmil-f0` runs `only_folds=[0]` on the verified `rsna-knee-wmil-weights`. Kaggle gates passed (fold 0 of 5 only,
fingerprint, 1 member, no TTA, 0 nulls). The 00:57 attempt hit the daily limit (400); the retry after UTC midnight was
confirmed in the submissions list. Controls: 56129452 (×5, 0.938) for member count; 56173031 (distillation ×2, 0.921)
for the distillation/member-count split. **LB 56174562 = 0.918** (scored by 04:00): −0.020 vs ×5 (0.938), i.e. one
window-MIL member costs 0.020 on the public LB (DINOv2-small measured −0.016). Below the 2-member distillation
submission (0.921), so member count explains the distillation pair's deficit; distillation itself is not shown to cost.
Efficiency trade at maxAUC≈0.954: −0.020 AUC ≈ 24 min of runtime, against ~64 min projected saved — still favourable
if the 3-study runtime projection holds.

**2026-09-12 04:44 — augmentation screen arm 1: aug-affine-strong (rot ±20°, shift ±10 %, scale 15 %), folds 0,2**

| variant | train@best f0 / f2 | f0 old / new | f2 old / new | 2-fold mean old / new | pooled f0+f2 | hard | typical | verdict |
|---|---|---|---|---|---|---|---|---|
| wmil-mlp-cv5 (control) | 0.9708 / 0.9119 | 0.8649 / 0.8777 | 0.8747 / 0.8855 | 0.8698 / 0.8816 | 0.8694 | 0.7155 | 0.8810 | — |
| aug-affine-strong | 0.9552 / 0.9608 | 0.8656 / 0.8770 | 0.8758 / 0.8856 | 0.8707 / 0.8813 | 0.8702 | 0.7091 | 0.8827 | SAME (+0.0009 old / −0.0003 new) |

**Submitted 2026-09-12 06:36 — 56177732: window-MIL ×1 FULL-DATA, no TTA** — `models/wmil-full-avg22-30`: wmil-mlp recipe
trained on all 4407 studies, 60-epoch OneCycle schedule stopped at 30, weights = uniform average of epochs 22–30 (training
exit 0 at 06:29, 6,306 s). No held-out score exists (in-sample fold-0 monitor of the average 0.9566 — not a score). Package
`wmilfull` (346 MB, 1 member); CPU path check vs the run's saved predictions ΔAUC 0.00000 / Spearman 1.00000; Kaggle gates
passed (fingerprint, no TTA, 1 member, 0 nulls); confirmed once in the submissions list. Compare with 56174562 (single
fold, 0.918): same runtime, so the LB difference is what training on all the data is worth. **LB 56177732 = 0.935** (scored by 07:20): +0.017 over the single fold (0.918),
−0.003 vs the 5-member ×5 no-TTA (0.938). Training one model on all 4407 studies with the epoch-22–30 weight average
recovers 85 % of what the 5-fold ensemble adds, at one-member runtime. Efficiency at maxAUC≈0.954: −0.003 AUC ≈ 3.6 min
of runtime against ~64 min projected saved vs ×5 → the full-data model is the efficiency final candidate. Local proxy
cannot see this: it has no holdout by construction.

| ZORSE-F0-V2 (56947957) | 2026-10-08 | LLM v2 | – | fold-0 member of zorse-cv5, holdout 0.8778 | – | – | – | **LB 0.938** | control for the labels test (gelada v2+JEV mean, taruca JEV); single-fold offset +0.0602 |
| gelada | 2026-10-08 | v2+JEV mean (train only) | 0.9370 @ep16 | fold 0 holdout **0.8796 @ep16** (stopped ep26, last 0.8683) | 0.7427 | 0.8914 | – | **LB 0.940** (+0.002 vs control 0.938) | zorse f0 recipe, labels = per-cell mean of v2 and JEV hybrid; vs zorse f0 0.8778 (+0.0018), hard +0.0073; submitted [GELADA-F0-MIX] vs [ZORSE-F0-V2] 0.938 |
| taruca | 2026-10-08 | JEV hybrid (train only) | 0.9599 @ep21 | fold 0 holdout **0.8733 @ep21** (stopped ep31) | 0.7394 | 0.8840 | – | **LB 0.934** (−0.004 vs control 0.938, −0.006 vs mix 0.940) | zorse f0 recipe on JEV-only labels; re-graded JEV+gold 0.8847 (zorse 0.8827, gelada 0.8878) |
| **indri-cv5** | 2026-10-10 | v2+JEV per-cell mean (train only) | – | **CV 0.8824 ± 0.0075, OOF(rank) 0.8820** (per fold 0.8827 / 0.8720 / 0.8948 / 0.8783 / 0.8841, best epochs 22/31/24/24/25) | **0.7291** | **0.8956** | – | **LB 0.945** (solo 57027942; offset +0.0630) / **0.946** (+TTA 57028216) / **0.948 TRI 57028319 = NEW BEST** (blend OOF 0.8864) | huemul recipe on the mixed labels. vs `huemul-cv5` (0.8817 / 0.8814 / 0.7199 / 0.8958): +0.0007 CV, +0.0006 OOF, **+0.0092 hard**, −0.0002 typical, 4/5 folds (+0.0011/+0.0034/+0.0003/−0.0021/+0.0005); paired t 0.72, NB t 0.48 = not significant on v2. Re-graded OOF: JEV+gold 0.8880 vs 0.8843 (+0.0037), mix+gold 0.8850 vs 0.8840, gold-58 0.8947 vs 0.8957. Promotion chain fired 04:51. |
| loris | 2026-10-10 | v2/JEV mix | – | fold 0 only: **0.8767 @ep19** (stopped ep29) | 0.7427 | 0.8871 | – | – | dama recipe (CoAtNet-RMLP-2 @384 + zorse readout, EMA) on the MIX labels. vs gelada (zorse f0 on mix) 0.8796 / 0.7427 / 0.8914: **−0.0029** (inside single-fold noise). **LB 0.941** (57052807; gelada 0.940) -> single-fold offset +0.0643 vs zorse-family +0.060. |
| **loris-cv5** | 2026-10-11 | v2/JEV mix | – | **CV 0.8780 ± 0.0072, OOF(rank) 0.8777** (0.8767/0.8690/0.8906/0.8744/0.8795) | **0.7233** | 0.8916 | – | f0 LB 0.941 | CoAtNet-RMLP-2 + zorse readout on mix. vs zorse-cv5 (v2): +0.0009 OOF, hard +0.0061, 2/5 folds = tie; vs indri-cv5 −0.0043. gold-58 0.9036 (zorse 0.8890, indri 0.8947). Solo/TTA/TRI chain fired. |
| kulan | 2026-10-11 | mix | – | fold 0 EVAL ONLY: k6 **0.8796** (=gelada) / k10 0.8808 / k16 **0.8826** / k22 0.8828 | – | – | – | – | gelada f0 model re-scored with more slice windows per series; +0.0030 at k16, saturates. |
| tolai | 2026-10-11 | mix | 0.9208 | fold 0: **0.8704 @ep20** (last 0.8603) | 0.7379 | 0.8809 | – | – | gelada recipe on band 2-98% / 32 sl cache. −0.0092 vs gelada; Fracture −0.023, MCL −0.018, LatMen −0.014. k_eval 10/16/30: 0.8717/0.8748/0.8756 (gelada k22 0.8828). |
| LORIS-SOLO 57072226 | 2026-10-11 | mix | – | loris ×5 OOF 0.8777 → **LB 0.947** | 0.7233 | – | – | – | best non-blend LB; offset +0.0693 (indri +0.0630). CoAtNet family transfers more than DINOv2. |
| saki | 2026-10-11 | mix | 0.9019 | fold 0: **0.8686 @ep15** | 0.7280 | 0.8803 | – | – | tolai + 140 mm crop. −0.0018 vs tolai, −0.0110 vs gelada; k10/16/30: 0.8730/0.8746/0.8754. |
| LORIS-TTA 57072258 | 2026-10-11 | mix | – | loris ×5 + k-only TTA, OOF 0.8777 (no-TTA) → **LB 0.948** | 0.7233 | – | – | – | ties best LB as a single system; +0.001 TTA step; offset +0.0703. |
| LORIS-TRI 57072366 | 2026-10-11 | mix | – | loris .40 + phascogale .30 + wmil .30, blend OOF 0.8848 → **LB 0.949** 🥇 | – | – | – | – | NEW BEST; implied blend offset +0.0642 (INDRI-TRI +0.0616). |
| galago | 2026-10-11 | mix | 0.9394 | fold 0: **0.8629 @ep20** (last 0.8596) | 0.7256 | 0.8738 | – | – | wmil-mlp-cv5 recipe on mix; −0.0020 vs v2 twin f0 (0.8649). uakari control. |
| uakari | 2026-10-11 | mix | 0.9490 | fold 0: **0.8623 @ep27**; mirror-TTA **0.8656** | 0.7456 | 0.8712 | – | – | galago + mirror aug (no swap). vs galago 0.8629: plain −0.0006, mTTA +0.0027 (inconclusive+); hard +0.020. |
| mazama | 2026-10-12 | mix3 | 0.9501 | fold 0: **0.8773 @ep18**; k16 0.8811 / k22 0.8816 | 0.7410 | 0.8899 | – | – | gelada recipe on labels_mix3. vs gelada k6/k16/k22: −0.0023/−0.0015/−0.0012. LB pair pending. |
| MAZAMA-F0-MIX3 57085797 | 2026-10-12 | mix3 | – | fold 0 0.8773 → **LB 0.935** | 0.7410 | 0.8899 | – | – | −0.005 vs gelada f0 0.940; labels_mix3 does not transfer; offset +0.0577. Keep v2/JEV mix. |
| LORIS-K16 57083316 | 2026-10-12 | mix | – | loris ×5 one k16 view, OOF 0.8807 → **LB 0.949** 🥇 | 0.7255 | 0.8945 | – | – | ties best LB as a single system; k16 +0.002 LB over k6 solo; offset +0.0683. |
| kokako | 2026-10-12 | mix | 0.9371 | fold 0: **0.8716 @ep20**; k16 0.8753 / k22 0.8748 | 0.7414 | 0.8824 | – | – | gelada + anchored mirror aug (no swap). vs gelada −0.0080/−0.0073/−0.0080; lateral findings hurt most (anchor conflict). mTTA pending. |
| hihi | 2026-10-12 | mix | 0.9225 | fold 0: **0.8704 @ep22**; k16 0.8786 / k22 0.8782 | 0.7421 | 0.8801 | – | – | wide band + k_train 8 + anchored mirror. vs gelada −0.0092/−0.0040/−0.0046; vs tolai k16 +0.0038. Lateral losses. |
| INDRI-K16 57095936 / INDRI-TTA-K16 57095938 | 2026-10-12 | mix | – | **LB 0.500 / 0.500 (hidden-run crash; benchmark fallback)** | – | – | – | – | not a model result; root cause under investigation. |
| tieke | 2026-10-12 | mix | 0.9511 | fold 0: **0.8728 @ep22**; k16 0.8754 / k22 0.8757 | 0.7318 | 0.8838 | – | – | kokako on plane-fallback cache. vs kokako +0.0012/+0.0001/+0.0009; filled studies (84) +0.0125 rank-error gain. |
| INDRI-K16-B2 57097024 | 2026-10-12 | mix | – | indri ×5 one k16 view (batch=2), OOF 0.8820 (k6) → **LB 0.947** | 0.7291 | – | – | – | best indri LB; k16 +0.002 over k6 solo, same step as loris. |
| kotuku | 2026-10-12 | mix | 0.9365 | fold 0: **0.8798 @ep17**; k16 0.8828 / k22 0.8827 | 0.7477 | 0.8906 | – | – | gelada + image-only mirror (reorder). Level with gelada (+0.0002 k16); +0.0075 vs kokako; hard +0.005. mTTA pending. |
| mohua | 2026-10-12 | mix | 0.9242 | fold 0: **0.8756 @ep13**; k16 0.8794 / k22 0.8794 | 0.7335 | 0.8875 | – | – | gelada + pos_weight (clip 10). −0.0032 at k16; early peak, faster overfit. |
| karearea | 2026-10-12 | mix | 0.9392 | fold 0: 0.8781 @ep16; k16 0.8803 / k22 0.8810; **top-3 avg 0.8784 / 0.8806 / 0.8814** | 0.7402 (top-3 0.7436) | 0.8897 | – | – | gelada + top-3 epoch averaging: +0.0003 over own single best (noise); replica floor vs gelada ~0.002 |
| korimako | 2026-10-12 | mix | 0.9227 | fold 0: 0.8803 @ep20; k16 0.8826 / k22 0.8823; mirror-TTA 0.8831 / 0.8828 | (79) 0.7447 | (802) 0.8946 | – | – | indri-plus v1 (mirror reorder + fallback): level with indri f0 (k16 −0.0007); gate HOLD |
| ruru | 2026-10-13 | mix | 0.9400 | fold 0: 0.8835 @ep23; **k16 0.8865 / k22 0.8867** | (79) 0.7504 | (802) 0.8983 | – | – | indri + ViT-Adapter: +0.0032 at k16/k22 vs indri f0; per-study 353/300 |
| PUBBLEND-INDRI-W02 | 2026-10-13 | public+mix | – | – | **LB 0.955** (base 0.956, −0.001) | – | – | – | – | public Raptor+S6 blend + INDRI k6 at w 0.2: no gain; W03/IL cancelled |
| PUBBLEND-LORIS-W02 | 2026-10-13 | public+mix | – | – | **LB 0.956** (= base) | – | – | – | – | public Raptor+S6 blend + LORIS k6 at w 0.2: inconclusive (no movement) |
| huia | 2026-10-13 | mix | 0.9424 | fold 0: 0.8592 @ep27; k8 0.8600 | (79) 0.7191 | (802) 0.8721 | – | – | faithful Spirit crops: −0.023 vs indri f0; routing works; global findings lose most |
| piopio | 2026-10-13 | mix | 0.9539 | fold 0: 0.8641 @ep29; k8 0.8649 | (79) 0.7256 | (802) 0.8771 | – | – | huia + whole-knee tokens: +0.005 vs huia, −0.018 vs indri; fracture/synovitis fixed, ACL worse |
| INDRI-F0-K16 | 2026-10-13 | mix | – | f0 k16 0.8833 | **LB 0.939** | – | – | – | – | indri fold-0 member only, k16, batch 2 (control for RURU-F0-K16) |
| **RURU-F0-K16** | 2026-10-13 | mix | – | f0 k16 0.8865 | **LB 0.943** (+0.004 vs INDRI-F0-K16) | – | – | – | – | ruru fold-0 only, k16: ViT-Adapter transfers to the LB |
| **RURU-X3-K16** | 2026-10-14 | mix | – | 3-fold k16 OOF 0.8851 | **LB 0.948** (pre-reg 0.945-0.947) | – | – | – | – | ruru folds 0-2 at k16; beats indri x5 k16 (0.947) with 3 members |
| **INDRI-TRI-K16** | 2026-10-14 | mix | – | (k6 blend OOF 0.8864) | **LB 0.949** (pre-reg 0.948-0.950) | – | – | – | – | INDRI-TRI with indri at k16; ties best |
| **LOIND-K16** | 2026-10-14 | mix | – | – | **LB 0.949** (pre-reg 0.949-0.952) | – | – | – | – | loris k16 + indri k10 50/50; = LORIS-K16 solo |
| ruru-cv5 | 2026-10-14 | mix | – | CV 0.8823±0.0082, OOF k6 0.8820 / k16 0.8845 / k22 0.8846 | hard 0.7255 (k6) | typical 0.8956 | – | – | – | indri + ViT-Adapter x5; = indri x5 at k6 locally; LB pending |
| **RURU-X5-K16** | 2026-10-14 | mix | – | OOF k6 0.8820 / k16 0.8845 | **LB 0.948** (pre-reg 0.949-0.951, missed) | 0.7255 | 0.8956 | – | – | ruru x5 solo k16; +0.001 over indri x5 k16 |
| **RURU-TRI-K16** | 2026-10-14 | mix (ruru) + v2 (phasc, wmil) | – | – | **LB 0.949** (pre-reg 0.949-0.951) | – | – | – | – | TRI with ruru k16; = INDRI-TRI-K16 |
| **RURU-FULL-K16** | 2026-10-14 | mix | – | (in-sample only) | **LB 0.947** (pre-reg 0.946-0.949) | – | – | – | – | ruru full-data x1, 16 units; best single model; efficiency candidate |
| **RURU-X5-TTA** | 2026-10-14 | mix | – | – | **LB 0.946** (pre-reg 0.949-0.951, missed) | – | – | – | – | ruru x5 k16+k10 TTA; −0.002 vs single k16 view |
| kahu | 2026-10-14 | mix | train 0.9576 | f0 k6 0.8609 / k16 0.8651 | hard 0.7300 | typ 0.8717 | – | – | – | galago wmil + ViT-Adapter fold 0; −0.002 vs galago k6 |
| guina | 2026-10-14 | mix | 0.9209 | f0 0.8753 / k8w16 0.8766 / k8w22 0.8771 | 0.7545 | 0.8855 | – | – | – | Spirit hybrid one-cycle; diverged ep7+, ep5 ckpt; kakariki = no-re-warm retry |
| kakariki | 2026-10-15 | mix | 0.9495 | f0 0.8758 / k8w16 0.8766 / k8w22 0.8767 | 0.7458 | 0.8865 | – | – | – | Spirit hybrid, cosine no-re-warm; stable; = guina at k16; −0.0067 vs indri |
| almiqui | 2026-10-15 | mix | 0.9168 | f0 0.8617 / k8 0.8619 | 0.7229 | 0.8732 | – | – | – | crop-only Spirit + joint-line; +0.0019 vs huia; LatMen/Fracture up, ACL down |
| **LORIS-TRI-K16** | 2026-10-15 | mix (loris) + v2 (phasc, wmil) | – | (k6 blend OOF 0.8848) | **LB 0.950** 🥇 (pre-reg 0.949-0.951) | – | – | – | – | LORIS-TRI with loris at k16; NEW BEST |
| kiwa | 2026-10-15 | mix | 0.9336 | f0 0.8732 / k4w16 0.8755 / k4w22 0.8757 | 0.7519 | 0.8867 | – | – | – | indri-init Spirit pipeline WITHOUT crops; = kakariki −0.001; re-training costs −0.008 vs indri |
| saddleback | 2026-10-15 | mix | 0.9513 | f0 0.8757 / k16 0.8776 / k22 0.8781 | 0.7439 | 0.8863 | – | – | – | DINOv3 ConvNeXt-B on loris's CNN recipe; = loris f0 −0.001 (k6) / −0.0024 (k16); MCL +0.015, Baker's −0.018 |
| muriqui | 2026-10-15 | mix | 0.9482 | f0 0.8827 / k8w16 0.8833 / k8w22 0.8835 | 0.7536 | – | – | – | – | frozen-indri residual + crops, IN-SAMPLE train base: gate never opened (~0.001) = indri exactly; whio (OOF base) is the fix |
| **SADDLEBACK-F0-MIX** | 2026-10-15 | mix | – | f0 k16 0.8776 | **LB 0.942** (pre-reg 0.938-0.944) | – | – | – | – | DINOv3 ConvNeXt f0 only; single-fold offset +0.0644 (k16) ≈ CoAtNet's +0.0643 |
| **TAKAHE-X5-K16** (57451405) | 2026-10-20 | mix | CV 0.8787 ± 0.0075 | OOF k6 0.8783 / k16 0.8800 / k22 0.8796; hard k16 0.7263, typical k16 0.8931 | **LB 0.949** (pre-reg 0.9498, band 0.948-0.952) | – | – | – | – | takahe x5 (DINOv2 all-in-one) ONE k16 view, 80 units T4x2. Offset vs k16 OOF **+0.0690** (indri x5 +0.0628): the all-in-one head premium held at x5 (+0.0062 vs single-fold +0.0070). +0.002 over INDRI-K16 x5 (0.947), −0.001 vs MATUKU-X5-K16 (0.950). Blend-eligible now |
| **SELADANG-F0-B05** (57455648) | 2026-10-21 | softboot_b05 (0.5 mix + 0.5 image-OOF teacher) | – | f0 k6 0.8882 @ep35 / k16 0.8898 / k22 0.8899 (gelada f0 k6 0.8796 / k16 0.8826) | **LB 0.943** (pre-reg point 0.940, band 0.937-0.944; >=0.943 = transfers) | – | – | – | – | gelada recipe on the soft-bootstrap labels, 1 member k6. **+0.003 over GELADA-F0-MIX 0.940 = the transfers bar.** Single-fold offset +0.0548 vs k6 (gelada +0.0604): ~35% of the +0.0086 local gain reached the LB. First label change since the mix to beat the mix on the LB. -> takhi (full-data x1, b05_full) |
| **TAKHI-FULL-K16** (57467917) | 2026-10-21 | softboot_b05_full (0.5 mix + 0.5 image-OOF teacher, fit on all folds) | – | no held-out (in-sample monitor 0.9202, SWA EMA ep19-27) | **LB 0.948** (pre-reg point 0.949, band 0.946-0.951; 0.948 = inconclusive) | – | – | – | – | ruru-full recipe with only the label table changed, 1 member, ONE k16 view, batch 2, 16 units. **+0.001 over RURU-FULL-K16 0.947 = the inconclusive slot.** seladang's +0.003 single-fold step shrank to +0.001 on the full-data recipe (same shrink seen for ruru f0 +0.004 -> x5 +0.001). Ties ruru x5 (0.948) with ONE model. Confound: SWA window 19-27 kept from ruru while seladang peaked at ep35 |
| **TAKAHE-QUAD** (57459366) | 2026-10-21 | mix | – | blend OOF 0.8892 (TRI .50/.30/.20 0.8880; +0.0012, 5/5 folds) | **LB 0.952** (pre-reg point 0.953, band 0.951-0.955; 0.952-0.953 = plateau) | – | – | – | – | MATUKU-TRI-MIX + takahe x5 k6: matuku x5 k16 .45 + takahe x5 k6 .15 + potto x5 .25 + galago x5 .15, 250 units T4x2, ran inside the 9 h cap. **= MATUKU-TRI-MIX 0.952: plateau.** takahe's head premium (solo 0.949 = +0.002 over indri x5) does not show at weight 0.15; consistent with the size bias growing with members (4-system) eating a ~+0.001 expected gain |
| **TRI-PF** (57474793) | 2026-10-21 | mix | – | nested per-finding blend OOF +0.0007 over global weights (5/5 folds) | **LB 0.952** (pre-reg point 0.952, band 0.951-0.953; 0.952 = below LB resolution) | – | – | – | – | MATUKU-TRI-MIX (matuku x5 k16 + potto x5 + galago x5, 220 units T4x2) with per-finding weights = 0.5 per-finding argmax + 0.5 global argmax (0.6/0.2/0.2), fit on all-fold OOF. Kernel log confirmed the weights were applied. **= MATUKU-TRI-MIX 0.952: plateau.** The +0.0007 local gain is below the LB resolution (0.001); per-finding weights neither help nor hurt here. Sixth distinct blend at 0.952 |
| **AARDVARK-F0-K16** (57492916) | 2026-10-21 | mix | train 0.9468 @best | f0 holdout k6 0.8827 / k16 0.8848 / k22 0.8852 (indri f0 0.8827 / 0.8833 / 0.8835) | **LB 0.941** (pre-reg point 0.940, band 0.939-0.942; >=0.941 = transfers) | hard k16 0.7504 | typical k16 0.8965 | – | – | aardvark fold-0 member only (indri + manifold mixup on query features a0.4 p0.5), ONE k16 view, batch 2, 16 units. **+0.002 over the matched [INDRI-F0-K16] 0.939 = the "transfers" bar.** Single-fold offset vs k16 holdout +0.0562 (indri +0.0557): the +0.0015 local gain transferred ~1:1 and slightly more. Confirms mixup as the quetzal add-on |
| **QUETZAL-FULL-K16** (57512844) | 2026-10-22 | softboot b05 | in-sample k16 0.9234 (trained on these) | no held-out score (full data x1) | **LB 0.946** (pre-reg point 0.949, band 0.947-0.951) | – | – | – | 16 units | quetzal-full = takhi (ruru-full recipe + softboot b05 labels) + ELR lambda 0.12 beta 0.7, full data x1, SWA EMA ep20-28, ONE k16 view, batch 2. **−0.002 vs its control TAKHI-FULL-K16 0.948, BELOW the pre-registered band: ELR does not transfer on top of takhi at full data**, although on the fold-0 indri recipe it was +0.004 (wallaroo 0.943 vs 0.939). Confounds: label set (softboot b05 already denoises toward an image teacher, so ELR's noise-robustness may double-count), SWA window 20-28 vs takhi 19-27. Not a final-blend member |
| **ili-pika** (fold 0) | 2026-10-22 | mix | train 0.9551 @ep33 | f0 k6 0.8760 / **k16 0.8794** / k22 0.8792 (ruru f0 k16 0.8865, −0.0071) | **LB 0.930** ([ILIPIKA-F0-K16] 57527296; pre-reg 0.936, band 0.934-0.938 -> BELOW; −0.013 vs [RURU-F0-K16] 0.943; offset +0.0506 vs ruru +0.0565) | hard k16 0.7360 (ruru 0.7486) | typical k16 0.8915 (ruru 0.8984) | – | – | ruru f0 with ALL 12 DINOv2 blocks trainable (--unfreeze-last 12 vs 9): behind ruru every epoch, slower optimisation not overfit; stopped by hand ep32 for the potoo-full slot, closed ep34 |
| **potoo-full** | 2026-10-22 | softboot b05_full | in-sample k16 0.9221 (trained on these) | no held-out score (full data x1) | **LB 0.948** ([POTOO-FULL-K16] 57535866; pre-reg point 0.949, band 0.947-0.951 -> inside band, = takhi-full 0.948: INCONCLUSIVE, mixup neither adds nor hurts on softboot labels at LB resolution) | – | – | – | 16 units | potoo-full = takhi (ruru-full recipe on softboot labels) + query mixup a0.4 p0.5, SWA EMA ep22-30; control TAKHI-FULL-K16 0.948 |
| **TRTAKHI** (57502233) | 2026-10-22 | mix | – | blend local 0.8900 (ruru-cv5 as takhi OOF proxy) vs TRI 0.8880 | **LB 0.952** (pre-reg point 0.952, band 0.951-0.953; >=0.953 = takhi adds) | – | – | – | 236 units T4x2 | safety blend: MATUKU-TRI-MIX + takhi full-data x1 k16, matuku .40 / takhi .20 / potto .25 / galago .15. **= MATUKU-TRI-MIX / LORIS-TRI-K16-MIX / TAKAHE-QUAD / TRI-PF (all 0.952): on the pre-registered point, plateau holds, takhi does not add at LB resolution.** Local +0.0020 did not transfer, as the offset rule predicted (ruru-family offset +0.0635 lowest in pool, weighted offset −0.0016 -> ~+0.000). Safe final-slot candidate, not an improvement |
| **WALLAROO-F0-K16** (57495657) | 2026-10-22 | mix | train 0.9443 @best | f0 holdout k6 0.8818 / k16 0.8842 / k22 0.8847 (indri f0 0.8827 / 0.8833 / 0.8835) | **LB 0.943** (pre-reg point 0.940, band 0.939-0.941; >=0.941 = transfers) | hard k16 0.7390 | typical k16 0.8967 | – | – | wallaroo fold-0 member only (indri + ELR lambda 0.12 beta 0.7), ONE k16 view, batch 2, 16 units. **+0.004 over the matched [INDRI-F0-K16] 0.939, above the pre-registered band; +0.002 over [AARDVARK-F0-K16] 0.941; = [RURU-F0-K16] 0.943.** Single-fold offset vs k16 holdout **+0.0588** (indri +0.0557, aardvark +0.0562): ELR RAISES the offset by +0.003, so local CV under-ranked it (local +0.0009 only, held at the +0.001 pieces gate). Same pattern as the mix-label / window-MIL offset steps |
| galidia (f0, local) | 2026-10-21 | mix | train 0.9517 @best (last 0.9815 @ep35) | f0 k6 0.8784 @ep25 / **k16 0.8833** / k22 0.8833 (indri f0 k6 0.8827 / k16 0.8833) | – | hard k16 0.7435 (indri 0.7555) | typical k16 0.8944 (indri 0.8949) | – | – | indri + k_train 8 (vs 4) + grad-ckpt, normal band: training-time slice coverage only. **k16 = indri exactly (+0.0000); k6 −0.0043; hard −0.0120 (79 studies).** Below the +0.004 screen bar -> not promoted. Curve: peak ep25, then overfits (0.8697 @ep35, early-stopped). Checkpoint is SELECTED at k6 while trained at k8 |
| coypu (f0, local) | 2026-10-21 | mix | train 0.9528 @best | f0 k6 0.8810 @ep1 / **k16 0.8822** / k22 0.8821 (indri f0 k6 0.8827 / k16 0.8833) | – | hard k16 0.7521 (indri 0.7555) | typical k16 0.8935 (indri 0.8949) | – | – | indri f0 + 12 more epochs plain BCE (stage-2 control for paca). Monotone decay ep1->ep4 (0.8810 -> 0.8764) while train rose, early-stopped ep6: extra BCE epochs overfit a converged model. **k16 −0.0011 vs indri.** paca (AUC-M) is judged against THIS, not indri |
| paca (f0, local) | 2026-10-21 | mix | train 0.9494 @best | f0 k6 0.8786 @ep1 / **k16 0.8789** / k22 0.8791 (coypu control k16 0.8822; indri 0.8833) | – | hard k16 0.7492 (coypu 0.7521) | typical k16 0.8904 (coypu 0.8935) | – | – | indri f0 + 12 epochs pure AUC-M (margin 1.0, bce mix 0.0, LibAUC-style a/b/alpha), same schedule as coypu. **PACA gate HOLD: −0.0033 vs coypu at k16** (bar +0.002). Already −0.0024 below coypu after epoch 1, decaying monotonically; loss scales and gradient flow OK (plumbing-test only; see EXPERIMENTS) |
| aardvark (f0, local) | 2026-10-21 | mix | train 0.9468 @best (last 0.9804 @ep38) | f0 k6 0.8827 @ep28 / **k16 0.8848** / k22 0.8852 (indri f0 k6 0.8827 / k16 0.8833 / k22 0.8835) | – | hard k16 0.7504 (indri 0.7555) | typical k16 0.8965 (indri 0.8949) | – | – | indri recipe from scratch + manifold mixup on the query features (lam ~ Beta(0.4,0.4) on 50% of batches; study + per-finding query outputs and targets mixed). **k16 +0.0015 / k22 +0.0017 vs indri; k6 tie; hard −0.0051 (79 studies), typical +0.0016.** Below the +0.004 screen bar -> not promoted (inconclusive, within ~2x seed noise). Curve: peak ep28, overfits after (0.8718 @ep38, early-stopped) |
| wallaroo (f0, local) | 2026-10-21 | mix | train 0.9443 @best (0.9640 @ep30) | f0 k6 0.8818 @ep24 / **k16 0.8842** / k22 0.8847 (indri f0 k6 0.8827 / k16 0.8833 / k22 0.8835) | – | hard k16 0.7390 (indri 0.7555) | typical k16 0.8967 (indri 0.8949) | – | – | indri recipe + ELR early-learning regularisation (lambda 0.12, beta 0.7, per-study EMA target). **k16 +0.0009 / k22 +0.0012 vs indri; k6 −0.0009; hard −0.0165 (79 studies), typical +0.0018.** Below the +0.004 screen bar and below the +0.001 quetzal pieces bar (aardvark mixup is the add-on). Peak ep24, early-stopped ep34. Fold-0 LB probe [WALLAROO-F0-K16] auto-submitting |
| sungrebe (f0, local) | 2026-10-22 | mix | train 0.9346 @best (0.9635 @ep35) | f0 k6 0.8767 @ep26 / **k16 0.8796** / k22 0.8800 (indri f0 k6 0.8827 / k16 0.8833 / k22 0.8835) | – | hard k16 0.7463 (indri 0.7555) | typical k16 0.8897 (indri 0.8949) | – | – | indri recipe + main loss 0.5 GCE(q 0.7) + 0.5 BCE (mala, the pure-GCE version, underfit and was stopped at ep11). **k16 −0.0037 / k22 −0.0035 vs indri; hard −0.0092, typical −0.0052, weak-4 −0.0019** -> LOSS GATE HOLD, so GCE is not in quetzal. Curve: 0.013 behind indri at ep12, closing to 0.007 at ep23; peak ep26, early-stopped ep36: the GCE half still slows learning. Next formulation: GCE q 0.3 (closer to CE) or GCE switched on late in training |
| **HIHI-F0-K16** (57420374) | 2026-10-20 | mix | – | f0 k16 0.8786 | **LB 0.935** (pre-reg point 0.934, band 0.930-0.938) | – | – | – | – | gelada recipe on band 2-98% / 32 sl + k_train 8 + mirror aug; single-fold offset +0.0564 vs k16 (gelada +0.0574 vs k16): wide reading transfers LIKE local, no extra offset; −0.005 vs gelada f0 0.940 |
| douc | 2026-10-15 | mix | 0.9382 | f0 0.8764 / k8w16 0.8779 / k8w22 0.8781 | 0.7488 | 0.8896 | – | – | – | indri-init hybrid + v3sz compartment crops; +0.0013 vs kakariki, −0.0054 vs indri (re-training ceiling); MCL +0.018 |
| avahi | 2026-10-15 | mix | 0.9547 | f0 0.8745 / k8w16 0.8757 / k8w22 0.8761 | 0.7514 | 0.8854 | – | – | – | indri-init hybrid + v3bone crops; −0.0022 vs douc (MCL −0.022), −0.0076 vs indri |
| whio | 2026-10-15 | mix | 0.89995 | f0 0.8827 / k8w16 0.8833 / k8w22 0.8835 | 0.7553 | 0.8949 | – | – | – | frozen-indri residual + OOF base, gate0 init: second-order learning, = indri exactly; tuturuatu (head0) staged |
| galago-cv5 | 2026-10-16 | mix | – | CV 0.8632 ± 0.0079 / OOF 0.8629 | 0.7036 | 0.8765 | – | – | – | window-MIL on mix; +0.0012 OOF vs wmil-mlp-cv5 (4/5 folds); pre-reg GALAGO-X5 0.939-0.940 |
| potto-cv5 | 2026-10-17 | mix | 0.9513 | CV 0.8715 ± 0.0089 / OOF 0.8712 | 0.7115 | 0.8853 | **LB 0.946** (57288693) | – | – | phascogale recipe on mix; +0.0013 OOF vs phascogale-cv5 0.8699 (4/5 folds: +0.0014/+0.0016/+0.0027/−0.0016/+0.0023); pre-reg 0.942-0.943; LB +0.005 vs phascogale solo 0.941, offset +0.0748 |
| matuku | 2026-10-17 | mix | 0.9499 | f0 0.8813 / k16 0.8835 / k22 0.8837 | 0.7510 (k16) | 0.8951 (k16) | – | – | – | loris + slice jitter ±3 + factor-LoRA series adapters (CoAtNet); vs loris f0 k6 +0.0046, k16 +0.0035 (gate +0.004: borderline), hard +0.0061; overfits slower |
| ibisbill | 2026-10-17 | mix | 0.9550 | f0 0.8754 / k16 0.8784 / k22 0.8780 | 0.7500 (k16) | 0.8890 (k16) | – | – | – | ALL-IN-ONE DINOv2-B (window-MIL + anchored queries + ROI-grid + ViT-Adapter 1e-4 + EMA), no jitter/mirror; vs indri f0 k16 −0.0049, vs potto f0 +0.0039; overfits 2x faster -> regularised re-run takahe |
| takahe | 2026-10-17 | mix | 0.9370 | f0 0.8779 / k16 0.8793 | 0.7507 (k16) | 0.8897 (k16) | – | – | – | regularised ibisbill (adapter lr 1e-5 + jitter ±3 + mirror reorder): gap 0.059 vs 0.092, plateau held; k16 ≈ ibisbill (+0.0009), −0.0040 vs indri f0 |
| sunbittern | 2026-10-18 | mix | 0.9434 | f0 0.8757 / k16 0.8766 | 0.7510 (k16) | 0.8867 (k16) | – | – | – | ALL-IN-ONE CoAtNet (loris + window-MIL + ROI-grid + factor-LoRA); vs loris f0 k16 −0.0034, hard +0.0061; heads train but add nothing |
| picathartes | 2026-10-18 | mix | 0.9272 | f0 0.8719 / k16 0.8733 / k22 0.8731 | 0.7397 (k16) | 0.8846 (k16) | – | – | – | ALL-IN-ONE ConvNeXt; vs saddleback f0 k16 −0.0043; 4/4 all-in-one screens trail their controls |
| tuturuatu | 2026-10-18 | mix | 0.8997 | f0 0.8827 / k8w16 0.8833 / k8w22 0.8835 | 0.7536 | 0.8944 | – | – | – | frozen indri + head0 residual: = indri exactly; residual gets gradient but optimizer gates it down (1.0->0.85) |
| tsessebe | 2026-10-18 | dsimg_v1 | 0.9983 | f0 0.8873 / k16 0.8886 | 0.7437 | 0.9001 | – | – | – | zorse/gelada recipe on Dawid-Skene trust labels; vs gelada f0 k6 +0.0077 (<=ep26 +0.0042), k16 +0.0060; **LB 0.938** vs gelada 0.940 (offset +0.0507 vs +0.0604): does not transfer |
| matuku-f3 | 2026-10-18 | v2jev_mean | 0.9332 | f3 0.8781 / k16 0.8807 / k22 0.8809 | 0.7247 | 0.8928 | – | – | – | loris + jitter + series adapters, fold-3 replication: vs loris-f3 +0.0037 k6 / +0.0024 k16, hard +0.0042; f0 was +0.0046/+0.0035; below +0.004 bar on both folds; **f0 LB 0.944 vs loris 0.941 -> PROMOTED x5** |
| matuku-f4 | 2026-10-19 | v2jev_mean | 0.9390 (best ep) | f4 0.8856 @20 / k16 0.8871 / k22 0.8872 | 0.7588 (k6, single fold) | 0.8961 | – | – | – | loris + jitter + series adapters, fold 4 of the x5 promotion: vs loris-f4 k6 +0.0061 / k16 +0.0050; early stop @30 (last val 0.8771, train 0.9729) |
| **matuku-cv5** | 2026-10-19 | v2jev_mean | – | **CV k6 0.8823 ± 0.0090, OOF k6 0.8820 / k16 0.8837 / k22 0.8839** | 0.7314 (k16) | 0.8973 (k16) | – | – | – | matuku x5 vs loris-cv5: **OOF k6 +0.0043 (5/5 folds), k16 +0.0030 (4/5; f1 −0.0009), k22 +0.0028, hard k16 +0.0058**. Clears the +0.004 gate at k6, not at k16. Promotion chain: MATUKU-X5-K16 pre-reg 0.952 [0.950-0.954], MATUKU-TRI-MIX 0.9535 [0.952-0.956] |
| takahe-f1 | 2026-10-20 | v2jev_mean | 0.9424 (best ep) | f1 0.8663 @21 / k16 0.8672 / k22 0.8662 | 0.6820 (k6) | 0.8835 | – | – | – | takahe (DINOv2 all-in-one) x5 fold 1: vs indri-f1 k6 0.8720 = −0.0057; last ep31 0.8599 |
| takahe-f2 | 2026-10-20 | v2jev_mean | 0.9343 (best ep) | f2 0.8898 @22 / k16 0.8910 / k22 0.8909 | 0.7176 (k6) | 0.9016 | – | – | – | takahe x5 fold 2: vs indri-f2 k6 0.8948 = −0.0050; last ep32 0.8841. Locally trails indri like f0 (−0.004 k16); LB judged by offset (f0 LB 0.942 vs 0.939) |
| hoiho | 2026-10-19 | v2jev_mean | 0.9383 | f0 0.8781 / k16 0.8809 / k22 0.8809 | 0.7469 | 0.8883 | – | – | – | indri + 2-98% intensity window: vs indri f0 −0.0046 k6 / −0.0024 k16, hard −0.0067 |
| **LORIS-TRI-K16-W532** | 2026-10-16 | mix(loris)+v2 | – | (k6 blend OOF ref 0.8848) | **LB 0.951** 🥇 | – | – | – | – | TRI-K16 reweighted .50/.30/.20 toward loris; NEW BEST |
| **LORIS-TRI-K16-MIX** | 2026-10-17 | mix | – | blend OOF 0.8868 (= W532) | **LB 0.952** 🥇 | – | – | – | – | loris k16 .50 + potto .30 + galago .20 (both window-MIL partners on mix); NEW BEST, +0.001 via offsets only |
| LORIS-TRI-K16-W3525 | 2026-10-16 | mix(loris)+v2 | – | – | LB 0.949 | – | – | – | – | TRI-K16 reweighted .35/.25/.40 toward wmil; −0.002 vs W532 -> loris weight helps |
| **GALAGO-X5** | 2026-10-16 | mix | – | OOF 0.8629 | **LB 0.942** | – | 0.7036 | 0.8765 | – | wmil recipe on mix; +0.004 over v2 twin 0.938; offset +0.0791 |
| LORIS-TRI-K16-W622 | 2026-10-16 | mix(loris)+v2 | – | – | LB 0.951 | – | – | – | – | loris .60; = W532 -> plateau |
| LORIS-TRI-K16-W532-GAL | 2026-10-16 | mix | – | – | LB 0.951 | – | – | – | – | W532 with galago in wmil's slot; = W532 |
