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
| **BLEND 5-system (+ v2-dino-frozen6)** | 2026-08-16 | LLM v2 | – | **OOF 0.8584** (rank-mean of 5 systems) | 0.6512 | 0.8749 | – | **0.903** 🔴 | **best result to date: +0.0054 over the 4-system blend.** Best of all 31 subsets is 0.8590 (v4+v2-res448+v2-dino), i.e. subset choice is worth 0.0006 — not a selection artifact. **Every one of the top 10 subsets contains v2-dino-frozen6.** Cohort figures rank-pooled (`scripts/blend_oof.py`) |
| **v2dinobase ×5 + TTA** 🥇 | 2026-08-17 | LLM v2 | – | **CV 0.8561** (k_eval=10 ⊕ 5% shift, 2 views prob-avg) | – | – | – | **0.923** | **BEST LB. The first local gain that TRANSFERRED**: +0.0027 CV → +0.002 LB, near 1:1. Distinct from the three blend gains that transferred at ≤0 — TTA reduces variance in a nuisance the model already saw jittered in training, rather than adding model diversity. Policy chosen from 19 tricks × 5 folds, re-confirmed on base. **~4.7 h runtime, so accuracy-slot only** — the efficiency metric charges ~156 min for a 0.002 gain worth 144 s |
| **BLEND DINOv2-only (small + base)** | 2026-08-17 | LLM v2 | – | **OOF 0.8613** (rank-mean, 10 members) | 0.6741 | 0.8770 | – | – | **best OOF to date, and it beats the 25-member 5-system blend (0.8584) with 10 members.** Both members are the family with the +0.066 offset, so unlike the 5-system blend nothing dilutes it. Spearman 0.838 between the two — decorrelated despite sharing a backbone family. **Not yet submitted** |
| **v2-dinobase-frozen6** | 2026-08-17 | LLM v2 | 0.9276 (0.8988–0.9568 at best epoch) | **CV 0.8534 ± 0.0102** · OOF 0.8532 | 0.6695 | 0.8618 | – | – | DINOv2-**base**, last 6/12 blocks trainable (42.54M) @ lr 8e-6, 43.43M frozen; recipe otherwise identical to `v2-dino-frozen6`. **Δ +0.0044 vs small, 5/5 folds.** Best single system on OOF. 7.0 h for 5 folds |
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
