# RESUME — RSNA Knee, state at 2026-08-17
> **Updated 2026-08-18** — §6 closed out, see the block at the bottom (§8).

Pick up here. Nothing below needs re-deriving; every number is measured and sourced.

---

## 1. Where we stand — submissions

| ref | submission | local | public LB |
|---|---|---|---|
| **55576730** | **base ×5 + TTA** (k_eval=10 ⊕ 5% shift) | CV 0.8561 | **0.923** 🥇 |
| 55571657 | base ×5 | CV 0.8534 | 0.921 |
| 55571658 | DINOv2 blend, small+base, 10 members | OOF 0.8613 | 0.921 |
| 55561942 | small ×5 | OOF 0.8486 | 0.915 |
| 55561969 | 5-system blend, 25 members | OOF 0.8584 | 0.903 |
| 55572058 | small ×1, fold 4 | 0.8502 | 0.899 |
| 55543624 | 4-system blend, 20 members | OOF 0.8530 | 0.895 |

**Current best pair for the two final slots** (they serve BOTH prize tracks — there is no
separate efficiency submission):
- **accuracy**: `base ×5 + TTA` — 0.923, ~4.7 h runtime
- **efficiency**: `small ×1` — 0.899, ~36 min, local efficiency score −1.9307

---

## 2. The three facts that should govern every future decision

**(a) OOF mis-ranks architecture families, and it is measured twice.** Ranking our submissions by
OOF gives nearly the reverse of ranking them by LB. Offsets: DINOv2 family **+0.066/+0.068**,
baseline family **+0.042**. The 5-system blend had the *best* OOF (0.8584) and the
*second-worst* LB (0.903). Predictive rule that held to 0.002:
`LB ≈ OOF + Σ wᵢ·offsetᵢ`. **Never rank across families on OOF. Ensemble only within DINOv2.**

**(b) Model-diversity averaging does not transfer; variance reduction does.** Three blends gained
locally and delivered ≤0 on the LB (+0.0054→−0.012, +0.0081→0.000, +0.0109→+0.001). TTA gained
+0.0027 locally and delivered **+0.002** — near 1:1. So the useful question about any new idea is
which of those two mechanisms it is.

**(c) Fold 1 reads ~40% hot.** It gave TTA +0.0057 against a 5-fold mean of +0.0041. Any fold-1
number should be discounted accordingly before being believed.

---

## 3. Distillation campaign — WHAT IS USABLE

Auxiliary loss: `bce(head(pooled), labels) + λ·(1 − cos(text_proj(pooled), emb_nolang))`.
Target: `cache/report_emb_qwen3-0.6b/emb_nolang.npy` — Qwen3-Embedding-0.6B with the **language
subspace projected out**. Runs: `models/distil-base-f1-lam*`. Base, **fold 1 only**, control
0.8378.

| arm | aux % of bce | best | vs control | usable? |
|---|---|---|---|---|
| **λ=0.05** | 10.2% | **0.8448 @ep17** | **+0.0070** | ✅ **yes** |
| **λ=0.2** | 40.8% | **0.8438 @ep15** | **+0.0060** | ✅ **yes** |
| λ=0.2 shuffled | 41.6% | 0.8336 @ep17 | −0.0042 | control only |
| λ=0.5 | ~102% | ≥0.8328 (was still running at handoff) | ≈−0.005 | ❌ no |

**User decision at handoff: only λ=0.05 and λ=0.2 are usable. Whether and how to use them is
deferred.**

### What is established
- **The shuffle probe passed.** Real reports +0.0060 vs randomly re-paired −0.0042 at identical λ
  and epoch budget — a ~0.010 separation, and the shuffled arm sits *below* no-distillation, so a
  wrong target actively misleads rather than being inert. The gain is report **content**, not the
  263k-parameter branch acting as a regulariser.
- **λ ordering is monotone**: 0.05 > 0.2 ≫ 0.5. Best at the gentlest setting, so **λ=0.01 is the
  obvious missing arm.**
- **λ=0.5's failure was forecast** by the step-0 loss-scale audit (aux ≈ 102% of bce). Keep
  printing that line; it predicted the outcome before the run.
- λ=0.05's train at best epoch is *lower* than the shuffled arm's at a *higher* val — the
  constraint is informative, not merely noise-injecting.

### What is NOT established
- **One fold.** Nothing here is a result until 5 folds run, and fold 1 reads ~40% hot, so +0.0070
  is plausibly ~+0.005 across folds.
- No LB measurement. Distillation changes encoder weights, so by fact (b) it is the *right kind*
  of mechanism to transfer — but that is an argument, not a measurement.

### To finish it
```bash
PYTHONPATH=src uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --folds 0,1,2,3,4 \
  --text-emb cache/report_emb_qwen3-0.6b --text-lambda 0.05 \
  --out models/distil-base-lam0.05-5fold          # ~7 h on base, ~2.75 h on small
```

---

## 4. The report-embedding audit — do not repeat this, it is done

`scripts/embed_reports.py` + `scripts/alignment_audit.py`. Both models **ungated, no agreement to
accept**: BAAI/bge-m3 (MIT), Qwen/Qwen3-Embedding-0.6B (Apache-2.0). Embedding is fully local;
`HF_HUB_OFFLINE=1` is the default once weights are cached.

| model | target | lang acc ↓ | label AUC ↑ | Gate #0 R² | control |
|---|---|---|---|---|---|
| BGE-M3 | raw | 0.964 | 0.9051 | +0.1830 | −0.1153 |
| BGE-M3 | language removed | 0.500 | 0.9071 | +0.0813 | −0.1164 |
| Qwen3-0.6B | raw | 0.968 | 0.9083 | +0.2117 | −0.1148 |
| **Qwen3-0.6B** | **language removed** | **0.508** | **0.9070** | **+0.0871** | −0.1160 |

**The critical finding: images predict report LANGUAGE at 0.854 accuracy** (majority 0.492).
Language correlates with site → scanner → visible in pixels. So the RAW embedding lets the
encoder satisfy the aux loss by identifying the site instead of the finding, and **more than half
the apparent Gate #0 signal was that shortcut** (0.183 → 0.081). Residualising costs nothing:
language drops to chance, label AUC unchanged. **Always use `emb_nolang.npy`.**

Report data: 4,407 reports, median 977 chars / p90 2,118 / max 4,743. Languages ≈ en 40%, ? 19%,
es 13%, **tr 12%**, de 6%, nl 4%, it 3%, pt 2%, fr 2%. **0 truncated at 2048 tokens** — which is
why LaBSE (256) and multilingual-E5 (512) were eliminated on context length alone.

---

## 5. Agreed next steps — full detail in `NEXT_STEPS_stage2_text.md`

| # | step | cost | gated on |
|---|---|---|---|
| 1 | Inspect attention maps (`scripts/inspect_attention.py`) | mins | queued at handoff |
| **4** | **Crop to the joint** — ~20% off height, sweep 10/20/30% | see below | 1 |
| 2 | Distillation 5-fold at λ=0.05 (+ add λ=0.01) | ~7 h | — |
| 3 | Depth-position auxiliary head | ~1.5 h | — |
| 4a | Contour-enhancement probe view | ~30 min | — |
| 4c | MedSAM as an annotation multiplier | days | 1, 4 |
| ~~4b~~ | ~~SAM→DINOv2 latent distillation~~ | — | **DROPPED by user** |

**Cropping has two benefits, only one is cheap.** *Framing* (stop spending capacity on
femoral/tibial shaft) is testable on the existing cache by cropping and resizing back — ~30 min,
5 folds, no re-decode. *Effective resolution* **cannot** come from the cache; cropping cached
pixels and upsampling adds no detail, so it needs a full re-decode (a second 66.7 GB build). Run
framing first; only rebuild if framing alone helps. Watch **slot 2 (AX_FLUID_FS)** per-slot rather
than just the aggregate — it is the most information-dense slot (dropping it cost −0.0266 on
fold 1) and a vertical crop means something different on an axial view.

---

## 6. Left running unattended at handoff

1. `distil-base-f1-lam0.5` — finishing (~40 min). Kept deliberately: it is the losing arm and the
   control that makes the others interpretable.
2. `scripts/inspect_attention.py --fold 1` — queued, auto-starts when the GPU frees. Writes
   `models/attention-inspect/attn_fold1.json`. **This is step 1 and gates all of step 4.**

Read its verdict first on return: **FLAT** or **FIXED PRIOR** ⇒ localization supervision has a
real target and step 4/4c are worth it. **STUDY-SPECIFIC** ⇒ the model already localises and most
of step 4 is redundant; prefer step 3.

---

## 7. Small debts

- Baseline train AUC still never measured (`train_folds.py` logs `"train": null`). ~3 min.
- Efficiency leaderboard still keyed to our 14 Aug entry, **rank 108**. Re-pull:
  `kaggle kernels output ryanholbrook/rsna-knee-abnormalities-efficiency-lb` → `full_leaderboard.csv`.
- `register_folds.py` writes `hard`/`typical` from **raw**-pooled probabilities while the headline
  OOF is rank-pooled. Internally consistent, so no historical comparison is wrong, but the cohort
  columns use a pooling the project calls pessimistic. Fixing renumbers every registered run — the
  user's call, not done.
- H5 (stage-2 depth-conv head, +0.0015) never promoted — below what the LB can resolve.


---

## 8. Closed out 2026-08-18

**Step 1 (attention inspection) — DONE, and it kills step 4.**
`models/attention-inspect/attn_fold1.json`:

| statistic | value | reference |
|---|---|---|
| study-specific fraction | **0.8396** | — |
| mean MAX weight per slot | **0.5205** | uniform 0.1667 |
| mean entropy | 1.2178 | max 1.7918 (68%) |
| mean abs deviation from uniform | 0.1433 | — |

Verdict string: **"STUDY-SPECIFIC — the model is genuinely localising"** — but the **per-slot
breakdown in EXPERIMENTS.md overturns that headline**, and the correct reading is subtler: the 84%
is carried by the slots whose attention is near-*uniform*, while the two most *concentrated* slots
(SAG_FLUID_NOFS w=0.767, 29% study-specific; SAG_T1 w=0.736, 33%) are running a fixed
"take the last triplet" habit — and those are the slots that matter least (SAG_T1 costs −0.0011 to
drop, vs AX_FLUID_FS at −0.0266 and 92% study-specific).

**Net: localization supervision has no target on the slots that carry the score**, so step 4
(crop-to-joint) and 4c (MedSAM) are not justified *as localization*. **Prefer step 3.** Framing may
still help for a different reason (capacity spent on femoral/tibial shaft) — treat that as a new
hypothesis needing its own argument.

**`distil-base-f1-lam0.5` — never completed.** No `scores_folds.json`, no `run.log`; only
`fold1/` + `fold1_curve.jsonl` survive. It was the deliberately-losing control arm and is already
characterised (≥0.8328, ≈−0.005, forecast by the step-0 loss-scale audit at aux ≈102% of bce).
**Not worth re-running** — λ ordering 0.05 > 0.2 ≫ 0.5 is established without it.

**Step 2 (distillation, 5-fold) — LAUNCHED on `small`, not `base`.**
```
models/distil-small-lam0.05-5fold
```
Same command as `v2-dino-frozen6` plus exactly two flags (`--text-emb`, `--text-lambda 0.05`).
Chosen because **its control already exists**: `v2-dino-frozen6` is the identical recipe minus the
text loss, at CV 0.8490 ± 0.0095 / OOF 0.8486 — so this is a complete, properly-controlled 5-fold
experiment for **2.75 h** instead of base's 7.5 h.

⚠️ **Caveat to carry**: λ was tuned on **base** (fold 1). On small the step-0 audit reads
**aux = 8.6% of bce** (base was 10.2%), so λ=0.05 lands in the same regime — but a distillation
gain measured on base is not guaranteed to transfer to small. If small shows the gain, base 5-fold
(~7.5 h) becomes worth its cost; if it does not, that is evidence about small, not about the idea.

**CLAUDE.md `Current best` rewritten** — it still claimed `cv5-12sl-60ep` was our best while we
are at LB 0.923. Now carries the submission table, the three governing facts, best single systems,
and the measured levers. Also fixed a self-contradiction: "runtime limit UNVERIFIED" → CONFIRMED
9 h (32400 s).

### Still open
- Efficiency LB re-pull (rank 108, keyed to 14 Aug) — **not done**, per the CLAUDE.md rule that
  the efficiency track is checked *on request only*.
- Baseline train AUC (`train_folds.py` logs `"train": null`) — still unmeasured, ~3 min.
- `register_folds.py` raw-vs-rank pooling for hard/typical — user's call, untouched.
- H5 (stage-2 depth-conv head, +0.0015) never promoted — below LB resolution.
- λ=0.01 arm — the obvious missing point given monotone λ ordering; ~33 min on small, 1 fold.
