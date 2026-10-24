# NEXT_STEPS_classification_sota — loss / optimiser / regularisation arms on indri

Written 2026-10-19. **Status (2026-10-19 evening): code built and CPU-smoked, launchers staged, nothing queued or run on
GPU.** Source: SOTA review of the same day (items 2-5; item 1, self-supervised pretraining on our own knee slices, is not
in this file).

**Built:** `train_v2_folds.py` flags `--loss {bce,aucm,gce,asl}` (+ `--aucm-margin/-bce-mix/-ab-lr/-alpha-lr`,
`--gce-q/-bce-mix`, `--asl-gneg/-gpos/-clip`), `--elr-lambda/--elr-beta`, `--sam-rho`, `--query-mixup-alpha/-p`; the
existing `--init-from` now takes the EMA state when pointed at a resume.pt (best.pt already holds the selected state).
All default off; the flag-off path was checked bitwise against the pre-edit trainer on CPU. Modules:
`src/dualstage/aucm.py`, `src/dualstage/robust_losses.py` (GCE, ASL, ELR buffer), `src/dualstage/sam.py`; mixup hook
`StudyNetV2.set_query_mixup` + `queries.LabelQueries._forward_study`. Launchers (FOLD env, default 0):
`outputs/kouprey/{coypu,paca,aardvark,wallaroo,nailtail,mala,genet}_f0_launch.sh.staged`. Per-epoch forensics land in
`fold{k}_curve.jsonl` as `obj_*`, `aucm_*`, `elr_*`. Query mixup mixes the base readout's study features (pooled, before
the head) as well as the query outputs, with the same (lam, perm): with join `add` the logit is head(pooled) +
alpha*query, so mixing only the query half would pair a mixed target with an unmixed base logit.

## Base recipe: indri directly, with adapters (decision)

The user asked for the best DINOv2 recipe, screened without adapters for speed and promoted to adapters, unless
that doesn't make sense. **It doesn't, so every arm runs on indri directly.**

| recipe | what it is | s/epoch (fold 0, first 3 epochs, measured from logs) |
|---|---|---|
| gelada | zorse recipe on mix, **no adapters, no jitter** | ~285 |
| **indri** | zorse + grouped series adapters (factor-LoRA r8) + slice jitter ±3, mix | **~366** |
| ruru | indri + ViT-Adapter | ~600 |

Why not screen without adapters:
1. The saving is only ~22% per epoch (285 vs 366 s).
2. There's no ready no-adapter control. gelada lacks slice jitter, so "indri minus adapters" would need its own new
   control run first.
3. Every winner would have to be re-screened on indri anyway (a second fold-0 run), which costs more than the 22%
   saved.
4. These arms change the loss and optimiser, and those interact with the adapter learning rate. zebu collapsed when
   the adapter lr was wrong (memory `adapter-lr-on-finetune`), so a no-adapter result may not carry over.

Why indri and not ruru: ruru ties indri on 5-fold OOF (k6) and is LB +0.001 only, at ~1.6x the time.

**indri args** (from `outputs/kouprey/hispid-hare_f0_launch.sh.staged`, minus the slice stem):
```
--lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --seed 2026 --meta 1 --lr-schedule onecycle --window-mil 0 --xv-lq anchor
--ema-decay 0.999 --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 9 --lr-encoder 8e-6
--factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --xv-lq-join add
--slice-aug-from-epoch 1 --slice-jitter 3 --epochs 60 --patience 10 --resume
--train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv
```
**Control:** indri f0 = k6 0.8827 @ep22 / **k16 0.8833** / k22 0.8835. Fold-0 replica floor ~0.002 (karearea).

## Shared protocol (all arms)
- Fold 0 first; read k6 / k16 / k22, hard / typical, train metric, `report.html`.
- Ladder (memory `screen-promotion-ladder`): ≥ +0.004 at k16 → fold 3 → 5 folds → x5 k16 (batch=2) LB.
- A gain under the ~0.002 floor is noise; between 0.002 and 0.004 it's inconclusive, not dead.
- nn-forensics before any negative verdict:
  - loss-scale audit at step 50, not step 0 (the kipunji lesson);
  - gradient reaching the trainable encoder blocks and adapters;
  - the new term's value curve;
  - collapse probe.
- All four items are **training-only**: inference is unchanged, so no Kaggle code-dataset re-version is needed to
  ship a winner.
- Update `INDRI_PLUS.md` (one row per arm) and the usual LEADERBOARD / EXPERIMENTS / explorer after each.

## 2. AUC-margin loss as a stage-2 fine-tune: `paca` (+ control `coypu`)

**Idea** (LibAUC; won CheXpert): train with cross-entropy first, then fine-tune the converged model with the
AUC-margin min-max loss (Yuan et al., ICCV 2021, https://arxiv.org/abs/2012.03173).

**Not kipunji:** kipunji trained a pairwise softplus loss from scratch on wmil (fold 0 0.8612 vs 0.8649).

**Why it suits our tiny batches:** AUC-M decomposes into per-sample terms given the auxiliary scalars (a, b, α), so
it needs no pairs. Batch 4 is fine, and no memory bank is needed.

**Loss, per label k** (s = sigmoid score, p_k = training prevalence of this fold's soft targets, m = margin 1.0):
```
L_k = (1-p)·E[y·(s-a)²] + p·E[(1-y)·(s-b)²]
      + 2α·(p(1-p)·m + E[p·(1-y)·s - (1-p)·y·s]) - p(1-p)·α²
```
- Soft targets enter as weights y and 1-y. Our targets are graded means, not 0/1; that's an adaptation, so state it
  in the journal.
- a, b are minimised; α ≥ 0 is **maximised** (gradient ascent, clamp ≥ 0).
- Optimiser: keep AdamW for the model, use sign-flipped SGD for α. That's a simplification of PESG; say so.

**Run:**
- `--init-from models/indri/fold0/best.pt`. That checkpoint was trained on fold 0's train split only, so it's
  fold-honest; for more folds use the per-fold `{fold}` form.
- `--loss aucm --aucm-margin 1.0`, encoder lr ×0.3, 12 epochs, patience 5, EMA on.
- Variant if pure AUC-M is unstable: `0.5·BCE + 0.5·AUCM`.

**Control `coypu`:** identical init and schedule, BCE only. **Compare paca against coypu, not indri**, so the
loss is isolated from the extra fine-tuning epochs.

**Code (new):** `src/dualstage/aucm.py` (loss + a/b/α parameters, own param group); `--loss` / `--aucm-margin`
flags in `train_v2_folds.py`. CPU smoke: loss finite, α moves up, grads reach the adapters.

**Cost:** ~12 × 366 s ≈ 1.2 h each.

## 3. Training that is robust to noisy labels: `wallaroo` (ELR), `mala` (GCE), `nailtail` (SAM)

**Why:** our labels are LLM readings of reports, noisy by construction. What we tried so far changed the
**labels**, and lost on the LB:
- noise down-weighting: LB −0.004;
- Dawid–Skene relabel (tsessebe): LB 0.938 vs 0.940.

None of those changed the **training**.

- **`wallaroo`: ELR**, early-learning regularisation (Liu et al., NeurIPS 2020).
  - Keep a per-study, per-label EMA of the model's own predictions t (4407 × 12, β = 0.7).
  - Add `λ·log(1 − (p·t + (1−p)·(1−t)))` per label. This keeps the model near its early, cleaner predictions
    instead of memorising noisy cells late.
  - Set λ so the term is ~15% of BCE at step 50 (the band used for distillation and kipunji).
    **Staged λ = 0.12** (CPU estimate on fold-0 targets, 2026-10-19). The ELR value is negative and offset, so its
    size alone is a poor guide; the gradient is the better one. λ for 15% of BCE: by |value| 0.112 at a step-50 proxy
    (prevalence logits) and 0.057 at indri's converged holdout predictions; by gradient RMS 0.30 at step 50 and 0.125
    converged. ELR is meant to act late, in the memorisation phase, so the converged gradient match was picked.
    Re-read the trainer's step-50 audit line and the `obj_elr_frac_bce` curve.
  - Code: an ELR state buffer indexed by study row, saved in `resume.pt`.
- **`mala`: GCE**, generalised cross-entropy (Zhang & Sabuncu, 2018), q = 0.7.
  - Soft-binary form: `y·(1−s^q)/q + (1−y)·(1−(1−s)^q)/q`. It gives less weight to cells the model strongly
    disagrees with.
  - Risk: underfitting. Fallback is `0.5·BCE + 0.5·GCE`.
- **`nailtail`: SAM**, sharpness-aware minimisation (Foret et al., 2021), ρ = 0.05, applied to the trainable
  params only.
  - Two forward/backward passes per step, so **~2× time (~6.5 h fold 0)**. Check it fits ~31 GB at batch 4;
    otherwise `--grad-ckpt` (numerically the same model).
  - Variant: ASAM (adaptive ρ).
- **Controls:** indri f0 directly; each arm is one flag away from it.
- **Code (new):** `src/dualstage/robust_losses.py` (ELR, GCE), a SAM wrapper around the optimiser step, and flags
  `--elr-lambda/--elr-beta`, `--loss gce --gce-q`, `--sam-rho`.

## 4. Manifold mixup on the query features: `aardvark`

**Why not pixel mixup:** `--mixup-alpha` / `--cutmix-p` are **refused** on the query path (`train_v2_folds.py`
~l.150). Every study carries its own 3D token geometry, and mixing two studies' pixels breaks the anchors.
`v2base-mixup04` (old CLS arm) was started once and never scored.

**Formulation:**
- Mix the per-finding query outputs after cross-attention, before the classifier:
  `h = λ·h_i + (1−λ)·h_j`, `y = λ·y_i + (1−λ)·y_j`.
- λ ~ Beta(0.4, 0.4), j = a permutation within the batch, applied on 50% of batches. Training only.
- Geometry stays intact, because each study's anchors and tokens are untouched.

**Forensics:** check that the eval path is bitwise unchanged with mixup off, and report the train-AUC drop (it is
regularisation, so train should fall).

**Code (new):** a hook in the xview query readout plus a `--query-mixup-alpha` flag.

**Cost:** ~3.3 h fold 0.

## 5. Asymmetric loss (ASL): `genet`

**Idea:** ASL (Ridnik et al., ICCV 2021, https://arxiv.org/abs/2009.14119).
- `L+ = y·(1−s)^γ+·log s`, `L− = (1−y)·s_m^γ−·log(1−s_m)`, with `s_m = max(s − m, 0)`, γ+ = 0, γ− = 4,
  m = 0.05.
- It down-weights easy negatives and discards very-low-score ones.

**Expectation (low):**
- We measured no prevalence problem: Spearman(n_pos, per-label AUC) = −0.04.
- pos_weight (mohua) cost −0.003.
- The m-shift also interacts with small soft negative targets.

**Run it last.** **Code (new):** `--loss asl --asl-gneg --asl-clip`.

## Order and cost (fold 0, one GPU job at a time)

| order | arm | what | est. GPU | code needed |
|---|---|---|---|---|
| 1 | paca + coypu | AUC-M stage-2 fine-tune + BCE fine-tune control | ~2.5 h | aucm.py + `--loss` |
| 2 | aardvark | manifold mixup on query features | ~3.3 h | readout hook |
| 3 | wallaroo | ELR | ~3.3 h | robust_losses.py + state buffer |
| 4 | nailtail | SAM | ~6.5 h | optimiser wrapper |
| 5 | mala | GCE | ~3.3 h | robust_losses.py |
| 6 | genet | ASL | ~3.3 h | robust_losses.py |

- Total ≈ 22 h of fold-0 screens.
- Promotions take priority over these (CLAUDE.md working rules).
- If the deadline is 2026-10-22, only items 1-3 fit before promoting anything.
- Arm names checked free in bash on 2026-10-19 (`models/` dirs and all docs/queues): paca, coypu, aardvark,
  wallaroo, mala, nailtail, genet.

**Expected size, honestly:** each is a loss/regulariser change worth a few thousandths at most locally, about the
LB's resolution. Several could stack: AUC-M fine-tune on top of an ELR- or mixup-trained model.
None of them alone closes the 0.952 → 0.959 gap; `NEXT_STEPS_beyond_0950.md` holds the formulation-level
directions.
