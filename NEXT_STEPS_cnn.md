# CNN encoders under the modern recipe — one frozen axis (the encoder). Plan (2026-09-18)

**Status: SPEC ONLY. Nothing implemented, nothing run.**

## Why this is a live question, and why our existing evidence does not answer it
The project's ORIGINAL baseline was a CNN: `cv5-12sl-60ep` on `efficientnet_b3`, CV 0.8424 → LB 0.894, and DINOv2
beat it by ~0.02. That comparison is **confounded three ways** and cannot be cited as "CNNs are worse here":

| | old CNN baseline | current DINOv2 recipe |
|---|---|---|
| slices | 12 | 24-slice cache, k_eval 6 triplets |
| resolution | baseline's | 336 px |
| readout | pooled CLS-style → linear head | window-MIL (every patch → top-32 → max over series) |
| fine-tune regime | baseline's | last 6/12 blocks @ lr 8e-6 |

Window-MIL alone was worth **+0.019 LB** on DINOv2. A CNN has never been run with it. So the honest statement is:
*we do not know whether the encoder or the readout produced the 0.02.*

**The argument for small models is real.** 4,407 studies is small; DINOv2-base is 86 M parameters against
EfficientNet-B3's 10 M; and our DINOv2 runs sit at train 0.92–0.96 against holdout 0.86–0.87, a large gap that is
consistent with over-parameterisation. CNNs also carry locality and translation-equivariance priors that a ViT has
to learn from data we do not have.

**The argument that decides it, though, is decorrelation.** Per `NEXT_STEPS_exploration.md`: `bharal ⊕ wmil`
gained +0.0101 OOF from two readouts whose residuals still correlate at 0.866. A CNN is the most architecturally
distant peer available, so even at parity it is the best blend candidate on the board. **Acceptance is therefore
two numbers: fold-0 holdout ≥ 0.860, AND residual correlation with `bharal`/`wmil` < 0.80.**

## The blocker to fix first (one implementation task, shared by every arm)
`StudyNetV2._encode` raises for non-ViT encoders: the tapped patch path needs `patch_embed / blocks / norm`
(`"the tapped path needs a timm ViT"`), and window-MIL needs patch tokens shaped `(N, P, d)`.

A CNN's final feature map IS a spatial grid, so the port is clean — `timm.create_model(..., features_only=True)`
then flatten `(C, H, W) → (H·W, C)`. Measured at 336 px:

| encoder | params | stride-16 stage | stride-32 stage |
|---|---|---|---|
| `efficientnet_b3` | 10.1 M | 21×21 = **441 tokens**, 136 ch | 11×11 = 121 tokens, 384 ch |
| `resnet50` | 23.5 M | 21×21, 1024 ch | 11×11, 2048 ch |
| `convnext_tiny` | 27.8 M | 21×21, 384 ch | 10×10, 768 ch |

**Design decision to make explicitly:** DINOv2 gives 24×24 = 576 tokens. The stride-32 map (121) is 4.8× coarser,
which changes what "top-32 windows" means — top-32 of 121 is a quarter of the image, top-32 of 576 is a
seventeenth. **Use the stride-16 stage (441 tokens)** so the pooling statistic stays comparable, and record the
choice as part of the arm. A `--window-topk` proportional to token count is the alternative; do not vary both.

Per-token coordinates (needed if any anchored-query arm is ported later) work identically: each cell has a known
receptive-field centre, so `xview.batch_geometry`'s patch-centre maths applies with the CNN's stride in place of
the ViT patch size.

## Arms — encoder is the ONLY thing that changes
All share: `dualstage_24sl_336px`, k_train 4 / k_eval 6, batch 4, 60 epochs, patience 10, OneCycle, seed 2026,
published v2 labels, frozen report-hash split, window-MIL readout (`--window-head mlp --window-topk 32`), fold 0
first. Control is `wmil-mlp-cv5` fold 0 = **0.8649**.

| arm | encoder | params | why |
|---|---|---|---|
| **`potoroo`** | `efficientnet_b3`, stride-16 tap | 10.1 M | the direct, confound-free rerun of the original baseline encoder under the modern readout. **Run this first** — it alone answers "encoder or readout?" |
| **`kodkod`** | `efficientnet_b0`, stride-16 tap | 5.3 M | capacity floor. If B0 ≈ B3, the task is not capacity-limited and the whole small-model thesis is confirmed cheaply |
| **`oncilla`** | `convnext_tiny`, stride-16 tap | 27.8 M | modern CNN with ViT-style training; the strongest CNN candidate on ImageNet-scale transfer |
| **`jaguarundi`** | `resnet50`, stride-16 tap | 23.5 M | the plain, well-understood control; also the most different from DINOv2 in training recipe, so plausibly the least correlated |

### The hyperparameter caveat that will decide these runs
Our DINOv2 regime — **last 6 of 12 blocks trainable at lr 8e-6** — is meaningless for a CNN and must not be
copied. CNNs want full fine-tuning at 1e-4…1e-3. Project rule: *tune every baseline before comparing against it;
defaults are not a ceiling.* And the measured lesson in memory: **an LR range test under-picks max_lr** (a 400-step
sweep chose 2.3e-4 where 3e-3 actually won), so run 2–3 learning rates directly rather than trusting a sweep.

Budget it: `potoroo` at lr ∈ {3e-4, 1e-3} = 2 fold-0 runs before any cross-encoder comparison is fair. Anything
less and a CNN loss is a statement about our learning rate, not about CNNs.

## Order and budget
1. Implement the CNN patch tap (one task, all arms depend on it) + a CPU shape/identity check.
2. `potoroo` × 2 learning rates. **Decision point**: if the better one reaches ≥ 0.860, continue; if it lands
   ≤ 0.850 with both LRs, the encoder axis is closed and we say so.
3. `kodkod` (capacity floor) and `oncilla` (best CNN candidate), 1 run each at the winning LR.
4. `jaguarundi` only if a CNN clears 0.860 and we want a second decorrelated member.
5. Every arm reports fold-0 holdout, hard/typical, AND residual correlation vs `bharal`/`wmil`
   (`scripts/lq_blend_probe.py` prints it). A CNN that lands at 0.855 but correlates at 0.65 is **more valuable
   than one at 0.865 correlating at 0.90** — say so in the report rather than ranking on the headline.

Names `potoroo`, `kodkod`, `oncilla`, `jaguarundi` checked unused 2026-09-18.

---

## 2026-09-19 — ConvNeXt (multiple variants) + CoAtNet. User request; RUNNING via `outputs/cnn/queue_convnext.sh`

The potoroo trio landed at 0.8511 / 0.8496 / **0.8570** (the third with weight EMA) against the window-MIL
control 0.8649 — above the 0.850 that would close the encoder axis, below the 0.860 that would open it. So the
axis was never resolved, and EfficientNet-B3 is the only encoder it ever tested.

**The paper the user was reaching for is CoAtNet** — Dai et al. 2021, *"CoAtNet: Marrying Convolution and
Attention for All Data Sizes"*. Its thesis is precisely the one at stake here: convolution's inductive bias is
what carries **small** datasets, attention's capacity is what carries large ones, and stacking conv stages under
attention stages gets both. With 4,407 studies we are firmly in the regime its title is about.

### What builds at 336 px, measured not assumed
| encoder | params | @stride-16 | note |
|---|---|---|---|
| `convnext_tiny.fb_in22k_ft_in1k` | 27.8 M | 441 tok, 384 ch | ok |
| `convnextv2_tiny.fcmae_ft_in22k_in1k` | 27.9 M | 441 tok, 384 ch | ok |
| `convnext_nano.in12k_ft_in1k` | 15.0 M | 441 tok, 320 ch | ok |
| `coatnet_rmlp_1_rw_224.sw_in1k` | 40.9 M | 441 tok, 384 ch | **only with `img_size=336`** |
| `coatnet_{0,1,2}_rw_224`, all `maxvit*` | — | — | **RAISE at 336 px** |

The hybrids carry a position bias sized to their pretraining resolution. Only the `rmlp` (relative-MLP) variant
rebuilds it for another size; the rest raise `tensor a (441) must match tensor b (196)`, and MaxViT additionally
demands the stride-32 map be divisible by its window (7), which 336 px is not (336/32 = 10.5). `CnnPatchEncoder`
now passes `img_size` and falls back when the model does not accept it. All five arms emit **441 tokens**, the
same as potoroo and comparable to DINOv2's 576, so "top-32 windows" means the same fraction of the image.

### The arms — encoder is the ONLY thing that changes; all carry weight EMA
| arm | encoder | params | what it isolates |
|---|---|---|---|
| `oncilla-lr3e4` / `oncilla-lr1e4` | ConvNeXt-tiny (22k) | 27.8 M | the headline ConvNeXt number. **Two LRs**: 3e-4 is potoroo's winner, 1e-4 is what ConvNeXt is actually fine-tuned at, and a one-LR loss would be a statement about our LR |
| `margay` | ConvNeXt **V2** tiny | 27.9 M | **pretraining, with architecture held fixed** — same net as oncilla, masked-autoencoder pretraining instead of supervised. The encoder axis has never had this comparison |
| `colocolo` | ConvNeXt-nano | 15.0 M | capacity floor. Matching oncilla at half the size confirms the small-model thesis cheaply |
| `dhole` | **CoAtNet-1 rmlp** | 40.9 M | convolution + attention. Runs LAST and ALONE: measured at ~17.9 GB it OOM'd beside a 12.1 GB lane, so it takes a 20 GB free-memory floor rather than the usual ceiling check |

Weight EMA is on for every arm: +0.0059 on this exact lane, +0.0080 on the anchored arm, one extra eval pass per
epoch, and the trainer keeps whichever of live/EMA scores better. Leaving it off would handicap these arms
against a gain we already know how to collect.

### Acceptance is unchanged and is TWO numbers
Fold-0 holdout **≥ 0.860** AND residual correlation with `bharal`/`wmil` **< 0.80**. The second has never been
measured for any CNN, because it needs five folds and every CNN run so far is fold 0 only. **An arm at 0.855
correlating at 0.65 is worth more than one at 0.865 correlating at 0.90**, and only a five-fold promotion can
tell the two apart. Names `margay`, `colocolo`, `dhole` checked unused 2026-09-19.

### 2026-09-19 15:12 — RENAMES and LR change (queue now `outputs/cnn/queue_convnext2.sh`)
Two names assigned above COLLIDED with earlier work, found only because a tick saw a 60-epoch `margay` curve:
- **`margay` → `tayra`** (ConvNeXt V2 tiny). `models/margay` is a FINISHED lift3d run (0.8078, 2026-09-14).
  `arm()` skips any run with a `scores_folds.json`, so this arm would have been silently skipped and the queue
  log would have printed the lift3d number under the ConvNeXt V2 name.
- **`dhole` → `grison`** (CoAtNet). `dhole` is reserved for an unrun 3D-CNN arm in NEXT_STEPS_3d_lift.md.
Root cause: the name check ran in zsh with an unquoted `--include=*.md`, which errored and reported every name
unused; it also never looked in `models/`. The variable-input names were rechecked in bash and are clear.

**LR changed for the remaining arms, 3e-4 → 1e-4**, on today's evidence: `oncilla-lr3e4` skipped steps and was
~0.025 behind `oncilla-lr1e4` at epoch 14. Order now: `tayra` → `colocolo` → `grison` (alone, 20 GB floor).
`queue_convnext.sh`'s bash loop was stopped (its `oncilla-lr1e4` child left running); `queue_convnext2.sh`
waits for that child, registers it, then continues.

---

## 2026-09-19 22:50 — LANE CLOSED. Final standing and next steps

All fold 0, window-MIL readout, weight EMA 0.999, seed 2026, published v2 labels. Control `wmil-mlp-cv5` f0 = 0.8649.

| arm | encoder | params | lr_enc | fold 0 | hard | best ep |
|---|---|---|---|---|---|---|
| **`tayra`** | ConvNeXt V2 tiny (FCMAE, 22k) | 28 M | 1e-4 | **0.8644** | 0.7130 | 31 |
| **`grison`** | CoAtNet-1 rmlp, img_size 336 | 41 M | 1e-4 | **0.8617** | **0.7211** | 34 |
| `oncilla-lr1e4` | ConvNeXt V1 tiny (22k) | 28 M | 1e-4 | 0.8599 | 0.7191 | 21 |
| `potoroo-lr3e4-ema` | EfficientNet-B3 | 10 M | 3e-4 | 0.8570 | 0.7082 | 28 |
| `oncilla-lr3e4` | ConvNeXt V1 tiny | 28 M | 3e-4 | 0.8510 | 0.7107 | 35 |
| `colocolo` | ConvNeXt-nano (12k) | 15 M | 1e-4 | 0.8400 | 0.6696 | 34 |
| `potoroo-lr3e4` / `-lr1e3` | EfficientNet-B3, no EMA | 10 M | 3e-4 / 1e-3 | 0.8511 / 0.8496 | – | 25 / 41 |

**What the lane established**
1. **A 28 M CNN reaches parity with 86 M DINOv2-B** on the same readout (tayra −0.0005). First evidence for the
   small-model argument.
2. **Learning rate dominated the first ConvNeXt result:** 3e-4 → 1e-4 was +0.0089 on identical weights.
3. **Pretraining matters with architecture fixed:** ConvNeXt V2 (masked-autoencoder) +0.0045 over V1 (supervised).
4. **Capacity matters going DOWN:** nano −0.0199 vs V1 tiny. The small-model thesis holds at ~28 M, not at 15 M.
5. **Weight EMA helps every CNN** (+0.006 to +0.015 at the best epoch).
6. Two arms clear acceptance number 1 (≥ 0.860). **Number 2 (residual corr < 0.80) is unmeasured for every CNN.**

**Next steps, in order**
1. **Promote `tayra` to 5 folds** (~12 GPU-h, ~14 GB, can share the card). Then `lq_blend_probe.py` against
   `bharal-cls-ema-cv5` and `wmil-mlp-cv5`: the correlation number decides whether a CNN earns a blend slot.
2. If correlation < 0.80: 3-way blend probe (bharal-EMA ⊕ wmil ⊕ tayra), package, verify, submit.
3. `grison` 5 folds only if tayra's correlation is promising — it has the best hard cohort, but costs ~28 GB and
   runs alone.
4. Untried levers for the CNNs: regularisation / augmentation (every arm overfit past its best epoch), and the
   anchored-query readout on a CNN tap (the geometry maths already supports a CNN stride).
5. Not worth pursuing on this evidence: smaller than ~28 M, and lr ≥ 3e-4 for ConvNeXt.
