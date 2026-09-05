# NEXT_STEPS — dual-stage EfficientNet-B3, 6 modality stems

**Status: BUILT in `src/dualstage/`, PROVEN TRAINED at component scale. NO 5-FOLD RUN YET.**
Designed in a grilling session on 2026-08-15; bench results in §6b. Diagram version:
`docs/dualstage_architecture.html` (served at
<http://localhost:8871/docs/dualstage_architecture.html>).

Pick this up by reading §1 (the spec), §6b (what the bench measured) and §7 (what to build next).
Everything in §1–§5 is a *decision already made with the user* — do not re-open it without telling
them.

---

## 0. What this is, in one paragraph

A second architecture family for the 12-label knee-MRI task, to sit beside (not necessarily
replace) `cv5-12sl-60ep` at **CV 0.8424 ± 0.0093**. It keeps the baseline's 6-slot bag-of-series
formulation but swaps the frozen DINOv2-small ViT trunk for a **fully-finetuned ImageNet
EfficientNet-B3**, gives each of the 6 modality slots **its own stem**, and adds a **second training
stage** that inserts masked self-attention over the 6 slot tokens and replaces the single head with
**6 per-modality heads plus a learned combiner**.

The strategic bet is decorrelation as much as accuracy: a CNN trunk against a ViT trunk should
produce a genuinely different error structure, and ensembling is measured at **~+0.0085** in this
repo (rank-mean of ours + theirs = 0.8496 at Spearman 0.922).

---

## 1. The architecture spec

### 1.1 Slots — unchanged from the baseline

`SLOTS_RECOVERED` (`src/rsna_baseline/config.py:126`), plane × fluid-sensitive × fat-sat, recovered
from DICOM headers (`data/headers.py:190-217`), one series per slot (`data/slots.py:19-45`,
tie-break = most slices). Availability over the 4407 train studies:

| idx | slot | present in |
|----|------|-----------|
| 0 | `SAG_FLUID_FS` | 94% |
| 1 | `COR_FLUID_FS` | 96% |
| 2 | `AX_FLUID_FS` | 100% |
| 3 | `SAG_FLUID_NOFS` | 94% |
| 4 | `COR_T1` | 77% |
| 5 | `SAG_T1` | **19%** |

Median 5.5 of 6 present. **Absent slots are masked, never substituted.** Slot 5's scarcity is the
reason for the learned combiner mask and for slot dropout (§1.7).

### 1.2 Input tensor

`(B, 6, 12, 336, 336)` uint8. 12 slices per slot, taken as
`np.linspace(0.20*(n-1), 0.80*(n-1), 12)` over the geometrically-ordered slice axis — the baseline's
`SLICE_BAND` rule (`data/dicom_read.py:167-171`), **not** middle-k.

> **Why not consecutive-middle** (the user's first instinct, argued down): on sagittal series the
> middle slices are the intercondylar notch. Medial meniscus, lateral meniscus, medial OA and
> lateral OA are by definition off-midline — 4 of the 12 targets. A tight consecutive middle window
> structurally cannot see them. Laterality is already normalised to a left-knee convention
> (`data/laterality.py:14-18`) so a spread is directionally meaningful.

At train time the 12 are drawn with jitter from a 24-slice cache (§1.8).

### 1.3 Six unshared stems

```python
stem_k = Conv2d(12, 40, kernel_size=3, stride=2, padding=1, bias=False) + Norm + SiLU   # k = 0..5
```

Dispatched by slot id. **Init from the pretrained `conv_stem`**: take B3's `(40, 3, 3, 3)` weight,
tile along the input axis to `(40, 12, 3, 3)`, multiply by `3/12`. The rescale is mandatory — it
preserves expected activation magnitude so `bn1`'s pretrained running stats are still valid at step
0. All six start identical and diverge during training.

6 × 3.2k ≈ **19k params**.

> ConvNeXt-as-stem was rejected: its stem is a 4×4/stride-4 patchify emitting 96ch at H/4, which
> does not meet B3's 40ch/H2 interface; it would cost ~6×28M params and put two pretraining lineages
> together at an untrained junction.

### 1.4 Shared trunk — 100% pretrained, untouched

`efficientnet_b3.blocks[0..6] → conv_head → BN → SiLU → GAP` (40→24→32→48→96→136→232→384→1536).
**10.7M params.** Weight-shared across all slots, run once on a batch-folded tensor.

### 1.5 Ragged gather/scatter (this replaces naive `reshape(B*6, ...)`)

Absent slots must **never enter the trunk** — B3 is BatchNorm-heavy and all-zero samples would shift
every BN batch mean/var, corrupt the pretrained running stats, and burn ~20% of trunk FLOPs on
tensors whose output is discarded.

```python
present = mask.bool()                       # (B, 6)
idx     = present.nonzero(as_tuple=False)   # (N, 2) -> (study, slot)
x       = imgs[idx[:, 0], idx[:, 1]]        # (N, 12, 336, 336), N ~ 5.5*B
f       = trunk(dispatch_stems(x, idx[:, 1]))          # (N, 1536)

tok = f.new_zeros(B, 6, 1536)         # an absent slot's token is plain zeros
tok[idx[:, 0], idx[:, 1]] = f         # scatter back -> (B, 6, 1536)
```

**Verified on the bench**: 19 of 24 naive slot-images entered the trunk = exactly the present pairs,
**0 all-zero samples**, **20.8% of trunk FLOPs saved**.

> A learned per-slot `absent_emb` was built here first and **deleted 2026-08-15**. It measured
> exactly zero gradient in both stages — the masked mean weights absent slots by 0, the attention
> masks them as keys, absent query outputs are zeroed, and the combiner masks them again, so it
> could never influence any output. Gate #0 separately found the slot-presence pattern explains
> ~none of the production model's residual (R² 0.00121 vs 0.00354 shuffled), i.e. the information
> is already inside the model via the masked softmax. Presence is **not harmful, just not
> additive**. See §6c and EXPERIMENTS.md.

Consequence to remember: **BN batch size varies step to step** (~30–48 at B=8). Since the gather
contract means BN never sees a blank, this is now the *only* remaining motivation for the GN arm,
which is why §4 demotes it to a late conditional.

### 1.6 Projection — must be purely linear

```python
proj = nn.Linear(1536, 256)     # NO activation, NO LayerNorm after it
```

**This is load-bearing, not stylistic.** Masked-mean and a linear map commute, so
`masked_mean → proj → Linear(256,12)` is algebraically identical to
`proj → per-slot Linear(256,12) → uniform masked mean of the 6 logit vectors`. That identity is the
entire mechanism behind the stage-2 exact warm start (§3). Inserting an activation or LN between
them destroys it. LayerNorm belongs **inside the attention branch only**, which is zero-gated at
init.

### 1.7 Augmentation

Reused verbatim from `src/rsna_baseline/train/augment.py:83-129` (GPU, per slot-image, applied
identically across all 12 channels): rotation ±8°, zoom-in-only 1.0–1.08, shift ±5% via
`affine_grid`/`grid_sample` with `padding_mode="border"`, intensity scale ±10%. **No flips** — a
flip would undo the laterality normalisation.

Two additions:

- **Slice jitter** — feed 12 of the cached 24 with a random offset/stride each step.
- **Slot dropout `p=0.2`** per *present* slot, resampling any row that would end up empty. Off at
  eval (true mask only). The repo ships `AUG_SLOT_DROP_P = 0.0`; with a learned softmax combiner
  that default is no longer neutral — slot 5 (19% present) would have a chronically undertrained
  head and weight, and the `key_padding_mask` path would only ever be exercised by incidental
  missingness. It also attenuates the protocol signal (§6c), which we are content with.

### 1.8 Cache — deliberately asymmetric

| | shape | size | notes |
|---|---|---|---|
| **Train** (this box, 182 GB RAM / 133 free, 1.6 TB disk) | `(4407, 6, 24, 336, 336)` u8 | **71.6 GB** | on-disk `np.memmap`, page-cache backed, shared across concurrent fold processes |
| **Inference** (Kaggle GPU session, **~29 GB host RAM**) | `(≈1300, 6, 12, 336, 336)` u8 | **10.1 GiB** | fixed central 12, one window — byte-identical to the profile that already ships |

**Verified Kaggle limits:** notebook host RAM was raised 16 GB → 30 GB per session; the T4 offering
is documented as ~29 GB usable. The "32 GB" figure floating around is **VRAM for T4×2** (2 × 16 GB),
not host RAM. `/kaggle/working` 20 GB, `/kaggle/temp` ~57 GB.

**Why inference cannot use 24:** `src/rsna_baseline/inference/package.py:140` calls the *same*
`build_cache` as training over the entire test mount at once — `data/cache.py:30-34` allocates
`np.zeros((n_study, 6, CACHE_SLICES, 336, 336), uint8)` in one shot. **There is no streaming and no
memory chunking** (the only chunking, `CHUNK=512`, is over decode work items writing into the
already-resident array). 24 slices → ~20.2 GiB + ~1 GB decode transient + torch/CUDA ≈ 24 of 29 GB.
Failure mode is a dead submission.

> **Latent risk found while checking this, worth fixing separately:** `env.py:82-91` computes an
> affordable slice count from `/proc/meminfo`, but `package.py:229-232` (`adopt_config_globals`)
> overwrites `CACHE_SLICES` straight from the manifest *after* it runs. So the currently-shipping 12
> slices go out with **no memory gate at all** — and `env.py:78-81` itself names this as "the one
> allocation big enough that overshooting it kills the run outright". Not in scope for this work,
> but log it.

---

## 2. Stage 1

```
(B,6,12,336,336)
  → gather present pairs                       (N,12,336,336)
  → stem_k (6 unshared, dispatched by slot id)  (N,40,168,168)
  → shared B3 blocks[0..6] → conv_head → GAP    (N,1536)
  → scatter (absent slots stay zero)            (B,6,1536)
  → proj Linear(1536→256)                       (B,6,256)
  → masked mean over slots                      (B,256)
  → Linear(256→12)                              (B,12)
```

- **Loss**: weighted BCE-with-logits, reusing the baseline's study weighting
  (`pipeline.py:95-108`): fully-annotated gold studies `W = 3.0`; report-derived weak labels
  `W = 0.25 + 0.75·conf` per target.
- **60 epochs**, OneCycle (`pct_start=0.15`), AdamW, `weight_decay=0.02`, AMP.
- **Validate macro-AUC every epoch, ship the val-optimal `best.pt`.** Report best-epoch, best-val,
  last-val and curve shape.
- Stage 1 at 60 epochs is deliberately **apples-to-apples with `cv5-12sl-60ep` (0.8424)** — same
  labels, same folds, same seed, same horizon. It answers "does a CNN + 6-stem trunk beat the
  DINOv2 trunk" *before* any stage-2 machinery is involved.

---

## 3. Stage 2

Inherits stems + trunk + `proj` from stage 1's val-optimal checkpoint.

```
tok (B,6,256), present (B,6)
  ├─ [ARM "PRE"]  probe_k = Linear(256→12) on tok_k      # train-only, dropped at inference
  │
  h = tok + g · MHSA(LN(tok), key_padding_mask=~present)  # MHSA(d=256, 4 heads), NO FFN
  skip_k = LN(GAP(stem_k output))                         # 40-d raw acquisition statistics
  z_k = head_k([h_k ; skip_k])                            # Linear(296→12), 6 unshared
  │
  ├─ [ARM "POST"] α · masked BCE(z_k, y)
  │
  w   = softmax_over_slots(W_combine)                     # (12,6), 72 params
  wm  = w.T * present                                     # (B,6,12)
  final = (z * wm).sum(1) / wm.sum(1)
```

**Parameter budget for the whole stage-2 addition: ~0.68M** (proj 393k + MHSA 262k + heads 6×3.6k +
combiner 72), i.e. ~6% of the trunk. Full-width MHSA at d=1536 was rejected at **9.4M params** —
roughly the entire trunk again, for a 6-token sequence on 4407 studies.

### 3.1 Exact-equivalence warm start — the point of having two stages

```python
head_k.weight[:, :256] = stage1_head.weight    # all k, identical
head_k.weight[:, 256:] = 0                     # stem-skip columns off
head_k.bias            = stage1_head.bias
W_combine.zero_()                              # softmax -> uniform
attn_gate.zero_()                              # attention contributes nothing

assert forward_stage2(x) == forward_stage1(x)  # ASSERT THIS IN CODE
```

Stage 2 therefore **starts at exactly stage 1's val AUC** — assert epoch-0 val equals stage-1 best
val. Every point of stage-2 gain is attributable to the attention, the per-modality heads and the
stem skip, and nothing else.

`SLOT_PRIOR_TABLE` (`config.py:161-168`) is **deliberately not seeded** into `W_combine` — a
prior-weighted init is not uniform and breaks the exactness, making a stage-2 regression ambiguous
between "the modules are bad" and "the prior is wrong". Instead the prior is *learned*, and
comparing the learned `w` against `SLOT_PRIOR_TABLE` afterwards is a free sanity check on both
(that table currently ships at strength 0.55 for imported members and has never been tested).

### 3.2 Optimisation

- **Full finetune**, discriminative LR: **trunk 1e-5 / stems 1e-4 / new modules 1e-3.** No freezing
  — the exact-equivalence init already guarantees a safe start.
- **40 epochs** (100 total per fold). Same val-every-epoch, val-optimal-checkpoint law.

---

## 4. Experiment plan — staged, with the attention as a first-class arm

Revised 2026-08-15 after the §6b bench. Two changes from the original blind 2×2:

- **The axes changed.** The original factorial was norm (BN/GN) × supervision (PRE/POST). GN's
  main justification — all-zero absent slots polluting BatchNorm — **was designed away** by the
  gather/scatter contract, which the probe confirmed sends **0 blank samples** into the trunk.
  What remains is only BN's varying ragged batch size (~30–48), which is mild. So GN is demoted
  to a late conditional arm, and **attention takes its place as a first-class axis**.
- **Staged, not blind.** One run gates everything downstream, so it runs alone first.

**The attention stays in the plan.** §6b could not answer whether it helps: a memorisation bench
saturates at train AUC 1.0, where a cross-slot term has no residual left to reduce, and attention's
hypothesised value — variance reduction by pooling evidence across modality slots — is a
*generalisation* effect that is unobservable in-sample. Held-out macro AUC over 5 folds is the only
experiment that can settle it, and it is paired (same stage-1 checkpoint per fold), so the delta
sits well below the 0.002 unpaired seed-noise floor.

### Phases

| # | run(s) | 5-fold runs | est. | the decision it gates |
|---|---|---:|---:|---|
| 1 | `stage1-BN`, 60 ep | 1 | 3–5 h | **Does the CNN + 6-stem trunk beat 0.8424 at all?** Everything below is conditional on this |
| 2 | `stage2-BN` — attention {**off**, **concat**} × supervision {POST, PRE} | 4 | 12–20 h | Does the head stack help, does the attention help, which supervision |
| 3 | `stage1-GN` + `stage2-GN` at phase-2's winner | 2 | 6–10 h | Only if phases 1–2 are competitive |

**Total 7 five-fold runs, ~21–35 GPU-h** — comparable to the original 6, but with kill points.

```
stage1-BN ──┬── stage2-BN-OFF-POST      attn off,    α=0.2, β=0
            ├── stage2-BN-OFF-PRE       attn off,    α=0,   β=0.1
            ├── stage2-BN-CAT-POST      attn concat, α=0.2, β=0
            └── stage2-BN-CAT-PRE       attn concat, α=0,   β=0.1
stage1-GN ──└── stage2-GN-<winner>      conditional on phase 2
```

- **OFF** = `gate` pinned at 0; the six per-modality heads, stem skip and learned combiner with no
  cross-slot mixing. Measured to beat plain stage-1 on the bench (0.99 at epoch 4 vs 6).
- **CAT** = `ctx_mode="concat"`, `exclude_self=True`: `head_k([tok_k ; ctx_k ; skip_k])` with
  `ctx_k` attending over the *other* slots only. Chosen because it **can only degenerate to OFF** —
  it never overwrites `tok_k`, so its worst case costs 0.0020 rather than `add`'s 0.0094.
- **POST** = deep supervision on the contextualized heads (`z_k`), α=0.2.
  **PRE** = train-only probes on the uncontextualized tokens (`tok_k`), β=0.1.
- **GN** = GroupNorm swap through stems + trunk (discards pretrained BN running stats).

### Dropped, with the measurement that dropped them

| dropped | why | kept in code? |
|---|---|---|
| `ctx_mode="add"` (the original residual form) | 16 vs 7 epochs to 0.999 when forced; overwrites `tok_k` | yes, behind a flag |
| `token_norm=True` | raises slot-token cosine 0.6750 → 0.7871, stripping per-slot magnitude; worse on every measure | yes, behind a flag |
| learned scalar / per-channel gate as an *arm* | optimiser parks it at ~0 twice independently; arms now pin the gate so the question cannot be dodged | yes, `gate_trainable` |
| GN as a co-equal axis | its BN-pollution justification was removed by gather/scatter | yes, `norm="gn"` |

Both dropped variants stay behind flags so the negative results remain auditable later.

### Fixes that are defaults, not arms

- **Weight decay excluded** from gates, norm gains/biases, `w_combine` (already in `param_groups`).
- **BN recalibration before stage-1 training**: a few hundred no-grad forward batches in train mode
  to re-estimate running statistics. The ×3/k stem inflation leaves `bn1` at **0.707×** the
  pretrained activation scale (vs 2.829× with no rescale), so the pretrained stats start ~30% low.

**Statistics:** within a stage-1 checkpoint every phase-2 comparison is **paired** — attention
on/off and PRE/POST share the same per-fold base — so those deltas sit well below the 0.002
unpaired seed-noise floor. **BN vs GN is unpaired**; a gap within ~2× the noise floor is
*inconclusive, not decided*.

**Cost basis:** the DINOv2 baseline's full 5-fold × 60-epoch run took `wall_time_s: 7664` (**2.13 h**,
`models/cv5-12sl-60ep/config.json`). B3@336 forward (~2.3 GFLOPs) is *cheaper* than DINOv2-small@336
(~6 GFLOPs); we pay more for full backward instead of last-6-blocks-only. **~3–5 h per 5-fold run.**

---

## 5. Protocol (locked, per project CLAUDE.md)

- **All 5 folds, every run.** `cache/folds_k5_reporthash.csv` (report-text md5 % 5). A single-fold
  number is not a result.
- **Labels: `report_labels_v2` (LLM) for 4406/4407, lexicon for 1** — identical to `cv5-12sl-60ep`,
  which is what makes the comparison to 0.8424 valid.
- **Seed 2026**, single seed (matching the baseline).
- **OOF pooling: rank-normalise per fold before pooling** (0.8421 vs 0.8378 raw — fold models have
  different score scales and AUC reads order).
- Report **overall / hard / typical** every time. Hard cohort is frozen at
  `cache/hard_cohort_ids.json` (441 studies).
- **Train metric alongside held-out**, every run including dev probes.
- Per-run artifacts under `models/<run>/`: `config.json`, `scores.json`, `preds_val.csv`,
  `preds_train.csv`, `report.html`. Register in the eval explorer and **state the run ID and URL in
  chat**.
- Then: `LEADERBOARD.md` row → `EXPERIMENTS.md` entry (including negatives).

---

## 6. Code layout

`src/rsna_baseline/` stays **UNTOUCHED**. Its reproduction is proven end to end (all 20 member
fingerprints match; `member-44128e3ff3-repro` reproduces a shipped member's holdout to −0.0014
against a ~0.002 noise floor) and that proof is an asset. Import from it read-only:
`data/dicom_read.py`, `data/headers.py`, `data/laterality.py`, `data/slots.py`, `train/metrics.py`.

```
src/dualstage/                       NEW
  config.py            slots, k=12/24, band, lr groups, arm flags (norm ∈ {bn,gn}, α, β)
  cache_memmap.py      24-slice on-disk memmap builder (calls baseline decode)
  stems.py             6 unshared stems + inflated-pretrained init
  model.py             gather → stems → shared B3 → scatter → proj
  attention.py         masked MHSA + zero-init gate + stem-skip concat + heads + combiner
  augment.py           slice jitter + slot dropout (wraps baseline GPU affine)
  train_stage1.py
  train_stage2.py

scripts/train_dualstage_folds.py     all 5 folds, per-fold + OOF, registers the run
```

Also: import `src/thread_guard.py` first in every entry script; register
`scripts/train_dualstage_folds.py` with `monitor.py`.

---

## 6b. MEASURED — component-overfit test, 2026-08-15

**Status: the architecture is BUILT and PROVEN TRAINED at component scale.** This was a
plumbing test on 24 studies, never a verdict on whether the idea helps.

Run it with:
```
RSNA_KNEE_MAX_THREADS=8 RSNA_ORDER_CACHE=cache/slice_order.json \
  uv run python scripts/overfit_dualstage.py --studies 24 --epochs 40 --arm post
RSNA_KNEE_MAX_THREADS=8 RSNA_ORDER_CACHE=cache/slice_order.json \
  uv run python scripts/probe_gate_init.py --studies 24 --epochs1 12 --epochs2 20
```

### What passed

| check | result |
|---|---|
| Model builds | 11.13M params (trunk 10.70M + stems 26.4k + head/proj) |
| Shapes | `(4,6,12,336,336)` u8 → tokens `(4,6,256)` → skip `(4,6,40)` → logits `(4,12)` |
| Gather contract | 19 of 24 naive slot-images entered the trunk = exactly the present pairs; **0 all-zero samples**; **20.8% of trunk FLOPs saved** |
| Gradient into shared trunk | `blocks[0]` 2.27e-02, `blocks[6]` 6.51e-02, `conv_head` 4.57e-02 — the shared trunk is genuinely trained through 6 stems |
| Gradient into unshared stems | `stems[0]` 5.56e-02, `stems[5]` 2.87e-02 — per-slot stems diverge |
| **Stage-1 overfit** | loss 0.8688 → 0.3211, **train macro-AUC 0.6822 → 1.0000** (hit 1.0 by epoch 25) |
| **Stage-2 exact equivalence** | `max abs(stage2 - stage1) = 9.54e-07`, epoch-0 train AUC 1.0000 = stage-1 final. **The warm start works.** |
| Stage-2 overfit | train AUC 1.0000; `w_combine` std 0 → 0.0494, i.e. the combiner learns non-uniform slot weighting |

Label source resolved to **`report_labels_v2.csv`, 4406/4407 studies** — the same set
`cv5-12sl-60ep` used, so comparability holds.

### Measured numbers worth keeping

- **Decode cost**: 24 studies × 24 slices × 4.46 slots = **6 s**. Extrapolated to 4407
  studies at the corpus-average 5.5 slots → **~22 min for the full 24-slice memmap
  build**. This closes the "wall-clock unestimated" gap flagged in §8.
- **Stem inflation, CHECK 1**: stem-output std relative to the pretrained 3-channel stem
  is **0.707 with the ×3/k rescale, 2.829 without**. Theory brackets it — perfectly
  correlated input channels give 1.0, independent ones 0.5; adjacent MR slices are
  partially correlated. So the rescale converts a 2.8× overshoot into a 0.71×
  undershoot. Not fatal (each slot has its own BN, which adapts), but the pretrained
  `bn1` running stats start ~30% low. **Open option**: recalibrate BN with a few
  no-grad forward passes before training, or fold the empirical 1/0.707 into the scale.
- `EPOCHS`/LR note: the overfit test uses **10–30× production LRs** (trunk 1e-4 / stems
  1e-3 / new 3e-3). At production LRs a memorisation test would not move the trunk.
- Stage-2 loss is **not comparable to stage-1 loss** — the aux term makes it a different
  objective (0.3211 → 0.4178 at the handover is the aux term appearing, not a
  regression). Compare AUC, not loss, across the stage boundary.
- Loss floors around 0.32 rather than 0: `report_labels_v2` targets are **soft**, so BCE
  has an entropy floor. Train AUC → 1.0 is the overfit signal, not loss → 0.

### Two findings that change the design

**1. `absent_emb` received exactly zero gradient — RESOLVED, deleted.** Measured 0.000e+00
in both stages; the parameter was unreachable behind the masking. Full reasoning and the
Gate #0 evidence in **§6c**. Deletion verified numerically inert (exact-equivalence unchanged
at 7.45e-09).

**2. The zero-init gate causes a one-step delay, NOT a deadlock.** `dL/dW_attn` is exactly
`0.000e+00` at step 0 (the branch is multiplied by zero), but AdamW moves `g` off zero on
that first step and the attention receives gradient from step 1 onward. Measured with
`scripts/probe_gate_init.py` from one shared stage-1 checkpoint (train AUC 0.9941, leaving
headroom):

| `gate_init` | \|stage2−stage1\| | AUC@init | \|g_attn\|@step0 | AUC final | gate final |
|---|---|---|---|---|---|
| **0.000** | 9.54e-07 | 0.9941 | **0.000e+00** | 1.0000 | +0.0031 |
| 0.010 | 6.04e-03 | 0.9941 | 1.481e-03 | 1.0000 | +0.0004 |
| 0.100 | 6.16e-02 | 0.9946 | 1.540e-02 | 1.0000 | +0.0139 |

All three reach AUC 1.0 and all three settle with the gate near zero — from 0.1 it
*decays* (0.091 → 0.076 → 0.065 → 0.047 → 0.010). **Keep `gate_init = 0.0`**: it costs one
step of attention gradient and buys exact equivalence. Caveat: on 24 memorised studies
there is no signal left for the attention to capture, so this says the gate is trainable
and readable — it says nothing about whether the attention helps.

### 🔴 The stage-2 attention does not earn its place on any bench evidence yet

Run `scripts/probe_attention_headroom.py` and `scripts/probe_attention_fix.py`. Both work from a
**deliberately underfit** stage-1 checkpoint (64 studies, train AUC 0.7528, headroom 0.247),
because the first overfit test ran stage 2 from an AUC-1.0000 checkpoint where every gradient is
near zero and a dead gate says nothing.

**The 6 heads + stem skip + learned combiner DO help.** With the attention pinned off they beat
plain stage-1 continued: 0.99 at epoch **4 vs 6**, 1.0 at **9 vs 11**.

**The attention does not.** Given a free gate the optimiser parks it at ~0 — twice,
independently (scalar → +0.0088; per-channel LayerScale started at 1e-2 and *decayed through
zero* to −0.0004). Forced on at g=1 it costs **16 epochs to reach 0.999 versus 7**, never
stabilises, and its own gradient norm decays 0.707 → 0.0385 as it switches itself off through its
projection weights while the trunk decorrelates the slot tokens (cosine 0.6419 → 0.4190).

**"Nothing to mix" is ruled out**: slot-token pairwise cosine is 0.6419 (range −0.899…0.979).
The six modality tokens are genuinely distinct.

**Two reformulations were built and measured; neither rescued it.** Both are flags on
`DualStageNet` / `promote_to_stage2`, and the exact-equivalence warm start survives all four
combinations (verified 7.45e-09 … 1.79e-07, no NaN even for a study with one present slot):

| arm (gate pinned) | ep→0.999 | loss last-5 (±sd) | ctx/tok | slot cosine |
|---|---|---|---|---|
| plain / off | **7** | **0.3181** ±0.0015 | 0.000 | 0.6750 |
| plain / `ctx_mode="add"` | 7 | 0.3275 ±0.0019 | 0.471 | 0.6171 |
| plain / `ctx_mode="concat"`, `exclude_self` | 8 | 0.3201 ±0.0012 | **1.128** | 0.5172 |
| `token_norm` / off | 10 | 0.3247 ±0.0023 | 0.000 | 0.7871 |
| `token_norm` / add | 9 | 0.3316 ±0.0026 | 0.465 | 0.7547 |
| `token_norm` / concat | 8 | 0.3215 ±0.0008 | 0.446 | 0.9053 |

- **`concat` fixed the damage, bought no gain.** `head_k([tok_k ; ctx_k ; skip_k])` with `ctx_k`
  from the other slots only never overwrites `tok_k`, so its worst case is degenerating to `off`
  (cost 0.0020) rather than `add`'s damage (0.0094). At **ctx/tok = 1.128** the head receives a
  context signal larger than its own token and still declines it — **not a scale or plumbing
  problem**.
- **`token_norm` is harmful.** LayerNorm on the token stream raises slot-token cosine
  0.6750 → 0.7871, stripping per-slot *magnitude* the heads were using. The 15×-scale-mismatch
  measurement was right; normalising the stream was the wrong remedy.
- **Weight decay no longer touches gates.** `param_groups` now excludes gates, norm gains/biases,
  and `w_combine` from decay — decaying a gate is a systematic pull toward "switch
  this branch off", which corrupts the very measurement the gate exists to report.

**NOT A VERDICT — do not treat this as a kill.** A 64-study memorisation bench measures
optimisation and capacity, not generalisation. Cross-slot attention is a *generalisation*
mechanism (pooling evidence across modalities for robustness), so an overfit bench is precisely
where it is least able to show value: a model that can memorise never needs to cross-reference
modalities. The falsifier is a real 5-fold run.

**Resolved 2026-08-15 (user): the attention STAYS in the plan as a first-class arm.** §4 now
runs attention {off, `concat`+`exclude_self`} × supervision {POST, PRE} as an explicit 2×2 on
held-out folds — the only experiment that can settle it. `add` and `token_norm` are dropped
(kept behind flags), and GN is demoted because gather/scatter removed its justification.

---

## 6c. Missing-modality signal — Gate #0, and why `absent_emb` went

**The slot-presence pattern does predict the labels on its own.** 5-fold OOF logistic regression
on the 6 presence flags + counts: macro AUC **0.5524** vs **0.4841** shuffled. Strongest are
ACL 0.6259 and Synovitis 0.6256, then Effusion 0.5842, MCL 0.5671, Contusion 0.5645,
Baker's 0.5628. Only **12 of 64** possible presence patterns occur, and it is the *pattern* not
the count that carries it (0.5307 from the 6 flags vs 0.5051 from the count). Mechanism is
clinical: the radiologist chooses the protocol, so a suspected ACL tear gets extra sequences.

**But Gate #0 fails cleanly.** Regressing the 0.8424 model's OOF residual `y − p` on presence:
mean R² **0.00121** against a shuffled control of **0.00354** — the real signal explains *less*
than the control, and 7 of 12 targets are negative. Per-study error is flat in slot count
(4 slots 0.3138, 5 slots 0.3257, 6 slots 0.3227). The information is already inside the model,
because `slot_head.py:50` already conditions on presence through its masked softmax
(`att.masked_fill(mask < 0.5, -1e4).softmax(-1)`).

So `absent_emb` was a second, explicit route to information the architecture already consumes —
hence deleted. **Presence is not harmful here; it is simply not additive.**

Not testable locally: whether the protocol correlation is inflated by report-derived labels (the
report and the protocol come from the same clinical encounter) relative to the LB's independent
radiologist annotations. Only ~58 gold-annotated studies exist, far too few. It stays a
**hypothesis, not a finding**. Slot dropout `p=0.2` attenuates it either way, which we are
content with — but the setting is justified by rare-slot starvation on its own.

**Synovitis is the one exception, filed neutrally:** residual R² 0.0111 vs 0.0010 shuffled, the
only target above its control, plausibly because synovitis is read off fluid-sensitive fat-sat
sequences. One of twelve comparisons, worth <0.001 macro even if fully exploited. Recorded in
case Synovitis later shows up weak in the per-label breakdown; not a lead.

### Environment notes

- Added **`timm==1.0.28`** (pulled `torchvision`, `pillow`). `timm`'s
  `efficientnet_b3` confirmed to match the design exactly: `conv_stem` Conv2d(3, 40, 3,
  stride 2), 7 blocks, `conv_head` 384 → 1536.
- **Export `RSNA_ORDER_CACHE=cache/slice_order.json`** for every run. It is read from that
  env var (`rsna_baseline/config.py:183`) and defaults to `None`, so without it the 50 MB
  geometric slice ordering is silently recomputed.
- `rsna_baseline.config.ROOT` is `None` at import; `dualstage.data.ensure_root()` resolves
  it the way `pipeline.init()` does.

---

## 7. Build order

1. `cache_memmap.py` — 24-slice memmap. **CPU lane, and it gates everything.** Wall-clock for a full
   re-decode of the 247 GB dataset is **not yet estimated** — measure on ~50 studies first and
   extrapolate before committing. Can overlap with GPU work.
2. `stems.py` + `model.py` + the ragged gather/scatter. Smoke test: shapes, one forward, one
   backward, and **verify no all-zero sample reaches the trunk**.
3. `train_stage1.py`, single fold, short horizon — plumbing test only, **not a verdict**.
4. Full stage-1 BN, 5 folds, 60 epochs → compare to 0.8424.
5. `attention.py` + `train_stage2.py`. **First test is the equivalence assert**, before any training.
6. Stage-2 BN-POST and BN-PRE, 5 folds each.
7. Stage-1 GN, then GN-POST and GN-PRE.

Per the project's NN rule: the first run of each substantive change is a **plumbing test, never a
verdict** — run the `nn-forensics` checks (loss-scale audit, gradient flow into the *shared* trunk,
weight sweep, collapse/input-shuffle probes, batching effects, eval-path verification) and say which
check cleared it before drawing any negative conclusion.

---

## 8. Known weak joints — raise these when the design is grilled again

1. **"Per-modality heads" overstates what the architecture does.** `head_k` reads a *post-attention*
   token that has already absorbed the other five slots, so it is per-modality by input *routing*,
   not by information content. The PRE arm exists because of this, but even there the probes are
   diagnostics, not the deployed heads. Genuinely modality-honest heads would require attention
   *after* the heads — a different design worth costing out.
2. **The 24-slice memmap costs a full re-decode of 247 GB of DICOM**, wall-clock unestimated. It is
   CPU-lane and can overlap training, but it gates the first run.
3. **The shared trunk sees a 6× larger effective batch of highly correlated samples** — six views of
   the same knee. BN statistics are computed over that correlated fold. The GN arm partly addresses
   it; nobody has checked whether it matters.
4. **Whether 60 epochs is the ceiling is still unknown.** 10→60 was worth +0.0139 overall and
   +0.0347 on the hard cohort, and 60→100 has never been tested. Deliberately kept out of this work
   so the 0.8424 comparison stays clean — worth a dedicated single-arm horizon probe.
5. **Replace or ensemble is undecided**, deliberately, until there are numbers. A CNN trunk against
   a ViT trunk should decorrelate well and ensembling is measured at ~+0.0085 here — but a member's
   blend value is its *decorrelation*, not its accuracy, so this gets judged on the blend, not on
   the standalone score.

---

## 9. Session ledger — what was chosen over what

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Absent slot | Gathered out entirely; absent token stays zero (verified 0 blanks into trunk, 20.8% FLOPs saved) | Zeros through the trunk — corrupts BN stats. A learned `absent_emb` — measured zero gradient, deleted (§6c) |
| Share boundary | 6 unshared `conv_stem`s; `blocks[0..6]` shared & fully pretrained | 6 pretrained ConvNeXts as stems — interface mismatch (96ch@H/4 vs 40ch@H/2), ~6×28M params, two lineages at an untrained junction |
| Stem init | Pretrained `(40,3,3,3)` tiled to `(40,12,3,3)`, scaled ×3/12 | Random init — discards the best-transferring layer. No rescale — breaks `bn1`'s running stats on the first forward |
| Slice sampling | k=12 spread over the 0.20–0.80 band, one pass per slot | 12 consecutive from the middle — under-samples medial/lateral compartments, 4 of 12 targets |
| Attention width | proj→256, MHSA(256, 4 heads), no FFN, ~0.68M | Full-width d=1536 — 9.4M params for a 6-token sequence on 4407 studies |
| Skips into `head_k` | MHSA residual + zero-init gate + `GAP(stem_k)` 40-d concat | Mid-trunk skip from `blocks[2]` — needs a forward hook, likely redundant with the token |
| Combiner | Learned per-(label, slot) masked softmax, init uniform | `SLOT_PRIOR_TABLE` seeding — breaks exactness, makes a regression ambiguous |
| Stage-2 training | Full finetune, lr 1e-5 / 1e-4 / 1e-3 | Frozen trunk — pays nearly full backward cost anyway to reach the stems |
| Supervision | PRE and POST as two full 5-fold arms | Single combined model — unattributable |
| Cache | Train 24-slice memmap (jittered) / inference fixed central 12 | Symmetric 24 — ~24 of 29 GB on Kaggle, failure mode is a dead submission |
| Slot dropout | `p=0.2` per present slot, never empties the bag; off at eval | Repo default 0.0 — leaves slot 5's head and weight chronically undertrained |
| Horizon | Stage-1 60 ep / stage-2 40 ep | Stage-1 100 — breaks apples-to-apples with 0.8424 |
| Code layout | New `src/dualstage/`; baseline imported read-only | In-place flags — the fingerprint reproduction is only provably intact while every default is right |
