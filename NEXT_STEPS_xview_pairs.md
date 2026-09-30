# Cross-view consistency shortlist, each arm run on both base formulations. Resume doc (2026-09-14)

**Status: IMPLEMENTED (GPU training side and CPU readout side), STATIC CHECKS ONLY, NOTHING RUN.** **2026-09-16: runs AFTER the query-token campaign (`NEXT_STEPS_queries.md`); `hellbender` is dropped — its 256 generic anchors are subsumed by the 12 anatomically-anchored finding queries (row A there); `queue_gpu.sh` skips it unless `RUN_HELLBENDER=1`.** The user halted
all compute. Nothing runs until the user gives the signal; step 0 is `outputs/xview/queue_smoke.sh`. See the two
"Implementation status" sections at the end. Research and sources: `docs/research_crossview_consistency.md`; explainer:
`docs/crossview_consistency_explained.html`.

**User request:** every arm from the research shortlist gets two variants:
- one on **DINOv2 + direct classifier** (`-cls`);
- one on **window-MIL** (`-wmil`).

## The two bases (the same trainer, `scripts/train_v2_folds.py`; only the readout differs)
| | `-cls`: DINOv2 + classifier | `-wmil`: window-MIL |
|---|---|---|
| recipe = control run | `v2-dinobase-frozen6` | `wmil-mlp-cv5` |
| readout | triplet CLS → gated attention pooling over triplets → slot embedding + metadata MLP → 12 logits | every patch → mlp head → 12 logits per window → top-32 mean per series → max over series |
| flags | `--window-mil 0` | `--window-mil 1 --window-head mlp --window-topk 32` |
| shared | DINOv2-B, last 6/12 blocks @ 8e-6, `dualstage_24sl_336px`, k_train 4 / k_eval 6, batch 4, seed 2026, patience 10, 60 epochs, OneCycle | same |
| fold 0 / fold 2 control | **0.8505 / 0.8697** | **0.8649 / 0.8747** |
| OOF / hard / typical | 0.8532 / 0.6695 / 0.8618 | 0.8617 / 0.7027 / 0.8720 |
| LB | 0.921 (+TTA 0.923) | 0.938 (+TTA 0.942) |

- **Ladder:** each variant is judged against **its own base control** (fold 0 ≥ +0.004 → folds 0,2 → 5 folds).
- **Pair reading:** reported every time. Does the idea help one formulation more than the other, and does it close the −0.0144 fold-0 gap between `-cls` and `-wmil`?
- **Names:** `<arm>-cls` / `<arm>-wmil`, following the `fossa-cls` / `fossa-mpatch` convention. All names were checked unused (they appear only in the two research docs).
- **Per scored run:** train metric, hard/typical, best/last epoch, report.html, LEADERBOARD + EXPERIMENTS rows, registration.

## Shared plumbing (both variants)
- **`src/dualstage/xview.py` (new):**
  - Per-patch patient coordinates for `dualstage_24sl_336px`, which stores a 130 mm pixel-centre crop, 24 slices, band 0.20–0.80. The helper reuses `src/lift3d/window_coords.py` (S9, verified) and mirrors right knees exactly like `normalise_laterality`.
  - A cross-series neighbour index: for each patch, up to K patches of OTHER present series within r mm. Through-plane distance is scaled by slab thickness, and the index is built on CPU in the collate.
  - 3D RoPE on mm.
  - Stop-gradient EMA teacher (decay 0.999).
- **Train-time cost:** coordinates for the sampled k_train triplets per series.
- **Deploy-time cost:** header geometry (available in `test_series`), needed only by `kiang` / `hellbender`.

## Arms
| # | arm | kind | `-wmil` | `-cls` | controls | gate before GPU |
|---|---|---|---|---|---|---|
| 1 | **bontebok** | CPU readout / stacker, inference ≈ free | consensus features from wmil's per-patch logits at the **k6 windows only** (a subset of the babirusa dump) → tenrec-style per-label logistic (C nested) over [k6 logit + 48 features + 6 slot flags]. Ref: k6 OOF 0.8617, tenrec step3 0.8744 | per-triplet logits of the classifier, i.e. the head applied to each triplet embedding before attention pooling. First verify that Σ aₜ·head(eₜ) (+ meta/slot terms) reproduces the study logit, and record the error. Each triplet is lifted as a **slab** (3 slices × the crop footprint at its pose) → the same 48 features → the same stacker over [cls OOF logit + features + flags]. Ref: OOF 0.8532 | shuffled-geometry refit (features from another study's pose) | `-cls` needs a GPU dump of per-triplet embeddings + attention on held-out folds |
| 2 | **tamandua** | training-only loss; deployed model unchanged | each patch's window probability at point X is pulled toward the EMA teacher's mean probability of OTHER series' patches within 5.4 mm in-plane / inside the slab: λ·BCE(p, sg(target)), masked to patches in some covering series' top-32 for that label. λ ∈ {0.1, 0.3} | a **training-only** aux per-patch linear head (768 → 12) on block-11 patch tokens, trained with window-MIL pooling (top-32 → max, BCE to study labels, weight 0.5) **plus** the same consistency loss on its per-patch probabilities. Dropped at inference, so the deployed model is the plain classifier. λ ∈ {0.1, 0.3} | `tamandua-wmil-shift` / `tamandua-cls-shift` (partners taken 18 mm away, λ 0.3); **`banteng`** (cls only) = aux patch head with NO consistency, which isolates the aux head from the geometry | none, runs first |
| 3 | **kiang** | in-network cross-series block | one block inserted **before DINOv2 block 11**, the same placement in both variants. Copy-initialised from block 11, learnable residual scale 0.1, lr 1e-4. Patch tokens attend to ≤ 16 patch tokens of OTHER present series within 8 mm, with 3D RoPE on patient mm; CLS tokens do not take part. The window head reads block-11 patches as today | same block; block 11's CLS then attends to the cross-view-enriched patches → attention pooling as today | **`bettong-{wmil,cls}`**: identical, but the neighbour index is taken from another study's geometry. **`jerboa-{wmil,cls}`**: additive 3D-position MLP on patch tokens before block 11, no cross-series attention. Geometry counts only if kiang − bettong ≥ 0.002 | token-pair Gate #0 (below), per variant |
| 4 | **hellbender** | anchored 3D queries | 256 learned anchors on the coverage-masked 32³ grid (4.5 mm). Each bilinearly samples every present series' block-11 patch tokens (LayerNorm + Linear 768→256) at its projected location, masked when outside; mean + max over series → 2 refinement layers → 12 logits per anchor → top-8 mean, joined to the max over series as one extra "series" | same anchors → attention-pooled 256-d anchor embedding **concatenated** to the study embedding before the classifier, with new columns zero-initialised so step 0 equals the control | step-0 identity check (outputs = control's init) | token-pair Gate #0, per variant |
| 5 | **kowari** | training-only predictive cross-view aux | predictor g(mean of ≤ 8 series-A tokens near X, slot-B embedding, Fourier(offset)) → the EMA teacher's block-11 token of series B at X. Loss: InfoNCE with true X vs an 18 mm shift vs the same voxel in another study; anchor = cosine distance of block-11 tokens to the frozen pretrained tokens (μ 0.05). λ ∈ {0.05, 0.2}. Predictor dropped at inference | same loss on the classifier trainer | frozen-pretrained anchor only (λ 0) is already the base; the other-study control is inside the loss | CPU ridge gate on cached PCA-128 tokens: R² at the true voxel > other-study control. Then Gate #0 of per-study cross-view prediction error on each base's OOF residual |
| 6 | **ringtail** | training-only correspondence aux (MEF / FiT3D style) | 64-d projection head on block-11 patch tokens. SmoothAP over header-registered same-voxel pairs, **fluid-FS ↔ fluid-FS cross-plane only** (SAG/COR/AX_FLUID_FS), per-voxel batch-mean centring, anchor to frozen tokens (μ 0.05). λ ∈ {0.02, 0.1} | same on the classifier trainer | acceptance: `lift3d_slot_agreement.py` on the tuned tokens, other-study same-voxel ≤ 0.25 (olinguito 0.42) | runs only if tamandua or kiang shows the geometry is used, in either variant |

**Token-pair Gate #0** (decides kiang and hellbender, per variant; CPU after a GPU token dump):
- **Features:** same-voxel cross-series pairs of block-11 patch tokens from the base's fold-k backbone on its held-out studies. Per-study features are the mean pair cosine plus a PCA-32 of the mean elementwise product.
- **Test:** ridge (α swept) on the residual, with a row-shuffled control:
  - `-wmil`: **tenrec's** OOF residual. Only what logit consensus has not already captured counts.
  - `-cls`: `v2-dinobase-frozen6`'s OOF residual, and bontebok-cls's residual if bontebok-cls passes.
- **Verdict rule (Tier-2):** PASS if the residual-R² gap is > 0.01; borderline 0.003–0.01 still runs; FAIL < 0.003 → the arm is held, not killed, and reported.

## Order once the user gives the signal
0. **Smoke (≈ 45 min):**
   - static → CPU synthetic forward/backward for every new path;
   - step-0 identity: at init, tamandua / kowari / ringtail with λ = 0, and kiang / hellbender zero-residual / zero-column, reproduce the base's first-batch logits;
   - one GPU batch per variant with peak memory recorded;
   - neighbour-index build time per study.
1. **CPU lane:** bontebok-wmil → kowari ridge gate → (after the dumps) bontebok-cls, token-pair Gate #0 ×2, kowari Gate #0 ×2.
2. **GPU lane:**
   1. Dumps: cls per-triplet embeddings/attention + both backbones' block-11 tokens on held-out folds (≈ 2 h).
   2. tamandua pair: `tamandua-wmil` λ0.1, λ0.3, `-shift`; `banteng`; `tamandua-cls` λ0.1, λ0.3, `-shift`. 7 runs.
   3. kiang ×2 + bettong ×2 + jerboa ×2, per passing gate.
   4. hellbender ×2, per gate.
   5. kowari ×2 λ, per gate.
   6. ringtail ×2 λ, conditional.
   - Two runs share the card only if nvidia-smi stays ≤ 30.5 GB (measured in step 0). The user's 3dgs processes are never touched.
3. **Budget (projection, not measured):**
   - ≈ 1.1 h (wmil) to 1.5 h (cls) per fold-0 run, more with a new block;
   - the unconditional work is dumps + 7 tamandua-lane runs ≈ 12 GPU-h;
   - everything, if every gate passes: 23 runs ≈ 35–40 GPU-h.

## Risks recorded up front
- **Controls differ:** `-cls` starts 0.0144 below `-wmil` on fold 0, so a larger `-cls` gain can be headroom, not a better idea. Report both deltas, and the absolute scores.
- **bontebok-cls is coarse:** a triplet slab has no in-plane location, so consensus lives only on slab intersection lines. It is the honest classifier analogue, not an equal one.
- **tamandua-cls confound:** the aux MIL head can itself move the classifier. That is why `banteng` exists.
- **kiang / hellbender need deploy-time geometry.** Their offsets are unknown; a single new model still needs its own CV→LB offset.
- **Single-plane findings** (Baker's, MCL) may be pulled down by consensus losses. A one-sided target is the next formulation if the per-label deltas show it.

## Implementation status (GPU / training side, 2026-09-14)

**In plain words:** the code for every GPU arm, on both bases, is written: tamandua (+shift), banteng, kiang, bettong,
jerboa, hellbender, kowari and ringtail. That is 23 fold-0 screens. It has only been byte-compiled. Nothing has been
trained, evaluated, forwarded, smoke-tested or cached. The first thing to run after the signal is
`bash outputs/xview/queue_smoke.sh`, then `bash outputs/xview/queue_gpu.sh`. The CPU readout / gate side
(`scripts/xview_*` except `xview_step0_check.py`, `outputs/xview/queue_cpu.sh`) belongs to the other agent.

### Files
| file | change |
|---|---|
| `src/dualstage/xview.py` (new) | RNG replay of the affine augment; per-token patient coordinates (`XviewGeometry`, `BatchGeometry`); neighbour index; hellbender anchor placement + projection; kowari / ringtail samplers; modules (`rope3d`, `CrossSeriesBlock`, `PosMLP`, `Hellbender`, `KowariPredictor`, `ringtail_head`); losses; `EmaTeacher`, `FrozenTail`, `XviewConfig`, `XviewAux`; synthetic geometry for CPU tests |
| `src/dualstage/v2model.py` | new constructor kwargs `xview_tokens, xv_kiang, xv_jerboa, xv_hellbender, xv_res_init, xv_rope_{min,max}_mm, xv_hb_anchors, xv_hb_topk, xv_seed` (all off); `_encode(x, xgeo)`; `_xv_mix`; `forward(..., xgeo=None, return_tokens=False)`; hellbender join (wmil) / `head_ext` (cls); `param_groups(..., lr_xview=None)` |
| `src/dualstage/v2data.py` | `load_triplets(..., centres_out=None)` records the triplet centres it already draws |
| `scripts/train_v2_folds.py` | `--xv-*` flags; `xview_config` (refuses unwired combinations); `xview_model_kwargs`; `XviewAux` wiring in `run_fold`; `predict(..., xaux=)`; per-epoch diagnostics, `fold{k}_steps.jsonl`, `report.html`; resume of aux/teacher state; `xview` key in best.pt / scores_folds.json (only when on) |
| `src/lift3d/run_report.py` | generic per-epoch cards for `xv_*`, `hard`, `typical` keys (absent keys, no cards: old reports unchanged) |
| `scripts/xview_step0_check.py` (new) | step 0: `--mode synthetic / coords / identity / gpu-batch / index-timing` |
| `outputs/xview/queue_smoke.sh`, `outputs/xview/queue_gpu.sh` (new) | written, **not executed** |

### Flags per arm (fold 0; each judged against its own base control)
`COMMON = --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 6 --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --folds 0 --seed 2026 --meta 1 --lr-schedule onecycle --resume`
`-wmil = --window-mil 1 --window-head mlp --window-topk 32` (control `wmil-mlp-cv5`, fold 0 0.8649) · `-cls = --window-mil 0` (control `v2-dinobase-frozen6`, fold 0 0.8505)

| run dir `models/…` | base | arm flags | gate |
|---|---|---|---|
| `tamandua-wmil-lam0.1`, `-lam0.3` | wmil | `--xv-tamandua 0.1` / `0.3` | none |
| `tamandua-wmil-shift` | wmil | `--xv-tamandua 0.3 --xv-tamandua-shift-mm 18` | none |
| `banteng-cls` | cls | `--xv-aux-head 0.5` | none |
| `tamandua-cls-lam0.1`, `-lam0.3` | cls | `--xv-aux-head 0.5 --xv-tamandua 0.1` / `0.3` | none |
| `tamandua-cls-shift` | cls | `--xv-aux-head 0.5 --xv-tamandua 0.3 --xv-tamandua-shift-mm 18` | none |
| `kiang-{wmil,cls}` | both | `--xv-kiang 1 --xv-res-init 0.1 --xv-lr 1e-4` | `gate0_tokenpair_<v>.json` gap > 0.003 |
| `bettong-{wmil,cls}` | both | `--xv-kiang 1 --xv-geometry partner --xv-res-init 0.1 --xv-lr 1e-4` | same |
| `jerboa-{wmil,cls}` | both | `--xv-jerboa 1 --xv-res-init 0.1 --xv-lr 1e-4` | same |
| `hellbender-{wmil,cls}` | both | `--xv-hellbender 1` (256 anchors, top-8, stride 3) | same |
| `kowari-{wmil,cls}-lam0.05`, `-lam0.2` | both | `--xv-kowari 0.05` / `0.2 --xv-anchor-mu 0.05` | `gate0_kowari_<v>.json` gap > 0.003 |
| `ringtail-{wmil,cls}-lam0.02`, `-lam0.1` | both | `--xv-ringtail 0.02` / `0.1 --xv-anchor-mu 0.05` | tamandua (best λ − shift) or kiang − bettong ≥ +0.002 on fold 0, either variant |

Exact command pattern (what `queue_gpu.sh` runs, then `register_folds.py … --campaign xview` + `build_manifest.py`):
```
uv run python scripts/train_v2_folds.py $COMMON --window-mil 1 --window-head mlp --window-topk 32 --xv-tamandua 0.1 --out models/tamandua-wmil-lam0.1
```
The gates read the key `gap` that `scripts/xview_common.gate0_core` writes. A gate file that is still missing after 12 h
(`GATE_WAIT_H`) means the arm is HELD. The dumps run through `queue_cpu.sh gpu`, and the CPU `post` stage must be started
by hand once they finish.

### Our readings of the spec (review these; each was a choice)
- **Token tap.** hellbender, kowari, ringtail, the anchor and the aux head all read the final-layer patch tokens
  **after the final LayerNorm** (`enc.norm(t)[:, 1:]`). That is the tap the token-pair dump uses. kiang and jerboa run on
  the residual stream just before `blocks[11]` (0-indexed, the last block).
- **Token position.** Each token sits at the centre of its patch on the triplet's centre-channel DICOM slice. This is the
  S9 chain in `lift3d.window_coords`, with the per-image affine augment undone. theta is recovered by replaying
  `augment`'s four draws inside `fork_rng`. Tokens that sample outside the 336 px image get `ok=False`. The frame is
  `lift.study_frame` (mixed-position slots have no geometry), mirrored like `normalise_laterality`: canonical mm with
  U negated for right knees. **`xview.batch_geometry` must agree with `scripts/xview_common.py` / `xview_tokenpair_dump.py`**
  (S9 + `k6_triplets_dicom`). `xview_step0_check.py --mode coords` asserts ≤ 1e-3 mm and identical DICOM slices on
  200 studies.
- **Scaled distance.** d = sqrt(e_p² + (e_n · p_B / t)²). Here p_B is the in-plane token pitch of the key series and
  t is the key triplet's slab (|k(ch2) − k(ch0)| + gap). So one slab through-plane costs one pitch. `slab_only` also
  requires |e_n| ≤ t/2. Neighbours come from OTHER present series of the same study only.
- **tamandua.** Partners are within 5.4 mm and inside the slab, K ≤ 16. The target is the EMA teacher's mean partner
  probability. Mask cell (q, j): q or a partner is in its own series' teacher top-32 for label j. The shift control moves
  every query of a series by 18 mm in a random direction per (study, series) per step, from an isolated generator.
  The EMA teacher is a full model copy (+ aux head for -cls), in eval mode, decay 0.999.
- **banteng / tamandua-cls.** The aux head (768→12, lr 1e-3) lives **outside** `StudyNetV2`, so best.pt has exactly
  the control's keys and packages as-is. Its gradients are clipped separately at 5.0.
- **kiang / bettong.** Every patch token attends to {itself} ∪ ≤ 16 neighbours within 8 mm, so "attention mass on real
  neighbours" = 1 − self weight. Update: x + res_scale·(block11copy(x) − x). 3D RoPE uses 10 frequencies per axis,
  wavelengths 16–256 mm, 60 of 64 head dims rotated. Attention is chunked and checkpointed. bettong's partner is a fixed
  seeded derangement over studies. It uses the partner's same-slot geometry, else its own geometry placed in the
  partner's frame; the partner geometry is also used at eval.
- **jerboa.** Fourier features (16 per axis, 8–256 mm) → MLP 96→768→768, times res_scale 0.1, lr 1e-4.
- **hellbender.** Anchor **positions** are the 256 most-covered points (≥ 2 series' band footprints) of the stride-3
  lattice (13.5 mm) of the 32³ / 4.5 mm grid, over that fold's training studies. Anchor **embeddings** are learned. The
  positions are a persistent buffer, so they ship with the weights. -cls `head_ext` (256→12, zero-init) is added to the
  study logits. That is the zero-column concatenation without touching `head`.
- **kowari.** 64 targets per study. The context is ≤ 8 tokens of the nearest neighbour's series. The predictor takes
  slot-A **and** slot-B embeddings; the doc names slot-B only. InfoNCE uses exactly 3 candidates (true, +18 mm,
  same canonical voxel in another batch study of the same slot), τ 0.1. There are no in-batch negatives.
- **ringtail.** Pairs are the nearest token of another fluid-FS plane inside its slab within 4.5 mm, ≤ 512 per batch.
  Centring is leave-one-study-out per 4.5 mm voxel, with the mean detached. SmoothAP τ 0.01.
- **Refused with any xview flag:** LoRA, fusion, DPT / spatial / multi-CLS, label-q, slot-attn, window depth / zsmooth,
  mirror, elastic, cutmix, mixup, text distillation, full-data, train-only.

### Identity invariant with every flag off (static argument, verified at step 0)
- **No new modules or keys.** `v2model` constructs nothing new and registers no key; the `xview` import is lazy, inside
  the flag branch. `_tapped` / `_need_patch` are unchanged. `_xv_insert_at = _xv_pre_block = -1`, so the block loop
  runs exactly the same ops.
- **Same optimizer groups.** `param_groups` builds identical groups, because the `xv_` filter matches no parameter.
- **Same trainer path.** Every trainer change is behind `xaux is not None`. `predict` and `load_triplets` receive
  `centres_out=None`, which is the old code path. best.pt and scores_folds.json gain keys only when xview is on.
- **No extra random draws when an arm is on.**
  - New modules are built in `xview.build_fresh` (`fork_rng` with their own seed), at the end of `__init__`: base
    parameters and later CPU draws are identical.
  - `centres_out` only records values.
  - The theta replay runs inside `fork_rng` and restores the CUDA/CPU state.
  - Neighbour shifts and kowari/ringtail sampling use an isolated `torch.Generator`. The teacher runs in eval mode.
  - Data order (`np.random.permutation`, `_RNG`) is untouched.
  - The new modules have no dropout (kiang's copied block has p = 0, hellbender's layers dropout 0.0). An ON arm
    therefore draws the same random numbers, in the same order, as its control at every step: augment, slot dropout,
    window / head dropout. Only the weights differ. `identity` mode asserts equal generator state after the first
    forward.
- **Step-0 identity settings.** λ = 0 (with the loss machinery on), `--xv-res-init 0`, hellbender-cls zero `head_ext`,
  hellbender-wmil `join=False`. Each must reproduce the base's first-batch logits: eval fp32 atol 1e-5, train-mode
  autocast atol 1e-4. Generator consumption must be equal and loss == BCE. `identity` mode also loads
  `wmil-mlp-cv5` / `v2-dinobase-frozen6` fold-0 best.pt strictly and reproduces 40 recorded predictions (≤ 1e-4).
  Packaged fingerprints are not re-checked there (their manifests live under `outputs/kaggle_submission/`, which was
  not touched).

### Diagnostics per epoch (curve JSONL, only for xview runs), shown in `report.html` cards
- **Always:** `hard`, `typical`, plus the existing train / holdout / best-epoch fields.
- **Loss scale of each aux term:** `xv_<term>_raw` and `xv_<term>_frac_bce` (λ·term / BCE).
- **Gradient norms:** `xv_gn_blocks6_11` (pre-clip, post-unscale), `xv_gn_new_in_model`, `xv_gn_aux`.
- **kiang:** `xv_attn_nbr_mass`, `xv_frac_tokens_with_nbr`, `xv_res_scale` (also jerboa).
- **hellbender:** `xv_hb_anchor_cov`, `xv_hb_head_ext_norm`.
- **tamandua:** `xv_tam_mask_frac`, `xv_tam_frac_tokens_with_partner`.
- **kowari:** `xv_kowari_top1`.
- **Timing:** `xv_geo_ms`.
- `fold0_steps.jsonl` gets a row every 25 steps (gradient-group heatmap).

### Static checks done / not done
- Done: `python -m py_compile` on every changed Python file, `bash -n` on both queues, and an AST scan for names that
  are read but never bound (clean: xview.py, v2model.py, train_v2_folds.py, xview_step0_check.py, run_report.py).
- Not done: `ruff` (it is not installed in the venv). No forward pass, no data load, no timing: every number in this
  section is a projection.

### Open risks (step 0 must clear the first four before any GPU run)
1. **theta replay exactness.** If `augment`'s draw order ever changes, every coordinate is silently wrong
   (`--mode synthetic` rebuilds the pixels bit-exactly).
2. **-cls arms take the hand-rolled block loop.** It is expected to be bit-identical to timm's forward; `identity`
   mode checks it.
3. **Neighbour-index CPU cost** is unmeasured (`index-timing`, fail > 150 ms per batch of 4). If it is too slow, the
   torch code can move to CUDA tensors, but `arange` / `full` need device plumbing first.
4. **Peak memory** is unmeasured:
   - kiang gathers (≈ 46k tokens × 17 keys × 12 heads × 64) in checkpointed 4k chunks;
   - the EMA teacher adds ≈ 350 MB plus a no-grad forward (≈ +30 % step time, projected);
   - kowari / ringtail add the frozen tail.
   `gpu-batch` records peak memory per config.
5. **Deploy is not wired.** kiang / bettong / jerboa / hellbender checkpoints carry `xv_*` keys that
   `infer_v2.build_member` cannot load, and they need per-token geometry from `test_series` headers at test time.
   They are trainer-evaluated only until then; training-only arms package unchanged.
6. **k_train 4 vs k_eval 6** changes neighbour counts (kiang) and anchor coverage (hellbender). Mixed-position slots
   and frame failures get no geometry. The right-sagittal `n_distinct` quirk is kept, for parity with the base.
7. **`run_report` may show a false RED banner.** It flags a gradient group that is zero for the whole run, e.g.
   `g__xv_in_model` of a res_init-0 run. Those keys are only logged when the group exists.

## Implementation status — CPU readout and gates (2026-09-14)

**Status: IMPLEMENTED, STATIC CHECKS ONLY.** `python -m py_compile` passes on every file below and `bash -n` on the queue.
`ruff` and `pyflakes` are not installed. Nothing was imported at runtime, loaded, smoke-tested or run. The first real
run is therefore also the first import test. Monitor registration uses `monitor_hook`, as in the other lift3d scripts.

### Files
| file | lane | what it does | writes |
|---|---|---|---|
| `scripts/xview_common.py` | lib | k6 triplet → DICOM map (the babirusa dump's check (b) chain); geometry cut (the `slice_step` rule); donor map for the shuffled-geometry control; `consensus_from_lift` (verbatim copy of the 48-feature block of `study_features`); tenrec stacker run (imports `lift3d_tenrec_stack.head`/`CS`); run-dir writer; `gate0_core` (the `gate0_residual.py` loop with a fold-aware featurizer hook); Tier-2 verdict | – |
| `scripts/xview_bontebok_wmil.py` | CPU | babirusa dump restricted to the k6 centre slices → 48 features → tenrec stacker, plus the `-shufgeom` control | `cache/embeddings/xview_bontebok_wmil{,_shufgeom}_*`, `models/bontebok-wmil{,-shufgeom}/`, `outputs/xview/bontebok_wmil.json` |
| `scripts/xview_cls_triplet_dump.py` | **GPU** | v2-dinobase-frozen6, fold k on its held-out studies: per-triplet CLS `f`, attention, meta term, study logits (forward hooks on the real eval forward), head params; eval-path check against the recorded `preds_val.csv`; reproduction errors | `cache/xview_cls_triplets/fold{k}/` |
| `scripts/xview_bontebok_cls.py` | CPU | per-triplet logits → triplet slabs (3 DICOM slices × crop footprint) lifted → 48 features → stacker, plus the `-shufgeom` control | `cache/embeddings/xview_bontebok_cls{,_shufgeom}_*`, `models/bontebok-cls{,-shufgeom}/`, `outputs/xview/bontebok_cls.json` |
| `scripts/xview_tokenpair_dump.py` | **GPU** | final-block patch tokens (hook on `encoder.norm`) of either base's fold-k model on its held-out studies; same-voxel cross-series pair sums, plus a pair set shifted 18 mm | `cache/xview_tokenpair_{wmil,cls}/fold{k}/` |
| `scripts/xview_gate0_tokenpair.py` | CPU | 13 scalar features + PCA-32 of the mean elementwise product, PCA fit within each training fold → Gate #0 | `outputs/xview/gate0_tokenpair_{wmil,cls}.json` |
| `scripts/xview_kowari_ridge.py` | CPU | `extract` (resumable row store) → `fit` (fold-aware ridge R²: true vs shift vs other-study) → `gate0 --base` | `cache/xview_kowari_rows/`, `outputs/xview/kowari_ridge[_subsetN].json`, `cache/embeddings/xview_kowari_err_*`, `outputs/xview/gate0_kowari_{wmil,cls}.json` |
| `outputs/xview/queue_cpu.sh` | – | `pre` / `gpu` / `post` stages, in the doc's order. **Not executed.** | `outputs/xview/*.log` |

### Exact commands (all inside `outputs/xview/queue_cpu.sh`)
```bash
bash outputs/xview/queue_cpu.sh pre    # CPU, runs alongside the GPU dumps
#   uv run python scripts/xview_bontebok_wmil.py --stage all --parity 20 --workers 8
#   uv run python scripts/build_manifest.py
#   uv run python scripts/xview_kowari_ridge.py --stage extract --limit-per-fold 150 ; ... --stage fit   # quick R² gate
#   uv run python scripts/xview_kowari_ridge.py --stage extract ; ... --stage fit                         # full store
bash outputs/xview/queue_cpu.sh gpu    # GPU LANE: check nvidia-smi / monitor.py first; the scripts wait for <= 30.5 GB
#   uv run python scripts/xview_cls_triplet_dump.py --folds 0,1,2,3,4
#   uv run python scripts/xview_tokenpair_dump.py --base wmil --folds 0,1,2,3,4
#   uv run python scripts/xview_tokenpair_dump.py --base cls  --folds 0,1,2,3,4
bash outputs/xview/queue_cpu.sh post   # CPU, after the dumps
#   uv run python scripts/xview_bontebok_cls.py --stage all --triplet-logit solo --workers 8 ; build_manifest.py
#   uv run python scripts/xview_gate0_tokenpair.py --base wmil ; ... --base cls
#   uv run python scripts/xview_kowari_ridge.py --stage gate0 --base wmil ; ... --base cls
```
The GPU queue should read `gap` and `verdict` (`PASS` / `BORDERLINE` / `FAIL`) from `outputs/xview/gate0_{tokenpair,kowari}_{wmil,cls}.json`.

### Inputs, verified to exist on 2026-09-14 (by `ls` and header/JSON reads only)
- `cache/lift3d_babirusa_logits/fold{0..4}/{logits.f16,series.csv,meta.json,done.npy}`: all 5 folds are complete. Eval-path check (a) matches the recorded predictions to ≤ 1.2e-7.
- `models/wmil-mlp-cv5/{oof.csv,fold{0..4}/best.pt,fold{0..4}/preds_val.csv,scores_folds.json}`: 4407 OOF rows.
- `models/v2-dinobase-frozen6/{oof.csv,fold{0..4}/best.pt,fold{0..4}/preds_val.csv,scores_folds.json}`: 4407 OOF rows. The variant has no `window_mil`, `pos_k`, `slot_attn` or `label_q`.
- `models/tenrec/oof.csv` (4407 rows, OOF 0.8773).
- `outputs/lift3d/tenrec_tenrec-k6-step3.json` (head OOF 0.8744) and `outputs/lift3d/tenrec_tenrec.json`.
- `outputs/lift3d/tenrec_ref_oof_step3.csv` exists. It can be used as a step3 residual via `--prods`.
- `cache/lift3d_tokens_dinob_pca128/{tokens.f16 [678385,24,24,128],meta.json}`: `done.npy` is 20130/20130 series. The PCA explains 0.825 of variance and was fit without labels.
- `cache/lift3d_manifest/{series.csv,arrays.npz,files.txt,meta.json}`: 20130 series, 4407 studies.
- `cache/dualstage_24sl_336px/{cache.dat,mask.npy,n_distinct.npy [4407,6],slot_meta.npy,meta.json}`: `done.npy` 4407/4407.
- `cache/folds_k5_reporthash.csv`, `cache/hard_cohort_ids.json`, `eval_dashboard/` + `scripts/build_manifest.py`.
- Produced later by the GPU lane, so they do **not** exist yet:
  - `cache/xview_cls_triplets/`
  - `cache/xview_tokenpair_{wmil,cls}/`
  - `cache/xview_kowari_rows/` (produced by the CPU `extract` stage)
- No `models/bontebok*` or `cache/xview*` directories exist yet, so no name is taken.

### Formulation decisions and open uncertainties (read before trusting a number)
1. **The CLS head is not linear end to end.** Reading `StudyNetV2.forward` (CLS path): `logit = head(mean_s[proj(Σ_t a_st f_st) + slot_emb_s + meta_s])`, with `proj = LayerNorm → Linear → GELU`. So Σ aₜ·head(eₜ) does **not** reproduce the study logit. The dump records three reproduction errors per fold in `meta.json`:
   - `exact`: per-slot logits averaged. Expected ≈ 1e-5; it checks the hooks and params.
   - `solo`: `head(proj(f_t) + slot + meta)`. The error is the Jensen gap. This is the default per-triplet logit.
   - `taylor`: first-order term through `proj`. It is additive by construction, so its error is ≈ float noise.

   If `solo`'s gap is large, `--triplet-logit taylor` is the next formulation. It needs its own animal name if it gets scored.

   The dump refuses any checkpoint whose architecture goes outside this decomposition (pos embedding, slot_attn, label_q, dpt, spatial_pool, multi_cls, flat_pool, no meta).
2. **The bontebok-wmil windows are approximate.** The dump's slice-d logits come from the DICOM-adjacent triplet; production uses 2D-cache triplets. Measured, k6 rebuilt from the dump vs the model's k6 (40 studies per fold):
   - mean |Δp|: 0.0082 / 0.0095 / 0.0054 / 0.0136 / 0.0094
   - Spearman: 0.990 / 0.989 / 0.991 / 0.975 / 0.985
   - max |Δp|: up to 0.58

   The lift cuts the geometry to the ≤ 6 centre slices and interpolates across the gaps. That is the same rule as tenrec's step/band variants, but the gaps are wider here. A deployable version would read the model's own `aux["window_logits"]`, which costs no extra pass. A parity check (`--parity 20`) stops the run if `consensus_from_lift` differs from `study_features` by > 1e-6.
3. **The shuffled-geometry control** uses a donor from any fold whose usable slot set is a superset of the study's. The donor supplies its own k6 slices, crop, series geometry and canonical frame; this study's maps are matched by triplet index. Studies with no donor keep their own pose; the count is in `*_stats.json`. The controls are named `<arm>-shufgeom`: they are controls, not new arms, so they get no animal name. They are registered, like any negative run.
4. **Stacker outputs.**
   - `scores.json` is written directly and includes `train`: the mean over outer folds of each head's in-sample macro AUC, the same deterministic lbfgs refit on its training rows.
   - **Do not run `register_folds.py`** on these dirs: it would reset `train` to null.
   - `preds_train.csv` holds one block per outer head, with `fold` = that head's held-out fold (4 × 4407 rows).
   - hard/typical are rank-pooled within fold, as in tenrec's JSON; `hard_raw`/`typical_raw` match `register_folds.py`'s pooling.
   - `per_study_delta_vs_base.csv` gives the per-study ranking-contribution delta vs the base; the top 5 helped and hurt studies are logged.
5. **"Block-11 patch tokens" is an interpretation.** It is taken as the last block's output after the encoder's final LayerNorm, prefix removed: what the window head reads and what the CLS comes from. If kiang/hellbender instead tap the pre-norm block-11 output, re-dump with a hook on `encoder.blocks[11]`.
6. **Token pairs.**
   - Definition: a patch of series j maps into series i by header geometry. It counts as a pair when it lands within half a token cell in-plane (rounding) and within 0.5 DICOM slices of one of i's k6 centre slices.
   - The 18 mm control shifts along the canonical (U+V+W)/√3, i.e. 18 mm total. The §10 slot-agreement roll was 4 voxels per axis (≈ 31 mm).
   - Pair counts per study are unmeasured: `pairs_median` and `studies_without_pairs` land in each fold's `meta.json`.
   - The `-wmil` primary residual is **every-slice tenrec** (0.8773), the strictest "beyond logit consensus". The step3 OOF can be passed via `--prods`.
   - For `-cls`, bontebok-cls becomes the primary residual when its OOF beats 0.8532. "bontebok-cls passes" is operationalised that way; the doc did not define it.
7. **kowari ridge.**
   - One ridge per ordered slot pair, which is the fully slot-interacted superset of "slot one-hots".
   - Inputs: trilinear-interpolated token + 3×3 mean at the nearest slice + a 15-d offset.
   - α is the best pooled held-out R² per condition (gate0_residual's convention: mildly optimistic, but symmetric across conditions). SST is taken around the training-fold mean.
   - Other-study control: donor from the same fold, same mirrored-canonical position.
   - Gate: pooled held-out R² true > other-study; true > shift is reported too.
   - Row store: P = 24 points per ordered pair → ~6 GB.
   - Extraction reads each study's whole series, ≈ 100 GB of sequential-ish reads over 4407 studies. Speed is unmeasured; s/study is logged every minute.
   - The frozen *pretrained* tokens are what the ridge sees. kowari's loss would act on fine-tuned tokens, so this gate is only a feasibility check of the mapping.
8. **Runtimes are unmeasured.** The cls triplet dump is roughly one k6 eval pass per fold. The token-pair dump adds CPU numpy pair indexing per study inside the GPU loop, which may be the bottleneck; measure it on fold 0 before the other folds. Registration: `models/bontebok-{wmil,cls}{,-shufgeom}` → `scripts/build_manifest.py`. LEADERBOARD and EXPERIMENTS rows are still to be written by hand after the results.
