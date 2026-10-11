# NEXT_STEPS_series_adapters — zorse + grouped series adapters + every series used

Written 2026-10-05. **Status: plan only. No code written, nothing trained, no cache built.**

**Status 2026-10-05 ~20:00 (main session):** `zebu` IMPLEMENTED and QUEUED right after `pika` (queue v9,
`outputs/kouprey/queue_v9.sh`). Code: `FactorLoRALinear` / `apply_factor_lora` (`src/dualstage/lora.py`),
`StudyNetV2.apply_factor_lora_adapters` + tags passed INTO the checkpointed block call (`src/dualstage/v2model.py`),
trainer flags `--factor-lora-r/-alpha/-lr/-lr-ratio/-targets` (`scripts/train_v2_folds.py`), per-epoch
`flora_B_plane_*` / `flora_B_contrast_*` / `flora_A_rms` in the curve. §4.7 smoke (CPU, img 112): step-0 identity
0.0; ckpt on/off grad max rel diff 1.8e-7 over 249 tensors; wrong-tag probe moves logits 0.11; all six B groups
non-zero after 3 steps; 36 layers, 3.373M params. Trainer CPU dry run (8-study gate) builds, groups and steps cleanly.
`reedbuck` / `tapeti` (§4.1-4.5) are being built in a separate git worktree; the queue runs them at its first
boundary after `cache/dualstage_allseries_336px/READY` exists and the main trainer has `--series-set`.

**Update 2026-10-05 21:45:** the all-series infrastructure is MERGED (cache byte-identical on 20,130 series, parity
max |Δp| 9e-6, smoke tests pass). `zebu` COLLAPSED at the §4.6 starting lr (adapter shift 3-13% per layer after one
epoch, see EXPERIMENTS.md) and was killed at ep3. Queue v11: `reedbuck` (running, `--series-cap 6` — cap 8 does not fit
in memory) -> `dorcopsis` (= zebu at adapter lr 1e-5) -> `tapeti` (cap 6, adapter lr 1e-5) -> kaluta-f3/f4.
The GPU was full (31.6 / 32.6 GB, `kaluta` queue) when this was written.

User's idea, 2026-10-05: keep zorse (triplet sampling, shared DINOv2-B, 12 learned anchors with radius) and add
per-series adapters that are grouped so related series share what they learn, and stop discarding any series.

Related, read first: `NEXT_STEPS_variable_input.md` (2026-09-19: the "use every series" plan and its Gate #0),
`NEXT_STEPS_anymc3d.md` (per-view adapters, `springhare` result), `docs/research_series_adapters.md` (literature).

---

## 1. In plain words

- Today a study is forced into six fixed slots, one series per slot. 4,241 of 24,371 series (17.4%) are never loaded.
- New: a study is a **list of all its series**. Each series carries two tags: **plane** and **contrast**.
- Each series gets two small adapters added to the shared encoder: one for its plane, one for its contrast.
  Sagittal FS and sagittal T1 share the sagittal adapter. Sagittal FS and coronal FS share the FS adapter.
- The 12 anchored queries are unchanged. They already read tokens from all series by 3D position.
- At step 0 the adapters are zero, so the model starts as plain zorse.

## 2. The grouping (measured on all 24,371 training series)

| axis | group | series | of which dropped today | studies having it |
|---|---|---|---|---|
| plane | Sagittal | 9,864 | 1,114 | 100% |
| plane | Coronal | 8,609 | 1,572 | 100% |
| plane | Axial | 5,898 | 1,555 | 100% |
| contrast | `FS_FLUID` (PD/T2, fat-suppressed) | 13,848 | 1,176 | 99.1% |
| contrast | `T1` (T1, not fat-suppressed) | 5,299 | 717 | 87.2% |
| contrast | `NONFS_FLUID` (PD/T2, not fat-suppressed) | 4,912 | 2,152 | 72.6% |
| contrast | `OTHER` (gradient-echo 226, T1 fat-suppressed 84, unknown 2) | 312 | 196 | 6.0% |

- Six adapters: 3 plane + 3 contrast. `OTHER` gets the plane adapter only (too few and too mixed for its own).
- Why not one adapter per plane-and-contrast combination: Axial T1 has 556 series (12.4% of studies), Axial
  non-FS fluid 575 (12.8%), Coronal non-FS fluid 1,139 (19.1%). With the two-axis grouping every adapter is trained
  by at least 72.6% of studies, and a rare combination borrows from the common ones.
- Supporting evidence that contrast is the right second axis: zorse's own trained slot embeddings cluster by
  contrast, not plane (`models/zorse-f0/fold0/best.pt`, query-reader table: SAG non-FS vs COR_T1 cosine +0.72, same-plane
  pairs 0 to −0.45; one fold, one seed).

**Tag rule (must give a tag to 100% of series, train and test):**
- plane = `Anatomical_Plane` from `train_series.csv` / `test_series.csv` (always present).
- contrast from `rsna_baseline.data.headers.annotate` (`weight`, `fatsat`; series description first, TR/TE fallback):
  `FS_FLUID` if weight ∈ {PD, T2} and fatsat; `NONFS_FLUID` if weight ∈ {PD, T2} and not fatsat;
  `T1` if weight == T1 and not fatsat; else `OTHER`.
- Known weakness: descriptions are anonymised on part of the corpus, so the TR/TE fallback will mis-tag some series.
  Not measured. The plane tag is exact.

## 3. Arms

Three arms, so a gain can be attributed. All are the exact zorse fold-0 command plus flags, seed 2026, trained from
the DINOv2 checkpoint like zorse was (no warm start from zorse).

| arm | what changes vs zorse | isolates | needs new cache |
|---|---|---|---|
| **`zebu`** | grouped adapters on today's six slots (tags derived from the slot) | the adapters alone | no |
| **`reedbuck`** | every series, tag embeddings, no adapters | the extra series alone | yes |
| **`tapeti`** | every series + grouped adapters | the target model | yes |

- Control: `zorse-f0` = **0.8778** (fold 0). Fold-0 run-to-run noise is about 0.002 (`ningbing` replay −0.0018).
- `reedbuck` was reserved for this idea in `NEXT_STEPS_variable_input.md` §4 and never run. `zebu` was that doc's spare.
  `tapeti` checked unused 2026-10-05 (bash, `models/` + md/sh/json/py). `vicuna` from that doc is since taken.
- `zebu` can run as soon as the GPU frees, before the cache exists.

zorse base command (from `outputs/kouprey/queue_plateau_avg.sh`):
```
PYTHONPATH=src uv run python scripts/train_v2_folds.py --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 9 \
  --lr-encoder 8e-6 --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --folds 0 --seed 2026 \
  --meta 1 --lr-schedule onecycle --window-mil 0 --xv-lq anchor --xv-lq-join add --ema-decay 0.999 --out models/<arm>
```
New flags to add (names proposed): `--series-set {slots,all}`, `--series-cap 8`, `--factor-lora-r 8`,
`--factor-lora-alpha 16`, `--factor-lora-lr 1e-4`, `--factor-lora-lr-ratio 16`.

## 4. Work items

### 4.1 Series tags — `src/dualstage/series_tags.py` (new)
- One function used by training and deploy: series headers → `(plane_id 0..2, contrast_id 0..3)`.
- Writes `cache/series_tags_v1.csv` (series uid, study, plane, contrast, weight, fatsat, TR, TE, n_slices).
- Acceptance: 24,371 rows, no nulls; group counts equal the table in §2.

### 4.2 Cache with every series (CPU lane)
- Layout: one row per **series**, not per (study, slot): `(24371, 24, 336, 336)` uint8 ≈ 66 GB (823 GB free), same
  decode, same 130 mm crop, same slice band 0.2–0.8, same `K_CACHE` 24 as `cache/dualstage_24sl_336px`.
- Side tables: `study_series.npy` `(4407, 14)` series-row index, −1 padded (max series per study is 14);
  `n_distinct.npy`, `slot_meta.npy` per series; tags from 4.1.
- Builder: extend `src/dualstage/cache_memmap.py` (it already decodes through `rsna_baseline`).
- Acceptance: the 20,130 series already cached are **byte-identical** to their rows in the existing cache.
- The right-sagittal `n_distinct` bug (memory `n-distinct-right-sagittal-bug`) is kept as is, for comparability.

### 4.3 Geometry for every series
- `xview.XviewGeometry.from_manifest` reads `cache/lift3d_manifest`, which holds only the 20,130 slot series.
  Extend the manifest build to all series and key poses by series row instead of `(study row, slot)`.
- Series without usable geometry keep their pixels and get `ok = False`, exactly as today. Log the count.

### 4.4 Data path — `src/dualstage/v2data.py`, `scripts/train_v2_folds.py`
- `load_triplets` indexes the cache by series row. The model input stays `(B, S, K, 3, H, W)` + `present (B, S)`,
  now with `tags (B, S, 2)`. S is the largest series count in the batch.
- Training: at most `--series-cap 8` series per study per step (uniform sample when a study has more: 279 studies
  have 9–14). Slot dropout p=0.2 stays, as in zorse. Evaluation uses every series.
- Parity mode `--series-set slots`: the new loader restricted to the old six-slot series, slot identity kept.
  Acceptance: `zorse-f0/fold0/best.pt` evaluated through it reproduces **0.8778**.

### 4.5 Series identity — `src/dualstage/v2model.py`, `src/dualstage/queries.py`
- `StudyNetV2.slot_emb (6, d)` → `plane_emb (3, d) + contrast_emb (4, d)`, summed per series.
- `LabelQueries.slot_emb` (on the keys) the same way; remove its hard check on 6 slots.
- Base readout: today a masked mean over slots. New: mean within each (plane, contrast) cell, then mean over the
  cells present. 2,003 study-cells hold two or more series (1,954 pairs, 49 with 3+); this stops them counting twice.
- Anchored queries: no change. They attend over all tokens by position.

### 4.6 Grouped adapters — `src/dualstage/lora.py` (new class `FactorLoRALinear`)
- Wraps `qkv`, `proj`, `fc1`, `fc2` of the 9 trainable blocks (blocks 3–11). The base weight **stays trainable**
  (zorse fine-tunes it at 8e-6); the existing `LoRALinear` freezes it, so this is a new class.
- `out = base(x) + s · (B_plane[p] + B_contrast[c]) · (A · x)`, `A` shared `(r, in)`, each `B` `(out, r)`, zero-init,
  `s = alpha / sqrt(r)`. `OTHER` contributes no contrast `B`.
- Computed per row in one batched einsum (each triplet row carries its series' tags). About 3.4 M new parameters
  (9 blocks × ~375 k) against zorse's 63.8 M trainable.
- **Checkpointing trap** (memory `stateful-adapter-checkpointing`, cost us `viscacha`): the tags must travel as an
  argument into the checkpointed call in `_encode`'s block loop, never sit as module state.
- Starting values, not tuned: r 8, alpha 16, lr 1e-4 for `A`, ×16 for `B`.

### 4.7 Smoke tests before any scored run (CPU or a few GPU seconds)
1. Step-0 identity: with adapters on, logits equal the adapter-free model's on one batch.
2. Gradients with grad-checkpointing on equal gradients with it off, with the production flags.
3. After 20 steps `‖B‖ > 0` for all six groups.
4. One study with 14 series runs through train and eval paths.

### 4.8 Deploy (only after an arm passes 5 folds)
- `infer_v2.py`, `xview_deploy.py`, the submission kit: slot map → series list, tags from test headers.
- Cost: 24,371 / 20,130 = ×1.21 forwards. zorse ×5 goes from 30 units (~1.8 h) to about 36 units (~2.2 h).

## 5. What to report for each arm

- Fold-0 best epoch, best val, last val, curve shape, train AUC; overall / hard / typical; per label.
- **Stratified by whether the study gained series**: 2,217 studies gain at least one, 2,190 gain none. A gain
  concentrated in the first group is the mechanism working; a uniform gain points at the extra parameters.
- Adapter diagnostics per epoch: `‖B‖` per group, cosine between group deltas, `‖ΔW·x‖ / ‖W·x‖`.
- Wrong-tag probe at eval: give every series another group's adapters. If the score does not move, the adapters
  are not being used, and that is a plumbing finding, not a verdict on the idea.
- `report.html`, LEADERBOARD, EXPERIMENTS, eval-explorer registration, as for every run.

## 6. Ladder

Fold 0 ≥ +0.004 over 0.8778 → folds 0 and 2 → all five folds → solo submission to measure the local→LB offset
before any blend weight (the user decides on submissions). Folds 0 and 2 are the two extreme folds (memory
`two-fold-overread`), so their agreement is not replication; the 5-fold result is the first that counts.

The first run of each arm is a plumbing test. Before any negative reading: the `nn-forensics` checks, and at
minimum a rank sweep (4 / 16) and an adapter-lr sweep on `zebu`.

## 7. Prior evidence that must travel with this plan

From `NEXT_STEPS_variable_input.md` §7–8 (Gate #0, fold 0, one series withheld at inference from trained models):

| withheld | mean-pooled model | max-pooled model |
|---|---|---|
| AX_FLUID_FS | −0.0133 | −0.0120 |
| COR_FLUID_FS | −0.0129 | −0.0130 |
| SAG_FLUID_FS | −0.0023 | −0.0062 |
| SAG_FLUID_NOFS | −0.0032 | +0.0004 |
| COR_T1 | −0.0032 | −0.0019 |
| SAG_T1 | −0.0026 | +0.0002 |

- Trained models lean little on the non-FS series. Of the 4,241 dropped series, 1,176 are second fat-suppressed
  fluid series, the type the models rely on most; that is the best-supported part of the extra input.
- Caveat from that doc: this measures how much a trained model relies on a series, not how useful the series could
  be to a model built to use it. The non-FS adapters here are one such attempt.
- Count note: that doc split the 4,241 as 2,033 duplicates / 2,208 no-slot (public CSV flags). Re-running the real
  slot rule on headers gives 1,820 that lost a tie-break / 2,421 with no slot. Totals agree.

## 8. Open questions

- Whether the shared encoder under-serves the non-FS series at all. If not, `zebu` will be flat and the value sits
  in `reedbuck`.
- Whether second series of the same type are near-duplicates. Only 40% share the kept series' weighting and 30% its
  echo time, which suggests not, but it is untested.
- Peak GPU memory with up to 8 series per study at batch 4 (worst case 128 triplet forwards per step against 96
  today). Measure in the smoke run; drop `--series-cap` to 7 if needed.
- Contrast mis-tag rate from the TR/TE fallback.

## 9. Order of work

1. 4.1 tags and 4.6 adapters + 4.7 smoke tests → `zebu` fold 0 when the GPU frees.
2. In parallel on CPU: 4.2 cache, 4.3 geometry.
3. 4.4, 4.5 + parity check (0.8778 reproduced) → `reedbuck` fold 0, then `tapeti` fold 0.
4. Ladder (§6) on whichever arms clear the bar.
