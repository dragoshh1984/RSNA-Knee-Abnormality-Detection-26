# RSNA Knee Abnormality Detection 2026 — team Kakapo final submissions

Kaggle code competition: per-study probabilities for 12 knee findings from multi-series knee MRI (DICOM),
scored by macro ROC AUC against radiologist image reads. Report text exists at train time only.

`main` holds only the code behind our two final submissions. The full research history (every arm,
leaderboard, experiment journal, notes, viewers, ~250 notebooks) is on the **`dev`** branch.

## The two final submissions

| submission | what it is | public | private | runtime units (T4x2) |
|---|---|---|---|---|
| **TAKAHE-QUAD** (57459366) | rank blend: matuku x5 one k16 view 0.45 + takahe x5 k6 0.15 + potto x5 k6 0.25 + galago x5 k6 0.15 | 0.952 | 0.939 | 250 |
| **MATUKU-X5-K16** (57405550) | matuku x5 solo, one k16 view | 0.950 | 0.933 | 160 |

Notebooks: `outputs/kaggle_submission/notebook_takahequad/`, `outputs/kaggle_submission/notebook_matukux5k16/`.
Both call `dualstage.kaggle_v2.predict_systems(...)` → `blend_systems(...)` → `write_submission_from_rank(...)`.

## Systems (all `design: v2`, trained with `scripts/train_v2_folds.py`, 5 report-hash folds, v2/JEV mix labels)

| system | recipe | 5-fold CV (local labels) | hard / typical |
|---|---|---|---|
| matuku | CoAtNet-RMLP-2 @384 (in12k) + anchored 3D finding queries, EMA, slice jitter ±3, grouped series adapters (factor-LoRA r8) | 0.8823 ± 0.0090 | 0.730 / 0.896 |
| takahe | DINOv2-B all-in-one: window-MIL + anchored queries + ROI-grid head + ViT-Adapter, adapter lr 1e-5, jitter, mirror reorder, EMA | 0.8787 ± 0.0075 | 0.723 / 0.891 |
| potto | DINOv2-B window-MIL + subset distillation + EMA | 0.8715 ± 0.0089 | 0.712 / 0.885 |
| galago | DINOv2-B window-MIL (mlp head, top-32 → max) | 0.8632 ± 0.0079 | 0.702 / 0.873 |

Every hyperparameter of each run is in `models/<system>-cv5/config.json` (per-fold curves and scores beside it).
Local CV scores agreement with report-derived labels; the leaderboard ran ~+0.065 above it.

## Pipeline

1. **Caches** — `uv run python -m dualstage.cache_memmap --out cache/dualstage_24sl_336px`, then
   `scripts/extract_slot_meta.py`, `scripts/compute_distinct_slices.py`, `scripts/lift3d_manifest.py`
   (DICOM geometry for the anchored queries).
2. **Train** — `scripts/train_v2_folds.py` per fold with
   `--train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv`; folds from
   `cache/folds_k5_reporthash.csv`. Merge folds with `scripts/wmil_merge_folds.py`, register with
   `scripts/register_folds.py`.
3. **Package** — `scripts/package_v2_weights.py --run models/<system>-cv5 --system <system>` → one Kaggle
   dataset per system; verify with `scripts/verify_v2_package.py`.
4. **Code dataset + notebooks** — `scripts/make_v2_submission_kit.py` (zips `src/` into
   `dragoshh1984/rsna-knee-code`).

Data: `data/` → `/kaggle/input/competitions/rsna-knee-abnormality-detection/` (not in git). Weights and caches
are not in git either (`.gitignore`).

Environment: `uv sync` (see `pyproject.toml`).
