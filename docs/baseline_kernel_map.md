# pilkwang/rsna-knee-baseline-v1 → `src/rsna_baseline/` map

Source: https://www.kaggle.com/code/pilkwang/rsna-knee-baseline-v1 (pulled 2026-08-14; flat
extraction of the notebook kept in the session scratchpad, original `.ipynb` re-pullable by slug).

Code is **verbatim** from the notebook. The single mechanical change: the notebook's
module-level mutable globals (`IMG`, `CACHE_IMG`, `GROUP`, `CACHE_SLICES`, `N_GROUP`,
`CROP_MM`, `SLICE_BAND`, `RULES`, `ROOT`) are attributes of `rsna_baseline.config`, and every
function that read them as globals reads `config.<name>` at call time — so
`adopt_config_globals` mutation behaves identically. Import-time side effects of cells 13/14
(seeds, root discovery, cache sizing) moved to `pipeline.init()`.

| notebook cell | contents | module |
|---|---|---|
| 0 | cover-image display | dropped (notebook cosmetics; needs only the figures dataset) |
| 6 | `normalize`, `clauses`, `_rx` | `labels/text.py` |
| 7 | NEGATION / NORMALITY / UNCERTAIN / TEAR / DEGEN / INJURY | `labels/vocab.py` |
| 8 | ANAT / OA_EVIDENCE / COMPARTMENT / DIRECT / DECOY / PAIRED / OA_TARGETS | `labels/vocab.py` |
| 9 | STEM_* / SIDE_* constants | `labels/vocab.py` |
| 9 | `_distance`, `_near`, STEM_RULES | `labels/matcher.py` |
| 10 | SEV_LOW / SEV_HIGH / GLOBAL_OA / DEGENERATIVE_MARROW / TRAUMA | `labels/vocab.py` |
| 11 | `_polarity`, `_severity`, `_score_clauses`, `extract` | `labels/extract.py` |
| 11 | `_Matcher`, CONTRARY, *_MATCH tables | `labels/matcher.py` |
| 13 | all constants, RULES, SLOTS, thread caps | `config.py` |
| 14 | `log`, `find_root`, `find_dinov2`, `available_gb`, `plan_cache` | `env.py` |
| 14 | `LabelSourceError`, `find_label_table`, `label_mount_attached`, `read_labels` | `labels/loader.py` |
| 15 | header pass: `probe`, `walk`, `annotate`, laterality rules, `lat_of` | `data/headers.py` |
| 16 | `pick_slots` | `data/slots.py` |
| 19 | `cache_tag`, slice ordering (`order_slices`, legacy `_order_dominant_axis`), `read_slot` | `data/dicom_read.py` |
| 21 | `normalise_laterality` | `data/laterality.py` |
| 23 | `build_cache` (+ ORDER_CACHE in config) | `data/cache.py` |
| 25 | `SlotHead` | `models/slot_head.py` |
| 26 | `Model` | `models/model.py` |
| 28 | `build_model` | `models/build.py` |
| 30 | `fingerprint`, `check_fingerprint`, `WeightsError` | `inference/fingerprint.py` |
| 30 | `find_weights`, TTA, `window_starts`, `predict_member`, `infer_from_package`, `adopt_config_globals` | `inference/package.py` |
| 31 | `take_group`, `augment` | `train/augment.py` |
| 31 | `predict` | `train/predict.py` |
| 31 | `macro_auc` | `train/metrics.py` |
| 33 | `write_submission`, `write_benchmark_submission` | `inference/submission.py` |
| 33 | `main()` | `pipeline.py` |
| 34 | try/except guard | `pipeline.run()` |

## Inputs (all local)

- competition data → `/kaggle/input/competitions/rsna-knee-abnormality-detection/` (`data/` symlink)
- `pilkwang/rsna-knee-llm-labels` → `/kaggle/input/datasets/rsna-knee-llm-labels/`
  (`report_labels_v2.csv` — preferred label source; `api_labeler.py` — how it was made)
- `pilkwang/rsna-knee-weights` → `/kaggle/input/datasets/rsna-knee-weights/`
  (20 members `m_*.pt`, `manifest.json`, `oof.npz`, `merge_gain.npz`)
- `metaresearch/dinov2` small → `/kaggle/input/models/metaresearch-dinov2-small/`
  (a `dinov2/pytorch/base/1` copy also pre-existed; `find_dinov2("small")` picks the small one)
- figures dataset (`pilkwang-public-dataset-for-notebooks-figures`) intentionally not downloaded —
  cover image only.

## Entry points

- `uv run python scripts/run_baseline.py` — the kernel's scored run: package inference if
  weights are mounted (they are), else the two-resolution training comparison.
- `uv run python scripts/extract_report_labels.py` — lexicon label extraction standalone.

## Verification status (2026-08-14)

- 20/20 members pass their stored fingerprint through this code (max |Δ| 6.4e-06, tol 2e-3).
- Lexicon vs LLM label quality on gold-58 reproduced: 0.8138 vs 0.8700.
- Full `run_baseline.py` execution pending the image download (test_series/ needed even for
  the inference path; train_series/ for training).
