# Next steps — pilkwang baseline reproduction

State at 2026-08-14: code restructured and fingerprint-verified (20/20 members), label
pipelines reproduced, OOF registered as `kernel-baseline-oof`, hard cohort frozen.
Blocked only on the 247 GB competition download (background task, ~1.5 h remaining at 20%).

## When the download completes (automatic notification)

1. `cd /kaggle/input/competitions/rsna-knee-abnormality-detection && unzip -q rsna-knee-abnormality-detection.zip && rm rsna-knee-abnormality-detection.zip`
   (needs ~250 GB free during extraction; was 1.2 TB free at check)
2. Sanity: `train_series/` ~4407 study dirs, `test_series/` 3 study dirs, CSVs already present.

## Scored-run reproduction (inference path — the run Kaggle would score)

- GPU is fully occupied by the user's job (31 GB/32.6 GB, 100%). Run on CPU:
  `cd outputs && CUDA_VISIBLE_DEVICES= uv run python ../scripts/run_baseline.py`
- Expected: finds the weights package, decodes the 3 example test studies at 336px/12sl,
  fingerprint-checks all 20 members, writes `submission.csv` (rank mean). CPU cost is small
  (3 studies); the heavy cost at scoring time is the 1300-study decode.

## Training-path reproduction (optional, GPU + hours)

- `main()` with the weights dataset NOT mounted (move `/kaggle/input/datasets/rsna-knee-weights`
  aside or run in an env without it) trains the r224-vs-r336 comparison: cache decode of all
  4407 studies (~24 GB RAM budget, honours /proc/meminfo), 10 epochs each. Only when the GPU
  is free. The full 20-member package was trained over many such runs (60 epochs per member per
  manifest) — reproducing the *package* from scratch is a multi-day campaign, not one run.

## Follow-ups worth doing after repro

- Compare our `run_baseline.py` submission on the 3 example studies against a fresh Kaggle run
  of the original notebook (same inputs) if exactness beyond the fingerprint check is wanted.
- Build our own fold file grouped by report-text hash (kernel's rule) before any new training.
- `merge_gain.npz` (ours vs imported member predictions) — inspect for ensemble-diversity signal.
