# RSNA Knee Abnormality Detection 2026

Kaggle code competition: predict per-study probabilities for 12 knee abnormalities from multi-series
knee MRI (DICOM). Metric: macro ROC AUC. Radiology report text is available at **train time only**;
only a small subset of training studies carry explicit labels.

- **Operating rules / evaluation contract**: `CLAUDE.md` (read first)
- **Competition docs**: `docs/competition_overview.md`, `docs/dataset_description.md`
- **Data**: `data/` → `/kaggle/input/competitions/rsna-knee-abnormality-detection/` (247 GB)
- **Results**: `LEADERBOARD.md` (scores) · `EXPERIMENTS.md` (journal)
- **Viewers**: `bash scripts/start_servers.sh` → eval explorer at http://localhost:8871/eval_dashboard/
  (auto-started by the Claude SessionStart hook). Register runs under `models/<run>/` per the
  contract in `CLAUDE.md`, then `uv run python scripts/build_manifest.py`.
- **Jobs**: `uv run python monitor.py [--watch]`
- **Next experiments**: `docs/VARIANTS_round1.md` — five designed-but-not-launched arms
  (coverage/extent, coverage/density, coarse dropout, slot dropout, resolution), with the
  agreed decision rule and exact commands.
- **Baseline**: `src/rsna_baseline/` — verbatim restructuring of the Kaggle kernel
  `pilkwang/rsna-knee-baseline-v1` (map: `docs/baseline_kernel_map.md`). Run it with
  `uv run python scripts/run_baseline.py`; label extraction alone with
  `uv run python scripts/extract_report_labels.py`.

Layout: `src/` code · `configs/` run configs · `scripts/` entrypoints/tools · `tests/` ·
`models/<run>/` registered runs · `cache/` derived artifacts (folds, label sets, hard cohort) ·
`outputs/` logs · `agents/campaigns/` ml-campaign state.
