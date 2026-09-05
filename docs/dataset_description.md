# RSNA Knee Abnormality Detection — dataset description

Source: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/data (fetched 2026-08-14)

Knee MRI studies annotated for twelve common findings: ligament and meniscus injuries, three
compartments of osteoarthritis, joint effusion, synovitis, Baker's cyst, bone contusion, and
fracture. Each study is a collection of individual MRI sequences (DICOM series) from a single
scanning session. Task: predict the per-study probability of each of the twelve findings.

Studies come from a diverse international mix of imaging sites and span a wide range of scanners,
protocols, and populations. **Only a small subset of training studies carry per-condition labels.**
The original radiology report text is provided, from which labels for the remaining studies may be
derived.

## Files

**train.csv** — one row per training study.
- `StudyInstanceUID` — unique study id; matches folder under `train_series/`.
- `Report` — free-text radiology report; may be in any of several languages.
- Twelve binary labels (0/1): `ACL` (anterior cruciate ligament injury), `MCL` (medial collateral
  ligament injury), `Medial Meniscus` (tear), `Lateral Meniscus` (tear), `Medial OA` (medial
  tibiofemoral osteoarthritis), `Lateral OA` (lateral tibiofemoral OA), `PF OA` (patellofemoral OA),
  `Effusion`, `Synovitis`, `Baker's` (cyst), `Contusion` (bone bruise), `Fracture`.

**train_series.csv** — one row per training series (a single MRI acquisition; each study has several).
- `StudyInstanceUID`, `SeriesInstanceUID` (matches folder under `train_series/<study>/`).
- `Fluid_Sensitive` — 1 if sequence emphasizes fluid signal (T2, PD, STIR, …).
- `Fat_Suppression` — 1 if fat suppression applied. Correlated with Fluid_Sensitive but not
  equivalent per case.
- `Anatomical_Plane` — `Sagittal`, `Coronal`, or `Axial`.

**train_series/** — training DICOMs: `train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm`,
one file per slice. Series typically 20–45 slices (median 30), long tail to a few hundred.

**test.csv** — example file with three study IDs from the public test set; replaced with real test
data during scoring. ~1300 studies in the test set. **`Report` is NOT provided at test time.**

**test_series.csv** — same schema as train_series.csv for the example test studies; replaced during
scoring.

**test_series/** — example test DICOMs, same layout; replaced during scoring.

**sample_submission.csv** — valid submission with all labels 0.5.

## Distribution notice

Prevalence of abnormalities is not guaranteed to match across training, public leaderboard, and
final evaluation datasets.

## DICOM notes

Intensities, orientations, and resolutions vary across series and studies. Mixed transfer syntaxes:
uncompressed Explicit VR Little Endian, JPEG Lossless, JPEG 2000, Implicit VR Little Endian. Every
DICOM stripped to an allowlisted set of 86 metadata tags.
