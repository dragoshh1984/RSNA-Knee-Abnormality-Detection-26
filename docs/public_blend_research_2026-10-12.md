# Public notebook research for a public+ours blend (2026-10-12)

Scratch copies of the pulled notebooks: scratchpad/pubnb/ (session-local; re-pull with `kaggle kernels pull <ref>`).

- All top public notebooks are ONE pipeline: nartaa "Raptor" (CoAtNet-RMLP-2 @384 in12k, all-data SWA, 94 windows + L/R mirror TTA,
  LLM label blend incl. riadmohamed42 JEV + 2,399 OAI knees; 0.949 alone) + heliosli "S6" (ConvNeXt-small x4 folds, SKM-TEA-anchored
  knee-centred views from DICOM headers, own Opus report labels), per-finding rank average.
- 0.954 = Raptor 0.7 / S6 0.3. **0.956 = the same models at 0.5/0.5** (r6 and v1 manifests byte-identical) -> public-LB weight tuning.
- Best base: `heliosli/rsna-knee-blend-gold-old-dataset` (0.956 verified via bestPublicScore, all inputs public, robust per-row fallback).
  Alt: `heliosli/0-957-latest-dataset-score-in-one-click` (r7 bundle, also 0.956).
- No public notebook uses learned per-finding 3D query tokens (our anchored readout) or DINOv2 inside the blend; Raptor shares
  LORIS's backbone family and the JEV label source. => INDRI is the most decorrelated of ours.
- Runtime (projected from the 3-study rerun, unmeasured on hidden test): Raptor ~1 h + S6 ~2.9 h = ~4 h +- 1 h on 2xT4; ~4.3 h left
  under the notebooks' 8.3 h deadline. LORIS k16 (4.7 h) does NOT fit; INDRI k6 (~1.8 h single-T4) or LORIS k6 fits.
- S6 stage pip-installs timm 1.0.25 / pydicom 3.0.1 (downgrades) -> our stage must run as a subprocess and be checked on those versions.
- Insertion point: stage-3 cell of the base (`raw`, `ours` frames, `pct_on` rank, `W_RAPTOR_C` weights); output = per-finding
  percentile ranks in submission.csv.
