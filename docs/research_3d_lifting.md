# Lifting per-slice features into one 3D patient-space representation — research brief (2026-09-12)

Question: can the 5–6 series of a study (sag/cor/ax, FS/non-FS/T1) be lifted into ONE aligned 3D
representation, so a 3D branch can run next to the 2.5D DINOv2 window-MIL?

## Measured on our data (scratch probes, not scored experiments)
- Geometry tags present: ImagePositionPatient, ImageOrientationPatient, PixelSpacing, SliceThickness,
  FrameOfReferenceUID. SpacingBetweenSlices absent → use diff of IPP·n (median 3.3–3.6 mm).
- FrameOfReferenceUID differs for every series (0/25 studies share one) — anonymisation re-mints UIDs;
  do NOT use it as an alignment test.
- Patient-space bounding-box overlap between series of one study (40 studies, 454 pairs): Cor–Sag
  median 0.76, Axi–Sag 0.79, Axi–Cor 0.80 of the smaller box; 0 pairs < 0.10. Slices within a series
  exactly parallel (max perpendicular IPP drift 0.0 mm). Obliquity vs scanner axes median 5–8°, max 36°.
- **Header geometry registers content.** Mid sagittal slice vs coronal volume resampled at the same
  patient coordinates, NMI grid search ±8 mm step 2 mm, 16 studies: best shift 0 mm in 11/16,
  2–2.8 mm in 4/16, one 12.8 mm with a flat NMI landscape (1.062→1.067). NMI at header pose 1.110 vs
  wrong-study control 1.037. Resolution of the test ≈ 2 mm; sag↔cor only.
- Our caches cannot be lifted as-is: `dualstage_24sl_336px` stores a 130 mm pixel-centre crop of 24
  slices over the 0.20–0.80 band, right knees mirrored (cor/ax flip W, sag reverse slice order);
  `wmil_windows` stores ~680 selected windows/study with no (slice,row,col). Token pitch at 336 px /
  130 mm = 5.4 mm in-plane.

## Literature
Nobody found doing exactly "2D foundation-model tokens from several oblique MRI series → patient-space
voxel grid → 3D net". Closest templates are outside MRI:
- EFM3D/EVL https://arxiv.org/html/2406.10224 — frozen DINOv2 → 64-ch, project voxel centres into each
  view, bilinear sample, mean+std over views, 3D U-Net.
- Simple-BEV https://arxiv.org/abs/2206.07959 — parameter-free "pull" sampling; lifting choice matters
  less than batch/resolution. Atlas https://arxiv.org/abs/2003.10432, ImVoxelNet https://arxiv.org/abs/2106.01178.
- BEVFormer https://arxiv.org/abs/2203.17270 (3D queries, deformable sampling); PETR
  https://arxiv.org/abs/2203.05625 (3D coordinate positional embedding on 2D tokens).
- Frozen DINOv2 inside Lift-Splat https://arxiv.org/abs/2501.08118 (+7.4 IoU, half data).
- Sparse-view CT: DIF-Net https://arxiv.org/abs/2303.06681, PerX2CT https://arxiv.org/abs/2303.05297.
- Slice-to-volume reconstruction: SVRTK, NiftyMIC, NeSVoR (INR, per-study optimisation — too slow for
  1300 test studies), SVoRT https://arxiv.org/abs/2206.10802, SIMS-MRI https://arxiv.org/html/2603.22627v1,
  NISF++ https://arxiv.org/html/2608.00752 (header pose + learned correction; cardiac, breath-hold motion).
- Knee: MRNet (late fusion, no geometry), CoPAS https://pmc.ncbi.nlm.nih.gov/articles/PMC11368947/
  (12 knee findings, cross-plane attention, no geometry, AUC 0.812), MP-ViT https://arxiv.org/abs/2505.07349.
- Kaggle RSNA 2024 lumbar: geometry used only to pick slices/crops (1st via hengck23 projection
  https://www.kaggle.com/code/hengck23/2d-to-3d-projection-for-dicom, 3rd, 11th); 3rd lists 3D-CNN under
  "didn't work"; no team fused a volume. 2D-FM-beats-3D: AnyMC3D https://arxiv.org/abs/2512.12887,
  Raptor https://arxiv.org/abs/2507.08254.
- No published ablation of geometry-lifted fusion vs 2.5D for MRI classification was found.

## Alignment viewer (Viser)
`uv run --group viz python scripts/viz_alignment_viser.py [--study UID] [--port 8090] [--host 0.0.0.0]`
(viser lives in the `viz` dependency group, not the main deps.) Places every series' slice in LPS
patient space via `src/lift3d/geometry.py` — the same module the 3D lift will sample through.
Shows all-slice outlines (bright = slices the 24-slice cache reads), the 130 mm pixel-centre model
crop, the planned 32³ @ 4.5 mm grid, a cursor that links all series to the slice through one point,
and a 2D panel resampling one series onto another's slice (checkerboard / magenta-green) with an
NMI shift search. Module smoke: pixel→patient→index round trip 8e-6 px; header-pose NMI 1.077 vs
15 mm shift 1.055 vs slice-shuffled 1.021 on study …817260.

Recorded walkthrough: `scripts/record_alignment_video.py --study UID` (own viewer on :8091 + headless
Chrome, `camera.get_render` frames → ffmpeg). `outputs/viz/alignment_93805727.mp4` — hard-cohort study
…21593805727, 6 series, 10 report_labels_v2 YES; NMI header vs best shift at mid slice: SAG↔COR 1.192 /
1.192 (0.0 mm), COR↔AX 1.361 / 1.366 (1.0 mm), AX↔SAG 1.275 / 1.294 (1.4 mm).

## Laterality in 3D (proposed, not yet implemented)
The 2D rule (`normalise_laterality`: cor/ax horizontal flip, sagittal slice-order reversal, study-level
side from `lat_of`) IS the patient-x mirror `M = diag(-1, 1, 1)` written per plane, exact for series whose
in-plane/normal axes are aligned with x (obliquity median 5–8°, max 36°). For the 3D branch: keep the
same study-level side decision (reuse `lat_of` output, do not recompute), give every token its ORIGINAL
pre-flip patient coordinate, then apply `M` to coordinates for right knees. A flipped-image token at
column j is placed at `M·P(row, C-1-j)`; a reversed sagittal slice k' at `M·P(S-1-k')`. Both branches then
see left-convention knees and agree geometrically; unresolved-side studies stay unmirrored in both.

## Mechanism (for our case: exact geometry, no depth ambiguity)
pixel→patient: `P = IPP_s + col·Δc·r̂ + row·Δr·ĉ`; patient→series: `col = r̂·(P−IPP_0)/Δc`,
`row = ĉ·(P−IPP_0)/Δr`, `s = n̂·(P−IPP_0)/gap`, `n̂ = r̂×ĉ`.
Grid in the sagittal series' own axes (knee frame), laterality = one mirror of the grid.
Per voxel, per slot: bilinear in-plane sample of the token map, through-plane weight by distance to the
nearest slice plane (cut at ~gap/2), validity mask; channels = slot blocks + masks + coverage count.
