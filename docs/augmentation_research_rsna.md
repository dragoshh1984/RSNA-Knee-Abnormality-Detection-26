# Augmentations in top solutions of past RSNA Kaggle challenges (researched 2026-09-11)

Scope: every RSNA challenge on Kaggle since 2018, top-10 placings where a write-up or code with augmentation
detail was reachable. Kaggle discussion pages often do not render outside a browser, so coverage is partial;
"not found" means the details were not retrievable, not that none were used.

| challenge (modality) | place | augmentations (params where given) | TTA |
|---|---|---|---|
| Lumbar spine 2024 (MRI, multi-series) | 1 | ShiftScaleRotate(shift 0.1, scale ±0.1, rot 20, p=0.5); RandomBrightnessContrast p=0.25; random shift of coordinates ±10 px and slice index ±2 ("crucial") | — |
| Lumbar spine 2024 | 2 | heavy augs; flip sequence order; combine L/R sides from different sequences; manifold mixup on embeddings | 9 rotations |
| Lumbar spine 2024 | 3 | RandomBrightnessContrast, Blur, Distortion, ShiftScaleRotate, CoarseDropout, Mixup (optional) | flip axial |
| Lumbar spine 2024 | 7 | not detailed | hflip sagittal / vflip axial |
| Lumbar spine 2024 | 14 | CLAHE preprocessing; no augs listed | — |
| Intracranial aneurysm 2025 (CTA/MRA) | 2 | nnU-Net default (rotation, scaling, noise) + L/R flips with label swap | 8× incl. L/R flip + swap |
| Intracranial aneurysm 2025 | 5 | RandomResizedCrop(scale 0.5–1); ShiftScaleRotate(rot 15, p=0.5); one of Motion/Median/Gaussian blur or GaussNoise p=0.5; CLAHE p=0.5; HSV + RandomBrightnessContrast p=0.5; HFlip with L/R label remap (+~0.01) | — |
| Intracranial aneurysm 2025 | 6 | ShiftScaleRotate (scale 0.1–0.2, shift ≤0.2, rot 5–45 by strength); H/V flips with label permutation; RandomGamma(50–150) or RandomBrightnessContrast(0.1, 0.2) p=0.25–0.5; Motion/Gaussian blur p=0.25; ElasticTransform p=0.25–0.5 | — |
| Intracranial aneurysm 2025 | 9 | YOLO mixup 0.4, mosaic 0.4; shared 2D affine per volume (rot/scale/translate) | — |
| Abdominal trauma 2023 (CT) | 1 | Perspective p=0.5; H/V flip p=0.5; Rotate ±25 p=0.5 | — |
| Abdominal trauma 2023 | 2 | HFlip, ShiftScaleRotate, colour, blur, ElasticTransform; **CutMix p=0.5 (2D), p=1.0 (crop models)** | — |
| Abdominal trauma 2023 | 14 | independent x/y/z flips p=0.5; rot90 p=0.25; rotation 0–45°; histogram shift p=0.05; gamma 0.5–2.5 p=0.05; 3D coarse dropout p=0.1 | 4× flips |
| Cervical spine 2022 (CT) | 1 | **mixup** on images + targets | — |
| Cervical spine 2022 | 3 | one crop box and the same augmentation across all slices of a study (params not public) | — |
| Pulmonary embolism 2020 (CT) | 2 | RandAugment; random 448 crop of 512 | centre crop |
| Intracranial hemorrhage 2019 (CT) | 1 | ShiftScaleRotate; random resized crop; HFlip | — |
| Breast cancer 2023 (mammo), Pneumonia 2018 (CXR), Brain tumor 2021 (MRI) | top | not retrievable | — |

## Prevalence (16 solutions with details)
- Affine / rotate / shift-scale-rotate: ~11 (rotation typically 15–45°, scale 0.1–0.2, shift 0.1–0.2). Ours: rot 8°, zoom 0–8 %, shift 5 %.
- Flips (with anatomical label swap when laterality matters): ~9. Ours: none; mirror + medial/lateral swap measured null on the CLS family (+0.0018, 3 folds) — never on window-MIL.
- Brightness / contrast / gamma: ~7. Ours: multiplicative ±10 % only.
- Blur / noise: ~5. Ours: none.
- Elastic / distortion / perspective: ~5. Ours: none.
- Random (resized) crop: ~4. Ours: zoom-in only.
- Mixup family (pixel, manifold, YOLO): ~4. Ours: implemented, never measured.
- Coarse dropout: 2. Ours: measured flat on the baseline family.
- CutMix / mosaic: 2.
- A recurring design rule: apply the SAME geometric transform to every slice of a volume (cervical 3rd, aneurysm 9th).

## Queued screen (folds 0,2, window-MIL best recipe, one change each) — order by prevalence and fit
1 aug-affine-strong · 2 aug-intensity05 · 3 aug-mirror05 · 4 aug-mixup04 · 5 aug-elastic05 · 6 aug-erase025 · 7 aug-cutmix05.
Script `outputs/smoke_runs/gpu_lane_aug.sh`; every arm scored on old and new labels.

Sources: Kaggle write-ups for lumbar 2024 1st/3rd/7th/14th, aneurysm 2025 2nd/5th/9th, PE 2020 2nd, ICH 2019 1st;
GitHub: brendanartley/RSNA-2024-Competition, TheoViel/RSNA-Intracranial-Aneurysm (transforms.py),
Nischaydnk/RSNA-2023-1st-place-solution, TheoViel/kaggle_rsna_abdominal_trauma,
gunesevitan/rsna-2023-abdominal-trauma-detection, darraghdog/RSNA22; zenn.dev article on cervical 2022 1st place.
