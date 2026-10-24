# NEXT_STEPS_raptor_reading — port the 0.949 notebook's data reading onto zorse

Written 2026-10-10. **Status 2026-10-11 00:1x: implemented, smoke-tested on CPU, queued as `outputs/kouprey/queue_v32.sh`
(waits for queue v31 / serval to exit — user: screens go after the WHOLE queue).**

Done:
- **Step 0 audit** (CPU): 0 MONOCHROME1 series (no inversion bug). Our 20–80 % band reads median 19 distinct slices
  (~60 % of the stack) vs 29 (~92 %) for 2–98 % @ 32. Empty slots that a same-plane unused series could fill:
  SAG_FLUID_FS 282/288, COR_FLUID_FS 193/197, **AX_FLUID_FS 64/64** — logged as a candidate, slot rules unchanged.
  zorse's trainer uses no `pos_weight`.
- Flags (defaults preserve behaviour): `cache_memmap --band LO HI`; `lift3d_manifest.py --band --cache-slices --crop-mm`;
  `train_v2_folds.py --mirror-swap 0|1` (0 = no label swap) and `--eval-mirror 1` (plain + mirror mean, eval-ckpt only,
  refused for xview arms). `lift3d.manifest.band_indices` now reads CACHE_SLICES at call time.
- Caches: `cache/dualstage_32sl_336px_band0298` (+ manifest `cache/lift3d_manifest_32sl_band0298`, mean 28.6 distinct)
  and `cache/dualstage_32sl_336px_band0298_crop140` (+ manifest `..._crop140`); slot mask and uid order identical to
  the 24-slice cache, `slot_meta.npy` copied from it.
- Labels: `cache/labels_mix3/` (v2 + JEV + stevenleehans v4_blend; 2-way mix reproduced from sources to 1e-16).
- **User decisions 2026-10-10:** `uakari` runs on **window-MIL** (anchored queries are positional by design and a
  no-swap mirror fights them); label mix `mazama` runs **last**; OAI excluded.
- `saki` is the **140 mm half** of Raptor geometry only. 392 px is blocked by `IMG = 336` hard-coded in
  `dualstage/xview.py`, `lift3d/lift.py`, `lift3d/window_coords.py`, `lift3d/manifest.py` and the deploy path.
- **2026-10-12 — 2–98 window and 392 px caches** (24 sl, band 20–80 %, 130 mm, strict slots; deploy parity byte-exact):
  - `cache/dualstage_24sl_336px_win0298` + `cache/lift3d_manifest_win0298`: opt-in rule `intensity_pct="2-98"`
    (`config.RULES_OPT_IN`, `dicom_read.intensity_percentiles`, `cache_memmap --intensity-pct`), recorded in
    meta rules, so packages carry it to `adopt_config_globals`/`read_slot` on Kaggle.
  - `cache/dualstage_24sl_392px` + `cache/lift3d_manifest_392px` (`cache_memmap --img 392`, `lift3d_manifest --img 392`).
    xview token geometry reads the grid from the manifest's `img` (`xview.set_image_size`; deploy from the adopted
    pixel group). Trainer: `--encoder-img 392` until train_v2_folds reads img from the cache meta.
    `lift3d/lift.py`, `window_coords.py`, `slice_cache.py` (3D/kouprey paths) are still 336-only.
  - `cache_memmap --drop-page-cache` writes with pwrite + FADV_DONTNEED (same bytes; for builds next to training).

Sources (read 2026-10-10):
- Discussion 746792 (nartaa, "Reaching 0.949 with one CoAtNet"): `outputs/kaggle_discussions/746792.md`.
- Its scored inference notebook `nartaa/rsna-knee-0949-anatomical-mirror` (pulled to the session scratchpad;
  inference code only, training not included).
- The public training recipe it is built on (dreaddevelopment "Raptor"):
  `outputs/kaggle_discussions/notebooks/dreaddevelopment_knee-mri-training-the-twelve-finding-model/`.

**Excluded by the user (2026-10-10): OAI external data**, eligibility still uncertain. That was their largest
single step (+0.005 LB), so it is NOT part of this plan. Their 0.948→0.949 rows after OAI are what we port.

Promotion work always runs first (CLAUDE.md, 2026-10-07).

---

## 1. In plain words

Their model and ours differ less in the network than in **what we feed it**. Three differences stand out:

1. **We throw away the outer 40 % of every series.** Our cache keeps slices from 20 % to 80 % of the stack;
   they keep 2 % to 98 %. Their own notes say the outer slices are where the collateral ligaments and the
   lateral meniscus sit, and cutting them cost accuracy on exactly those findings.
2. **We look at far fewer windows.** At eval we score 6 triplets per series (≤ 36 per study); they score
   every window position, 94 per study. Dropping them from 94 to 24 cost **−0.006 LB**.
3. **They average the plain view with an anatomical mirror** (+0.001 LB). We refuse flip TTA by design,
   and our one mirror experiment used a label swap that is probably wrong.

## 2. Side-by-side (measured from code, file:line in the 2026-10-10 trace)

| aspect | 0.949 notebook (Raptor lineage) | zorse | gap? |
|---|---|---|---|
| backbone | CoAtNet `coatnet_rmlp_2_rw_384`, full fine-tune | DINOv2-B, last 9/12 blocks, EMA 0.999 | family |
| slots | 5: SAG fluid 26, SAG non-fluid 22, COR fluid 18, COR other 12, AX 18 = **96 slices** | 6 slots × **24** cached (`cache/dualstage_24sl_336px`) | — |
| slot fallback | plane match, fluid preferred, else **any series of that plane** | plane + fatsat + fluid must all match, **no fallback** → empty slot (`slots.py:8-46`) | **yes** |
| slice span | **2 %–98 %** of the sorted stack | **20 %–80 %** (`dicom_read.py:167-170`) | **YES** |
| slice order | IOP×IPP normal projection | same (`dicom_read.py:122-142`) | no |
| in-plane FOV | **140 mm** centre crop by pixel spacing | **130 mm** centre crop (`dicom_read.py:221-227`) | small |
| cache resolution | **384** native | 336 | yes |
| intensity window | 2–98 percentile **per series** | 1–99 percentile per series (`:229-238`) | small |
| MONOCHROME1 | inverted (`a.max() - a`) | **not handled** (no grep hit) | **check** |
| window = | 3 consecutive cached slices | 3 consecutive cached slices (`v2data.py:54-57`) | no |
| train windows | 12 random per study, anywhere | 4 per slot, linspace + jitter ±1 (`v2data.py:24-32`) | — |
| eval windows | **94 = every position** | **6 per slot, ≤ 36** | **YES** |
| augmentation | intensity ×(1±0.1) only, **no flips** | rot ±8°, zoom 1–1.08, shift ±5 %, intensity ±10 %, slot dropout 0.2, slice jitter ±1 | — |
| laterality | not normalised (training sees both knees) | all knees mirrored to left at cache + test (`laterality.py:7-18`) | design |
| TTA | plain + **anatomical mirror**, probability mean, no label swap | none for anchored members; flip refused (`infer_v2.py:172-174`) | **yes** |
| inference crop | native 320 px centre crop from 384, no resize | none | LB 0.000 for them |
| weight averaging | mean of 3 val-selected epochs | EMA 0.999, val-selected epoch | similar |
| labels | report soft labels + stevenleehans + pilkwang + JEV | v2 (zorse); mix v2+JEV (gelada, indri) | **partly** |
| loss | BCE with `pos_weight` from RSNA labels | soft BCE (no pos_weight — verify) | check |

## 3. What our own history already says (do not re-learn it)

- **Band 0.20–0.80 → 0.05–0.95 was −0.0134, 0/5 folds** (`v1a-extent-12sl-band0595`, baseline family,
  EXPERIMENTS.md:1118). But it kept **12 slices** per series, so widening the band halved slice density.
  Raptor widens **and** keeps density near native (26 of a ~30-slice series). The untested formulation is
  wide **and** dense.
- **Mirror + medial/lateral label swap: +0.0018, 3 folds, null** (`v2base-mirror05`). Memory
  `laterality-normalisation` flags that swap as backwards: a mirrored left knee is a real right knee whose
  medial meniscus is still medial. Raptor's mirror TTA swaps nothing. **The no-swap mirror was never run.**
- **CROP_MM 130→95 (tighter) was −0.0025** (`v2base-crop95`, 1 fold). Raptor goes the other way (140 mm).
- **k-only TTA (k 10 ⊕ 6)** was +0.0015 on fold 0 and +0.001 LB on four systems: more windows transfers.
- Resolution was a lever in the baseline family (224→336 +0.002…+0.009, 448 +0.0021).

## 4. Experiments — local, fold 0 first, then the ladder

**Control for every training arm: `gelada`** (zorse fold-0 recipe on the mix labels, fold-0 holdout
**0.8796** on v2) — mix-trained per the 2026-10-10 rule. Evaluate on v2 + gold only. Report train /
fold-0 / hard / typical, per-label AUC (MCL, Lateral Meniscus and Fracture are the labels the band change
should move), curve shape and best epoch. Ladder: ≥ +0.004 over control → folds 0,2 → 5 folds →
promotion chain. A miss within ~2× the noise floor is inconclusive, not dead.

### Step 0 — CPU audit, no GPU (do first; may find plain bugs)
Header and cache scan, no training:
- count selected series with `PhotometricInterpretation == MONOCHROME1` or a VOI LUT. Any hit = those
  series are intensity-inverted in our cache, train and test alike.
- count studies/slots left **empty** by our strict slot match that Raptor's plane-only fallback would fill.
- fraction of native slices per series inside 20–80 % vs 2–98 % (how much we drop, by plane).
- confirm whether our soft BCE uses `pos_weight`.
Output a short table into EXPERIMENTS.md. If MONOCHROME1 or empty-slot counts are non-trivial, fixing
them becomes its own arm ahead of the rest.

### E1 `kulan` — dense eval windows (inference only, no training)
Re-score the **existing** gelada and zorse fold-0 checkpoints with k_eval ∈ {6, 10, 16, all distinct (≤ 24)}
per slot. Zero training cost; directly answers "are we under-reading at test time". Cost check before any
submission: k_eval=24 is 4× the triplets of k=6 → a ×5 solo ≈ 5 × 24 × 0.059 h ≈ **7.1 h** (inside the 9 h
cap; not affordable inside a TRI blend). If it pays locally, the next variant trains with matching k_train.

### E2 `tolai` — wide and dense slice band (cache rebuild + fold-0 train)
New cache: band **0.02–0.98**, `k_cache` 32 (≈ every native slice of a median-30 series), 336 px, 130 mm.
Size ≈ 4407 × 6 × 32 × 336² ≈ **96 GB** (718 GB free 2026-10-10). k_train 6 per slot, k_eval all.
Everything else = gelada. Must also be rebuilt identically in the deploy path (`build_cache` at test).
Read-out: overall plus MCL / LM / Fracture per-label deltas — the mechanism predicts gains there first.

### E3 `uakari` — anatomical mirror, no label swap (train aug + TTA)
- Fix/add a `mirror_bag` mode with **no label swap** (sagittal: reverse slice order; coronal/axial: flip
  width — exactly the notebook's `_mirror_tri`), p = 0.5. Mirror the per-token 3D geometry too (x → −x in the
  knee frame) so the anchored queries stay consistent; this is why `infer_v2` refuses pixel TTA today.
- Allow a `mirror` TTA view for anchored members; average probabilities.
- Read out **three** numbers from one training run: no-TTA, mirror-TTA, and the trained control without
  mirror aug + mirror TTA (= gelada) to show TTA on an un-augmented model is out-of-distribution.
- nn-forensics: smoke-test that mirror(mirror(x)) = x and that token coordinates flip with pixels.

### E4 `saki` — Raptor geometry: 140 mm FOV at 392 px (cache rebuild + fold-0 train)
DINOv2/14 at 392 = 28×28 tokens over 140 mm = **5.0 mm/token** vs zorse's 5.42 — wider field and finer
pitch at once (their recipe). ~1.4× tokens → expect ~1.5–1.8× train/infer time; price it in units before
any submission. Build on top of the `tolai` cache settings if E2 is positive, otherwise on 24 sl / 20–80 %.

### E5 `mazama` — label set from their recipe (training labels only)
`labels_mix3` = per-cell mean of v2, JEV, stevenleehans and pilkwang soft labels (public Kaggle datasets;
check each is a competition-allowed public source and map columns explicitly). Version it in
`cache/labels_mix3/`. Same recipe as gelada; fold-0 LB comparison exactly like the gelada/taruca test, since
label changes have shown a real local→LB gap.

### E6 `bonobo` — Raptor itself on our folds (diagnostic arm, not a zorse variant)
Their public training script (CoAtNet-rmlp-2 384, per-finding attention MIL, BCE pos_weight, 16 epochs,
bb lr 4.01e-5, head lr 1.95e-3, wd 0.0588, 12 train / 94 eval windows, top-3 epoch averaging) on **our**
report-hash fold 0 and mix labels. It answers how much of the gap is the backbone family rather than the
reading. A new family: its offset must be measured by a solo submission before it gets blend weight.

### Combined
The first arm to promote is the combination of whichever of E1–E4 pass, on zorse's recipe and mix labels
(new rare-animal name at that point), then the standard promotion chain (×5 solo → TTA → TRI).

## 5. Order and cost

| order | arm | GPU cost | needs |
|---|---|---|---|
| 0 | CPU audit | none | header scan |
| 1 | `kulan` | ~minutes per k (fold-0 eval only) | existing checkpoints |
| 2 | `tolai` | 1 fold-0 train (~zorse f0) | 96 GB cache rebuild (CPU lane, runs in parallel with 1) |
| 3 | `uakari` | 1 fold-0 train | code: no-swap mirror + geometry mirror + TTA view |
| 4 | `saki` | ~1.5–1.8× a fold-0 train | 392 px cache rebuild |
| 5 | `mazama` | 1 fold-0 train | label download + mapping |
| 6 | `bonobo` | ~3 h-class fold-0 CoAtNet train | port their trainer onto our cache/folds |

The cache rebuilds are the CPU lane and should start while `kulan` and `uakari` use the GPU.

## 6. Code that will need touching (not yet written)

- `src/dualstage/cache_memmap.py` / `src/rsna_baseline/data/dicom_read.py`: band and k_cache flags exist;
  add MONOCHROME1 handling if Step 0 finds any (train + deploy together, cache rebuild).
- `scripts/train_v2_folds.py`: `mirror_bag` no-swap mode; geometry mirror for xview tokens.
- `src/dualstage/infer_v2.py` / `kaggle_v2.py`: `mirror` view for anchored members; k_eval > 6 path.
- `src/dualstage/slots.py`: optional plane-only fallback (only if Step 0 shows empty slots matter).

## 7. What would falsify the "we under-read the data" hypothesis

- `kulan` flat at every k **and** `tolai` ≤ control on MCL/LM/Fracture → the windows and the periphery
  are not where our gap is; the remaining candidates are the backbone family (`bonobo`) and labels (`mazama`).
