# TIPSv2 × DINOv2 fusion — resume doc (2026-09-13)

Journal: `EXPERIMENTS.md` entry "2026-09-12 — TIPSv2 × DINOv2 fusion" (phase 1 → 3). Scripts/logs: `outputs/tips_fusion/`.
All runs registered under campaign `tips-fusion` in the eval explorer.

## Where it stands
| arm | what | fold 0 | vs `wmil-mlp-cv5` (0.8649) |
|---|---|---|---|
| binturong | DINOv2-B + TIPSv2-B fine-tuned, learned gate + per-branch loss 0.5 + branch dropout 0.2 | 0.8680 | **+0.0031** (hard +0.0123) |
| binturong-f2 | same recipe, **fold 2** (control 0.8747) | 0.8809 | **+0.0062** (hard +0.0153) — clears +0.004 → promoted to 5 folds |
| dugong | same, no per-branch loss / dropout | 0.8641 | −0.0008 |
| tarsier | TIPSv2-B alone, fine-tuned | 0.8430 | −0.0220 |
| okapi | FiLM (TIPSv2 modulates DINOv2), fine-tuned | 0.8648 | −0.0001 (hard −0.0050) |

Frozen phases (probes, frozen window-MIL) and the frozen capacity control are closed — see the journal.

## Verdict: binturong-cv5 (2026-09-14 03:45) — a real, small gain on all 5 folds
| | binturong-cv5 | `wmil-mlp-cv5` | Δ |
|---|---|---|---|
| CV | **0.8662 ± 0.0093** | 0.8620 ± 0.0085 | **+0.0042** (5/5 folds: +0.0031 / +0.0039 / +0.0062 / +0.0028 / +0.0051) |
| OOF (rank) | 0.8658 | 0.8617 | +0.0041 |
| hard / typical | 0.7102 / 0.8741 | 0.7027 / 0.8720 | +0.0075 / +0.0021 |

- **Statistics:** Nadeau–Bengio corrected t 4.42 (p 0.012). Wilcoxon p 0.0625, the minimum possible at n = 5.
- **Labels:** 8 of 12 up (Lateral Meniscus, Fracture, Effusion, ACL lead). PF OA, Synovitis, MCL and Medial OA are slightly down.
- **Per study:** the gain is broad and thin (median +0.0013, 51 % helped).
- **Caveats:**
  - One seed.
  - About 2× inference cost, so it belongs in the accuracy slot only.
  - The LB offset for this fusion is unmeasured; the window-MIL no-TTA offset would put it near 0.942, unverified.
- **Registered:** `models/binturong-cv5`, campaign `tips-fusion`.
- **Records:** LEADERBOARD row and EXPERIMENTS entry (2026-09-14).
- **Status:** the "If binturong fold 2 gains" and "If it does not" sections below are superseded. The follow-ups kept for later are TIPSv2 as a training-only teacher, and tuning the per-branch loss weight and dropout.

## Decision taken (2026-09-13 ~10:20, user delegated: "if you think we should stop, then stop")
- **Cancelled:** quokka (concat) and saiga (fixed 0.5) fine-tuned. Frozen screens ranked both below the gates, and
  dugong showed that a gate without per-branch losses adds nothing once fine-tuned.
- **Last run:** `binturong-f2` (binturong recipe on fold 2; control 0.8747). It decides whether binturong's +0.0031 is
  real. Fold-0 noise between seeds is 0.0044, so fold 0 alone could not.

## If binturong fold 2 gains (>= +0.004, user bar)
Folds 1, 3, 4 (≈ 4.5 h each, ~25 GB — runs alone on the card), merge with `scripts/wmil_merge_folds.py` into
`models/binturong-cv5`, register, then a Kaggle package. Note it costs ~2× inference: accuracy slot only.

## If it does not
The fusion as built does not pay at production level. Next formulations, cheapest first:
1. **TIPSv2 as a training-only teacher** — align DINOv2 window features to frozen TIPSv2 patch tokens (or keep a TIPSv2
   branch loss) during training, drop it at inference. Keeps single-encoder runtime, which also serves the
   efficiency track.
2. **Is the blend gain generic?** Fold-0 rank-average of `wmil-mlp-cv5` + binturong = 0.8766, + dugong 0.8762,
   + tarsier 0.8705. Adding any second member was measured at ≈ +0.0085, so run a **second-seed `wmil-mlp`
   fold 0** (~1.1 h) and blend it with the control: if it also reaches ~0.876, the TIPSv2 blends add nothing.
3. Tune binturong's per-branch loss weight / dropout (untuned 0.5 / 0.2) — the per-branch loss is the component that
   carried its gain (binturong − dugong = +0.0039).

## Submission kit (built 2026-09-13 15:35, re-packaged 16:08 with the FINAL fold-2 checkpoint; user promoted binturong regardless; one seed; NOT uploaded)
- **Verified on CPU (16:08, `outputs/kaggle_submission/verify_binturong.json`)** — packaged path vs each fold's
  `preds_val.csv`, 16 seeded held-out studies × 12 labels, fp32, k_eval 6, no TTA:
  fold 0 mean |Δp| 6.2e-7, max 3.5e-6, Pearson 1.0000000 (preds AUC 0.8680 = holdout, paired);
  fold 2 mean |Δp| 7.1e-7, max 4.1e-6, Pearson 1.0000000 (preds AUC 0.8809 = holdout, paired); frozen metadata stats
  reproduce training's `normalise_meta` exactly (max diff 0). The final fold-2 `best.pt` (16:07) is byte-identical to
  the 15:01 one (sha256 9ff31477…) — the run's best stayed at ep 25.
- **Notebook call chain** (code-dataset copy, CPU, 3 local test studies): both fingerprints ok, submission 3 rows,
  0 nulls, 50 s.
- **Weights dataset** `outputs/kaggle_submission/weights_binturong/` (1.73 GB for folds {0, 2}; ~3.8 GB for 5):
  `binturong_fold{k}.pt` (693 MB each, fp32, 173.2 M params, no aliased tensors), `manifest.json`
  (system `binturong`, frozen metadata stats, pixel group, fusion config, per-member fingerprint, `source_ckpt`),
  and the vendored TIPSv2 snapshot `tipsv2_b14/` (`config.json`, `image_encoder.py`, **vision-only**
  `model.safetensors` 345 MB, `NOTICE.txt`). Kaggle needs no internet and no `transformers`/`sentencepiece`.
- **Code**: `infer_v2.build_member` builds fusion members (keys from manifest or checkpoint; only passed when
  present, so existing members are unchanged — wmil fold-0 fingerprint rebuilt to 2e-5) and resolves `tips:` specs
  to the snapshot inside the package (`resolve_encoder_spec`; sets `XFORMERS_DISABLED` so the tower imports as in
  training). New scripts: `package_fusion_weights.py`, `verify_fusion_package.py`, `make_binturong_submission_kit.py`.
  `v2model.py`, `tips_encoder.py`, `train_v2_folds.py` untouched.
- **Notebooks**: `notebook_binturong` (no TTA) and `notebook_binturong-tta` (wmil's TTA policy, not re-measured on
  binturong); T4 pinned, discovery-based mounts, same preamble as the wmil kit.
- **Runtime projection (T4, NOT measured on Kaggle)** — anchored on CLAUDE.md's wmil projections (×5 no-TTA ≈ 1.8 h,
  ×1 ≈ 45 min), the Kaggle-measured full decode (≈ 1,758 s at 1,322 studies) and the LOCAL model-cost ratio
  binturong/wmil = **1.98 no-TTA, 1.93 TTA** (shared RTX 5090, fp32, batch 4; TTA/no-TTA = 2.75):

  | members | no TTA | TTA |
  |---|---|---|
  | ×1 | ~1.0 h | ~1.9 h |
  | ×2 (current package) | ~1.5 h | ~3.3 h |
  | ×5 | ~3.1 h | **~7.5 h** (under TIME_BUDGET 8 h, thin margin; time guard sheds members if the first chunk projects over) |

  The older CLAUDE.md constants (23 s/member + 83 ms/study-window per encoder) give ~0.3 h for ×5 no-TTA — they predate
  window-MIL and disagree with its projections, so they are not used. Efficiency track: binturong ×1 costs ~+920 s over
  wmil ×1 (≈ +0.013 AUC needed to break even); this is an accuracy-slot system.
- **DONE 2026-09-14 04:00: all five folds re-packaged, verified and kit rebuilt.** `weights_binturong/` = folds 0–4
  (3.81 GB incl. TIPSv2 snapshot). Verification is on CPU: 16 held-out studies per fold against `preds_val.csv`. Results:

  | fold | mean \|Δp\| | max \|Δp\| | Pearson | AUC (matches holdout) | metadata stats diff | result |
  |---|---|---|---|---|---|---|
  | 0 | 6.2e-7 | 3.5e-6 | 1.0000000 | 0.8680 | 0 | PASS |
  | 1 | 7.2e-7 | 4.9e-6 | 1.0000000 | 0.8524 | 0 | PASS |
  | 2 | 7.1e-7 | 4.1e-6 | 1.0000000 | 0.8809 | 0 | PASS |
  | 3 | 5.3e-7 | 5.8e-6 | 1.0000000 | 0.8615 | 0 | PASS |
  | 4 | 4.8e-7 | 2.7e-6 | 1.0000000 | 0.8681 | 0 | PASS |

  Report: `outputs/kaggle_submission/verify_binturong.json`. Notebooks `notebook_binturong` / `notebook_binturong-tta` and the code dataset are regenerated.
  Nothing uploaded or submitted.
  - **Pushing:** use `datasets create` for weights if the 2-fold version was never uploaded, else `datasets version`. Then push the code dataset version and both notebooks. The printed command list is in `outputs/tips_fusion/package_cv5.log`.
- (original instructions, kept for reference) re-package all five, verify, rebuild the kit, then
  `kaggle datasets version` instead of `create` if the 2-fold dataset was already uploaded:
  ```
  uv run python scripts/package_fusion_weights.py --system binturong \
      --fold-ckpt 0=models/binturong/fold0/best.pt 1=models/binturong-f134/fold1/best.pt \
                  2=models/binturong-f2/fold2/best.pt 3=models/binturong-f134/fold3/best.pt 4=models/binturong-f134/fold4/best.pt
  CUDA_VISIBLE_DEVICES= uv run python scripts/verify_fusion_package.py --n 16
  uv run python scripts/make_binturong_submission_kit.py
  ```
  Run `make_binturong_submission_kit.py` LAST: local builds import `image_encoder.py` from the package and leave a
  `__pycache__` there, which the kit script removes before upload.

## Code added this campaign (uncommitted)
`src/dualstage/tips_encoder.py`; `v2model.py` (`--backbone tips:`, `--backbone2/--fusion/--fusion-aux/--fusion-drop`,
`unfreeze_last` on both encoders); `train_v2_folds.py` flags; `stage2.py` `Fusion2`; `train_stage2.py` (`--bank2`,
ablations, preds saved); `build_featbank_pretrained.py` (`tips:`, `--out-mpatch`, `--emb-prefix`);
`scripts/register_stage2.py`.
