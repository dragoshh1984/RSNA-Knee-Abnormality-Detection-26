# NEXT_STEPS — NVIDIA C-RADIO as an encoder. Resume doc, 2026-08-19

**State 2026-08-20: fold 1 DONE and CLEARS THE GATE. LB CHECK SUBMITTED AND SCORED 0.901.**
Fold 0 stopped mid-run at epoch 21 by user request; folds 2/3/4 never started. GPU freed,
nothing running. **`--resume` is enabled, so fold 0 continues from epoch 21, not from scratch.**

---

## 1. What RADIO is, in one line
Not an architecture — a **distillation**. One backbone trained to reproduce several teachers at
once. C-RADIOv4's teachers are **SigLIP2-g-384 + DINOv3-7B + SAM3**, so it *contains* DINO-family
features (which our whole stack already uses) plus language-aligned and segmentation structure.

**Licence is the first filter.** `RADIO` / `E-RADIO` are **non-commercial** (NSCL); only the
**`C-RADIO`** family is under the NVIDIA Open Model License and usable for a prize competition.
All `radio_v2.5-*` — the first hits when searching — are the wrong side of that line.

## 2. Measured on this box (not quoted from the paper)

| encoder | params | img/s @336 | feat dim |
|---|---|---|---|
| DINOv2-small (current, LB 0.915) | 21.8 M | **2402.5** | 384 |
| DINOv2-base (best single, LB 0.921) | 86.0 M | 1314.4 | 768 |
| **C-RADIOv4-H** | **651.6 M** | **264.8** (9.1× slower) | **2560** |

Interface fit is excellent: 336 px natively supported (patch 16 → 21×21 = 441 tokens), takes
`[0,1]` and conditions its own input, 3-channel patch embed so the slice-triplet trick is unchanged,
4.2 GB inference VRAM at batch 8. Inner ViT has **32 blocks** + `norm`, so `unfreeze_last(n)` works.

## 3. Frozen probe — COMPLETE, 5/5 folds negative

Both banks pretrained-frozen (the only fair comparison — `featbank_v2dino_v1` is built from
*fine-tuned* encoders and would be rigged). 3 seeds × 5 folds, R0 head.

| fold | DINOv2-small | C-RADIOv4-H | Δ |
|---|---|---|---|
| 0 | 0.7855 | 0.7791 | −0.0064 |
| 1 | 0.7806 | 0.7721 | −0.0086 |
| 2 | 0.8063 | 0.8050 | −0.0013 |
| 3 | 0.7930 | 0.7915 | −0.0015 |
| 4 | 0.7990 | 0.7912 | −0.0078 |
| **MEAN** | **0.7929** | **0.7876** | **−0.0053** |
| train | 0.8230 | 0.8073 | −0.0157 |
| **gap** | 0.0301 | **0.0209** | |

Seed noise ≤0.0014, so every fold delta is outside noise. **RADIO loses frozen, at 29.9× the
params and 9.1× the compute** — but with a *narrower* train–val gap, which is what motivated
testing the fine-tune.

Artifacts: `cache/featbank_dinov2s_pre` (0.32 GB), `cache/featbank_radiov4h` (2.17 GB),
`models/probe-dinov2s-pretrained-R0/`, `models/probe-radiov4h-R0/`.

## 4. Fine-tune — STOPPED at epoch 6, indistinguishable so far

`models/v2radio-v4h-f1`, fold 1, `unfreeze_last=6` (**full-rank, NOT LoRA**: blocks 26–31 of 32
train, 118.06 M trainable / 533.58 M frozen), lr 8e-6, batch 2, k_train 4 / k_eval 6.

| ep | ctl val | RADIO val | Δ val | ctl gap | RADIO gap |
|---|---|---|---|---|---|
| 1 | 0.6863 | 0.6908 | +0.0045 | 0.0570 | 0.0596 |
| 2 | 0.7144 | 0.7210 | +0.0066 | 0.0595 | 0.0509 |
| 3 | 0.7416 | 0.7386 | −0.0030 | 0.0550 | 0.0562 |
| 4 | 0.7677 | 0.7624 | −0.0053 | 0.0457 | 0.0574 |
| 5 | 0.7838 | 0.7870 | +0.0032 | 0.0446 | 0.0456 |
| 6 | 0.7896 | **0.7938** | +0.0042 | 0.0450 | **0.0402** |

RADIO ahead on 4/6, **mean Δ +0.0017** — noise. Control best is **0.8372 @ep18**, so the decisive
stretch (epochs 8–18) was never reached. Partial log: `models/v2radio-v4h-f1/run_partial.log`.

## 5. To resume — EXACT command

```bash
cd /home/babi/projects/rsna-knee-abnormality-2026
setsid nohup env PYTHONPATH=src RSNA_ORDER_CACHE=cache/slice_order.json \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run python scripts/train_v2_folds.py \
  --backbone radio:c-radio_v4-h --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 2 --epochs 60 --patience 10 \
  --folds 1 --out models/v2radio-v4h-f1 > /tmp/radio_ft.log 2>&1 < /dev/null &
```
**It restarts from epoch 1** — see §7. ~11.7 min/epoch, ~28 epochs ⇒ **~5.5 h**.
Target to beat: **0.8372**. Discount whatever it says: fold 1 reads ~40% hot in this project.

## 6. Settings that matter (learned the hard way)
- **`--batch 2` and `expandable_segments:True` are required.** At `--batch 4` the run OOMs: the
  benchmark was done at `k_train=4` (96 images/step) but **validation runs `k_eval=6` = 144
  images**, and that is what exceeds 32 GB. Symptom is a silent stall, not a crash — the caching
  allocator retries and no epoch ever completes. Check `grep -c OOM <log>`.
- Verify kills with `nvidia-smi --query-compute-apps`, **never** `pgrep -f`. `pgrep -f <script>`
  matches the wrapper shell's own command string; it produced a false "still alive" and, separately,
  an infinite `while pgrep` wait-loop. Killing the `uv` parent also does **not** kill the python
  child (and killing the wrong pid cost a restart here).

## 7. Debt this exposed
**`train_v2_folds.py` has no `--resume`.** Checkpoints are written only when val improves and carry
no optimizer/scheduler/epoch state, so any interruption costs the whole run. This is the second long
run in this project where that has bitten. Adding resume is cheap and should precede the next
multi-hour job.

## 8. Open options, in cost order
1. **Finish fold 1** (~5.5 h) — the only way to know whether RADIO reaches 0.8372.
2. **lr sweep** — 118 M trainable at lr 8e-6 vs DINOv2-small's 10.65 M at the same lr. If RADIO
   underperforms, "wrong lr for 11× the parameters" is a live alternative explanation, not a
   rationalisation.
3. **Unfreeze by fraction, not count** — "last 6" is 50% of DINOv2-small's depth but only 19% of
   RADIO's 32 blocks. Matching fraction means ~16 blocks.
4. **LoRA** — would let all 32 blocks move cheaply. Deliberately avoided for now: it adds rank/alpha
   /target-matrix choices on top of the encoder swap, and this run exists to isolate the encoder.
5. **448 px** — RADIO v2.5+ was tuned to like ≥768 px; at 336 we sit near the bottom of its range,
   so resolution may matter more for RADIO than it did for DINOv2 (where 448 bought only +0.0021).
6. **C-RADIOv3-B** (~90 M) — same family, DINOv2-base scale, ~7–8 h for 5 folds instead of ~25 h.

---

## 9. DEBT — `RadioEncoder` duplicates the whole encoder in every checkpoint

`RadioEncoder.__init__` does `self.blocks = inner.blocks` / `self.norm = inner.norm` to expose
them for `unfreeze_last`. Assigning a module as an attribute **registers it a second time**, so
`state_dict()` serialises every block twice — verified identical tensors:

| key group | size |
|---|---|
| `encoder.radio.model` (real) | 2.607 GB |
| `encoder.blocks.0…31` (aliases) | 2.53 GB — pure duplication |
| **total `best.pt`** | **5.13 GB** (should be ~2.6 GB) |

Functionally harmless — it loads and trains correctly, fold-1's 0.8446 is unaffected — but it
doubles every `best.pt` and every `resume.pt`, and doubles the Kaggle weights dataset.

**NOT fixed yet on purpose**: folds 0/2/3/4 are training against this class definition, and
changing the module structure would make their checkpoints unloadable. Fix after that run:
replace the attribute assignments with properties so the submodules are not re-registered —

```python
@property
def blocks(self): return self.radio.model.blocks
@property
def norm(self):   return self.radio.model.norm
```

Old checkpoints then need the alias keys stripped on load (they are redundant by construction).
Packaging strips them already.


---

## 10. WHERE THINGS STAND — 2026-08-20 (read this first on return)

### The result so far

| fold | DINO control | RADIO best | Δ | epochs | status |
|---|---|---|---|---|---|
| 0 | 0.8475 | 0.8503 @ep18 | +0.0028 | 21 | **STOPPED mid-run — resumable** |
| 1 | 0.8372 | **0.8446 @ep22** | **+0.0074** | 32 | DONE |
| 2 | 0.8658 | – | – | 0 | never started |
| 3 | 0.8445 | – | – | 0 | never started |
| 4 | 0.8502 | – | – | 0 | never started |
| **mean [0,1]** | 0.8424 | 0.8475 | **+0.0051** | | |

+0.0051 over two folds sits right on the project's 0.004 floor. Fold 1 reads ~40% hot, so the
honest expectation for a full 5-fold is ~+0.004 to +0.005. Fold 2 is the easy fold (control
0.8658) with the least headroom.

### 🎯 The LB check — RADIO TRANSFERS

| ref | submission | local | **LB** | implied offset |
|---|---|---|---|---|
| 55572058 | DINOv2-small ×1, fold **4** | 0.8502 | 0.899 | +0.0488 |
| **55647621** | **RADIOv4-H ×1, fold 1** | **0.8446** | **0.901** | **+0.0564** |

**RADIO beat the DINOv2 single-member on the LB while being 0.0056 WORSE locally, from the
hardest fold.** A new architecture family survives the proxy→real-label transition at least as
well as DINOv2 — the first time that has been true in this project. Caveats: different folds
(not fold-matched), and +0.002 on a public-LB subset is small on its own.

### To resume fold 0 — EXACT command (picks up at epoch 21)

```bash
cd /home/babi/projects/rsna-knee-abnormality-2026
setsid nohup env PYTHONPATH=src RSNA_ORDER_CACHE=cache/slice_order.json \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run python scripts/train_v2_folds.py \
  --backbone radio:c-radio_v4-h --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 2 --epochs 60 --patience 10 --resume \
  --folds 0,2,3,4 --out models/v2radio-v4h > /tmp/radio_4folds.log 2>&1 < /dev/null &
```
~11.7 min/epoch, ~6.1 h/fold ⇒ **~21 h** for the remaining work. Partial log preserved at
`models/v2radio-v4h/run_4folds_partial.log`.

### Still to do when the 5 folds finish
1. **Merge the OOF.** `train_v2_folds.py` only assembles `oof.csv` from folds run in one
   invocation, and fold 1 came from a separate run — its `preds_val.csv` is already copied into
   `models/v2radio-v4h/fold1/`. Merge manually before computing OOF or the gold-58 OOF gate.
2. **Fix the `RadioEncoder` duplication** (§9) — safe once no run depends on the current class.
3. **Journal it**: LEADERBOARD row, EXPERIMENTS entry, CLAUDE.md submission table (LB 0.901).

### The Kaggle submission path is BUILT and PROVEN — do not rebuild it
- Weights dataset `dragoshh1984/rsna-knee-radiov4h-weights` (6.4 GB), kernel
  `dragoshh1984/rsna-knee-radiov4h`, kit in `outputs/kaggle_submission/{weights_radio,notebook_radio}`.
- `scripts/package_radio_weights.py` builds it; `RADIO_REPO`/`RADIO_CKPT` give offline loading.
- **Fingerprint matched exactly on Kaggle (−22.5282)**, so offline construction reproduces the
  trained model. Measured 5.3 s/study ⇒ ~1.9 h for 1300 studies, fp32, inside the 9 h cap.
- Ship the FULL 5.13 GB checkpoint: `build_member` enforces strict key matching and rejects the
  alias-stripped 2.61 GB version (stripping is fingerprint-identical but needs tolerance logic).
