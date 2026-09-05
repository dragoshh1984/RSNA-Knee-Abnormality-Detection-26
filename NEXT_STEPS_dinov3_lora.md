# Resume: DINOv3 + LoRA  (paused 2026-08-22 ~10:00, GPU released)

## Nothing is running
DINOv3 killed at fold 4 epoch 22 (verified: no `train_v2_folds` process, GPU at 1.2 GB idle).
The 10-minute RADIO cron (`5f104add`) is cancelled — that was the source of the repeating
finished-RADIO table.

## Restart the DINOv3 run exactly where it stopped
Every fold has a `resume.pt`; fold 4 resumes from epoch 22.

```bash
cd /home/babi/projects/rsna-knee-abnormality-2026
setsid nohup env PYTHONPATH=src RSNA_ORDER_CACHE=cache/slice_order.json \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch16_dinov3.lvd1689m --unfreeze-last 6 --lr-encoder 8e-6 \
  --meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --seed 2026 --resume \
  --folds 4 --out models/v3-dinobase-frozen6 >> /tmp/dinov3_5folds.log 2>&1 &
```
Report with `uv run python scripts/fold_loop_report.py models/v3-dinobase-frozen6 --label DINOv3`.

## Where DINOv3 stands — 4 complete folds, consistently behind
| fold | DINOv2-small | DINOv3 | Δ |
|---|---|---|---|
| 0 | 0.8475 | 0.8349 @ep24 | −0.0126 |
| 1 | 0.8372 | 0.8158 @ep18 | −0.0214 |
| 2 | 0.8658 | 0.8476 @ep19 | −0.0182 |
| 3 | 0.8445 | 0.8290 @ep17 | −0.0155 |
| 4 | 0.8502 | 0.8287 @ep22 (INCOMPLETE) | −0.0215 |

4-fold: **CV 0.8318 ± 0.0132, OOF-rank 0.8317, hard 0.6320, typical 0.8493**.
Against DINOv2-**base** (CV 0.8534) the gap is ≈ −0.021. 4/4 folds negative, spread −0.013…−0.021,
well outside the ~0.010 fold sd. Identical recipe, 42.52M vs 42.54M trainable — only pretraining
and patch size differ.

## LoRA — BUILT AND VERIFIED, never launched
`src/dualstage/lora.py`: DoRA + rsLoRA + LoRA+ hand-rolled (no `peft` dependency).

Verified on the real DINOv3 encoder:
- 48 Linear layers wrapped (`qkv`, `proj`, `fc1`, `fc2` across all 12 blocks)
- **2.442M trainable** vs 42.52M under `unfreeze-last 6` — 17× smaller update
- `max|Δ| = 0.000e+00` on the full StudyNetV2 forward at init (adapter exactly inert)
- A's zero grad at step 0 traced to B=0, not detachment (goes to 2.4e+02 once B moves)

**WIRED IN — 2026-08-23.** `scripts/train_v2_folds.py` now takes `--lora-r --lora-alpha
--lora-dropout --lora-targets --lora-dora --lora-plain-scaling --lora-lr-ratio`;
`StudyNetV2.apply_lora_adapters()` freezes the encoder and wraps it, and `param_groups()` grows a
LoRA+ split when `lora_lr_ratio > 0`. `--lora-r` and `--unfreeze-last` raise if combined.
`infer_v2.build_member` re-applies the adapters (dropout forced to 0) from the recipe stored in
`best.pt["lora"]` before loading state, so a LoRA member ships without a special path.

Re-verified end to end on the real DINOv3 encoder, CPU only (2026-08-23, GPU untouched):
- 48 layers wrapped, **2.442M trainable / 88.08M (2.77%)**
- identity at init `max|Δ| = 0.0` through the full encoder forward
- step 1 grads: A=0, B=48, m=48 (B=0 at init) → step 2: **A=48, B=48, m=48** — A is not dead
- 0 base weights receive gradient — the pretrained tensors are genuinely frozen
- save → rebuild → reload round trip: 0 missing, 0 unexpected, `max|Δ| = 0.0`
- LoRA+ groups resolve to lr(A)=8.0e-06, lr(B)=1.28e-04

Launch (only once the GPU is free — arm B fold 4 is still on it):
```bash
setsid nohup env PYTHONPATH=src RSNA_ORDER_CACHE=cache/slice_order.json \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run python scripts/train_v2_folds.py \
  --backbone vit_base_patch16_dinov3.lvd1689m \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --lora-dora --lora-lr-ratio 16 \
  --lr-encoder 8e-6 --lr-new 1e-3 \
  --meta 1 --k-train 4 --k-eval 6 --batch 4 --epochs 60 --patience 10 --seed 2026 \
  --folds 1 --out models/v3-lora-dora-r16 >> /tmp/v3lora_f1.log 2>&1 &
```
NOTE `--lr-encoder 8e-6` is inherited from the full-finetune recipe and is almost certainly too
low for adapters: LoRA updates a 2.77% subspace from zero, and the usual working range is
1e-4…1e-3. Treat the first run as a plumbing test and sweep the adapter lr before reading any
verdict from it — that is the `nn-forensics` "weight sweep" check, and skipping it is how a
sound mechanism gets killed by a bad hyperparameter.

Proposed config: r=16, α=32, dropout 0.05, DoRA+rsLoRA on, LoRA+ λ=16, all 12 blocks.

### Why LoRA is the right thing to try here
`LoRA Learns Less and Forgets Less` (Biderman et al., TMLR 2024, arXiv:2405.09673): full
fine-tuning induces perturbations 10-100× higher rank and discards pretrained structure;
LoRA is constrained near the base model, and forgetting is controlled by rank.

Our diagnostic matches exactly — DINOv3 reaches the **same training fit** as DINOv2-base and
generalises 0.021 worse:

| backbone | best val | train @ best | gap |
|---|---|---|---|
| DINOv2-small | 0.8490 | 0.9280 | 0.0790 |
| C-RADIOv4-H | 0.8528 | 0.9275 | 0.0747 |
| DINOv2-base | 0.8534 | 0.9417 | 0.0883 |
| **DINOv3-base** (f0-3) | **0.8318** | 0.9385 | **0.1067** |

It is not failing to learn, it is discarding what it knew. NOTE the standing rule: the gap is a
**diagnostic, not an objective** — do not optimise it; held-out score arbitrates.

## The OTHER hypothesis — cheaper, and independent of LoRA
DINOv3 is patch-**16**, DINOv2 is patch-**14**. At 336 px:

| backbone | grid | tokens | token pitch |
|---|---|---|---|
| DINOv2-base /14 | 24×24 | 576 | **5.42 mm** |
| DINOv3-base /16 | 21×21 | 441 | **6.19 mm** |

DINOv3 is being handed a 14% coarser grid than the control it loses to. At **384 px** it lands on
24×24 = 576 tokens at pitch **5.42 mm — exactly matching DINOv2-base**. Needs a GPU-side resize of
the cached 336 px (no re-decode); adding tokens without adding detail is itself the control.

This project has measured token-pitch sensitivity twice (the 224→336→448 ladder, and attribution
maps showing a 3 mm finding at ~half a token). Independent support found during the LoRA search:
*"Resolution scaling governs DINOv3 transfer performance in chest radiograph classification"*
(arXiv:2510.07191) — argues resolution is THE governing factor for DINOv3 medical transfer.

**Recommended order**: 384 px first (config change, no new code), then LoRA regardless of outcome.
Consider a 2-fold probe (folds 0 and 2) before committing ~7 h to five, given 4/4 negatives.

## Open question the user has not answered
1. LoRA config (r=16/α=32/DoRA+rsLoRA+LoRA+ λ=16)?
2. Run the 384 px test too?
3. 2-fold probe first, or straight to 5 folds?
