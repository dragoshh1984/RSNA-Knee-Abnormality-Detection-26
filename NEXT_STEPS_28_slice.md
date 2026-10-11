# NEXT_STEPS_28_slice — parked 28-slice (AnyMC3D volume) arms

**Status 2026-10-05 19:20:** parked on user request. These were removed from the GPU queue (queue v7 → v8) so that
compute goes to the 24-slice zorse-family work. They are ideas to come back to, **not** rejected: nothing here has
been run except the ViT-S reference `springhare`. Full paper analysis: `NEXT_STEPS_anymc3d.md`.

## What "the 28-slice recipe" is
The faithful AnyMC3D pipeline (arXiv 2512.12887), implemented in `src/dualstage/anymc3d.py` and
`scripts/train_anymc3d_folds.py`. Every series is resampled to **28 slices** (`--depth 28`, z-scored volume cache).
A frozen DINOv2 ViT runs on every slice, with per-view LoRA adapters on patch-embed/qkv/proj. Eq. 5 query attention
pools over slices and views, trained with focal loss. Its augmentations are the nnU-Net style ones, including
anatomical-axis flips with a medial/lateral label swap. This is a different trainer and a different input cache from
zorse (`train_v2_folds.py`: 24-slice 336 px cache, k-triplets).

The arms that stayed in the queue borrow pieces of the paper but run on zorse's own 24-slice trainer, so they are
**not** parked: `ratel` (LoRA r8 instead of partial fine-tuning), `zorro` (paper augmentations), `yapok` (both, plus
jitter ±3).

## Reference result (already run)
| arm | backbone | fold 0 | train @best | hard / typical | note |
|---|---|---|---|---|---|
| `springhare` | DINOv2 ViT-S, faithful | **0.8277 @ep36** | 0.9337 | 0.6616 / 0.8423 | zorse f0 = 0.8778. Underfits (~1.4 M trainable vs ~60 M); slice attention near-uniform (normalised entropy 0.983), so it averages 28 slices while findings sit on a few |

## Parked arms (exact commands from queue v7, all fold 0)
Shared prefix: `PYTHONPATH=src HF_HUB_OFFLINE=1 uv run python scripts/train_anymc3d_folds.py --folds 0 --out models/<name>`

1. **`falanouc`**: faithful AnyMC3D on **ViT-B**. Tests whether the capacity gap closes with the paper's own
   size lever. Controls: springhare 0.8277 and zorse f0 0.8778.
   `--backbone vit_base_patch14_dinov2.lvd142m --depth 28 --batch 2 --epochs 100 --patience 10`
2. **`degu`**: AnyMC3D "made to learn". Per-finding queries (view_q [V,K,d], task_q [K,d]) plus a learnable
   temperature, aimed at the uniform-attention failure. Adds aggressive LoRA r32 on attention+MLP at 3e-4, aimed at
   the capacity failure. Control: falanouc.
   `... --depth 28 --batch 2 --epochs 100 --patience 10 --per-finding --temperature --lora-mlp --lora-r 32 --lora-alpha 64 --lr-lora 3e-4`
3. **`tuco-tuco`**: degu's pipeline with partial fine-tuning (last 9 blocks at 8e-6, as zorse) instead of LoRA,
   i.e. the LoRA-vs-fine-tune control. Control: degu.
   `... --depth 28 --batch 2 --epochs 100 --patience 10 --per-finding --temperature --finetune-last 9 --lr-ft 8e-6`

Names were reserved on 2026-10-05; re-run the bash name check (`models/`, configs) before launching, since the
check aborts on any collision.

## Cost
springhare (ViT-S) took ~8 h for fold 0 on the 5090. ViT-B arms will be slower; measure sec/epoch and peak GB on the
first epoch before committing a whole night. Inference would also be costlier than zorse (every slice of every series
through the ViT vs k=6 triplets), so price it with the submission cost model before any submission plan.

## Engineering notes (already solved; keep)
- Per-view adapters selected through module state are incompatible with per-block activation checkpointing (it gave
  wrong gradients). Checkpoint **per view** (`checkpoint(self.encode_slices, xs, v)`). Smoke-test with production flags.
- `VolumeSet` opens the memmap lazily per worker; a memmap held on the Dataset pickles as the full array (102 GB OOM).
- First run of each arm is a plumbing test: run nn-forensics (gradient flow into the LoRA/queries, attention entropy,
  input-shuffle probe) before reading a negative.

## When to come back
- If `ratel`/`yapok` show LoRA or the paper augmentations help on the 24-slice trainer, the 28-slice pipeline is the
  next place those gains could compound. Run degu first, since it targets both measured failures.
- If a per-finding slice-attention idea is wanted for zorse, `degu`'s query design is the existing implementation to port.
