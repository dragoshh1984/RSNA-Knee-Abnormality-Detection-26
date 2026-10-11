# NEXT_STEPS_parked_2026-10-06 — ideas parked in favour of dorcopsis

**Parked 2026-10-06 ~08:40 by the user:** "dorcopsis has prio. I'd park the other ideas because I plan to go forward with
this new architecture moving on." Queue v15 (`outputs/kouprey/queue_v15.sh`) now runs dorcopsis-f2..f4 + the
`dorcopsis-cv5` merge only. Nothing below is rejected; each item is a resumable command. Common flags (zorse recipe):

```
COMMON="--backbone vit_base_patch14_dinov2.lvd142m --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --seed 2026 --meta 1 \
  --lr-schedule onecycle --window-mil 0 --xv-lq anchor --xv-lq-join add --ema-decay 0.999"
FT="--unfreeze-last 9 --lr-encoder 8e-6"
SER="--cache cache/dualstage_allseries_336px --series-set all --series-cap 6"
FL1="--factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16"   # dorcopsis' setting
```

| item | what | command tail (after `train_v2_folds.py $COMMON $FT`) | why it was queued | natural restart on the dorcopsis base |
|---|---|---|---|---|
| tapeti | every series + grouped adapters | `$SER $FL1 --epochs 60 --patience 10 --resume --folds 0` | plan arm 3 (NEXT_STEPS_series_adapters.md); reedbuck alone = zorse | already IS dorcopsis + every series: first candidate when extending dorcopsis |
| petaurus | reedbuck at patience 20 | `$SER --epochs 60 --patience 20 --resume --folds 0` | user asked for patience 20 on reedbuck | low value: reedbuck val fell from ep14; and patience 20 picked the same epoch as 10 on 5/5 dorcopsis folds (2026-10-06), so this arm tests nothing |
| kaluta-f3, kaluta-f4 + merge + kaluta x5 submission | zorse + slice jitter ±3, folds 3-4 | `--epochs 60 --patience 10 --folds {3,4} --slice-aug-from-epoch 1 --slice-jitter 3`, then `wmil_merge_folds.py --dirs models/kaluta models/kaluta-f1..f4 --out models/kaluta-cv5` | promoted by user 2026-10-05; folds 0-2 = 0.8791 / 0.8690 / 0.8912 vs zorse 0.8778 / 0.8652 / 0.8908 | jitter ±3 on top of dorcopsis (`--slice-aug-from-epoch 1 --slice-jitter 3 $FL1`). The kaluta submission chain (PID 4101269) is still armed and fires only on 'merged kaluta-cv5' in outputs/kouprey/queue_v7.log |
| gundi | MRI-CORE frozen bank + R0 probe + Gate #0 | see queue_v14.sh (`build_featbank_pretrained.py --encoder mricore:...`, `train_stage2.py --variants R0`, `gate0_residual.py`) | MRI foundation plan (NEXT_STEPS_mri_foundation.md) | unchanged (CPU/frozen) |
| ermine → chinkara | continued DINOv2 SSL, then zorse from it | `ermine_pretrain.py --out cache/ermine --steps 20000 --batch 48`; chinkara `--init-from cache/ermine/final.pt` | domain-adapted backbone | chinkara could use `$FL1` |
| desman / ocelot | MRI-CORE backbone drop-in (**desman UN-PARKED 10:25 by the user, queued in v16 after the dorcopsis merge**; ocelot still parked) | `--backbone mricore:cache/external/mri_core/mricore_vitb16_timm.pt --unfreeze-last 9 --lr-encoder {8e-6,2e-5}` | placed by gundi's delta | — |
| ratel / zorro / yapok | AnyMC3D-inspired on the 24-slice trainer (LoRA r8 / paper aug / both + jitter) | see queue_v14.sh | NEXT_STEPS_anymc3d.md | zorro (paper aug) + `$FL1` |

Also still parked from earlier: falanouc / degu / tuco-tuco (NEXT_STEPS_28_slice.md).
