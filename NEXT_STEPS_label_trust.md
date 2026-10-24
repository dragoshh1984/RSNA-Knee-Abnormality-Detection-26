# NEXT STEPS — learned trust between label sources (2026-10-15)

User request 2026-10-15. Status: **tables built (CPU), two fold-0 runs STAGED, nothing launched or queued.**
Meta-Weight-Net explicitly out of scope.

## Artifacts
| table | what | build |
|---|---|---|
| `cache/labels_dsimg_v1/report_labels_dsimg_v1.csv` | Dawid-Skene posterior; text = ONE joint rater over (v2 grade x JEV bin), image = indri-cv5 OOF deciles | `scripts/build_label_trust_tables.py` (defaults) |
| `cache/labels_softboot_b08/report_labels_softboot_b08.csv` | 0.8 * mix + 0.2 * isotonic(indri-cv5 OOF rank -> mix scale) | same call |

Both are in the mix's schema (same 4406 studies, columns, order; `__conf`/`__verdict` = mix, so loss weights are unchanged)
and are built **for a fold-0 run**: fold-0 rows = mix, every fitted quantity uses folds 1-4 only. Method, per-finding
trust and the deltas vs mix: `cache/labels_dsimg_v1/README.md`, `cache/labels_softboot_b08/README.md`.

Headline numbers (fit folds): dsimg mean |delta| vs mix 0.161, 31.4 % of cells moved > 0.2, target mean 0.3445 -> 0.2957;
softboot mean |delta| 0.030, 0 % > 0.2. Gold-46 (not used, noisy): v2 0.869, mix 0.8955, image OOF 0.893, softboot 0.912,
dsimg 0.916.

## Leakage — what an honest fold-0 table requires
Training run = gelada protocol: train on folds 1-4, score fold 0 on v2 + gold, then LB.
1. Fold-0 rows' own table values: irrelevant (never trained on). Set to mix anyway. **Satisfied.**
2. No fitted label-model parameter (DS priors/confusions, image bins, isotonic map) may see fold-0 rows. **Satisfied**
   (`--holdout-fold 0`).
3. The image rater's value for a train study s (fold k in 1-4) must come from a model that trained on neither s
   **nor any fold-0 study**. indri-cv5's fold-k member trained on folds {0..4} \ {k}, i.e. **including fold 0** (images +
   mix labels). **NOT satisfied by indri-cv5.** It is out-of-fold per study (no self-distillation), but fold-0 holdout
   information reaches fold-0 training targets second-hand through the teacher's predictions. The mix alone allows no
   such path (static LLM deriver).
   - Consequence: the fold-0 holdout number of tsessebe/beisa is **optimistic by an unmeasured amount**; read it as a
     plumbing check. **The LB read is unaffected** (hidden test is disjoint from everything), so the pre-registered LB
     verdict below stands as is. (Same pattern as whio's `--residual-base-train oof`.)
   - Strict fix (only if a clean local number is wanted): nested teacher, arm `hartebeest` (name free 2026-10-15 —
     re-check before use), indri recipe with fold 0 excluded from training, 4 runs (~3-4 h GPU each):
     ```
     for k in 1 2 3 4; do env PYTHONPATH=src HF_HUB_OFFLINE=1 nice -n 10 uv run python scripts/train_v2_folds.py \
       --lr-new 1e-3 --k-train 4 --k-eval 6 --batch 4 --seed 2026 --meta 1 --lr-schedule onecycle --window-mil 0 \
       --xv-lq anchor --ema-decay 0.999 --backbone vit_base_patch14_dinov2.lvd142m --unfreeze-last 9 --lr-encoder 8e-6 \
       --factor-lora-r 8 --factor-lora-alpha 16 --factor-lora-lr 1e-5 --factor-lora-lr-ratio 16 --xv-lq-join add \
       --slice-aug-from-epoch 1 --slice-jitter 3 --epochs 60 --patience 10 --resume \
       --train-label-table cache/labels_v2jev_mean/report_labels_v2jev_mean.csv \
       --folds $k --exclude-train-fold 0 --out models/hartebeest-f$k; done
     uv run python scripts/build_label_trust_tables.py --teacher-oof models/hartebeest-f{1,2,3,4}/oof.csv \
       --out-ds cache/labels_dsimg_v1s --out-softboot cache/labels_softboot_b08s
     ```
     (the builder refuses a teacher whose fold column disagrees with the frozen folds or that misses a fit-fold study).
     Each member trains on 3 folds instead of 4, so the strict teacher is slightly weaker.
4. A table for any other holdout fold F must be rebuilt with `--holdout-fold F`; a 5-fold promotion would need one table
   per fold (the trainer takes one table today) — out of scope until a fold-0 LB read justifies it.

## Plan (each table -> 1 fold-0 run -> 1 LB slot)
| arm | table | staged script | control |
|---|---|---|---|
| `tsessebe` | labels_dsimg_v1 | `outputs/kouprey/labeltest_launch.sh.staged` | gelada f0 0.8796 (hard 0.7427); LB [GELADA-F0-MIX] 0.940 |
| `beisa` | labels_softboot_b08 | `outputs/kouprey/labeltest_softboot_b08_launch.sh.staged` | same |

- Command = gelada's exact `train_v2_folds.py` call (monitor_registry line 665) with only `--train-label-table` swapped.
  ~2-3 h GPU each, one GPU job at a time, after the current queue frees the card. Neither is armed or queued.
- Report per run: best epoch / best val / last val / curve shape, train metric, hard/typical, k16/k22, per-label deltas vs
  gelada; re-grade fold 0 on JEV+gold and mix+gold too (v2-only holdout biases against relabelled arms).
- LB: 1-member, no TTA, k6 notebook (6 units, ~20 min), the same as GELADA-F0-MIX.
- **Pre-registered (vs GELADA-F0-MIX 0.940): >= 0.943 (+0.003) = transfers; 0.938-0.942 (within +-0.002) = inconclusive;
  <= 0.937 = does not transfer.** The local fold-0 number does not arbitrate (leak above + single fold).
- Priority: below any promotion (CLAUDE.md working rules); softboot is the lower-risk arm (target mass preserved),
  dsimg the bigger bet (14 % mass cut, sharper targets).

## Next formulations if dsimg is inconclusive or loses
- Tempered posterior (power < 1 on the image LLR) to undo the sharpening caused by text-image dependence (teacher was
  trained on the mix); or keep the mix's 5-level scale and only re-order within grade by the DS posterior.
- Strict nested teacher (above) for a clean local read.
- softboot alpha sweep (0.1 / 0.3) only if b08 transfers.
