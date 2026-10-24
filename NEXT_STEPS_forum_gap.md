# NEXT_STEPS_forum_gap — what to test after the 2026-10-19 forum + input review

Written 2026-10-20. Sources: `docs/kaggle_discussions_gap_2026-10-19.md` (211 threads, 47 new), the input-reading
review (EXPERIMENTS.md 2026-10-20 06:40), `docs/grade_rank_check_2026-10-19.md`. Deadline **2026-10-22 23:59 UTC**.

## Running / queued (nothing else needs a decision)
| arm / sub | what | status | read |
|---|---|---|---|
| [HIHI-F0-K16] | wide band 2-98% / 32 sl + k_train 8 + mirror, fold 0, k16 | **LB 0.935** (offset +0.0564 ≈ gelada +0.0574) | transfers like local: no extra offset for the wide reading |
| `seladang` -> [SELADANG-F0-B05] | gelada f0 on `cache/labels_softboot_b05` (0.5 mix + 0.5 image-OOF teacher, indri+loris+ruru) | queue_v35u after takahe merge; chain armed | >= 0.943 transfers -> full-data x1 on a full-table b05; <= 0.938 no |
| `galidia` | indri + k_train 8 (training coverage alone) | queue_v35u after seladang | fold-0 local ladder vs indri k16 0.8833 |

## If SELADANG transfers (>= 0.943)
1. Rebuild the table for full-data training (teacher OOF covers every row; no holdout fold) and train indri or ruru
   full-data x1 on it (~3-4 h). Submit x1 k16 (16 units). Precedent: ruru-full 0.947 = ruru x5 −0.001.
2. Then a TRI with that member in the 0.50 slot (offset measured by its solo first — offset rule).

## Tested in this review, not pursued (numbers, not verdicts)
- **Agreement-only cells** (Prateek, 745861): v2 vs JEV disagree on only **3.8 %** of cells (side of 0.5), so the
  mask would barely change training; the image-disagreement version is the label-noise down-weighting already measured
  (−0.004 LB). Next formulation if wanted: mask on 3-rater (v2, JEV, image OOF) agreement with a confidence band.
- **Extent-pooling hypothesis**: not supported for Effusion (grade-rank Spearman 0.62-0.64, 2nd best).

## Candidates, ranked (not queued)
| # | what | cost | why / note |
|---|---|---|---|
| 1 | mix3 rebuilt EXCLUDING steven v4's 0.25 "not addressed" marker (19.1 % of cells), gelada f0 + LB | ~2.5 h GPU + 1 slot | mazama (−0.005) averaged the marker in as a probability (nartaa 746792) |
| 2 | Mirror-TTA (no swap) on a mirror-trained member, LB pair | deploy code for `--eval-mirror` + 2 slots, 2x units | +0.001 LB for nartaa; ours +0.001..0.0027 local, never submitted |
| 3 | Unrounded-score signal: rank inside a tie block follows the unrounded score | free | use to order equal-display finals (conflicting forum claims; check our own pairs) |
| 4 | Efficiency track: fp16 weights + half inputs (2.08x on T4), threaded read-once DICOM | code only | on request only (CLAUDE.md) |

## For the final selection (user decides)
- Public LB sd ~0.003 (~390 studies): our 0.950-0.952 systems are not separable; pick by robustness (same-family
  variance reduction, more members, k16), not by +0.001.
- **PUBBLEND submissions (57117101 / 57119141) embed nartaa's OAI-trained CoAtNet and heliosli's SKM-TEA localiser.**
  Host 744056: public weights are eligible only if listed with their source datasets; OAI eligibility under the NIH
  country block is unanswered (743416, our 748276). Selecting one as a final needs that disclosure and carries the OAI risk.
