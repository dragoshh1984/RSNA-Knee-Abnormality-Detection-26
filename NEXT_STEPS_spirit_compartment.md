# NEXT_STEPS_spirit_compartment — side-sharing heads on the kouprey token-routed net

Written 2026-10-11. **Status: code ready, CPU-smoked, NOT run on GPU.** Queue: `outputs/kouprey/queue_v35_spirit.sh`.

Source idea: RSNA-2024 lumbar 13th place "Spirit Bomb"
(https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/spirit-bomb-13th-place-solution):
localise → crop at fixed physical scale → one model shared across the left/right level-sides → per-disease query
vectors, with max over sides for central findings.

## Bug found while porting (mangabey head)

`TokenRoutedNet`'s head input is `[embed(ROI_f) || embed(whole) || roi_emb(ROI_f)]`, with no per-finding term. Two
findings routed to the same ROI therefore get identical logits up to `finding_bias`, i.e. **identical rankings**.
Measured on `models/mangabey/fold0/preds_val.csv` (Spearman): Medial Meniscus/Medial OA **1.0000**, Lateral
Meniscus/Lateral OA **1.0000**, Effusion/Synovitis **1.0000**, Contusion/Fracture **1.0000** (ACL/MCL 0.37 for contrast).
Eight of twelve findings were ranked as four. mangabey x5 still reached LB 0.919 (offset +0.0806, the largest measured).

## Arms (fold 0, mix labels, holdout on v2 + gold)

| arm | flags vs mangabey recipe | control | question |
|---|---|---|---|
| `drill` | `--route-head roi` + `--train-label-table` mix | mangabey f0 (v2) 0.8352 | mix-label control for this family |
| `douroucouli` | `--route-head finding` | `drill` | does un-tying the same-ROI findings help? |
| `angwantibo` | `--route-head compartment` | `douroucouli` | Spirit-Bomb side sharing: lateral crop mirrored to medial, meniscus and TF-OA one task each |
| `mohol` | `--route-head compartment --anywhere-max` | `angwantibo` | Contusion/Fracture = max over every ROI |

Read per-label deltas for the pairs: Medial/Lateral Meniscus, Medial/Lateral OA, Effusion/Synovitis,
Contusion/Fracture; and train / holdout / hard / typical. Ladder: ≥ +0.004 → folds 0,2 → 5 folds → solo LB (new
head ⇒ re-measure the offset before any blend weight). Seed noise for mangabey f0 measured ~0.002 (s2027: 0.8374).

## Code (all defaults preserve existing behaviour)

- `src/lift3d/kouprey.py`: `TokenRoutedNet(c_tok, head_mode="roi"|"finding"|"compartment", anywhere_max=False)`.
  `roi` keeps the state dict byte-compatible (mangabey `best.pt` loads strict). `compartment` flips the lateral ROI
  along U inside `forward` (so deploy needs no change), shares `task_emb` across sides, maps lateral to the medial
  `roi_emb`, adds a zero-init 2-entry `side_emb`; `finding_bias` stays per finding.
- `scripts/train_lift3d_folds.py`: `--route-head`, `--anywhere-max`, `--train-label-table` (loss targets only; holdout,
  train, hard metrics on default labels); all recorded in `scores_folds.json` and in `best.pt` config.
- `src/lift3d/infer_kouprey.py` / `scripts/package_kouprey_weights.py`: head mode read from the checkpoint config.

Smoke (CPU, 16 train / 12 val, 2 epochs, compartment + anywhere-max + mix): trains, writes every artifact, deploy
loader rebuilds `compartment/True`, mangabey rebuilds `roi/False`. Unit checks: lateral = mirrored medial ⇒ identical
lateral/medial logits; unmirrored copy ⇒ different; gradients reach every head parameter.

## Not built (next formulations, in order)

1. zorse/indri side: tie the Medial/Lateral Meniscus and OA query vectors and readout rows (`dualstage/queries.py`,
   row `anchor`), anchors stay separate. Patch tokens are not mirrored there, so it is weaker than the kouprey version.
2. Full Spirit pipeline: mm-scale 2D crops per ROI from the slice caches, patch pretraining, transformer aggregator
   with XYZ tokens. ~1 week; only if `angwantibo` clears the ladder.
3. LCL crop (+42 mm, mirrored) paired with `mcl`: unsupervised (no LCL label), so skipped.
