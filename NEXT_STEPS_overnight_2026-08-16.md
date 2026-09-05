# Overnight run — 2026-08-15 → 16. Round 1 closed; dual-stage stage 1 launched.

Written so the state is recoverable cold. Two things ran overnight: the confirmation seed for
round 1's only live result, and the first real 5-fold run of the dual-stage architecture.

---

## 1. Variant round 1 — CLOSED. No arm cleared the gate.

Reference **V0 = `models/cv5-12sl-60ep`**: DINOv2-small, 336 px cache and model input, 12 slices
per slot, slice band 0.20–0.80, 60 epochs, seed 2026, no added augmentation.
**CV 0.8424 ± 0.0093, OOF 0.8421, hard 0.6335, public LB 0.894.**

Gate (pre-registered in `docs/VARIANTS_round1.md`): mean paired per-fold delta > 0.004 **and**
sign holds on ≥4/5 folds.

| arm | run name | the one change vs V0 | CV | Δ | signs | NB p | hard Δ | verdict |
|---|---|---|---|---|---|---|---|---|
| V1a | `v1a-extent-12sl-band0595` | band → 0.05–0.95 | 0.8291 | −0.0134 | 0/5 | 0.000 | −0.0300 | **WORSE** |
| V3 | `v3-erase025-12sl` | coarse dropout p=0.25 | 0.8417 | −0.0007 | 2/5 | 0.737 | −0.0067 | flat |
| V4 | `v4-slotdrop015-12sl` | slot dropout p=0.15 | **0.8450** | +0.0026 | **5/5** | 0.014 | +0.0007 | below floor |
| V1b | `v1b-density-18sl-band0208` | 12 → 18 slices | 0.8438 | +0.0013 | 3/5 | 0.338 | +0.0045 | flat |
| V2 | `v2-res448-12sl` | 448 px model + cache | 0.8446 | +0.0021 | 5/5 | 0.136 | +0.0040 | below floor |

**What this bought, even without a score win:**

- **Widening the slice band is actively harmful** (−0.0134, 0/5, tail −0.0300). The outer slices
  of a knee series are largely soft tissue outside the joint; at fixed slice count they displace
  samples that carry signal. The notebook's original 0.20–0.80 band is now measured, not asserted.
- **We are not overfitting-limited.** Coarse dropout moved neither the score nor the val optimum
  (best epochs 21/30/31/31/35 vs V0's 19/21/29/32/37). Regularization is not the lever.
- **Coverage is saturated at 12 slices.** 3→12 was worth +0.021…+0.028; 12→18 is +0.0013.
  *Caveat:* 18 slices inside band 0.20–0.80 pads 35.7% of series (≈0.44 of 6 groups repeat one
  slice three times), so this measures 18-as-samplable, not 18-distinct.
- **Two small consistent positives**, V4 (+0.0026, 5/5) and V2 (+0.0021, 5/5). Both below the
  floor. V4 also moved its val optimum later on every fold — the signature of a regularizer that
  bites, and the thing V3 conspicuously lacked.

**Methodological note for the next round.** The 0.004 floor was calibrated as ~2× *single-fold*
same-seed noise, but it is being applied to a 5-fold *paired mean* whose standard error is ~0.0004.
Those are different quantities and the floor is arguably over-conservative for the latter. It was
pre-registered, so it stood — but the next round should state up front which statistic governs.

**Not yet done:** the arms were never blended. Five complete OOFs over all 4407 studies now exist
from genuinely different models, and per the contract a member's blend value is its *decorrelation*,
not its accuracy — V1a at −0.0134 standalone may still add. **This is free (no GPU) and is the
cheapest remaining shot at a real gain.** Do it first thing.

## 2. `v4-slotdrop015-12sl-seed7` — the confirmation run

V4 repeated at **seed 7**, everything else identical. Launched 00:20. This is what the gate
prescribes for a winner, and it is the difference between "we think slot dropout helps" and
"we know it does". `scripts/train_folds.py` gained a `--seed` flag for it (previously the seed was
a hard-coded constant; the flag threads through `config.SEED` so the per-fold `torch.manual_seed`
and the recorded metadata all move together).

Read it with:
```
uv run python scripts/compare_variants.py --base models/cv5-12sl-60ep \
    models/v4-slotdrop015-12sl models/v4-slotdrop015-12sl-seed7
```
If seed 7 also lands ~+0.002…+0.003 with a consistent sign, slot dropout is real but small, and
belongs in the default recipe regardless of the floor.

## 3. Dual-stage — what was built tonight

The architecture was already bench-proven (`NEXT_STEPS_dualstage.md` §6b). Three production
pieces were missing and are now written:

- **`src/dualstage/cache_memmap.py`** — the full-corpus 24-slice cache as an on-disk
  `np.memmap`, `(4407, 6, 24, 336, 336)` uint8 = **66.7 GB** at
  `cache/dualstage_24sl_336px/`. Resumable: a per-study `done` flag is written *after* the pixel
  flush, so a crash re-decodes one study rather than leaving a half-written one marked complete.
  It refuses to attach to an existing cache whose shape or band differs — the same failure the
  baseline's `cache_tag()` guards against. **Measured 4.7 study/s, full build ~16 min.**
- **`scripts/train_dualstage_folds.py`** — the 5-fold driver. `loops.py` scores *in-sample* only
  (correct for a memorisation bench, useless for a real run), so this adds held-out validation
  every epoch, val-optimal checkpointing, per-fold `best.pt` / `preds_val.csv`, incremental
  `oof.csv`, and `scores_folds.json` in the same schema `register_folds.py` already consumes.
  It mirrors `train_folds.py` deliberately: same frozen folds, same labels, same weighting, same
  seed, same horizon — so the comparison to 0.8424 is apples-to-apples.
- **A `--seed` flag on `scripts/train_folds.py`** (see §2).

**Smoke-tested end to end on a 64-study cache**: stage 1 trains, validates, checkpoints and writes
predictions; stage 2 loads a stage-1 checkpoint, promotes, and its epoch-0 holdout lands on
stage-1's best (0.6172 vs 0.6167 — the residual is almost certainly AMP tie-breaking on a
20-study holdout; the logit-level equivalence was measured at 9.54e-07 on the bench).
**Tighten this into a hard assert on logits before the stage-2 arms run for real.**

## 4. What to check first in the morning

1. `models/v4-slotdrop015-12sl-seed7/scores_folds.json` — does slot dropout replicate?
2. `models/stage1-BN/` — **the number that gates the whole new plan: does the CNN dual-stage
   beat 0.8424?** Read `scores_folds.json` and the per-fold curves.
3. Per the project's NN rule and the plan's own build order, **the first 5-fold dual-stage run is
   a plumbing test, not a verdict.** If it underperforms, run the `nn-forensics` checks before
   concluding anything about the architecture — the bench has only ever seen 24–64 studies at
   10–30× production learning rates.
4. The free blend of round 1's five OOFs (§1).

## 5. Known open items

- **Stage-1 wall-clock was not reliably estimated before launch.** The 64-study smoke suggested a
  much slower per-study rate than the plan's 3–5 h per 5-fold run, but that measurement is
  dominated by warmup, a cold memmap and GPU contention with the seed-7 run. A 1-fold/2-epoch
  probe on the full cache was run first to size it; see the launch log for the real number.
- The memmap reads 24 slices to use 12 (that is what enables the jitter), so it moves ~2× the
  bytes it needs. If I/O turns out to bind, halving `K_CACHE` is the lever.
- `env.py`'s memory gate is bypassed at inference by `adopt_config_globals` overwriting
  `CACHE_SLICES` from the manifest — logged in `NEXT_STEPS_dualstage.md` §1.8, still unfixed,
  not in scope here.
