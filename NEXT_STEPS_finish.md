# NEXT_STEPS_finish — promotions to the deadline (written 2026-10-19 01:20)

Deadline **2026-10-22 23:59 UTC = 2026-10-23 02:59 EEST** (`kaggle competitions list`). Kaggle days reset 03:00 EEST:
Oct 19, 20, 21, 22 = 20 slots. User 2026-10-19 01:1x: "promote what makes sense if lb looks good. Make sure we finish in time".

## Fold-0 LB probes that decided this
| probe | LB | control | verdict |
|---|---|---|---|
| matuku (loris + jitter + series adapters) | 0.944 | loris f0 0.941 | promote (pre-registered bar met; f3 +0.0037 k6) |
| takahe (DINOv2 all-in-one) | 0.942 | indri f0 0.939 | promote (offset +0.0627 vs +0.0557; blend member) |
| sunbittern (CoAtNet all-in-one) | 0.942 | loris f0 0.941 | inconclusive (+0.001) -> no x5 |
| tsessebe (Dawid-Skene labels) | 0.938 | gelada 0.940 | no |

## GPU queue v35r (`outputs/kouprey/queue_v35r.sh`, log `queue_v35r.log`, resume marker `queue_v35r.resume`)
Measured fold times: matuku 6.5 h, takahe 4.4 h, sunbittern 5.8 h.
1. hoiho f0 finishing (~02:15 Oct 19)
2. matuku f1, f2, f4 + merge `matuku-cv5`  -> ~22:00 Oct 19
3. takahe f1-f4 + merge `takahe-cv5`      -> ~16:00 Oct 20
4. sunbittern f1-f4 + merge (only if LB >= 0.944; each fold only if it ends by Oct 21 20:00) -> ~15:00 Oct 21
5. hispid-hare filler (info only; cannot be promoted in time)
Dropped for time: pateke, galidia, HPO resume, picathartes probe.

## Submission plan (pre-register each before the push; gated chains; cost model)
- **Oct 19 day (after matuku merge, before 03:00 Oct 20):** MATUKU-X5-K16 solo (CoAtNet, ~160 units T4x2, like LORIS-K16);
  MATUKU-TRI-MIX = matuku k16 .50 + potto .30 + galago .20 (220 units T4x2, = LORIS-TRI-K16-MIX 0.952 with loris -> matuku).
- **Oct 20 (after takahe merge):** TAKAHE-X5-K16 solo (80 units, batch 2); blend with takahe in a slot — keep total
  <= ~250 units on T4x2 (e.g. takahe at k6 = 30 units), weights from the offset rule.
- **Oct 21:** sunbittern x5 solo + blend if it promoted; otherwise reweights / best-blend variants.
- **Oct 22:** final pair, user's choice: best-LB blend + most robust same-family system (NEXT_STEPS_beyond_0950 §6).
  Submit anything new by ~16:00 EEST Oct 22 so it scores before the deadline.
