# NEXT STEPS — Bayesian HPO around indri (`zacatuche`) — 2026-10-16

User request: "apply Bayesian search". Status: **harness built and CPU-verified; launch script STAGED, not launched.**

- Harness: `scripts/hpo_indri.py` (Optuna 5.0 TPE + successive halving, sqlite storage, resumable)
- Staged launch: `outputs/kouprey/hpo_zacatuche_launch.sh.staged` (waits for queue_v34u, PID 1116277)
- Study: `zacatuche` (volcano rabbit; name checked unused in models/, EXPERIMENTS/LEADERBOARD/INDRI_PLUS/NEXT_STEPS_*, outputs/kouprey/)
- Outputs: `outputs/hpo/zacatuche.db`, `outputs/hpo/zacatuche_summary.md`, `models/zacatuche-t<NNN>/`,
  `models/zacatuche-t<NNN>-f3/` (fold-3 confirmations), `models/zacatuche-keval/` (k16/k22 reads)
- Dependency: `optuna` added with `uv add optuna --no-sync` + `uv sync --inexact` (pure Python; pulls sqlalchemy,
  alembic, mako, colorlog). `--inexact` because a plain sync would have UNINSTALLED 9 packages that are in the venv
  but not in the lock (viser, trimesh, requests, ...).

## Why

Every indri knob was set one at a time: jitter ±3 (huemul), adapters at lr 1e-5 (dorcopsis, after zebu collapsed at
1e-4), unfreeze 9 (zorse, +0.0022 vs 6, under the +0.004 gate), EMA 0.999 (bharal), k16 at eval. Most values were
inherited, not chosen: lr-encoder 8e-6, lr-new 1e-3 and k_train 4 date from the v2-dino recipe and were never swept
on the anchored-query + adapter model. One-at-a-time screens cannot see interactions. The obvious one here: the
adapter lr and the encoder lr both move the same 9 blocks, so their best values depend on each other.

## Search space (everything else = indri, `queue_v34t.sh` INDRI incl. mix labels)

| knob | range | indri | why this range |
|---|---|---|---|
| `--lr-encoder` | log 3e-6 … 3e-5 | 8e-6 | 8e-6 is the DINOv2 default since v2-dino; 4e-6 was proposed for DINOv3 and never run; 3e-5 is the CNN (loris) value. About 3x either side of indri. |
| `--unfreeze-last` | {6, 9, 12} | 9 | 6→9 measured +0.0022 (zorse); 12 (full fine-tune) never tried with adapters. |
| `--lr-new` | log 3e-4 … 3e-3 | 1e-3 | Never moved off 1e-3 on this family. LR-range-test memory: the 400-step sweep under-picked max_lr by about 13x on lift3d, so the high side is in. |
| `--factor-lora-lr` | log 3e-6 … 3e-5 | 1e-5 | zebu collapsed at 1e-4 (B 1.6e-3); dorcopsis was stable at 1e-5. The cap of 3e-5 stays 3x below the collapse. B stays at 16x A. |
| `--slice-jitter` | {0, 2, 3, 5} | 3 | 0 means slice aug OFF (trainer default ±1, the dorcopsis control). ±3 gave +0.0020 OOF (huemul, NB p≈0.14, hard −0.0073). ±2 and ±5 are untested. |
| `--ema-decay` | {0, 0.999, 0.9995} | 0.999 | 0.999 was +0.0058 OOF on bharal; 0.9995 is untested; 0 is the control. |
| `--k-train` | {4, 6, 8} | 4 | k8 = +0.0019 at eval on wmil; k_train 8 needed `--grad-ckpt` on gelada. The harness adds `--grad-ckpt` at k ≥ 8. factor-LoRA sets its view tags inside the checkpointed function (`src/dualstage/lora.py`), so this is checkpoint-safe. It also retries any OOM once with `--grad-ckpt`. |
| weight decay | — | — | **Not exposed** on this path: `config.WEIGHT_DECAY` is hard-coded; `--lora-wd` applies only to plain LoRA. |
| dropout | — | — | **Not exposed** for indri: `--lora-dropout` is plain LoRA only and `--fusion-drop` is the two-encoder path. |

Exposing WD or dropout would mean editing the trainer, which this harness deliberately leaves alone. That is a
separate decision.

## Fidelity schedule

- Resource = epochs. The trainer always runs with `--epochs 60 --patience 10`, so the onecycle schedule is identical
  to indri's. Trials are cut short by being killed, never by shortening the schedule.
- The harness reads `fold0_curve.jsonl` and reports the **running-best holdout k6** every epoch.
  - Pruner: `SuccessiveHalvingPruner(min_resource=4, reduction_factor=2)`, so rungs fall at **4 / 8 / 16 / 32 epochs**
    and each rung keeps the top half. Hyperband is available with `--pruner hyperband`.
  - A collapse watchdog prunes too, using the same rule as the queue (train < 0.70, or 0.10 below its max).
- **indri's own fold-0 curve is injected as a completed reference trial** (0.8827 @ep22, 32 epochs). The pruner judges
  trial 1 against indri at every rung, and this costs no GPU time.
- **Is rung 4 safe? Checked on history.** Across 85 past fold-0 curves (best between 0.86 and 0.90), the Spearman
  correlation between running-best at epoch k and the final best is:

  | epoch k | 4 | 6 | 8 | 16 |
  |---|---|---|---|---|
  | Spearman ρ vs final best | 0.75 | 0.82 | 0.84 | 0.93 |

  At every rung, halving would have kept **all 10** of the eventual top-10 runs.
  - **Caveat:** those runs mostly share lr 8e-6 / 1e-3. Warm-up lasts until epoch 9 (pct_start 0.15 × 60), so at
    epoch 4 a high-lr trial is simply further up its ramp. Rung 4 is biased toward fast early learners (short-horizon
    bias).
  - If the summary shows high-lr configs winning rung 4 and then fading, restart with `--min-resource 8`. That gives
    rungs 8/16/32 and costs about 2x per pruned trial.

## Objective, guardrails, gate

- Objective: fold-0 holdout macro AUC at k_eval 6, which is the selection metric, scored on v2 + gold. The k16 and
  k22 reads are taken only for the top-2 configs, as eval-only passes on their `best.pt`.
- **Fold-3 confirmation is built in.** The harness's last step re-runs the top-2 configs on fold 3 with no pruning
  (screen-promotion ladder: fold 0 → fold 3; fold 3 is the best single-fold estimator of the 5-fold mean).
  - References: indri f0 k6 **0.8827** (k16 0.8833, k22 0.8835); indri f3 k6 **0.8783** (ruru f3 0.8803).
- **Winner's curse:** the best of N trials on one fold is biased upward, by about +1 to +1.5σ for N of 7 to 20, with
  one-fold same-seed noise ≈ 0.0044 (wmil). So a fold-0 "+0.005" from HPO is weaker evidence than the same number
  from a single pre-registered screen. Fold 3 is the unbiased read.
- Gate: a config counts as a candidate only if **fold 0 AND fold 3 each beat indri by ≥ +0.004**. A candidate then
  goes through:
  1. 5 folds, as the indri successor, with an INDRI_PLUS.md row.
  2. The usual promotion chain.
- **LB pair:** only for the single top config. It is a single-member fold-0 submission against INDRI-F0-K16
  (0.939), pre-registered.
  - The single-fold LB over-read memory applies: ruru's fold-0 +0.004 became +0.001 at x5. A fold-0 LB pair can
    rank configs but cannot size a gain.
- Registration: every completed trial is registered with `register_folds.py` (`--campaign hpo-zacatuche`), and its
  `config.json` keeps the HPO block with the exact `rerun_cmd`.
  - Pruned trials keep a pre-launch `config.json` and `hpo_trial.json`, so they can be rerun by path. They are not
    registered because they have no `preds_val`.
  - The summary lists every trial, pruned ones included.
  - After a scored run, the usual LEADERBOARD/EXPERIMENTS/INDRI_PLUS entries are still owed by whoever reads the
    result. The harness does not write them.

## Budget and expected trial count

Cost is measured from indri: **365 s/epoch** on the 5090 (fold 0 and fold 3 logs, k_train 4, unfreeze 9). A full
unpruned trial runs about 33 epochs (best epoch 22–24, then patience 10), so **≈ 3.35 h**. Other configs are
ESTIMATES, not measured. The model assumes 75 % of an epoch scales with k_train and depth, and grad-ckpt costs ×1.3:

| config | ×indri epoch | full trial |
|---|---|---|
| k4, unfreeze 9 | 1.00 | 3.35 h |
| k6 | ~1.38 | ~4.6 h |
| k8 (+ grad-ckpt) | ~2.2 | ~7.4 h |
| unfreeze 12 / 6 | ~±7 % | |

Rung costs at k4: 4 ep 0.41 h, 8 ep 0.81 h, 16 ep 1.6 h, 32 ep 3.2 h.

With halving at rf=2, about 1/2 of trials stop at 4 epochs, 1/4 at 8, 1/8 at 16, 1/16 at 32 and 1/16 run to the
end. That averages ~10 epochs, i.e. **≈ 1.6 h per trial** with k ∈ {4,6,8} (≈ 1.2 h with `--k-train-choices 4,6`).

The confirmation reserve (2 × fold-3 runs + 4 eval-only reads) is ≈ 7.1 h and is taken out of `--gpu-hours` first.

| --gpu-hours | search h | expected search trials | of which TPE-guided (after 6 random) |
|---|---|---|---|
| **18 (default)** | ~10.9 | **~7** (~9 with k ∈ {4,6}) | **~1–3** |
| 30 | ~23 | ~14 (~19) | ~8–13 |
| 42 | ~35 | ~22 (~29) | ~16–23 |

**Honest read:** 18 h is mostly random search with pruning. TPE needs about 15+ trials over 7 dimensions before its
proposals beat random. If the GPU can be spared, **30–42 h with `--k-train-choices 4,6`** is the configuration that
actually exercises the Bayesian part.
- Mid-trial behaviour: a running trial is hard-stopped once search spend passes budget + `--grace-hours` (1 h).
- New trials stop starting once the next first rung would not fit.

**Deadline:** per memory the deadline is 2026-10-22. Six days covers 18 h of search, 5 folds of a winner (~17 h) and
its submissions, but only if HPO starts right after queue_v34u.

## Placement (recommendation)

- Start **right after queue_v34u (galago folds) finishes**, ahead of new fold-0 screens. Behind it in the queue:
  PROMOTION IS ALWAYS PRIORITY.
- HPO can be paused at any time for a promotion's GPU work: `kill -TERM <harness pid>`. The running trainer is killed
  and the trial is marked interrupted.
- Re-running the launch script resumes the study: the trial is re-enqueued into the same run dir and the trainer
  continues from `resume.pt`.

## Before launch (checklist)

1. `nvidia-smi`: the harness waits for ≥ 24 GB free per trial. The card is shared with the 3dgs viewers.
2. Optional, recommended, ~10 min GPU: k8 + unfreeze 12 memory. If it OOMs even with grad-ckpt, use
   `--k-train-choices 4,6`. The harness retries an OOM once with grad-ckpt; a second OOM marks the trial FAIL.
3. Optional: a gradient equality check of indri with `--grad-ckpt` on vs off (memory `stateful-adapter-checkpointing`).
   The code path sets tags inside the checkpoint, but it has not been measured for factor-LoRA.
4. Choose `GPU_HOURS` (env var in the launch script) and decide whether to pass `--k-train-choices 4,6`. The space is
   fixed once the study exists.
5. `mv outputs/kouprey/hpo_zacatuche_launch.sh.staged outputs/kouprey/hpo_zacatuche_launch.sh && nohup bash outputs/kouprey/hpo_zacatuche_launch.sh > outputs/kouprey/hpo_zacatuche.queue.log 2>&1 &`

Live: `tail -f outputs/kouprey/hpo_zacatuche.log`, `outputs/hpo/zacatuche_summary.md` (rewritten after every trial),
`uv run python monitor.py`. Both the harness and each trainer register with the monitor.

## CPU verification done (2026-10-16)

- **Dummy trainer**, a scratch stand-in with the same CLI and a synthetic curve whose optimum is at lr-encoder 1.2e-5.
  Study `zacatuche-smoke`, 17 trials, in `outputs/smoke_runs/hpo/`. Verified:
  - launch;
  - per-epoch curve read and pruning at rungs 4/8/16 (process group killed);
  - OOM → automatic `--grad-ckpt` retry;
  - wrapper SIGKILL mid-trial, after which the stale trainer was found and killed and the trial was re-enqueued into
    its run dir and resumed from epoch 4 with no duplicate curve rows;
  - wrapper SIGTERM, after which the trainer was killed and the trial resumed on the next start;
  - the replayed-random-config bug on restart, found and fixed (sampler seed offset by the trial count);
  - budget exhaustion stop;
  - top-2 confirmation (k16/k22 parse + fold-3 run);
  - summary table. TPE concentrated near the planted optimum after the random startup.
- **Real trainer**: `train_v2_folds.py --subset-n 8` on CPU (`CUDA_VISIBLE_DEVICES=`), study `zacatuche-realsmoke`,
  3-epoch schedule, `--min-resource 1`. The full path ran end to end in about 70 min:
  - trial 0 completed 3 epochs, with the curve read live each epoch;
  - trial 1 was pruned at epoch 1 and its trainer process group was confirmed gone;
  - the eval-only k16/k22 reads were parsed from `EVAL-ONLY [tag]`;
  - the fold-3 confirmation ran with the trainer's own k16/k22;
  - `register_folds.py` ran on both completed dirs and the HPO block (params + `rerun_cmd`) was merged back into
    `config.json`;
  - the summary was written to `outputs/smoke_runs/hpo/zacatuche-realsmoke_summary.md`.

  Subset scores are a memorisation check and are never results.

## CPU-cheap complement: Bayesian search over inference knobs (no retraining)

Candidates:
- k_eval per system: k6/10/16/22 reads exist for loris, indri, ruru and wmil/phascogale on fold 0 or 5 folds.
- TRI blend weights, searched on the 5-fold OOF.

Two honest limits:
1. **The search is tiny.** Three weights on a simplex plus one k per system is cheaper to grid exhaustively than to
   model; `scripts/blend_search.py` already does that under the size-corrected offset rule. TPE adds nothing at ≤ 4
   dimensions.
2. **OOF-optimal weights barely predict the LB.**
   - The offset rule says a blend's LB ≈ local + Σ wᵢ·offsetᵢ − size bias. Members' offsets differ (CoAtNet ~+0.069
     vs DINOv2 ~+0.063), so moving weight changes the offset term as much as the local score.
   - The gate analysis (`docs/gate_signal_2026-10-15.md`): a global reweight gains only **+0.0008 OOF**, under the
     0.002 floor.
   - The LB pair submitted 2026-10-16 tests this directly: **[LORIS-TRI-K16-W532]** 0.50/0.30/0.20, the direction
     OOF favours, vs **[LORIS-TRI-K16-W3525]** 0.35/0.25/0.40.

   Recommendation: **wait for that pair to tell the weight direction** before spending effort on OOF weight
   optimisation. If W532 wins, OOF-guided weights transfer and a constrained grid around it is worth one more slot.
   If W3525 wins, OOF weight-fitting is anti-predictive here and should stop.
   - k_eval per system needs no search either: one k16 view is the rule (ruru TTA 0.946 < single k16 0.948).
