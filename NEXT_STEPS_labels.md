# Relabelling the training targets: plan and resume doc (2026-09-15, NOT STARTED)

This comes from five research passes (Kaggle rules and host statements, API/Codex options, supervision literature,
discrete label representations, free LLM routes) plus the local gold check below. Nothing has been run. The local
machine is busy and no LLM calls have been made.

## Why relabel: the gap is the label DEFINITION, not report reading
- **Host statements (Kaggle 733343 / 733491 / 733826).**
  - Test labels and the 58 gold labels come from image review: 2 MSK radiologists, a 3rd adjudicates. "The same process was used for the testing set."
  - Image beats report, and borderline counts as negative.
  - Rubric:
    - effusion and Baker's: moderate or large only;
    - OA: ≥ ~1 cm with >50% cartilage-thickness loss;
    - contusion: marrow oedema without a fracture line;
    - fracture: acute cortical break;
    - synovitis: no threshold given;
    - ACL/MCL high-grade only and MCL acute only (**second-hand, confirm in 733343**).
- **OpenAI and other LLM APIs are explicitly allowed** for reading reports (733965, host, 2026-08-27). Report text must never be published. The consumer ChatGPT/Codex terms forbid programmatic extraction of output, so use Codex only to design the prompt.
- **Gold-57 vs the published v2 levels** (the soft targets we train on are NO 0.08 / UNK 0.28 / Y1 0.68 / Y2 0.82 / Y3 0.94). Share gold-positive per level:

  | finding | Y1 (mild) | Y2 | UNK |
  |---|---|---|---|
  | ACL | 0/5 | 1/5 | 0/4 |
  | MCL | 0/6 | 7/10 | 0/6 |
  | Effusion | 13/27 | 16/18 | 0/2 |
  | Contusion | 2/9 | 11/24 | 1/10 |
  | Synovitis | 7/9 | 6/7 | **14/41** (84 % of the corpus is UNK) |
  | Fracture | 1/4 | 10/13 | 4/26 |

- **The published table was already made by a frontier model** (the api_labeler default is claude-opus-5). An open 14B scored 0.860 vs 0.870 on gold, so reading quality is not the bottleneck.
- **Earlier label interventions all loosened the definition, and all lost on the LB:** down-weighting −0.004, second-LLM mix −0.001, the tenrec stacker −0.004. That this is the cause is a hypothesis.

## Representation: separate what a report says from what the rubric counts
Minimum attributes to extract per finding:
1. mention: mentioned / not mentioned;
2. hedge: definite / likely / possible / unlikely / definitely absent;
3. **rubric grade**, per finding (cut-off in bold):

   | finding | grades |
   |---|---|
   | ACL | intact / sprain or mucoid / low-grade partial / **high-grade partial** / complete / graft |
   | MCL | 0 / I oedema / **II partial** / III complete |
   | Meniscus | degeneration (signal 1–2) / **tear to surface** / complex–displaced / post-op |
   | OA, per compartment | ≤50 % depth / >50 % <1 cm or size unstated / **grade 3–4 ≥1 cm or full-thickness / bone-on-bone** |
   | Effusion | physiologic / small / **moderate** / large |
   | Baker's | none / small / **moderate–large** (+ ruptured) |
   | Synovitis | 0–3, cut-off chosen by leave-one-out (LOO) |
   | Contusion | degenerative marrow lesion / **traumatic contusion** / oedema attached to a fracture (→ Fracture) |
   | Fracture | old or healed / stress–insufficiency / **acute** |

4. acuity: acute / chronic / post-op;
5. size;
6. an evidence quote in the original language.

## Variants (names checked unused 2026-09-15)
Every model arm uses the same production recipe (window-MIL, full-data ×1 for LB probes; 5-fold for local OOF); only the target table changes.

| arm | targets | LLM needed | isolates |
|---|---|---|---|
| **oribi** | published v2 levels **remapped per finding**: UNK → 0 for Baker's / OA / ACL / MCL / medial meniscus; synovitis UNK masked or prior 0.34; ACL/MCL Y1 → low. Mapping fit by LOO on gold, shrunk toward the rubric | no (free, CPU) | the definition fix alone |
| **nilgai** | CheXpert-4 per finding (POS / NEG / HEDGED / NOT_MENTIONED), NOT_MENTIONED masked per finding, HEDGED soft | yes (mention + hedge) | separating "hedged" from "not mentioned" |
| **duiker** | rubric-grade table above, hard target at the rubric cut-off, "present, grade not stated" as its own state | yes (grade, acuity, size) | rubric thresholds |
| **klipspringer** | duiker schema, target = P(rubric+ \| hedge, grade, finding): LOO shrunk logistic, lexicon prior (~10 pseudo-counts) | reuses duiker | calibrated soft values |
| **chevrotain** | duiker schema, factorised heads: presence at the rubric cut-off + ordinal severity (CORAL/SORD) + auxiliary "mentioned" head | reuses duiker | severity ranking inside positives |

## Extraction recipe (free / near-free)
- **Routes:**
  - (1) **DeepSeek API `deepseek-flash`**, open weights, ≈ $1–3 per pass, has top_logprobs. Opt out of training first; data stored in the PRC.
  - (2) **Qwen3.8-27B self-hosted** on the local 5090 when free (< 30 min/pass est., nothing leaves the box), or on a Kaggle TPU (availability poor).
  - (3) OpenAI API Batch (~$6–50/pass) as the frontier cross-check.
  - Rejected: OpenRouter free, Gemini free tier, Groq, Cerebras free (limits, training / publishing terms, or no logprobs).
- **Prompt:**
  - One report per call, English instructions, extraction in the original language, rubric + 6–10 multilingual few-shot examples in a cached prefix.
  - JSON field order: evidence quote → verdict → grade → acuity.
  - Non-thinking mode.
- **Certainty signal:**
  - Verdict on 5 levels (present / probable / possible / unlikely / absent), each with a distinct first token.
  - score = Σ p_k · s_k from top_logprobs over the allowed levels (s = 1, .8, .5, .2, 0).
  - "Not mentioned" is a separate flag.
  - Aggregate: rank-average of 2 models (DeepSeek-Flash + Qwen3.8-27B) + one translated-prompt variant. This gives continuous values (no ties) without stated-number precision.
  - Where logprobs are missing: self-consistency, N = 5, T = 0.7.
- **Discipline:** develop the prompt on non-gold reports spread across languages. Hash the prompt and the state table before any gold scoring.

## Validation (derived-label CV cannot arbitrate: the target itself changes)
- **A. Label level, gold-57.**
  - Per-finding and macro AUC vs published v2, paired bootstrap (2,000 resamples). Bar is +0.034 (2 × the measured sd 0.017).
  - Also report AUC on pairs untied in both tables, and P(gold+ | state) with Wilson intervals.
  - Soft-value remaps in the same order do not change label AUC; they are judged only through training.
- **B. LOO calibration** of state → probability: Brier / log-loss vs the published fixed values.
- **C. LB probes:** full-data window-MIL ×1, recipe of 56177732 (LB 0.935); only the table changes. |Δ| < 0.004 is inconclusive; two seeds preferred.
- **D. Local 5-fold:** reported vs published labels AND vs the new table; gold-57 OOF with per-study deltas.

## Order (proposal, awaiting the user)
1. **oribi** (CPU, free): build the table, run the gold label-level check and the LOO calibration.
2. Confirm the ACL/MCL rubric wording in 733343.
3. Prompt design on ~30 non-gold reports (Codex interactive or DeepSeek). Freeze, then one extraction pass of the duiker schema + hedge + mention (DeepSeek-Flash, ~$3). Qwen3.8-27B second reader when the GPU frees up.
4. Gold check A for nilgai / duiker; build klipspringer / chevrotain tables.
5. GPU when free: LB probes oribi → duiker (→ klipspringer / chevrotain), each full-data ×1.

## Qwen3.8 extraction (labels_qwen38_rubric_v1, local, 2026-09-16)
Everything runs on the local 5090; no report text leaves the machine. Outputs in `cache/labels_qwen38_rubric_v1/`.

- **Runtime:** a separate venv `/home/babi/llm-env` (uv-managed CPython 3.12.12, which has the `Python.h` Triton needs to
  build its CUDA helper; the system python 3.12 lacks it). Installed: `vllm==0.29.0` only; it pins torch 2.13.0+cu130,
  transformers 5.17, xgrammar 0.2.7, flashinfer. It is kept out of the project env because it pins its own torch/transformers.
- **Weights:** `RedHatAI/Qwen3.8-27B-INT4` (W4A16 GPTQ group-128, 19.5 GB, HF cache), loaded with
  `language_model_only=True` (no vision tower). NVFP4 checkpoints (nvidia 21.9 GB, unsloth 23.4, Inferact 26.4) and FP8 (30.9)
  leave no room for KV and linear-attention state next to the ~7 GB of 3dgs viewers under a 30.5 GB card cap.
- **Code:**
  - `scripts/labels_qwen38_prompt.py`: prompt, 10 synthetic few-shots, grammar, state tables, `prompt_hash()` (stdlib only).
  - `scripts/labels_qwen38_devset.py`: 36 non-gold dev reports.
  - `scripts/labels_qwen38_extract.py`: vLLM run (llm-env).
  - `scripts/labels_qwen38_tables.py`: nilgai / duiker / certainty_soft / per_cell_long / mask.
  - `scripts/labels_gold_check.py`: refuses to run before the freeze.
- **Certainty mechanism:** the output is greedy and constrained by a regex grammar. Every categorical value has a distinct
  first token within its field (asserted against the tokenizer). Raw top-20 logprobs at that token, renormalised over the
  allowed values, give the distribution. `mass` = raw probability the allowed set held.
- **Masking:** `--train-label-table` replaces only targets. Weights still come from the published table, so a table's conf 0
  is ignored, and under `load_targets` conf 0 is weight 0.25, not 0. To mask NOT_MENTIONED cells, add
  `--cell-weights cache/labels_qwen38_rubric_v1/nilgai_mask_cell_weights.csv`. That file skips gold studies and studies
  whose 12 cells are all unmentioned, because `apply_cell_weights` refuses to zero a whole study.

**Measured on the 5090 (2026-09-16), all with the 3dgs viewers at ~7.2 GB on the card:**
- Frozen prompt **p1 = `3d6c9fef295db61a1f6bbc4013750f454d9e9427d576913300b90c3d0ab976ed`**, schema v1, 10 few-shots.
- Load 26 s warm (89 s on the first compile). Full pass 0.26 rep/s, 160 out tok/s, ~622 output tokens/report,
  **ETA ~4.7 h for 4,407 reports**; dev-set rate was 0.33 rep/s with a larger KV cache.
- **Card peak 29,284 MiB** with `--reserve-mib 2400` (watchdog 30,500). Sizing rule that actually holds:
  `peak ≈ card-used-at-launch + pool + ~1.2 GB`, where `pool = total × gpu_memory_utilization`. The ~1.2 GB is
  allocated outside vLLM's pool (Triton workspaces, cudagraphs) and is NOT in vLLM's own accounting, so predicting
  the peak from the utilization alone understates it — predictions missed by 1.1 GB before this was calibrated.
- The reserve trades throughput for safety: 2,400 MiB → KV 33,731 tokens (~4.7 h); 1,400 MiB → KV 53,007 tokens
  (~3.7 h) but only 243 MiB of headroom, which the viewers' 800 MiB drift can erase.
- Prefix caching works (**73.1 % hit rate**, mamba cache mode `align`): the 10.8k-token prefix is not re-prefilled.
  The limit is concurrency — 8 running / 10 waiting — because KV plus ~150 MB of linear-attention state per
  sequence is memory-bound next to ~18.6 GB of weights. Generation ~30 tok/s per sequence is normal for 27B int4.
- Read-out health on the dev set: **zero flags**, mean raw allowed-value mass **0.9999**, mean argmax probability
  0.98 with only 6 % of cells below 0.9. Sharp distributions mean `certainty_soft` behaves close to binary.
- Dev gates passed: mild/partial ACL and MCL below the cut-off, small effusions negative (3/36 effusion cells cross
  the cut-off vs ~60 % YES in v2), unmentioned synovitis maskable at conf 0, Stoller grade I–II separated from
  grade III, soft-tissue contusion not counted as bone contusion. **The dev set has no high-grade MCL tear**, so the
  positive side of that cut-off is untested on real reports.

## 🔴 RESULT — gold check, 2026-09-16 (`outputs/labels/qwen38_rubric_v1_gold_check.json`)

Full pass done: 4,407 reports, 2,742,344 output tokens, 289.9 min, 0 parse failures, card peak 29,305 MiB.

**Label-level macro AUC on the 57 matched gold studies. Nothing here beats the published v2 table.**

| table | macro AUC | Δ vs v2 | 95 % CI (2,000 paired boot) | AUC on pairs untied in BOTH |
|---|---|---|---|---|
| **v2 (published)** | **0.8700** | — | — | — |
| certainty_soft | 0.8591 | −0.0109 | [−0.0341, +0.0104] **spans 0** | 0.9237 vs v2 0.9413 |
| nilgai | 0.8258 | −0.0442 | [−0.0655, −0.0237] | 0.9587 vs v2 0.9617 |
| duiker | 0.7879 | −0.0822 | [−0.1137, −0.0509] | 0.9537 vs v2 0.9620 |

Diagnostics: soft certainty alone **0.8642** (the best single signal we produce, indistinguishable from v2);
P(grade ≥ cut-off) alone **0.6873** — the rubric-grade dimension by itself ranks gold far worse than the hedge
dimension. The v2 reference reproduces its documented 0.870, so the harness is sound.

**Read the duiker gap correctly: it is mostly TIES, not mis-ranking.** On pairs where both tables discriminate,
duiker scores 0.9537 against v2's 0.9620 — a 0.008 gap. A hard 0/1 table ties most pairs by construction and AUC
punishes that; it is not evidence that the rubric states are wrong.

**The states are in fact well calibrated — P(gold+ | state), Wilson 95 %:**
- duiker POS is nearly pure: ACL 21/21, PF OA 10/10, Baker's 6/7, Medial Meniscus 23/27, Effusion 20/24, MCL 9/12.
- grade ladders are monotone: ACL INTACT 0/21 → SPRAIN_OR_MUCOID 1/5 → LOW_GRADE_PARTIAL 1/6 → NOT_STATED 4/8 →
  HIGH_GRADE_PARTIAL 3/3 → COMPLETE 14/14; MCL INTACT 0/32 → GRADE1 0/5 → GRADE2 7/10 → GRADE3 2/2.
- **Where it loses is the negative side, and the cause is measurable**: Effusion graded SMALL is already
  **13/22 = 59 % gold-positive** and NONE_OR_PHYSIOLOGIC is 1/9, so the rubric's "moderate or large" cut-off is
  stricter than the radiologists' actual reads. duiker NEG holds 14/31 gold positives for Effusion, 7/33 for PF OA,
  5/20 for Baker's, 4/18 for Fracture.
- Unmentioned synovitis is **14/41 = 34 % gold-positive**, reproducing the documented figure exactly. It must be
  masked, never trained as a negative.

**κ vs v2 verdicts on all 4,406 covered reports** (nilgai 3-class / duiker binary): ALL 0.810 / 0.570;
es 0.896/0.661, en 0.859/0.614, fr 0.836/0.378, nl 0.811/0.558, el 0.780/0.610, de 0.764/0.517, tr 0.725/0.517,
bg 0.711/0.555, hr 0.640/0.408. Reading quality is weakest on Croatian, Bulgarian and Turkish — the languages whose
reports lean hardest on Stoller-style grade numbers.

**What this does and does not say.** It does not say the rubric hypothesis is wrong: the label-AUC test is
confounded by ties for a hard table, and the real question — what a model trained on these targets scores — is
untested. It does say that a hard cut at the rubric threshold, applied to *report* text, throws away gold positives
the reports do describe, most sharply for effusion.

### klipspringer (2026-09-16, same JSON) — calibrated state values do NOT survive honest held-out scoring

`scripts/labels_klipspringer.py` → `cache/labels_qwen38_rubric_v1/klipspringer.csv` (+ `_loo_gold`, `_cv5_gold`,
`_mapping.json`). State = grade argmax, with NOT_STATED falling back to a certainty bucket
(`NS_ASSERTED`/`NS_HEDGED`/`NS_NEGATED`) and `NOT_MENTIONED` its own state; target =
`(k·prior + gold_pos)/(k + n)`, k = 4, **prior = duiker's hard rubric decision** (0.85 at/above cut, 0.10 below).
Masking is unchanged, so reuse `nilgai_mask_cell_weights.csv`.

| estimate | macro | Δ vs v2 | 95 % CI | untied-pair AUC |
|---|---|---|---|---|
| in-sample (fitted on the same 57) | 0.8694 | −0.0007 | [−0.0188, +0.0157] | 0.9382 vs 0.9412 |
| **5-fold cross-fit (headline)** | **0.7980** | −0.0721 | [−0.0959, −0.0484] | 0.8770 vs 0.9357 |
| leave-one-out | 0.7672 | −0.1029 | [−0.1289, −0.0774] | 0.8677 vs 0.9340 |

**LOO < CV < in-sample reproduces the oribi artifact exactly** (there: 0.796 / 0.830 / ≈v2). Holding a study out moves
its own state's value *against* its label, anti-ordering everyone sharing that state, so LOO is biased low and
in-sample biased high; the truth is bracketed and the label test cannot resolve it. But even the least distorted
honest estimate (0.798) sits below `certainty_soft` (0.8591) and below v2, so **klipspringer does not clear the bar.**

The informative detail is the untied-pair column: klipspringer CV5 scores 0.877 where duiker scores 0.9537. It is not
merely tying fewer pairs — held-out fitted values actively **mis-order** them. Cause is sample size, not principle:
~7 states × 12 findings ≈ 84 free values estimated from 696 gold cells, and only 27 of those cells (3.9 %) sit in
states with n ≤ 3, so this is not a few tiny cells — most states carry n = 5–20, which is simply too noisy at 57 gold
studies. The fit also has visible non-monotonicities it never had to respect (Fracture OLD_OR_HEALED 0.28 with n=1
against STRESS 0.44 and ACUTE 0.65; Baker's RUPTURED 0.49 under MODERATE_OR_LARGE 0.84).

**Two independent results now say the VALUE dimension is not where the gain is**: oribi recalibrated values and the LB
did not move (0.934 vs 0.935); klipspringer recalibrates them far more richly and does not survive held-out label
scoring. What remains untested is the STATE dimension — which cells count positive — and only training can test it.

### Two cheap refinements, both negative (2026-09-16, CPU) — `scripts/labels_label_variants.py`

**(a) `duiker_effsmall` — effusion cut moved MODERATE → SMALL. It does not work, and the reason is exact.**
Effusion `SMALL` is 13/22 = **59.1 %** gold-positive, and effusion prevalence in gold is 34/57 = **59.6 %**. A state
whose positive rate equals the base rate carries **no discriminative information**, so promoting it cannot help:
the negative group gets purer (31 cells @ 45 % → 9 @ 11 %) but the positive group gets diluted (24 @ 83 % → 46 @ 72 %).
Effusion AUC **falls** 0.7072 → 0.7027 in-sample and 0.6496 under the threshold-selected cross-fit; macro 0.7879 →
0.7875 / 0.7831. Every other column is identical to duiker by construction. The cross-fit picked the **original
rubric cut in 4 of 5 folds** — the data prefers the rubric here. This kills my own option (a): the "59 % positive"
figure that motivated it is not evidence of a mis-set threshold, it is the prevalence.

**(b) `klipspringer_pav` — monotone ladders via weighted PAV. Free, tiny, does not change the verdict.**
All inversions removed (Fracture and Baker's ladders now non-decreasing; `inversions_remaining_after_pav` is empty),
no parameters added. In-sample 0.8693 (vs 0.8694), **CV5 0.8015 (vs 0.7980, +0.0035)**, LOO 0.7676 (vs 0.7672). An
honest but negligible gain, still far below v2 (0.8700) and `certainty_soft` (0.8591).

**Decomposition worth keeping:** the fitted route helps where states are many-valued and well populated and hurts
where the fit is degenerate. klipspringer_pav CV5 vs duiker per finding — Medial OA 0.881 vs 0.798, Baker's 0.888 vs
0.739, PF OA 0.837 vs 0.750, ACL 0.982 vs 0.957; but Synovitis 0.559 vs 0.691, Lateral Meniscus 0.744 vs 0.833,
Contusion 0.674 vs 0.774. Synovitis has essentially three usable states and the fit collapses its ranking.

**Standing after all variants: `certainty_soft` (0.8591, CI spanning zero against v2) is the best table we have at
label level, and no refinement of the hard/fitted routes beat it.** The LB probe arbitrates.

**Next formulations, ranked by the evidence above (user decides what runs):**
1. **Move the effusion cut-off to SMALL** (measured 59 % positive at SMALL vs 11 % at NONE_OR_PHYSIOLOGIC). Cheapest
   change with the largest measured miscalibration behind it; rebuild duiker only, no re-extraction.
2. **klipspringer**: replace the hard cut with the measured P(gold+ | finding, state), LOO-shrunk. This attacks both
   the tie problem and the calibration gap, and every state's counts are already in the gold-check JSON.
3. **Train on `certainty_soft`** (label-AUC indistinguishable from v2 while carrying the rubric grades), with
   `--cell-weights` masking the unmentioned cells.
4. Only then an LB probe, full-data ×1 on the 56177732 recipe, since |Δ| < 0.004 is inconclusive there.

**Post-pass pipeline dry-run (2026-09-16, on the first 319 records while the corpus was still extracting).** Both
downstream steps were validated before the pass finished, so nothing waits on a bug at the end:
- `labels_qwen38_tables.py` builds all six artifacts; the new assertions pass (no NOT_MENTIONED cell gets a positive
  target, none exceeds conf 0.25); `per_cell_long.parquet` checks out — probabilities sum to 1.0 for every
  (study, finding, field) group and exactly one option per group is the argmax; the mask file is all `mult=0`.
- `labels_gold_check.py` runs end to end. It needs `uv run --with pyarrow` only for the parquet, not for the check.
  Use `--out <scratch>` for any dry run so a partial result can never land at the real artifact path.
- Bootstrap hardening that this caught: a resample where no finding has both classes yields a NaN macro AUC, and a
  plain `np.quantile` then turns the whole CI into `null`. The CI now drops non-finite resamples and reports
  `n_boot_usable` alongside, so a degenerate bootstrap is visible instead of silent.

**First corpus-scale signal (partial, 319 reports) — the rubric tightening is real and is where it should be.**
Positive rate, `duiker` vs `nilgai` vs published v2 YES:

| finding | duiker + | nilgai POS | v2 YES |
|---|---|---|---|
| ACL | 9.1 % | 14.7 % | 28.2 % |
| MCL | 5.0 % | 5.0 % | 16.0 % |
| Effusion | 27.3 % | 48.6 % | 59.9 % |
| Contusion | 12.2 % | 11.3 % | 26.0 % |
| Medial OA | 18.2 % | 37.9 % | 37.0 % |
| PF OA | 18.8 % | 45.1 % | 46.1 % |

`nilgai` tracks v2 closely on the report-level findings (it records what the report says), while `duiker` is far
below it exactly on the findings the rubric restricts. That is the separation the whole schema exists to produce;
whether it helps is for the gold check and an LB probe to say, not this table.

Rerun:
```bash
cd ~/projects/rsna-knee-abnormality-2026
# env (once)
uv python install 3.12 && uv venv /home/babi/llm-env --python 3.12 --managed-python
uv pip install --python /home/babi/llm-env/bin/python vllm==0.29.0
# dev set + dev iterations (non-gold only)
uv run python scripts/labels_qwen38_devset.py
nvidia-smi   # size --gpu-util from what is free; the watchdog exits above --card-limit-mib (31200)
# sm120 (5090): FlashInfer is unusable here and BOTH paths to it must be closed. It JIT-compiles its kernels; the system
# nvcc is 12.4 ("SM 12.x requires CUDA >= 12.9", surfacing as the misleading "FlashInfer requires GPUs with sm75 or
# higher"), and pointing CUDA_HOME at the venv's nvcc 13.4 only moves the failure into its bundled CCCL headers.
#   path 1: the attention backend  -> --attention-backend TRITON_ATTN (now the default in the script)
#   path 2: the top-k/top-p sampler, which JIT-compiles during warm-up even under greedy decoding
#           -> VLLM_USE_FLASHINFER_SAMPLER=0 (the script sets this itself before importing vLLM)
# Both failures happen during engine init, before any token is generated, and are NOT out-of-memory.
/home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --uids-file cache/labels_qwen38_rubric_v1/dev_uids.json \
    --out cache/labels_qwen38_rubric_v1/dev_<prompt_version>.jsonl
/home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --show cache/labels_qwen38_rubric_v1/dev_<prompt_version>.jsonl
# freeze (refuses to overwrite), full pass (resumable; refuses if the hash differs from the freeze)
/home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --freeze
/home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --all --out cache/labels_qwen38_rubric_v1/raw.jsonl
# tables + gold check (project env)
uv run --with pyarrow python scripts/labels_qwen38_tables.py
uv run python scripts/labels_gold_check.py --boot 2000     # -> outputs/labels/qwen38_rubric_v1_gold_check.json
```

## ⚠️ Training on the Qwen rubric tables REQUIRES the mask file (2026-09-16)
`nilgai` / `duiker` / `certainty_soft` all give NOT_MENTIONED cells a 0 target. Training on any of them with
`--train-label-table` ALONE turns every unmentioned cell into a hard negative — for synovitis that is **84 % of the
corpus** against gold's **~34 %** positive rate, which poisons the run. Always add:

```
--cell-weights cache/labels_qwen38_rubric_v1/nilgai_mask_cell_weights.csv
```

- `--cell-weights` scales **training loss weights only**; targets `Y` and holdout scoring are untouched
  (`scripts/train_v2_folds.py:393`), so the probe stays a single-variable change vs the oribi/published-label control.
- It refuses a file that would zero every cell of a study (that would alter the kept-study split); the mask file
  already skips all-unmentioned studies and gold studies.
- **Verification:** the training log must print `CELL WEIGHTS ... kept-study set unchanged`. If that line is absent the
  mask was not applied — kill and relaunch.
- The tables builder now asserts no NOT_MENTIONED cell gets a positive target or conf > 0.25, and warns about this trap.
