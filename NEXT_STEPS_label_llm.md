# NEXT_STEPS_label_llm — better supervision for the image model from a local Qwen pipeline

Written 2026-10-07 after a grilling session. **Status: plan only. Nothing runs until the user says start.**
Priority when the GPU frees: this pipeline first, up to the teacher's LB probes; then the series-adapter arms
(`NEXT_STEPS_series_adapters.md`). **Wait for the user's explicit go.**

Goal, in the user's words: fine-tune a Qwen only to get better supervision for the image model. The submitted
model stays an image model.

Sources: `docs/research_llm_finetune_niche.md` (literature), `docs/kaggle_label_discussions.md` (all 165 threads +
67 notebooks, corpus under `outputs/kaggle_discussions/`), memory `label-definition-mismatch`,
`local-llm-serving-5090`, `NEXT_STEPS_labels.md` (September label work and its four LB nulls).

---

## 0. Facts this plan is built on

| fact | value | source |
|---|---|---|
| Gold-58 labels and test labels | image reads by 2 MSK radiologists + adjudicator; borderline = negative; report not used | threads 733343, 733826, 733491 |
| Published table (`report_labels_v2`) on gold-58 | macro AUC **0.870** | NEXT_STEPS_labels.md |
| **Image OOF on gold-58 (measured 2026-10-07)** | zorse ×5 **0.889**, wmil ×5 0.884, bharal ×5 0.872 | this session; rank-per-fold OOF, 58 studies, 12 labels |
| Other text tables on gold-58 | Qwen3.8-27B rubric 0.857, lexicon 0.814, open 14B 0.860 | cache/labels_*, NEXT_STEPS_labels.md |
| Four label interventions on the LB | rubric grades −0.043, recalibrated values −0.001, second-LLM mix −0.001, noise down-weighting −0.004 | CLAUDE.md |
| Gold-58 as predictor of LB transfer | wrong twice (rubric table ≈ v2 on gold, −0.043 on LB) | CLAUDE.md |
| Competitors' zero-shot tables on gold | 0.85–0.89 regardless of model; 2-reader blends 0.89–0.90 | kaggle_label_discussions.md |
| Text-LLM fine-tuning by competitors | none on reports; MedGemma attempt "didn't help much" | same |
| What moved LB for others | image-OOF blended into labels (≥50/50), image-guided re-adjudication (+0.007), pseudo-labels, architecture | 735304, tasmeemreza dataset, 745949 |
| Where the residual is | silence (synovitis unmentioned 73–84%, 31–36% of those positive); "small/mild" thresholds | 733932, 743148, deathmatch notebook |
| Raw continued pre-training at ~1–2 M tokens | measured BELOW base on closed-book QA (EntiGraph) | research doc |
| SFT at n ≤ 100 reports | LoRA Llama-3.1-8B 90.0% exact match vs GPT-4 86.1% on clinical extraction | research doc |
| QLoRA memory on the 5090 (~29 GB usable) | 14B ~8.5 GB @ 2k ctx; 27B ~22 GB @ ≤1k ctx; 32B ~26 GB | research doc (Unsloth) |
| Report lengths | median ~977 chars, p95 ~2,118, max 4,743; languages en 40 / ? 19 / es 13 / tr 12 / de 6 / nl 4 / it 3 / pt 2 / fr 2 % | cache/report_emb_bge-m3 |
| Local LLM serving | Qwen3.8-27B-INT4 under vLLM 0.29, TRITON_ATTN, no FlashInfer; 4,407 reports in 290 min with 0 parse failures; peak 29.3 GB | memory local-llm-serving-5090 |

**Plain reading of the facts.** The image model already agrees with the radiologists better than any report table
does. A text model can read more consistently, but it cannot learn a definition of "positive" that the report does
not carry. The lever that worked for others, and that our September work never tried, is letting the image model's
own out-of-fold view decide the cells the report leaves open.

---

## 1. Decisions (settled with the user, 2026-10-07)

| decision | answer |
|---|---|
| Output of the LLM per report | structured per-finding record: **status** (present / absent / not mentioned / uncertain / **I don't know**), **grade** in the host rubric's terms, **location**, **verbatim evidence span + acuity** |
| Supervision | no frontier API. Teacher = local Qwen3.8-27B-INT4 (proven). Student = Qwen3-14B QLoRA, trained on the teacher's answers |
| Questions | fixed templates written by Claude, one per finding × field; frozen and hashed before any scoring |
| **"I don't know" rule (user, important)** | every question's answer space includes "cannot be determined from this report"; teacher and student both; abstentions kept in the training set at their natural rate; never mapped to a hard 0/1 |
| Languages | two teacher readings per report: native, and an English translation (translation by the same 27B). Disagreements → "uncertain" (default) |
| Record → label | fixed rubric rule written once, nothing fitted on gold; variants are separate tables |
| Label tables to probe | **(1)** report-only; **(2)** report + fold-honest image OOF as tie-breaker on ambiguous cells; **(2c)** shuffled-OOF control; plus rule variants (§4) |
| Judge | gold-58 paired bootstrap vs v2 as a filter → **one LB probe per table** (full-data ×1 production run vs the identical run on published labels = 0.935, submission 56177732) |
| Teacher gate | the teacher's tables go to the LB even if gold shows no gain; the student is trained only if a teacher table transfers |
| Student arms | **(S1)** QA fine-tune only; **(S2)** pre-training on PubMed knee/MSK abstracts + our reports (gold held out) then the same QA fine-tune |
| Student format | train on (report, one question) → answer; infer one JSON record per report; verify one-call record == per-question answers on a held-out set |
| LB budget | no cap; each probe is a measurement |
| Scheduling | nothing runs until the user says start; label pipeline first, then series adapters |
| Deferred | using spans/locations to supervise the image model directly; external OAI data (eligibility unresolved, see `hirola` memory) |

---

## 2. Stage T — teacher pass (first GPU work, on the user's go)

### T0. Question templates (CPU, Claude writes, user reviews)
- Per finding f ∈ 12, four questions: status, grade, location, evidence+acuity. Grade vocabularies per finding from the
  host definitions (733343): effusion / Baker's none–small–moderate–large; OA none–mild–moderate–severe (cartilage loss
  >50 %, lesion ≥ ~1 cm); ACL none–partial–complete; MCL grade 1–3 + acute/chronic; meniscus none–degeneration–tear
  (+ type); contusion marrow-oedema with/without fracture line; fracture acute cortical break; synovitis present/absent
  (no host threshold; 737155 unanswered).
- Every question ends with the same instruction: answer "I don't know" if the report does not allow a determination;
  do not infer from silence; quote the supporting sentence verbatim in the report's language.
- Output: JSON with fixed keys; status enum includes `IDK`. Prompt + enums hashed → `cache/labels_llm_v1/prompt_freeze.json`.
- Design on ~30 non-gold reports spread across languages. **Gold-58 UIDs never enter prompt design.**

### T1. Teacher extraction (GPU, vLLM, ~10 h)
- Model `RedHatAI/Qwen3.8-27B-INT4`, venv `/home/babi/llm-env`, flags per memory (`--attention-backend TRITON_ATTN`,
  `VLLM_USE_FLASHINFER_SAMPLER=0`, reserve sized from measured free memory). Register with `monitor.py`.
- Pass A: native report. Pass B: translate report to English (same model, separate call, saved), then extract.
- One call per (report, finding) returning the four fields (48 → 12 calls per report per pass); certainty read-out from
  raw top-20 logprobs at the status token (method in memory). 2 × 4,407 × 12 ≈ 106 k calls.
- Outputs: `cache/labels_llm_v1/teacher_native.jsonl`, `teacher_translated.jsonl`, `translations.jsonl`, `per_cell.parquet`.
- Logged per finding: IDK rate, not-mentioned rate, native/translated agreement, parse failures (must be 0).

### T2. Record → tables (CPU)
- Merge rule: native and translated agree → that status; disagree → `uncertain`; either `IDK` → `IDK`.
- **Table R (report-only):** fixed rubric rule: present+grade ≥ host threshold → 1; present below threshold → 0; absent → 0;
  not mentioned → 0 except synovitis (masked); `uncertain` / `IDK` → masked (cell weight 0) with the finding's prior
  as target for monitoring only. Gold-58 rows keep their gold values (as today).
- **Table I (image tie-breaker):** as R, but for cells in {below-threshold, uncertain, IDK, not mentioned} the target is the
  fold-honest image OOF (zorse-cv5 rank-normalised, mapped to [0,1]); clear report statements are unchanged.
  Fold-honest = each study's OOF comes from the fold model that did not train on it; the table is then used for
  full-data training only, never for 5-fold CV scoring (it would leak).
- **Table I-shuf (control):** Table I with the OOF column permuted across studies. If I beats I-shuf on gold and LB, the
  image evidence is doing the work; if not, it was noise.
- Variants, same machinery, listed by evidence: **R+syn** (synovitis filled from effusion grade, 733932 +0.009 gold);
  **R-blend** (mean of R and v2 levels, the two-reader effect seen at 0.89–0.90); **R-lenient** (small effusion / mild
  grades → positive, the direction the gold analysis pointed at).

### T3. Gold gate (CPU, minutes)
- Label-level macro AUC on gold-58 per table vs v2 (0.870), paired bootstrap over studies, 2,000 resamples; also
  per-language AUC (free diagnostic), and AUC on pairs untied in both tables.
- IDK checks: abstentions concentrate on native/translated disagreements; confident answers more accurate than uncertain
  ones. If neither holds, say so — the IDK channel is then not carrying information here (one competitor found exactly that).
- The gate FILTERS variants; it does not decide. Any table within noise of v2 still goes to T4 if it is R or I.

### T4. LB probes (GPU 45 min each + one submission each; user submits)
- Production recipe = submission 56177732 (`window-MIL ×1 full-data, weight average ep 22–30`, no TTA, 0.935), with only
  the training label table swapped, exactly as `oribi` and `certainty_soft` were run. Same seed.
- Order: R → I → I-shuf → variants. Pre-register the band for each before pushing (≥0.938 = transfers; 0.933–0.937 =
  inconclusive; <0.931 = does not).
- Record every result in LEADERBOARD.md / EXPERIMENTS.md / CLAUDE.md submissions table with the implied offset.

**Decision after T4:** a teacher table ≥ +0.003 LB over 0.935 → Stage S. Otherwise report, keep the record (it is still
usable for the deferred span/location supervision), and hand the GPU to the series adapters.

---

## 3. Stage S — student fine-tune (only after a teacher table transfers)

### S0. Training set
- Examples: (report text, one templated question) → teacher's JSON answer for that (finding, field), from BOTH readings
  (native question on native text; English question on translated text). ≈ 2 × 4,407 × 48 ≈ 423 k examples before
  de-duplication; subsample to ~100 k with stratification by finding × status so IDK and rare positives keep their rate.
- Gold-58 reports excluded. A 200-report held-out set for format/agreement checks.

### S1. Arm `S1` — QA fine-tune only
- Qwen3-14B, QLoRA r 16, alpha 32, targets all linear; 2k context; lr 1e-4 (the knob the n≤100 paper found critical);
  1–2 epochs; bf16; Unsloth or HF PEFT in `/home/babi/llm-env`. ~2–4 h. EMA/early stop on held-out exact-match.
- Checks: exact-match per field on held-out vs teacher; IDK rate per finding ≈ teacher's; multilingual drift (per-language
  agreement must not fall below the teacher's by > 2 points — LoRA still forgets).

### S2. Arm `S2` — corpus pre-training then S1
- Corpus: PubMed abstracts matching knee MRI / meniscus / ACL / cartilage / effusion / synovitis (open), plus the 4,407
  reports as raw text (gold held out). Expect ~20–50 M tokens. One epoch QLoRA LM loss, then the S1 recipe.
- Prior: raw CPT at ~1–2 M tokens measured harmful; at 20–50 M it is untested for extraction. The arm exists to measure it.

### S3. Student inference and tables
- One JSON record per report in one call; verify on the 200 held-out reports that it matches the per-question answers
  (field exact-match ≥ 95 %, else fall back to per-question inference).
- Tables R_S1, I_S1, R_S2, I_S2 through T2 → T3 → T4. Student value = the student's table vs the teacher's on the LB.

---

## 4. What is NOT in this plan, and why
- Frontier API teacher (user decision).
- Fitting any mapping on gold-58 (klipspringer failed held-out with 84 parameters from 696 cells; GLC with 24 parameters
  is oribi-equivalent, null).
- Snorkel-style label model over several LLM readers (Qwen-mix approximated it, −0.001 LB; readers are correlated).
- Judging by derived-label 5-fold CV (circular; CLAUDE.md rule).

---

## 5. Risks, stated once
- **Circularity in Table I**: the image model teaches the next image model. Controlled by I-shuf and by the LB judge only.
- **Gold-58 cannot order tables that differ by < 0.02** (per-fold spread 0.70–0.96). Hence the gate filters, the LB decides.
- **Offset shift**: a table that changes what counts positive changes the local→LB offset of everything trained on it.
  Any 5-fold member trained on a new table needs its own solo submission before blend weight (CLAUDE.md rule).
- **Abstention as noise**: one competitor measured no signal in LLM abstentions. The T3 IDK checks decide whether ours carry any.
- **GPU sharing**: 27B vLLM at 29.3 GB peak and 14B QLoRA cannot co-run; sequence them. Check `nvidia-smi` before launch;
  the card is shared with the user's other jobs (memory `gpu-sharing-other-projects`).

## 6. Order of work when the user says start
1. T0 templates (CPU) → user review → freeze + hash.
2. T1 teacher pass (GPU, ~10 h, unattended; register in monitor.py).
3. T2 tables, T3 gold gate (CPU).
4. T4: R, I, I-shuf probes (3 × 45 min GPU + 3 submissions by the user), then variants.
5. Decision → Stage S or hand the GPU to `zebu` / `reedbuck` / `tapeti`.
