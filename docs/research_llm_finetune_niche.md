# Fine-tuning an open LLM for niche radiology-report extraction — literature and recipes

Researcher brief, 2026-10-07. Literature/practice only; no code, no GPU runs.
Source verification: every link below was opened unless tagged `[NOT OPENED: reason]`.
Numbers quoted from a page that returned only a search snippet are tagged `[snippet only]`.

## 0. What the project already knows (binding constraints)

- Published label table `report_labels_v2` was produced by a frontier LLM (Claude Opus class) from
  the reports. Local Qwen3.8-27B-INT4 re-extraction: 0 parse failures. On gold-58 label-level macro
  AUC: v2 0.870, Qwen rubric `certainty_soft` 0.859 (CI spans 0), open 14B 0.860. Reading quality is
  not the obvious gap; the definition of "positive" is.
- Host facts (opened): labels come from **two MSK radiologists reading images, third adjudicates**,
  "ambiguous or borderline findings were graded as negative to favor specificity", reports were
  **not** used to make labels, and "discrepancies are plausible and expected because clinical
  reports typically involve one signing radiologist" while "the image-based labels use multiple
  readers with stricter image-based thresholds" (discussion
  [733343](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/733343),
  [733826](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/733826)).
  External LLM APIs are allowed for reading reports
  ([733965](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/733965)).
- Four label interventions returned null or negative on the LB (oribi −0.001, Qwen rubric −0.043,
  noise down-weighting −0.004, Qwen-mix −0.001). Memory note: **gold-58 label-level AUC did not
  predict LB transfer** (certainty_soft ≈ v2 on gold, −0.043 on LB). Any recipe here must therefore
  be judged first on gold-58 as an ordering device and then by a single LB probe, never on gold alone.

## 1. Domain-agnostic: how practitioners adapt an open LLM to a niche text domain

### 1.1 Continued pre-training (CPT) vs SFT vs preference optimisation

| Lever | Data regime where it pays | Evidence |
|---|---|---|
| CPT on raw domain text | 10^8–10^10 tokens; below that raw CPT is typically neutral or harmful | EntiGraph: raw CPT on a 1.3M-token corpus scored *below* the base Llama-3-8B on QuALITY (39.5%); synthesising 455M tokens from it with GPT-4-turbo lifted QA to 56.2%, log-linear in synthetic tokens ([Yang et al., ICLR 2025](https://arxiv.org/html/2409.07431)). Our 4,407 reports are ~1–2M tokens — raw CPT is in the "harmful" regime. |
| CPT with synthesised instruction pairs | Same small-corpus regime, but QA pairs over the corpus instead of raw tokens | Instruction Pre-Training: synthesising instruction-response pairs over domain corpora lets Llama3-8B match/exceed Llama3-70B on finance/biomedicine ([Cheng et al., EMNLP 2024](https://arxiv.org/abs/2406.14491)). |
| SFT on task pairs | Starts paying at **~50–100 examples** for narrow extraction; LIMA shows 1k curated examples suffice for general alignment | Fine-tuned Llama-3.1-8B (LoRA) reached 90.0% exact-match on clinical report IE with **43–100 training reports per task**, vs GPT-4 86.1% and a second human annotator 81.9%; single A40, 1–3 h ([Sci. Rep. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12749435/)). LIMA: 1,000 examples ([Zhou et al. 2023](https://arxiv.org/abs/2305.11206)). |
| DPO / preference | After SFT, when format is right but quality uneven; practitioner guidance 500–2,000 pairs | Blog-grade evidence only: "for JSON extraction and classification, SFT is sufficient" ([simmering.dev](https://simmering.dev/blog/llm-customization/)); OpenBioLLM used DPO + QLoRA on Llama-3 for medical QA, claims 86.06% avg vs GPT-4 82.85% ([HF card](https://huggingface.co/aaditya/Llama3-OpenBioLLM-70B)). No peer-reviewed evidence that DPO beats SFT for deterministic extraction. |

Practical reading for us: **SFT on extraction pairs is the only lever with evidence at our data size.**
CPT is only worth it as *synthetic* CPT (EntiGraph / Instruction Pre-Training style), and that
requires a frontier model to generate ~100× the corpus — tens of millions of tokens of API output.

### 1.2 LoRA/QLoRA vs full fine-tuning; what fits in 32 GB

- LoRA "learns less and forgets less": underperforms full FT in both CPT and IFT regimes, but keeps
  out-of-domain ability; full FT learns perturbations of rank 10–100× a typical LoRA
  ([Biderman et al., TMLR 2024](https://arxiv.org/abs/2405.09673)). For a narrow deterministic
  task LoRA's lower capacity is not the binding constraint.
- QLoRA (NF4 + double quant + paged optimisers) fine-tunes 65B on one 48 GB GPU at 16-bit-FT
  quality ([Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)).
- VRAM floor per Unsloth docs (absolute minimum, batch 1, short seq): QLoRA 7B **5 GB**, 14B
  **8.5 GB**, 27B **22 GB**, 32B **26 GB**; 16-bit LoRA 7B 19 GB, 14B 33 GB
  ([Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)).
  A secondary source puts practical 2k-context numbers at 14–18 GB for 14B and 22–26 GB for 32B,
  with 32B QLoRA ≈ 28 GB on a 5090 ([Spheron blog, snippet only](https://www.spheron.network/blog/gpu-vram-requirements-fine-tune-llm-2026/)).
- **Our fit (29 GB usable):** Qwen3-14B QLoRA at 2k context, batch 2–4 with grad-checkpointing:
  comfortable. Qwen3-27B/Gemma-3-27B QLoRA: feasible at ≤1k context, batch 1, checkpointing —
  reports are short (hundreds of tokens) so this is realistic but leaves no room for the vLLM server
  on the same card. 32B: marginal; do not plan on it. 16-bit LoRA on 14B does not fit.

### 1.3 Known failure modes

- **Catastrophic forgetting even with LoRA**: inverse-linear relation between fine-tuning gain and
  forgetting; forgetting grows as a shifted power law in parameters tuned and steps, and is not fixed
  by early stopping ([Kalajdzievski 2024](https://arxiv.org/abs/2401.05605)). For a single-task
  extractor we do not care about general ability, but we do care about **multilingual reading**
  degrading if SFT pairs are English-heavy — stratify SFT by report language.
- **Fine-tuning on facts the model does not know** is learned slowly and raises hallucination
  linearly ([Gekhman et al. 2024](https://arxiv.org/abs/2405.05904)). Teaching a *definition*
  (the rubric) is safer than teaching new facts.
- **Model collapse / self-generated data**: training on model-generated outputs erases distribution
  tails ([Shumailov et al. 2023](https://arxiv.org/abs/2305.17493)). For us the tail is exactly the
  rare positives (fracture, synovitis). Teacher-generated labels on *real* reports are fine; synthetic
  *reports* are the risk.
- **Format overfitting**: SFT on one JSON schema makes the model brittle to prompt variation — not a
  problem if inference uses the same frozen prompt, which it will.
- **Label leakage**: if the teacher's labels were themselves influenced by anything fold-dependent
  (they were not — frontier zero-shot is split-independent) there is no leak; but a student trained
  on image-model OOF (recipe R6) is fold-dependent and must be built per fold.

### 1.4 Distillation from a frontier teacher; student exceeding the teacher

- CheX-GPT: GPT-4 zero-shot pseudo-labelled 50k MIMIC-CXR reports; a BERT student trained on them
  scored macro-F1 **90.67 / 93.01** (Findings/Impression) vs GPT-4 **90.37 / 91.45**, CheXbert
  75.9/79.9, CheXpert 76.5/79.6 on the 500-report expert set — student marginally *above* teacher
  ([Gu et al. 2024](https://arxiv.org/html/2401.11505v2)).
- Llama-3.1-8B fine-tuned on GPT-4o labels for MIMIC-CXR disease detection reached micro-F1 0.91;
  trained on the noisier MIMIC labels it scored 0.67 vs the labels' own 0.63 — the student beat its
  noisy teacher ([Yu et al. 2024](https://arxiv.org/abs/2409.16563)).
- Weak-to-strong: a strong student fine-tuned on a weak supervisor's labels consistently beats the
  supervisor; an auxiliary confidence loss helps ([Burns et al. 2023](https://arxiv.org/abs/2312.09390)).
- CheXbert: BERT pre-trained on rule-labeller output (~190k reports), then fine-tuned on **1,000**
  radiologist-labelled reports with back-translation augmentation; +0.055 F1 over the CheXpert
  labeller, 0.007 from the radiologist benchmark ([Smit et al. 2020](https://arxiv.org/abs/2004.09167)).

Mechanism to note: in every case the student exceeds the teacher by *averaging out the teacher's
per-report noise*, not by learning a different definition. A student cannot learn a rubric its
teacher did not apply.

### 1.5 Synthetic QA over the corpus

Instruction Pre-Training and EntiGraph (above) are the only controlled evidence; both show gains in
closed-book QA, not in structured extraction. No paper found showing that "Does the report mention X?
Where?" QA pairs improve downstream *label* extraction beyond direct SFT on labels. Tag:
**[no direct evidence]**.

### 1.6 Evaluation when gold is tens of examples

- Prediction-powered inference: valid CIs for a population quantity combining a small gold set with
  many model predictions, regardless of model quality; better predictions → tighter CIs
  ([Angelopoulos et al. 2023](https://arxiv.org/abs/2301.09633)). Use it to estimate *prevalence
  under the rubric* on all 4,407 studies from gold-58 + LLM labels — that is the quantity that
  decides threshold placement, and it is estimable; per-finding AUC on 58 is not.
- Gold Loss Correction: estimate a label-corruption matrix C[noisy→true] from a small trusted set and
  train a corrected classifier on the noisy labels ([Hendrycks et al., NeurIPS 2018](https://arxiv.org/abs/1802.05300)).
  Our klipspringer attempt is a per-state version of this and failed held-out with 84 free values on
  696 gold cells; GLC's 2×2-per-finding version (24 values) is the right size.
- Rule from the memory file stands: paired bootstrap on gold, label-vs-label, frozen prompt; then an
  LB probe. Gold spread per fold was 0.699–0.961 — it orders, it does not arbitrate.

## 2. Niche-medical lineage

| Work | What it is | Relevance here |
|---|---|---|
| CheXpert labeller → [CheXbert](https://arxiv.org/abs/2004.09167) → [CheX-GPT](https://arxiv.org/html/2401.11505v2) | rules → BERT on rules + 1k expert labels → BERT on 50k GPT-4 labels | The distillation ladder; each rung ≈ +0.05–0.14 F1 |
| [VisualCheXbert](https://arxiv.org/abs/2102.11467) | BERT mapping **report text → image labels**, supervised by a CXR vision model; report-vs-image radiologist kappa 0.31–0.43; +0.14 F1 vs report labellers, +0.12–0.21 over the radiologists who labelled the reports | **The structural analog of our problem** (recipe R6) |
| [RadGraph](https://arxiv.org/abs/2106.14463) | 500 dev + 100 test reports, entity/relation schema; micro-F1 0.82 relations on MIMIC-CXR | Intermediate representation for "where is X described"; CXR-only schema |
| [RadPrompt / RadPert](https://arxiv.org/abs/2408.04121) | rule-labeller output fed into GPT-4-Turbo prompt; significant F1 gain over GPT-4-Turbo alone | Hybrid rules+LLM; cheap to replicate |
| [Radiology-Llama2](https://arxiv.org/abs/2309.06419) | Llama-2 instruction-tuned on reports for impression generation | Generation, not labelling; not useful here |
| [RadPhi-3](https://arxiv.org/abs/2411.13604) | Phi-3-mini 3.8B tuned on Radiopaedia; includes "tagging reports with pathologies" | Shows 3.8B suffices for tagging; Radiopaedia ToS now forbid such use for others (see §2.4) |
| [MedGemma](https://arxiv.org/abs/2507.05201) | Gemma-3 4B/27B medical VLM, open weights | 27B text path fits QLoRA at short context; no report-labelling result reported |
| [MEDITRON-70B](https://arxiv.org/abs/2311.16079) | CPT on PubMed + guidelines; +6% abs over best open baseline on medical QA | CPT at 10^10-token scale — out of our regime |
| [OpenBioLLM](https://huggingface.co/aaditya/Llama3-OpenBioLLM-70B) | Llama-3 + DPO/QLoRA medical QA | Benchmark QA only; no extraction evidence |
| [RadFM](https://arxiv.org/abs/2308.02463) | 16M 2D/3D scan–text pairs, generalist radiology VLM | Image side; not for text labelling |
| [Structuring reports: lightweight vs LLMs](https://arxiv.org/abs/2506.00200) | T5/BERT2BERT <300M beat all prompted 1B–70B LLMs; LoRA-tuned LLMs +1–6% at 400× cost | A fine-tuned small model is a legitimate extractor |
| [Human-level IE, Sci. Rep. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12749435/) | LoRA Llama-3.1-8B, 43–100 reports/task, 90.0% EM vs GPT-4 86.1% | **Direct evidence that fine-tuned 8B beats GPT-4 zero-shot at <100 examples**; lr 1e-4 was the critical hyperparameter |
| [Annotation guidelines in the prompt, stroke CT](https://www.medrxiv.org/content/10.1101/2025.01.22.25320938v1.full) | 300 reports; GPT-4o precision 0.86→0.93, Llama-3.3-70B 0.87→0.94 when detailed guidelines added; recall flat 0.98–0.99 | Guideline text in the prompt moves *precision* — i.e. the positive threshold — exactly our failure axis |

### 2.1 Knee-MRI / MSK-specific

- MRNet (Stanford, 1,370 exams): labels "obtained through manual extraction from clinical reports";
  reference standard on 120 exams = majority of 3 MSK radiologists; 80.6% abnormal, 23.3% ACL,
  37.1% meniscus ([Bien et al., PLOS Med 2018](https://journals.plos.org/plosmedicine/article?id=10.1371%2Fjournal.pmed.1002699)).
  Report-derived training labels, image-read test labels — the same asymmetry as ours, never
  quantified in that paper.
- Knee OA WORMS extraction with GPT-4o, 160 reports, Shanghai (English after de-id): 93.9% binary
  accuracy with CoT 1-shot; weakest on cartilage (48 sub-classes) and on features with <20 positives
  ([Insights Imaging 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12078906/)).
- MSK text-report diagnosis, 23 cases, GPT-4 vs 10 readers: AI 0.957 vs human 0.865 first-diagnosis
  accuracy; discordance vanished under consensus ([Diagnostics 2026](https://doi.org/10.3390/diagnostics16111590)) `[snippet only; PubMed page CAPTCHA-blocked]`.
- No Kaggle/open work found that labels knee-MRI reports with a fine-tuned LLM. `[none found]`

### 2.2 Multilingual

- GPT-4o translates radiology reports across modalities at median 4.5/5 quality; English/French >
  Russian; errors are untranslated abbreviations and literal mistranslations
  ([Eur J Radiol 2025, PubMed](https://pubmed.ncbi.nlm.nih.gov/40749322/)) `[snippet only]`.
- Adams et al. 2023, GPT-4 structuring of multilingual free-text reports, Radiology
  `[NOT OPENED: only ResearchGate/snippets reachable]`.
- LI-RADS multilingual GPT-4 extraction `[NOT OPENED: PubMed CAPTCHA]`.
- Open-source LLM (Vicuna) on French reports, Radiology: AI 2024 `[NOT OPENED: 403 at RSNA and Europe PMC]`.
- Verdict: no controlled comparison of translate-then-extract vs direct multilingual extraction was
  found. Qwen3 is natively multilingual and our local extraction had 0 parse failures across
  languages, so direct extraction is the default; translate-then-extract is a *diagnostic* (does
  accuracy differ by language on gold?) not a recipe.

### 2.3 Report-vs-image disagreement (the risk in §3)

- CXR: report-labelling radiologists vs image-labelling radiologists, kappa 0.31–0.43; CheXbert
  trained on reports scores F1 0.44 against image labels vs 0.93 against report labels
  ([VisualCheXbert](https://arxiv.org/abs/2102.11467); [Limitations of CXR datasets 2025](https://arxiv.org/html/2509.15107v1) `[snippet only]`).
- Knee MRI vs arthroscopy (60 patients): ACL sens 98.1 / spec 100 / κ 0.70; medial meniscus
  89.5 / 85.4 / κ 0.62; lateral meniscus 87.5 / 94.2 / κ 0.79
  ([PMC8289396](https://pmc.ncbi.nlm.nih.gov/articles/PMC8289396/)). Meniscal injury *location*
  agreement only 57% in ACL-deficient knees ([PubMed 39665480](https://pubmed.ncbi.nlm.nih.gov/39665480/)) `[snippet only]`.
- Inter-reader on knee MRI: ACL κ 0.80–0.84, meniscus κ 0.43–0.80 depending on study, effusion ICC
  0.93 `[snippet only; sources in science.gov aggregate]`; chondral lesion grading κ 0.06–0.78
  between radiologists on 6 cases ([PMC3170824](https://pmc.ncbi.nlm.nih.gov/articles/PMC3170824/)).
  Cartilage grading is the least reproducible finding — matches the host's "OA with >50% cartilage
  loss" being the hardest rubric to recover from text.
- No paper found quantifying *report text vs independent image re-read* disagreement for knee MRI
  specifically. `[none found]` The CXR kappa 0.3–0.4 is the only measured prior, and it is for a
  modality with much coarser findings.

### 2.4 Open medical text usable for CPT/SFT — access terms

| Source | Terms | Verdict |
|---|---|---|
| MIMIC-IV notes / MIMIC-CXR / RadQA (3,074 Qs on 1,009 MIMIC-III reports) | PhysioNet credentialed DUA; **sending data to third-party LLM APIs prohibited**; local LLMs recommended ([PhysioNet policy](https://physionet.org/news/post/llm-responsible-use/); [RadQA](https://physionet.org/content/radqa/1.0.0/)) | Usable only locally; CXR/body — not knee |
| PMC-Patients (167k summaries) | CC BY 4.0 ([arXiv](https://arxiv.org/abs/2202.13876)) | Fine, but case summaries, not MSK reports |
| ROCOv2 (79,789 PMC figure captions) | PMC-OA licences (CC0/CC BY, some BY-ND/BY-SA) ([arXiv](https://arxiv.org/abs/2405.10004)) | Captions; low value for report style |
| MedPix 2.0 | NLM open access ([arXiv](https://arxiv.org/html/2407.02994v1)) `[snippet only]` | Teaching cases; small |
| Radiopaedia | **Terms forbid using content "to train, fine-tune, evaluate, validate or otherwise develop any machine learning or AI model" without written licence; no scraping** ([terms](https://radiopaedia.org/terms)) | Do not use |

Net: there is no open corpus of MSK/knee MRI *reports*. Any CPT would be on CXR/body text, which is
the wrong domain, at a token count where CPT is neutral anyway. CPT is off the table on evidence.

## 3. Recipes

Common falsifier protocol (all recipes): produce a 4,407 × 12 label table (soft or hard), score
label-level macro AUC on gold-58 with paired bootstrap vs `report_labels_v2` (0.870), report
per-finding. Treat a gold win as *permission to spend one LB slot*, not as a result. Pre-register the
LB band before pushing. Memory note: gold said "same" and LB said −0.043 once already.

### R1. Rubric-in-prompt frontier batch + few-shot gold (no training)
- **Mechanism**: the stroke-CT study shows guideline text in the prompt moves precision 0.86→0.93
  with recall unchanged — i.e. it moves the *threshold*, which is our failure axis. Add the host's
  verbatim rubric and 1–3 gold-positive / gold-negative exemplars per finding (chosen from gold-58,
  leaving ≥45 for scoring).
- **Evidence**: [medRxiv stroke CT](https://www.medrxiv.org/content/10.1101/2025.01.22.25320938v1.full); knee WORMS CoT 1-shot 93.9% ([PMC12078906](https://pmc.ncbi.nlm.nih.gov/articles/PMC12078906/)); RadPrompt rule-hints gain ([2408.04121](https://arxiv.org/abs/2408.04121)).
- **Needs**: reports, rubric text, gold-58 split (exemplars vs scoring). API batch ~$6–50/pass.
- **Compute**: none local.
- **Falsifier**: gold label-level AUC on the held-out ~45 vs v2, 5 random exemplar draws. Predicted:
  ≤ +0.01 — our Qwen rubric prompt already had the rubric and scored *lower* (0.859). Honest prior is
  that this is already done and the gap is not promptable.
- **Failure mode**: exemplar leakage into the scoring set; rubric text recovers precision at the
  cost of recall on findings where the report is silent (synovitis 84% unmentioned).

### R2. QLoRA SFT of Qwen3-14B on frontier-teacher extraction pairs (distillation)
- **Mechanism**: student averages teacher noise; CheX-GPT student > GPT-4 teacher by ~0.3–1.6 F1;
  Llama-3.1-8B student > noisy MIMIC teacher 0.67 vs 0.63. Gives a local, cheap, deterministic
  labeller; does **not** change the definition.
- **Evidence**: [CheX-GPT](https://arxiv.org/html/2401.11505v2), [2409.16563](https://arxiv.org/abs/2409.16563), [Sci. Rep. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12749435/) (lr 1e-4 critical).
- **Needs**: 4,407 (report → v2 or rubric JSON) pairs from the existing tables; stratify by language.
- **Compute**: 14B QLoRA ≈ 9–18 GB at 2k ctx; 1–3 h. Fits alongside nothing else on the card.
- **Falsifier**: gold AUC vs the teacher table it was trained on. Predicted: +0.00 to +0.01 (noise
  averaging only). If the student does not beat its teacher on gold, the recipe is a cost saver, not
  a label improver.
- **Failure mode**: learns the teacher's definition perfectly — reproduces the −0.043 class of result
  if the teacher table was the rubric one.

### R3. SFT on the 58 gold studies directly (image-label targets), 14B QLoRA, LOO/5-fold
- **Mechanism**: the Sci. Rep. result (43–100 reports → human-level, > GPT-4) says 58 examples is
  inside the regime where SFT works for narrow extraction. Here the target is the *image-read* label,
  so the model learns "which report phrasings correspond to a rubric positive".
- **Evidence**: [Sci. Rep. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12749435/); CheXbert's
  1k-expert-label fine-tune on top of rule-labels (+0.055 F1) ([2004.09167](https://arxiv.org/abs/2004.09167)).
- **Needs**: gold-58 × 12 = 696 cells; v2-pretrained student (R2) as the init so gold only shifts
  thresholds (CheXbert "T-hybrid" ordering: auto-labels first, expert labels second).
- **Compute**: minutes per fold on 14B QLoRA.
- **Falsifier**: 5-fold CV on gold (12/fold), bracketed with cross-fit as the klipspringer lesson
  demands; must beat v2 0.870 held-out. Predicted: 0.84–0.89, i.e. **inconclusive at this n** —
  the honest expectation is that it cannot be shown to win on 58.
- **Failure mode**: 58 studies cover ~5 positives for ACL/MCL/fracture; the model learns per-study
  idiosyncrasies (klipspringer: in-sample 0.869 → CV 0.798).

### R4. Gold Loss Correction on the existing label table (no LLM training)
- **Mechanism**: estimate a 2×2 corruption matrix per finding from gold (P(image+ | report-state)),
  24 free values, then train the *image model* with the corrected loss. This is the right-sized
  version of klipspringer (84 values failed).
- **Evidence**: [Hendrycks et al. 2018](https://arxiv.org/abs/1802.05300); multi-label trusted
  loss correction ([Ghiassi et al. 2023](https://proceedings.mlr.press/v189/ghiassi23a/ghiassi23a.pdf)) `[snippet only]`.
- **Needs**: gold-58, v2 verdict levels. Nothing else.
- **Compute**: a training run of the production image model (existing cost).
- **Falsifier**: oribi already did the per-level value remap and was −0.001 on LB; GLC with binary
  states is a *coarser* oribi. Predicted: ±0.001 LB. Low priority; listed because it is the
  textbook method and should be named as tried-equivalent.
- **Failure mode**: the memory lesson — AUC is blind to monotone recalibration of soft targets.

### R5. Weak-supervision label model over multiple LLM readers (Snorkel / prompted LFs)
- **Mechanism**: several readers (Claude v2 table, Qwen rubric table, Qwen soft certainty, a lexicon
  labeller, a GPT-class rubric read) as labelling functions; a Snorkel/Dawid-Skene label model learns
  accuracies from agreement structure and emits a probabilistic label. Prompted LFs cut errors 19.5%
  vs zero-shot on WRENCH.
- **Evidence**: [Smith et al. 2022](https://arxiv.org/abs/2205.02318); [Snorkel](https://arxiv.org/pdf/1711.10160) `[snippet only]`; Snorkel MeTaL +11.2 acc on a radiology triage task ([PubMed](https://pubmed.ncbi.nlm.nih.gov/30931438/)) `[snippet only]`.
- **Needs**: ≥3 reasonably independent readers; our existing tables give 3–4 already.
- **Compute**: CPU minutes.
- **Falsifier**: gold AUC of the label-model posterior vs v2. Predicted: +0.00–0.01. Caveat: the
  Qwen-mix (0.7 v2 + 0.3 Qwen-14B) already approximates a two-reader label model and was −0.001 LB.
  The readers all read the *same text* with *similar definitions*, so their errors are correlated and
  the label model has little to denoise.
- **Failure mode**: correlated LFs → the label model over-trusts the consensus; it cannot invent the
  image-read threshold from text-only readers.

### R6. VisualCheXbert-style report→image-label mapper (text model supervised by the image model)
- **Mechanism**: the one method in the literature built for exactly our mismatch. Train a text
  labeller to predict not the report's own labels but the *image model's* per-study predictions
  (OOF logits of the production image system, fold-honest), then fine-tune on gold-58. VisualCheXbert
  gained +0.14 F1 against image labels and beat the radiologists who labelled the reports.
- **Evidence**: [VisualCheXbert](https://arxiv.org/abs/2102.11467).
- **Needs**: production OOF (`oof.csv`, 4,407 × 12) as soft targets; reports; gold-58. Must be
  built per fold because OOF is fold-dependent.
- **Compute**: 14B QLoRA, soft-target SFT (regression head or logit-string targets), 1–3 h.
- **Falsifier**: gold AUC of the mapped labels vs v2 **and** vs the image OOF itself (gate #0: if the
  image OOF already scores higher on gold than any text table, the text label is not the bottleneck).
  Predicted: +0.01–0.02 on gold if the image model has learned image-read regularities that the text
  misses; the circularity (image model trained on v2) caps it.
- **Failure mode**: circular — the image model was trained on v2 so its OOF inherits v2's
  definition; the mapper regresses toward v2 with extra variance. Also gate #0 may show the image OOF
  is already the best "label" we have, in which case the whole text-label programme is redundant.

### R7. Synthetic CPT / Instruction Pre-Training over the 4,407 reports
- **Mechanism**: synthesise 10^7–10^8 tokens of QA/paraphrase/rationale over the reports with a
  frontier model, CPT a 14B on them, then SFT (R2). EntiGraph: 39.5 → 56.2 QA accuracy from a 1.3M
  corpus; raw CPT was negative.
- **Evidence**: [EntiGraph](https://arxiv.org/html/2409.07431); [Instruction Pre-Training](https://arxiv.org/abs/2406.14491).
- **Needs**: ~$100s–$1,000s of API generation; the evidence is for closed-book QA, not extraction.
- **Compute**: 14B QLoRA over ~10^8 tokens = days on one 5090.
- **Falsifier**: R2 with vs without the CPT stage on gold. Predicted: ±0.00 — extraction of a short
  report does not need memorised corpus knowledge. `[SPECULATIVE]`, and the host/API-cost ceiling
  makes it hard to justify.
- **Failure mode**: model collapse on rare findings (synthetic text under-represents fracture /
  synovitis), and multilingual drift.

### R8. Translate-then-extract diagnostic (not a label recipe)
- **Mechanism**: if gold-58 accuracy differs by report language, the "reading" gap is real for
  non-English and translation (GPT-4o median 4.5/5) would close it; if not, direct multilingual
  extraction stands.
- **Evidence**: [PubMed 40749322](https://pubmed.ncbi.nlm.nih.gov/40749322/) `[snippet only]`; Adams 2023 `[NOT OPENED]`.
- **Needs**: language tag per report (exists: images predict language at 0.854 acc, so the label
  exists in the repo), gold-58 by language.
- **Compute**: none.
- **Falsifier**: per-language gold AUC of v2. Predicted: no significant difference (n per language
  will be ~10–30; CI will be wide). Cheap, so run it once.
- **Failure mode**: n too small to detect anything but a gross gap.

## 4. Ranking for our regime

1. **R6 (VisualCheXbert-style mapper) — but run gate #0 first**: compare the production image OOF
   to v2 on gold-58. If the image model already agrees with the radiologists better than any text
   table, stop all text-label work; the lever is architecture, as the project memory says.
2. **R2 + R3 as one pipeline** (14B QLoRA distilled from v2, then gold-58 threshold fine-tune,
   CheXbert "T-hybrid" order). It is the only recipe with peer-reviewed evidence at n ≤ 100, and it
   yields a local labeller that is reusable. Expect it to be inconclusive on gold; the value is
   having a deterministic local extractor whose threshold can be moved deliberately.
3. **R8** (free, one afternoon of scoring) and **R1** (one API batch) as diagnostics; do not expect
   label gains.
4. **R5** low — correlated readers; Qwen-mix already approximated it.
5. **R4** lowest — oribi is its near-equivalent and was null.
6. **R7** not recommended on cost/evidence.

## 5. What I am unsure of (for the Expert to attack)

- Whether **any** text-only method can recover an image-read threshold. CXR kappa 0.31–0.43 between
  report readers and image readers is the only measurement; nothing for knee MRI. If the floor is
  that low, R1–R5 share a ceiling that no fine-tuning moves, and only R6 (which brings in image
  evidence) can cross it.
- Whether the 58 gold studies can order two label tables that differ by <0.02 AUC at all. Per-fold
  spread 0.70–0.96 says no; PPI-style prevalence estimates might be the only estimable quantity.
- Whether the four LB nulls already falsify R2–R5 by equivalence (Qwen-mix ≈ R5, oribi ≈ R4,
  certainty_soft ≈ R1). I think they do for R4/R5 and partially for R1; not for R6, which has never
  been tried here.
- Memory constraint on the 5090: a 27B QLoRA job and the vLLM extractor cannot share the card; a
  14B QLoRA (~15 GB) plus a small vLLM instance might. Unverified.

## 6. Sources that could not be opened

- Adams et al. 2023, "Leveraging GPT-4 for post hoc transformation of free-text radiology reports
  into structured reporting: a multilingual feasibility study", Radiology — only ResearchGate/snippet.
- LI-RADS multilingual GPT-4 extraction, PubMed 38651924 — CAPTCHA.
- Le Guellec et al., "Performance of an open-source LLM in extracting information from free-text
  radiology reports", Radiology: AI 2024 (10.1148/ryai.230364) — 403 at RSNA and Europe PMC.
- Diagnostics 2026 MSK consensus-level paper — PubMed CAPTCHA; numbers from search snippet.
- Several kappa figures in §2.3 are from search snippets (science.gov aggregate), tagged inline.
