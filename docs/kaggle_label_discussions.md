# Kaggle forum + notebook inventory: deriving the 12 labels from the reports

Compiled 2026-10-07 from the RSNA Knee Abnormality Detection discussion forum, public notebooks
and public label datasets. Fact-finding only. Every number below is quoted from the source; where
a source is paraphrased, no number is altered. Thread ids are
`https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/<id>`;
local copies live in `outputs/kaggle_discussions/<id>.md` (clean markdown rendered from the raw
JSON in `outputs/kaggle_discussions/_raw_json/<id>.json`).

---

## (a) Coverage

| what | listed | saved | notes |
|---|---|---|---|
| Discussion threads | **165** (index paged at `?sort=votes&page=1..9`: 8×20 + 5; cross-checked against `sort=recent/hotness/comments`) | **165 / 165** | Fetched through Kaggle's own frontend JSON endpoint `POST /api/i/discussions.DiscussionsService/GetForumTopicById` (XSRF cookie from a plain GET). Each thread's flattened message count equals its `totalMessages` + OP, so every comment and nested reply is present: **928 messages** in total. The `r.jina.ai` route was tried first and is **not reliable for threads**: its readability pass dropped the original post or most comments on ~59 threads (e.g. 733826 came back as one host comment), and it rate-limits at ~20 req/min. The jina renders were overwritten. |
| Public notebooks | **1,062** (`kaggle kernels list --competition … --page-size 100`, 11 pages) | **67 pulled** | 58 whose title matched label/LLM/report/Qwen/text/pseudo/teacher/annot + 9 extra (top blends, pilkwang baseline, dreaddevelopment trainer, nartaa 0.949/0.945, stevenleehans). `.ipynb` → `.txt` (cells + truncated outputs) next to each notebook under `outputs/kaggle_discussions/notebooks/`. Index: `notebooks/_kernels_index.csv`. |
| Public label datasets | ~45 label-related datasets found via `kaggle datasets list -s …` | **29 descriptions saved** | `notebooks/_label_dataset_descriptions.md` (full dataset cards for stevenleehans, pilkwang ×2, lixin73, laymond, gperdrizet, nartaa ×2, riadmohamed42, tasmeemreza, rayanbabur, flight0234, yunusgmsoy ×3, barun2104, vmohitrao, freshtime, …). |

Keyword hit counts over the saved corpus (files containing the pattern, case-insensitive):

| pattern | threads (of 165) | notebooks (of 67) |
|---|---|---|
| label | 85 | 60 |
| report | 77 | 51 |
| LLM | 41 | 36 |
| gold | 34 | 45 |
| effusion / synovitis | 32 / 25 | 54 / 54 |
| radiologist | 23 | 23 |
| annotat | 21 | 32 |
| noise\|noisy | 20 | 40 |
| multilingual\|translat | 19 | 28 |
| threshold\|borderline\|mild\|moderate | 18 | 28 |
| fine-tun\|finetun\|LoRA | 18 (all but one about image backbones) | 20 |
| pseudo | 12 | 24 |
| GPT / Claude / Gemini | 10 / 8 / 3 | 13 / 2 / 0 |
| soft label\|soft target | 10 | 8 |
| teacher | 9 | 16 |
| prompt | 8 | 13 |
| Qwen | 6 | 6 |
| Gemma / MedGemma | 4 / 2 | 3 / 1 |
| distill | 3 | 7 |
| rubric | 3 | 0 |

What could **not** be retrieved: (1) dataset *files* (label CSVs) were not downloaded, only their cards; (2) private notebooks referenced by nartaa (`rsna-knee-original384-s42-mirror320-infer`) and all teams' private pipelines; (3) the Discord server; (4) images attached to posts (only URLs saved); (5) the deathmatch notebook's per-model AUC numbers exist only as plots, not text outputs.

---

## (b) Host statements on how train/test labels were produced

**733343 — pinned "Knee Abnormality Detection AI Challenge Overview" (Po-Hao "Howard" Chen, host; courtesy of Dr. Jacob Kazam).** The authoritative label definitions:

> "Models are evaluated on twelve binary labels … The labels, and the criteria used by the annotating radiologists, are summarized below. In each case, ambiguous or borderline findings ("on the fence") were graded as negative to favor specificity."

> "ACL tear: A high-grade partial or full-thickness tear … complete discontinuity of the ligament, or more than 50 percent of fibers disrupted … Mild signal change, degeneration, or thickening without discontinuity is graded negative."
> "MCL tear: A high-grade partial or complete acute tear … Low-grade sprains and chronic or remote stress changes are graded negative."
> "Medial meniscus tear: Abnormal signal that definitely contacts the meniscal surface on at least two images, or a morphologic abnormality such as a truncated, diminutive, or displaced fragment … Intrasubstance degeneration that does not reach the surface is negative."
> "Medial compartment osteoarthritis: A moderate or large area (roughly 1 cm or greater) of high-grade cartilage loss, defined as greater than 50 percent of cartilage thickness …"
> "Joint effusion: A moderate or large amount of fluid distending the joint."
> "Synovitis: Inflammation and thickening of the synovial lining of the joint."
> "Baker (popliteal) cyst: A moderate or large fluid collection in the characteristic location behind the knee."
> "Contusion: A bone contusion, seen as bone marrow edema-like signal from impact, without a discrete fracture line."
> "Acute fracture: An acute cortical break or fracture line."

> "Each study in the annotated reference set was independently labeled by two subspecialty-trained MSK radiologists, with disagreements adjudicated by a third radiologist to produce a single consensus ground truth. Labels are assigned at the level of the whole examination, for a single knee."

**733826 — "Possible inconsistencies between MRI reports and provided labels" (29 votes).** Cho Royou audited 20 of the 58 gold studies report-only: "Overall agreement: 82.5% … Positive predictive agreement: 68/93 = 73.1% … Positive recall: 68/85 = 80.0%", with examples such as a Turkish report "Lateral menisküs normal" labelled lateral meniscus tear = 1 and a German "Baker-Zyste" labelled Baker's = 0. Host reply (verbatim):

> "**Were the labels assigned independently from the MRI images, rather than extracted from the reports?** Yes"
> "**If image interpretation and report text disagree, should the image-derived label be considered authoritative?** Yes. Note that only a small sample of provided data contains both. It is intended to help participants surface this conclusion."
> "**Do negative labels mean that the finding was confirmed absent, or can they also mean that it was not annotated?** It means the finding was annotated as absent using methods outlined in Overview discussion post under Label Description section."
> "**Are multiple reports or bilateral examinations sometimes associated with one StudyInstanceUID?** Yes. In clinical practice, both knees may occasionally be scanned under one StudyInstanceUID. For the challenge, each bilateral study or bilateral report was individually reviewed, and the released report text or DICOM metadata was adjusted as needed …"
> "Discrepancies are plausible and expected because clinical reports typically involve one signing radiologist who created it for clinical care, and the image-based labels uses multiple readers with stricter image-based thresholds."

**733491 — "Data/Reporting Inconsistencies".** Host:

> "The sample labels were assigned from image review using the challenge annotation rubric by two independent readers with a third adjudicating disagreements. For meniscal tears, the target is a definite tear; intrasubstance degenerative signals that do not reach the articular surface are negative. **The same process was used for the testing set.**"
> "marrow edema, cartilage findings, and terminology in the narrative or impression do not by themselves determine the contusion, osteoarthritis, or other challenge labels. Those labels reflect the standardized image-review criteria."

**733965 — pinned "Use of Commercially Hosted LLMs" (host).**

> "submitting Competition Data, including report text, to an external LLM or API for inference or other computational processing (for example, extracting labels from reports) will not, by itself, be considered prohibited PRIVATE SHARING"
> (reply) "You can use LLM API, such as those from OpenAI, to read the reports to generate the labels."
> (reply to "Would using LLM-derived labels or embeddings from the report text be fully acceptable as model inputs at both training and inference time?") "Yes. Just make sure you read some of the other discussion threads about what the model is provided as input at 'inference time.'"

**733873 / 733652** (rules: sending reports to third-party APIs) — host points both to 733965. The external-data part of 733652 (OAI, MRNet, fastMRI+) was answered in 733965: "readily accessible datasets with non-commercial restrictions are not prohibited on that basis alone".

**734118 / 733592 / 738851** — "Confirmed. Reports are not available for the hidden test set." / "The test set will not have 'Report' available, whether before or after notebook submission."

**Unanswered by the host:** 737155 "Annotation criteria question: how were Synovitis and Effusion graded?" (0 replies — asks whether synovitis was scored via effusion surrogates/Hoffa-synovitis, MOAKS-style, and whether effusion had a size threshold); 740718 "Clarification on Manual Annotation of Unlabeled Training MRIs" (community answer only: allowed, not external data); 744056 prize eligibility of public weights trained on competition data.

---

## (c) Competitor approaches to label derivation

Scores are macro AUC of the *label table itself* against the 58 gold studies unless stated. "LB" = public leaderboard of an image model trained on those labels.

### Public label tables (datasets)

| source | method / model | vs gold-58 | notes |
|---|---|---|---|
| `pilkwang/rsna-knee-report-labels` (`report_labels_v1`) | rule extractor `report_labeler.py`: clause segmentation, assertion/negation/hedge, severity grading, stem + side-qualifier window, 9 languages, no language ID | not stated on card; starkhushi's regex 0.711, steven's regex 0.8136 are comparable baselines | "Scores are rank-usable, not calibrated probabilities." |
| `pilkwang/rsna-knee-llm-labels` (`report_labels_v2`) — **the table this project trains on** | "a language model read each radiology report in its original language … twelve (verdict, severity) pairs under a constrained response schema … YES / NO / UNK, where NO means the report denies the finding or calls the structure normal and UNK means the report does not mention it." Model not named (yunusgmsoy's card calls it "Pilkwang (GPT-4)"). | **0.870** (57/58; one gold UID missing) — starkhushi 737454 / steven card | Per-label (yunusgmsoy table): ACL 0.9974, MCL 0.9757, MM 0.9429, LM 0.8414, MOA 0.9079, LOA 0.7885, PFOA 0.8912, Eff 0.8299, Syn 0.6938, Baker 0.9324, Cont 0.7678, **Fracture 0.8713** (best of the three on fracture). |
| `stevenleehans/rsna-knee-llm-report-labels` — thread **733932** (61 votes) | "Prompted for a probability per finding with an explicit 'not addressed' option" → 0.5; model not named. v2 fills undecided Synovitis from Effusion. v4 = probability-space blend with lixin73. | regex 0.8136 → **v1 0.8780 → v2 0.8873 → v4 blend 0.8927** | "25.4% of all label cells are 'the report does not address this'"; Synovitis 83.7% not addressed, gold AUC 0.678 → 0.790 after effusion fill. Learned ridge imputation of all twelve was *worse* (0.8805): "When a radiologist does not mention a Baker's cyst, there almost certainly is not one — 3% versus 44%. The silence *is* the label." Per-label v2: ACL 0.993, MCL 0.964, Syn 0.790, Fracture 0.793. |
| `lixin73/rsna-knee-llm-report-labels-sol56` | GPT-5.6-Sol | **0.8347** alone; rank corr 0.718 with steven | "lixin73's key scores lowest alone and adds the most — because it is the least correlated with ours." |
| `laymond/rsna-knee-abnormality-qwen3-8b-weak-labels` (notebook `laymond/rsna-knee-mri-weak-labeling-with-qwen2-5-32b`, 15 votes) | **Qwen3-8B** v1 (deprecated; pooled 0.851 mis-reported, macro ≈0.8295) → **Qwen2.5-32B-Instruct, 4-bit NF4, greedy, batch 4, ~7 h on an RTX 4090**, v2 prompt returning per-target `label`, `probability`, `mentioned`, `negated`; co-occurrence fill (PF OA←Medial OA 0.60, Syn←Medial OA 0.60, Syn←Effusion 0.55) | **raw 0.8521 → filled 0.8686** | v1→v2 prompt fixes: Effusion over-called (prevalence 0.88 vs gold 0.60, specificity 30.4%→43.5%), Synovitis under-called (sensitivity 48%→63%) by counting Hoffa fat-pad impingement / plica / synovial thickening. Per-label v2: ACL 0.981, MCL 0.971, Syn 0.789, Contusion 0.745. |
| `gperdrizet/rsna-knee-abnormality-pseudolabeled-training-data` | **Qwen2.5-7B + Phi4-14B (Q4_K_M)**, 3 runs each, majority vote, gated AND ensemble chosen by McNemar bias tests (phi-only for PF OA/Fracture, qwen-only for Effusion/Synovitis/Contusion) | avg accuracy: Phi 0.826, Qwen 0.810, **ensemble 0.836**; "bias severity" 6.60/5.01/1.67 | Both models significantly over-call Effusion and MCL, under-call Synovitis. |
| `yunusgmsoy/rsna-knee-llm-report-labels` (+3-/4-source merges) | **Gemini Flash** zero-shot, graded prompt: 0.00 negative, 0.25 mild/grade 1, 0.55 moderate/partial, 0.90–1.00 severe/complete, 0.50 equivocal, 0.05 unmentioned | **0.8798** | Wins MCL 0.9841, Lateral OA 0.8346, Fracture 0.8750 vs steven/pilkwang; Synovitis 0.6822. |
| `nartaa/rsna-knee-hpo-assets` (Danial Zakaria, **0.949 LB**, thread 746792) | `labels_v1_gemlow`: "every report re-read by **gemini-3-flash (reasoning effort low)** against the host's image-annotation definitions … present, absent or not addressed, a calibrated probability and a quote". `labels_v1_blend` = mean with v4_blend where v4 addressed the finding. | on **fold 0, CoAtNet epoch-ensemble gold-58**: v0raw (steven v4) **0.888**, gemlow **0.904**, blend **0.904** ("noise is about ±0.03") | Final 0.949 model: "weak targets combine our report-derived soft labels with the public label sources" (steven, pilkwang, JEV) **plus 2,399 OAI knees with masked labels (+0.005 LB)**; "Blend + JEV labels" step was +0.002 LB (0.940→0.942). |
| `riadmohamed42/jev-knee-labels` | hard-swap: steven wins 9 targets, pilkwang wins ACL/MCL/Fracture (0.9172 on 74 = 58 gold + 16 hand-verified) + OpenJev 6-member text ensemble (0.8962); blend 0.95/0.05 | **0.9212 on 74** | Synovitis 0.804 "part of its evaluation gold comes from findings the report never states". |
| `hosseini7798/…-typesafe-jev` | single Jev extraction | **0.8544** | |
| `tasmeemreza/rsna-knee-refined-llm-labels` | base: **Qwen3.6-35B-A3B** vs pilkwang; 1,478 studies disagreeing on ≥3/12 relabelled by **claude-sonnet-5**; then two rounds of **image-model-agreement adjudication** (CoAtNet + ResNet34 both disagreeing with the label → claude-sonnet-5 re-reads the report): 1,000 + 4,766 cells, "within a $30 OpenRouter budget" | CoAtNet gold 0.9062 → 0.9101 | **LB 0.919 → 0.926**. "Claude's raw probability correlated more strongly with pilkwang (r=0.870) than Qwen (r=0.765)". Round-3 smoke check: 1.1% hit rate → "close to its practical label-quality ceiling". |
| `rayanbabur/…-calibrated-soft-targets` | effusion-guided synovitis imputation, silence preserved near 0 for Baker's/OA, confidence weights | **soft 0.8991 vs hard-thresholded 0.8198** | "+0.0794 Macro AUC" from soft over hard on the same extraction. |
| `flight0234/rsna-knee-hybrid-report-labels` | steven v4 for 11 findings + pilkwang v2 for Fracture (0.8713 vs 0.7931), pre-registered | **0.8991** | |
| `joshuaziel/…-gpt-5-6-luna` (notebook "Slightly Overexhaustive Labeling Deathmatch") | DSPy programs; models: claude-haiku-4-5, claude-sonnet-5, claude-opus-5, claude-fable-5-1, gpt-5.4-nano, gpt-5.6-luna/terra/sol | numbers only in plots | "Still no real obvious difference overall across a wide range of models"; "very little effect of model complexity and cost varies greatly"; abstention ("UNDETERMINED") "generally seems to produce noise without value" and was removed; shipped **gpt-5.6-luna** with the two-way "Consensus" program. Opus-5 audit of 912 cells: "Threshold literalism is the dominant FN mechanism" (ABSENT calls citing "small/mild" had 32% FN rate vs 12%), "Reported size does not predict the gold label" for Baker's, Synovitis silence 36% gold-positive, Contusion/Fracture are not mutually exclusive in gold (6 of 9 fracture-positive also contusion-positive). |
| `freshtime/…-betta` | mDeBERTa-v3 NLI zero-shot | "Overall accuracy ~60%" | |
| `barun2104`, `vmohitrao`, `ctogaurav` (mirror of v4), `yehezkielhaganta` (multi-LLM, 1/0/−1), `zaidaliiq1000` (multi-model fused), `saisahanas`, `juanicarlos`, `giovannicr`, `jezrealmomoh`, `tranphunghia233871` (prevalence-recalibrated) | assorted | not stated | |

### Approaches described in threads / notebooks without a public table

| who (thread/notebook) | method | reported |
|---|---|---|
| **Scott Willis** (735304; #1 efficiency LB) | "I used **Gemma 4 locally** to extract labels from the reports. I ran through it multiple times until it was 'good enough' and they ended up being around .89. I haven't tried public labels at all" | "My current LB best (**0.949**) is a single fold, single model and scores around .930 on gold." |
| **Tucker Arrants** (735304, 745214, 740610) | "I use a simple extraction process with **Qwen**, no frontier models at all" | "most of my models are in the low 0.95 range on the LB … I am doubtful that 'improving labels' matters much here"; "Single prompt LLM extraction has not been beaten, outside of noise, by any more sophisticated extraction procedures that I have tried"; "Image model 'student' seems to consistently outperform the label extractor 'teacher'"; "I've read the 58 reports of the gold labels, and my extraction is not missing anything - the reports genuinely do not contain the information required to generate the corresponding label"; "Spent the last week or so getting 'better' labels and none of it translated to the LB." |
| **Raymond Yuen** (735304, 743148) | "multiple weak-label sources (public, api, local) to train teacher models, then using the teacher models to generate pseudo-labels and eventually training a final model on them"; blended 0.5/0.5 with the original labels, not replaced | LB 0.938 → 0.94 → **0.949**, "still label :D"; "the difference between expensive and cheap models are minimal. The total API cost of the labels I'm currently using (including experimentation) is less than $5" |
| **Archit Konde** (735304) | "On the 58 provided labels, my OOF predictions were already closer to the radiologists than the extracted labels the model was trained on … so I figured the labels were the bottleneck"; keeps the extracted label and mixes in **out-of-fold** image predictions, "pushing the blend a lot further toward the model than felt sane. 50/50 already jumped" | "Masking the noisy labels did nothing … Replacing them with the model's predictions came out worse than mixing … Rounding the labels to 0/1 also hurt"; "In fold ones just parrot the labels back." |
| **Nicolai Karcher** (735304) | same 50/50 soft bootstrapping | "clear lift on both gold and on … labels in local CV but for some reason doesn't translate to LB at all" |
| **SpeedSci** (745214) | "GPT, Claude, and Gemini to clean labels, then used voting … then OOF and teacher models" | DINOv2 gold 0.917 / LB 0.942; EffNet/ResNet gold ~0.89 / LB 0.940; "One label version even produced an unusually high Gold of 0.945 on EffNet, but only 0.910 on LB—clearly overfitting"; "just changing the labels moved LB from 0.931 to 0.942" |
| **sadamtorres** (notebook "DINOv2 + dual-LLM pseudo-labels → 0.892") | **Qwen3-14B-AWQ via vLLM** (0.881) and **Gemma-3-27B-IT** (0.883), same prompt and JSON schema with a *closed vocabulary of discrete states* mapped to probabilities by a lookup table; mean of the two = **0.896**, peak exactly at 0.5 weight | Stage B→C (same images/model, only labels changed): OOF +0.006, **LB 0.883 → 0.892**. Fracture target had ~97% identical prior value ("a target with no variance"); two readers' not-mentioned vs explicitly-absent distinction fixed it (reader fracture AUC 0.876 → 0.920). |
| **Sanjib Biswas** (743148) | local Qwen comparison | "qwen2.5:14b rev4 0.8619, qwen3:14b 0.8572, qwen3:30b-a3b 0.8677. A 0.010 spread on 58 studies is noise. Watch out for reasoning models - qwen3's `<think>` block collides with JSON-constrained decoding and silently eats answers (12/58 and 52/58 unparsed until we turned thinking off)"; "Extraction caught 207 of 240 positives, and 22 of the 33 misses were reports that never name the finding at all"; LLM+regex 0.8843 |
| **colum2131** (745949) | LLM reports-only vs LLM reports+MRI vs image model on pseudo-labels | Effusion AUC 0.835 → ~0.91–0.92 → **0.986**; Synovitis 0.799 → ~0.84–0.86 → 0.859. "~73% of the training reports say nothing about synovitis"; among the 58: "Synovitis not mentioned: 11/36 (31%) were positive … Effusion reported as absent/normal: 10/26 (38%) were positive … Effusion reported as equivocal/small: 14/18 (78%) were positive." |
| **Ali Ozan Memetoglu** (745861) | Claude labels from reports + a summary of the 58 gold examples in the prompt; later passed the examples themselves ("lowered my local CV score by about 0.004 but raised my public lb score by about 0.002") | single vision model **0.942** LB; "I tried fine-tuning or probing **MedGemma**, but that didn't help much either" |
| **Neelkant Newra** (735826) | "gold standard prompt using the 58 labeled samples … achieving 79% accuracy", 14 GPU-hours to label the rest | — |
| **kritikabenjwal** (notebook `rsna-knee-qwen-labeler-full`, `labelrefine-mil`) | **Qwen3-8B fp16 across 2×T4**, 4-state code per finding (P/A/U/N) + severity code M, findings re-ordered to fix "ACL all-P anchoring", fixed code→probability map | "labeler check: 0.867" gold |
| **ulasdesouza** (`01-report-labels`) | Qwen2.5-7B-Instruct, graded: trace 0.40, mild 0.62, unqualified 0.78, moderate 0.88, severe 0.96; unmentioned → population prior with low confidence | — |
| **Akmal Xodarev** (734095) | rule labeler, no LLM, in-notebook | macro **0.727** (in-sample on the 58); naive keywords 0.638 → +negation 0.667 → +OA consequence vocabulary 0.727; "Osteoarthritis is almost never written as the word osteoarthritis" |
| **nekkon / Luka Duvanov** (734106, notebooks) | keyword matcher → cross-lingual entailment model | mean AUC 0.672 → 0.75; medial meniscus 0.558 → 0.87; "turning them into binary labels at a threshold fitted on 58 studies gives back the entire gain"; "58 studies reach 80% power only at about +0.24 AUC" |
| **starkhushi** (737454, 737566, notebook) | regex 0.711; measured public tables | "~16% of the 4,407 reports contain any synovitis term"; "a medically-pretrained member (RadImageNet) hit 0.78 on Synovitis where all my ImageNet-pretrained models sat at 0.62-0.72" |
| **FHZ982** (734105) | deterministic lexicon, HARD vs SOFT targets, DINOv2, 3 paired seeds | SOFT wins 3/3 seeds, rank-mean +0.0143 on the 58, 95% CI [−0.0041, +0.0330]; HARD wins by 0.0132 [0.0059, 0.0207] on a 430-study lexicon-surrogate set; mechanism check Spearman −0.161 |
| **dariushafshar / keremelik** (notebooks) | masked loss on (study,label) cells where pilkwang, steven and lixin73 all agree; gold-only vs gold+250 pseudo, paired | mean 0.6626 → 0.6846, **+0.0220**, 4/5 folds (val ~11–12 gold studies/fold) |
| **goodpjw2008** (notebook, LB 0.944 stack) | reader retrained on labels mixed with image predictions | "Retraining on the mixed labels helped a single model but not the ensemble"; reader alone 3 folds 0.929 |
| **Will** (740610) | own extractor; tried steven's labels | "Better target AUC on gold58 did not translate into a convincing image-model improvement"; 82% of reports `not_mentioned` for Synovitis; "12 of 27 expert-positive studies had no explicit Synovitis statement" |
| **Yann Majewski** (735304, 743148) | own labels + public blend | "+0.015 LB" early; later: "multiple sets of labels scoring ranging from 0.86 to 0.895 on gold labels, and my models all gave very similar results on the LB" |
| **Tom Aindow** (735304, 735826) | masking synovitis negatives except explicit ones | "didn't do anything to my result"; "I suspect masking false negatives isn't enough: the model needs more positives." |
| **k256.dev** (735826) | audit of gold vs reports | "two of these reports used the same English template and the same sentence, and got opposite labels"; "at least one [moderate effusion] is labeled Effusion = 0" |
| **gchauhan** (741310) | EDA on pilkwang labels | "reports are silent on about half of the expert-positive Synovitis cases. Fracture is in 7% of reports but 31% of expert labels." |
| **Chris Deotte** (735304, 737418) | — | "There are two types of single models. Those using original report extracted labels and those using pseudo labels. If we use pseudo labels, then every single model can match our best ensemble CV score" |
| **hengck23** (745861, 17 votes) | ideas: multimodal LLM reading report + image to label ROIs; "controlled COT" from knee-MRI rubrics turned into Q&A atomic labels; JEV judge paper; KJD-25K dataset | no results posted; Civitasmass: "Using gpt-6-astra for labeling instantly burned through 100% of my quota" |
| **Amil Gentili, radiologist** (737650) | — | "if I do not mention a fracture on a knee MRI, it means that I did not see a fracture … For osteoarthritis it may not be so clear cut" |

### Label-noise / definition-mismatch findings (consolidated)

- Gold is image-read with "ambiguous or borderline … graded as negative" (733343), yet reports with "small"/"mild" effusion are labelled positive in several gold studies (Tom Aindow 735826; k256.dev; colum2131: equivocal/small effusion 14/18 positive). The Opus-5 audit in the deathmatch notebook: "The reader's image-based threshold is systematically more permissive than the reporting radiologist's adjective."
- Synovitis: mentioned in ~16–27% of reports (starkhushi 16%, colum2131 27%, Will 18%); 27 of 58 gold are positive; silence is 31–36% gold-positive. Every table's weakest column (0.68–0.80).
- Silence semantics differ per finding: Baker's/Medial OA silence → ~0–3% positive; Synovitis/PF OA silence → 34%/21% (733932 table).
- Report-level duplication: "131 studies share a report with another study (46 groups, the largest spanning 37 studies)" (starkhushi); 4,276 unique report texts of 4,407 (FHZ982).
- Languages: en 1736, es 682, tr 546, hr 406, el 321, de 262, bg 220, nl 153, fr 81 (sadamtorres); Turkish negates after the term (nekkon); Greek mu as U+00B5 (prvsiyan). steven's labeller refuses *less* on non-Latin reports (21.9% vs 25.9%, p<0.0005) — "A lower refusal rate is not evidence of a correct read" (734055).
- The 58 gold are enriched (mean 4.14 findings/study, every study ≥1 positive); "58 studies is a small ruler … differences below roughly 0.02 macro are not measurable" (733932); nekkon: 80% power only at +0.24 AUC.

---

## (d) Fine-tuning LLMs on the reports; report text as supervision

**Nobody in the corpus reports fine-tuning a text LLM on the reports for label extraction.** All extraction is zero-/few-shot prompting (hosted or local). The 18 threads matching "fine-tun|LoRA" are about image backbones, with these exceptions:

- **NguyenThanhNhan (735304, 23 votes):** "decided to finetune **Qwen 3.5** with 384x384 inputs. Single fold, 0.950, ~3.5 hours." … "I used qwen 3.5 2b. I attached lora modules to the language model and jointly fine-tuned them with the vision encoder." This is a VLM used as the *image* model (labels not described), not a report extractor.
- **Ali Ozan Memetoglu (745861):** "I tried fine-tuning or probing MedGemma, but that didn't help much either :') I guess I will stick with the Claude labels."
- **Tucker Arrants (742053, meme thread):** "Me finetuning Qwen" + screenshot, no detail.
- **745979 "Finetuning ai models"** (OmerZalman): asks about optimal parameter count (saw "4Bs and 8Bs"); no replies.
- **Deathmatch notebook (joshuaziel):** DSPy prompt optimisation considered and rejected: "I'm pretty unoptimistic this will make a difference given the negligible effect of adding the criteria."

Report text as supervision for the image model (distillation / alignment):

- **Sanjib Biswas (743148):** "a linear probe on BGE-M3 embeddings of the reports (PCA to 128 dims) scored 0.8423 on 58 gold, against 0.8843 for LLM+regex extraction on the same studies. The embedding carried less retrievable label signal than twelve extracted numbers … I dropped the idea on that result." Also: image→generated report→labels "can't add information, only lose it"; Myo Min Htet tried it: "it is negative".
- **Rasoul Mojtahedzadeh (740162):** "I tried hard to use reports as an auxiliary loss, unfortunately it hurts the performance no matter how much I played with its weight in the total loss."
- **742267 (Lavin Wins):** cross-attention image/text fusion overfits to text in 3 epochs; thread notes reports are absent at test. Enai proposes a frozen text encoder as a study-embedding teacher; no result.
- **Komil Parmar (736711):** "I don't believe we should be aligning image with the text features … reports are not available at test time any way".
- **abisheksrivastav / kumarandatascientist / blacklions notebooks:** "report/image-OOF teacher" gating and teacher–student training; no LB numbers in markdown.
- **Report-supervised pseudo-labelling via image OOF** is the dominant successful pattern (Archit Konde, Raymond Yuen, SpeedSci, tasmeemreza, colum2131, goodpjw2008 single model); Chris Deotte flags it as the reason "single model" claims are not comparable.

---

## (e) Open questions

1. How Synovitis and Effusion were graded (737155) — never answered; the "moderate or large" effusion rule in 733343 is contradicted by several gold positives with "small" effusions.
2. Whether any extraction gain transfers to the LB: direct contradictions in the corpus (SpeedSci +0.011, sadamtorres +0.009, tasmeemreza +0.007, nartaa +0.002 vs Tucker Arrants / tennogh / Yann Majewski / Will / Nicolai Karcher: none). Nobody has published a paired same-model, labels-only A/B on the LB except sadamtorres (0.883→0.892 at a low baseline) and tasmeemreza (0.919→0.926).
3. Which LLM pilkwang used for `report_labels_v2` is not stated anywhere (third parties call it GPT-4).
4. Whether a *fine-tuned* text extractor could beat single-prompt zero-shot: untested by anyone; the only supervision available for such fine-tuning is the 58 gold studies (image-read), and every post that tuned anything on the 58 reports overfitting (SpeedSci gold 0.945 → LB 0.910; nartaa: "Gold58 was reused for selection … it is not independent cross-validation").
5. Prize eligibility of blending publicly shared weights trained on competition data (744056) — unanswered.
6. Whether manual image annotation of training studies is allowed (740718) — community says yes, no host confirmation.
7. hengck23's proposals (multimodal LLM labelling of ROIs; rubric-derived atomic Q&A labels) have no posted results.

---

## Bearing on "would a fine-tuned Qwen label extractor help here"

Facts from the corpus, not opinion:

- Zero-shot LLM tables cluster at **0.85–0.89** macro vs gold regardless of model class: Qwen2.5-32B 0.8686, Qwen3-14B 0.881, Gemma-3-27B 0.883, Gemini Flash 0.8798, GPT-5.6-Sol 0.8347, steven (unnamed) 0.8873, pilkwang 0.870; local Qwen variants spread 0.8572–0.8677 ("noise"). Blends of two independent readers reach **0.893–0.899**; adding 16 hand-verified studies and six Jev members reaches 0.9212 on a 74-study set.
- Multiple independent audits put the residual in the *source text*, not the reader: "22 of the 33 misses were reports that never name the finding at all"; "the reports genuinely do not contain the information required"; Synovitis silent in ~73–84% of reports with 31–36% of silent cases gold-positive.
- The three documented levers that moved LB at the top (0.945–0.950) were: image-OOF pseudo-label blending (Archit Konde, Raymond Yuen, SpeedSci), **external OAI data with masked labels (+0.005, nartaa)**, and architecture/geometry (nartaa, Dread Development). The strongest text-side result that moved LB was *two-model adjudication of disagreements with an image model in the loop* (tasmeemreza +0.007), not a stronger reader.
- No SFT corpus exists except 58 image-read studies; nobody fine-tuned a text LLM; the one person who tried fine-tuning MedGemma said it "didn't help much".
- Local project context (CLAUDE.md): four label-direction nulls already recorded (Qwen3.8 rubric labels LB 0.892, oribi 0.934, Qwen-mix 0.937/0.941, label-noise down-weighting 0.938), consistent with the forum's experience.

Source files: `outputs/kaggle_discussions/<id>.md`, `outputs/kaggle_discussions/_index_titles.tsv`, `outputs/kaggle_discussions/notebooks/<owner>_<slug>/*.txt`, `outputs/kaggle_discussions/notebooks/_label_dataset_descriptions.md`, `outputs/kaggle_discussions/notebooks/_kernels_index.csv`, fetch script `outputs/kaggle_discussions/_fetch_json.py`.
