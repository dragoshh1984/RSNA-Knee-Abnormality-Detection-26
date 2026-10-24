# Kaggle forum gap review — what others found that we ignored, under-used or did differently

Compiled 2026-10-19/20, three days before the deadline. Read-only review; nothing trained, nothing submitted.
Companion to `docs/kaggle_label_discussions.md` (2026-10-07, labels only), which is not repeated here.
Thread ids resolve to `https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/<id>`;
local copies are in `outputs/kaggle_discussions/`. Numbers are quoted from the posts. **LB = public LB** unless
stated. Anything marked *hypothesis* is our reading, not something the source measured.

## 1. Coverage

| item | count | notes |
|---|---|---|
| Topics listed in the forum, 2026-10-19 | **211** | `api.kaggle.com/v1/search.SearchApiService/ListEntities` (public, no login), sort = updated |
| Saved 2026-10-07 | 165 | all re-fetched; 746060 is no longer listed (deleted) |
| **New threads since 10-07** | **47** | saved as `<id>.md` (same renderer as `_fetch_json.py`) |
| **Old threads with new comments** | **21** | saved as `<id>_full_2026-10-19.md` (e.g. 746792: 0 -> 56 comments, 743416: 21 -> 43, 745861: 26 -> 50) |
| New messages read | 371 | plus every comment of the 165 old threads |
| Raw JSON | `_raw_json/refetch_2026-10-19/` | new title index: `_index_titles_2026-10-19.tsv` (+ `_retry.tsv`) |
| Notebooks | 67 saved renders, skimmed for constants | per-notebook fact sheets were delegated; thread content was the priority |

**Fetch route.** The old helper's cookie jar lived in a wiped scratchpad. What works now with no login:
plain GET on the discussion page gives an `XSRF-TOKEN` cookie, then
`POST www.kaggle.com/api/i/discussions.DiscussionsService/GetForumTopicById {"forumTopicId": id, "includeComments": true}`.
It rate-limits (HTTP 429) at 0.6 s spacing. All 57 rate-limited threads were recovered on a 3 s retry.
**Every listed thread was read.**

## 2. Ignored or under-used (ranked by expected LB value, highest first)

| # | claim (quoted) | source | their number | what we did | why it matters here | cheapest test for us |
|---|---|---|---|---|---|---|
| 1 | **Blend fold-honest image-model OOF predictions into the report labels, at ~50/50 or heavier toward the model. Keep the result soft and blend it in, don't replace.** "50/50 already jumped, going heavier on the model added a bit more … only because the predictions were properly out of fold. In fold ones just parrot the labels back." | 735304 Archit Konde; 743148 Raymond Yuen ("blended them with 0.5+0.5 ratio", "teacher models … my main leverage"); 735304/748011 colum2131 ("blend the two at a fixed ratio"); 743416 nishchal jain (mean of 4 CC0 tables "together with out-of-fold predictions of our own models"); 748295 azamat1ch ("Short answer is labels … don't rely on reports alone") | CoAtNet-224 single fold **0.950** (Archit); full-train CoAtNet **0.949** (Raymond); ConvNeXt-T 2.5D single **0.953**, DINOv2-S **0.951** (colum2131); 5-fold ConvNeXt-T **0.959** (azamat1ch) | Not run in this form. **tsessebe** (Dawid-Skene posterior over v2 + JEV + image-OOF raters, which *replaced* the mix) scored 0.938 vs 0.940. Its targets came out bimodal, with 31 % of cells moving by more than 0.2. **beisa** (only 20 % OOF weight) is staged and was never run. Label-noise down-weighting from OOF evidence lost 0.004 | It is the most common explanation for the 0.95+ single models, from several independent teams. Our own memory already measured image OOF scoring gold better than any text table (zorse 0.889 vs v2 0.870). Counter-evidence: Nicolai Karcher (735304) and Myo Min Htet (743148) saw no transfer; Myo used the same encoder as teacher and student | Targets = 0.5·mix + 0.5·(TRI-blend OOF, ranked per fold, then mapped to the mix's per-finding marginals). Train the gelada fold-0 recipe on it and run one single-fold LB probe vs gelada 0.940. Pre-register ≥ 0.943 = transfers. Watch the offset: DS lowered it from +0.060 to +0.051 |
| 2 | **Train only on cells where the label sources agree and are confident; mask the rest.** "I only trained on a particular sample if the agreement between different LLM labellers is high, and it's a strong signal >0.9 or <0.1 … otherwise I ignore it. This removed about 25% of training samples but improved my results on CV and public LB." | 745861 Prateek Grover | not quantified ("improved CV and public LB") | Not done. The closest is OOF-flag down-weighting (56158545), which lost 0.004. That is a different signal: image evidence, not agreement between labellers | We already have two sources (v2, JEV) and a `--cell-weights` mechanism (built for nilgai), so this is configuration, not code | cell weight 0 where \|v2−JEV\| > 0.3, or where both sit in 0.3–0.7. Gelada fold-0 recipe, one LB probe. Check first that the masked fraction is ~20–30 % |
| 3 | **Anatomical left/right mirror TTA with no label swap, on a model trained with mirror augmentation.** | 746792 nartaa | 0.948 -> **0.949** | Measured locally only: kotuku-eval +0.001..0.002 (k22 0.8840); uakari window-MIL mirror-TTA +0.0027 on fold 0. **Never submitted.** indri/ruru/loris were not mirror-trained | This is variance reduction, the mechanism that has transferred every time here. But it doubles inference units | Only a model trained with `--mirror-geom reorder` qualifies. We have no ×5 of that, so the test is a single-fold LB pair (kotuku f0 plain vs mirror-TTA). Multiply units out first |
| 4 | **Use a learned knee localiser (SKM-TEA anatomy V-Net) for 100 mm knee-centred crops alongside the full field of view.** | 749359 nartaa (S6 ConvNeXt-S retrained on their labels); 749858 edteoh (anatomy.pt is in ~70 % of 0.95+ public notebooks) | S6 single model **0.950** (all-data); folds 1–4 only 0.948 | Spirit crops are placed from DICOM-geometry anchors, not a learned localiser. When retrained the Spirit hybrids cost −0.008 (kakariki/kiwa). A residual on frozen indri carried no signal (tuturuatu) | The host now states that registration-only datasets "clearly meet" the rule (743416, Chris Carr, 10-14), and SKM-TEA is registration-only. A localiser is a different crop source from ours | Too big for 3 days. If attempted: read our 0.950-blend OOF error by finding against crop-dependent findings (MCL, LM, Lateral OA) before building anything |
| 5 | **OAI MOAKS rows as masked supervision for PF OA, Lateral OA and Synovitis only.** PF OA = full-thickness loss ≥ 1 in PM/PL/FMA/FLA; Lateral OA = same over FLC/FLP/TLA/TLC/TLP; Synovitis = Hoffa MSYIC ≥ 1; hard 0/1; everything else masked | 746792 nartaa (10-13 detail post) | 0.940 -> **0.945** (their own "recipe comparison, not a controlled ablation") | Not trained. User reversed the exclusion 10-11. Our own question on the geo restriction (748276) is unanswered | Those three findings are exactly the classes everyone reports as weakest (748295, 737566). Eligibility: host 10-14 says registration + licence acknowledgement is fine. The NIH country block remains unruled (749145, 750236) | Not feasible before 10-22: 140 GB baseline download, label mapping, retrain. Recorded for the write-up only |
| 6 | **Small CNNs at 224–288 px, 2.5D, simple pooling, reach 0.94+.** "Start with 224px / 288px and a simple CNN encoder … You can score in the 0.94+ range with this alone" | 740610 Tucker Arrants; 735304 Just Need Luck (ResNet50 224, 5-fold **0.954**); 744511 SpeedSci (EffNet 0.940, ResNet 0.940, blend 0.949 with no public models) | 0.94–0.959 (these mostly also use pseudo-labels) | **tayra-cv5** (ConvNeXt V2-T ×5, OOF 0.8622 = wmil) was **never submitted**. It was rejected on the "residual corr < 0.80" bar, which our own 2026-09-21 offset rule later retired. potoroo (EffNet-B3) −0.0138 local, never submitted. The CNN family offset (CoAtNet/ConvNeXt) runs ~+0.064..+0.069, i.e. local CV under-ranks CNNs | Its offset is unmeasured, so by our rule it cannot get blend weight. A ×5 solo (~30 units) would measure it | One tayra ×5 solo submission (v2-trained, so expect ~0.93; the result is its offset, not a score) |
| 7 | **Random images and MRI of other body parts as definite negatives**, to suppress false positives on "unfamiliar" inputs | 745861 hengck23 | none | Not done | Unmeasured anywhere in the forum; low prior | skip |
| E | **Efficiency track only.** Inference under 10 min on CoAtNet: one model copy per GPU instead of DataParallel; one threaded read per DICOM (59 -> 372 MB/s); raw header parse (0.307 -> 0.058 ms/file); `np.frombuffer` on PixelData; strided percentile; **fp16 weights + half inputs, no autocast = 2.08× on T4** | 743374 Prateek Grover; 740474 Scott Willis (0.949 single fold, ~5 min); 736678 Berat (slice ordering = 12 of 32 min) | — | Our efficiency entry is ~1 h projected (ruru-full 16 units); rank 873 on 10-05 | +0.001 AUC ≈ 72 s, so 50 min saved ≈ 0.04 AUC of efficiency score. It does not change main-track AUC | Price fp16-no-autocast + threaded read on the ruru-full notebook. Runtime only; parity-check the outputs first |

## 3. Used differently / possibly wrongly

| topic | what they reported | what we did | assessment |
|---|---|---|---|
| **Steven v4 "not addressed" marker** | nartaa: "Where v4 is exactly 0.25 we keep ours alone. 0.25 is v4's marker for 'finding not addressed' and covers about 19% of cells" (746792) | `labels_mix3` (mazama) took a per-cell nanmean of v2, JEV and v4 **with the 0.25 marker averaged in as a real value**. Measured here: 19.1 % of v4 cells are exactly 0.25 | **Likely wrong formulation.** mazama lost 0.005 on the LB (0.935 vs 0.940). Part of that may be a sentinel coded as a probability, not the third source itself. *Hypothesis*: mix3 with v4 = 0.25 treated as NaN was never tested. Also check whether the JEV hybrid (which uses v4 for 9 findings) carries the marker through into our 2-way mix |
| **LB resolution** | Public split ≈ 30 % of ~1,300 ≈ 390 studies. Simulated sd ≈ **0.003** at AUC 0.955 (748011 varshitha; 749359 nartaa "SD of roughly 0.003"). The displayed score is truncated to 3 dp, but rank inside a tie block follows the unrounded score: 437 -> 320 at a constant 0.954 | Our offset bookkeeping reads ±0.001 LB steps as transfers. Examples: mix +0.001..0.002; "a member's offset change transfers 1:1"; the W532/W622 plateau | Most of our +0.001 LB "transfers" are inside one sd. The direction across many pairs still carries information, but single +0.001s should not drive the final pick. **Free finer signal:** record our rank with every submission. Within a tie block, rank change on a paired change is a sub-0.001 reading. Shenzai25 (749570) instead claims ties go by submission time; the two claims conflict, so test on our own history |
| **Which validation tracks the LB** | colum2131, 15 own 5-fold submissions: weak-label OOF vs LB **r = 0.87**, gold-58 vs LB **r = 0.66** (748011). Raptor/nartaa select epochs on gold-58, and their epoch 14 "improved gold AUC while losing on the public board" | We select on the v2 holdout and keep gold as a diagnostic | Supports our choice. Do not switch final-checkpoint selection to gold |
| **Dawid-Skene vs soft blend** | "Rounding the labels to 0/1 also hurt; keeping them as fractions was better" (735304 Archit Konde). The successful recipes average, they do not posterior-sharpen | tsessebe's DS posterior was bimodal and replaced the mix | Our DS negative may say "sharpened replacement fails", not "image evidence fails". See §2 row 1 |
| **pos_weight** | Raptor uses `pos_weight = (1−p)/p`, p clipped 0.03–0.7, weight 1–10. The loss is divided by all 12 cells including masked ones (746792) | mohua (clip 10): −0.0032 at k16 locally, early overfit. Never LB-tested | CNN-family arms under-rank locally, so the local loss is weak evidence. Low priority; the retry would be softer (√ or clip 3) as already noted in INDRI_PLUS |
| **Slice band / density** | "Density is the lever rather than span": 44 slices 2–98 % 0.917 vs 6–94 % 0.926; 64 wide 0.928; 80 wide 0.932 (737696 Dread). A masked-attention head saw −0.0045 from denser slices ("more tokens competing in the same softmax", Ziad Ahmed) | tolai (2–98 %) −0.008 k16; bettong pending | Consistent with Ziad's pooling explanation for attention heads. Nothing new to try |
| **Augmentation** | Raptor/nartaa: "only window sampling plus a ±10% intensity jitter … No flips, no affine" | rot ±8°, zoom, shift, slot dropout, slice jitter ±3 | Opposite choice, never ablated in that direction. Low expected value; noted only |
| **Fluid_Sensitive == Fat_Suppression** | Identical on all 24,371 train series. Host: "Their equality in the training data should not be interpreted as meaning … they must be equal in another dataset" (737312) | The recovered slot scheme takes weighting and fat-sat from SeriesDescription regexes, not the CSV flags | **Robust by design** to a test CSV where the flags differ. Worth one line in the write-up |
| **Corrupt DICOMs** | Two train files hold half the expected PixelData (737163, 738708). Admin: "We attempted to update the dataset … to fix the corrupted DICOMs, but it looks like the update may have failed" (741916) | `read_slot` wraps `pixel_array` in try/except and handles the missing shape | Fine. Test-set cleanliness is unconfirmed (740094 unanswered); keep the guard |
| **bf16 / P100** | bf16 on T4 is emulated ~50× slower, the time guard writes 0.5, 0.851 -> 0.710 (744230). Use `torch.cuda.is_bf16_supported(including_emulation=False)`. For blend kernels, "check the commit log for each member's fallback/empty count" (SwapIY) | fp32 default, fp16 autocast for heavy members, T4 pinned | Fine. Adopt the per-member fallback-count log check for the final blends |
| **Public label-table consensus** | 8 public sets on gold-58: 11/12 findings show "no clear difference". Consensus of 6 = 0.8887, steven_v4 0.8927 (747540). "Per-finding blending on gold overfits" | 2-way v2/JEV mix | Consistent with our ladder (mix > v2 > mix3 > JEV) |
| **Laterality** | Berat (737597): side-dependent targets are *less* affected by L/R than others (gap 0.014 vs 0.031). Laterality tag on 2,185/4,407; image centre resolves 4,274 and agrees 98.4 % | Mirror all knees to left at train + test | Neutral. The n_distinct right-sagittal bug (memory) is still the only known laterality defect |

## 4. Host and admin clarifications we may have missed

- **Deadline:** final submission **2026-10-22 23:59 UTC** (`kaggle competitions list`, NEXT_STEPS_finish.md). Forum posts consistently
  say Oct 22 (749145, 750236, 743416 Taeyang: "final selections on Oct 22"). Entry and merger deadline Oct 15 (737350, 745091).
  Notebook *publishing* lock = one week before the deadline, but edits to already-public notebooks are not locked
  (748181, Ryan Holbrook + Raagav Anand). The GPU quota resets **Oct 24**, after the deadline (750790).
- **External data (RSNA, Chris Carr, 10-14, 743416):** "Datasets that require only registration and acknowledgement of licensing terms
  would clearly meet these criteria. Datasets that require an institutional research agreement or limit access to users with
  institutional affiliations clearly do not." No per-dataset yes/no. Disclose all training datasets.
  **The geo-restriction question (OAI and NIH NOT-OD-25-083 / Login.gov LG22 from China) is unanswered**: ours (748276), 749145, 750236.
- **Publicly shared weights (Chris Carr, 10-14, 744056):** "submissions incorporating publicly shared weights are eligible for awards,
  and … participants should include the shared weights and their source datasets in the list of resources."
  → **Our PUBBLEND submissions (57117101, 57119141) contain nartaa's OAI-trained CoAtNet and heliosli's S6 with the SKM-TEA `anatomy.pt`.**
  If either is a final pick, OAI and SKM-TEA must be disclosed (749858 maps which public bundles contain OAI, fastMRI and SKM-TEA).
  The LORIS-TRI-K16-MIX family is competition data plus public ImageNet/DINOv2 backbones only.
- Test labels come from image review, 2 MSK readers + adjudicator, "same process was used for the testing set". Borderline = negative.
  Negative = "annotated as absent", not "not annotated" (733491, 733826).
- Bilateral studies: "the released report text or DICOM metadata was adjusted as needed … to disambiguate" (733826). Seven train
  studies show both knees (735639, 733343). Whether test has any: unanswered.
- Whether every test study has all planes or a fluid series: unanswered (744519).
- RuntimeSeconds = full notebook wall-clock including installs, model load and DICOM reads (733475, Ryan Holbrook). Both final picks count for both
  tracks (743356, Chris Deotte, non-host).
- Hosted LLM APIs are allowed for labels (733965). Whether public LLM label tables made with hosted APIs are fine for prize eligibility was asked again 10-19 (750752), no answer.
- KneeCoT is banned (734109). Admin 10-12: public ensembles "usually suffer from optimism bias … and tend to drop on the private leaderboard" (748181).

## 5. Public/private split, prevalence, LB noise

- **Split:** public ≈ 30 %, private ≈ 70 % of the hidden test (749570 quoting the board header). Hidden test ≈ **1,322 studies**
  (744230, from a run that processed them). Whether public/private is stratified by site or holds out whole sites: asked, unanswered (734681).
- **Noise:** sd ≈ 0.003 per public score at ~0.955 (748011, 749359). Ten consecutive ranks at 0.956 near the bronze line.
  ~2,030 teams between 0.941 and 0.956, **~135 teams per 0.001** (749570). Le Quang Canh: a 10-point blend-weight sweep gave
  4 distinct displayed values and 13 submissions read exactly 0.937 (740439).
- **Shake-up base rate:** across 11 comparable competitions, teams just inside the public bronze line medalled 24 % of the
  time, the same as teams just outside (range 2–51 %) (742327, Georgy Mamarin).
- **Hidden teams:** submitting 1 − p yields 1 − AUC, and the board shows only the best, so strong teams can sit unseen (748011).
- **Prevalence:** nobody measured public vs private prevalence. Gold-58 is enriched and is not a prior: ACL 41 % vs ~20 % in the corpus
  (734106); every gold study has ≥ 1 positive, mean 4.1 (734055, 747865); fracture is in 7 % of reports vs 31 % of gold (741310).
  Synovitis is mentioned in ~16 % of reports (737566). Effusion: experts call fluid positive more often than reports do. Reported absent
  = 38 % gold-positive, reported small or equivocal = 78 % (745949, colum2131). Our own memory has SMALL at 59 % ≈ base rate, from a
  different extractor, so the two numbers are not comparable.
- **Site leakage:** metadata alone gives AUC 0.6516 on random folds vs 0.5981 on scanner-grouped folds (733517). The ~0.05 gap is site memorisation.
  Our gate analysis found metadata "SIGNAL but weak" (+0.0005..0.0009); consistent.
- **CV vs LB direction:** universal LB > OOF (736635, k256, Tom Aindow). One team reports LB 0.961 with OOF 0.937 / gold 0.938 (748011).
  Its offset (+0.024) is far below ours (+0.06..0.08). *Hypothesis*: their OOF is scored on labels already blended with image predictions.
