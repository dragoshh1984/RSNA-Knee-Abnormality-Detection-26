# NEXT_STEPS_mri_foundation — MRI-CORE (mazurowski-lab/mri_foundation) as an encoder for this project

*Written 2026-10-05 from the repo, the paper and the released-weights page. Status: **plan only — nothing downloaded
beyond the repo's code (2.8 MB), nothing trained, no project code edited, GPU untouched.***

Sources read: GitHub `mazurowski-lab/mri_foundation` (HEAD `0f4f452`, 2025-09-16; README, `cfg.py`, `main.py`,
`models/sam/build_sam.py`, `models/sam/modeling/image_encoder.py`, `models/sam/modeling/sam.py`, `utils/dataset.py`),
paper arXiv **2506.12186** v2 (Dong, Chen, Gu, Konz, Chen, Li, Mazurowski, "MRI-CORE: A Foundation Model for Magnetic
Resonance Imaging", 2025-07-22; Figures 1 and 3 read as images), the Google-Drive weight page (metadata only), the
GitHub API licence field, timm 1.0.28 in this repo's venv (CPU only), and an independent benchmark arXiv 2606.23172.
Note: the README's BibTeX cites arXiv **2404.09957** — that id is a *different* paper by the same lab (Gu et al., a
SAM fine-tuning study, MELBA 2025). The MRI-CORE paper is 2506.12186.

---

## 1. TL;DR

**Plain.** MRI-CORE is Meta's SAM image encoder (a ViT-B, 16-pixel patches) that Duke re-trained for four epochs with
the DINOv2 self-supervised recipe on 117k private Duke MRI volumes from all over the body — knees included, roughly
5k of them. The weights are a free 416 MB file on Google Drive that anyone can download without signing anything, and
the authors say the code and model are Apache-2.0. **We can use it.** Would it beat our fine-tuned DINOv2-B? Probably
not, and the authors' own numbers point that way: it wins at telling body parts and sequences apart and at
segmentation, but on the three *disease* classification tasks it was probed on (including a knee normal/abnormal
task) it is a statistical tie with plain SAM, and it was never compared against DINOv2 natural-image weights at
all — the thing we actually run. An independent 2026 benchmark found it "consistently underperformed" generalist
encoders on a classification task. On our side, every alternative encoder we have tried lost or tied against
DINOv2-B. So: run the one-hour falsifier (a frozen feature bank, same probe we used for RADIO and TIPSv2), and only
spend a fine-tune on it if that comes out at least level. The thing most worth *borrowing* from the paper is not the
weights; it is the measured finding that a few epochs of in-domain DINOv2 continued pretraining help and more hurt.

**Precise.**
- Architecture: SAM ViT-B/16 image encoder (12 blocks, d=768, 12 heads; ~86 M params), student and teacher both
  initialised from SAM `sam_vit_b_01ec64`, trained with the official DINOv2 objective (DINO + iBOT; Fig. 1c), base
  lr 4e-4, batch 128/GPU × 4 A6000, **4 epochs ≈ 50k iterations** (Sec. 4.2.1; longer "resulted in reduced
  generalizability", Sec. 2.1).
- Data: **Duke-110K** — 116,806 volumes, 6.9 M slices, 107 protocols, ≤150 exams per protocol, one exam per patient,
  Duke University Medical Center 2016–2020 under IRB, de-identified; **no public dataset in pretraining**
  (Sec. 4.1, Fig. 1a). Fig. 1b (read off the bar chart, approximate): abdomen ~15k, organ ~11.7k, hip ~11k, thigh
  ~7k, hand ~6.8k, pelvis ~6.5k, breast ~6.3k, shoulder ~6k, wrist ~5.7k, lower leg ~5.4k, leg ~5.3k, foot ~5.2k,
  **knee ~4.9k (~4 %)**, humerus ~4.5k, ankle ~4.4k, elbow ~2.9k, forearm ~2.3k, lumbar spine ~2.2k, unspecific
  ~1.7k. Views Ax 42 % / Cor 30 % / Sag 14 % / other 13 %. Sequences: "other" 43 %, T1 16 %, T2 FS 12 %, STIR 8 %,
  PD FS 3 %, T1 FS/T1+C/Dixon variants 2–5 % each. Scanners GE 38 % / Siemens 62 %.
- Input: 2D slices, **per-slice min-max to [0, 1]**, then (in their own fine-tuning code) ImageNet mean/std
  (`utils/dataset.py` lines 138–139, 170), 3 identical channels (`convert('RGB')`), 1024 × 1024 at fine-tune time.
- Local control numbers this plan is judged against: frozen DINOv2-B mean-patch probe `saola-mpatch` fold 0
  **0.7878 ± 0.0011** (5-fold `saola-mpatch-cv5` CV 0.7954 ± 0.0102); frozen DINOv2-B + window-MIL head `pangolin`
  fold 0 0.8343; fine-tuned `wmil-mlp-cv5` fold 0 0.8649; `zorse-f0` **0.8778** (the bar the caller set:
  **≥ 0.8828**, seed noise ~0.002).
- Eligibility verdict: **USABLE** (Section 3) — weights are free, ungated, no agreement; the pretraining data's
  restrictions do not propagate because nobody has to touch that data to use the weights (the same situation as
  DINOv2's unreleased LVD-142M). One administrative wrinkle: the repo's LICENSE file is missing (README asserts
  Apache-2.0 and links `./LICENSE`, which 404s; GitHub reports `license: null`).
- Compute fit: at 336 px the native model gives a 21 × 21 = 441-token grid, **75.6 GFLOPs/image** vs DINOv2-B/14's
  98.5 (measured with `torch.utils.flop_counter`, CPU); resized to 384 px it gives the same 24 × 24 = 576 grid as
  DINOv2-B at ~97 GFLOPs. Either way **≤ 1× our current T4 cost per member** (zorse ×5 solo = 30 units ≈ 1.8 h).

---

## 2. What the model is

| item | fact | source |
|---|---|---|
| backbone | ViT-B, patch **16**, d 768, depth 12, 12 heads, abs-pos embed; built in the repo as SAM's `ImageEncoderViT` with `window_size=14` in 8 blocks, global attention in blocks {2,5,8,11}, **`use_rel_pos=False`**, SAM neck (768→256, conv 1×1 + 3×3) | `models/sam/build_sam.py` `_build_sam` |
| what the pretraining actually trained | a **standard DINOv2 ViT** (global attention, CLS token, 1-D pos-embed with CLS) — the custom loader strips `teacher`/`student`/`backbone.` prefixes, drops the CLS row of `pos_embed` and bilinearly resizes it to the SAM grid, renames `mlp.fc*`→`mlp.lin*`, un-chunks DINOv2 `blocks.i.j` names, and loads with `strict=False` into the SAM structure | `build_sam.py` lines 200–250 |
| params | encoder ≈ 86 M (timm `samvit_base_patch16` at 336: 86.8 M incl. neck). The Drive file is **416 MB ≈ 104 M fp32 values**, i.e. more than the encoder alone — it carries either the DINOv2 heads or SAM's prompt-encoder/decoder as well; which one is unknown until opened | Drive page; timm measurement |
| objective | DINOv2 = DINO alignment loss + iBOT masked-patch reconstruction loss, local + global crops (Fig. 1c), teacher EMA; init from SAM; lr 4e-4, batch 128/GPU, 4 × A6000, **4 epochs (~50k it.)** chosen by ablation over {2,4,8,16,32,64}; sampling with replacement, slice-wise normalisation beat volume-wise (Sec. 2.1, 4.2.1) | paper |
| pretraining crop resolution | **not stated.** The paper says images were "resized to 1024×1024" (Sec. 4.3.1), but that sentence is about fine-tuning; batch 128/GPU of ViT-B on a 48 GB A6000 is only feasible at DINOv2-default crop sizes (~224 global / ~96 local). The loader's pos-embed resize path corroborates that the pretrained grid ≠ 64×64. **Hypothesis; verify from the checkpoint's `pos_embed` shape** | inference from Sec. 4.2.1 + loader |
| released weights | one file, `mri_foundation.pth`, 416 MB, Google Drive id `1nPkTI3H0vsujlzwY8jxjKwAbOCTJv4yW` (anonymous download; the page served is the normal "virus scan warning" interstitial, not a sign-in or request-access page). Optional: Meta's `sam_vit_b_01ec64.pth` (375 MB, Apache-2.0) which the repo loads first when `pretrained_sam=True` to fill the neck / decoder | README; `curl` of the Drive page |
| downstream — segmentation | 5-shot 3D DSC vs SAM (Fig. 1d, Tables 1–3): Private-Bone 56.2 vs 42.3, Private-Muscle 62.9 vs 52.5, Private-Breast 69.3 vs 66.6, PIANO hand +3.1, MMThigh +4.7, AMOS-liver +3.75, AMOS-pancreas +6.74; average 3D DSC 63.44 vs SAM 59.06, nnU-Net 51.02, MedSAM 48.11 (Fig. 1d) | paper |
| downstream — linear-probe classification (Fig. 3b; features = **2-D average-pooled patch tokens of the frozen encoder**, Sec. 4.3.2; baselines **SAM and MedSAM only**) | clear wins on *image-property* tasks: Private-Bone body-location (7-way) p<0.001, MMThigh institution p=0.002. **Disease tasks: Private-muscle p>0.5, KNEEMRI normal/abnormal bars visually equal (~0.8, annotated p=0.01), cirrhosis severity p>0.5, Pfirrmann grade p>0.5.** No numbers in text; Fig. 3c confusion matrices only | paper, Fig. 3 read as image |
| knee in evaluation | **KNEEMRI** — "4,554 2D slices extracted from 1,217 MRI volumes. Each slice is annotated as either normal or abnormal" (Sec. 4.4; this is the public Rijeka ACL dataset, Štajduhar et al. 2017). No fastMRI, MRNet, OAI, SKM-TEA anywhere in the paper | paper |
| independent evidence | arXiv 2606.23172 (Hollet et al., 2026-06): IDH-mutation prediction from glioma MRI with BrainIAC, **MRI-CORE**, BiomedCLIP, BrainDINO — "MRI-specific encoders (BrainIAC, MRI-CORE) consistently underperformed"; best visual encoder BiomedCLIP 0.85 AUROC. Brain, not knee; single task; but it is the only third-party classification measurement of these weights I found | abstract |
| comparison to DINOv2 natural-image weights | **none in the paper**, for any task. The limitation sentence is about model size ("based on ViT-Base due to computational constraints") | paper, Discussion |

Repo structure (what matters for us): `models/sam/` is a vendored, modified Segment Anything (Meta header, Apache-2.0)
with adapter/LoRA hooks (`cfg.py -if_encoder_adapter`, `-encoder_lora_layer`); `main.py` is a segmentation
fine-tuning script; `utils/dataset.py` is slice PNG loading. There is no classification head, no feature-extraction
script beyond the README snippet (`model.image_encoder(imgs)` → `(B, 256, H/16, W/16)` **neck output**, not the 768-d
ViT tokens). `requirements.txt`: einops, scikit-image, monai==1.5.

---

## 3. Eligibility

**Code.** README: "The code and models are released under the **Apache 2.0 License** (./LICENSE)". The linked
`./LICENSE` does **not exist** in the repository (confirmed on a fresh clone of HEAD and via the GitHub API, which
returns `license: null`). The vendored SAM files carry Meta's Apache-2.0 header. So the licence is *declared in
writing by the authors* but not instantiated as a file.

**Weights.** Same README sentence covers "models". The paper: "Our model is publicly available with a permissive
license" (abstract) and "By making the model and codebase publicly available under a permissive license…"
(Discussion). The arXiv paper itself is CC BY 4.0. Download is anonymous Google Drive — **no login, no form, no
click-through, no DUA**.

**Pretraining data.** Private Duke clinical data under IRB; "Restrictions apply to the availability of the
developmental and validation datasets. De-identified data may be available for research purposes from the
corresponding authors upon reasonable request" (Data availability). **We never need that data.** The host's stated
criterion (discussions 733965 / 741819 / 734109, quoted in `NEXT_STEPS_hirola.md`) concerns what a competitor must
*access*: "straightforward registration or click-through" is fine; "institution-specific approvals, negotiated
written agreements, IRB approval" are not. The only thing accessed here is a freely downloadable weight file.
Precedent inside this competition: DINOv2 (LVD-142M was never released), SAM (SA-1B is click-through), C-RADIO
(distilled from proprietary teachers) are all in use by us and others; the private-pretraining-data question has
never propagated to weights. The hirola/fastMRI problem was different: it required *us* to sign NYU's agreement
and to redistribute derived files.

**Verdict: USABLE.** Residual risk is administrative, not legal-in-substance: a prize review could ask for the licence
of every shipped weight, and we would be pointing at a README sentence rather than a LICENSE file. Two cheap
mitigations, both non-blocking: (a) copy the README licence sentence, the paper's "permissive license" sentence and
the Drive link into the Kaggle dataset description that ships the converted weights; (b) open a one-line GitHub
issue asking the authors to add the LICENSE file (103 stars, active in Sep 2025 — likely answered within days).
If the user's rule "uncertain ⇒ drop" is applied strictly to the *missing file*, do (b) first and gate the solo LB
submission (not the local arms) on the answer.

---

## 4. Fit with our pipeline

**Interface the encoder must offer.** `StudyNetV2` feeds `(N·K, 3, 336, 336)` uint8/255 → ImageNet-normalised
3-slice triplets and, on the tapped path (window-MIL and every xview/anchored-query arm), requires a *timm
`VisionTransformer`* with `patch_embed, _pos_embed, patch_drop, norm_pre, blocks, norm`, `num_prefix_tokens`, a
square `patch_embed.grid_size`, and returns `(CLS, patch tokens after final norm, taps)` (`v2model.py` lines
318–335, 642–660). timm's own `samvit_base_patch16` does **not** fit (no `_pos_embed`, no prefix token, returns the
256-ch neck map, uses `use_rel_pos=True` whereas MRI-CORE has no rel-pos). The right container is the plain
`vit_base_patch16_224` (global attention, CLS, abs-pos), which matches how the weights were trained (DINOv2 codebase)
and exposes every attribute the tapped path checks (verified on CPU: `attrs ok True, prefix 1`, 441 tokens at 336).

**Input.** MRI-CORE's own fine-tuning path is [0,1] per-slice min-max → ImageNet mean/std → 3 identical channels.
Ours is per-24-slice-band 1st/99th-percentile uint8 (`lift3d/slice_cache.py`; `dualstage_24sl_336px` cache) → /255
→ ImageNet mean/std → **3 adjacent slices as channels**. So no `_skip_norm` is needed (unlike RADIO/TIPS). The
triplet-as-RGB trick is the same off-manifold use we already make of DINOv2; the per-band vs per-slice
normalisation is a second-order difference (note it, do not fix it up front).

**Resolution / grid — a real decision.** Patch 16 at 336 px → **21 × 21** tokens. The anchored-query geometry
hard-codes DINOv2's grid: `xview.py` lines 55–56 `TOK = IMG // PATCH  # 24`, `TPI = 576`, and the docstring's flat
token id `n*K*576 + t*576 + p`. Window-MIL reads `self._grid` from the encoder and is grid-agnostic. Two options:
- **(A) 384 px inside the wrapper** (bilinear 336→384 on the GPU, 1.14× upsample): 24 × 24 grid, zero changes to
  xview/queries/deploy, same token count and ~same FLOPs as today (~97 vs 98.5 GFLOPs), fusion with DINOv2-B
  possible (`binturong` requires equal grids). **Default for every arm.**
- (B) native 336 → 441 tokens, 0.77× FLOPs, but needs `PATCH`/`TOK` in `xview.py` to become per-encoder. Only
  worth doing if (A) passes and the efficiency slot wants the 23 % saving.

**Three ways to plug it in.**
1. **Drop-in encoder** (`--backbone mricore:<path>`): new prefix in `_make_encoder` that builds
   `timm.create_model("vit_base_patch16_224", pretrained=False, img_size=384, num_classes=0, init_values=<see §7>)`,
   loads the converted state dict strictly, and wraps the 336→384 resize. Everything downstream (unfreeze_last,
   LoRA flags, EMA, window-MIL, anchored queries, `infer_v2.py` offline rebuild with `pretrained=False`) is unchanged.
2. **Second encoder in fusion** (`--backbone2 mricore:<path> --fusion gate`, the `binturong` recipe): equal grids
   under option (A). Low expected value: binturong's fusion returned +0.001 LB at 2× inference.
3. **Frozen feature bank** (`build_featbank_pretrained.py --encoder mricore:<path>`): CLS + mean-patch banks in the
   schema `train_stage2.py --bank` consumes; the fair pretrained-vs-pretrained comparison this project already uses
   (RADIO, TIPSv2, DINOv2-S/B/L). **This is the first arm.**

**T4 cost per study.** Measured DINOv2-B: 83 ms per study-window, 30 units ≈ 1.8 h for a ×5 solo at k_eval 6. Option
(A) ≈ 1.0× → **~1.8 h for ×5 solo, ~22 min for ×1**; option (B) ≈ 0.77× → ~1.4 h. Weights to ship: 86 M fp16 ≈
172 MB per fold (vs the same for DINOv2-B).

---

## 5. Concrete plan — cheapest falsifier first

Arm names checked free in bash against `models/`, `LEADERBOARD.md`, `EXPERIMENTS.md`, `NEXT_STEPS_*.md`, `docs/*.md`
(0 hits each): **`gundi`, `desman`, `manul`, `rhebok`, `hyrax`** (spares: `ermine`, `chinkara`, `ocelot`, `caracal`).

### Step 0 — `gundi-prep` (CPU only, ~30 min, blocks everything else)
- Download `mri_foundation.pth` (416 MB) into `cache/external/mri_core/` (gitignored; **not** in `models/`).
- Inspect keys and record in EXPERIMENTS.md: top-level dict (`teacher`/`student`/flat?), `backbone.` prefix, presence
  of `cls_token`, `pos_embed` shape (→ pretraining crop size), `ls1.gamma`/`ls2.gamma` (layerscale), `mask_token`,
  DINO/iBOT heads, any `image_encoder.`/`neck`/`mask_decoder` keys (→ already SAM-converted), dtype.
- Write `scripts/convert_mricore.py` → `cache/external/mri_core/mricore_vitb16_timm.pt`: strip prefixes, un-chunk
  block names, keep layerscale if present, keep the CLS pos-embed row, **resample `pos_embed` to 24 × 24** with
  timm's `resample_abs_pos_embed`, drop heads/decoder. Assert `load_state_dict(strict=True)` on
  `vit_base_patch16_224(img_size=384, init_values=…)`. Save the sha256 and the key report next to it.
- CPU smoke: one cached triplet through the converted model vs the repo's own `ImageEncoderViT` built with
  `window_size=0, use_rel_pos=False` (global attention) at the same size — pre-neck tokens must match to fp32
  tolerance. This proves the conversion, and also tells us whether the repo's windowed inference even matches
  the pretrained function (if layerscale is present in the checkpoint, the repo's SAM container silently drops it).
- Code: `src/dualstage/mricore_encoder.py` (new, ~60 lines: `load_mricore_vit(path, img_out=384, img_in=336)` returning
  a timm ViT whose `forward`/tapped path sees 384-px input via an `F.interpolate` pre-hook), 3 lines in
  `_make_encoder`, one `elif kind == "mricore"` in `build_featbank_pretrained.py::Enc`, and
  `infer_v2.resolve_encoder_spec` so the Kaggle package rebuilds it offline. Lint, no GPU.

### Arm 1 — `gundi` — frozen probe, the falsifier (GPU ≈ 15 min bank + CPU probes)
```
uv run python scripts/build_featbank_pretrained.py --encoder mricore:cache/external/mri_core/mricore_vitb16_timm.pt \
    --out cache/featbank_mricore_pre --out-mpatch cache/featbank_mricore_pre_mpatch --emb-prefix cache/embeddings/mricore_pre
# then the R0 / FGATE_REG heads exactly as saola-mpatch / probe-dinov2s-pretrained-R0, 5 seeds, all 5 folds
```
Bank size: 4,407 × 6 × 16 triplets ≈ 423k images; DINOv2-B banked at 1,314 img/s locally → ~6 min at 1.0×.
- **Controls** (same probe, same folds, pretrained-frozen on both sides): `saola-mpatch` fold 0 0.7878 ± 0.0011
  (CLS twin `probe-dinov2s-pretrained-R0`), `saola-mpatch-cv5` CV 0.7954 ± 0.0102; `aye-aye-mpatch` (fusion
  reference) 0.7996.
- **Decision rule** (pre-registered): report mean-patch and CLS, overall / hard / typical, 5 folds.
  Δ ≤ −0.010 on the mean-patch probe → stop, write it up, keep the bank (SAM-lineage features are clearly worse
  on our target and no fine-tune has recovered a frozen deficit that large here — RADIO −0.0053 did not).
  −0.010 < Δ < +0.004 → *inconclusive, not dead*: proceed to `desman` only if the GPU queue has a free slot
  after the AnyMC3D arms (TIPSv2 lost frozen by −0.0044 and still gave +0.004 fine-tuned in fusion, so a small
  frozen loss does not rule out a fine-tuned win). Δ ≥ +0.004 (2× seed noise 0.001 and above the project bar) →
  `desman` next in the queue.
- Also log, free of charge: Gate-#0 residual regression of `zorse` OOF on the mricore embedding with a shuffled
  control (`scripts/gate0_residual.py --emb cache/embeddings/mricore_pre`). If ≈ 0, the information is already
  inside DINOv2-B and no formulation will extract more.

### Arm 2 — `desman` — fine-tuned drop-in, fold 0 (GPU ≈ 2–3 h)
`zorse` recipe with the backbone swapped and nothing else: `--backbone mricore:… --unfreeze-last 9 --ema-decay 0.999`
+ the anchored-query flags copied from `models/zorse-f0/config.json`, published v2 + gold labels, seed 2026,
60 ep, batch 4, k_train 4 / k_eval 6, option (A) 384-px grid. Control **`zorse-f0` 0.8778**; **pass ≥ 0.8828**
(+0.005 ≈ 2.5× seed noise), report best-epoch / best-val / last-val / curve shape / train AUC / hard / typical.
Expect the lr to need a sweep: `unfreeze_last 9` at 8e-6 was tuned for DINOv2-B; SAM-lineage weights have no
layerscale and larger activations. Budget one extra fold-0 run at 2e-5 before any verdict (nn-forensics: lr/
weight sweep is on the list; "one variant → aggregate → kill" is banned).
Cheaper sibling if the queue is tight: the `wmil-mlp-cv5` recipe (`--window-mil 1 --window-head mlp --unfreeze-last 6`),
control fold 0 0.8649, bar 0.8689 — no xview involved at all.

### Arm 3 — `manul` — LoRA instead of partial fine-tune, fold 0 (GPU ≈ 2 h, optional)
Same as `desman` with `--lora-r 8 --lora-targets qkv,proj --lora-lr-ratio 16` (code exists; mutually exclusive with
`--unfreeze-last`). Rationale: the paper's own adapters were parameter-efficient, and our measured failure mode is
memorisation (train 0.95 / val 0.878). Run only if `desman` is within noise of its bar or overfits earlier than
zorse (peak before epoch 12). Control: `desman` itself plus `zorse-f0`.

### Arm 4 — `hyrax` — promotion ladder (GPU ≈ 2–3 h per fold; T4 ≈ 1.8 h for the solo)
Fold 0 pass → **fold 3** (not fold 1, which reads hot; folds 0+2 are the flattering pair) → remaining folds →
`register_folds.py` → 5-fold CV ± sd, OOF (rank-pooled), hard / typical → **solo LB submission, no TTA**, before
any blend weight (offset rule: a new family's offset must be measured solo; markhor +0.064 … wmil +0.0763,
mangabey +0.0806). Pre-register the band from the family mean offset (+0.070): OOF 0.880 → LB ≈ 0.950 would be a
new best; OOF 0.877 → ≈ 0.947, a tie. Only after that: `rhebok`.

### Arm 5 — `rhebok` — fusion second encoder (GPU ≈ 4 h per fold; T4 2×) — last, and only if `hyrax` ties or wins solo
`binturong` recipe with `--backbone2 mricore:…` (grids equal under option A). Blend value here comes from a
*different offset lineage* only if the solo offset turned out ≥ the DINOv2 family's; otherwise the offset rule
predicts a loss, as with antechinus.

### What to borrow even if `gundi` fails — `ermine` (separate plan, not an MRI-CORE arm)
The paper's one transferable *measurement*: continued DINOv2 (DINO + iBOT) pretraining of an existing encoder on
in-domain MRI for **~4 epochs** improves transfer, and longer hurts (Sec. 2.1). We have ~800k unlabelled knee
slices in the 24-slice cache (4,407 studies × ≤6 series × 24) and the DINOv2-B weights that already win here.
`NEXT_STEPS_hirola.md` §"Fallback" sketched exactly this and it was never run. It needs no external data (zero
eligibility question), no inference cost, and the recipe parameters are now published (lr 4e-4 scaled for our
batch, few epochs, slice-wise normalisation, local+global crops on the 336-px knee crops). Falsifier: fold 0 of
the `wmil-mlp-cv5` recipe initialised from the continued-pretrained weights vs 0.8649. This is the higher-value
item of the two, and it is the one I would schedule first if only one GPU slot opens before 2026-10-22.

---

## 6. Cost summary

| arm | what | GPU (local) | T4 at deploy | pass bar |
|---|---|---|---|---|
| gundi-prep | download, inspect, convert, CPU parity test, 4 small code edits | 0 | – | strict load + token parity |
| gundi | frozen CLS + mean-patch banks, R0/FGATE probes, 5 folds × 5 seeds, Gate #0 | ~15 min | – | ≥ saola-mpatch +0.004 (f0 0.7918; CV 0.7994) |
| desman | zorse recipe, backbone swapped, fold 0 (+1 lr sibling) | 2–3 h (×2) | ≈ 22 min for ×1 | ≥ 0.8828 |
| manul | LoRA r8 variant, fold 0 | ~2 h | same | ≥ desman and ≥ 0.8828 |
| hyrax | fold 3 → 5 folds → solo LB | ~10 h | ~1.8 h ×5 no TTA | CV ≥ zorse-cv5 0.8772 ± 0.0082 on ≥ 4/5 folds; then LB ≥ 0.943 (zorse solo) |
| rhebok | fusion with DINOv2-B, fold 0 | ~4 h | ~3.6 h ×5 | ≥ binturong-style +0.004 over its single-encoder control |

GPU is busy with the user's AnyMC3D queue (falanouc → degu → tuco-tuco → ratel → zorro → yapok) and the deadline is
2026-10-22. `gundi` fits in any 15-minute gap; nothing else should pre-empt that queue unless `gundi` is clearly
positive.

---

## 7. Risks and open questions

1. **Checkpoint format is unknown until opened** (416 MB ≈ 104 M fp32 values > ViT-B's 86 M): DINOv2 teacher dict
   with heads, or SAM-structured with decoder? Student or teacher? Layerscale (`ls*.gamma`) present or not? If
   present, the repo's own SAM container discards it (`strict=False`), so *their* fine-tuning numbers were obtained
   from a slightly different function than the one pretrained — and we must decide which one to load. Step 0
   answers all of this before a single GPU minute is spent.
2. **Pretraining resolution unstated.** If crops were ~224 px (my reading), 336/384 px is as much an extrapolation
   for MRI-CORE as it is for DINOv2 (518-px pretraining), with the pos-embed interpolated either way.
3. **Patch 16 vs 14.** Native grid at 336 is coarser (16 px ≈ 6 mm on a 130 mm crop vs 5.4 mm); menisci and ACL
   fibres are at that scale. Option (A) hides this behind an upsample, which adds no information.
4. **The evidence is against a win on our kind of task.** Probe gains were on body-location / sequence /
   institution recognition; the three disease tasks were ties with SAM; no DINOv2 comparison exists; the one
   independent classification benchmark is negative. Four epochs of DINOv2 on a SAM init is "SAM, lightly
   MRI-adapted", not a from-scratch MRI representation.
5. **Project history.** Frozen screens have not predicted fine-tuned outcomes (TIPSv2 −0.0044 frozen → +0.004
   fused; C-RADIO −0.0053 frozen, fine-tune never finished); every alternative encoder lost or tied against
   DINOv2-B; same-family variance reduction is what has transferred to the LB. A new lineage only pays as a
   *better solo*, so the ladder ends in a solo submission, which spends a daily slot.
6. **Offset.** Unknown by construction; a new family's local→LB offset has ranged +0.064…+0.081 here. Pre-register
   the band before submitting.
7. **Licence file missing** (README-only Apache-2.0 declaration). Mitigate with the GitHub issue; gate the solo LB
   submission on it if the user wants zero administrative uncertainty.
8. **Normalisation mismatch** (per-slice min-max in pretraining vs our per-band percentile) — second-order, but
   it is the one preprocessing knob the paper measured as mattering (slice-wise > volume-wise, Sec. 2.1).
9. **Triplets as RGB** are off-manifold for MRI-CORE exactly as for DINOv2; the frozen probe tests this directly.
10. The `KNEEMRI` evaluation set (Rijeka ACL) and MRNet-like data are **not** in the pretraining corpus — no
    hidden-test contamination route through these weights.

---

## 8. Checklist for whoever picks this up

- [ ] `gundi-prep`: download, key report in EXPERIMENTS.md, converter + parity test, 4 small edits, lint.
- [ ] `gundi`: banks + probes + Gate #0 → LEADERBOARD / EXPERIMENTS rows, eval-explorer registration, overall /
      hard / typical, decision per the pre-registered rule above.
- [ ] GitHub issue on the missing LICENSE file (one line; link it here).
- [ ] Only on pass: `desman` fold 0 (+ lr sibling) → `hyrax` ladder → solo LB → `rhebok`.
- [ ] Independently of the above: scope `ermine` (in-domain continued DINOv2 pretraining of our DINOv2-B) — the
      higher-value borrow.

---

## 9. MRI-CORE as a SECONDARY head / supervision signal (user direction 2026-10-05; to revisit)

The user's view: MRI-CORE is more likely to pay as an auxiliary signal than as the backbone. Ideas, cheapest and most
decisive first. All keep DINOv2-B (`zorse`) as the backbone.

**0. Gate #0 first (free once `gundi`'s bank exists).** `scripts/gate0_residual.py --emb cache/embeddings/mricore_pre
--prod models/zorse-cv5/oof.csv` regresses zorse's OOF residual on the MRI-CORE embedding, with a shuffled control.
If R² ≈ shuffled, MRI-CORE carries no information zorse lacks, and every idea below is capped. If it is clearly
positive, the ideas below have something to extract.

1. **Training-only feature distillation (zero inference cost).** A small projection head on zorse's pooled/CLS
   features predicts the frozen MRI-CORE CLS (or mean-patch) embedding of the same triplet; aux loss
   `λ·(1 − cos)`. Same mechanism as the report-text distillation that measured +0.0070 here, with a shuffled-teacher
   control. MRI-CORE is dropped at inference, so the T4 cost stays zorse's. Variants: CLS-level, dense patch-level
   (token-to-token, both grids are 24×24 under the 384-px option), per-slot.
2. **Relational (structure) distillation.** Match the pairwise similarity structure of zorse's patch tokens to
   MRI-CORE's (RKD / CKA-style) instead of the features themselves. Weaker constraint, so less risk of pulling
   zorse towards MRI-CORE's coarser 16-px patches. Aimed at overfitting: a regulariser from an independent
   MRI-trained view.
3. **Anatomy prior for the anchored queries.** MRI-CORE separates series types and body structure strongly (1-NN
   series-type 0.988 vs 0.575 random on 80 slices). Cluster its patch tokens to get coarse anatomical region masks
   (femur/tibia/meniscus/joint space), and use them as soft attention targets or as a distance-bias term for the 12
   finding queries. Training-only.
4. **Gated late-fusion head (inference cost ×2).** Frozen MRI-CORE features → small head → logits added to zorse's
   through a zero-init gate. This is what `binturong`/`antechinus` did; the offset rule says it only transfers if
   MRI-CORE's solo offset is measured first. Lowest priority because it doubles T4 time and resembles 0/6 diversity
   blends.
5. **Slice-relevance teacher for the paper-style pooling.** The AnyMC3D arms' slice attention collapsed to near-uniform
   (entropy 0.983). MRI-CORE patch features could supply a per-slice "anatomy present" score as a target for the
   slice-attention softmax (KL), giving `degu`'s per-finding queries a starting signal.
Recommended order when we come back: Gate #0 → (1) → (2) → (3); (4) and (5) only with specific evidence.
