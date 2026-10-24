# INDRI_PLUS — building the enhanced indri (target: > 0.950 LB solo)

**Single source of truth for the indri successor.** Every screen that could feed indri is listed here with its verdict
and whether it is IN the current successor recipe. Updated after every scored arm (rule in CLAUDE.md working rules /
memory `indri-plus-ledger`). Raw numbers live in EXPERIMENTS.md / LEADERBOARD.md; this file is the decision record.

## Baseline
- **indri** = huemul recipe (zorse + grouped series adapters + slice jitter ±3) on the v2/JEV mix labels.
  5-fold OOF 0.8820 (k6). LB: solo k6 0.945 · TTA k10+k6 0.946 · **K16 (batch=2) 0.947** (57097024). Offset ~+0.063–0.065.
- **indri fold-0 reads (re-scored 2026-10-12 17:49):** k6 0.8827 @ep22 · **k16 0.8833 · k22 0.8835** — the korimako gate bar.
- **Target:** LB > 0.950 ⇒ local gain ≈ +0.003 over indri at the same read (k16).
- Deploy rule: adapter ViT at k16 needs `batch=2` on Kaggle (OOM otherwise; memory `adapter-vit-eval-oom`).

## Component ledger (screened on gelada = zorse recipe on mix, fold 0: k6/k16/k22 = 0.8796/0.8826/0.8828)

| component | arm(s) | result (fold 0) | verdict | in successor? |
|---|---|---|---|---|
| more eval windows (k16) | kulan, loris-keval, LB | +0.003 local; **LB +0.002 on loris and indri** | ADOPT | ✅ read at k16 |
| image-only mirror aug (`--mirror-geom reorder`) | kotuku | level (k16 0.8828); hard +0.005; slower overfit | ADOPT (safe) | ⚠️ tied on indri (korimako) |
| mirror TTA (reorder), with mirror-trained model | kotuku-eval | +0.001..0.002 at k6/k16/k22 (k22 0.8840) | ADOPT if Kaggle budget allows (2x cost) | ✅ eval + optional deploy |
| U-negated mirror | kokako, hihi | −0.008 (lateral findings) | REJECT (anchor conflict) | ❌ |
| plane-fallback slots | tieke | overall ~0; **84 changed studies +0.0125 rank-error** | ADOPT (targeted fix) | ⚠️ tied on indri (korimako) |
| labels_mix3 | mazama | LB 0.935 vs 0.940 | REJECT | ❌ |
| BCE pos_weight (clip 10) | mohua | −0.0032 at k16 / −0.0034 at k22, early overfit (ep13) | not now (retry softer: sqrt / clip 3) | ❌ |
| wide band 2–98% + k_train 8 | tolai, hihi, bettong (pending) | tolai −0.008 k16; hihi (with bad mirror) −0.004 | PENDING bettong | ❓ |
| 140 mm crop @336 | saki | neutral | REJECT at 336 | ❌ |
| top-3 epoch average (prediction avg) | karearea | +0.0003/+0.0003/+0.0004 over own single best (k6/k16/k22); per-study 152/152 | NEUTRAL (adjacent epochs ~identical); retry as SWA / spaced epochs | ❌ |
| 2–98% intensity window | hoiho (indri recipe, f0) | k6 0.8781 / k16 0.8809 / k22 0.8809 vs indri 0.8827 / 0.8833 / 0.8835 (−0.0024 k16), hard −0.0067 | NOT ADOPTED (fold 0, 2026-10-19) | ❌ |
| 392 px | pateke | STAGED 2026-10-18 on the INDRI recipe (was gelada-based in v34i; never run): `outputs/kouprey/pateke_f0_launch.sh.staged` | PENDING | ❓ |
| k_train 8 (normal band) | galidia | f0 2026-10-21: k16 0.8833 = indri (+0.0000), hard −0.0120 | INCONCLUSIVE (tie) | ❌ not in recipe |
| AUC-M stage-2 (pure, margin 1.0) | paca (control coypu) | f0 2026-10-21: k16 0.8789 vs coypu 0.8822 (−0.0033); plumbing cleared | HOLD; next: bce-mix 0.5 / margin 0.6 / from scratch | ❌ |
| ELR (lambda 0.12, beta 0.7) | wallaroo | f0 2026-10-21: k16 0.8842 vs indri 0.8833 (+0.0009), k22 +0.0012, hard −0.0165; **f0 LB 0.943 vs indri f0 0.939 (+0.004; offset +0.0588 vs +0.0557)** | LB-SUPPORTED (local under-ranks it) | ✅ takhi-plus candidate (not with mixup) | **quetzal-full (takhi + ELR) LB 0.946 vs takhi-full 0.948 (2026-10-22): does not stack on softboot labels.** |
| GCE q0.7 + BCE 0.5 mix | sungrebe | f0 k16 0.8796 (−0.0037 vs indri), hard −0.0092; pure GCE (mala) underfit, stopped ep11 | HOLD (local); no LB probe | ❌ not in quetzal; next: q 0.3 / late-start GCE |
| ASL g-4 g+0 clip 0.05 | genet | stopped ep11 (user, 2026-10-22) to free the GPU for ili-pika; held 0.8559 vs indri 0.8689 at ep11 (slow start, not a result) | NOT RUN to completion; not in potoo-full |
| all 12 DINOv2 blocks trainable (--unfreeze-last 12) | ili-pika | ruru f0 + unfreeze 12: k6 0.8760 / k16 0.8794 vs ruru 0.8865 (−0.0071 k16, hard −0.0126), behind every epoch, slower optimisation; stopped by hand ep32 for potoo-full; LB probe **0.930** (below band 0.934-0.938; −0.013 vs ruru f0 0.943, offset +0.0506 vs +0.0565) | NOT IN RECIPE as formulated; next = layer-wise lr decay |
| manifold mixup on query features (a0.4, p0.5) | aardvark | f0 2026-10-21: k16 0.8848 vs indri 0.8833 (+0.0015), k22 +0.0017, hard −0.0051; **f0 LB 0.941 vs indri f0 0.939 (+0.002, transfers)** | LB-SUPPORTED | ✅ in quetzal (the stacked successor) |
| learned 1x1x5 slice combiner (idea 7.1, `--slice-stem 5`, identity-triplet init, step 0 == indri bitwise) | hispid-hare | STAGED 2026-10-18: `outputs/kouprey/hispid-hare_f0_launch.sh.staged`; also read k6 vs indri k16 (efficiency) | PENDING | ❓ |
| ViT-Adapter (conv side branch, blocks 0/3/6/9, zero-init gamma, 4.4M params) | **ruru** (indri+VA) | **k6 0.8835 / k16 0.8865 / k22 0.8867** vs indri 0.8827/0.8833/0.8835 (+0.0032 at k16/k22); hard −0.005; per-study 353/300 | **TIE on 5-fold OOF (k6/k16/k22), +0.001 LB at x5** — was: TRANSFERS: [RURU-F0-K16] LB 0.943 vs [INDRI-F0-K16] 0.939 (+0.004, same fold/view); [RURU-X3-K16] folds 0-2 LB 0.948 > indri x5 k16 0.947** — f1 k6 −0.0031 / k16 0.8720; f2 k6 0.8943 (indri 0.8948) / k16 0.8969 / k22 0.8971; f3 k6 0.8803 (indri 0.8783) / k16 0.8830 / k22 0.8837; **5-fold OOF k6 0.8820 (= indri 0.8820), k16 0.8845, k22 0.8846**; **x5 LB 0.948** (indri x5 k16 0.947; pre-reg 0.949-0.951 missed); **matched k16 OOF 0.8845 vs indri 0.8842 = tie**; hard −0.004 | ⏳ candidate (indri-plus v2) |
| ViT-Adapter on window-MIL | **kahu** (galago+VA, mix) | k6 0.8609 vs galago 0.8629 (−0.002, inside floor); k16 0.8651 (galago k16 unmeasured); hard +0.004; MCL −0.020, LatMen +0.010 | gate not met -> galago x5 for the TRI retrain | ❌ (TRI member) |
| CNN encoders (loris+indri adapters, ConvNeXt) | kaki, matuku, **saddleback** (done: f0 k6 0.8757 / k16 0.8776 / k22 0.8781 vs loris f0 0.8767/0.8800/0.8802), okarito, toutouwai, titipounamu | saddleback = loris −0.001..−0.002; LB read SADDLEBACK-F0-MIX pending; rest queued | separate track (loris+indri ensemble later) | — |
| Spirit crops as a RESIDUAL on frozen indri (logit = l_indri + g·delta, g=0 init) | **muriqui** (v2jl crops), **surili** (v3sz) | STAGED 2026-10-15, not run. Re-trained hybrids: kakariki k8w16 0.8766 / kiwa 0.8755 vs indri k16 0.8833 (re-training costs −0.008, crops +0.001) | PENDING (step 0 == indri bitwise) | ❓ an add-on to indri, not a recipe change |

## Successor versions
| version | recipe | status | result |
|---|---|---|---|
| mix-label retrain of the TRI partners | galago-cv5 (wmil), potto-cv5 (phascogale) | 5-fold: galago OOF +0.0012 (4/5), potto +0.0013 (4/5); galago LB 0.942 (+0.004 vs v2 twin) | ADOPT for the blend partners | n/a (blend partners, not indri) |
| slice jitter + series adapters on the CoAtNet member | matuku (vs loris f0, f3) | f0: k6 +0.0046, k16 +0.0035, k22 +0.0035, hard +0.0061; **f3: k6 +0.0037, k16 +0.0024, k22 +0.0028, hard +0.0042** | REPLICATED DIRECTION; **f0 LB 0.944 vs loris f0 0.941 (+0.003, pre-registered bar met) -> PROMOTED to x5** (queue v35q); **x5 (2026-10-19): OOF k6 0.8820 / k16 0.8837 vs loris-cv5 0.8777 / 0.8807 = +0.0043 (5/5 folds) / +0.0030 (4/5), hard k16 +0.0058** -> **LB: MATUKU-X5-K16 0.950 (LORIS-K16 0.949; offset +0.0663 vs +0.0683), MATUKU-TRI-MIX 0.952 (= LORIS-TRI-K16-MIX)**. Transfers as a solo (+0.001), not in the blend | candidate for loris successor (not indri) |
| all-in-one head stack on DINOv2-B (window-MIL + anchored queries + ROI-grid + ViT-Adapter) | ibisbill (vs indri f0) | k16 0.8784 vs 0.8833 (−0.0049); overfit 2x indri, trained WITHOUT jitter/mirror | NOT ADOPTED yet (plumbing run) -> takahe = regularised re-run | no (pending takahe) |
| all-in-one + regularisation (adapter lr 1e-5, jitter, mirror) | takahe (vs ibisbill / indri f0) | overfit fixed (gap 0.059 vs 0.092) but k16 0.8793 ≈ ibisbill, −0.0040 vs indri; **f0 LB 0.942 vs indri f0 0.939 (+0.003), offset +0.0627 vs +0.0557** | LOCAL deficit, LB gain: larger offset -> x5 / blend candidate | candidate (blend member) |
| all-in-one head stack on CoAtNet (loris + window-MIL + ROI-grid + factor-LoRA) | sunbittern (vs loris f0) | k16 0.8766 vs 0.8800 (−0.0034); hard +0.0061; **f0 LB 0.942 vs loris f0 0.941 (+0.001, inconclusive), offset +0.0663 vs +0.0643** | LB-neutral on CoAtNet; not promoted (bar 0.944) | no |
| all-in-one head stack on ConvNeXt | picathartes (vs saddleback f0) | k16 0.8733 vs 0.8776 (−0.0043) | NOT ADOPTED; 4/4 all-in-one screens trail; next: CLS-readout variant | no |
| frozen-indri residual head, head0 init (fixes gate0 trap) | tuturuatu (vs indri f0) | k8w16 0.8833 = indri; train flat; gate 1.0->0.85 | NOT ADOPTED: residual on the same tokens carries no extra signal | no |
| **korimako** (indri-plus v1) | indri + image-only mirror aug + plane-fallback cache; read k16/k22 + mirror TTA | fold 0 done 2026-10-12 21:25: **HOLD** | k6 0.8803 / k16 0.8826 / k22 0.8823; mirror-TTA k16 0.8831 — level with indri f0 (0.8827/0.8833/0.8835); hard −0.011 |
| (queue v34j) | order: karearea → indri f0 k16/k22 re-score → **korimako f0** → auto-gate → korimako f1-4 + merge → ruru → kereru → hoiho → pateke → CNN arms → … | live since 2026-10-12 16:01 | — |
| indri-plus v2 | v1 + whatever passes among top-3 avg / 2-98 window / 392 px / wide+k8 / ViT-Adapter | after those screens | — |
| **tsessebe** (labels, Oct 18) | gelada recipe on Dawid-Skene labels (v2 + JEV + image-OOF raters) | **NOT in successor recipe** | f0 k6 0.8873 / k16 0.8886 vs gelada 0.8796 / 0.8826, but **LB 0.938 vs 0.940** (offset +0.0507 vs +0.0604): local gain did not transfer. Keep the v2/JEV mix; next label angle = DS without image-OOF rater, or 50/50 with mix |

## Submission plan for a promoted successor
x5 solo at k16 (batch=2) -> x5 k16 + mirror TTA (160 units, needs 2 GPUs) -> TRI / loris+indri ensemble later.

## Read-out notes
- The 5-fold merge (`wmil_merge_folds.py`) pools the k6 `preds_val.csv`; the k16/k22 OOF must be pooled from each fold's
  `preds_val_k16.csv` / `preds_val_k22.csv` (rank per fold) at read-out — that is the number the LB gate uses.
- Gate at fold 0 is korimako k16 >= indri k16 (same-day re-score, `outputs/kouprey/indri-keval.log`), written to queue_v34d.log as `INDRI-PLUS gate:`.
- **Fold-0 replica floor (measured 2026-10-12):** karearea = gelada recipe + same seed, single-best read −0.0015/−0.0023/−0.0018 vs gelada.
  So fold-0 deltas under ~0.002 are noise; korimako vs indri must be read with that in mind (5 folds decide).

| query mixup on softboot labels, full data (potoo-full) | potoo-full | LB 0.948 = takhi-full 0.948 (pre-reg 0.949, band 0.947-0.951): inconclusive; mixup does not stack on softboot (ELR hurt: 0.946) | not added; next = mixup on plain mix labels at full data |
