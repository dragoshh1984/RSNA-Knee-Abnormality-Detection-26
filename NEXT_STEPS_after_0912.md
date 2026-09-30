# After the 0.912 failure — what is still worth doing (2026-09-21 20:00)

## The finding that reframes everything
`antechblend` (bharal ⊕ the report-supervised latent) scored **LB 0.912 from local 0.8932**: implied offset
**+0.019** against the **+0.066** every DINOv2-family blend has shown. The member is trained on REPORT TEXT, and
our local labels were DERIVED from report text, so its local score is inflated by construction and its agreement
with the radiologist annotations the LB scores is much weaker. **Local gains are not comparable across families,
now measured six times.** Diversity blending is 0/6.

## What HAS transferred, every time
Variance reduction between members of the SAME family: TTA (+0.004), more members (×1 → ×5 recovers 0.017–0.020),
the wmil-half TTA on the blend (+0.001). All small, all real.

## Ranked next steps

1. **THREE-WAY SAME-FAMILY BLEND — measured, ready to build.**
   `bharal-cls-cv5 ⊕ wmil-mlp-cv5 ⊕ phascogale-cv5`, fold-honest weights ≈ 0.4 / 0.2 / 0.4 → **OOF 0.8834 vs the
   shipped 0.8789 (+0.0045)**. With `bharal-cls-ema-cv5` in place of `bharal-cls-cv5`: 0.8836 (+0.0047, not worth
   the extra risk — the EMA blend already scored 0.945 vs 0.946). Same family, so the offset is the known +0.066.
   **Cost: 15 members × 6 triplets = 90 units ≈ 5.3 h. TTA on any half would breach the 9 h cap — do not add it.**
   Expected LB: +0.001 to +0.002. The distillation arm gained 0.0024 locally and TIED, so this is ~2× that margin.

2. **SEED AVERAGING on the strongest member.** `bharal-cls-cv5` at a second seed, then average the two ×5 sets.
   Pure within-family variance reduction — the one mechanism with a perfect transfer record here. ~12 GPU-h.
   Falsifier: if the two seeds' OOF blend gains < 0.002, seed variance is already below the noise floor and the
   direction closes.

3. **The report-text latent is a RESEARCH result, not a submission route.** Record and stop: +0.0636 from the
   report target alone, a label-free member (0.8653) beating a 5-fold CNN ensemble (0.8622) at 1/700th the
   compute, correlation 0.747 where five CNN architectures all sat at 0.87+. Its LB offset makes it unusable for
   scoring. Do NOT submit the 0.8990 variant.

## Dead ends closed today (do not retry)
- CNN encoders as a decorrelation source: five tried, best reaches parity, none below 0.87 correlation.
- Capacity in the latent (dz 512 < dz 256) and in the frozen tower (DINOv2-L < DINOv2-B).
- Supervising the latent with the 12 labels: weaker AND more correlated.
- Subset-agreement / held-out-series reconstruction: actively costs 0.0075.
