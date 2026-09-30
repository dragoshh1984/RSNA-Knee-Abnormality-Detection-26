"""The DPT campaign's arm table -- ONE definition, read by the gate runner, the screen runner
and NEXT_STEPS_dpt.md, so a flag can never drift between what was planned and what was run.

Design decisions behind this table (settled 2026-09-06, see NEXT_STEPS_dpt.md for the full
record and the reasoning):

* Taps 6/8/10/12, all inside the region `unfreeze_last(6)` makes trainable.
* Lean decoder: width 128, pyramid 48/24/12/6 -- the finest level capped at 2x the 24x24 token
  grid, because the head pools to a scalar and finer levels interpolate rather than inform.
* Every arm is a GATED side-branch starting at gate 0, so it begins from the existing solution
  and reproduces `v2-dinobase-frozen6` to one float32 ULP before training.
* The three cheap arms need no decoder and screen FIRST: they are the single-ingredient controls
  for the DPT hypothesis (spatial alone, depth alone, slice-order alone). If one of them
  captures the gain, the decoder is not justified and a decoder win would not be attributable.
"""

from __future__ import annotations

# The frozen reference recipe: `v2-dinobase-frozen6`, CV 0.8534 +- 0.0102, OOF 0.8532.
# Every arm differs from this in exactly the flags its own entry lists, and the `base` control
# is RE-RUN rather than read from the manifest so the screen comparison is genuinely paired.
BASE: dict[str, str] = {
    "--backbone": "vit_base_patch14_dinov2.lvd142m",
    "--meta": "1",
    "--unfreeze-last": "6",
    "--lr-encoder": "8e-6",
    "--lr-new": "1e-3",
    "--k-train": "4",
    "--k-eval": "6",
    "--batch": "4",
    "--epochs": "60",
    "--patience": "10",
}

# name -> (tier, one-line claim, flags that differ from BASE)
ARMS: dict[str, tuple[str, str, dict[str, str]]] = {
    # ---- cheap tier: no decoder. These screen first. ----------------------------------------
    "a0-spatial-attn": ("cheap",
        ("Spatial attention pool over the FINAL layer's patch tokens. Tests the SPATIAL half of "
         "the DPT claim on its own -- no decoder, no intermediate layers."),
        {"--spatial-pool": "attn"}),
    "a1-multicls": ("cheap",
        ("Concat the CLS token of layers 6/8/10/12. Tests the DEPTH half on its own -- no "
         "spatial component, no decoder, ~2.4M new params."),
        {"--multi-cls": "1"}),
    "a2-posk": ("cheap",
        ("Re-enable the relative-depth table on the triplet pool. The pool is currently "
         "ORDER-BLIND: nothing in the head knows the slice order. pos_k=12 covers k_eval=6 and "
         "TTA's k=10."),
        {"--pos-k": "12"}),

    # ---- M1: multi-layer fusion reaching the classifier -------------------------------------
    "m1-attn": ("dpt",
        "DPT neck, gated attention over space. The primary arm.",
        {"--dpt": "1", "--dpt-pool": "attn"}),
    "m1-mean": ("dpt",
        ("DPT neck, MEAN pooling. Deliberate null control: uniform weight cannot represent "
         "'the finding is here and not there', so this is approximately 'mean patch tokens "
         "instead of CLS'. If it matches m1-attn, the spatial selectivity is decorative."),
        {"--dpt": "1", "--dpt-pool": "mean"}),
    "m1-lse": ("dpt",
        ("DPT neck, normalised log-sum-exp pooling. Strongest localisation prior; its learned "
         "tau reads directly as how localised the evidence turned out to be."),
        {"--dpt": "1", "--dpt-pool": "lse"}),
    "m1-labelq": ("dpt",
        ("DPT neck plus one query PER LABEL over space, as a gated residual on the logits. "
         "Distinct from --label-q (which routes over the six slot tokens and measured worse)."),
        {"--dpt": "1", "--dpt-pool": "attn", "--dpt-label-q": "1"}),

    # ---- M1b: the two fixes the first round of decoder arms pointed at ----------------------
    # MEASURED PROBLEM 1 -- the gate never opens. Across m1-attn's two seeds (60 epochs) the gate
    # stayed inside +-0.007, typically ~0.001, and the arm scored +0.0007. The branch has to earn
    # admission from zero against a CLS path that is already pre-trained and good, so by the time
    # 3.4M random convs become useful the task is already solved. `a2-posk` -- the ONLY arm with
    # no gate -- was also the only one whose behaviour differed from the control at epoch 1.
    #
    # MEASURED PROBLEM 2 -- the taps are in dead layers. Post-hoc ablation on all three M1 arms
    # agreed: zeroing tap 6 or tap 8 costs ~0.000, only tap 12 matters (m1-attn -0.0273).
    # The pyramid is fusing three levels that carry nothing.
    #
    # These three arms factorise the two fixes so a win is attributable to one of them.
    "m1b-open": ("dpt",
        ("Fix 1 alone: gate starts at 0.1 instead of 0, so the branch begins CONTRIBUTING and "
         "must be actively suppressed rather than actively admitted. Default taps. NOTE this "
         "breaks the epoch-1 pairing check by design -- the model is no longer the control at "
         "init."),
        {"--dpt": "1", "--dpt-pool": "attn", "--dpt-gate-init": "0.1"}),
    "m1b-deep": ("dpt",
        ("Fix 2 alone: taps 9/10/11/12, putting all four pyramid levels where the ablation says "
         "the signal actually is. Gate still starts at 0, so this isolates tap placement."),
        {"--dpt": "1", "--dpt-pool": "attn", "--dpt-taps": "9,10,11,12"}),
    "m1b-opendeep": ("dpt",
        ("Both fixes: gate forced open at 0.1 AND taps on the four deepest blocks. The primary "
         "bet -- if a decoder wired onto live layers and forced into the forward pass still does "
         "nothing, that is a real answer about DPT here rather than a refusal to open a door."),
        {"--dpt": "1", "--dpt-pool": "attn", "--dpt-taps": "9,10,11,12",
         "--dpt-gate-init": "0.1"}),

    # ---- M2: dense auxiliary supervision ----------------------------------------------------
    "m2-recon-token": ("dpt",
        ("Masked-token reconstruction of the deepest tap's features (40% of patch positions). "
         "Replaces the originally-planned MiDaS depth teacher, which was rejected: it is "
         "trained on natural photographs and emits confident nonsense on an MR slice."),
        {"--dpt": "1", "--dpt-recon": "1", "--dpt-mask-mode": "token",
         "--dpt-recon-lambda": "0.1"}),
    "m2-recon-slice": ("dpt",
        ("Masked-SLICE reconstruction: whole triplets blanked, so the features can only be "
         "recovered through the slice axis. Requires axial fusion, and its gate is forced to 1.0 "
         "-- at gate 0 the shared encoder receives literally zero gradient from this term."),
        {"--dpt": "1", "--dpt-recon": "1", "--dpt-mask-mode": "slice", "--dpt-axial": "4",
         "--dpt-recon-lambda": "0.1"}),

    # ---- M3: through-plane / 2.5D geometry --------------------------------------------------
    "m3-axial": ("dpt",
        ("Axial attention along the slice axis over the dense maps at a 12x12 grid. The literal "
         "2.5D -> 3D step: the only arm where the decoder reasons across depth."),
        {"--dpt": "1", "--dpt-axial": "4"}),
    "m3-consist": ("dpt",
        ("Through-plane consistency: cosine disagreement between adjacent triplets' dense maps. "
         "Parameter-free, so there is no gate to collapse -- lambda is the only knob, and "
         "over-weighting it buys blur."),
        {"--dpt": "1", "--dpt-consist": "1", "--dpt-consist-lambda": "0.05"}),
    "m3-film": ("dpt",
        ("FiLM-modulate the dense map on RELATIVE depth k/(K-1). K-agnostic by construction, "
         "which is mandatory here: k_train=4 but k_eval=6."),
        {"--dpt": "1", "--dpt-film": "1"}),
    "m3-corr": ("dpt",
        ("Predict a dense offset between adjacent triplets and score the warp's agreement. "
         "Zero-initialised, so it STARTS exactly as m3-consist and must earn any deviation."),
        {"--dpt": "1", "--dpt-corr": "1", "--dpt-corr-lambda": "0.05"}),
}

# The screen is PAIRED: this control is re-run under the same seed and data order as every arm,
# because the fold-0 delta's noise floor (~0.002 for a paired comparison) is five times smaller
# than the across-fold sd (0.0101), and that is the whole reason a one-fold screen is usable.
CONTROL = "base"

CHEAP = [k for k, v in ARMS.items() if v[0] == "cheap"]
DPT = [k for k, v in ARMS.items() if v[0] == "dpt"]
# Screening order: cheap controls first, then the decoder arms. Cost-ordered on purpose.
ORDER = CHEAP + DPT

# Promotion bar from the fold-0 screen to a full 5-fold + genuine OOF run.
PROMOTE_DELTA = 0.003
SCREEN_SEEDS = (2026, 2027)
SCREEN_FOLD = 0
# Plumbing-gate settings. 32 studies is enough for a 42.5M-trainable model to memorise, and the
# pass condition is a MEMORISATION score, never a result.
GATE_SUBSET = 32
GATE_EPOCHS = 40
# Decoder arms need a LONGER branch-alone horizon, measured not guessed: m1-attn's branch reached
# only 0.8619 in 40 epochs and was still climbing at epoch 36. a0's branch pools 768-d PRETRAINED
# tokens through 1.2M params and saturates at 0.9993; the DPT branch has to memorise through a
# freshly-initialised 128-d bottleneck of random convs, which is a much harder fit. Stopping at 40
# would record a horizon artefact as a plumbing failure.
GATE_EPOCHS_DPT = 120
GATE_PASS_AUC = 0.99


def flags(arm: str) -> dict[str, str]:
    """Full flag set for one arm: BASE overlaid with that arm's differences."""
    if arm == CONTROL:
        return dict(BASE)
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; known: {CONTROL}, {', '.join(ARMS)}")
    return {**BASE, **ARMS[arm][2]}


def argv(arm: str, extra: dict[str, str] | None = None) -> list[str]:
    """Flags as a flat argv list, ready to hand to train_v2_folds.py."""
    out: list[str] = []
    for k, v in {**flags(arm), **(extra or {})}.items():
        out += [k, str(v)]
    return out


def is_dpt(arm: str) -> bool:
    return arm != CONTROL and ARMS[arm][0] == "dpt"


def n_taps(arm: str) -> int:
    return len(flags(arm).get("--dpt-taps", BASE.get("--dpt-taps", "6,8,10,12")).split(","))
