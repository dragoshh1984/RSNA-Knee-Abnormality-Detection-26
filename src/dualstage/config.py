"""Configuration for the dual-stage architecture.

Values that must match the baseline for comparability (slots, targets, slice band,
crop, image size) are imported from ``rsna_baseline.config`` rather than restated, so
they cannot drift.
"""

from __future__ import annotations

from rsna_baseline.config import SLICE_BAND, SLOTS, TARGETS  # noqa: F401  (re-exported)

N_SLOT: int = len(SLOTS)
N_TARGET: int = len(TARGETS)

# ---- input ------------------------------------------------------------------ #
IMG: int = 336
K_CACHE: int = 24        # slices decoded and stored per slot
K_FEED: int = 12         # slices handed to a stem; drawn from K_CACHE with jitter at train

# ---- backbone --------------------------------------------------------------- #
BACKBONE: str = "efficientnet_b3"
STEM_OUT: int = 40       # efficientnet_b3.conv_stem out_channels
FEAT_DIM: int = 1536     # efficientnet_b3.conv_head out_channels
GN_GROUPS: int = 8       # GroupNorm groups for the "gn" arm

# ---- stage 2 ---------------------------------------------------------------- #
D_MODEL: int = 256       # projection width; matches the baseline SlotHead hidden
N_HEADS: int = 4
SKIP_DIM: int = STEM_OUT  # GAP over the stem output, concatenated into each head

# ---- optimisation ----------------------------------------------------------- #
LR_TRUNK: float = 1e-5
LR_STEMS: float = 1e-4
LR_NEW: float = 1e-3
WEIGHT_DECAY: float = 0.02
EPOCHS_STAGE1: int = 60
EPOCHS_STAGE2: int = 40
BATCH_STUDIES: int = 8
SEED: int = 2026

# ---- augmentation ----------------------------------------------------------- #
SLOT_DROP_P: float = 0.2  # per present slot, train only; never empties the bag

# ---- loss ------------------------------------------------------------------- #
AUX_ALPHA: float = 0.2    # arm POST: deep supervision on the contextualised heads
AUX_BETA: float = 0.1     # arm PRE:  probes on the pre-attention tokens
