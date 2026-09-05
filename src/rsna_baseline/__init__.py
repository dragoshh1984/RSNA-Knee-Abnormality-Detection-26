"""Faithful package restructuring of the Kaggle kernel pilkwang/rsna-knee-baseline-v1.

Code is copied verbatim from the notebook; the only mechanical change is that the
notebook's module-level mutable globals live on `rsna_baseline.config` and are read
through it at call time, preserving the `adopt_config_globals` mutation semantics.
"""

from .config import TARGETS

__all__ = ["TARGETS"]
