"""Shared loader for the query-token probes (NEXT_STEPS_queries.md)."""

from __future__ import annotations

import torch
import torch.nn as nn


def load_state_backfilled(model: nn.Module, state: dict, log=print) -> None:
    """``load_state_dict(strict=True)``, after backfilling buffers added to `queries.LabelQueries` AFTER a
    checkpoint was written.

    `xv_lq.anchor_anatomical_mm` was introduced on 2026-09-17 with the random/frozen anchor-init controls; it is a
    constant lookup (the anatomical table for that row), so restoring it from the freshly built module is exact and
    changes nothing the checkpoint determined. Any other missing or unexpected key still fails loudly.
    """
    fresh = model.state_dict()
    for key in ("xv_lq.anchor_anatomical_mm",):
        if key not in state and key in fresh:
            state = dict(state)
            state[key] = fresh[key].clone()
            log(f"  backfilled {key} (checkpoint predates the anchor-init controls)")
    model.load_state_dict(state, strict=True)
