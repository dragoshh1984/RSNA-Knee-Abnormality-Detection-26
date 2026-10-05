"""Group slicing and the rigid-jitter augmentation — cell 31 of the notebook."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .. import config
from ..config import AUG_INTENSITY, AUG_ROT_DEG, AUG_SCALE, AUG_SHIFT

# Overridable per run (train_v2_folds --paper-aug). Defaults reproduce the original zoom-in-only, always-on jitter.
AUG_SCALE_LO = 1.0     # sc ~ U(AUG_SCALE_LO, AUG_SCALE_LO + AUG_SCALE); < 1 zooms out
AUG_P_ROT = 1.0        # probability an image is rotated at all
AUG_P_SCALE = 1.0      # probability an image is rescaled at all


def coarse_dropout(x, p=None, holes=None, h_frac=None, w_frac=None):
    """Erase a few axis-aligned boxes per slot-image (albumentations CoarseDropout).

    `x` is [n, GROUP, H, W] — the two leading bag axes already folded, as `augment` does.
    A hole covers the SAME rectangle in every channel of a slot-image, i.e. it occludes a
    small volume across the three adjacent slices rather than punching a different hole in
    each. Per-slice holes would let the model read the occluded structure off the
    neighbouring slice, which defeats the point.

    Vectorised over holes rather than over images: a per-image Python loop would issue a
    few hundred kernel launches per step for no benefit.
    """
    p = config.AUG_ERASE_P if p is None else p
    if p <= 0:
        return x
    holes = config.AUG_ERASE_HOLES if holes is None else holes
    h_frac = config.AUG_ERASE_H if h_frac is None else h_frac
    w_frac = config.AUG_ERASE_W if w_frac is None else w_frac

    n, _, H, W = x.shape
    dev = x.device
    lo_n, hi_n = holes
    n_holes = torch.randint(lo_n, hi_n + 1, (n,), device=dev)
    apply = torch.rand(n, device=dev) < p

    rows = torch.arange(H, device=dev).view(1, H, 1)
    cols = torch.arange(W, device=dev).view(1, 1, W)
    erased = torch.zeros(n, H, W, dtype=torch.bool, device=dev)
    for k in range(hi_n):
        live = apply & (k < n_holes)
        if not bool(live.any()):
            continue
        bh = (torch.empty(n, device=dev).uniform_(h_frac[0], h_frac[1]) * H).long().clamp(1, H)
        bw = (torch.empty(n, device=dev).uniform_(w_frac[0], w_frac[1]) * W).long().clamp(1, W)
        y0 = (torch.rand(n, device=dev) * (H - bh + 1).float()).long()
        x0 = (torch.rand(n, device=dev) * (W - bw + 1).float()).long()
        box = ((rows >= y0.view(n, 1, 1)) & (rows < (y0 + bh).view(n, 1, 1))
               & (cols >= x0.view(n, 1, 1)) & (cols < (x0 + bw).view(n, 1, 1)))
        erased |= box & live.view(n, 1, 1)
    return x.masked_fill(erased.unsqueeze(1), 0.0)


def drop_slots(mask, p=None):
    """Randomly mark a present slot absent, so the head sees more missing-sequence bags.

    The model already carries a presence mask and genuinely meets studies with slots
    missing (a study with no sagittal T1 is ordinary), so this is distribution-matched
    rather than invented noise. It is the only augmentation that exercises the masked
    softmax in the head; every other one is pixel-level.

    A study is never emptied completely — the last present slot is kept, because a bag
    with an all-zero mask makes the softmax denominator zero.
    """
    p = config.AUG_SLOT_DROP_P if p is None else p
    if p <= 0:
        return mask
    keep = (torch.rand_like(mask) >= p).float()
    out = mask * keep
    # Rows that lost everything fall back to the original mask.
    empty = out.sum(1) < 0.5
    if bool(empty.any()):
        out[empty] = mask[empty]
    return out


def take_group(cache_rows, g):
    """Slice GROUP consecutive channels out of the cached slices."""
    return cache_rows[:, :, g * config.GROUP:(g + 1) * config.GROUP]


def augment(imgs):
    """A small rigid jitter and an intensity scale, applied to a whole bag at once.

    Neither flip is available here, and for different reasons. A horizontal flip would
    reintroduce the nuisance axis that the laterality normalisation removed - it would
    undo, once per batch, what the header pass was run to establish.

    A vertical flip is not a nuisance axis at all. A knee is acquired in a canonical
    orientation, and no study in this corpus looks like its own vertical mirror. An
    augmentation is meant to cover directions along which the label does not change; this
    one moves the input off the distribution the encoder will be asked about, which is a
    different thing. Where a finding sits in the frame is also information rather than
    noise - a Baker cyst is identified by lying in the popliteal fossa, not by its
    appearance alone.

    What is left is jitter that no label depends on: a few degrees of rotation, a few
    per cent of scale and translation. That still prevents memorising the exact framing,
    which is what an augmentation is for, while leaving the anatomy where it was.
    """
    # A bag arrives as [study, slot, GROUP, IMG, IMG]: five axes, not four. The warp is
    # a 2-D operation, so the two leading axes are folded together and restored after -
    # every slot image is an independent acquisition and gets its own jitter.
    lead = imgs.shape[:-3]
    x = imgs.reshape(-1, *imgs.shape[-3:]).float()
    n, dev = x.shape[0], x.device

    rot = (torch.rand(n, device=dev) - 0.5) * 2 * (AUG_ROT_DEG * np.pi / 180)
    # Zoom in only. `border` padding repeats the edge row outward, and the edge of this
    # crop is where the popliteal fossa sits; zooming out would fabricate tissue exactly
    # where a Baker cyst is looked for.
    sc = AUG_SCALE_LO + torch.rand(n, device=dev) * AUG_SCALE
    tx = (torch.rand(n, device=dev) - 0.5) * 2 * AUG_SHIFT
    ty = (torch.rand(n, device=dev) - 0.5) * 2 * AUG_SHIFT
    # Optional per-image gating (AnyMC3D's nnU-Net recipe applies rotation and zoom with p=0.2). The extra draws
    # happen only when a probability is < 1, so the default stream stays bit-identical; xview.replay_affine_theta
    # mirrors this block draw for draw.
    if AUG_P_ROT < 1.0:
        rot = rot * (torch.rand(n, device=dev) < AUG_P_ROT)
    if AUG_P_SCALE < 1.0:
        sc = torch.where(torch.rand(n, device=dev) < AUG_P_SCALE, sc, torch.ones_like(sc))
    cos, sin = torch.cos(rot) / sc, torch.sin(rot) / sc
    theta = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    scale = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 2 * AUG_INTENSITY
    x = (x * scale).clamp(0, 255)

    # After the warp, not before: `border` padding would smear an erased box outward along
    # the edge, and a hole is meant to remove information, not to create a streak.
    x = coarse_dropout(x)
    return x.reshape(*lead, *x.shape[-3:]).to(imgs.dtype)
