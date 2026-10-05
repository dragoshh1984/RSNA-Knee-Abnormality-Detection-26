"""MRI-CORE (arXiv 2506.12186) as a timm ViT-B/16 that behaves like this project's DINOv2-B encoder.

Weights: `scripts/convert_mricore.py` turns the released DINOv2-codebase teacher checkpoint into a strict timm
`vit_base_patch16_224` state dict with a 24x24 position grid (384 px). Our caches are 336 px, so a forward pre-hook on
`patch_embed` resizes 336 -> 384 (bilinear) before patchifying. Both encoder paths in `StudyNetV2` (plain forward and
the tapped block loop, which calls `patch_embed` directly) therefore see a 24x24 token grid, the same geometry as
DINOv2-B/14 at 336, so window-MIL, the anchored queries and fusion need no change.
Input normalisation is ImageNet mean/std on [0,1], as MRI-CORE's own fine-tuning path and as StudyNetV2 already does.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

IMG_OUT = 384          # 24 x 24 tokens at patch 16


def _resize_hook(module, args):
    (x,) = args
    if x.shape[-1] != IMG_OUT or x.shape[-2] != IMG_OUT:
        x = F.interpolate(x, size=(IMG_OUT, IMG_OUT), mode="bilinear", align_corners=False)
    return (x,)


def load_mricore_vit(path: str | Path, pretrained: bool = True) -> torch.nn.Module:
    """-> timm VisionTransformer (num_classes=0) with MRI-CORE weights and the 336 -> 384 pre-hook.

    ``pretrained=False`` builds the architecture only (the Kaggle rebuild path, where the checkpoint then supplies
    every weight)."""
    import timm
    vit = timm.create_model("vit_base_patch16_224", pretrained=False, img_size=IMG_OUT, num_classes=0)
    if pretrained:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        vit.load_state_dict(sd, strict=True)
    vit.patch_embed.register_forward_pre_hook(_resize_hook)
    return vit
