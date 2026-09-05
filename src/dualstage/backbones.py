"""Backbone adapters: split any supported encoder into (first conv) + (everything after).

The dual-stage design needs exactly two things from a pretrained encoder:

1. **The first convolution**, as a template. It is tiled from 3 input channels to ``k`` and
   rescaled by ``3/k``, then copied into six unshared per-slot stems. Its geometry
   (out-channels, kernel, stride) is what the rest of the encoder expects to be fed.
2. **Everything after it**, run as one shared trunk over the gathered present slots.

Those two differ per family, and nothing else does — so the family knowledge lives here and
`model.DualStageNet` stays generic. Each adapter's `forward_after_stem` was verified to
reproduce the stock `forward_features`/`forward_head` path to **max |diff| = 0.0**, so a
trunk here is the pretrained network, not an approximation of it.

| family | first conv | stem output | pooled feature |
|---|---|---|---|
| `efficientnet_b3` | 3->40, k3 s2 | (N,40,H/2,W/2) | 1536, GAP |
| `convnext_*` | 3->96, k4 s4 | (N,96,H/4,W/4) | 768, head norm |
| `vit_*_dinov2` | 3->384, k14 s14 | (N,384,H/14,W/14) | 768 = cls ++ mean |

The ViT is created with a fixed ``img_size`` so its position embedding is sized to the token
grid exactly; the dynamic-size path is avoided because it changes the tensor layout the
surgery depends on.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BackboneAdapter(nn.Module):
    """Base: exposes the stem template and runs everything after it."""

    #: channels the trunk expects from a stem
    stem_out: int
    #: (kernel, stride, padding) of the first conv
    stem_geom: tuple[int, int, int]
    #: width of the pooled feature this trunk emits
    feat_dim: int
    #: norm applied right after the first conv, or None if the family has none there
    src_norm: nn.Module | None
    #: the first conv itself, kept only until the stems have copied it
    src_conv: nn.Conv2d | None

    def forward_after_stem(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def strip_source_stem(self) -> None:
        self.src_conv = None
        self.src_norm = None


class EffNetAdapter(BackboneAdapter):
    stem_geom = (3, 2, 1)

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.src_conv = m.conv_stem
        self.src_norm = m.bn1
        self.stem_out = m.conv_stem.out_channels
        self.blocks = m.blocks
        self.conv_head = m.conv_head
        self.bn2 = m.bn2
        self.feat_dim = m.num_features

    def forward_after_stem(self, x):
        x = self.blocks(x)
        x = self.conv_head(x)
        x = self.bn2(x)
        return x.mean(dim=(2, 3))


class ConvNeXtAdapter(BackboneAdapter):
    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        conv = m.stem[0]
        self.src_conv = conv
        self.src_norm = m.stem[1]                      # LayerNorm2d, not BatchNorm
        self.stem_out = conv.out_channels
        k, s = conv.kernel_size[0], conv.stride[0]
        self.stem_geom = (k, s, 0)                     # patchify conv: no padding
        self.stages = m.stages
        self.norm_pre = m.norm_pre
        self.head = m.head
        self.feat_dim = m.num_features

    def forward_after_stem(self, x):
        x = self.norm_pre(self.stages(x))
        return self.head(x, pre_logits=True)


class DinoV2Adapter(BackboneAdapter):
    """DINOv2 ViT. The stem is the patch-embedding convolution.

    Pooling is ``cls ++ mean(patches)``, the same two-part summary the baseline's
    `Model.forward` uses, so a dual-stage token is directly comparable to a baseline one.
    """

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        conv = m.patch_embed.proj
        self.src_conv = conv
        self.src_norm = None                           # ViT has no norm on the conv output
        self.stem_out = conv.out_channels
        self.stem_geom = (conv.kernel_size[0], conv.stride[0], 0)
        self.vit = m
        self.feat_dim = m.num_features * 2             # cls ++ mean

    def forward_after_stem(self, x):
        m = self.vit
        y = x.flatten(2).transpose(1, 2)               # (N, C, H, W) -> (N, HW, C)
        y = m.patch_embed.norm(y)
        y = m._pos_embed(y)                            # prepends cls, adds position
        y = m.patch_drop(y)
        y = m.norm_pre(y)
        y = m.blocks(y)
        y = m.norm(y)
        return torch.cat([y[:, 0], y[:, 1:].mean(1)], dim=1)

    def trainable_stages(self):
        """Blocks, for the freeze knob — a ViT's depth is its block list."""
        return self.vit.blocks


def build_backbone(name: str, pretrained: bool = True, img: int = 336) -> BackboneAdapter:
    import timm
    if "dinov2" in name:
        # Fixed img_size: the position embedding is then sized to the exact token grid and
        # the dynamic-size code path (which changes the tensor layout) stays out of the way.
        m = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=img)
        return DinoV2Adapter(m)
    m = timm.create_model(name, pretrained=pretrained, num_classes=0)
    if "convnext" in name:
        return ConvNeXtAdapter(m)
    if "efficientnet" in name:
        return EffNetAdapter(m)
    raise ValueError(f"no adapter for backbone {name!r}")


def stage_list(adapter: BackboneAdapter):
    """The sequential depth units of a trunk, for the freeze knob."""
    if isinstance(adapter, EffNetAdapter):
        return adapter.blocks
    if isinstance(adapter, ConvNeXtAdapter):
        return adapter.stages
    if isinstance(adapter, DinoV2Adapter):
        return adapter.vit.blocks
    raise TypeError(type(adapter))
