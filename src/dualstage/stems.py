"""Six unshared stems, each initialised from the pretrained EfficientNet-B3 stem.

The shared trunk expects a 40-channel, H/2 x W/2, post-norm-post-SiLU feature map — one
3x3 convolution away from pixels. Initialising every per-slot stem *as* the pretrained
stem means the trunk's input distribution matches its pretraining by construction, and
the six stems then diverge during training.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from . import config


def inflate_stem_weight(w: torch.Tensor, k: int) -> torch.Tensor:
    """Tile a pretrained ``(out, 3, kh, kw)`` stem kernel to ``(out, k, kh, kw)``.

    The scale factor ``3 / k`` is not cosmetic. The convolution sums over its input
    channels, so widening 3 -> k without rescaling multiplies the stem's output
    magnitude by roughly k/3 and invalidates the pretrained ``bn1`` running statistics
    on the very first forward pass.
    """
    if w.shape[1] != 3:
        raise ValueError(f"expected a 3-channel stem kernel, got {tuple(w.shape)}")
    reps = -(-k // 3)                              # ceil
    tiled = w.repeat(1, reps, 1, 1)[:, :k]
    return tiled * (3.0 / k)


def _norm(out_ch: int, kind: str) -> nn.Module:
    """Norm + activation for a stem, matching what the trunk was pretrained under."""
    if kind == "bn":
        return nn.Sequential(nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True))
    if kind == "gn":
        return nn.Sequential(nn.GroupNorm(config.GN_GROUPS, out_ch), nn.SiLU(inplace=True))
    raise ValueError(f"unknown norm {kind!r}")


class SlotStems(nn.Module):
    """One stem per slot, dispatched by slot id over a ragged batch.

    ``forward`` takes the gathered present pairs only — see ``model.DualStageNet`` — so
    an absent slot never produces activations and never reaches the trunk's norm layers.
    """

    def __init__(self, n_slot: int, k_slices: int, out_ch: int, norm: str,
                 src_conv: nn.Conv2d | None = None,
                 src_norm: nn.Module | None = None,
                 geom: tuple[int, int, int] = (3, 2, 1),
                 norm_mode: str = "effnet") -> None:
        super().__init__()
        self.n_slot = n_slot
        self.k_slices = k_slices
        k, s, pad = geom
        bias = src_conv is not None and src_conv.bias is not None
        self.convs = nn.ModuleList([
            nn.Conv2d(k_slices, out_ch, kernel_size=k, stride=s, padding=pad, bias=bias)
            for _ in range(n_slot)
        ])
        # `effnet` keeps the original BatchNorm(+SiLU) construction so EfficientNet runs
        # stay byte-identical. `clone` deep-copies whatever norm the family puts after its
        # first conv (ConvNeXt's LayerNorm2d), which is the only way to start as the
        # pretrained stem for a family whose norm is not a BatchNorm. `none` is for ViTs,
        # whose patch-embed norm acts on tokens inside the trunk, not on the feature map.
        self.norm_mode = norm_mode
        if norm_mode == "effnet":
            self.norms = nn.ModuleList([_norm(out_ch, norm) for _ in range(n_slot)])
        elif norm_mode == "clone":
            self.norms = nn.ModuleList([copy.deepcopy(src_norm) if src_norm is not None
                                        else nn.Identity() for _ in range(n_slot)])
        elif norm_mode == "none":
            self.norms = nn.ModuleList([nn.Identity() for _ in range(n_slot)])
        else:
            raise ValueError(f"unknown norm_mode {norm_mode!r}")

        if src_conv is not None:
            w = inflate_stem_weight(src_conv.weight.data, k_slices)
            for c in self.convs:
                c.weight.data.copy_(w)
        if src_conv is not None and bias:
            for c in self.convs:
                c.bias.data.copy_(src_conv.bias.data)
        if src_norm is not None and norm == "bn" and norm_mode == "effnet":
            # Copy the pretrained affine parameters *and* running statistics into every
            # slot's norm, so all six start as the pretrained stem exactly.
            for n in self.norms:
                n[0].load_state_dict(_bn_state(src_norm), strict=True)

    def forward(self, x: torch.Tensor, slot_id: torch.Tensor) -> torch.Tensor:
        """``x``: (N, k, H, W) gathered pairs. ``slot_id``: (N,) in [0, n_slot)."""
        out = None
        for k in range(self.n_slot):
            sel = slot_id == k
            if not bool(sel.any()):
                continue
            y = self.norms[k](self.convs[k](x[sel]))
            if out is None:
                out = x.new_zeros((x.shape[0],) + y.shape[1:], dtype=y.dtype)
            out[sel] = y
        if out is None:
            raise RuntimeError("SlotStems received an empty batch")
        return out


def _bn_state(mod: nn.Module) -> dict[str, torch.Tensor]:
    """Pull a plain BatchNorm2d state dict out of timm's fused BatchNormAct2d."""
    sd = mod.state_dict()
    keep = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
    return {k: v.clone() for k, v in sd.items() if k in keep}
