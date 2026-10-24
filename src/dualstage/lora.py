"""Low-rank adaptation for the ViT encoders, with the variants that earned their place.

Why this exists here rather than via `peft`: the wrapper has to compose with `unfreeze_last`,
with `RadioEncoder`'s aliased submodules, and with a checkpoint format the Kaggle side already
loads strictly. Eighty lines of explicit code is cheaper to reason about than a dependency
whose merge semantics we would have to verify anyway.

Three variants are implemented because each fixes a *specific* failure of plain LoRA:

* **rsLoRA** (Kalajdzievski, arXiv:2312.03732) scales by ``alpha/sqrt(r)`` instead of
  ``alpha/r``. Under the original scaling, gradients through the adapter shrink as r grows, so
  larger ranks stop helping and people conclude "rank does not matter" when what they measured
  was the scaling. This is the difference between r being a usable knob and a dead one.
* **DoRA** (Liu et al., ICML 2024, arXiv:2402.09353) splits each weight into magnitude and
  direction, ``W = m * V/||V||``, and adapts only the direction. Full fine-tuning changes both
  together; DoRA's separation is what lets a low-rank update behave like a much larger one, and
  the advantage grows as r shrinks.
* **LoRA+** (Hayou et al., ICML 2024, arXiv:2402.12354) gives B a much higher learning rate
  than A. With B initialised at zero and A random, a shared learning rate makes B the bottleneck;
  the fix is two parameter groups, which costs nothing.

The load-bearing property for us is the one measured in *LoRA Learns Less and Forgets Less*
(Biderman et al., TMLR 2024): full fine-tuning induces perturbations of 10-100x higher rank and
forgets the pretrained representation, while LoRA is constrained to stay near it. DINOv3-base
reaches the SAME training fit as DINOv2-base here (0.9385 vs 0.9386) and generalises 0.021
worse - it is not failing to learn, it is discarding what it knew. That is the failure LoRA
addresses, and it is why this is worth trying on DINOv3 specifically.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Attention-only adaptation underperforms attention+MLP on vision tasks, and most of the gain
# comes from the MLP projections - so the default covers both rather than just qkv.
DEFAULT_TARGETS = ("qkv", "proj", "fc1", "fc2")


class LoRALinear(nn.Module):
    """``nn.Linear`` with a frozen base weight and a trainable low-rank update.

    At initialisation B is zero (and, under DoRA, the magnitude equals the base weight's row
    norm), so the wrapped layer reproduces the base layer *exactly*. That is asserted in the
    smoke test rather than assumed: an adapter that perturbs the model at step 0 silently
    invalidates the warm start it was supposed to preserve.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float,
                 use_rslora: bool = True, use_dora: bool = False) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.use_dora = use_dora
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if use_dora:
            # Per-output-row norm, matching the reference implementation's dim=1.
            self.dora_m = nn.Parameter(base.weight.detach().norm(dim=1, keepdim=True).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_dora:
            delta = (self.drop(x) @ self.lora_A.T) @ self.lora_B.T
            return self.base(x) + delta * self.scaling
        # DoRA has to compose the effective weight, because the magnitude rescale acts on the
        # direction of (W0 + dW) as a whole and cannot be expressed as a residual on the output.
        w = self.base.weight + (self.lora_B @ self.lora_A) * self.scaling
        w = w * (self.dora_m / w.norm(dim=1, keepdim=True).clamp_min(1e-8))
        return nn.functional.linear(self.drop(x), w, self.base.bias)


def apply_lora(module: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
               targets: tuple[str, ...] = DEFAULT_TARGETS, use_rslora: bool = True,
               use_dora: bool = False) -> tuple[int, int]:
    """Replace matching ``nn.Linear`` children in-place. -> (n_wrapped, n_trainable_params)."""
    wrapped = 0

    def walk(mod: nn.Module) -> None:
        nonlocal wrapped
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(mod, name, LoRALinear(child, r, alpha, dropout, use_rslora, use_dora))
                wrapped += 1
            else:
                walk(child)

    walk(module)
    n_train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return wrapped, n_train


def param_groups(model: nn.Module, lr: float, lr_ratio: float = 16.0) -> list[dict]:
    """LoRA+ groups: B (and the DoRA magnitude) get ``lr_ratio`` times A's learning rate.

    Returns only the adapter parameters; the caller keeps its own groups for the head and the
    other newly-initialised modules, which are not low-rank and want their own schedule.
    """
    a_params, b_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith("lora_A"):
            a_params.append(p)
        elif n.endswith("lora_B") or n.endswith("dora_m"):
            b_params.append(p)
    groups = []
    if a_params:
        groups.append({"params": a_params, "lr": lr, "name": "lora_A"})
    if b_params:
        groups.append({"params": b_params, "lr": lr * lr_ratio, "name": "lora_B"})
    return groups


class FactorLoRALinear(nn.Module):
    """``nn.Linear`` plus a low-rank update whose up-projection is chosen per ROW by two series tags.

    ``out = base(x) + s * (B_plane[p] + B_contrast[c]) @ (A @ x)`` with ``A (r, in)`` shared, every ``B (out, r)``
    zero-initialised (so the layer is exactly ``base`` at step 0) and ``s = alpha / sqrt(r)``. Contrast id
    ``n_contrast`` means "no contrast adapter" (NEXT_STEPS_series_adapters.md §4.6: OTHER gets the plane one only).

    Unlike ``LoRALinear`` the base weight is NOT frozen here: these adapters sit on top of zorse's partial fine-tune.

    The per-row tags arrive through ``self.tags`` (a ``(M, 2)`` long tensor, M = leading dim of ``x``), set by the
    caller IMMEDIATELY before the block runs and inside the same (checkpointed) function, so recomputation under
    activation checkpointing sees the same tags (memory `stateful-adapter-checkpointing`). A missing or stale tag
    tensor raises instead of silently reusing the previous batch's.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, n_plane: int, n_contrast: int) -> None:
        super().__init__()
        self.base = base
        self.r, self.n_plane, self.n_contrast = r, n_plane, n_contrast
        self.scaling = alpha / math.sqrt(r)
        self.flora_A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.flora_A, a=math.sqrt(5))
        self.flora_Bp = nn.Parameter(torch.zeros(n_plane, base.out_features, r))
        self.flora_Bc = nn.Parameter(torch.zeros(n_contrast, base.out_features, r))
        self.tags: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tags = self.tags
        if tags is None or tags.shape[0] != x.shape[0]:
            raise RuntimeError(f"FactorLoRALinear: tags {None if tags is None else tuple(tags.shape)} do not match "
                               f"input rows {x.shape[0]}; set them right before the block runs")
        bc = torch.cat([self.flora_Bc, self.flora_Bc.new_zeros(1, *self.flora_Bc.shape[1:])], 0)  # + "none" row
        b_row = self.flora_Bp[tags[:, 0]] + bc[tags[:, 1]]                                        # (M, out, r)
        if x.dim() != 3:
            # channels-last maps (timm ConvNeXt: (M, H, W, C)): same math with the spatial dims flattened to T
            shp = x.shape
            h = x.reshape(shp[0], -1, shp[-1]) @ self.flora_A.T.to(x.dtype)                       # (M, T, r)
            delta = torch.einsum("mtr,mor->mto", h, b_row.to(x.dtype)).reshape(*shp[:-1], -1)
            return self.base(x) + delta * self.scaling
        h = x @ self.flora_A.T.to(x.dtype)                                                        # (M, T, r)
        delta = torch.einsum("mtr,mor->mto", h, b_row.to(x.dtype))
        return self.base(x) + delta * self.scaling


def apply_factor_lora(blocks, r: int, alpha: float, n_plane: int, n_contrast: int,
                      targets: tuple[str, ...] = DEFAULT_TARGETS) -> list[FactorLoRALinear]:
    """Wrap matching ``nn.Linear`` children of each block in ``blocks``. -> the wrapped modules, in order."""
    out: list[FactorLoRALinear] = []

    def walk(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                w = FactorLoRALinear(child, r, alpha, n_plane, n_contrast)
                setattr(mod, name, w)
                out.append(w)
            else:
                walk(child)

    for blk in blocks:
        walk(blk)
    return out


class FactorLoRAConv1x1(FactorLoRALinear):
    """``FactorLoRALinear`` for a 1x1 ``nn.Conv2d`` on an NCHW map (the Linear layers of a timm CoAtNet/MaxViT
    transformer stage: ``attn.qkv``, ``attn.proj``, ``mlp.fc1``, ``mlp.fc2`` are 1x1 convs there).

    Same parameters, names and semantics (shared ``A (r, in)``, zero-init per-plane / per-contrast ``B (out, r)``,
    ``s = alpha / sqrt(r)``, per-ROW tags in ``self.tags``), so the optimizer groups, the B-norm diagnostics and the
    state-dict layout are shared with the ViT path. Only valid for a plain 1x1 conv (stride 1, no padding, groups 1),
    where conv == a Linear applied at every pixel; anything else is refused at wrap time.
    """

    def __init__(self, base: nn.Conv2d, r: int, alpha: float, n_plane: int, n_contrast: int) -> None:
        if not is_plain_conv1x1(base):
            raise ValueError(f"FactorLoRAConv1x1 needs a plain 1x1 conv, got {base}")
        nn.Module.__init__(self)
        self.base = base
        self.r, self.n_plane, self.n_contrast = r, n_plane, n_contrast
        self.scaling = alpha / math.sqrt(r)
        self.flora_A = nn.Parameter(torch.empty(r, base.in_channels))
        nn.init.kaiming_uniform_(self.flora_A, a=math.sqrt(5))
        self.flora_Bp = nn.Parameter(torch.zeros(n_plane, base.out_channels, r))
        self.flora_Bc = nn.Parameter(torch.zeros(n_contrast, base.out_channels, r))
        self.tags: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tags = self.tags
        if tags is None or tags.shape[0] != x.shape[0]:
            raise RuntimeError(f"FactorLoRAConv1x1: tags {None if tags is None else tuple(tags.shape)} do not match "
                               f"input rows {x.shape[0]}; set them right before the stage runs")
        bc = torch.cat([self.flora_Bc, self.flora_Bc.new_zeros(1, *self.flora_Bc.shape[1:])], 0)  # + "none" row
        b_row = self.flora_Bp[tags[:, 0]] + bc[tags[:, 1]]                                        # (M, out, r)
        h = torch.nn.functional.conv2d(x, self.flora_A.to(x.dtype)[:, :, None, None])            # (M, r, H, W)
        delta = torch.einsum("mrhw,mor->mohw", h, b_row.to(h.dtype))
        return self.base(x) + delta * self.scaling


def is_plain_conv1x1(m: nn.Module) -> bool:
    return (isinstance(m, nn.Conv2d) and tuple(m.kernel_size) == (1, 1) and tuple(m.stride) == (1, 1)
            and tuple(m.dilation) == (1, 1) and m.groups == 1 and m.padding_mode == "zeros"
            and (m.padding == "valid" or tuple(m.padding) == (0, 0)))


def apply_factor_lora_cnn(blocks, r: int, alpha: float, n_plane: int, n_contrast: int,
                          targets: tuple[str, ...] = DEFAULT_TARGETS,
                          skip: tuple[str, ...] = ("rel_pos",)) -> list[nn.Module]:
    """Wrap the per-pixel 'Linear' layers named in ``targets`` inside each block of a timm conv/hybrid encoder:
    an ``nn.Linear`` on a channels-last map (ConvNeXt ``mlp.fc1/fc2``) -> ``FactorLoRALinear``; a plain 1x1
    ``nn.Conv2d`` on NCHW (CoAtNet ``attn.qkv/proj``, ``mlp.fc1/fc2``) -> ``FactorLoRAConv1x1``. Subtrees named in
    ``skip`` are not entered: CoAtNet's ``attn.rel_pos.mlp.fc1/fc2`` are Linears over relative OFFSETS (no image rows,
    so no per-row tag applies). -> the wrapped modules, in order."""
    out: list[nn.Module] = []

    def walk(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if name in skip:
                continue
            if name in targets and isinstance(child, nn.Linear):
                w = FactorLoRALinear(child, r, alpha, n_plane, n_contrast)
            elif name in targets and is_plain_conv1x1(child):
                w = FactorLoRAConv1x1(child, r, alpha, n_plane, n_contrast)
            else:
                walk(child)
                continue
            setattr(mod, name, w)
            out.append(w)

    for blk in blocks:
        walk(blk)
    return out
