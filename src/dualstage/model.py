"""The dual-stage network.

Stage 1  gather present pairs -> 6 unshared stems -> shared pretrained B3 trunk
         -> scatter (absent slots stay zero) -> linear projection
         -> masked mean over slots -> one 12-logit head

Stage 2  the same up to the projection, then masked self-attention over the 6 slot
         tokens (zero-init gated, residual), a 40-d skip from each slot's own stem, six
         per-slot heads, and a learned per-(label, slot) masked combiner.

``promote_to_stage2`` initialises stage 2 so its forward pass is bit-for-bit stage 1.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .stems import SlotStems, _bn_state

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def bn_to_gn(module: nn.Module, groups: int = config.GN_GROUPS) -> nn.Module:
    """Replace every BatchNorm2d in a tree with GroupNorm (the "gn" arm).

    Discards the pretrained running statistics by construction — that is the cost of
    this arm and the reason it is a separate experiment rather than a default.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            gn = nn.GroupNorm(min(groups, child.num_features), child.num_features)
            gn.weight.data.copy_(child.weight.data)
            gn.bias.data.copy_(child.bias.data)
            setattr(module, name, gn)
        else:
            bn_to_gn(child, groups)
    return module


class Trunk(nn.Module):
    """Any supported encoder, from just after its first convolution onward.

    Family knowledge lives in ``backbones.py``; this only holds the adapter and exposes the
    stem template so ``SlotStems`` can copy it. Each adapter reproduces its stock
    ``forward_features`` path exactly (verified to max |diff| = 0.0), so the trunk is the
    pretrained network rather than a re-implementation of it.
    """

    def __init__(self, backbone: str, pretrained: bool, norm: str, img: int = 336) -> None:
        super().__init__()
        from .backbones import build_backbone
        self.adapter = build_backbone(backbone, pretrained=pretrained, img=img)
        self.src_conv_stem = self.adapter.src_conv
        self.src_bn1 = self.adapter.src_norm
        if norm == "gn":
            # Only meaningful for a BatchNorm family; ConvNeXt/ViT are already norm-stable.
            bn_to_gn(self.adapter)

    @property
    def blocks(self):
        """The trunk's sequential depth units — what the freeze knob indexes."""
        from .backbones import stage_list
        return stage_list(self.adapter)

    def strip_source_stem(self) -> None:
        """Drop the original stem once the per-slot stems have copied it."""
        self.src_conv_stem = None
        self.src_bn1 = None
        self.adapter.strip_source_stem()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stem output -> pooled feature vector."""
        return self.adapter.forward_after_stem(x)


class SlotAttention(nn.Module):
    """Masked MHSA over the 6 slot tokens, with a small-initialised residual gate.

    ``gate_init = 0`` makes stage 2 exactly equal to stage 1 — but it also makes
    dL/dW_attn identically zero, because the attention branch is multiplied by zero
    before it reaches the loss. The attention can then only start learning after the
    gate itself has drifted off zero, driven by the gradient of an untrained (i.e.
    uninformative) branch. A small non-zero init trades exactness for a live gradient;
    ``epsilon * |attn|`` bounds how far epoch-0 sits from stage 1.
    """

    def __init__(self, d: int, n_heads: int, gate_init: float = 0.0,
                 gate_per_channel: bool = False, gate_trainable: bool = True,
                 exclude_self: bool = False) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        shape = (d,) if gate_per_channel else (1,)
        g = torch.full(shape, float(gate_init))
        self.gate = nn.Parameter(g) if gate_trainable else nn.Buffer(g)
        self.gate_per_channel = gate_per_channel
        self.exclude_self = exclude_self
        self.last: dict[str, float] = {}

    def context(self, tok: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """What the OTHER slots say, as a separate tensor — never mixed into ``tok``.

        With ``exclude_self`` the diagonal is masked, so ``ctx_k`` contains no trace of
        slot k. A study whose only present slot is k then has no keys left and yields
        NaN, which is zeroed — the correct answer, since there is no context.
        """
        h = self.ln(tok)
        s = tok.shape[1]
        attn_mask = None
        if self.exclude_self:
            attn_mask = torch.eye(s, dtype=torch.bool, device=tok.device)
        out, _ = self.attn(h, h, h, key_padding_mask=~present, attn_mask=attn_mask,
                           need_weights=False)
        out = torch.nan_to_num(out) * present.unsqueeze(-1)
        if not torch.is_grad_enabled():
            m = present.unsqueeze(-1)
            self.last = {
                "attn_norm": float((out * m).norm().item()),
                "tok_norm": float((tok * m).norm().item()),
                "gate_abs": float(self.gate.abs().mean().item()),
            }
        return out

    def forward(self, tok: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Additive residual form: the context is written INTO each slot's own token."""
        return tok + self.gate * self.context(tok, present)


class DualStageNet(nn.Module):
    def __init__(self, k_slices: int = config.K_FEED, n_slot: int = config.N_SLOT,
                 n_target: int = config.N_TARGET, d_model: int = config.D_MODEL,
                 norm: str = "bn", pretrained: bool = True,
                 backbone: str = config.BACKBONE, token_norm: bool = False,
                 head_dropout: float = 0.0, head_type: str = "linear") -> None:
        super().__init__()
        self.n_slot, self.n_target, self.d_model = n_slot, n_target, d_model
        self.k_slices = k_slices
        self.stage = 1
        self.ctx_mode = "add"

        self.trunk = Trunk(backbone, pretrained, norm, img=config.IMG)
        ad = self.trunk.adapter
        # Stem geometry and width follow the family, so ConvNeXt's 4x4/stride-4 patchify
        # and DINOv2's 14x14/stride-14 patch embed are honoured instead of EfficientNet's
        # 3x3/stride-2 being imposed on them.
        norm_mode = ("effnet" if "efficientnet" in backbone
                     else "none" if "dinov2" in backbone else "clone")
        self.stems = SlotStems(n_slot, k_slices, ad.stem_out, norm,
                               src_conv=self.trunk.src_conv_stem,
                               src_norm=self.trunk.src_bn1,
                               geom=ad.stem_geom, norm_mode=norm_mode)
        self.feat_dim = ad.feat_dim
        self.trunk.strip_source_stem()

        # An absent slot's token is plain zeros. A learned "absent embedding" was built
        # here first and measured to receive exactly zero gradient in BOTH stages: the
        # masked mean weights absent slots by 0, the attention masks them as keys, absent
        # query outputs are zeroed, and the combiner masks them again — so it could never
        # influence any output. Gate #0 also found the slot-presence pattern explains
        # ~none of the production model's residual (R^2 0.00121 vs 0.00354 shuffled),
        # i.e. the information is already inside the model via the masked softmax.
        # Presence is not harmful here, it is simply not additive. See EXPERIMENTS.md.
        #
        # Purely linear: masked-mean and a linear map commute, which is what makes the
        # stage-2 exact-equivalence warm start possible. No activation, no LayerNorm.
        self.proj = nn.Linear(self.feat_dim, d_model)
        self.head_drop = nn.Dropout(head_dropout)
        # head_type="slothead" swaps the deliberately-linear stage-1 head for the baseline's
        # SlotHead. That breaks the stage-2 exact-equivalence warm start by construction —
        # an accepted trade, since the frozen-trunk stage-2 arm measured that warm start's
        # whole benefit at +0.002.
        self.slot_head = None
        if head_type == "slothead":
            from rsna_baseline.models.slot_head import SlotHead
            self.slot_head = SlotHead(self.feat_dim, n_slot, n_target,
                                      hidden=d_model, p=0.2, prior=False)
        # Optional per-token normalisation of the residual stream. It is applied
        # identically in BOTH stages and is per-token, so it commutes with the masked
        # mean the same way `proj` does and the exact-equivalence warm start survives.
        # Measured motivation: without it the attention branch's output reached 15x the
        # token norm, leaving no well-conditioned value for the gate.
        self.token_ln = nn.LayerNorm(d_model) if token_norm else None
        self.head1 = nn.Linear(d_model, n_target)

        # stage-2 modules, built by promote_to_stage2()
        self.attn: SlotAttention | None = None
        self.heads: nn.ModuleList | None = None
        self.probes: nn.ModuleList | None = None
        self.skip_ln: nn.LayerNorm | None = None
        self.w_combine: nn.Parameter | None = None

        mean = torch.tensor(_IMAGENET_MEAN).repeat(-(-k_slices // 3))[:k_slices]
        std = torch.tensor(_IMAGENET_STD).repeat(-(-k_slices // 3))[:k_slices]
        self.register_buffer("px_mean", mean.view(1, -1, 1, 1))
        self.register_buffer("px_std", std.view(1, -1, 1, 1))

    # -- shared front half ---------------------------------------------------- #

    def encode(self, imgs: torch.Tensor, present: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, S, k, H, W) uint8 + (B, S) bool -> tokens (B, S, d), skips (B, S, 40).

        Absent slots are gathered out entirely: they never enter a stem and never enter
        the trunk, so an all-zero sample cannot shift a BatchNorm batch statistic.
        """
        b, s = present.shape
        idx = present.nonzero(as_tuple=False)                       # (N, 2)
        if idx.numel() == 0:
            raise RuntimeError("every slot of every study in this batch is absent")
        x = imgs[idx[:, 0], idx[:, 1]].float().div_(255.0)          # (N, k, H, W)
        x = (x - self.px_mean) / self.px_std

        stem_out = self.stems(x, idx[:, 1])                         # (N, 40, H/2, W/2)
        feat = self.trunk(stem_out)                                 # (N, 1536)

        tok = feat.new_zeros(b, s, self.feat_dim)
        tok[idx[:, 0], idx[:, 1]] = feat
        self._raw_tok = tok                     # pre-projection, for the SlotHead path
        tok = self.proj(tok)                                        # (B, S, d)
        if self.token_ln is not None:
            tok = self.token_ln(tok)

        skip = tok.new_zeros(b, s, self.stems.convs[0].out_channels)
        # .to(skip.dtype): under autocast the stem's norm decides this tensor's dtype,
        # and it differs by family — EfficientNet's BatchNorm yields half, ConvNeXt's
        # LayerNorm2d runs in fp32 and yields float. Indexed assignment requires an
        # exact match, so both ConvNeXt arms died here with a Half/Float mismatch.
        skip[idx[:, 0], idx[:, 1]] = stem_out.mean(dim=(2, 3)).to(skip.dtype)
        return tok, skip

    # -- stage 1 -------------------------------------------------------------- #

    def forward_stage1(self, imgs: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        if self.slot_head is not None:
            # The baseline's own head, on our trunk. It takes the RAW per-slot features and
            # does its own LayerNorm -> Linear -> GELU, learned slot embedding and twelve
            # per-diagnosis attention queries — the three things the linear stage-1 head
            # lacks. Using the imported class rather than a re-implementation means any
            # difference measured here cannot be a transcription error.
            self.encode(imgs, present)
            return self.slot_head(self._raw_tok, present.to(self._raw_tok.dtype))
        tok, _ = self.encode(imgs, present)
        w = present.to(tok.dtype).unsqueeze(-1)
        pooled = (tok * w).sum(1) / w.sum(1).clamp_min(1e-6)
        # Dropout on the pooled study vector. The baseline's SlotHead carries p=0.2 here
        # and this model shipped with none, which is one of the asymmetries behind its
        # train 0.95 / holdout 0.75 gap. Identity at eval, so the stage-2 warm-start
        # equivalence (asserted in eval mode) is unaffected. Default 0.0 keeps every
        # earlier run reproducible.
        return self.head1(self.head_drop(pooled))

    # -- stage 2 -------------------------------------------------------------- #

    def promote_to_stage2(self, gate_init: float = 0.0,
                          gate_per_channel: bool = False,
                          gate_trainable: bool = True,
                          ctx_mode: str = "add",
                          exclude_self: bool = False) -> None:
        """Build the stage-2 modules, initialised so the forward pass is unchanged.

        With ``gate_init = 0`` the equality is exact; with a small epsilon it holds to
        ``epsilon * |attn|``. See ``SlotAttention`` for why a non-zero epsilon may be
        worth that. ``gate_trainable=False`` pins the gate, which turns the attention
        into a fixed-strength component — the ablation that asks whether it can help at
        all, rather than whether the optimiser chooses to use it.
        """
        if ctx_mode not in ("add", "concat"):
            raise ValueError(f"unknown ctx_mode {ctx_mode!r}")
        d, s, t = self.d_model, self.n_slot, self.n_target
        dev = self.head1.weight.device
        self.ctx_mode = ctx_mode
        self.attn = SlotAttention(d, config.N_HEADS, gate_init, gate_per_channel,
                                  gate_trainable, exclude_self).to(dev)
        self.skip_ln = nn.LayerNorm(config.SKIP_DIM).to(dev)
        # "concat" never writes into a slot's own vector: head_k reads
        # [tok_k ; ctx_k ; skip_k] and decides for itself, per label, how much of the
        # other modalities to use. "add" is the original residual form.
        in_dim = d + config.SKIP_DIM + (d if ctx_mode == "concat" else 0)
        self.heads = nn.ModuleList([nn.Linear(in_dim, t) for _ in range(s)]).to(dev)
        self.probes = nn.ModuleList([nn.Linear(d, t) for _ in range(s)]).to(dev)
        self.w_combine = nn.Parameter(torch.zeros(t, s, device=dev))

        with torch.no_grad():
            for h in self.heads:
                h.weight.zero_()
                h.weight[:, :d].copy_(self.head1.weight)   # identical across slots
                h.bias.copy_(self.head1.bias)              # ctx/skip columns stay zero
        self.stage = 2

    def forward_stage2(self, imgs: torch.Tensor, present: torch.Tensor
                       ) -> dict[str, torch.Tensor]:
        tok, skip = self.encode(imgs, present)
        skip = self.skip_ln(skip)
        if self.ctx_mode == "concat":
            ctx = self.attn.gate * self.attn.context(tok, present)
            feats = torch.cat([tok, ctx, skip], dim=-1)             # (B, S, 2d+40)
        else:
            feats = torch.cat([self.attn(tok, present), skip], dim=-1)   # (B, S, d+40)

        z = torch.stack([self.heads[k](feats[:, k]) for k in range(self.n_slot)], dim=1)
        probe = torch.stack([self.probes[k](tok[:, k]) for k in range(self.n_slot)], dim=1)

        w = torch.softmax(self.w_combine, dim=1)                    # (T, S) over slots
        wm = w.t().unsqueeze(0) * present.to(z.dtype).unsqueeze(-1)  # (B, S, T)
        final = (z * wm).sum(1) / wm.sum(1).clamp_min(1e-6)
        return {"final": final, "per_slot": z, "probe": probe}

    def forward(self, imgs: torch.Tensor, present: torch.Tensor):
        return self.forward_stage1(imgs, present) if self.stage == 1 \
            else self.forward_stage2(imgs, present)

    # -- parameter groups ----------------------------------------------------- #

    def param_groups(self, lr_trunk: float, lr_stems: float, lr_new: float,
                     weight_decay: float = config.WEIGHT_DECAY) -> list[dict]:
        """Four groups: trunk, stems, and the new modules split by decay eligibility.

        Gates, norm gains/biases and the absent embedding are excluded from weight
        decay. Decaying a gate is a systematic pull toward "switch this branch off",
        which is exactly the measurement the gate is supposed to report honestly.
        """
        named: list[tuple[str, torch.nn.Parameter]] = []
        for mod, prefix in ((self.attn, "attn"), (self.heads, "heads"),
                            (self.probes, "probes"), (self.skip_ln, "skip_ln")):
            if mod is not None:
                named += [(f"{prefix}.{n}", p) for n, p in mod.named_parameters()]
        if self.w_combine is not None:
            named.append(("w_combine", self.w_combine))
        named += [(f"proj.{n}", p) for n, p in self.proj.named_parameters()]
        if self.token_ln is not None:
            named += [(f"token_ln.{n}", p) for n, p in self.token_ln.named_parameters()]
        if self.stage == 1:
            named += [(f"head1.{n}", p) for n, p in self.head1.named_parameters()]
        # The SlotHead is a NEW module and must be in the new-module LR group. Omitting it
        # left its 404k parameters in no optimiser group at all: they stayed at random
        # init while the trunk tried to learn features that fit a random projection, and
        # the run sat at chance (holdout 0.527 at epoch 3).
        if self.slot_head is not None:
            named += [(f"slot_head.{n}", p) for n, p in self.slot_head.named_parameters()]

        def no_decay(name: str, p: torch.nn.Parameter) -> bool:
            return (name.endswith("gate") or name.endswith("bias")
                    or name == "w_combine" or p.ndim <= 1)

        decay = [p for n, p in named if not no_decay(n, p)]
        plain = [p for n, p in named if no_decay(n, p)]
        return [
            {"params": list(self.trunk.parameters()), "lr": lr_trunk,
             "weight_decay": weight_decay},
            {"params": list(self.stems.parameters()), "lr": lr_stems,
             "weight_decay": weight_decay},
            {"params": decay, "lr": lr_new, "weight_decay": weight_decay},
            {"params": plain, "lr": lr_new, "weight_decay": 0.0},
        ]

    def slot_token_stats(self, imgs: torch.Tensor, present: torch.Tensor) -> dict:
        """How different are the 6 slot tokens from one another?

        If the shared trunk maps every modality to nearly the same vector, cross-slot
        attention has nothing to mix and a dead gate is the correct answer rather than a
        broken one. Reported as mean pairwise cosine over present slot pairs.
        """
        with torch.no_grad():
            tok, _ = self.encode(imgs, present)
            t = torch.nn.functional.normalize(tok.float(), dim=-1)
            sims, b = [], present.shape[0]
            for i in range(b):
                idx = present[i].nonzero(as_tuple=True)[0]
                if len(idx) < 2:
                    continue
                g = t[i, idx]
                c = g @ g.t()
                sims.append(c[torch.triu(torch.ones_like(c), diagonal=1) > 0])
            s = torch.cat(sims)
            return {"cos_mean": float(s.mean()), "cos_min": float(s.min()),
                    "cos_max": float(s.max()),
                    "tok_std_across_slots": float(tok.float().std(dim=1).mean())}


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The baseline's loss (`pipeline.py:169`): BCE-with-logits scaled by study weights."""
    return (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).mean()


def stage2_loss(out: dict[str, torch.Tensor], y: torch.Tensor, w: torch.Tensor,
                present: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """Combined loss + the POST (alpha) and PRE (beta) auxiliary terms.

    Both auxiliaries are masked by slot presence and carry the same per-study weights as
    the main term, so a slot that is absent contributes nothing.
    """
    loss = weighted_bce(out["final"], y, w)
    m = present.to(y.dtype).unsqueeze(-1)
    denom = m.sum().clamp_min(1e-6) * y.shape[-1]
    yb, wb = y.unsqueeze(1), w.unsqueeze(1)
    if alpha:
        aux = F.binary_cross_entropy_with_logits(out["per_slot"], yb.expand_as(out["per_slot"]),
                                                 reduction="none") * wb * m
        loss = loss + alpha * aux.sum() / denom
    if beta:
        aux = F.binary_cross_entropy_with_logits(out["probe"], yb.expand_as(out["probe"]),
                                                 reduction="none") * wb * m
        loss = loss + beta * aux.sum() / denom
    return loss
