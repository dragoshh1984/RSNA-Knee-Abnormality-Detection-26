"""Redesign (Modification 2): shared unmodified encoder, sequence pooling, metadata.

Three changes from the dual-stage, each with a measurement behind it:

1. **One shared encoder, stem untouched, fed 3-slice triplets.** The dual-stage tiled the
   pretrained first conv from 3 to 12 input channels and rescaled it x0.25, which breaks the
   input distribution at layer one. It also trained six unshared stems, so each saw only its
   own slot's data — the worst slot has 1,871 studies. One shared encoder on 3-channel input
   gets the pretrained distribution *and* all 20,130 slot-images of gradient.

2. **Slot identity and acquisition physics as metadata**, not as separate weight sets. A
   learned slot embedding costs 6 x d parameters instead of six stems, and the continuous
   parameters (TR, TE, pixel spacing, slice thickness) are information the model previously
   had no access to at all.

3. **Attention pooling over the triplet axis.** A finding lives on two or three slices; the
   old design averaged 12 slices into one vector, which is the wrong operator. The attention
   weights are also the closest thing to localisation this dataset can produce, since the
   labels carry none.

What is deliberately unchanged: the six-slot scheme (recovering the discarded series needs a
new cache), the masked mean across slots and the linear output head — the baseline's
per-diagnosis attention head was measured *worse* here (0.7723 vs 0.7799).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import config


class TripletAttentionPool(nn.Module):
    """Gated attention pooling over a series' triplets (Ilse et al.).

    Order-blind by construction, which is the conservative choice on 4,407 studies: it has
    ~2 x d x h parameters and no recurrence to overfit. A BiGRU or transformer over the same
    axis is the stage-2 arm; this is the honest first version, and its per-triplet weights
    are inspectable.
    """

    def __init__(self, d: int, hidden: int = 128, k_max: int = 0) -> None:
        super().__init__()
        self.v = nn.Linear(d, hidden)
        self.u = nn.Linear(d, hidden)
        self.w = nn.Linear(hidden, 1)
        # Slice-position embedding over RELATIVE DEPTH, not triplet index. Without it this
        # pool is ORDER-BLIND: a softmax over K triplets cannot tell triplet 0 from triplet 5,
        # nor that they are adjacent along z, so a finding spanning eight slices looks the same
        # as two unrelated ones.
        #
        # Indexing by position would be WRONG here, and silently so. `triplet_centres` spreads
        # k triplets evenly over the 0.20-0.80 band, so index i maps to depth i/(k-1) - which
        # DEPENDS ON k. Training runs k_train=4 (depths 0, .333, .667, 1) and evaluation runs
        # k_eval=6 (0, .2, .4, .6, .8, 1); TTA runs k=10. A per-index table would therefore
        # mean different anatomy at train and eval, and indices 4-5 would never receive a
        # gradient at all. Instead a table of `k_max` anchors is linearly resampled to whatever
        # k arrives, so a given relative depth always gets the same embedding.
        self.pos = nn.Parameter(torch.randn(k_max, d) * 0.02) if k_max > 0 else None

    def forward(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``f``: (N, K, d) -> pooled (N, d), attention (N, K)."""
        if self.pos is not None:
            k = f.shape[1]
            if k == self.pos.shape[0]:
                pe = self.pos
            else:
                pe = torch.nn.functional.interpolate(
                    self.pos.t().unsqueeze(0).float(), size=k, mode="linear",
                    align_corners=True).squeeze(0).t().to(f.dtype)
            f = f + pe
        a = self.w(torch.tanh(self.v(f)) * torch.sigmoid(self.u(f)))     # (N, K, 1)
        a = a.softmax(dim=1)
        return (a * f).sum(1), a.squeeze(-1)



class RadioEncoder(nn.Module):
    """Wrap an NVLabs RADIO hub model behind the same contract timm encoders offer here.

    Three things have to be reconciled:
      * RADIO returns ``(summary, spatial)``; the rest of StudyNetV2 expects one vector per
        image, so we return the summary.
      * ``unfreeze_last`` walks ``encoder.blocks`` / ``encoder.norm``. Those live one level
        down on ``model.model``, so they are re-exposed here.
      * RADIO expects inputs in [0, 1] and applies its OWN input conditioner. Feeding it
        ImageNet-normalised pixels would double-normalise, so StudyNetV2 skips its own
        normalisation for this encoder (see ``self._skip_norm``).

    Only the C-RADIO* checkpoints are commercially licensed; plain RADIO/E-RADIO are
    non-commercial and must not be used for a prize competition.
    """

    def __init__(self, version: str) -> None:
        super().__init__()
        import os
        import torch.hub
        # Offline path for Kaggle: RADIO_REPO points at a vendored copy of the hub repo and
        # RADIO_CKPT at a local .pth.tar. `radio_model` treats a `version` that is an existing
        # FILE as the checkpoint to load, so no network call is made. Module structure is
        # identical either way, so checkpoints are interchangeable between the two paths.
        repo = os.environ.get("RADIO_REPO")
        ver = os.environ.get("RADIO_CKPT") or version
        kw = dict(version=ver, progress=False, skip_validation=True)
        if repo:
            self.radio = torch.hub.load(repo, "radio_model", source="local", **kw)
        else:
            self.radio = torch.hub.load("NVlabs/RADIO", "radio_model", **kw)
        inner = self.radio.model
        self.blocks = inner.blocks          # 32 for ViT-H/16 — unfreeze_last indexes this
        self.norm = inner.norm
        with torch.no_grad():
            dev = next(self.radio.parameters()).device
            summary, _ = self.radio(torch.zeros(1, 3, config.IMG, config.IMG, device=dev))
        self.num_features = summary.shape[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.radio(x)
        return out[0] if isinstance(out, (tuple, list)) else out


class StudyNetV2(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b3", pretrained: bool = True,
                 n_slot: int = config.N_SLOT, n_target: int = config.N_TARGET,
                 d_model: int = config.D_MODEL, img: int = config.IMG,
                 use_meta: bool = True, n_meta: int = 5, text_dim: int | None = None,
                 pos_k: int = 0, slot_attn: int = 0, label_q: int = 0,
                 flat_pool: bool = False) -> None:
        super().__init__()
        self._skip_norm = backbone.startswith("radio:")
        if self._skip_norm:
            self.encoder = RadioEncoder(backbone.split(":", 1)[1])
        else:
            import timm
            # DINOv2 and DINOv3 both need the target resolution at construction so the
            # position embedding is interpolated once, rather than the model being built
            # at its pretrained_cfg default (256 for DINOv3) and then fed 336.
            kw = dict(img_size=img) if ("dinov2" in backbone or "dinov3" in backbone) else {}
            # The WHOLE pretrained model, stem included and untouched — that is the point.
            self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kw)
        self.feat_dim = self.encoder.num_features
        self.n_slot, self.n_target = n_slot, n_target

        # `flat_pool` replaces the gated attention with a parameter-free mean over triplets.
        # This is a FALSIFIER, not an improvement: our own attention inspection found the two
        # most concentrated slots are the LEAST study-specific (a fixed "take the last triplet"
        # habit), and multiple top RSNA solutions reduce slices to study level with plain
        # max/mean — Abdominal Trauma 1st place uses plain max, and 14th place measured flat
        # pooling BEATING a bi-LSTM. If mean pooling matches the gated attention here, the
        # attention is decorative and every arm built on top of it was building on sand.
        self.flat_pool = flat_pool
        self.pool = TripletAttentionPool(self.feat_dim, k_max=pos_k)
        self.proj = nn.Sequential(nn.LayerNorm(self.feat_dim),
                                  nn.Linear(self.feat_dim, d_model), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(n_slot, d_model) * 0.02)

        self.use_meta = use_meta
        if use_meta:
            # Small on purpose: five inputs, and the slot embedding already carries the
            # categorical part of the acquisition.
            self.meta_mlp = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(),
                                          nn.Linear(64, d_model))
        # Cross-slot attention. The masked mean below treats the six views as independent
        # summaries: "torn on sagittal" and "torn on coronal" never meet before the head, even
        # though they are the same ligament seen twice. One encoder layer over SIX tokens is
        # ~0.8M params and negligible FLOPs - the tokens already carry slot identity via
        # slot_emb, they simply never interacted. slot_attn=0 keeps the masked mean exactly.
        # Per-label evidence routing. MEASURED motivation: all 12 findings are currently read
        # off ONE pooled vector with ONE attention distribution, and the consequence is
        # visible in the OOF — prediction correlation exceeds label correlation on 66/66
        # pairs (0.449 vs 0.148) and the effective rank of the prediction matrix is 5.57
        # against 10.39 for the labels. The per-label slot-drop ablation says the labels want
        # DIFFERENT evidence: dropping AX_FLUID_FS costs Baker's 0.0724 and Lateral Meniscus
        # 0.0002, and three labels get BETTER when a slot is removed. One query per label,
        # cross-attending over the slot tokens, gives each finding its own distribution over
        # the six series instead of forcing them to share one.
        self.label_q = None
        if label_q > 0:
            self.label_q = nn.Parameter(torch.randn(n_target, d_model) * 0.02)
            self.label_attn = nn.MultiheadAttention(d_model, num_heads=label_q,
                                                    dropout=0.1, batch_first=True)
            self.label_norm = nn.LayerNorm(d_model)
            # One output row per label, applied to that label's own attended vector — a
            # per-label linear, not a shared 12-way head over a shared vector.
            self.label_w = nn.Parameter(torch.randn(n_target, d_model) * (d_model ** -0.5))
            self.label_b = nn.Parameter(torch.zeros(n_target))

        self.slot_attn = None
        if slot_attn > 0:
            self.slot_attn = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=2 * d_model,
                                           dropout=0.1, batch_first=True, norm_first=True),
                num_layers=slot_attn)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(d_model, n_target)

        # TRAINING-ONLY branch. Projects the study vector into the report-embedding space so an
        # auxiliary cosine loss can pull the two together. `Report` is a train-time-only field,
        # so this layer must never be needed at inference — it is dropped from the shipped
        # checkpoint by `scripts/package_v2_weights.py`, and `forward()` never calls it.
        # Its purpose is to widen supervision from 12 bits per study to ~1000 dimensions
        # describing grade, location, severity and findings outside our 12 labels.
        self.text_dim = text_dim
        self.text_proj = nn.Linear(d_model, text_dim) if text_dim else None

        self.register_buffer("px_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("px_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def text_embed(self, pooled: torch.Tensor) -> torch.Tensor:
        """Project a pooled study vector into report-embedding space (training only)."""
        if self.text_proj is None:
            raise RuntimeError("model was built without text_dim")
        return self.text_proj(pooled)

    def forward(self, imgs: torch.Tensor, present: torch.Tensor,
                meta: torch.Tensor | None = None, return_attn: bool = False,
                return_pooled: bool = False):
        """``imgs`` (B, S, K, 3, H, W) uint8, ``present`` (B, S) bool, ``meta`` (B, S, F)."""
        b, s = present.shape
        idx = present.nonzero(as_tuple=False)
        if idx.numel() == 0:
            raise RuntimeError("every slot of every study in this batch is absent")
        x = imgs[idx[:, 0], idx[:, 1]]                       # (N, K, 3, H, W)
        n, k = x.shape[:2]
        x = x.reshape(n * k, *x.shape[2:]).float().div_(255.0)
        if not self._skip_norm:                              # RADIO conditions its own input
            x = (x - self.px_mean) / self.px_std
        f = self.encoder(x).reshape(n, k, self.feat_dim)     # (N, K, d_feat)
        if self.flat_pool:
            v = f.mean(1)
            attn = f.new_full((f.shape[0], f.shape[1]), 1.0 / max(f.shape[1], 1))
        else:
            v, attn = self.pool(f)                           # (N, d_feat)

        tok = v.new_zeros(b, s, self.feat_dim)
        tok[idx[:, 0], idx[:, 1]] = v
        tok = self.proj(tok) + self.slot_emb                 # (B, S, d)
        if self.use_meta and meta is not None:
            tok = tok + self.meta_mlp(meta.to(tok.dtype))

        if self.slot_attn is not None:
            # src_key_padding_mask marks ABSENT slots, so an absent view contributes nothing
            # to any other view's attention - the same contract the masked mean honours.
            tok = self.slot_attn(tok, src_key_padding_mask=~present.bool())
            tok = torch.nan_to_num(tok)      # a fully-padded row cannot occur (bags are never
                                             # emptied), but a NaN here would be silent
        w = present.to(tok.dtype).unsqueeze(-1)
        pooled = (tok * w).sum(1) / w.sum(1).clamp_min(1e-6)
        if self.label_q is not None:
            q = self.label_q.unsqueeze(0).expand(b, -1, -1)          # (B, T, d)
            a, _ = self.label_attn(q, tok, tok, key_padding_mask=~present.bool())
            a = self.label_norm(a + q)
            # The masked mean is kept as a residual so this arm starts from the existing
            # solution rather than from scratch: with label_w small, the logits are dominated
            # by the shared head and the queries have to earn their contribution.
            out = self.head(self.drop(pooled)) + (a * self.label_w).sum(-1) + self.label_b
        else:
            out = self.head(self.drop(pooled))
        if return_attn:
            full = v.new_zeros(b, s, k)
            full[idx[:, 0], idx[:, 1]] = attn
            return out, full
        if return_pooled:
            return out, pooled
        return out

    def unfreeze_last(self, n: int) -> tuple[int, int]:
        """Freeze the encoder except its last ``n`` blocks and its final norm.

        This is the baseline's regime: it adapts only the last 6 of DINOv2's 12 blocks, at
        lr 8e-6, and leaves the rest of the pretrained encoder alone. Every arm we have run
        full-finetuned instead, and every one of them sits at train 0.89-0.95 against val
        0.75-0.78. Matching the regime is as much the point of this arm as the encoder is.
        """
        if n <= 0:
            return sum(q.numel() for q in self.encoder.parameters()), 0
        blocks = getattr(self.encoder, "blocks", None)
        if blocks is None:
            raise ValueError("unfreeze_last needs a block list (ViT-like encoder)")
        for prm in self.encoder.parameters():
            prm.requires_grad = False
        for blk in blocks[max(0, len(blocks) - n):]:
            for prm in blk.parameters():
                prm.requires_grad = True
        if hasattr(self.encoder, "norm"):
            for prm in self.encoder.norm.parameters():
                prm.requires_grad = True
        tr = sum(q.numel() for q in self.encoder.parameters() if q.requires_grad)
        fr = sum(q.numel() for q in self.encoder.parameters() if not q.requires_grad)
        return fr, tr

    def apply_lora_adapters(self, r: int, alpha: float = 32.0, dropout: float = 0.05,
                            targets: tuple[str, ...] | None = None,
                            use_rslora: bool = True, use_dora: bool = False) -> tuple[int, int]:
        """Freeze the encoder outright and adapt it with low-rank updates instead.

        Mutually exclusive with ``unfreeze_last`` by construction: the reason to reach for
        LoRA here is that full fine-tuning of DINOv3 reaches the same *training* fit as
        DINOv2 (0.9385 vs 0.9386) while generalising 0.021 worse, i.e. it is overwriting the
        pretrained representation rather than failing to learn. Leaving some blocks trainable
        alongside the adapters would reintroduce exactly the perturbation being avoided.

        Returns ``(n_wrapped_layers, n_trainable_encoder_params)``.
        """
        from .lora import DEFAULT_TARGETS, apply_lora

        for prm in self.encoder.parameters():
            prm.requires_grad = False
        wrapped, _ = apply_lora(self.encoder, r=r, alpha=alpha, dropout=dropout,
                                targets=tuple(targets) if targets else DEFAULT_TARGETS,
                                use_rslora=use_rslora, use_dora=use_dora)
        if wrapped == 0:
            raise ValueError("apply_lora_adapters wrapped 0 layers - the target names do not "
                             "match this encoder's Linear modules")
        n_train = sum(q.numel() for q in self.encoder.parameters() if q.requires_grad)
        return wrapped, n_train

    def param_groups(self, lr_encoder: float, lr_new: float,
                     weight_decay: float = config.WEIGHT_DECAY,
                     lora_lr_ratio: float = 0.0) -> list[dict]:
        """Optimizer groups. ``lora_lr_ratio`` > 0 enables LoRA+ (Hayou et al., ICML 2024).

        LoRA+ exists because B is initialised at zero while A is random: with a single
        learning rate the update is bottlenecked by how fast B can leave zero, and the fix is
        to give B (and DoRA's magnitude) a larger rate. It costs one extra group.
        """
        enc_named = [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad]
        if lora_lr_ratio > 0:
            def _is(n: str, *suf: str) -> bool:
                return any(n.endswith(x) for x in suf)
            a = [p for n, p in enc_named if _is(n, "lora_A")]
            b = [p for n, p in enc_named if _is(n, "lora_B", "dora_m")]
            rest = [p for n, p in enc_named if not _is(n, "lora_A", "lora_B", "dora_m")]
            enc_groups = [g for g in (
                {"params": a, "lr": lr_encoder, "weight_decay": weight_decay, "name": "lora_A"},
                {"params": b, "lr": lr_encoder * lora_lr_ratio, "weight_decay": weight_decay,
                 "name": "lora_B"},
                {"params": rest, "lr": lr_encoder, "weight_decay": weight_decay,
                 "name": "encoder"},
            ) if g["params"]]
        else:
            enc_groups = [{"params": [p for _, p in enc_named], "lr": lr_encoder,
                           "weight_decay": weight_decay}]
        new, no_decay = [], []
        for name, p in self.named_parameters():
            if name.startswith("encoder.") or not p.requires_grad:
                continue
            (no_decay if (p.ndim <= 1 or name == "slot_emb") else new).append(p)
        return enc_groups + [
            {"params": new, "lr": lr_new, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr_new, "weight_decay": 0.0},
        ]
