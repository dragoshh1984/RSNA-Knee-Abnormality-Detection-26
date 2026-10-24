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

import math

import torch
import torch.utils.checkpoint
import torch.nn as nn

from . import config
from .dpt import (DEFAULT_LEVELS, DEFAULT_TAPS, AxialKFusion, CorrespondenceHead,
                  DepthFiLM, DPTNeck, MaskedTokenRecon, SpatialLabelPool, SpatialPool,
                  through_plane_consistency)
from .tips_encoder import TipsEncoder
from .window_mil import (DepthGRU, WindowHead, max_over_series, pool_over_series,
                         topk_prob_pool_capped,
                         topk_prob_pool, zsmooth_logits)

FUSION_MODES = ("", "cat", "sum", "gate", "film")


class SliceCombiner(nn.Module):
    """Learned 1x1xN slice combiner (NEXT_STEPS_beyond_0950.md idea 7.1, --slice-stem N).

    Mixes the N neighbouring slices of a window (``v2data.load_triplets(width=N)``) into the 3 input channels the
    pretrained encoder expects: ``out[c] = sum_n weight[c, n] * x[n] + bias[c]``, one shared linear map per pixel.
    Initialised to the current triplet exactly: weight[c, h - 1 + c] = 1 (h = N // 2), every other weight and the
    bias 0, so at step 0 the output IS the (c-1, c, c+1) triplet, bit for bit. Computed in fp32 as an explicit
    multiply-accumulate (no matmul: TF32 / fp16 autocast would round the identity), on [0, 1] intensities before
    the ImageNet normalisation (which is per channel, so the mix must come first).
    """

    def __init__(self, n_slices: int) -> None:
        super().__init__()
        if n_slices < 3 or n_slices % 2 == 0:
            raise ValueError(f"slice combiner needs an odd number of slices >= 3, got {n_slices}")
        self.n_slices = int(n_slices)
        h = self.n_slices // 2
        w = torch.zeros(3, self.n_slices)
        for c in range(3):
            w[c, h - 1 + c] = 1.0
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (M, N, H, W) float in [0, 1] -> (M, 3, H, W) float32."""
        if x.shape[1] != self.n_slices:
            raise ValueError(f"slice combiner built for {self.n_slices} slices, got {x.shape[1]} channels")
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            w = self.weight.float()
            out = self.bias.float().view(1, 3, 1, 1).expand(x.shape[0], 3, x.shape[2], x.shape[3])
            for n in range(self.n_slices):
                out = out + w[:, n].view(1, 3, 1, 1) * x[:, n:n + 1]
        return out


def _make_encoder(backbone: str, pretrained: bool, img: int) -> nn.Module:
    """``radio:<version>``, ``tips:<hf repo or dir>`` or a timm model name."""
    if backbone.startswith("radio:"):
        return RadioEncoder(backbone.split(":", 1)[1])
    if backbone.startswith("tips:"):
        return TipsEncoder(backbone.split(":", 1)[1], img)
    if backbone.startswith("mricore:"):
        from .mricore_encoder import load_mricore_vit
        return load_mricore_vit(backbone.split(":", 1)[1], pretrained=pretrained)
    if backbone.startswith("cnn:"):
        spec = backbone.split(":", 1)[1]
        name, _, st = spec.partition("@")
        return CnnPatchEncoder(name, pretrained, int(st) if st else 16, img)
    import timm
    # DINOv2 and DINOv3 both need the target resolution at construction so the
    # position embedding is interpolated once, rather than the model being built
    # at its pretrained_cfg default (256 for DINOv3) and then fed 336.
    kw = dict(img_size=img) if ("dinov2" in backbone or "dinov3" in backbone) else {}
    # The WHOLE pretrained model, stem included and untouched — that is the point.
    return timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kw)


class CnnPatchEncoder(nn.Module):
    """A timm CNN exposed as a PATCH-TOKEN encoder, so window-MIL and the query arms can read it.

    Why it exists (NEXT_STEPS_cnn.md): the project's original baseline was `efficientnet_b3`, but it ran with 12
    slices and the pooled-CLS readout, so the 0.02 it lost to DINOv2 confounds encoder with readout. Window-MIL
    alone was worth +0.019 LB. To separate them, a CNN must be readable by the same readout.

    A CNN's feature map IS a token grid: `(C, H, W) -> (H*W, C)`. ``stride`` selects which stage to tap, and that
    choice is part of the arm, not a detail: DINOv2 gives 24x24 = 576 tokens at 336 px, a stride-32 CNN stage gives
    11x11 = 121, so "top-32 windows" would mean a quarter of the image instead of a seventeenth. Default 16
    (21x21 = 441) keeps the pooling statistic comparable.

    Exposes `num_features` and a `forward` returning the pooled vector (so the CLS path still works), plus
    `forward_tokens` returning `(N, P, d)`.
    """

    def __init__(self, backbone: str, pretrained: bool, stride: int = 16, img: int = 336) -> None:
        super().__init__()
        import timm

        # Conv+attention hybrids (CoAtNet, MaxViT) carry a position bias sized to their PRETRAINING resolution
        # and raise on any other input; the `_rw`/`rmlp` variants accept `img_size` and rebuild the bias for ours.
        # Pure CNNs do not take the argument at all, hence the retry rather than a per-model table.
        try:
            self.net = timm.create_model(backbone, pretrained=pretrained, features_only=True, img_size=img)
        except TypeError:
            self.net = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        strides = list(self.net.feature_info.reduction())
        if stride not in strides:
            raise ValueError(f"{backbone} has stages at strides {strides}; asked for {stride}")
        self.stage = strides.index(stride)
        self.stride = int(stride)
        self.num_features = int(self.net.feature_info.channels()[self.stage])
        self.grid: int | None = None            # set on the first forward; used by the coordinate code
        # Grouped series adapters (apply_factor_lora); empty = off, and then forward_tokens is the plain timm call.
        self._flora_stages: dict[str, list] = {}
        self._grad_ckpt = False

    FLORA_BLOCKS = ("TransformerBlock2d", "ConvNeXtBlock")    # timm maxxvit (CoAtNet) / convnext block classes

    def _tap_name(self) -> str:
        """Name of the FeatureListNet child whose output is feature ``self.stage`` (e.g. 'stages_2' at stride 16)."""
        names = [n for n, _ in self.net.items() if n in self.net.return_layers]
        return names[self.stage]

    def apply_factor_lora(self, r: int, alpha: float, n_blocks: int, targets: tuple[str, ...],
                          n_plane: int = 3, n_contrast: int = 3) -> dict[str, list]:
        """Wrap the per-pixel 'Linear' layers (``targets``, default qkv/proj/fc1/fc2) of the adaptable blocks of every
        stage up to and including the tapped one; ``n_blocks`` > 0 keeps only the last ``n_blocks`` of those blocks,
        <= 0 takes all. -> {stage name: wrapped modules}.

        Adaptable = a block made of token-wise Linear maps, the analogue of a ViT block: CoAtNet ``TransformerBlock2d``
        (1x1 convs on NCHW) and ``ConvNeXtBlock`` (``nn.Linear`` on channels-last). CoAtNet's MBConv blocks are not
        adapted (their only fc1/fc2 are the squeeze-excite convs on a pooled vector). Stages after the tap never reach
        the readout, so they are neither adapted nor run on this path.
          CoAtNet-RMLP-2 @16: stages_2 (14 blocks x qkv/proj/fc1/fc2 = 56 layers).
          ConvNeXt(-V2)-B @16: stages_0..2 (3 + 3 + 27 blocks x fc1/fc2 = 66 layers).
        """
        from .lora import apply_factor_lora_cnn
        if self._flora_stages:
            raise RuntimeError("factor-LoRA already applied to this encoder")
        tap = self._tap_name()
        blocks: list[tuple[str, nn.Module]] = []
        for name, mod in self.net.items():
            for blk in getattr(mod, "blocks", []):
                if type(blk).__name__ in self.FLORA_BLOCKS:
                    blocks.append((name, blk))
            if name == tap:
                break
        if n_blocks > 0:
            blocks = blocks[-n_blocks:]
        if not blocks:
            raise ValueError(f"{type(self.net).__name__}: no {self.FLORA_BLOCKS} blocks at or before the tapped stage {tap}")
        out: dict[str, list] = {}
        for name, blk in blocks:
            mods = apply_factor_lora_cnn([blk], r, alpha, n_plane, n_contrast, targets=targets)
            if mods:
                out.setdefault(name, []).extend(mods)
        if not out:
            raise ValueError(f"factor-LoRA wrapped 0 layers: targets {targets} match no Linear / 1x1 conv in the "
                             f"blocks of {[n for n, _ in blocks][:3]}...")
        self._flora_stages = out
        return out

    @staticmethod
    def _run_flora_stage(mod: nn.Module, mods: list, x: torch.Tensor, row_tags: torch.Tensor) -> torch.Tensor:
        # tags are SET INSIDE the (checkpointed) call, so backward recomputation sees the same per-row tags
        # (memory `stateful-adapter-checkpointing`); cleared afterwards so a stale tensor can never be reused
        for m in mods:
            m.tags = row_tags
        try:
            return mod(x)
        finally:
            for m in mods:
                m.tags = None

    def _forward_flora(self, x: torch.Tensor, row_tags: torch.Tensor | None) -> torch.Tensor:
        """The FeatureListNet walk, stopping at the tapped stage, with adapter stages run under their tags.

        Checkpointing mirrors timm's FeatureListNet (stem not checkpointed, every later stage checkpointed as a
        whole) but uses our own non-reentrant call per stage, never timm's, so the adapter tags travel into the
        recomputation. The stage after the tap (unused by the readout) is skipped instead of run-and-discarded."""
        if row_tags is None:
            raise RuntimeError("factor-LoRA CNN encoder needs row_tags")
        ckpt = self._grad_ckpt and self.training and torch.is_grad_enabled()
        tap = self._tap_name()
        for i, (name, mod) in enumerate(self.net.items()):
            mods = self._flora_stages.get(name)
            if mods:
                if ckpt:
                    x = torch.utils.checkpoint.checkpoint(self._run_flora_stage, mod, mods, x, row_tags,
                                                          use_reentrant=False)
                else:
                    x = self._run_flora_stage(mod, mods, x, row_tags)
            elif ckpt and i > 0:
                x = torch.utils.checkpoint.checkpoint(mod, x, use_reentrant=False)
            else:
                x = mod(x)
            if name == tap:
                return x
        raise RuntimeError(f"tapped stage {tap} not reached")

    def forward_tokens(self, x: torch.Tensor, row_tags: torch.Tensor | None = None) -> torch.Tensor:
        if self._flora_stages:
            f = self._forward_flora(x, row_tags)                     # (N, C, H, W)
        else:
            f = self.net(x)[self.stage]                              # (N, C, H, W)
        if self.grid is None:
            if f.shape[-1] != f.shape[-2]:
                raise ValueError(f"non-square CNN feature map {tuple(f.shape[-2:])}")
            self.grid = int(f.shape[-1])
        return f.flatten(2).transpose(1, 2)                          # (N, H*W, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(x).mean(1)

    def set_grad_checkpointing(self, on: bool = True) -> None:
        """--grad-ckpt for a CNN: timm's feature wrapper checkpoints its own stages (CoAtNet-2 at 384 px needs it)."""
        if not hasattr(self.net, "set_grad_checkpointing"):
            raise ValueError(f"{type(self.net).__name__} does not support gradient checkpointing")
        self.net.set_grad_checkpointing(on)
        self._grad_ckpt = bool(on)               # read by the factor-LoRA path, which checkpoints stages itself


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
        a, f = self.logits(f)
        a = a.softmax(dim=1)
        return (a.unsqueeze(-1) * f).sum(1), a

    def logits(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-softmax attention logits (N, K) and the position-augmented ``f`` they were computed from.
        Split out so the query arm's reweight join can bias them per label (`_cls_reweight`)."""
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
        return a.squeeze(-1), f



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
                 flat_pool: bool = False, series_moments: bool = False,
                 spatial_pool: str = "", multi_cls: bool = False,
                 dpt: bool = False, dpt_taps: tuple[int, ...] = DEFAULT_TAPS,
                 dpt_width: int = 128, dpt_levels: tuple[int, ...] = DEFAULT_LEVELS,
                 dpt_pool: str = "attn", dpt_join: str = "add",
                 dpt_gate_init: float = 0.0, dpt_axial: int = 0, dpt_film: bool = False,
                 dpt_recon: bool = False, dpt_mask_ratio: float = 0.4,
                 dpt_mask_mode: str = "token", dpt_label_q: bool = False,
                 dpt_axial_gate_init: float = 0.0, dpt_zero_tap: int = -1,
                 window_mil: bool = False, window_head: str = "linear",
                 window_topk: int = 32, window_zsmooth: str = "", window_depth: str = "",
                 series_pool: str = "max",
                 dpt_corr: bool = False, dpt_consist: bool = False,
                 cls_off: bool = False, backbone2: str = "", fusion: str = "",
                 fusion_aux: float = 0.0, fusion_drop: float = 0.0,
                 xview_tokens: bool = False, xv_kiang: bool = False, xv_jerboa: bool = False,
                 xv_hellbender: bool = False, xv_res_init: float = 0.1, xv_rope_min_mm: float = 16.0,
                 xv_rope_max_mm: float = 256.0, xv_hb_anchors: int = 256, xv_hb_topk: int = 8,
                 xv_seed: int = 2026, xv_lq: str = "", xv_lq_join: str = "add", xv_lq_d: int = 256,
                 xv_lq_heads: int = 4, xv_lq_sigma_focal_mm: float = 15.0,
                 xv_lq_sigma_diffuse_mm: float = 40.0, xv_lq_anchor_init: str = "anatomical",
                 xv_lq_anchor_spread_mm: float = 35.0, xv_lq2: str = "",
                 series_tags: bool = False, encoder_img: int = 0,
                 vit_adapter: dict | None = None, slice_stem: int = 0) -> None:
        super().__init__()
        # Encoder input resolution, when it differs from the cache's ``img`` (docs/analysis_d4_blend.md, DINOv3 arms):
        # the cached 336 px triplets are bilinearly resized to ``encoder_img`` right before the encoder. Its purpose is
        # TOKEN PITCH: a patch-16 encoder at 384 px yields the same 24x24 grid as DINOv2's patch-14 at 336 px, each
        # token covering the same tissue, so the per-token geometry (xview: 576 tokens per image) holds unchanged.
        # 0 (default) = no resize, every existing model byte-identical.
        self._enc_img = int(encoder_img) if encoder_img and int(encoder_img) != int(img) else 0
        # Every-series mode (NEXT_STEPS_series_adapters.md §4.5, arms reedbuck / tapeti): the S axis is a list of a
        # study's series instead of six fixed slots, and series identity is plane_emb + contrast_emb from per-series
        # tags (B, S, 2) passed to forward(). False (default) keeps the six-slot model byte-identical.
        self.series_tags = bool(series_tags)
        if self.series_tags:
            bad = [n_ for n_, on in (("window_mil", window_mil), ("label_q", label_q > 0), ("slot_attn", slot_attn > 0),
                                     ("series_moments", series_moments), ("flat_pool", flat_pool),
                                     ("backbone2/fusion", bool(backbone2) or bool(fusion)), ("dpt", dpt),
                                     ("spatial_pool", bool(spatial_pool)), ("multi_cls", multi_cls),
                                     ("xv_kiang/jerboa/hellbender", xv_kiang or xv_jerboa or xv_hellbender),
                                     ("xv_lq_join reweight", bool(xv_lq) and xv_lq_join == "reweight"),
                                     ("xv_lq2", bool(xv_lq2)), ("xv_lq series row", xv_lq == "series")) if on]
            if bad:
                raise ValueError(f"series_tags (every-series mode) is wired for the plain CLS readout + anchored "
                                 f"queries only; not with {bad}")
        # RADIO conditions its own input; TIPSv2 takes [0, 1]. Neither gets ImageNet normalisation.
        self._radio = backbone.startswith("radio:")
        self._skip_norm = backbone.startswith(("radio:", "tips:"))
        self.encoder = _make_encoder(backbone, pretrained, self._enc_img or img)
        self.feat_dim = self.encoder.num_features
        # Optional SECOND encoder, window-MIL only: its patch tokens are fused with encoder 1's
        # per window (`_fuse_windows`). Absent by default, so every existing model is unchanged.
        self.encoder2, self.feat_dim2 = None, 0
        if backbone2:
            if backbone2.startswith("radio:"):
                raise ValueError("backbone2 needs the tapped ViT path; RADIO is not supported")
            self.encoder2 = _make_encoder(backbone2, pretrained, img)
            self.feat_dim2 = int(self.encoder2.num_features)
        self._skip_norm2 = backbone2.startswith("tips:")
        self.n_slot, self.n_target = n_slot, n_target

        # ------------------------------------------------------------------ dense branch ---
        # The baseline keeps ONLY the final-layer CLS token: `self.encoder(x)` is timm's
        # forward_head with global_pool='token', so all 576 patch tokens are discarded. Three
        # families of arm consume what it throws away, in ascending cost:
        #
        #   spatial_pool  A0  pool the FINAL layer's patch tokens          -- no decoder
        #   multi_cls     A1  concat the CLS token of each tap             -- no decoder
        #   dpt           M1  Reassemble+Fusion over the taps, then pool   -- decoder
        #
        # A0 and A1 are the single-ingredient controls for the DPT hypothesis: DPT claims that
        # spatial detail AND intermediate depth both help, together. If either alone captures
        # the gain, the decoder is not justified, and running it first is what makes a DPT win
        # attributable rather than ambiguous.
        self.dpt_join = dpt_join
        self.cls_off = bool(cls_off)
        self.dpt_taps = tuple(dpt_taps)
        self.dpt_mask_ratio = float(dpt_mask_ratio)
        self._tap_set = set(self.dpt_taps) if (dpt or multi_cls) else set()
        # Window-MIL REPLACES the CLS path entirely, so it needs the final layer's patch
        # tokens exactly as `spatial_pool` does.
        self.window_mil = bool(window_mil)
        self.window_topk = int(window_topk)
        # Series aggregation. "max" is the production readout and the default, so an existing
        # checkpoint loads and scores identically. "lse" adds ONE learned scalar (the log
        # temperature) initialised NEAR the max end so the arm starts close to production
        # behaviour and has to choose to move away. Not EXACTLY at it: the normalised
        # log-sum-exp carries a residual of tau*log(n_present), ~0.036 in probability space
        # at tau=0.02, which vanishes as tau -> 0 and is the price of also reducing
        # exactly to the MEAN as tau grows.
        self.series_pool = str(series_pool)
        self.series_tau = None
        if self.series_pool == "lse":
            self.series_tau = nn.Parameter(torch.full((), math.log(0.02)))

        self.window_zsmooth = str(window_zsmooth or "")
        self.window_depth = str(window_depth or "")
        if self.window_depth not in ("", "none", "gru"):
            raise ValueError(f"window_depth {window_depth!r} not in ('', 'gru')")
        self.fusion = str(fusion or "")
        self.fusion_aux, self.fusion_drop = float(fusion_aux), float(fusion_drop)
        if self.fusion not in FUSION_MODES:
            raise ValueError(f"fusion {fusion!r} not in {FUSION_MODES}")
        if bool(self.fusion) != (self.encoder2 is not None):
            raise ValueError("backbone2 and fusion must be given together")
        if self.fusion and (not self.window_mil or self.window_depth not in ("", "none")):
            raise ValueError("fusion is wired for the flat window-MIL readout only")
        if self.fusion in ("cat", "film") and (self.fusion_aux > 0 or self.fusion_drop > 0):
            raise ValueError(f"fusion={self.fusion} has no symmetric branches: aux/drop undefined")
        self._need_patch = bool(spatial_pool) or self.window_mil
        # xview arms (src/dualstage/xview.py) read the final-layer patch tokens (post final LayerNorm, the same tap
        # the window head and the token-pair dump use) and/or insert a module before the last block, so they need
        # the hand-rolled block loop. All default False: an existing model's path is unchanged.
        self._xv_any = bool(xview_tokens or xv_kiang or xv_jerboa or xv_hellbender or xv_lq or xv_lq2)
        if self._xv_any:
            self._need_patch = True
        self._cnn = isinstance(self.encoder, CnnPatchEncoder)
        if self._cnn:
            # A CNN has no blocks, no prefix tokens and no intermediate-CLS taps, so the ViT-only requirements
            # below do not apply. It supports exactly the patch-token readouts (window-MIL, the query arms);
            # anything that needs per-block taps or a CLS token is refused here rather than failing obscurely.
            bad = [n for n, on in (("--dpt", dpt), ("--multi-cls", multi_cls), ("--spatial-pool", bool(spatial_pool)),
                                   ("--backbone2/--fusion", bool(backbone2)), ("--cls-off", bool(cls_off))) if on]
            if bad:
                raise ValueError(f"cnn: encoders are wired for the patch-token readouts only; not with {bad}")
            self._n_prefix = 0
            self._grid = None                 # discovered on the first forward (feature-map size)
        self._tapped = bool(self._tap_set) or self._need_patch
        if self._tapped and not self._cnn:
            if self._radio:
                raise ValueError("the tapped encoder path needs a timm ViT; RADIO wraps its "
                                 "blocks one level down and returns (summary, spatial)")
            for a in ("patch_embed", "_pos_embed", "patch_drop", "norm_pre", "blocks", "norm"):
                if not hasattr(self.encoder, a):
                    raise ValueError(f"encoder has no .{a}; the tapped path needs a timm ViT")
            n_blk = len(self.encoder.blocks)
            bad = [t for t in self._tap_set if not 1 <= t <= n_blk]
            if bad:
                raise ValueError(f"taps {bad} outside 1..{n_blk} for this encoder")
            self._n_prefix = int(self.encoder.num_prefix_tokens)
            if getattr(self.encoder, "rope_mixed", False):
                raise ValueError("depth-dependent ('mixed') rope is not wired into the tapped block loop")
            gh, gw = self.encoder.patch_embed.grid_size
            if gh != gw:
                raise ValueError(f"non-square token grid {(gh, gw)} is not supported")
            self._grid = int(gh)
            if self.encoder2 is not None:
                for a in ("patch_embed", "_pos_embed", "patch_drop", "norm_pre", "blocks", "norm"):
                    if not hasattr(self.encoder2, a):
                        raise ValueError(f"encoder2 has no .{a}; the tapped path needs a ViT")
                if tuple(self.encoder2.patch_embed.grid_size) != (gh, gw):
                    raise ValueError(f"encoder grids differ: {(gh, gw)} vs "
                                     f"{tuple(self.encoder2.patch_embed.grid_size)}; windows would not align")
                self._n_prefix2 = int(self.encoder2.num_prefix_tokens)

        # Branch WIDTHS are resolved here (no RNG consumed) because `pool`, `proj` and the
        # scatter buffer are sized from them; the branch MODULES are constructed at the very end
        # of __init__ instead. That ordering matters: building them here would advance the RNG
        # before the baseline modules are initialised, so a DPT arm and the baseline would get
        # different weights from the same seed and the paired fold-0 screen would be comparing
        # two initialisations as well as two architectures.
        self._dpt_cfg = dict(
            dpt=bool(dpt), taps=self.dpt_taps, width=int(dpt_width),
            levels=tuple(dpt_levels), pool=dpt_pool, axial=int(dpt_axial),
            film=bool(dpt_film), recon=bool(dpt_recon), corr=bool(dpt_corr),
            spatial_pool=spatial_pool, multi_cls=bool(multi_cls),
            label_q=bool(dpt_label_q))
        if dpt_mask_mode not in ("token", "slice"):
            raise ValueError(f"dpt_mask_mode must be token|slice, got {dpt_mask_mode!r}")
        if dpt_recon and dpt_mask_mode == "slice" and dpt_axial_gate_init == 0.0:
            # Explicit rather than silent: recorded in the run config so provenance shows the
            # override, instead of the arm quietly training a term with no gradient path.
            dpt_axial_gate_init = 1.0
        self.dpt_axial_gate_init = float(dpt_axial_gate_init)
        if dpt_recon and dpt_mask_mode == "slice" and dpt_axial <= 0:
            # Slice masking blanks EVERY position of a triplet, so its features cannot be
            # reconstructed from that triplet -- the information has to come from its
            # neighbours along z. DPTNeck is per-image, so without axial fusion there is no
            # path for it to arrive and the term is unlearnable by construction.
            raise ValueError("dpt_mask_mode='slice' needs --dpt-axial > 0: a fully masked "
                             "triplet can only be reconstructed through the slice axis")
        self.dpt_mask_mode = dpt_mask_mode
        if dpt:
            branch_dim = int(dpt_width)
        elif spatial_pool:
            branch_dim = self.feat_dim
        else:
            branch_dim = 0
        if branch_dim and dpt_join not in ("add", "concat"):
            raise ValueError(f"dpt_join must be add|concat, got {dpt_join!r}")
        self.branch_dim = branch_dim
        self.dpt_gate_init = float(dpt_gate_init)
        self.dpt_consist = bool(dpt_consist)
        # Width the triplet pool, the scatter buffer and `proj` all operate at.
        self.f_dim = self.feat_dim + (branch_dim if dpt_join == "concat" else 0) \
            + (self.feat_dim2 if self.fusion == "cat" else 0)
        self.dpt = self.spatial_pool = self.branch_proj = self.dpt_gate = None
        self.axial = self.film = self.recon = self.corr = None
        self.mask_token = self.mcls_proj = self.mcls_gate = None
        self.label_pool = self.label_pool_w = self.label_pool_b = None
        self.label_pool_gate = None

        # `flat_pool` replaces the gated attention with a parameter-free mean over triplets.
        # This is a FALSIFIER, not an improvement: our own attention inspection found the two
        # most concentrated slots are the LEAST study-specific (a fixed "take the last triplet"
        # habit), and multiple top RSNA solutions reduce slices to study level with plain
        # max/mean — Abdominal Trauma 1st place uses plain max, and 14th place measured flat
        # pooling BEATING a bi-LSTM. If mean pooling matches the gated attention here, the
        # attention is decorative and every arm built on top of it was building on sand.
        self.flat_pool = flat_pool
        self.pool = TripletAttentionPool(self.f_dim, k_max=pos_k)
        self.proj = nn.Sequential(nn.LayerNorm(self.f_dim),
                                  nn.Linear(self.f_dim, d_model), nn.GELU())
        if self.series_tags:
            # Same init scale and the same place in the construction order as slot_emb (it is what it replaces).
            from .series_tags import N_CONTRAST, N_PLANE
            self.slot_emb = None
            self.plane_emb = nn.Parameter(torch.randn(N_PLANE, d_model) * 0.02)
            self.contrast_emb = nn.Parameter(torch.randn(N_CONTRAST, d_model) * 0.02)
        else:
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
        # `dunnart` (NEXT_STEPS_subset_latent.md, HeMIS, Havaei et al. MICCAI 2016): pool the per-series tokens by
        # their MEAN *and* their spread across the present series. The spread says how many series are present and
        # how much they agree -- exactly what a masked mean discards. Zero-initialised, so at step 0 the output is
        # the mean-pool model's to the last bit and the variance channel has to earn its contribution.
        self.head_std = None
        if series_moments:
            self.head_std = nn.Linear(d_model, n_target)
            nn.init.zeros_(self.head_std.weight); nn.init.zeros_(self.head_std.bias)

        # TRAINING-ONLY branch. Projects the study vector into the report-embedding space so an
        # auxiliary cosine loss can pull the two together. `Report` is a train-time-only field,
        # so this layer must never be needed at inference — it is dropped from the shipped
        # checkpoint by `scripts/package_v2_weights.py`, and `forward()` never calls it.
        # Its purpose is to widen supervision from 12 bits per study to ~1000 dimensions
        # describing grade, location, severity and findings outside our 12 labels.
        self.text_dim = text_dim
        self.text_proj = nn.Linear(d_model, text_dim) if text_dim else None

        if self.window_mil:
            # Reuses proj / slot_emb / meta_mlp (they simply act one step earlier, per window)
            # and adds only the per-window scorer. `head` stays constructed but unused, so an
            # existing checkpoint still loads cleanly.
            self.win_head = WindowHead(d_model, n_target, n_slot, kind=window_head)
            # 3D hooks. Both default OFF so every existing window-MIL checkpoint still loads
            # and forwards identically; `DepthGRU` is zero-initialised so even when ON the
            # model starts as the flat window-MIL it came from.
            self.depth = DepthGRU(d_model) if self.window_depth == "gru" else None
        self._build_dense_branch()
        # Two-encoder window fusion, built after everything else. `cat` reuses `proj` (widened
        # above); the other modes give encoder 2 its own LayerNorm + projection, because the two
        # encoders' token scales differ several-fold (patch norm ~45 DINOv2-B vs ~14 TIPSv2-B).
        self.fusion_ablate: str | None = None          # eval-time: "b1" / "b2" removes a stream
        self.fuse_proj2 = self.fuse_gate = self.fuse_film = None
        if self.fusion in ("sum", "gate", "film"):
            self.fuse_proj2 = nn.Sequential(nn.LayerNorm(self.feat_dim2),
                                            nn.Linear(self.feat_dim2, d_model), nn.GELU())
        if self.fusion == "gate":
            # Zero-initialised output: g = sigmoid(0) = 0.5 exactly at step 0.
            self.fuse_gate = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(),
                                           nn.Linear(d_model, d_model))
            nn.init.zeros_(self.fuse_gate[2].weight); nn.init.zeros_(self.fuse_gate[2].bias)
        elif self.fusion == "film":
            # Zero-initialised: the model starts as encoder 1 alone and encoder 2 must earn
            # its modulation.
            self.fuse_film = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.fuse_film.weight); nn.init.zeros_(self.fuse_film.bias)
        self.register_buffer("_g_sum", torch.zeros(n_slot, dtype=torch.float64), persistent=False)
        self.register_buffer("_g_n", torch.zeros(n_slot, dtype=torch.float64), persistent=False)
        if dpt_zero_tap >= 0:
            self.zero_tap(dpt_zero_tap)
        self.dpt_zero_tap = int(dpt_zero_tap)

        self.register_buffer("px_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("px_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # ------------------------------------------------------------- xview in-network arms (default OFF) ---
        # Built LAST and through `xview.build_fresh` (own seed, global CPU generator restored afterwards), so the
        # base modules' initialisation and every later draw match the flags-off model built from the same seed.
        # When every xv flag is off, nothing is constructed and no state-dict key is added.
        self.xv_block = self.xv_pos = self.xv_hb = self.xv_lq = self.xv_lq2 = None
        self._xv_insert_at = -1           # block index the kiang / jerboa module runs before (the last block)
        self._flora_by_block: dict = {}   # grouped series adapters (apply_factor_lora_adapters); empty = off
        self._xv_pre_block = -1           # trainer sets it to the first trainable block when an anchor term needs it
        self._xv_pre = None
        if int(xv_kiang) + int(xv_jerboa) + int(xv_hellbender) + int(bool(xv_lq)) > 1:
            raise ValueError("kiang, jerboa, hellbender and the query arm are separate arms; enable one")
        if xv_kiang or xv_jerboa or xv_hellbender or xv_lq:
            from . import xview
            if self.fusion or self._dpt_cfg["dpt"] or spatial_pool or multi_cls or self.window_depth not in ("", "none"):
                raise ValueError("xview in-network arms are wired for the plain -cls / -wmil bases only")
            # kiang / jerboa insert before the last ViT block; the query arm only reads final patch tokens, so a cnn:
            # encoder (no block list) is valid for it (dama) and refused for the block-inserting arms.
            if not hasattr(self.encoder, "blocks") and (xv_kiang or xv_jerboa or xv_hellbender):
                raise ValueError("kiang / jerboa / hellbender insert into a ViT block list; this encoder has none")
            last = len(self.encoder.blocks) - 1 if hasattr(self.encoder, "blocks") else -1
            if xv_kiang:
                self._xv_insert_at = last
                self.xv_block = xview.build_fresh(xv_seed + 1, lambda: xview.CrossSeriesBlock(
                    self.encoder.blocks[last], xv_res_init, xv_rope_min_mm, xv_rope_max_mm))
            elif xv_jerboa:
                self._xv_insert_at = last
                self.xv_pos = xview.build_fresh(xv_seed + 2, lambda: xview.PosMLP(self.feat_dim, xv_res_init))
            elif xv_hellbender:
                self.xv_hb = xview.build_fresh(xv_seed + 3, lambda: xview.Hellbender(
                    self.feat_dim, "wmil" if self.window_mil else "cls", n_anchor=xv_hb_anchors,
                    n_target=n_target, topk=xv_hb_topk))
            else:
                # Learned anatomical query tokens (src/dualstage/queries.py, NEXT_STEPS_queries.md). Reads the same
                # final-layer patch tokens as the window head; joins the base readout per `xv_lq_join`.
                from . import queries
                if self.label_q is not None or self.slot_attn is not None or self.flat_pool:
                    raise ValueError("the query arm is wired for the plain -cls / -wmil readouts "
                                     "(no label_q / slot_attn / flat_pool)")
                self.xv_lq = xview.build_fresh(xv_seed + 4, lambda: queries.LabelQueries(
                    self.feat_dim, n_slot, n_target, xv_lq, xv_lq_join, "wmil" if self.window_mil else "cls",
                    d=xv_lq_d, heads=xv_lq_heads, sigma_focal_mm=xv_lq_sigma_focal_mm,
                    sigma_diffuse_mm=xv_lq_sigma_diffuse_mm, anchor_init=xv_lq_anchor_init,
                    anchor_spread_mm=xv_lq_anchor_spread_mm, series_tags=self.series_tags))
                if xv_lq2:
                    # A SECOND, additive query head on the same tokens (kouprey phase 2b, "bharal + routing"): the
                    # anchored row stays as trained, the ROI-grid row adds its logits on top (alpha fixed 1, zero-init
                    # last layer, so step 0 == the first row's model exactly).
                    if xv_lq2 != "roigrid" or xv_lq not in queries.GEOMETRY_ROWS:
                        raise ValueError(f"xv_lq2 supports 'roigrid' on top of a geometry row, got lq={xv_lq!r} lq2={xv_lq2!r}")
                    self.xv_lq2 = xview.build_fresh(xv_seed + 5, lambda: queries.LabelQueries(
                        self.feat_dim, n_slot, n_target, "roigrid", "add", "wmil" if self.window_mil else "cls",
                        d=xv_lq_d, heads=xv_lq_heads))
        if xv_lq2 and self.xv_lq2 is None:
            raise ValueError("xv_lq2 needs xv_lq (a geometry query row) as the first query head")

        # ------------------------------------------------------------- ViT-Adapter (src/dualstage/vit_adapter.py) ---
        # Conv spatial prior + injector/extractor interactions inside the hand-rolled block loop. Built LAST through
        # build_fresh (own seed, global generator restored), so the base modules' init and every later draw match the
        # flags-off model. None (default): nothing constructed, no state-dict key, `_encode` unchanged.
        self.vit_adapter = None
        self.vit_adapter_cfg: dict | None = None
        if vit_adapter is not None:
            from . import vit_adapter as va_mod
            from .xview import build_fresh
            bad = [n_ for n_, on in (("cnn: encoder", self._cnn), ("radio:", self._radio),
                                     ("backbone2/fusion", self.encoder2 is not None),
                                     ("kiang/jerboa (insert into the block loop)", self._xv_insert_at >= 0)) if on]
            if bad:
                raise ValueError(f"vit_adapter is wired for a single timm ViT on the tapped path; not with {bad}")
            if not self._tapped:
                raise ValueError("vit_adapter needs the tapped encoder path (a patch-token readout: query arm, "
                                 "window-MIL, spatial pool, dpt)")
            cfg = va_mod.normalise_cfg(vit_adapter, len(self.encoder.blocks))
            self.vit_adapter = build_fresh(cfg["seed"], lambda: va_mod.ViTAdapter(
                self.feat_dim, self._grid, len(self.encoder.blocks), cfg))
            self.vit_adapter_cfg = cfg

        # ------------------------------------------------------------- learned slice combiner (--slice-stem N) ---
        # Deterministic identity-triplet init (no RNG draw), built last: 0 (default) constructs nothing, adds no
        # state-dict key, and `in_slices` stays 3, so every existing model and data path is unchanged.
        self.slice_stem = SliceCombiner(int(slice_stem)) if slice_stem else None
        self.in_slices = int(slice_stem) if slice_stem else 3

    def zero_tap(self, i: int) -> None:
        """Make pyramid level ``i`` a constant-zero map: the level stays in the graph but
        carries no information.

        USE POST-HOC, on an already-trained checkpoint. Zeroing a tap and RETRAINING answers the
        wrong question -- the decoder simply reroutes through the remaining taps, which hides the
        tap's contribution rather than measuring it. Zeroing after training measures what the
        trained model actually relies on. (Order matters: `load_state_dict` would overwrite this,
        so call it AFTER loading.)
        """
        if self.dpt is None:
            raise ValueError("zero_tap requires the DPT neck (--dpt 1)")
        if not 0 <= i < len(self.dpt.reassemble):
            raise ValueError(f"tap index {i} outside 0..{len(self.dpt.reassemble) - 1}")
        rz = self.dpt.reassemble[i].proj
        with torch.no_grad():
            rz.weight.zero_()
            if rz.bias is not None:
                rz.bias.zero_()
        for prm in rz.parameters():
            prm.requires_grad = False

    @property
    def has_dense_aux(self) -> bool:
        """True when forward() produces auxiliary loss terms in its aux dict."""
        return self.recon is not None or self.corr is not None or self.dpt_consist

    def _build_dense_branch(self) -> None:
        """Construct the dense-branch modules LAST, so gate == 0 is bitwise the baseline.

        Every gate here is initialised to `dpt_gate_init` (0.0 by default), which makes the arm
        start from the existing solution rather than from scratch and turns the gate into the
        weight sweep `nn-forensics` asks for. It is also the readout for the specific failure
        this architecture invites: the branch being ignored while the pre-trained CLS path
        carries the fit, i.e. the gate collapsing to ~0 and the decoder never earning anything.
        """
        c = self._dpt_cfg
        if c["dpt"]:
            self.dpt = DPTNeck(self.feat_dim, self._grid, width=c["width"],
                               levels=c["levels"])
            self.spatial_pool = SpatialPool(c["width"], mode=c["pool"])
            if c["axial"] > 0:
                self.axial = AxialKFusion(c["width"], heads=c["axial"],
                                          gate_init=self.dpt_axial_gate_init)
            if c["film"]:
                self.film = DepthFiLM(c["width"])
            if c["recon"]:
                self.recon = MaskedTokenRecon(c["width"], self.feat_dim, self._grid)
                self.mask_token = nn.Parameter(torch.zeros(self.feat_dim))
            if c["corr"]:
                self.corr = CorrespondenceHead(c["width"])
            if c["label_q"]:
                self.label_pool = SpatialLabelPool(c["width"], self.n_target)
                self.label_pool_w = nn.Parameter(
                    torch.randn(self.n_target, c["width"]) * (c["width"] ** -0.5))
                self.label_pool_b = nn.Parameter(torch.zeros(self.n_target))
                self.label_pool_gate = nn.Parameter(torch.full((1,), self.dpt_gate_init))
        elif c["spatial_pool"]:
            self.spatial_pool = SpatialPool(self.feat_dim, mode=c["spatial_pool"])
        if self.branch_dim:
            # At gate == 0, `add` reproduces the baseline to ONE float32 ULP (measured
            # 1.19e-07 on the logits). It is not bit-exact, and the reason is not parameters:
            # all 189 shared tensors are identical and the pool returns bit-identical results
            # for a shared input. The baseline hands the triplet pool a NON-CONTIGUOUS view
            # (stride (149760, 49920, 1) -- a slice of the 577-token sequence), whereas the
            # branch addition yields a contiguous tensor, and nn.Linear picks a different BLAS
            # reduction order for each. 1 ULP cannot reorder a ranking, so it is left alone
            # rather than "fixed" by making the baseline contiguous and changing the numerics
            # of an already-shipped model. `concat` diverges further, since proj's fan-in
            # changes its initialisation.
            self.branch_proj = nn.Linear(self.branch_dim, self.feat_dim) \
                if self.dpt_join == "add" else nn.Identity()
            self.dpt_gate = nn.Parameter(torch.full((1,), self.dpt_gate_init))
        if c["multi_cls"]:
            self.mcls_proj = nn.Linear(len(c["taps"]) * self.feat_dim, self.feat_dim)
            self.mcls_gate = nn.Parameter(torch.full((1,), self.dpt_gate_init))

    def _encode(self, x: torch.Tensor, xgeo: dict | None = None, row_tags: torch.Tensor | None = None):
        """One forward pass. -> (cls (M,d), patch tokens (M,P,d) | None, tap sequences | None).

        The hand-rolled block loop is bit-exact against `self.encoder(x)` for the CLS output
        (verified with torch.allclose at atol 1e-5 on this backbone), which is the whole point:
        taps cost ONE forward pass, not two, and the baseline path is not perturbed. Tap
        sequences are returned RAW, prefix tokens included, because A1 wants each tap's CLS
        while the DPT neck wants each tap's patch tokens.

        xview: ``xgeo`` carries per-token geometry for kiang / jerboa, which run on the patch tokens just before
        block `_xv_insert_at`. When `_xv_pre_block` >= 0 the (detached) input to that block is kept in `_xv_pre`
        for the frozen-tail anchor. Both indices are -1 unless an xview arm is on.
        """
        if self._cnn:
            # No-grad (eval / inference): encode in fixed image chunks, resizing per chunk. CoAtNet-2 @384 (dama) in fp32
            # does not fit 4 studies x 36 triplets at once next to its optimizer + EMA; images are encoded independently
            # and BatchNorm is in eval mode, so chunking changes memory only. Training keeps the single call.
            if self._flora_by_block:
                # grouped series adapters: per-row (plane, contrast) tags travel with their image rows
                if row_tags is None:
                    raise RuntimeError("factor-LoRA model needs row_tags in _encode")
                if not torch.is_grad_enabled() and x.shape[0] > self.CNN_EVAL_CHUNK:
                    patch = torch.cat([self.encoder.forward_tokens(self._resize_in(c), tg_c) for c, tg_c in
                                       zip(x.split(self.CNN_EVAL_CHUNK), row_tags.split(self.CNN_EVAL_CHUNK))])
                else:
                    patch = self.encoder.forward_tokens(self._resize_in(x), row_tags)
            elif not torch.is_grad_enabled() and x.shape[0] > self.CNN_EVAL_CHUNK:
                patch = torch.cat([self.encoder.forward_tokens(self._resize_in(c))
                                   for c in x.split(self.CNN_EVAL_CHUNK)])
            else:
                patch = self.encoder.forward_tokens(self._resize_in(x))   # (M, P, d); no CLS, no taps
            self._grid = self.encoder.grid
            return patch.mean(1), patch, None
        x = self._resize_in(x)
        if not self._tapped:
            return self.encoder(x), None, None
        if self.vit_adapter is not None and not torch.is_grad_enabled() and x.shape[0] > self.VIT_ADAPTER_EVAL_CHUNK:
            # No-grad: encode in image chunks (images are independent: LayerNorm / GroupNorm are per sample), so eval
            # memory is bounded whatever the batch (the indri k16 Kaggle OOM, EXPERIMENTS.md 2026-10-12 08:30).
            # Only on the adapter path, so every existing model's numerics are untouched.
            cs = self.VIT_ADAPTER_EVAL_CHUNK
            tgs = row_tags.split(cs) if row_tags is not None else [None] * len(x.split(cs))
            parts = [self._encode_vit(xc, xgeo, tc) for xc, tc in zip(x.split(cs), tgs)]
            cls = torch.cat([p_[0] for p_ in parts])
            patch = torch.cat([p_[1] for p_ in parts]) if parts[0][1] is not None else None
            taps = [torch.cat([p_[2][j] for p_ in parts]) for j in range(len(parts[0][2]))]
            return cls, patch, taps
        return self._encode_vit(x, xgeo, row_tags)

    VIT_ADAPTER_EVAL_CHUNK = 64

    def _encode_vit(self, x: torch.Tensor, xgeo: dict | None, row_tags: torch.Tensor | None):
        """The tapped ViT block loop of `_encode` (input already resized). ViT-Adapter hooks run only when built."""
        enc = self.encoder
        va = self.vit_adapter
        ckpt = getattr(self, "_grad_ckpt", False) and self.training and torch.is_grad_enabled()
        c = None
        if va is not None:
            c = (torch.utils.checkpoint.checkpoint(va.spm, x, use_reentrant=False) if ckpt else va.spm(x))
        pe = enc._pos_embed(enc.patch_embed(x))
        if isinstance(pe, tuple):
            # timm Eva (DINOv3): _pos_embed returns (tokens, rotary embedding) and applies patch_drop itself; every
            # block then takes rope=. Mirrors Eva.forward_features (non-mixed rope only, checked at build).
            t, rope = pe
            t = enc.norm_pre(t)
        else:
            t, rope = enc.norm_pre(enc.patch_drop(pe)), None
        taps: list[torch.Tensor] = []
        for i, blk in enumerate(enc.blocks):
            if i == self._xv_pre_block:
                self._xv_pre = t.detach()
            if i == self._xv_insert_at:
                t = self._xv_mix(t, xgeo)
            if va is not None and i in va.inject_at:
                t = self._va_inject(va.injectors[va.inject_at[i]], t, c, ckpt)
            fl = self._flora_by_block.get(i) if self._flora_by_block else None
            if fl:
                # grouped series adapters: tags are SET INSIDE the (checkpointed) call, so recomputation sees them
                if row_tags is None:
                    raise RuntimeError("factor-LoRA model needs row_tags in _encode")
                if getattr(self, "_grad_ckpt", False) and self.training and torch.is_grad_enabled():
                    t = torch.utils.checkpoint.checkpoint(self._run_flora_block, blk, fl, t, row_tags, rope,
                                                          use_reentrant=False)
                else:
                    t = self._run_flora_block(blk, fl, t, row_tags, rope)
            elif getattr(self, "_grad_ckpt", False) and self.training and torch.is_grad_enabled():
                t = torch.utils.checkpoint.checkpoint(self._run_block, blk, t, rope, use_reentrant=False)
            else:
                t = self._run_block(blk, t, rope)
            if va is not None and i in va.extract_after:
                ex = va.extractors[va.extract_after[i]]
                pt = t[:, self._n_prefix:]
                c = (torch.utils.checkpoint.checkpoint(ex, c, pt, use_reentrant=False) if ckpt else ex(c, pt))
            if (i + 1) in self._tap_set:
                taps.append(t)                       # ascending depth, by construction
        t = enc.norm(t)
        patch = t[:, self._n_prefix:] if self._need_patch else None
        return t[:, 0], patch, taps

    def _va_inject(self, inj: nn.Module, t: torch.Tensor, c: torch.Tensor, ckpt: bool) -> torch.Tensor:
        """ViT-Adapter injector on the patch tokens; prefix tokens (CLS, registers) untouched."""
        pfx = self._n_prefix
        pt = t[:, pfx:]
        new = torch.utils.checkpoint.checkpoint(inj, pt, c, use_reentrant=False) if ckpt else inj(pt, c)
        return torch.cat([t[:, :pfx], new.to(t.dtype)], dim=1)

    CNN_EVAL_CHUNK = 24

    def _resize_in(self, x: torch.Tensor) -> torch.Tensor:
        if not self._enc_img:
            return x
        return torch.nn.functional.interpolate(x, size=(self._enc_img, self._enc_img), mode="bilinear",
                                               align_corners=False)

    @staticmethod
    def _run_block(blk: nn.Module, t: torch.Tensor, rope: torch.Tensor | None) -> torch.Tensor:
        return blk(t) if rope is None else blk(t, rope=rope)

    @staticmethod
    def _run_flora_block(blk: nn.Module, mods: list, t: torch.Tensor, row_tags: torch.Tensor,
                         rope: torch.Tensor | None = None) -> torch.Tensor:
        for m in mods:
            m.tags = row_tags
        try:
            return StudyNetV2._run_block(blk, t, rope)
        finally:
            for m in mods:
                m.tags = None

    def _xv_mix(self, t: torch.Tensor, xgeo: dict | None) -> torch.Tensor:
        """kiang / bettong (CrossSeriesBlock) or jerboa (PosMLP) on the patch tokens; prefix tokens untouched."""
        if xgeo is None:
            raise RuntimeError("this xview model needs per-token geometry: pass xgeo= to forward()")
        pfx = self._n_prefix
        patch = t[:, pfx:]
        if self.xv_block is not None:
            new = self.xv_block(patch, xgeo["xyz"], xgeo["ok"], xgeo["nbr"])
        else:
            new = self.xv_pos(patch, xgeo["xyz"], xgeo["ok"])
        return torch.cat([t[:, :pfx], new.to(t.dtype)], dim=1)

    def text_embed(self, pooled: torch.Tensor) -> torch.Tensor:
        """Project a pooled study vector into report-embedding space (training only)."""
        if self.text_proj is None:
            raise RuntimeError("model was built without text_dim")
        return self.text_proj(pooled)

    def forward(self, imgs: torch.Tensor, present: torch.Tensor,
                meta: torch.Tensor | None = None, return_attn: bool = False,
                return_pooled: bool = False, return_aux: bool = False,
                xgeo: dict | None = None, return_tokens: bool = False, tags: torch.Tensor | None = None):
        """``imgs`` (B, S, K, 3, H, W) uint8, ``present`` (B, S) bool, ``meta`` (B, S, F).

        ``tags`` (B, S, 2) long (plane_id, contrast_id): required in every-series mode (``series_tags=True``),
        refused otherwise (the six-slot model takes series identity from the slot index).

        xview (both default off): ``xgeo`` per-token geometry in MODEL order (`xview.XviewAux.prepare`) for
        kiang / bettong / jerboa / hellbender; ``return_tokens`` implies ``return_aux`` and adds the final-layer
        patch tokens (with grad), the frozen-tail input and, for window-MIL, the live window logits.
        """
        if return_tokens:
            if not self._xv_any:
                raise ValueError("return_tokens needs a model built with an xview flag (xview_tokens=True)")
            return_aux = True
        b, s = present.shape
        idx = present.nonzero(as_tuple=False)
        if idx.numel() == 0:
            raise RuntimeError("every slot of every study in this batch is absent")
        if self.series_tags != (tags is not None):
            raise ValueError("tags (B, S, 2) are required in every-series mode and refused in six-slot mode")
        tg = None
        if tags is not None:
            if tuple(tags.shape) != (b, s, 2):
                raise ValueError(f"tags {tuple(tags.shape)} != (B, S, 2) = {(b, s, 2)}")
            tg = tags[idx[:, 0], idx[:, 1]].long()           # (N, 2) per present series
        x = imgs[idx[:, 0], idx[:, 1]]                       # (N, K, 3, H, W) -- (N, K, in_slices, H, W) with a stem
        n, k = x.shape[:2]
        if x.shape[2] != self.in_slices:
            raise ValueError(f"model takes {self.in_slices} slices per window, imgs carry {x.shape[2]}")
        x01 = x.reshape(n * k, *x.shape[2:]).float().div_(255.0)
        if self.slice_stem is not None:
            x01 = self.slice_stem(x01)                       # (N*K, N_slices, H, W) -> (N*K, 3, H, W)
        # RADIO conditions its own input and TIPSv2 takes [0, 1]
        x = x01 if self._skip_norm else (x01 - self.px_mean) / self.px_std
        row_tags = None
        if self._flora_by_block:
            # (N*K, 2) in the row order of x: per-SERIES tags in every-series mode, slot-derived tags otherwise
            row_tags = (tg if tg is not None else self._flora_slot_tags[idx[:, 1]]).repeat_interleave(k, dim=0)
        cls, patch, taps = self._encode(x, xgeo, row_tags)
        if self.window_mil:
            patch2 = None
            if self.encoder2 is not None:
                x2 = x01 if self._skip_norm2 else (x01 - self.px_mean) / self.px_std
                patch2 = self._encode_patch(self.encoder2, x2, self._n_prefix2)
            return self._forward_window_mil(patch, idx, present, meta, b, s, n, k, return_aux,
                                            patch2, xgeo=xgeo, return_tokens=return_tokens)
        f = cls.reshape(n, k, self.feat_dim)                 # (N, K, d_feat)
        aux: dict[str, torch.Tensor] = {}
        sattn = label_logits = None

        if self.mcls_proj is not None:                       # A1: intermediate CLS tokens
            mc = torch.cat([q[:, 0] for q in taps], dim=-1)
            f = f + self.mcls_gate.to(f.dtype) * \
                self.mcls_proj(mc).reshape(n, k, self.feat_dim).to(f.dtype)

        branch = None
        if self.dpt is not None:                             # M1/M3: the decoder
            tp = [q[:, self._n_prefix:] for q in taps]
            tgt, mask = tp[-1], None
            if self.recon is not None and self.training:
                # Mask AFTER capturing the target: the deepest tap's tokens are what gets
                # reconstructed, so they must be read before the mask token overwrites them.
                if self.dpt_mask_mode == "slice":
                    # Whole triplets blanked -- a through-plane inpainting pretext, which is
                    # only solvable via the slice axis (validated in __init__).
                    rows = torch.rand(tp[0].shape[0], device=x.device) < self.dpt_mask_ratio
                    mask = rows.unsqueeze(1).expand(-1, tp[0].shape[1])
                else:
                    mask = torch.rand(tp[0].shape[:2], device=x.device) < self.dpt_mask_ratio
                mtok = self.mask_token.to(tp[0].dtype).view(1, 1, -1)
                tp = [torch.where(mask.unsqueeze(-1), mtok, q) for q in tp]
            dense = self.dpt(tp)                             # (N*K, C, L, L)
            cw, lv = dense.shape[1], dense.shape[-1]
            maps = dense.reshape(n, k, cw, lv, lv)
            if self.film is not None:
                maps = self.film(maps)
            if self.axial is not None:
                maps = self.axial(maps)
            if self.dpt_consist:
                aux["consist"] = through_plane_consistency(maps)
            if self.corr is not None:
                aux["corr"] = self.corr(maps)
            if mask is not None:
                # POST-film, POST-axial maps, not the raw neck output. With slice masking every
                # position of a masked triplet is blanked, so its features can only be
                # reconstructed from its NEIGHBOURS along z -- and the only module that moves
                # information along z is axial fusion. Feeding the pre-axial map here leaves
                # both the axial block and the shared encoder blocks with exactly zero
                # gradient from this term, i.e. the arm silently tests nothing.
                aux["recon"] = self.recon(maps.reshape(n * k, cw, lv, lv), tgt, mask)
            flat_maps = maps.reshape(n * k, cw, lv, lv)
            vec, sa = self.spatial_pool(flat_maps)
            branch = vec.reshape(n, k, cw)
            sattn = sa.reshape(n, k, lv, lv) if sa is not None else None
            if self.label_pool is not None:
                # One query per label over space, averaged over triplets then over present
                # slots, entering as a gated residual on the logits.
                lab, lattn = self.label_pool(flat_maps)               # (N*K, T, C)
                lab = lab.reshape(n, k, self.n_target, cw).mean(1)    # (N, T, C)
                lt = lab.new_zeros(b, s, self.n_target, cw)
                lt[idx[:, 0], idx[:, 1]] = lab
                wl = present.to(lt.dtype).view(b, s, 1, 1)
                lab_pooled = (lt * wl).sum(1) / wl.sum(1).clamp_min(1e-6)
                label_logits = (lab_pooled * self.label_pool_w).sum(-1) + self.label_pool_b
                aux["label_attn"] = lattn.reshape(n, k, self.n_target, lv, lv)
        elif self.spatial_pool is not None:                  # A0: final-layer tokens only
            g = self._grid
            vec, sa = self.spatial_pool(
                patch.transpose(1, 2).reshape(n * k, self.feat_dim, g, g))
            branch = vec.reshape(n, k, self.feat_dim)
            sattn = sa.reshape(n, k, g, g) if sa is not None else None

        if branch is not None:
            if self.cls_off:
                # Stage-1 plumbing gate. The pre-trained CLS path can memorise a 32-study
                # subset ON ITS OWN, so an overfit test that leaves it connected would pass
                # with a dead decoder. Zeroing it makes the branch the only route to the loss.
                f = torch.zeros_like(f)
            gate = self.dpt_gate.to(f.dtype)
            if self.dpt_join == "concat":
                f = torch.cat([f, gate * branch.to(f.dtype)], dim=-1)
            else:
                f = f + gate * self.branch_proj(branch).to(f.dtype)
        elif self.cls_off:
            raise ValueError("cls_off is meaningless without a dense branch")

        lq = None
        if self.xv_lq is not None:
            # query arm (cls): reads the final-layer patch tokens; joined below, after the base readout
            lq = self.xv_lq(patch, idx[:, 0], tg if tg is not None else idx[:, 1], b, k, present, xgeo)

        if self.flat_pool:
            v = f.mean(1)
            attn = f.new_full((f.shape[0], f.shape[1]), 1.0 / max(f.shape[1], 1))
        else:
            v, attn = self.pool(f)                           # (N, d_feat)

        tok = v.new_zeros(b, s, self.f_dim)
        tok[idx[:, 0], idx[:, 1]] = v
        if tags is not None:
            tok = self.proj(tok) + self.series_emb(tags)     # (B, S, d): plane + contrast identity per series
        else:
            tok = self.proj(tok) + self.slot_emb             # (B, S, d)
        if self.use_meta and meta is not None:
            tok = tok + self.meta_mlp(meta.to(tok.dtype))

        if self.slot_attn is not None:
            # src_key_padding_mask marks ABSENT slots, so an absent view contributes nothing
            # to any other view's attention - the same contract the masked mean honours.
            tok = self.slot_attn(tok, src_key_padding_mask=~present.bool())
            tok = torch.nan_to_num(tok)      # a fully-padded row cannot occur (bags are never
                                             # emptied), but a NaN here would be silent
        if tags is not None:
            # every-series readout: mean within each (plane, contrast) cell, then mean over the cells present, so a
            # study holding two series of one cell does not count that cell twice (§4.5)
            w = self.cell_weights(present, tags).to(tok.dtype).unsqueeze(-1)
            pooled = (tok * w).sum(1)
        else:
            w = present.to(tok.dtype).unsqueeze(-1)
            pooled = (tok * w).sum(1) / w.sum(1).clamp_min(1e-6)
        spread = None
        if self.head_std is not None:
            # Masked population std across the present series; 0 for a single-series study. The +1e-6 keeps the
            # sqrt differentiable at zero variance (d sqrt(x)/dx is infinite at 0).
            var = (((tok - pooled.unsqueeze(1)) ** 2) * w).sum(1) / w.sum(1).clamp_min(1e-6)
            spread = torch.sqrt(var + 1e-6)
        qmix = getattr(self, "_qmix", None) if self.training else None
        if qmix is not None:
            # `aardvark` manifold mixup (training only, set per step by `set_query_mixup`; never set = no-op): the
            # base readout's study features are mixed with the SAME (perm, lam) as the query outputs in
            # `queries.LabelQueries._forward_study`, so the joined logit is a mix of two studies' features.
            perm, lam = qmix
            pooled = lam * pooled + (1.0 - lam) * pooled[perm]
        if self.label_q is not None:
            q = self.label_q.unsqueeze(0).expand(b, -1, -1)          # (B, T, d)
            a, _ = self.label_attn(q, tok, tok, key_padding_mask=~present.bool())
            a = self.label_norm(a + q)
            # The masked mean is kept as a residual so this arm starts from the existing
            # solution rather than from scratch: with label_w small, the logits are dominated
            # by the shared head and the queries have to earn their contribution.
            out = self.head(self.drop(pooled)) + (a * self.label_w).sum(-1) + self.label_b
        elif lq is not None and self.xv_lq.join == "reweight":
            out = self._cls_reweight(f, lq["score"], idx, present, meta, b, s, k)
        else:
            out = self.head(self.drop(pooled))
        if spread is not None:
            if lq is not None and self.xv_lq.join in ("reweight", "replace"):
                raise NotImplementedError("series_moments is wired for the mean-pool head; this join bypasses it")
            out = out + self.head_std(self.drop(spread)).to(out.dtype)
        if lq is not None and self.xv_lq.join == "add":
            out = out + self.xv_lq.alpha.to(out.dtype) * lq["logit"].to(out.dtype)
        elif lq is not None and self.xv_lq.join == "replace":
            out = lq["logit"].to(out.dtype)
        if self.xv_lq2 is not None:
            out = out + self.xv_lq2.alpha.to(out.dtype) * self.xv_lq2(patch, idx[:, 0], idx[:, 1], b, k, present,
                                                                     xgeo)["logit"].to(out.dtype)
        if label_logits is not None:
            out = out + self.label_pool_gate.to(out.dtype) * label_logits.to(out.dtype)
        if self.xv_hb is not None:
            # hellbender-cls: zero-initialised head_ext, so at step 0 this adds exactly 0.
            if xgeo is None:
                raise RuntimeError("hellbender needs xgeo (hb_tri, hb_grid)")
            out = out + self.xv_hb(patch, idx, b, k, xgeo["hb_tri"], xgeo["hb_grid"]).to(out.dtype)
        if return_aux:
            # One return shape for every arm, so the training loop does not need a branch per
            # combination of (text distillation, dense aux terms, attention inspection).
            aux["pooled"] = pooled
            if return_tokens:
                aux["patch_tokens"] = patch                  # (N*K, P, d) post final norm, with grad
                aux["pre_tokens"] = self._xv_pre             # input to the first trainable block, detached
            full = v.new_zeros(b, s, k)
            full[idx[:, 0], idx[:, 1]] = attn
            aux["attn"] = full
            if sattn is not None:
                fs = sattn.new_zeros(b, s, *sattn.shape[1:])
                fs[idx[:, 0], idx[:, 1]] = sattn
                aux["spatial_attn"] = fs
            return out, aux
        if return_attn:
            full = v.new_zeros(b, s, k)
            full[idx[:, 0], idx[:, 1]] = attn
            return out, full
        if return_pooled:
            return out, pooled
        return out

    def series_emb(self, tags: torch.Tensor) -> torch.Tensor:
        """(..., 2) (plane_id, contrast_id) -> (..., d): plane_emb + contrast_emb (every-series mode)."""
        t = tags.long()
        return self.plane_emb[t[..., 0]] + self.contrast_emb[t[..., 1]]

    @staticmethod
    def cell_weights(present: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        """(B, S) weights summing to 1 per study: 1 / (n series in its (plane, contrast) cell * n cells present)."""
        from .series_tags import N_CONTRAST, N_PLANE
        p = present.float()
        cell = tags[..., 0].long() * N_CONTRAST + tags[..., 1].long()                       # (B, S)
        oh = torch.nn.functional.one_hot(cell.clamp(0, N_PLANE * N_CONTRAST - 1),
                                         N_PLANE * N_CONTRAST).float() * p.unsqueeze(-1)  # (B, S, 12)
        cnt = oh.sum(1)                                                                    # (B, 12)
        n_cells = (cnt > 0).sum(1).clamp_min(1).float()                                    # (B,)
        per = (oh * (1.0 / cnt.clamp_min(1.0)).unsqueeze(1)).sum(-1)                       # (B, S) 1 / cell count
        return per * p / n_cells.unsqueeze(1)

    def _cls_reweight(self, f, score, idx, present, meta, b, s, k):
        """Query arm, join "reweight", cls base: per-label triplet attention.

        ``f`` (N, K, f_dim) triplet features, ``score`` (N, K*P, T) standardised token scores. Each label's
        triplet attention is softmax(base_logits + beta * mean-over-patches score), so at beta = 0 every label
        pools exactly as the shared attention does and the output equals ``head(drop(pooled))``. The dropout
        mask is drawn ONCE per study on (B, d) - the same draw the base makes - and shared across labels.
        """
        n = f.shape[0]
        p = score.shape[1] // k
        s_tri = score.reshape(n, k, p, self.n_target).mean(2).float()               # (N, K, T)
        # The mean of ~576 per-token z-scores is ~1/sqrt(576) of one, so re-standardise per (study, label) over
        # ALL of the study's triplets (not per series: K = 2 would make that a sign function with zero gradient).
        # The bias then has unit scale against the attention logits (measured: without this the block's gradient
        # was 4e-8 on the synthetic check).
        study = idx[:, 0]
        flat = s_tri.reshape(n * k, self.n_target)
        grp = study.repeat_interleave(k)
        cnt = torch.bincount(grp, minlength=b).clamp_min(1).to(flat.dtype)[:, None]
        mu = flat.new_zeros(b, self.n_target).index_add_(0, grp, flat) / cnt
        var = flat.new_zeros(b, self.n_target).index_add_(0, grp, (flat - mu[grp]) ** 2) / cnt
        s_tri = ((flat - mu[grp]) / var.sqrt().clamp_min(1e-4)[grp]).reshape(n, k, self.n_target)
        a, fp = self.pool.logits(f)                                                 # (N, K), (N, K, f_dim)
        a_t = (a.float()[:, :, None] + self.xv_lq.beta.float() * s_tri.float()).softmax(1)   # (N, K, T)
        v_t = torch.einsum("nkt,nkd->ntd", a_t.to(fp.dtype), fp)                    # (N, T, f_dim)
        tok = v_t.new_zeros(b, s, self.n_target, self.f_dim)
        tok[idx[:, 0], idx[:, 1]] = v_t
        tok = self.proj(tok) + self.slot_emb[:, None]                               # (B, S, T, d)
        if self.use_meta and meta is not None:
            tok = tok + self.meta_mlp(meta.to(tok.dtype))[:, :, None]
        w = present.to(tok.dtype)[:, :, None, None]
        pooled_t = (tok * w).sum(1) / w.sum(1).clamp_min(1e-6)                      # (B, T, d)
        mask = self.drop(torch.ones(b, pooled_t.shape[-1], device=pooled_t.device, dtype=pooled_t.dtype))
        pooled_t = pooled_t * mask[:, None]
        return (pooled_t * self.head.weight[None].to(pooled_t.dtype)).sum(-1) + self.head.bias.to(pooled_t.dtype)

    @staticmethod
    def _encode_patch(enc: nn.Module, x: torch.Tensor, n_prefix: int) -> torch.Tensor:
        """Final-layer patch tokens (M, P, d) of a tapped-contract ViT."""
        t = enc.norm_pre(enc.patch_drop(enc._pos_embed(enc.patch_embed(x))))
        for blk in enc.blocks:
            t = blk(t)
        return enc.norm(t)[:, n_prefix:]

    def _fuse_windows(self, p1: torch.Tensor, p2: torch.Tensor, slot: torch.Tensor):
        """Per-window fusion of the two encoders. -> (w (N, W, d_model), (h1, h2) | None)."""
        if self.fusion == "cat":
            if self.fusion_ablate == "b1":
                p1 = torch.zeros_like(p1)
            elif self.fusion_ablate == "b2":
                p2 = torch.zeros_like(p2)
            return self.proj(torch.cat([p1, p2.to(p1.dtype)], dim=-1)), None
        h1 = self.proj(p1)
        h2 = self.fuse_proj2(p2).to(h1.dtype)
        g = None
        if self.fusion == "sum":
            t = 0.5 * (h1 + h2)
        elif self.fusion == "gate":
            se = self.slot_emb[slot].unsqueeze(1).expand_as(h1).to(h1.dtype)
            g = torch.sigmoid(self.fuse_gate(torch.cat([h1, h2, se], dim=-1))).to(h1.dtype)
            t = g * h1 + (1.0 - g) * h2
        else:
            a, c = self.fuse_film(h2).to(h1.dtype).chunk(2, dim=-1)
            t = (1.0 + a) * h1 + c
        t = t.to(h1.dtype)
        if self.fusion_ablate is not None:
            if self.training:
                raise RuntimeError("fusion_ablate is an eval-time measurement")
            if self.fusion == "film":
                t = h1 if self.fusion_ablate == "b2" else torch.zeros_like(h1)
            else:
                t = h2 if self.fusion_ablate == "b1" else h1
        if self.training and self.fusion_drop > 0:
            # Branch dropout per series: a fraction p of series see one stream only, half each way.
            r = torch.rand(t.shape[0], 1, 1, device=t.device)
            t = torch.where(r < self.fusion_drop / 2, h2, torch.where(r < self.fusion_drop, h1, t))
        if g is not None and not self.training and self.fusion_ablate is None:
            gm = g.detach().double().mean(dim=(1, 2))                  # (N,) weight on encoder 1
            self._g_sum.index_add_(0, slot, gm)
            self._g_n.index_add_(0, slot, torch.ones_like(gm))
        return t, (h1, h2)

    def set_query_mixup(self, mix: tuple[torch.Tensor, float] | None) -> None:
        """`aardvark`: (perm (B,) long on the model's device, lam) mixes the study features of the base readout AND
        the per-finding query outputs for the NEXT training forward(s); None turns it off. Plain attributes (not
        buffers), so state_dict / checkpoints are unchanged; ignored in eval mode."""
        self._qmix = mix
        if self.xv_lq is not None:
            self.xv_lq._qmix = mix

    def fusion_report(self) -> dict[str, float]:
        """Mean gate weight on encoder 1, per slot, since the last call; resets."""
        if self.fusion != "gate":
            return {}
        out = {f"gate_s{i}": round(float(self._g_sum[i] / self._g_n[i]), 5)
               for i in range(self.n_slot) if float(self._g_n[i]) > 0}
        if float(self._g_n.sum()) > 0:
            out["gate_all"] = round(float(self._g_sum.sum() / self._g_n.sum()), 5)
        self._g_sum.zero_(); self._g_n.zero_()
        return out

    def _forward_window_mil(self, patch, idx, present, meta, b, s, n, k, return_aux, patch2=None,
                            xgeo=None, return_tokens=False):
        """Predict at every patch, top-k over a series' windows, max over present series.

        ``patch`` (N*K, P, d_feat) -> logits (B, T). The CLS vector is not used at all.
        ``patch2`` (N*K, P, d_feat2): encoder 2's tokens when fusion is on.
        """
        p_tok = patch.reshape(n, k * patch.shape[1], self.feat_dim)     # (N, K*P, d_feat)
        slot = idx[:, 1]
        branches = None
        if self.fusion:
            p2 = patch2.reshape(n, k * patch2.shape[1], self.feat_dim2)
            w, branches = self._fuse_windows(p_tok, p2, slot)
        else:
            w = self.proj(p_tok)                                       # (N, W, d_model)
        w = w + self.slot_emb[slot].unsqueeze(1)                       # slot identity per window
        m_emb = None
        if self.use_meta and meta is not None:
            mv = meta[idx[:, 0], idx[:, 1]].to(w.dtype)
            m_emb = self.meta_mlp(mv).unsqueeze(1)
            w = w + m_emb                                              # acquisition physics
        w = self.drop(w)
        if self.depth is not None:
            w = self.depth(w, k)                                       # depth-aware per patch
        win_logits = self.win_head(w, slot)                            # (N, W, T)
        lq = None
        if self.xv_lq is not None:
            # query arm (wmil). "reweight": the standardised token score enters the window logits before top-32,
            # i.e. each window's odds are multiplied by exp(beta * score); beta starts at 0 (identity).
            lq = self.xv_lq(patch, idx[:, 0], idx[:, 1], b, k, present, xgeo)
            if self.xv_lq.join == "reweight":
                win_logits = win_logits + self.xv_lq.beta.to(win_logits.dtype) * lq["score"].to(win_logits.dtype)
        win_logits = zsmooth_logits(win_logits, k, self.window_zsmooth)
        if getattr(self, "window_tri_cap", 0):
            # inference-time diversity cap; see window_mil.topk_prob_pool_capped
            series_p = topk_prob_pool_capped(win_logits, self.window_topk, k, self.window_tri_cap)
        else:
            series_p = topk_prob_pool(win_logits, self.window_topk)    # (N, T) fp32
        pt = series_p.new_zeros(b, s, self.n_target)
        pt[idx[:, 0], idx[:, 1]] = series_p
        if self.xv_hb is not None and self.xv_hb.join:
            # hellbender-wmil: the anchor readout joins the max over series as one extra "series".
            if xgeo is None:
                raise RuntimeError("hellbender needs xgeo (hb_tri, hb_grid)")
            hbp, hb_any = self.xv_hb(patch, idx, b, k, xgeo["hb_tri"], xgeo["hb_grid"])
            out = max_over_series(torch.cat([pt, hbp[:, None, :].to(pt.dtype)], dim=1),
                                  torch.cat([present.bool(), hb_any[:, None]], dim=1))
        else:
            out = (max_over_series(pt, present) if self.series_pool == "max"
                   else pool_over_series(pt, present, self.series_pool,
                                         None if self.series_tau is None
                                         else self.series_tau.exp()))   # (B, T) logits
        if lq is not None and self.xv_lq.join == "add":
            out = out + self.xv_lq.alpha.to(out.dtype) * lq["logit"].to(out.dtype)
        elif lq is not None and self.xv_lq.join == "replace":
            out = lq["logit"].to(out.dtype)
        if self.xv_lq2 is not None:
            out = out + self.xv_lq2.alpha.to(out.dtype) * self.xv_lq2(patch, idx[:, 0], idx[:, 1], b, k, present,
                                                                     xgeo)["logit"].to(out.dtype)
        if return_aux:
            # Study-level pooled vector, same contract as the CLS path's (B, d_model) masked mean:
            # mean over a series' windows, then mean over that study's present series. The text
            # distillation target is one vector per STUDY, so a per-series (N, d) vector here
            # mismatches it (crashed wmil-distil-lam0.05, 2026-09-11).
            series_vec = w.mean(1)                                     # (N, d_model)
            study_sum = series_vec.new_zeros(b, series_vec.shape[-1]).index_add_(0, idx[:, 0], series_vec)
            n_series = torch.bincount(idx[:, 0], minlength=b).clamp_min(1).to(series_vec.dtype)
            aux = {"pooled": study_sum / n_series.unsqueeze(1), "series_prob": pt,
                   "window_logits": win_logits.detach(),
                   # the exact vectors the window head scored (slot + meta already added):
                   # what a memory / kNN post-hoc reads, so it sees the head's own space
                   "window_feat": w.detach()}
            if return_tokens:
                aux["window_logits_live"] = win_logits               # (N, W, T) with grad: tamandua-wmil
                aux["patch_tokens"] = patch                          # (N*K, P, d) post final norm, with grad
                aux["pre_tokens"] = self._xv_pre                     # input to the first trainable block, detached
            if branches is not None and self.training and self.fusion_aux > 0:
                # Per-branch readout through the SAME head: each stream alone must solve the task,
                # so both keep full gradient whatever the gate does (Gradient-Blending style).
                blog = []
                for hb in branches:
                    wb = hb + self.slot_emb[slot].unsqueeze(1)
                    if m_emb is not None:
                        wb = wb + m_emb
                    lb = zsmooth_logits(self.win_head(self.drop(wb), slot), k, self.window_zsmooth)
                    ptb = series_p.new_zeros(b, s, self.n_target)
                    ptb[idx[:, 0], idx[:, 1]] = topk_prob_pool(lb, self.window_topk)
                    blog.append(max_over_series(ptb, present))
                aux["branch_logits"] = blog
            return out, aux
        return out

    def unfreeze_last(self, n: int) -> tuple[int, int]:
        """Freeze the encoder except its last ``n`` blocks and its final norm.

        This is the baseline's regime: it adapts only the last 6 of DINOv2's 12 blocks, at
        lr 8e-6, and leaves the rest of the pretrained encoder alone. Every arm we have run
        full-finetuned instead, and every one of them sits at train 0.89-0.95 against val
        0.75-0.78. Matching the regime is as much the point of this arm as the encoder is.
        """
        # With a fusion model the same regime applies to BOTH encoders (last n blocks + norm each).
        if getattr(self, "_cnn", False):
            # CNNs have no block list, and the ViT regime (last 6/12 @ 8e-6) is meaningless for them: they want
            # full fine-tuning at a much higher lr. `--unfreeze-last` is therefore accepted and ignored, loudly.
            for prm in self.encoder.parameters():
                prm.requires_grad = True
            tr = sum(q.numel() for q in self.encoder.parameters())
            return 0, tr
        encoders = [e for e in (self.encoder, self.encoder2) if e is not None]
        if n <= 0:
            return sum(q.numel() for e in encoders for q in e.parameters()), 0
        for enc in encoders:
            blocks = getattr(enc, "blocks", None)
            if blocks is None:
                raise ValueError("unfreeze_last needs a block list (ViT-like encoder)")
            for prm in enc.parameters():
                prm.requires_grad = False
            for blk in blocks[max(0, len(blocks) - n):]:
                for prm in blk.parameters():
                    prm.requires_grad = True
            if hasattr(enc, "norm"):
                for prm in enc.norm.parameters():
                    prm.requires_grad = True
        tr = sum(q.numel() for e in encoders for q in e.parameters() if q.requires_grad)
        fr = sum(q.numel() for e in encoders for q in e.parameters() if not q.requires_grad)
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

    def apply_factor_lora_adapters(self, n_blocks: int, r: int, alpha: float, slot_names: list[str] | None,
                                   targets: tuple[str, ...] | None = None) -> tuple[int, int]:
        """Grouped series adapters (NEXT_STEPS_series_adapters.md, arm `zebu`) on the last ``n_blocks`` blocks.

        Every series is tagged (plane, contrast) from its SLOT name: plane SAG/COR/AX -> 0/1/2; contrast FLUID_FS ->
        0 (FS_FLUID), T1 -> 1, FLUID_NOFS -> 2 (NONFS_FLUID). Base weights keep whatever trainability they had
        (call after ``unfreeze_last``). -> (n_wrapped_layers, n_adapter_params).
        """
        from .lora import DEFAULT_TARGETS, apply_factor_lora
        if not self._tapped:
            raise ValueError("factor-LoRA needs the tapped encoder path (patch tokens on)")
        # cnn: + window-MIL is allowed (2026-10-16, all-in-one arms): the CNN adapters run entirely inside
        # encoder.forward_tokens with row_tags built in forward() BEFORE the readout dispatch, so the readout never
        # sees them. The ViT block loop with window-MIL stays refused (untested).
        if self.encoder2 is not None or (self.window_mil and not self._cnn):
            raise ValueError("factor-LoRA is wired for the single-encoder CLS/query path (and cnn: + window-MIL) only")
        dev = self.head.weight.device
        if self.series_tags:
            # every-series mode (tapeti): tags arrive per SERIES through forward(tags=...); contrast id 3 (OTHER) is
            # FactorLoRALinear's "no contrast adapter" row (n_contrast=3 below)
            if slot_names is not None:
                raise ValueError("every-series mode takes per-series tags; slot_names must be None")
        else:
            plane = {"SAG": 0, "COR": 1, "AX": 2}
            tags = []
            for nm in slot_names:
                p_, rest = nm.split("_", 1)
                c_ = {"FLUID_FS": 0, "T1": 1, "FLUID_NOFS": 2}[rest]
                tags.append((plane[p_], c_))
            self.register_buffer("_flora_slot_tags", torch.tensor(tags, dtype=torch.long, device=dev),
                                 persistent=False)
        if self._cnn:
            # cnn: encoder (CoAtNet / ConvNeXt): token-wise Linear layers of the blocks up to the tap; n_blocks <= 0 (full
            # fine-tune, --unfreeze-last 0) = every such block, > 0 = the last n_blocks of them
            by_stage = self.encoder.apply_factor_lora(r, alpha, n_blocks,
                                                      tuple(targets) if targets else DEFAULT_TARGETS)
            for ms in by_stage.values():
                for m in ms:
                    m.to(dev)
            self._flora_by_block = by_stage
            n_ad = sum(q.numel() for n_, q in self.named_parameters() if ".flora_" in n_)
            return sum(len(ms) for ms in by_stage.values()), n_ad
        blocks = list(self.encoder.blocks)
        first = len(blocks) - n_blocks
        self._flora_by_block = {}
        n_wr = 0
        for i in range(first, len(blocks)):
            mods = apply_factor_lora([blocks[i]], r, alpha, n_plane=3, n_contrast=3,
                                     targets=tuple(targets) if targets else DEFAULT_TARGETS)
            for m in mods:
                m.to(dev)
            self._flora_by_block[i] = mods
            n_wr += len(mods)
        n_ad = sum(q.numel() for n_, q in self.named_parameters() if ".flora_" in n_)
        return n_wr, n_ad

    def set_grad_ckpt(self, on: bool = True) -> None:
        """Activation checkpointing over the encoder blocks (both forward paths). Same math, less memory, ~30 % more
        compute. Needed when LoRA puts trainable layers in ALL blocks, so backward stores every block's activations."""
        self._grad_ckpt = bool(on)
        if hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(bool(on))

    def param_groups(self, lr_encoder: float, lr_new: float,
                     weight_decay: float = config.WEIGHT_DECAY,
                     lora_lr_ratio: float = 0.0, lr_xview: float | None = None,
                     encoder_weight_decay: float | None = None,
                     flora_lr: float | None = None, flora_lr_ratio: float = 16.0,
                     lr_vit_adapter: float | None = None,
                     lr_slice_stem: float | None = None) -> list[dict]:
        """Optimizer groups. ``lora_lr_ratio`` > 0 enables LoRA+ (Hayou et al., ICML 2024).

        ``encoder_weight_decay`` (None = ``weight_decay``) sets the decay of the encoder groups only, e.g. the
        AnyMC3D recipe's 1e-5 on LoRA adapters while the head keeps the project default.

        LoRA+ exists because B is initialised at zero while A is random: with a single
        learning rate the update is bottlenecked by how fast B can leave zero, and the fix is
        to give B (and DoRA's magnitude) a larger rate. It costs one extra group.
        """
        enc_named = [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad]
        if self.encoder2 is not None:
            enc_named += [(f"encoder2.{n}", p) for n, p in self.encoder2.named_parameters()
                          if p.requires_grad]
        enc_wd = weight_decay if encoder_weight_decay is None else encoder_weight_decay
        fl_groups: list[dict] = []
        if flora_lr is not None:
            fa = [p for n, p in enc_named if n.endswith("flora_A")]
            fb = [p for n, p in enc_named if n.endswith(("flora_Bp", "flora_Bc"))]
            if not fa or not fb:
                raise ValueError("flora_lr given but the encoder has no factor-LoRA parameters")
            enc_named = [(n, p) for n, p in enc_named if ".flora_" not in n]
            fl_groups = [{"params": fa, "lr": flora_lr, "weight_decay": enc_wd, "name": "flora_A"},
                         {"params": fb, "lr": flora_lr * flora_lr_ratio, "weight_decay": enc_wd, "name": "flora_B"}]
        if lora_lr_ratio > 0:
            def _is(n: str, *suf: str) -> bool:
                return any(n.endswith(x) for x in suf)
            a = [p for n, p in enc_named if _is(n, "lora_A")]
            b = [p for n, p in enc_named if _is(n, "lora_B", "dora_m")]
            rest = [p for n, p in enc_named if not _is(n, "lora_A", "lora_B", "dora_m")]
            enc_groups = [g for g in (
                {"params": a, "lr": lr_encoder, "weight_decay": enc_wd, "name": "lora_A"},
                {"params": b, "lr": lr_encoder * lora_lr_ratio, "weight_decay": enc_wd,
                 "name": "lora_B"},
                {"params": rest, "lr": lr_encoder, "weight_decay": enc_wd,
                 "name": "encoder"},
            ) if g["params"]]
        else:
            enc_groups = [{"params": [p for _, p in enc_named], "lr": lr_encoder,
                           "weight_decay": enc_wd}]
        new, no_decay, xv, va_dec, va_nd, stem = [], [], [], [], [], []
        for name, p in self.named_parameters():
            if name.startswith(("encoder.", "encoder2.")) or not p.requires_grad:
                continue
            if name.startswith("slice_stem."):             # slice combiner: own small lr, NO decay (it would pull
                stem.append(p)                             # the identity-triplet init toward zero)
                continue
            if name.startswith("vit_adapter."):            # ViT-Adapter: own lr group (none exist when off)
                (va_nd if (p.ndim <= 1 or name.endswith("rel_bias")) else va_dec).append(p)
                continue
            if name.startswith(("xv_block.", "xv_pos.")):     # kiang / jerboa: own lr group (none exist when off)
                xv.append(p)
                continue
            if name.startswith("xv_lq.") and name.endswith(("anchor_mm", "log_sigma")):
                no_decay.append(p)                             # mm positions / radii: decay would pull them to 0
                continue
            (no_decay if (p.ndim <= 1 or name in ("slot_emb", "plane_emb", "contrast_emb")) else new).append(p)
        groups = enc_groups + fl_groups + [
            {"params": new, "lr": lr_new, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr_new, "weight_decay": 0.0},
        ]
        if xv:
            if lr_xview is None:
                raise ValueError("model has kiang/jerboa parameters: pass lr_xview")
            groups += [{"params": [p for p in xv if p.ndim > 1], "lr": lr_xview, "weight_decay": weight_decay,
                        "name": "xv"},
                       {"params": [p for p in xv if p.ndim <= 1], "lr": lr_xview, "weight_decay": 0.0,
                        "name": "xv_nd"}]
        if va_dec or va_nd:
            if lr_vit_adapter is None:
                raise ValueError("model has ViT-Adapter parameters: pass lr_vit_adapter")
            groups += [{"params": va_dec, "lr": lr_vit_adapter, "weight_decay": weight_decay, "name": "vit_adapter"},
                       {"params": va_nd, "lr": lr_vit_adapter, "weight_decay": 0.0, "name": "vit_adapter_nd"}]
        if stem:
            if lr_slice_stem is None:
                raise ValueError("model has slice-combiner parameters: pass lr_slice_stem")
            groups += [{"params": stem, "lr": lr_slice_stem, "weight_decay": 0.0, "name": "slice_stem"}]
        # A fully frozen encoder (or --train-only) leaves empty groups; they contribute nothing
        # and OneCycleLR's per-group max_lr list must match the groups that exist.
        return [g for g in groups if g["params"]]
