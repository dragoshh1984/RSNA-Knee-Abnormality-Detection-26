"""`huia` (NEXT_STEPS_spirit_faithful.md Stage C): indri's encoder fine-tuned on fixed-mm compartment crops, read by
per-finding query tokens over crop tokens that carry their knee-frame XYZ.

Pipeline for one study (P = C x J stack slots, k triplets per present stack):

  triplet (3 adjacent stored slices of one crop stack, 224 px)
    -> DINOv2-B (indri recipe: last 9 blocks trainable, factor-LoRA series adapters keyed by (plane, contrast))
    -> 256 patch tokens (16 x 16 grid, 4 mm per patch at 64 mm / 224 px)
    -> Linear 768->d + LayerNorm
     + Fourier(XYZ of the patch centre, knee-frame mm) -> MLP
     + compartment embedding + plane embedding + contrast embedding
  all tokens of the study (padded across the batch)
    -> 12 learned finding queries, L x [self-attn among queries, cross-attn to tokens (+ compartment bias), FFN]
    -> per-finding linear heads -> 12 logits
  Contusion / Fracture additionally: per-token logit -> per-compartment top-k mean -> max over compartments, added
  through a zero-init per-finding gate (Spirit's max-over-sides read; contusions/fractures can sit in any compartment).

COMPARTMENT ATTENTION BIAS. Cross-attention logits get + bias[finding, compartment(token)], a learnable (12, C) table
broadcast over heads. Init: `bias_init` (default 1.0, i.e. x e ~ 2.7 attention odds per token) on the pairs
ACL->NOTCH, MCL->MCL, Medial Meniscus/Medial OA->MED_TF, Lateral Meniscus/Lateral OA->LAT_TF, PF OA->PF,
Baker's->POST; 0 elsewhere (Effusion, Synovitis, Contusion, Fracture start compartment-neutral). Learnable with no
weight decay, so the data can strengthen, weaken or reverse each preference; the trainer logs the attention mass
per (finding, compartment) every epoch to show what the queries actually use.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from rsna_baseline.config import TARGETS

PREFERRED = {"ACL": "NOTCH", "MCL": "MCL", "Medial Meniscus": "MED_TF", "Medial OA": "MED_TF",
             "Lateral Meniscus": "LAT_TF", "Lateral OA": "LAT_TF", "PF OA": "PF", "Baker's": "POST"}
MAXCOMP_FINDINGS = ("Contusion", "Fracture")


def fourier_xyz(xyz: torch.Tensor, n_freq: int, min_mm: float, max_mm: float) -> torch.Tensor:
    """(..., 3) mm -> (..., 3 * 2 * n_freq) sin/cos at wavelengths geometric in [min_mm, max_mm]."""
    lam = torch.exp(torch.linspace(math.log(min_mm), math.log(max_mm), n_freq, device=xyz.device))
    ang = xyz.float().unsqueeze(-1) * (2 * math.pi / lam)                  # (..., 3, F)
    return torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)


class QueryDecoderLayer(nn.Module):
    """Pre-norm: queries self-attend, cross-attend to the study's tokens with an additive bias, then FFN."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float) -> None:
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, qx: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """qx (B, Q, d), mem (B, L, d) already normed, bias (B, Q, L) additive (-inf on padding).
        -> (qx, attention (B, Q, L) averaged over heads)."""
        h = self.ln1(qx)
        qx = qx + self.drop(self.self_attn(h, h, h, need_weights=False)[0])
        b, nq, d = qx.shape
        L = mem.shape[1]
        q = self.q(self.ln2(qx)).view(b, nq, self.h, self.dh).transpose(1, 2)        # (B, H, Q, dh)
        k = self.k(mem).view(b, L, self.h, self.dh).transpose(1, 2)                   # (B, H, L, dh)
        v = self.v(mem).view(b, L, self.h, self.dh).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + bias.unsqueeze(1).to(q.dtype)
        att = logits.float().softmax(-1)
        out = (self.drop(att).to(v.dtype) @ v).transpose(1, 2).reshape(b, nq, d)
        qx = qx + self.drop(self.o(out))
        qx = qx + self.drop(self.ff(self.ln3(qx)))
        return qx, att.mean(1)


class SpiritNet(nn.Module):
    def __init__(self, compartments: list[str], slot_comp: np.ndarray, slot_tags: np.ndarray, crop_mm: float,
                 img: int = 224, backbone: str = "vit_base_patch14_dinov2.lvd142m", pretrained: bool = True,
                 d: int = 256, heads: int = 8, layers: int = 2, ff: int = 1024, dropout: float = 0.1,
                 n_freq: int = 8, min_mm: float = 4.0, max_mm: float = 256.0, bias_init: float = 1.0,
                 maxcomp_topk: int = 16, n_target: int = len(TARGETS), whole_context: bool = False,
                 whole_slots: list[str] | None = None, encoder_img: int | None = None, whole_img: int | None = None,
                 whole_mask: list[str] | None = None, no_crops: bool = False,
                 parts: list[dict] | None = None, residual: bool = False, residual_gate_init: float = 0.0,
                 residual_init: str = "gate0") -> None:
        """New in the 2026-10-13 diagnosis (all default to the huia/piopio behaviour):
        encoder_img  build the encoder at this size with dynamic_img_size (pos-embed resampled per input), so crops
                     (img) and WHOLE (whole_img) can differ; 336 = indri's encoder, whose checkpoint then loads as is.
        whole_img    WHOLE triplets are resized to this (None = img, piopio's 336->224); 336 = native, no resize.
        whole_mask   findings whose query may NOT attend WHOLE tokens (e.g. ACL: keep its read on the NOTCH crops).
        no_crops     WHOLE-only control: crop stacks are ignored (the readout control for the hybrid).
        parts        crop-size extensions (multipart view, `spirit.data.MultiCropMeta.model_parts()`): per part
                     slot_comp (global compartment ids), slot_tags, scale, H, W. Adds a learned scale embedding
                     (N_SCALES x d) and the `forward_multi` path; None = every earlier arm, unchanged.
        residual     Spirit-as-residual (`spirit.residual`): forward(..., base=) returns base + res_gate * delta, where
                     base = the frozen indri member's logits (B, 12) and delta = this network's own logits; res_gate
                     (12,) starts at residual_gate_init (0 => the output IS indri's logits at step 0). Built LAST,
                     no RNG draws, so residual=False leaves every parameter, init stream and state_dict unchanged.
        residual_init  "gate0" (default, every earlier residual arm): res_gate = residual_gate_init (0), delta head
                     random -> step 0 = base, but dL/d(delta) = g = 0 and dL/dg = delta ~ small: the product is a
                     saddle that learns second-order (whio: train AUC flat to 4 decimals over 5 epochs).
                     "head0" (first-order, 2026-10-15): res_gate = 1 and delta's LAST layer zeroed in place (head_w,
                     head_b; maxcomp_gate is already 0) -> delta == 0 and logits == base bitwise at step 0, while
                     dL/d head_w = g * dL/dz * h is first-order from step 1 (the zero-init last layer idiom). The
                     random draws are kept and then overwritten, so the init RNG stream is unchanged."""
        super().__init__()
        import timm
        self.compartments = list(compartments)
        self.C = len(compartments)
        self.crop_mm, self.img = float(crop_mm), int(img)
        self.encoder_img = int(encoder_img) if encoder_img else int(img)
        if self.encoder_img == int(img):
            self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img)
        else:
            self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                             img_size=self.encoder_img, dynamic_img_size=True)
        self.feat_dim = int(self.encoder.num_features)
        self.n_prefix = int(self.encoder.num_prefix_tokens)
        ps = self.encoder.patch_embed.patch_size
        ps = ps[0] if isinstance(ps, (tuple, list)) else int(ps)
        self.grid = img // ps
        self.register_buffer("px_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("px_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("slot_comp", torch.as_tensor(slot_comp, dtype=torch.long), persistent=False)
        self.register_buffer("slot_tags", torch.as_tensor(slot_tags, dtype=torch.long), persistent=False)
        # normalised (x = column, y = row) centre of every patch, align_corners=False convention
        cc = (torch.arange(self.grid, dtype=torch.float32) + 0.5) * (2.0 / self.grid) - 1.0
        gy, gx = torch.meshgrid(cc, cc, indexing="ij")
        self.register_buffer("patch_xy", torch.stack([gx.flatten(), gy.flatten()], -1), persistent=False)  # (G*G, 2)
        self._flora_by_block: dict[int, list] = {}
        self._grad_ckpt = False

        self.n_freq, self.min_mm, self.max_mm = int(n_freq), float(min_mm), float(max_mm)
        self.proj = nn.Sequential(nn.Linear(self.feat_dim, d), nn.LayerNorm(d))
        self.pos_mlp = nn.Sequential(nn.Linear(6 * n_freq, d), nn.GELU(), nn.Linear(d, d))
        self.comp_emb = nn.Embedding(self.C, d)
        self.plane_emb = nn.Embedding(3, d)
        self.contrast_emb = nn.Embedding(4, d)
        for e in (self.comp_emb, self.plane_emb, self.contrast_emb):
            nn.init.normal_(e.weight, std=0.02)
        self.mem_ln = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(n_target, d) * 0.02)
        self.layers = nn.ModuleList(QueryDecoderLayer(d, heads, ff, dropout) for _ in range(layers))
        self.out_ln = nn.LayerNorm(d)
        self.head_w = nn.Parameter(torch.randn(n_target, d) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(n_target))
        bias0 = torch.zeros(n_target, self.C)
        for f, comp in PREFERRED.items():
            if comp in self.compartments:
                bias0[TARGETS.index(f), self.compartments.index(comp)] = float(bias_init)
        self.comp_bias = nn.Parameter(bias0)
        self.register_buffer("comp_bias_init", bias0.clone(), persistent=False)
        self.maxcomp_idx = [TARGETS.index(f) for f in MAXCOMP_FINDINGS]
        self.maxcomp_topk = int(maxcomp_topk)
        self.tok_head = nn.Linear(d, len(self.maxcomp_idx))
        self.maxcomp_gate = nn.Parameter(torch.zeros(len(self.maxcomp_idx)))
        # piopio: a 7th, context "compartment" WHOLE = the full-FOV 2D slot cache. Built LAST and only when on, so a
        # huia model (whole_context False) has the identical parameter set, init RNG stream and state_dict keys.
        self.whole_context = bool(whole_context)
        if self.whole_context:
            from .data import slot_tag
            if not whole_slots:
                raise ValueError("whole_context needs whole_slots (the 2D cache's slot names)")
            self.whole_slots = list(whole_slots)
            self.register_buffer("whole_slot_tags", torch.as_tensor([slot_tag(n_) for n_ in self.whole_slots],
                                                                    dtype=torch.long), persistent=False)
            # own generator: the global RNG stream (adapter init that follows) stays the one huia's init sees
            g_ = torch.Generator().manual_seed(7919)
            self.whole_emb = nn.Parameter(torch.randn(d, generator=g_) * 0.02)    # WHOLE compartment embedding
            self.whole_bias = nn.Parameter(torch.zeros(n_target))         # finding -> WHOLE attention bias, init 0
        # ---- diagnosis-2026-10-13 options (no parameters, no RNG draws: huia/piopio state_dicts are unchanged)
        self.whole_img = int(whole_img) if whole_img else self.img
        self.no_crops = bool(no_crops)
        self.whole_mask_names = list(whole_mask or [])
        if (self.whole_img != self.img or self.no_crops or self.whole_mask_names) and not self.whole_context:
            raise ValueError("whole_img / no_crops / whole_mask need whole_context")
        if self.whole_img != self.img and self.encoder_img == self.img:
            raise ValueError(f"whole_img {self.whole_img} != crop img {self.img}: pass encoder_img (dynamic pos-embed)")
        if self.no_crops and self.whole_mask_names:
            raise ValueError("no_crops with whole_mask would leave the masked findings nothing to attend")
        if self.whole_context:
            wg = self.whole_img // ps
            cw = (torch.arange(wg, dtype=torch.float32) + 0.5) * (2.0 / wg) - 1.0
            wy, wx = torch.meshgrid(cw, cw, indexing="ij")
            self.register_buffer("whole_patch_xy", torch.stack([wx.flatten(), wy.flatten()], -1), persistent=False)
            wm = torch.zeros(n_target, dtype=torch.bool)
            for f in self.whole_mask_names:
                wm[TARGETS.index(f)] = True
            self.register_buffer("whole_mask", wm, persistent=False)
        # ---- crop-size extensions (multipart): built LAST with its own generator, so parts=None changes nothing
        self.multi = parts is not None
        if self.multi:
            from .data import N_SCALES
            if self.no_crops:
                raise ValueError("parts with no_crops is meaningless (use the single-cache kiwa control)")
            self.part_specs = [dict(p_) for p_ in parts]
            for i_, p_ in enumerate(self.part_specs):
                if (int(p_["H"]), int(p_["W"])) != (self.encoder_img, self.encoder_img) and self.encoder_img == self.img \
                        and (int(p_["H"]), int(p_["W"])) != (self.img, self.img):
                    raise ValueError(f"part {p_['name']} is {p_['H']}x{p_['W']}: pass encoder_img (dynamic pos-embed)")
                if int(p_["H"]) % ps or int(p_["W"]) % ps:
                    raise ValueError(f"part {p_['name']} {p_['H']}x{p_['W']} is not a multiple of the patch {ps}")
                self.register_buffer(f"part_comp_{i_}", torch.as_tensor(p_["slot_comp"], dtype=torch.long),
                                     persistent=False)
                self.register_buffer(f"part_tags_{i_}", torch.as_tensor(p_["slot_tags"], dtype=torch.long),
                                     persistent=False)
            self._ps = ps
            g_ = torch.Generator().manual_seed(104729)
            self.scale_emb = nn.Parameter(torch.randn(N_SCALES, d, generator=g_) * 0.02)
        # ---- Spirit-as-residual (2026-10-15): built LAST, a constant init (no RNG), absent when off
        self.residual = bool(residual)
        if residual_init not in ("gate0", "head0"):
            raise ValueError(f"residual_init {residual_init!r}: expected 'gate0' or 'head0'")
        if residual_init != "gate0" and not self.residual:
            raise ValueError("residual_init='head0' needs residual=True")
        if residual_init == "head0" and float(residual_gate_init) != 0.0:
            raise ValueError("residual_init='head0' sets the gate to 1; residual_gate_init must stay 0")
        self.residual_init = residual_init
        if self.residual:
            g0 = 1.0 if residual_init == "head0" else float(residual_gate_init)
            self.res_gate = nn.Parameter(torch.full((n_target,), g0))
            if residual_init == "head0":
                with torch.no_grad():
                    self.head_w.zero_()
                    self.head_b.zero_()
                    self.maxcomp_gate.zero_()

    # ------------------------------------------------------------------ encoder (indri recipe) ---
    def unfreeze_last(self, n: int) -> tuple[int, int]:
        blocks = self.encoder.blocks
        for p in self.encoder.parameters():
            p.requires_grad = False
        for blk in blocks[max(0, len(blocks) - n):]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.encoder.norm.parameters():
            p.requires_grad = True
        tr = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        fr = sum(p.numel() for p in self.encoder.parameters() if not p.requires_grad)
        return fr, tr

    def apply_factor_lora(self, n_blocks: int, r: int, alpha: float, targets: tuple[str, ...]) -> tuple[int, int]:
        """indri's grouped series adapters (`dualstage.lora.apply_factor_lora`, n_plane 3, n_contrast 3) on the last
        n_blocks blocks; per-row (plane, contrast) tags come from each stack slot's series name."""
        from dualstage.lora import apply_factor_lora
        blocks = list(self.encoder.blocks)
        dev = self.px_mean.device
        n_wr = 0
        for i in range(len(blocks) - n_blocks, len(blocks)):
            mods = apply_factor_lora([blocks[i]], r, alpha, n_plane=3, n_contrast=3, targets=targets)
            for m in mods:
                m.to(dev)
            self._flora_by_block[i] = mods
            n_wr += len(mods)
        n_ad = sum(p.numel() for n_, p in self.named_parameters() if ".flora_" in n_)
        return n_wr, n_ad

    def init_encoder_from(self, path) -> dict:
        """Copy every `encoder.*` tensor (blocks, norm, pos-embed, factor-LoRA A/B) from another checkpoint, e.g. indri's
        fold-matched best.pt (same DINOv2-B, same adapter layout; build with encoder_img=336 so pos_embed matches).
        Strict on the encoder subset: a missing / extra / mis-shaped encoder key is an error."""
        st = torch.load(path, map_location="cpu", weights_only=False)
        src = st["model"] if "model" in st else st
        mine = {k: v for k, v in self.state_dict().items() if k.startswith("encoder.")}
        theirs = {k: v for k, v in src.items() if k.startswith("encoder.")}
        miss, extra = sorted(set(mine) - set(theirs)), sorted(set(theirs) - set(mine))
        bad = [k for k in mine if k in theirs and tuple(mine[k].shape) != tuple(theirs[k].shape)]
        if miss or extra or bad:
            raise ValueError(f"init_encoder_from {path}: missing {miss[:4]} ({len(miss)}), extra {extra[:4]} "
                             f"({len(extra)}), shape mismatch {bad[:4]} ({len(bad)})")
        with torch.no_grad():
            for k, p in self.state_dict().items():
                if k in theirs:
                    p.copy_(theirs[k].to(p.dtype))
        return {"path": str(path), "n_tensors": len(theirs), "src_holdout": st.get("holdout"),
                "src_best_epoch": st.get("best_epoch"), "src_fold": st.get("fold")}

    def set_grad_ckpt(self, on: bool = True) -> None:
        self._grad_ckpt = bool(on)

    @staticmethod
    def _run_flora_block(blk: nn.Module, mods: list, t: torch.Tensor, row_tags: torch.Tensor) -> torch.Tensor:
        # tags are set INSIDE the (checkpointed) call so recomputation sees them (memory stateful-adapter-checkpointing)
        for m in mods:
            m.tags = row_tags
        try:
            return blk(t)
        finally:
            for m in mods:
                m.tags = None

    def _encode_chunk(self, x: torch.Tensor, row_tags: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        t = enc.norm_pre(enc.patch_drop(enc._pos_embed(enc.patch_embed(x))))
        ckpt = self._grad_ckpt and self.training and torch.is_grad_enabled()
        for i, blk in enumerate(enc.blocks):
            fl = self._flora_by_block.get(i)
            if fl:
                if ckpt:
                    t = torch.utils.checkpoint.checkpoint(self._run_flora_block, blk, fl, t, row_tags,
                                                          use_reentrant=False)
                else:
                    t = self._run_flora_block(blk, fl, t, row_tags)
            elif ckpt and any(p.requires_grad for p in blk.parameters()):
                t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False)
            else:
                t = blk(t)
        return enc.norm(t)[:, self.n_prefix:]

    EVAL_CHUNK = 64

    def encode(self, x: torch.Tensor, row_tags: torch.Tensor) -> torch.Tensor:
        """x (M, 3, H, W) normalised -> patch tokens (M, G*G, feat). No-grad passes run in image chunks."""
        if not torch.is_grad_enabled() and x.shape[0] > self.EVAL_CHUNK:
            return torch.cat([self._encode_chunk(xc, tc) for xc, tc in
                              zip(x.split(self.EVAL_CHUNK), row_tags.split(self.EVAL_CHUNK))])
        return self._encode_chunk(x, row_tags)

    # ------------------------------------------------------------------ forward ---
    def _apply_residual(self, out, base: torch.Tensor | None):
        """Spirit-as-residual: base + res_gate * delta (aux gains "delta" and "base"); identity for every other arm."""
        if not getattr(self, "residual", False):
            if base is not None:
                raise ValueError("base= given but the model was built without residual")
            return out
        if base is None:
            raise ValueError("residual model: pass base= (the frozen indri member's logits, (B, 12))")
        z, aux = out if isinstance(out, tuple) else (out, None)
        zz = base.float() + self.res_gate * z
        if aux is None:
            return zz
        return zz, {**aux, "delta": z, "base": base.float()}

    def forward(self, imgs: torch.Tensor, present: torch.Tensor, centre: torch.Tensor, inplane: torch.Tensor,
                theta: torch.Tensor | None = None, return_aux: bool = False, whole: dict | None = None,
                base: torch.Tensor | None = None):
        """See `_forward_impl`; ``base`` (B, 12) = indri's logits, required iff the model is residual."""
        return self._apply_residual(self._forward_impl(imgs, present, centre, inplane, theta=theta,
                                                       return_aux=return_aux, whole=whole), base)

    def _forward_impl(self, imgs: torch.Tensor, present: torch.Tensor, centre: torch.Tensor, inplane: torch.Tensor,
                      theta: torch.Tensor | None = None, return_aux: bool = False, whole: dict | None = None):
        """imgs (B, P, K, 3, R, R) uint8/float in [0, 255]; present (B, P) bool; centre (B, P, K, 3) mm of each
        triplet's centre slice; inplane (B, P, 3, 3) knee-frame (col, row, slice) unit vectors; theta (B, P, K, 2, 3)
        the augmentation affine (output -> input normalised coords) or None. -> logits (B, 12) [, aux]."""
        b, P = present.shape
        if self.no_crops:
            if whole is None:
                raise ValueError("no_crops model: pass whole=")
            return self._forward_with_whole(None, None, None, 0, 0, None, whole, b, return_aux)
        idx = present.nonzero(as_tuple=False)                       # (N, 2), sorted by study
        if idx.numel() == 0:
            raise RuntimeError("no present crop stack in this batch")
        cnt = present.sum(1)
        if bool((cnt == 0).any()):
            raise RuntimeError("a study in this batch has no present crop stack")
        x = imgs[idx[:, 0], idx[:, 1]]                              # (N, K, 3, R, R)
        n, k = x.shape[:2]
        x = (x.reshape(n * k, *x.shape[2:]).float() / 255.0 - self.px_mean) / self.px_std
        row_tags = self.slot_tags[idx[:, 1]].repeat_interleave(k, 0)
        patch = self.encode(x, row_tags)                            # (N*K, G2, feat)
        g2 = patch.shape[1]
        tok = self.proj(patch)                                      # (N*K, G2, d)

        # geometry: the tissue a patch shows sits at centre + x*(crop/2)*col_axis + y*(crop/2)*row_axis, where
        # (x, y) is the patch centre mapped through the augmentation affine back into the stored crop
        xy = self.patch_xy.unsqueeze(0).expand(n * k, -1, -1)       # (N*K, G2, 2)
        if theta is not None:
            th = theta[idx[:, 0], idx[:, 1]].reshape(n * k, 2, 3).float()
            xy = torch.einsum("mij,mpj->mpi", th[:, :, :2], xy) + th[:, None, :, 2]
        half = self.crop_mm / 2.0
        ip = inplane[idx[:, 0], idx[:, 1]].float().repeat_interleave(k, 0)          # (N*K, 3, 3)
        cen = centre[idx[:, 0], idx[:, 1]].float().reshape(n * k, 3)
        xyz = cen[:, None, :] + half * (xy[..., :1] * ip[:, None, 0] + xy[..., 1:] * ip[:, None, 1])
        comp_row = self.slot_comp[idx[:, 1]].repeat_interleave(k, 0)                  # (N*K,)
        tg = row_tags
        add = (self.comp_emb(comp_row) + self.plane_emb(tg[:, 0]) + self.contrast_emb(tg[:, 1])).unsqueeze(1)
        tok = tok + self.pos_mlp(fourier_xyz(xyz, self.n_freq, self.min_mm, self.max_mm)).to(tok.dtype) \
            + add.to(tok.dtype)

        if self.whole_context:
            if whole is None:
                raise ValueError("this model was built with whole_context: pass whole= (w_imgs, w_present, ...)")
            return self._forward_with_whole(tok, idx, cnt, k, g2, comp_row, whole, b, return_aux)
        if whole is not None:
            raise ValueError("whole= given but the model was built without whole_context")

        # pad to (B, Lmax, d): study s owns cnt[s] * K * G2 consecutive tokens (idx is study-sorted)
        d = tok.shape[-1]
        per = cnt * k * g2
        Lmax = int(per.max())
        flat = tok.reshape(-1, d)
        sid = idx[:, 0].repeat_interleave(k * g2)
        start = torch.cumsum(per, 0) - per
        pos = torch.arange(flat.shape[0], device=flat.device) - start[sid]
        mem = flat.new_zeros(b, Lmax, d)
        mem[sid, pos] = flat
        comp_tok = torch.full((b, Lmax), -1, dtype=torch.long, device=flat.device)
        comp_tok[sid, pos] = comp_row.repeat_interleave(g2)
        valid = comp_tok >= 0
        mem = self.mem_ln(mem)

        nq = self.queries.shape[0]
        bias = self.comp_bias[:, comp_tok.clamp(min=0)].permute(1, 0, 2)              # (B, Q, Lmax)
        bias = bias.masked_fill(~valid.unsqueeze(1), float("-inf"))
        qx = self.queries.unsqueeze(0).expand(b, -1, -1).to(mem.dtype)
        att = None
        for layer in self.layers:
            qx, att = layer(qx, mem, bias)
        h = self.out_ln(qx)
        z = (h * self.head_w.to(h.dtype)).sum(-1) + self.head_b.to(h.dtype)          # (B, Q)

        # Contusion / Fracture: per-compartment top-k mean of per-token logits, max over present compartments
        tl = self.tok_head(mem).float()                                               # (B, Lmax, 2)
        onehot = (comp_tok.unsqueeze(-1) == torch.arange(self.C, device=mem.device))  # (B, Lmax, C)
        scores = tl.unsqueeze(2).expand(-1, -1, self.C, -1).masked_fill(~onehot.unsqueeze(-1), -1e4)
        kk = min(self.maxcomp_topk, Lmax)
        topm = scores.topk(kk, dim=1).values.mean(1)                                  # (B, C, 2)
        has = onehot.any(1)                                                           # (B, C)
        cmax = topm.masked_fill(~has.unsqueeze(-1), -1e4).max(1).values               # (B, 2)
        z = z.float()
        z = z.index_add(1, torch.tensor(self.maxcomp_idx, device=z.device), self.maxcomp_gate * cmax)
        if not return_aux:
            return z
        # attention mass of the LAST layer per (finding, compartment), summed over the study's tokens
        mass = torch.einsum("bql,blc->bqc", att.float(), onehot.float())             # (B, Q, C)
        return z, {"attn_mass": mass, "comp_present": has, "maxcomp_logit": cmax}

    def _whole_tokens(self, whole: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
        """WHOLE (full-FOV) triplets -> tokens (Nw*K, G2, d), study id per row (Nw*K,), K.

        The 336 px slot-cache triplets are resized to the crop resolution (224, antialiased bilinear) so the same
        encoder and 16x16 patch grid apply; geometry is in normalised image coords, so it is resolution-free."""
        present = whole["w_present"].bool()
        widx = present.nonzero(as_tuple=False)
        x = whole["w_imgs"][widx[:, 0], widx[:, 1]]                                  # (Nw, K, 3, H, W)
        nw, k = x.shape[:2]
        x = x.reshape(nw * k, *x.shape[2:]).float()
        if x.shape[-1] != self.whole_img:
            x = F.interpolate(x, size=(self.whole_img, self.whole_img), mode="bilinear", align_corners=False,
                              antialias=True)
        x = (x / 255.0 - self.px_mean) / self.px_std
        tags = self.whole_slot_tags[widx[:, 1]].repeat_interleave(k, 0)
        patch = self.encode(x, tags)
        tok = self.proj(patch)
        xy = self.whole_patch_xy.unsqueeze(0).expand(nw * k, -1, -1)       # == patch_xy when whole_img == img
        th = whole.get("w_theta")
        if th is not None:
            th = th[widx[:, 0], widx[:, 1]].reshape(nw * k, 2, 3).float()
            xy = torch.einsum("mij,mpj->mpi", th[:, :, :2], xy) + th[:, None, :, 2]
        ax = whole["w_axes"][widx[:, 0], widx[:, 1]].float().repeat_interleave(k, 0)  # (Nw*K, 2, 3)
        cen = whole["w_centre"][widx[:, 0], widx[:, 1]].float().reshape(nw * k, 3)
        xyz = cen[:, None, :] + xy[..., :1] * ax[:, None, 0] + xy[..., 1:] * ax[:, None, 1]
        ok = whole["w_ok"][widx[:, 0], widx[:, 1]].bool().repeat_interleave(k, 0)
        posv = self.pos_mlp(fourier_xyz(xyz, self.n_freq, self.min_mm, self.max_mm)) * ok[:, None, None].float()
        add = (self.whole_emb + self.plane_emb(tags[:, 0]) + self.contrast_emb(tags[:, 1])).unsqueeze(1)
        tok = tok + posv.to(tok.dtype) + add.to(tok.dtype)
        return tok, widx[:, 0].repeat_interleave(k), k

    def _forward_with_whole(self, tok, idx, cnt, k, g2, comp_row, whole, b, return_aux):
        """Same aggregator as huia over crop tokens + WHOLE tokens (compartment id C). The max-over-compartments
        read stays over the C anatomical compartments only."""
        wtok, wsid, _ = self._whole_tokens(whole)
        d, wg2 = wtok.shape[-1], wtok.shape[1]
        wct = torch.full((wtok.shape[0] * wg2,), self.C, dtype=torch.long, device=wtok.device)
        if tok is None:                                                               # no_crops control
            flat, sid, ctk = wtok.reshape(-1, d), wsid.repeat_interleave(wg2), wct
        else:
            flat = torch.cat([tok.reshape(-1, d), wtok.reshape(-1, d)])
            sid = torch.cat([idx[:, 0].repeat_interleave(k * g2), wsid.repeat_interleave(wg2)])
            ctk = torch.cat([comp_row.repeat_interleave(g2), wct])
        order = torch.argsort(sid, stable=True)
        flat, sid, ctk = flat[order], sid[order], ctk[order]
        per = torch.bincount(sid, minlength=b)
        Lmax = int(per.max())
        start = torch.cumsum(per, 0) - per
        pos = torch.arange(flat.shape[0], device=flat.device) - start[sid]
        mem = flat.new_zeros(b, Lmax, d)
        mem[sid, pos] = flat
        comp_tok = torch.full((b, Lmax), -1, dtype=torch.long, device=flat.device)
        comp_tok[sid, pos] = ctk
        valid = comp_tok >= 0
        mem = self.mem_ln(mem)
        wcol = self.whole_bias[:, None]
        if bool(self.whole_mask.any()):
            wcol = wcol.masked_fill(self.whole_mask[:, None], float("-inf"))
        table = torch.cat([self.comp_bias, wcol], 1)                                  # (Q, C+1)
        bias = table[:, comp_tok.clamp(min=0)].permute(1, 0, 2)
        bias = bias.masked_fill(~valid.unsqueeze(1), float("-inf"))
        qx = self.queries.unsqueeze(0).expand(b, -1, -1).to(mem.dtype)
        att = None
        for layer in self.layers:
            qx, att = layer(qx, mem, bias)
        h = self.out_ln(qx)
        z = (h * self.head_w.to(h.dtype)).sum(-1) + self.head_b.to(h.dtype)
        onehot = (comp_tok.unsqueeze(-1) == torch.arange(self.C, device=mem.device))
        has = onehot.any(1)
        z = z.float()
        if tok is None:          # no crop compartments: the max-over-compartments read has nothing to read
            cmax = torch.zeros(b, len(self.maxcomp_idx), device=z.device)
        else:
            tl = self.tok_head(mem).float()
            scores = tl.unsqueeze(2).expand(-1, -1, self.C, -1).masked_fill(~onehot.unsqueeze(-1), -1e4)
            kk = min(self.maxcomp_topk, Lmax)
            topm = scores.topk(kk, dim=1).values.mean(1)
            cmax = topm.masked_fill(~has.unsqueeze(-1), -1e4).max(1).values
            z = z.index_add(1, torch.tensor(self.maxcomp_idx, device=z.device), self.maxcomp_gate * cmax)
        if not return_aux:
            return z
        oh7 = (comp_tok.unsqueeze(-1) == torch.arange(self.C + 1, device=mem.device))
        mass = torch.einsum("bql,blc->bqc", att.float(), oh7.float())                 # (B, Q, C+1), WHOLE last
        return z, {"attn_mass": mass, "comp_present": has, "maxcomp_logit": cmax}

    # ------------------------------------------------------------------ multipart (crop-size extensions) ---
    def _grid_xy(self, H: int, W: int, device) -> torch.Tensor:
        """Normalised (x = column, y = row) centres of the (H/ps) x (W/ps) patch grid, align_corners=False."""
        gh, gw = H // self._ps, W // self._ps
        cy = (torch.arange(gh, dtype=torch.float32, device=device) + 0.5) * (2.0 / gh) - 1.0
        cx = (torch.arange(gw, dtype=torch.float32, device=device) + 0.5) * (2.0 / gw) - 1.0
        gy, gx = torch.meshgrid(cy, cx, indexing="ij")
        return torch.stack([gx.flatten(), gy.flatten()], -1)

    def _part_tokens(self, p: int, inp: dict):
        """One part's present stacks -> (flat tokens (T, d), study id (T,), compartment id (T,)) or None."""
        present = inp["present"].bool()
        idx = present.nonzero(as_tuple=False)
        if idx.numel() == 0:
            return None
        x = inp["imgs"][idx[:, 0], idx[:, 1]]                                      # (N, K, 3, H, W)
        n, k, H, W = x.shape[0], x.shape[1], x.shape[-2], x.shape[-1]
        x = (x.reshape(n * k, *x.shape[2:]).float() / 255.0 - self.px_mean) / self.px_std
        tags = getattr(self, f"part_tags_{p}")[idx[:, 1]].repeat_interleave(k, 0)
        tok = self.proj(self.encode(x, tags))                                       # (N*K, G2, d)
        g2 = tok.shape[1]
        xy = self._grid_xy(H, W, tok.device).unsqueeze(0).expand(n * k, -1, -1)
        th = inp.get("theta")
        if th is not None:
            th = th[idx[:, 0], idx[:, 1]].reshape(n * k, 2, 3).float()
            xy = torch.einsum("mij,mpj->mpi", th[:, :, :2], xy) + th[:, None, :, 2]
        half = inp["half"][idx[:, 0], idx[:, 1]].float().repeat_interleave(k, 0)  # (N*K, 2) = (w/2, h/2) mm
        ip = inp["inplane"][idx[:, 0], idx[:, 1]].float().repeat_interleave(k, 0)
        cen = inp["centre"][idx[:, 0], idx[:, 1]].float().reshape(n * k, 3)
        xyz = cen[:, None, :] + (xy[..., :1] * half[:, None, :1]) * ip[:, None, 0] \
            + (xy[..., 1:] * half[:, None, 1:]) * ip[:, None, 1]
        comp_row = getattr(self, f"part_comp_{p}")[idx[:, 1]].repeat_interleave(k, 0)
        add = (self.comp_emb(comp_row) + self.plane_emb(tags[:, 0]) + self.contrast_emb(tags[:, 1])
               + self.scale_emb[int(self.part_specs[p]["scale"])]).unsqueeze(1)
        tok = tok + self.pos_mlp(fourier_xyz(xyz, self.n_freq, self.min_mm, self.max_mm)).to(tok.dtype) \
            + add.to(tok.dtype)
        d = tok.shape[-1]
        return tok.reshape(-1, d), idx[:, 0].repeat_interleave(k * g2), comp_row.repeat_interleave(g2)

    def forward_multi(self, parts_in: list[dict], whole: dict | None = None, return_aux: bool = False,
                      base: torch.Tensor | None = None):
        """See `_forward_multi_impl`; ``base`` (B, 12) = indri's logits, required iff the model is residual."""
        return self._apply_residual(self._forward_multi_impl(parts_in, whole=whole, return_aux=return_aux), base)

    def _forward_multi_impl(self, parts_in: list[dict], whole: dict | None = None, return_aux: bool = False):
        """Multipart forward. parts_in[p]: imgs (B, P_p, K, 3, H_p, W_p), present (B, P_p), centre (B, P_p, K, 3),
        inplane (B, P_p, 3, 3), half (B, P_p, 2) mm, optional theta (B, P_p, K, 2, 3). Every part goes through the
        ONE encoder (dynamic pos-embed for non-native shapes); tokens = proj + Fourier(XYZ) + compartment + plane +
        contrast + scale embeddings; the aggregator and the Contusion/Fracture max-over-compartments read run over
        all compartments of all parts (a compartment seen at two scales is one compartment), plus WHOLE if built."""
        if not self.multi:
            raise ValueError("forward_multi needs a model built with parts=")
        if len(parts_in) != len(self.part_specs):
            raise ValueError(f"{len(parts_in)} part inputs for {len(self.part_specs)} parts")
        b = parts_in[0]["present"].shape[0]
        flats, sids, ctks = [], [], []
        for p, inp in enumerate(parts_in):
            r = self._part_tokens(p, inp)
            if r is not None:
                flats.append(r[0]); sids.append(r[1]); ctks.append(r[2])
        if not flats:
            raise RuntimeError("no present crop stack in this batch")
        if bool((torch.bincount(torch.cat(sids), minlength=b) == 0).any()):
            raise RuntimeError("a study in this batch has no present crop stack")
        if self.whole_context:
            if whole is None:
                raise ValueError("this model was built with whole_context: pass whole=")
            wtok, wsid, _ = self._whole_tokens(whole)
            wg2 = wtok.shape[1]
            flats.append(wtok.reshape(-1, wtok.shape[-1])); sids.append(wsid.repeat_interleave(wg2))
            ctks.append(torch.full((wtok.shape[0] * wg2,), self.C, dtype=torch.long, device=wtok.device))
        elif whole is not None:
            raise ValueError("whole= given but the model was built without whole_context")
        flat, sid, ctk = torch.cat(flats), torch.cat(sids), torch.cat(ctks)
        order = torch.argsort(sid, stable=True)
        flat, sid, ctk = flat[order], sid[order], ctk[order]
        per = torch.bincount(sid, minlength=b)
        Lmax = int(per.max())
        start = torch.cumsum(per, 0) - per
        pos = torch.arange(flat.shape[0], device=flat.device) - start[sid]
        d = flat.shape[-1]
        mem = flat.new_zeros(b, Lmax, d)
        mem[sid, pos] = flat
        comp_tok = torch.full((b, Lmax), -1, dtype=torch.long, device=flat.device)
        comp_tok[sid, pos] = ctk
        valid = comp_tok >= 0
        mem = self.mem_ln(mem)
        table = self.comp_bias
        if self.whole_context:
            wcol = self.whole_bias[:, None]
            if bool(self.whole_mask.any()):
                wcol = wcol.masked_fill(self.whole_mask[:, None], float("-inf"))
            table = torch.cat([self.comp_bias, wcol], 1)
        bias = table[:, comp_tok.clamp(min=0)].permute(1, 0, 2)
        bias = bias.masked_fill(~valid.unsqueeze(1), float("-inf"))
        qx = self.queries.unsqueeze(0).expand(b, -1, -1).to(mem.dtype)
        att = None
        for layer in self.layers:
            qx, att = layer(qx, mem, bias)
        h = self.out_ln(qx)
        z = ((h * self.head_w.to(h.dtype)).sum(-1) + self.head_b.to(h.dtype)).float()
        onehot = (comp_tok.unsqueeze(-1) == torch.arange(self.C, device=mem.device))
        has = onehot.any(1)
        tl = self.tok_head(mem).float()
        scores = tl.unsqueeze(2).expand(-1, -1, self.C, -1).masked_fill(~onehot.unsqueeze(-1), -1e4)
        topm = scores.topk(min(self.maxcomp_topk, Lmax), dim=1).values.mean(1)
        cmax = topm.masked_fill(~has.unsqueeze(-1), -1e4).max(1).values
        z = z.index_add(1, torch.tensor(self.maxcomp_idx, device=z.device), self.maxcomp_gate * cmax)
        if not return_aux:
            return z
        nc = self.C + (1 if self.whole_context else 0)
        oh = (comp_tok.unsqueeze(-1) == torch.arange(nc, device=mem.device))
        mass = torch.einsum("bql,blc->bqc", att.float(), oh.float())
        return z, {"attn_mass": mass, "comp_present": has, "maxcomp_logit": cmax}

    # ------------------------------------------------------------------ optimizer groups ---
    def param_groups(self, lr_encoder: float, lr_new: float, weight_decay: float, flora_lr: float | None,
                     flora_lr_ratio: float, res_gate_lr_mult: float = 1.0) -> list[dict]:
        """res_gate_lr_mult != 1 (residual arms only): res_gate moves out of new_nd into its own LAST group
        "res_gate" at lr_new * mult, no weight decay. 1 = the earlier group layout exactly (optimizer state/resume)."""
        split_gate = float(res_gate_lr_mult) != 1.0
        if split_gate and not getattr(self, "residual", False):
            raise ValueError("res_gate_lr_mult needs a residual model")
        enc = [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad]
        groups = []
        if flora_lr is not None:
            fa = [p for n, p in enc if n.endswith("flora_A")]
            fb = [p for n, p in enc if n.endswith(("flora_Bp", "flora_Bc"))]
            groups += [{"params": fa, "lr": flora_lr, "weight_decay": weight_decay, "name": "flora_A"},
                       {"params": fb, "lr": flora_lr * flora_lr_ratio, "weight_decay": weight_decay,
                        "name": "flora_B"}]
            enc = [(n, p) for n, p in enc if ".flora_" not in n]
        groups.append({"params": [p for _, p in enc], "lr": lr_encoder, "weight_decay": weight_decay,
                       "name": "encoder"})
        new, nd = [], []
        no_decay_names = {"queries", "comp_bias", "maxcomp_gate", "head_b", "whole_emb", "whole_bias", "scale_emb"}
        for n, p in self.named_parameters():
            if n.startswith("encoder.") or not p.requires_grad or (split_gate and n == "res_gate"):
                continue
            (nd if (p.ndim <= 1 or n in no_decay_names or n.endswith("_emb.weight")) else new).append(p)
        groups += [{"params": new, "lr": lr_new, "weight_decay": weight_decay, "name": "new"},
                   {"params": nd, "lr": lr_new, "weight_decay": 0.0, "name": "new_nd"}]
        if split_gate:
            groups.append({"params": [self.res_gate], "lr": lr_new * float(res_gate_lr_mult), "weight_decay": 0.0,
                           "name": "res_gate"})
        return [g for g in groups if g["params"]]


def build_spirit_model(cfg: dict, pretrained: bool = True) -> SpiritNet:
    """Rebuild a SpiritNet from the `spirit` block saved in best.pt (architecture + adapters), weights not loaded."""
    from .data import CropMeta, MultiCropMeta
    if "crop_parts" in cfg:                                   # multipart view (crop-size extensions)
        meta = MultiCropMeta.from_dict(cfg["crop_parts"])
        m = SpiritNet(meta.compartments, meta.slot_comp(0), meta.parts[0].meta.slot_tags(),
                      meta.parts[0].meta.crop_mm, img=meta.parts[0].H, backbone=cfg["backbone"],
                      pretrained=pretrained, **cfg["model_kwargs"], parts=meta.model_parts(),
                      **({"whole_slots": cfg["whole"]["slots"]} if cfg.get("whole") else {}))
    else:
        meta = CropMeta.from_dict(cfg["crop_meta"])
        m = SpiritNet(meta.compartments, meta.slot_comp(), meta.slot_tags(), meta.crop_mm, img=meta.R,
                      backbone=cfg["backbone"], pretrained=pretrained, **cfg["model_kwargs"],
                      **({"whole_slots": cfg["whole"]["slots"]} if cfg.get("whole") else {}))
    m.crop_meta = meta
    if cfg.get("unfreeze_last", 0) > 0:
        m.unfreeze_last(int(cfg["unfreeze_last"]))
    fl = cfg.get("factor_lora")
    if fl:
        m.apply_factor_lora(int(cfg["unfreeze_last"]), int(fl["r"]), float(fl["alpha"]),
                            tuple(x for x in fl["targets"].split(",") if x))
    return m


def load_spirit_checkpoint(path, device="cpu", pretrained: bool = False) -> tuple[SpiritNet, dict]:
    """best.pt -> (model in eval mode with weights loaded strictly, the saved spirit config)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = st["spirit"]
    m = build_spirit_model(cfg, pretrained=pretrained)
    m.load_state_dict(st["model"], strict=True)
    return m.to(device).eval(), cfg


@torch.no_grad()
def predict_study_crops(model: SpiritNet, crops_dict: dict, k_eval: int, meta=None,
                        whole: dict | None = None, whole_k: int | None = None,
                        base_logits: np.ndarray | None = None) -> np.ndarray:
    """Deploy entry: one study's crop arrays (the keys `spirit.crops.build_study_crops` returns: crops (C,J,S,R,R)
    uint8, mask (C,J,S), centre_mm (C,J,S,3), inplane (C,J,3,3); extra keys ignored) -> probabilities (12,).

    Uses the trainer's deterministic eval sampling (`spirit.data.sample_study`, train=False), fp32. A study with no
    present crop stack returns 0.5 for every finding (no information) - the caller should count those.

    ``whole`` (required iff the model has whole_context, i.e. piopio): the study's 2D slot-cache row and its
    geometry, keys imgs (6, 24, 336, 336) uint8 (= `rsna_baseline.data.build_cache` output row, the same decode as
    `cache/dualstage_24sl_336px`), mask (6,), nd (6,) (n_distinct, `cache_memmap.series_n_distinct` rule), centre_mm
    (6, 24, 3), axes (6, 2, 3), geo_ok (6,) (from `spirit.data.whole_geometry` on the chunk's
    `dualstage.xview_deploy.geometry_for_chunk`, exactly as indri's deploy builds its token geometry).
    ``whole_k``: WHOLE triplets per slot (None = k_eval; a guina-type model saves its selection value as
    cfg["whole_k_eval"]). A no_crops (kiwa) model ignores the crop arrays (pass the study's crop dict anyway).
    ``base_logits`` (12,) (required iff the model is residual): the frozen indri member's LOGITS for this study at
    the base k (`spirit.residual.indri_logits` on the study's 2D slot row; cfg["residual"] names the checkpoint and k).
    A residual study with no present crop stack returns sigmoid(base_logits) (indri alone), not 0.5.
    """
    if getattr(model, "residual", False) != (base_logits is not None):
        raise ValueError("base_logits= is required for a residual model and refused otherwise")
    from .data import CropMeta, sample_study, sample_whole
    if getattr(model, "whole_context", False) != (whole is not None):
        raise ValueError("whole= is required for a whole_context (piopio) model and refused otherwise")
    if getattr(model, "multi", False):
        return _predict_study_parts(model, crops_dict, k_eval, meta, whole, whole_k, base_logits)
    if meta is None:
        meta = model.crop_meta if hasattr(model, "crop_meta") else None
    if meta is None:
        raise ValueError("pass meta= (CropMeta) or set model.crop_meta")
    if isinstance(meta, dict):
        meta = CropMeta.from_dict(meta)
    s = sample_study(crops_dict, meta, int(k_eval), False, None)
    if not s["present"].any() and not getattr(model, "no_crops", False):
        if base_logits is not None:
            return (1.0 / (1.0 + np.exp(-np.asarray(base_logits, np.float64)))).astype(np.float32)
        return np.full(len(TARGETS), 0.5, np.float32)
    dev = model.px_mean.device
    was = model.training
    model.eval()
    kw = {}
    if whole is not None:
        sw = sample_whole(whole, int(whole_k if whole_k is not None else k_eval), False, None)
        kw["whole"] = {k_: torch.from_numpy(v[None]).to(dev) for k_, v in sw.items()}
    z = model(torch.from_numpy(s["imgs"][None]).to(dev), torch.from_numpy(s["present"][None]).to(dev),
              torch.from_numpy(s["centre"][None]).to(dev), torch.from_numpy(s["inplane"][None]).to(dev), **kw,
              **({"base": torch.as_tensor(np.asarray(base_logits, np.float32)[None]).to(dev)}
                 if base_logits is not None else {}))
    model.train(was)
    return torch.sigmoid(z.float())[0].cpu().numpy()


@torch.no_grad()
def _predict_study_parts(model: SpiritNet, parts_list, k_eval: int, meta=None, whole: dict | None = None,
                         whole_k: int | None = None, base_logits: np.ndarray | None = None) -> np.ndarray:
    """Multipart deploy: ``parts_list`` = one dict per part in the model's part order (the v2jl builder's
    `build_study_crops(localise="jointline")` output for a referenced v2jl part, `spirit.crops.build_study_part`
    output for a built part, passing that study's v2jl info["windows"] and jl[0] so intensities and localisation
    match training)."""
    from .data import MultiCropMeta, sample_part, sample_whole
    meta = meta if meta is not None else getattr(model, "crop_meta", None)
    if isinstance(meta, dict):
        meta = MultiCropMeta.from_dict(meta)
    if not isinstance(meta, MultiCropMeta) or len(parts_list) != len(meta.parts):
        raise ValueError("multipart model: pass one crop dict per part and a MultiCropMeta")
    ss = [sample_part(st, pm, int(k_eval), False, None) for st, pm in zip(parts_list, meta.parts)]
    if not any(s_["present"].any() for s_ in ss):
        if base_logits is not None:
            return (1.0 / (1.0 + np.exp(-np.asarray(base_logits, np.float64)))).astype(np.float32)
        return np.full(len(TARGETS), 0.5, np.float32)
    dev = model.px_mean.device
    was = model.training
    model.eval()
    pin = [{k_: torch.from_numpy(v[None]).to(dev) for k_, v in s_.items()} for s_ in ss]
    kw = {}
    if whole is not None:
        sw = sample_whole(whole, int(whole_k if whole_k is not None else k_eval), False, None)
        kw["whole"] = {k_: torch.from_numpy(v[None]).to(dev) for k_, v in sw.items()}
    if base_logits is not None:
        kw["base"] = torch.as_tensor(np.asarray(base_logits, np.float32)[None]).to(dev)
    z = model.forward_multi(pin, **kw)
    model.train(was)
    return torch.sigmoid(z.float())[0].cpu().numpy()
