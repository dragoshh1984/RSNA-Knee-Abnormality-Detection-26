"""V-JEPA 2 ViT-L as a study-level backbone: window-MIL over its 3D tokens, or the mean-probe head.

WHY. V-JEPA 2 is the one encoder we have whose TOKENS are volumetric: its patch embed is a
2x16x16 tubelet, so every one of the 2,048 tokens of a 16-frame clip already spans two adjacent
frames, and all 24 blocks attend across depth. Used frozen with every token averaged into one
vector, it still passed Gate #0 against `wmil-mlp` (residual R2 +0.03 vs <=0 shuffled; blend
+0.006). That average throws away exactly the 3D structure the model computed. Three separate
attempts to add depth structure AFTER a 2D encoder (learned GRU, fixed z-priors, GRU on top of the
trained model) all came back null, which points at the representation, not the aggregator.

Two heads, one encoder wrapper:
  * WindowMILHead  -- the aggregation that took the LB from 0.923 to 0.942, unchanged: score
                      every token, top-k mean of token PROBABILITIES per series, MAX over present
                      series. Same proj / slot_emb / meta_mlp / WindowHead pieces as StudyNetV2.
  * MeanProbeHead  -- the Gate #0 linear probe as a module (standardise + linear on
                      [6 slots x mean token] + presence), initialisable from the exported fold
                      probe so a warm start begins EXACTLY at the probe's score.

PREPROCESSING is byte-for-byte `scripts/embed_vjepa.py`: 16 of the 24 cached slices, equispaced;
/255; bilinear 336->256; grey repeated to 3 channels; ImageNet mean/std. The shipped path must be
the scored path, and the token cache and the on-the-fly path share this one function.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .window_mil import WindowHead, max_over_series, topk_prob_pool

REPO = "facebook/vjepa2-vitl-fpc64-256"
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
N_FRAMES, RES, D_TOK = 16, 256, 1024
N_TOK = (N_FRAMES // 2) * (RES // 16) ** 2          # 8 depth positions x 16x16 = 2,048


def frame_index(n_sl: int, n_frames: int = N_FRAMES) -> np.ndarray:
    return np.linspace(0, n_sl - 1, n_frames).round().astype(int)


def _run_block(block: nn.Module, h: torch.Tensor) -> torch.Tensor:
    return block(h, None)[0]


class VJepaEncoder(nn.Module):
    """The V-JEPA 2 encoder with the predictor dropped and the last ``unfreeze_last`` blocks (and
    the final LayerNorm) trainable. Frozen blocks run under no_grad so their activations are never
    kept; trainable blocks are optionally gradient-checkpointed."""

    def __init__(self, path: str = REPO, unfreeze_last: int = 0, grad_ckpt: bool = True) -> None:
        super().__init__()
        from transformers import AutoModel
        try:
            full = AutoModel.from_pretrained(path, attn_implementation="sdpa")
        except (TypeError, ValueError):
            full = AutoModel.from_pretrained(path)
        self.enc = full.encoder
        del full                                            # the predictor is pretraining-only
        self.n_layers = len(self.enc.layer)
        self.unfreeze_last = int(unfreeze_last)
        self.grad_ckpt = bool(grad_ckpt)
        if not 0 <= self.unfreeze_last <= self.n_layers:
            raise ValueError(f"unfreeze_last {unfreeze_last} outside 0..{self.n_layers}")
        for q in self.enc.parameters():
            q.requires_grad = False
        if self.unfreeze_last > 0:
            for blk in self.enc.layer[self.n_layers - self.unfreeze_last:]:
                for q in blk.parameters():
                    q.requires_grad = True
            for q in self.enc.layernorm.parameters():
                q.requires_grad = True
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 1, 3, 1, 1), persistent=False)

    def clips(self, stack: torch.Tensor) -> torch.Tensor:
        """(N, n_slices, H, W) uint8/float 0-255 -> (N, 16, 3, 256, 256) normalised."""
        fidx = torch.as_tensor(frame_index(stack.shape[1]), device=stack.device)
        x = stack.index_select(1, fidx).float().div_(255)
        x = F.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)
        x = x.unsqueeze(2).expand(-1, -1, 3, -1, -1)
        return (x - self.mean) / self.std

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """(N, 16, 3, 256, 256) -> (N, 2048, 1024), mirroring VJEPA2Encoder.forward exactly."""
        train_part = self.unfreeze_last > 0 and torch.is_grad_enabled()
        split = self.n_layers - self.unfreeze_last if train_part else self.n_layers
        with torch.no_grad():
            h = self.enc.embeddings(clips)
            for blk in self.enc.layer[:split]:
                h = _run_block(blk, h)
        if not train_part:
            with torch.no_grad():
                return self.enc.layernorm(h)
        for blk in self.enc.layer[split:]:
            h = (checkpoint(_run_block, blk, h, use_reentrant=False) if self.grad_ckpt
                 else _run_block(blk, h))
        return self.enc.layernorm(h)

    def trainable_state(self) -> dict:
        names = {n for n, q in self.named_parameters() if q.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}


class WindowMILHead(nn.Module):
    """StudyNetV2's window-MIL path on V-JEPA tokens: proj -> +slot_emb -> +meta_mlp -> dropout ->
    per-token scorer -> top-k mean of token probabilities per series -> MAX over present series."""

    def __init__(self, n_target: int = 12, n_slot: int = 6, d_model: int = 256, n_meta: int = 4,
                 use_meta: bool = True, kind: str = "mlp", topk: int = 24) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(D_TOK), nn.Linear(D_TOK, d_model), nn.GELU())
        self.slot_emb = nn.Parameter(torch.randn(n_slot, d_model) * 0.02)
        self.meta_mlp = (nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(), nn.Linear(64, d_model))
                         if use_meta else None)
        self.drop = nn.Dropout(0.2)
        self.win_head = WindowHead(d_model, n_target, n_slot, kind=kind)
        self.topk, self.n_target = int(topk), n_target

    def forward(self, tok, idx, present, meta=None, return_aux: bool = False):
        b, s = present.shape
        w = self.proj(tok)
        slot = idx[:, 1]
        w = w + self.slot_emb[slot].unsqueeze(1)
        if self.meta_mlp is not None and meta is not None:
            w = w + self.meta_mlp(meta[idx[:, 0], idx[:, 1]].to(w.dtype)).unsqueeze(1)
        w = self.drop(w)
        win_logits = self.win_head(w, slot)                         # (N, 2048, T)
        series_p = topk_prob_pool(win_logits, self.topk)            # (N, T) fp32
        pt = series_p.new_zeros(b, s, self.n_target)
        pt[idx[:, 0], idx[:, 1]] = series_p
        out = max_over_series(pt, present)
        return (out, {"window_logits": win_logits.detach()}) if return_aux else out


class MeanProbeHead(nn.Module):
    """The Gate #0 probe as a module. With ``probe_npz`` it starts BIT-FOR-BIT as that fold's
    exported logistic probe; runs in fp32 regardless of autocast, as the probe was fitted."""

    def __init__(self, n_target: int = 12, n_slot: int = 6, probe_npz: str | None = None) -> None:
        super().__init__()
        d = n_slot * D_TOK + n_slot
        self.n_slot = n_slot
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.lin = nn.Linear(d, n_target)
        if probe_npz is not None:
            z = np.load(probe_npz)
            if z["coef"].shape != (n_target, d):
                raise ValueError(f"probe {probe_npz} coef {z['coef'].shape} != {(n_target, d)}")
            self.mu.copy_(torch.from_numpy(z["mean"])); self.sd.copy_(torch.from_numpy(z["scale"]))
            with torch.no_grad():
                self.lin.weight.copy_(torch.from_numpy(z["coef"]))
                self.lin.bias.copy_(torch.from_numpy(z["intercept"]))

    def forward(self, tok, idx, present, meta=None, return_aux: bool = False):
        with torch.autocast("cuda", enabled=False):
            b, s = present.shape
            m = tok.float().mean(1)                                 # (N, 1024)
            feat = m.new_zeros(b, s, D_TOK)
            feat[idx[:, 0], idx[:, 1]] = m
            x = torch.cat([feat.reshape(b, -1), present.float()], 1)
            out = self.lin((x - self.mu) / self.sd)
        return (out, {}) if return_aux else out
