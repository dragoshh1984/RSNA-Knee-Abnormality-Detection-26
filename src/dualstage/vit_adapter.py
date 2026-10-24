"""ViT-Adapter (Chen et al., ICLR 2023, arXiv 2205.08534), minimal form for the DINOv2 patch-token arms.

What it adds: a light convolutional **Spatial Prior Module** (SPM) on the input image, and **interactions** between
the SPM features and the ViT tokens at a few block boundaries:

  * injector  (before block b_i):  patch += gamma_i * Attn(q = LN(patch), kv = LN(c))      gamma_i = 0 at init
  * extractor (end of group i):    c     += Attn(q = LN(c), kv = LN(patch));  c += ConvFFN(LN(c))

The output is the ViT's own token sequence (same grid, same prefix tokens), so every readout and the xview
per-token geometry are unchanged. With every gamma at 0 the encoder output equals plain DINOv2 to the bit.

Deliberate simplifications versus the paper, and why:

1. **No deformable attention** (MultiScaleDeformableAttention is a custom CUDA op we do not ship). The property of
   deformable attention that matters here is LOCALITY: each query samples a few points around its own reference
   location. That is kept exactly by a **3x3 neighbourhood cross-attention on a map aligned to the patch grid**:
   9 fixed sampling points per query instead of 4 learned offsets per level, plus a learned per-head bias over the 9
   offsets (zero-init) so a head can still prefer a direction. Global multi-head attention was rejected: SPM keys carry
   no position, so at init a global softmax is a bag of features with no spatial meaning, and its cost is P x P.
2. **One grid-aligned map instead of a 3-level pyramid.** The paper's c2/c3/c4 (1/8, 1/16, 1/32) exist to feed a dense
   decoder; our readout consumes only the 24x24 token grid. The 1/8 conv map is resized to 2x the grid and folded into
   the grid by space-to-depth (each token cell keeps its 2x2 sub-cells' fine detail explicitly), the 1/16 map is resized
   to the grid, and a 1x1 conv fuses both. Bilinear resampling with align_corners=False maps pixel centres exactly
   (336 px: 42 px at stride 8 -> 48 cells of 7 px; 21 at stride 16 -> 24 cells of 14 px), which is what deformable
   attention's bilinear sampling would do anyway.
3. **GroupNorm, not BatchNorm** in the SPM: per-sample statistics, so eval scores do not depend on batch composition
   (the Kaggle batch=2 fix and eval chunking rely on that) and training batches -- a few studies' highly correlated
   slices -- cannot skew running statistics.
4. **No extractor after the last group**: its output would feed nothing (our output is the ViT tokens only), so it
   would be dead parameters.

The neighbourhood attention is computed as 9 shifted dot products on a padded map rather than with ``F.unfold``: the
shifted keys/values are VIEWS of one padded tensor, so backward saves ~1x the key/value memory instead of 9x.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_BLOCKS = (0, 3, 6, 9)
DEFAULT_DIM = 256
DEFAULT_HEADS = 8
DEFAULT_WIN = 3
DEFAULT_SEED = 2033


def normalise_cfg(cfg: dict | None, n_blocks: int) -> dict:
    """Fill defaults and validate. The returned dict is what travels in best.pt (``vit_adapter``)."""
    cfg = dict(cfg or {})
    blocks = cfg.get("blocks", DEFAULT_BLOCKS)
    if isinstance(blocks, str):
        blocks = [int(b) for b in blocks.split(",") if b.strip()]
    blocks = [int(b) for b in blocks]
    if not blocks or sorted(set(blocks)) != blocks:
        raise ValueError(f"vit_adapter blocks must be strictly increasing and non-empty, got {blocks}")
    if blocks[0] < 0 or blocks[-1] >= n_blocks:
        raise ValueError(f"vit_adapter blocks {blocks} outside 0..{n_blocks - 1}")
    out = {"blocks": blocks, "dim": int(cfg.get("dim", DEFAULT_DIM)), "heads": int(cfg.get("heads", DEFAULT_HEADS)),
           "win": int(cfg.get("win", DEFAULT_WIN)), "seed": int(cfg.get("seed", DEFAULT_SEED))}
    if out["dim"] % out["heads"]:
        raise ValueError(f"vit_adapter dim {out['dim']} not divisible by heads {out['heads']}")
    if out["win"] < 1 or out["win"] % 2 == 0:
        raise ValueError(f"vit_adapter win must be odd and >= 1, got {out['win']}")
    unknown = set(cfg) - set(out)
    if unknown:
        raise ValueError(f"unknown vit_adapter keys {sorted(unknown)}")
    return out


def _conv_gn(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class SpatialPriorModule(nn.Module):
    """Four stride-2 3x3 convs (an "early convolutions" stem, Xiao et al. 2021) -> one map aligned to the token grid.

    ``x`` (N, 3, H, W), the encoder's normalised input -> (N, grid*grid, dim).
    """

    def __init__(self, dim: int, grid: int, widths: tuple[int, int, int, int] = (32, 64, 128, 256)) -> None:
        super().__init__()
        w1, w2, w3, w4 = widths
        self.grid = int(grid)
        self.s2, self.s4 = _conv_gn(3, w1, 2), _conv_gn(w1, w2, 2)
        self.s8, self.s16 = _conv_gn(w2, w3, 2), _conv_gn(w3, w4, 2)
        self.fuse = nn.Conv2d(4 * w3 + w4, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.grid
        c8 = self.s8(self.s4(self.s2(x)))
        c16 = self.s16(c8)
        fine = F.pixel_unshuffle(F.interpolate(c8, size=(2 * g, 2 * g), mode="bilinear", align_corners=False), 2)
        coarse = c16 if c16.shape[-1] == g and c16.shape[-2] == g else \
            F.interpolate(c16, size=(g, g), mode="bilinear", align_corners=False)
        c = self.fuse(torch.cat([fine, coarse], dim=1))                 # (N, dim, g, g)
        return c.flatten(2).transpose(1, 2)                            # (N, P, dim)


class LocalCrossAttention(nn.Module):
    """Multi-head cross-attention where query cell (i, j) attends to the win x win key cells around (i, j).

    Queries and keys live on the SAME grid (P = grid^2 tokens, row-major). Out-of-image neighbours are masked.
    """

    def __init__(self, d_q: int, d_kv: int, dim: int, heads: int, d_out: int, grid: int, win: int = 3) -> None:
        super().__init__()
        self.h, self.hd, self.grid, self.win = heads, dim // heads, int(grid), int(win)
        self.q = nn.Linear(d_q, dim)
        self.k = nn.Linear(d_kv, dim)
        self.v = nn.Linear(d_kv, dim)
        self.o = nn.Linear(dim, d_out)
        self.rel_bias = nn.Parameter(torch.zeros(heads, win * win))      # per-head preference over the offsets
        g, r = self.grid, win // 2
        ones = F.pad(torch.ones(1, 1, g, g), (r, r, r, r))
        valid = torch.stack([ones[0, 0, dy:dy + g, dx:dx + g] > 0 for dy in range(win) for dx in range(win)])
        self.register_buffer("valid", valid, persistent=False)        # (win^2, g, g); not in the state dict

    def _grid_heads(self, t: torch.Tensor) -> torch.Tensor:
        n = t.shape[0]
        return t.transpose(1, 2).reshape(n, self.h, self.hd, self.grid, self.grid)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        n, p, _ = q_in.shape
        if p != self.grid * self.grid or kv_in.shape[1] != p:
            raise ValueError(f"local attention expects {self.grid}^2 tokens on both sides, got {p} / {kv_in.shape[1]}")
        g, r, w = self.grid, self.win // 2, self.win
        q = self._grid_heads(self.q(q_in)) * (self.hd ** -0.5)        # (N, h, hd, g, g)
        kp = F.pad(self._grid_heads(self.k(kv_in)), (r, r, r, r))
        vp = F.pad(self._grid_heads(self.v(kv_in)), (r, r, r, r))
        offs = [(dy, dx) for dy in range(w) for dx in range(w)]
        logits = torch.stack([(q * kp[..., dy:dy + g, dx:dx + g]).sum(2) for dy, dx in offs], dim=2)  # (N,h,w2,g,g)
        logits = logits + self.rel_bias.to(logits.dtype)[None, :, :, None, None]
        logits = logits.masked_fill(~self.valid[None, None], float("-inf"))
        a = logits.float().softmax(dim=2).to(q.dtype)
        out = a[:, :, 0:1] * vp[..., 0:g, 0:g]
        for o, (dy, dx) in enumerate(offs[1:], start=1):
            out = out + a[:, :, o:o + 1] * vp[..., dy:dy + g, dx:dx + g]
        out = out.reshape(n, self.h * self.hd, p).transpose(1, 2)      # (N, P, dim)
        return self.o(out)


class Injector(nn.Module):
    """patch += gamma * LocalAttn(LN(patch) -> LN(c)); gamma per channel, ZERO at init (step 0 == plain ViT)."""

    def __init__(self, d_vit: int, dim: int, heads: int, grid: int, win: int) -> None:
        super().__init__()
        self.ln_q, self.ln_kv = nn.LayerNorm(d_vit), nn.LayerNorm(dim)
        self.attn = LocalCrossAttention(d_vit, dim, dim, heads, d_vit, grid, win)
        self.gamma = nn.Parameter(torch.zeros(d_vit))
        self.last_rel: torch.Tensor | None = None    # ||gamma * inj|| / ||patch|| of the last training forward

    def forward(self, patch: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        inj = self.gamma.to(patch.dtype) * self.attn(self.ln_q(patch), self.ln_kv(c)).to(patch.dtype)
        if self.training:
            with torch.no_grad():                        # a detached tensor, no host sync; read once per epoch
                self.last_rel = inj.float().norm() / patch.float().norm().clamp_min(1e-6)
        return patch + inj


class ConvFFN(nn.Module):
    """Linear -> 3x3 depthwise conv on the grid -> GELU -> Linear (the paper's extractor FFN, ratio 0.25)."""

    def __init__(self, dim: int, hidden: int, grid: int) -> None:
        super().__init__()
        self.grid = int(grid)
        self.fc1 = nn.Linear(dim, hidden)
        self.dw = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, p, _ = x.shape
        h = self.fc1(x).transpose(1, 2).reshape(n, -1, self.grid, self.grid)
        h = F.gelu(self.dw(h)).flatten(2).transpose(1, 2)
        return self.fc2(h)


class Extractor(nn.Module):
    """c += LocalAttn(LN(c) -> LN(patch)); c += ConvFFN(LN(c))."""

    def __init__(self, d_vit: int, dim: int, heads: int, grid: int, win: int, ffn_ratio: float = 0.25) -> None:
        super().__init__()
        self.ln_q, self.ln_kv = nn.LayerNorm(dim), nn.LayerNorm(d_vit)
        self.attn = LocalCrossAttention(dim, d_vit, dim, heads, dim, grid, win)
        self.ln_ffn = nn.LayerNorm(dim)
        self.ffn = ConvFFN(dim, max(1, int(dim * ffn_ratio)), grid)

    def forward(self, c: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
        c = c + self.attn(self.ln_q(c), self.ln_kv(patch)).to(c.dtype)
        return c + self.ffn(self.ln_ffn(c)).to(c.dtype)


class ViTAdapter(nn.Module):
    """SPM + one injector before each of ``blocks`` + one extractor at the end of every group but the last.

    Group i = blocks[i] .. blocks[i+1]-1 (the last group runs to the end). The encoder loop calls
    ``inject(i, ...)`` before block ``blocks[i]`` and ``extract(i, ...)`` after block ``blocks[i+1] - 1``.
    """

    def __init__(self, d_vit: int, grid: int, n_blocks: int, cfg: dict) -> None:
        super().__init__()
        cfg = normalise_cfg(cfg, n_blocks)
        self.cfg = cfg
        dim, heads, win, blocks = cfg["dim"], cfg["heads"], cfg["win"], cfg["blocks"]
        self.spm = SpatialPriorModule(dim, grid)
        self.injectors = nn.ModuleList([Injector(d_vit, dim, heads, grid, win) for _ in blocks])
        self.extractors = nn.ModuleList([Extractor(d_vit, dim, heads, grid, win) for _ in blocks[:-1]])
        self.inject_at = {b: i for i, b in enumerate(blocks)}                       # block index -> injector
        self.extract_after = {blocks[i + 1] - 1: i for i in range(len(blocks) - 1)}  # block index -> extractor

    def diagnostics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        with torch.no_grad():
            for i, inj in enumerate(self.injectors):
                b = self.cfg["blocks"][i]
                out[f"vita_gamma_rms_b{b}"] = float(inj.gamma.float().pow(2).mean().sqrt())
                if inj.last_rel is not None:
                    out[f"vita_inj_rel_b{b}"] = float(inj.last_rel)
        return out


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


__all__ = ["ViTAdapter", "normalise_cfg", "param_count", "DEFAULT_BLOCKS", "DEFAULT_DIM"]
