"""TIPSv2 vision encoder behind the timm-ViT contract that StudyNetV2's tapped path walks.

TIPSv2 (Google DeepMind, CVPR'26, arXiv:2604.12012) ships as Hugging Face remote code, not as a
timm model. Its vision tower is a DINOv2-style ViT, so the adapter only has to re-expose the
pieces `StudyNetV2._encode` calls on a timm ViT:

    patch_embed (+ .grid_size) -> _pos_embed -> patch_drop -> norm_pre -> blocks -> norm

The checkpoint's own `image_encoder.py` is imported straight from the snapshot directory and the
`vision_encoder.*` weights are loaded strictly from `model.safetensors`. `AutoModel` with
`trust_remote_code` is deliberately NOT used: it also builds the text tower, whose tokenizer
needs `sentencepiece`, and it would fetch code at load time, which a Kaggle offline notebook
cannot do. A local snapshot directory works in place of a repo id.

Three differences from DINOv2 that matter here, each handled explicitly:
  * **Input is [0, 1], no ImageNet normalisation** (model card). `needs_imagenet_norm = False`
    tells the caller to skip its own normalisation, the same way RADIO is handled.
  * **One register token after the CLS token**, so the token layout is
    [CLS, REG, patch x P] and `num_prefix_tokens = 2`. The 1st CLS is the global embedding; the
    register is TIPS's "2nd CLS" and is not used.
  * **Pretrained at 448 px** (32x32 grid). Positional embeddings are bilinearly interpolated to
    the requested grid on every forward by the model's own `interpolate_pos_encoding`, so at
    336 px the grid is 24x24 = 576 patches, identical to DINOv2 at 336.

Attention is routed through `F.scaled_dot_product_attention`; the reference implementation
materialises the full attention matrix and xFormers (its fast path) is not installed.
`verify_sdpa` checks the two agree.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_GEOMETRY = {(768, 12): "vit_base", (1024, 24): "vit_large", (1152, 27): "vit_so400m",
             (1536, 40): "vit_giant2"}


def _snapshot(repo: str) -> Path:
    p = Path(repo)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=["*.json", "*.py", "*.safetensors"]))


def _sdpa_forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
    if attn_bias is not None:
        raise RuntimeError("nested-tensor attention bias is not supported by the SDPA path")
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])   # default scale = head_dim**-0.5
    return self.proj_drop(self.proj(out.transpose(1, 2).reshape(b, n, c)))


def load_vision_tower(repo: str) -> nn.Module:
    """The reference TIPSv2 `VisionTransformer`, weights loaded strictly, no SDPA patch."""
    from safetensors.torch import load_file
    snap = _snapshot(repo)
    vc = json.loads((snap / "config.json").read_text())["vision_config"]
    name = "tips_image_encoder_" + snap.name
    spec = importlib.util.spec_from_file_location(name, snap / "image_encoder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    factory = getattr(mod, _GEOMETRY[(vc["hidden_size"], vc["num_hidden_layers"])])
    vit = factory(img_size=vc["image_size"], patch_size=vc["patch_size"],
                  ffn_layer="swiglu" if vc.get("use_swiglu_ffn") else "mlp", block_chunks=0,
                  init_values=vc.get("layerscale_value", 1.0), interpolate_antialias=True,
                  interpolate_offset=0.0)
    sd = {k[len("vision_encoder."):]: v for k, v in load_file(snap / "model.safetensors").items()
          if k.startswith("vision_encoder.")}
    vit.load_state_dict(sd, strict=True)
    return vit


class TipsEncoder(nn.Module):
    needs_imagenet_norm = False

    def __init__(self, repo: str, img: int, use_sdpa: bool = True) -> None:
        super().__init__()
        vit = load_vision_tower(repo)
        if img % vit.patch_size:
            raise ValueError(f"img {img} is not a multiple of patch size {vit.patch_size}")
        # Submodules are held directly, not via `vit`, so each parameter is in state_dict once.
        self.patch_embed = vit.patch_embed
        self.patch_embed.grid_size = (img // vit.patch_size, img // vit.patch_size)
        self.cls_token = vit.cls_token
        self.pos_embed = vit.pos_embed
        self.register_tokens = vit.register_tokens
        self.blocks = vit.blocks
        self.norm = vit.norm
        self.patch_drop = nn.Identity()
        self.norm_pre = nn.Identity()
        # attributes read by the reference `interpolate_pos_encoding`, bound below
        self.patch_size = vit.patch_size
        self.interpolate_offset = vit.interpolate_offset
        self.interpolate_antialias = vit.interpolate_antialias
        self._interp = types.MethodType(type(vit).interpolate_pos_encoding, self)
        self.num_register_tokens = int(vit.num_register_tokens)
        self.num_prefix_tokens = 1 + self.num_register_tokens
        self.num_features = int(vit.embed_dim)
        self.img = int(img)
        if use_sdpa:
            for blk in self.blocks:
                blk.attn.forward = types.MethodType(_sdpa_forward, blk.attn)

    def _pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (B, P, D) patch embeddings -> (B, 1 + R + P, D), as `prepare_tokens_with_masks`."""
        b = x.shape[0]
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self._interp(x, self.img, self.img)
        if self.register_tokens is not None:
            x = torch.cat((x[:, :1], self.register_tokens.expand(b, -1, -1), x[:, 1:]), dim=1)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` (B, 3, H, W) in [0, 1] -> normed token sequence (B, 1 + R + P, D)."""
        t = self._pos_embed(self.patch_embed(x))
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global embedding (1st CLS), the timm `num_classes=0` contract."""
        return self.forward_features(x)[:, 0]


@torch.no_grad()
def verify_sdpa(repo: str, img: int, dev: torch.device, n: int = 2) -> float:
    """Max |diff| between the SDPA adapter and the reference tower on random [0,1] input."""
    ref = load_vision_tower(repo).to(dev).eval()
    ada = TipsEncoder(repo, img).to(dev).eval()
    x = torch.rand(n, 3, img, img, device=dev)
    cls_r, _, patch_r = ref(x)
    t = ada.forward_features(x)
    return max(float((cls_r[:, 0] - t[:, 0]).abs().max()),
               float((patch_r - t[:, ada.num_prefix_tokens:]).abs().max()))
