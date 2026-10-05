"""Convert MRI-CORE (mazurowski-lab/mri_foundation, arXiv 2506.12186) into a timm ViT-B/16 state dict.

The released `mri_foundation.pth` (436 MB, sha256 0ca90aeb…) is a DINOv2-codebase checkpoint: {"teacher": {...}} with
`backbone.*` (cls_token, pos_embed (1, 197, 768) = 224 px / patch 16, mask_token, chunked `blocks.<chunk>.<i>.*`, no
layerscale, no rel-pos) and `dino_head.*`. This keeps the teacher backbone, flattens the chunked block names, drops
mask_token and the head, and resamples the position grid 14x14 -> --grid (default 24x24 = 384 px, which keeps this
project's 24x24 token geometry). The result loads STRICTLY into `timm vit_base_patch16_224(img_size=384, num_classes=0)`.

Usage:
  uv run python scripts/convert_mricore.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401

import torch


def convert(src: Path, grid: int) -> dict[str, torch.Tensor]:
    from timm.layers import resample_abs_pos_embed
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = ck["teacher"] if "teacher" in ck else ck
    bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    chunked = sorted({(int(m.group(1)), int(m.group(2))) for k in bb
                      if (m := re.match(r"blocks\.(\d+)\.(\d+)\.", k))})
    # DINOv2 block chunking pads each chunk with Identity placeholders, so the flat index is the inner index's
    # global order; sort by (chunk, inner) and renumber 0..N-1.
    flat = {pair: i for i, pair in enumerate(chunked)}
    out = {}
    for k, v in bb.items():
        if k == "mask_token":
            continue
        m = re.match(r"blocks\.(\d+)\.(\d+)\.(.*)", k)
        out[f"blocks.{flat[(int(m.group(1)), int(m.group(2)))]}.{m.group(3)}" if m else k] = v
    old = int(round((out["pos_embed"].shape[1] - 1) ** 0.5))
    out["pos_embed"] = resample_abs_pos_embed(out["pos_embed"], new_size=(grid, grid), old_size=(old, old),
                                              num_prefix_tokens=1)
    return out, len(chunked), old


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=PROJECT / "cache/external/mri_core/mri_foundation.pth")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache/external/mri_core/mricore_vitb16_timm.pt")
    ap.add_argument("--grid", type=int, default=24)
    args = ap.parse_args()
    import timm
    sd, n_blocks, old = convert(args.src, args.grid)
    vit = timm.create_model("vit_base_patch16_224", pretrained=False, img_size=args.grid * 16, num_classes=0)
    vit.load_state_dict(sd, strict=True)   # raises on any missing or unexpected key
    torch.save(sd, args.out)
    sha = hashlib.sha256(args.src.read_bytes()).hexdigest()
    rep = {"src": str(args.src), "src_sha256": sha, "out": str(args.out), "n_blocks": n_blocks,
           "pos_grid_src": old, "pos_grid_out": args.grid, "img_size": args.grid * 16,
           "n_params_M": round(sum(v.numel() for v in sd.values()) / 1e6, 2), "strict_load": True}
    args.out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
