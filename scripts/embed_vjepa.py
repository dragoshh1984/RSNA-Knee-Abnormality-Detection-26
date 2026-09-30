"""Slices-as-frames embeddings from a FROZEN V-JEPA 2 video encoder.

A series is a stack of slices; a video is a stack of frames. V-JEPA 2 (ViT-L/16, 256 px,
trained on 1M+ hours of video with masked latent prediction along time) is the strongest
public model whose pretraining explicitly learned *how content changes along the stacking
axis* -- which is the depth structure our 2D-per-slice encoder never sees. This is the direct
test of "does a model that learned along-axis coherence carry anything a 2D-slice model
misses on THIS data", using public weights and zero training. (V-JEPA 2.1 ViT-B was the first
choice but its hub weights are not publicly hosted -- hubconf points at localhost:8300.)

Per present slot: 16 of the 24 cached slices, equispaced, resized 336 -> 256, grey -> 3ch,
ImageNet-normalised (the model's own processor constants). Tubelet size 2 -> 8 depth positions
x 16x16 patches = 2048 tokens x 1024.

Written per study:
  mean     (6, 1024)       mean over all tokens              (the "CLS" for Gate #0)
  depth    (6, 8, 1024)    per-tubelet spatial mean          (depth-resolved; for later use)
  present  (6,)

Usage:
    uv run python scripts/embed_vjepa.py --batch 8
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, torch, torch.nn.functional as F  # noqa: E402
from dualstage import cache_memmap  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
OUT = PROJECT / "cache" / "embeddings"
REPO = "facebook/vjepa2-vitl-fpc64-256"
N_FRAMES, RES = 16, 256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8, help="clips (slots) per forward")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModel
    dev = torch.device("cuda")
    enc = AutoModel.from_pretrained(REPO).to(dev).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1).half()

    uids, C, M = cache_memmap.load(str(CACHE))
    n_st, n_slot, n_sl, H, W = C.shape
    n = args.limit or n_st
    fidx = np.linspace(0, n_sl - 1, N_FRAMES).round().astype(int)
    present = (M[:n] > 0.5)
    print(f"{REPO}: {n} studies, {int(present.sum())} present slots, frames {fidx.tolist()}", flush=True)

    d = enc.config.hidden_size
    n_tub = N_FRAMES // 2
    emb_mean = np.zeros((n, n_slot, d), np.float32)
    emb_depth = np.zeros((n, n_slot, n_tub, d), np.float16)

    # flat list of (study, slot) to batch across studies
    jobs = [(i, s) for i in range(n) for s in range(n_slot) if present[i, s]]
    t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, len(jobs), args.batch):
            sel = jobs[b0:b0 + args.batch]
            clips = np.stack([C[i, s][fidx] for i, s in sel])                          # (b, 16, H, W) u8
            x = torch.from_numpy(clips).to(dev).half().div_(255)                       # (b, T, H, W)
            x = F.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)  # (b, T, 256, 256)
            x = x.unsqueeze(2).expand(-1, -1, 3, -1, -1)                                # (b, T, 3, 256, 256)
            x = (x - mean) / std
            tok = enc.get_vision_features(pixel_values_videos=x).float()               # (b, 2048, d)
            assert tok.shape[1] == n_tub * (RES // 16) ** 2, tok.shape
            per_tub = tok.reshape(len(sel), n_tub, -1, d).mean(2)                       # (b, 8, d)
            for j, (i, s) in enumerate(sel):
                emb_mean[i, s] = tok[j].mean(0).cpu().numpy()
                emb_depth[i, s] = per_tub[j].half().cpu().numpy()
            done = b0 + len(sel)
            if done % (args.batch * 100) < args.batch or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} slots  {el/60:.1f} min  eta {(len(jobs)-done)*el/done/60:.0f} min", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "vjepa2_vitl"
    np.save(OUT / f"{tag}_cls.npy", emb_mean)          # named _cls so gate0 --view cls reads it
    np.save(OUT / f"{tag}_depth.npy", emb_depth)
    np.save(OUT / f"{tag}_present.npy", present)
    (OUT / f"{tag}_uids.txt").write_text("\n".join(uids[:n]))
    print(f"wrote {OUT}/{tag}_* in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
