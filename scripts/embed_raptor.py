"""Raptor-style train-free volume embeddings from a FROZEN 2D foundation model.

The recipe (Raptor, arXiv 2507.08254): run a frozen DINOv2-L over EVERY slice of a volume,
mean-pool the patch-token map across slices (one map per viewing axis), compress the token
dimension with a fixed Gaussian random projection, concatenate the axes, fit logistic
regression. It beat five trained 3D medical foundation models with zero training.

How it maps onto our data. Our cache already holds the three axes as separate SERIES (the six
slots are SAG/COR/AX x contrast), each resampled to 24 slices at 336 px, so "one map per axis"
becomes "one map per present slot" and the axis concatenation becomes the slot concatenation.
The encoder is DINOv2-LARGE, not the -base we fine-tune: the point of this probe is a
DIFFERENT, frozen, all-slice view of the same volume, so its errors are as decorrelated from
`wmil-mlp` as a same-family model can be.

Three things are written per study, so the expensive forward pass never needs repeating:
  * cls      (6, 1024)        mean over slices of the CLS token
  * mpatch   (6, 1024)        mean over slices AND patches of the patch tokens
  * rproj    (6, 577, K) f16  slice-mean patch-token map, random-projected 1024 -> K
Absent slots are zero, and `present` (6,) says which.

Gate #0 reads these; nothing here touches labels.

Usage:
    uv run python scripts/embed_raptor.py --k 16 --batch 48
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, torch  # noqa: E402
from dualstage import cache_memmap  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
OUT = PROJECT / "cache" / "embeddings"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_large_patch14_dinov2.lvd142m")
    ap.add_argument("--k", type=int, default=16, help="random-projection width (Raptor: 100; Raptor-B: 10)")
    ap.add_argument("--batch", type=int, default=48, help="slices per forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N studies only")
    args = ap.parse_args()

    import timm
    dev = torch.device("cuda")
    enc = timm.create_model(args.model, pretrained=True, num_classes=0, img_size=336).to(dev).eval().half()
    d = enc.embed_dim
    n_prefix = 1 + getattr(enc, "num_prefix_tokens", 1) - 1      # CLS (+ registers if any)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1).half()
    g = torch.Generator().manual_seed(args.seed)
    R = (torch.randn(d, args.k, generator=g) / args.k ** 0.5).to(dev).half()   # fixed, saved

    uids, C, M = cache_memmap.load(str(CACHE))
    n_st, n_slot, n_sl, H, W = C.shape
    n = args.limit or n_st
    print(f"{args.model}: d={d}, prefix tokens={n_prefix}; {n} studies x {n_slot} slots x {n_sl} slices "
          f"= {n * n_slot * n_sl:,} forwards at batch {args.batch}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"raptor_{args.model.split('.')[0]}_k{args.k}"
    n_patch = (336 // 14) ** 2
    cls_all = np.zeros((n, n_slot, d), np.float32)
    mp_all = np.zeros((n, n_slot, d), np.float32)
    rp_all = np.zeros((n, n_slot, n_patch, args.k), np.float16)
    present = (M[:n] > 0.5)

    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            for s in range(n_slot):
                if not present[i, s]:
                    continue
                x = torch.from_numpy(np.ascontiguousarray(C[i, s])).to(dev)        # (24, H, W) uint8
                x = x.half().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)           # gray -> 3ch
                x = (x - mean) / std
                toks = []
                for b0 in range(0, n_sl, args.batch):
                    toks.append(enc.forward_features(x[b0:b0 + args.batch]))       # (b, 1+P, d)
                t = torch.cat(toks, 0).float()                                      # (24, 1+P, d)
                cls_all[i, s] = t[:, 0].mean(0).cpu().numpy()
                pm = t[:, n_prefix:].mean(0)                                         # (P, d) slice-mean map
                mp_all[i, s] = pm.mean(0).cpu().numpy()
                rp_all[i, s] = (pm.half() @ R).cpu().numpy()
            if (i + 1) % 100 == 0 or i + 1 == n:
                el = time.time() - t0
                print(f"  {i + 1}/{n}  {el / 60:.1f} min  eta {(n - i - 1) * el / (i + 1) / 60:.0f} min", flush=True)

    np.save(OUT / f"{tag}_cls.npy", cls_all)
    np.save(OUT / f"{tag}_mpatch.npy", mp_all)
    np.save(OUT / f"{tag}_rproj.npy", rp_all)
    np.save(OUT / f"{tag}_present.npy", present)
    np.save(OUT / f"{tag}_R.npy", R.float().cpu().numpy())
    (OUT / f"{tag}_uids.txt").write_text("\n".join(uids[:n]))
    print(f"wrote {OUT}/{tag}_* in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
