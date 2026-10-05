"""Voxel-slice DINOv2 tokens WITHOUT PCA (user request 2026-10-03: "no PCA, every channel of the voxel as an image").

Same geometry as `scripts/kouprey_slice_tokens.py` (ROI crops in left-knee canonical coordinates, each slot sliced in
its own acquisition plane, 224 px per ROI side -> 16 x 16 tokens), with three knobs that the PCA-128 cache fixes:

  --n-slices N        token slices per ROI along the slicing axis (spacing side/N). The trainer interpolates the slice
                      axis back to 16 so every ROI is a 16³ grid.
  --input triplet     DINOv2 sees (j-1, j, j+1) as RGB (the 2.5D input of the production systems), or
          single      DINOv2 sees one slice of one contrast replicated to RGB: "every channel as an image".
  (no PCA)            full 768-d tokens. Evidence that compression costs signal: margay vs pangolin, same readout,
                      PCA-128 vs 768-d tokens, -0.0265 (EXPERIMENTS.md, lift3d campaign).

Storage, to make 768-d fit: int8 with a per-token absmax scale (|err| <= scale/2 = absmax/254), and rows only for
PRESENT slot-series (20,112 of 26,442 study-slots). At 8 slices: ~253 GB.

Output (`cache/kouprey_slicetok_raw_s{N}_{input}/`):
  index.npy   int32 [n_study, 6]      row of (study, slot), -1 if absent
  tokens.i8   int8  [n_rows, R, N, 16, 16, 768]   (slice, row, col) order
  scale.f16   float16 [n_rows, R, N, 16, 16]
  mask.u8     uint8 [n_rows, R, N, 16, 16]
  perm.npy    int8  [n_rows, 3]       (slice, row, col) -> canonical (U, V, W) permutation of that row's plane
  done.npy    bool [n_study]; meta.json

Usage:
  PYTHONPATH=src nohup uv run python scripts/kouprey_slice_tokens_raw.py --n-slices 8 --input single \
      > outputs/kouprey/slicetok_raw.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "6")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kouprey_slice_tokens import IMG_T, PATCH, SLICE_AXIS, Encoder, _first, log  # noqa: E402
from lift3d import data3d as D  # noqa: E402
from lift3d import kouprey as K  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import IMG, SLOT_NAMES  # noqa: E402

T = IMG_T // PATCH                      # 16 tokens per side
DIM = 768


def lattice(axis: int, side_mm: float, n_slices: int, dev) -> tuple[torch.Tensor, list[int]]:
    """(n_slices + 2, 224, 224, 3) offsets in canonical mm (slice spacing side/n_slices) and (slice,row,col)->(U,V,W)."""
    a_sl = (torch.arange(n_slices + 2, dtype=torch.float32, device=dev) - (n_slices + 1) / 2) * (side_mm / n_slices)
    a_ip = (torch.arange(IMG_T, dtype=torch.float32, device=dev) - (IMG_T - 1) / 2) * (side_mm / IMG_T)
    others = [d for d in range(3) if d != axis]
    g_sl, g_r, g_c = torch.meshgrid(a_sl, a_ip, a_ip, indexing="ij")
    q = torch.zeros((n_slices + 2, IMG_T, IMG_T, 3), device=dev)
    q[..., axis], q[..., others[0]], q[..., others[1]] = g_sl, g_r, g_c
    order = [axis] + others
    return q, [order.index(d) for d in range(3)]


def slot_images(it: dict, k: int, vol: torch.Tensor, geo: dict, plane: str, n_slices: int, single: bool, dev):
    """One slot -> (R*n_slices, 3, 224, 224) images, (R, n_slices, 16, 16) token mask, perm."""
    faxes = it["faxes"].to(dev).float()
    sgn = -1.0 if it["side"] == "R" else 1.0
    axis = SLICE_AXIS[plane]
    v = vol.to(dev, non_blocking=True).float().div_(255.0)
    S = v.shape[0]
    imgs, masks, perm = [], [], None
    for name in K.ROI_NAMES:
        (cu, cv, cw), side_mm = K.ROIS[name]
        q, perm = lattice(axis, side_mm, n_slices, dev)
        q = q + torch.tensor([cu, cv, cw], device=dev)
        q[..., 0] = q[..., 0] * sgn
        t3 = K.pixel_coords_t(geo, q @ faxes, it["centre"])
        g = torch.stack([(t3[..., 2] + 0.5) / IMG * 2 - 1, (t3[..., 1] + 0.5) / IMG * 2 - 1,
                         (t3[..., 0] + 0.5) / S * 2 - 1], dim=-1)
        m = (g.abs() <= 1).all(-1)
        img = F.grid_sample(v[None, None], g[None], mode="bilinear", padding_mode="border", align_corners=False)[0, 0] * m
        if single:
            x = img[1:n_slices + 1, None].expand(-1, 3, -1, -1)
        else:
            x = torch.stack([img[j:j + 3] for j in range(n_slices)])
        imgs.append(x)
        masks.append(F.avg_pool2d(m[1:n_slices + 1, None].float(), PATCH)[:, 0] > 0.5)
    return torch.cat(imgs), torch.stack(masks), perm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-slices", type=int, default=8)
    ap.add_argument("--input", choices=["triplet", "single"], default="single")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = args.out or PROJECT / "cache" / f"kouprey_slicetok_raw_s{args.n_slices}_{args.input}"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    man = M.load(PROJECT / "cache" / "lift3d_manifest")
    uids = sorted(man.series.study.unique())
    entries = D.build_index(man, uids)
    R, NS = len(K.ROI_NAMES), args.n_slices

    index = np.full((len(uids), len(SLOT_NAMES)), -1, np.int32)
    n_rows = 0
    for i, e in enumerate(entries):
        for k, name in enumerate(SLOT_NAMES):
            if name in e.series:
                index[i, k] = n_rows
                n_rows += 1
    np.save(out / "index.npy", index)
    shp = (n_rows, R, NS, T, T)
    mode = "r+" if (out / "tokens.i8").exists() else "w+"
    tok_mm = np.memmap(out / "tokens.i8", dtype=np.int8, mode=mode, shape=shp + (DIM,))
    sc_mm = np.memmap(out / "scale.f16", dtype=np.float16, mode=mode, shape=shp)
    mk_mm = np.memmap(out / "mask.u8", dtype=np.uint8, mode=mode, shape=shp)
    perm_p = out / "perm.npy"
    perms = np.load(perm_p) if perm_p.is_file() else np.zeros((n_rows, 3), np.int8)
    done_p = out / "done.npy"
    done = np.load(done_p) if done_p.is_file() else np.zeros(len(uids), bool)
    (out / "meta.json").write_text(json.dumps({
        "rows": n_rows, "tokens_shape": list(shp) + [DIM], "dtype": "int8 * scale (per-token absmax/127)",
        "n_slices": NS, "input": args.input, "img": IMG_T, "tokens_per_side": T, "backbone": "vit_base_patch14_dinov2.lvd142m",
        "roi_order": list(K.ROI_NAMES), "rois": {r: list(K.ROIS[r]) for r in K.ROI_NAMES}, "slot_order": list(SLOT_NAMES),
        "layout": "(slice, row, col); perm.npy maps to canonical (U, V, W), left-knee convention",
        "study_order": "sorted lift3d manifest study uids", "size_gb": round(n_rows * R * NS * T * T * DIM / 1e9, 1)}, indent=1))
    enc = Encoder(dev)
    todo = [i for i in range(len(uids)) if not done[i]][: args.limit or None]
    log(f"raw slice tokens: {n_rows} rows, {NS} slices, input {args.input}, "
        f"{n_rows * R * NS * T * T * DIM / 1e9:.0f} GB; {len(todo)} studies to do")
    ds = K.StudyPixels(entries, np.asarray(todo), train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=_first,
                                     prefetch_factor=2 if args.workers else None)
    t0, n_img = time.time(), 0
    for si, it in enumerate(dl):
        i = it["i"]
        for k, vol, geo in zip(it["slots"], it["vols"], it["geos"]):
            imgs, mask, perm = slot_images(it, k, vol, geo, entries[i].series[SLOT_NAMES[k]].plane, NS,
                                           args.input == "single", dev)
            tok = enc(imgs).view(R, NS, T, T, DIM)
            n_img += len(imgs)
            amax = tok.abs().amax(-1).clamp_min(1e-6)
            q = torch.round(tok / (amax[..., None] / 127)).clamp_(-127, 127).to(torch.int8)
            r = index[i, k]
            tok_mm[r] = (q * mask[..., None]).cpu().numpy()
            sc_mm[r] = (amax / 127).half().cpu().numpy()
            mk_mm[r] = mask.to(torch.uint8).cpu().numpy()
            perms[r] = perm
        done[i] = True
        if si % 50 == 0 or si == len(todo) - 1:
            for mm in (tok_mm, sc_mm, mk_mm):
                mm.flush()
            for name in ("tokens.i8", "scale.f16", "mask.u8"):
                fd = os.open(out / name, os.O_RDONLY)
                os.fdatasync(fd)
                os.close(fd)
            np.save(perm_p, perms)
            np.save(done_p, done)
            el = time.time() - t0
            log(f"  {si + 1}/{len(todo)} studies, {n_img / max(el, 1e-6):.0f} img/s, "
                f"ETA {el / (si + 1) * (len(todo) - si - 1) / 60:.0f} min")
    log("done")


if __name__ == "__main__":
    main()
