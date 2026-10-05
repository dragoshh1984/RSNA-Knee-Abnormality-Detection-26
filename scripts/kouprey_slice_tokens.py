"""Voxel-slice DINOv2 tokens for kouprey's anatomical ROIs (user request 2026-10-03, "take the voxels, slice each
channel, pass it through DINO, work on the DINO representation").

Difference from `cache/lift3d_tokens_dinob_pca128` (DINOv2 on each ACQUIRED slice at 336 px over a 130 mm FOV, ~5.4 mm
tokens): here DINOv2 sees slices cut from the REGISTERED canonical ROI, so every anatomical region is magnified. A 56 mm
ROI becomes a 224 px image, i.e. 0.25 mm/px and 3.5 mm tokens.

Per study, ROI (`lift3d.kouprey.ROIS`, left-knee convention) and present slot:
  * the slot is sliced in ITS OWN acquisition plane (sagittal along U, coronal along V, axial along W), so in-plane
    detail is native and only the through-plane direction is resampled. Slicing across a 3-4 mm stack would blur it;
  * 18 positions along the slicing axis at spacing side/16 -> 16 triplets (j-1, j, j+1), the 2.5D input the
    production 2D systems use; in-plane 224 x 224 over side x side, image rows/cols = the two remaining canonical
    axes in ascending order (orientation is fixed per plane, identical for every study);
  * right knees are sampled in left-knee coordinates (U -> -U before the patient map), so DINOv2 sees every knee as
    a left knee, the same convention as the rest of the pipeline;
  * pixels: the S2 slice cache (`read_slot` intensity), zero outside coverage; ImageNet normalisation; timm
    `vit_base_patch14_dinov2.lvd142m` at img_size 224, eval, fp16 autocast, patch tokens `forward_features(x)[:, 1:]`;
  * tokens (16 slices, 16, 16, 768) -> PCA-128 (default; 78% of variance on the 120-study fit) -> permuted to canonical (U, V, W) order = the ROI's 16³ grid.
    Token mask = more than half of the 14x14 patch covered on the centre slice.

Fixed geometry: no train-time rigid jitter is possible on a cache (token drop and slot drop still apply).

Output (`cache/kouprey_slicetok_dinob_pca128/`):
  tokens.f16   float16 [n_study, R, 6, 16, 16, 16, C]    study order = sorted manifest study uids
  mask.u8      uint8   [n_study, R, 6, 16, 16, 16]
  done.npy     bool [n_study], written after an fdatasync of the study's rows (resumable)
  pca.npz, pca_fit.json, meta.json

Usage:
  PYTHONPATH=src uv run python scripts/kouprey_slice_tokens.py --mode pca      # fit PCA on --pca-studies studies
  PYTHONPATH=src nohup uv run python scripts/kouprey_slice_tokens.py --mode dump > outputs/kouprey/slicetok.log 2>&1 &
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
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lift3d import data3d as D  # noqa: E402
from lift3d import kouprey as K  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import IMG, SLOT_NAMES  # noqa: E402

BACKBONE = "vit_base_patch14_dinov2.lvd142m"
IMG_T, PATCH, NT = 224, 14, 16          # 224 px -> 16 x 16 tokens; 16 slices -> a 16³ token grid per ROI
N_POS = NT + 2                          # triplet edges
SLICE_AXIS = {"Sagittal": 0, "Coronal": 1, "Axial": 2}      # canonical U, V, W
OUT = PROJECT / "cache" / "kouprey_slicetok_dinob_pca128"


def _first(batch: list) -> dict:
    return batch[0]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lattice(axis: int, side_mm: float, dev) -> tuple[torch.Tensor, list[int]]:
    """(N_POS, 224, 224, 3) offsets in canonical (u, v, w) mm about the ROI centre; and the permutation that takes a
    token volume indexed (slice, row, col) to (U, V, W)."""
    a_sl = (torch.arange(N_POS, dtype=torch.float32, device=dev) - (N_POS - 1) / 2) * (side_mm / NT)
    a_ip = (torch.arange(IMG_T, dtype=torch.float32, device=dev) - (IMG_T - 1) / 2) * (side_mm / IMG_T)
    others = [d for d in range(3) if d != axis]                       # ascending canonical axes = (rows, cols)
    g_sl, g_r, g_c = torch.meshgrid(a_sl, a_ip, a_ip, indexing="ij")
    q = torch.zeros((N_POS, IMG_T, IMG_T, 3), device=dev)
    q[..., axis], q[..., others[0]], q[..., others[1]] = g_sl, g_r, g_c
    order = [axis] + others                                            # dims of (slice, row, col) in canonical terms
    perm = [order.index(d) for d in range(3)]                          # -> (U, V, W)
    return q, perm


class Encoder:
    def __init__(self, dev):
        import timm
        self.m = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=IMG_T).to(dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, chunk: int = 256) -> torch.Tensor:
        """x (N, 3, 224, 224) in [0, 1] -> (N, 256, 768) float32."""
        out = []
        for i in range(0, len(x), chunk):
            xi = (x[i:i + chunk] - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(self.m.forward_features(xi)[:, 1:].float())
        return torch.cat(out)


def study_triplets(it: dict, man_entry, dev) -> list[tuple[int, int, torch.Tensor, torch.Tensor, list[int]]]:
    """-> [(roi index, slot index, triplets (16, 3, 224, 224), token mask (16, 16, 16) in (slice,row,col), perm)]."""
    faxes = it["faxes"].to(dev).float()
    sgn = -1.0 if it["side"] == "R" else 1.0
    out = []
    for k, vol, geo in zip(it["slots"], it["vols"], it["geos"]):
        plane = man_entry.series[SLOT_NAMES[k]].plane
        axis = SLICE_AXIS[plane]
        v = vol.to(dev, non_blocking=True).float().div_(255.0)                     # (S, 336, 336)
        S = v.shape[0]
        for ri, name in enumerate(K.ROI_NAMES):
            (cu, cv, cw), side_mm = K.ROIS[name]
            q, perm = lattice(axis, side_mm, dev)
            q = q + torch.tensor([cu, cv, cw], device=dev)
            q[..., 0] = q[..., 0] * sgn                                            # left-knee coordinates -> patient
            Q = q @ faxes
            t3 = K.pixel_coords_t(geo, Q, it["centre"])
            g = torch.stack([(t3[..., 2] + 0.5) / IMG * 2 - 1, (t3[..., 1] + 0.5) / IMG * 2 - 1,
                             (t3[..., 0] + 0.5) / S * 2 - 1], dim=-1)
            m = (g.abs() <= 1).all(-1)                                             # (N_POS, 224, 224)
            img = F.grid_sample(v[None, None], g[None], mode="bilinear", padding_mode="border",
                                align_corners=False)[0, 0] * m
            trip = torch.stack([img[j:j + 3] for j in range(NT)])                  # (16, 3, 224, 224)
            tmask = F.avg_pool2d(m[1:NT + 1, None].float(), PATCH)[:, 0] > 0.5     # (16, 16, 16) centre slices
            out.append((ri, k, trip, tmask, perm))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pca", "dump"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-comp", type=int, default=128)
    ap.add_argument("--pca-studies", type=int, default=120)
    ap.add_argument("--pca-keep", type=float, default=0.1, help="share of tokens per image used for the PCA fit")
    ap.add_argument("--limit", type=int, default=0, help="dump: first N studies only (smoke)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev = torch.device("cuda")
    man = M.load(PROJECT / "cache" / "lift3d_manifest")
    uids = sorted(man.series.study.unique())
    entries = D.build_index(man, uids)
    args.out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(dev)
    R = len(K.ROI_NAMES)

    def loader(pos):
        ds = K.StudyPixels(entries, np.asarray(pos), train=False)
        return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers,
                                           collate_fn=_first, prefetch_factor=2 if args.workers else None)

    if args.mode == "pca":
        rng = np.random.default_rng(2026)
        pos = sorted(rng.choice(len(uids), size=args.pca_studies, replace=False).tolist())
        sx = torch.zeros(768, dtype=torch.float64, device=dev)
        sxx = torch.zeros((768, 768), dtype=torch.float64, device=dev)
        n, t0 = 0, time.time()
        for si, it in enumerate(loader(pos)):
            for ri, k, trip, tmask, perm in study_triplets(it, entries[it["i"]], dev):
                tok = enc(trip).reshape(-1, 768)[tmask.reshape(-1)]
                if len(tok) == 0:
                    continue
                tok = tok[torch.rand(len(tok), device=dev) < args.pca_keep]
                sx += tok.sum(0).double()
                sxx += (tok.T @ tok).double()                                     # fp32 matmul, fp64 accumulate
                n += len(tok)
            if si % 20 == 0:
                log(f"pca {si + 1}/{len(pos)} studies, {n:,} tokens, {time.time() - t0:.0f}s")
        mean = sx / n
        cov = sxx / n - torch.outer(mean, mean)
        evals, evecs = torch.linalg.eigh(cov)
        evals, evecs = evals.flip(0), evecs.flip(1)
        expl = (evals / evals.sum()).cpu().numpy()
        np.savez(args.out / "pca.npz", mean=mean.float().cpu().numpy(), components=evecs.T[:128].float().cpu().numpy(),
                 explained=expl[:128])
        res = {"studies": len(pos), "tokens": n, **{f"explained_{c}": float(expl[:c].sum()) for c in (32, 64, 128)}}
        (args.out / "pca_fit.json").write_text(json.dumps(res, indent=1))
        log(f"PCA {res}")
        return

    pca = np.load(args.out / "pca.npz")
    mu = torch.from_numpy(pca["mean"]).to(dev)
    W = torch.from_numpy(pca["components"][:args.n_comp]).to(dev)                # (C, 768)
    C = args.n_comp
    shape = (len(uids), R, len(SLOT_NAMES), NT, NT, NT, C)
    tok_p, mask_p, done_p = args.out / "tokens.f16", args.out / "mask.u8", args.out / "done.npy"
    mode = "r+" if tok_p.exists() else "w+"
    tok_mm = np.memmap(tok_p, dtype=np.float16, mode=mode, shape=shape)
    mask_mm = np.memmap(mask_p, dtype=np.uint8, mode=mode, shape=shape[:-1])
    done = np.load(done_p) if done_p.is_file() else np.zeros(len(uids), bool)
    (args.out / "meta.json").write_text(json.dumps({
        "shape": list(shape), "dtype": "float16", "mask_shape": list(shape[:-1]), "backbone": BACKBONE, "img": IMG_T,
        "n_comp": C, "rois": {r: list(K.ROIS[r]) for r in K.ROI_NAMES}, "roi_order": list(K.ROI_NAMES),
        "slot_order": list(SLOT_NAMES), "grid_order": "(U, V, W) canonical, left-knee convention",
        "study_order": "sorted lift3d manifest study uids", "slicing": SLICE_AXIS,
        "input": "triplet of resampled ROI slices in the slot's own plane, spacing side/16; ImageNet norm; fp16"}, indent=1))
    todo = [i for i in range(len(uids)) if not done[i]]
    if args.limit:
        todo = todo[:args.limit]
    log(f"dump: {len(todo)} studies to do ({int(done.sum())} done), shape {shape}")
    t0, n_img = time.time(), 0
    for si, it in enumerate(loader(todo)):
        i = it["i"]
        rows = study_triplets(it, entries[i], dev)
        if rows:
            trips = torch.cat([r[2] for r in rows])                                  # (n*16, 3, 224, 224)
            tok = enc(trips)                                                         # (n*16, 256, 768)
            tok = ((tok - mu) @ W.T).view(len(rows), NT, NT, NT, C)                  # (n, slice, row, col, C)
            n_img += len(trips)
            for (ri, k, _, tmask, perm), t in zip(rows, tok):
                t = t.permute(*perm, 3)                                              # (U, V, W, C)
                mk = tmask.permute(*perm)
                tok_mm[i, ri, k] = (t * mk[..., None]).half().cpu().numpy()
                mask_mm[i, ri, k] = mk.to(torch.uint8).cpu().numpy()
        done[i] = True
        if si % 50 == 0 or si == len(todo) - 1:
            tok_mm.flush()
            mask_mm.flush()
            for p in (tok_p, mask_p):
                fd = os.open(p, os.O_RDONLY)
                os.fdatasync(fd)
                os.close(fd)
            np.save(done_p, done)
            el = time.time() - t0
            log(f"  {si + 1}/{len(todo)} studies, {n_img / max(el, 1e-6):.0f} img/s, "
                f"ETA {el / (si + 1) * (len(todo) - si - 1) / 60:.0f} min")
    log("dump done")


if __name__ == "__main__":
    main()
