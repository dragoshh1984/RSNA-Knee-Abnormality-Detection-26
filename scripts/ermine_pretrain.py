"""`ermine`: continued self-supervised DINOv2 pretraining (DINO + iBOT) of our DINOv2-B on the cached knee triplets.

Why (NEXT_STEPS_mri_foundation.md §5): MRI-CORE's one transferable measurement is that a few epochs of in-domain DINOv2
continued pretraining improves downstream transfer and longer hurts. Here: no external data, no inference cost; the
output is our own backbone, adapted to knee MRI, loaded by `train_v2_folds.py --init-from` into the unchanged recipe.

What is DINOv2's (Oquab et al. 2023) and what is simplified:
- student / EMA-teacher ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`, the backbone every arm here uses);
- multi-crop: 2 global crops 224 px (scale 0.32-1) + 6 local 98 px (scale 0.05-0.32) of a 336 px triplet;
  NO horizontal flip (laterality is normalised and side-defined labels depend on it);
- DINO loss on the class token (teacher on the 2 globals, student on all 8 crops, i != j), iBOT loss on masked patch
  tokens of the global crops (block-free random masking, ratio U(0.1, 0.5) on half the images);
- SIMPLIFIED: centering (EMA 0.9) instead of Sinkhorn-Knopp, no KoLeo regulariser, 8192 prototypes per head,
  fresh heads (the released DINOv2 weights ship no heads), so the backbone is FROZEN for --head-warmup steps first.
- fold-aware: studies of --holdout-fold are excluded, so that fold's evaluation of the fine-tuned model stays clean.

Output: <out>/teacher_step<N>.pt and <out>/final.pt = {"model": {"encoder.<k>": tensor}} (teacher backbone),
directly usable as `train_v2_folds.py --init-from <out>/final.pt`. Logs: <out>/steps.jsonl (losses, teacher entropy,
feature std = collapse monitor).

Usage:
  PYTHONPATH=src uv run python scripts/ermine_pretrain.py --out cache/ermine --steps 20000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

IM_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IM_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class TripletSet(torch.utils.data.Dataset):
    """Random (study, slot, centre) triplets from the 24-slice cache -> 2 global + 6 local crops, float [0,1].
    The memmap is opened lazily per worker (a pickled memmap copies the whole cache: memory note memmap-pickle-oom)."""

    def __init__(self, cache: Path, shape, pairs: np.ndarray, nd: np.ndarray, n: int, seed: int,
                 g: int = 224, l: int = 98, n_local: int = 6) -> None:
        self.cache, self.shape, self.pairs, self.nd, self.n, self.seed = str(cache), shape, pairs, nd, n, seed
        self.g, self.l, self.n_local, self.C = g, l, n_local, None

    def __len__(self) -> int:
        return self.n

    def _crop(self, x: torch.Tensor, out: int, scale: tuple[float, float], rng: np.random.Generator) -> torch.Tensor:
        H = x.shape[-1]
        for _ in range(10):
            area = H * H * rng.uniform(*scale)
            ar = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
            w, h = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
            if 0 < w <= H and 0 < h <= H:
                r0, c0 = rng.integers(0, H - h + 1), rng.integers(0, H - w + 1)
                break
        else:
            r0 = c0 = 0; h = w = H
        y = F.interpolate(x[None, :, r0:r0 + h, c0:c0 + w], size=(out, out), mode="bilinear", align_corners=False)[0]
        # brightness / contrast jitter p 0.8 (no colour: the 3 channels are adjacent slices); blur
        if rng.random() < 0.8:
            y = ((y - y.mean()) * rng.uniform(0.6, 1.4) + y.mean()) * rng.uniform(0.6, 1.4)
        return y.clamp(0, 1)

    def _blur(self, y: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        s = rng.uniform(0.1, 2.0)
        r = torch.arange(-3, 4, dtype=torch.float32)
        k = torch.exp(-r ** 2 / (2 * s * s)); k = (k / k.sum())
        y = F.conv2d(F.pad(y[None], (3, 3, 0, 0), mode="replicate"), k.view(1, 1, 1, 7).repeat(3, 1, 1, 1), groups=3)
        return F.conv2d(F.pad(y, (0, 0, 3, 3), mode="replicate"), k.view(1, 1, 7, 1).repeat(3, 1, 1, 1), groups=3)[0]

    def __getitem__(self, k: int):
        if self.C is None:
            self.C = np.memmap(self.cache, dtype=np.uint8, mode="r", shape=self.shape)
        rng = np.random.default_rng((self.seed, k, os.getpid()))
        i, s = self.pairs[rng.integers(len(self.pairs))]
        nd = int(self.nd[i, s])
        c = int(rng.integers(1, max(2, nd - 1))) if nd >= 3 else 1
        lo = max(0, min(c - 1, nd - 3)) if nd >= 3 else 0
        idx = np.clip(np.arange(lo, lo + 3), 0, max(nd - 1, 0))
        x = torch.from_numpy(np.asarray(self.C[i, s, idx], dtype=np.float32) / 255.0)       # (3, 336, 336)
        g1 = self._blur(self._crop(x, self.g, (0.32, 1.0), rng), rng)                       # blur p 1.0
        g2 = self._crop(x, self.g, (0.32, 1.0), rng)
        if rng.random() < 0.1:
            g2 = self._blur(g2, rng)
        loc = [self._crop(x, self.l, (0.05, 0.32), rng) for _ in range(self.n_local)]
        loc = [self._blur(y, rng) if rng.random() < 0.5 else y for y in loc]
        return torch.stack([g1, g2]), torch.stack(loc)


class DINOHead(nn.Module):
    def __init__(self, d: int, k: int, hidden: int = 2048, bottleneck: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, k, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(F.normalize(self.mlp(x), dim=-1))


def encode(vit, x: torch.Tensor, mask: torch.Tensor | None = None, mask_token: torch.Tensor | None = None):
    """timm ViT forward with optional iBOT patch masking -> (cls (B, d), patch (B, P, d)), after the final norm."""
    t = vit.patch_embed(x)                                         # (B, h, w, d) with dynamic_img_size
    if t.dim() == 3:
        raise RuntimeError("expected dynamic_img_size patch_embed output (B, h, w, d)")
    if mask is not None:
        t = torch.where(mask[..., None], mask_token.to(t.dtype).view(1, 1, 1, -1), t)
    t = vit.norm_pre(vit.patch_drop(vit._pos_embed(t)))
    ckpt = vit.training and torch.is_grad_enabled()     # no stateful module switches here, so per-block is safe
    for blk in vit.blocks:
        t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False) if ckpt else blk(t)
    t = vit.norm(t)
    p = vit.num_prefix_tokens
    return t[:, 0], t[:, p:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--holdout-fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--head-warmup", type=int, default=1000, help="steps with the backbone frozen (fresh heads)")
    ap.add_argument("--warmup", type=int, default=1000, help="linear lr warmup after the head warmup")
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--momentum", type=float, default=0.994, help="teacher EMA start (cosine -> 1.0)")
    ap.add_argument("--k", type=int, default=8192)
    ap.add_argument("--t-teacher", type=float, default=0.04)
    ap.add_argument("--t-student", type=float, default=0.1)
    ap.add_argument("--ibot-weight", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true", help="CPU-friendly plumbing test: tiny model input, few steps")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cmd.txt").write_text(" ".join(sys.argv) + "\n")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    import timm

    meta = json.loads((args.cache / "meta.json").read_text())
    uids, shape = meta["uids"], tuple(meta["shape"])
    M, ND = np.load(args.cache / "mask.npy"), np.load(args.cache / "n_distinct.npy")
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv"); fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    keep = np.array([fm[u] != args.holdout_fold for u in uids])
    pairs = np.argwhere(M.astype(bool) & keep[:, None])
    print(f"ermine: {int(keep.sum())} studies (fold {args.holdout_fold} excluded), {len(pairs)} series", flush=True)

    student = timm.create_model(args.backbone, pretrained=True, num_classes=0, img_size=336, dynamic_img_size=True,
                                drop_path_rate=0.1).to(dev)
    teacher = copy.deepcopy(student).eval()
    for blk in teacher.blocks:                                    # teacher: no stochastic depth
        if hasattr(blk, "drop_path1"):
            blk.drop_path1 = nn.Identity(); blk.drop_path2 = nn.Identity()
    d = student.num_features
    dino_s, ibot_s = DINOHead(d, args.k).to(dev), DINOHead(d, args.k).to(dev)
    dino_t, ibot_t = copy.deepcopy(dino_s), copy.deepcopy(ibot_s)
    mask_token = nn.Parameter(torch.zeros(d, device=dev))
    for p in list(teacher.parameters()) + list(dino_t.parameters()) + list(ibot_t.parameters()):
        p.requires_grad = False
    c_dino = torch.zeros(1, args.k, device=dev); c_ibot = torch.zeros(1, args.k, device=dev)

    nb = len(student.blocks)
    groups = []
    for n, p in student.named_parameters():
        depth = int(n.split(".")[1]) + 1 if n.startswith("blocks.") else (0 if not n.startswith("norm") else nb + 1)
        scale = args.layer_decay ** (nb + 1 - depth)
        groups.append({"params": [p], "lr": args.lr_backbone * scale, "base": args.lr_backbone * scale,
                       "weight_decay": 0.0 if p.ndim <= 1 or "pos_embed" in n or "token" in n else args.wd, "bb": True})
    hp = list(dino_s.parameters()) + list(ibot_s.parameters()) + [mask_token]
    groups.append({"params": hp, "lr": args.lr_head, "base": args.lr_head, "weight_decay": args.wd, "bb": False})
    opt = torch.optim.AdamW(groups)

    ds = TripletSet(args.cache / "cache.dat", shape, pairs, ND, n=args.steps * args.batch, seed=args.seed,
                    g=112 if args.smoke else 224, l=56 if args.smoke else 98, n_local=2 if args.smoke else 6)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers, drop_last=True,
                                     pin_memory=True, persistent_workers=args.workers > 0)
    im_m, im_s = IM_M.to(dev), IM_S.to(dev)
    log_f = (args.out / "steps.jsonl").open("w")
    t0, step = time.time(), 0

    def save(tag: str) -> None:
        torch.save({"model": {f"encoder.{k}": v.detach().cpu() for k, v in teacher.state_dict().items()},
                    "step": step, "args": {k: str(v) for k, v in vars(args).items()}}, args.out / f"{tag}.pt")

    for glob, loc in dl:
        glob = ((glob.to(dev, non_blocking=True).flatten(0, 1) - im_m) / im_s)          # (2B, 3, g, g)
        loc = ((loc.to(dev, non_blocking=True).flatten(0, 1) - im_m) / im_s)            # (nB, 3, l, l)
        B = args.batch
        bb_on = step >= args.head_warmup
        prog = min(1.0, step / max(1, args.steps))
        lr_f = (min(1.0, (step - args.head_warmup + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * prog))
                if bb_on else 0.0)
        for g in opt.param_groups:
            g["lr"] = g["base"] * (lr_f if g["bb"] else 0.5 * (1 + math.cos(math.pi * prog)))
        for p in student.parameters():
            p.requires_grad = bb_on
        # iBOT masks on half the global images
        gh = glob.shape[-1] // 14
        mask = torch.rand(glob.shape[0], gh, gh, device=dev) < torch.empty(glob.shape[0], 1, 1, device=dev).uniform_(0.1, 0.5)
        mask[torch.rand(glob.shape[0], device=dev) < 0.5] = False
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            tc, tp = encode(teacher, glob)
            t_dino = F.softmax((dino_t(tc).float() - c_dino) / args.t_teacher, -1)            # (2B, K)
            t_ibot_all = ibot_t(tp).float()                                                    # (2B, P, K)
            t_ibot = F.softmax((t_ibot_all - c_ibot) / args.t_teacher, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            sc_g, sp_g = encode(student, glob, mask, mask_token)
            sc_l, _ = encode(student, loc)
            s_g = F.log_softmax(dino_s(sc_g).float() / args.t_student, -1).view(2, B, -1)
            s_l = F.log_softmax(dino_s(sc_l).float() / args.t_student, -1).view(-1, B, args.k)
            tv = t_dino.view(2, B, -1)
            terms = []
            for i in range(2):
                for j, sv in enumerate(list(s_g) + list(s_l)):
                    if j == i:
                        continue
                    terms.append(-(tv[i] * sv).sum(-1).mean())
            l_dino = torch.stack(terms).mean()
            mflat = mask.flatten(1)
            if mflat.any():
                s_ib = F.log_softmax(ibot_s(sp_g[mflat]).float() / args.t_student, -1)
                l_ibot = -(t_ibot[mflat] * s_ib).sum(-1).mean()
            else:
                l_ibot = torch.zeros((), device=dev)
            loss = l_dino + args.ibot_weight * l_ibot
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 3.0)
        opt.step()
        with torch.no_grad():
            m = 1.0 - (1.0 - args.momentum) * 0.5 * (1 + math.cos(math.pi * prog))
            for s_, t_ in ((student, teacher), (dino_s, dino_t), (ibot_s, ibot_t)):
                for ps, pt in zip(s_.parameters(), t_.parameters()):
                    pt.mul_(m).add_(ps.detach(), alpha=1 - m)
            c_dino.mul_(0.9).add_(dino_t(tc.float()).float().mean(0, keepdim=True), alpha=0.1)
            c_ibot.mul_(0.9).add_(t_ibot_all.mean((0, 1)).unsqueeze(0), alpha=0.1)
        step += 1
        if step % 25 == 0 or step == 1:
            with torch.no_grad():
                ent = float(-(t_dino * t_dino.clamp_min(1e-12).log()).sum(-1).mean() / math.log(args.k))
                fstd = float(F.normalize(tc.float(), dim=-1).std(0).mean())
            row = {"step": step, "loss": round(float(loss), 4), "dino": round(float(l_dino), 4),
                   "ibot": round(float(l_ibot), 4), "teacher_entropy": round(ent, 4), "teacher_cls_std": round(fstd, 5),
                   "backbone_on": bb_on, "lr_bb": round(args.lr_backbone * lr_f, 8), "momentum": round(m, 5),
                   "sec": round(time.time() - t0)}
            log_f.write(json.dumps(row) + "\n"); log_f.flush()
            if step % 250 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        if step % args.save_every == 0:
            save(f"teacher_step{step}")
        if step >= args.steps:
            break
    save("final")
    print(f"ermine done: {step} steps in {time.time() - t0:.0f}s -> {args.out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
