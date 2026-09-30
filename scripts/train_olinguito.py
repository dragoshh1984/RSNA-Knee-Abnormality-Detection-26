"""olinguito (NEXT_STEPS_3d_lift.md §10): label-free cross-plane alignment projection on the frozen PCA-128 token cache.

Model  per-slot Linear(128 -> d) + a shared MLP (d -> hidden -> d), d = 64; the output is L2-normalised. Applied to every
       token BEFORE lifting ("lift unchanged"), so any consumer (the slot-agreement script, a 3D net) sees projected tokens
       placed on the 32³ grid by the unchanged `lift.lift`.
Loss   InfoNCE over voxels covered by >= 2 slots of a study, on the lifted projected vectors (re-normalised after the
       trilinear lift):
         positive      the same voxel from ANOTHER slot of the same study
         negatives (a) that other slot at voxels >= --min-dist voxels (4 = 18 mm) away in the same study: stops
                       smooth-local-texture matching
         negatives (b) the same grid voxel in a DIFFERENT study of the batch (any slot covering it there): blocks the
                       positional shortcut ("where in the grid am I")
       + VICReg-style variance (per-dim std hinge at 1) and covariance (off-diagonal) terms on a sample of the
         pre-normalisation projected tokens, so the projection cannot collapse.
Data   fold-k TRAINING studies only (label-free, but held-out studies stay unseen, as test images will be). Each batch
       lifts --batch studies; tokens are read from the memmap, projected on the GPU with autograd, lifted with
       `lift.lift` (plain grid_sample, differentiable in fp32).
Checks per epoch on --val-studies fold-k validation studies (6-slot): median same-voxel cosine for cross-plane pairs,
       the 18 mm shift control and the other-study control, raw PCA-128 vs projected (a fast proxy of the acceptance
       table; the acceptance numbers come from `scripts/lift3d_slot_agreement.py --transform`).
Outputs (--out, default outputs/lift3d/olinguito/fold{k}):
  proj.pt                 state dict + config
  train_log.jsonl         per step-block losses; epoch rows with the val proxy
  series_means_d{d}.npy   (--mode series-means) per manifest series: mean over ALL its tokens of the projected,
                          L2-normalised vectors -> input of `lift3d_pca_probe.py --series-means` (criterion (c))
Transform hook for the agreement script: `scripts/train_olinguito.py:transform` (checkpoint from env OLINGUITO_CKPT).

Usage:
  uv run python scripts/train_olinguito.py --mode train --fold 0
  OLINGUITO_CKPT=outputs/lift3d/olinguito/fold0/proj.pt uv run python scripts/lift3d_slot_agreement.py --select fold \
      --fold 0 --split val --n 40 --min-slots 6 --transform scripts/train_olinguito.py:transform --out ...
  uv run python scripts/train_olinguito.py --mode series-means --fold 0
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lift3d import lift as L  # noqa: E402
from lift3d import manifest as M  # noqa: E402

TOKENS = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
MANIFEST = PROJECT / "cache" / "lift3d_manifest"
FOLDS = PROJECT / "cache" / "folds_k5_reporthash.csv"
SLOTS = L.SLOT_NAMES


class OlinguitoProj(nn.Module):
    def __init__(self, c_in: int = 128, d: int = 64, hidden: int = 128):
        super().__init__()
        self.c_in, self.d, self.hidden = c_in, d, hidden
        self.lin = nn.ModuleList([nn.Linear(c_in, d) for _ in SLOTS])
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x (..., c_in) tokens of slot k -> (normalised (..., d), pre-normalisation (..., d))."""
        z = self.mlp(self.lin[k](x))
        return F.normalize(z, dim=-1), z


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def wait_for_headroom(limit: int) -> None:
    waited = 0
    while (used := gpu_used_mib()) > limit:
        if waited % 300 == 0:
            log(f"  GPU card at {used} MiB > {limit} MiB: waiting")
        time.sleep(15)
        waited += 15


# ------------------------------------------------------------------------------------------------ transform hook
_T: dict = {}


def transform(tokens: np.ndarray, slot_name: str) -> np.ndarray:
    """`lift3d_slot_agreement.py --transform` hook: float32 [S, 24, 24, 128] -> [S, 24, 24, d] projected, normalised."""
    if "net" not in _T:
        ck = torch.load(os.environ["OLINGUITO_CKPT"], map_location="cpu", weights_only=False)
        net = OlinguitoProj(**ck["arch"])
        net.load_state_dict(ck["state"])
        _T["net"] = net.eval()
    with torch.no_grad():
        y, _ = _T["net"](torch.from_numpy(tokens), SLOTS.index(slot_name))
    return y.numpy()


def transform_concat(tokens: np.ndarray, slot_name: str) -> np.ndarray:
    """The token the sitatunga net sees: [projected, normalised d | raw PCA-C] per token (no rescaling)."""
    return np.concatenate([transform(tokens, slot_name), tokens], -1).astype(np.float32)


def transform_concat_balanced(tokens: np.ndarray, slot_name: str) -> np.ndarray:
    """Diagnostic only: [projected (unit norm) | raw / ||raw||] so each half weighs equally in a cosine. The plain concat
    cosine is dominated by the much larger raw PCA-128 norm and reads like the raw tokens."""
    raw = tokens / (np.linalg.norm(tokens, axis=-1, keepdims=True) + 1e-6)
    return np.concatenate([transform(tokens, slot_name), raw], -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ data
def collate_list(items: list[dict]) -> list[dict]:
    """Module-level (not a lambda): forkserver DataLoader workers must be able to pickle it."""
    return items


class Studies(torch.utils.data.Dataset):
    """Per study: present slots, their raw tokens (float16 copies) and 32³ -> token coordinates, frame side."""

    def __init__(self, man: M.Manifest, uids: list[str], tokens_dir: Path):
        self.man, self.uids, self.tokens_dir = man, uids, tokens_dir
        self._tok = None

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, i: int) -> dict:
        if self._tok is None:
            meta = json.loads((self.tokens_dir / "meta.json").read_text())
            self._tok = np.memmap(self.tokens_dir / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
        series, frame, _ = L.study_frame(self.man, self.uids[i])
        P = L.voxel_centres(frame)
        slots, toks, coords = [], [], []
        for k, name in enumerate(SLOTS):
            ss = series.get(name)
            if ss is None:
                continue
            slots.append(k)
            toks.append(torch.from_numpy(np.array(self._tok[ss.offset:ss.offset + ss.n_slices])))
            coords.append(L.token_coords(ss, P, 24).astype(np.float32))
        return {"i": i, "slots": slots, "tokens": toks, "coords": coords, "side": frame.side}


def lift_projected(net: OlinguitoProj, item: dict, dev: torch.device, tok_sample: int, gen: torch.Generator):
    """-> (y [6, d, n, n, n] re-normalised lifted projected vectors, mask [6, n, n, n], sampled pre-norm z [m, d])."""
    vols, coords, zs = {}, {}, []
    for k, t, c in zip(item["slots"], item["tokens"], item["coords"]):
        x = t.to(dev, non_blocking=True).float()                                   # [S, 24, 24, 128]
        y, z = net(x, k)
        vols[SLOTS[k]] = y.permute(3, 0, 1, 2)                                      # [d, S, 24, 24]
        coords[SLOTS[k]] = c
        flat = z.reshape(-1, z.shape[-1])
        idx = torch.randint(0, flat.shape[0], (min(tok_sample, flat.shape[0]),), device=dev, generator=gen)
        zs.append(flat[idx])
    feat, mask = L.lift(vols, coords, item["side"])
    return F.normalize(feat, dim=1), mask, torch.cat(zs)


def vicreg_terms(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(len(z) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss, (off ** 2).sum() / z.shape[1]


def batch_loss(net, items, dev, a, gen):
    lifted = [lift_projected(net, it, dev, a.tok_sample, gen) for it in items]
    n = lifted[0][0].shape[-1]
    grid = torch.stack(torch.meshgrid(*(torch.arange(n, device=dev),) * 3, indexing="ij"), -1).reshape(-1, 3).float()
    anchors, positives, neg_a, neg_a_ok, neg_b, neg_b_ok = [], [], [], [], [], []
    for bi, (y, mask, _) in enumerate(lifted):
        d = y.shape[1]
        yf, mf = y.reshape(6, d, -1), mask.reshape(6, -1)                          # [6, d, V], [6, V]
        cov = mf.sum(0)
        cand = torch.nonzero(cov >= 2).flatten()
        if len(cand) == 0:
            continue
        v = cand[torch.randint(0, len(cand), (min(a.voxels, len(cand)),), device=dev, generator=gen)]   # [A]
        covering = mf[:, v].float()                                                 # [6, A]
        r1 = torch.rand((6, len(v)), device=dev, generator=gen) * covering
        sa = r1.argmax(0)                                                           # anchor slot per voxel
        r2 = torch.rand((6, len(v)), device=dev, generator=gen) * covering
        r2[sa, torch.arange(len(v), device=dev)] = -1.0
        sb = r2.argmax(0)                                                           # a different covering slot
        anchors.append(yf[sa, :, v])                                                # [A, d]
        positives.append(yf[sb, :, v])
        # (a) slot sb at voxels >= min_dist away in the same study, covered by sb
        cand_n = torch.randint(0, n ** 3, (len(v), a.neg_same), device=dev, generator=gen)          # [A, K]
        dist = torch.linalg.norm(grid[cand_n] - grid[v][:, None, :], dim=-1)
        ok = (dist >= a.min_dist) & mf[sb[:, None], cand_n]
        neg_a.append(yf[sb[:, None], :, cand_n])                                    # [A, K, d]
        neg_a_ok.append(ok)
        # (b) the same voxel in the other studies of the batch, any slot covering it there
        nb, okb = [], []
        for bj, (y2, mask2, _) in enumerate(lifted):
            if bj == bi:
                continue
            y2f, m2f = y2.reshape(6, d, -1), mask2.reshape(6, -1)
            cov2 = m2f[:, v].float()
            s2 = (torch.rand((6, len(v)), device=dev, generator=gen) * cov2).argmax(0)
            nb.append(y2f[s2, :, v])
            okb.append(cov2.sum(0) > 0)
        neg_b.append(torch.stack(nb, 1) if nb else torch.zeros((len(v), 0, d), device=dev))
        neg_b_ok.append(torch.stack(okb, 1) if okb else torch.zeros((len(v), 0), dtype=torch.bool, device=dev))
    A, Pp = torch.cat(anchors), torch.cat(positives)
    Na, Na_ok, Nb, Nb_ok = torch.cat(neg_a), torch.cat(neg_a_ok), torch.cat(neg_b), torch.cat(neg_b_ok)
    pos = (A * Pp).sum(-1, keepdim=True)
    la = torch.einsum("ad,akd->ak", A, Na).masked_fill(~Na_ok, float("-inf"))
    lb = torch.einsum("ad,akd->ak", A, Nb).masked_fill(~Nb_ok, float("-inf"))
    logits = torch.cat([pos, la, lb], 1) / a.tau
    nce = F.cross_entropy(logits, torch.zeros(len(A), dtype=torch.long, device=dev))
    var_l, cov_l = vicreg_terms(torch.cat([z for _, _, z in lifted]))
    loss = nce + a.w_var * var_l + a.w_cov * cov_l
    stats = {"nce": float(nce), "var": float(var_l), "cov": float(cov_l), "pos_cos": float(pos.mean()),
             "neg_same_cos": float(la[Na_ok].mean()) if Na_ok.any() else None,
             "neg_other_cos": float(lb[Nb_ok].mean()) if Nb_ok.any() else None, "anchors": int(len(A))}
    return loss, stats


@torch.no_grad()
def val_proxy(net, ds: Studies, dev, shift: int = 4) -> dict:
    """Median over studies of per-study median cosines on cross-plane pairs, projected vs raw PCA-128 tokens."""
    out = {"proj": {"same": [], "shift": [], "other": []}, "raw": {"same": [], "shift": [], "other": []}}
    prev = {}
    for i in range(len(ds)):
        it = ds[i]
        vols_raw, vols_p, coords = {}, {}, {}
        for k, t, c in zip(it["slots"], it["tokens"], it["coords"]):
            x = t.to(dev).float()
            vols_raw[SLOTS[k]] = x.permute(3, 0, 1, 2)
            vols_p[SLOTS[k]] = net(x, k)[0].permute(3, 0, 1, 2)
            coords[SLOTS[k]] = c
        for key, vols in (("raw", vols_raw), ("proj", vols_p)):
            feat, mask = L.lift(vols, coords, it["side"])
            feat = F.normalize(feat, dim=1)
            same, shf, oth = [], [], []
            for a_ in range(6):
                for b_ in range(a_ + 1, 6):
                    if SLOTS[a_].split("_")[0] == SLOTS[b_].split("_")[0]:
                        continue                                                   # cross-plane pairs only
                    both = mask[a_] & mask[b_]
                    if both.sum() < 300:
                        continue
                    same.append(float((feat[a_] * feat[b_]).sum(0)[both].median()))
                    fb = torch.roll(feat[b_], (shift, shift, shift), dims=(1, 2, 3))
                    mb = torch.roll(mask[b_], (shift, shift, shift), dims=(0, 1, 2))
                    bs = mask[a_] & mb
                    if bs.sum() >= 300:
                        shf.append(float((feat[a_] * fb).sum(0)[bs].median()))
                    if key in prev:
                        pf, pm = prev[key]
                        bo = mask[a_] & pm[b_]
                        if bo.sum() >= 300:
                            oth.append(float((feat[a_] * pf[b_]).sum(0)[bo].median()))
            prev[key] = (feat, mask)
            for name, vals in (("same", same), ("shift", shf), ("other", oth)):
                if vals:
                    out[key][name].append(float(np.median(vals)))
    return {k: {n: (float(np.median(v)) if v else None) for n, v in d.items()} for k, d in out.items()}


def split_uids(man: M.Manifest, fold: int, split: str, min_slots: int) -> list[str]:
    folds = pd.read_csv(FOLDS).set_index("StudyInstanceUID")["fold"]
    ok = man.series[man.series["geom_ok"].astype(bool)]
    counts = ok.groupby("study")["slot"].nunique()
    cand = sorted(u for u in counts[counts >= min_slots].index if u in folds.index)
    return [u for u in cand if (folds[u] == fold) == (split == "val")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "series-means"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tokens", type=Path, default=TOKENS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8, help="studies per step")
    ap.add_argument("--voxels", type=int, default=256, help="anchor voxels per study")
    ap.add_argument("--neg-same", type=int, default=32, help="type-(a) negatives per anchor (before masking)")
    ap.add_argument("--min-dist", type=float, default=4.0, help="voxels; 4 = 18 mm")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--w-var", type=float, default=1.0)
    ap.add_argument("--w-cov", type=float, default=0.1)
    ap.add_argument("--tok-sample", type=int, default=512, help="pre-norm tokens per slot for the VICReg terms")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-studies", type=int, default=40)
    ap.add_argument("--limit-steps", type=int, default=0, help="smoke")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    out = a.out or PROJECT / "outputs" / "lift3d" / "olinguito" / f"fold{a.fold}"
    out = out if out.is_absolute() else PROJECT / out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    man = M.load(MANIFEST)
    c_in = int(json.loads((a.tokens / "meta.json").read_text())["shape"][-1])

    if a.mode == "series-means":
        ck = torch.load(out / "proj.pt", map_location="cpu", weights_only=False)
        net = OlinguitoProj(**ck["arch"]).to(dev).eval()
        net.load_state_dict(ck["state"])
        meta = json.loads((a.tokens / "meta.json").read_text())
        tok = np.memmap(a.tokens / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
        ser = man.series
        means = np.zeros((len(ser), net.d), np.float32)
        t0 = time.time()
        with torch.no_grad():
            for j, r in enumerate(ser.itertuples(index=False)):
                if r.slot not in SLOTS:
                    continue
                x = torch.from_numpy(np.array(tok[int(r.offset):int(r.offset) + int(r.n_slices)])).to(dev).float()
                y, _ = net(x.reshape(-1, c_in), SLOTS.index(r.slot))
                means[int(r.series_idx)] = y.mean(0).cpu().numpy()
                if (j + 1) % 2000 == 0:
                    log(f"  series means {j + 1}/{len(ser)} ({time.time() - t0:.0f} s)")
        np.save(out / f"series_means_d{net.d}.npy", means)
        log(f"wrote {out / f'series_means_d{net.d}.npy'} {means.shape} in {time.time() - t0:.0f} s")
        return

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tr_uids = split_uids(man, a.fold, "train", 2)
    va_uids = random.Random(0).sample(split_uids(man, a.fold, "val", 6), a.val_studies)
    ds_tr, ds_va = Studies(man, tr_uids, a.tokens), Studies(man, va_uids, a.tokens)
    net = OlinguitoProj(c_in, a.d, a.hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(ds_tr) // a.batch
    total = a.epochs * steps_per_epoch if not a.limit_steps else a.limit_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    logf = open(out / "train_log.jsonl", "a")
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    log(f"olinguito fold {a.fold}: train {len(ds_tr)} studies (>= 2 slots), val proxy {len(ds_va)} six-slot studies, "
        f"{steps_per_epoch} steps/epoch x {a.epochs}, params {sum(p.numel() for p in net.parameters()):,}")
    v0 = val_proxy(net, ds_va, dev)
    logf.write(json.dumps({"epoch": 0, "val_proxy": v0}) + "\n"); logf.flush()
    log(f"  epoch 0 (untrained) val proxy: {json.dumps(v0)}")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        net.train()
        loader = torch.utils.data.DataLoader(ds_tr, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                             collate_fn=collate_list, drop_last=True, persistent_workers=False,
                                             generator=torch.Generator().manual_seed(a.seed + ep))
        acc = []
        for items in loader:
            if step % 50 == 0:
                wait_for_headroom(a.gpu_limit_mib)
            loss, st = batch_loss(net, items, dev, a, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0))
            opt.step()
            sched.step()
            step += 1
            acc.append({**st, "loss": float(loss), "gnorm": gn})
            if step % 25 == 0:
                blk = {k: float(np.mean([x[k] for x in acc if x[k] is not None])) for k in acc[0]}
                logf.write(json.dumps({"step": step, "epoch": ep + 1, "lr": sched.get_last_lr()[0], **blk}) + "\n"); logf.flush()
                log(f"  ep {ep + 1} step {step}/{total}: " + " ".join(f"{k} {v:.4f}" for k, v in blk.items()) +
                    f" ({time.time() - t0:.0f} s)")
                acc = []
            if step >= total:
                break
        net.eval()
        vp = val_proxy(net, ds_va, dev)
        logf.write(json.dumps({"epoch": ep + 1, "val_proxy": vp, "seconds": round(time.time() - t0)}) + "\n"); logf.flush()
        log(f"  epoch {ep + 1} val proxy: {json.dumps(vp)}")
        torch.save({"arch": {"c_in": c_in, "d": a.d, "hidden": a.hidden}, "state": net.state_dict(), "config": cfg,
                    "epoch": ep + 1, "val_proxy": vp}, out / "proj.pt")
        if step >= total:
            break
    log(f"done: {out / 'proj.pt'}")


if __name__ == "__main__":
    main()
