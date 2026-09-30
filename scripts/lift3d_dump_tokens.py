"""S3 of NEXT_STEPS_3d_lift: frozen DINOv2-B tokens of EVERY slot slice -> PCA-64 -> memmap.

Modes
  time   encode the first --limit-images triplets, no writes; report img/s, GPU memory, projection.
  pca    fit PCA on --pca-tokens tokens sampled uniformly from --pca-studies random studies (seed 2026):
         exact mean/covariance accumulated on the GPU in float64 over the sampled tokens, eigh.
         Saves pca.npz with the top-128 components (PCA-128 fallback needs no refit).
         Label-free and fixed at deployment -> no label leakage.
  dump   all 678,385 slices -> tokens.f16 [n_slices, 24, 24, 64] indexed by the manifest's global slice
         offset (DICOM order, never reversed), + series_mean768.npy [n_series, 768] (mean over every
         token of the series, for the PCA-loss probe). Resumable: a series is marked done only after
         its rows are written and fdatasync'ed.

Encoder input (plan §3.3): triplet centred on every DICOM slice k, channels (k-1, k, k+1) edge-
replicated; right-knee sagittal (k+1, k, k-1). Pixels = S2 cache (bit-identical to the 2D cache),
/255, ImageNet mean/std (as `dualstage.v2model`), timm `vit_base_patch14_dinov2.lvd142m` img_size 336,
eval, fp16 autocast, patch tokens `forward_features(x)[:, 1:]`.

GPU sharing: every --gpu-check-every batches the total card memory is read from nvidia-smi; above
--gpu-limit-mib the dump pauses (logged) until it drops.

Usage:
  export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
  PYTHONPATH=src uv run python scripts/lift3d_dump_tokens.py --mode time --limit-images 5000
  PYTHONPATH=src uv run python scripts/lift3d_dump_tokens.py --mode pca
  PYTHONPATH=src nohup uv run python scripts/lift3d_dump_tokens.py --mode dump > outputs/lift3d/tokens_dump.log 2>&1 &
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lift3d import manifest as M  # noqa: E402

BACKBONE = "vit_base_patch14_dinov2.lvd142m"
IMG, TOK, D = 336, 24, 768


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def wait_for_headroom(limit_mib: int) -> None:
    waited = 0
    while (used := gpu_used_mib()) > limit_mib:
        if waited % 300 == 0:
            log(f"  GPU memory {used} MiB > limit {limit_mib} MiB: pausing")
        time.sleep(15)
        waited += 15
    if waited:
        log(f"  resumed after {waited}s (GPU {gpu_used_mib()} MiB)")


def triplet_index(n: int, reverse: bool) -> np.ndarray:
    """[n, 3] slice indices per centre k: (k-1, k, k+1) edge-replicated, reversed for R sagittal."""
    k = np.arange(n)
    idx = np.stack([np.clip(k - 1, 0, n - 1), k, np.clip(k + 1, 0, n - 1)], 1)
    return idx[:, ::-1].copy() if reverse else idx


def producer(jobs, pix, batch: int, q: queue.Queue) -> None:
    """Background: series jobs -> pinned (uint8 [B,3,336,336], series_idx [B], slice k [B]) batches."""
    buf, sid, kk = [], [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).pin_memory()
        q.put((x, np.array(sid), np.array(kk)))
        buf.clear(); sid.clear(); kk.clear()

    try:
        for series_idx, offset, n, reverse in jobs:
            vol = np.asarray(pix[offset:offset + n])                       # one sequential read
            tri = vol[triplet_index(n, reverse)]                            # [n, 3, 336, 336]
            for k in range(n):
                buf.append(tri[k]); sid.append(series_idx); kk.append(k)
                if len(buf) == batch:
                    flush()
        if buf:
            flush()
    finally:
        q.put(None)


class Encoder:
    def __init__(self, dev):
        import timm
        self.m = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=IMG).to(dev).eval()
        if self.m.num_prefix_tokens != 1:
            raise RuntimeError(f"expected 1 prefix token, got {self.m.num_prefix_tokens}")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.to(self.dev, non_blocking=True).float().div_(255.0)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16):
            t = self.m.forward_features(x)[:, 1:]
        return t.float()                                                    # (B, 576, 768)


def series_jobs(man: M.Manifest, idxs) -> list[tuple[int, int, int, bool]]:
    s = man.series
    return [(int(i), int(s.offset.iat[i]), int(s.n_slices.iat[i]),
             bool(s.side.iat[i] == "R" and s.plane.iat[i] == "Sagittal")) for i in idxs]


def run_stream(enc, jobs, pix, batch, on_batch, limit_images=0, gpu_limit=0, check_every=50):
    q: queue.Queue = queue.Queue(maxsize=6)
    th = threading.Thread(target=producer, args=(jobs, pix, batch, q), daemon=True)
    th.start()
    n_img, nb, t0 = 0, 0, time.time()
    while (item := q.get()) is not None:
        x, sid, kk = item
        if gpu_limit and nb % check_every == 0:
            wait_for_headroom(gpu_limit)
        on_batch(enc(x), sid, kk)
        n_img += len(sid); nb += 1
        if nb % 200 == 0:
            el = time.time() - t0
            log(f"  {n_img} images  {n_img / el:.0f} img/s  GPU max reserved "
                f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
        if limit_images and n_img >= limit_images:
            break
    return n_img, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["time", "pca", "dump"])
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--slices", type=Path, default=PROJECT / "cache" / "lift3d_slices_336")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca64")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit-images", type=int, default=5000)
    ap.add_argument("--pca-studies", type=int, default=400)
    ap.add_argument("--pca-tokens", type=int, default=2_000_000)
    ap.add_argument("--n-comp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu-limit-mib", type=int, default=30500,
                    help="pause while the WHOLE card uses more than this: the coordinator limit is 30.5 of "
                         "the 32.6 nvidia-smi reports (32607 MiB total), i.e. 30500 MiB")
    ap.add_argument("--sync-every", type=float, default=60.0)
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    man = M.load(args.manifest)
    s = man.series
    smeta = json.loads((args.slices / "meta.json").read_text())
    if not np.load(args.slices / "done.npy").all():
        raise SystemExit("S2 slice cache incomplete")
    pix = np.memmap(args.slices / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(smeta["shape"]))
    args.out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(dev)
    log(f"{BACKBONE} loaded; GPU card used {gpu_used_mib()} MiB before any batch")

    if args.mode == "time":
        torch.cuda.reset_peak_memory_stats()
        jobs = series_jobs(man, range(len(s)))
        seen = []

        def cb(t, sid, kk):
            seen.append(len(sid))
            torch.cuda.synchronize()

        # warm-up excluded from the rate: first 5 batches
        n_warm, t_w = run_stream(enc, jobs[:10], pix, args.batch, cb, limit_images=5 * args.batch)
        n, el = run_stream(enc, jobs, pix, args.batch, cb, limit_images=args.limit_images)
        ips = n / el
        total = int(man.meta["n_slices_total"])
        pca_imgs = int(s[s.study.isin(sorted(s.study.unique())[:args.pca_studies])].n_slices.sum())
        res = {"images": n, "seconds": round(el, 1), "img_per_s": round(ips, 1), "batch": args.batch,
               "gpu_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
               "gpu_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
               "card_used_mib_now": gpu_used_mib(),
               "projected_dump_min": round(total / ips / 60, 1),
               "projected_pca_pass_min": round(pca_imgs / ips / 60, 1)}
        (args.out / "timing.json").write_text(json.dumps(res, indent=1))
        log(f"TIMING {json.dumps(res)}")
        return

    if args.mode == "pca":
        rng = np.random.default_rng(args.seed)
        studies = sorted(s.study.unique())
        chosen = set(rng.choice(studies, size=args.pca_studies, replace=False))
        idxs = np.flatnonzero(s.study.isin(chosen).to_numpy())
        n_images = int(s.n_slices.to_numpy()[idxs].sum())
        per_img = int(np.ceil(args.pca_tokens / n_images))
        log(f"PCA: {len(chosen)} studies, {len(idxs)} series, {n_images} images, {per_img} tokens/image "
            f"-> ~{per_img * n_images} tokens")
        acc = {"n": 0, "sum": torch.zeros(D, dtype=torch.float64, device=dev),
               "xtx": torch.zeros(D, D, dtype=torch.float64, device=dev)}
        gen = torch.Generator(device=dev).manual_seed(args.seed)

        def cb(t, sid, kk):
            B = t.shape[0]
            pos = torch.rand(B, TOK * TOK, device=dev, generator=gen).argsort(1)[:, :per_img]
            x = t.gather(1, pos.unsqueeze(-1).expand(-1, -1, D)).reshape(-1, D).double()
            acc["n"] += x.shape[0]
            acc["sum"] += x.sum(0)
            acc["xtx"] += x.T @ x

        n, el = run_stream(enc, series_jobs(man, idxs), pix, args.batch, cb, gpu_limit=args.gpu_limit_mib)
        mean = acc["sum"] / acc["n"]
        cov = acc["xtx"] / acc["n"] - torch.outer(mean, mean)
        ev, vec = torch.linalg.eigh(cov)
        order = ev.argsort(descending=True)
        ev, vec = ev[order].cpu().numpy(), vec[:, order].T.cpu().numpy()     # rows = components
        ratio = ev / ev.sum()
        np.savez(args.out / "pca.npz", mean=mean.cpu().numpy().astype(np.float32),
                 components=vec[:128].astype(np.float32), eigvals=ev.astype(np.float64),
                 n_tokens=acc["n"], seed=args.seed, studies=np.array(sorted(chosen)))
        res = {"n_tokens": int(acc["n"]), "n_images": n, "seconds": round(el, 1),
               "explained_64": float(ratio[:64].sum()), "explained_128": float(ratio[:128].sum()),
               "explained_32": float(ratio[:32].sum()), "top5": ratio[:5].round(4).tolist()}
        (args.out / "pca_fit.json").write_text(json.dumps(res, indent=1))
        log(f"PCA {json.dumps(res)}")
        return

    # ---------------- dump ----------------
    pca = np.load(args.out / "pca.npz")
    mu = torch.from_numpy(pca["mean"]).to(dev)
    W = torch.from_numpy(pca["components"][:args.n_comp]).to(dev)            # (C, 768)
    total = int(man.meta["n_slices_total"])
    shape = (total, TOK, TOK, args.n_comp)
    tok_path = args.out / "tokens.f16"
    nbytes = int(np.prod(shape)) * 2
    meta = {"shape": list(shape), "dtype": "float16", "backbone": BACKBONE, "img": IMG,
            "n_comp": args.n_comp, "pca": "pca.npz (top-n_comp rows of components)",
            "manifest_created": man.meta["created"], "index": "global slice offset (manifest)",
            "input": "triplet (k-1,k,k+1) edge-replicated; R sagittal (k+1,k,k-1); ImageNet norm; fp16"}
    meta_path = args.out / "meta.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if old.get("shape") != meta["shape"] or old.get("manifest_created") != meta["manifest_created"]:
            raise SystemExit(f"{args.out} holds a different dump ({old.get('shape')}); refusing")
    if not tok_path.is_file():
        with open(tok_path, "wb") as f:
            f.truncate(nbytes)
    elif tok_path.stat().st_size != nbytes:
        raise SystemExit(f"{tok_path} size mismatch")
    meta_path.write_text(json.dumps(meta, indent=1))
    toks = np.memmap(tok_path, dtype=np.float16, mode="r+", shape=shape)
    done_p, mean_p = args.out / "done.npy", args.out / "series_mean768.npy"
    done = np.load(done_p) if done_p.is_file() else np.zeros(len(s), bool)
    smean = np.load(mean_p) if mean_p.is_file() else np.zeros((len(s), D), np.float32)
    todo = [i for i in range(len(s)) if not done[i]]
    n_todo = int(s.n_slices.to_numpy()[todo].sum()) if todo else 0
    log(f"dump: {len(todo)} series / {n_todo} images to go ({int(done.sum())} done)")
    if not todo:
        return
    acc_sum = {}
    remaining = {int(i): int(s.n_slices.iat[i]) for i in todo}
    fd = os.open(tok_path, os.O_RDONLY)
    finished: list[int] = []
    last_sync = [time.time()]

    def checkpoint():
        toks.flush()
        os.fdatasync(fd)
        for i in finished:
            done[i] = True
        finished.clear()
        for p, a in ((mean_p, smean), (done_p, done)):
            tmp = p.with_name(p.stem + ".tmp.npy")
            np.save(tmp, a)
            os.replace(tmp, p)

    def cb(t, sid, kk):
        z = ((t - mu) @ W.T).half().reshape(-1, TOK, TOK, args.n_comp).cpu().numpy()
        tsum = t.double().sum(1)                                            # (B, 768)
        rows = s.offset.to_numpy()[sid] + kk
        toks[rows] = z
        for b, i in enumerate(sid.tolist()):
            acc_sum[i] = acc_sum.get(i, 0) + tsum[b]
            remaining[i] -= 1
            if remaining[i] == 0:
                smean[i] = (acc_sum.pop(i) / (int(s.n_slices.iat[i]) * TOK * TOK)).float().cpu().numpy()
                finished.append(i)
        if time.time() - last_sync[0] > args.sync_every:
            checkpoint()
            last_sync[0] = time.time()

    t0 = time.time()
    try:
        n, el = run_stream(enc, series_jobs(man, todo), pix, args.batch, cb, gpu_limit=args.gpu_limit_mib)
    finally:
        checkpoint()
        os.close(fd)
    log(f"dump finished this run: {n} images in {el:.0f}s = {n / max(el, 1e-9):.0f} img/s; "
        f"done {int(done.sum())}/{len(s)} series; GPU max reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB; "
        f"{time.time() - t0:.0f}s wall")


if __name__ == "__main__":
    main()
