"""S5: Gate #0 embeddings from the S3 tokens, in the format `scripts/gate0_residual.py` reads.

Prefix `cache/embeddings/lift3d_dinob_pca64`:
  _uids.txt     studies (sorted, restricted to those in the production OOF)
  _present.npy  (n, 6) slot presence per `lift.study_frame` (mixed-position rule)
  _cls.npy      (b) NO geometry: per-slot mean PCA-64 token, (n, 6, 64) -> 384-d   [gate0 --view cls]
  _mpatch.npy   (a) GEOMETRY: per slot, PCA-64 tokens lifted to 32³ (§3.4/3.5, no jitter), then a
                masked 4³ average pool (mean over the covered voxels of each 8³ block; 0 if none),
                (n, 6, 4096) -> 24,576-d                                             [gate0 --view mpatch]

Usage:
  PYTHONPATH=src uv run python scripts/lift3d_gate0_embed.py
  uv run python scripts/gate0_residual.py --emb cache/embeddings/lift3d_dinob_pca64 --view cls
  uv run python scripts/gate0_residual.py --emb cache/embeddings/lift3d_dinob_pca64 --view mpatch
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lift3d import lift as L  # noqa: E402
from lift3d import manifest as M  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca64")
    ap.add_argument("--prod", type=Path, default=PROJECT / "models" / "wmil-mlp-cv5" / "oof.csv")
    ap.add_argument("--out", default="cache/embeddings/lift3d_dinob_pca64")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    t0 = time.time()

    man = M.load(PROJECT / "cache" / "lift3d_manifest")
    tmeta = json.loads((args.tokens / "meta.json").read_text())
    if not np.load(args.tokens / "done.npy").all():
        raise SystemExit("token dump incomplete")
    tok = np.memmap(args.tokens / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(tmeta["shape"]))
    pca = np.load(args.tokens / "pca.npz")
    mean64 = (np.load(args.tokens / "series_mean768.npy") - pca["mean"]) @ pca["components"][:64].T

    prod = set(pd.read_csv(args.prod)["StudyInstanceUID"])
    uids = [u for u in sorted(man.series.study.unique()) if u in prod]
    n = len(uids)
    present = np.zeros((n, 6), bool)
    cls = np.zeros((n, 6, 64), np.float32)
    geo = np.zeros((n, 6, 64 * 64), np.float16)
    n_dropped = 0
    for i, u in enumerate(uids):
        ser, frame, dropped = L.study_frame(man, u)
        n_dropped += len(dropped)
        vols = {}
        for k, name in enumerate(L.SLOT_NAMES):
            ss = ser.get(name)
            if ss is None:
                continue
            present[i, k] = True
            cls[i, k] = mean64[ss.series_idx]
            v = torch.from_numpy(np.asarray(tok[ss.offset:ss.offset + ss.n_slices], dtype=np.float32))
            vols[name] = v.permute(3, 0, 1, 2)                              # (64, S, 24, 24)
        feat, mask, _ = L.lift_study(ser, vols, grid=24, frame=frame)       # (6, 64, 32³), (6, 32³)
        m = mask.float().unsqueeze(1)
        num = F.avg_pool3d(feat * m, 8)                                     # (6, 64, 4, 4, 4)
        den = F.avg_pool3d(m, 8)
        pooled = torch.where(den > 0, num / den.clamp_min(1e-6), torch.zeros_like(num))
        geo[i] = pooled.reshape(6, -1).numpy().astype(np.float16)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} studies  {time.time() - t0:.0f}s", flush=True)

    prefix = PROJECT / args.out
    prefix.parent.mkdir(parents=True, exist_ok=True)
    (prefix.parent / (prefix.name + "_uids.txt")).write_text("\n".join(uids))
    np.save(f"{prefix}_present.npy", present)
    np.save(f"{prefix}_cls.npy", cls)
    np.save(f"{prefix}_mpatch.npy", geo)
    print(f"wrote {prefix}_*: {n} studies, presence {present.sum()} slots ({n_dropped} dropped by the "
          f"mixed-position rule), geometry {geo.shape}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
