"""Cross-fit frozen-feature bank from the `v2-dino-frozen6` fold encoders.

Every study's features come from the encoder that **never trained on it**: study i sits in
fold k, so encoder k produces its features. Using one encoder for everything would give its
own training studies memorised features — those encoders sit at train AUC 0.91-0.95 against
val 0.84-0.87 — and a stage-2 head fitted on them would be learning from a set no test study
resembles. This is stacking, and it only works built this way.

Sixteen triplet positions are cached although evaluation uses six. Freezing the encoder
destroys every image-space augmentation the model had (affine warp, intensity jitter, coarse
dropout); sampling 6 of 16 per epoch is the only augmentation left, and without it a head
with a few hundred thousand parameters memorises 4,407 studies in a handful of epochs.

Output (~487 MB fp16):
    feats.npy     (n_study, 6, 16, 384) float16
    mask.npy      (n_study, 6)          float32   slot present
    meta.npy      (n_study, 6, 4)       float32   normalised with the TRAINING statistics
    y.npy         (n_study, 12)         float32   derived targets
    fold.npy      (n_study,)            int8
    uids.json     study order
    manifest.json encoders, checkpoints, k, split, dtype

Usage:
  uv run python scripts/build_featbank.py --out cache/featbank_v2dino_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage import cache_memmap, infer_v2
from dualstage.data import ensure_root, load_targets
from dualstage.v2data import triplet_centres

PROJECT = Path(__file__).parent.parent


@torch.no_grad()
def encode_studies(model, C, ND, M, idx, dev, k: int, batch: int, log) -> np.ndarray:
    """(len(idx), n_slot, k, feat_dim) float16.

    Triplet centres are the DETERMINISTIC spread (`jitter=False`) at k=16, so the bank is a
    fixed, reproducible object; the randomness that serves as augmentation happens later, when
    stage 2 samples 6 of these 16.
    """
    n_slot = C.shape[1]
    feat_dim = model.feat_dim
    out = np.zeros((len(idx), n_slot, k, feat_dim), np.float16)
    rng = np.random.default_rng(0)

    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        # (b, n_slot, k, 3, H, W) — same loader training and inference use.
        from dualstage.v2data import load_triplets
        imgs = torch.from_numpy(load_triplets(C, ND, sel, k, False, rng)).to(dev)
        b, s, kk = imgs.shape[:3]
        present = torch.from_numpy(M[sel] > 0.5).to(dev)
        ii = present.nonzero(as_tuple=False)
        if ii.numel() == 0:
            continue
        x = imgs[ii[:, 0], ii[:, 1]]                      # (N, k, 3, H, W)
        n = x.shape[0]
        x = x.reshape(n * kk, *x.shape[2:]).float().div_(255.0)
        x = (x - model.px_mean) / model.px_std
        f = model.encoder(x).reshape(n, kk, feat_dim)     # pre-pool, per triplet
        buf = torch.zeros(b, s, kk, feat_dim, device=dev, dtype=f.dtype)
        buf[ii[:, 0], ii[:, 1]] = f
        out[b0:b0 + b] = buf.half().cpu().numpy()
        del imgs, x, f, buf
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2-dino-frozen6")
    ap.add_argument("--pkg", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "weights_v2")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "featbank_v2dino_v1")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="smoke mode: N studies per fold")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = infer_v2.load_manifest(args.pkg)

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = infer_v2.apply_meta(np.load(args.cache / "slot_meta.npy"), M, man["meta_stats"])

    folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    fold_of = np.array([fmap[u] for u in uids], np.int8)

    train_df = pd.read_csv(ensure_root() / "train.csv")
    Y, _, label_src = load_targets(train_df, list(uids))

    n_slot, feat_dim = C.shape[1], 384
    feats = np.zeros((len(uids), n_slot, args.k, feat_dim), np.float16)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device {dev} · {len(uids)} studies · k={args.k} · "
          f"bank {feats.nbytes / 1e6:.0f} MB fp16")
    print(f"label source: {label_src}")

    t_all = time.time()
    encoded: list[np.ndarray] = []
    for k in range(5):
        m = next(mm for mm in man["members"] if mm["fold"] == k)
        idx = np.flatnonzero(fold_of == k)
        if args.limit:
            idx = idx[:args.limit]
        model = infer_v2.build_member(args.pkg / m["file"], m["config"], dev)
        if model.feat_dim != feat_dim:
            raise SystemExit(f"expected feat_dim {feat_dim}, got {model.feat_dim}")
        t0 = time.time()
        feats[idx] = encode_studies(model, C, ND, M, idx, dev, args.k, args.batch, print)
        encoded.append(idx)
        infer_v2.release(model, dev)
        el = time.time() - t0
        print(f"  fold {k}: {len(idx):>4} studies from encoder {k} "
              f"(holdout {m['holdout']:.4f}) · {el:.0f}s · {len(idx) / el:.1f} study/s")

    # A slot that is present must not be all-zero, and an absent one must be. Scoped to the
    # studies actually encoded, or --limit trips it on the 4,347 rows it deliberately skipped.
    enc = np.concatenate(encoded)
    present = M > 0.5
    nz = (np.abs(feats).sum(axis=(2, 3)) > 0)
    bad_present = int((present[enc] & ~nz[enc]).sum())
    bad_absent = int((~present[enc] & nz[enc]).sum())
    if bad_present or bad_absent:
        raise SystemExit(f"bank/mask disagree over {len(enc)} encoded studies: "
                         f"{bad_present} present-but-empty, {bad_absent} absent-but-filled")
    if args.limit:
        print(f"SMOKE MODE: only {len(enc)}/{len(uids)} studies encoded — bank is partial")

    np.save(args.out / "feats.npy", feats)
    np.save(args.out / "mask.npy", M)
    np.save(args.out / "meta.npy", META)
    np.save(args.out / "y.npy", Y)
    np.save(args.out / "fold.npy", fold_of)
    (args.out / "uids.json").write_text(json.dumps(list(uids)))
    (args.out / "manifest.json").write_text(json.dumps({
        "source_run": args.run.name, "package": str(args.pkg),
        "cross_fit": True, "k": args.k, "feat_dim": feat_dim, "dtype": "float16",
        "split": "cache/folds_k5_reporthash.csv",
        "encoders": {str(mm["fold"]): {"file": mm["file"], "sha256_16": mm["sha256_16"],
                                       "holdout": mm["holdout"]} for mm in man["members"]},
        "label_source": label_src,
        "note": ("Each study's features come from the encoder of ITS OWN fold, which never "
                 "trained on it. Honest only under the split named above — reusing it under "
                 "a different split leaks."),
    }, indent=1))

    # float32 for the statistics: np.std over ~1.2e8 float16 values overflows to inf in the
    # accumulator even when every stored value is perfectly in range.
    sub = np.zeros(len(uids), bool)
    sub[enc] = True
    f = feats[present & sub[:, None]].astype(np.float32)
    print(f"\nwrote {args.out} in {time.time() - t_all:.0f}s")
    print(f"encoded present slots {f.shape[0]} · mean {f.mean():+.4f} sd {f.std():.4f} · "
          f"range [{f.min():+.2f}, {f.max():+.2f}] · absmax {np.abs(f).max():.2f} "
          f"(fp16 limit 65504) · finite {bool(np.isfinite(f).all())}")


if __name__ == "__main__":
    main()
