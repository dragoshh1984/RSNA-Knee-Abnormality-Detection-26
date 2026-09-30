"""Package the per-fold kNN memories for Kaggle: `outputs/kaggle_submission/weights_knnmem/`.

Reproduces EXACTLY the random-25 % subsample `knn_memory_gate.py --mem-frac 0.25` scored
(OOF 0.8770 standalone, 0.8789 blended with wmil+TTA): same seed, same per-label draw order, so
the local verifier can reproduce the registered per-fold number from the packaged files.

Per fold f: memory = windows of the fold-f dump whose study is NOT in fold f, per label t the
windows selected for t (`sel[:, t]`), of which a seeded 25 % are kept for label t's memory.
Written: feat (W, 256) f16 unit-norm, msel (W, 12) bool, y (W, 12) f16.

Usage:  uv run python scripts/package_knn_memory.py [--frac 0.25]
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

WIN = PROJECT / "cache" / "wmil_windows"
OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_knnmem"
TRUE = [f"true__{t}" for t in TARGETS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    ap.add_argument("--user", default="dragoshh1984")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    uids = (WIN / "uids.txt").read_text().splitlines()
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    oof = pd.read_csv(PROJECT / args.prod).set_index("StudyInstanceUID")
    pos = {u: i for i, u in enumerate(uids)}; rows = np.array([pos[u] for u in oof.index])
    y = np.zeros((len(uids), len(TARGETS)), np.float32); y[rows] = (oof[TRUE].to_numpy() > 0.5)

    folds = []
    for f in range(5):
        fdir = WIN / f"fold{f}"
        feat = np.load(fdir / "feat.npy"); sel = np.load(fdir / "sel.npy"); study = np.load(fdir / "study.npy")
        is_val = fold_of[study] == f
        rng = np.random.default_rng(0)                     # SAME draw sequence as the gate script
        msel = np.zeros_like(sel)
        for t in range(len(TARGETS)):
            mi = np.where(sel[:, t] & ~is_val)[0]
            if args.frac < 1.0:
                mi = rng.choice(mi, size=int(len(mi) * args.frac), replace=False)
            msel[mi, t] = True
        keep = msel.any(1)
        fe = torch.nn.functional.normalize(torch.from_numpy(feat[keep]).float(), dim=1).half().numpy()
        out = OUT / f"mem_fold{f}.npz"
        np.savez(out, feat=fe, msel=msel[keep], y=y[study[keep]].astype(np.float16))
        h = hashlib.sha256(fe[:4096].tobytes()).hexdigest()[:16]
        folds.append({"fold": f, "file": out.name, "n_windows": int(keep.sum()),
                      "per_label": [int(x) for x in msel.sum(0)], "sha256_16_head": h,
                      "mb": round(out.stat().st_size / 1e6, 1)})
        print(f"  fold {f}: {keep.sum():,} windows kept of {len(feat):,}  ({out.stat().st_size/1e6:.0f} MB)")
    man = {"kind": "knn_memory", "system": "wmil", "for_weights": "rsna-knee-wmil-weights",
           "readout": "knn_mean", "k": args.k, "topk": 32, "k_eval": 6, "frac": args.frac, "seed": 0,
           "blend_w": 1.0, "local": {"oof_standalone_frac": 0.8770 if args.frac == 0.25 else None,
                                     "oof_blend_wmil_tta_frac": 0.8789 if args.frac == 0.25 else None,
                                     "wmil_tta_oof": 0.8677},
           "folds": folds,
           "notes": "Memory = per-fold train windows (per-label top-32 per series, in that fold checkpoint's "
                    "256-d window space), seeded random subsample. Vote = mean label of k nearest (cosine); "
                    "study score = mean over 32 windows, mean over series. See models/knn-memory-wmil."}
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "RSNA Knee wmil kNN memory (5 folds, 25%)", "id": f"{args.user}/rsna-knee-knnmem",
         "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    print(f"  manifest -> {OUT}/manifest.json  total {sum(f['mb'] for f in folds):.0f} MB")


if __name__ == "__main__":
    main()
