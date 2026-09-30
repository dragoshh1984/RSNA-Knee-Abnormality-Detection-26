"""Prove the PACKAGED kNN-memory path reproduces the scored per-study kNN scores. CPU-capable.

Rebuilds each fold member from `weights_wmil` (packaged .pt + manifest config) and its memory
from `weights_knnmem` (packaged npz, manifest hash checked), runs
`dualstage.knn_memory.knn_member_scores` over a seeded sample of that fold's held-out studies from
the training pixel cache, and compares per study and per label with the offline gate arrays
`outputs/knn_memory/fold{f}_scores_k30_frac0.25.npz` — the arrays the registered 25 %-memory
numbers (0.8770 alone, 0.8789 blended with wmil+TTA) were computed from. Metadata goes through the
dump's `normalise_meta`, so only the memory + vote path is under test.

The offline arrays came from fp16 on GPU; this runs fp32 on CPU, so exact equality is not
expected — near-ties in cosine top-30 can swap. Thresholds: mean |Δ| < 3e-3, max |Δ| < 3e-2,
Pearson > 0.998.

Usage:  CUDA_VISIBLE_DEVICES= uv run python scripts/verify_knn_package.py --folds 0,2 --n 40
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, torch  # noqa: E402
from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.knn_memory import HostMemory, knn_member_scores  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
WIN = PROJECT / "cache" / "wmil_windows"
SUB = PROJECT / "outputs" / "kaggle_submission"
OFF = PROJECT / "outputs" / "knn_memory"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--n", type=int, default=40, help="held-out studies sampled per fold")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(int(os.environ["RSNA_KNEE_MAX_THREADS"]))

    man_w = json.loads((SUB / "weights_wmil" / "manifest.json").read_text())
    kman = json.loads((SUB / "weights_knnmem" / "manifest.json").read_text())
    uids, C, M = cache_memmap.load(str(CACHE))
    ND = np.load(CACHE / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE / "slot_meta.npy"), M)
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    if (WIN / "uids.txt").read_text().splitlines() != list(uids):
        raise SystemExit("dump uids != pixel cache uids; offline arrays are not indexable here")

    ok = True
    for f in [int(x) for x in args.folds.split(",")]:
        t0 = time.time()
        entry = next(e for e in kman["folds"] if int(e["fold"]) == f)
        mem = HostMemory(SUB / "weights_knnmem" / entry["file"], entry).to(dev)
        m = next(mm for mm in man_w["members"] if int(mm["fold"]) == f)
        model = infer_v2.build_member(SUB / "weights_wmil" / m["file"], m["config"], dev)
        cand = np.where(fold_of == f)[0]
        idx = np.sort(np.random.default_rng(1).choice(cand, size=min(args.n, len(cand)), replace=False))
        got = knn_member_scores(model, C, ND, META, M, idx, dev, mem, k_eval=int(kman["k_eval"]),
                                batch=args.batch, topk=int(kman["topk"]), k=int(kman["k"]))
        ref = np.load(OFF / f"fold{f}_scores_k30_frac0.25.npz")["knn_mean"][idx]
        d = np.abs(got - ref); r = float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
        good = d.mean() < 3e-3 and d.max() < 3e-2 and r > 0.998
        ok &= bool(good)
        print(f"  fold {f}: {len(idx)} studies x {got.shape[1]} labels | mean|Δ| {d.mean():.2e}  max|Δ| {d.max():.2e}  "
              f"pearson {r:.5f} | {time.time() - t0:.0f}s -> {'OK' if good else 'MISMATCH'}", flush=True)
        infer_v2.release(model, dev); del mem
    print("\nPASS: packaged kNN-memory path reproduces the scored arrays" if ok else "\nFAIL: see above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
