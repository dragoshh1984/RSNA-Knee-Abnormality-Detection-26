"""Prove a packaged fusion system (binturong) reproduces the predictions its folds were scored with. CPU.

Rebuilds each member from the PACKAGE ONLY — the copied checkpoint, the manifest config, the vendored
TIPSv2 snapshot and the manifest's frozen metadata statistics — and re-predicts a seeded sample of that
fold's held-out studies from the training pixel cache, fp32, k_eval from the manifest, no TTA. The result
is compared study x label with the fold's `preds_val.csv` (the file the holdout AUC came from).

Also checks that (a) `preds_val.csv` pairs with the checkpoint (its macro AUC equals the recorded holdout)
and did not change while this ran — a live run rewrites both on every new best — and (b) the frozen
metadata statistics reproduce training's `normalise_meta` on the sampled studies.

The offline predictions came from fp32 on GPU; this is fp32 on CPU. Thresholds: mean |dprob| < 1e-3,
max < 1e-2, Pearson > 0.9999.

Usage:  CUDA_VISIBLE_DEVICES= uv run python scripts/verify_fusion_package.py \\
            --pkg outputs/kaggle_submission/weights_binturong --n 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", type=Path, default=PROJECT / "outputs" / "kaggle_submission" / "weights_binturong")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--n", type=int, default=16, help="held-out studies sampled per fold")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cpu")
    torch.set_num_threads(int(os.environ["RSNA_KNEE_MAX_THREADS"]))

    man = infer_v2.load_manifest(args.pkg)
    uids, C, M = cache_memmap.load(args.cache)
    pos = {u: i for i, u in enumerate(uids)}
    ND = np.load(args.cache / "n_distinct.npy")
    meta_raw = np.load(args.cache / "slot_meta.npy")
    META = infer_v2.apply_meta(meta_raw, M, man["meta_stats"])
    META_train = normalise_meta(meta_raw, M)

    ok, rows = True, []
    for m in sorted(man["members"], key=lambda x: x["fold"]):
        k = int(m["fold"])
        pv_path = PROJECT / Path(m["source_ckpt"]).parent / "preds_val.csv"
        mtime0 = pv_path.stat().st_mtime
        pv = pd.read_csv(pv_path).set_index("StudyInstanceUID")
        auc_file = macro_auc((pv[Y].to_numpy() > 0.5).astype(int), pv[P].to_numpy())
        paired = abs(auc_file - m["holdout"]) < 1e-6
        rng = np.random.default_rng(2026 + k)
        pick = sorted(rng.choice(pv.index.to_numpy(), size=min(args.n, len(pv)), replace=False),
                      key=lambda u: pos[u])
        idx = np.array([pos[u] for u in pick])
        meta_diff = float(np.abs(META[idx] - META_train[idx]).max())

        t0 = time.time()
        model = infer_v2.build_member(args.pkg / m["file"], m["config"], dev)
        t_build = time.time() - t0
        t1 = time.time()
        p = infer_v2.predict_member(model, C, ND, META, M, idx, dev, k_eval=int(m["config"]["k_eval"]),
                                    batch=args.batch)
        t_pred = time.time() - t1
        infer_v2.release(model, dev)

        ref = pv.loc[pick, P].to_numpy()
        d = np.abs(p - ref)
        r = float(np.corrcoef(p.ravel(), ref.ravel())[0, 1])
        unchanged = pv_path.stat().st_mtime == mtime0
        good = paired and unchanged and d.mean() < 1e-3 and d.max() < 1e-2 and r > 0.9999 and meta_diff < 1e-5
        ok &= good
        rows.append({"fold": k, "n": len(idx), "mean_abs": float(d.mean()), "max_abs": float(d.max()),
                     "pearson": r, "preds_auc": auc_file, "holdout": m["holdout"], "paired": paired,
                     "preds_unchanged": unchanged, "meta_max_diff": meta_diff,
                     "build_s": round(t_build, 1), "predict_s": round(t_pred, 1), "pass": bool(good)})
        print(f"fold {k}: n={len(idx)}  mean|d| {d.mean():.2e}  max|d| {d.max():.2e}  pearson {r:.7f}  "
              f"preds AUC {auc_file:.4f} vs holdout {m['holdout']:.4f} ({'paired' if paired else 'NOT PAIRED'})  "
              f"meta max diff {meta_diff:.1e}  preds file {'unchanged' if unchanged else 'CHANGED DURING RUN'}  "
              f"build {t_build:.0f}s predict {t_pred:.0f}s  -> {'PASS' if good else 'FAIL'}", flush=True)

    out = args.pkg.parent / f"verify_{man['system']}.json"
    out.write_text(json.dumps({"pkg": str(args.pkg), "device": "cpu", "rows": rows, "pass": bool(ok)}, indent=1))
    print(f"\n{'PASS' if ok else 'FAIL'}: packaged path vs scored predictions  (wrote {out})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
