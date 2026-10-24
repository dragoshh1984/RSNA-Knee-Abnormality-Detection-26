"""Build (or verify) indri's honest OOF base-logit cache for Spirit-as-residual --residual-base-train oof.

For every fold j: the --base member of fold j (models/indri{fsuf}/fold{j}/best.pt) on the studies of fold j (its
own holdout, report-hash folds), at k windows per slot, through the exact `spirit.residual.BaseLogitCache` the
trainer reads (keyed by checkpoint sha256 and k). After one full build, every residual arm on every outer fold reads
its training base from the cache with no GPU cost. Staged launches run this first so the build lands when the GPU
is free (NEXT_STEPS_spirit_faithful.md "OOF base (2026-10-15)").

Verification mode (--limit N, --cache-dir <scratch>): N studies per fold, then the logits are compared with the
member's saved holdout predictions (fold{j}/preds_val.csv at the member's k_eval 6, or fold{j}/preds_val_k{k}.csv
for any other k, e.g. k16 / k22; probabilities): Spearman over all cells and max |sigmoid(logit) - p|.
Any anchored-query v2 member family works as --base, e.g. ruru (indri + ViT-Adapter):
'models/ruru{fsuf}/fold{fold}/best.pt' = ruru/fold0, ruru-f1/fold1, ... ruru-f4/fold4.

  uv run python scripts/build_residual_oof_base.py --folds 0,1,2,3,4 --k 6          # full build (GPU)
  CUDA_VISIBLE_DEVICES= uv run python scripts/build_residual_oof_base.py --folds 1,2 --limit 4 \\
      --cache-dir /tmp/rb --compare                                                    # CPU code-path check
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.env import log  # noqa: E402
from spirit.residual import IndriInputs, member_path, oof_base_logits  # noqa: E402

PROJECT = Path(__file__).parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="models/indri{fsuf}/fold{fold}/best.pt", help="member template ({fold}/{fsuf})")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--k", type=int, default=6, help="windows per slot (indri k_eval 6; = --residual-base-k-train)")
    ap.add_argument("--cache-dir", type=Path, default=PROJECT / "cache" / "residual_base")
    ap.add_argument("--dualstage-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--xv-manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--limit", type=int, default=0, help="verification: first N studies of each fold only")
    ap.add_argument("--compare", action="store_true",
                    help="compare with the member's fold{j}/preds_val.csv (k6) or preds_val_k{k}.csv (other k)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    from dualstage import cache_memmap
    uids = list(cache_memmap.load(args.dualstage_cache)[0])
    inp = IndriInputs(args.dualstage_cache, args.xv_manifest, uids, args.seed, log)   # rows = identity
    fm = dict(pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")[["StudyInstanceUID", "fold"]].values)
    folds = np.array([int(fm[u]) if u in fm else -1 for u in uids])
    want = [int(x) for x in args.folds.split(",")]
    idx = np.concatenate([np.where(folds == j)[0][:args.limit] if args.limit else np.where(folds == j)[0]
                          for j in want])
    log(f"OOF BASE build: folds {want}, {len(idx)} studies, k{args.k}, device {dev}, cache {args.cache_dir}")
    z, _ = oof_base_logits(args.base, folds, idx, args.k, args.cache_dir, inp, dev, PROJECT, log=log)
    log(f"OOF BASE build done: {len(idx)} studies in {time.time() - t0:.0f}s")
    if not args.compare:
        return
    for j in want:
        pfile = member_path(args.base, j, PROJECT).parent / ("preds_val.csv" if args.k == 6 else f"preds_val_k{args.k}.csv")
        if not pfile.is_file():
            raise SystemExit(f"--compare: {pfile} not found (no saved k{args.k} holdout predictions for fold {j})")
        pv = pd.read_csv(pfile).set_index("StudyInstanceUID")
        sub = idx[folds[idx] == j]
        p_ours = 1.0 / (1.0 + np.exp(-z[sub].astype(np.float64)))
        p_saved = pv.loc[[uids[i] for i in sub], [f"pred__{t}" for t in TARGETS]].to_numpy(np.float64)
        flat = pd.DataFrame({"a": p_ours.ravel(), "b": p_saved.ravel()})
        rho = flat.corr(method="spearman").iloc[0, 1]
        log(f"  fold {j} vs {pfile.name}: {len(sub)} studies, Spearman (all cells) {rho:.6f}, max |p - p_saved| "
            f"{np.abs(p_ours - p_saved).max():.2e}")


if __name__ == "__main__":
    main()
