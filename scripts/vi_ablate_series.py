"""GATE #0 for the variable-input campaign: does REMOVING a series cost score?

The correlational version of this question is confounded and cannot answer it: studies whose series we discard
also have higher prevalence (0.334 vs 0.273), because sicker patients get more sequences ordered, and ROC AUC
moves with prevalence. So this script does the causal version instead -- same studies, same weights, one series
withheld at inference -- which has no prevalence confound by construction.

Reading: if withholding a series costs little, the series are redundant and ADMITTING MORE of them cannot help,
which closes the whole variable-input direction cheaply. If it costs a lot, the 17.4% of series we discard are
carrying signal we never see.

It also measures the thing the set-learning literature warns about: the classifier path pools ACROSS series with
a masked MEAN and window-MIL with a masked MAX, and max is documented to be corrupted by a single high-scoring
outlier. So a max-pooled system should be MORE sensitive to which series it is given, not less.

  uv run python scripts/vi_ablate_series.py --run models/bharal-cls-cv5 --pkg outputs/kaggle_submission/weights_bharalcv5 --system bharalcv5
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage import infer_v2  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402


def macro(y: np.ndarray, p: np.ndarray) -> float:
    s = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if y[:, j].min() != y[:, j].max()]
    return float(np.mean(s))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--min-k", type=int, default=4, help="only studies with at least this many present series")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "variable_input" / "ablate_series.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = json.loads((a.pkg / "manifest.json").read_text())
    entry = next(m for m in man["members"] if int(m["fold"]) == a.fold)
    cfg = entry["config"]
    if cfg.get("xview", {}).get("lq"):
        raise SystemExit("anchored arms need per-token geometry rebuilt per mask; run this on a non-anchored "
                         "package, or extend it to thread xgeo")

    _, uids, C, M, ND, _ = load_real()
    # The raw per-slot metadata, normalised with the PACKAGE's own frozen statistics -- `load_real` returns an
    # already-reduced copy whose column set does not match the manifest's.
    META_raw = np.load(PROJECT / "cache" / "dualstage_24sl_336px" / "slot_meta.npy")
    pos = {u: i for i, u in enumerate(uids)}
    rec = pd.read_csv(a.run / f"fold{a.fold}" / "preds_val.csv")
    idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
    keep = (M[idx] > 0.5).sum(1) >= a.min_k
    idx = idx[keep]
    Y = (rec[[f"true__{t}" for t in TARGETS]].to_numpy()[keep] > 0.5).astype(int)
    print(f"fold {a.fold}: {len(idx)} holdout studies with >= {a.min_k} present series", flush=True)

    META = infer_v2.apply_meta(META_raw, M, man["meta_stats"])
    model = infer_v2.build_member(a.pkg / entry["file"], cfg, dev)
    k_eval = int(cfg["k_eval"])
    kw = dict(k_eval=k_eval, batch=a.batch, n_target=len(TARGETS))

    base = infer_v2.predict_member(model, C, ND, META, M, idx, dev, **kw)
    b = macro(Y, base)
    print(f"  full input: macro AUC {b:.4f}", flush=True)
    res = {"run": str(a.run), "fold": a.fold, "n": int(len(idx)), "full": b, "slots": {}}

    slot_names = [s[0] for s in bconfig.SLOTS]
    for s, name in enumerate(slot_names):
        present_here = (M[idx, s] > 0.5)
        if present_here.sum() < 30:
            print(f"  {name:16s} only {present_here.sum()} studies have it, skipped", flush=True)
            continue
        Md = M.copy()
        Md[idx, s] = 0.0                       # withhold this series from these studies only
        p = infer_v2.predict_member(model, C, ND, META, Md, idx, dev, **kw)
        # Score on the subset that ACTUALLY had the series, else the unaffected studies dilute the delta.
        sub = present_here
        d_all, d_sub = macro(Y, p) - b, macro(Y[sub], p[sub]) - macro(Y[sub], base[sub])
        res["slots"][name] = {"n_with": int(sub.sum()), "delta_all": d_all, "delta_on_affected": d_sub}
        print(f"  drop {name:16s} n={int(sub.sum()):4d}  delta(all) {d_all:+.4f}  "
              f"delta(on the studies that had it) {d_sub:+.4f}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
