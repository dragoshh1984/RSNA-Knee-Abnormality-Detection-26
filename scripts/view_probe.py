"""Eval-only inference views on one fold's holdout, through the DEPLOY path (docs/analysis_d4_blend.md 5.4 / 5.5).

Scores a packaged member (`infer_v2.build_member` + `xview_deploy.DeployXgeo`, i.e. exactly what Kaggle runs,
factor-LoRA adapters included) on its own fold's full holdout under several views, and every combination of them:

  k<N>    N triplet centres per series (k=6 is how the members were selected; k=22 is the "dense" evaluation of the
          CoAtNet readers, where every distinct slice of our 24-slice cache is a triplet centre)
  k<N>r   the same centres with each triplet's slice order reversed (`infer_v2.reverse_triplet`, Raptor's TTA)

Leak-free: fold k's member is scored only on fold k's holdout. Each view's predictions are computed once and cached
to `<run>/fold<k>/view_probe_lib.npz`, so combinations are free arithmetic. Combinations average probabilities, as
`predict_member` does across views.

  uv run python scripts/view_probe.py --run models/zorse-cv5 --pkg outputs/kaggle_submission/weights_zorse --fold 0
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import infer_v2, xview, xview_deploy  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402
from xview_step0_check import load_real  # noqa: E402

VIEW_RX = re.compile(r"^k(\d+)(r?)$")


def parse_view(name: str) -> tuple[int, object]:
    m = VIEW_RX.match(name)
    if not m:
        raise ValueError(f"view must look like k6 or k6r, got {name!r}")
    return int(m.group(1)), (infer_v2.reverse_triplet if m.group(2) else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="merged run dir with fold<k>/preds_val.csv")
    ap.add_argument("--pkg", type=Path, required=True, help="packaged weights dir (manifest.json)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--views", default="k6,k6r,k10,k10r,k16,k22,k22r")
    ap.add_argument("--max-combo", type=int, default=3, help="largest view combination scored")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    views = [v.strip() for v in a.views.split(",") if v.strip()]
    if "k6" not in views:
        raise SystemExit("k6 must be among the views: it is the reproduction check and the baseline")
    for v in views:
        parse_view(v)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.loads((a.pkg / "manifest.json").read_text())
    entry = next(m for m in man["members"] if int(m["fold"]) == a.fold)
    cfg = entry["config"]
    if int(cfg["k_eval"]) != 6:
        raise SystemExit(f"member was selected at k_eval={cfg['k_eval']}, this probe assumes 6")
    xcfg = xview.XviewConfig(**cfg["xview"]) if cfg.get("xview") else None

    _, uids, C, M, ND, META = load_real()
    rec = pd.read_csv(a.run / f"fold{a.fold}" / "preds_val.csv")
    pos = {u: i for i, u in enumerate(uids)}
    idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
    y = rec[[f"true__{t}" for t in TARGETS]].to_numpy()
    want = rec[[f"pred__{t}" for t in TARGETS]].to_numpy()
    hard_ids = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
    is_hard = rec["StudyInstanceUID"].isin(hard_ids).to_numpy()

    fdir = a.run / f"fold{a.fold}"
    lib_path = fdir / "view_probe_lib.npz"
    lib: dict[str, np.ndarray] = dict(np.load(lib_path)) if lib_path.exists() else {}
    todo = [v for v in views if v not in lib]
    if todo:
        model = infer_v2.build_member(a.pkg / entry["file"], cfg, dev)
        META_pkg = infer_v2.apply_meta(np.load(PROJECT / "cache" / "dualstage_24sl_336px" / "slot_meta.npy"), M,
                                       man["meta_stats"])
        xg = None
        if xcfg is not None:
            geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, xcfg.seed,
                                                     log=lambda *_: None)
            xg = xview_deploy.DeployXgeo(geom, xcfg, dev)
        for v in todo:
            t0 = time.time()
            lib[v] = infer_v2.predict_member(model, C, ND, META_pkg, M, idx, dev, batch=a.batch,
                                             n_target=len(TARGETS), xgeo=xg, tta=True,
                                             tta_views=[parse_view(v)])
            np.savez(lib_path, **lib)                     # incremental: a crash keeps the views already paid for
            print(f"  view {v}: {time.time() - t0:.0f}s  auc {macro_auc(y, lib[v]):.4f}", flush=True)
        infer_v2.release(model, dev)

    dmax = float(np.abs(lib["k6"] - want).max())
    if dmax > 2e-3:
        raise SystemExit(f"k6 does not reproduce preds_val.csv (max |dp| {dmax:.2e}) -- the probe path is not the "
                         f"path the run was scored on; refusing to report views")

    def score(p: np.ndarray) -> dict:
        return {"auc": float(macro_auc(y, p)), "hard": float(macro_auc(y[is_hard], p[is_hard])),
                "typical": float(macro_auc(y[~is_hard], p[~is_hard]))}

    base = score(lib["k6"])
    rows = []
    for n in range(1, a.max_combo + 1):
        for combo in itertools.combinations(views, n):
            p = np.mean([lib[v] for v in combo], axis=0)
            units = sum(parse_view(v)[0] for v in combo)
            s = score(p)
            rows.append({"views": "+".join(combo), "units_per_member": units, **s,
                         "delta_auc": s["auc"] - base["auc"]})
    rows.sort(key=lambda r: -r["auc"])
    out = {"run": str(a.run), "pkg": str(a.pkg), "fold": a.fold, "n": len(idx), "k6_max_abs_vs_recorded": dmax,
           "baseline_k6": base, "rows": rows}
    (fdir / "view_probe.json").write_text(json.dumps(out, indent=1))
    print(f"k6 reproduces preds_val.csv to {dmax:.1e}; baseline {base}")
    print(f"{'views':28s} {'units':>5s} {'auc':>7s} {'delta':>8s} {'hard':>7s} {'typical':>7s}")
    for r in rows[:15] + [r for r in rows if r["views"] in ("k10+k6", "k10", "k22", "k6r", "k6+k6r")]:
        print(f"{r['views']:28s} {r['units_per_member']:5d} {r['auc']:.4f} {r['delta_auc']:+.4f} "
              f"{r['hard']:.4f} {r['typical']:.4f}")


if __name__ == "__main__":
    main()
