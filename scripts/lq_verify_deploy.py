"""Two checks that the anchored-query DEPLOY path is the one that was trained (NEXT_STEPS_queries.md).

A. PACKAGE PATH. The packaged member, run through `infer_v2.predict_member` with `xview_deploy.DeployXgeo` over
   the TRAINING geometry, must reproduce the run's own `preds_val.csv` on N holdout studies. This exercises
   `build_member` (does it rebuild the query block?), the packaged weights, and the `xgeo` threading -- everything
   except where the coordinates come from.

B. HEADER PATH. `xview_deploy.geometry_for_chunk`, which reads DICOM headers exactly as the Kaggle decode will,
   must produce the SAME per-token coordinates as the manifest-built `XviewGeometry` on the same studies. This is
   the part that has no equivalent at training time and could silently differ on Kaggle.

  uv run python scripts/lq_verify_deploy.py --run models/bharal-cls --pkg outputs/kaggle_submission/weights_bharalcls --n 40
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
from scipy.stats import spearmanr  # noqa: E402

from dualstage import infer_v2, xview, xview_deploy  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402

OK = "PASS"


def check(name: str, ok: bool, **info) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info, default=str)}", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=40, help="holdout studies for check A")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px",
                    help="the 2D cache the run trained on (e.g. cache/dualstage_32sl_336px_band0298)")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest",
                    help="the lift3d manifest built with that cache's band/slices")
    ap.add_argument("--n-geo", type=int, default=25, help="studies for check B (reads every slice header)")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "smoke_runs" / "queries" / "deploy_verify.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.loads((a.pkg / "manifest.json").read_text())
    entry = next(m for m in man["members"] if int(m["fold"]) == a.fold)
    cfg = entry["config"]
    xcfg = xview.XviewConfig(**cfg["xview"])
    res: dict = {"run": str(a.run), "pkg": str(a.pkg), "fold": a.fold, "xview": cfg["xview"], "checks": []}
    passed = True

    # decode globals (slices / band / crop) from the package, as kaggle_v2 does before geometry_for_chunk
    from rsna_baseline.inference.package import adopt_config_globals
    adopt_config_globals(infer_v2.pixel_group_of(man))
    _, uids, C, M, ND, META = load_real(a.cache)
    geom_train = xview.XviewGeometry.from_manifest(a.manifest, uids, M, ND, xcfg.seed,
                                                   log=lambda *_: None)

    # ---------------------------------------------------------------- A. package path
    rec = pd.read_csv(a.run / f"fold{a.fold}" / "preds_val.csv").head(a.n)
    pos = {u: i for i, u in enumerate(uids)}
    idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
    model = infer_v2.build_member(a.pkg / entry["file"], cfg, dev)
    stats = json.loads(json.dumps(man["meta_stats"]))
    META_pkg = infer_v2.apply_meta(np.load(a.cache / "slot_meta.npy"), M, stats)
    xg = xview_deploy.DeployXgeo(geom_train, xcfg, dev)
    p = infer_v2.predict_member(model, C, ND, META_pkg, M, idx, dev, k_eval=int(cfg["k_eval"]),
                                batch=4, n_target=len(TARGETS), xgeo=xg)
    want = rec[[f"pred__{t}" for t in TARGETS]].to_numpy()
    dmax = float(np.abs(p - want).max())
    rho = float(spearmanr(p.ravel(), want.ravel()).statistic)
    passed &= check("A: packaged member + deploy xgeo reproduces preds_val.csv", dmax <= 2e-3 and rho >= 0.9999,
                    max_abs_delta=dmax, spearman=round(rho, 7), n=len(idx))
    res["checks"].append({"name": "package_path", "max_abs_delta": dmax, "spearman": rho, "n": len(idx)})
    infer_v2.release(model, dev)

    # ---------------------------------------------------------------- B. header path
    # slot_map records as `build_cache` leaves them, rebuilt from the manifest: the same directories and the same
    # slice order, so any difference is in the header reading / pose maths, which is what this check is for.
    from lift3d import manifest as lman
    mf = lman.load(a.manifest)
    sub = [u for u in rec["StudyInstanceUID"]][:a.n_geo]
    rows = mf.series[mf.series["study"].isin(sub)]
    slot_map: dict = {}
    for r in rows.itertuples(index=False):
        o, n = int(r.offset), int(r.n_slices)
        slot_map.setdefault(r.study, {})[r.slot] = {
            "dir": r.dir, "px": float(r.px), "ordered": mf.files[o:o + n],
            "files": mf.files[o:o + n], "SeriesInstanceUID": r.series_uid}
    lat_map = {r.study: (r.side if r.side in ("L", "R") else None) for r in rows.itertuples(index=False)}
    sel_train = np.array([pos[u] for u in sub])
    geom_dep = xview_deploy.geometry_for_chunk(sub, slot_map, lat_map, M[sel_train], ND[sel_train], seed=xcfg.seed)

    k = int(cfg["k_eval"])
    cen = np.tile(np.arange(k), (len(sub), M.shape[1], 1))
    g_tr = geom_train.batch_geometry(sel_train, cen, None, M[sel_train] > 0.5, k)
    g_dp = geom_dep.batch_geometry(np.arange(len(sub)), cen, None, M[sel_train] > 0.5, k)
    same_ok = bool(torch.equal(g_tr.ok, g_dp.ok))
    both = g_tr.ok & g_dp.ok
    dmm = float((g_tr.xyz[both] - g_dp.xyz[both]).abs().max()) if bool(both.any()) else float("nan")
    passed &= check("B: header-built geometry == manifest geometry", same_ok and dmm <= 1e-3,
                    max_abs_mm=dmm, ok_mask_identical=same_ok, n_tokens=int(both.sum()), n_studies=len(sub))
    res["checks"].append({"name": "header_path", "max_abs_mm": dmm, "ok_mask_identical": same_ok,
                          "n_tokens": int(both.sum()), "n_studies": len(sub),
                          "deploy_stats": geom_dep.stats})
    res["ok"] = bool(passed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    print(f"{'PASS' if passed else 'FAIL'} -> {a.out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
