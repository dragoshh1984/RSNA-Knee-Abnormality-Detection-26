"""Eval-time controls for a finished query-token run (NEXT_STEPS_queries.md): re-score the fold's holdout with the
token coordinates permuted within each study ("coords", anchored rows) or the slot identities permuted within each
study ("slots", all rows). No retraining. A collapse toward the base's score says the geometry / slot identity is
used; no change says the block ignores it.

  uv run python scripts/lq_eval_shuffle.py models/bharal-wmil --fold 0 [--seeds 3]

Writes models/<run>/fold<k>/shuffle_control.json: plain holdout (must reproduce preds_val.csv), each control's
macro AUC per seed, and the deltas.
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

import train_v2_folds as T  # noqa: E402
from lq_common import load_state_backfilled  # noqa: E402
from dualstage import xview  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402
from xview_step0_check import load_real  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k-eval", type=int, default=6)
    a = ap.parse_args()
    fdir = a.run_dir / f"fold{a.fold}"
    ck = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
    if "xview" not in ck or not ck["xview"].get("lq"):
        raise SystemExit(f"{fdir / 'best.pt'} is not a query-token run (no xview.lq in the checkpoint)")
    cfg = xview.XviewConfig(**ck["xview"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, uids, C, M, ND, META = load_real()
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = StudyNetV2(backbone=ck["backbone"], pretrained=False, n_meta=META.shape[-1], use_meta=bool(ck["meta"]),
                       window_mil=bool(ck["window_mil"]), window_head=ck["window_head"],
                       window_topk=int(ck["window_topk"]), window_zsmooth=ck["window_zsmooth"],
                       window_depth=ck["window_depth"], **T.xview_model_kwargs(argparse.Namespace(xview_cfg=cfg))).to(dev)
    load_state_backfilled(model, ck["model"])
    aux = xview.XviewAux(cfg, model, geom, dev, len(TARGETS), 6)
    rec = pd.read_csv(fdir / "preds_val.csv")
    pos = {u: i for i, u in enumerate(uids)}
    idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
    yv = rec[[f"true__{t}" for t in TARGETS]].to_numpy()
    rec_p = rec[[f"pred__{t}" for t in TARGETS]].to_numpy()

    pv, _ = T.predict(model, C, ND, META, M, idx, dev, a.batch, a.k_eval, xaux=aux)
    out = {"run": str(a.run_dir), "fold": a.fold, "row": cfg.lq, "join": cfg.lq_join,
           "plain": {"auc": float(macro_auc(yv, pv)), "recorded": float(macro_auc(yv, rec_p)),
                     "max_abs_vs_recorded": float(np.abs(pv - rec_p).max())}, "controls": {}}
    print(f"plain {out['plain']}", flush=True)
    controls = (["coords"] if model.xv_lq.anchored else []) + ["slots"]
    for ctrl in controls:
        aucs = []
        for s in range(a.seeds):
            model.xv_lq.eval_shuffle, model.xv_lq.shuffle_seed = ctrl, 1000 * s
            pc, _ = T.predict(model, C, ND, META, M, idx, dev, a.batch, a.k_eval, xaux=aux)
            aucs.append(float(macro_auc(yv, pc)))
            print(f"  {ctrl} seed {s}: {aucs[-1]:.4f}", flush=True)
        model.xv_lq.eval_shuffle = ""
        out["controls"][ctrl] = {"auc_per_seed": aucs, "auc_mean": float(np.mean(aucs)),
                                 "delta_vs_plain": float(np.mean(aucs) - out["plain"]["auc"])}
    if model.xv_lq.anchored:
        out["anchors"] = model.xv_lq.anchor_state()
    (fdir / "shuffle_control.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "anchors"}, indent=1))


if __name__ == "__main__":
    main()
