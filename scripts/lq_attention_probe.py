"""Where do the anchored queries actually look? (NEXT_STEPS_queries.md, mechanism check on a finished run)

For a trained anchored-query run (row anchor / compartment), forwards N holdout studies at k_eval with the
attention captured, and reports per query:
  - attention-weighted centroid (canonical mm) and its distance to the learned anchor / the anatomical init,
  - RMS spread of the attention (mm) vs the learned sigma, and the attention mass within 1 / 2 sigma of the anchor,
  - attention mass per slot (series type) and per plane,
  - top-token concentration, and for the finding rows the centroid shift between positive and negative studies.
Writes models/<run>/fold<k>/attention_probe.json and prints a table.

  uv run python scripts/lq_attention_probe.py models/bharal-cls --fold 0 --n 120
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
from dualstage.v2data import load_triplets  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from rsna_baseline.config import SLOTS, TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402

SLOT_NAMES = [s[0] for s in SLOTS]
PLANES = ("Sagittal", "Coronal", "Axial")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=120, help="holdout studies (first n of preds_val.csv)")
    ap.add_argument("--k-eval", type=int, default=6)
    a = ap.parse_args()
    fdir = a.run_dir / f"fold{a.fold}"
    ck = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
    cfg = xview.XviewConfig(**ck["xview"])
    if cfg.lq not in ("anchor", "compartment"):
        raise SystemExit(f"{a.run_dir} is row {cfg.lq!r}: the probe needs an anchored row")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, uids, C, M, ND, META = load_real()
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = StudyNetV2(backbone=ck["backbone"], pretrained=False, n_meta=META.shape[-1], use_meta=bool(ck["meta"]),
                       window_mil=bool(ck["window_mil"]), window_head=ck["window_head"],
                       window_topk=int(ck["window_topk"]), window_zsmooth=ck["window_zsmooth"],
                       window_depth=ck["window_depth"], **T.xview_model_kwargs(argparse.Namespace(xview_cfg=cfg))).to(dev)
    load_state_backfilled(model, ck["model"])
    model.eval()
    aux = xview.XviewAux(cfg, model, geom, dev, len(TARGETS), 6)
    blk = model.xv_lq
    names = blk.anchor_names
    anchor = blk.anchor_mm.detach().cpu().numpy()
    init = blk.anchor_init_mm.cpu().numpy()
    sigma = blk.log_sigma.detach().exp().cpu().numpy()
    Q = len(names)

    rec = pd.read_csv(fdir / "preds_val.csv").head(a.n)
    pos_of = {u: i for i, u in enumerate(uids)}
    idx = np.array([pos_of[u] for u in rec["StudyInstanceUID"]])
    truth = rec[[f"true__{t}" for t in TARGETS]].to_numpy() > 0.5

    # accumulators per query
    cent = np.zeros((len(idx), Q, 3)); rms = np.zeros((len(idx), Q)); m1 = np.zeros((len(idx), Q)); m2 = np.zeros((len(idx), Q))
    slot_mass = np.zeros((len(idx), Q, len(SLOT_NAMES))); plane_mass = np.zeros((len(idx), Q, 3))
    top1 = np.zeros((len(idx), Q)); top32 = np.zeros((len(idx), Q)); ok_mass = np.zeros((len(idx), Q))
    row = 0
    B = 4
    with torch.no_grad():
        for b0 in range(0, len(idx), B):
            sel = idx[b0:b0 + B]
            cen = np.full((len(sel), M.shape[1], a.k_eval), -1, np.int64)
            imgs = torch.from_numpy(load_triplets(C, ND, sel, a.k_eval, False, T._RNG, centres_out=cen)).to(dev)
            m = torch.from_numpy(M[sel]).to(dev).bool()
            mt = torch.from_numpy(META[sel]).to(dev)
            prep = aux.prepare(sel, cen, None, M[sel] > 0.5, a.k_eval, train=False)
            g = prep["g"]
            blk.capture = []
            with torch.autocast("cuda", enabled=False):
                model(imgs, m, mt, xgeo=prep["model"])
            cap = blk.capture[0]; blk.capture = None
            attn, study, pos, w, s_max = cap["attn"].numpy(), cap["study"].numpy(), cap["pos"].numpy(), cap["w"], cap["s_max"]
            xyz, ok, slot, plane = g.xyz.numpy(), g.ok.numpy(), g.slot.numpy(), g.plane.numpy()
            for bi in range(len(sel)):
                ns = np.nonzero(study == bi)[0]
                # gather this study's tokens in padded order
                L_idx, tok_xyz, tok_ok, tok_slot, tok_plane = [], [], [], [], []
                for n in ns:
                    L_idx.append(np.arange(pos[n] * w, (pos[n] + 1) * w))
                    tok_xyz.append(xyz[n * w:(n + 1) * w]); tok_ok.append(ok[n * w:(n + 1) * w])
                    tok_slot.append(np.full(w, slot[n])); tok_plane.append(np.full(w, plane[n]))
                L_idx = np.concatenate(L_idx); tok_xyz = np.concatenate(tok_xyz); tok_ok = np.concatenate(tok_ok)
                tok_slot = np.concatenate(tok_slot); tok_plane = np.concatenate(tok_plane)
                A = attn[bi][:, L_idx]                                          # (Q, Ltok), sums to ~1 per query
                A = A / A.sum(1, keepdims=True).clip(1e-12)
                for q in range(Q):
                    wq = A[q]
                    wo = wq * tok_ok
                    ok_mass[row, q] = wo.sum()
                    wn = wo / max(wo.sum(), 1e-12)
                    c = (wn[:, None] * tok_xyz).sum(0)
                    cent[row, q] = c
                    d2 = ((tok_xyz - anchor[q]) ** 2).sum(1)
                    rms[row, q] = np.sqrt((wn * ((tok_xyz - c) ** 2).sum(1)).sum())
                    m1[row, q] = wn[d2 <= sigma[q] ** 2].sum(); m2[row, q] = wn[d2 <= (2 * sigma[q]) ** 2].sum()
                    for s_ in range(len(SLOT_NAMES)):
                        slot_mass[row, q, s_] = wq[tok_slot == s_].sum()
                    for p_ in range(3):
                        plane_mass[row, q, p_] = wq[tok_plane == p_].sum()
                    srt = np.sort(wq)[::-1]
                    top1[row, q] = srt[0]; top32[row, q] = srt[:32].sum()
                row += 1
            print(f"  {row}/{len(idx)}", flush=True)

    out = {"run": str(a.run_dir), "fold": a.fold, "row": cfg.lq, "n_studies": int(row), "queries": []}
    hdr = f"{'query':17s} {'|cent-anchor|':>13s} {'|anchor-init|':>13s} {'sigma':>6s} {'rms':>6s} {'m<1s':>5s} {'m<2s':>5s} {'top1':>6s} {'top32':>6s}  slots(%)  planes(%)  pos-neg centroid shift"
    print(hdr)
    for q, nm in enumerate(names):
        cq = cent[:row, q]
        dca = np.linalg.norm(cq.mean(0) - anchor[q]); dai = np.linalg.norm(anchor[q] - init[q])
        sm = slot_mass[:row, q].mean(0); pm = plane_mass[:row, q].mean(0)
        entry = {"name": nm, "anchor_mm": anchor[q].tolist(), "init_mm": init[q].tolist(), "sigma_mm": float(sigma[q]),
                 "centroid_mean_mm": cq.mean(0).tolist(), "centroid_to_anchor_mm": float(dca),
                 "centroid_sd_mm": float(np.sqrt(cq.var(0).sum())), "rms_spread_mm": float(rms[:row, q].mean()),
                 "mass_within_1sigma": float(m1[:row, q].mean()), "mass_within_2sigma": float(m2[:row, q].mean()),
                 "mass_on_tokens_with_geometry": float(ok_mass[:row, q].mean()),
                 "top1": float(top1[:row, q].mean()), "top32": float(top32[:row, q].mean()),
                 "slot_mass": dict(zip(SLOT_NAMES, sm.round(4).tolist())), "plane_mass": dict(zip(PLANES, pm.round(4).tolist()))}
        shift = ""
        if cfg.lq == "anchor":
            t = truth[:row, q]
            if t.sum() >= 3 and (~t).sum() >= 3:
                d = cq[t].mean(0) - cq[~t].mean(0)
                entry.update(n_pos=int(t.sum()), pos_neg_shift_mm=d.tolist(), pos_neg_shift_norm_mm=float(np.linalg.norm(d)),
                             rms_pos=float(rms[:row, q][t].mean()), rms_neg=float(rms[:row, q][~t].mean()))
                shift = f"{np.linalg.norm(d):.1f} mm (n+={int(t.sum())}) rms +{rms[:row,q][t].mean():.1f}/-{rms[:row,q][~t].mean():.1f}"
        out["queries"].append(entry)
        print(f"{nm:17s} {dca:13.1f} {dai:13.1f} {sigma[q]:6.1f} {rms[:row,q].mean():6.1f} {m1[:row,q].mean():5.2f} {m2[:row,q].mean():5.2f} "
              f"{top1[:row,q].mean():6.3f} {top32[:row,q].mean():6.3f}  {' '.join(f'{x*100:3.0f}' for x in sm)}  {' '.join(f'{x*100:3.0f}' for x in pm)}  {shift}")
    print("slots:", SLOT_NAMES, "planes:", PLANES)
    (fdir / "attention_probe.json").write_text(json.dumps(out, indent=1))
    print(f"-> {fdir / 'attention_probe.json'}")


if __name__ == "__main__":
    main()
