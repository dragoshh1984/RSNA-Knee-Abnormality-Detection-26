"""Grid-offset TTA for the 3D-lift arms, on cached tokens over a fold's FULL held-out set (coordinator-approved 2026-09-14).

Views (lift3d.infer3d.TTA_VIEWS, the code a notebook would run): identity, +half voxel (2.25 mm) along the canonical
(U, V, W) diagonal, -half voxel. Tokens are unchanged; the grid moves. Probabilities of the views are averaged.

Pre-registered before running:
  primary   `diag3` = mean(identity, +h, -h);  secondary `diag2` = mean(identity, +h)
  ship      only if diag3 macro AUC > no-TTA on markhor fold 0, markhor-f2-s2 fold 2 AND kagu fold 0 (kagu has one
            fold, stated as weaker evidence); otherwise no-TTA only.
  sanity    the identity view must reproduce the fold's preds_val.csv (max |dp| < 1e-4): same eval path as parity.

Eval exactly as the trainer's: train=False (no jitter / dropout), lifted volume fp16, autocast fp16, lift batch 4.
Reports overall / hard / typical (frozen hard cohort) and per-label deltas. GPU use ~1 GB.

Usage:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/lift3d_tta_eval.py \\
      --ckpt markhor=models/markhor/fold0/best.pt kagu=models/kagu/fold0/best.pt markhor-f2-s2=models/markhor-f2-s2/fold2/best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from lift3d import data3d as D  # noqa: E402
from lift3d import infer3d as I  # noqa: E402
from lift3d import manifest as MF  # noqa: E402
from lift3d import net3d as N  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]
OFFSETS = I.TTA_VIEWS["diag3"]                     # identity, +h, -h; diag2 = the first two


class ViewItems(D.StudyTokens):
    """StudyTokens item + the same item at every TTA grid offset (coordinates computed in the loader workers)."""

    def __getitem__(self, j):
        it = super().__getitem__(j)
        return [I.view_items([it], self.entries, off)[0] for off in OFFSETS]


def collate(batch):
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path/to/fold{k}/best.pt")
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca128")
    ap.add_argument("--lift-batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d" / "tta_eval.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    man = MF.load(PROJECT / "cache" / "lift3d_manifest")
    tmeta = json.loads((args.tokens / "meta.json").read_text())
    c_tok = int(tmeta["shape"][-1])
    hard_ids = set(json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])

    runs = {}
    for spec in args.ckpt:
        name, p = spec.split("=", 1)
        ck = torch.load(PROJECT / p, map_location="cpu", weights_only=False)
        runs.setdefault(int(ck["fold"]), []).append((name, PROJECT / p, ck))

    results = {"views": {k: [list(v) if v else None for v in vs] for k, vs in I.TTA_VIEWS.items()}, "runs": []}
    for fold, members in sorted(runs.items()):
        pv = {name: pd.read_csv(path.parent / "preds_val.csv").set_index("StudyInstanceUID") for name, path, _ in members}
        uids = list(next(iter(pv.values())).index)
        for name, _, _ in members:
            if list(pv[name].index) != uids:
                raise SystemExit(f"{name}: preds_val studies differ from the other fold-{fold} run")
        entries = D.build_index(man, uids)
        ds = ViewItems(entries, args.tokens, np.arange(len(entries)), train=False, need_coords=True, jitter=None)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.lift_batch, shuffle=False, num_workers=args.workers,
                                         collate_fn=collate, prefetch_factor=4)
        nets = []
        for name, path, ck in members:
            cfg = ck["config"]
            net = N.TamarawNet(topk=int(cfg["topk"]), c_tok=c_tok, readout=int(cfg["readout"]))
            net.load_state_dict(ck["net"], strict=True)
            nets.append((name, net.to(dev).eval()))
        probs = {name: np.zeros((len(OFFSETS), len(uids), len(TARGETS)), np.float32) for name, _ in nets}
        t0, row = time.time(), 0
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for batch in dl:
                sel = [views[0]["i"] for views in batch]
                present = torch.from_numpy(np.stack([entries[i].present for i in sel])).to(dev)
                for v in range(len(OFFSETS)):
                    feat, mask = N.lift_batch([views[v] for views in batch], dev)
                    mask = mask & present[:, :, None, None, None]
                    for name, net in nets:
                        with torch.autocast("cuda", dtype=torch.float16):
                            z = net(feat, mask)
                        probs[name][v, row:row + len(sel)] = torch.sigmoid(z.float()).cpu().numpy()
                    del feat, mask
                row += len(sel)
        secs = time.time() - t0
        hard = np.array([u in hard_ids for u in uids])
        for name, _, ck in members:
            y = (pv[name][Y].to_numpy() > 0.5).astype(int)
            pr = probs[name]
            pr = np.nan_to_num(pr, nan=0.5)
            variants = {"none": pr[0], "diag2": pr[:2].mean(0), "diag3": pr.mean(0)}
            sanity = float(np.abs(pr[0] - pv[name][P].to_numpy()).max())
            rec = {"run": name, "fold": fold, "n": len(uids), "recorded_holdout": float(ck["holdout"]),
                   "identity_vs_preds_val_max_abs": sanity, "sanity_pass": sanity < 1e-4, "seconds_all_runs": round(secs),
                   "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
            for k, p in variants.items():
                rec[k] = {"overall": macro_auc(y, p), "hard": macro_auc(y[hard], p[hard]),
                          "typical": macro_auc(y[~hard], p[~hard])}
            for k in ("diag2", "diag3"):
                rec[f"delta_{k}"] = {c: rec[k][c] - rec["none"][c] for c in ("overall", "hard", "typical")}
            from sklearn.metrics import roc_auc_score
            rec["per_label_delta_diag3"] = {
                t: float(roc_auc_score(y[:, j], variants["diag3"][:, j]) - roc_auc_score(y[:, j], variants["none"][:, j]))
                for j, t in enumerate(TARGETS) if len(set(y[:, j])) > 1}
            results["runs"].append(rec)
            print(f"{name} fold {fold}: none {rec['none']['overall']:.4f} | diag2 {rec['diag2']['overall']:.4f} "
                  f"({rec['delta_diag2']['overall']:+.4f}) | diag3 {rec['diag3']['overall']:.4f} "
                  f"({rec['delta_diag3']['overall']:+.4f}; hard {rec['delta_diag3']['hard']:+.4f}, typical "
                  f"{rec['delta_diag3']['typical']:+.4f}) | identity vs preds_val {sanity:.1e} | {secs:.0f}s",
                  flush=True)

    need = {"markhor", "markhor-f2-s2", "kagu"}
    got = {r["run"]: r for r in results["runs"]}
    if need <= set(got):
        ship = all(got[n]["delta_diag3"]["overall"] > 0 for n in need) and all(r["sanity_pass"] for r in got.values())
        results["decision"] = {"rule": "diag3 overall AUC > none on markhor f0, markhor-f2-s2 f2 and kagu f0; sanity pass",
                               "ship_diag3": bool(ship)}
        print(f"DECISION: ship diag3 TTA = {ship}")
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
