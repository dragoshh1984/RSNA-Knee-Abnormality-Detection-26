"""Dump the windows that DRIVE each window-MIL prediction, per fold, for a memory / kNN post-hoc.

WHY. Window-MIL scores every DINOv2 patch and reads the study out as top-32 mean -> max over
series, so the model itself names the ~32 windows per series per label that carried the call.
A memory post-hoc ("are the windows that fired for THIS label near windows that fired on
confirmed-positive training studies, or near the lookalikes that fired on confirmed-negative
ones?") only needs those windows, in the head's own 256-d space, and nothing else.

Per fold f the fold-f checkpoint scores ALL labelled studies (its train fold = the memory, its
held-out fold = the queries); a memory built in fold-g's feature space would be meaningless for
fold-f's head. For every present series we keep the UNION over labels of the per-label top-32
windows (<= 384 of ~3,456), with a (W, 12) mask saying which label(s) selected each window.

Eval-path check: the study-level prediction produced alongside the dump must reproduce the
fold's recorded best_holdout to 2e-4 or the run aborts (same rule as `wmil_keval_sweep.py`).

Output  cache/wmil_windows/fold{f}/  feat (W,256) f16 | logit (W,12) f16 | sel (W,12) bool |
        study (W,) i32 into uids.txt | slot (W,) i8 | meta.json.   ~3-5 GB per fold.

Usage:
    uv run python scripts/wmil_dump_windows.py --folds 0,2
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap, infer_v2  # noqa: E402
from dualstage.data import load_targets  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
OUT = PROJECT / "cache" / "wmil_windows"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("models/wmil-mlp-cv5"))
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--topk", type=int, default=32, help="per-label windows kept per series")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many studies, no AUC check")
    ap.add_argument("--shift", action="store_true", help="apply the TTA 5%% shift view (infer_v2.shift_uint8)")
    ap.add_argument("--out", default=str(OUT), help="dump root; one per view")
    args = ap.parse_args()

    run = PROJECT / args.run
    fs = json.loads((run / "scores_folds.json").read_text())
    recorded = {int(d["fold"]): d["best_holdout"] for d in fs["per_fold_detail"]}
    v = fs.get("variant") or {}
    cfg = {"backbone": v["backbone"], "img": 336, "meta": bool(v["meta"]),
           "window_mil": True, "window_head": v["window_head"], "window_topk": int(v["window_topk"])}

    uids, C, M = cache_memmap.load(str(CACHE))
    ND = np.load(CACHE / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    folds = np.array([fmap[u] for u in uids])
    labelled = np.where(W.sum(1) > 0)[0]
    if args.limit:
        labelled = labelled[: args.limit]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out) if Path(args.out).is_absolute() else PROJECT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "uids.txt").write_text("\n".join(uids))
    np.save(out_root / "fold_of_study.npy", folds.astype(np.int8))
    rng = np.random.default_rng(0)

    for f in [int(x) for x in args.folds.split(",")]:
        fdir = out_root / f"fold{f}"
        if (fdir / "meta.json").is_file() and not args.limit:
            print(f"fold {f}: exists, skip"); continue
        fdir.mkdir(exist_ok=True)
        model = infer_v2.build_member(run / f"fold{f}" / "best.pt", cfg, dev)
        feats, logits, sels, studies, slots = [], [], [], [], []
        pred = np.zeros((len(labelled), Y.shape[1]), np.float32)
        t0 = time.time()
        for b0 in range(0, len(labelled), args.batch):
            sel = labelled[b0:b0 + args.batch]
            present = torch.from_numpy(M[sel] > 0.5).to(dev)
            meta = torch.from_numpy(META[sel]).to(dev)
            imgs = torch.from_numpy(load_triplets(C, ND, sel, args.k_eval, False, rng)).to(dev)
            if args.shift:
                imgs = infer_v2.shift_uint8(imgs)
            with torch.no_grad():
                out, aux = model(imgs, present, meta, return_aux=True)
            if not torch.isfinite(out).all():
                raise RuntimeError("non-finite logits")
            pred[b0:b0 + len(sel)] = torch.sigmoid(out.float()).cpu().numpy()
            wf, wl = aux["window_feat"], aux["window_logits"]              # (N, W, d), (N, W, T)
            idx = present.nonzero(as_tuple=False)                          # (N, 2) batch-row, slot
            n, w_, t = wl.shape
            top = wl.float().topk(min(args.topk, w_), dim=1).indices       # (N, k, T)
            mask = torch.zeros(n, w_, t, dtype=torch.bool, device=dev)
            mask.scatter_(1, top, True)
            keep = mask.any(2)                                             # (N, W)
            feats.append(wf[keep].half().cpu().numpy())
            logits.append(wl[keep].half().cpu().numpy())
            sels.append(mask[keep].cpu().numpy())
            cnt = keep.sum(1).cpu().numpy()
            studies.append(np.repeat(sel[idx[:, 0].cpu().numpy()], cnt).astype(np.int32))
            slots.append(np.repeat(idx[:, 1].cpu().numpy(), cnt).astype(np.int8))
            del imgs, out, aux, wf, wl, mask, keep
            if (b0 // args.batch) % 100 == 0:
                done = b0 + len(sel); el = time.time() - t0
                print(f"  fold {f}: {done}/{len(labelled)}  {el/done:.2f} s/study  "
                      f"ETA {(len(labelled)-done)*el/done/60:.1f} min", flush=True)
        feat = np.concatenate(feats); logit = np.concatenate(logits); selm = np.concatenate(sels)
        study = np.concatenate(studies); slot = np.concatenate(slots)
        val = folds[labelled] == f
        auc = macro_auc((Y[labelled][val] > 0.5).astype(int), pred[val]) if val.any() else float("nan")
        print(f"  fold {f}: {len(feat):,} windows ({len(feat)/len(labelled):.0f}/study), "
              f"{time.time()-t0:.0f}s; held-out AUC {auc:.4f} vs recorded {recorded[f]:.4f}")
        # the recorded score belongs to the (k_eval=6, untransformed) view only
        if not args.limit and args.k_eval == 6 and not args.shift and abs(auc - recorded[f]) > 2e-4:
            raise SystemExit(f"fold {f}: eval path drifted ({auc:.4f} != {recorded[f]:.4f}); dump not written")
        for name, arr in (("feat", feat), ("logit", logit), ("sel", selm), ("study", study), ("slot", slot)):
            np.save(fdir / f"{name}.npy", arr)
        np.save(fdir / "study_pred.npy", pred); np.save(fdir / "study_index.npy", labelled)
        json.dump({"fold": f, "ckpt": str(run / f"fold{f}" / "best.pt"), "k_eval": args.k_eval,
                   "topk": args.topk, "shift": bool(args.shift), "n_windows": int(len(feat)), "n_studies": int(len(labelled)),
                   "heldout_auc": auc, "recorded": recorded[f], "sec": time.time() - t0,
                   "limit": args.limit}, open(fdir / "meta.json", "w"), indent=1)
        infer_v2.release(model, dev)


if __name__ == "__main__":
    main()
