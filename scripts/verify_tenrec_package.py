"""Parity gate for the tenrec deploy path (wmil ×5 k6 + babirusa consensus + per-fold heads), both variants.

For each fold k, 16 seeded held-out studies are run from raw training DICOMs through `lift3d.infer_tenrec` with ONLY
the fold-k wmil member (from the wmil weights package) and the packaged fold-k heads. Compared with what produced
tenrec's scored OOF:
  k6        runtime k6 probabilities vs models/wmil-mlp-cv5/fold{k}/preds_val.csv (the stacker's logit input)
  logits    runtime per-slice patch logits at every slice a variant reads vs cache/lift3d_babirusa_logits/fold{k}
  features  runtime consensus features / slot flags vs cache/embeddings/lift3d_babirusa_consensus_{step3,band}
  head      runtime head probabilities vs the reference OOF (outputs/lift3d/tenrec_ref_oof_<variant>.csv, which
            reproduces the recorded per-fold AUCs exactly)
  controls  head(cached features, recorded k6)  -> must equal the reference (head parameters)
            head(runtime features, recorded k6) -> isolates feature / logit numerics
            head(cached features, runtime k6)   -> isolates the k6 readout
Gate (coordinator): head mean |dp| ~1e-4 or better -> PASS if mean < 1e-4 and max < 1e-3 on every fold and variant.

Usage:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/verify_tenrec_package.py --device cuda --dump-chunk 8 --k6-batch 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import verify_lift3d_package as VL  # noqa: E402
from lift3d import infer_tenrec as T  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.env import find_root  # noqa: E402

P = [f"pred__{t}" for t in TARGETS]
OUT = PROJECT / "outputs" / "kaggle_submission"


def head_apply(S, h, logit, feats, pres):
    ph = np.zeros((len(logit), len(TARGETS)))
    for j in range(len(TARGETS)):
        X = S.design(logit, feats, pres, j)
        ph[:, j] = 1.0 / (1.0 + np.exp(-(((X - h["mean"][j]) / h["scale"][j]) @ h["coef"][j] + h["intercept"][j])))
    return ph


def to_logit(p):
    p = np.asarray(p, np.float64).clip(1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dump-chunk", type=int, default=8)
    ap.add_argument("--k6-batch", type=int, default=1)
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ["RSNA_KNEE_MAX_THREADS"]))
    bconfig.ROOT = find_root()
    variants = ("step3", "band")
    BC, S = T.stack_modules()
    tpkg, tman = T.find_head_package(OUT / "weights_tenrec")
    ref = {v: pd.read_csv(PROJECT / tman["variants"][v]["reference_oof"]).set_index("StudyInstanceUID") for v in variants}
    emb = {}
    for v in variants:
        pre = PROJECT / tman["variants"][v]["features_source"]
        uids = (pre.parent / (pre.name + "_uids.txt")).read_text().splitlines()
        emb[v] = (dict(zip(uids, range(len(uids)))), np.load(f"{pre}_cls.npy").reshape(len(uids), -1),
                  np.load(f"{pre}_present.npy"))
    report = {"device": args.device, "dump_chunk": args.dump_chunk, "k6_batch": args.k6_batch, "folds": []}
    ok = True
    for k in [int(x) for x in args.folds.split(",")]:
        rec = pd.read_csv(PROJECT / "models" / "wmil-mlp-cv5" / f"fold{k}" / "preds_val.csv").set_index("StudyInstanceUID")
        dser = pd.read_csv(PROJECT / "cache" / "lift3d_babirusa_logits" / f"fold{k}" / "series.csv")
        dmeta = json.loads((PROJECT / "cache" / "lift3d_babirusa_logits" / f"fold{k}" / "meta.json").read_text())
        dmm = np.memmap(PROJECT / "cache" / "lift3d_babirusa_logits" / f"fold{k}" / "logits.f16", dtype=np.float16,
                        mode="r", shape=tuple(dmeta["shape"]))
        drow = {(r.study, r.slot): int(r.row_offset) for r in dser.itertuples(index=False)}
        pool_ids = ref["step3"].index[ref["step3"]["fold"] == k].to_numpy()
        rng = np.random.default_rng(2026 + k)
        pick = sorted(rng.choice(pool_ids, size=min(args.n, len(pool_ids)), replace=False))
        slot_map, lat_map = VL.slot_map_for(pick)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sysm = T.TenrecSystem(dev, variants=variants, base=OUT, only_folds=[k], workers=args.workers,
                              dump_chunk=args.dump_chunk, k6_batch=args.k6_batch)
        mid = sysm.members[0][0]["id"]
        acc = {"k6": [], "logit_absmax": 0.0, "logit_abssum": 0.0, "logit_n": 0, "slices": 0,
               "feat": {v: [] for v in variants}, "pres_mismatch": {v: 0 for v in variants},
               "rows": {v: [] for v in variants}}

        def on_batch(o):
            names = o["studies"]
            p6 = o["k6"][mid]
            acc["k6"].append(np.abs(p6 - rec.loc[names, P].to_numpy()))
            lg = o["logits"][mid]
            man = o["manifest"]
            for v in variants:
                cfg = tman["variants"][v]
                for i, s in enumerate(names):
                    for slot, ss in o["series"][s].items():
                        idx = T.kept_indices(man, ss, int(cfg["slice_step"]), bool(cfg["band_only"]))
                        if v == "step3":                                     # logits once (band compared below too)
                            pass
                        a = lg[ss.offset + idx].astype(np.float32)
                        b = np.asarray(dmm[drow[(s, slot)] + idx], dtype=np.float32)
                        d = np.abs(a - b)
                        acc["logit_absmax"] = max(acc["logit_absmax"], float(d.max()) if d.size else 0.0)
                        acc["logit_abssum"] += float(d.sum())
                        acc["logit_n"] += d.size
                        acc["slices"] += len(idx)
                    pos, E, PR = emb[v]
                    acc["feat"][v].append(float(np.abs(o["features"][v][mid][i] - E[pos[s]]).max()))
                    acc["pres_mismatch"][v] += int((o["present"][v][mid][i] != PR[pos[s]]).sum())
                    acc["rows"][v].append({"s": s, "head": o["head"][v][mid][i], "k6": p6[i],
                                           "feat": o["features"][v][mid][i], "pres": o["present"][v][mid][i]})

        t0 = time.time()
        sysm.run_studies(pick, slot_map, lat_map, on_batch=on_batch, tag=f"verify f{k}")
        run_s = time.time() - t0
        h = sysm.heads["step3"][k]
        row = {"fold": k, "n": len(pick), "run_s": round(run_s), "timing": {kk: round(vv, 4) for kk, vv in sysm.timing_summary().items()},
               "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20) if dev.type == "cuda" else None,
               "k6_vs_recorded": {"mean_abs": float(np.concatenate(acc["k6"]).mean()), "max_abs": float(np.concatenate(acc["k6"]).max())},
               "logits_vs_dump": {"slices_compared": acc["slices"], "max_abs": acc["logit_absmax"],
                                  "mean_abs": acc["logit_abssum"] / max(acc["logit_n"], 1)},
               "variants": {}}
        good = True
        for v in variants:
            h = sysm.heads[v][k]
            rows = acc["rows"][v]
            names = [r["s"] for r in rows]
            R = ref[v].loc[names, P].to_numpy()
            H = np.stack([r["head"] for r in rows])
            pos, E, PR = emb[v]
            Ec, PRc = E[[pos[s] for s in names]], PR[[pos[s] for s in names]]
            Fr, PRr = np.stack([r["feat"] for r in rows]), np.stack([r["pres"] for r in rows])
            lk_rec, lk_run = to_logit(rec.loc[names, P].to_numpy()), to_logit(np.stack([r["k6"] for r in rows]))
            c_head = np.abs(head_apply(S, h, lk_rec, Ec, PRc) - R)
            c_feat = np.abs(head_apply(S, h, lk_rec, Fr, PRr) - R)
            c_k6 = np.abs(head_apply(S, h, lk_run, Ec, PRc) - R)
            d = np.abs(H - R)
            r_ = float(np.corrcoef(H.ravel(), R.ravel())[0, 1])
            passed = bool(d.mean() < 1e-4 and d.max() < 1e-3)
            good &= passed
            row["variants"][v] = {"head_vs_ref": {"mean_abs": float(d.mean()), "max_abs": float(d.max()), "pearson": r_},
                                  "features_vs_cache_max_abs": float(max(acc["feat"][v])),
                                  "presence_mismatch": acc["pres_mismatch"][v],
                                  "control_head_params_max_abs": float(c_head.max()),
                                  "control_runtime_features_only": {"mean_abs": float(c_feat.mean()), "max_abs": float(c_feat.max())},
                                  "control_runtime_k6_only": {"mean_abs": float(c_k6.mean()), "max_abs": float(c_k6.max())},
                                  "pass": passed}
        row["pass"] = good
        ok &= good
        report["folds"].append(row)
        print(json.dumps(row, indent=1), flush=True)
    report["pass"] = bool(ok)
    out = OUT / f"verify_tenrec_{args.device}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\n{'PASS' if ok else 'FAIL'}: tenrec packaged path vs scored OOF ({args.device}) -> {out}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
