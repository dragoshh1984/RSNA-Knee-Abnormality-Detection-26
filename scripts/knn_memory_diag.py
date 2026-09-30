"""Is the kNN-memory gain real or near-duplicate driven?

The kNN readout beat the head on folds 0,2 (+0.013 standalone). A kNN exploits near-identical
images (same patient / same knee on another date, in another fold) far more than a parametric
head does, and the split is grouped by report hash, not by patient (no patient id exists). So
before believing the number: for every held-out study, find how concentrated its nearest
neighbours are on ONE training study, and re-score the memory with that study excluded and with
near-identical windows (cos > thr) excluded. If the gain survives both, it is not duplication.

Usage:  uv run python scripts/knn_memory_diag.py --folds 0,2
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from knn_memory_gate import WIN, OUT, PRED, TRUE, macro_auc, rank_by_fold  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.98, help="drop memory windows with cos > thr")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uids = (WIN / "uids.txt").read_text().splitlines()
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    oof = pd.read_csv(PROJECT / args.prod).set_index("StudyInstanceUID")
    pos = {u: i for i, u in enumerate(uids)}; rows = np.array([pos[u] for u in oof.index])
    n, T = len(uids), len(TARGETS)
    y = np.zeros((n, T), np.float32); y[rows] = (oof[TRUE].to_numpy() > 0.5)
    p = np.zeros((n, T), np.float32); p[rows] = oof[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    has = np.zeros(n, bool); has[rows] = True

    summary = {}
    for f in [int(x) for x in args.folds.split(",")]:
        fdir = WIN / f"fold{f}"
        feat = torch.nn.functional.normalize(torch.from_numpy(np.load(fdir / "feat.npy")).float(), dim=1).half()
        sel = np.load(fdir / "sel.npy"); study = np.load(fdir / "study.npy"); slot = np.load(fdir / "slot.npy")
        is_val = fold_of[study] == f
        mi_all = np.where(~is_val & has[study])[0]; qi_all = np.where(is_val & has[study])[0]
        mem = feat[mi_all].to(dev); mem_study = torch.from_numpy(study[mi_all].astype(np.int64)).to(dev)
        # ---- 1. label-agnostic top-1 neighbour of every held-out window
        top_sim = np.zeros(len(qi_all), np.float32); top_st = np.zeros(len(qi_all), np.int64)
        for c0 in range(0, len(qi_all), 256):                       # 256 x 2.4M fp16 = 1.2 GB
            q = feat[qi_all[c0:c0 + 256]].to(dev)
            s, i = (q @ mem.T).max(1); s = s.float()
            top_sim[c0:c0 + len(q)] = s.cpu().numpy(); top_st[c0:c0 + len(q)] = mem_study[i].cpu().numpy()
        df = pd.DataFrame({"st": study[qi_all], "sim": top_sim, "nn": top_st})
        g = df.groupby("st")
        conc = g["nn"].agg(lambda s: s.value_counts(normalize=True).iloc[0])     # share of modal train study
        modal = g["nn"].agg(lambda s: s.value_counts().index[0])
        msim = g["sim"].mean(); xsim = g["sim"].max()
        val_st = conc.index.to_numpy()
        modal_of = np.full(n, -1, np.int64); modal_of[val_st] = modal.to_numpy()
        print(f"\n  fold {f}: {len(val_st)} held-out studies, memory {len(mi_all):,} windows")
        print(f"    top-1 cos: mean-over-windows median {np.median(msim):.3f}  p90 {np.quantile(msim, .9):.3f};  "
              f"max-window median {np.median(xsim):.3f}  p90 {np.quantile(xsim, .9):.3f}")
        print(f"    neighbour concentration on ONE train study: median {np.median(conc):.2f}  p90 {np.quantile(conc, .9):.2f}; "
              f"studies with share>0.5: {(conc > 0.5).sum()}  ({(conc > 0.5).mean()*100:.1f}%),  "
              f"share>0.5 AND mean cos>0.95: {((conc > 0.5) & (msim > 0.95)).sum()}")
        modal_dev = torch.from_numpy(modal_of).to(dev)
        # ---- 2. knn_mean under three memory conditions, per label
        conds = ("full", "drop_modal_study", f"drop_cos>{args.thr}")
        S = {c: np.zeros((n, T), np.float32) for c in conds}
        for t in range(T):
            mi = np.where(sel[:, t] & ~is_val & has[study])[0]; qi = np.where(sel[:, t] & is_val & has[study])[0]
            m_t = feat[mi].to(dev); my = torch.from_numpy(y[study[mi], t]).to(dev)
            ms = torch.from_numpy(study[mi].astype(np.int64)).to(dev)
            q_st = torch.from_numpy(study[qi].astype(np.int64)).to(dev)
            votes = {c: torch.empty(len(qi)) for c in conds}
            for c0 in range(0, len(qi), args.chunk):
                q = feat[qi[c0:c0 + args.chunk]].to(dev); sim = (q @ m_t.T).float()
                for c in conds:
                    s2 = sim
                    if c == "drop_modal_study":
                        s2 = sim.masked_fill(ms[None, :] == modal_dev[q_st[c0:c0 + len(q)]][:, None], -2.0)
                    elif c.startswith("drop_cos"):
                        s2 = sim.masked_fill(sim > args.thr, -2.0)
                    top = s2.topk(args.k, dim=1)
                    votes[c][c0:c0 + len(q)] = my[top.indices].mean(1).cpu()
                del sim, q
            key = study[qi].astype(np.int64) * 8 + slot[qi]
            for c in conds:
                ser = pd.DataFrame({"key": key, "v": votes[c].numpy()}).groupby("key")["v"].mean()
                mn = pd.DataFrame({"st": ser.index.to_numpy() // 8, "v": ser.to_numpy()}).groupby("st")["v"].mean()
                S[c][mn.index.to_numpy(), t] = mn.to_numpy()
            del m_t
        del mem
        yy, pp = y[val_st], p[val_st]; ff = np.full(len(val_st), f)
        prod = macro_auc(yy, rank_by_fold(pp, ff))
        line = f"    AUC held-out fold {f}:  prod {prod:.4f}"
        res = {"prod": prod}
        for c in conds:
            a = macro_auc(yy, rank_by_fold(S[c][val_st], ff)); res[c] = a; line += f"  |  {c} {a:.4f} ({a-prod:+.4f})"
        print(line)
        # ---- 3. by concentration tercile: does the gain live in the duplicate-looking studies?
        terc = pd.qcut(conc.to_numpy(), 3, labels=["low", "mid", "high"])
        for lab in ("low", "mid", "high"):
            m = (terc == lab)
            a_p = macro_auc(yy[m], rank_by_fold(pp[m], ff[m])); a_k = macro_auc(yy[m], rank_by_fold(S["full"][val_st][m], ff[m]))
            print(f"      concentration {lab:4s} (n={m.sum()}, share {conc.to_numpy()[m].mean():.2f}):  prod {a_p:.4f}  knn_mean {a_k:.4f}  ({a_k-a_p:+.4f})")
        summary[f] = {**res, "conc_median": float(np.median(conc)), "conc_gt_half": int((conc > 0.5).sum()),
                      "msim_median": float(np.median(msim))}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT / "diag_duplicates.json", "w"), indent=1)


if __name__ == "__main__":
    main()
