"""HDBSCAN prototypes as the kNN memory — the user's original clustering idea. CPU only.

The raw-window kNN memory is the measured readout (`models/knn-memory-wmil`, OOF 0.8784). k-means
prototypes compressed it at a cost (16k / 4k / 1k per label: -0.004 / -0.007 / -0.010 on folds
0,2). HDBSCAN differs in kind: it finds dense modes and leaves low-density windows as NOISE, so
the prototype count is set by the data and outliers are not forced into a centroid. Two memories
per label: clusters only, and clusters + the noise windows kept as singletons (dense regions
compressed, rare evidence kept verbatim).

HDBSCAN does not scale to ~560k windows x 256-d per label on CPU, so it is fitted per label on a
seeded subsample (--fit-n) in a PCA space (--pca). Every memory window is then assigned to its
nearest cluster centroid (cosine, 256-d) and each prototype carries the MEAN label of ALL its
windows. Readout identical to `knn_mean`: vote = mean prototype label of the k nearest, mean over
the 32 windows, mean over series. Scored with the gate script's Gate #0, on the same folds, next
to the raw and k-means arrays already on disk.

Usage:  CUDA_VISIBLE_DEVICES= uv run python scripts/knn_memory_hdbscan.py --folds 0,2
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "12")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from sklearn.cluster import HDBSCAN  # noqa: E402

from knn_memory_gate import OUT, PRED, TRUE, WIN, gate, macro_auc, rank_by_fold  # noqa: E402,F401
from rsna_baseline.config import TARGETS  # noqa: E402


def nearest_vote(q: torch.Tensor, P: torch.Tensor, py: torch.Tensor, k: int, chunk: int = 2048) -> np.ndarray:
    k = min(k, len(P)); out = torch.empty(len(q))
    for c0 in range(0, len(q), chunk):
        top = (q[c0:c0 + chunk] @ P.T).topk(k, dim=1).indices
        out[c0:c0 + len(top)] = py[top].mean(1)
    return out.numpy()


def to_study(study: np.ndarray, slot: np.ndarray, v: np.ndarray):
    key = study.astype(np.int64) * 8 + slot
    ser = pd.DataFrame({"key": key, "v": v}).groupby("key")["v"].mean()
    mn = pd.DataFrame({"st": ser.index.to_numpy() // 8, "v": ser.to_numpy()}).groupby("st")["v"].mean()
    return mn.index.to_numpy(), mn.to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--labels", default="", help="smoke: comma list of label indices")
    ap.add_argument("--mcs", default="25,100", help="HDBSCAN min_cluster_size values")
    ap.add_argument("--ks", default="5,30")
    ap.add_argument("--fit-n", type=int, default=15000)
    ap.add_argument("--pca", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ["RSNA_KNEE_MAX_THREADS"]))

    uids = (WIN / "uids.txt").read_text().splitlines()
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    oof = pd.read_csv(PROJECT / args.prod).set_index("StudyInstanceUID")
    pos = {u: i for i, u in enumerate(uids)}; rows = np.array([pos[u] for u in oof.index])
    n, T = len(uids), len(TARGETS)
    y = np.zeros((n, T), np.float32); y[rows] = (oof[TRUE].to_numpy() > 0.5)
    p = np.zeros((n, T), np.float32); p[rows] = oof[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    has = np.zeros(n, bool); has[rows] = True
    hard_ids = set(json.load(open(PROJECT / "cache" / "hard_cohort_ids.json"))["ids"])
    hard = np.array([u in hard_ids for u in uids])

    folds = [int(x) for x in args.folds.split(",")]
    labels = [int(x) for x in args.labels.split(",")] if args.labels else list(range(T))
    mcs_list = [int(x) for x in args.mcs.split(",")]; ks = [int(x) for x in args.ks.split(",")]
    S: dict[str, np.ndarray] = {}; stats: list[dict] = []
    dumped = np.zeros(n, bool)
    for f in folds:
        fdir = WIN / f"fold{f}"
        dumped[np.load(fdir / "study_index.npy")] = True
        feat = torch.nn.functional.normalize(torch.from_numpy(np.load(fdir / "feat.npy")).float(), dim=1)
        sel = np.load(fdir / "sel.npy"); study = np.load(fdir / "study.npy"); slot = np.load(fdir / "slot.npy")
        is_val = fold_of[study] == f
        for t in labels:
            t0 = time.time()
            mi = np.where(sel[:, t] & ~is_val)[0]; qi = np.where(sel[:, t] & is_val)[0]
            mem, q = feat[mi], feat[qi]
            my = torch.from_numpy(y[study[mi], t])
            sub = torch.from_numpy(np.random.default_rng(0).choice(len(mi), size=min(args.fit_n, len(mi)), replace=False))
            X = mem[sub]; mu = X.mean(0, keepdim=True)
            _, _, V = torch.pca_lowrank(X - mu, q=args.pca, center=False)
            Z = ((X - mu) @ V[:, :args.pca]).double().numpy()
            line = []
            for mcs in mcs_list:
                lab = HDBSCAN(min_cluster_size=mcs, n_jobs=args.jobs).fit_predict(Z)
                ncl = int(lab.max()) + 1
                noise = torch.from_numpy(lab < 0)
                if ncl > 0:
                    cent = torch.zeros(ncl, feat.shape[1]).index_add_(0, torch.from_numpy(lab[lab >= 0]).long(), X[~noise])
                    cent = torch.nn.functional.normalize(cent, dim=1)
                    assign = torch.cat([(mem[c0:c0 + 65536] @ cent.T).argmax(1) for c0 in range(0, len(mem), 65536)])
                    py = torch.zeros(ncl).index_add_(0, assign, my) / torch.bincount(assign, minlength=ncl).clamp(min=1).float()
                else:
                    cent, py = torch.zeros(0, feat.shape[1]), torch.zeros(0)
                variants = {f"hdb{mcs}": (cent, py),
                            f"hdb{mcs}+noise": (torch.cat([cent, X[noise]]), torch.cat([py, my[sub][noise]]))}
                stats.append({"fold": f, "label": TARGETS[t], "mcs": mcs, "clusters": ncl,
                              "noise_frac": float(noise.float().mean()), "n_proto_noise": int(len(variants[f"hdb{mcs}+noise"][0]))})
                line.append(f"mcs{mcs}: {ncl} cl, noise {float(noise.float().mean()):.0%}")
                for vname, (P, pp_) in variants.items():
                    if len(P) == 0:
                        continue
                    for k in ks:
                        st, val = to_study(study[qi], slot[qi], nearest_vote(q, P, pp_, k))
                        S.setdefault(f"{vname}_k{k}", np.zeros((n, T), np.float32))[st, t] = val
            print(f"  fold {f} {TARGETS[t][:16]:16s} mem {len(mi):,}  " + " | ".join(line) + f"  [{time.time() - t0:.0f}s]", flush=True)
        del feat

    m = has & dumped & np.isin(fold_of, folds)
    yy, pp, ff, hh = y[m], p[m], fold_of[m], hard[m]
    ref = {}
    for name, fn in (("raw_k30", "fold{f}_scores_k30.npz"), ("kmeans16k_k30", "fold{f}_scores_k30_km16384.npz"),
                     ("kmeans4k_k30", "fold{f}_scores_k30_km4096.npz"), ("kmeans1k_k30", "fold{f}_scores_k30_km1024.npz")):
        arr = np.zeros((n, T), np.float32)
        for f in folds:
            z = np.load(OUT / fn.format(f=f)); mf = fold_of == f; arr[mf] = z["knn_mean"][mf]
        ref[name] = arr
    st_df = pd.DataFrame(stats)
    print(f"\n  folds {folds}, labels {len(labels)}: {m.sum()} studies; wmil-mlp {macro_auc(yy, rank_by_fold(pp, ff)):.4f}")
    print(st_df.groupby("mcs")[["clusters", "noise_frac", "n_proto_noise"]].median().to_string())
    print(f"\n  {'memory':22s} {'alone':>7} {'Δ head':>8} {'blend':>7} {'Δ':>8} {'hard':>7} {'resid gap':>9} {'corr':>6}")
    results = {}
    for name, arr in list(ref.items()) + sorted(S.items()):
        if len(labels) < T:
            arr = arr.copy()
        r = gate(name, arr[m][:, labels] if len(labels) < T else arr[m], pp[:, labels] if len(labels) < T else pp,
                 yy[:, labels] if len(labels) < T else yy, ff, hh)
        results[name] = r
        print(f"  {name:22s} {r['alone']:7.4f} {r['alone'] - r['prod']:+8.4f} {r['blend']:7.4f} {r['blend_delta']:+8.4f} "
              f"{r['cohorts'].get('hard', {}).get('blend', float('nan')):7.4f} {r['gap']:+9.4f} {r['resid_corr_arm_vs_prod']:6.3f}")
    tag = "".join(map(str, folds)) + ("" if len(labels) == T else "_smoke")
    json.dump({"folds": folds, "labels": labels, "fit_n": args.fit_n, "pca": args.pca, "stats": stats, "results": results},
              open(OUT / f"hdbscan_folds{tag}.json", "w"), indent=1)
    print(f"\n  wrote {OUT}/hdbscan_folds{tag}.json")


if __name__ == "__main__":
    main()
