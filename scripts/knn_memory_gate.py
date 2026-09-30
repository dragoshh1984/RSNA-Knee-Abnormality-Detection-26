"""kNN memory post-hoc for window-MIL, and its Gate #0.

IDEA (user, 2026-09-10). The head is one global boundary over 256-d window features. A memory
adds a LOCAL judgement: for the windows that fired for label t on a held-out study, find their
nearest neighbours among the windows that fired for t on TRAINING studies and vote with those
studies' labels. Neighbours from confirmed-negative studies are the model's own false-positive
lookalikes -- evidence the head cannot express. ProtoMIL / kNN-augmented-classifier family.

kNN before clustering: DBSCAN/HDBSCAN clusters are unsupervised and do not align with 12 labels
of very different prevalence; "distance to positive evidence vs. distance to negative lookalikes"
is what a label-specific kNN measures directly. Clustering is the later compression step.

Per fold f (fold-f checkpoint's own feature space, see `wmil_dump_windows.py`):
  memory_t  = train-fold windows whose sel[:, t] is set, L2-normalised; label = their study's y_t
  query_t   = held-out windows with sel[:, t] set (exactly 32 per present series)
  vote      = mean y_t over the k nearest memory windows (cosine)      -- 'knn'
              softmax(sim / tau)-weighted mean                          -- 'soft'
  readout   = mean over a series' 32 windows, then MAX over present series (the head's readout)
              and mean over series as a second variant.
Leak control: memory is the frozen report-hash TRAIN fold, so a study's template-report twins
(same fold by construction) are never in its memory.

Gate #0 on the resulting (n, 12) score: residual ridge vs row-shuffled control, standalone AUC,
rank-blend with wmil-mlp OOF at a nested weight, residual correlation, hard / typical cohorts.
Per-fold table for the folds available; pooled OOF when all five are present.

Usage:
    uv run python scripts/knn_memory_gate.py --folds 0,2
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd, torch  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402

WIN = PROJECT / "cache" / "wmil_windows"
OUT = PROJECT / "outputs" / "knn_memory"
PRED = [f"pred__{t}" for t in TARGETS]; TRUE = [f"true__{t}" for t in TARGETS]


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


def rank_by_fold(p, folds):
    out = np.empty_like(p, dtype=np.float64)
    for f in np.unique(folds):
        m = folds == f
        out[m] = pd.DataFrame(p[m]).rank(pct=True).to_numpy()
    return out


def spherical_kmeans(x: torch.Tensor, n_c: int, iters: int = 20, seed: int = 0) -> torch.Tensor:
    """Cosine k-means on unit vectors ``x`` (M, d) -> unit centroids (n_c, d). Empty clusters are
    re-seeded from random points. This is the memory COMPRESSION step (user's clustering idea):
    the signal was established with the raw kNN first, the prototypes only have to preserve it."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:n_c]].clone()
    for _ in range(iters):
        assign = torch.empty(len(x), dtype=torch.long, device=x.device)
        for c0 in range(0, len(x), 65536):
            assign[c0:c0 + 65536] = (x[c0:c0 + 65536] @ c.T).argmax(1)
        new = torch.zeros_like(c).index_add_(0, assign, x.float().to(c.dtype))
        cnt = torch.bincount(assign, minlength=n_c)
        empty = cnt == 0
        if empty.any():
            new[empty] = x[torch.randperm(len(x), generator=g, device=x.device)[:int(empty.sum())]]
        c = torch.nn.functional.normalize(new, dim=1)
    return c, assign


def knn_scores(fdir: Path, y: np.ndarray, fold_of: np.ndarray, f: int, k: int, tau: float,
               dev, chunk: int, mem_frac: float = 1.0, mem_kmeans: int = 0,
               mdir: Path | None = None) -> dict[str, np.ndarray]:
    """-> {variant: (n_studies_total, T)} scores for the held-out studies of fold f (others 0).

    ``mem_frac``  keep a random fraction of the memory windows (deployment-size sensitivity).
    ``mem_kmeans`` replace each label's memory by that many spherical-k-means prototypes, each
                   carrying the MEAN label of its members (a soft prototype); the vote is then the
                   k nearest prototypes' mean label. Zero = raw windows.
    """
    feat = torch.from_numpy(np.load(fdir / "feat.npy"))                 # (W, d) f16
    sel = np.load(fdir / "sel.npy"); study = np.load(fdir / "study.npy"); slot = np.load(fdir / "slot.npy")
    is_val = fold_of[study] == f
    n, T = y.shape
    scores = {v: np.zeros((n, T), np.float32) for v in ("knn_max", "knn_mean", "soft_max", "soft_mean")}
    feat = torch.nn.functional.normalize(feat.float(), dim=1).half()
    # ``mdir``: take the MEMORY from a different dump than the queries (e.g. TTA-view queries against
    # the untransformed memory that ships). Default: the same dump for both, as originally scored.
    if mdir is not None and Path(mdir) != Path(fdir):
        mfeat = torch.nn.functional.normalize(torch.from_numpy(np.load(Path(mdir) / "feat.npy")).float(), dim=1).half()
        msel = np.load(Path(mdir) / "sel.npy"); mstudy = np.load(Path(mdir) / "study.npy")
    else:
        mfeat, msel, mstudy = feat, sel, study
    m_is_val = fold_of[mstudy] == f
    rng = np.random.default_rng(0)
    for t in range(T):
        mi = np.where(msel[:, t] & ~m_is_val)[0]; qi = np.where(sel[:, t] & is_val)[0]
        if mem_frac < 1.0:
            mi = rng.choice(mi, size=int(len(mi) * mem_frac), replace=False)
        mem = mfeat[mi].to(dev); my = torch.from_numpy(y[mstudy[mi], t].astype(np.float32)).to(dev)
        if mem_kmeans:
            cent, assign = spherical_kmeans(mem, mem_kmeans)
            proto_y = torch.zeros(mem_kmeans, device=dev).index_add_(0, assign, my) / \
                torch.bincount(assign, minlength=mem_kmeans).clamp(min=1)
            mem, my = cent.half(), proto_y
            if t == 0:
                print(f"  fold {f}: label 0 memory {len(mi):,} windows -> {mem_kmeans} prototypes", flush=True)
        vk = torch.empty(len(qi)); vs = torch.empty(len(qi))
        for c0 in range(0, len(qi), chunk):
            q = feat[qi[c0:c0 + chunk]].to(dev)
            sim = q @ mem.T                                                # (c, M) cosine
            top = sim.float().topk(k, dim=1)
            vk[c0:c0 + len(q)] = my[top.indices].mean(1).cpu()
            wgt = torch.softmax(top.values / tau, dim=1)
            vs[c0:c0 + len(q)] = (wgt * my[top.indices]).sum(1).cpu()
            del sim, top, q
        del mem
        # per (study, slot): mean over the 32 windows; then max / mean over present series
        key = study[qi].astype(np.int64) * 8 + slot[qi]
        for name, v in (("knn", vk.numpy()), ("soft", vs.numpy())):
            ser = pd.DataFrame({"key": key, "v": v}).groupby("key")["v"].mean()
            st = (ser.index.to_numpy() // 8)
            df = pd.DataFrame({"st": st, "v": ser.to_numpy()}).groupby("st")["v"]
            mx, mn = df.max(), df.mean()
            scores[f"{name}_max"][mx.index.to_numpy(), t] = mx.to_numpy()
            scores[f"{name}_mean"][mn.index.to_numpy(), t] = mn.to_numpy()
    return scores


def gate(name, S, p, y, folds, hard, alphas=(1.0, 10.0, 100.0), seed=0):
    """Gate #0 numbers for one score variant on the studies given (all in `folds`)."""
    resid = y - p
    logit_s = np.log((S + 1e-3) / (1 - S + 1e-3))
    X = np.concatenate([S, logit_s], 1)
    rng = np.random.default_rng(seed)
    out = {}
    for arm, feats in (("candidate", X), ("SHUFFLED", X[rng.permutation(len(X))])):
        best = None
        for a in alphas:
            rp = np.zeros_like(resid)
            for f in np.unique(folds):
                tr, te = folds != f, folds == f
                if tr.sum() == 0:                               # single fold available: in-fold split
                    idx = np.where(te)[0]; h = len(idx) // 2
                    tr = np.zeros_like(te); tr[idx[:h]] = True; te2 = np.zeros_like(te); te2[idx[h:]] = True
                    rp[te2] = Ridge(alpha=a).fit(feats[tr], resid[tr]).predict(feats[te2]).reshape(-1, resid.shape[1]); continue
                rp[te] = Ridge(alpha=a).fit(feats[tr], resid[tr]).predict(feats[te]).reshape(-1, resid.shape[1])
            r2 = 1 - ((resid - rp) ** 2).sum(0) / ((resid - resid.mean(0)) ** 2).sum(0)
            if best is None or r2.mean() > best[0]: best = (r2.mean(), a, rp)
        corr = np.mean([np.corrcoef(resid[:, j], best[2][:, j])[0, 1] for j in range(y.shape[1])])
        out[arm] = {"r2": float(best[0]), "alpha": best[1], "corr": float(corr)}
    rp_, rs_ = rank_by_fold(p, folds), rank_by_fold(S, folds)
    ws = (0.1, 0.2, 0.33, 0.5, 1.0)
    prod = macro_auc(y, rp_); alone = macro_auc(y, rs_)
    blends = {w: macro_auc(y, (rp_ + w * rs_) / (1 + w)) for w in ws}
    wb = max(blends, key=blends.get)
    nested = np.zeros_like(rp_)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        w_f = wb if tr.sum() == 0 else max(ws, key=lambda w: macro_auc(y[tr], (rp_[tr] + w * rs_[tr]) / (1 + w)))
        nested[te] = (rp_[te] + w_f * rs_[te]) / (1 + w_f)
    bn = macro_auc(y, nested)
    res_corr = np.mean([np.corrcoef(y[:, j] - p[:, j], y[:, j] - S[:, j])[0, 1] for j in range(y.shape[1])])
    coh = {}
    for cname, m in (("hard", hard), ("typical", ~hard)):
        if m.sum() > 20:
            coh[cname] = {"prod": macro_auc(y[m], rp_[m]), "blend": macro_auc(y[m], nested[m])}
    return {"variant": name, "prod": prod, "alone": alone, "blend_w": wb, "blend": blends[wb],
            "blend_delta": blends[wb] - prod, "nested": bn, "nested_delta": bn - prod,
            "resid_corr_arm_vs_prod": float(res_corr), "gate": out,
            "gap": out["candidate"]["r2"] - out["SHUFFLED"]["r2"], "cohorts": coh}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,2")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--mem-frac", type=float, default=1.0, help="random fraction of memory windows kept")
    ap.add_argument("--mem-kmeans", type=int, default=0, help="prototypes per label (0 = raw windows)")
    ap.add_argument("--query-win", default=str(WIN), help="dump root the held-out QUERY windows come from")
    ap.add_argument("--mem-win", default="", help="dump root for the MEMORY (default: same as --query-win)")
    ap.add_argument("--tag", default="", help="suffix for cached score files / result json")
    ap.add_argument("--avg-tags", default="", help="comma list of cached tags to AVERAGE (use 'base' for no tag); no kNN is run")
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    uids = (WIN / "uids.txt").read_text().splitlines()
    fold_of = np.load(WIN / "fold_of_study.npy").astype(int)
    oof = pd.read_csv(PROJECT / args.prod).set_index("StudyInstanceUID")
    pos = {u: i for i, u in enumerate(uids)}
    rows = np.array([pos[u] for u in oof.index])
    n, T = len(uids), len(TARGETS)
    y = np.zeros((n, T), np.float32); y[rows] = (oof[TRUE].to_numpy() > 0.5)
    p = np.zeros((n, T), np.float32); p[rows] = oof[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    has = np.zeros(n, bool); has[rows] = True
    hard_ids = set(json.load(open(PROJECT / "cache" / "hard_cohort_ids.json"))["ids"])
    hard = np.array([u in hard_ids for u in uids])

    folds = [int(x) for x in args.folds.split(",")]
    S = {}
    dumped = np.zeros(n, bool)                       # only studies the fold dump actually scored
    for f in folds:
        fdir = Path(args.query_win if Path(args.query_win).is_absolute() else PROJECT / args.query_win) / f"fold{f}"
        dumped[np.load(fdir / "study_index.npy")] = True
        mtag = ("" if args.mem_frac >= 1.0 else f"_frac{args.mem_frac:g}") + (f"_km{args.mem_kmeans}" if args.mem_kmeans else "") + args.tag
        if args.avg_tags:
            mtag = "_avg_" + "+".join(t_.strip("_") for t_ in args.avg_tags.split(","))
        cache = OUT / f"fold{f}_scores_k{args.k}{mtag}.npz"
        if args.avg_tags:
            parts = [np.load(OUT / f"fold{f}_scores_k{args.k}{'' if t_ == 'base' else t_}.npz") for t_ in args.avg_tags.split(",")]
            sc = {k_: np.mean([z[k_] for z in parts], axis=0) for k_ in parts[0].files}
        elif cache.is_file():
            z = np.load(cache); sc = {k_: z[k_] for k_ in z.files}
        else:
            mdir = (Path(args.mem_win if Path(args.mem_win).is_absolute() else PROJECT / args.mem_win) / f"fold{f}") if args.mem_win else None
            t0 = time.time(); sc = knn_scores(fdir, y, fold_of, f, args.k, args.tau, dev, args.chunk,
                                              args.mem_frac, args.mem_kmeans, mdir)
            np.savez(cache, **sc); print(f"  fold {f}: kNN scored in {time.time()-t0:.0f}s", flush=True)
        for k_, v in sc.items():
            S.setdefault(k_, np.zeros((n, T), np.float32))
            m = fold_of == f; S[k_][m] = v[m]
    m = has & dumped & np.isin(fold_of, folds)
    yy, pp, ff, hh = y[m], p[m], fold_of[m], hard[m]
    print(f"\n  folds {folds}: {m.sum()} studies; k={args.k} tau={args.tau} mem_frac={args.mem_frac} kmeans={args.mem_kmeans}; "
          f"production wmil-mlp AUC {macro_auc(yy, rank_by_fold(pp, ff)):.4f}\n")
    print(f"  {'variant':10s} {'alone':>7} {'prod':>7} {'blend':>7} {'Δ':>8} {'nested':>7} {'Δ':>8} "
          f"{'R2 cand':>8} {'R2 shuf':>8} {'gap':>7} {'corr':>6} {'hard prod':>9} {'hard blend':>10}")
    results = {}
    for name in S:
        r = gate(name, S[name][m], pp, yy, ff, hh)
        results[name] = r
        c = r["cohorts"].get("hard", {})
        print(f"  {name:10s} {r['alone']:7.4f} {r['prod']:7.4f} {r['blend']:7.4f} {r['blend_delta']:+8.4f} "
              f"{r['nested']:7.4f} {r['nested_delta']:+8.4f} {r['gate']['candidate']['r2']:+8.4f} "
              f"{r['gate']['SHUFFLED']['r2']:+8.4f} {r['gap']:+7.4f} {r['resid_corr_arm_vs_prod']:6.3f} "
              f"{c.get('prod', float('nan')):9.4f} {c.get('blend', float('nan')):10.4f}")
    # per-fold standalone + blend for the primary variant, so fold-level deltas are visible
    prim = "knn_max"
    print(f"\n  per fold ({prim}, w={results[prim]['blend_w']}):")
    for f in folds:
        mf = ff == f
        rp_, rs_ = rank_by_fold(pp[mf], ff[mf]), rank_by_fold(S[prim][m][mf], ff[mf])
        w = results[prim]["blend_w"]
        print(f"    fold {f}: alone {macro_auc(yy[mf], rs_):.4f}  prod {macro_auc(yy[mf], rp_):.4f}  "
              f"blend {macro_auc(yy[mf], (rp_ + w * rs_) / (1 + w)):.4f}")
    tag = "".join(map(str, folds)) + mtag
    json.dump({"folds": folds, "k": args.k, "tau": args.tau, "n": int(m.sum()), "results": results},
              open(OUT / f"gate_folds{tag}_k{args.k}.json", "w"), indent=1)
    if len(folds) == 5:                                                  # registerable OOF
        df = pd.DataFrame({"StudyInstanceUID": np.array(uids)[m], "fold": ff})
        for j, t in enumerate(TARGETS):
            df[f"pred__{t}"] = S[prim][m][:, j]; df[f"true__{t}"] = yy[:, j]
        df.to_csv(OUT / f"{prim}_k{args.k}_oof.csv", index=False)
    print(f"\n  wrote {OUT}/gate_folds{tag}_k{args.k}.json")


if __name__ == "__main__":
    main()
