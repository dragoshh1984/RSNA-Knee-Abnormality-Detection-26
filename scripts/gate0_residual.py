"""Gate #0: does a candidate embedding carry information the production model does NOT have?

The check that must run FIRST, before any feature / member / head / aux-loss is built on a new
signal. It regresses the production model's OUT-OF-FOLD RESIDUAL on the candidate embedding,
fold-aware, against a shuffled control. If the candidate cannot predict where the model is
wrong, the information is already inside the model and no reformulation extracts more -- one
campaign produced 13 consecutive nulls because this was run last instead of first.

Three numbers per candidate, all 5-fold on the FROZEN report-hash split (a study is scored only
by a regressor that never saw its fold):

  residual R2   ridge(embedding -> logit residual of wmil-mlp), per label, mean.
                Compared to the SAME regression on a row-shuffled embedding (the control):
                a gap of ~0 means the embedding carries nothing new.
  probe AUC     logistic regression on the embedding alone -- what the candidate is worth
                by itself, so it can be compared to what the production model already gets.
  blend AUC     rank-mean of wmil-mlp OOF and the probe OOF at the best weight in {.1..5}
                -- the decorrelation value, which is the ONLY reason to add a member.

Usage:
    uv run python scripts/gate0_residual.py --emb cache/embeddings/raptor_vit_large_patch14_dinov2_k16
    uv run python scripts/gate0_residual.py --emb ... --view cls        # or mpatch / rproj
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np, pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402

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


def load_embedding(prefix: Path, view: str, present) -> np.ndarray:
    """-> (n, D) with absent slots zero; the presence mask is appended so the regressor can
    tell 'absent' from 'zero feature'."""
    if view in ("cls", "mpatch"):
        e = np.load(f"{prefix}_{view}.npy").astype(np.float32)             # (n, 6, d)
    elif view == "rproj":
        e = np.load(f"{prefix}_rproj.npy").astype(np.float32)               # (n, 6, P, K)
        e = e.mean(2)                                                        # pool patches -> (n, 6, K)
    elif view == "rproj_full":
        e = np.load(f"{prefix}_rproj.npy").astype(np.float32)               # keep spatial map
    else:
        raise ValueError(view)
    e = e.reshape(len(e), -1)
    return np.concatenate([e, present.astype(np.float32)], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="prefix, e.g. cache/embeddings/raptor_..._k16")
    ap.add_argument("--view", default="cls", choices=["cls", "mpatch", "rproj", "rproj_full"])
    ap.add_argument("--prod", default="models/wmil-mlp-cv5/oof.csv")
    ap.add_argument("--alphas", default="1e2,1e3,1e4,1e5",
                    help="ridge strengths for the residual fit; the best held-out R2 is reported for "
                         "candidate AND shuffled alike. A single weak alpha on 6k features x 3.5k rows "
                         "overfits both sides to NEGATIVE R2 and the 'gap' is then noise-vs-noise "
                         "(measured: -0.49 vs -0.59 at alpha=100). Correlation and blend value do "
                         "not depend on this and are reported regardless.")
    ap.add_argument("--C", type=float, default=0.05, help="logreg inverse-regularisation for the probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-probe", action="store_true", help="write the candidate probe's OOF csv")
    args = ap.parse_args()

    prefix = PROJECT / args.emb
    uids_e = (prefix.parent / (prefix.name + "_uids.txt")).read_text().splitlines()
    present = np.load(f"{prefix}_present.npy")
    X = load_embedding(prefix, args.view, present)

    oof = pd.read_csv(PROJECT / args.prod)
    oof = oof.set_index("StudyInstanceUID").loc[uids_e].reset_index()        # align to embedding order
    y = (oof[TRUE].to_numpy() > 0.5).astype(int)
    p = oof[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    folds = oof["fold"].to_numpy()
    logit = np.log(p / (1 - p))
    resid = y - p                                                              # what the model gets wrong
    prod_auc = macro_auc(y, rank_by_fold(p, folds))
    print(f"embedding {prefix.name} [{args.view}]: X {X.shape};  production OOF (rank) {prod_auc:.4f}\n")

    rng = np.random.default_rng(args.seed)
    Xs = X[rng.permutation(len(X))]                                            # shuffled control
    res = {}
    for name, feats in (("candidate", X), ("SHUFFLED", Xs)):
        alphas = [float(x) for x in args.alphas.split(",")]
        r_pred_by_a = {a_: np.zeros_like(resid) for a_ in alphas}; probe = np.zeros_like(p)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            sc = StandardScaler().fit(feats[tr])
            a, b = sc.transform(feats[tr]), sc.transform(feats[te])
            for a_ in alphas:
                r_pred_by_a[a_][te] = Ridge(alpha=a_).fit(a, resid[tr]).predict(b)
            for j in range(y.shape[1]):
                if len(set(y[tr, j])) > 1:
                    lr = LogisticRegression(C=args.C, max_iter=2000).fit(a, y[tr, j])
                    probe[te, j] = lr.predict_proba(b)[:, 1]
        # R2 of the residual, per label, on the held-out folds -- at the best alpha for THIS arm
        def r2_of(rp):
            return 1 - ((resid - rp) ** 2).sum(0) / ((resid - resid.mean(0)) ** 2).sum(0)
        r2_by_a = {a_: r2_of(rp) for a_, rp in r_pred_by_a.items()}
        best_a = max(r2_by_a, key=lambda a_: r2_by_a[a_].mean())
        r_pred, r2 = r_pred_by_a[best_a], r2_by_a[best_a]
        print(f"    [{name}] residual R2 by alpha: " + "  ".join(f"{a_:g}:{v.mean():+.4f}" for a_, v in r2_by_a.items()) + f"   -> best {best_a:g}")
        corr = np.array([np.corrcoef(resid[:, j], r_pred[:, j])[0, 1] for j in range(y.shape[1])])
        probe_auc = macro_auc(y, rank_by_fold(probe, folds))
        # corrected production model: add the predicted residual back onto the logit
        corrected = macro_auc(y, rank_by_fold(logit + np.log((p + r_pred).clip(1e-5, 1-1e-5) / (1 - (p + r_pred).clip(1e-5, 1-1e-5))) - logit, folds))
        # rank-blend value
        rp, rq = rank_by_fold(p, folds), rank_by_fold(probe, folds)
        ws = (0.1, 0.2, 0.33, 0.5, 1.0)
        blends = {w: macro_auc(y, (rp + w * rq) / (1 + w)) for w in ws}
        wbest = max(blends, key=blends.get)
        # NESTED weight selection: pick w on the other four folds, apply to the held-out one. The
        # in-sample best-of-5 above is mildly optimistic; this is the number to quote.
        nested = np.zeros_like(rp)
        for f in np.unique(folds):
            te, tr = folds == f, folds != f
            w_f = max(ws, key=lambda w: macro_auc(y[tr], (rp[tr] + w * rq[tr]) / (1 + w)))
            nested[te] = (rp[te] + w_f * rq[te]) / (1 + w_f)
        blend_nested = macro_auc(y, nested)
        if name == "candidate":
            probe_cand = probe.copy()
        res[name] = {"resid_r2_mean": float(r2.mean()), "resid_r2_alpha": best_a,
                     "resid_corr_mean": float(corr.mean()),
                     "resid_r2_per_label": {t: float(v) for t, v in zip(TARGETS, r2)},
                     "probe_auc": probe_auc, "blend_best_w": wbest, "blend_auc": blends[wbest],
                     "blend_delta": blends[wbest] - prod_auc,
                     "blend_nested_auc": blend_nested, "blend_nested_delta": blend_nested - prod_auc}
        print(f"  {name:10s} residual R2 {r2.mean():+.4f} (corr {corr.mean():+.3f})   "
              f"probe AUC {probe_auc:.4f}   blend w={wbest} -> {blends[wbest]:.4f} ({blends[wbest]-prod_auc:+.4f})"
              f"   NESTED-w blend {blend_nested:.4f} ({blend_nested-prod_auc:+.4f})")

    gap = res["candidate"]["resid_r2_mean"] - res["SHUFFLED"]["resid_r2_mean"]
    print(f"\n  GATE #0 residual-R2 gap (candidate - shuffled): {gap:+.4f}")
    print("  per-label residual R2 (candidate):")
    for t, v in sorted(res["candidate"]["resid_r2_per_label"].items(), key=lambda x: -x[1]):
        print(f"    {t:18s} {v:+.4f}")
    verdict = ("PASS: the embedding predicts where wmil-mlp is wrong" if gap > 0.01
               else "borderline" if gap > 0.003 else "FAIL: nothing the model does not already have")
    print(f"\n  {verdict}")
    out = PROJECT / "outputs" / "gate0"; out.mkdir(parents=True, exist_ok=True)
    # The candidate's linear-probe OOF, so a blend can be REGISTERED and audited rather than only
    # quoted: same schema as every preds_val.csv (StudyInstanceUID, fold, pred__*, true__*).
    if args.save_probe:
        pdf = oof[["StudyInstanceUID", "fold"]].copy()
        for j, t in enumerate(TARGETS):
            pdf[f"pred__{t}"] = probe_cand[:, j]; pdf[f"true__{t}"] = y[:, j]
        pdf.to_csv(out / f"{prefix.name}_{args.view}_probe_oof.csv", index=False)
    json.dump({"embedding": prefix.name, "view": args.view, "prod_oof": prod_auc, "gap": gap,
               "verdict": verdict, **res}, open(out / f"{prefix.name}_{args.view}.json", "w"), indent=1)
    print(f"  wrote {out}/{prefix.name}_{args.view}.json")


if __name__ == "__main__":
    main()
