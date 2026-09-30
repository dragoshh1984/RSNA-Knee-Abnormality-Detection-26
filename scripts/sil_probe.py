"""Step 0 of the subset-invariant-latent ladder (NEXT_STEPS_subset_latent.md): a FREE, inference-only probe.

Question: how much work would a "subset embedding ~= full-set embedding" objective actually have to do?

Why this is exact and cheap on `v2-dinobase-frozen6`: that model has no cross-series attention (`slot_attn` None,
`label_q` None), so each present series yields an independent token `tok_s = proj(v_s) + slot_emb_s + meta_mlp(m_s)`,
the study embedding is their masked MEAN, and the output is `head(pooled)` (dropout is identity at eval). One
forward per study therefore gives the embedding AND the prediction of EVERY subset analytically.

Measured per subset rule, on every fold's held-out studies with each fold's own model (a genuine OOF):
  drift   ||pooled_S - pooled_full|| relative to the median distance between DIFFERENT studies' full embeddings.
          Small => subsets already agree; the objective has little to teach.
  cost    macro AUC of head(pooled_S) vs head(pooled_full)  (the gate's number, now per rule).
  recover a ridge map pooled_S -> pooled_full, fit per dropped-slot pattern, cross-fitted 2-way INSIDE each
          fold's holdout (never across folds: each fold model has its own embedding space). AUC of
          head(ridge(pooled_S)). The fraction of the lost AUC it wins back bounds what a subset student could learn
          with a cheap map; the remainder is information that is genuinely absent from the subset.

  uv run python scripts/sil_probe.py --run models/v2-dinobase-frozen6 --pkg outputs/kaggle_submission/weights_v2base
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
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from dualstage import infer_v2  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402


def macro(y: np.ndarray, p: np.ndarray) -> float:
    s = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if y[:, j].min() != y[:, j].max()]
    return float(np.mean(s))


@torch.no_grad()
def slot_tokens(model, C, ND, META, M, idx, dev, k: int, batch: int) -> np.ndarray:
    """-> (len(idx), S, d) per-series tokens exactly as the masked mean sees them (absent rows are garbage, masked)."""
    grab = {}
    h1 = model.proj.register_forward_hook(lambda m, i, o: grab.__setitem__("proj", o.detach()))
    h2 = model.meta_mlp.register_forward_hook(lambda m, i, o: grab.__setitem__("meta", o.detach()))
    out, rng = [], np.random.default_rng(0)
    try:
        for b0 in range(0, len(idx), batch):
            sel = idx[b0:b0 + batch]
            present = torch.from_numpy(M[sel] > 0.5).to(dev)
            meta = torch.from_numpy(META[sel]).to(dev)
            imgs = torch.from_numpy(load_triplets(C, ND, sel, k, False, rng)).to(dev)
            logit = model(imgs, present, meta)
            tok = grab["proj"] + model.slot_emb + grab["meta"]
            # EXACTNESS GATE: the reconstruction must reproduce the model's own output, or every subset number
            # downstream is computed on the wrong object.
            w = present.to(tok.dtype).unsqueeze(-1)
            again = model.head((tok * w).sum(1) / w.sum(1).clamp_min(1e-6))
            err = float((again.float() - logit.float()).abs().max())
            if err > 1e-3:
                raise RuntimeError(f"token reconstruction does not reproduce the model output (max err {err:.2e})")
            out.append(tok.float().cpu().numpy())
    finally:
        h1.remove(); h2.remove()
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--min-k", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=10.0, help="ridge penalty")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "subset_latent" / "probe_v2dinobase.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.loads((a.pkg / "manifest.json").read_text())
    _, uids, C, M, ND, _ = load_real()
    META = infer_v2.apply_meta(np.load(PROJECT / "cache" / "dualstage_24sl_336px" / "slot_meta.npy"), M,
                               man["meta_stats"])
    pos = {u: i for i, u in enumerate(uids)}
    slot_names = [s[0] for s in bconfig.SLOTS]
    rows = []                                           # per (study): tokens, mask, y, fold, head
    heads = {}
    for entry in sorted(man["members"], key=lambda m: int(m["fold"])):
        f = int(entry["fold"]); cfg = entry["config"]
        if cfg.get("slot_attn") or cfg.get("label_q") or cfg.get("window_mil") or cfg.get("xview", {}).get("lq"):
            raise SystemExit("this probe needs the plain masked-mean CLS path; this member is not one")
        rec = pd.read_csv(a.run / f"fold{f}" / "preds_val.csv")
        idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
        keep = (M[idx] > 0.5).sum(1) >= a.min_k
        idx, rec = idx[keep], rec[keep]
        model = infer_v2.build_member(a.pkg / entry["file"], cfg, dev)
        tok = slot_tokens(model, C, ND, META, M, idx, dev, int(cfg["k_eval"]), a.batch)
        W = model.head.weight.detach().float().cpu().numpy(); bvec = model.head.bias.detach().float().cpu().numpy()
        heads[f] = (W, bvec)
        infer_v2.release(model, dev)
        Y = (rec[[f"true__{t}" for t in TARGETS]].to_numpy() > 0.5).astype(int)
        rows.append((f, tok, (M[idx] > 0.5), Y))
        print(f"fold {f}: {len(idx)} studies with >= {a.min_k} series embedded", flush=True)

    def pool(tok, mask):
        w = mask[..., None].astype(np.float32)
        return (tok * w).sum(1) / np.clip(w.sum(1), 1e-6, None)

    def logits(f, z):
        W, bv = heads[f]
        return z @ W.T + bv

    res = {"run": str(a.run), "min_k": a.min_k, "rules": {}}
    # Subset rules. drop_<slot>: that one series withheld (only studies that have it). keep1/keep2: random subsets.
    rules = {f"drop_{n}": ("drop", s) for s, n in enumerate(slot_names)}
    rules.update({"keep2_random": ("keep", 2), "keep1_random": ("keep", 1)})
    rng = np.random.default_rng(2026)
    for rname, (kind, arg) in rules.items():
        P_full, P_sub, P_rec, Ys, drift = [], [], [], [], []
        for f, tok, mask, Y in rows:
            if kind == "drop":
                use = mask[:, arg]
                if use.sum() < 40:
                    continue
                t, m, y = tok[use], mask[use], Y[use]
                ms = m.copy(); ms[:, arg] = False
                groups = np.zeros(len(t), int)             # one ridge per pattern: the pattern IS "slot arg missing"
            else:
                t, m, y = tok, mask, Y
                ms = np.zeros_like(m)
                for i in range(len(m)):
                    p = np.flatnonzero(m[i]); ms[i, rng.choice(p, size=min(arg, len(p)), replace=False)] = True
                groups = np.array([int("".join("1" if v else "0" for v in r), 2) for r in ms])
            zf, zs = pool(t, m), pool(t, ms)
            # drift relative to the between-study scale in THIS fold's embedding space
            ref = np.median(np.linalg.norm(zf[:, None, :] - zf[None, :200, :], axis=-1)[:, 1:])
            drift.append(np.linalg.norm(zs - zf, axis=1) / ref)
            # 2-way cross-fitted ridge inside the holdout, per subset pattern
            zr = zs.copy()
            half = (np.arange(len(t)) % 2).astype(bool)
            for g in np.unique(groups):
                gi = groups == g
                for tr, te in ((half, ~half), (~half, half)):
                    fit, app = gi & tr, gi & te
                    if fit.sum() >= 30 and app.sum():
                        zr[app] = Ridge(alpha=a.alpha).fit(zs[fit], zf[fit]).predict(zs[app])
            P_full.append(logits(f, zf)); P_sub.append(logits(f, zs)); P_rec.append(logits(f, zr)); Ys.append(y)
        if not Ys:
            continue
        # Rank per fold before pooling, the project's OOF standard.
        def rk(L): return np.concatenate([pd.DataFrame(x).rank(pct=True).to_numpy() for x in L])
        Y_ = np.concatenate(Ys)
        full, sub, rec_ = macro(Y_, rk(P_full)), macro(Y_, rk(P_sub)), macro(Y_, rk(P_rec))
        lost = full - sub
        frac = (rec_ - sub) / lost if lost > 1e-4 else float("nan")
        d = np.concatenate(drift)
        res["rules"][rname] = {"n": int(len(Y_)), "auc_full": full, "auc_subset": sub, "auc_ridge": rec_,
                               "cost": sub - full, "recovered_frac": frac,
                               "drift_median": float(np.median(d)), "drift_p90": float(np.quantile(d, .9))}
        print(f"  {rname:22s} n={len(Y_):5d}  full {full:.4f}  subset {sub:.4f} ({sub-full:+.4f})  "
              f"ridge {rec_:.4f}  recovered {frac:6.1%}  drift med {np.median(d):.3f} p90 {np.quantile(d,.9):.3f}",
              flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
