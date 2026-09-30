"""Audit: what `kaggle_v2.predict_systems`' default per-chunk ranking (rank_scope="chunk") costs in macro AUC. CPU only.

The notebook path being simulated (single-system notebook, e.g. wmil x5 / binturong x5):
  studies = sorted(test UIDs); chunks = consecutive blocks of 384 in that order
  per member: p (probabilities of the chunk) -> pd.DataFrame(p).rank(pct=True)   <- within-chunk, per label
  system = mean over members of those ranks;  submission = global rank(pct=True) of the system (monotone, AUC-neutral)

AUC is computed over the whole scored set, so ranking inside chunks changes cross-chunk order. Simulated on OOF, one
prediction per study = one "member": the per-chunk distortion is shared by every member of the chunk, so averaging
members does not remove it.

Inputs, per run (wmil-mlp-cv5, binturong-cv5):
  primary    OOF rank-normalised within fold (the project's OOF(rank); no fold-model scale artefact, which a test run
             does not have since every member scores every study)
  secondary  raw pooled OOF probabilities
Scenarios: all 4,407 studies (sorted-UID chunking + 20 random orders); 20 random 1,322-study subsets (the hidden test
size -> chunks 384/384/384/170), sorted-UID chunking and a random order each.
Metric: rsna_baseline.train.metrics.macro_auc, published labels (the true__ columns of oof.csv), global vs per-chunk.

Usage: CUDA_VISIBLE_DEVICES= PYTHONPATH=src uv run python scripts/audit_chunk_ranking.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

P = [f"pred__{t}" for t in TARGETS]
Y = [f"true__{t}" for t in TARGETS]
CHUNK = 384            # kaggle_v2.CHUNK_STUDIES
N_TEST = 1322          # hidden-test studies with a slot (measured on the first submissions)
REPEATS = 20


def chunk_ranked(pred: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Exactly the notebook's per-member step: pct rank per label inside each block of `order`."""
    out = np.empty_like(pred, dtype=np.float64)
    for c0 in range(0, len(order), CHUNK):
        idx = order[c0:c0 + CHUNK]
        out[idx] = pd.DataFrame(pred[idx]).rank(pct=True).to_numpy()
    return out


def per_label_auc(y, p):
    from sklearn.metrics import roc_auc_score
    return np.array([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan for j in range(y.shape[1])])


def scenario(y, pred, uids, subset_idx, order_kind, rng):
    y_s, p_s, u_s = y[subset_idx], pred[subset_idx], uids[subset_idx]
    order = np.argsort(u_s, kind="stable") if order_kind == "sorted_uid" else rng.permutation(len(subset_idx))
    pc = pd.DataFrame(chunk_ranked(p_s, order)).rank(pct=True).to_numpy()     # + the writer's global rank
    g, c = macro_auc(y_s, p_s), macro_auc(y_s, pc)
    dl = per_label_auc(y_s, pc) - per_label_auc(y_s, p_s)
    return g, c, dl


def main() -> None:
    res = {"chunk": CHUNK, "n_test": N_TEST, "repeats": REPEATS, "runs": {}}
    for run in ("wmil-mlp-cv5", "binturong-cv5"):
        df = pd.read_csv(PROJECT / "models" / run / "oof.csv")
        if len(df) != 4407 or df["StudyInstanceUID"].nunique() != 4407:
            raise SystemExit(f"{run}: oof.csv has {len(df)} rows / {df['StudyInstanceUID'].nunique()} studies")
        y = (df[Y].to_numpy() > 0.5).astype(int)
        uids = df["StudyInstanceUID"].to_numpy()
        inputs = {"fold_rank": df.groupby("fold")[P].rank(pct=True).to_numpy(), "raw": df[P].to_numpy()}
        out = {}
        for name, pred in inputs.items():
            rng = np.random.default_rng(2026)
            rows = {}
            full = np.arange(len(df))
            g, c, dl = scenario(y, pred, uids, full, "sorted_uid", rng)
            rows["all4407_sorted_uid"] = {"global": g, "chunked": c, "delta": c - g,
                                          "worst_label_delta": float(np.nanmin(dl)),
                                          "worst_label": TARGETS[int(np.nanargmin(dl))]}
            for kind, n in (("all4407_random_order", None), ("test1322_sorted_uid", N_TEST),
                            ("test1322_random_order", N_TEST)):
                ds, gs, cs, worst = [], [], [], []
                for _ in range(REPEATS):
                    sub = full if n is None else np.sort(rng.choice(full, size=n, replace=False))
                    g, c, dl = scenario(y, pred, uids, sub, "sorted_uid" if "sorted" in kind else "random", rng)
                    ds.append(c - g)
                    gs.append(g)
                    cs.append(c)
                    worst.append(float(np.nanmin(dl)))
                ds = np.array(ds)
                rows[kind] = {"global_mean": float(np.mean(gs)), "chunked_mean": float(np.mean(cs)),
                              "delta_mean": float(ds.mean()), "delta_min": float(ds.min()), "delta_max": float(ds.max()),
                              "delta_sd": float(ds.std()), "worst_label_delta_mean": float(np.mean(worst)),
                              "worst_label_delta_min": float(np.min(worst))}
            out[name] = rows
            for k, v in rows.items():
                if "delta_mean" in v:
                    print(f"{run:14s} {name:9s} {k:22s} global {v['global_mean']:.4f} chunked {v['chunked_mean']:.4f}  "
                          f"delta mean {v['delta_mean']:+.5f} min {v['delta_min']:+.5f} max {v['delta_max']:+.5f}  "
                          f"worst label mean {v['worst_label_delta_mean']:+.4f} min {v['worst_label_delta_min']:+.4f}")
                else:
                    print(f"{run:14s} {name:9s} {k:22s} global {v['global']:.4f} chunked {v['chunked']:.4f}  "
                          f"delta {v['delta']:+.5f}  worst label {v['worst_label']} {v['worst_label_delta']:+.4f}")
        res["runs"][run] = out
    p = PROJECT / "outputs" / "chunk_ranking_audit.json"
    p.write_text(json.dumps(res, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
