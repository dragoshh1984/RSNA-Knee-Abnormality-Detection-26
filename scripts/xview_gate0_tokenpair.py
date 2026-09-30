"""Token-pair Gate #0 (CPU): do same-voxel cross-series token pairs predict where the base is still wrong?

Decides kiang and hellbender per variant (NEXT_STEPS_xview_pairs.md). Input: `cache/xview_tokenpair_{base}/fold{k}/`
from scripts/xview_tokenpair_dump.py (GPU), every study out of fold (fold-k backbone on fold-k held-out studies).

Per-study features
  scalars (13): mean pair cosine, log1p(#pairs), mean cosine per kind (sag_cor, sag_ax, cor_ax, same_plane) + kind
                presence flags, mean cosine of the 18 mm-shifted pairs, (true - shifted) cosine, has-pairs flag
  product      : mean elementwise product of the L2-normalised pair tokens (768; `--product raw` for unnormalised),
                 reduced by PCA-32 FIT FOLD-AWARE (StandardScaler + PCA on the training folds only)
Test: `xview_common.gate0_core` = scripts/gate0_residual.py's procedure (ridge on the OOF residual y - p, alpha swept,
best alpha per arm; row-shuffled control shuffled BEFORE the fold-aware PCA; logistic probe; nested-weight blend).
Residuals:
  -wmil: tenrec's OOF (models/tenrec/oof.csv, every-slice consensus) = primary; wmil-mlp-cv5 recorded as secondary.
  -cls : v2-dinobase-frozen6's OOF; bontebok-cls's OOF too when models/bontebok-cls/oof.csv exists, and it becomes the
         primary if its rank-pooled OOF beats the base's (only what slab consensus has not captured then counts).
Verdict (Tier-2) on the PRIMARY residual: PASS gap > 0.01; BORDERLINE 0.003-0.01 (still runs); FAIL < 0.003 (arm held,
not killed). Output: outputs/xview/gate0_tokenpair_{wmil,cls}.json (`gap`, `verdict`, `primary`, per-residual detail).

Usage:
  uv run python scripts/xview_gate0_tokenpair.py --base wmil
  uv run python scripts/xview_gate0_tokenpair.py --base cls
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import os  # noqa: E402

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import xview_common as X  # noqa: E402

N_SCALAR = 13
DEFAULT_PRODS = {"wmil": ["models/tenrec/oof.csv", "models/wmil-mlp-cv5/oof.csv"],
                 "cls": ["models/v2-dinobase-frozen6/oof.csv"]}


def load_features(dump: Path, product: str) -> tuple[list[str], np.ndarray, list[str]]:
    uids, blocks = [], []
    folds = sorted(p for p in dump.glob("fold*") if (p / "meta.json").is_file())
    if len(folds) != 5:
        raise SystemExit(f"{dump}: {len(folds)} complete folds, need 5")
    for fdir in folds:
        meta = json.loads((fdir / "meta.json").read_text())
        if meta.get("limit_studies"):
            raise SystemExit(f"{fdir} is a smoke dump")
        z = np.load(fdir / "stats.npz")
        u = (fdir / "uids.txt").read_text().splitlines()
        n = np.maximum(z["n_pairs"], 1)
        has = (z["n_pairs"] > 0).astype(float)
        kn = z["kind_n"]
        kind_mean = np.where(kn > 0, z["kind_cos_sum"] / np.maximum(kn, 1), 0.0)
        cos_mean = z["cos_sum"] / n * has
        shift_mean = np.where(z["shift_n"] > 0, z["shift_cos_sum"] / np.maximum(z["shift_n"], 1), 0.0)
        S = np.column_stack([cos_mean, np.log1p(z["n_pairs"]), kind_mean, (kn > 0).astype(float), shift_mean,
                             cos_mean - shift_mean, has])
        Pm = z[f"prod_{product}_sum"] / n[:, None] * has[:, None]
        uids += u
        blocks.append(np.concatenate([S, Pm], 1))
    cols = (["cos_mean", "log_pairs"] + [f"cos_{k}" for k in ("sag_cor", "sag_ax", "cor_ax", "same_plane")]
            + [f"has_{k}" for k in ("sag_cor", "sag_ax", "cor_ax", "same_plane")] + ["shift_cos", "cos_minus_shift", "has_pairs"])
    if len(cols) != N_SCALAR:
        raise AssertionError(cols)
    return uids, np.concatenate(blocks).astype(np.float64), cols


def make_featurize(n_pca: int):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    def featurize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc_p = StandardScaler().fit(a[:, N_SCALAR:])
        pca = PCA(n_components=n_pca, random_state=0).fit(sc_p.transform(a[:, N_SCALAR:]))
        fa = np.concatenate([a[:, :N_SCALAR], pca.transform(sc_p.transform(a[:, N_SCALAR:]))], 1)
        fb = np.concatenate([b[:, :N_SCALAR], pca.transform(sc_p.transform(b[:, N_SCALAR:]))], 1)
        sc = StandardScaler().fit(fa)
        return sc.transform(fa), sc.transform(fb)
    return featurize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["wmil", "cls"], required=True)
    ap.add_argument("--dump", type=Path, default=None, help="default cache/xview_tokenpair_{base}")
    ap.add_argument("--prods", default="", help="comma list of OOF csvs; default per base (see docstring)")
    ap.add_argument("--product", choices=["unit", "raw"], default="unit")
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--alphas", default="1,10,100,1e3,1e4,1e5")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dump = PROJECT / (a.dump or Path(f"cache/xview_tokenpair_{a.base}"))
    uids, Xraw, cols = load_features(dump, a.product)
    if len(uids) != 4407 or len(set(uids)) != 4407:
        raise SystemExit(f"{dump}: {len(uids)} rows ({len(set(uids))} unique), expected 4407")
    prods = [p for p in a.prods.split(",") if p] or list(DEFAULT_PRODS[a.base])
    bontebok = PROJECT / "models/bontebok-cls/oof.csv"
    if a.base == "cls" and not a.prods and bontebok.is_file():
        prods.append(str(bontebok.relative_to(PROJECT)))
    alphas = [float(x) for x in a.alphas.split(",")]
    by_prod = {}
    for p in prods:
        X.log(f"residual of {p}")
        prod = X.load_prod(Path(p), uids)
        by_prod[p] = X.gate0_core(Xraw, prod, make_featurize(a.pca), alphas, a.C, a.seed, label=Path(p).parent.name)
    primary = prods[0]
    if a.base == "cls" and str(bontebok.relative_to(PROJECT)) in by_prod:
        b = str(bontebok.relative_to(PROJECT))
        if by_prod[b]["prod_oof_rank"] > by_prod[primary]["prod_oof_rank"]:
            primary = b
    res = {"gate": "token-pair Gate #0", "base": a.base, "dump": str(dump.relative_to(PROJECT)), "product": a.product,
           "pca": a.pca, "alphas": alphas, "n": len(uids), "scalar_features": cols, "primary": primary,
           "gap": by_prod[primary]["gap"], "verdict": by_prod[primary]["verdict"],
           "rule": "Tier-2: PASS gap > 0.01; BORDERLINE 0.003-0.01 (still runs); FAIL < 0.003 (held, not killed)",
           "by_prod": by_prod}
    X.OUT_XVIEW.mkdir(parents=True, exist_ok=True)
    out = X.OUT_XVIEW / f"gate0_tokenpair_{a.base}.json"
    out.write_text(json.dumps(res, indent=1))
    X.log(f"{a.base}: primary {primary} gap {res['gap']:+.4f} -> {res['verdict']}; wrote {out.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
