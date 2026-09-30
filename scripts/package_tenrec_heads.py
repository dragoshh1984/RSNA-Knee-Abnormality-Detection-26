"""Package the tenrec stacking heads (per fold, per label logistic) for the wmil + babirusa-consensus deploy path.

Why per-fold heads, applied to the matching wmil member (fold-k head <-> wmil-mlp-cv5 fold-k member):
- Each fold-k head is exactly the head that produced tenrec's fold-k OOF predictions (fit on folds != k, nested C =
  0.01 on every fold), so the packaged path can be gated against the SCORED OOF study by study. A full-data refit
  is not what was scored and could not be parity-checked.
- Every head was fit on single-model, out-of-fold maps (fold-g model on fold-g val studies). At test time each member
  scores unseen studies, the same kind of map, so applying head k to member k's features (and averaging the five
  members afterwards) is distribution-matched, which averaging the maps first would not be.
- A full-data refit would use 25 % more rows. At C = 0.01 over 55 inputs that is expected to move little, but it is
  unmeasured.

The tenrec script wrote OOF files only for the every-slice variant (`models/tenrec`); the step3 / band variants were
scored with --no-write. Their heads are therefore REFIT here with the script's own `design` and the same sklearn
calls (StandardScaler, LogisticRegression(C, max_iter=3000), lbfgs, deterministic), and the refit is accepted only if
it reproduces the recorded per-fold AUCs of `outputs/lift3d/tenrec_tenrec-k6-<variant>.json`. One fold is also
cross-checked against the script's own `head()` predictions. Parameters are stored as plain arrays (no pickle), and
their numpy application is checked against `predict_proba`.

Output `outputs/kaggle_submission/weights_tenrec/`: heads_<variant>.npz (mean, scale, coef [5, 12, 55], intercept
[5, 12], C [5]) + manifest.json; reference OOF per variant in `outputs/lift3d/tenrec_ref_oof_<variant>.csv`.

Usage: PYTHONPATH=src uv run python scripts/package_tenrec_heads.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import lift3d_babirusa_consensus as BC  # noqa: E402
import lift3d_tenrec_stack as S  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_tenrec"
VARIANTS = {"step3": {"slice_step": 3, "band_only": False}, "band": {"slice_step": 1, "band_only": True}}
PROD = PROJECT / "models" / "wmil-mlp-cv5" / "oof.csv"


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wmil = json.loads((PROJECT / "outputs" / "kaggle_submission" / "weights_wmil" / "manifest.json").read_text())
    members = {int(m["fold"]): m for m in wmil["members"]}
    manifest = {"system": "tenrec", "kind": "tenrec_head", "base_system": "wmil", "variants": {},
                "targets": S.TARGETS, "features": list(BC.FEATS), "topk": 16,
                "design": "per label j: [logit(wmil k6 p_j), 48 consensus features (targets x features, row order of "
                          "lift3d_babirusa_consensus.study_features), 6 lifted-slot presence flags]",
                "head_math": "p = sigmoid(((x - mean) / scale) @ coef + intercept), sklearn StandardScaler + "
                             "LogisticRegression (lbfgs, l2)",
                "pairing": "fold-k head <-> wmil member of fold k (the head that produced fold-k OOF); members averaged "
                           "as per-member pct ranks over all test studies",
                "wmil_members": {k: {"id": m["id"], "sha256_16_checkpoint": sha16(PROJECT / "outputs" / "kaggle_submission"
                                                                                  / "weights_wmil" / m["file"])}
                                 for k, m in members.items()}}
    for v, sel in VARIANTS.items():
        rec = json.loads((PROJECT / "outputs" / "lift3d" / f"tenrec_tenrec-k6-{v}.json").read_text())
        emb_prefix = PROJECT / rec["emb"]
        uids = (emb_prefix.parent / (emb_prefix.name + "_uids.txt")).read_text().splitlines()
        emb = np.load(f"{emb_prefix}_cls.npy").astype(np.float32).reshape(len(uids), -1)
        present = np.load(f"{emb_prefix}_present.npy")
        prod = pd.read_csv(PROJECT / rec["prod"]).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID").loc[uids]
        y = (prod[S.Y].to_numpy() > 0.5).astype(int)
        p = prod[S.P].to_numpy().clip(1e-5, 1 - 1e-5)
        logit = np.log(p / (1 - p))
        folds = prod["fold"].to_numpy()
        nf, nl, nd = 5, len(S.TARGETS), 1 + emb.shape[1] + present.shape[1]
        arr = {"mean": np.zeros((nf, nl, nd)), "scale": np.zeros((nf, nl, nd)), "coef": np.zeros((nf, nl, nd)),
               "intercept": np.zeros((nf, nl)), "C": np.zeros(nf)}
        oof = np.zeros_like(p)
        max_proba_diff = 0.0
        for f in range(nf):
            C = float(rec["nested_C"][str(f)]["C"])
            tr, te = folds != f, folds == f
            arr["C"][f] = C
            for j in range(nl):
                X = S.design(logit, emb, present, j)
                sc = StandardScaler().fit(X[tr])
                lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr, j])
                arr["mean"][f, j], arr["scale"][f, j] = sc.mean_, sc.scale_
                arr["coef"][f, j], arr["intercept"][f, j] = lr.coef_[0], lr.intercept_[0]
                sk = lr.predict_proba(sc.transform(X[te]))[:, 1]
                z = ((X[te] - sc.mean_) / sc.scale_) @ lr.coef_[0] + lr.intercept_[0]
                mine = 1.0 / (1.0 + np.exp(-z))
                max_proba_diff = max(max_proba_diff, float(np.abs(mine - sk).max()))
                oof[te, j] = sk
        per_fold = {f: S.macro(y[folds == f], oof[folds == f]) for f in range(nf)}
        auc_diff = max(abs(per_fold[f] - rec["head"]["per_fold"][str(f)]) for f in range(nf))
        ref0 = S.head(logit, emb, present, y, folds != 0, folds == 0, float(rec["nested_C"]["0"]["C"]))
        head_fn_diff = float(np.abs(ref0 - oof[folds == 0]).max())
        ok = auc_diff < 1e-9 and head_fn_diff < 1e-12 and max_proba_diff < 1e-12
        print(f"{v}: refit per-fold AUC {', '.join(f'{per_fold[f]:.6f}' for f in range(nf))} | max |dAUC| vs recorded "
              f"{auc_diff:.1e} | fold 0 vs script head() {head_fn_diff:.1e} | numpy vs predict_proba {max_proba_diff:.1e} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit(f"{v}: refit does not reproduce the recorded tenrec OOF")
        np.savez(OUT / f"heads_{v}.npz", **arr)
        df = pd.DataFrame({"StudyInstanceUID": uids, "fold": folds})
        for j, t in enumerate(S.TARGETS):
            df[f"pred__{t}"] = oof[:, j]
        for j, t in enumerate(S.TARGETS):
            df[f"true__{t}"] = prod[S.Y[j]].to_numpy()
        ref_path = PROJECT / "outputs" / "lift3d" / f"tenrec_ref_oof_{v}.csv"
        df.to_csv(ref_path, index=False)
        manifest["variants"][v] = {**sel, "file": f"heads_{v}.npz", "sha256_16": sha16(OUT / f"heads_{v}.npz"),
                                   "features_source": rec["emb"], "C_per_fold": arr["C"].tolist(),
                                   "per_fold_auc": {str(f): per_fold[f] for f in range(nf)},
                                   "cv_mean": float(np.mean(list(per_fold.values()))),
                                   "oof_rank_recorded": rec["head"]["oof_rank"],
                                   "reference_oof": str(ref_path.relative_to(PROJECT)),
                                   "refit_check": {"max_abs_auc_diff_vs_recorded": auc_diff,
                                                   "fold0_vs_script_head_max_abs": head_fn_diff,
                                                   "numpy_vs_predict_proba_max_abs": max_proba_diff}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {OUT} ({sum(p.stat().st_size for p in OUT.iterdir()) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
