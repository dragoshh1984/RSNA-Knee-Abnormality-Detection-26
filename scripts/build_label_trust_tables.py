"""Learned trust between label sources: Dawid-Skene with the image model as a rater, plus soft bootstrapping.

Builds two training-label tables in the exact schema of
``cache/labels_v2jev_mean/report_labels_v2jev_mean.csv`` (same columns, order and study set):

* ``labels_dsimg_v1``  — per-finding Dawid-Skene posterior P(z=1 | text, image), where
    - the TEXT rater is ONE joint rater over the pair (v2 grade, JEV bin): v2 and JEV are two LLM readings of the
      same report with correlated errors, so they are not allowed to count as two independent votes. A joint
      confusion P(v2, jev | z) over the 5x6 = 30 cells models their correlation exactly and leaves exactly one
      conditional-independence assumption: text _|_ image | z.
    - the IMAGE rater is the honest out-of-fold image model, ranked within (fold, finding) and binned into deciles.
    Graded inputs are handled natively: Dawid-Skene does not need binary responses, each rater has a categorical
    response alphabet with its own 2 x K confusion matrix, so the five grades keep their full ordinal information
    (no binarisation threshold to choose) and the image score needs no parametric likelihood.
* ``labels_softboot_b08`` — target = (1 - alpha) * mix + alpha * teacher, teacher = image OOF rank mapped onto the
  mix's scale by per-finding isotonic regression (alpha = 0.2 by default).

FOLD HONESTY. ``--holdout-fold F`` names the holdout fold of the training run the table is built for. Rows of fold F
get the mix values unchanged (they are never trained on; holdout scoring uses v2 + gold anyway), and every fitted
quantity (Dawid-Skene priors/confusions, image rank bins, the isotonic map) is fitted on the other folds' rows only,
so fold F's labels and image predictions never enter fold-F training targets through this script. The remaining
requirement is on the teacher itself — see NEXT_STEPS_label_trust.md: a teacher member predicting a fold-k study
must not have trained on fold F either. indri-cv5's members for folds 1-4 DID train on fold 0, so with that teacher
the table is honest for the LB read but the fold-0 holdout number carries a second-order leak.

Evaluation stays on the published labels: this script only writes TRAINING tables. Gold agreement is reported as a
tiny noisy check, never used to fit or select anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402  (must precede numpy)

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from rsna_baseline.config import TARGETS  # noqa: E402

V2_TABLE = Path("/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")
JEV_TABLE = PROJECT / "cache/labels_jev_hybrid/report_labels_jev_hybrid.csv"
MIX_TABLE = PROJECT / "cache/labels_v2jev_mean/report_labels_v2jev_mean.csv"
FOLDS = PROJECT / "cache/folds_k5_reporthash.csv"
TRAIN_CSV = PROJECT / "data/train.csv"

V2_GRADES = np.array([0.08, 0.28, 0.68, 0.82, 0.94])
# JEV is NOT on the v2 grid (median distance to the nearest grade 0.04, a continuous spread over 0.3-0.6), so it is
# binned on value rather than snapped to grades; edges chosen to bracket the v2 grade centres.
JEV_EDGES = np.array([0.18, 0.40, 0.60, 0.75, 0.88])
N_IMG_BINS = 10


def v2_grade_index(x: np.ndarray) -> np.ndarray:
    d = np.abs(x[:, None] - V2_GRADES[None])
    if d.min(1).max() > 1e-3:
        raise ValueError("v2 value off the 5-grade grid")
    return d.argmin(1)


def within_fold_rank(score: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Percentile rank in (0, 1] within each fold: fold models have different score scales."""
    out = np.full(len(score), np.nan)
    for f in np.unique(fold):
        m = fold == f
        out[m] = pd.Series(score[m]).rank(method="average").to_numpy() / m.sum()
    return out


def dawid_skene(obs: list[np.ndarray], n_cats: list[int], q0: np.ndarray, prior_count: float,
                max_iter: int = 500, tol: float = 1e-7) -> tuple[np.ndarray, float, list[np.ndarray], int]:
    """Binary-latent Dawid-Skene with categorical raters (EM, Dirichlet-smoothed confusions).

    obs[r][i] = category index of rater r on item i; q0 = initial soft P(z=1) (the mix, so the latent is anchored to
    the label's meaning and cannot label-switch). Returns posterior, prior pi, confusions conf[r] (2 x K_r), iters.
    """
    q = q0.copy()
    for it in range(1, max_iter + 1):
        pi = float(np.clip(q.mean(), 1e-4, 1 - 1e-4))
        confs = []
        for o, k in zip(obs, n_cats):
            c1 = np.bincount(o, weights=q, minlength=k) + prior_count
            c0 = np.bincount(o, weights=1 - q, minlength=k) + prior_count
            confs.append(np.stack([c0 / c0.sum(), c1 / c1.sum()]))
        logit = np.full(len(q), np.log(pi / (1 - pi)))
        for o, c in zip(obs, confs):
            logit += np.log(c[1, o]) - np.log(c[0, o])
        q_new = 1.0 / (1.0 + np.exp(-logit))
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new
            break
        q = q_new
    return q, pi, confs, it


def macro_auc(y: pd.DataFrame, s: pd.DataFrame) -> tuple[float, int]:
    aucs = [roc_auc_score(y[t], s[t]) for t in TARGETS if y[t].nunique() == 2]
    return float(np.mean(aucs)), len(aucs)


def build(args: argparse.Namespace) -> None:
    mix = pd.read_csv(MIX_TABLE)
    uids = mix["StudyInstanceUID"]
    v2 = pd.read_csv(V2_TABLE).set_index("StudyInstanceUID").loc[uids]
    jev = pd.read_csv(JEV_TABLE).set_index("StudyInstanceUID").loc[uids]
    folds = pd.read_csv(FOLDS).set_index("StudyInstanceUID").loc[uids, "fold"].to_numpy()
    oof = pd.concat([pd.read_csv(p) for p in args.teacher_oof]).drop_duplicates("StudyInstanceUID")
    oof = oof.set_index("StudyInstanceUID")

    fit = folds != args.holdout_fold if args.holdout_fold >= 0 else np.ones(len(uids), bool)
    fit_uids = uids[fit]
    missing = sorted(set(fit_uids) - set(oof.index))
    if missing:
        raise ValueError(f"teacher OOF misses {len(missing)} fit-fold studies, e.g. {missing[:2]}")
    oof = oof.loc[fit_uids]
    bad = (oof["fold"].to_numpy() != folds[fit]).sum()
    if bad:
        raise ValueError(f"teacher OOF fold column disagrees with the frozen folds on {bad} studies "
                         "(the image rater must be out-of-fold under THIS split)")

    ds = mix.copy()
    sb = mix.copy()
    trust: dict[str, dict] = {}
    fit_folds = folds[fit]
    for t in TARGETS:
        m = mix.loc[fit, t].to_numpy()
        g = v2_grade_index(v2.loc[fit_uids, t].to_numpy())
        jv = jev.loc[fit_uids, t].to_numpy()
        jv = np.where(np.isnan(jv), v2.loc[fit_uids, t].to_numpy(), jv)   # mix's own rule: v2 where JEV is NaN
        jb = np.digitize(jv, JEV_EDGES)
        text = g * (len(JEV_EDGES) + 1) + jb
        r = within_fold_rank(oof[f"pred__{t}"].to_numpy(), fit_folds)
        img = np.minimum((r * N_IMG_BINS).astype(int), N_IMG_BINS - 1)  # deciles of the within-fold rank
        n_text = len(V2_GRADES) * (len(JEV_EDGES) + 1)
        q, pi, (ct, ci), iters = dawid_skene([text, img], [n_text, N_IMG_BINS], m, args.prior_count)
        llr_t = np.log(ct[1, text] / ct[0, text])
        llr_i = np.log(ci[1, img] / ci[0, img])
        lo, hi = q[g == 0].mean(), q[g == 4].mean()
        if not hi > lo:
            raise RuntimeError(f"{t}: latent label-switched (mean posterior grade-0.94 {hi:.3f} <= grade-0.08 {lo:.3f})")
        ds.loc[fit, t] = q

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(r, m)
        teacher = iso.predict(r)
        sb.loc[fit, t] = (1 - args.alpha) * m + args.alpha * teacher

        agree_pos = (g == 4) & (jb == 5)
        agree_neg = (g == 0) & (jb == 0)
        trust[t] = {
            "pi": round(pi, 4), "mix_mean": round(float(m.mean()), 4), "iters": iters,
            "img_llr_top_decile": round(float(np.log(ci[1, -1] / ci[0, -1])), 3),
            "img_llr_bottom_decile": round(float(np.log(ci[1, 0] / ci[0, 0])), 3),
            "text_llr_both_pos": round(float(llr_t[agree_pos].mean()), 3) if agree_pos.any() else None,
            "text_llr_both_neg": round(float(llr_t[agree_neg].mean()), 3) if agree_neg.any() else None,
            "mean_abs_llr_text": round(float(np.abs(llr_t).mean()), 3),
            "mean_abs_llr_img": round(float(np.abs(llr_i).mean()), 3),
            "img_evidence_share": round(float(np.abs(llr_i).mean() / (np.abs(llr_i).mean() + np.abs(llr_t).mean())), 3),
            "mean_abs_delta_vs_mix": round(float(np.abs(q - m).mean()), 4),
            "frac_cells_moved_gt_0.2": round(float((np.abs(q - m) > 0.2).mean()), 4),
            "frac_flip_at_0.5": round(float(((q > 0.5) != (m > 0.5)).mean()), 4),
            "softboot_mean_abs_delta": round(float(np.abs(sb.loc[fit, t].to_numpy() - m).mean()), 4),
        }

    summary = {"holdout_fold": args.holdout_fold, "teacher_oof": [str(p) for p in args.teacher_oof],
               "prior_count": args.prior_count, "alpha": args.alpha, "n_fit_rows": int(fit.sum()),
               "n_rows": len(uids), "per_finding": trust}
    D = (ds.loc[fit, TARGETS].to_numpy() - mix.loc[fit, TARGETS].to_numpy())
    S = (sb.loc[fit, TARGETS].to_numpy() - mix.loc[fit, TARGETS].to_numpy())
    summary["overall"] = {
        "ds_mean_abs_delta": round(float(np.abs(D).mean()), 4),
        "ds_frac_moved_gt_0.2": round(float((np.abs(D) > 0.2).mean()), 4),
        "ds_flips_at_0.5": int(((ds.loc[fit, TARGETS].to_numpy() > 0.5) != (mix.loc[fit, TARGETS].to_numpy() > 0.5)).sum()),
        "target_mean_mix_fit": round(float(mix.loc[fit, TARGETS].to_numpy().mean()), 4),
        "target_mean_ds_fit": round(float(ds.loc[fit, TARGETS].to_numpy().mean()), 4),
        "softboot_mean_abs_delta": round(float(np.abs(S).mean()), 4),
        "softboot_frac_moved_gt_0.2": round(float((np.abs(S) > 0.2).mean()), 4),
        "target_mean_softboot_fit": round(float(sb.loc[fit, TARGETS].to_numpy().mean()), 4),
    }

    # Gold: tiny, noisy, never used above. Only gold studies in the fit folds (fold-F rows are the mix by design).
    tr = pd.read_csv(TRAIN_CSV)
    gold = tr[tr[TARGETS].notna().all(axis=1)].set_index("StudyInstanceUID")[TARGETS]
    gu = [u for u in gold.index if u in set(fit_uids)]
    oof_rank = pd.DataFrame({t: within_fold_rank(oof[f"pred__{t}"].to_numpy(), fit_folds) for t in TARGETS},
                            index=fit_uids)
    srcs = {"v2": v2[TARGETS], "jev": jev[TARGETS].fillna(v2[TARGETS]), "mix": mix.set_index("StudyInstanceUID")[TARGETS],
            "dsimg_v1": ds.set_index("StudyInstanceUID")[TARGETS], "softboot_b08": sb.set_index("StudyInstanceUID")[TARGETS],
            "image_oof_rank": oof_rank}
    summary["gold_check"] = {"n_gold_in_fit_folds": len(gu)}
    for name, s in srcs.items():
        a, n = macro_auc(gold.loc[gu], s.loc[gu])
        summary["gold_check"][name] = {"macro_auc": round(a, 4), "n_labels_scored": n}

    for out_dir, table, tag in ((args.out_ds, ds, "dsimg_v1"), (args.out_softboot, sb, "softboot_b08")):
        out_dir.mkdir(parents=True, exist_ok=True)
        if list(table.columns) != list(mix.columns) or len(table) != len(mix):
            raise RuntimeError("schema drift vs the mix table")
        if table[TARGETS].isna().any().any():
            raise RuntimeError(f"{tag}: NaN targets")
        table.to_csv(out_dir / f"report_labels_{tag}.csv", index=False)
        (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["overall"], indent=1))
    print(json.dumps(summary["gold_check"], indent=1))
    for t, d in trust.items():
        print(f"{t:17s} pi {d['pi']:.3f} mix {d['mix_mean']:.3f} img-share {d['img_evidence_share']:.2f} "
              f"imgLLR {d['img_llr_bottom_decile']:+.2f}..{d['img_llr_top_decile']:+.2f} "
              f"|d| {d['mean_abs_delta_vs_mix']:.3f} >0.2 {d['frac_cells_moved_gt_0.2']:.3f} it {d['iters']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-oof", nargs="+", type=Path, default=[PROJECT / "models/indri-cv5/oof.csv"],
                    help="oof.csv file(s) with StudyInstanceUID, fold, pred__<target>; must cover every fit-fold study")
    ap.add_argument("--holdout-fold", type=int, default=0,
                    help="holdout fold of the run the table is for; its rows keep the mix, nothing is fitted on them "
                         "(-1 = fit on all folds, LB-only use)")
    ap.add_argument("--prior-count", type=float, default=1.0, help="Dirichlet pseudo-count per confusion cell")
    ap.add_argument("--alpha", type=float, default=0.2, help="soft-bootstrap teacher weight")
    ap.add_argument("--out-ds", type=Path, default=PROJECT / "cache/labels_dsimg_v1")
    ap.add_argument("--out-softboot", type=Path, default=PROJECT / "cache/labels_softboot_b08")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
