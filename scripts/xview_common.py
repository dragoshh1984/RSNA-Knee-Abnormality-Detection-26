"""Shared pieces of the cross-view (xview) CPU readouts and gates. NOT an entry script (no monitor registration).

Everything here is either
  - a verbatim extraction of logic that already produced registered numbers (the 48-feature consensus block of
    `scripts/lift3d_babirusa_consensus.study_features`; the k6 centre-slice map of `scripts/lift3d_babirusa_dump.py`'s
    eval-path check (b)), guarded by runtime parity checks in the calling scripts; or
  - reused by import (tenrec's stacker `head` / `CS` / `macro` / `rank_by_fold`, gate0_residual's `macro_auc`).

Entry scripts import `thread_guard` before this module.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lift3d.lift import SLOT_NAMES, SlotSeries  # noqa: E402
from lift3d.window_coords import cache_to_dicom, triplet_cache_indices  # noqa: E402

CACHE2D = PROJECT / "cache" / "dualstage_24sl_336px"
MANIFEST = PROJECT / "cache" / "lift3d_manifest"
FOLDS = PROJECT / "cache" / "folds_k5_reporthash.csv"
HARD = PROJECT / "cache" / "hard_cohort_ids.json"
OUT_XVIEW = PROJECT / "outputs" / "xview"
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
PRED = [f"pred__{t}" for t in TARGETS]
TRUE = [f"true__{t}" for t in TARGETS]
SHIFT_MM = 18.0          # control shift magnitude (tamandua / kowari "18 mm")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- geometry helpers
def k6_triplets_dicom(band_idx: np.ndarray, side: str | None, plane: str, n_distinct: int, n_slices: int,
                      k: int = 6) -> np.ndarray:
    """[k, 3] DICOM slice indices of the k deterministic eval triplets (channel 1 = centre).

    Same chain as `lift3d_babirusa_dump.py` eval-path check (b) and `window_coords.window_to_dicom`:
    `load_triplets` (jitter off) over the 2D cache's `n_distinct` -> padded band list, reversed for R sagittal.
    """
    t = triplet_cache_indices(int(n_distinct), k)                                     # [k, 3] 2D-cache indices
    d_of = cache_to_dicom(band_idx, side if side in ("L", "R") else None, str(plane))
    return np.clip(d_of[t], 0, int(n_slices) - 1).astype(np.int64)


def cut_series(ss: SlotSeries, idx: np.ndarray) -> SlotSeries:
    """SlotSeries restricted to DICOM slices `idx` (sorted, unique) - the rule `study_features` uses for
    slice_step / band_only: positions and files cut, slice_gap = median gap of the kept slices."""
    idx = np.asarray(idx, dtype=int)
    if len(idx) == ss.n_slices and (idx == np.arange(ss.n_slices)).all():
        return ss
    if len(idx) > 1 and (np.diff(idx) <= 0).any():
        raise ValueError("cut_series needs sorted unique slice indices")
    pos = ss.geom.positions[idx]
    gaps = np.diff(pos @ ss.geom.normal)
    geom = dataclasses.replace(ss.geom, positions=pos, files=tuple(np.asarray(ss.geom.files)[idx]),
                               slice_gap=float(np.median(gaps)) if len(gaps) else float(ss.geom.slice_gap))
    return dataclasses.replace(ss, geom=geom)


def study_slotsets(man, uids: list[str], present2d: dict[str, np.ndarray]) -> dict[str, frozenset]:
    """Slots usable for a lift: kept by `study_frame` (geom_ok, mixed-position rule) AND present in the 2D cache."""
    from lift3d.lift import study_frame
    out = {}
    for u in uids:
        try:
            series, _, _ = study_frame(man, u)
        except ValueError:
            out[u] = frozenset()
            continue
        out[u] = frozenset(s for s in series if present2d[u][SLOT_NAMES.index(s)])
    return out


def donor_map(slotsets: dict[str, frozenset], seed: int) -> dict[str, str | None]:
    """Shuffled-geometry control: for each study a different study whose usable slot set is a SUPERSET, so every
    slot's maps can be placed at the donor's pose of the same slot. None when no such donor exists (counted)."""
    rng = np.random.default_rng(seed)
    uids = sorted(slotsets)
    by_set: dict[frozenset, list[str]] = {}
    for u in uids:
        by_set.setdefault(slotsets[u], []).append(u)
    out: dict[str, str | None] = {}
    for u in uids:
        if not slotsets[u]:
            out[u] = None
            continue
        cand = [v for s, vs in by_set.items() if s >= slotsets[u] for v in vs if v != u]
        out[u] = str(cand[int(rng.integers(len(cand)))]) if cand else None
    return out


# ----------------------------------------------------------------------------------------------- consensus
def consensus_from_lift(P: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """48 features from lifted probabilities. VERBATIM the block of `lift3d_babirusa_consensus.study_features`
    after `lift_study` (P [6, 12, n, n, n], mask [6, n, n, n] bool) -> [12 * 4] (cons_mean, cons_min, cons_std,
    best_slot per label). Parity vs `study_features` is asserted at runtime by `xview_bontebok_wmil.py --parity`."""
    from lift3d_babirusa_consensus import FEATS, topk_mean
    feats = np.zeros((len(TARGETS), len(FEATS)), np.float32)
    cov = mask.sum(0)
    m = mask[:, None].astype(np.float32)
    mean_p = (P * m).sum(0) / np.maximum(cov, 1)[None]
    big = np.where(mask[:, None], P, np.inf)
    min_p = np.where(cov[None] >= 2, big.min(0), 0.0)
    var = (((P - mean_p[None]) ** 2) * m).sum(0) / np.maximum(cov, 1)[None]
    std_p = np.sqrt(var)
    for j in range(len(TARGETS)):
        valid1, valid2 = cov >= 1, cov >= 2
        feats[j, 0] = topk_mean(mean_p[j], valid1, k)
        feats[j, 1] = topk_mean(min_p[j], valid2, k)
        v = mean_p[j][valid1]
        if v.size:
            kk = min(k, v.size)
            thr = np.partition(v, -kk)[-kk]
            sel = valid1 & (mean_p[j] >= thr)
            feats[j, 2] = float(std_p[j][sel].mean())
        feats[j, 3] = max((topk_mean(P[s_, j], mask[s_], k) for s_ in range(len(SLOT_NAMES)) if mask[s_].any()),
                          default=0.0)
    return feats.reshape(-1)


def write_emb(prefix: Path, uids: list[str], present: np.ndarray, X: np.ndarray, cols: list[str]) -> None:
    """gate0_residual.py format: {prefix}_uids.txt, _present.npy (n, 6), _cls.npy (n, 1, D), _features.csv."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    (prefix.parent / (prefix.name + "_uids.txt")).write_text("\n".join(uids))
    np.save(f"{prefix}_present.npy", present.astype(bool))
    np.save(f"{prefix}_cls.npy", X.astype(np.float32)[:, None, :])
    pd.DataFrame(X, index=uids, columns=cols).to_csv(f"{prefix}_features.csv")


def load_emb(prefix: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    uids = (prefix.parent / (prefix.name + "_uids.txt")).read_text().splitlines()
    X = np.load(f"{prefix}_cls.npy").astype(np.float32).reshape(len(uids), -1)
    return uids, X, np.load(f"{prefix}_present.npy")


def consensus_cols() -> list[str]:
    from lift3d_babirusa_consensus import FEATS
    return [f"{t}__{f}" for t in TARGETS for f in FEATS]


# ----------------------------------------------------------------------------------------------- GPU etiquette
def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def wait_for_headroom(limit: int) -> None:
    waited = 0
    while (used := gpu_used_mib()) > limit:
        if waited % 300 == 0:
            log(f"  GPU card at {used} MiB > {limit} MiB: waiting")
        time.sleep(15)
        waited += 15


def verdict_tier2(gap: float) -> str:
    """Tier-2 rule of NEXT_STEPS_xview_pairs.md: PASS > 0.01, borderline 0.003-0.01 (still runs), FAIL < 0.003
    (arm HELD, not killed)."""
    return "PASS" if gap > 0.01 else "BORDERLINE" if gap >= 0.003 else "FAIL"


def hard_mask(uids: list[str]) -> np.ndarray:
    ids = set(json.loads(HARD.read_text())["ids"])
    return np.array([u in ids for u in uids])


def load_prod(path: Path, uids: list[str]) -> pd.DataFrame:
    df = pd.read_csv(PROJECT / path if not Path(path).is_absolute() else path)
    df = df.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    missing = [u for u in uids if u not in df.index]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} feature studies missing from the OOF (e.g. {missing[:2]})")
    return df.loc[uids]


# ----------------------------------------------------------------------------------------------- tenrec stacker
def summarise(y: np.ndarray, pr: np.ndarray, folds: np.ndarray, is_hard: np.ndarray) -> dict:
    """tenrec's `summ`: per fold, CV mean/sd, rank-pooled OOF, hard/typical (rank-pooled), per label; plus the raw
    pooled hard/typical that `register_folds.py` reports, labelled as such."""
    import lift3d_tenrec_stack as T
    from sklearn.metrics import roc_auc_score
    per = {int(f): T.macro(y[folds == f], pr[folds == f]) for f in np.unique(folds)}
    r = T.rank_by_fold(pr, folds)
    return {"per_fold": per, "cv_mean": float(np.mean(list(per.values()))), "cv_sd": float(np.std(list(per.values()))),
            "oof_rank": T.macro(y, r), "oof_raw": T.macro(y, pr),
            "hard": T.macro(y[is_hard], r[is_hard]), "typical": T.macro(y[~is_hard], r[~is_hard]),
            "hard_raw": T.macro(y[is_hard], pr[is_hard]), "typical_raw": T.macro(y[~is_hard], pr[~is_hard]),
            "per_label": {t: float(roc_auc_score(y[:, j], r[:, j])) for j, t in enumerate(TARGETS)}}


def run_stacker(prod: pd.DataFrame, emb: np.ndarray, present: np.ndarray, uids: list[str]) -> dict:
    """tenrec EXACTLY (`lift3d_tenrec_stack.head`, `CS`, inner leave-one-fold-out global-C selection), plus the
    in-sample train metric: the fold-f head re-applied to its own training rows (same deterministic lbfgs fit)."""
    import lift3d_tenrec_stack as T
    y = (prod[TRUE].to_numpy() > 0.5).astype(int)
    p = prod[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    logit = np.log(p / (1 - p))
    folds = prod["fold"].to_numpy()
    oof = np.zeros_like(p)
    chosen, train_auc, train_rows = {}, {}, []
    for f in sorted(np.unique(folds)):
        tr_f = folds != f
        inner = {}
        for C in T.CS:
            pin = np.zeros_like(p)
            for g in sorted(np.unique(folds[tr_f])):
                tr_g, te_g = tr_f & (folds != g), folds == g
                pin[te_g] = T.head(logit, emb, present, y, tr_g, te_g, C)
            inner[C] = float(np.mean([T.macro(y[tr_f & (folds == g)], pin[tr_f & (folds == g)])
                                      for g in np.unique(folds[tr_f])]))
        C_f = max(inner, key=inner.get)
        chosen[int(f)] = {"C": C_f, "inner_auc_by_C": inner}
        oof[folds == f] = T.head(logit, emb, present, y, tr_f, folds == f, C_f)
        p_in = T.head(logit, emb, present, y, tr_f, tr_f, C_f)
        train_auc[int(f)] = T.macro(y[tr_f], p_in)
        train_rows.append((int(f), np.flatnonzero(tr_f), p_in))
        log(f"  fold {f}: C {C_f} (inner {inner[C_f]:.4f}) -> held-out {T.macro(y[folds == f], oof[folds == f]):.4f} "
            f"(train {train_auc[int(f)]:.4f}) vs base {T.macro(y[folds == f], p[folds == f]):.4f}")
    return {"oof": oof, "y": y, "p": p, "folds": folds, "chosen": chosen, "train_auc": train_auc,
            "train_rows": train_rows}


def per_study_delta(y: np.ndarray, pr_new: np.ndarray, pr_base: np.ndarray, folds: np.ndarray,
                    uids: list[str]) -> pd.DataFrame:
    """Per-study ranking contribution delta (visualise-before-killing): mean over labels of the within-fold rank of
    the true direction (rank if positive, 1 - rank if negative), new minus base."""
    import lift3d_tenrec_stack as T
    def contrib(pr):
        r = T.rank_by_fold(pr, folds)
        return np.where(y == 1, r, 1 - r).mean(1)
    d = contrib(pr_new) - contrib(pr_base)
    return pd.DataFrame({"StudyInstanceUID": uids, "fold": folds, "delta_rank_contrib": d}).sort_values(
        "delta_rank_contrib")


def write_run(name: str, prod: pd.DataFrame, st: dict, uids: list[str], config: dict, refs: dict,
              out_root: Path = PROJECT / "models") -> dict:
    """models/<name>/ in the run-directory contract (config.json, scores.json with train + hard/typical,
    preds_val.csv, preds_train.csv) plus tenrec's oof.csv / scores_folds.json / fold{k}/preds_val.csv.
    Do NOT run register_folds.py on it afterwards: it would overwrite scores.json with train = null."""
    is_hard = hard_mask(uids)
    y, oof, p, folds = st["y"], st["oof"], st["p"], st["folds"]
    s_new, s_base = summarise(y, oof, folds, is_hard), summarise(y, p, folds, is_hard)
    run = out_root / name
    run.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"StudyInstanceUID": uids, "fold": folds})
    for j, t in enumerate(TARGETS):
        df[PRED[j]] = oof[:, j]
    for j, t in enumerate(TARGETS):
        df[TRUE[j]] = prod[TRUE[j]].to_numpy()
    df.to_csv(run / "oof.csv", index=False)
    df.to_csv(run / "preds_val.csv", index=False)
    for f in sorted(np.unique(folds)):
        (run / f"fold{f}").mkdir(exist_ok=True)
        df[df.fold == f].to_csv(run / f"fold{f}" / "preds_val.csv", index=False)
    # in-sample: one block per outer head; `fold` = the head's held-out fold (these rows are its TRAINING studies)
    blocks = []
    for f, rows, p_in in st["train_rows"]:
        b = pd.DataFrame({"StudyInstanceUID": [uids[i] for i in rows], "fold": f})
        for j in range(len(TARGETS)):
            b[PRED[j]] = p_in[:, j]
        for j in range(len(TARGETS)):
            b[TRUE[j]] = prod[TRUE[j]].to_numpy()[rows]
        blocks.append(b)
    pd.concat(blocks).to_csv(run / "preds_train.csv", index=False)
    train = float(np.mean(list(st["train_auc"].values())))
    scores = {"train": train, "train_per_fold": {f"fold{f}": v for f, v in st["train_auc"].items()},
              "cv_overall": s_new["cv_mean"], "cv_sd": s_new["cv_sd"],
              "oof_pooled_rank": s_new["oof_rank"], "oof_pooled_raw": s_new["oof_raw"],
              "cv_per_fold": {f"fold{f}": v for f, v in s_new["per_fold"].items()},
              "cv_per_label": s_new["per_label"], "hard": s_new["hard"], "typical": s_new["typical"],
              "hard_raw": s_new["hard_raw"], "typical_raw": s_new["typical_raw"], "cohort_pooling": "rank within fold",
              "n_holdout": len(uids), "n_hard": int(is_hard.sum()), "coverage": f"{len(s_new['per_fold'])} folds",
              "best_epochs": {f"fold{f}": 0 for f in s_new["per_fold"]}, "nested_C": st["chosen"],
              "base": {k: v for k, v in s_base.items() if k != "per_label"},
              "delta_vs_base": {"cv": s_new["cv_mean"] - s_base["cv_mean"], "oof_rank": s_new["oof_rank"] - s_base["oof_rank"],
                                "hard": s_new["hard"] - s_base["hard"], "typical": s_new["typical"] - s_base["typical"],
                                "per_fold": {f"fold{f}": s_new["per_fold"][f] - s_base["per_fold"][f] for f in s_base["per_fold"]},
                                "folds_improved": int(sum(s_new["per_fold"][f] > s_base["per_fold"][f] for f in s_base["per_fold"])),
                                "per_label": {t: s_new["per_label"][t] - s_base["per_label"][t] for t in TARGETS}},
              "refs": refs}
    json.dump(scores, open(run / "scores.json", "w"), indent=1)
    json.dump({"cv_mean": s_new["cv_mean"], "cv_sd": s_new["cv_sd"],
               "per_fold": {f"fold{f}": v for f, v in s_new["per_fold"].items()},
               "per_fold_detail": [{"fold": f, "best_holdout": v, "best_epoch": 0, "n_holdout": int((folds == f).sum()),
                                    "C": st["chosen"][f]["C"], "train": st["train_auc"][f]}
                                   for f, v in s_new["per_fold"].items()],
               "epochs": 0, "seed": config.get("seed"), "variant": config}, open(run / "scores_folds.json", "w"), indent=1)
    json.dump(config, open(run / "config.json", "w"), indent=1)
    delta = per_study_delta(y, oof, p, folds, uids)
    delta.to_csv(run / "per_study_delta_vs_base.csv", index=False)
    d = scores["delta_vs_base"]
    log(f"{name}: CV {s_new['cv_mean']:.4f} +- {s_new['cv_sd']:.4f} | OOF(rank) {s_new['oof_rank']:.4f} | train {train:.4f} | "
        f"hard {s_new['hard']:.4f} typical {s_new['typical']:.4f}")
    log(f"  base: CV {s_base['cv_mean']:.4f} | OOF {s_base['oof_rank']:.4f} | hard {s_base['hard']:.4f} | "
        f"delta CV {d['cv']:+.4f} OOF {d['oof_rank']:+.4f} hard {d['hard']:+.4f} typical {d['typical']:+.4f} "
        f"folds up {d['folds_improved']}/5")
    for k, v in refs.items():
        if isinstance(v, (int, float)):
            log(f"  vs {k} {v:.4f}: {s_new['oof_rank'] - v:+.4f} OOF")
    log("  most helped: " + ", ".join(f"{r.StudyInstanceUID[-10:]} {r.delta_rank_contrib:+.3f}"
                                      for r in delta.tail(5).iloc[::-1].itertuples()))
    log("  worst hurt:  " + ", ".join(f"{r.StudyInstanceUID[-10:]} {r.delta_rank_contrib:+.3f}"
                                      for r in delta.head(5).itertuples()))
    return scores


# ----------------------------------------------------------------------------------------------- Gate #0 core
def gate0_core(X: np.ndarray, prod: pd.DataFrame, featurize, alphas: list[float], C: float, seed: int,
               label: str) -> dict:
    """`scripts/gate0_residual.py`'s loop, with a pluggable fold-aware `featurize(X_train, X_test) -> (a, b)`
    (default in callers: StandardScaler; token-pair adds a fold-aware PCA). Candidate vs a ROW-SHUFFLED copy of the
    raw feature matrix (the shuffle happens before any fold-aware fit, as gate0_residual shuffles before scaling).
    Residual = y - p of the production OOF; best alpha per arm by held-out residual R2, reported for both alike."""
    from gate0_residual import macro_auc, rank_by_fold
    from sklearn.linear_model import LogisticRegression, Ridge
    y = (prod[TRUE].to_numpy() > 0.5).astype(int)
    p = prod[PRED].to_numpy().clip(1e-5, 1 - 1e-5)
    folds = prod["fold"].to_numpy()
    resid = y - p
    prod_auc = macro_auc(y, rank_by_fold(p, folds))
    rng = np.random.default_rng(seed)
    Xs = X[rng.permutation(len(X))]
    res = {}
    for name, feats in (("candidate", X), ("SHUFFLED", Xs)):
        r_pred_by_a = {a_: np.zeros_like(resid) for a_ in alphas}
        probe = np.zeros_like(p)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            a, b = featurize(feats[tr], feats[te])
            for a_ in alphas:
                r_pred_by_a[a_][te] = Ridge(alpha=a_).fit(a, resid[tr]).predict(b)
            for j in range(y.shape[1]):
                if len(set(y[tr, j])) > 1:
                    probe[te, j] = LogisticRegression(C=C, max_iter=2000).fit(a, y[tr, j]).predict_proba(b)[:, 1]
        def r2_of(rp):
            return 1 - ((resid - rp) ** 2).sum(0) / ((resid - resid.mean(0)) ** 2).sum(0)
        r2_by_a = {a_: r2_of(rp) for a_, rp in r_pred_by_a.items()}
        best_a = max(r2_by_a, key=lambda a_: r2_by_a[a_].mean())
        r_pred, r2 = r_pred_by_a[best_a], r2_by_a[best_a]
        corr = np.array([np.corrcoef(resid[:, j], r_pred[:, j])[0, 1] for j in range(y.shape[1])])
        probe_auc = macro_auc(y, rank_by_fold(probe, folds))
        rp_, rq = rank_by_fold(p, folds), rank_by_fold(probe, folds)
        ws = (0.1, 0.2, 0.33, 0.5, 1.0)
        blends = {w: macro_auc(y, (rp_ + w * rq) / (1 + w)) for w in ws}
        wbest = max(blends, key=blends.get)
        nested = np.zeros_like(rp_)
        for f in np.unique(folds):
            te, tr = folds == f, folds != f
            w_f = max(ws, key=lambda w: macro_auc(y[tr], (rp_[tr] + w * rq[tr]) / (1 + w)))
            nested[te] = (rp_[te] + w_f * rq[te]) / (1 + w_f)
        blend_nested = macro_auc(y, nested)
        res[name] = {"resid_r2_mean": float(r2.mean()), "resid_r2_alpha": best_a,
                     "resid_r2_by_alpha": {str(a_): float(v.mean()) for a_, v in r2_by_a.items()},
                     "resid_corr_mean": float(np.nanmean(corr)),
                     "resid_r2_per_label": {t: float(v) for t, v in zip(TARGETS, r2)},
                     "probe_auc": probe_auc, "blend_best_w": wbest, "blend_auc": blends[wbest],
                     "blend_delta": blends[wbest] - prod_auc, "blend_nested_auc": blend_nested,
                     "blend_nested_delta": blend_nested - prod_auc}
        log(f"  [{label}] {name:9s} resid R2 {r2.mean():+.4f} (alpha {best_a:g}, corr {np.nanmean(corr):+.3f}) | "
            f"probe {probe_auc:.4f} | nested blend {blend_nested:.4f} ({blend_nested - prod_auc:+.4f})")
    gap = res["candidate"]["resid_r2_mean"] - res["SHUFFLED"]["resid_r2_mean"]
    v = verdict_tier2(gap)
    log(f"  [{label}] GATE #0 residual-R2 gap {gap:+.4f} -> {v}")
    return {"prod_oof_rank": prod_auc, "gap": gap, "verdict": v, **res}


def std_featurize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)
