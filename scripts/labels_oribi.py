"""oribi: remap the published report_labels_v2 levels per finding to P(gold+ | level), shrunk toward v2's own values.

The published table stores five ordinal levels per finding (NO 0.08 / UNK 0.28 / YES-sev1 0.68 / sev2 0.82 /
sev3 0.94) and we train on them as soft targets. On the gold studies those levels mean different things per
finding (e.g. ACL sev1 is never gold-positive, synovitis UNK is gold-positive 34 % of the time), because the test
labels are image reads under a strict rubric. oribi changes ONLY the target values: each (finding, level) cell
becomes a Beta-shrunk estimate of P(gold+ | level) with v2's value as the prior mean and `--k` pseudo-counts.
Confidence columns (loss weights) and verdicts are copied unchanged, so a run on this table isolates the remap.

No gold-peeking in the prior: the prior is v2's own number. Evaluation is leave-one-out over the gold studies
(the table used to score study i never saw study i), so the gold check below is honest for the remap itself.
Label-level AUC only moves where the remap reorders or merges levels; soft values matter mainly through training.

Usage: uv run python scripts/labels_oribi.py [--k 4] [--boot 2000]
Outputs:
  cache/labels_oribi/report_labels_oribi.csv  (published schema: score, __conf, __verdict per finding)
  cache/labels_oribi/mapping.json             (per finding x level: n, gold positives, prior, fitted value)
  outputs/labels/oribi_gold_check.json        (LOO label-level AUC / Brier / log-loss vs v2, paired bootstrap)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
LEVELS = {0.08: "NO", 0.28: "UNK", 0.68: "Y1", 0.82: "Y2", 0.94: "Y3"}
V2 = Path("/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")


def levels_of(table: pd.DataFrame) -> pd.DataFrame:
    lv = table[TARGETS].round(2).apply(lambda c: c.map(LEVELS))
    bad = {t: sorted(table.loc[lv[t].isna(), t].unique())[:5] for t in TARGETS if lv[t].isna().any()}
    if bad:
        raise ValueError(f"unmapped v2 score values (schema changed?): {bad}")
    return lv


def fit(lv_gold: pd.DataFrame, y_gold: pd.DataFrame, k: float) -> dict[str, dict[str, float]]:
    """Per finding x level: (k * prior + positives) / (k + n), prior = v2's value for the level."""
    prior = {name: val for val, name in LEVELS.items()}
    out: dict[str, dict[str, float]] = {}
    for t in TARGETS:
        out[t], wts = {}, {}
        for name in LEVELS.values():
            m = (lv_gold[t] == name).to_numpy()
            n, pos = int(m.sum()), float(y_gold[t].to_numpy()[m].sum())
            out[t][name], wts[name] = (k * prior[name] + pos) / (k + n), k + n
        # Stated severity is ordinal: enforce NO <= Y1 <= Y2 <= Y3 (weighted pool-adjacent-violators) so a 3-study
        # cell cannot reorder levels. UNK is not on that axis and is left as fitted.
        chain = [["NO", out[t]["NO"], wts["NO"]], ["Y1", out[t]["Y1"], wts["Y1"]],
                 ["Y2", out[t]["Y2"], wts["Y2"]], ["Y3", out[t]["Y3"], wts["Y3"]]]
        blocks = [[[c[0]], c[1], c[2]] for c in chain]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][1] > blocks[i + 1][1]:
                a, b = blocks[i], blocks[i + 1]
                w = a[2] + b[2]
                blocks[i:i + 2] = [[a[0] + b[0], (a[1] * a[2] + b[1] * b[2]) / w, w]]
                i = max(i - 1, 0)
            else:
                i += 1
        for names, val, _ in blocks:
            for nm in names:
                out[t][nm] = val
    return out


def macro_auc(y: np.ndarray, s: np.ndarray) -> tuple[float, list[float]]:
    per = [roc_auc_score(y[:, j], s[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan for j in range(y.shape[1])]
    return float(np.nanmean(per)), per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=4.0, help="Beta pseudo-counts on v2's value")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    train = pd.read_csv(REPO / "data" / "train.csv")
    v2 = pd.read_csv(V2).set_index("StudyInstanceUID")
    lv = levels_of(v2)
    gold = train.set_index("StudyInstanceUID")[TARGETS]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    ids = [s for s in gold.index if s in v2.index]
    if len(ids) < 50:
        raise RuntimeError(f"only {len(ids)} gold studies found in v2")
    y = gold.loc[ids]
    lvg = lv.loc[ids]

    # full fit -> the training table
    table = fit(lvg, y, args.k)
    out = v2.copy()
    for t in TARGETS:
        out[t] = lv[t].map(table[t]).round(4)
    dst = REPO / "cache" / "labels_oribi"
    dst.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(dst / "report_labels_oribi.csv", index=False)
    mapping = {t: {name: {"n": int((lvg[t] == name).sum()), "gold_pos": int(y[t][lvg[t] == name].sum()),
                          "prior_v2": val, "oribi": round(table[t][name], 4)}
                   for val, name in LEVELS.items()} for t in TARGETS}
    (dst / "mapping.json").write_text(json.dumps({"k": args.k, "n_gold": len(ids), "mapping": mapping}, indent=1))

    # leave-one-out scores on gold
    loo = np.zeros((len(ids), len(TARGETS)))
    for i, sid in enumerate(ids):
        keep = [s for s in ids if s != sid]
        tab = fit(lvg.loc[keep], y.loc[keep], args.k)
        loo[i] = [tab[t][lvg.loc[sid, t]] for t in TARGETS]
    s_v2 = v2.loc[ids, TARGETS].to_numpy(float)
    Y = y.to_numpy(float)
    # LOO AUC is biased DOWN for a per-level remap: leaving study i out lowers its own level's estimate when i is
    # positive and raises it when i is negative, so studies that share a level (true ties) get anti-ordered.
    # Two tie-preserving views bracket the truth: the full-fit table (in-sample upper bound; AUC moves only where
    # levels are reordered or merged) and 5-fold cross-fitting (every study in a fold shares one table).
    full = np.array([[table[t][lvg.loc[s, t]] for t in TARGETS] for s in ids])
    rng_f = np.random.default_rng(args.seed)
    fold_of = rng_f.permutation(len(ids)) % 5
    xfit = np.zeros_like(loo)
    for f in range(5):
        tr_ids = [s for s, fo in zip(ids, fold_of) if fo != f]
        tab = fit(lvg.loc[tr_ids], y.loc[tr_ids], args.k)
        for i in np.where(fold_of == f)[0]:
            xfit[i] = [tab[t][lvg.loc[ids[i], t]] for t in TARGETS]

    m_v2, per_v2 = macro_auc(Y, s_v2)
    m_or, per_or = macro_auc(Y, loo)
    m_full, per_full = macro_auc(Y, full)
    m_xfit, per_xfit = macro_auc(Y, xfit)
    brier = lambda s: ((s - Y) ** 2).mean(axis=0)  # noqa: E731
    eps = 1e-4
    logloss = lambda s: -(Y * np.log(np.clip(s, eps, 1)) + (1 - Y) * np.log(np.clip(1 - s, eps, 1))).mean(axis=0)  # noqa: E731

    rng = np.random.default_rng(args.seed)
    diffs = []
    for _ in range(args.boot):
        b = rng.integers(0, len(ids), len(ids))
        a1, _ = macro_auc(Y[b], s_v2[b])
        a2, _ = macro_auc(Y[b], xfit[b])
        diffs.append(a2 - a1)
    diffs = np.array(diffs)

    res = {
        "n_gold": len(ids), "k": args.k,
        "macro_auc": {"v2": round(m_v2, 4), "oribi_xfit5": round(m_xfit, 4), "oribi_full_insample": round(m_full, 4),
                      "oribi_loo_biased_down": round(m_or, 4), "delta_xfit5": round(m_xfit - m_v2, 4),
                      "boot_sd_xfit5": round(float(diffs.std()), 4),
                      "boot_ci95_xfit5": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
                      "p_delta_le_0": round(float((diffs <= 0).mean()), 4)},
        "per_label_auc": {t: {"v2": round(a, 4), "oribi_xfit5": round(c, 4), "oribi_full": round(d, 4), "oribi_loo": round(b, 4)}
                          for t, a, b, c, d in zip(TARGETS, per_v2, per_or, per_xfit, per_full)},
        "brier": {"v2": round(float(brier(s_v2).mean()), 4), "oribi_loo": round(float(brier(loo).mean()), 4),
                  "per_label": {t: [round(float(a), 4), round(float(b), 4)] for t, a, b in zip(TARGETS, brier(s_v2), brier(loo))}},
        "logloss": {"v2": round(float(logloss(s_v2).mean()), 4), "oribi_loo": round(float(logloss(loo).mean()), 4)},
        "note": "LOO over gold studies; prior = v2 values; confidences/verdicts unchanged in the training table",
    }
    (REPO / "outputs" / "labels").mkdir(parents=True, exist_ok=True)
    (REPO / "outputs" / "labels" / "oribi_gold_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("n_gold", "k", "macro_auc", "brier", "logloss")}, indent=1))
    print("per label AUC: v2 | oribi 5-fold cross-fit | oribi full fit (in-sample) | LOO (biased)   Brier v2 -> LOO")
    for t in TARGETS:
        p = res["per_label_auc"][t]
        print(f"  {t:17s} {p['v2']:.3f} | {p['oribi_xfit5']:.3f} | {p['oribi_full']:.3f} | {p['oribi_loo']:.3f}   "
              f"{res['brier']['per_label'][t][0]:.3f} -> {res['brier']['per_label'][t][1]:.3f}")
    print("training table ->", dst / "report_labels_oribi.csv")


if __name__ == "__main__":
    main()
