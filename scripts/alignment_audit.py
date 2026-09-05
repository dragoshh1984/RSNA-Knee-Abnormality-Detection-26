"""Is a report embedding a usable distillation target, or a shortcut?

Three questions, in the order that can kill the direction cheapest. All CPU, no training.

**Q1 — does the embedding encode LANGUAGE?** This is the one that matters most and it is not
what leaderboards measure. If a linear probe recovers the report's language easily, the target
vector carries language, and language correlates with acquisition site, which correlates with
scanner, which **is visible in the pixels**. A poorly-aligned target therefore hands the image
model a shortcut: it can drive the auxiliary loss down by identifying the site rather than the
pathology, and the loss curve would look healthy while nothing improves. Lower probe accuracy is
better here — the opposite of the usual direction.

**Q2 — does it encode the FINDINGS?** Same probe, 12 labels instead. A target that carries
language but not pathology is worthless; one that carries pathology strongly is promising. The
ratio of Q2 to Q1 is the signal-to-shortcut ratio of the target.

**Q3 — Gate #0.** The naive form of CLAUDE.md's residual gate does not work here: the 12 labels
were *derived from* these reports, so the embedding predicts them trivially and the gate would
pass for free. The version that answers the real question instead asks whether the part of the
report NOT captured by the 12 labels is **visible in the images at all**:

    emb_resid = emb - ridge(emb | labels_12)          # what the 12 bits do not carry
    can image features from the feature bank predict emb_resid, above a shuffled control?

If they cannot, distillation would be asking the encoder to fit content the pixels do not
contain — i.e. noise — and no amount of tuning fixes that.

Usage:
  uv run python scripts/alignment_audit.py --emb cache/report_emb_bge-m3
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, cross_val_score

PROJECT = Path(__file__).parent.parent

# Crude but deliberately conservative: a noisy language label makes the probe's job HARDER, so
# any language-predictability it finds is a lower bound on the real thing.
LANG_PAT = {
    "en": r" the | and | with | no evidence| joint |knee",
    "es": r" el | la | los | con | rodilla| sin ",
    "pt": r" do | da | com | joelho| não ",
    "de": r" der | die | und | mit | kein| Kniegelenk|Knie ",
    "fr": r" le | les | avec | genou| pas de ",
    "it": r" del | della | con | ginocchio| non ",
    "tr": r" ve | ile |diz |yok",
    "nl": r" van | met | geen |knie",
}


def guess_lang(texts):
    out = []
    for txt in texts:
        t = " " + str(txt).lower() + " "
        best, bn = "?", 0
        for lang, pat in LANG_PAT.items():
            n = len(re.findall(pat, t))
            if n > bn:
                best, bn = lang, n
        out.append(best)
    return np.array(out)


def strip_language(E: np.ndarray, lang: np.ndarray) -> np.ndarray:
    """Project the language subspace out of the embedding, then renormalise.

    Regress the embedding on one-hot language and keep the residual. Measured on BGE-M3 this
    takes language predictability from 0.964 to 0.500 (chance) while label AUC goes 0.9051 ->
    0.9071 — i.e. the language subspace is essentially orthogonal to the pathology content, so
    the fix costs nothing. It matters because image features predict language at 0.854, so the
    raw target lets the encoder satisfy the auxiliary loss by identifying the site instead of
    the finding.
    """
    L = pd.get_dummies(lang).to_numpy(float)
    R = E - Ridge(alpha=1.0).fit(L, E).predict(L)
    return R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, default=PROJECT / "cache" / "report_emb_bge-m3")
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_v2dino_v1")
    ap.add_argument("--folds", type=Path,
                    default=PROJECT / "cache" / "folds_k5_reporthash.csv")
    args = ap.parse_args()

    man = json.loads((args.emb / "manifest.json").read_text())
    E = np.load(args.emb / "emb.npy")
    emb_uids = list(np.load(args.emb / "uids.npy", allow_pickle=True))
    print(f"embedding: {man['model']} · dim {man['dim']} · {man['n']} reports · "
          f"truncated {man['truncated_reports']}\n")

    df = pd.read_csv(PROJECT / "data" / "train.csv")
    col = next(c for c in df.columns if c.lower() == "report")
    order = {u: i for i, u in enumerate(emb_uids)}
    df = df[df["StudyInstanceUID"].isin(order)].copy()
    df["_i"] = df["StudyInstanceUID"].map(order)
    df = df.sort_values("_i")
    lang = guess_lang(df[col].fillna("").tolist())
    E = E[df["_i"].to_numpy()]

    f = pd.read_csv(args.folds)
    fold = df["StudyInstanceUID"].map(dict(zip(f["StudyInstanceUID"], f["fold"]))).to_numpy()

    from rsna_baseline.config import TARGETS
    from dualstage.data import ensure_root, load_targets
    Y, _, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"),
                           df["StudyInstanceUID"].tolist())
    yb = (np.nan_to_num(Y.astype(float)) > 0.5).astype(int)

    Eres = strip_language(E, lang)
    variants = [("raw embedding", E), ("language removed", Eres)]

    def lang_acc(X):
        k = lang != "?"
        return float(cross_val_score(LogisticRegression(max_iter=3000), X[k], lang[k],
                                     cv=5, scoring="accuracy").mean())

    def label_auc(X):
        a = {}
        for j, t in enumerate(TARGETS):
            if len(set(yb[:, j])) < 2:
                continue
            p = cross_val_predict(LogisticRegression(max_iter=3000), X, yb[:, j], cv=5,
                                  method="predict_proba")[:, 1]
            a[t] = float(roc_auc_score(yb[:, j], p))
        return a

    counts = collections.Counter(lang[lang != "?"])
    major = max(counts.values()) / sum(counts.values())
    print(f"Q1/Q2 — language predictability (LOWER better) vs findings (HIGHER better)")
    print(f"  language majority baseline {major:.3f} over {len(counts)} classes\n")
    print(f"  {'target':<22}{'lang acc':>10}{'label AUC':>11}")
    res = {}
    for name, X in variants:
        la, au = lang_acc(X), label_auc(X)
        res[name] = {"lang_acc": la, "label_macro_auc": float(np.mean(list(au.values()))),
                     "label_per_target": au}
        print(f"  {name:<22}{la:10.3f}{np.mean(list(au.values())):11.4f}")

    # ---- Q3: Gate #0 — is the residual visible in the IMAGES? -------------------------- #
    print(f"\nQ3 — Gate #0: image features -> report content the 12 labels do NOT carry")
    if not (args.bank / "feats.npy").is_file():
        print(f"  SKIPPED: no feature bank at {args.bank}")
    else:
        feats = np.load(args.bank / "feats.npy", mmap_mode="r")
        mask = np.load(args.bank / "mask.npy")
        bank_uids = json.loads((args.bank / "uids.json").read_text())
        bi = {u: i for i, u in enumerate(bank_uids)}
        sel = np.array([bi[u] for u in df["StudyInstanceUID"] if u in bi])
        rows = np.array([k for k, u in enumerate(df["StudyInstanceUID"]) if u in bi])
        X = np.zeros((len(sel), feats.shape[-1]), np.float32)
        for a, i in enumerate(sel):
            m = mask[i] > 0.5
            if m.any():
                X[a] = np.asarray(feats[i][m]).astype(np.float32).mean((0, 1))

        def r2_of(T):
            pred = cross_val_predict(Ridge(alpha=10.0), X, T, cv=5)
            return float(1 - ((T - pred) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())

        rng = np.random.default_rng(0)
        for name, Emat in variants:
            Er = Emat[rows]
            resid = Er - Ridge(alpha=1.0).fit(yb[rows], Er).predict(yb[rows])
            r_real = r2_of(resid)
            r_ctrl = r2_of(resid[rng.permutation(len(resid))])
            res[name]["gate0_r2"] = r_real
            res[name]["gate0_control"] = r_ctrl
            print(f"  {name:<22} R2 {r_real:+.4f}   shuffled control {r_ctrl:+.4f}   "
                  f"{'PASSES' if r_real > r_ctrl + 0.005 else 'FAILS'}")

        # The shortcut, measured directly rather than inferred.
        k = lang[rows] != "?"
        la = float(cross_val_score(LogisticRegression(max_iter=3000), X[k], lang[rows][k],
                                   cv=5, scoring="accuracy").mean())
        res["images_predict_language"] = la
        print(f"\n  images -> LANGUAGE probe accuracy {la:.3f} (majority {major:.3f}) "
              f"<- why the raw target is unsafe")

    json.dump({"model": man["model"], "lang_majority": float(major), "variants": res},
              open(args.emb / "alignment_audit.json", "w"), indent=1)
    print(f"\nwrote {args.emb}/alignment_audit.json")


if __name__ == "__main__":
    main()
