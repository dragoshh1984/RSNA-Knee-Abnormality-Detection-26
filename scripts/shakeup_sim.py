"""Shake-up simulation on the frozen report-hash 5-fold OOF (v2 truth >= 0.5), 2026-10-22.

Draw a fake hidden test of N_TEST studies from the 4407 OOF studies, split it into public / private, score every
final candidate on both halves (macro AUC over 12 labels, members rank-normalised per fold before blending, as shipped).
Three shake-up levels for the PRIVATE half: random split; per-label prevalence shift; hard-cohort enrichment.
What this can see: sampling noise and distribution shift of the test SET. What it cannot see: the label-source offset
(local = report-derived labels, LB = radiologist reads), which differs by model family.
"""
import sys; sys.path.insert(0, "src"); import thread_guard  # noqa: F401
import json
from pathlib import Path
import numpy as np, pandas as pd

T = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion",
     "Synovitis", "Baker's", "Contusion", "Fracture"]
N_TEST, PUB_FRAC, DRAWS, SEED = 1300, 0.30, 4000, 2026


def fold_preds(arm, k16):
    out = []
    for f in range(5):
        d = arm if f == 0 else f"{arm}-f{f}"
        df = pd.read_csv(f"models/{d}/fold{f}/preds_val{'_k16' if k16 else ''}.csv"); df["fold"] = f; out.append(df)
    return pd.concat(out).set_index("StudyInstanceUID")


def loris_k16():
    out = []
    for f in range(5):
        df = pd.read_csv(f"models/loris-keval/eval_k16_fold{f}.csv"); df["fold"] = f; out.append(df)
    return pd.concat(out).set_index("StudyInstanceUID")


mem = {"matuku": fold_preds("matuku", True), "takahe_k6": fold_preds("takahe", False), "takahe": fold_preds("takahe", True),
       "ruru": fold_preds("ruru", True), "loris": loris_k16(),
       "potto": pd.read_csv("models/potto-cv5/oof.csv").set_index("StudyInstanceUID"),
       "galago": pd.read_csv("models/galago-cv5/oof.csv").set_index("StudyInstanceUID")}
idx = mem["matuku"].index
for m in mem: idx = idx.intersection(mem[m].index)
assert len(idx) == 4407, len(idx)
fold = mem["matuku"].loc[idx, "fold"].values
Y = (mem["matuku"].loc[idx, [f"true__{t}" for t in T]].values >= 0.5)
hard = np.isin(idx, json.loads(Path("cache/hard_cohort_ids.json").read_text())["ids"])
R = {}
for m, df in mem.items():
    p = df.loc[idx, [f"pred__{t}" for t in T]].values.astype(float); o = np.empty_like(p)
    for f in range(5):
        s = fold == f; o[s] = pd.DataFrame(p[s]).rank(pct=True).values
    R[m] = o

CAND = {  # name -> (weights, LB)
    "MATUKU-X5-K16 (solo)": ({"matuku": 1.0}, 0.950),
    "LORIS-K16 (solo)": ({"loris": 1.0}, 0.949),
    "TAKAHE-X5-K16 (solo)": ({"takahe": 1.0}, 0.949),
    "TAKAHE-QUAD": ({"matuku": .45, "takahe_k6": .15, "potto": .25, "galago": .15}, 0.952),
    "MATUKU-TRI-MIX": ({"matuku": .50, "potto": .30, "galago": .20}, 0.952),
    "LORIS-TRI-K16-MIX": ({"loris": .50, "potto": .30, "galago": .20}, 0.952),
    "TRTAKHI (ruru as takhi proxy)": ({"matuku": .40, "ruru": .20, "potto": .25, "galago": .15}, 0.952),
}
B = {c: sum(w * R[m] for m, w in ws.items()) for c, (ws, _) in CAND.items()}
names = list(CAND); C = np.stack([B[c] for c in names])  # (n_cand, n, 12)


def macro_auc(rows):
    """Mann-Whitney macro AUC for every candidate at once on the given row indices."""
    y = Y[rows]; s = C[:, rows, :]                                   # (c, m, 12)
    rk = s.argsort(1).argsort(1).astype(float) + 1.0                  # ties are negligible on blended ranks
    npos = y.sum(0); nneg = len(rows) - npos
    ok = (npos > 0) & (nneg > 0)
    a = ((rk * y[None]).sum(1) - npos * (npos + 1) / 2) / np.where(ok, npos * nneg, 1)
    return a[:, ok].mean(1)


def run(level, rng):
    pub, prv = [], []
    n_pub = int(N_TEST * PUB_FRAC); n_prv = N_TEST - n_pub
    for _ in range(DRAWS):
        test = rng.choice(len(idx), N_TEST, replace=False)
        rng.shuffle(test); p_rows = test[:n_pub]
        rest = np.setdiff1d(np.arange(len(idx)), p_rows)
        if level == "random":
            v_rows = test[n_pub:]
        else:
            if level == "prevalence":   # private prevalence shifted per label, log-odds tilt ~ N(0, 0.4)
                z = rng.normal(0, 0.4, 12); w = np.exp(Y[rest] @ z)
            else:                        # hard-cohort studies twice as likely in private
                w = np.where(hard[rest], 2.0, 1.0)
            v_rows = rng.choice(rest, n_prv, replace=False, p=w / w.sum())
        pub.append(macro_auc(p_rows)); prv.append(macro_auc(v_rows))
    return np.array(pub), np.array(prv)


rng = np.random.default_rng(SEED)
full = macro_auc(np.arange(len(idx)))
print(f"n={len(idx)} hard={hard.sum()} | test {N_TEST}, public {PUB_FRAC:.0%}, {DRAWS} draws\n")
print("full-OOF macro AUC (local labels): " + ", ".join(f"{n} {a:.4f}" for n, a in zip(names, full)))
res = {}
for level in ["random", "prevalence", "hard x2"]:
    pub, prv = run(level, rng); res[level] = (pub, prv)
    best = prv.argmax(1)
    print(f"\n== level: {level} ==")
    print(f"{'candidate':32s} {'LB':>5s} {'priv mean':>9s} {'priv sd':>7s} {'priv-pub sd':>11s} {'P(best priv)':>12s}")
    for i, n in enumerate(names):
        print(f"{n:32s} {CAND[n][1]:.3f} {prv[:, i].mean():9.4f} {prv[:, i].std():7.4f} {(prv[:, i] - pub[:, i]).std():11.4f} "
              f"{(best == i).mean():12.1%}")
    q = names.index("TAKAHE-QUAD"); s = names.index("MATUKU-X5-K16 (solo)")
    print("pair choice, E[max private] and P(max >= QUAD-alone median):")
    med = np.median(prv[:, q])
    for other in names:
        j = names.index(other)
        if j == q: continue
        mx = np.maximum(prv[:, q], prv[:, j])
        print(f"   QUAD + {other:30s} E[max] {mx.mean():.4f}  gain over QUAD alone {mx.mean() - prv[:, q].mean():+.4f}")
    d = prv[:, q] - prv[:, s]; dp = pub[:, q] - pub[:, s]
    print(f"QUAD - MATUKU solo: private diff mean {d.mean():+.4f} sd {d.std():.4f}; P(solo beats QUAD on private) "
          f"{(d < 0).mean():.1%}; P(order flips public->private) {((d < 0) != (dp < 0)).mean():.1%}")
np.savez("outputs/smoke_runs/shakeup_sim.npz",
         names=names, **{f"{k}_pub": v[0] for k, v in res.items()}, **{f"{k}_prv": v[1] for k, v in res.items()})
