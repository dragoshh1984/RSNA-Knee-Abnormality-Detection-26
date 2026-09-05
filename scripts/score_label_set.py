"""Score candidate label sets against the 58 gold-annotated studies.

Content variants are gated on macro AUC (ordering); calibration variants on Brier/log-loss, since
macro AUC is provably invariant to any monotone re-mapping of the label values. All four numbers
are reported for every set regardless, plus per-label agreement.
"""
from __future__ import annotations
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402
import argparse, numpy as np, pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

T = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA",
     "Effusion","Synovitis","Baker's","Contusion","Fracture"]

def gold():
    tr = pd.read_csv(REPO/"data"/"train.csv")
    g = tr[tr[T].notna().all(axis=1)].set_index("StudyInstanceUID")
    return g

def metrics(Y, P, rng=None, nboot=1500):
    au = [roc_auc_score(Y[:,j], P[:,j]) for j in range(12) if len(set(Y[:,j]))>1]
    m = dict(auc=float(np.mean(au)), agree=float(((P>0.5)==Y).mean()),
             brier=float(((P-Y)**2).mean()),
             logloss=float(-(Y*np.log(np.clip(P,1e-6,1))+(1-Y)*np.log(np.clip(1-P,1e-6,1))).mean()))
    if rng is not None:
        bs=[]
        for _ in range(nboot):
            i=rng.integers(0,len(Y),len(Y))
            try: bs.append(np.mean([roc_auc_score(Y[i,j],P[i,j]) for j in range(12) if len(set(Y[i,j]))>1]))
            except ValueError: pass
        m["auc_sd"]=float(np.std(bs))
    return m

def load(path):
    d = pd.read_csv(path).set_index("StudyInstanceUID")
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name=path.csv")
    ap.add_argument("--combine", action="store_true", help="also score mean/rank-mean combinations")
    args = ap.parse_args()
    g = gold(); rng = np.random.default_rng(2026)
    named = {}
    for s in args.sets:
        n, p = s.split("=", 1); named[n] = load(p)
    uids = None
    for d in named.values():
        u = [x for x in g.index if x in d.index]
        uids = u if uids is None else [x for x in uids if x in u]
    Y = g.loc[uids, T].values.astype(int)
    mats = {n: d.loc[uids, T].values.astype(float) for n, d in named.items()}

    if args.combine and len(mats) >= 2:
        ks = list(mats)
        a, b = mats[ks[0]], mats[ks[1]]
        mats[f"mean({ks[0]},{ks[1]})"] = (a+b)/2
        ra = np.apply_along_axis(lambda c: pd.Series(c).rank(pct=True).values, 0, a)
        rb = np.apply_along_axis(lambda c: pd.Series(c).rank(pct=True).values, 0, b)
        mats[f"rankmean({ks[0]},{ks[1]})"] = (ra+rb)/2

    print(f"n = {len(uids)} gold studies\n")
    print(f"{'label set':<28}{'macro AUC':>11}{'sd':>7}{'agree':>8}{'Brier':>8}{'logloss':>9}")
    base = None
    for n, P in mats.items():
        m = metrics(Y, P, rng)
        if base is None: base = m["auc"]
        d = m["auc"]-base
        print(f"{n:<28}{m['auc']:>11.4f}{m.get('auc_sd',0):>7.4f}{m['agree']:>8.4f}"
              f"{m['brier']:>8.4f}{m['logloss']:>9.4f}   {d:+.4f}")
    print(f"\nper-label agreement (thresh 0.5), gold positives in brackets")
    print(f"{'finding':<20}" + "".join(f"{n[:14]:>16}" for n in mats))
    for j,t in enumerate(T):
        row=f"{t+' ['+str(int(Y[:,j].sum()))+']':<20}"
        for n,P in mats.items():
            row+=f"{((P[:,j]>0.5)==Y[:,j]).mean():>16.3f}"
        print(row)

if __name__ == "__main__":
    main()
