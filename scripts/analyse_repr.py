"""Quantify what the representation maps show, so the viewer has numbers behind it.

Four questions, all answered per family from the extracted maps:

1. How far did fine-tuning move the representation, and is the move spatially structured or
   uniform? A uniform shift is a recalibration; a structured one means the encoder learned
   *where* to change.
2. Does attribution mass sit on the joint or on the shaft? This is the in-plane version of
   the framing question and needs no re-decode to answer.
3. Do the two families attribute to the same places? Computed on a common 24x24 grid.
4. Does spatial agreement track prediction agreement? If the families disagree on the answer
   but look at the same pixels, the difference is in the head, not in the localisation.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "models" / "repr-compare"


def dec(m):
    return np.frombuffer(base64.b64decode(m["data"]), np.uint8).reshape(m["shape"]).astype(np.float32) / 255.0


def resize(a, T=24):
    """Bilinear GxG -> TxT on the last two axes."""
    G = a.shape[-1]
    if G == T:
        return a
    y = (np.arange(T) + .5) * G / T - .5
    i0 = np.clip(np.floor(y).astype(int), 0, G - 1); i1 = np.clip(i0 + 1, 0, G - 1)
    w = (y - i0)[None, :]
    def ax(x):
        return x[..., i0] * (1 - w) + x[..., i1] * w
    return ax(ax(a).swapaxes(-1, -2)).swapaxes(-1, -2)


def centre_mass(a):
    """Fraction of a map's mass inside the central 50% of rows (the joint band)."""
    G = a.shape[-1]
    lo, hi = int(G * .25), int(G * .75)
    tot = a.sum((-2, -1))
    return np.where(tot > 0, a[..., lo:hi, :].sum((-2, -1)) / np.maximum(tot, 1e-9), np.nan)


def main():
    idx = json.loads((OUT / "index.json").read_text())
    tgt = idx["targets"]
    rows = []
    for s in idx["studies"]:
        if len(s["have"]) < 2:
            continue
        key = s["uid"][-16:]
        d = {f: json.loads((OUT / f"{f}_{key}.json").read_text()) for f in ("dino", "radio")}
        rec = {"uid": s["uid"], "group": s["group"], "disagree": s["disagree"]}
        common = {}
        for f, j in d.items():
            drift = dec(j["maps"]["drift"]) * (j["maps"]["drift"]["hi"] - j["maps"]["drift"]["lo"]) \
                    + j["maps"]["drift"]["lo"]
            attr = dec(j["maps"]["attr"])                      # (12, nS, K, G, G), per-label scaled
            rec[f"{f}_drift_mean"] = float(drift.mean())
            rec[f"{f}_drift_sd"] = float(drift.std())
            # spatial structure: sd ACROSS positions of the per-position mean, vs sd overall
            per_pos = drift.reshape(-1, drift.shape[-2], drift.shape[-1]).mean(0)
            rec[f"{f}_drift_spatial_sd"] = float(per_pos.std())
            rec[f"{f}_attr_centre"] = float(np.nanmean(centre_mass(attr)))
            rec[f"{f}_drift_centre"] = float(np.nanmean(centre_mass(drift)))
            common[f] = resize(attr.mean(2))                   # (12, nS, 24, 24), mean over triplets
        # cross-family attribution agreement, per label, on the shared slots
        sd, sr = d["dino"]["slot_ids"], d["radio"]["slot_ids"]
        keep_d = [i for i, k in enumerate(sd) if k in sr]
        keep_r = [sr.index(sd[i]) for i in keep_d]
        A, B = common["dino"][:, keep_d], common["radio"][:, keep_r]
        cors = []
        for j in range(len(tgt)):
            a, b = A[j].ravel(), B[j].ravel()
            if a.std() > 1e-6 and b.std() > 1e-6:
                cors.append(float(np.corrcoef(a, b)[0, 1]))
        rec["attr_corr"] = float(np.mean(cors)) if cors else np.nan
        rec["pred_gap"] = float(np.abs(np.array(d["dino"]["pred"]) - np.array(d["radio"]["pred"])).mean())
        rows.append(rec)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "analysis.csv", index=False)
    print(f"{len(df)} studies with both families\n")

    print("1. How far did fine-tuning move the representation?  (1 - cos, final tokens)")
    for f in ("dino", "radio"):
        print(f"   {f:6s} mean {df[f+'_drift_mean'].mean():.4f}  "
              f"within-map sd {df[f+'_drift_sd'].mean():.4f}  "
              f"across-position sd {df[f+'_drift_spatial_sd'].mean():.4f}")
    print("   (trainable blocks: DINOv2-base 6/12 = 50%, C-RADIOv4-H 6/32 = 19%)\n")

    print("2. Where does the mass sit?  fraction inside the central 50% of ROWS")
    print("   (a uniform map scores 0.500; higher = concentrated on the joint band)")
    for f in ("dino", "radio"):
        print(f"   {f:6s} attribution {df[f+'_attr_centre'].mean():.3f}   "
              f"drift {df[f+'_drift_centre'].mean():.3f}")
    print()

    print("3. Do the families attribute to the same places?  (Pearson r on a 24x24 grid)")
    print(f"   overall mean r = {df['attr_corr'].mean():.3f}  sd {df['attr_corr'].std():.3f}")
    for g, sub in df.groupby("group"):
        print(f"     {g:15s} n={len(sub):2d}  r={sub['attr_corr'].mean():.3f}  "
              f"pred gap={sub['pred_gap'].mean():.3f}")
    print()

    print("4. Does spatial agreement track prediction agreement?")
    if len(df) > 3:
        r = np.corrcoef(df["attr_corr"], df["pred_gap"])[0, 1]
        print(f"   corr(attribution r, prediction gap) = {r:+.3f}")
        print("   negative => when they look at different places they also answer differently;")
        print("   near zero => the disagreement lives in the head, not in where they look.")


if __name__ == "__main__":
    main()
