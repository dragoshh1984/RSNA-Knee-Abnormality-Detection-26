"""Test-time augmentation, measured individually on one fold's own holdout.

Design note that saves ~3 GPU-hours: every trick is an **aggregation over views**, so the
expensive part (one encoder pass per view) is done once into a prediction library and cached to
disk. After that, each trick — and the greedy policy search over combinations — is free
arithmetic over that library. A naive loop would re-encode the same views per trick.

Leak-free by construction: fold *k*'s model is scored only on fold *k*'s holdout, which it
never trained on. No TTA can launder that.

Two things ruled out before starting, on this pipeline specifically:

* **Horizontal flip.** The pixel path *normalises laterality* — left knees are mirrored so
  every study presents the same handedness. An hflip at test time would hand the encoder the
  handedness training deliberately removed. It is not a symmetry here.
* **Vertical flip / 90-degree rotation.** Anatomically meaningless for a knee.

Transforms act on the cached **uint8** pixels and round back to uint8, which is exactly the
representation the model trained on, so the probe needs no change to `StudyNetV2`.

Usage:
  uv run python scripts/tta_probe.py --fold 1
  uv run python scripts/tta_probe.py --fold 1 --reuse     # re-score from the cached library
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from dualstage import cache_memmap, infer_v2
from dualstage.data import ensure_root, load_targets
from dualstage.v2data import load_triplets, normalise_meta

PROJECT = Path(__file__).parent.parent
FP16 = False        # set from --fp16 in main()


def macro_auc(y, p):
    return float(np.nanmean([roc_auc_score(y[:, j], p[:, j]) if len(set(y[:, j])) > 1 else np.nan
                             for j in range(y.shape[1])]))


# --------------------------- pixel transforms (uint8 -> uint8) --------------------------- #
def _f(x):
    return x.float().div(255.0)


def _u8(x):
    return x.clamp(0, 1).mul(255.0).round().to(torch.uint8)


def t_identity(x):
    return x


def t_gamma(g):
    def fn(x):
        return _u8(_f(x).pow(g))
    return fn


def t_contrast(c):
    def fn(x):
        v = _f(x)
        m = v.mean(dim=(-2, -1), keepdim=True)
        return _u8((v - m) * c + m)
    return fn


def t_blur(sigma=0.8):
    k = torch.tensor([1.0, 2.0, 1.0])
    k = (k / k.sum()).view(1, 1, 3)

    def fn(x):
        v = _f(x)
        sh = v.shape
        z = v.reshape(-1, 1, sh[-2], sh[-1])
        z = F.conv2d(z, k.view(1, 1, 1, 3).to(z), padding=(0, 1))
        z = F.conv2d(z, k.view(1, 1, 3, 1).to(z), padding=(1, 0))
        return _u8(z.reshape(sh))
    return fn


def t_noise(sd=4.0 / 255.0, seed=0):
    def fn(x):
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = torch.randn(x.shape, generator=g).to(x.device) * sd
        return _u8(_f(x) + n)
    return fn


def _warp(x, theta):
    v = _f(x)
    sh = v.shape
    z = v.reshape(-1, 1, sh[-2], sh[-1])
    grid = F.affine_grid(theta.to(z).expand(z.shape[0], 2, 3), z.shape, align_corners=False)
    z = F.grid_sample(z, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return _u8(z.reshape(sh))


def t_rotate(deg):
    r = np.deg2rad(deg)
    th = torch.tensor([[[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0]]],
                      dtype=torch.float32)

    def fn(x):
        return _warp(x, th)
    return fn


def t_translate(dx, dy):
    th = torch.tensor([[[1.0, 0.0, dx], [0.0, 1.0, dy]]], dtype=torch.float32)

    def fn(x):
        return _warp(x, th)
    return fn


def t_zoom(s):
    # s>1 zooms OUT (samples a wider field), s<1 zooms IN. Stands in for varying CROP_MM,
    # which we cannot vary without re-decoding from DICOM.
    th = torch.tensor([[[s, 0.0, 0.0], [0.0, s, 0.0]]], dtype=torch.float32)

    def fn(x):
        return _warp(x, th)
    return fn


def t_crop_h(frac):
    """Keep the central ``frac`` of the HEIGHT, then resize back to the original size.

    This measures FRAMING only, not resolution. The cache is fixed at 130 mm / 336 px, so
    cropping cached pixels and resizing up adds no real detail — it only stops the model
    spending capacity on femoral/tibial shaft. If framing alone helps, that justifies a
    re-decode at a tighter crop for the actual resolution gain; if it does not, a 66.7 GB
    rebuild has been avoided.
    """
    def fn(x):
        sh = x.shape
        H = sh[-2]
        keep = int(round(H * frac))
        off = (H - keep) // 2
        z = _f(x).reshape(-1, 1, sh[-2], sh[-1])[:, :, off:off + keep, :]
        z = F.interpolate(z, size=(sh[-2], sh[-1]), mode="bilinear", align_corners=False)
        return _u8(z.reshape(sh))
    return fn


def t_unsharp(amount=0.8):
    """Contour enhancement: x + amount * (x - blur(x)).

    The cheap version of the SAM-contour idea, and a fair test of its premise. Prior is poor:
    every intensity transform measured here was inert-to-negative and `blur` was the worst
    single view at -0.0071, which is what pushing the input off DINOv2's pretraining
    distribution costs. If a plain unsharp mask cannot help, better contours will not either.
    """
    b = t_blur()

    def fn(x):
        v, bl = _f(x), _f(b(x))
        return _u8(v + amount * (v - bl))
    return fn


# --------------------------------- the view library -------------------------------------- #
def build_views():
    """(name, k_eval, spread_seed, transform, slot_drop) — one encoder pass each."""
    V = []
    V.append(("identity", 6, None, t_identity, None))
    for k in (8, 10, 12, 16):
        V.append((f"k{k}", k, None, t_identity, None))
    for s in (1, 2, 3):
        V.append((f"slice_win{s}", 6, s, t_identity, None))
    V += [("gamma0.80", 6, None, t_gamma(0.80), None),
          ("gamma1.25", 6, None, t_gamma(1.25), None),
          ("contrast0.85", 6, None, t_contrast(0.85), None),
          ("contrast1.15", 6, None, t_contrast(1.15), None),
          ("blur", 6, None, t_blur(), None),
          ("noise", 6, None, t_noise(), None),
          ("rot+5", 6, None, t_rotate(5), None),
          ("rot-5", 6, None, t_rotate(-5), None),
          ("shift", 6, None, t_translate(0.05, 0.05), None),
          ("zoom_in", 6, None, t_zoom(0.92), None),
          ("zoom_out", 6, None, t_zoom(1.08), None)]
    for s in range(6):
        V.append((f"noslot{s}", 6, None, t_identity, s))
    # framing (crop the height) and contour enhancement — added 2026-08-18
    for fr in (0.90, 0.80, 0.70):
        V.append((f"croph{int(fr*100)}", 6, None, t_crop_h(fr), None))
    V.append(("unsharp", 6, None, t_unsharp(0.8), None))
    return V


@torch.no_grad()
def run_view(model, C, ND, META, M, idx, dev, k_eval, spread_seed, transform, slot_drop,
             batch=4):
    out = np.zeros((len(idx), 12), np.float32)
    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        # spread_seed None -> the deterministic spread used to score the fold. A seed jitters
        # the same lattice, which is the slice-window TTA and matches training-time jitter.
        rng = np.random.default_rng(spread_seed if spread_seed is not None else 0)
        imgs = torch.from_numpy(
            load_triplets(C, ND, sel, k_eval, spread_seed is not None, rng)).to(dev)
        imgs = transform(imgs)
        pres = torch.from_numpy(M[sel] > 0.5).to(dev)
        if slot_drop is not None:
            keep = pres.clone()
            # Never empty a bag: a study whose only present slot is the dropped one keeps it.
            drop_ok = keep[:, slot_drop] & (keep.sum(1) > 1)
            keep[drop_ok, slot_drop] = False
            pres = keep
        mt = torch.from_numpy(META[sel]).to(dev)
        # fp16 with cache_enabled=False, matching the deployed inference path exactly. Gated on
        # real holdouts for both families before use: RADIO dAUC +0.00001 / Spearman 0.999998,
        # DINOv2-base dAUC -0.00004 / Spearman 0.999996. Without it a 5-fold, 2-family reprobe
        # of a ViT-H is hours of GPU for numbers that agree to five decimals anyway.
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=(FP16 and dev.type == "cuda"), cache_enabled=False):
            lg = model(imgs, pres, mt)
        if not torch.isfinite(lg).all():
            raise RuntimeError("non-finite logits")
        out[b0:b0 + len(sel)] = torch.sigmoid(lg.float()).cpu().numpy()
    return out


def rank_pct(p):
    return np.stack([(rankdata(p[:, j]) - 1) / max(len(p) - 1, 1)
                     for j in range(p.shape[1])], 1)


def agg(lib, names, how="rank"):
    """Aggregate a set of views. Rank-mean by default: the metric reads only order, and a
    single confidently-wrong view cannot then dominate the average."""
    ps = [lib[n] for n in names]
    if how == "rank":
        return np.mean([rank_pct(p) for p in ps], axis=0)
    return np.mean(ps, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2-dino-frozen6")
    ap.add_argument("--pkg", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "weights_v2")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, default=PROJECT / "models" / "tta-probe")
    ap.add_argument("--reuse", action="store_true", help="re-score from the cached library")
    ap.add_argument("--views", default="",
                    help="comma-separated subset of view names to encode. Use to confirm an "
                         "already-chosen policy on a second backbone cheaply instead of "
                         "re-encoding all 25.")
    ap.add_argument("--tag", default="", help="suffix for the library/result filenames")
    ap.add_argument("--fp16", action="store_true",
                    help="half-precision views; gated per family before use")
    args = ap.parse_args()
    global FP16
    FP16 = args.fp16

    args.out.mkdir(parents=True, exist_ok=True)
    libpath = args.out / f"lib{args.tag}_fold{args.fold}.npz"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"), list(uids))
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    va = np.array([i for i in np.where(folds == args.fold)[0] if i in keep])
    yb = (Y[va] > 0.5).astype(int)

    views = build_views()
    if args.views:
        want = set(args.views.split(","))
        views = [v for v in views if v[0] in want]
        missing = want - {v[0] for v in views}
        if missing:
            raise SystemExit(f"unknown view name(s): {sorted(missing)}")
    if args.reuse and libpath.is_file():
        lib = {k: v for k, v in np.load(libpath).items()}
        print(f"reused library: {len(lib)} views from {libpath}")
    else:
        man = infer_v2.load_manifest(args.pkg)
        m = next(mm for mm in man["members"] if mm["fold"] == args.fold)
        model = infer_v2.build_member(args.pkg / m["file"], m["config"], dev)
        print(f"fold {args.fold}: {len(va)} holdout studies · recorded {m['holdout']:.4f} · "
              f"{len(views)} views to encode\n")
        lib, t0 = {}, time.time()
        for i, (name, k, seed, tr, sd) in enumerate(views, 1):
            t = time.time()
            lib[name] = run_view(model, C, ND, META, M, va, dev, k, seed, tr, sd)
            print(f"  [{i:>2}/{len(views)}] {name:<14} {macro_auc(yb, lib[name]):.4f}  "
                  f"{time.time()-t:5.0f}s")
        infer_v2.release(model, dev)
        np.savez_compressed(libpath, **lib)
        print(f"\nlibrary encoded in {(time.time()-t0)/60:.0f} min -> {libpath}")

    base = macro_auc(yb, lib["identity"])

    # ---- each trick, individually ---------------------------------------------------- #
    tricks = [
        ("baseline (k_eval=6, no TTA)", ["identity"], "prob", 1),
        ("1. k_eval 8", ["k8"], "prob", 1),
        ("1. k_eval 10", ["k10"], "prob", 1),
        ("1. k_eval 12", ["k12"], "prob", 1),
        ("1. k_eval 16", ["k16"], "prob", 1),
        ("2. slice-window x2", ["identity", "slice_win1"], "rank", 2),
        ("2. slice-window x3", ["identity", "slice_win1", "slice_win2"], "rank", 3),
        ("2. slice-window x4", ["identity", "slice_win1", "slice_win2", "slice_win3"], "rank", 4),
        ("3. slice-window x4, PROB avg", ["identity", "slice_win1", "slice_win2", "slice_win3"],
         "prob", 4),
        ("4. slice-window x3 WITHOUT original", ["slice_win1", "slice_win2", "slice_win3"],
         "rank", 3),
        ("5. gamma +/-", ["identity", "gamma0.80", "gamma1.25"], "rank", 3),
        ("5. contrast +/-", ["identity", "contrast0.85", "contrast1.15"], "rank", 3),
        ("6. blur + noise", ["identity", "blur", "noise"], "rank", 3),
        ("7. slot leave-one-out", ["identity"] + [f"noslot{s}" for s in range(6)], "rank", 7),
        ("8. affine rot +/-5", ["identity", "rot+5", "rot-5"], "rank", 3),
        ("8. affine shift", ["identity", "shift"], "rank", 2),
        ("9. zoom in/out", ["identity", "zoom_in", "zoom_out"], "rank", 3),
    ]
    rows = []
    for label, names, how, cost in tricks:
        if any(n not in lib for n in names):
            continue
        s = macro_auc(yb, agg(lib, names, how))
        rows.append((s - base, s, label, cost, names, how))

    print(f"\n{'':<38}{'AUC':>9}{'delta':>9}{'passes':>8}")
    print(f"{'baseline (k_eval=6, no TTA)':<38}{base:9.4f}{0.0:+9.4f}{1:>8}")
    for d, s, label, cost, _, _ in sorted(rows, reverse=True):
        if label.startswith("baseline"):
            continue
        print(f"{label:<38}{s:9.4f}{d:+9.4f}{cost:>8}")

    # ---- individual views, for reference --------------------------------------------- #
    print(f"\nindividual views (single pass each):")
    for name, _, _, _, _ in views:
        s = macro_auc(yb, lib[name])
        print(f"  {name:<14}{s:9.4f}{s-base:+9.4f}")

    # ---- greedy policy search over the whole library ---------------------------------- #
    # Adding whichever view most improves the rank-mean, until nothing does. This is the
    # principled answer to "which of these ten", and it is free once the library exists.
    chosen, cur = ["identity"], base
    print(f"\ngreedy policy search (rank-mean), start identity {base:.4f}")
    while True:
        best = None
        for n in lib:
            if n in chosen:
                continue
            s = macro_auc(yb, agg(lib, chosen + [n], "rank"))
            if best is None or s > best[0]:
                best = (s, n)
        if best is None or best[0] <= cur + 1e-5:
            break
        cur, n = best
        chosen.append(n)
        print(f"  + {n:<14} -> {cur:.4f}  ({cur-base:+.4f}, {len(chosen)} passes)")
    print(f"\ngreedy best: {cur:.4f} ({cur-base:+.4f}) with {len(chosen)} passes: {chosen}")

    json.dump({"fold": args.fold, "n_holdout": int(len(va)), "baseline": base,
               "tricks": [{"label": l, "auc": s, "delta": d, "passes": c,
                           "views": n, "agg": h} for d, s, l, c, n, h in sorted(rows, reverse=True)],
               "individual": {n: macro_auc(yb, lib[n]) for n in lib},
               "greedy": {"views": chosen, "auc": cur, "delta": cur - base}},
              open(args.out / f"result{args.tag}_fold{args.fold}.json", "w"), indent=1)
    print(f"\nwrote {args.out}/result{args.tag}_fold{args.fold}.json")


if __name__ == "__main__":
    main()
