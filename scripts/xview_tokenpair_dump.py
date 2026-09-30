"""Token-pair Gate #0 step 1 (GPU): same-voxel cross-series pairs of final-block patch tokens, per held-out study.

"Block-11 patch tokens" = the output of DINOv2-B's last block (0-indexed 11) after the encoder's final LayerNorm,
prefix removed: exactly what the window-MIL head reads (`StudyNetV2._encode` -> `enc.norm(t)[:, prefix:]`) and the
tokens the CLS readout's CLS comes from (timm `forward_features` -> `self.norm`). Captured with a forward hook on
`model.encoder.norm` during the base's own recorded eval forward (build_member, k_eval 6, fp32, 2D cache), fold-k model
on fold-k held-out studies; the study logits of the same forward are checked against the recorded preds_val.csv.

Pairs (per study, per unordered present slot pair i < j, both kept by `study_frame` and present in the 2D cache):
  - patch centre of series j at (triplet t, row r, col c): k6 centre DICOM slice (`k6_triplets_dicom`, S9 chain) +
    `window_coords.patch_to_pixel` -> `geometry.pixel_to_patient` = X;
  - X into series i: `lift.token_coords(ss_i, X, 24)` -> (s, ty, tx); r_i = rint(ty), c_i = rint(tx) inside 0..23 and a
    k6 centre slice d_i[t_i] with |s - d_i[t_i]| <= 0.5 (within half a slice gap of that triplet's centre plane).
  => a pair is two patch tokens whose centres lie within ~half a patch (2.7 mm) in-plane and half a slice gap
     through-plane of series i. Control inside the dump: the same mapping at X + 18 mm along the canonical (U+V+W)/sqrt3.
Kinds: sag_cor, sag_ax, cor_ax, same_plane (different series of one plane).

Output per fold, `cache/xview_tokenpair_{base}/fold{k}/`:
  uids.txt   held-out studies (2D-cache order)
  stats.npz  n_pairs [n], cos_sum [n], kind_n [n, 4], kind_cos_sum [n, 4], prod_unit_sum [n, 768] (sum of
             elementwise products of L2-normalised tokens), prod_raw_sum [n, 768], shift_n [n], shift_cos_sum [n]
  meta.json  checkpoint, eval-path check, pair counts, timing
Sums, not means, so the CPU gate decides the normalisation (`scripts/xview_gate0_tokenpair.py`).

Usage (GPU lane):
  uv run python scripts/xview_tokenpair_dump.py --base wmil --folds 0,1,2,3,4
  uv run python scripts/xview_tokenpair_dump.py --base cls  --folds 0,1,2,3,4
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import xview_common as X  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES, TOKEN_GRID, study_frame, token_coords  # noqa: E402
from lift3d.window_coords import patch_to_pixel  # noqa: E402

RUNS = {"wmil": Path("models/wmil-mlp-cv5"), "cls": Path("models/v2-dinobase-frozen6")}
KINDS = ("sag_cor", "sag_ax", "cor_ax", "same_plane")
_PLANE = {"Sagittal": "sag", "Coronal": "cor", "Axial": "ax"}


def pair_kind(pa: str, pb: str) -> int:
    if pa == pb:
        return KINDS.index("same_plane")
    a, b = sorted((_PLANE[pa], _PLANE[pb]), key=["sag", "cor", "ax"].index)
    return KINDS.index(f"{a}_{b}")


def patch_centres(man, ss, d: np.ndarray) -> np.ndarray:
    """[6, 24, 24, 3] patient mm of every k6 patch centre of one series."""
    r, c = np.meshgrid(np.arange(TOKEN_GRID), np.arange(TOKEN_GRID), indexing="ij")
    row, col = patch_to_pixel(ss, r, c)
    return np.stack([ss.geom.pixel_to_patient(int(dt), row, col) for dt in d])


def map_into(ss_i, d_i: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q [m, 3] -> (valid [m] bool, flat token index into series i's (6*576) tokens [m])."""
    q = token_coords(ss_i, Q, TOKEN_GRID)
    r, c = np.rint(q[:, 1]).astype(int), np.rint(q[:, 2]).astype(int)
    dist = np.abs(q[:, :1] - d_i[None, :].astype(float))
    t = dist.argmin(1)
    ok = (dist.min(1) <= 0.5) & (r >= 0) & (r < TOKEN_GRID) & (c >= 0) & (c < TOKEN_GRID)
    return ok, t * TOKEN_GRID * TOKEN_GRID + np.clip(r, 0, TOKEN_GRID - 1) * TOKEN_GRID + np.clip(c, 0, TOKEN_GRID - 1)


def study_pairs(man, uid: str, tokens: dict, ND_row: np.ndarray, dev) -> dict:
    """tokens[slot] (6*576, 768) float32 on dev -> summed pair statistics of one study."""
    st = {"n_pairs": 0, "cos_sum": 0.0, "kind_n": np.zeros(4), "kind_cos_sum": np.zeros(4),
          "prod_unit_sum": torch.zeros(768, dtype=torch.float64, device=dev),
          "prod_raw_sum": torch.zeros(768, dtype=torch.float64, device=dev), "shift_n": 0, "shift_cos_sum": 0.0}
    try:
        series, frame, _ = study_frame(man, uid)
    except ValueError:
        return st
    slots = [s for s in SLOT_NAMES if s in series and s in tokens]
    shift = X.SHIFT_MM * frame.axes.sum(0) / np.sqrt(3.0)
    d, P = {}, {}
    for s in slots:
        ss = series[s]
        nd = int(ND_row[SLOT_NAMES.index(s)])
        d[s] = X.k6_triplets_dicom(man.band_idx[int(ss.series_idx)], ss.side, ss.plane, nd, ss.n_slices)[:, 1]
        P[s] = patch_centres(man, ss, d[s]).reshape(-1, 3)
    for si, sj in itertools.combinations(slots, 2):
        k = pair_kind(series[si].plane, series[sj].plane)
        for Q, is_shift in ((P[sj], False), (P[sj] + shift, True)):
            ok, ti = map_into(series[si], d[si], Q)
            if not ok.any():
                continue
            src = torch.from_numpy(np.flatnonzero(ok)).to(dev)
            dst = torch.from_numpy(ti[ok]).to(dev)
            xj, xi = tokens[sj][src].double(), tokens[si][dst].double()
            uj, ui = torch.nn.functional.normalize(xj, dim=1), torch.nn.functional.normalize(xi, dim=1)
            cos = (uj * ui).sum(1)
            if is_shift:
                st["shift_n"] += int(len(cos))
                st["shift_cos_sum"] += float(cos.sum())
                continue
            st["n_pairs"] += int(len(cos))
            st["cos_sum"] += float(cos.sum())
            st["kind_n"][k] += len(cos)
            st["kind_cos_sum"][k] += float(cos.sum())
            st["prod_unit_sum"] += (uj * ui).sum(0)
            st["prod_raw_sum"] += (xj * xi).sum(0)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=sorted(RUNS), required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", type=Path, default=None, help="default cache/xview_tokenpair_{base}")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit-studies", type=int, default=0)
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    a = ap.parse_args()

    from dualstage import cache_memmap, infer_v2
    from dualstage.v2data import load_triplets, normalise_meta

    run = PROJECT / RUNS[a.base]
    fs = json.loads((run / "scores_folds.json").read_text())
    v = fs.get("variant") or {}
    wmil = bool(v.get("window_mil"))
    if wmil != (a.base == "wmil"):
        raise SystemExit(f"{run}: window_mil={wmil} does not match --base {a.base}")
    if v.get("window_depth") or v.get("window_zsmooth") or v.get("backbone2"):
        raise SystemExit(f"{run}: unexpected architecture flags {v}")
    cfg = {"backbone": v["backbone"], "img": 336, "meta": bool(v["meta"]), "window_mil": wmil}
    if wmil:
        cfg.update(window_head=v["window_head"], window_topk=int(v["window_topk"]))
    uids2d, C2d, M2d = cache_memmap.load(str(X.CACHE2D))
    ND = np.load(X.CACHE2D / "n_distinct.npy")
    META = normalise_meta(np.load(X.CACHE2D / "slot_meta.npy"), M2d)
    man = M.load(X.MANIFEST)
    fold_of = dict(pd.read_csv(X.FOLDS)[["StudyInstanceUID", "fold"]].itertuples(index=False))
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    out_root = PROJECT / (a.out or Path(f"cache/xview_tokenpair_{a.base}"))

    for f in [int(x) for x in a.folds.split(",")]:
        fdir = out_root / f"fold{f}"
        if (fdir / "meta.json").is_file() and not a.limit_studies:
            X.log(f"fold {f}: complete - skipped")
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        va = np.array([i for i, u in enumerate(uids2d) if int(fold_of[u]) == f])
        if a.limit_studies:
            va = va[:a.limit_studies]
        X.wait_for_headroom(a.gpu_limit_mib)
        model = infer_v2.build_member(run / f"fold{f}" / "best.pt", cfg, dev)
        prefix = int(model.encoder.num_prefix_tokens)
        cap: list = []
        hook = model.encoder.norm.register_forward_hook(lambda m, i, o: cap.append(o.detach()))
        n = len(va)
        acc = {"n_pairs": np.zeros(n), "cos_sum": np.zeros(n), "kind_n": np.zeros((n, 4)), "kind_cos_sum": np.zeros((n, 4)),
               "prod_unit_sum": np.zeros((n, 768)), "prod_raw_sum": np.zeros((n, 768)), "shift_n": np.zeros(n),
               "shift_cos_sum": np.zeros(n)}
        probs = np.zeros((n, 12))
        t0 = time.time()
        with torch.no_grad():
            for b0 in range(0, n, a.batch):
                sel = va[b0:b0 + a.batch]
                imgs = torch.from_numpy(load_triplets(C2d, ND, sel, 6, False, rng)).to(dev)
                present = torch.from_numpy(M2d[sel]).to(dev).bool()
                meta = torch.from_numpy(META[sel]).to(dev)
                cap.clear()
                with torch.autocast("cuda", enabled=False):
                    z = model(imgs, present, meta)
                if len(cap) != 1:
                    raise RuntimeError(f"encoder.norm fired {len(cap)} times in one forward; expected 1")
                probs[b0:b0 + len(sel)] = torch.sigmoid(z.float()).cpu().numpy()
                idx = present.nonzero(as_tuple=False).cpu().numpy()
                tok = cap[0]
                if tok.shape[1] != prefix + TOKEN_GRID * TOKEN_GRID:
                    raise RuntimeError(f"token sequence {tuple(tok.shape)} vs prefix {prefix} + 576")
                tok = tok[:, prefix:].float().reshape(len(idx), 6 * TOKEN_GRID * TOKEN_GRID, -1)
                for bi in range(len(sel)):
                    rows = np.flatnonzero(idx[:, 0] == bi)
                    toks = {SLOT_NAMES[idx[r, 1]]: tok[r] for r in rows}
                    st = study_pairs(man, uids2d[sel[bi]], toks, ND[sel[bi]], dev)
                    for key in acc:
                        val = st[key]
                        acc[key][b0 + bi] = val.cpu().numpy() if torch.is_tensor(val) else val
                if (b0 // a.batch) % 50 == 0:
                    X.log(f"  fold {f}: {b0 + len(sel)}/{n} studies, {time.time() - t0:.0f} s")
        hook.remove()
        (fdir / "uids.txt").write_text("\n".join(uids2d[i] for i in va))
        np.savez(fdir / "stats.npz", **{k: v_.astype(np.float64) for k, v_ in acc.items()})
        rec = pd.read_csv(run / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
        dp = np.abs(probs - rec.loc[[uids2d[i] for i in va], X.PRED].to_numpy())
        check = {"n_studies": n, "vs_recorded_max_abs": float(dp.max()), "vs_recorded_mean_abs": float(dp.mean())}
        (fdir / "meta.json").write_text(json.dumps(
            {"fold": f, "base": a.base, "checkpoint": str((run / f"fold{f}" / "best.pt").relative_to(PROJECT)), "cfg": cfg,
             "tokens": "encoder.norm output, prefix removed (final block, what the heads read)", "k_eval": 6,
             "shift_mm": X.SHIFT_MM, "eval_path_check": check, "kinds": KINDS,
             "pairs_median": float(np.median(acc["n_pairs"])), "studies_without_pairs": int((acc["n_pairs"] == 0).sum()),
             "seconds": round(time.time() - t0), "limit_studies": a.limit_studies,
             "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        X.log(f"fold {f}: median pairs/study {np.median(acc['n_pairs']):.0f}, no pairs {int((acc['n_pairs'] == 0).sum())}, "
              f"vs recorded max |dp| {check['vs_recorded_max_abs']:.2e}")
        if check["vs_recorded_max_abs"] > 1e-4:
            raise SystemExit(f"fold {f}: EVAL-PATH MISMATCH ({check['vs_recorded_max_abs']:.3g})")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
