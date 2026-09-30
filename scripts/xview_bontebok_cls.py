"""bontebok-cls step 2 (CPU): cross-plane consensus of the CLS classifier's per-triplet logits, lifted as slabs.

The honest classifier analogue of bontebok-wmil / tenrec. A CLS triplet has no in-plane location, so each triplet is
lifted as a SLAB: its 3 DICOM slices x the 130 mm crop footprint, at the series pose, right knees mirrored exactly as the
2D branch (`lift.lift_study`: canonical frame, i-axis mirror; `k6_triplets_dicom`: band list reversed for R sagittal).
Consensus therefore lives only where slabs of different planes intersect (lines / small blocks), which is coarse.

Inputs: `cache/xview_cls_triplets/fold{k}/` (scripts/xview_cls_triplet_dump.py, GPU): fold-k v2-dinobase-frozen6 on its
held-out studies -> per-triplet logits via `triplet_logits(--triplet-logit)`:
  solo   (default) head(proj(f_t) + slot_emb + meta): this triplet alone as the series representation
  taylor first-order additive decomposition (exact reconstruction); use only if solo's recorded Jensen gap is large,
         and give that arm its own animal name
Slab lift: per slot a (13, S, 1, 1) volume over the full DICOM slice axis - 12 probability channels at the triplet's
slices (overlapping triplets averaged) + 1 coverage channel - sampled with `lift_study(grid=1)` (constant in-plane,
mask = inside the crop footprint). P = prob / coverage, mask &= coverage >= 0.5 (i.e. within half a slice gap of a slab
slice). Then the same 48 features (`xview_common.consensus_from_lift`) and the same tenrec stacker over
[cls OOF logit + 48 features + 6 flags] with C nested. Control `-shufgeom`: the same per-triplet probabilities placed
on a donor study's triplet slabs (donor's own k6 slices, crop, geometry and frame).

Reference: v2-dinobase-frozen6 OOF 0.8532 (CV 0.8534 +- 0.0102, hard 0.6695).

Usage:
  uv run python scripts/xview_bontebok_cls.py --stage all
  uv run python scripts/build_manifest.py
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
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import xview_common as X  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES, lift_study, study_frame  # noqa: E402

DUMP = PROJECT / "cache" / "xview_cls_triplets"
_G: dict = {}


def load_triplet_probs(dump: Path, mode: str) -> tuple[dict, dict]:
    """-> ({(study, slot): probs [6, 12]}, per-fold meta.json summaries)."""
    from xview_cls_triplet_dump import load_params, triplet_logits
    probs, metas = {}, {}
    for fdir in sorted(dump.glob("fold*")):
        if not (fdir / "meta.json").is_file():
            continue
        meta = json.loads((fdir / "meta.json").read_text())
        if meta.get("limit_studies"):
            raise SystemExit(f"{fdir} is a smoke dump (limit_studies={meta['limit_studies']})")
        ser = pd.read_csv(fdir / "series.csv")
        f = torch.from_numpy(np.load(fdir / "f.npy").astype(np.float64))
        a = torch.from_numpy(np.load(fdir / "attn.npy").astype(np.float64))
        mt = torch.from_numpy(np.load(fdir / "meta_term.npy").astype(np.float64))
        slot = torch.from_numpy(ser["slot_idx"].to_numpy().astype(np.int64))
        zt, _ = triplet_logits(f, a, slot, mt, load_params(fdir / "params.npz"), mode)
        p = torch.sigmoid(zt).numpy().astype(np.float32)                                   # (N, 6, 12)
        for r in ser.itertuples(index=False):
            probs[(r.study, r.slot)] = p[r.row]
        metas[int(meta["fold"])] = {"eval_path_check": meta["eval_path_check"], "reproduction": meta["reproduction"]}
    return probs, metas


def _init(probs: dict, topk: int, donors: dict) -> None:
    torch.set_num_threads(1)
    from dualstage import cache_memmap
    _G["man"] = M.load(X.MANIFEST)
    uids2d, _, M2d = cache_memmap.load(str(X.CACHE2D))
    _G["row2d"], _G["M2d"] = {u: i for i, u in enumerate(uids2d)}, M2d
    _G["ND"] = np.load(X.CACHE2D / "n_distinct.npy")
    _G["probs"], _G["topk"], _G["donors"] = probs, topk, donors


def slab_volume(uid_g: str, ss, p_t: np.ndarray) -> torch.Tensor:
    """(13, S, 1, 1): per-triplet probabilities at the geometry owner's k6 triplet slices + coverage channel."""
    nd = int(_G["ND"][_G["row2d"][uid_g], SLOT_NAMES.index(ss.slot)])
    T = X.k6_triplets_dicom(_G["man"].band_idx[int(ss.series_idx)], ss.side, ss.plane, nd, ss.n_slices)   # [6, 3]
    acc = np.zeros((ss.n_slices, 12), np.float64)
    cnt = np.zeros(ss.n_slices)
    for t in range(T.shape[0]):
        for d in np.unique(T[t]):
            acc[d] += p_t[t]
            cnt[d] += 1
    vol = np.zeros((13, ss.n_slices, 1, 1), np.float32)
    cov = cnt > 0
    vol[:12, cov, 0, 0] = (acc[cov] / cnt[cov, None]).T
    vol[12, cov, 0, 0] = 1.0
    return torch.from_numpy(vol)


def study_job(job: tuple[str, str]) -> tuple[str, np.ndarray, np.ndarray, dict]:
    uid, mode = job
    series_u, frame_u, _ = study_frame(_G["man"], uid)
    wanted = [s for s in series_u if (uid, s) in _G["probs"]]
    donor = _G["donors"].get(uid) if mode == "shuf" else None
    info = {"donor": None, "fallback_slots": 0}
    series_g, frame, uid_g = series_u, frame_u, uid
    if donor is not None:
        series_v, frame_v, _ = study_frame(_G["man"], donor)
        missing = [s for s in wanted if s not in series_v]
        if missing:
            info["fallback_slots"] = len(missing)
        else:
            series_g, frame, uid_g, info["donor"] = series_v, frame_v, donor, donor
    vols = {s: slab_volume(uid_g, series_g[s], _G["probs"][(uid, s)]) for s in wanted}
    use = {s: series_g[s] for s in wanted}
    present = np.array([s in vols for s in SLOT_NAMES], bool)
    if not vols:
        return uid, present, np.zeros(48, np.float32), info
    with torch.no_grad():
        feat, mask, _ = lift_study(use, vols, grid=1, frame=frame)
    feat, mask = feat.numpy(), mask.numpy()
    cov = feat[:, 12]
    P = feat[:, :12] / np.maximum(cov, 1e-6)[:, None]
    mask = mask & (cov >= 0.5)
    info["covered_voxels"] = int(mask.any(0).sum())
    info["multi_slot_voxels"] = int((mask.sum(0) >= 2).sum())
    return uid, present, X.consensus_from_lift(P, mask, _G["topk"]), info


def features(a: argparse.Namespace) -> None:
    t0 = time.time()
    dump = PROJECT / a.dump if not a.dump.is_absolute() else a.dump
    probs, metas = load_triplet_probs(dump, a.triplet_logit)
    if sorted(metas) != [0, 1, 2, 3, 4] and not a.limit:
        raise SystemExit(f"cls triplet dump incomplete: folds {sorted(metas)}")
    for f, m in metas.items():
        X.log(f"fold {f}: eval path max |dp| {m['eval_path_check']['vs_recorded_max_abs']:.2e}; reproduction "
              + "; ".join(f"{k} {r['logit_mean_abs']:.2e}/{r['logit_max_abs']:.2e}" for k, r in m["reproduction"].items()))
    studies = sorted({s for s, _ in probs})
    uids = [u for u in pd.read_csv(PROJECT / a.prod)["StudyInstanceUID"] if u in set(studies)]
    if a.limit:
        uids = uids[:a.limit]
    _init(probs, a.topk, {})
    present2d = {u: _G["M2d"][_G["row2d"][u]] > 0.5 for u in uids}
    donors = X.donor_map(X.study_slotsets(_G["man"], uids, present2d), a.seed)
    for mode, suffix in (("own", ""), ("shuf", "_shufgeom")):
        res = {}
        with ProcessPoolExecutor(max_workers=min(a.workers, 12), initializer=_init,
                                 initargs=(probs, a.topk, donors)) as ex:
            for i, (u, pres, feat, info) in enumerate(ex.map(study_job, [(u, mode) for u in uids], chunksize=8)):
                res[u] = (pres, feat, info)
                if (i + 1) % 500 == 0:
                    X.log(f"  [{mode}] {i + 1}/{len(uids)} studies, {time.time() - t0:.0f} s")
        prefix = PROJECT / (str(a.emb_out) + suffix)
        X.write_emb(prefix, uids, np.stack([res[u][0] for u in uids]), np.stack([res[u][1] for u in uids]),
                    X.consensus_cols())
        infos = [res[u][2] for u in uids]
        stats = {"n": len(uids), "triplet_logit": a.triplet_logit,
                 "no_donor": int(sum(i["donor"] is None for i in infos)) if mode == "shuf" else None,
                 "multi_slot_voxels_median": float(np.median([i.get("multi_slot_voxels", 0) for i in infos])),
                 "studies_without_multi_slot_voxel": int(sum(i.get("multi_slot_voxels", 0) == 0 for i in infos)),
                 "reproduction_by_fold": metas}
        Path(f"{prefix}_stats.json").write_text(json.dumps(stats, indent=1))
        X.log(f"[{mode}] wrote {prefix}_*; median voxels with >= 2 slabs {stats['multi_slot_voxels_median']:.0f}, "
              f"studies with none {stats['studies_without_multi_slot_voxel']}")


def stack(a: argparse.Namespace) -> None:
    out = {"triplet_logit": a.triplet_logit}
    refs = {"v2-dinobase-frozen6 OOF": 0.8532}
    for suffix, name in (("", a.name), ("_shufgeom", a.control_name)):
        uids, emb, present = X.load_emb(PROJECT / (str(a.emb_out) + suffix))
        if len(uids) != 4407:
            raise SystemExit(f"{name}: {len(uids)} studies with features, expected 4407")
        prod = X.load_prod(a.prod, uids)
        st = X.run_stacker(prod, emb, present, uids)
        cfg = {"campaign": "xview", "arm": name, "base": "v2-dinobase-frozen6", "design": "stacking diagnostic",
               "head": "lift3d_tenrec_stack.head, per-label logistic, C nested (inner leave-one-fold-out)",
               "prod": str(a.prod), "features": str(a.emb_out) + suffix, "topk": a.topk, "seed": a.seed,
               "triplet_logit": a.triplet_logit, "lift": "triplet slab = 3 DICOM slices x 130 mm crop footprint",
               "geometry": "donor pose (shuffled-geometry control)" if suffix else "own pose",
               "deploy": "k6 per-triplet CLS + attention already computed; head re-applied per triplet + lift on CPU",
               "labels": "report_labels_v2 (true__* of the production OOF)"}
        out[name] = X.write_run(name, prod, st, uids, cfg, refs)
    t, c = out[a.name], out[a.control_name]
    out["true_minus_control"] = {"oof_rank": t["oof_pooled_rank"] - c["oof_pooled_rank"], "cv": t["cv_overall"] - c["cv_overall"],
                                 "hard": t["hard"] - c["hard"]}
    X.OUT_XVIEW.mkdir(parents=True, exist_ok=True)
    (X.OUT_XVIEW / "bontebok_cls.json").write_text(json.dumps(out, indent=1))
    X.log(f"true - shuffled-geometry: {out['true_minus_control']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "stack", "all"], default="all")
    ap.add_argument("--dump", type=Path, default=DUMP)
    ap.add_argument("--prod", type=Path, default=Path("models/v2-dinobase-frozen6/oof.csv"))
    ap.add_argument("--triplet-logit", choices=["solo", "taylor"], default="solo")
    ap.add_argument("--emb-out", type=Path, default=Path("cache/embeddings/xview_bontebok_cls"))
    ap.add_argument("--name", default="bontebok-cls")
    ap.add_argument("--control-name", default="bontebok-cls-shufgeom")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="features smoke only")
    a = ap.parse_args()
    if a.stage in ("features", "all"):
        features(a)
    if a.stage in ("stack", "all"):
        if a.limit:
            raise SystemExit("--limit is a features smoke; the stacker needs all 4407 studies")
        stack(a)


if __name__ == "__main__":
    main()
