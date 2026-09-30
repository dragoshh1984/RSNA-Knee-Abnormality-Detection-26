"""babirusa step 2: training-free cross-plane consensus of wmil-mlp-cv5's lifted patch probabilities -> Gate #0 features.

Input: `cache/lift3d_babirusa_logits/fold{k}/` from `scripts/lift3d_babirusa_dump.py` (fold-k model, fold-k validation
studies, every slice, per-patch 12-label logits [rows, 24, 24, 12]). Every study appears in exactly one fold's dump, so
all features are out of fold.

Per study: sigmoid -> per-slot probability volumes (12, S, 24, 24) -> `lift.study_frame` + `lift.lift_study` (the same
canonical 32³ frame, mixed-position rule and right->left mirror as the trained 3D arms) -> P [6, 12, 32, 32, 32] + mask.
Per label, study-level features (k = --topk voxels, default 16 of 32³ = the markhor readout fraction):
  cons_mean   top-k mean over voxels of the MEAN probability across the slots covering the voxel (>= 1 slot)
  cons_min    top-k mean over voxels covered by >= 2 slots of the MIN probability across those slots
              ("every plane that sees this point says yes"; 0 when no voxel has 2 slots)
  cons_std    mean cross-slot std of the probability at the cons_mean top-k voxels (disagreement where it is high)
  best_slot   max over slots of that slot's own top-k mean probability (the within-plane reference, closest to what
              the 2D model already reads)
-> 48 features per study. Written in `scripts/gate0_residual.py`'s format:
  {prefix}_uids.txt, {prefix}_present.npy (n, 6) lifted-slot presence, {prefix}_cls.npy (n, 1, 48)
plus {prefix}_features.csv with named columns for inspection.

Usage:
  uv run python scripts/lift3d_babirusa_consensus.py --out cache/embeddings/lift3d_babirusa_consensus
  uv run python scripts/gate0_residual.py --emb cache/embeddings/lift3d_babirusa_consensus --view cls
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

if __name__ == "__main__":                              # pool workers re-import this module: register once
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES, lift_study, study_frame  # noqa: E402

DUMP = PROJECT / "cache" / "lift3d_babirusa_logits"
MANIFEST = PROJECT / "cache" / "lift3d_manifest"
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
FEATS = ("cons_mean", "cons_min", "cons_std", "best_slot")

_G: dict = {}


def _init(dump_dir: str, topk: int, slice_step: int = 1, band_only: bool = False) -> None:
    torch.set_num_threads(1)
    _G["man"] = M.load(MANIFEST)
    _G["topk"] = topk
    _G["slice_step"], _G["band_only"] = slice_step, band_only
    _G["mm"], _G["rows"] = {}, {}
    for fdir in sorted(Path(dump_dir).glob("fold*")):
        if not (fdir / "meta.json").is_file():          # fold still being dumped: not usable yet
            continue
        meta = json.loads((fdir / "meta.json").read_text())
        f = int(meta["fold"])
        _G["mm"][f] = np.memmap(fdir / "logits.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
        s = pd.read_csv(fdir / "series.csv")
        _G["rows"][f] = {(r.study, r.slot): (int(r.row_offset), int(r.n_slices)) for r in s.itertuples(index=False)}


def topk_mean(x: np.ndarray, valid: np.ndarray, k: int) -> float:
    v = x[valid]
    if v.size == 0:
        return 0.0
    k = min(k, v.size)
    return float(np.partition(v, -k)[-k:].mean())


def study_features(job: tuple[str, int]) -> tuple[str, np.ndarray, np.ndarray]:
    uid, f = job
    man, k = _G["man"], _G["topk"]
    series, frame, _ = study_frame(man, uid)                                         # frame from the full geometry
    vols, n_used = {}, 0
    for slot, ss in list(series.items()):
        loc = _G["rows"][f].get((uid, slot))
        if loc is None:
            continue
        off, n = loc
        # deploy-cost study: only a subset of slices has been "run" (every s-th slice, or the production band); the
        # lift then interpolates across the gaps with a geometry cut to those slice positions
        if _G["band_only"]:
            idx = np.unique(np.asarray(man.band_idx[int(ss.series_idx)], dtype=int))
        else:
            idx = np.arange(0, n, _G["slice_step"])
        idx = idx[(idx >= 0) & (idx < n)]
        if len(idx) != n:
            pos = ss.geom.positions[idx]
            gaps = np.diff(pos @ ss.geom.normal)
            geom = dataclasses.replace(ss.geom, positions=pos, files=tuple(np.asarray(ss.geom.files)[idx]),
                                       slice_gap=float(np.median(gaps)) if len(gaps) else float(ss.geom.slice_gap))
            series[slot] = dataclasses.replace(ss, geom=geom)
        lg = np.asarray(_G["mm"][f][off + idx], dtype=np.float32)                     # [S', 24, 24, 12]
        n_used += len(idx)
        vols[slot] = torch.from_numpy(1.0 / (1.0 + np.exp(-lg))).permute(3, 0, 1, 2).contiguous()
    present = np.array([s in vols for s in SLOT_NAMES], bool)
    feats = np.zeros((len(TARGETS), len(FEATS)), np.float32)
    if not vols:
        return uid, present, feats.reshape(-1), n_used
    with torch.no_grad():
        P, mask, _ = lift_study({s: series[s] for s in vols}, vols, frame=frame)
    P, mask = P.numpy(), mask.numpy()                                                  # [6, 12, n, n, n], [6, n, n, n]
    cov = mask.sum(0)                                                                  # [n, n, n]
    m = mask[:, None].astype(np.float32)
    mean_p = (P * m).sum(0) / np.maximum(cov, 1)[None]                                 # [12, n, n, n]
    big = np.where(mask[:, None], P, np.inf)
    min_p = np.where(cov[None] >= 2, big.min(0), 0.0)                                  # [12, n, n, n]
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
        feats[j, 3] = max((topk_mean(P[s_, j], mask[s_], k) for s_ in range(len(SLOT_NAMES)) if mask[s_].any()), default=0.0)
    return uid, present, feats.reshape(-1), n_used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, default=DUMP)
    ap.add_argument("--out", type=Path, default=Path("cache/embeddings/lift3d_babirusa_consensus"))
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many studies")
    ap.add_argument("--slice-step", type=int, default=1, help="deploy-cost study: use every s-th slice only")
    ap.add_argument("--band-only", action="store_true", help="deploy-cost study: use only the 2D cache's band slices")
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    dump = PROJECT / a.dump if not a.dump.is_absolute() else a.dump
    folds_done = sorted(int(json.loads((p / "meta.json").read_text())["fold"]) for p in dump.glob("fold*")
                        if (p / "meta.json").is_file())
    if folds_done != [0, 1, 2, 3, 4] and not a.limit:
        raise SystemExit(f"dump incomplete: folds with meta.json {folds_done}")
    fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    oof = pd.read_csv(PROJECT / "models" / "wmil-mlp-cv5" / "oof.csv")
    uids = list(oof["StudyInstanceUID"])
    fold_of = dict(zip(fdf["StudyInstanceUID"], fdf["fold"]))
    jobs = [(u, int(fold_of[u])) for u in uids if int(fold_of[u]) in folds_done]
    if a.limit:
        jobs = jobs[:a.limit]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(str(dump), a.topk, a.slice_step, a.band_only)) as ex:
        for i, (u, pres, feat, n_used) in enumerate(ex.map(study_features, jobs, chunksize=8)):
            res[u] = (pres, feat, n_used)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)} studies, {time.time() - t0:.0f} s", flush=True)
    order = [u for u, _ in jobs]
    present = np.stack([res[u][0] for u in order])
    X = np.stack([res[u][1] for u in order])[:, None, :]
    out = PROJECT / a.out if not a.out.is_absolute() else a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / (out.name + "_uids.txt")).write_text("\n".join(order))
    np.save(f"{out}_present.npy", present)
    np.save(f"{out}_cls.npy", X.astype(np.float32))
    nsl = np.array([res[u][2] for u in order])
    np.save(f"{out}_nslices.npy", nsl)
    print(f"slices read per study (= wmil forward images needed): mean {nsl.mean():.1f}, median {np.median(nsl):.0f}")
    cols = [f"{t}__{f}" for t in TARGETS for f in FEATS]
    pd.DataFrame(X[:, 0], index=order, columns=cols).to_csv(f"{out}_features.csv")
    print(f"wrote {out}_{{uids.txt,present.npy,cls.npy,features.csv}}: {X.shape[0]} studies x {X.shape[2]} features "
          f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
