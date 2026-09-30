"""bontebok-wmil: tenrec's cross-plane consensus restricted to the k6 windows production already computes (CPU only).

Question: how much of tenrec's gain (every-slice consensus, OOF 0.8773; every-3rd-slice 0.8744) survives when the
consensus is read ONLY from the per-patch logits of the 6 triplets wmil-mlp-cv5 evaluates at deploy (k_eval = 6)?
If it holds, the consensus readout costs ~zero extra encoder passes.

Inputs (all out of fold by construction):
  - `cache/lift3d_babirusa_logits/fold{k}/` (scripts/lift3d_babirusa_dump.py): fold-k wmil model, fold-k val studies,
    per-patch logits [rows, 24, 24, 12] on EVERY DICOM slice, triplet (d-1, d, d+1) DICOM-adjacent.
  - k6 triplet centres: `load_triplets(jitter=False)` over the 2D cache `n_distinct` -> band list (reversed for R
    sagittal) -> DICOM index; exactly the dump's eval-path check (b) (`xview_common.k6_triplets_dicom`).
  - KNOWN CAVEAT: the dump's slice-d logits come from the DICOM-adjacent triplet (d-1, d, d+1); production's triplet is
    three 2D-cache slices, DICOM-adjacent in ~98 % of cases. Measured by the dump (40 val studies / fold): k6 rebuilt
    from the dump vs the model's k6, mean |dp| 0.0054-0.0136, max 0.33-0.58, Spearman 0.975-0.991 (folds 0-4).
    So these features approximate, not reproduce, the deploy-time windows. A deployable version must compute them from
    the model's own k6 window logits (`aux["window_logits"]`), which needs no extra passes.

Per study: the 6 centre-slice maps per slot -> sigmoid -> lifted with the series geometry CUT to those slices (the
`slice_step` / `band_only` rule of lift3d_babirusa_consensus.py: the lift interpolates across the gaps) -> the same 48
consensus features (`xview_common.consensus_from_lift`, verbatim; parity asserted against `study_features` by --parity).
Duplicate centres (small n_distinct) are averaged onto one slice.

Shuffled-geometry control (`-shufgeom`): the SAME maps placed at another study's pose - for each slot the donor's own
k6 centre slices, crop, series geometry and canonical frame (donor = random study whose usable slot set is a superset).
Stacker (both): `lift3d_tenrec_stack.head` exactly - per-label logistic over [k6 OOF logit + 48 features + 6 lifted-slot
flags], standardised on train folds, C nested by inner leave-one-fold-out CV.

Outputs: cache/embeddings/xview_bontebok_wmil{,_shufgeom}_* (gate0_residual.py format), models/bontebok-wmil/,
models/bontebok-wmil-shufgeom/ (run contract incl. train metric), outputs/xview/bontebok_wmil.json.

Usage:
  uv run python scripts/xview_bontebok_wmil.py --stage all --parity 20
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

DUMP = PROJECT / "cache" / "lift3d_babirusa_logits"
_G: dict = {}


def _init(dump_dir: str, topk: int, donors: dict) -> None:
    torch.set_num_threads(1)
    from dualstage import cache_memmap
    _G["man"] = M.load(X.MANIFEST)
    _G["topk"], _G["donors"] = topk, donors
    uids2d, _, M2d = cache_memmap.load(str(X.CACHE2D))
    _G["row2d"] = {u: i for i, u in enumerate(uids2d)}
    _G["M2d"], _G["ND"] = M2d, np.load(X.CACHE2D / "n_distinct.npy")
    _G["mm"], _G["rows"] = {}, {}
    for fdir in sorted(Path(dump_dir).glob("fold*")):
        if not (fdir / "meta.json").is_file():
            continue
        meta = json.loads((fdir / "meta.json").read_text())
        f = int(meta["fold"])
        _G["mm"][f] = np.memmap(fdir / "logits.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
        s = pd.read_csv(fdir / "series.csv")
        _G["rows"][f] = {(r.study, r.slot): (int(r.row_offset), int(r.n_slices)) for r in s.itertuples(index=False)}


def _k6_centres(uid: str, ss) -> np.ndarray:
    nd = int(_G["ND"][_G["row2d"][uid], SLOT_NAMES.index(ss.slot)])
    band = _G["man"].band_idx[int(ss.series_idx)]
    return X.k6_triplets_dicom(band, ss.side, ss.plane, nd, ss.n_slices)[:, 1]


def study_job(job: tuple[str, int, str]) -> tuple[str, np.ndarray, np.ndarray, dict]:
    """mode: 'k6' (own pose), 'shuf' (donor pose), 'all' (every slice, own pose: parity with study_features)."""
    uid, f, mode = job
    series_u, frame_u, _ = study_frame(_G["man"], uid)
    info = {"fallback_slots": 0, "n_slices_read": 0}
    donor = _G["donors"].get(uid) if mode == "shuf" else None
    series_v = frame_v = None
    wanted = [s for s in series_u if (uid, s) in _G["rows"][f]
              and (mode == "all" or _G["M2d"][_G["row2d"][uid], SLOT_NAMES.index(s)] >= 0.5)]
    if mode == "shuf" and donor is not None:
        series_v, frame_v, _ = study_frame(_G["man"], donor)
        if any(s not in series_v for s in wanted):          # donor_map guarantees a superset; never mix frames
            info["fallback_slots"] = sum(s not in series_v for s in wanted)
            series_v = frame_v = donor = None
    info["donor"] = donor
    vols, use = {}, {}
    for slot in wanted:
        ss = series_u[slot]
        loc = _G["rows"][f][(uid, slot)]
        off, n = loc
        if n != ss.n_slices:
            raise RuntimeError(f"{uid} {slot}: dump has {n} slices, manifest {ss.n_slices}")
        if mode == "all":
            lg = np.asarray(_G["mm"][f][off:off + n], dtype=np.float32)
            vols[slot] = torch.from_numpy(1.0 / (1.0 + np.exp(-lg))).permute(3, 0, 1, 2).contiguous()
            use[slot] = ss
            info["n_slices_read"] += n
            continue
        d_u = _k6_centres(uid, ss)
        maps = 1.0 / (1.0 + np.exp(-np.asarray(_G["mm"][f][off + d_u], dtype=np.float32)))   # [6, 24, 24, 12]
        info["n_slices_read"] += len(np.unique(d_u))
        ss_g, uid_g = (series_v[slot], donor) if series_v is not None else (ss, uid)
        d_g = d_u if uid_g == uid else _k6_centres(uid_g, ss_g)      # donor's own k6 centres, by triplet index
        uniq, inv = np.unique(d_g, return_inverse=True)
        vol = np.stack([maps[inv == i].mean(0) for i in range(len(uniq))])                  # [S', 24, 24, 12]
        vols[slot] = torch.from_numpy(vol).permute(3, 0, 1, 2).contiguous()
        use[slot] = X.cut_series(ss_g, uniq)
    present = np.array([s in vols for s in SLOT_NAMES], bool)
    if not vols:
        return uid, present, np.zeros(48, np.float32), info
    frame = frame_v if series_v is not None else frame_u
    with torch.no_grad():
        P, mask, _ = lift_study(use, vols, frame=frame)
    return uid, present, X.consensus_from_lift(P.numpy(), mask.numpy(), _G["topk"]), info


def features(a: argparse.Namespace) -> None:
    dump = PROJECT / a.dump if not a.dump.is_absolute() else a.dump
    folds_done = sorted(int(json.loads((p / "meta.json").read_text())["fold"]) for p in dump.glob("fold*")
                        if (p / "meta.json").is_file())
    if folds_done != [0, 1, 2, 3, 4] and not a.limit:
        raise SystemExit(f"dump incomplete: folds with meta.json {folds_done}")
    fold_of = dict(pd.read_csv(X.FOLDS)[["StudyInstanceUID", "fold"]].itertuples(index=False))
    uids = list(pd.read_csv(PROJECT / a.prod)["StudyInstanceUID"])
    jobs = [(u, int(fold_of[u])) for u in uids if int(fold_of[u]) in folds_done]
    if a.limit:
        jobs = jobs[:a.limit]
    t0 = time.time()
    _init(str(dump), a.topk, {})
    present2d = {u: _G["M2d"][_G["row2d"][u]] > 0.5 for u, _ in jobs}
    slotsets = X.study_slotsets(_G["man"], [u for u, _ in jobs], present2d)
    donors = X.donor_map(slotsets, a.seed)
    X.log(f"{len(jobs)} studies; donors found for {sum(v is not None for v in donors.values())} "
          f"({time.time() - t0:.0f} s)")
    if a.parity:
        import lift3d_babirusa_consensus as CB
        CB._init(str(dump), a.topk)
        worst = 0.0
        for u, f in jobs[:a.parity]:
            _, _, ref, _ = CB.study_features((u, f))
            _, _, mine, _ = study_job((u, f, "all"))
            worst = max(worst, float(np.abs(ref - mine).max()))
        if worst > 1e-6:
            raise SystemExit(f"PARITY FAIL: consensus_from_lift vs study_features max |d| {worst:.3g}")
        X.log(f"parity vs lift3d_babirusa_consensus.study_features on {a.parity} studies: max |d| {worst:.2e}")
    for mode, suffix in (("k6", ""), ("shuf", "_shufgeom")):
        res = {}
        with ProcessPoolExecutor(max_workers=min(a.workers, 12), initializer=_init,
                                 initargs=(str(dump), a.topk, donors)) as ex:
            for i, (u, pres, feat, info) in enumerate(ex.map(study_job, [(u, f, mode) for u, f in jobs], chunksize=8)):
                res[u] = (pres, feat, info)
                if (i + 1) % 500 == 0:
                    X.log(f"  [{mode}] {i + 1}/{len(jobs)} studies, {time.time() - t0:.0f} s")
        order = [u for u, _ in jobs]
        prefix = PROJECT / (str(a.emb_out) + suffix)
        X.write_emb(prefix, order, np.stack([res[u][0] for u in order]), np.stack([res[u][1] for u in order]),
                    X.consensus_cols())
        infos = [res[u][2] for u in order]
        stats = {"n": len(order), "slices_read_mean": float(np.mean([i["n_slices_read"] for i in infos])),
                 "no_donor": int(sum(i["donor"] is None for i in infos)) if mode == "shuf" else None,
                 "fallback_slot_studies": int(sum(i["fallback_slots"] > 0 for i in infos))}
        (Path(f"{prefix}_stats.json")).write_text(json.dumps(stats, indent=1))
        X.log(f"[{mode}] wrote {prefix}_*: {stats}")


def stack(a: argparse.Namespace) -> None:
    out = {"control_rule": "shufgeom must NOT match bontebok-wmil; the geometry is used only if true > control"}
    step3 = json.loads((PROJECT / "outputs/lift3d/tenrec_tenrec-k6-step3.json").read_text())["head"]["oof_rank"]
    every = json.loads((PROJECT / "outputs/lift3d/tenrec_tenrec.json").read_text())["head"]["oof_rank"]
    refs = {"wmil-mlp-cv5 k6 OOF": 0.8617, "tenrec step3 OOF (recorded)": step3, "tenrec every-slice OOF (recorded)": every}
    for suffix, name in (("", a.name), ("_shufgeom", a.control_name)):
        uids, emb, present = X.load_emb(PROJECT / (str(a.emb_out) + suffix))
        prod = X.load_prod(a.prod, uids)
        X.log(f"stacking {name}: {len(uids)} studies x {emb.shape[1]} features + 6 flags + logit")
        st = X.run_stacker(prod, emb, present, uids)
        cfg = {"campaign": "xview", "arm": name, "base": "wmil-mlp-cv5", "design": "stacking diagnostic",
               "head": "lift3d_tenrec_stack.head, per-label logistic, C nested (inner leave-one-fold-out)",
               "prod": str(a.prod), "features": str(a.emb_out) + suffix, "topk": a.topk, "seed": a.seed,
               "geometry": "donor pose (shuffled-geometry control)" if suffix else "own pose",
               "windows": "k6 triplet centres of the babirusa every-slice dump (approximates production k6 windows)",
               "deploy": "k6 window logits already computed; lift + 48 features + logistic on CPU",
               "labels": "report_labels_v2 (true__* of the production OOF)"}
        out[name] = X.write_run(name, prod, st, uids, cfg, refs)
    t, c = out[a.name], out[a.control_name]
    out["true_minus_control"] = {"oof_rank": t["oof_pooled_rank"] - c["oof_pooled_rank"], "cv": t["cv_overall"] - c["cv_overall"],
                                 "hard": t["hard"] - c["hard"]}
    X.OUT_XVIEW.mkdir(parents=True, exist_ok=True)
    (X.OUT_XVIEW / "bontebok_wmil.json").write_text(json.dumps(out, indent=1))
    X.log(f"true - shuffled-geometry: {out['true_minus_control']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "stack", "all"], default="all")
    ap.add_argument("--dump", type=Path, default=DUMP)
    ap.add_argument("--prod", type=Path, default=Path("models/wmil-mlp-cv5/oof.csv"))
    ap.add_argument("--emb-out", type=Path, default=Path("cache/embeddings/xview_bontebok_wmil"))
    ap.add_argument("--name", default="bontebok-wmil")
    ap.add_argument("--control-name", default="bontebok-wmil-shufgeom")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026, help="donor draw for the shuffled-geometry control")
    ap.add_argument("--parity", type=int, default=20, help="studies checked vs study_features (0 = skip)")
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N studies (stack stage refuses)")
    a = ap.parse_args()
    if a.stage in ("features", "all"):
        features(a)
    if a.stage in ("stack", "all"):
        if a.limit:
            raise SystemExit("--limit is a features smoke; the stacker needs all 4407 studies")
        stack(a)


if __name__ == "__main__":
    main()
