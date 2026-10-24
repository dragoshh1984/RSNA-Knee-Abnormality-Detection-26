"""Stage B of NEXT_STEPS_spirit_faithful.md: build `cache/spirit_crops_v1` (per-compartment fixed-mm crops).

Study axis = `cache/dualstage_24sl_336px/meta.json` "uids" order (so fold arrays index identically). Slot choice,
laterality and per-series geometry come from `cache/lift3d_manifest` (the corpus pass indri's geometry was built
from); `--geometry headers` re-derives geometry from the DICOM headers instead (the Kaggle path), and `--parity N`
compares the two on N studies. Pixels are decoded from raw DICOM by `spirit.crops`.

Layout (N studies, C=6 compartments, J=3 series slots, S=12, R=224):
  crops.dat  uint8 memmap [N, C, J, S, R, R]     mask.npy bool [N, C, J, S]       done.npy bool [N]
  centre_mm.npy float32 [N, C, J, S, 3]          inplane.npy float32 [N, C, J, 3, 3]
  valid_frac.npy float16 [N, C, J, S]            uids.txt   info.jsonl (per-study build info)   meta.json

Usage:
  CUDA_VISIBLE_DEVICES= RSNA_KNEE_MAX_THREADS=1 nice -n 10 ionice -c2 -n7 uv run python scripts/build_spirit_crops.py \
      --out cache/spirit_crops_v1 --workers 14
  ... --out cache/spirit_crops_smoke --studies <uid> <uid> ...     (subset: the study axis is the given list)
  ... --parity 10 --out /tmp/x                                       (header-only vs manifest geometry, no cache)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from spirit import crops as SC  # noqa: E402

ANCHOR_FILES = [PROJECT / p for p in ("models/indri/fold0/anchors.json", "models/indri-f1/fold1/anchors.json",
                                      "models/indri-f2/fold2/anchors.json", "models/indri-f3/fold3/anchors.json",
                                      "models/indri-f4/fold4/anchors.json")]
_MAN: M.Manifest | None = None
_ROWS: dict[str, list[int]] = {}
_CFG: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _study_inputs(study: str) -> tuple[dict, str | None]:
    """Manifest slot-series (geom_ok, slot set) of one study -> ({slot: SeriesGeometry}, side)."""
    geoms, sides = {}, set()
    for i in _ROWS.get(study, []):
        r = _MAN.series.iloc[i]
        if not r.slot or str(r.geom_ok) != "True":
            continue
        geoms[r.slot] = _MAN.geometry(i)
        sides.add(r.side if r.side in ("L", "R") else None)
    if len(sides) > 1:
        raise ValueError(f"{study}: slot-series disagree on side {sides}")
    return geoms, (sides.pop() if sides else None)


def _work(task: tuple[int, str]) -> tuple[int, str, dict]:
    idx, study = task
    t0 = time.time()
    geoms, side = _study_inputs(study)
    kw = _CFG.get("kw", {})                            # empty for the v1 defaults (byte-identical call)
    if _CFG["geometry"] == "headers":
        res = SC.build_study_crops({k: g.series_dir for k, g in geoms.items()}, side, _CFG["centres"], **kw)
    else:
        res = SC.crops_from_geometries(geoms, side, _CFG["centres"], **kw)
    res["info"]["seconds"] = round(time.time() - t0, 2)
    return idx, study, res


def _save_small(out: Path, arrs: dict) -> None:
    for k, a in arrs.items():
        tmp = out / f"{k}.tmp.npy"
        np.save(tmp, a)
        os.replace(tmp, out / f"{k}.npy")


def parity(studies: list[str], centres: dict) -> dict:
    """Header-only geometry vs manifest geometry on the same studies: crops, masks, centres."""
    worst = {"max_abs_pixel": 0, "n_pixels_differ": 0, "max_centre_mm": 0.0, "max_inplane": 0.0,
             "mask_mismatch": 0, "studies": len(studies)}
    for st in studies:
        geoms, side = _study_inputs(st)
        a = SC.crops_from_geometries(geoms, side, centres)
        b = SC.build_study_crops({k: g.series_dir for k, g in geoms.items()}, side, centres)
        worst["mask_mismatch"] += int((a["mask"] != b["mask"]).sum())
        m = a["mask"] & b["mask"]
        d = np.abs(a["crops"].astype(int) - b["crops"].astype(int))[m]
        worst["max_abs_pixel"] = max(worst["max_abs_pixel"], int(d.max()) if d.size else 0)
        worst["n_pixels_differ"] += int((d > 0).sum())
        worst["max_centre_mm"] = max(worst["max_centre_mm"],
                                     float(np.abs(a["centre_mm"] - b["centre_mm"])[m].max()) if m.any() else 0.0)
        worst["max_inplane"] = max(worst["max_inplane"], float(np.abs(a["inplane"] - b["inplane"]).max()))
        log(f"  parity {st[-12:]} side={side} slots={sorted(geoms)} running={worst}")
    return worst


def main() -> None:
    global _MAN, _ROWS, _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "spirit_crops_v1")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--order-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--studies", nargs="*", default=None, help="subset (smoke); default = all studies")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--geometry", choices=("manifest", "headers"), default="manifest")
    ap.add_argument("--flush-every", type=int, default=100)
    ap.add_argument("--parity", type=int, default=0, help="run the header-vs-manifest parity on N studies and exit")
    ap.add_argument("--localise", choices=("none", "jointline"), default="none",
                    help="jointline: shift every compartment centre along W to this study's detected joint line "
                         "(spirit.crops.joint_line_w; Diagnosis 2026-10-13); none = v1")
    ap.add_argument("--crop-mm", type=float, default=SC.CROP_MM, help="crop window side in mm (v1: 64)")
    args = ap.parse_args()

    from lift3d import lift as L                       # torch import, builder only: the frame constants must agree
    assert SC.SLOT_PRIORITY == L.SLOT_PRIORITY and SC.MAX_SLOT_OFFSET_MM == L.MAX_SLOT_OFFSET_MM

    centres, per_finding = SC.compartment_centres(ANCHOR_FILES)
    _MAN = M.load(args.manifest)
    for i, st in enumerate(_MAN.series["study"]):
        _ROWS.setdefault(st, []).append(i)
    all_uids = json.loads((args.order_cache / "meta.json").read_text())["uids"]
    kw = {}
    if args.localise != "none":
        kw["localise"] = args.localise
    if args.crop_mm != SC.CROP_MM:
        kw["crop_mm"] = float(args.crop_mm)
    _CFG = {"geometry": args.geometry, "centres": centres, "kw": kw}

    if args.parity:
        rng = np.random.default_rng(0)
        sides = {st: _study_inputs(st)[1] for st in all_uids[:400]}
        pick = [s for s in all_uids[:400] if sides[s] == "R"][: args.parity // 2]
        pick += [s for s in all_uids[:400] if sides[s] == "L"][: args.parity - len(pick)]
        rng.shuffle(pick)
        res = parity(pick, centres)
        log(f"PARITY {json.dumps(res)}")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "parity.json").write_text(json.dumps({"studies": pick, **res}, indent=1))
        return

    if not args.studies:                               # the long full build is a monitored job
        from monitor import register
        register(f"build_spirit_crops:{args.out.name}", os.getpid(), " ".join(sys.argv))
    uids = list(args.studies) if args.studies else list(all_uids)
    missing = [u for u in uids if u not in _ROWS]
    if missing:
        raise SystemExit(f"{len(missing)} studies not in the manifest, e.g. {missing[:2]}")
    N, C, J, S, R = len(uids), len(SC.COMPARTMENTS), SC.J_MAX, SC.S_MAX, SC.R_PX
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    shape = (N, C, J, S, R, R)
    resume = (out / "done.npy").is_file()
    if resume:
        if (out / "uids.txt").read_text().split("\n") != uids:
            raise SystemExit(f"{out}: existing uids.txt differs from the requested study list")
        crops = np.memmap(out / "crops.dat", dtype=np.uint8, mode="r+", shape=shape)
        small = {k: np.load(out / f"{k}.npy") for k in ("mask", "centre_mm", "inplane", "valid_frac", "done")}
        if args.localise != "none":
            small["jl"] = np.load(out / "jl.npy")
    else:
        (out / "uids.txt").write_text("\n".join(uids))
        crops = np.memmap(out / "crops.dat", dtype=np.uint8, mode="w+", shape=shape)
        small = {"mask": np.zeros((N, C, J, S), bool), "centre_mm": np.zeros((N, C, J, S, 3), np.float32),
                 "inplane": np.zeros((N, C, J, 3, 3), np.float32), "valid_frac": np.zeros((N, C, J, S), np.float16),
                 "done": np.zeros(N, bool)}
        if args.localise != "none":                    # [w, shift_w, source code, contrast] per study
            small["jl"] = np.full((N, 4), np.nan, np.float32)
        (out / "info.jsonl").write_text("")
    todo = [(i, u) for i, u in enumerate(uids) if not small["done"][i]]
    log(f"{out}: {N} studies, {N - len(todo)} done, {len(todo)} to build, geometry={args.geometry}, "
        f"workers={args.workers}, shape={shape} ({np.prod(shape) / 1e9:.1f} GB dense, sparse file)")

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_studies": N, "shape": list(shape),
        "compartments": list(SC.COMP_NAMES),
        "series_per_compartment": {c: list(s) for c, _, s in SC.COMPARTMENTS},
        "anchors_per_compartment": {c: list(a) for c, a, _ in SC.COMPARTMENTS},
        "centres_knee_mm": centres, "anchor_mm_5fold_mean": per_finding,
        "anchor_source": [str(p.relative_to(PROJECT)) for p in ANCHOR_FILES] + ["mean of anchor_mm over the 5 files"],
        "S": S, "R": R, "crop_mm": float(args.crop_mm), "px_mm": float(args.crop_mm) / R, "slab_mm": SC.SLAB_MM,
        "mirrored_compartments": list(SC.MIRRORED),
        "slice_selection": "slices with |(ipp - centre).normal| <= slab_mm; > S kept evenly spaced (np.round(linspace))",
        "intensity": f"rescale slope/intercept; per-series {SC.INTENSITY_PCT} percentile window over the central "
                     f"{SC.CROP_MM_WINDOW} mm of the decoded slices; clip, *255, round; out-of-FOV = 0",
        "frame": "lift3d.lift.study_frame conventions; knee mm left-canonical (right knees U negated)",
        "pixel_axes": "sag: col +V row -W; cor: col +U row -W; ax: col +U row +V (compartment frame, LAT_TF U negated)",
        "geometry_source": args.geometry, "manifest": str(args.manifest), "study_order": str(args.order_cache),
    }
    if args.localise != "none":
        meta["localise"] = {"mode": args.localise, "sources": [list(x) for x in SC.JL_SOURCES],
                            "min_contrast": SC.JL_MIN_CONTRAST, "fallback_w": SC.JL_FALLBACK_W,
                            "x_band_mm": [SC.JL_X_MM, SC.JL_X_MAX_MM], "n_slices": SC.JL_N_SLICES,
                            "source_codes": SC.JL_SRC_CODE,
                            "rule": "centre W += jl_w - mean(W of MED_TF, LAT_TF anchor centres); jl.npy = "
                                    "[w, shift_w, source code, contrast]"}

    def finish(final: bool) -> None:
        crops.flush()
        _save_small(out, small)
        lines = [json.loads(x) for x in (out / "info.jsonl").read_text().splitlines() if x]
        m = small["mask"]
        done = small["done"]
        vf = small["valid_frac"].astype(np.float32)
        meta.update({
            "n_done": int(done.sum()), "complete": bool(done.all()), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "build_seconds": round(time.time() - t_start + meta.get("prior_seconds", 0.0), 1),
            "counts": {k: int(sum(x["info"].get(k, 0) for x in lines))
                       for k in ("missing_series", "no_slices", "decode_fail", "plane_mismatch")},
            "frame_fail": int(sum(not x["info"]["frame_ok"] for x in lines)),
            "studies_with_dropped_slots": int(sum(bool(x["info"]["dropped_slots"]) for x in lines)),
            "series_present_frac": {c: float(m[done, k].any(-1).mean()) if done.any() else 0.0
                                    for k, c in enumerate(SC.COMP_NAMES)},
            "slices_per_series_mean": {c: float(m[done, k].sum(-1)[m[done, k].any(-1)].mean())
                                       if m[done, k].any() else 0.0 for k, c in enumerate(SC.COMP_NAMES)},
            "valid_frac_mean": {c: float(vf[done, k][m[done, k]].mean()) if m[done, k].any() else 0.0
                                for k, c in enumerate(SC.COMP_NAMES)},
        })
        if "jl" in small and done.any():
            jl = small["jl"][done]
            meta["localise"]["stats"] = {
                "w_median": float(np.nanmedian(jl[:, 0])), "w_sd": float(np.nanstd(jl[:, 0])),
                "shift_median": float(np.nanmedian(jl[:, 1])),
                "source_frac": {k: float((jl[:, 2] == v).mean()) for k, v in SC.JL_SRC_CODE.items() if v >= 0}}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        if final:
            log(f"meta: {json.dumps({k: meta[k] for k in ('n_done', 'complete', 'counts', 'frame_fail')})}")

    if resume and (out / "meta.json").is_file():
        meta["prior_seconds"] = json.loads((out / "meta.json").read_text()).get("build_seconds", 0.0)
    t_start = time.time()
    n_new = 0
    ctx = mp.get_context("fork")                       # workers share the loaded manifest copy-on-write
    with ctx.Pool(args.workers) as pool, (out / "info.jsonl").open("a") as finfo:
        for idx, study, res in pool.imap_unordered(_work, todo, chunksize=1):
            for c, j, s_ in zip(*np.nonzero(res["mask"])):   # only stored slices: padding stays sparse
                crops[idx, c, j, s_] = res["crops"][c, j, s_]
            for k in ("mask", "centre_mm", "inplane", "valid_frac") + (("jl",) if "jl" in small else ()):
                small[k][idx] = res[k]
            small["done"][idx] = True
            finfo.write(json.dumps({"idx": idx, "study": study, "info": res["info"]}) + "\n")
            n_new += 1
            if n_new % args.flush_every == 0:
                finfo.flush()
                finish(False)
                el = time.time() - t_start
                rate = n_new / el * 60
                log(f"  {n_new}/{len(todo)}  {rate:.1f} studies/min  ETA {(len(todo) - n_new) / rate:.0f} min")
    finish(True)
    log(f"done: {n_new} studies in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
