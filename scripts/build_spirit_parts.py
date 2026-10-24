"""Build the crop-size-extension views of the Spirit crop cache (NEXT_STEPS_spirit_faithful.md
"Crop-size extensions 2026-10-13"): per-compartment sizes (v3sz), the two-scale pyramid (v3ms) and whole-bone views
(v3bone). The v1 / v2jl builder (`build_spirit_crops.py`) and its caches are untouched.

A view (`spirit.crops.VIEWS`) is a directory with a multipart meta.json listing its parts: references to an existing
v1-layout cache (read-only, optionally a subset of its stacks) and parts built here under the view directory.
Each built part has the v1 layout with its own pixel shape plus a per-study extent array:

  <view>/<part>/crops.dat  uint8 memmap [N, C, J, S, H, W]   mask.npy [N, C, J, S]   done.npy [N]
               centre_mm.npy [N, C, J, S, 3]   inplane.npy [N, C, J, 3, 3]   valid_frac.npy [N, C, J, S]
               extent_mm.npy float32 [N, C, J, 2] (w_mm, h_mm per stack)   uids.txt   info.jsonl   meta.json

Study order, compartment centres (5-fold mean indri anchors), slot choice / laterality / geometry (lift3d manifest)
and, per study, the joint line (jl.npy) and the per-series intensity windows (info.jsonl) all come from the v2jl
cache, so every scale of a series shows the same intensities and the same localisation as the 64 mm crops.

Usage:
  CUDA_VISIBLE_DEVICES= nice -n 10 ionice -c2 -n7 uv run python scripts/build_spirit_parts.py --view v3sz --workers 14
  ... --view v3bone --parity 10     (header-only Kaggle path vs manifest geometry on 10 studies; no cache written)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import build_spirit_crops as B  # noqa: E402  (manifest helpers; its main() is not run)
from lift3d import manifest as M  # noqa: E402
from spirit import crops as SC  # noqa: E402

_CFG: dict = {}
SMALL = ("mask", "centre_mm", "inplane", "valid_frac", "extent_mm")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _study_kw(idx: int) -> dict:
    jl = _CFG["jl"][idx]
    return {"jl_w": (float(jl[0]) if np.isfinite(jl[0]) else None), "windows": _CFG["windows"].get(idx)}


def _work(task: tuple[int, str]) -> tuple[int, str, dict]:
    idx, study = task
    t0 = time.time()
    geoms, side = B._study_inputs(study)
    out = {}
    for name in _CFG["parts"]:
        out[name] = SC.crops_from_spec(geoms, side, _CFG["centres"], SC.PART_SPECS[name], **_study_kw(idx))
        out[name]["info"]["seconds"] = round(time.time() - t0, 2)
    return idx, study, out


def load_v2jl_side(ref: Path, n: int) -> tuple[np.ndarray, dict[int, dict]]:
    jl = np.load(ref / "jl.npy")
    if len(jl) != n:
        raise SystemExit(f"{ref}/jl.npy has {len(jl)} rows, expected {n}")
    win = {}
    for line in (ref / "info.jsonl").read_text().splitlines():
        if line:
            r = json.loads(line)
            win[int(r["idx"])] = {k: tuple(v) for k, v in r["info"].get("windows", {}).items()}
    return jl, win


def parity(studies: list[tuple[int, str]], parts: list[str]) -> dict:
    """Header-only geometry (`build_study_part`, the Kaggle path) vs manifest geometry, both with the same jl /
    windows; plus re-detecting the joint line from pixels vs the v2jl jl.npy value."""
    worst = {"max_abs_pixel": 0, "n_pixels_differ": 0, "max_centre_mm": 0.0, "max_inplane": 0.0,
             "max_extent": 0.0, "mask_mismatch": 0, "studies": len(studies), "jl_redetect_max_mm": 0.0,
             "jl_redetect_pixels_differ": 0}
    for idx, st in studies:
        geoms, side = B._study_inputs(st)
        kw = _study_kw(idx)
        for name in parts:
            spec = SC.PART_SPECS[name]
            a = SC.crops_from_spec(geoms, side, _CFG["centres"], spec, **kw)
            b = SC.build_study_part({k: g.series_dir for k, g in geoms.items()}, side, _CFG["centres"], spec, **kw)
            worst["mask_mismatch"] += int((a["mask"] != b["mask"]).sum())
            m = a["mask"] & b["mask"]
            d = np.abs(a["crops"].astype(int) - b["crops"].astype(int))[m]
            worst["max_abs_pixel"] = max(worst["max_abs_pixel"], int(d.max()) if d.size else 0)
            worst["n_pixels_differ"] += int((d > 0).sum())
            if m.any():
                worst["max_centre_mm"] = max(worst["max_centre_mm"], float(np.abs(a["centre_mm"] - b["centre_mm"])[m].max()))
            worst["max_inplane"] = max(worst["max_inplane"], float(np.abs(a["inplane"] - b["inplane"]).max()))
            worst["max_extent"] = max(worst["max_extent"], float(np.abs(a["extent_mm"] - b["extent_mm"]).max()))
            if any(c.localise for c in spec.comps) and kw["jl_w"] is not None:
                # deploy computes the joint line itself: header path WITHOUT the cached jl / windows
                c_ = SC.build_study_part({k: g.series_dir for k, g in geoms.items()}, side, _CFG["centres"], spec,
                                         windows=kw["windows"])
                worst["jl_redetect_max_mm"] = max(worst["jl_redetect_max_mm"], abs(float(c_["jl"][0]) - kw["jl_w"]))
                worst["jl_redetect_pixels_differ"] += int((a["crops"] != c_["crops"]).sum())
        log(f"  parity {st[-12:]} side={side} running={worst}")
    return worst


def part_meta(spec: SC.PartSpec, centres: dict, n: int) -> dict:
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_studies": n, "part": spec.name, "note": spec.note,
        "shape": [n, len(spec.comps), spec.J, spec.S, spec.H, spec.W],
        "compartments": [c.name for c in spec.comps],
        "series_per_compartment": {c.name: list(c.slots) for c in spec.comps},
        "S": spec.S, "H": spec.H, "W": spec.W, "R": spec.H if spec.H == spec.W else None,
        "crop_mm": max(max(c.box_mm) for c in spec.comps), "scale": spec.scale,
        "box_mm": {c.name: list(c.box_mm) for c in spec.comps}, "slab_mm": {c.name: c.slab_mm for c in spec.comps},
        "localise": {c.name: c.localise for c in spec.comps},
        "centre_from": {c.name: list(c.centre) for c in spec.comps},
        "spec": dataclasses.asdict(spec), "mirrored_compartments": list(SC.MIRRORED),
        "centres_knee_mm": centres, "extent": "extent_mm.npy [N, C, J, 2] = (w_mm, h_mm) of each stack",
        "pixel_axes": "sag: col +V row -W; cor: col +U row -W; ax: col +U row +V (compartment frame, LAT_TF U negated)",
        "intensity": "per-series window reused from the v2jl cache's info.jsonl (v1 rule over its slices); a series "
                     "absent there gets the v1 rule over this part's slices",
        "joint_line": "v2jl jl.npy w (re-detected when NaN)",
    }


def main() -> None:
    global _CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=sorted(SC.VIEWS))
    ap.add_argument("--out", type=Path, default=None, help="default cache/spirit_crops_<view>")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--jl-cache", type=Path, default=PROJECT / "cache" / "spirit_crops_v2jl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--flush-every", type=int, default=100)
    ap.add_argument("--parity", type=int, default=0)
    ap.add_argument("--studies", type=int, default=0, help="build only the first N studies (smoke; done=False rest)")
    args = ap.parse_args()
    out = args.out or PROJECT / "cache" / f"spirit_crops_{args.view}"

    from lift3d import lift as L
    assert SC.SLOT_PRIORITY == L.SLOT_PRIORITY and SC.MAX_SLOT_OFFSET_MM == L.MAX_SLOT_OFFSET_MM
    centres, _ = SC.compartment_centres(B.ANCHOR_FILES)
    ref_meta = json.loads((args.jl_cache / "meta.json").read_text())
    if ref_meta["centres_knee_mm"] != centres:
        raise SystemExit("compartment centres differ from the v2jl cache's")
    uids = [u for u in (args.jl_cache / "uids.txt").read_text().split("\n")]
    N = len(uids)
    B._MAN = M.load(args.manifest)
    for i, st in enumerate(B._MAN.series["study"]):
        B._ROWS.setdefault(st, []).append(i)
    jl, win = load_v2jl_side(args.jl_cache, N)
    view = SC.VIEWS[args.view]
    parts = [v for v in view if isinstance(v, str)]
    _CFG = {"centres": centres, "jl": jl, "windows": win, "parts": parts}

    if args.parity:
        man_sides = {u: B._study_inputs(u)[1] for u in uids[:400]}
        pick = [i for i in range(400) if man_sides[uids[i]] == "R"][: args.parity // 2]
        pick += [i for i in range(400) if man_sides[uids[i]] == "L"][: args.parity - len(pick)]
        res = parity([(i, uids[i]) for i in pick], parts)
        log(f"PARITY {json.dumps(res)}")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"parity_{'_'.join(parts)}.json").write_text(json.dumps({"studies": [uids[i] for i in pick], **res},
                                                                       indent=1))
        return

    if not args.studies:
        from monitor import register
        register(f"build_spirit_parts:{args.view}", os.getpid(), " ".join(sys.argv))
    out.mkdir(parents=True, exist_ok=True)
    mm, small, metas = {}, {}, {}
    resume = all((out / p / "done.npy").is_file() for p in parts)
    for p in parts:
        spec = SC.PART_SPECS[p]
        d = out / p
        d.mkdir(exist_ok=True)
        shape = (N, len(spec.comps), spec.J, spec.S, spec.H, spec.W)
        if resume:
            if (d / "uids.txt").read_text().split("\n") != uids:
                raise SystemExit(f"{d}: uids.txt differs from {args.jl_cache}")
            mm[p] = np.memmap(d / "crops.dat", dtype=np.uint8, mode="r+", shape=shape)
            small[p] = {k: np.load(d / f"{k}.npy") for k in SMALL + ("done",)}
        else:
            (d / "uids.txt").write_text("\n".join(uids))
            mm[p] = np.memmap(d / "crops.dat", dtype=np.uint8, mode="w+", shape=shape)
            C, J, S = shape[1:4]
            small[p] = {"mask": np.zeros((N, C, J, S), bool), "centre_mm": np.zeros((N, C, J, S, 3), np.float32),
                        "inplane": np.zeros((N, C, J, 3, 3), np.float32),
                        "valid_frac": np.zeros((N, C, J, S), np.float16),
                        "extent_mm": np.zeros((N, C, J, 2), np.float32), "done": np.zeros(N, bool)}
            (d / "info.jsonl").write_text("")
        metas[p] = part_meta(spec, centres, N)
        log(f"part {p}: shape {shape} ({np.prod(shape) / 1e9:.1f} GB dense, sparse file)")

    parts_meta = []
    for v in view:
        if isinstance(v, str):
            parts_meta.append({"name": v, "dir": v, "scale": SC.PART_SPECS[v].scale})
        else:
            parts_meta.append({"name": v["name"], "dir": os.path.relpath(PROJECT / "cache" / v["ref"], out),
                               "scale": int(v["scale"]), **({"keep": v["keep"]} if v.get("keep") else {})})
    top = {"format": "multipart", "view": args.view, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_studies": N, "parts": parts_meta, "study_order": str(args.jl_cache.relative_to(PROJECT))}
    (out / "uids.txt").write_text("\n".join(uids))
    t_start = time.time()
    prior = json.loads((out / "meta.json").read_text()).get("build_seconds", 0.0) if resume and \
        (out / "meta.json").is_file() else 0.0

    def finish(final: bool) -> None:
        for p in parts:
            mm[p].flush()
            B._save_small(out / p, small[p])
            s = small[p]
            done = s["done"]
            vf = s["valid_frac"].astype(np.float32)
            names = metas[p]["compartments"]
            lines = [json.loads(x) for x in (out / p / "info.jsonl").read_text().splitlines() if x]
            metas[p].update({
                "n_done": int(done.sum()), "complete": bool(done.all()),
                "counts": {k: int(sum(x["info"].get(k, 0) for x in lines))
                           for k in ("missing_series", "no_slices", "decode_fail", "plane_mismatch")},
                "frame_fail": int(sum(not x["info"]["frame_ok"] for x in lines)),
                "series_present_frac": {c: float(s["mask"][done, k].any(-1).mean()) if done.any() else 0.0
                                        for k, c in enumerate(names)},
                "slices_per_series_mean": {c: float(s["mask"][done, k].sum(-1)[s["mask"][done, k].any(-1)].mean())
                                           if s["mask"][done, k].any() else 0.0 for k, c in enumerate(names)},
                "valid_frac_mean": {c: float(vf[done, k][s["mask"][done, k]].mean()) if s["mask"][done, k].any()
                                    else 0.0 for k, c in enumerate(names)}})
            (out / p / "meta.json").write_text(json.dumps(metas[p], indent=1))
        top.update({"n_done": int(np.logical_and.reduce([small[p]["done"] for p in parts]).sum()),
                    "complete": all(bool(small[p]["done"].all()) for p in parts),
                    "build_seconds": round(prior + time.time() - t_start, 1),
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
        (out / "meta.json").write_text(json.dumps(top, indent=1))
        if final:
            log(f"meta: {json.dumps({p: {k: metas[p][k] for k in ('n_done', 'counts', 'frame_fail')} for p in parts})}")

    lim = args.studies or N
    todo = [(i, uids[i]) for i in range(lim) if not all(small[p]["done"][i] for p in parts)]
    log(f"{out}: view {args.view}, parts {parts}, {len(todo)} studies to build, workers {args.workers}")
    n_new = 0
    fh = {p: (out / p / "info.jsonl").open("a") for p in parts}
    try:
        with mp.get_context("fork").Pool(args.workers) as pool:
            for idx, study, res in pool.imap_unordered(_work, todo, chunksize=1):
                for p in parts:
                    r = res[p]
                    for c, j, s_ in zip(*np.nonzero(r["mask"])):
                        mm[p][idx, c, j, s_] = r["crops"][c, j, s_]
                    for k in SMALL:
                        small[p][k][idx] = r[k]
                    small[p]["done"][idx] = True
                    fh[p].write(json.dumps({"idx": idx, "study": study, "info": r["info"]}) + "\n")
                n_new += 1
                if n_new % args.flush_every == 0:
                    for f in fh.values():
                        f.flush()
                    finish(False)
                    rate = n_new / (time.time() - t_start) * 60
                    log(f"  {n_new}/{len(todo)}  {rate:.1f} studies/min  ETA {(len(todo) - n_new) / rate:.0f} min")
    finally:
        for f in fh.values():
            f.close()
    finish(True)
    log(f"done: {n_new} studies in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
