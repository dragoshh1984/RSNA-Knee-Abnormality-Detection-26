"""Build the hirola cache: fastMRI single-coil knee volumes + fastMRI+ boxes, preprocessed exactly
like a competition coronal series. Spec: NEXT_STEPS_hirola.md.

Per volume (one fastMRI .h5 = one coronal PD or PD-FS series):
  reconstruction_esc (S, 320, 320) float -> flip up/down (the orientation fastMRI+ boxes were drawn
  in) -> centre crop to CROP_MM using the header's recon FOV -> 1st-99th percentile over the volume
  -> bilinear resize to --img -> uint8. Identical to `rsna_baseline.data.dicom_read.read_slot` from
  the crop onward, so the encoder sees the same intensity/extent convention it is fine-tuned on.
  No laterality mirroring: fastMRI has no side, which is why hirola merges medial/lateral targets.

Outputs (in --out):
  vol.npy     uint8 (total_slices, img, img), opened as a memmap
  cover.npy   float16 (total_slices, grid, grid, G)  patch coverage per group
  ignore.npy  bool    (total_slices, grid, grid, G)
  index.json  per volume: file, start, n, acquisition, slot, split, meta_raw, n_boxes

Split: val = md5(file) % 10 == 0 (~10% of volumes, by volume, never by slice).

Usage:
  uv run python scripts/hirola_build_cache.py \
      --h5 /path/to/knee_singlecoil_train /path/to/knee_singlecoil_val --out cache/hirola_fastmri_336
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dualstage.hirola import ACQ_SLOT, N_GROUP, PATCH, rasterise
from rsna_baseline.config import CROP_MM

PROJECT = Path(__file__).resolve().parent.parent
ANN = PROJECT / "cache" / "external" / "fastmri_plus"
DEFAULT_FOV_MM = 140.0       # fastMRI knee recon FOV; used only if the header lacks it


def header_fields(h5: h5py.File) -> dict:
    """recon FOV / matrix, TR, TE from the ISMRMRD XML header. Missing fields come back None."""
    out = {"fov_mm": None, "matrix": None, "tr": None, "te": None}
    if "ismrmrd_header" not in h5:
        return out
    root = ET.fromstring(h5["ismrmrd_header"][()])
    for el in root.iter():                                   # drop the XML namespace from every tag
        el.tag = el.tag.split("}", 1)[-1]

    def num(path: str) -> float | None:
        el = root.find(path)
        try:
            return float(el.text) if el is not None and el.text else None
        except ValueError:
            return None

    out["fov_mm"] = num("./encoding/reconSpace/fieldOfView_mm/x")
    out["matrix"] = num("./encoding/reconSpace/matrixSize/x")
    out["tr"] = num("./sequenceParameters/TR")
    out["te"] = num("./sequenceParameters/TE")
    return out


def preprocess(vol: np.ndarray, px_mm: float, img: int) -> tuple[np.ndarray, int, int, float]:
    """(S, H, W) float, already flipped -> (S, img, img) uint8, plus the crop offset and scale
    needed to map box coordinates into output pixels."""
    s, h, w = vol.shape
    want = int(round(CROP_MM / px_mm))
    y0 = x0 = 0
    if 16 < want < min(h, w):
        cy, cx, half = h // 2, w // 2, want // 2
        y0, x0 = max(0, cy - half), max(0, cx - half)
        vol = vol[:, y0:cy + half, x0:cx + half]
    lo, hi = np.percentile(vol, [1, 99])
    vol = np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    t = F.interpolate(torch.from_numpy(vol)[None], size=(img, img), mode="bilinear", align_corners=False)[0]
    scale = img / vol.shape[-1]
    return (t * 255).round().clamp(0, 255).to(torch.uint8).numpy(), y0, x0, scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", type=Path, nargs="+", required=True, help="dirs holding fastMRI single-coil knee .h5")
    ap.add_argument("--out", type=Path, default=PROJECT / "cache" / "hirola_fastmri_336")
    ap.add_argument("--img", type=int, default=336)
    ap.add_argument("--limit", type=int, default=0, help="first N volumes only (smoke)")
    args = ap.parse_args()

    if args.img % PATCH:
        raise SystemExit(f"--img {args.img} is not a multiple of the patch size {PATCH}")
    grid = args.img // PATCH
    boxes = pd.read_csv(ANN / "knee.csv")
    boxes = boxes[boxes.study_level.astype(str).str.lower() != "yes"]       # 13 volume-level rows, no box
    files = pd.read_csv(ANN / "knee_file_list.csv", header=None)[0].astype(str).tolist()
    by_file = {f: g for f, g in boxes.groupby("file")}

    found = {p.stem: p for d in args.h5 for p in Path(d).glob("*.h5")}
    todo = [f for f in files if f in found]
    missing = len(files) - len(todo)
    print(f"{len(files)} annotated volumes listed, {len(todo)} found on disk, {missing} missing")
    if not todo:
        raise SystemExit("no annotated fastMRI .h5 found under --h5")
    if args.limit:
        todo = todo[:args.limit]

    # pass 1: slice counts, so the memmap is allocated once
    counts = {}
    for f in todo:
        with h5py.File(found[f], "r") as h:
            counts[f] = int(h["reconstruction_esc"].shape[0])
    total = sum(counts.values())
    args.out.mkdir(parents=True, exist_ok=True)
    vol_mm = np.lib.format.open_memmap(args.out / "vol.npy", mode="w+", dtype=np.uint8,
                                       shape=(total, args.img, args.img))
    cover = np.zeros((total, grid, grid, N_GROUP), np.float16)
    ignore = np.zeros((total, grid, grid, N_GROUP), bool)
    index, start, n_fallback_fov = [], 0, 0

    for vi, f in enumerate(todo):
        with h5py.File(found[f], "r") as h:
            raw = h["reconstruction_esc"][()].astype(np.float32)               # (S, 320, 320)
            acq = str(h.attrs.get("acquisition", ""))
            hdr = header_fields(h)
        if acq not in ACQ_SLOT:
            raise SystemExit(f"{f}: unexpected acquisition {acq!r}; expected one of {sorted(ACQ_SLOT)}")
        raw = raw[:, ::-1, :].copy()                                            # the fastMRI+ orientation
        fov, mat = hdr["fov_mm"], hdr["matrix"]
        if fov and mat:
            px = fov / mat
        else:
            px, n_fallback_fov = DEFAULT_FOV_MM / raw.shape[-1], n_fallback_fov + 1
        u8, y0, x0, scale = preprocess(raw, px, args.img)
        s = u8.shape[0]
        vol_mm[start:start + s] = u8
        g = by_file.get(f)
        n_boxes = 0
        if g is not None:
            for sl, rows in g.groupby("slice"):
                sl = int(sl)
                if not 0 <= sl < s:
                    raise SystemExit(f"{f}: box on slice {sl} outside a {s}-slice volume")
                bx = [((r.x - x0) * scale, (r.y - y0) * scale, r.width * scale, r.height * scale, r.label)
                      for r in rows.itertuples()]
                cv, ig = rasterise(bx, args.img, grid)
                cover[start + sl] = cv.numpy().astype(np.float16)
                ignore[start + sl] = ig.numpy()
                n_boxes += len(bx)
        split = "val" if int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % 10 == 0 else "train"
        index.append({"file": f, "start": start, "n": s, "acquisition": acq, "slot": ACQ_SLOT[acq],
                      "split": split, "n_boxes": n_boxes, "px_mm": px,
                      # competition slot_meta column order: TR, TE, px_spacing, slice_thickness, n_slices
                      "meta_raw": [hdr["tr"] or 0.0, hdr["te"] or 0.0, px, 0.0, float(s)]})
        start += s
        if vi % 50 == 0:
            print(f"  {vi + 1}/{len(todo)} {f} {acq} slices={s} boxes={n_boxes} px={px:.4f}")

    vol_mm.flush()
    np.save(args.out / "cover.npy", cover)
    np.save(args.out / "ignore.npy", ignore)
    (args.out / "index.json").write_text(json.dumps({"img": args.img, "grid": grid, "volumes": index}, indent=1))
    n_val = sum(v["split"] == "val" for v in index)
    print(f"done: {len(index)} volumes ({n_val} val), {total} slices, "
          f"{n_fallback_fov} used the default FOV; pos-patch rate per group "
          f"{np.round((cover >= 0.5).mean((0, 1, 2)), 5).tolist()}")


if __name__ == "__main__":
    main()
