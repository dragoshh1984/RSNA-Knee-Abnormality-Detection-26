"""Cross-slot agreement of lifted tokens: the §10 metric (NEXT_STEPS_3d_lift.md) as a reusable, fold-aware script.

What it measures. For each study, every slot's tokens are lifted onto the 32³ canonical grid (`lift.study_frame` +
`lift.lift_study`, the exact frame and mixed-position rule the trained arms use). For every slot pair (A, B) and every
voxel both cover, the cosine between A's and B's lifted vectors is taken; the per-study statistic is the MEDIAN over
those voxels, and the per-pair number is the median over studies. Reported per pair:
  raw               cosine of the lifted vectors as they are
  centred           cosine after subtracting each slot's own mean vector (removes a per-series constant offset)
  shift_centred     control: B's volume (and mask) rolled SHIFT voxels on all three axes (default 4 = 18 mm), centred
  shift_raw         the same control on raw vectors
  other_study_raw / other_study_centred
                    control: slot A of this study vs slot B of the PREVIOUS study at the same grid voxel. Low values
                    mean agreement is not a positional shortcut ("where in the grid am I"); olinguito criterion (b).
  ceiling (A = A)   a slot vs itself rolled 1 voxel (4.5 mm) along the grid's third axis (local smoothness ceiling)
plus the share of lifted-token variance that is a per-series constant (between-series / total), per study.

Selection.
  --select reference   the §10 set: the viewer's 3 example studies + 37 random six-slot studies (random.seed(0)),
                       for acceptance: reproduces the §10 table (raw same-voxel, centred shift control, ceiling).
  --select fold        fold-aware: studies of fold K's validation (or training) split from the frozen report-hash folds,
                       with >= --min-slots present slots; --n studies sampled with --seed (all if --n 0).

Grid convention. Unlike the viewer (which un-mirrors right knees for display) this script keeps the canonical,
right-to-left-mirrored grid that the models see. Within-study numbers are identical either way; the other-study control
needs the model's convention.

Token source. `--tokens` is any cache with the S3 layout (meta.json {"shape": [N, 24, 24, C]} + tokens.f16), e.g. the
PCA-128 cache or a future addax cache. `--transform path.py:function` applies a per-slot token map before lifting:
function(tokens float32 [S, 24, 24, C], slot_name str) -> float32 [S, 24, 24, D] (olinguito's projection hook).

Usage:
  uv run python scripts/lift3d_slot_agreement.py --select reference --out outputs/lift3d/slot_agreement_reference.json
  uv run python scripts/lift3d_slot_agreement.py --select fold --fold 0 --split val --n 200 --min-slots 2 \
      --out outputs/lift3d/slot_agreement_f0val.json
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES, lift_study, study_frame  # noqa: E402

TOKENS = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
MANIFEST = PROJECT / "cache" / "lift3d_manifest"
FOLDS = PROJECT / "cache" / "folds_k5_reporthash.csv"
# the viewer's (scripts/viz_lift3d_tokens_viser.py) example studies, part of the §10 reference set
EXAMPLES = ["1.2.826.0.1.3680043.8.498.10009639203170750274174707434356622764",
            "1.2.826.0.1.3680043.8.498.10081117556977868957150377234052259018",
            "1.2.826.0.1.3680043.8.498.10170898615867673028696505248839028269"]
METRICS = ("raw", "centred", "shift_raw", "shift_centred", "other_study_raw", "other_study_centred")


def kind(a: str, b: str) -> str:
    """§10 table categories."""
    if a == b:
        return "same series, 4.5 mm apart (ceiling)"
    pa, pb = a.split("_")[0], b.split("_")[0]
    fs_a, fs_b = a.endswith("FLUID_FS"), b.endswith("FLUID_FS")
    if pa == pb:
        return "same plane, similar contrast" if not fs_a and not fs_b else "same plane, fat-sat vs not"
    if fs_a and fs_b:
        return "different plane, same sequence (fluid FS)"
    return "different plane and sequence"


def median_cos(A: np.ndarray, B: np.ndarray) -> float:
    num = (A * B).sum(1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-6
    return float(np.median(num / den))


def load_transform(spec: str | None) -> Callable[[np.ndarray, str], np.ndarray] | None:
    if not spec:
        return None
    path, fn = spec.rsplit(":", 1)
    s = importlib.util.spec_from_file_location("slot_agreement_transform", path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return getattr(mod, fn)


def select_studies(a: argparse.Namespace, man: M.Manifest) -> list[str]:
    ok = man.series[man.series["geom_ok"].astype(bool)]
    counts = ok.groupby("study")["slot"].nunique()
    if a.select == "reference":
        six = sorted(counts[counts == len(SLOT_NAMES)].index)
        random.seed(0)
        return EXAMPLES + random.sample(six, 37)
    folds = pd.read_csv(FOLDS).set_index("StudyInstanceUID")["fold"]
    cand = sorted(u for u in counts[counts >= a.min_slots].index if u in folds.index)
    if a.split == "val":
        cand = [u for u in cand if folds[u] == a.fold]
    elif a.split == "train":
        cand = [u for u in cand if folds[u] != a.fold]
    if a.n and a.n < len(cand):
        cand = random.Random(a.seed).sample(cand, a.n)
    return cand


def load_geometry_override(path: Path | None) -> dict[int, dict]:
    """addax-style resliced geometries: series_idx -> {row_dir, col_dir, positions, slice_gap}."""
    if path is None:
        return {}
    z = np.load(path)
    out = {}
    for j, si in enumerate(z["series_idx"]):
        o, n = int(z["pos_offset"][j]), int(z["n_slices"][j])
        out[int(si)] = {"row_dir": z["row_dir"][j], "col_dir": z["col_dir"][j],
                        "positions": z["positions"][o:o + n], "slice_gap": float(z["slice_gap"][j])}
    return out


def lifted(man: M.Manifest, tok: np.memmap, uid: str, transform, override: dict[int, dict] | None = None
           ) -> tuple[np.ndarray, np.ndarray, dict] | None:
    series, frame, dropped = study_frame(man, uid)          # frame from the ORIGINAL geometry
    if len(series) < 1:
        return None
    if override:
        for k, ss in list(series.items()):
            g = override.get(int(ss.series_idx))
            if g is None:
                continue
            if len(g["positions"]) != ss.n_slices:
                raise ValueError(f"override for series {ss.series_idx}: {len(g['positions'])} slices vs {ss.n_slices}")
            r, c = np.asarray(g["row_dir"], float), np.asarray(g["col_dir"], float)
            geom = dataclasses.replace(ss.geom, row_dir=r, col_dir=c, normal=np.cross(r, c),
                                       positions=np.asarray(g["positions"], float), slice_gap=g["slice_gap"])
            series[k] = dataclasses.replace(ss, geom=geom)
    vols = {}
    for k, s in series.items():
        t = np.asarray(tok[s.offset:s.offset + s.n_slices], dtype=np.float32)          # [S, 24, 24, C]
        if transform is not None:
            t = np.asarray(transform(t, k), dtype=np.float32)
        vols[k] = torch.from_numpy(t).permute(3, 0, 1, 2).contiguous()
    with torch.no_grad():
        feat, mask, _ = lift_study(series, vols, frame=frame)
    return np.moveaxis(feat.numpy(), 1, -1), mask.numpy(), {"side": frame.side, "dropped": list(dropped)}


def study_stats(F: np.ndarray, Mk: np.ndarray, prev: tuple | None, side: str | None, shift: int,
                shift_convention: str, min_voxels: int
                ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], float, tuple]:
    """Per-study §10 statistics on one lifted study (F [n_slot, n, n, n, C], Mk [n_slot, n, n, n] bool).

    -> (pair values {"A-B": {metric: value}}, ceiling values {slot: {"centred", "raw"}}, per-series offset share,
    (F, Mk, Fc) to pass as `prev` to the next study's call, for the other-study control).
    Shared by `main` and scripts/lift3d_addax_ii_reslice.py (which passes resliced-cut volumes and masks).
    """
    present = [i for i in range(len(SLOT_NAMES)) if Mk[i].any()]
    means = np.zeros((len(SLOT_NAMES), F.shape[-1]), np.float32)
    for i in present:
        means[i] = F[i][Mk[i]].mean(0)
    allc = np.concatenate([F[i][Mk[i]] for i in present])
    g = allc.mean(0)
    between = sum(Mk[i].sum() * ((means[i] - g) ** 2).sum() for i in present) / len(allc)
    offset = float(between / ((allc - g) ** 2).sum(1).mean())
    Fc = F - means[:, None, None, None, :]
    # 18 mm control direction. `viewer` (default, the §10 definition): the §10 probe rolled the viewer's
    # un-mirrored grid, i.e. for right knees the first spatial axis is flipped before the roll, which equals rolling
    # the model's grid by -shift on that axis. `model`: +shift on all axes of the model's (mirrored) grid.
    s0 = -shift if (shift_convention == "viewer" and side == "R") else shift
    shifts = (s0, shift, shift)
    pairs: dict[str, dict[str, float]] = {}
    for i, j in itertools.combinations(present, 2):
        both = Mk[i] & Mk[j]
        mb_s = np.roll(Mk[j], shifts, axis=(0, 1, 2))
        both_s = Mk[i] & mb_s
        if both.sum() < min_voxels or both_s.sum() < min_voxels:
            continue
        vals = {"raw": median_cos(F[i][both], F[j][both]),
                "centred": median_cos(Fc[i][both], Fc[j][both]),
                "shift_raw": median_cos(F[i][both_s], np.roll(F[j], shifts, axis=(0, 1, 2))[both_s]),
                "shift_centred": median_cos(Fc[i][both_s], np.roll(Fc[j], shifts, axis=(0, 1, 2))[both_s])}
        if prev is not None and prev[1][j].any():
            Fp, Mp, Fcp = prev
            both_o = Mk[i] & Mp[j]
            if both_o.sum() >= min_voxels:
                vals["other_study_raw"] = median_cos(F[i][both_o], Fp[j][both_o])
                vals["other_study_centred"] = median_cos(Fc[i][both_o], Fcp[j][both_o])
        pairs[f"{SLOT_NAMES[i]}-{SLOT_NAMES[j]}"] = vals
    ceiling: dict[str, dict[str, float]] = {}
    for i in present:
        m1 = Mk[i] & np.roll(Mk[i], 1, axis=2)
        if m1.sum() < min_voxels:
            continue
        ceiling[SLOT_NAMES[i]] = {"centred": median_cos(Fc[i][m1], np.roll(Fc[i], 1, axis=2)[m1]),
                                  "raw": median_cos(F[i][m1], np.roll(F[i], 1, axis=2)[m1])}
    return pairs, ceiling, offset, (F, Mk, Fc)


def accumulate(rows: dict[str, dict[str, list[float]]], pairs: dict[str, dict[str, float]],
               ceiling: dict[str, dict[str, float]]) -> None:
    """Append one study's `study_stats` output to the per-pair value lists."""
    for name, vals in pairs.items():
        r = rows.setdefault(name, {m: [] for m in METRICS})
        for m, v in vals.items():
            r[m].append(v)
    for name, vals in ceiling.items():
        r = rows.setdefault(name, {m: [] for m in METRICS})
        r["centred"].append(vals["centred"])
        r["raw"].append(vals["raw"])


def summarise(rows: dict[str, dict[str, list[float]]]) -> tuple[dict, dict]:
    """Per-pair median over studies, then per §10 kind min / max / mean over pairs. -> (pairs, kinds)."""
    pairs = {}
    for name, r in sorted(rows.items()):
        sa, _, sb = name.partition("-")
        pairs[name] = {"kind": kind(sa, sb or sa), "n_studies": len(r["raw"]),
                       **{m: (float(np.median(v)) if v else None) for m, v in r.items()}}
    kinds = {}
    for name, p in pairs.items():
        kinds.setdefault(p["kind"], []).append((name, p))
    kind_summary = {}
    for k, lst in kinds.items():
        summ = {"pairs": [n for n, _ in lst]}
        for m in METRICS:
            vals = [p[m] for _, p in lst if p[m] is not None]
            if vals:
                summ[m] = {"min": float(min(vals)), "max": float(max(vals)), "mean": float(np.mean(vals))}
        kind_summary[k] = summ
    return pairs, kind_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", choices=["reference", "fold"], default="reference")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split", choices=["val", "train", "all"], default="val")
    ap.add_argument("--n", type=int, default=40, help="studies to sample in fold mode (0 = all)")
    ap.add_argument("--min-slots", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=Path, default=TOKENS)
    ap.add_argument("--transform", default=None, help="optional path.py:function per-slot token map")
    ap.add_argument("--geometry-override", type=Path, default=None,
                    help="npz of resliced series geometries (addax); the canonical frame still comes from the manifest")
    ap.add_argument("--shift", type=int, default=4, help="control roll in voxels (4 = 18 mm)")
    ap.add_argument("--shift-convention", choices=["viewer", "model"], default="viewer",
                    help="viewer = the §10 definition (right knees rolled on the un-mirrored grid); model = mirrored grid")
    ap.add_argument("--min-voxels", type=int, default=300)
    ap.add_argument("--per-study", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    man = M.load(MANIFEST)
    meta = json.loads((a.tokens / "meta.json").read_text())
    tok = np.memmap(a.tokens / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
    transform = load_transform(a.transform)
    override = load_geometry_override(a.geometry_override)
    uids = select_studies(a, man)

    rows: dict[str, dict[str, list[float]]] = {}
    per_study, offsets, prev = [], [], None
    for u in uids:
        got = lifted(man, tok, u, transform, override)
        if got is None:
            continue
        F, Mk, info = got
        pair_vals, ceiling, offset, prev = study_stats(F, Mk, prev, info["side"], a.shift, a.shift_convention,
                                                       a.min_voxels)
        offsets.append(offset)
        accumulate(rows, pair_vals, ceiling)
        if a.per_study:
            per_study.append({"uid": u, **info, "pairs": pair_vals})

    pairs, kind_summary = summarise(rows)
    res = {"select": a.select, "fold": a.fold if a.select == "fold" else None, "split": a.split if a.select == "fold" else None,
           "n_studies": len(offsets), "tokens": str(a.tokens), "transform": a.transform, "shift_voxels": a.shift,
           "shift_convention": a.shift_convention,
           "per_series_offset_share": {"median": float(np.median(offsets)), "q25": float(np.percentile(offsets, 25)),
                                       "q75": float(np.percentile(offsets, 75))},
           "pairs": pairs, "kinds": kind_summary, "seconds": round(time.time() - t0, 1)}
    if a.per_study:
        res["per_study"] = per_study
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))

    print(f"studies {len(offsets)} | per-series offset {np.median(offsets):.0%} of lifted token variance "
          f"(IQR {np.percentile(offsets, 25):.0%}-{np.percentile(offsets, 75):.0%}) | {res['seconds']} s")
    print(f"{'pair':34s} {'raw':>6s} {'centred':>7s} {'shift c':>7s} {'other c':>7s}  kind")
    for name, p in pairs.items():
        f = lambda x: f"{x:.3f}" if x is not None else "  -  "  # noqa: E731
        print(f"{name:34s} {f(p['raw']):>6s} {f(p['centred']):>7s} {f(p['shift_centred']):>7s} {f(p['other_study_centred']):>7s}  {p['kind']}")
    print()
    for k, s in kind_summary.items():
        rng = lambda m: (f"{s[m]['min']:.3f}-{s[m]['max']:.3f}" if m in s else "-")  # noqa: E731
        print(f"{k:44s} raw {rng('raw'):13s} centred {rng('centred'):13s} shift-ctl {rng('shift_centred'):13s} other-study {rng('other_study_centred')}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
