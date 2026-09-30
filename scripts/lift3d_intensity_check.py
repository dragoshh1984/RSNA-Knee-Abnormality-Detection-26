"""S4 acceptance: the lift's geometry, tested on raw pixels BEFORE any learning.

Runs `lift3d.lift` (the exact token path) on S2 pixels instead of DINOv2 tokens:
each slice is area-averaged 14x14 -> a 1-channel 24x24 "intensity token" map, so every
coordinate step of §3.5 (including the 14 px cell) is exercised.

Numeric (plan S4): per study, NMI between the SAG_FLUID_FS and COR_FLUID_FS lifted 32³ volumes
over voxels both cover, at the true geometry vs a wrong-study control (the COR volume of another
study, lifted in that study's own frame). Accept: true > control on >= 95 % of studies.
Diagnostics (not acceptance): the same NMI with 1 px cells (no pooling); a shift scan of the
COR grid (±4.5, ±9 mm along U, V, W) - is zero shift the NMI maximum?; a left-vs-mirrored-right
mean-volume correlation.

Mirror (plan S4): central canonical cuts (SAG from SAG_FLUID_FS, COR from COR_FLUID_FS plus a
COR cut 20 mm posterior, AX from AX_FLUID_FS) for 8 left + 8 right knees at 1 mm, one knee per
row -> PNG. Image right = +U; after mirroring, lateral (fibular head) must be on the right and
medial (MCL) on the left for all 16.

Usage:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run python scripts/lift3d_intensity_check.py --n 200
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from lift3d import lift as L  # noqa: E402
from lift3d import manifest as M  # noqa: E402

PAIR = ("SAG_FLUID_FS", "COR_FLUID_FS")


def nmi(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """Studholme NMI (H(A)+H(B))/H(A,B), same definition as the alignment viewer; 1 = independent."""
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / h.sum()
    ent = lambda q: float(-np.sum(q[q > 0] * np.log(q[q > 0])))  # noqa: E731
    return (ent(p.sum(1)) + ent(p.sum(0))) / ent(p)


class SliceStore:
    def __init__(self, path: Path):
        meta = json.loads((path / "meta.json").read_text())
        self.pix = np.memmap(path / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(meta["shape"]))
        self.done = np.load(path / "done.npy")
        self.status = np.load(path / "stats.npy")[:, 0]

    def volume(self, ss: L.SlotSeries, pool: int) -> torch.Tensor:
        """(1, S, 336/pool, 336/pool) float32 from the cached uint8 slices."""
        v = torch.from_numpy(np.asarray(self.pix[ss.offset:ss.offset + ss.n_slices], dtype=np.float32))
        if pool > 1:
            v = F.avg_pool2d(v[:, None], pool)[:, 0]
        return v[None]


def pair_nmi(fa: torch.Tensor, ma: torch.Tensor, fb: torch.Tensor, mb: torch.Tensor,
             min_vox: int) -> tuple[float, int]:
    m = (ma & mb).reshape(-1).numpy()
    if m.sum() < min_vox:
        return float("nan"), int(m.sum())
    return nmi(fa.reshape(-1).numpy()[m], fb.reshape(-1).numpy()[m]), int(m.sum())


def to_u8(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.where(m, np.clip(a, 0, 255), 0).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--slices", type=Path, default=PROJECT / "cache" / "lift3d_slices_336")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-vox", type=int, default=500)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "lift3d")
    args = ap.parse_args()
    t0 = time.time()

    man = M.load(args.manifest)
    s = man.series
    store = SliceStore(args.slices)
    ok = store.done & (store.status == 1.0) & s["geom_ok"].to_numpy()
    s_ok = s[ok]
    has = s_ok.groupby("study")["slot"].apply(set)
    eligible = sorted(st for st, slots in has.items() if set(PAIR) <= slots)
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(eligible, size=min(args.n, len(eligible)), replace=False))
    print(f"{len(eligible)} cached studies with {PAIR} -> testing {len(chosen)} "
          f"(requested {args.n})", flush=True)

    # ---- lift every chosen study once (token grid and pixel grid) ----
    lifted = {}
    for st in chosen:
        ser = L.study_series(man, st)
        frame = L.canonical_frame(ser)
        vt = {k: store.volume(ser[k], 14) for k in PAIR}
        vp = {k: store.volume(ser[k], 1) for k in PAIR}
        ft, mt, _ = L.lift_study(ser, vt, grid=L.TOKEN_GRID, frame=frame)
        fp, mp, _ = L.lift_study(ser, vp, grid=L.IMG, frame=frame)
        lifted[st] = {"ser": ser, "frame": frame, "vt": vt, "tok": (ft, mt), "pix": (fp, mp)}
    print(f"lifted {len(chosen)} studies in {time.time() - t0:.0f}s", flush=True)

    k_sag, k_cor = L.SLOT_NAMES.index(PAIR[0]), L.SLOT_NAMES.index(PAIR[1])
    order = rng.permutation(len(chosen))
    partner = {chosen[order[i]]: chosen[order[(i + 1) % len(chosen)]] for i in range(len(chosen))}
    shifts = [np.zeros(3)] + [d * e for e in np.eye(3) for d in (-9.0, -4.5, 4.5, 9.0)]
    rows = []
    for st in chosen:
        rec, prt = lifted[st], lifted[partner[st]]
        r = {"study": st, "side": rec["frame"].side, "ref_slot": rec["frame"].ref_slot,
             "partner": partner[st]}
        for key in ("tok", "pix"):
            f, m = rec[key]
            fq, mq = prt[key]
            r[f"{key}_true"], r[f"{key}_vox"] = pair_nmi(f[k_sag], m[k_sag], f[k_cor], m[k_cor], args.min_vox)
            r[f"{key}_ctrl"], _ = pair_nmi(f[k_sag], m[k_sag], fq[k_cor], mq[k_cor], args.min_vox)
        # shift scan of the COR grid, token path
        f, m = rec["tok"]
        vals = []
        for d in shifts:
            fc, mc, _ = L.lift_study(rec["ser"], {PAIR[1]: rec["vt"][PAIR[1]]}, frame=rec["frame"],
                                     shift_uvw_mm={PAIR[1]: d})
            vals.append(pair_nmi(f[k_sag], m[k_sag], fc[k_cor], mc[k_cor], args.min_vox)[0])
        vals = np.array(vals)
        best = int(np.nanargmax(vals)) if np.isfinite(vals).any() else -1
        r["shift_best_mm"] = shifts[best].tolist() if best >= 0 else None
        r["shift_zero_is_max"] = bool(best == 0)
        rows.append(r)

    def frac(key: str) -> tuple[float, int, int]:
        v = [(x[f"{key}_true"], x[f"{key}_ctrl"]) for x in rows
             if np.isfinite(x[f"{key}_true"]) and np.isfinite(x[f"{key}_ctrl"])]
        wins = sum(a > b for a, b in v)
        return (wins / max(len(v), 1), wins, len(v))

    tok_frac, tok_w, tok_n = frac("tok")
    pix_frac, pix_w, pix_n = frac("pix")
    tt = np.array([x["tok_true"] for x in rows], float)
    tc = np.array([x["tok_ctrl"] for x in rows], float)
    best_norm = [np.linalg.norm(x["shift_best_mm"]) for x in rows if x["shift_best_mm"] is not None]

    # ---- left vs mirrored-right mean COR volume (token grid) ----
    acc = {}
    for side in ("L", "R"):
        num = torch.zeros(L.GRID_N, L.GRID_N, L.GRID_N)
        den = torch.zeros_like(num)
        for st in chosen:
            if lifted[st]["frame"].side == side:
                f, m = lifted[st]["tok"]
                num += f[k_cor, 0] * m[k_cor]
                den += m[k_cor].float()
        acc[side] = (num, den)
    both = (acc["L"][1] > 0) & (acc["R"][1] > 0) & (acc["R"][1].flip(0) > 0)
    mL = (acc["L"][0] / acc["L"][1].clamp(min=1))[both].numpy()
    mR = (acc["R"][0] / acc["R"][1].clamp(min=1))
    corr_as_is = float(np.corrcoef(mL, mR[both].numpy())[0, 1])
    corr_flipped = float(np.corrcoef(mL, mR.flip(0)[both].numpy())[0, 1])

    summary = {
        "n_requested": args.n, "n_eligible_cached": len(eligible), "n_tested": len(chosen),
        "side_counts": {k: sum(x["side"] == k for x in rows) for k in ("L", "R", None)},
        "accept_token_path": {"true_gt_control": tok_w, "valid": tok_n, "fraction": tok_frac,
                              "pass": bool(tok_frac >= 0.95)},
        "nmi_token_true_median": float(np.nanmedian(tt)), "nmi_token_ctrl_median": float(np.nanmedian(tc)),
        "nmi_token_margin_median": float(np.nanmedian(tt - tc)),
        "overlap_voxels_median": float(np.median([x["tok_vox"] for x in rows])),
        "diag_pixel_path": {"true_gt_control": pix_w, "valid": pix_n, "fraction": pix_frac},
        "diag_shift_scan": {"zero_shift_is_max": int(sum(x["shift_zero_is_max"] for x in rows)),
                            "of": len(rows), "best_shift_norm_mm_median": float(np.median(best_norm)),
                            "best_shift_norm_mm_p90": float(np.percentile(best_norm, 90))},
        "diag_mirror_mean_cor_corr": {"L_vs_mirroredR": corr_as_is, "L_vs_mirroredR_flippedBack": corr_flipped},
        "ref_slot_counts": {k: sum(x["ref_slot"] == k for x in rows) for k in L.SLOT_PRIORITY},
        "seconds": round(time.time() - t0, 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "intensity_check.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                              indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str), flush=True)
    losers = sorted((x for x in rows if np.isfinite(x["tok_true"])), key=lambda x: x["tok_true"] - x["tok_ctrl"])[:5]
    print("smallest true-control margins:", json.dumps(
        [{k: x[k] for k in ("study", "side", "tok_true", "tok_ctrl", "tok_vox", "shift_best_mm")} for x in losers],
        indent=1, default=str))

    # ---- mirror PNG ----
    need = {"SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS"}
    mirror_pool = sorted(st for st, slots in has.items() if need <= slots)
    picks = []
    for side in ("L", "R"):
        cands = [st for st in mirror_pool if s.loc[s.study == st, "side"].iloc[0] == side]
        picks += list(rng.choice(cands, size=min(8, len(cands)), replace=False))
    n_fine, mm = 144, 1.0
    c = n_fine // 2
    panel, gap, label_h = n_fine, 6, 14
    W = 4 * (panel + gap) + 150
    img = Image.new("RGB", (W, len(picks) * (panel + label_h) + 40), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.text((4, 4), "SAG_FLUID_FS centre | COR_FLUID_FS centre | COR +20mm posterior | AX_FLUID_FS centre"
              "   (1 mm/px; image right = +U = lateral after mirroring; head up; AX anterior up)",
              fill=(255, 255, 0))
    for row_i, st in enumerate(picks):
        ser = L.study_series(man, st)
        frame = L.canonical_frame(ser)
        vols = {k: store.volume(ser[k], 1) for k in need}
        f, m, _ = L.lift_study(ser, vols, grid=L.IMG, n=n_fine, voxel_mm=mm, frame=frame)
        ks, kc, ka = (L.SLOT_NAMES.index(x) for x in ("SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS"))
        post = min(n_fine - 1, c + int(round(20 / mm)))
        cuts = [
            (f[ks, 0, c, :, :], m[ks, c, :, :]),          # (V, W) -> rows W desc, cols V (post right)
            (f[kc, 0, :, c, :], m[kc, :, c, :]),          # (U, W) -> rows W desc, cols U
            (f[kc, 0, :, post, :], m[kc, :, post, :]),
            (f[ka, 0, :, :, c], m[ka, :, :, c]),          # (U, V) -> rows V (anterior up), cols U
        ]
        y0 = 40 + row_i * (panel + label_h)
        draw.text((4, y0), f"{frame.side}  …{st[-8:]}  ref {frame.ref_slot}", fill=(200, 200, 255))
        for j, (a, mk) in enumerate(cuts):
            a, mk = a.numpy(), mk.numpy()
            if j < 3:
                arr = to_u8(a, mk).T[::-1]                # rows = W descending
            else:
                arr = to_u8(a, mk).T                      # rows = V ascending (anterior top)
            img.paste(Image.fromarray(np.ascontiguousarray(arr)), (150 + j * (panel + gap), y0 + label_h // 2))
    png = args.out / "mirror_check.png"
    img.save(png)
    print(f"wrote {png} ({len(picks)} knees) and {args.out / 'intensity_check.json'}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
