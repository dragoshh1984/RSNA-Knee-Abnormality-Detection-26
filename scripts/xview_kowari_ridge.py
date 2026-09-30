"""kowari gates (CPU): can series B's token at voxel X be PREDICTED from series A's tokens near X? Then: does the
per-study cross-view prediction error carry information the bases do not have (Gate #0)?

Tokens: `cache/lift3d_tokens_dinob_pca128/tokens.f16` [678385, 24, 24, 128] = frozen pretrained DINOv2-B, PCA-128 (PCA
fit unsupervised on 61,525 images, label-free), EVERY DICOM slice, indexed by the manifest's global slice offset.

Stage `extract` (per study; resumable; rows in `cache/xview_kowari_rows/`):
  - geometry: `lift.study_frame` (geom_ok + mixed-position rule); >= 2 slots needed.
  - for every ordered slot pair (A, B): sample B patch centres (random slice, row, col; seeded per study):
    X = `geometry.pixel_to_patient(s, patch_to_pixel(r, c))`, target y = B's token there (128).
  - input at a query point Q from series A: `lift.token_coords(ss_A, Q, 24)` -> trilinear interpolation of A's
    [S, 24, 24, 128] tokens (128) + mean of the 3x3 in-plane block at the nearest slice (128) + offset of Q from A's
    nearest token centre in mm (raw / 10 and Fourier sin/cos at 5.4 and 10.8 mm: 15) = 271. Valid inside A's slice range
    and crop (the lift's half-cell margin).
  - three conditions on the SAME targets (a row is kept only if all three inputs are valid):
      true   Q = X
      shift  Q = X + 18 mm along the study's canonical (U + V + W) / sqrt 3
      other  Q = the same MIRRORED-canonical position in a donor study (same fold, has slot A), donor's series A
  Slot one-hots are subsumed: one ridge per ORDERED slot pair (30), i.e. the fully slot-interacted model.
Stage `fit` (fold-aware on the frozen report-hash folds): per condition and pair, for held-out fold f the ridge is fit
  on the other folds' studies only (inputs standardised on those rows; closed form over the eigenbasis of X'X, alpha
  swept); held-out R2 = 1 - SSE / SST with SST around the TRAINING mean. Alpha per condition = best pooled held-out R2
  (gate0_residual's convention, applied to every condition alike). Writes outputs/xview/kowari_ridge.json
  (gate: pooled R2 true > other-study control, and > shift control; per fold, per pair, per kind) and per-study
  normalised errors `per_study_nerr.npy` [n, 30, 3] (sum SSE / sum SST of that study's rows; out of fold).
Stage `gate0 --base {wmil,cls}`: 78 per-study features (per kind x condition mean error, kind flags, true - shift and
  true - other per kind, per-pair true error + pair flags) -> `xview_common.gate0_core` vs the base's OOF residual
  (wmil: wmil-mlp-cv5 primary, tenrec secondary; cls: v2-dinobase-frozen6) -> outputs/xview/gate0_kowari_{base}.json.

Usage:
  uv run python scripts/xview_kowari_ridge.py --stage extract --limit-per-fold 150    # quick R2 gate subset
  uv run python scripts/xview_kowari_ridge.py --stage fit
  uv run python scripts/xview_kowari_ridge.py --stage extract                         # completes all 4407
  uv run python scripts/xview_kowari_ridge.py --stage fit
  uv run python scripts/xview_kowari_ridge.py --stage gate0 --base wmil
  uv run python scripts/xview_kowari_ridge.py --stage gate0 --base cls
IO: the extract reads every present series of every study once (~22 MB / study, ~100 GB total for 4407) plus one
donor series per slot. Row store: ~6 GB (P = 24).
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

import xview_common as X  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d.lift import SLOT_NAMES, TOKEN_GRID, study_frame, token_coords  # noqa: E402
from lift3d.window_coords import patch_to_pixel  # noqa: E402

TOKENS = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"
ROWS = PROJECT / "cache" / "xview_kowari_rows"
PAIRS = [(i, j) for i in range(6) for j in range(6) if i != j]           # (A = input slot, B = target slot)
CONDS = ("true", "shift", "other")
D_TOK, D_IN = 128, 271
KINDS = ("fluidfs_cross", "other_cross", "same_plane")
_G: dict = {}


def pair_kind(a: str, b: str) -> int:
    if a.split("_")[0] == b.split("_")[0]:
        return KINDS.index("same_plane")
    return KINDS.index("fluidfs_cross" if a.endswith("FLUID_FS") and b.endswith("FLUID_FS") else "other_cross")


# ----------------------------------------------------------------------------------------------- extract
def _init() -> None:
    _G["man"] = M.load(X.MANIFEST)
    meta = json.loads((TOKENS / "meta.json").read_text())
    _G["tok"] = np.memmap(TOKENS / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))


def sample_inputs(ss, tok: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q [m, 3] patient mm -> (valid [m], features [m, 271]) from series `ss` tokens [S, 24, 24, 128] float32."""
    S = tok.shape[0]
    q = token_coords(ss, Q, TOKEN_GRID)
    s, ty, tx = q[:, 0], q[:, 1], q[:, 2]
    g = TOKEN_GRID - 1
    valid = (s >= -0.5) & (s <= S - 0.5) & (ty >= -0.5) & (ty <= g + 0.5) & (tx >= -0.5) & (tx <= g + 0.5)
    sc, yc, xc = np.clip(s, 0, S - 1), np.clip(ty, 0, g), np.clip(tx, 0, g)
    s0, y0, x0 = np.floor(sc).astype(int), np.floor(yc).astype(int), np.floor(xc).astype(int)
    s1, y1, x1 = np.minimum(s0 + 1, S - 1), np.minimum(y0 + 1, g), np.minimum(x0 + 1, g)
    ws, wy, wx = (sc - s0)[:, None], (yc - y0)[:, None], (xc - x0)[:, None]
    tri = np.zeros((len(Q), D_TOK), np.float32)
    for sv, fs in ((s0, 1 - ws), (s1, ws)):
        for yv, fy in ((y0, 1 - wy), (y1, wy)):
            for xv, fx in ((x0, 1 - wx), (x1, wx)):
                tri += (fs * fy * fx) * tok[sv, yv, xv]
    sr, yr, xr = np.rint(sc).astype(int), np.rint(yc).astype(int), np.rint(xc).astype(int)
    nb = np.zeros_like(tri)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb += tok[sr, np.clip(yr + dy, 0, g), np.clip(xr + dx, 0, g)]
    nb /= 9.0
    off = np.stack([(s - np.rint(s)) * ss.geom.slice_gap,
                    (ty - np.rint(ty)) * ss.h * ss.geom.spacing_rc[0] / TOKEN_GRID,
                    (tx - np.rint(tx)) * ss.w * ss.geom.spacing_rc[1] / TOKEN_GRID], 1)
    four = [f(2 * np.pi * off / lam) for lam in (5.4, 10.8) for f in (np.sin, np.cos)]
    feats = np.concatenate([tri, nb, off / 10.0] + four, 1).astype(np.float32)
    return valid, feats


def extract_job(job: tuple[int, str, dict, int, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    i, uid, donors, P, seed = job
    rng = np.random.default_rng(seed + i)
    cnt = np.zeros(len(PAIRS), np.int16)
    Y = np.zeros((len(PAIRS), P, D_TOK), np.float16)
    Xc = np.zeros((len(CONDS), len(PAIRS), P, D_IN), np.float16)
    try:
        series, frame, _ = study_frame(_G["man"], uid)
    except ValueError:
        return i, cnt, Y, Xc
    if len(series) < 2:
        return i, cnt, Y, Xc
    tok = {s: np.asarray(_G["tok"][ss.offset:ss.offset + ss.n_slices], dtype=np.float32) for s, ss in series.items()}
    shift = X.SHIFT_MM * frame.axes.sum(0) / np.sqrt(3.0)
    donor_geo = {}
    for s in series:
        v = donors.get(s)
        if v is None:
            continue
        try:
            sv, fv, _ = study_frame(_G["man"], v)
        except ValueError:
            continue
        if s in sv:
            donor_geo[s] = (sv[s], fv, np.asarray(_G["tok"][sv[s].offset:sv[s].offset + sv[s].n_slices], dtype=np.float32))
    m = 8 * P
    for b_name, ssb in series.items():
        sb = rng.integers(0, ssb.n_slices, m)
        r, c = rng.integers(0, TOKEN_GRID, m), rng.integers(0, TOKEN_GRID, m)
        row, col = patch_to_pixel(ssb, r, c)
        Xp = ssb.geom.pixel_to_patient(sb.astype(np.int64), row, col)                     # [m, 3]
        y = tok[b_name][sb, r, c]
        canon = (Xp - frame.centre) @ frame.axes.T
        if frame.side == "R":
            canon[:, 0] *= -1                                                              # mirrored canonical mm
        for a_name, ssa in series.items():
            if a_name == b_name or a_name not in donor_geo:
                continue
            ok_t, x_t = sample_inputs(ssa, tok[a_name], Xp)
            ok_s, x_s = sample_inputs(ssa, tok[a_name], Xp + shift)
            ssv, fv, tokv = donor_geo[a_name]
            cv = canon.copy()
            if fv.side == "R":
                cv[:, 0] *= -1
            ok_o, x_o = sample_inputs(ssv, tokv, fv.centre + cv @ fv.axes)
            keep = np.flatnonzero(ok_t & ok_s & ok_o)[:P]
            p = PAIRS.index((SLOT_NAMES.index(a_name), SLOT_NAMES.index(b_name)))
            cnt[p] = len(keep)
            Y[p, :len(keep)] = y[keep]
            for ci, xx in enumerate((x_t, x_s, x_o)):
                Xc[ci, p, :len(keep)] = xx[keep]
    return i, cnt, Y, Xc


def open_rows(n: int, P: int, create: bool) -> dict:
    ROWS.mkdir(parents=True, exist_ok=True)
    meta_p = ROWS / "meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text())
        if meta["n"] != n or meta["P"] != P:
            raise SystemExit(f"{ROWS}: existing store n={meta['n']} P={meta['P']} vs requested n={n} P={P}")
    elif not create:
        raise SystemExit(f"{ROWS}: no row store; run --stage extract first")
    else:
        meta_p.write_text(json.dumps({"n": n, "P": P, "pairs": PAIRS, "conds": CONDS, "d_in": D_IN, "d_tok": D_TOK,
                                      "shift_mm": X.SHIFT_MM, "tokens": str(TOKENS.relative_to(PROJECT))}, indent=1))
    mode = ("r+" if (ROWS / "y.f16").is_file() else "w+") if create else "r"
    st = {"y": np.memmap(ROWS / "y.f16", dtype=np.float16, mode=mode, shape=(n, len(PAIRS), P, D_TOK))}
    for c in CONDS:
        st[c] = np.memmap(ROWS / f"x_{c}.f16", dtype=np.float16, mode=mode, shape=(n, len(PAIRS), P, D_IN))
    st["count"] = np.load(ROWS / "count.npy") if (ROWS / "count.npy").is_file() else np.zeros((n, len(PAIRS)), np.int16)
    st["done"] = np.load(ROWS / "done.npy") if (ROWS / "done.npy").is_file() else np.zeros(n, bool)
    return st


def study_list() -> tuple[list[str], np.ndarray]:
    fdf = pd.read_csv(X.FOLDS).sort_values("StudyInstanceUID")
    return list(fdf["StudyInstanceUID"]), fdf["fold"].to_numpy()


def extract(a: argparse.Namespace) -> None:
    uids, folds = study_list()
    st = open_rows(len(uids), a.points, create=True)
    (ROWS / "uids.txt").write_text("\n".join(uids))
    man = M.load(X.MANIFEST)
    ok = man.series[man.series["geom_ok"].astype(bool)]
    has = {s: set(ok[ok["slot"] == s]["study"]) for s in SLOT_NAMES}
    rng = np.random.default_rng(a.seed)
    order = []
    for f in range(5):
        idx = np.flatnonzero(folds == f)
        idx = idx[rng.permutation(len(idx))]
        order += list(idx[:a.limit_per_fold] if a.limit_per_fold else idx)
    jobs = []
    for i in order:
        if st["done"][i]:
            continue
        drng = np.random.default_rng(a.seed * 7919 + int(i))
        donors = {}
        for s in SLOT_NAMES:
            cand = [j for j in np.flatnonzero(folds == folds[i]) if j != i and uids[j] in has[s]]
            donors[s] = uids[cand[int(drng.integers(len(cand)))]] if cand else None
        jobs.append((int(i), uids[i], donors, a.points, a.seed))
    X.log(f"extract: {len(jobs)} studies to do ({int(st['done'].sum())} already done), P={a.points}")
    t0, last = time.time(), time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for k, (i, cnt, Y, Xc) in enumerate(ex.map(extract_job, jobs, chunksize=2)):
            st["y"][i] = Y
            for ci, c in enumerate(CONDS):
                st[c][i] = Xc[ci]
            st["count"][i] = cnt
            st["done"][i] = True
            if time.time() - last > 60 or k == len(jobs) - 1:
                for key in ("y",) + CONDS:
                    st[key].flush()
                np.save(ROWS / "count.npy", st["count"])
                np.save(ROWS / "done.npy", st["done"])
                last = time.time()
                X.log(f"  {k + 1}/{len(jobs)} studies, {(time.time() - t0) / (k + 1):.2f} s/study")


# ----------------------------------------------------------------------------------------------- fit
def fit(a: argparse.Namespace) -> None:
    uids, folds = study_list()
    meta = json.loads((ROWS / "meta.json").read_text())
    st = open_rows(len(uids), meta["P"], create=False)
    done, count = st["done"], st["count"].astype(int)
    alphas = [float(x) for x in a.alphas.split(",")]
    n, P = len(uids), meta["P"]
    X.log(f"fit: {int(done.sum())} studies done of {n}")
    sse = {c: np.zeros((n, len(PAIRS), len(alphas))) for c in CONDS}                  # summed over rows of (study, pair)
    sst = np.zeros((n, len(PAIRS)))
    fold_sse = {c: np.zeros((5, len(alphas))) for c in CONDS}
    fold_sst = np.zeros(5)
    for p, (ia, ib) in enumerate(PAIRS):
        mrow = (np.arange(P)[None, :] < count[:, p][:, None]) & done[:, None]           # [n, P]
        si = np.nonzero(mrow)[0]
        if len(si) < 200:
            continue
        Y = np.asarray(st["y"][:, p], dtype=np.float64)[mrow]
        rf = folds[si]
        for f in range(5):
            tr, te = rf != f, rf == f
            if tr.sum() < 100 or te.sum() == 0:
                continue
            ybar = Y[tr].mean(0)
            e_sst = ((Y[te] - ybar) ** 2).sum(1)
            np.add.at(sst[:, p], si[te], e_sst)
            fold_sst[f] += e_sst.sum()
            for c in CONDS:
                Xa = np.asarray(st[c][:, p], dtype=np.float64)[mrow]
                mu, sd = Xa[tr].mean(0), Xa[tr].std(0)
                sd[sd < 1e-8] = 1.0
                A, B = (Xa[tr] - mu) / sd, (Xa[te] - mu) / sd
                lam, V = np.linalg.eigh(A.T @ A)
                AtY = V.T @ (A.T @ (Y[tr] - ybar))                                          # [d, 128]
                BV = B @ V
                for ai, al in enumerate(alphas):
                    pred = BV @ (AtY / (lam + al)[:, None]) + ybar
                    e = ((Y[te] - pred) ** 2).sum(1)
                    np.add.at(sse[c][:, p, ai], si[te], e)
                    fold_sse[c][f, ai] += e.sum()
        X.log(f"  pair {SLOT_NAMES[ia]} -> {SLOT_NAMES[ib]}: {len(si)} rows")
    tot_sst = sst.sum()
    res = {"n_studies": int(done.sum()), "P": P, "alphas": alphas, "shift_mm": X.SHIFT_MM, "conditions": {}}
    best = {}
    for c in CONDS:
        r2_a = 1 - sse[c].sum((0, 1)) / tot_sst
        ai = int(np.argmax(r2_a))
        best[c] = ai
        per_pair = {}
        for p, (ia, ib) in enumerate(PAIRS):
            if sst[:, p].sum() > 0:
                per_pair[f"{SLOT_NAMES[ia]}->{SLOT_NAMES[ib]}"] = float(1 - sse[c][:, p, ai].sum() / sst[:, p].sum())
        kinds = {}
        for k, kname in enumerate(KINDS):
            ps = [p for p, (ia, ib) in enumerate(PAIRS) if pair_kind(SLOT_NAMES[ia], SLOT_NAMES[ib]) == k]
            den = sst[:, ps].sum()
            kinds[kname] = float(1 - sse[c][:, ps, ai].sum() / den) if den > 0 else None
        res["conditions"][c] = {"r2_by_alpha": {str(al): float(v) for al, v in zip(alphas, r2_a)}, "best_alpha": alphas[ai],
                                "r2": float(r2_a[ai]),
                                "r2_per_fold": [float(1 - fold_sse[c][f, ai] / fold_sst[f]) if fold_sst[f] > 0 else None
                                                for f in range(5)],
                                "r2_per_kind": kinds, "r2_per_pair": per_pair}
    rc = res["conditions"]
    res["gap_true_minus_other"] = rc["true"]["r2"] - rc["other"]["r2"]
    res["gap_true_minus_shift"] = rc["true"]["r2"] - rc["shift"]["r2"]
    res["folds_true_gt_other"] = int(sum((t or 0) > (o or 0) for t, o in zip(rc["true"]["r2_per_fold"], rc["other"]["r2_per_fold"])))
    res["gate"] = ("PASS" if res["gap_true_minus_other"] > 0 else "FAIL") + ": pooled held-out R2 true > other-study control"
    X.OUT_XVIEW.mkdir(parents=True, exist_ok=True)
    tag = "" if int(done.sum()) == n else f"_subset{int(done.sum())}"
    (X.OUT_XVIEW / f"kowari_ridge{tag}.json").write_text(json.dumps(res, indent=1))
    nerr = np.stack([np.where(sst > 0, sse[c][:, :, best[c]] / np.maximum(sst, 1e-12), 0.0) for c in CONDS], -1)
    np.save(ROWS / "per_study_nerr.npy", nerr.astype(np.float32))
    np.save(ROWS / "per_study_rows.npy", (sst > 0))
    (ROWS / "per_study_meta.json").write_text(json.dumps({"n_done": int(done.sum()), "n": n,
                                                          "best_alpha": {c: alphas[best[c]] for c in CONDS}}))
    for c in CONDS:
        X.log(f"  {c:5s}: R2 {rc[c]['r2']:+.4f} (alpha {rc[c]['best_alpha']:g}) per fold "
              + " ".join(f"{v:+.3f}" if v is not None else "-" for v in rc[c]["r2_per_fold"]) + f" | kinds {rc[c]['r2_per_kind']}")
    X.log(f"  true - other {res['gap_true_minus_other']:+.4f} ({res['folds_true_gt_other']}/5 folds), "
          f"true - shift {res['gap_true_minus_shift']:+.4f} -> {res['gate']}")


# ----------------------------------------------------------------------------------------------- gate0
def gate0(a: argparse.Namespace) -> None:
    uids, _ = study_list()
    done = np.load(ROWS / "done.npy")
    if not done.all():
        raise SystemExit(f"Gate #0 needs every study extracted and fitted: {int(done.sum())}/{len(uids)}")
    pm = json.loads((ROWS / "per_study_meta.json").read_text())
    if pm["n_done"] != len(uids):
        raise SystemExit(f"per_study_nerr.npy was fitted on {pm['n_done']} studies: re-run --stage fit on the full store")
    nerr, has = np.load(ROWS / "per_study_nerr.npy").astype(np.float64), np.load(ROWS / "per_study_rows.npy")
    cols, feats = [], []
    for k, kname in enumerate(KINDS):
        ps = [p for p, (ia, ib) in enumerate(PAIRS) if pair_kind(SLOT_NAMES[ia], SLOT_NAMES[ib]) == k]
        hk = has[:, ps]
        nk = np.maximum(hk.sum(1), 1)
        means = [(nerr[:, ps, ci] * hk).sum(1) / nk for ci in range(len(CONDS))]
        feats += means + [(hk.sum(1) > 0).astype(float), means[0] - means[1], means[0] - means[2]]
        cols += [f"{kname}_{c}" for c in CONDS] + [f"{kname}_has", f"{kname}_true_minus_shift", f"{kname}_true_minus_other"]
    feats += [nerr[:, p, 0] * has[:, p] for p in range(len(PAIRS))] + [has[:, p].astype(float) for p in range(len(PAIRS))]
    cols += [f"nerr_{SLOT_NAMES[i]}->{SLOT_NAMES[j]}" for i, j in PAIRS] + [f"has_{SLOT_NAMES[i]}->{SLOT_NAMES[j]}" for i, j in PAIRS]
    Xf = np.column_stack(feats)
    present = np.zeros((len(uids), 6), bool)
    for p, (ia, ib) in enumerate(PAIRS):
        present[:, ia] |= has[:, p]
        present[:, ib] |= has[:, p]
    X.write_emb(PROJECT / "cache/embeddings/xview_kowari_err", uids, present, Xf, cols)
    prods = [p for p in a.prods.split(",") if p] or {"wmil": ["models/wmil-mlp-cv5/oof.csv", "models/tenrec/oof.csv"],
                                                    "cls": ["models/v2-dinobase-frozen6/oof.csv"]}[a.base]
    alphas = [float(x) for x in a.gate_alphas.split(",")]
    by_prod = {}
    for p in prods:
        prod = X.load_prod(Path(p), uids)
        by_prod[p] = X.gate0_core(Xf, prod, X.std_featurize, alphas, 0.05, 0, label=Path(p).parent.name)
    res = {"gate": "kowari Gate #0 (per-study cross-view prediction error)", "base": a.base, "n": len(uids),
           "features": cols, "primary": prods[0], "gap": by_prod[prods[0]]["gap"], "verdict": by_prod[prods[0]]["verdict"],
           "rule": "Tier-2: PASS gap > 0.01; BORDERLINE 0.003-0.01 (still runs); FAIL < 0.003 (held, not killed)",
           "ridge_gate": json.loads((X.OUT_XVIEW / "kowari_ridge.json").read_text()).get("gate"), "by_prod": by_prod}
    out = X.OUT_XVIEW / f"gate0_kowari_{a.base}.json"
    out.write_text(json.dumps(res, indent=1))
    X.log(f"{a.base}: gap {res['gap']:+.4f} -> {res['verdict']}; wrote {out.relative_to(PROJECT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "fit", "gate0"], required=True)
    ap.add_argument("--points", type=int, default=24, help="target points per ordered slot pair per study")
    ap.add_argument("--limit-per-fold", type=int, default=0, help="extract only the first N (seeded) studies per fold")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--alphas", default="1,10,100,1e3,1e4,1e5")
    ap.add_argument("--base", choices=["wmil", "cls"], default=None)
    ap.add_argument("--prods", default="")
    ap.add_argument("--gate-alphas", default="1e2,1e3,1e4,1e5")
    a = ap.parse_args()
    if a.stage == "extract":
        extract(a)
    elif a.stage == "fit":
        fit(a)
    else:
        if a.base is None:
            raise SystemExit("--stage gate0 needs --base")
        gate0(a)


if __name__ == "__main__":
    main()
