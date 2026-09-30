"""margay parity gate (must pass before any margay training). CPU only.

 (a) sampler: `window_centre_cache_indices` == centre channel of `dualstage.v2data.load_triplets` for n_distinct
     1..24, k in {4, 6}, jitter off and on (identical rng seeds).
 (b) head: `WindowReadoutNet(768)` loaded with pangolin's best.pt head tensors and fed pangolin's OWN 768-d patch
     tokens (captured from pangolin's forward on fold-0 val studies) must reproduce pangolin's study logits.
     Pass: max |logit diff| <= 1e-4 (identical ops in fp32 on CPU).
 (c) diagnostic, not a gate: pangolin's 768-d tokens projected with the PCA basis vs the cached PCA-C tokens at the
     mapped DICOM slices - per-token cosine and relative L2, and how often the 2D triplet equals the DICOM triplet
     (the triplet-spacing confound).

Usage:  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run python scripts/lift3d_margay_parity.py --studies 4
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "6")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import cache_memmap  # noqa: E402
from dualstage.infer_v2 import build_member  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from lift3d import manifest as MAN  # noqa: E402
from lift3d import window_readout as WR  # noqa: E402
from lift3d.window_coords import cache_to_dicom  # noqa: E402

CACHE2D = PROJECT / "cache" / "dualstage_24sl_336px"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=PROJECT / "models" / "pangolin" / "fold0" / "best.pt")
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca128")
    ap.add_argument("--studies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    res: dict = {}
    t0 = time.time()

    # (a) sampler parity
    bad = 0
    for nd in range(1, 25):
        fake = np.arange(24, dtype=np.uint8).reshape(1, 1, 24, 1, 1)
        for k in (4, 6):
            for jitter in (False, True):
                for rep in range(3 if jitter else 1):
                    r1, r2 = np.random.default_rng(1000 + rep), np.random.default_rng(1000 + rep)
                    ref = load_triplets(fake, np.array([[nd]]), [0], k, jitter, r1)[0, 0, :, 1, 0, 0]
                    got = WR.window_centre_cache_indices(nd, k, jitter, r2)
                    bad += int(not np.array_equal(ref.astype(np.int64), got))
    res["a_sampler_mismatches"] = bad
    print(f"(a) sampler mismatches: {bad}", flush=True)

    # (b) head parity on pangolin's own tokens
    uids, C, M = cache_memmap.load(CACHE2D)
    ND = np.load(CACHE2D / "n_distinct.npy")
    META = normalise_meta(np.load(CACHE2D / "slot_meta.npy"), M)
    folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv").set_index("StudyInstanceUID").loc[uids, "fold"].to_numpy()
    rng = np.random.default_rng(args.seed)
    cand = np.flatnonzero((folds == 0) & (M.sum(1) >= 3))
    sel = np.sort(rng.choice(cand, size=args.studies, replace=False))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = {"backbone": ck["backbone"], "meta": ck["meta"], "n_meta": META.shape[-1], "window_mil": True,
           "window_head": ck["window_head"], "window_topk": ck["window_topk"],
           "window_zsmooth": ck["window_zsmooth"], "window_depth": ck["window_depth"], "img": 336}
    model = build_member(args.ckpt, cfg, torch.device("cpu"))
    captured = {}
    orig = model._forward_window_mil

    def spy(patch, idx, present, meta, b, s, n, k, return_aux, patch2=None):
        captured.update(patch=patch.detach().clone(), idx=idx.clone(), present=present.clone(),
                        meta=None if meta is None else meta.clone(), n=n, k=k)
        return orig(patch, idx, present, meta, b, s, n, k, return_aux, patch2)

    model._forward_window_mil = spy
    imgs = torch.from_numpy(load_triplets(C, ND, sel, 6, False, np.random.default_rng(0)))
    m = torch.from_numpy(M[sel]).bool()
    mt = torch.from_numpy(META[sel])
    with torch.no_grad():
        z_ref = model(imgs, m, mt).float()
    head = WR.WindowReadoutNet(c_in=captured["patch"].shape[-1], n_meta=META.shape[-1], topk=ck["window_topk"])
    head.load_pangolin_head(ck["model"])
    head.eval()
    n, k = captured["n"], captured["k"]
    with torch.no_grad():
        z = head(captured["patch"].reshape(n, k * captured["patch"].shape[1], -1), captured["idx"],
                 captured["present"], captured["meta"], k).float()
    diff = float((z - z_ref).abs().max())
    pdiff = float((torch.sigmoid(z) - torch.sigmoid(z_ref)).abs().max())
    res["b_head_parity"] = {"studies": [uids[i] for i in sel], "series": int(n), "windows_per_series": int(k * captured["patch"].shape[1]),
                            "max_abs_logit_diff": diff, "max_abs_prob_diff": pdiff, "pass": bool(diff <= 1e-4)}
    print(f"(b) head parity: {n} series x {k} triplets, max |logit diff| {diff:.3e}, max |prob diff| {pdiff:.3e} "
          f"-> {'PASS' if diff <= 1e-4 else 'FAIL'}", flush=True)

    # (c) token-source diagnostic: pangolin's tokens through the PCA basis vs the cache
    man = MAN.load(PROJECT / "cache" / "lift3d_manifest")
    lookup = WR.series_lookup(man, uids)
    tmeta = json.loads((args.tokens / "meta.json").read_text())
    tok = np.memmap(args.tokens / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(tmeta["shape"]))
    pca = np.load(args.tokens / "pca.npz")
    c_pca = tmeta["shape"][-1]
    Wp = pca["components"][:c_pca].astype(np.float64)
    mu = pca["mean"].astype(np.float64)
    P = captured["patch"].double().numpy()                                    # (n*k, 576, 768)
    P = P.reshape(n, k, 576, -1)
    cos_all, rel_all, same_triplet = [], [], []
    for row, (bi, s) in enumerate(captured["idx"].tolist()):
        i = int(sel[bi])
        nd = int(ND[i, s])
        offset, band, side, plane = lookup[(i, s)]
        cmap = cache_to_dicom(band, side, plane)
        centres = WR.window_centre_cache_indices(nd, 6, False, np.random.default_rng(0))
        for ti in range(k):
            dicom = int(cmap[centres[ti]])
            lo = max(0, min(int(centres[ti]) - 1, nd - 3)) if nd >= 3 else 0
            trip = cmap[np.clip(np.arange(lo, lo + 3), 0, nd - 1)]
            same_triplet.append(bool(abs(int(trip[0]) - dicom) <= 1 and abs(int(trip[2]) - dicom) <= 1
                                     and int(trip[0]) != int(trip[2]) or nd < 3))
            proj = (P[row, ti] - mu) @ Wp.T                                    # (576, C)
            cached = tok[offset + dicom].reshape(576, c_pca).astype(np.float64)
            num = (proj * cached).sum(1)
            cos = num / (np.linalg.norm(proj, axis=1) * np.linalg.norm(cached, axis=1) + 1e-12)
            rel = np.linalg.norm(proj - cached, axis=1) / (np.linalg.norm(proj, axis=1) + 1e-12)
            cos_all.append(cos)
            rel_all.append(rel)
    cos_all, rel_all = np.concatenate(cos_all), np.concatenate(rel_all)
    res["c_token_source"] = {"windows": int(cos_all.size), "cosine_median": float(np.median(cos_all)),
                             "cosine_p05": float(np.percentile(cos_all, 5)), "rel_l2_median": float(np.median(rel_all)),
                             "frac_triplets_dicom_adjacent": float(np.mean(same_triplet)), "pca_components": int(c_pca)}
    print(f"(c) token source: cosine median {res['c_token_source']['cosine_median']:.4f} (p05 "
          f"{res['c_token_source']['cosine_p05']:.4f}), rel L2 median {res['c_token_source']['rel_l2_median']:.4f}, "
          f"2D triplets that are DICOM-adjacent {res['c_token_source']['frac_triplets_dicom_adjacent']:.2%}", flush=True)
    res["verdict"] = "PASS" if (bad == 0 and res["b_head_parity"]["pass"]) else "FAIL"
    res["seconds"] = round(time.time() - t0)
    out = PROJECT / "outputs" / "lift3d" / "margay_parity.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"verdict {res['verdict']} -> {out} ({res['seconds']} s)")


if __name__ == "__main__":
    main()
