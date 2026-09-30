"""bontebok-cls step 1 (GPU): per-triplet embeddings, attention and slot/meta terms of v2-dinobase-frozen6.

Fold-k model on fold-k held-out studies only (the union over k is out of fold), through the RECORDED eval path:
`infer_v2.build_member` + `StudyNetV2.forward` on `load_triplets(k_eval=6, jitter=False)` from
`cache/dualstage_24sl_336px`, fp32, meta = `normalise_meta(slot_meta, mask)` (the trainer's `predict`). Nothing is
re-implemented in the forward: forward hooks capture
  model.pool      input f (N, K, 768) = per-triplet CLS; output attention a (N, K)
  model.meta_mlp  output (B, S, 256) = the metadata term added to each slot token
and the model's own study logits.

IS THE HEAD LINEAR? Verified from src/dualstage/v2model.py (StudyNetV2.forward, CLS path), for this checkpoint's
architecture (build_member passes no pos_k / slot_attn / label_q / dpt / spatial_pool / multi_cls; asserted below):
    v_s   = sum_t a_st f_st                                  (TripletAttentionPool, pos is None)
    tok_s = proj(v_s) + slot_emb[s] + meta_mlp(meta_s)       proj = LayerNorm -> Linear(768, 256) -> GELU
    logit = head(mean_{present s} tok_s)                     head = Linear(256, 12); dropout is identity in eval
`head` is linear, `proj` is NOT (LayerNorm + GELU sit between the attention pooling and the head). Hence
sum_t a_t head(e_t) does NOT reproduce the study logit exactly; the gap is a Jensen gap through proj. Three
per-triplet readouts are therefore defined (`triplet_logits`) and their reproduction error is recorded per fold:
  exact   per-slot logit z_s = head(tok_s): mean_s z_s == study logit (checks hooks + params; expected ~1e-5)
  solo    z_st = head(proj(f_st) + slot_emb[s] + meta_s): "this triplet alone as the series", recon =
          mean_s sum_t a_st z_st, error = the Jensen gap (the natural per-triplet logit; bontebok-cls default)
  taylor  z_st = z_s + W_head J_proj(v_s) (f_st - v_s): first-order, additive by construction since
          sum_t a_st (f_st - v_s) = 0, recon error ~ float noise (the fallback formulation if solo's gap is large)

Output per fold, `cache/xview_cls_triplets/fold{k}/`:
  uids.txt          held-out studies in 2D-cache order
  series.csv        row, study_row, study, slot, slot_idx, n_distinct
  f.npy [N, 6, 768] float32, attn.npy [N, 6], meta_term.npy [N, 256], study_logits.npy [n, 12]
  params.npz        proj LayerNorm weight/bias/eps, proj Linear W/b, slot_emb, head W/b (float32)
  meta.json         checkpoint, eval-path check vs recorded preds_val.csv, reproduction errors (exact/solo/taylor)

Usage (GPU lane; waits for card headroom like the babirusa dump):
  uv run python scripts/xview_cls_triplet_dump.py --folds 0,1,2,3,4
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import xview_common as X  # noqa: E402


def triplet_logits(f: torch.Tensor, a: torch.Tensor, slot: torch.Tensor, meta_term: torch.Tensor,
                   prm: dict, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (per-triplet logits (N, K, 12), per-series 'exact' logits z_s (N, 12)). All float64 on CPU.

    f (N, K, 768), a (N, K), slot (N,) long, meta_term (N, 256); prm from params.npz (torch float64)."""
    d = f.shape[-1]

    def proj(x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x, (d,), prm["ln_w"], prm["ln_b"], float(prm["ln_eps"]))
        return F.gelu(F.linear(x, prm["lin_w"], prm["lin_b"]))

    base = prm["slot_emb"][slot] + meta_term                                            # (N, 256)
    v = (a.unsqueeze(-1) * f).sum(1)                                                     # (N, 768)
    z_s = F.linear(proj(v) + base, prm["head_w"], prm["head_b"])                         # (N, 12)
    if mode == "solo":
        return F.linear(proj(f) + base.unsqueeze(1), prm["head_w"], prm["head_b"]), z_s
    if mode == "taylor":
        vg = v.detach().clone().requires_grad_(True)
        out = F.linear(proj(vg), prm["head_w"])                                           # (N, 12)
        delta = f - v.unsqueeze(1)                                                        # (N, K, 768)
        zt = torch.empty(f.shape[0], f.shape[1], out.shape[1], dtype=f.dtype)
        for j in range(out.shape[1]):              # rows independent (LayerNorm is per sample): sum-grad is exact
            g, = torch.autograd.grad(out[:, j].sum(), vg, retain_graph=j < out.shape[1] - 1)
            zt[..., j] = z_s[:, j:j + 1] + (delta * g.unsqueeze(1)).sum(-1)
        return zt.detach(), z_s
    raise ValueError(mode)


def load_params(path: Path) -> dict:
    z = np.load(path)
    return {k: torch.from_numpy(np.asarray(z[k], dtype=np.float64)) for k in z.files}


def study_recon(zt: torch.Tensor, a: torch.Tensor, study_row: np.ndarray, n: int) -> torch.Tensor:
    """mean over a study's present series of sum_t a_t z_t -> (n, 12)."""
    per_series = (a.unsqueeze(-1) * zt).sum(1)
    idx = torch.from_numpy(study_row.astype(np.int64))
    s = torch.zeros(n, per_series.shape[1], dtype=per_series.dtype).index_add_(0, idx, per_series)
    cnt = torch.bincount(idx, minlength=n).clamp_min(1).to(s.dtype)
    return s / cnt.unsqueeze(1)


def reproduction_report(fdir: Path) -> dict:
    """Reproduction error of the three decompositions vs the model's own study logits (float32 forward)."""
    prm = load_params(fdir / "params.npz")
    ser = pd.read_csv(fdir / "series.csv")
    f = torch.from_numpy(np.load(fdir / "f.npy").astype(np.float64))
    a = torch.from_numpy(np.load(fdir / "attn.npy").astype(np.float64))
    mt = torch.from_numpy(np.load(fdir / "meta_term.npy").astype(np.float64))
    logits = torch.from_numpy(np.load(fdir / "study_logits.npy").astype(np.float64))
    slot = torch.from_numpy(ser["slot_idx"].to_numpy().astype(np.int64))
    sr = ser["study_row"].to_numpy()
    rep = {}
    for mode in ("solo", "taylor"):
        zt, z_s = triplet_logits(f, a, slot, mt, prm, mode)
        if "exact" not in rep:
            ones = torch.ones(len(z_s), 1, dtype=z_s.dtype)
            ex = study_recon(z_s.unsqueeze(1), ones, sr, len(logits))
            rep["exact"] = _err(ex, logits)
        rep[mode] = _err(study_recon(zt, a, sr, len(logits)), logits)
    return rep


def _err(recon: torch.Tensor, logits: torch.Tensor) -> dict:
    dl = (recon - logits).abs()
    dp = (torch.sigmoid(recon) - torch.sigmoid(logits)).abs()
    from scipy.stats import spearmanr
    return {"logit_mean_abs": float(dl.mean()), "logit_p99_abs": float(torch.quantile(dl.flatten(), 0.99)),
            "logit_max_abs": float(dl.max()), "prob_mean_abs": float(dp.mean()), "prob_max_abs": float(dp.max()),
            "spearman": float(spearmanr(recon.flatten().numpy(), logits.flatten().numpy()).correlation)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("models/v2-dinobase-frozen6"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", type=Path, default=Path("cache/xview_cls_triplets"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit-studies", type=int, default=0, help="smoke: first N held-out studies per fold")
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    a = ap.parse_args()

    from dualstage import cache_memmap, infer_v2
    from dualstage.v2data import load_triplets, normalise_meta

    run = PROJECT / a.run
    fs = json.loads((run / "scores_folds.json").read_text())
    v = fs.get("variant") or {}
    if v.get("window_mil"):
        raise SystemExit(f"{run} is a window-MIL run; this dump is for the CLS readout")
    cfg = {"backbone": v["backbone"], "img": 336, "meta": bool(v["meta"]), "window_mil": False}
    recorded = {int(d["fold"]): d["best_holdout"] for d in fs["per_fold_detail"]}
    uids2d, C2d, M2d = cache_memmap.load(str(X.CACHE2D))
    ND = np.load(X.CACHE2D / "n_distinct.npy")
    META = normalise_meta(np.load(X.CACHE2D / "slot_meta.npy"), M2d)
    fold_of = dict(pd.read_csv(X.FOLDS)[["StudyInstanceUID", "fold"]].itertuples(index=False))
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)                   # unused at jitter=False (trainer parity)
    out_root = PROJECT / a.out if not a.out.is_absolute() else a.out

    for f in [int(x) for x in a.folds.split(",")]:
        fdir = out_root / f"fold{f}"
        if (fdir / "meta.json").is_file() and not a.limit_studies:
            X.log(f"fold {f}: complete - skipped")
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        va = np.array([i for i, u in enumerate(uids2d) if int(fold_of[u]) == f])
        if a.limit_studies:
            va = va[:a.limit_studies]
        X.wait_for_headroom(a.gpu_limit_mib)
        model = infer_v2.build_member(run / f"fold{f}" / "best.pt", cfg, dev)
        bad = {"pool.pos": model.pool.pos is not None, "slot_attn": model.slot_attn is not None,
               "label_q": model.label_q is not None, "window_mil": model.window_mil, "dpt": model.dpt is not None,
               "spatial_pool": model.spatial_pool is not None, "mcls": model.mcls_proj is not None,
               "flat_pool": bool(model.flat_pool), "no_meta": not model.use_meta, "branch": model.branch_dim != 0}
        if any(bad.values()):
            raise SystemExit(f"fold {f}: architecture outside the verified decomposition: {bad}")
        cap: dict = {}
        h1 = model.pool.register_forward_hook(lambda m, i, o: cap.update(f=i[0].detach(), a=o[1].detach()))
        h2 = model.meta_mlp.register_forward_hook(lambda m, i, o: cap.update(meta=o.detach()))
        rows, F_, A_, MT, LG = [], [], [], [], []
        t0 = time.time()
        with torch.no_grad():
            for b0 in range(0, len(va), a.batch):
                sel = va[b0:b0 + a.batch]
                imgs = torch.from_numpy(load_triplets(C2d, ND, sel, 6, False, rng)).to(dev)
                present = torch.from_numpy(M2d[sel]).to(dev).bool()
                meta = torch.from_numpy(META[sel]).to(dev)
                with torch.autocast("cuda", enabled=False):
                    z = model(imgs, present, meta)
                if not torch.isfinite(z).all():
                    raise RuntimeError(f"fold {f}: non-finite logits at batch {b0}")
                idx = present.nonzero(as_tuple=False)
                F_.append(cap["f"].float().cpu().numpy())
                A_.append(cap["a"].float().cpu().numpy())
                MT.append(cap["meta"][idx[:, 0], idx[:, 1]].float().cpu().numpy())
                LG.append(z.float().cpu().numpy())
                for bi, s in idx.cpu().numpy():
                    rows.append({"study_row": b0 + int(bi), "study": uids2d[sel[bi]], "slot": X.SLOT_NAMES[s],
                                 "slot_idx": int(s), "n_distinct": int(ND[sel[bi], s])})
        h1.remove()
        h2.remove()
        ser = pd.DataFrame(rows)
        ser.insert(0, "row", np.arange(len(ser)))
        ser.to_csv(fdir / "series.csv", index=False)
        (fdir / "uids.txt").write_text("\n".join(uids2d[i] for i in va))
        np.save(fdir / "f.npy", np.concatenate(F_))
        np.save(fdir / "attn.npy", np.concatenate(A_))
        np.save(fdir / "meta_term.npy", np.concatenate(MT))
        logits = np.concatenate(LG)
        np.save(fdir / "study_logits.npy", logits)
        np.savez(fdir / "params.npz", ln_w=model.proj[0].weight.detach().cpu().numpy(),
                 ln_b=model.proj[0].bias.detach().cpu().numpy(), ln_eps=np.array(model.proj[0].eps),
                 lin_w=model.proj[1].weight.detach().cpu().numpy(), lin_b=model.proj[1].bias.detach().cpu().numpy(),
                 slot_emb=model.slot_emb.detach().cpu().numpy(),
                 head_w=model.head.weight.detach().cpu().numpy(), head_b=model.head.bias.detach().cpu().numpy())
        rec = pd.read_csv(run / f"fold{f}" / "preds_val.csv").set_index("StudyInstanceUID")
        rec_p = rec.loc[[uids2d[i] for i in va], X.PRED].to_numpy()
        dp = np.abs(1 / (1 + np.exp(-logits.astype(np.float64))) - rec_p)
        check = {"n_studies": int(len(va)), "vs_recorded_max_abs": float(dp.max()), "vs_recorded_mean_abs": float(dp.mean())}
        repro = reproduction_report(fdir)
        (fdir / "meta.json").write_text(json.dumps(
            {"fold": f, "checkpoint": str((run / f"fold{f}" / "best.pt").relative_to(PROJECT)), "cfg": cfg,
             "recorded_holdout": recorded.get(f), "n_series": len(ser), "k_eval": 6, "eval_path_check": check,
             "reproduction": repro, "seconds": round(time.time() - t0), "limit_studies": a.limit_studies,
             "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        X.log(f"fold {f}: {len(va)} studies, {len(ser)} series; vs recorded max |dp| {check['vs_recorded_max_abs']:.2e}; "
              + "; ".join(f"{k} logit mean|d| {r['logit_mean_abs']:.2e} max {r['logit_max_abs']:.2e}" for k, r in repro.items()))
        if check["vs_recorded_max_abs"] > 1e-4:
            raise SystemExit(f"fold {f}: EVAL-PATH MISMATCH vs recorded preds_val ({check['vs_recorded_max_abs']:.3g})")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
