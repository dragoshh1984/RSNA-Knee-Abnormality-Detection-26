"""Step 0 of NEXT_STEPS_queries.md: plumbing + identity checks for the 24 query-token arms. Reuses the xview harness.

  --mode synthetic   CPU, no data, random-init DINOv2-S with synthetic geometry. Every arm: flags-off RNG state and
                     shared tensors identical to the base; add/reweight reproduce the base logits at step 0; one
                     training step (alpha/beta set to 0.1 so the gate does not block the gradient) gives finite,
                     non-zero gradients into blocks 6-11 and into the query block (anchors + radii included for the
                     anchored rows); the eval-time controls change the logits.
  --mode identity    GPU, the trainer's first real fold-0 batch, pretrained DINOv2-B: add/reweight arms equal the
                     base in eval AND train mode with the same generator consumption; replace arms: finite.
  --mode gpu-batch   one optimizer step per arm: peak memory, seconds (decides card sharing).

Each mode writes one JSON and exits non-zero at the first failed assertion.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import xview_step0_check as X  # noqa: E402  (check, base_kwargs, first_batch, load_real, RESULTS)
from dualstage import queries, xview  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402

SEED = X.SEED
check = X.check

# name -> (row, join); every name x {wmil, cls}. Names checked unused on 2026-09-16.
ARMS: dict[str, tuple[str, str]] = {
    "bharal": ("anchor", "add"), "argali": ("anchor", "reweight"), "urial": ("anchor", "replace"),
    "dikdik": ("series", "add"), "suni": ("series", "reweight"), "grysbok": ("series", "replace"),
    "tahr": ("compartment", "add"), "goral": ("compartment", "reweight"), "chiru": ("compartment", "replace"),
    "steenbok": ("free", "add"), "kea": ("free", "reweight"), "wisent": ("free", "replace"),
}
BASES = ("wmil", "cls")


def lq_cfg(base: str, row: str, join: str) -> xview.XviewConfig:
    return xview.XviewConfig(window_mil=(base == "wmil"), seed=SEED, lq=row, lq_join=join)


def lq_kwargs(cfg: xview.XviewConfig) -> dict:
    return dict(xview_tokens=True, xv_lq=cfg.lq, xv_lq_join=cfg.lq_join, xv_lq_d=cfg.lq_d, xv_lq_heads=cfg.lq_heads,
                xv_lq_sigma_focal_mm=cfg.lq_sigma_focal_mm, xv_lq_sigma_diffuse_mm=cfg.lq_sigma_diffuse_mm,
                xv_seed=cfg.seed)


def build_pair(backbone: str, pretrained: bool, base: str, cfg: xview.XviewConfig, dev, n_meta: int = 4):
    torch.manual_seed(SEED)
    m0 = StudyNetV2(backbone=backbone, pretrained=pretrained, n_meta=n_meta, **X.base_kwargs(base))
    st0 = torch.get_rng_state()
    torch.manual_seed(SEED)
    m1 = StudyNetV2(backbone=backbone, pretrained=pretrained, n_meta=n_meta, **X.base_kwargs(base), **lq_kwargs(cfg))
    st1 = torch.get_rng_state()
    check("cpu rng state after construction == flags-off", bool(torch.equal(st0, st1)))
    s0, s1 = m0.state_dict(), m1.state_dict()
    extra = sorted(k for k in s1 if k not in s0)
    check("variant keys = base keys + xv_lq.* only", set(s0) <= set(s1) and all(k.startswith("xv_lq.") for k in extra),
          n_extra=len(extra))
    diff = [k for k in s0 if not torch.equal(s0[k], s1[k])]
    check("shared tensors bit-identical at init", not diff, first=diff[:3])
    return m0.to(dev), m1.to(dev)


def open_gate(model: StudyNetV2) -> None:
    """Run setting for the gradient test: a zero gate blocks every gradient into the block by construction."""
    with torch.no_grad():
        if model.xv_lq.join == "add":
            model.xv_lq.alpha.fill_(0.1)
        elif model.xv_lq.join == "reweight":
            model.xv_lq.beta.fill_(0.1)


def anchor_table_rows() -> list[dict]:
    rows = []
    for row in ("anchor", "compartment"):
        pos, sig, names = queries.anchor_table(row, 15.0, 40.0)
        for nm, p, s_ in zip(names, pos.tolist(), sig.tolist()):
            rows.append({"row": row, "name": nm, "U_lat_mm": p[0], "V_post_mm": p[1], "W_sup_mm": p[2], "sigma_mm": s_})
    return rows


# ---------------------------------------------------------------------------------------------------- synthetic
def mode_synthetic(a) -> None:
    augmod = __import__("importlib").import_module("rsna_baseline.train.augment")
    dev = torch.device("cpu")
    X.RESULTS["anchor_table"] = anchor_table_rows()
    tab = queries.compartment_table()
    check("compartment table: one row per finding, each with >= 1 compartment", tab.shape == (12, 7)
          and bool((tab.sum(1) >= 1).all()), table=tab.tolist())
    geom = xview.synthetic_geometry(n_studies=4, nd=20)
    C = np.random.default_rng(0).integers(0, 255, (4, 6, 24, 336, 336), dtype=np.uint8)
    sel = np.arange(4)
    present = np.ones((4, 6), bool); present[0, 2] = False
    bb = "vit_small_patch14_dinov2.lvd142m"
    k = 2
    cen = np.full((4, 6, k), -1, np.int64)
    imgs = torch.from_numpy(load_triplets(C, geom.ND, sel, k, True, np.random.default_rng(1), centres_out=cen))
    m = torch.from_numpy(present)
    mt = torch.zeros(4, 6, 4)
    y = (torch.rand(4, 12) > 0.7).float()
    w = torch.ones(4, 12)
    for name, (row, join) in ARMS.items():
        for base in BASES:
            arm = f"{name}-{base}"
            print(f"== {arm} ({row}, {join})", flush=True)
            cfg = lq_cfg(base, row, join)
            m0, m1 = build_pair(bb, False, base, cfg, dev)
            for mdl in (m0, m1):
                mdl.unfreeze_last(6)
            aux = xview.XviewAux(cfg, m1, geom, dev, 12, 6)
            prep = aux.prepare(sel, cen, None, present, k, train=True)
            m0.eval(); m1.eval()
            with torch.no_grad():
                z0 = m0(imgs, m, mt)
                z1 = m1(imgs, m, mt, xgeo=prep["model"])
            if join in ("add", "reweight"):
                check(f"{arm}: identity logits == base (eval)", bool(torch.allclose(z0, z1, atol=1e-5, rtol=0)),
                      max_abs=float((z0 - z1).abs().max()))
            else:
                check(f"{arm}: replace logits finite and differ from base", bool(torch.isfinite(z1).all())
                      and float((z0 - z1).abs().max()) > 1e-6, max_abs=float((z0 - z1).abs().max()))
            # train-mode identity with the same generator state (dropout draws must match the base)
            if join in ("add", "reweight"):
                m0.train(); m1.train()
                st = torch.get_rng_state()
                with torch.no_grad():
                    z0t = m0(imgs, m, mt)
                after0 = torch.get_rng_state()
                torch.set_rng_state(st)
                with torch.no_grad():
                    z1t = m1(imgs, m, mt, xgeo=prep["model"])
                after1 = torch.get_rng_state()
                check(f"{arm}: train-mode logits == base, same generator consumption",
                      bool(torch.allclose(z0t, z1t, atol=1e-4, rtol=0)) and bool(torch.equal(after0, after1)),
                      max_abs=float((z0t - z1t).abs().max()))
            del m0
            # run setting: one step, gradient flow
            open_gate(m1)
            first = 6
            th_run = xview.replay_affine_theta(xview.rng_snapshot(dev), 4 * 6 * k, dev, augmod).double().numpy()
            prep = aux.prepare(sel, cen, th_run, present, k, train=True)
            m1.train()
            z, ax = m1(imgs, m, mt, return_aux=True, xgeo=prep["model"])
            bce = (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * w).mean()
            terms = aux.losses(imgs, m, mt, prep, ax, y, w)
            loss = bce + sum(lam * t for t, lam in terms.values())
            loss.backward()
            blocks = [p for blk in m1.encoder.blocks[first:] for p in blk.parameters()]
            new = [p for n_, p in m1.named_parameters() if n_.startswith("xv_lq.") and p.requires_grad]
            gb, gn = xview.grad_norm(blocks), xview.grad_norm(new)
            finite = all(torch.isfinite(p.grad).all() for p in blocks + new if p.grad is not None)
            info = dict(loss=float(loss), grad_blocks=gb, grad_new=gn, n_new_params=sum(p.numel() for p in new))
            # cls + reweight cannot be tested here: a random-init encoder gives every triplet the same CLS vector
            # (measured diff 3e-4 vs norm 19.6), so re-weighting the triplet attention changes nothing by
            # construction. Its gradient / control tests run in --mode identity on pretrained weights + real data.
            informative = not (base == "cls" and join == "reweight")
            if m1.xv_lq.anchored:
                ga = float(m1.xv_lq.anchor_mm.grad.norm()) if m1.xv_lq.anchor_mm.grad is not None else 0.0
                gs = float(m1.xv_lq.log_sigma.grad.norm()) if m1.xv_lq.log_sigma.grad is not None else 0.0
                info.update(grad_anchor_mm=ga, grad_log_sigma=gs)
                check(f"{arm}: anchors and radii receive gradient" + ("" if informative else " [DEFERRED to identity]"),
                      (ga > 0 and gs > 0) or not informative, **info)
            check(f"{arm}: finite loss/grads, grad into blocks 6-11 and the query block"
                  + ("" if informative else " [DEFERRED to identity]"),
                  bool(torch.isfinite(loss)) and finite and gb > 0 and (gn > 0 or not informative), **info)
            rep = m1.xv_lq.report()
            check(f"{arm}: report has the gate / anchor keys", ("xv_lq_alpha" in rep or "xv_lq_beta" in rep
                  or join == "replace") and (not m1.xv_lq.anchored or "xv_lq_sigma_mm_mean" in rep), keys=sorted(rep)[:6])
            # eval-time controls: must change the logits at the run setting (anchored rows: coords; others: slots)
            m1.eval()
            with torch.no_grad():
                z_plain = m1(imgs, m, mt, xgeo=prep["model"])
                ctrl = "coords" if m1.xv_lq.anchored else "slots"
                m1.xv_lq.eval_shuffle = ctrl
                z_ctrl = m1(imgs, m, mt, xgeo=prep["model"])
                m1.xv_lq.eval_shuffle = ""
                z_back = m1(imgs, m, mt, xgeo=prep["model"])
            check(f"{arm}: eval control '{ctrl}' changes the logits and switches off cleanly"
                  + ("" if informative else " [DEFERRED to identity]"),
                  (float((z_plain - z_ctrl).abs().max()) > 1e-6 or not informative)
                  and bool(torch.allclose(z_plain, z_back, atol=1e-6)),
                  max_abs_ctrl=float((z_plain - z_ctrl).abs().max()))
            del m1, aux, ax


# ---------------------------------------------------------------------------------------------------- identity
def mode_identity(a) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fb = X.first_batch(a.fold, dev)
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", fb["uids"], fb["M"], fb["ND"], SEED)
    present = fb["m"].cpu().numpy()
    bb = "vit_base_patch14_dinov2.lvd142m"
    cuda = dev.type == "cuda"
    imgs, m, mt = fb["imgs"], fb["m"], fb["mt"]
    for name, (row, join) in ARMS.items():
        for base in BASES:
            arm = f"{name}-{base}"
            print(f"== {arm} ({row}, {join})", flush=True)
            cfg = lq_cfg(base, row, join)
            m0, m1 = build_pair(bb, True, base, cfg, dev, n_meta=fb["META"].shape[-1])
            m0.unfreeze_last(6); m1.unfreeze_last(6)
            aux = xview.XviewAux(cfg, m1, geom, dev, 12, 6)
            prep = aux.prepare(fb["sel"], fb["cen"], fb["theta"], present, 4, train=True)
            m0.eval(); m1.eval()
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                z0, z1 = m0(imgs, m, mt), m1(imgs, m, mt, xgeo=prep["model"])
            if join == "replace":
                check(f"{arm}: replace logits finite (eval fp32)", bool(torch.isfinite(z1).all()),
                      max_abs_vs_base=float((z0.float() - z1.float()).abs().max()))
            else:
                check(f"{arm}: eval fp32 logits == base", bool(torch.allclose(z0.float(), z1.float(), atol=1e-5, rtol=0)),
                      max_abs=float((z0.float() - z1.float()).abs().max()))
                m0.train(); m1.train()
                st = xview.rng_snapshot(dev)
                with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
                    z0t = m0(imgs, m, mt)
                after0 = xview.rng_snapshot(dev)
                (torch.cuda.set_rng_state(st, dev) if cuda else torch.set_rng_state(st))
                with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
                    z1t = m1(imgs, m, mt, xgeo=prep["model"])
                after1 = xview.rng_snapshot(dev)
                # cls + reweight pools one vector PER LABEL through proj/meta in fp16 under autocast: same maths,
                # different reduction order, measured 2.6e-4 (its fp32 eval identity holds at 1e-5). 1e-3 there.
                tol = 1e-3 if (base == "cls" and join == "reweight") else 1e-4
                check(f"{arm}: train-mode logits == base (same generator state, fp16 atol {tol})",
                      bool(torch.allclose(z0t.float(), z1t.float(), atol=tol, rtol=0)),
                      max_abs=float((z0t.float() - z1t.float()).abs().max()))
                check(f"{arm}: generator consumption == base", bool(torch.equal(after0, after1)))
            del m0
            # gradient flow on PRETRAINED weights + the real batch (the synthetic mode cannot test cls + reweight)
            open_gate(m1)
            m1.train()
            with torch.autocast("cuda", enabled=cuda):
                z, ax = m1(imgs, m, mt, return_aux=True, xgeo=prep["model"])
                loss = (F.binary_cross_entropy_with_logits(z.float(), fb["y"], reduction="none") * fb["w"]).mean()
            loss.backward()
            blocks = [p for blk in m1.encoder.blocks[6:] for p in blk.parameters()]
            new = [p for n_, p in m1.named_parameters() if n_.startswith("xv_lq.") and p.requires_grad]
            gb, gn = xview.grad_norm(blocks), xview.grad_norm(new)
            info = dict(loss=float(loss), grad_blocks=gb, grad_new=gn)
            if m1.xv_lq.anchored:
                info.update(grad_anchor_mm=float(m1.xv_lq.anchor_mm.grad.norm()),
                            grad_log_sigma=float(m1.xv_lq.log_sigma.grad.norm()))
            check(f"{arm}: pretrained real-batch step: finite, grad into blocks 6-11 and the query block"
                  + (", anchors + radii" if m1.xv_lq.anchored else ""),
                  bool(torch.isfinite(loss)) and gb > 0 and gn > 1e-6
                  and (not m1.xv_lq.anchored or (info["grad_anchor_mm"] > 0 and info["grad_log_sigma"] > 0)), **info)
            m1.zero_grad(set_to_none=True)
            m1.eval()
            ctrl = "coords" if m1.xv_lq.anchored else "slots"
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                z_plain = m1(imgs, m, mt, xgeo=prep["model"])
                m1.xv_lq.eval_shuffle = ctrl
                z_ctrl = m1(imgs, m, mt, xgeo=prep["model"])
                m1.xv_lq.eval_shuffle = ""
            check(f"{arm}: eval control '{ctrl}' changes the logits (gate open)",
                  float((z_plain - z_ctrl).abs().max()) > 1e-6, max_abs_ctrl=float((z_plain - z_ctrl).abs().max()))
            del m1, aux, ax, z, loss
            if cuda:
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- gpu batch
def mode_gpu_batch(a) -> None:
    import subprocess
    if not torch.cuda.is_available():
        raise SystemExit("--mode gpu-batch needs CUDA")
    dev = torch.device("cuda")
    fb = X.first_batch(a.fold, dev)
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", fb["uids"], fb["M"], fb["ND"], SEED)
    present = fb["m"].cpu().numpy()
    bb = "vit_base_patch14_dinov2.lvd142m"
    runs = [("base-wmil", "wmil", None), ("base-cls", "cls", None)]
    runs += [(f"{n}-{b}", b, (r, j)) for n, (r, j) in ARMS.items() for b in BASES]
    X.RESULTS["gpu_batch"] = []
    for name, base, rj in runs:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        cfg = lq_cfg(base, *rj) if rj else None
        torch.manual_seed(SEED)
        model = StudyNetV2(backbone=bb, pretrained=True, n_meta=fb["META"].shape[-1], **X.base_kwargs(base),
                           **(lq_kwargs(cfg) if cfg else {})).to(dev)
        model.unfreeze_last(6)
        aux = xview.XviewAux(cfg, model, geom, dev, 12, 6) if cfg else None
        if cfg:
            open_gate(model)
        groups = model.param_groups(8e-6, 1e-3)
        opt = torch.optim.AdamW(groups)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        torch.cuda.synchronize(); t0 = time.time()
        prep = aux.prepare(fb["sel"], fb["cen"], fb["theta"], present, 4, train=True) if aux else None
        t_geo = time.time() - t0
        with torch.autocast("cuda"):
            z = model(fb["imgs"], fb["m"], fb["mt"], xgeo=prep["model"]) if aux else model(fb["imgs"], fb["m"], fb["mt"])
            loss = (F.binary_cross_entropy_with_logits(z, fb["y"], reduction="none") * fb["w"]).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().splitlines()[0]
        row = {"run": name, "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "nvidia_smi_used_mib": int(smi), "step_s": round(time.time() - t0, 3), "geometry_s": round(t_geo, 3),
               "loss": float(loss)}
        X.RESULTS["gpu_batch"].append(row)
        print(row, flush=True)
        check(f"{name}: finite step", bool(np.isfinite(row["loss"])))
        del model, opt, aux, prep, z, loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["synthetic", "identity", "gpu-batch"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    X.RESULTS["mode"] = a.mode
    ok = True
    try:
        {"synthetic": mode_synthetic, "identity": mode_identity, "gpu-batch": mode_gpu_batch}[a.mode](a)
    except X.CheckFailed as exc:
        ok = False
        X.RESULTS["failed"] = str(exc)
    X.RESULTS["ok"] = ok
    a.out.write_text(json.dumps(X.RESULTS, indent=1, default=str))
    print(f"{'PASS' if ok else 'FAIL'} -> {a.out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
