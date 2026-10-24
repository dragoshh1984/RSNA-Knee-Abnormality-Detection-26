"""Step 0 of NEXT_STEPS_xview_pairs.md: plumbing + identity checks for every xview GPU arm. WRITTEN, NOT RUN.

Run only through `outputs/xview/queue_smoke.sh` after the user's signal. Each mode writes one JSON and exits non-zero
on the first failed assertion (the JSON still records everything measured up to it).

  --mode synthetic     CPU, no data: affine-theta replay == augment (bit); `centres_out` leaves the generator
                       untouched; geometry round trip; neighbour-index sanity; for every arm on a random-init
                       DINOv2-S: flags-off RNG / shared tensors identical, identity setting reproduces the base
                       logits, one training step gives finite, non-zero gradients into the new modules AND blocks 6-11.
  --mode coords        CPU, real cache + manifest: `xview.batch_geometry` (k6, no augment) == lift3d S9 chain
                       (`window_coords.window_to_dicom` -> `pixel_to_patient` -> study frame) AND the token-pair
                       dump's DICOM slice rule (`scripts/xview_common.k6_triplets_dicom`). Both must agree.
  --mode identity      real first fold-0 training batch, pretrained DINOv2-B, both bases, each arm at its identity
                       setting; plus flags-off loads of the two control checkpoints reproduce recorded predictions.
  --mode gpu-batch     one full optimizer step per GPU config: peak memory, seconds.
  --mode index-timing  CPU geometry + neighbour-index build time on real studies.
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

from dualstage import xview  # noqa: E402
from dualstage.v2data import load_triplets, triplet_centres  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402

SEED = 2026
RESULTS: dict = {}


class CheckFailed(RuntimeError):
    pass


def check(name: str, ok: bool, **info) -> None:
    RESULTS.setdefault("checks", []).append({"name": name, "ok": bool(ok), **info})
    print(f"  [{'OK' if ok else 'FAIL'}] {name} {json.dumps(info, default=str)}", flush=True)
    if not ok:
        raise CheckFailed(name)


# Arms at their IDENTITY setting (step-0 equality with the base) and at their RUN setting (gradient flow).
# (name, base "wmil"|"cls", XviewConfig overrides at identity, overrides at run setting)
ARMS = [
    ("tamandua-wmil", "wmil", dict(tamandua_on=True, tamandua=0.0), dict(tamandua_on=True, tamandua=0.3)),
    ("tamandua-wmil-shift", "wmil", dict(tamandua_on=True, tamandua=0.0, tamandua_shift_mm=18.0),
     dict(tamandua_on=True, tamandua=0.3, tamandua_shift_mm=18.0)),
    ("banteng-cls", "cls", dict(aux_head_on=True, aux_head=0.0), dict(aux_head_on=True, aux_head=0.5)),
    ("tamandua-cls", "cls", dict(aux_head_on=True, aux_head=0.0, tamandua_on=True, tamandua=0.0),
     dict(aux_head_on=True, aux_head=0.5, tamandua_on=True, tamandua=0.3)),
    ("kiang-wmil", "wmil", dict(kiang=True, res_init=0.0), dict(kiang=True, res_init=0.1)),
    ("kiang-cls", "cls", dict(kiang=True, res_init=0.0), dict(kiang=True, res_init=0.1)),
    ("bettong-wmil", "wmil", dict(kiang=True, geometry="partner", res_init=0.0),
     dict(kiang=True, geometry="partner", res_init=0.1)),
    ("bettong-cls", "cls", dict(kiang=True, geometry="partner", res_init=0.0),
     dict(kiang=True, geometry="partner", res_init=0.1)),
    ("jerboa-wmil", "wmil", dict(jerboa=True, res_init=0.0), dict(jerboa=True, res_init=0.1)),
    ("jerboa-cls", "cls", dict(jerboa=True, res_init=0.0), dict(jerboa=True, res_init=0.1)),
    ("hellbender-wmil", "wmil", dict(hellbender=True), dict(hellbender=True)),     # identity: join off
    ("hellbender-cls", "cls", dict(hellbender=True), dict(hellbender=True)),       # identity: zero head_ext
    ("kowari-wmil", "wmil", dict(kowari_on=True, kowari=0.0, anchor_mu=0.0), dict(kowari_on=True, kowari=0.2)),
    ("kowari-cls", "cls", dict(kowari_on=True, kowari=0.0, anchor_mu=0.0), dict(kowari_on=True, kowari=0.2)),
    ("ringtail-wmil", "wmil", dict(ringtail_on=True, ringtail=0.0, anchor_mu=0.0), dict(ringtail_on=True, ringtail=0.1)),
    ("ringtail-cls", "cls", dict(ringtail_on=True, ringtail=0.0, anchor_mu=0.0), dict(ringtail_on=True, ringtail=0.1)),
]


def base_kwargs(base: str) -> dict:
    return dict(window_mil=True, window_head="mlp", window_topk=32) if base == "wmil" else dict(window_mil=False)


def model_kwargs(cfg: xview.XviewConfig) -> dict:
    return dict(xview_tokens=True, xv_kiang=cfg.kiang, xv_jerboa=cfg.jerboa, xv_hellbender=cfg.hellbender,
                xv_res_init=cfg.res_init, xv_hb_anchors=cfg.hb_anchors, xv_hb_topk=cfg.hb_topk, xv_seed=cfg.seed)


def build_pair(backbone: str, pretrained: bool, base: str, cfg: xview.XviewConfig, dev, n_meta: int = 4):
    """Base (flags off) and variant from the same seed; asserts the invariants that need no forward pass."""
    torch.manual_seed(SEED)
    m0 = StudyNetV2(backbone=backbone, pretrained=pretrained, n_meta=n_meta, **base_kwargs(base))
    st0 = torch.get_rng_state()
    torch.manual_seed(SEED)
    m1 = StudyNetV2(backbone=backbone, pretrained=pretrained, n_meta=n_meta, **base_kwargs(base), **model_kwargs(cfg))
    st1 = torch.get_rng_state()
    check("cpu rng state after construction == flags-off", bool(torch.equal(st0, st1)))
    s0, s1 = m0.state_dict(), m1.state_dict()
    extra = sorted(k for k in s1 if k not in s0)
    check("variant keys = base keys + xv_* only", set(s0) <= set(s1) and all(k.startswith("xv_") for k in extra),
          n_extra=len(extra))
    diff = [k for k in s0 if not torch.equal(s0[k], s1[k])]
    check("shared tensors bit-identical at init", not diff, first=diff[:3])
    return m0.to(dev), m1.to(dev)


# ---------------------------------------------------------------------------------------------------- synthetic
def mode_synthetic(a) -> None:
    augmod = __import__("importlib").import_module("rsna_baseline.train.augment")
    dev = torch.device("cpu")
    # 1. theta replay reproduces augment bit for bit, and leaves the generator where augment left it
    torch.manual_seed(7)
    imgs = torch.randint(0, 255, (2, 6, 2, 3, 96, 96), dtype=torch.uint8)
    state = xview.rng_snapshot(dev)
    out = augmod.augment(imgs.reshape(-1, 3, 96, 96)).reshape(imgs.shape)
    after = torch.get_rng_state()
    n = imgs.shape[0] * imgs.shape[1] * imgs.shape[2]
    theta = xview.replay_affine_theta(state, n, dev, augmod)
    check("replay leaves generator state unchanged", bool(torch.equal(after, torch.get_rng_state())))
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        for _ in range(4):
            torch.rand(n)
        scale = 1.0 + (torch.rand(n, 1, 1, 1) - 0.5) * 2 * augmod.AUG_INTENSITY
    x = imgs.reshape(-1, 3, 96, 96).float()
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), mode="bilinear",
                      padding_mode="border", align_corners=False)
    rebuilt = (x * scale).clamp(0, 255).to(torch.uint8).reshape(imgs.shape)
    check("replayed theta rebuilds augment output bit-exactly", bool(torch.equal(rebuilt, out)))

    # 2. centres_out consumes the numpy generator exactly as without it
    geom = xview.synthetic_geometry(n_studies=4, nd=20)
    C = np.random.default_rng(0).integers(0, 255, (4, 6, 24, 336, 336), dtype=np.uint8)
    sel = np.arange(4)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    cen = np.full((4, 6, 4), -1, np.int64)
    p1 = load_triplets(C, geom.ND, sel, 4, True, r1)
    p2 = load_triplets(C, geom.ND, sel, 4, True, r2, centres_out=cen)
    check("centres_out: same pixels and same generator state", bool(np.array_equal(p1, p2))
          and r1.bit_generator.state == r2.bit_generator.state)

    # 3. geometry round trip (no augment and random augment) + neighbour sanity
    th_np = xview.replay_affine_theta(xview.rng_snapshot(dev), 4 * 6 * 4, dev, augmod).double().numpy()
    present = np.ones((4, 6), bool); present[0, 2] = False                      # a dropped slot
    for tag, th in (("identity", None), ("augmented", th_np)):
        g = geom.batch_geometry(sel, cen, th, present, 4)
        ids = torch.nonzero(g.ok).squeeze(1)
        back = xview.project_to_token(g, ids // g.W, g.xyz[ids])
        frac = float((back == ids).float().mean())
        check(f"token -> mm -> token round trip ({tag})", frac >= 0.98, frac=frac, n_ok=int(ids.numel()))
        nbr = xview.neighbour_index(g, 8.0, 16, slab_only=False)
        q = torch.nonzero((nbr >= 0).any(1)).squeeze(1)
        nb = nbr[q]
        v = nb >= 0
        same_series = ((nb // g.W) == (q // g.W)[:, None]) & v
        same_study = (g.study[(nb.clamp_min(0) // g.W)] == g.study[q // g.W][:, None]) | ~v
        check(f"neighbours: other series, same study ({tag})", not bool(same_series.any()) and bool(same_study.all()),
              frac_with_nbr=float(q.numel() / max(1, int(g.ok.sum()))))
    RESULTS["geometry_ok"] = True

    # 4. every arm: invariants, identity, one training step with gradient flow (random-init DINOv2-S, CPU)
    bb = "vit_small_patch14_dinov2.lvd142m"
    k = 2
    cen = np.full((4, 6, k), -1, np.int64)
    imgs = torch.from_numpy(load_triplets(C, geom.ND, sel, k, True, np.random.default_rng(1), centres_out=cen))
    m = torch.from_numpy(present)
    mt = torch.zeros(4, 6, 4)
    y = (torch.rand(4, 12) > 0.7).float()
    w = torch.ones(4, 12)
    for name, base, ident, run in ARMS:
        print(f"== {name}", flush=True)
        cfg = xview.XviewConfig(window_mil=(base == "wmil"), seed=SEED, hb_anchors=64, **ident)
        m0, m1 = build_pair(bb, False, base, cfg, dev)
        for mdl in (m0, m1):
            mdl.unfreeze_last(6)
        if cfg.hellbender:
            m1.xv_hb.anchor_mm.copy_(torch.from_numpy(geom.anchor_positions(np.arange(4), 64, 3)))
            if base == "wmil":
                m1.xv_hb.join = False
        aux = xview.XviewAux(cfg, m1, geom, dev, 12, 6)
        prep = aux.prepare(sel, cen, None, present, k, train=True)
        m0.eval(); m1.eval()
        with torch.no_grad():
            z0 = m0(imgs, m, mt)
            z1 = m1(imgs, m, mt, xgeo=prep["model"])
        check(f"{name}: identity logits == base (eval)", bool(torch.allclose(z0, z1, atol=1e-5, rtol=0)),
              max_abs=float((z0 - z1).abs().max()))
        del m0
        # run setting: one step
        cfg_r = xview.XviewConfig(window_mil=(base == "wmil"), seed=SEED, hb_anchors=64, **run)
        torch.manual_seed(SEED)
        mr = StudyNetV2(backbone=bb, pretrained=False, n_meta=4, **base_kwargs(base), **model_kwargs(cfg_r))
        mr.unfreeze_last(6)
        first = len(mr.encoder.blocks) - 6
        if cfg_r.needs_anchor:
            mr._xv_pre_block = first
        if cfg_r.hellbender:
            mr.xv_hb.anchor_mm.copy_(m1.xv_hb.anchor_mm)
            if base == "cls":
                torch.nn.init.normal_(mr.xv_hb.head_ext.weight, std=0.02)   # zero-init would block the gradient test
        aux = xview.XviewAux(cfg_r, mr, geom, dev, 12, first)
        th_run = xview.replay_affine_theta(xview.rng_snapshot(dev), 4 * 6 * k, dev, augmod).double().numpy()
        prep = aux.prepare(sel, cen, th_run, present, k, train=True)
        mr.train()
        want_tok = cfg_r.needs_tokens or cfg_r.tamandua_on
        z, ax = mr(imgs, m, mt, return_aux=True, return_tokens=want_tok, xgeo=prep["model"])
        bce = (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * w).mean()
        terms = aux.losses(imgs, m, mt, prep, ax, y, w)
        loss = bce + sum(lam * t for t, lam in terms.values())
        loss.backward()
        blocks = [p for blk in mr.encoder.blocks[first:] for p in blk.parameters()]
        new = [p for n_, p in mr.named_parameters() if n_.startswith("xv_") and p.requires_grad] \
            + list(aux.modules.parameters())
        gb, gn = xview.grad_norm(blocks), xview.grad_norm(new)
        finite = all(torch.isfinite(p.grad).all() for p in blocks + new if p.grad is not None)
        check(f"{name}: finite loss/grads, grad into blocks 6-11 and new modules", bool(torch.isfinite(loss)) and finite
              and gb > 0 and (gn > 0 or not new), loss=float(loss), terms={t: float(v[0]) for t, v in terms.items()},
              grad_blocks=gb, grad_new=gn)
        del mr, m1, aux


# ---------------------------------------------------------------------------------------------------- coords
def load_real(cache=None):
    from dualstage import cache_memmap
    from dualstage.v2data import normalise_meta
    cache = PROJECT / "cache" / "dualstage_24sl_336px" if cache is None else cache
    uids, C, M = cache_memmap.load(cache)
    ND = np.load(cache / "n_distinct.npy")
    META = normalise_meta(np.load(cache / "slot_meta.npy"), M)
    return cache, uids, C, M, ND, META


def mode_coords(a) -> None:
    from lift3d import manifest as lman
    from lift3d.lift import SLOT_NAMES, study_frame
    from lift3d.window_coords import window_to_dicom
    import xview_common as XC

    _, uids, C, M, ND, _ = load_real()
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, SEED)
    man = lman.load(PROJECT / "cache" / "lift3d_manifest")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(uids), a.n_studies, replace=False)
    worst_mm, worst_slice, n_series, n_right = 0.0, 0, 0, 0
    for i in pick:
        series, frame, dropped = study_frame(man, uids[i])
        present = (M[i:i + 1] > 0.5)
        cen = np.full((1, 6, 6), -1, np.int64)
        for s in range(6):
            if present[0, s]:
                cen[0, s] = triplet_centres(int(ND[i, s]), 6, False, None)
        g = geom.batch_geometry(np.array([i]), cen, None, present, 6)
        fr = xview.StudyFrame(np.asarray(frame.centre, float), np.asarray(frame.axes, float), frame.side == "R")
        n_right += int(frame.side == "R")
        order = [s for s in range(6) if present[0, s]]
        for n, s in enumerate(order):
            name = SLOT_NAMES[s]
            if name not in series:
                continue
            ss = series[name]
            band = man.band_idx[ss.series_idx]
            wv = np.arange(6 * 576)
            d, row, col, _ = window_to_dicom(ss, band, int(ND[i, s]), wv, 6)
            ref = fr.points(ss.geom.pixel_to_patient(np.asarray(d, np.int64), row, col))
            got = g.xyz[n * g.W:(n + 1) * g.W].double().numpy()
            worst_mm = max(worst_mm, float(np.abs(got - ref).max()))
            dump_rule = XC.k6_triplets_dicom(band, ss.side, ss.plane, int(ND[i, s]), ss.n_slices)[:, 1]
            worst_slice = max(worst_slice, int(np.abs(dump_rule - np.asarray(d).reshape(6, 576)[:, 0]).max()))
            n_series += 1
    check("xview coords == lift3d S9 window_to_dicom -> pixel_to_patient (mm)", worst_mm <= 1e-3,
          worst_mm=worst_mm, n_series=n_series, n_right_studies=n_right)
    check("xview centre DICOM slice == token-pair dump rule (xview_common.k6_triplets_dicom)", worst_slice == 0,
          n_series=n_series)


# ---------------------------------------------------------------------------------------------------- identity
TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def first_batch(fold: int, dev: torch.device):
    """The trainer's first fold-`fold` training step inputs: same kept set, same permutation, same `_RNG` draws,
    augment + replayed theta, slot dropout. -> dict."""
    import pandas as pd
    import train_v2_folds as T
    from dualstage import config as dcfg
    from dualstage.data import drop_slots, load_targets

    _, uids, C, M, ND, META = load_real()
    Y, W, _ = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    keep = W.sum(1) > 0
    tr = np.array([i for i in np.where(folds != fold)[0] if keep[i]])
    va = np.array([i for i in np.where(folds == fold)[0] if keep[i]])
    sel = np.sort(np.random.RandomState(SEED).permutation(tr)[:4])       # == np.random.seed(seed); permutation(tr)
    cen = np.full((4, 6, 4), -1, np.int64)
    imgs = torch.from_numpy(load_triplets(C, ND, sel, 4, True, np.random.default_rng(SEED), centres_out=cen)).to(dev)
    torch.manual_seed(SEED)
    state = xview.rng_snapshot(dev)
    sh = imgs.shape
    imgs = T.affine_augment(imgs.reshape(-1, *sh[-3:])).reshape(sh)
    theta = xview.replay_affine_theta(state, sh[0] * sh[1] * sh[2], dev, T._augmod).cpu().double().numpy()
    m = drop_slots(torch.from_numpy(M[sel]).to(dev), dcfg.SLOT_DROP_P).bool()
    return dict(uids=uids, C=C, M=M, ND=ND, META=META, tr=tr, va=va, sel=sel, cen=cen, imgs=imgs, theta=theta, m=m,
                mt=torch.from_numpy(META[sel]).to(dev), y=torch.from_numpy(Y[sel]).to(dev),
                w=torch.from_numpy(W[sel]).to(dev))


def setup_variant(model, cfg, geom, fb, dev, identity: bool):
    first = len(model.encoder.blocks) - 6
    if cfg.needs_anchor:
        model._xv_pre_block = first
    if cfg.hellbender:
        model.xv_hb.anchor_mm.copy_(torch.from_numpy(geom.anchor_positions(fb["tr"], cfg.hb_anchors, cfg.hb_stride)).to(dev))
        if identity and cfg.window_mil:
            model.xv_hb.join = False
    return xview.XviewAux(cfg, model, geom, dev, 12, first), first


def mode_identity(a) -> None:
    import pandas as pd
    import train_v2_folds as T

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fb = first_batch(a.fold, dev)
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", fb["uids"], fb["M"], fb["ND"], SEED)
    present = fb["m"].cpu().numpy()
    bb = "vit_base_patch14_dinov2.lvd142m"
    cuda = dev.type == "cuda"
    for name, base, ident, _ in ARMS:
        print(f"== {name}", flush=True)
        cfg = xview.XviewConfig(window_mil=(base == "wmil"), seed=SEED, **ident)
        m0, m1 = build_pair(bb, True, base, cfg, dev)
        m0.unfreeze_last(6); m1.unfreeze_last(6)
        aux, _ = setup_variant(m1, cfg, geom, fb, dev, identity=True)
        prep = aux.prepare(fb["sel"], fb["cen"], fb["theta"], present, 4, train=True)
        imgs, m, mt, y, w = fb["imgs"], fb["m"], fb["mt"], fb["y"], fb["w"]
        m0.eval(); m1.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            z0, z1 = m0(imgs, m, mt), m1(imgs, m, mt, xgeo=prep["model"])
        check(f"{name}: eval fp32 logits == base", bool(torch.allclose(z0.float(), z1.float(), atol=1e-5, rtol=0)),
              max_abs=float((z0.float() - z1.float()).abs().max()))
        m0.train(); m1.train()
        st = xview.rng_snapshot(dev)
        with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
            z0t = m0(imgs, m, mt)
        after0 = xview.rng_snapshot(dev)
        (torch.cuda.set_rng_state(st, dev) if cuda else torch.set_rng_state(st))
        with torch.autocast("cuda", enabled=cuda):
            want_tok = cfg.needs_tokens or cfg.tamandua_on
            z1t, ax = m1(imgs, m, mt, return_aux=True, return_tokens=want_tok, xgeo=prep["model"])
            bce = (F.binary_cross_entropy_with_logits(z1t, y, reduction="none") * w).mean()
            terms = aux.losses(imgs, m, mt, prep, ax, y, w)
            loss = bce + sum(lam * t for t, lam in terms.values())
        after1 = xview.rng_snapshot(dev)
        check(f"{name}: train-mode logits == base (same generator state)",
              bool(torch.allclose(z0t.float(), z1t.float(), atol=1e-4, rtol=0)),
              max_abs=float((z0t.float() - z1t.float()).abs().max()))
        check(f"{name}: generator consumption == base", bool(torch.equal(after0, after1)))
        check(f"{name}: loss == BCE at the identity setting", abs(float(loss - bce)) <= 1e-7,
              terms={t: float(v[0]) for t, v in terms.items()})
        del m0, m1, aux, ax
        if cuda:
            torch.cuda.empty_cache()
    for run, base in (("wmil-mlp-cv5", "wmil"), ("v2-dinobase-frozen6", "cls")):
        torch.manual_seed(SEED)
        mdl = StudyNetV2(backbone=bb, pretrained=False, n_meta=fb["META"].shape[-1], **base_kwargs(base)).to(dev)
        ck = torch.load(PROJECT / "models" / run / "fold0" / "best.pt", map_location="cpu", weights_only=False)
        mdl.load_state_dict(ck["model"], strict=True)
        rec = pd.read_csv(PROJECT / "models" / run / "fold0" / "preds_val.csv").head(a.check_recorded)
        pos = {u: i for i, u in enumerate(fb["uids"])}
        idx = np.array([pos[u] for u in rec["StudyInstanceUID"]])
        pv, _ = T.predict(mdl, fb["C"], fb["ND"], fb["META"], fb["M"], idx, dev, 4, 6)
        diff = float(np.abs(pv - rec[[f"pred__{t}" for t in TARGETS]].to_numpy()).max())
        check(f"flags-off {run} fold0 best.pt loads strictly and reproduces recorded preds", diff <= 1e-4,
              max_abs=diff, n=len(idx))
        del mdl


# ---------------------------------------------------------------------------------------------------- gpu batch
def mode_gpu_batch(a) -> None:
    import subprocess
    if not torch.cuda.is_available():
        raise SystemExit("--mode gpu-batch needs CUDA")
    dev = torch.device("cuda")
    fb = first_batch(a.fold, dev)
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", fb["uids"], fb["M"], fb["ND"], SEED)
    present = fb["m"].cpu().numpy()
    bb = "vit_base_patch14_dinov2.lvd142m"
    runs = [("base-wmil", "wmil", None), ("base-cls", "cls", None)] + [(n, b, r) for n, b, _, r in ARMS]
    RESULTS["gpu_batch"] = []
    for name, base, over in runs:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        cfg = xview.XviewConfig(window_mil=(base == "wmil"), seed=SEED, **over) if over else None
        torch.manual_seed(SEED)
        model = StudyNetV2(backbone=bb, pretrained=True, n_meta=4, **base_kwargs(base),
                           **(model_kwargs(cfg) if cfg else {})).to(dev)
        model.unfreeze_last(6)
        aux = setup_variant(model, cfg, geom, fb, dev, identity=False)[0] if cfg else None
        groups = model.param_groups(8e-6, 1e-3, **({"lr_xview": cfg.lr} if cfg else {}))
        if aux is not None:
            groups += aux.param_groups(1e-3, 0.05)
        opt = torch.optim.AdamW(groups)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        torch.cuda.synchronize(); t0 = time.time()
        prep = aux.prepare(fb["sel"], fb["cen"], fb["theta"], present, 4, train=True) if aux else None
        t_geo = time.time() - t0
        with torch.autocast("cuda"):
            if aux:
                z, ax = model(fb["imgs"], fb["m"], fb["mt"], return_aux=True,
                              return_tokens=cfg.needs_tokens or cfg.tamandua_on, xgeo=prep["model"])
            else:
                z, ax = model(fb["imgs"], fb["m"], fb["mt"]), {}
            loss = (F.binary_cross_entropy_with_logits(z, fb["y"], reduction="none") * fb["w"]).mean()
            if aux:
                loss = loss + sum(lam * t for t, lam in aux.losses(fb["imgs"], fb["m"], fb["mt"], prep, ax,
                                                                   fb["y"], fb["w"]).values())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        if aux:
            aux.after_step()
        torch.cuda.synchronize()
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().splitlines()[0]
        row = {"run": name, "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "nvidia_smi_used_mib": int(smi), "step_s": round(time.time() - t0, 3), "geometry_s": round(t_geo, 3),
               "loss": float(loss)}
        RESULTS["gpu_batch"].append(row)
        print(row, flush=True)
        check(f"{name}: finite step", bool(np.isfinite(row["loss"])))
        del model, opt, aux, prep, ax, z, loss


# ---------------------------------------------------------------------------------------------------- timing
def mode_index_timing(a) -> None:
    import importlib
    augmod = importlib.import_module("rsna_baseline.train.augment")
    cpu = torch.device("cpu")
    _, uids, C, M, ND, _ = load_real()
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, SEED)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(uids), a.n_studies, replace=False)
    anchors = torch.from_numpy(geom.anchor_positions(pick, 256, 3))
    gen = torch.Generator().manual_seed(0)
    rows = []
    for b0 in range(0, len(pick) - 3, 4):
        sel = np.sort(pick[b0:b0 + 4])
        present = M[sel] > 0.5
        for k, jitter in ((4, True), (6, False)):
            cen = np.full((4, 6, k), -1, np.int64)
            for bi, i in enumerate(sel):
                for s in range(6):
                    if present[bi, s]:
                        cen[bi, s] = triplet_centres(int(ND[i, s]), k, jitter, rng)
            th = xview.replay_affine_theta(xview.rng_snapshot(cpu), 4 * 6 * k, cpu, augmod).double().numpy() \
                if jitter else None
            t = [time.perf_counter()]
            g = geom.batch_geometry(sel, cen, th, present, k); t.append(time.perf_counter())
            nk = xview.neighbour_index(g, 8.0, 16, slab_only=False); t.append(time.perf_counter())
            nt = xview.neighbour_index(g, 5.4, 16, slab_only=True); t.append(time.perf_counter())
            xview.sample_ringtail(g, 512, 4.5, gen); t.append(time.perf_counter())
            xview.anchor_projection(g, anchors); t.append(time.perf_counter())
            okm = g.ok
            rows.append({"k": k, "geometry_ms": 1e3 * (t[1] - t[0]), "kiang_ms": 1e3 * (t[2] - t[1]),
                         "tamandua_ms": 1e3 * (t[3] - t[2]), "ringtail_ms": 1e3 * (t[4] - t[3]),
                         "hellbender_ms": 1e3 * (t[5] - t[4]), "frac_ok": float(okm.float().mean()),
                         "frac_nbr_kiang": float((nk[okm] >= 0).any(1).float().mean()),
                         "frac_nbr_tamandua": float((nt[okm] >= 0).any(1).float().mean()),
                         "mean_nbr_kiang": float((nk[okm] >= 0).sum(1).float().mean())})
    summ = {}
    for k in (4, 6):
        rk = [r for r in rows if r["k"] == k]
        summ[f"k{k}"] = {key: {"median": float(np.median([r[key] for r in rk])),
                               "p95": float(np.percentile([r[key] for r in rk], 95))}
                         for key in rk[0] if key != "k"}
    RESULTS["timing"] = summ
    med = summ["k4"]["geometry_ms"]["median"] + summ["k4"]["kiang_ms"]["median"]
    check("geometry + kiang index median <= 150 ms per batch of 4 at k_train 4", med <= 150.0, median_ms=med)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["synthetic", "coords", "identity", "gpu-batch", "index-timing"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-studies", type=int, default=200)
    ap.add_argument("--check-recorded", type=int, default=40)
    a = ap.parse_args()
    fn = {"synthetic": mode_synthetic, "coords": mode_coords, "identity": mode_identity,
          "gpu-batch": mode_gpu_batch, "index-timing": mode_index_timing}[a.mode]
    RESULTS.update(mode=a.mode, started=time.strftime("%F %T"))
    t0, status = time.time(), 0
    try:
        fn(a)
    except CheckFailed as exc:
        status, RESULTS["failed"] = 1, str(exc)
    finally:
        RESULTS["seconds"] = round(time.time() - t0, 1)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(RESULTS, indent=1, default=str))
    print(f"{a.mode}: {'PASS' if status == 0 else 'FAIL ' + RESULTS['failed']} -> {a.out}")
    sys.exit(status)


if __name__ == "__main__":
    main()
