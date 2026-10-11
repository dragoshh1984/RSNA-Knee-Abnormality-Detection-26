"""CPU smoke tests for the grouped series adapters and the every-series path (NEXT_STEPS_series_adapters.md §4.7).

  1  step-0 identity: with adapters on, logits equal the adapter-free model's (zebu: slot tags; tapeti: series tags)
  2  gradients with activation checkpointing ON equal gradients with it OFF, production flags (tapeti: series
     tags + anchored queries + factor-LoRA r8 a16 on the last 9 blocks), every trainable parameter
  3  after 20 optimizer steps ||B|| > 0 for all six adapter groups (3 plane + 3 contrast), tapeti param groups
  4  (real data; needs the READY series cache + the every-series manifest) the study with the most series runs
     through the trainer's train path (cap 8, geometry with column keys, forward + backward) and eval path (all
     series, no cap)
  5  cell-mean readout weights on a worked example

Not a training run: random inputs (1-3), K=1-2 triplets, pretrained DINOv2-B on CPU. Exit code 1 on any failure.

Usage:
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH=src uv run python scripts/series_adapters_smoke.py \
      [--real-cache cache/dualstage_allseries_336px --manifest cache/lift3d_manifest_allseries]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import copy  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dualstage.v2model import StudyNetV2  # noqa: E402

BACKBONE = "vit_base_patch14_dinov2.lvd142m"
SLOT_NAMES = ["SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS", "SAG_FLUID_NOFS", "COR_T1", "SAG_T1"]
FAIL: list[str] = []


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name: str, ok: bool, detail: str) -> None:
    log(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAIL.append(name)


def build(series: bool, seed: int = 2026) -> StudyNetV2:
    """zorse's model: DINOv2-B, meta, CLS readout + anchored queries (join add), last 9 blocks trainable."""
    torch.manual_seed(seed)
    m = StudyNetV2(backbone=BACKBONE, use_meta=True, n_meta=4, xview_tokens=True, xv_lq="anchor", xv_lq_join="add",
                   **({"series_tags": True} if series else {}))
    m.unfreeze_last(9)
    return m


def synth_batch(B: int, S: int, K: int, series: bool, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randint(0, 256, (B, S, K, 3, 336, 336), generator=g, dtype=torch.uint8)
    present = torch.ones(B, S, dtype=torch.bool)
    present[1, -1] = False
    meta = torch.randn(B, S, 4, generator=g)
    n = int(present.sum())
    xgeo = {"xyz": torch.randn(n * K * 576, 3, generator=g) * 30.0, "ok": torch.rand(n * K * 576, generator=g) > 0.05}
    tags = None
    if series:
        # every plane and every contrast present, OTHER (3) included, plus two series of one cell
        base = torch.tensor([[0, 0], [1, 0], [2, 0], [0, 2], [1, 1], [0, 1], [2, 3], [0, 0]])
        tags = base[:S].unsqueeze(0).repeat(B, 1, 1)
    return imgs, present, meta, xgeo, tags


def fwd(model, batch):
    imgs, present, meta, xgeo, tags = batch
    return model(imgs, present, meta, xgeo=xgeo, **({"tags": tags} if tags is not None else {}))


def test_step0(series: bool) -> None:
    arm = "tapeti" if series else "zebu"
    base = build(series)
    base.eval()
    ad = copy.deepcopy(base)
    ad.apply_factor_lora_adapters(9, 8, 16.0, None if series else SLOT_NAMES)
    ad.eval()
    S = 8 if series else 6
    batch = synth_batch(2, S, 1, series)
    with torch.no_grad():
        z0, z1 = fwd(base, batch), fwd(ad, batch)
    d = float((z0 - z1).abs().max())
    check(f"1 step-0 identity ({arm})", d == 0.0, f"max |logit diff| = {d:.3g} over {tuple(z0.shape)}")


def test_ckpt_grads() -> None:
    model = build(True)
    model.apply_factor_lora_adapters(9, 8, 16.0, None)
    # Move every B off zero first: at B = 0 the adapter's A gets exactly zero gradient and a recomputation that read
    # the wrong tags would still match. Distinct per-group values make a tag mix-up visible in every gradient.
    with torch.no_grad():
        gen = torch.Generator().manual_seed(7)
        for ms in model._flora_by_block.values():
            for m in ms:
                m.flora_Bp.copy_(torch.randn(m.flora_Bp.shape, generator=gen) * 0.02)
                m.flora_Bc.copy_(torch.randn(m.flora_Bc.shape, generator=gen) * 0.02)
    model.train()
    batch = synth_batch(2, 8, 2, True, seed=1)
    y = torch.rand(2, 12)
    grads = {}
    for on in (False, True):
        model._grad_ckpt = on
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)                         # same dropout mask in the head both times
        z = fwd(model, batch)
        torch.nn.functional.binary_cross_entropy_with_logits(z, y).backward()
        grads[on] = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                     if p.requires_grad and p.grad is not None}
    model._grad_ckpt = False
    keys = sorted(grads[False])
    missing = sorted(set(keys) ^ set(grads[True]))
    worst, worst_name = 0.0, ""
    for k in keys:
        a, b = grads[False][k], grads[True][k]
        rel = float((a - b).norm() / a.norm().clamp_min(1e-12))
        if rel > worst:
            worst, worst_name = rel, k
    n_fl = sum(1 for k in keys if ".flora_" in k)
    check("2 grad-ckpt on == off (tapeti flags)", not missing and worst < 1e-5,
          f"{len(keys)} param tensors with grad ({n_fl} adapter tensors); max relative diff {worst:.2e} "
          f"({worst_name}); key mismatch {missing[:3]}")


def test_20_steps() -> None:
    model = build(True)
    model.apply_factor_lora_adapters(9, 8, 16.0, None)
    groups = model.param_groups(8e-6, 1e-3, flora_lr=1e-4, flora_lr_ratio=16.0)
    opt = torch.optim.AdamW(groups)
    model.train()
    batch = synth_batch(2, 8, 1, True, seed=2)
    y = (torch.rand(2, 12) > 0.5).float()
    for step in range(20):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(fwd(model, batch), y)
        loss.backward()
        opt.step()
    mods = [m for ms in model._flora_by_block.values() for m in ms]
    bp = [float(torch.stack([m.flora_Bp[g].norm() for m in mods]).norm()) for g in range(3)]
    bc = [float(torch.stack([m.flora_Bc[g].norm() for m in mods]).norm()) for g in range(3)]
    check("3 ||B|| > 0 after 20 steps, all six groups", min(bp + bc) > 0,
          f"plane sag/cor/ax {[f'{v:.3g}' for v in bp]}, contrast fs/t1/nonfs {[f'{v:.3g}' for v in bc]}; "
          f"final loss {float(loss):.4f}; group names {[g.get('name', '-') for g in opt.param_groups]}")


def test_cell_weights() -> None:
    present = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    tags = torch.tensor([[[0, 0], [0, 0], [1, 0], [2, 3], [1, 1]]])       # SAG FS x2, COR FS, AX OTHER, (absent)
    w = StudyNetV2.cell_weights(present, tags)
    want = torch.tensor([[1 / 6, 1 / 6, 1 / 3, 1 / 3, 0.0]])            # 3 cells; the SAG-FS cell split in two
    check("5 cell-mean weights", torch.allclose(w, want), f"{w.tolist()} vs {want.tolist()}")


def test_real(cache: Path, manifest: Path) -> None:
    import train_v2_folds as T
    from dualstage.series_data import SeriesStudyTables
    from dualstage.v2data import load_triplets
    from dualstage.xview import XviewAux, XviewConfig, XviewGeometry

    tabs = SeriesStudyTables(cache, "all", cap=8)
    log(tabs.describe())
    n_pres = (tabs.M > 0.5).sum(1)
    i14 = int(np.argmax(n_pres))
    other = int(np.flatnonzero(n_pres == 3)[0]) if (n_pres == 3).any() else (i14 + 1) % len(n_pres)
    sel = np.sort(np.array([i14, other]))
    log(f"study {tabs.uids[i14]} has {int(n_pres[i14])} series; paired with one of {int(n_pres[other])}")
    geo = XviewGeometry.from_series_manifest(manifest, tabs.uids, tabs.rows, tabs.series, tabs.M, tabs.ND, 2026,
                                             log)
    model = build(True)
    model.apply_factor_lora_adapters(9, 8, 16.0, None)
    cfg = XviewConfig(window_mil=False, lq="anchor", lq_join="add")
    xaux = XviewAux(cfg, model, geo, torch.device("cpu"), 12, 3)
    T.SERIES = tabs
    rng = np.random.default_rng(0)
    T._RNG = rng
    for train in (True, False):
        Cb, NDb, selb, Mb, METAb, TGb, colsb = T.batch_arrays(None, None, None, None, sel, train=train)
        k = 1
        cen = np.full((len(sel), Mb.shape[1], k), -1, np.int64)
        imgs = torch.from_numpy(load_triplets(Cb, NDb, selb, k, train, rng, centres_out=cen))
        theta = None
        if train:
            theta = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (imgs.shape[0] * imgs.shape[1] * k, 1, 1))
        prep = xaux.prepare(sel, cen, theta, Mb > 0.5, k, train=train, cols=colsb)
        m = torch.from_numpy(Mb).bool()
        model.train(train)
        with torch.set_grad_enabled(train):
            z = model(imgs, m, torch.from_numpy(METAb), xgeo=prep["model"], tags=torch.from_numpy(TGb))
            if train:
                z.sum().backward()
        g_ok = prep["g"].ok.float().mean().item()
        n_tok_geo = int(prep["g"].valid.sum())
        path = "train" if train else "eval"
        want_s = min(int(n_pres[i14]), 8) if train else int(n_pres[i14])
        ok = (imgs.shape[1] == want_s and int(m[sel.tolist().index(i14)].sum()) == want_s
              and bool(torch.isfinite(z).all()))
        grad_note = ""
        if train:
            # at step 0 every B is zero, so A's gradient is exactly 0 by construction; B's must not be
            gB = sum(float(p.grad.norm()) for n, p in model.named_parameters()
                     if (".flora_Bp" in n or ".flora_Bc" in n) and p.grad is not None)
            grad_note = f"; |grad B| summed {gB:.3g}"
            ok = ok and gB > 0
        check(f"4 {int(n_pres[i14])}-series study, {path} path", ok,
              f"S={imgs.shape[1]} (want {want_s}), logits {tuple(z.shape)} finite={bool(torch.isfinite(z).all())}, "
              f"series with geometry {n_tok_geo}/{prep['g'].N}, token ok frac {g_ok:.3f}, "
              f"tags {TGb[sel.tolist().index(i14)][:want_s].tolist()}{grad_note}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-cache", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--only", default="", help="comma list of test numbers to run (default all)")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else set("12345")
    torch.set_num_threads(thread_guard.max_threads())
    t0 = time.time()
    if "5" in only:
        test_cell_weights()
    if "1" in only:
        test_step0(False)
        test_step0(True)
    if "2" in only:
        test_ckpt_grads()
    if "3" in only:
        test_20_steps()
    if "4" in only:
        if args.real_cache is None or args.manifest is None:
            log("SKIP  4 (needs --real-cache and --manifest)")
        else:
            test_real(args.real_cache, args.manifest)
    log(f"{'ALL PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}  ({time.time() - t0:.0f}s)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
