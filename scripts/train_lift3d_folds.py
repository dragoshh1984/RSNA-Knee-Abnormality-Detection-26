"""S6/S7 of NEXT_STEPS_3d_lift: train `tamaraw`-family (3D lift) or `quoll` (no-geometry control) per fold.

Contract (plan S6, fork of `train_vjepa_folds.py`): frozen report-hash folds, keep rule W.sum>0, targets
`dualstage.data.load_targets` (gold w=3.0 else 0.25+0.75·conf), weighted BCE-with-logits, AdamW OneCycle
(pct_start 0.15), wd 0.02, AMP fp16 + GradScaler, grad clip 5.0, batch 16 studies, 60 epochs, patience 10,
val macro AUC every epoch, val-optimal `fold{k}/best.pt` + `fold{k}/preds_val.csv`, `fold{k}/preds_train.csv`
(best checkpoint, clean pass, no augmentation), `fold{k}_curve.jsonl` per epoch, `fold{k}_steps.jsonl` per step
(loss, PRE-clip grad norm, clip flag, per-group grad norms, update/weight ratios every --uw-every steps),
`fold{k}_meta.json` (params, init loss, traced architecture, probes), `oof.csv`, `scores_folds.json`, fold-level
resume via `fold{k}/fold_done.json`, `report.html`. Train AUC in the curve is the IN-EPOCH estimate
(augmentation on); the clean number is in fold_done.

Modes
  (default)        train the listed folds.
  --overfit N      component overfit test: N label-diverse studies, train == eval, no augmentation.
  --probe          forensics on a finished fold's best.pt: eval-path reproduction, collapse
                   (per-label val prediction std), geometry-shuffle (another study's coordinates),
                   slot-drop per slot. Written into fold{k}_meta.json["probes"] and the report.
  --lr-range       LR range test (Smith 2017): lr swept log-uniformly --lr-min -> --lr-max over --lr-range-steps
                   steps on the fold's TRAIN split (augmentation as in training), fresh model, EMA-smoothed loss.
                   Suggests max_lr = lr at the steepest descent of the smoothed loss vs log lr, cross-checked
                   with (lr at the loss minimum) / 10. Writes outputs/lift3d/lr_range_<name>.{json,png}.

Arm knobs added 2026-09-13 (anoa / bongo): --head-lr-mult (separate lr group for the tamaraw head),
--readout 8|16 (voxel readout resolution), --jitter-scale (scales the rigid grid jitter).

GPU sharing: at every epoch start the whole-card memory is read; above --gpu-limit-mib training waits.

Usage:
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  PYTHONPATH=src nice -n 10 ionice -c2 -n7 uv run python scripts/train_lift3d_folds.py --arm tamaraw --folds 0 --out models/anoa
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "6")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

# Guarded: DataLoader workers (forkserver) re-import this module as __mp_main__.
if __name__ == "__main__":
    import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dualstage.data import drop_slots, load_targets, pick_diverse_studies  # noqa: E402
from lift3d import data3d as D  # noqa: E402
from lift3d import kouprey as K  # noqa: E402
from lift3d import manifest as M  # noqa: E402
from lift3d import net3d as N  # noqa: E402
from lift3d.run_report import write_report  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

TOKENS = PROJECT / "cache" / "lift3d_tokens_dinob_pca128"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["tamaraw", "quoll", "kouprey"],
                    help="network family: tamaraw = 3D lift + 3D CNN (anoa/bongo are tamaraw configs), quoll = no geometry, "
                         "kouprey = raw-pixel multi-contrast canonical volume + 3D ResNet (NEXT_STEPS_kouprey.md)")
    ap.add_argument("--grid-n", type=int, default=128, help="kouprey: canonical grid size per axis")
    ap.add_argument("--voxel-mm", type=float, default=1.0, help="kouprey: voxel size, mm")
    ap.add_argument("--pool", type=int, default=2, help="kouprey: in-plane average-pool of the 336 px slices before sampling")
    ap.add_argument("--width", type=int, default=32, help="kouprey: 3D ResNet base width (stages w, 2w, 4w, 8w)")
    ap.add_argument("--encoder", choices=["resnet", "triad"], default="resnet",
                    help="kouprey: resnet = KoupreyNet from scratch; triad = Triad PlainConvUNet-MAE pretrained encoder")
    ap.add_argument("--freeze-stages", type=int, default=-1,
                    help="kouprey --encoder triad: freeze the stem and the first N body stages (-1 = train all; 0 = stem only). "
                         "The inflated 12-ch stem conv weight stays trainable so the contrast mixing can still be learnt")
    ap.add_argument("--triad-ckpt", type=Path, default=PROJECT / "cache" / "external" / "triad" / "Triad-PlainConvUNet-MAE.pth")
    ap.add_argument("--features", choices=["pixels", "tokens", "slicetok", "rawtok", "fusion"], default="pixels",
                    help="kouprey --route: fill the ROI crops with raw pixels (default) or frozen DINOv2-B PCA-128 tokens "
                         "(cache/lift3d_tokens_dinob_pca128, the markhor input)")
    ap.add_argument("--token-cache", type=Path, default=None,
                    help="kouprey --features tokens: original-slice token cache (default: kouprey.TOKENS, PCA-128); "
                         "e.g. cache/lift3d_tokens_dinob_pca64")
    ap.add_argument("--rawtok-dir", type=Path, default=None,
                    help="kouprey --features rawtok: no-PCA voxel-slice token cache (scripts/kouprey_slice_tokens_raw.py)")
    ap.add_argument("--route", action="store_true",
                    help="kouprey: anatomical-crop routing (8 ROI crops at 64^3, shared encoder, per-finding heads)")
    ap.add_argument("--roi-scale", type=float, default=1.0,
                    help="kouprey --features tokens: multiply every ROI side except 'whole' (centres unchanged)")
    ap.add_argument("--roi-jit-mm", type=float, default=4.0, help="kouprey --route: per-ROI translation jitter (train only)")
    ap.add_argument("--route-head", choices=list(K.HEAD_MODES), default="roi",
                    help="kouprey token routing head: roi = original (same-ROI findings rank identically); finding = + "
                         "per-finding embedding; compartment = finding + lateral crop mirrored onto medial, medial/lateral "
                         "meniscus and OA share one task embedding (Spirit-Bomb side sharing)")
    ap.add_argument("--anywhere-max", action="store_true",
                    help="kouprey --route-head finding|compartment: Contusion/Fracture = max logit over every ROI")
    ap.add_argument("--train-label-table", type=Path, default=None,
                    help="training targets from this table (e.g. cache/labels_v2jev_mean/report_labels_v2jev_mean.csv); "
                         "the loss is fitted to it, every holdout/train/hard metric stays on the default v2+gold labels")
    ap.add_argument("--int-aug", type=float, default=0.0, help="kouprey: per-series gamma/contrast/bias jitter strength (train only)")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="weight EMA decay (dualstage.ema.ModelEma, warm-up ramp); 0 = off. Validation, checkpoint "
                         "selection and best.pt all use the EMA weights when on")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3, help="OneCycle max_lr")
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="tamaraw head (and `up`) lr = lr x this")
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--slot-drop", type=float, default=0.15)
    ap.add_argument("--token-drop", type=float, default=0.1)
    ap.add_argument("--jitter", type=int, default=1, help="tamaraw rigid grid jitter (rot W ±8°, ±4 mm, ±5 %%)")
    ap.add_argument("--jitter-scale", type=float, default=1.0, help="multiplies all three jitter ranges")
    ap.add_argument("--readout", type=int, default=8, choices=[8, 16], help="tamaraw voxel readout resolution")
    ap.add_argument("--topk", type=int, default=16, help="tamaraw voxels averaged (of readout³)")
    ap.add_argument("--topk-frac", type=float, default=0.012, help="quoll tokens averaged per series")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--uw-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke only")
    ap.add_argument("--limit-val", type=int, default=0, help="smoke only: first N validation studies")
    ap.add_argument("--pct-start", type=float, default=0.15,
                    help="OneCycle warm-up fraction (hoatzin arm, plateau fix a: 0.3)")
    ap.add_argument("--aux-stage3", type=float, default=0.0,
                    help="tamaraw: weight of an auxiliary BCE head on stage3 features, training only (colugo arm: 0.3)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu = smoke tests only")
    ap.add_argument("--head-warmup-epochs", type=int, default=0,
                    help="plateau fix option 1: scale the tamaraw head (+ up) lr by --head-warmup-mult for this many "
                         "epochs (0 = off)")
    ap.add_argument("--head-warmup-mult", type=float, default=0.1, help="0 = head frozen during the warm-up epochs")
    ap.add_argument("--head-init-std", type=float, default=0.0,
                    help="tamaraw: re-initialise the main head's last conv weights N(0, std^2), bias 0 (default 0 = the "
                         "zero init). Needed when freezing the head (--head-warmup-mult 0): a frozen ZERO head gives a "
                         "constant output and no gradient to the trunk (kinkajou design bug, 2026-09-14)")
    ap.add_argument("--olinguito-ckpt", type=Path, default=None,
                    help="tamaraw: frozen olinguito alignment projection (scripts/train_olinguito.py proj.pt) applied to "
                         "every token on the GPU before lifting")
    ap.add_argument("--olinguito-mode", choices=["concat", "replace"], default="concat",
                    help="concat = [projected d, raw C] per token (plan rule when the probe drops); replace = projected only")
    ap.add_argument("--olinguito-zero-init", action="store_true",
                    help="concat mode: start numerically identical to markhor - markhor-identical init draws for every "
                         "weight, raw adapter columns = markhor's, the d projected columns zero")
    ap.add_argument("--olinguito-scale", type=float, default=1.0,
                    help="multiply the projected (unit-norm) half by this before use; raw PCA-128 tokens have median "
                         "L2 norm ~33, so at 1.0 the projected half is ~0.1 %% of the concat's squared norm "
                         "(per-dim RMS ~0.125 vs ~2.9; ~23 equalises per-dim RMS)")
    ap.add_argument("--olinguito-col-lr-mult", type=float, default=1.0,
                    help="concat + adapter injection: lr multiplier for the adapter's d projected columns (linsang arm: 0.1), "
                         "applied as old + mult*(new - old) after each optimizer step, which is exact for AdamW")
    ap.add_argument("--olinguito-inject", choices=["adapter", "stage2", "stage3"], default="adapter",
                    help="where the projected olinguito channels enter tamaraw: adapter = concat at the per-slot input Linear "
                         "(tucotuco / dibbler); stage2 / stage3 = mean over present slots, avg-pooled to 16³ / 8³, GroupNorm "
                         "+ zero-init 1³ conv added to that stage's input (cuscus arm). Needs --olinguito-mode concat")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop training after this epoch but keep the --epochs OneCycle schedule (stall tests); 0 = off")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--lr-range", action="store_true")
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-max", type=float, default=1e-1)
    ap.add_argument("--lr-range-steps", type=int, default=400)
    ap.add_argument("--name", default=None, help="label for lr-range outputs (default: --out dir name)")
    ap.add_argument("--gpu-limit-mib", type=int, default=30500)
    ap.add_argument("--tokens", type=Path, default=TOKENS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.workers = min(a.workers, 12)
    if (a.route_head != "roi" or a.anywhere_max) and not (a.arm == "kouprey" and a.route and a.features in ("tokens", "slicetok")):
        ap.error("--route-head finding|compartment / --anywhere-max need --arm kouprey --route --features tokens|slicetok")
    if a.anywhere_max and a.route_head == "roi":
        ap.error("--anywhere-max needs --route-head finding or compartment")
    if a.train_label_table is not None and not a.train_label_table.exists():
        ap.error(f"--train-label-table {a.train_label_table} does not exist")
    if a.olinguito_col_lr_mult != 1.0 and (a.olinguito_ckpt is None or a.olinguito_mode != "concat"
                                           or a.olinguito_inject != "adapter"):
        ap.error("--olinguito-col-lr-mult needs --olinguito-ckpt, --olinguito-mode concat and --olinguito-inject adapter")
    if a.olinguito_inject != "adapter" and (a.arm != "tamaraw" or a.olinguito_ckpt is None or a.olinguito_mode != "concat"
                                            or a.olinguito_zero_init):
        ap.error("--olinguito-inject stage2/stage3 needs --arm tamaraw, --olinguito-ckpt and --olinguito-mode concat, and no "
                 "--olinguito-zero-init (the late conv is zero-initialised by construction)")
    return a


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return int(out.strip().splitlines()[0])


def wait_for_headroom(limit: int) -> None:
    waited = 0
    while (used := gpu_used_mib()) > limit:
        if waited % 300 == 0:
            log(f"  GPU card at {used} MiB > {limit} MiB: waiting")
        time.sleep(15)
        waited += 15


def _worker_init(_):
    torch.set_num_threads(1)


class Ctx:
    """Everything shared across folds: index, targets, folds, presence."""

    def __init__(self, a):
        self.man = M.load(PROJECT / "cache" / "lift3d_manifest")
        self.uids = sorted(self.man.series.study.unique())
        t0 = time.time()
        self.entries = D.build_index(self.man, self.uids)
        self.present = np.stack([e.present for e in self.entries])
        self.train_df = pd.read_csv(PROJECT / "data" / "train.csv")
        self.Y, self.W, self.label_src = load_targets(self.train_df, self.uids)
        self.Ytr = self.Y                                   # loss targets; == Y unless --train-label-table
        if getattr(a, "train_label_table", None) is not None:
            Yt, Wt, src = load_targets(self.train_df, self.uids, table=str(a.train_label_table))
            covered = Wt.sum(1) > 0
            self.Ytr = self.Y.copy()
            self.Ytr[covered] = Yt[covered]
            flips = int(((self.Ytr > 0.5) != (self.Y > 0.5)).sum())
            log(f"TRAIN LABEL TABLE {src}: {int(covered.sum())} studies covered; target mean {self.Y.mean():.4f} -> "
                f"{self.Ytr.mean():.4f}; {flips} cells flip at 0.5; holdout still scored on the default labels")
            self.label_src = f"{self.label_src} | train targets: {src}"
        fdf = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
        self.folds = fdf.set_index("StudyInstanceUID").loc[self.uids, "fold"].to_numpy()
        self.keep = self.W.sum(1) > 0
        self.hard = np.isin(self.uids, json.loads((PROJECT / "cache" / "hard_cohort_ids.json").read_text())["ids"])
        n_drop = sum(len(e.dropped) for e in self.entries)
        log(f"index {len(self.uids)} studies in {time.time() - t0:.0f}s; {self.present.sum()} slots present, "
            f"{n_drop} dropped by the mixed-position rule; labels: {self.label_src}")


def token_width(a) -> int:
    """Token channels of the cache in use (64 for PCA-64, 128 for PCA-128), from its meta.json."""
    return int(json.loads((a.tokens / "meta.json").read_text())["shape"][-1])


def load_olinguito(a, dev):
    """Frozen olinguito projection (or None). Stored on `a` so forward() can reach it without a signature change."""
    if getattr(a, "olinguito_ckpt", None) is None:
        return None
    if getattr(a, "_olinguito", None) is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("olinguito_mod", PROJECT / "scripts" / "train_olinguito.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ck = torch.load(a.olinguito_ckpt, map_location="cpu", weights_only=False)
        with torch.random.fork_rng(devices=[]):      # its throwaway init draws must not shift the trainer's global CPU RNG
            proj = mod.OlinguitoProj(**ck["arch"])
        proj.load_state_dict(ck["state"])
        a._olinguito = proj.to(dev).eval().requires_grad_(False)
    return a._olinguito


def olinguito_weight_share(a, net) -> float | None:
    """Share of the adapter's weight energy on the projected olinguito columns (mean over slots); None if not concat."""
    proj = getattr(a, "_olinguito", None)
    if (proj is None or getattr(a, "olinguito_mode", None) != "concat" or not hasattr(net, "adapter")
            or getattr(a, "olinguito_inject", "adapter") != "adapter"):
        return None
    shares = []
    with torch.no_grad():
        for lin in net.adapter.lin:
            W = lin.weight.float()
            tot = float((W ** 2).sum())
            shares.append(float((W[:, :proj.d] ** 2).sum()) / tot if tot > 0 else 0.0)
    return float(np.mean(shares))


def olinguito_late_wnorm(net) -> float | None:
    """cuscus: Frobenius norm of the zero-initialised late-injection conv (0 at init; grows only if the gradient uses it)."""
    late = getattr(net, "late", None)
    if late is None:
        return None
    with torch.no_grad():
        return float(late[-1].weight.float().norm())


def olinguito_cols_snapshot(a, net) -> list[torch.Tensor] | None:
    """linsang: copies of the adapter's projected columns taken just before the optimizer step (None when the mult is 1)."""
    if getattr(a, "olinguito_col_lr_mult", 1.0) == 1.0:
        return None
    d = a._olinguito.d
    return [lin.weight.detach()[:, :d].clone() for lin in net.adapter.lin]


def olinguito_cols_throttle(a, net, snap) -> None:
    """linsang: shrink this step's update of the projected columns to --olinguito-col-lr-mult of its size.
    torch AdamW does p <- p(1 - lr*wd) - (lr/bc1) * m / (sqrt(v/bc2) + eps). Both terms are linear in lr and the moments
    m, v never see lr, so old + mult*(new - old) is exactly a step at lr*mult for those entries, at every step.
    A step skipped by the GradScaler leaves new == old, so the blend is a no-op there."""
    if snap is None:
        return
    d = a._olinguito.d
    with torch.no_grad():
        for lin, old in zip(net.adapter.lin, snap):
            w = lin.weight[:, :d]
            w.copy_(old + a.olinguito_col_lr_mult * (w - old))


def build_net(a):
    if a.arm == "kouprey" and a.features == "rawtok":
        return K.TokenRoutedNet(c_tok=int(json.loads((a.rawtok_dir / "meta.json").read_text())["tokens_shape"][-1]))
    if a.arm == "kouprey" and a.features == "fusion":
        c = sum(int(json.loads((d / "meta.json").read_text())["shape"][-1]) for d in (K.TOKENS, K.SLICETOK))
        return K.TokenRoutedNet(c_tok=c)
    if a.arm == "kouprey" and a.features in ("tokens", "slicetok"):
        src = (a.token_cache or K.TOKENS) if a.features == "tokens" else K.SLICETOK
        return K.TokenRoutedNet(c_tok=int(json.loads((src / "meta.json").read_text())["shape"][-1]),
                                head_mode=a.route_head, anywhere_max=a.anywhere_max)
    if a.arm == "kouprey":
        base = K.TriadNet(ckpt=a.triad_ckpt) if a.encoder == "triad" else K.KoupreyNet(width=a.width)
        if a.encoder == "triad" and a.freeze_stages >= 0:
            frozen = [base.stem[0][0]] + [base.body[i][0] for i in range(a.freeze_stages)]
            for m in frozen:
                for p in m.parameters():
                    p.requires_grad = False
            base.stem[0][0].convs[0].conv.weight.requires_grad = True       # the inflated 1->12-ch mixing
        return K.RoutedNet(base) if a.route else base
    c = token_width(a)
    c_raw, d = c, None
    if getattr(a, "olinguito_ckpt", None) is not None:
        d = int(torch.load(a.olinguito_ckpt, map_location="cpu", weights_only=False)["arch"]["d"])
        c = d + c if a.olinguito_mode == "concat" else d
    inject = getattr(a, "olinguito_inject", "adapter")
    if a.arm == "tamaraw" and inject != "adapter":
        if a.olinguito_mode != "concat" or d is None:
            raise ValueError("--olinguito-inject stage2/stage3 needs --olinguito-ckpt with --olinguito-mode concat")
        # cuscus: the adapter sees only the raw columns (markhor's init draws); the late branch is built under a forked RNG
        return N.TamarawNet(topk=a.topk, c_tok=c_raw, readout=a.readout, aux=a.aux_stage3 > 0,
                            late_d=d, late_stage=int(inject[-1]))
    if a.arm == "tamaraw" and getattr(a, "olinguito_zero_init", False):
        if a.olinguito_mode != "concat" or d is None:
            raise ValueError("--olinguito-zero-init needs --olinguito-ckpt with --olinguito-mode concat")
        state = torch.get_rng_state()
        net = N.TamarawNet(topk=a.topk, c_tok=c, readout=a.readout, aux=a.aux_stage3 > 0)
        torch.set_rng_state(state)                       # replay exactly markhor's init draws (and leave the RNG there)
        ref = N.TamarawNet(topk=a.topk, c_tok=c_raw, readout=a.readout, aux=a.aux_stage3 > 0)
        new_sd = net.state_dict()
        for k, v in ref.state_dict().items():
            if k.startswith("adapter.lin.") and k.endswith(".weight"):
                w = torch.zeros_like(new_sd[k])
                w[:, d:] = v                                 # concat order is [projected d | raw c_raw]
                new_sd[k] = w
            else:
                new_sd[k] = v
        net.load_state_dict(new_sd)
        return net
    if a.arm == "tamaraw":
        net = N.TamarawNet(topk=a.topk, c_tok=c, readout=a.readout, aux=a.aux_stage3 > 0)
        if getattr(a, "head_init_std", 0.0) > 0:
            torch.nn.init.normal_(net.head[-1].weight, std=a.head_init_std)
            torch.nn.init.zeros_(net.head[-1].bias)
        return net
    return N.QuollNet(topk_frac=a.topk_frac, c_tok=c)


def make_optimizer(a, net, groups):
    """AdamW param groups: decay / no-decay, and for tamaraw the head (+ `up`) at lr x head_lr_mult."""
    head_names = {"head", "up"} if a.arm == "tamaraw" else ({"head"} if a.arm == "kouprey" else set())
    pg = []
    for is_head in (False, True):
        ps = [p for g, lst in groups.items() if (g in head_names) == is_head for p in lst]
        if not ps:
            continue
        mult = a.head_lr_mult if is_head else 1.0
        dec = [p for p in ps if p.ndim > 1]
        nod = [p for p in ps if p.ndim <= 1]
        if dec:
            pg.append({"params": dec, "weight_decay": a.wd, "lr": a.lr * mult, "mult": mult, "name": ("head" if is_head else "body") + "_decay"})
        if nod:
            pg.append({"params": nod, "weight_decay": 0.0, "lr": a.lr * mult, "mult": mult, "name": ("head" if is_head else "body") + "_nodecay"})
    return torch.optim.AdamW(pg)


def apply_head_warmup(a, opt, epoch0: int) -> None:
    """Plateau fix option 1 (fanaloka / kinkajou arms): during the first --head-warmup-epochs epochs the head param
    groups run at lr x --head-warmup-mult (0 = frozen). OneCycleLR recomputes every group's lr from its own step count
    and max_lr (it never reads the current lr), so scaling right after each sched.step() affects exactly the next step
    and nothing accumulates."""
    if a.head_warmup_epochs and epoch0 < a.head_warmup_epochs:
        for g in opt.param_groups:
            if g.get("name", "").startswith("head"):
                g["lr"] *= a.head_warmup_mult


def loader(a, ctx, positions, train: bool, shuffle: bool, coord_partner=None, gen_seed=0):
    jit = D.RigidJitter(rot_deg=8.0 * a.jitter_scale, trans_mm=4.0 * a.jitter_scale, scale=0.05 * a.jitter_scale)
    if a.arm == "kouprey" and a.features == "fusion":
        ds = K.StudyTokenFusion(ctx.entries, positions, train=train, seed=a.seed,
                                jitter=jit if (train and a.jitter) else None, coord_partner=coord_partner)
    elif a.arm == "kouprey" and a.features == "rawtok":
        ds = K.StudySliceTokensRaw(ctx.entries, positions, train=train, cache=a.rawtok_dir, coord_partner=coord_partner)
    elif a.arm == "kouprey" and a.features == "slicetok":
        ds = K.StudySliceTokens(ctx.entries, positions, train=train, coord_partner=coord_partner)
    elif a.arm == "kouprey" and a.features == "tokens":
        ds = K.StudyTokenCrops(ctx.entries, positions, train=train, seed=a.seed, tokens_dir=a.token_cache or K.TOKENS,
                               jitter=jit if (train and a.jitter) else None, coord_partner=coord_partner)
    elif a.arm == "kouprey":
        ds = K.StudyPixels(ctx.entries, positions, train=train, seed=a.seed,
                           jitter=jit if (train and a.jitter) else None, coord_partner=coord_partner)
    else:
        ds = D.StudyTokens(ctx.entries, a.tokens, positions, train=train,
                           need_coords=(a.arm == "tamaraw" or coord_partner is not None), seed=a.seed,
                           jitter=jit if (train and a.jitter) else None, coord_partner=coord_partner)
    g = torch.Generator().manual_seed(a.seed + gen_seed)
    return torch.utils.data.DataLoader(ds, batch_size=a.batch if train else a.eval_batch, shuffle=shuffle,
                                       num_workers=a.workers, collate_fn=D.collate, worker_init_fn=_worker_init,
                                       persistent_workers=False, prefetch_factor=2 if a.workers else None,
                                       generator=g, pin_memory=False)


def forward(a, net, items, ctx, dev, train: bool, gen, slot_keep_override=None):
    sel = [it["i"] for it in items]
    present = torch.from_numpy(ctx.present[sel]).to(dev)
    if slot_keep_override is not None:
        present = present & slot_keep_override
    keep = drop_slots(present.float(), a.slot_drop, generator=None).bool() if (train and a.slot_drop > 0) else present
    tdrop = a.token_drop if train else 0.0
    if a.arm == "kouprey":
        ia = a.int_aug if train else 0.0
        if a.features in ("tokens", "slicetok", "rawtok", "fusion"):
            if a.features == "fusion":
                feat, mask = K.fusion_batch(items, dev, token_drop=tdrop, generator=gen)
            elif a.features == "rawtok":
                feat, mask = K.rawtok_batch(items, dev, token_drop=tdrop, generator=gen)
            elif a.features == "slicetok":
                feat, mask = K.slicetok_batch(items, dev, token_drop=tdrop, generator=gen)
            else:
                feat, mask = K.lift_token_rois(items, dev, token_drop=tdrop, generator=gen,
                                               roi_jit_mm=a.roi_jit_mm if train else 0.0, roi_scale=a.roi_scale)
            mask = mask & keep[:, None, :, None, None, None]
            if dev.type != "cuda":
                feat = feat.float()
            with torch.autocast("cuda", dtype=torch.float16):
                z = net(feat, mask)
            return z.float(), sel
        if a.route:
            x = K.lift_rois(items, dev, a.pool, int_aug=ia, generator=gen, roi_jit_mm=a.roi_jit_mm if train else 0.0)
            k = keep.to(x.dtype)[:, None, :, None, None, None]       # (B, 1, 6, 1, 1, 1): same drop for every ROI
            x = x * torch.cat([k, k], dim=2)
        else:
            x = K.lift_pixels(items, dev, a.grid_n, a.voxel_mm, a.pool, int_aug=ia, generator=gen)
            k = keep.to(x.dtype)[:, :, None, None, None]             # slot drop: zero intensity AND coverage
            x = x * torch.cat([k, k], dim=1)
        if dev.type != "cuda":
            x = x.float()
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(x)
        return z.float(), sel
    if a.arm == "tamaraw":
        proj = load_olinguito(a, dev)
        lift_items = items
        if proj is not None:                         # olinguito: project every token before lifting (frozen)
            lift_items = []                          # per-call copies: the same batch can pass through forward() twice
            sq_y, sq_x, n_tok = 0.0, 0.0, 0
            for it in items:
                new = []
                for k, t in zip(it["slots"], it["tokens"]):
                    x = t.to(dev, non_blocking=True).float()
                    with torch.no_grad():
                        y, _ = proj(x, k)
                        y = y * getattr(a, "olinguito_scale", 1.0)
                    if getattr(a, "_olinguito_rms", None) is None:
                        sq_y += float((y ** 2).sum()); sq_x += float((x ** 2).sum()); n_tok += y[..., 0].numel()
                    new.append((torch.cat([y, x], -1) if a.olinguito_mode == "concat" else y).half())
                lift_items.append({**it, "tokens": new})
            if getattr(a, "_olinguito_rms", None) is None and n_tok:
                rms_y = (sq_y / (n_tok * y.shape[-1])) ** 0.5
                rms_x = (sq_x / (n_tok * x.shape[-1])) ** 0.5
                a._olinguito_rms = {"projected_per_channel_rms": rms_y, "raw_per_channel_rms": rms_x,
                                    "ratio_projected_over_raw": rms_y / max(rms_x, 1e-12), "tokens": n_tok,
                                    "scale": getattr(a, "olinguito_scale", 1.0)}
                log(f"  olinguito input RMS (first batch, {n_tok} tokens): projected {rms_y:.4f} (scale "
                    f"{a._olinguito_rms['scale']:g}) | raw {rms_x:.4f} | ratio {a._olinguito_rms['ratio_projected_over_raw']:.3f}")
        feat, mask = N.lift_batch(lift_items, dev, tdrop, gen)
        if dev.type != "cuda":
            feat = feat.float()                      # CPU smoke: no fp16 conv3d kernels, autocast("cuda") is inert
        mask = mask & keep[:, :, None, None, None]
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(feat, mask)
    else:
        for it in items:
            it["tokens"] = [t.to(dev, non_blocking=True) for t in it["tokens"]]
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(items, keep, tdrop, gen)
    return z.float(), sel


@torch.no_grad()
def predict(a, net, ctx, positions, dev, coord_partner=None, slot_keep_override=None):
    net.eval()
    out = np.zeros((len(positions), len(TARGETS)), np.float32)
    row = {int(p): r for r, p in enumerate(positions)}
    for items in loader(a, ctx, positions, train=False, shuffle=False, coord_partner=coord_partner):
        z, sel = forward(a, net, items, ctx, dev, False, None, slot_keep_override)
        p = torch.sigmoid(z).cpu().numpy()
        for b, i in enumerate(sel):
            out[row[i]] = p[b]
    bad = int((~np.isfinite(out)).sum())
    return np.nan_to_num(out, nan=0.5), bad


def weighted_bce(z, y, w):
    return (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).mean()


def trace_arch(a, net, items, ctx, dev) -> list[dict]:
    rec, seen, hooks = [], set(), []
    for name, m in net.named_modules():
        if len(list(m.children())) == 0:
            def hook(mod, inp, out, name=name):
                if name in seen:
                    return
                seen.add(name)
                rec.append({"name": name, "type": type(mod).__name__,
                            "out_shape": list(out.shape) if torch.is_tensor(out) else None,
                            "n_params": int(sum(p.numel() for p in mod.parameters(recurse=False)))})
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        forward(a, net, items[:2], ctx, dev, False, None)
    for h in hooks:
        h.remove()
    return rec


def fold_positions(a, ctx, fold):
    if a.overfit:
        chosen = set(pick_diverse_studies(ctx.train_df, a.overfit, seed=a.seed))
        pos = np.array([i for i, u in enumerate(ctx.uids) if u in chosen and ctx.keep[i]])
        return pos, pos
    va = np.flatnonzero((ctx.folds == fold) & ctx.keep)
    tr = np.flatnonzero((ctx.folds != fold) & ctx.keep)
    if a.limit_train:
        tr = tr[:a.limit_train]
    if a.limit_val:
        va = va[:a.limit_val]
    return tr, va


def preds_frame(ctx, positions, fold, p):
    df = pd.DataFrame({"StudyInstanceUID": [ctx.uids[i] for i in positions], "fold": fold})
    yv = (ctx.Y[positions] > 0.5).astype(int)
    for j, t in enumerate(TARGETS):
        df[f"pred__{t}"] = p[:, j]
    for j, t in enumerate(TARGETS):
        df[f"true__{t}"] = yv[:, j]
    return df


def cohort_auc(ctx, positions, p):
    y = (ctx.Y[positions] > 0.5).astype(int)
    h = ctx.hard[positions]
    return macro_auc(y[h], p[h]) if h.sum() > 20 else float("nan"), macro_auc(y[~h], p[~h])


def _plot_lr_range(path: Path, lrs, raw, ema, marks: dict, title: str) -> None:
    """Loss vs log10(lr) PNG with PIL (matplotlib is not in the environment)."""
    from PIL import Image, ImageDraw
    W, H, pl, pr, pt, pb = 900, 520, 70, 20, 40, 50
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x = np.log10(lrs)
    ok = np.isfinite(raw)
    ys = np.concatenate([np.asarray(raw)[ok], np.asarray(ema)[ok]])
    y0, y1 = float(np.percentile(ys, 1)), float(min(np.percentile(ys, 99), np.min(ema[ok]) * 3))
    x0, x1 = float(x.min()), float(x.max())
    fx = lambda v: pl + (v - x0) / (x1 - x0) * (W - pl - pr)  # noqa: E731
    fy = lambda v: pt + (1 - (min(max(v, y0), y1) - y0) / max(y1 - y0, 1e-9)) * (H - pt - pb)  # noqa: E731
    d.rectangle([pl, pt, W - pr, H - pb], outline=(120, 120, 120))
    for e in range(int(math.ceil(x0)), int(math.floor(x1)) + 1):
        d.line([fx(e), pt, fx(e), H - pb], fill=(225, 225, 225))
        d.text((fx(e) - 12, H - pb + 6), f"1e{e}", fill=(60, 60, 60))
    for i in range(5):
        v = y0 + i * (y1 - y0) / 4
        d.text((6, fy(v) - 6), f"{v:.3f}", fill=(60, 60, 60))
    pts = [(fx(a), fy(b)) for a, b, o in zip(x, raw, ok) if o]
    d.line(pts, fill=(170, 190, 230), width=1)
    d.line([(fx(a), fy(b)) for a, b, o in zip(x, ema, ok) if o], fill=(30, 80, 200), width=3)
    colors = {"steepest": (200, 40, 40), "min_loss": (30, 140, 60), "min_loss/10": (220, 140, 0), "chosen": (0, 0, 0)}
    for k, v in marks.items():
        if v and v > 0:
            d.line([fx(np.log10(v)), pt, fx(np.log10(v)), H - pb], fill=colors.get(k, (0, 0, 0)), width=2)
    d.text((pl, 10), title, fill=(0, 0, 0))
    legend = "  ".join(f"{k}={v:.2e}" for k, v in marks.items() if v)
    d.text((pl, H - 22), "blue: loss raw (faint) / EMA 0.98 (bold) | " + legend, fill=(0, 0, 0))
    img.save(path)


def run_lr_range(a, ctx, dev):
    fold = int(a.folds.split(",")[0])
    name = a.name or a.out.name
    tr, _ = fold_positions(a, ctx, fold)
    torch.manual_seed(a.seed)
    net = build_net(a).to(dev)
    groups = N.module_groups(net)
    params = [p for ps in groups.values() for p in ps]
    opt = make_optimizer(a, net, groups)
    scaler = torch.amp.GradScaler("cuda")
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    n = a.lr_range_steps
    lrs = np.geomspace(a.lr_min, a.lr_max, n)
    rows, step, ema, best_ema, beta = [], 0, 0.0, float("inf"), 0.98
    t0 = time.time()
    log(f"LR range {name}: {a.arm} lr {a.lr_min:g}->{a.lr_max:g} over {n} steps, batch {a.batch}, "
        f"head mult {a.head_lr_mult}, train split fold {fold} ({len(tr)} studies)")
    net.train()
    stop = False
    ep = 0
    while step < n and not stop:
        for items in loader(a, ctx, tr, train=True, shuffle=True, gen_seed=7000 + ep):
            if step >= n:
                break
            for g in opt.param_groups:
                g["lr"] = lrs[step] * g["mult"]
            z, sel = forward(a, net, items, ctx, dev, True, gen)
            y = torch.from_numpy(ctx.Ytr[sel]).to(dev).float()
            w = torch.from_numpy(ctx.W[sel]).to(dev).float()
            loss = weighted_bce(z, y, w)
            lv = float(loss.detach())
            if not math.isfinite(lv):
                log(f"  non-finite loss at step {step} lr {lrs[step]:.2e}: stop")
                stop = True
                break
            ema = beta * ema + (1 - beta) * lv
            ema_c = ema / (1 - beta ** (step + 1))
            best_ema = min(best_ema, ema_c)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            scaler.step(opt)
            scaler.update()
            rows.append({"step": step, "lr": float(lrs[step]), "loss": lv, "ema": ema_c, "gnorm": gn})
            step += 1
            if step > 30 and ema_c > 4 * best_ema:
                log(f"  loss diverged (EMA {ema_c:.3f} > 4x best {best_ema:.3f}) at lr {lrs[step - 1]:.2e}: stop")
                stop = True
                break
        ep += 1
    lr_arr = np.array([r["lr"] for r in rows])
    raw = np.array([r["loss"] for r in rows])
    em = np.array([r["ema"] for r in rows])
    i_min = int(np.argmin(em))
    lo = max(10, int(0.05 * len(rows)))
    seg = slice(lo, max(lo + 3, i_min + 1))
    grad = np.gradient(em, np.log10(lr_arr))
    i_steep = lo + int(np.argmin(grad[seg])) if i_min > lo + 2 else None
    lr_min_loss = float(lr_arr[i_min])
    lr_steep = float(lr_arr[i_steep]) if i_steep is not None else None
    tenth = lr_min_loss / 10
    if lr_steep is not None and tenth / 3 <= lr_steep <= tenth * 3:
        chosen, rule = lr_steep, "steepest descent (within 3x of min-loss/10)"
    else:
        chosen, rule = tenth, "min-loss lr / 10 (steepest descent outside 3x of it or undefined)"
    res = {"name": name, "arm": a.arm, "steps_run": len(rows), "lr_min": a.lr_min, "lr_max": a.lr_max,
           "batch": a.batch, "head_lr_mult": a.head_lr_mult, "readout": a.readout if a.arm == "tamaraw" else None,
           "lr_at_min_ema_loss": lr_min_loss, "min_ema_loss": float(em[i_min]), "lr_steepest_descent": lr_steep,
           "min_loss_over_10": tenth, "chosen_max_lr": chosen, "rule": rule, "seconds": round(time.time() - t0)}
    out = PROJECT / "outputs" / "lift3d"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"lr_range_{name}.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    _plot_lr_range(out / f"lr_range_{name}.png", lr_arr, raw, em,
                   {"steepest": lr_steep, "min_loss": lr_min_loss, "min_loss/10": tenth, "chosen": chosen},
                   f"LR range test - {name} ({a.arm}), fold {fold} train split, batch {a.batch}, {len(rows)} steps")
    log("LR RANGE " + json.dumps(res))


def run_fold(a, ctx, fold, dev):
    fdir = a.out / f"fold{fold}"
    if (fdir / "fold_done.json").is_file():
        s = json.loads((fdir / "fold_done.json").read_text())
        log(f"=== fold {fold}: already done ({s['best_holdout']:.4f} @ep{s['best_epoch']}), skipping ===")
        return s, pd.read_csv(fdir / "preds_val.csv")
    for p in (a.out / f"fold{fold}_curve.jsonl", a.out / f"fold{fold}_steps.jsonl"):
        if p.exists():
            p.rename(p.with_suffix(f".stale{int(time.time())}.jsonl"))   # partial fold restarts clean
    torch.manual_seed(a.seed + fold)
    np.random.seed(a.seed + fold)
    tr, va = fold_positions(a, ctx, fold)
    fdir.mkdir(parents=True, exist_ok=True)
    net = build_net(a).to(dev)
    groups = N.module_groups(net)
    params = [p for ps in groups.values() for p in ps]
    n_params = sum(p.numel() for p in params)
    opt = make_optimizer(a, net, groups)
    spe = math.ceil(len(tr) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=a.epochs * spe, pct_start=a.pct_start)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ema = None
    if a.ema > 0:
        from dualstage.ema import ModelEma
        ema = ModelEma(net, decay=a.ema)
    apply_head_warmup(a, opt, 0)                     # step 1 uses the constructor's lr: scale it too
    gen = torch.Generator(device=dev).manual_seed(a.seed + fold)
    train_aug = not a.overfit
    log(f"=== {a.arm} fold {fold}: train {len(tr)} / val {len(va)} | params {n_params:,} | "
        f"{spe} steps/epoch | lr {a.lr:g} (head x{a.head_lr_mult:g}) | aug {'on' if train_aug else 'OFF (overfit test)'} ===")

    # loss-scale audit + init loss (no update), traced architecture
    first = next(iter(loader(a, ctx, tr[:a.batch], train=False, shuffle=False)))
    net.eval()
    with torch.no_grad():
        z0, sel0 = forward(a, net, first, ctx, dev, False, None)
        y0 = torch.from_numpy(ctx.Ytr[sel0]).to(dev).float()
        w0 = torch.from_numpy(ctx.W[sel0]).to(dev).float()
        init_loss = float(weighted_bce(z0, y0, w0))
        init_expected = float((F.binary_cross_entropy_with_logits(torch.zeros_like(y0), y0, reduction="none") * w0).mean())
        init_p = float(torch.sigmoid(z0).mean())
    gold = ctx.W[tr].max(1) >= 3.0
    meta = {"arm": a.arm, "run": a.out.name, "fold": fold, "params": n_params, "n_train": int(len(tr)), "n_val": int(len(va)),
            "init_loss": init_loss, "init_loss_expected": init_expected,
            "init_loss_expected_note": "weighted BCE at p=0.5 on the same batch", "init_mean_prob": init_p,
            "loss_weight_audit": {"mean_w": float(ctx.W[tr].mean()), "gold_studies": int(gold.sum()),
                                  "gold_share_of_total_weight": float(ctx.W[tr][gold].sum() / ctx.W[tr].sum())},
            "clip": a.clip, "arch": trace_arch(a, net, first, ctx, dev), "groups": {g: int(sum(p.numel() for p in ps)) for g, ps in groups.items()},
            "label_src": ctx.label_src, "olinguito_rms": getattr(a, "_olinguito_rms", None),
            "config": {k: str(v) for k, v in vars(a).items() if not k.startswith("_")}}
    (a.out / f"fold{fold}_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"  init loss {init_loss:.4f} (p=0.5 expectation {init_expected:.4f}, mean init prob {init_p:.3f}); "
        f"gold share of weight {meta['loss_weight_audit']['gold_share_of_total_weight']:.3f}")

    yv = (ctx.Y[va] > 0.5).astype(int)
    best, best_ep, step, t_fold = -1.0, 0, 0, time.time()
    curve_p, steps_p = a.out / f"fold{fold}_curve.jsonl", a.out / f"fold{fold}_steps.jsonl"
    for ep in range(a.epochs):
        if dev.type == "cuda":
            wait_for_headroom(a.gpu_limit_mib)
            torch.cuda.reset_peak_memory_stats()
        net.train()
        t_ep, tot, n_ok, skipped, p_tr, y_tr, rows = time.time(), 0.0, 0, 0, [], [], []
        for items in loader(a, ctx, tr, train=train_aug, shuffle=True, gen_seed=fold * 1000 + ep):
            z, sel = forward(a, net, items, ctx, dev, train_aug, gen)
            y = torch.from_numpy(ctx.Ytr[sel]).to(dev).float()
            w = torch.from_numpy(ctx.W[sel]).to(dev).float()
            loss = weighted_bce(z, y, w)
            if a.aux_stage3 > 0:                     # colugo: auxiliary stage3 BCE, same targets and weights
                loss = loss + a.aux_stage3 * weighted_bce(net.last_aux_logits, y, w)
            step += 1
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                apply_head_warmup(a, opt, ep if step % spe else ep + 1)
                rows.append({"step": step, "epoch": ep + 1, "loss": None, "nonfinite": True})
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = {g: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None)))
                  if any(p.grad is not None for p in ps) else 0.0 for g, ps in groups.items()}
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            do_uw = step % a.uw_every == 1
            before = {g: torch.cat([p.detach().flatten().float() for p in ps]).clone() for g, ps in groups.items()} if do_uw else None
            scale_before = scaler.get_scale()
            snap = olinguito_cols_snapshot(a, net)          # linsang only (None otherwise)
            scaler.step(opt)
            olinguito_cols_throttle(a, net, snap)
            scaler.update()
            if ema is not None:
                ema.update(net)
            sched.step()
            apply_head_warmup(a, opt, ep if step % spe else ep + 1)   # lr for the NEXT step's epoch
            loss_v = float(loss.detach())
            r = {"step": step, "epoch": ep + 1, "loss": loss_v, "gnorm": gnorm, "clipped": bool(gnorm > a.clip),
                 "lr": opt.param_groups[0]["lr"], "scale": scale_before, **{f"g__{g}": v for g, v in gn.items()}}
            if do_uw:
                for g, ps in groups.items():
                    after = torch.cat([p.detach().flatten().float() for p in ps])
                    r[f"uw__{g}"] = float((after - before[g]).norm() / after.norm().clamp_min(1e-12))
            rows.append(r)
            tot += loss_v
            n_ok += 1
            p_tr.append(torch.sigmoid(z.detach()).cpu().numpy())
            y_tr.append(ctx.Y[sel])
            if len(rows) >= 50:
                with steps_p.open("a") as fh:
                    fh.write("".join(json.dumps(x) + "\n" for x in rows))
                rows = []
        if rows:
            with steps_p.open("a") as fh:
                fh.write("".join(json.dumps(x) + "\n" for x in rows))
        t_train = time.time() - t_ep
        eval_net = ema.module if ema is not None else net
        pv, bad = predict(a, eval_net, ctx, va, dev)
        d = macro_auc(yv, pv)
        vloss = float(weighted_bce(torch.logit(torch.from_numpy(pv).clamp(1e-6, 1 - 1e-6)),
                                   torch.from_numpy(ctx.Y[va]).float(), torch.from_numpy(ctx.W[va]).float()))
        t_auc = macro_auc((np.concatenate(y_tr) > 0.5).astype(int), np.concatenate(p_tr)) if p_tr else float("nan")
        hard, typ = cohort_auc(ctx, va, pv)
        # Collapse diagnostics (coordinator 2026-09-13): a model that "settles at the label mean" shows a val
        # logit spread shrinking toward 0 per label while the loss plateaus. Logits are recovered from the
        # float32 probabilities (clipped at 1e-7, i.e. |logit| <= 16.1).
        pc = np.clip(pv.astype(np.float64), 1e-7, 1 - 1e-7)
        lstd = (np.log(pc) - np.log1p(-pc)).std(0)
        ep_steps = [json.loads(x) for x in steps_p.read_text().splitlines()[-2 * spe:] if x.strip()] if steps_p.exists() else []
        ep_gn = np.array([x["gnorm"] for x in ep_steps if x.get("epoch") == ep + 1 and x.get("gnorm") is not None], float)
        ep_gn_f = ep_gn[np.isfinite(ep_gn)]
        # Per-module gradient norms per epoch (coordinator 2026-09-14, plateau-escape test on markhor-f2-s2): median of
        # the per-step pre-clip group norms already written to the steps log; logging only, no effect on training.
        ep_group_gn = {}
        for g in groups:
            vals = np.array([x[f"g__{g}"] for x in ep_steps
                             if x.get("epoch") == ep + 1 and x.get(f"g__{g}") is not None], float)
            vals = vals[np.isfinite(vals)]
            ep_group_gn[f"gnorm_{g}_median"] = float(np.median(vals)) if len(vals) else None
        row = {"epoch": ep + 1, "loss": tot / max(n_ok, 1), "val_loss": vloss, "holdout": d, "train": t_auc,
               "hard": hard, "typical": typ, "lr": opt.param_groups[0]["lr"], "skipped_steps": skipped,
               "nonfinite_preds": bad, "pred_std": float(pv.std(0).mean()),
               "val_logit_std_mean": float(lstd.mean()), "val_logit_std_min": float(lstd.min()),
               "val_logit_std_per_label": [round(float(v), 4) for v in lstd],
               "gnorm_median": float(np.median(ep_gn_f)) if len(ep_gn_f) else None,
               "gnorm_p95": float(np.percentile(ep_gn_f, 95)) if len(ep_gn_f) else None,
               "gnorm_nonfinite": int((~np.isfinite(ep_gn)).sum()),
               "clip_rate": float((ep_gn_f > a.clip).mean()) if len(ep_gn_f) else None, **ep_group_gn,
               "olinguito_weight_share": olinguito_weight_share(a, net),
               "olinguito_late_wnorm": olinguito_late_wnorm(net),
               "sec": round(time.time() - t_ep), "sec_train": round(t_train),
               "gpu_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20) if dev.type == "cuda" else 0, "card_mib": gpu_used_mib()}
        with curve_p.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        log(f"  {a.out.name} f{fold} ep {ep + 1}/{a.epochs} loss {row['loss']:.4f} val_loss {vloss:.4f} val {d:.4f} "
            f"train {t_auc:.4f} hard {hard:.4f} [{row['sec']}s, mem {row['gpu_max_reserved_mib']} MiB, card {row['card_mib']}]"
            + (f" SKIPPED {skipped}" if skipped else ""))
        if d > best:
            best, best_ep = d, ep + 1
            torch.save({"net": eval_net.state_dict(), "arm": a.arm, "fold": fold, "epoch": best_ep, "holdout": best,
                        "config": {k: str(v) for k, v in vars(a).items()}}, fdir / "best.pt")
            preds_frame(ctx, va, fold, pv).to_csv(fdir / "preds_val.csv", index=False)
        write_report(a.out, title=a.out.name)
        if a.patience and (ep + 1) - best_ep >= a.patience:
            log(f"  early stop at epoch {ep + 1} (best {best:.4f} @ep{best_ep})")
            break
        if a.stop_after and ep + 1 >= a.stop_after:
            log(f"  stop-after: stopping at epoch {ep + 1} of a {a.epochs}-epoch schedule (best {best:.4f} @ep{best_ep})")
            break
    # clean in-sample pass with the selected checkpoint
    net.load_state_dict(torch.load(fdir / "best.pt", map_location=dev, weights_only=False)["net"])
    ptr, _ = predict(a, net, ctx, tr, dev)
    preds_frame(ctx, tr, fold, ptr).to_csv(fdir / "preds_train.csv", index=False)
    train_clean = macro_auc((ctx.Y[tr] > 0.5).astype(int), ptr)
    pvb = pd.read_csv(fdir / "preds_val.csv")[[f"pred__{t}" for t in TARGETS]].to_numpy()
    hard, typ = cohort_auc(ctx, va, pvb)
    curve = [json.loads(x) for x in curve_p.read_text().splitlines() if x.strip()]
    s = {"fold": fold, "best_holdout": best, "best_epoch": best_ep, "last_epoch": curve[-1]["epoch"],
         "last_holdout": curve[-1]["holdout"], "train_clean_best": train_clean, "hard": hard, "typical": typ,
         "n_holdout": int(len(va)), "sec": round(time.time() - t_fold)}
    (fdir / "fold_done.json").write_text(json.dumps(s))
    write_report(a.out, title=a.out.name)
    log(f"  {a.out.name} fold {fold}: BEST {best:.4f} @ep{best_ep} | clean train {train_clean:.4f} | hard {hard:.4f} "
        f"typical {typ:.4f} ({s['sec']}s)")
    del net, opt
    torch.cuda.empty_cache()
    return s, pd.read_csv(fdir / "preds_val.csv")


def run_probes(a, ctx, fold, dev):
    fdir = a.out / f"fold{fold}"
    ck = torch.load(fdir / "best.pt", map_location=dev, weights_only=False)
    net = build_net(a).to(dev)
    net.load_state_dict(ck["net"])
    _, va = fold_positions(a, ctx, fold)
    y = (ctx.Y[va] > 0.5).astype(int)
    probes = {}
    pv, _ = predict(a, net, ctx, va, dev)
    rec = pd.read_csv(fdir / "preds_val.csv")
    auc = macro_auc(y, pv)
    probes["eval_path"] = {"recorded_best": ck["holdout"], "reproduced": auc, "abs_diff": abs(auc - ck["holdout"]),
                           "max_abs_pred_diff_vs_preds_val": float(np.abs(rec[[f"pred__{t}" for t in TARGETS]].to_numpy() - pv).max()),
                           "pass": bool(abs(auc - ck["holdout"]) < 2e-4)}
    std = pv.std(0)
    probes["collapse"] = {"per_label_val_pred_std": {t: float(v) for t, v in zip(TARGETS, std)},
                          "labels_std_below_1e-3": int((std < 1e-3).sum())}
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(va))
    partner = {}
    full = 0
    for r, i in enumerate(va):
        cands = [va[(perm[r] + d) % len(va)] for d in range(200)]
        j = next((c for c in cands if c != i and set(ctx.entries[i].series) <= set(ctx.entries[c].series)), None)
        if j is None:
            j = next(c for c in cands if c != i)
        else:
            full += 1
        partner[int(i)] = int(j)
    ps, _ = predict(a, net, ctx, va, dev, coord_partner=partner)
    probes["geometry_shuffle"] = {"auc_true": auc, "auc_shuffled": macro_auc(y, ps), "delta": macro_auc(y, ps) - auc,
                                  "partners_with_all_slots": f"{full}/{len(va)}",
                                  "max_abs_pred_change": float(np.abs(ps - pv).max())}
    sd = {}
    for k in range(6):
        keep = torch.ones(6, dtype=torch.bool, device=dev)
        keep[k] = False
        has_other = ctx.present[va][:, [x for x in range(6) if x != k]].any(1)
        pk, _ = predict(a, net, ctx, va, dev, slot_keep_override=keep)
        m = has_other
        sd[D.SLOT_NAMES[k]] = {"auc_without": macro_auc(y[m], pk[m]), "auc_with_same_studies": macro_auc(y[m], pv[m]),
                               "delta": macro_auc(y[m], pk[m]) - macro_auc(y[m], pv[m]),
                               "n_studies_with_slot": int(ctx.present[va][:, k].sum())}
    probes["slot_drop"] = sd
    meta_p = a.out / f"fold{fold}_meta.json"
    meta = json.loads(meta_p.read_text())
    meta["probes"] = probes
    meta_p.write_text(json.dumps(meta, indent=1))
    write_report(a.out, title=a.out.name)
    log("PROBES " + json.dumps(probes, indent=1))


def main() -> None:
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cmd.txt").write_text(" ".join(sys.argv) + "\n")
    dev = torch.device(a.device)
    if a.arm == "kouprey":
        need = {"slicetok": K.SLICETOK, "rawtok": a.rawtok_dir, "fusion": K.SLICETOK}.get(a.features, K.SLICES)
        if not np.load(need / "done.npy").all():
            raise SystemExit(f"{need} incomplete")
    elif not np.load(a.tokens / "done.npy").all():
        raise SystemExit(f"{a.tokens} incomplete")
    ctx = Ctx(a)
    folds = [int(x) for x in a.folds.split(",")]
    if a.lr_range:
        run_lr_range(a, ctx, dev)
        return
    if a.probe:
        for f in folds:
            run_probes(a, ctx, f, dev)
        return
    t0, summaries, parts = time.time(), [], []
    for fold in folds:
        s, df = run_fold(a, ctx, fold, dev)
        summaries.append(s)
        parts.append(df)
        pd.concat(parts).to_csv(a.out / "oof.csv", index=False)
        json.dump({"per_fold": summaries}, open(a.out / "folds_progress.json", "w"), indent=1)
    vals = [s["best_holdout"] for s in summaries]
    kou = a.arm == "kouprey"
    pca = {} if kou else (json.loads((a.tokens / "pca_fit.json").read_text()) if (a.tokens / "pca_fit.json").is_file() else {})
    tw = None if kou else token_width(a)
    json.dump({"cv_mean": float(np.mean(vals)), "cv_sd": float(np.std(vals)),
               "per_fold": {f"fold{s['fold']}": s["best_holdout"] for s in summaries},
               "per_fold_detail": summaries, "epochs": a.epochs, "img": 336, "slices": "all",
               "seed": a.seed, "wall_time_s": round(time.time() - t0),
               "variant": {"design": "lift3d", "arm": a.out.name, "family": a.arm, "token_cache": ("cache/lift3d_slices_336 (raw pixels)" if kou else os.path.relpath(a.tokens.resolve(), PROJECT)),
                           "encoder": (f"3D ResNet width {a.width}, from scratch" if kou else "vit_base_patch14_dinov2.lvd142m frozen"),
                           "pca": (None if kou else f"PCA-{tw} (explained {pca.get('explained_' + str(tw))})"),
                           "grid": (f"{a.grid_n}^3 @ {a.voxel_mm} mm, pool {a.pool}" if kou else "32^3 @ 4.5 mm" if a.arm == "tamaraw" else "none"), "batch": a.batch, "lr": a.lr,
                           "head_lr_mult": a.head_lr_mult, "wd": a.wd, "slot_drop": a.slot_drop, "token_drop": a.token_drop,
                           "jitter": bool(a.jitter and a.arm in ("tamaraw", "kouprey")), "jitter_scale": a.jitter_scale,
                           "readout": ("GAP||GMP -> MLP" if kou else f"top-{a.topk} of {a.readout}^3" if a.arm == "tamaraw" else f"top-{a.topk_frac} per series -> max"),
                           "patience": a.patience, "labels": ctx.label_src, "overfit": a.overfit,
                           "mixed_position_rule": "ref-slot centre; slots >100 mm away absent",
                           "route_head": a.route_head, "anywhere_max": bool(a.anywhere_max),
                           "train_label_table": (str(a.train_label_table) if a.train_label_table else None)}},
              open(a.out / "scores_folds.json", "w"), indent=1)
    write_report(a.out, title=a.out.name)
    log("---- summary ----")
    for s in summaries:
        log(f"  fold {s['fold']}: {s['best_holdout']:.4f} @ep{s['best_epoch']} (last {s['last_holdout']:.4f} @ep{s['last_epoch']})")


if __name__ == "__main__":
    main()
