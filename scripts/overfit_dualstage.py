"""Component-overfit test for the dual-stage architecture — a PLUMBING TEST, not a verdict.

Per `nn-forensics`: before any statement about whether this architecture helps, prove it
is wired correctly. This script memorises a handful of studies and reports the checks
that would catch a silently-broken build:

  1. stem inflation preserves the pretrained activation scale
  2. no all-zero sample reaches the shared trunk (the gather/scatter contract)
  3. shapes through every stage
  4. gradients reach the SHARED trunk, the per-slot stems and the new modules
  5. stage 1 can drive train loss to ~0 and train macro-AUC to ~1
  6. stage 2 initialises bit-for-bit equal to stage 1
  7. stage 2 can overfit too, and its gate / combiner actually move off their init

Usage:
    uv run python scripts/overfit_dualstage.py --studies 24 --epochs 40
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import thread_guard  # noqa: F401,E402  — must precede numpy/torch

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import config  # noqa: E402
from dualstage.data import (build_subset_cache, ensure_root, load_targets,  # noqa: E402
                            pick_diverse_studies, take_window)
from dualstage.loops import compute_loss, predict, train_epochs  # noqa: E402
from dualstage.model import DualStageNet  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

SCRATCH = Path("/tmp/claude-1000/-home-babi-projects-rsna-knee-abnormality-2026/"
               "67d32a1a-796f-4b68-ac6d-0ab7e3e3c824/scratchpad")


def log(*a):
    print(*a, flush=True)


def rule(title: str) -> None:
    log(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def get_data(n_studies: int, force: bool):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    blob = SCRATCH / f"overfit_cache_n{n_studies}_k{config.K_CACHE}_{config.IMG}.npz"
    train_df = pd.read_csv(ensure_root() / "train.csv")

    if blob.is_file() and not force:
        z = np.load(blob, allow_pickle=True)
        uids = list(z["uids"])
        log(f"cache: reused {blob.name}")
        cache, mask = z["cache"], z["mask"]
    else:
        picked = pick_diverse_studies(train_df, n_studies)
        uids, cache, mask = build_subset_cache(picked, log=log)
        np.savez(blob, uids=np.array(uids), cache=cache, mask=mask)
        log(f"cache: wrote {blob.name}")

    y, w, src = load_targets(train_df, uids)
    return uids, cache, mask, y, w, src


# --------------------------------------------------------------------------- #
# forensics
# --------------------------------------------------------------------------- #

def check_stem_inflation(model: DualStageNet, x12: torch.Tensor, dev) -> None:
    """The 3/k rescale must keep the stem's output scale where pretraining left it."""
    import timm
    from dualstage.stems import inflate_stem_weight

    ref = timm.create_model(config.BACKBONE, pretrained=True, num_classes=0).to(dev).eval()
    x3 = x12[:, :3]
    with torch.no_grad():
        out3 = torch.nn.functional.conv2d(x3, ref.conv_stem.weight, stride=2, padding=1)
        w12 = inflate_stem_weight(ref.conv_stem.weight.data, config.K_FEED)
        out12 = torch.nn.functional.conv2d(x12, w12, stride=2, padding=1)
        w_bad = ref.conv_stem.weight.data.repeat(1, 4, 1, 1)[:, :config.K_FEED]
        out_bad = torch.nn.functional.conv2d(x12, w_bad, stride=2, padding=1)
    log(f"  pretrained 3ch stem out : mean {out3.mean():+.4f}  std {out3.std():.4f}")
    log(f"  inflated 12ch (x3/k)    : mean {out12.mean():+.4f}  std {out12.std():.4f}"
        f"   ratio std {out12.std() / out3.std():.3f}")
    log(f"  inflated 12ch (NO scale): mean {out_bad.mean():+.4f}  std {out_bad.std():.4f}"
        f"   ratio std {out_bad.std() / out3.std():.3f}   <- what we avoided")
    del ref
    torch.cuda.empty_cache()


def check_no_blank_in_trunk(model: DualStageNet, imgs, present) -> None:
    """Assert the gather contract: every sample entering the trunk carries real pixels."""
    seen = {}

    def hook(_m, inp, _out):
        t = inp[0]
        seen["n"] = t.shape[0]
        flat = t.reshape(t.shape[0], -1)
        seen["n_blank"] = int((flat.abs().sum(1) == 0).sum().item())

    h = model.trunk.blocks.register_forward_hook(hook)
    with torch.no_grad():
        model(imgs, present)
    h.remove()

    b, s = present.shape
    n_present = int(present.sum().item())
    log(f"  batch (B, S)            : ({b}, {s}) -> {b * s} naive slot-images")
    log(f"  samples entering trunk  : {seen['n']}  (expected {n_present} present pairs)")
    log(f"  all-zero samples in     : {seen['n_blank']}")
    log(f"  FLOPs saved vs naive    : {100 * (1 - n_present / (b * s)):.1f}%")
    assert seen["n"] == n_present, "gather sent the wrong number of samples to the trunk"
    assert seen["n_blank"] == 0, "a blank sample reached the trunk — BN stats would be polluted"


def check_grad_flow(model: DualStageNet, imgs, present, y, w, arm: str) -> None:
    """Gradients must reach the SHARED trunk, not just the fresh modules.

    Uses the arm's actual loss, aux terms included — checking against the combined loss
    alone would report the PRE arm's probes as dead when they are simply not in it.
    """
    model.zero_grad(set_to_none=True)
    compute_loss(model, model(imgs, present), y, w, present, arm).backward()

    def gnorm(params):
        gs = [p.grad.norm().item() for p in params if p.grad is not None]
        return (float(np.sqrt(sum(g * g for g in gs))), len(gs))

    groups = {
        "trunk.blocks[0] (shared, earliest)": list(model.trunk.blocks[0].parameters()),
        "trunk.blocks[6] (shared, deepest)": list(model.trunk.blocks[6].parameters()),
        "trunk.conv_head (shared)": list(model.trunk.conv_head.parameters()),
        "stems[0] (slot 0, unshared)": list(model.stems.convs[0].parameters()),
        "stems[5] (slot 5, unshared)": list(model.stems.convs[5].parameters()),
        "proj": list(model.proj.parameters()),
    }
    if model.stage == 2:
        groups["attn.gate"] = [model.attn.gate]
        groups["attn (qkv/out)"] = list(model.attn.attn.parameters())
        groups["heads[0]"] = list(model.heads[0].parameters())
        groups["w_combine"] = [model.w_combine]
        groups["probes[0]"] = list(model.probes[0].parameters())
    else:
        groups["head1"] = list(model.head1.parameters())

    for name, ps in groups.items():
        n, k = gnorm(ps)
        flag = "  <- ZERO" if n == 0.0 else ""
        log(f"  {name:36s} |grad| {n:.3e}  ({k} tensors){flag}")
    model.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--arm", choices=["post", "pre"], default="post")
    ap.add_argument("--gate-init", type=float, default=0.0)
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    curve_path = SCRATCH / f"overfit_curve_{args.arm}.jsonl"
    curve_path.unlink(missing_ok=True)

    rule("DATA")
    uids, C, M, Y, W, src = get_data(args.studies, args.rebuild_cache)
    yb = (Y > 0.5).astype(int)
    log(f"  studies                 : {len(uids)}")
    log(f"  label source            : {src}")
    log(f"  slots present           : {int(M.sum())}/{M.size}  "
        f"(mean {M.sum(1).mean():.2f}/6 per study)")
    log(f"  positives per target    : {yb.sum(0).tolist()}")
    log(f"  targets with both class : {int(((yb.sum(0) > 0) & (yb.sum(0) < len(uids))).sum())}/12")

    rule("BUILD")
    t0 = time.time()
    model = DualStageNet(norm="bn", pretrained=True).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"  DualStageNet(stage=1)   : {n_par / 1e6:.2f}M params, built in {time.time() - t0:.1f}s")
    log(f"  stems                   : {sum(p.numel() for p in model.stems.parameters()) / 1e3:.1f}k")
    log(f"  trunk                   : {sum(p.numel() for p in model.trunk.parameters()) / 1e6:.2f}M")

    imgs0 = take_window(torch.from_numpy(C[:args.batch]).to(dev),
                        config.K_FEED, config.K_CACHE, jitter=False)
    pres0 = torch.from_numpy(M[:args.batch]).to(dev).bool()
    y0 = torch.from_numpy(Y[:args.batch]).to(dev)
    w0 = torch.from_numpy(W[:args.batch]).to(dev)

    rule("CHECK 1 — stem inflation preserves the pretrained activation scale")
    idx0 = pres0.nonzero(as_tuple=False)
    x12 = imgs0[idx0[:, 0], idx0[:, 1]].float().div(255.0)
    x12 = (x12 - model.px_mean) / model.px_std
    check_stem_inflation(model, x12, dev)

    rule("CHECK 2 — no blank sample reaches the shared trunk")
    check_no_blank_in_trunk(model, imgs0, pres0)

    rule("CHECK 3 — shapes")
    with torch.no_grad():
        tok, skip = model.encode(imgs0, pres0)
        z1 = model.forward_stage1(imgs0, pres0)
    log(f"  imgs                    : {tuple(imgs0.shape)}  {imgs0.dtype}")
    log(f"  tokens (post proj)      : {tuple(tok.shape)}")
    log(f"  stem skip (GAP)         : {tuple(skip.shape)}")
    log(f"  stage-1 logits          : {tuple(z1.shape)}")

    rule("CHECK 4 — gradient flow, stage 1")
    check_grad_flow(model, imgs0, pres0, y0, w0, args.arm)

    rule(f"STAGE 1 — overfit {len(uids)} studies, {args.epochs} epochs")
    log("  LRs are 10-30x production (trunk 1e-4 / stems 1e-3 / new 3e-3): a memorisation")
    log("  test needs to move the trunk, production values deliberately do not.")
    c1 = train_epochs(model, C, M, Y, W, dev, epochs=args.epochs, batch=args.batch,
                      lrs=(1e-4, 1e-3, 3e-3), arm=args.arm, jitter=False,
                      slot_drop=0.0, tag="stage1", curve_path=curve_path, log=log)

    rule("CHECK 6 — stage-2 exact-equivalence warm start")
    model.eval()
    with torch.no_grad():
        before = model.forward_stage1(imgs0, pres0).clone()
    model.promote_to_stage2(gate_init=args.gate_init)
    model.eval()
    with torch.no_grad():
        after = model.forward_stage2(imgs0, pres0)["final"]
    delta = (after - before).abs().max().item()
    log(f"  max |stage2 - stage1|   : {delta:.3e}")
    log(f"  gate g                  : {model.attn.gate.item():.1f}")
    log(f"  w_combine (softmax)     : uniform = {1 / config.N_SLOT:.4f}, "
        f"actual = {torch.softmax(model.w_combine, 1).unique().tolist()[:1]}")
    assert delta < 1e-4, f"stage 2 is NOT equivalent to stage 1 at init (delta {delta:.3e})"
    log("  PASS — stage 2 starts bit-for-bit at stage 1")

    auc_s1 = macro_auc(yb, predict(model, C, M, dev, args.batch))
    log(f"  stage-2 epoch-0 train AUC: {auc_s1:.4f}  (stage-1 final {c1[-1]['train_auc']:.4f})")

    rule("CHECK 4b — gradient flow, stage 2")
    check_grad_flow(model, imgs0, pres0, y0, w0, args.arm)

    rule(f"STAGE 2 — arm {args.arm.upper()}, overfit, {args.epochs} epochs")
    c2 = train_epochs(model, C, M, Y, W, dev, epochs=args.epochs, batch=args.batch,
                      lrs=(1e-4, 1e-3, 3e-3), arm=args.arm, jitter=False,
                      slot_drop=0.0, tag=f"stage2-{args.arm}", curve_path=curve_path,
                      log=log)

    rule("SUMMARY")
    log(f"  stage 1 : loss {c1[0]['loss']:.4f} -> {c1[-1]['loss']:.4f}   "
        f"train AUC {c1[0]['train_auc']:.4f} -> {c1[-1]['train_auc']:.4f}")
    log(f"  stage 2 : loss {c2[0]['loss']:.4f} -> {c2[-1]['loss']:.4f}   "
        f"train AUC {c2[0]['train_auc']:.4f} -> {c2[-1]['train_auc']:.4f}")
    log(f"  gate g  : 0.0000 -> {c2[-1]['gate']:+.4f}   "
        f"(the attention had to earn its contribution)")
    log(f"  w_combine std : 0.0000 -> {c2[-1]['w_combine_std']:.4f}  "
        f"(0 = uniform slot weighting)")
    log(f"  curves  : {curve_path}")


if __name__ == "__main__":
    main()
