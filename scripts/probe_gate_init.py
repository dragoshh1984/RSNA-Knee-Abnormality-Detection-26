"""Does the zero-init attention gate deadlock stage 2?

CHECK 4b of the component-overfit test found dL/dW_attn == 0 exactly at stage-2 init.
That is structural: h = tok + g * attn(tok) with g = 0 multiplies the attention branch
by zero before it reaches the loss, so the attention's projection weights receive no
gradient at all. They can only start learning once g has drifted off zero — and g's own
gradient is the inner product of the loss gradient with an untrained, uninformative
attention output.

This script measures whether that deadlock resolves in practice, by training the SAME
stage-1 checkpoint into stage 2 at several gate initialisations and reporting the
attention's gradient norm and the score it reaches.

Stage 1 is deliberately trained to a SHORT horizon so headroom remains — running stage 2
from a checkpoint that already scores 1.0 leaves no gradient signal and would confound
the comparison.

Usage:
    uv run python scripts/probe_gate_init.py --studies 24 --epochs1 12 --epochs2 20
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import thread_guard  # noqa: F401,E402  — must precede numpy/torch

import argparse  # noqa: E402
import copy  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import config  # noqa: E402
from dualstage.data import build_subset_cache, ensure_root, load_targets, pick_diverse_studies  # noqa: E402
from dualstage.loops import batch_of, compute_loss, predict, train_epochs  # noqa: E402
from dualstage.model import DualStageNet  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

SCRATCH = Path("/tmp/claude-1000/-home-babi-projects-rsna-knee-abnormality-2026/"
               "67d32a1a-796f-4b68-ac6d-0ab7e3e3c824/scratchpad")
OVERFIT_LRS = (1e-4, 1e-3, 3e-3)


def log(*a):
    print(*a, flush=True)


def rule(t):
    log(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def get_data(n_studies: int):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    blob = SCRATCH / f"overfit_cache_n{n_studies}_k{config.K_CACHE}_{config.IMG}.npz"
    train_df = pd.read_csv(ensure_root() / "train.csv")
    if blob.is_file():
        z = np.load(blob, allow_pickle=True)
        uids, cache, mask = list(z["uids"]), z["cache"], z["mask"]
    else:
        uids, cache, mask = build_subset_cache(pick_diverse_studies(train_df, n_studies),
                                               log=log)
        np.savez(blob, uids=np.array(uids), cache=cache, mask=mask)
    y, w, _ = load_targets(train_df, uids)
    return uids, cache, mask, y, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, default=24)
    ap.add_argument("--epochs1", type=int, default=12)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--arm", choices=["post", "pre"], default="post")
    ap.add_argument("--gates", type=float, nargs="+", default=[0.0, 0.01, 0.1])
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uids, C, M, Y, W, = get_data(args.studies)
    yb = (Y > 0.5).astype(int)

    rule(f"STAGE 1 — short horizon ({args.epochs1} epochs), leaving headroom for stage 2")
    ckpt = SCRATCH / f"stage1_n{args.studies}_e{args.epochs1}.pt"
    model = DualStageNet(norm="bn", pretrained=True).to(dev)
    if ckpt.is_file():
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        log(f"  reused {ckpt.name}")
    else:
        train_epochs(model, C, M, Y, W, dev, epochs=args.epochs1, batch=args.batch,
                     lrs=OVERFIT_LRS, arm=args.arm, tag="stage1",
                     curve_path=SCRATCH / "gate_probe.jsonl", log=log, verbose_every=4)
        torch.save(model.state_dict(), ckpt)
    auc1 = macro_auc(yb, predict(model, C, M, dev, args.batch))
    log(f"  stage-1 train macroAUC : {auc1:.4f}   (headroom to 1.0: {1 - auc1:.4f})")
    stage1_state = copy.deepcopy(model.state_dict())

    results = []
    for g0 in args.gates:
        rule(f"STAGE 2 — gate_init = {g0}")
        m2 = DualStageNet(norm="bn", pretrained=False).to(dev)
        m2.load_state_dict(stage1_state)
        m2.promote_to_stage2(gate_init=g0)

        # equivalence at init
        m2.eval()
        with torch.no_grad():
            imgs, mm, _, _ = batch_of(C, M, Y, W, np.arange(args.batch), dev, False, 0.0)
            d = (m2.forward_stage2(imgs, mm)["final"]
                 - m2.forward_stage1(imgs, mm)).abs().max().item()
        auc0 = macro_auc(yb, predict(m2, C, M, dev, args.batch))

        # gradient into the attention at step 0
        m2.train()
        m2.zero_grad(set_to_none=True)
        imgs, mm, y, w = batch_of(C, M, Y, W, np.arange(args.batch), dev, False, 0.0)
        compute_loss(m2, m2(imgs, mm), y, w, mm, args.arm).backward()
        g_attn0 = float(np.sqrt(sum(p.grad.norm().item() ** 2
                                    for p in m2.attn.attn.parameters()
                                    if p.grad is not None)))
        m2.zero_grad(set_to_none=True)
        log(f"  max |stage2 - stage1| at init : {d:.3e}")
        log(f"  train AUC at init             : {auc0:.4f}  (stage 1 = {auc1:.4f})")
        log(f"  |grad| into attention at step0: {g_attn0:.3e}"
            + ("   <- DEADLOCK: attention cannot learn" if g_attn0 == 0.0 else ""))

        curve = train_epochs(m2, C, M, Y, W, dev, epochs=args.epochs2, batch=args.batch,
                             lrs=OVERFIT_LRS, arm=args.arm, tag=f"stage2-g{g0}",
                             curve_path=SCRATCH / "gate_probe.jsonl", log=log,
                             verbose_every=5)
        results.append({"gate_init": g0, "equiv_delta": d, "auc_init": auc0,
                        "grad_attn_step0": g_attn0,
                        "auc_final": curve[-1]["train_auc"],
                        "gate_final": curve[-1]["gate"],
                        "grad_attn_mean_final_ep": curve[-1]["attn_grad"]})
        del m2
        torch.cuda.empty_cache()

    rule("SUMMARY — gate initialisation")
    log(f"  stage-1 train AUC = {auc1:.4f}\n")
    log(f"  {'gate0':>7} {'|s2-s1|':>10} {'AUC@init':>9} {'|g_attn|@0':>12} "
        f"{'AUC final':>10} {'gate final':>11} {'|g_attn| last ep':>17}")
    for r in results:
        log(f"  {r['gate_init']:>7.3f} {r['equiv_delta']:>10.2e} {r['auc_init']:>9.4f} "
            f"{r['grad_attn_step0']:>12.3e} {r['auc_final']:>10.4f} "
            f"{r['gate_final']:>+11.4f} {r['grad_attn_mean_final_ep']:>17.3e}")


if __name__ == "__main__":
    main()
