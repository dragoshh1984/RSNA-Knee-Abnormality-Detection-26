"""Train the DPT branch ALONE, then fuse it with the DINOv2 CLS path.

WHY THIS EXISTS -- the measurement that motivated it:

`self.dpt_gate` is one learnable scalar multiplying the decoder's output before it is added to
the CLS feature (`f = f + dpt_gate * branch_proj(decoder_out)`). Trained jointly from scratch,
gradient descent drives it to zero every time:

    m1-attn       (init 0.0)  ->  0.0004 after 5 epochs, ~0.001 through 60 epochs, both seeds
    m1b-opendeep  (init 0.1)  ->  0.0174 -> 0.0053 -> 0.0021 in THREE epochs, on live taps 9-12

That second run is the informative one: the scalar was pre-set high and attached to the four
layers post-hoc ablation says carry the signal, and the optimiser still shrank it 48x. Reducing
the decoder's contribution REDUCED the loss. Meanwhile `a0-spatial-attn` -- a plain pool on the
final layer's patch tokens, no decoder -- is the one arm whose scalar gradient descent GREW
(0.006 -> 0.039).

The obvious confound: the decoder is randomly initialised and must become useful while competing
against a CLS path that is already pre-trained and good. It never gets the chance, because the
cheapest way to cut the loss early is to mute the noisy new branch. This script removes the
competition:

  PHASE A  --cls-off 1, gate forced to 1.0. The CLS contribution is zeroed, so the dense branch
           is the ONLY route to the loss and must solve the task by itself. Its held-out AUC is
           a number this project does not have: how good are DINOv2 patch tokens through a DPT
           neck, standing alone?

  PHASE B  --init-from <phase A best.pt>, CLS back on. The decoder arrives already trained, so
           if the scalar still collapses it is not because the branch had nothing to offer yet.

Neither phase is a screen result on its own; phase B is the one comparable to the control.

Usage:
    uv run python scripts/dpt_twophase.py --arm m1-attn --seed 2026
    uv run python scripts/dpt_twophase.py --arm m1-attn --dry-run
    uv run python scripts/dpt_twophase.py --arm m1-attn --phase b   # reuse an existing phase A
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import dpt_arms as A  # noqa: E402

TRAIN = PROJECT / "scripts" / "train_v2_folds.py"
OUT_ROOT = PROJECT / "models" / "dpt-twophase"


def curve_best(out: Path) -> dict:
    f = out / f"fold{A.SCREEN_FOLD}_curve.jsonl"
    if not f.is_file():
        return {}
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    starts = [i for i, r in enumerate(rows) if r.get("epoch") == 1]
    rows = rows[starts[-1]:] if starts else rows
    if not rows:
        return {}
    b = max(rows, key=lambda r: r.get("holdout", -1))
    gates = {k: v for k, v in rows[-1].items() if k.startswith("g_")}
    trace = [round(r.get("g_dpt_gate", 0.0), 4) for r in rows]
    return {"best": b.get("holdout"), "epoch": b.get("epoch"), "train": b.get("train"),
            "epochs_ran": len(rows), "gates_final": gates, "gate_trace": trace}


def run(tag: str, arm: str, extra: dict, out: Path, dry: bool, epochs: int | None) -> dict:
    ex = {"--folds": str(A.SCREEN_FOLD), "--out": str(out), **extra}
    if epochs:
        ex["--epochs"] = str(epochs)
    cmd = [sys.executable, str(TRAIN)] + A.argv(arm, ex)
    print(f"\n### {tag}\n{' '.join(cmd)}")
    if dry:
        return {"dry_run": True}
    if (out / "scores_folds.json").is_file():
        print(f"### {tag}: already complete, reusing")
        return curve_best(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"fold{A.SCREEN_FOLD}_curve.jsonl").unlink(missing_ok=True)
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
    r = subprocess.run(cmd, cwd=PROJECT)
    if r.returncode != 0:
        return {"error": f"exit {r.returncode}"}
    return curve_best(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="m1-attn", help="any DPT arm from dpt_arms.py")
    ap.add_argument("--seed", type=int, default=A.SCREEN_SEEDS[0])
    ap.add_argument("--phase", default="ab", choices=["a", "b", "ab"])
    ap.add_argument("--lr-new-a", type=float, default=3e-4,
                    help="phase-A LR for the new (non-encoder) params. Default 3e-4 rather than "
                         "the project's 1e-3: at 1e-3 the branch-alone run collapsed at the "
                         "OneCycle peak (epoch 9). See the comment in main().")
    ap.add_argument("--lr-new-b", type=float, default=3e-4,
                    help="phase-B LR for new params. Also 3e-4: phase B fine-tunes a converged "
                         "checkpoint and 1e-3 destroyed it (see the comment in main()).")
    ap.add_argument("--lr-schedule-b", default="cosine",
                    choices=["onecycle", "cosine", "flat"],
                    help="phase B fine-tunes a converged checkpoint, so it decays only. "
                         "OneCycle ramps UP from an already-good solution and damaged it at "
                         "both 1e-3 and 3e-4 -- epoch 1 stayed the best epoch in both runs.")
    ap.add_argument("--epochs-a", type=int, default=None)
    ap.add_argument("--epochs-b", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if A.flags(args.arm).get("--dpt") != "1":
        raise SystemExit(f"{args.arm} has no DPT neck")
    a_out = OUT_ROOT / f"{args.arm}-phaseA-s{args.seed}"
    b_out = OUT_ROOT / f"{args.arm}-phaseB-s{args.seed}"
    res = {}

    if "a" in args.phase:
        # Gate forced to 1.0: with the CLS contribution zeroed, a gate at 0 would mean the model
        # has no input at all.
        # lr_new 3e-4, not the project default 1e-3. MEASURED: at 1e-3 this run collapsed at
        # exactly the OneCycle LR peak -- 881 steps/epoch x 60 epochs x pct_start 0.15 puts the
        # peak at epoch 9.0, and epochs 9-10 went loss 0.4607 -> 0.4843 with train AUC 0.7916 ->
        # 0.5922 and held-out 0.7552 -> 0.5904. Loss, train AND held-out all worsened together,
        # so it was the optimiser leaving its solution, not overfitting. The other arms tolerate
        # 1e-3 because the pre-trained CLS path carries the model and a scrambled decoder costs
        # nothing; with --cls-off the 3.38M random conv weights ARE the model. Phase A is a
        # pre-training step compared against nothing, so its LR is free to differ; phase B keeps
        # the project default and stays comparable to the control.
        # (evidence kept: models/dpt-twophase/*-phaseA-*-lr1e3-COLLAPSED/)
        res["phaseA"] = run(f"{args.arm} PHASE A (branch alone)", args.arm,
                            {"--cls-off": "1", "--dpt-gate-init": "1.0",
                             "--lr-new": str(args.lr_new_a),
                             "--seed": str(args.seed)}, a_out, args.dry_run, args.epochs_a)

    if "b" in args.phase:
        ck = a_out / f"fold{A.SCREEN_FOLD}" / "best.pt"
        if not args.dry_run and not ck.is_file():
            raise SystemExit(f"phase A checkpoint missing at {ck}; run --phase a first")
        # lr_new 3e-4 here too. MEASURED at the project default 1e-3: phase B loads a CONVERGED
        # checkpoint (train 0.95, loss 0.36) and OneCycle then ramps lr_new toward 1e-3, a
        # from-scratch learning rate applied to an already-trained model. It tore the checkpoint
        # apart before even reaching the epoch-9 LR peak: loss 0.3623 -> 0.3914, train 0.9431 ->
        # 0.9164, held-out 0.8406 -> 0.8332 across four epochs, ALL worsening together. The
        # scalar's fall (0.796 -> 0.613) was part of that damage, not a verdict on the branch.
        # Evidence kept: models/dpt-twophase/*-phaseB-*-lr1e3-DEGRADED/
        res["phaseB"] = run(f"{args.arm} PHASE B (fuse with CLS)", args.arm,
                            {"--init-from": str(ck), "--dpt-gate-init": "1.0",
                             "--lr-new": str(args.lr_new_b),
                             "--lr-schedule": args.lr_schedule_b,
                             "--seed": str(args.seed)}, b_out, args.dry_run, args.epochs_b)

    if args.dry_run:
        print("\nnothing was run.")
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_ROOT / f"{args.arm}-s{args.seed}.json", "w"), indent=1)
    print(f"\n---- {args.arm} seed {args.seed} ----")
    for k, v in res.items():
        if "best" not in v:
            print(f"  {k}: {v}"); continue
        print(f"  {k}: best {v['best']:.4f} @ep{v['epoch']} (train {v['train']:.4f}, "
              f"{v['epochs_ran']} ep)  gates {v['gates_final']}")
        print(f"       gate trace: {v['gate_trace']}")
    print("\n  Phase A is a STANDALONE score -- the dense branch with no CLS path, not comparable "
          "to the control.\n  Phase B is the comparable number; the control is base-s"
          f"{args.seed} in models/dpt-screen.")
    print("  The question phase B answers: does the scalar still collapse when the branch "
          "arrives ALREADY TRAINED?")


if __name__ == "__main__":
    main()
