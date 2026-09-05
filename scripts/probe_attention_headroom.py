"""Is the stage-2 attention inert, or was there simply nothing left to learn?

The first overfit test ran stage 2 from a stage-1 checkpoint that already scored train
macro-AUC 1.0000. With no residual signal, every stage-2 gradient is near zero and a
dead gate is uninformative. This script re-runs stage 2 from a DELIBERATELY UNDERFIT
stage-1 checkpoint, where headroom exists, and separates three explanations:

  A  ctrl-stage1      continue stage 1                  -> what more training alone buys
  E  s2-attn-OFF      stage 2, gate pinned at 0         -> what the 6 heads + skip +
                                                          combiner buy WITHOUT attention
  B  s2-gate-learned  stage 2, scalar gate from 0       -> does the optimiser turn it on
  C  s2-attn-FORCED   stage 2, gate pinned at 1         -> can attention help at all
  D  s2-layerscale    stage 2, per-channel gate at 1e-2 -> does a finer knob find a
                                                          useful subspace

The decisive comparison is C/D against E, not against A: same head capacity on both
sides, the only difference being cross-slot mixing.

Also reported, because it can make a dead gate the CORRECT answer rather than a broken
one: the mean pairwise cosine between the 6 slot tokens. If the shared trunk maps every
modality to nearly the same vector, attention has nothing to mix.

Usage:
    uv run python scripts/probe_attention_headroom.py --studies 64 --target-auc 0.82
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from dualstage import config  # noqa: E402
from dualstage.data import build_subset_cache, ensure_root, load_targets, pick_diverse_studies  # noqa: E402
from dualstage.loops import batch_of, predict, train_epochs  # noqa: E402
from dualstage.model import DualStageNet  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

SCRATCH = Path("/tmp/claude-1000/-home-babi-projects-rsna-knee-abnormality-2026/"
               "67d32a1a-796f-4b68-ac6d-0ab7e3e3c824/scratchpad")
OVERFIT_LRS = (1e-4, 1e-3, 3e-3)

ARMS = [
    # (key, label, stage2?, gate_init, per_channel, trainable)
    ("A_ctrl_stage1",    "A  stage-1 continued (control)",      False, None, False, False),
    ("E_s2_attn_off",    "E  stage-2, attention OFF (g=0 pin)",  True, 0.0,  False, False),
    ("B_s2_gate_learn",  "B  stage-2, scalar gate learned",      True, 0.0,  False, True),
    ("C_s2_attn_forced", "C  stage-2, attention FORCED (g=1)",   True, 1.0,  False, False),
    ("D_s2_layerscale",  "D  stage-2, per-channel gate 1e-2",    True, 1e-2, True,  True),
]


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
        log(f"cache: reused {blob.name}")
    else:
        uids, cache, mask = build_subset_cache(pick_diverse_studies(train_df, n_studies),
                                               log=log)
        np.savez(blob, uids=np.array(uids), cache=cache, mask=mask)
    y, w, _ = load_targets(train_df, uids)
    return uids, cache, mask, y, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10, help="stage-1 epochs to search")
    ap.add_argument("--target-auc", type=float, default=0.82,
                    help="pick the stage-1 checkpoint closest to this train AUC")
    ap.add_argument("--epochs2", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arm", choices=["post", "pre"], default="post")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run only these arm keys (default: all)")
    args = ap.parse_args()
    arms = [a for a in ARMS if args.only is None or a[0] in args.only]

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    curve_path = SCRATCH / "attn_headroom.jsonl"
    if args.only is None:
        curve_path.unlink(missing_ok=True)   # a subset rerun must not wipe prior arms

    uids, C, M, Y, W = get_data(args.studies)
    yb = (Y > 0.5).astype(int)
    log(f"studies {len(uids)}  slots {int(M.sum())}/{M.size} "
        f"(mean {M.sum(1).mean():.2f}/6)  batch {args.batch}")

    # ---- stage 1, saving every epoch, then pick an UNDERFIT checkpoint ---- #
    rule(f"STAGE 1 — {args.warmup} epochs, keeping every checkpoint")
    ck_dir = SCRATCH / f"s1_ckpts_n{args.studies}"
    ck_dir.mkdir(exist_ok=True)
    model = DualStageNet(norm="bn", pretrained=True).to(dev)
    hist = []
    if not (ck_dir / f"ep{args.warmup}.pt").is_file():
        for ep in range(1, args.warmup + 1):
            c = train_epochs(model, C, M, Y, W, dev, epochs=1, batch=args.batch,
                             lrs=OVERFIT_LRS, arm=args.arm, tag="stage1",
                             curve_path=curve_path, log=lambda *a: None)
            torch.save(model.state_dict(), ck_dir / f"ep{ep}.pt")
            hist.append({"epoch": ep, **{k: c[0][k] for k in ("loss", "train_auc")}})
            log(f"  epoch {ep:3d}/{args.warmup}  loss {c[0]['loss']:.4f}  "
                f"train macroAUC {c[0]['train_auc']:.4f}   -> ep{ep}.pt")
        (ck_dir / "hist.json").write_text(json.dumps(hist))
    else:
        hist = json.loads((ck_dir / "hist.json").read_text())
        log("  reused checkpoints")
        for h in hist:
            log(f"  epoch {h['epoch']:3d}  loss {h['loss']:.4f}  "
                f"train macroAUC {h['train_auc']:.4f}")

    pick = min(hist, key=lambda h: abs(h["train_auc"] - args.target_auc))
    log(f"\n  chosen checkpoint: epoch {pick['epoch']}  "
        f"train AUC {pick['train_auc']:.4f}  (headroom {1 - pick['train_auc']:.4f})")
    base_state = torch.load(ck_dir / f"ep{pick['epoch']}.pt", map_location=dev)

    imgs0, pres0, _, _ = batch_of(C, M, Y, W, np.arange(args.batch), dev, False, 0.0)

    # ---- slot-token diversity: does attention have anything to mix? ------- #
    rule("DIAGNOSTIC — how different are the 6 slot tokens?")
    m0 = DualStageNet(norm="bn", pretrained=False).to(dev)
    m0.load_state_dict(base_state)
    m0.eval()
    st = m0.slot_token_stats(imgs0, pres0)
    log(f"  mean pairwise cosine between present slot tokens : {st['cos_mean']:.4f}")
    log(f"  min / max                                        : "
        f"{st['cos_min']:.4f} / {st['cos_max']:.4f}")
    log(f"  std across slots (per channel, averaged)          : "
        f"{st['tok_std_across_slots']:.4f}")
    log("  cosine near 1.0 => the trunk collapses modalities and a dead gate is CORRECT")
    del m0

    # ---- arms -------------------------------------------------------------- #
    results = []
    for key, label, is_s2, g0, per_ch, trainable in arms:
        rule(label)
        m = DualStageNet(norm="bn", pretrained=False).to(dev)
        m.load_state_dict(base_state)
        if is_s2:
            m.promote_to_stage2(gate_init=g0, gate_per_channel=per_ch,
                                gate_trainable=trainable)
        auc0 = macro_auc(yb, predict(m, C, M, dev, args.batch))
        ratio0 = float("nan")
        if is_s2:
            m.eval()
            with torch.no_grad():
                m(imgs0, pres0)
            L = m.attn.last
            ratio0 = L["attn_norm"] * L["gate_abs"] / max(L["tok_norm"], 1e-9)
            log(f"  ||g*attn|| / ||tok|| at init : {ratio0:.5f}")
        log(f"  train AUC at init            : {auc0:.4f}")

        curve = train_epochs(m, C, M, Y, W, dev, epochs=args.epochs2, batch=args.batch,
                             lrs=OVERFIT_LRS, arm=args.arm, tag=key,
                             curve_path=curve_path, log=log, verbose_every=5)

        ratio1 = float("nan")
        if is_s2:
            m.eval()
            with torch.no_grad():
                m(imgs0, pres0)
            L = m.attn.last
            ratio1 = L["attn_norm"] * L["gate_abs"] / max(L["tok_norm"], 1e-9)
            st1 = m.slot_token_stats(imgs0, pres0)
            log(f"  ||g*attn|| / ||tok|| at end  : {ratio1:.5f}   "
                f"slot-token cosine {st1['cos_mean']:.4f}")

        best = max(c["train_auc"] for c in curve)
        results.append({"key": key, "label": label, "auc_init": auc0,
                        "auc_final": curve[-1]["train_auc"], "auc_best": best,
                        "loss_final": curve[-1]["loss"],
                        "gate": curve[-1].get("gate", float("nan")),
                        "ratio_init": ratio0, "ratio_end": ratio1,
                        "ep_to_099": next((c["epoch"] for c in curve
                                           if c["train_auc"] >= 0.99), None)})
        del m
        torch.cuda.empty_cache()

    rule("SUMMARY — attention headroom")
    log(f"  stage-1 checkpoint: epoch {pick['epoch']}, train AUC {pick['train_auc']:.4f}\n")
    log(f"  {'arm':<38} {'AUC@init':>9} {'AUC best':>9} {'AUC end':>8} "
        f"{'ep->0.99':>9} {'|g*attn|/|tok|':>15}")
    for r in results:
        e = r["ep_to_099"] if r["ep_to_099"] is not None else "-"
        log(f"  {r['label']:<38} {r['auc_init']:>9.4f} {r['auc_best']:>9.4f} "
            f"{r['auc_final']:>8.4f} {str(e):>9} {r['ratio_end']:>15.5f}")
    log(f"\n  curves: {curve_path}")
    log("  READ IT AS: C/D vs E isolates attention from head capacity.")
    log("              E vs A isolates head capacity from more training.")


if __name__ == "__main__":
    main()
