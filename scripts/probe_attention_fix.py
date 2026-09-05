"""Do the two reformulations rescue the stage-2 attention?

`probe_attention_headroom.py` established, on 64 studies from an underfit stage-1
checkpoint, that the attention as originally formulated is inert when optional and
harmful when forced (0.999 at epoch 16 vs 7), while the six heads + skip + combiner help
on their own. Two defects were measured:

  1. SCALE     `proj` is unnormalised, so the residual stream carries an arbitrary
               magnitude while the attention branch is LayerNorm'd. The branch output
               reached 15x the token norm; no gate value is well-conditioned.
               Fix: `token_norm=True` — LayerNorm the token stream, in BOTH stages.

  2. OVERWRITE `h_k = tok_k + attn_k` writes a blend of all slots into slot k's own
               vector, diluting the per-slot identity the six heads exist to read.
               Fix: `ctx_mode="concat"` + `exclude_self` — head_k reads
               [tok_k ; ctx_k ; skip_k], ctx_k built from the OTHER slots only.

Families are kept separate because `token_norm` changes stage 1 as well, so each family
gets its own warmup and its own attention-OFF control. Within a family the arms differ
ONLY in how context reaches the heads.

  off    ctx add,    gate pinned 0   -> attention structurally disabled (the control)
  add1   ctx add,    gate pinned 1   -> the original formulation, forced on
  cat1   ctx concat, gate pinned 1   -> context offered to the head, which decides
                                        (its ctx columns are zero-init, so this still
                                         starts exactly at stage 1)

Usage:
    uv run python scripts/probe_attention_fix.py --studies 64 --epochs2 20
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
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
CURVE = SCRATCH / "attn_fix.jsonl"

# (key, ctx_mode, exclude_self, gate_init)  — gate pinned in every arm
ARMS = [
    ("off",  "add",    False, 0.0),
    ("add1", "add",    False, 1.0),
    ("cat1", "concat", True,  1.0),
]


def log(*a):
    print(*a, flush=True)


def rule(t):
    log(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def get_data(n: int):
    blob = SCRATCH / f"overfit_cache_n{n}_k{config.K_CACHE}_{config.IMG}.npz"
    train_df = pd.read_csv(ensure_root() / "train.csv")
    z = np.load(blob, allow_pickle=True)
    uids, cache, mask = list(z["uids"]), z["cache"], z["mask"]
    y, w, _ = load_targets(train_df, uids)
    return uids, cache, mask, y, w


def warmup(family: str, token_norm: bool, C, M, Y, W, dev, n_ep: int, batch: int,
           target: float, n_studies: int):
    """Stage-1 warmup for one family, keeping every epoch's checkpoint."""
    ck = SCRATCH / f"s1fix_{family}_n{n_studies}"
    ck.mkdir(exist_ok=True)
    if (ck / "hist.json").is_file():
        hist = json.loads((ck / "hist.json").read_text())
        log(f"  reused warmup checkpoints ({family})")
    else:
        m = DualStageNet(norm="bn", pretrained=True, token_norm=token_norm).to(dev)
        hist = []
        for ep in range(1, n_ep + 1):
            c = train_epochs(m, C, M, Y, W, dev, epochs=1, batch=batch, lrs=OVERFIT_LRS,
                             tag=f"s1-{family}", curve_path=CURVE, log=lambda *a: None)
            torch.save(m.state_dict(), ck / f"ep{ep}.pt")
            hist.append({"epoch": ep, "loss": c[0]["loss"], "train_auc": c[0]["train_auc"]})
            log(f"  epoch {ep:3d}/{n_ep}  loss {c[0]['loss']:.4f}  "
                f"train macroAUC {c[0]['train_auc']:.4f}")
        (ck / "hist.json").write_text(json.dumps(hist))
        del m
        torch.cuda.empty_cache()
    pick = min(hist, key=lambda h: abs(h["train_auc"] - target))
    log(f"  chosen: epoch {pick['epoch']}  train AUC {pick['train_auc']:.4f}")
    return torch.load(ck / f"ep{pick['epoch']}.pt", map_location=dev), pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--target-auc", type=float, default=0.82)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--families", nargs="+", default=["plain", "tokennorm"])
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CURVE.unlink(missing_ok=True)

    uids, C, M, Y, W = get_data(args.studies)
    yb = (Y > 0.5).astype(int)
    log(f"studies {len(uids)}  slots {int(M.sum())}/{M.size}  batch {args.batch}")
    imgs0, pres0, _, _ = batch_of(C, M, Y, W, np.arange(args.batch), dev, False, 0.0)

    rows = []
    for family in args.families:
        tn = family == "tokennorm"
        rule(f"FAMILY {family}  (token_norm={tn}) — stage-1 warmup")
        base, pick = warmup(family, tn, C, M, Y, W, dev, args.warmup, args.batch,
                            args.target_auc, args.studies)

        for key, ctx_mode, excl, g0 in ARMS:
            tag = f"{family}/{key}"
            rule(tag)
            m = DualStageNet(norm="bn", pretrained=False, token_norm=tn).to(dev)
            m.load_state_dict(base)
            m.promote_to_stage2(gate_init=g0, gate_trainable=False,
                                ctx_mode=ctx_mode, exclude_self=excl)
            m.eval()
            with torch.no_grad():
                d0 = (m.forward_stage2(imgs0, pres0)["final"]
                      - m.forward_stage1(imgs0, pres0)).abs().max().item()
                m(imgs0, pres0)
            L = m.attn.last
            r0 = L["attn_norm"] * L["gate_abs"] / max(L["tok_norm"], 1e-9)
            auc0 = macro_auc(yb, predict(m, C, M, dev, args.batch))
            log(f"  |s2-s1| at init {d0:.2e}   ||g*ctx||/||tok|| {r0:.4f}   "
                f"AUC@init {auc0:.4f}")

            cur = train_epochs(m, C, M, Y, W, dev, epochs=args.epochs2, batch=args.batch,
                               lrs=OVERFIT_LRS, tag=tag, curve_path=CURVE, log=log,
                               verbose_every=5)
            m.eval()
            with torch.no_grad():
                m(imgs0, pres0)
            L = m.attn.last
            r1 = L["attn_norm"] * L["gate_abs"] / max(L["tok_norm"], 1e-9)
            st = m.slot_token_stats(imgs0, pres0)
            f = lambda th: next((c["epoch"] for c in cur if c["train_auc"] >= th), None)  # noqa: E731
            rows.append({"tag": tag, "auc0": auc0, "e99": f(0.99), "e999": f(0.999),
                         "loss_end": cur[-1]["loss"],
                         "loss_min": min(c["loss"] for c in cur),
                         "ratio_end": r1, "cos_end": st["cos_mean"],
                         "equiv": d0})
            log(f"  end: ctx/tok ratio {r1:.4f}   slot-token cosine {st['cos_mean']:.4f}")
            del m
            torch.cuda.empty_cache()

    rule("SUMMARY — does either reformulation make the attention useful?")
    log(f"  {'arm':<20} {'|s2-s1|':>9} {'ep>0.99':>8} {'ep>0.999':>9} "
        f"{'loss end':>9} {'loss min':>9} {'ctx/tok':>9} {'cos':>7}")
    for r in rows:
        log(f"  {r['tag']:<20} {r['equiv']:>9.1e} {str(r['e99']):>8} {str(r['e999']):>9} "
            f"{r['loss_end']:>9.4f} {r['loss_min']:>9.4f} {r['ratio_end']:>9.4f} "
            f"{r['cos_end']:>7.4f}")
    log("\n  Within a family, compare add1/cat1 against off. Across families, compare")
    log("  the same arm — that isolates the token-norm fix from the concat fix.")
    log(f"  curves: {CURVE}")


if __name__ == "__main__":
    main()
