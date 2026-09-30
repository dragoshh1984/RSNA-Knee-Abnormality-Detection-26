"""Would unfreezing MORE encoder blocks help? (NEXT_STEPS_after_0946.md direction 2)

Both production systems train `--unfreeze-last 6`, i.e. blocks 6-11 of DINOv2-B move and 0-5 are
frozen. That split was chosen early in the campaign, against the CLS readout, and has never been
re-examined for window-MIL — which asks the encoder a genuinely different question (is THIS patch
abnormal, rather than summarise this study).

The cheap falsifier, before spending ~12 GPU-h on a deeper-unfreeze run: temporarily unfreeze
EVERYTHING, run one real forward/backward, and measure the gradient norm each block WOULD receive.

  * If the norm decays sharply below block 6, the lower blocks are receiving almost no learning
    signal and unfreezing them is unlikely to pay -- direction 2 closes for the price of a minute.
  * If blocks 3-5 carry gradient comparable to 6-8, the current cut is arbitrary and is plausibly
    leaving capacity unused.

Norms are reported RELATIVE to each block's own weight norm, not raw. A raw gradient norm scales
with how many parameters a block has and how large its weights are, so raw norms across blocks are
not comparable; `||grad|| / ||weight||` is the fraction by which one step would move that block,
which is the quantity that actually says whether learning is happening there.

The step log already records `g__blocks6_11`, but only as an aggregate over the trainable blocks,
which cannot answer this question -- hence this probe.

  uv run python scripts/block_gradient_probe.py \\
      --ckpt models/bharal-cls-ema-cv5/fold0/best.pt --arm bharal
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dualstage import cache_memmap  # noqa: E402
from dualstage.data import ensure_root, load_targets  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--arm", choices=["bharal", "wmil"], required=True,
                    help="which readout the checkpoint was trained with")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--unfreeze-last", type=int, default=6, help="the production split, for the mark")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"), list(uids))

    kw = dict(backbone="vit_base_patch14_dinov2.lvd142m", pretrained=False, use_meta=True,
              n_meta=META.shape[-1])
    if args.arm == "wmil":
        kw.update(window_mil=True, window_head="mlp", window_topk=32)
    model = StudyNetV2(**kw).to(dev)

    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = st.get("model", st.get("state_dict", st))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {args.ckpt}")
    print(f"  {len(missing)} missing, {len(unexpected)} unexpected key(s)")
    if args.arm == "bharal" and unexpected:
        print(f"  NOTE: unexpected keys are the xview modules this probe does not build "
              f"({list(unexpected)[:3]}...). The ENCODER is what is being measured and it loaded.")

    # Unfreeze everything: we want the gradient each block WOULD receive.
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()

    idx = np.arange(args.batch)
    imgs = torch.from_numpy(load_triplets(C, ND, idx, args.k, False, np.random.default_rng(0))).to(dev)
    present = torch.from_numpy(M[idx] > 0.5).to(dev)
    mt = torch.from_numpy(META[idx]).to(dev)
    y = torch.from_numpy(Y[idx]).to(dev)
    w = torch.from_numpy(W[idx]).to(dev)

    z = model(imgs, present, mt)
    loss = (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none") * w).mean()
    loss.backward()
    print(f"  one real weighted-BCE step, loss {float(loss):.4f}\n")

    print(f"{'block':>6} {'||grad||':>12} {'||weight||':>12} {'ratio':>10}  trainable in production?")
    rows = []
    n_blk = len(model.encoder.blocks)
    first_trainable = n_blk - args.unfreeze_last
    for i, blk in enumerate(model.encoder.blocks):
        g = torch.cat([p.grad.flatten() for p in blk.parameters() if p.grad is not None])
        wv = torch.cat([p.flatten() for p in blk.parameters()])
        gn, wn = float(g.norm()), float(wv.norm())
        r = gn / max(wn, 1e-12)
        rows.append(r)
        mark = "YES" if i >= first_trainable else "frozen"
        print(f"{i:>6} {gn:>12.3e} {wn:>12.3f} {r:>10.3e}  {mark}")

    lo = float(np.mean(rows[:first_trainable]))
    hi = float(np.mean(rows[first_trainable:]))
    print(f"\nmean ratio  frozen blocks 0-{first_trainable-1}: {lo:.3e}")
    print(f"mean ratio trainable blocks {first_trainable}-{n_blk-1}: {hi:.3e}")
    print(f"ratio of ratios (trainable / frozen): {hi / max(lo, 1e-30):.2f}x")
    if hi / max(lo, 1e-30) > 5:
        print("\n  Gradient DECAYS sharply below the cut: the frozen blocks would receive far less"
              "\n  signal than the trainable ones. Unfreezing more is unlikely to pay -- direction 2"
              "\n  closes cheaply.")
    else:
        print("\n  Gradient is COMPARABLE across the cut: the 6/12 split is arbitrary with respect"
              "\n  to where learning signal actually reaches, and a deeper-unfreeze run is"
              "\n  justified.")
    print("\nCAVEAT: one batch, one step, from a CONVERGED checkpoint. It measures where signal"
          "\nreaches now, not what would happen if the lower blocks had been training all along.")


if __name__ == "__main__":
    main()
