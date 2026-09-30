"""Is the window-MIL top-k pool STARVED or SATURATED? (NEXT_STEPS_after_0946.md direction 1)

Direction 1 proposes 336px -> 448px on the window-MIL system. The usual reading of a resolution
bump is "more detail", and measured that way it was worth only +0.0021 on the BASELINE family. But
window-MIL is a Multiple Instance Learning model: it scores every DINOv2 patch and takes the mean
of the top 32 window probabilities per series. At 336px/patch14 a triplet gives 24x24 = 576
windows; at 448px it gives 32x32 = 1024. For a MIL model the INSTANCE COUNT is a first-class
quantity, so the mechanism for a resolution change here is different from the baseline family's.

The falsifier, before ~12 GPU-h:

  * If the 32nd-ranked window probability is FAR BELOW the 1st, the pool is already scraping the
    bottom of what the series offers -- k=32 is reaching past the genuinely abnormal windows into
    noise, and adding 78% more windows mostly adds more noise to rank through.
  * If the top 32 are all CLOSE together, the pool is starved: there are more informative windows
    than it is allowed to take, and both a larger k and a finer grid should pay.

Also reports what fraction of the top 32 come from the same triplet, since windows that all sit on
one slice are not 32 independent pieces of evidence.

  uv run python scripts/window_pool_probe.py --ckpt models/wmil-mlp-cv5/fold0/best.pt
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
import torch  # noqa: E402

from dualstage import cache_memmap  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--n-studies", type=int, default=24)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--topk", type=int, default=32)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)

    model = StudyNetV2(backbone="vit_base_patch14_dinov2.lvd142m", pretrained=False,
                       use_meta=True, n_meta=META.shape[-1], window_mil=True,
                       window_head="mlp", window_topk=args.topk).to(dev).eval()
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = st.get("model", st.get("state_dict", st))
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"loaded {args.ckpt}  ({len(miss)} missing, {len(unexp)} unexpected)")

    ranks, same_tri = [], []
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for b0 in range(0, args.n_studies, args.batch):
            sel = np.arange(b0, min(b0 + args.batch, args.n_studies))
            imgs = torch.from_numpy(load_triplets(C, ND, sel, args.k, False, rng)).to(dev)
            present = torch.from_numpy(M[sel] > 0.5).to(dev)
            mt = torch.from_numpy(META[sel]).to(dev)
            _, aux = model(imgs, present, mt, return_aux=True)
            wl = aux["window_logits"]                       # (N, W, T) N = present series
            p = torch.sigmoid(wl.float())
            n, W, T = p.shape
            per_tri = W // args.k                           # windows per triplet
            for t in range(T):
                v = p[:, :, t]                              # (N, W)
                top = v.topk(min(args.topk, W), dim=1)
                ranks.append(top.values.cpu().numpy())
                tri = (top.indices // per_tri).cpu().numpy()     # which triplet each came from
                # fraction of the top-k drawn from the single most-represented triplet
                same_tri.append(np.array([np.bincount(r, minlength=args.k).max() / len(r)
                                          for r in tri]))
    R = np.concatenate(ranks, 0)                            # (cells, topk)
    S = np.concatenate(same_tri, 0)
    print(f"tapped {R.shape[0]} (series x label) cells, top-{R.shape[1]} each, "
          f"{args.n_studies} studies\n")

    print(f"{'rank':>6} {'mean prob':>10}")
    for r in (0, 1, 3, 7, 15, 23, 31):
        if r < R.shape[1]:
            print(f"{r+1:>6} {R[:, r].mean():>10.4f}")
    drop = R[:, 0].mean() - R[:, -1].mean()
    rel = drop / max(R[:, 0].mean(), 1e-9)
    print(f"\n1st {R[:, 0].mean():.4f} -> {R.shape[1]}th {R[:, -1].mean():.4f}   "
          f"drop {drop:.4f} ({rel:.1%} of the top)")
    print(f"mean fraction of the top-{R.shape[1]} coming from ONE triplet: {S.mean():.2f} "
          f"(1/{args.k} = {1/args.k:.2f} would be uniform)")

    print("\nreading:")
    if rel > 0.5:
        print(f"  STARVED is REJECTED. The {R.shape[1]}th window is {rel:.0%} below the 1st, so the")
        print("  pool is already reaching well past the strongly-scoring windows. Adding 78% more")
        print("  windows at 448px mostly adds candidates that rank below the current cut.")
        print("  Direction 1's MIL-specific mechanism does not hold; a 448px run would be betting")
        print("  on plain resolution, which measured only +0.0021 on the baseline family.")
    elif rel < 0.2:
        print(f"  STARVED. The top {R.shape[1]} are within {rel:.0%} of each other, so there are more")
        print("  informative windows than k allows. A finer grid AND a larger k should both pay.")
    else:
        print(f"  INTERMEDIATE ({rel:.0%} drop). Neither clearly starved nor clearly saturated; a k")
        print("  sweep on a fixed checkpoint is the cheaper next probe than a 448px retrain.")


if __name__ == "__main__":
    main()
