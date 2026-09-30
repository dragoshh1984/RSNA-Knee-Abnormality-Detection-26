"""Is the fine-tuned encoder LINEARLY CONNECTED between two seeds? (NEXT_STEPS_soup.md, step 0)

The full trunk-soup test needs the whole `StudyNetV2` + xview geometry eval path, and duplicating
that path outside the trainer is exactly the bug class this project has been bitten by. This probe
answers the *mechanistic precondition* first, with the encoder alone, in seconds and ~2 GB:

    does the AVERAGED encoder produce the AVERAGE of the two seeds' features?

If yes, the two encoders sit in a linearly-connected basin and averaging them is safe, so the
expensive full test is worth running. If no, the trunk soup will fail for the same reason the
2026-08-17 whole-model soup failed (−0.0405) and the direction closes here for the price of a
couple of minutes.

Why this is the right precondition. Weight drift alone is not enough: the encoder drift between our
two seeds is 0.0062, but "small" is relative to curvature, and a network can be highly nonlinear
over a small weight distance. Comparing `f(mean(w))` against `mean(f(w))` measures the thing that
actually matters — whether the function is approximately linear along the segment joining them.

Reported per tapped layer:
  * relative error  ||f(mean w) - mean f(w)|| / ||mean f(w)||   (0 = perfectly linear)
  * cosine between them, and between the two seeds' own features (the scale to read it against)

  uv run python scripts/encoder_linearity_probe.py \\
      --a models/bharal-cls-ema-cv5/fold0/best.pt \\
      --b models/bharal-seed777-f0/fold0/best.pt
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
import timm  # noqa: E402
import torch  # noqa: E402

from dualstage import cache_memmap  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402

# v2model.py:477-478 — the model's own pixel normalisation buffers.
PX_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
PX_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def encoder_state(ckpt: Path) -> dict[str, torch.Tensor]:
    d = torch.load(ckpt, map_location="cpu")
    sd = d.get("model", d.get("state_dict", d))
    if not isinstance(sd, dict):
        raise SystemExit(f"{ckpt}: unexpected checkpoint layout {type(sd)}")
    out = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    if not out:
        raise SystemExit(f"{ckpt}: no `encoder.*` tensors found")
    return out


@torch.no_grad()
def features(enc, x: torch.Tensor) -> torch.Tensor:
    """Final-norm patch tokens, pooled over patches — the object the heads consume."""
    return enc.forward_features(x)[:, 1:].mean(1).float()


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--n-studies", type=int, default=48,
                    help="how many studies to tap; the statistic is over triplets, not studies")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2, help="kept small: the card is shared")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sa, sb = encoder_state(args.a), encoder_state(args.b)
    shared = sorted(set(sa) & set(sb))
    if len(shared) != len(sa):
        print(f"  ! {len(sa) - len(shared)} tensor(s) present in A but not B — ignored")
    smid = {k: (sa[k].float() + sb[k].float()) / 2 for k in shared}

    encs = {}
    for name, sd in (("A", sa), ("B", sb), ("MID", smid)):
        m = timm.create_model(args.backbone, pretrained=False, num_classes=0, img_size=336)
        missing, unexpected = m.load_state_dict({k: v for k, v in sd.items()}, strict=False)
        if unexpected:
            raise SystemExit(f"{name}: unexpected keys {list(unexpected)[:3]}")
        if missing:
            print(f"  {name}: {len(missing)} key(s) left at pretrained init (e.g. {missing[:2]})")
        encs[name] = m.eval().to(dev)

    # same cache-open sequence soup_probe.py uses, so the pixels are the ones training saw
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    rng = np.random.default_rng(0)
    idx = np.arange(min(args.n_studies, len(uids)))

    acc: dict[str, list[torch.Tensor]] = {"A": [], "B": [], "MID": []}
    for b0 in range(0, len(idx), args.batch):
        sel = idx[b0:b0 + args.batch]
        imgs = torch.from_numpy(load_triplets(C, ND, sel, args.k, False, rng)).to(dev)
        # exactly what StudyNetV2.forward does to the cache's uint8 triplets
        # (v2model.py:668-670): /255 then ImageNet normalisation.
        x = imgs.reshape(-1, *imgs.shape[-3:]).float().div_(255.0)
        x = (x - PX_MEAN.to(x.device)) / PX_STD.to(x.device)
        for name, enc in encs.items():
            acc[name].append(features(enc, x).cpu())
    FA, FB, FM = (torch.cat(acc[k]) for k in ("A", "B", "MID"))

    mean_f = (FA + FB) / 2
    rel = float((FM - mean_f).norm() / mean_f.norm())
    cos_mid = float(torch.nn.functional.cosine_similarity(FM, mean_f, dim=-1).mean())
    cos_ab = float(torch.nn.functional.cosine_similarity(FA, FB, dim=-1).mean())
    drift_ab = float((FA - FB).norm() / ((FA.norm() + FB.norm()) / 2))

    print(f"\ntapped {FA.shape[0]} triplets x {FA.shape[1]} dims from {len(idx)} studies\n")
    print(f"  ||f(mean w) - mean f(w)|| / ||mean f(w)||   = {rel:.4f}   (0 = perfectly linear)")
    print(f"  cosine( f(mean w), mean f(w) )              = {cos_mid:.4f}")
    print(f"  cosine( f_A, f_B )  -- the scale to read it against = {cos_ab:.4f}")
    print(f"  relative distance between the two seeds' features   = {drift_ab:.4f}")

    print("\nreading:")
    if rel < 0.05 and cos_mid > 0.99:
        print("  LINEAR. Averaging the encoders reproduces the averaged features, so the two "
              "seeds sit in a connected basin and a TRUNK SOUP is worth the full test "
              "(NEXT_STEPS_soup.md direction 1).")
    elif rel < 0.15:
        print("  MILDLY NONLINEAR. Not disqualifying, but the trunk soup should be expected to "
              "cost something; run the full test and compare against the 2-head ensemble rather "
              "than against a single seed.")
    else:
        print("  NONLINEAR. Averaging these encoders does NOT reproduce their averaged features. "
              "The trunk soup will lose for the same reason the 2026-08-17 whole-model soup lost "
              "(-0.0405); the encoder weight drift of 0.0062 was small but the function is not "
              "linear over it. Direction 1 closes here, cheaply.")
    print("\nNOTE: this is the PRECONDITION, not the result. It says whether averaging preserves "
          "the features the heads consume; it does not say what the heads then do with them.")


if __name__ == "__main__":
    main()
