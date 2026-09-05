"""Does the model actually localise, or is its attention a fixed prior?

`TripletAttentionPool` already emits a weight per triplet, so the model's own answer to "which
slices matter" is observable without adding anything. This decides whether localization
supervision has room:

* **Flat attention** (near-uniform, low entropy deficit) — the pool is averaging. It never
  learned where to look, which is what 12 bits of per-study supervision would predict, and
  localization supervision has a real target.
* **Peaked but IDENTICAL across studies** — it learned a *positional prior* ("middle slices
  matter"), not per-study localization. Supervision would still add something, but the model has
  already extracted the cheap part.
* **Peaked and study-specific** — it is genuinely localising, and external localization labels
  would be largely redundant.

The distinction matters because per-finding attention heads *failed* on the frozen-feature bank
(H2 −0.0059, H3 −0.0028) while a depth-order conv won (H5 +0.0015). Either those heads are the
wrong architecture, or there was no signal to learn attention from. This tells them apart.

Usage:
  uv run python scripts/inspect_attention.py --fold 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import pandas as pd
import torch

from dualstage import cache_memmap, infer_v2
from dualstage.data import ensure_root, load_targets
from dualstage.v2data import load_triplets, normalise_meta
from rsna_baseline.config import SLOTS

PROJECT = Path(__file__).parent.parent


@torch.no_grad()
def collect(model, C, ND, META, M, idx, dev, k_eval=6, batch=4):
    """-> attention (n, n_slot, k) and the present mask, for the studies in ``idx``."""
    A = np.zeros((len(idx), M.shape[1], k_eval), np.float32)
    rng = np.random.default_rng(0)
    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        imgs = torch.from_numpy(load_triplets(C, ND, sel, k_eval, False, rng)).to(dev)
        pres = torch.from_numpy(M[sel] > 0.5).to(dev)
        mt = torch.from_numpy(META[sel]).to(dev)
        _, attn = model(imgs, pres, mt, return_attn=True)
        A[b0:b0 + len(sel)] = attn.float().cpu().numpy()
    return A


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--pkg", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "weights_v2base")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--k-eval", type=int, default=6)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = infer_v2.load_manifest(args.pkg)
    m = next(mm for mm in man["members"] if mm["fold"] == args.fold)

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)
    Y, W, _ = load_targets(pd.read_csv(ensure_root() / "train.csv"), list(uids))
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    folds = np.array([dict(zip(f["StudyInstanceUID"], f["fold"]))[u] for u in uids])
    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    va = np.array([i for i in np.where(folds == args.fold)[0] if i in keep])

    model = infer_v2.build_member(args.pkg / m["file"], m["config"], dev)
    A = collect(model, C, ND, META, M, va, dev, args.k_eval)
    infer_v2.release(model, dev)

    K = args.k_eval
    unif, max_ent = 1.0 / K, np.log(K)
    pres = M[va] > 0.5
    flat = A[pres]                                     # (n_present_slots, K)
    ent = -(flat * np.log(np.clip(flat, 1e-9, None))).sum(1)

    print(f"fold {args.fold} · {len(va)} studies · {pres.sum()} present slots · "
          f"K={K} triplets\n")
    print(f"uniform weight would be {unif:.3f}; max entropy is {max_ent:.3f}\n")
    print(f"  mean MAX weight per slot      {flat.max(1).mean():.3f}  "
          f"(uniform {unif:.3f})")
    print(f"  mean MIN weight per slot      {flat.min(1).mean():.3f}")
    print(f"  mean entropy                  {ent.mean():.3f} / {max_ent:.3f}  "
          f"= {100*ent.mean()/max_ent:.1f}% of uniform")
    print(f"  mean |weight - uniform|       {np.abs(flat - unif).mean():.4f}")

    # Is the pattern per-study, or one fixed prior reused everywhere? Compare the spread of
    # each triplet position ACROSS studies to the spread WITHIN a study.
    print(f"\nshape of the attention:")
    print(f"  {'position':<10}" + "".join(f"{i:>8}" for i in range(K)))
    for si, (name, *_ ) in enumerate(SLOTS):
        rows = A[:, si][pres[:, si]]
        if len(rows) < 20:
            continue
        print(f"  {name:<16}" + "".join(f"{v:8.3f}" for v in rows.mean(0)))
    across = A[pres].mean(0)                            # the average profile
    resid = A[pres] - across                           # per-study departure from it
    print(f"\n  between-study sd of the profile   {A[pres].std(0).mean():.4f}")
    print(f"  per-study departure from the mean {np.abs(resid).mean():.4f}")
    frac = np.abs(resid).mean() / max(np.abs(A[pres] - unif).mean(), 1e-9)
    print(f"  -> {100*frac:.0f}% of the deviation from uniform is STUDY-SPECIFIC, "
          f"{100*(1-frac):.0f}% is a fixed positional prior")

    verdict = ("FLAT — the pool is averaging; it never learned where to look"
               if np.abs(flat - unif).mean() < 0.02 else
               "FIXED PRIOR — peaked but nearly the same for every study"
               if frac < 0.35 else
               "STUDY-SPECIFIC — the model is genuinely localising")
    print(f"\nVERDICT: {verdict}")
    out = PROJECT / "models" / "attention-inspect"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"attn_fold{args.fold}.npy", A)
    json.dump({"fold": args.fold, "k_eval": K, "n_studies": int(len(va)),
               "mean_max": float(flat.max(1).mean()), "uniform": unif,
               "mean_entropy": float(ent.mean()), "max_entropy": float(max_ent),
               "mean_abs_dev_from_uniform": float(np.abs(flat - unif).mean()),
               "study_specific_fraction": float(frac), "verdict": verdict},
              open(out / f"attn_fold{args.fold}.json", "w"), indent=1)
    print(f"wrote {out}/attn_fold{args.fold}.json")


if __name__ == "__main__":
    main()
