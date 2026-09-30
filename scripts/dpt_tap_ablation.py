"""Post-hoc tap ablation: does the TRAINED dense branch actually rely on each pyramid level?

This replaces the retrain-with-a-tap-removed design, which was wrong twice over:

1. **It asked the wrong question.** Retraining with tap *i* deleted lets the decoder reroute
   through the remaining three, so a tap that the trained model leans on heavily can still show a
   delta of zero. That measures "can the model cope without it", not "does it use it".
2. **It was measured at the ceiling.** The retrain ran in the stage-2 configuration, where the
   pre-trained CLS shortcut pins train AUC at exactly 1.0000 on 32 studies. Removing a tap moved
   a number with no headroom: the first two ablations both returned delta 0.0000, and the
   remaining 38 would have too -- about 2.8 h of GPU time producing forty zeros.

The fix: load the **stage-1 branch-alone** checkpoint (CLS zeroed, gate forced open, so the branch
alone carries the score and there IS headroom), then zero one tap at a time and re-evaluate. No
training, one cache load, ~30 s for all four taps.

Ordering matters and is easy to get wrong: `load_state_dict` overwrites a constructor-time
zeroing, so the tap must be zeroed AFTER the checkpoint is loaded. That is why this uses
`StudyNetV2.zero_tap()` rather than the `--dpt-zero-tap` construction flag.

Usage:
    uv run python scripts/dpt_tap_ablation.py --arm m1-attn
    uv run python scripts/dpt_tap_ablation.py --arm m1-attn --ckpt path/to/best.pt
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import dpt_arms as A  # noqa: E402
from dualstage import cache_memmap, config as dcfg  # noqa: E402,F401
from dualstage.data import load_targets  # noqa: E402
from dualstage.v2data import normalise_meta  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from rsna_baseline.env import log  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402
from train_v2_folds import predict  # noqa: E402

GATE_ROOT = PROJECT / "outputs" / "smoke_runs" / "dpt-gate"


def subset_indices(uids, folds, W, fold: int, n: int) -> np.ndarray:
    """Reproduce train_v2_folds' subset selection exactly, so the eval set matches the run's."""
    keep = set(np.where(W.sum(1) > 0)[0].tolist())
    tr = np.array([i for i in np.where(folds != fold)[0] if i in keep])
    return tr[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="arm name from scripts/dpt_arms.py")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="default: the arm's stage1-branch-alone best.pt from the gate")
    ap.add_argument("--subset-n", type=int, default=A.GATE_SUBSET)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    fl = A.flags(args.arm)
    if fl.get("--dpt") != "1":
        raise SystemExit(f"{args.arm} has no DPT neck; tap ablation does not apply")
    ck_path = args.ckpt or (GATE_ROOT / args.arm / "stage1-branch-alone" /
                            f"fold{A.SCREEN_FOLD}" / "best.pt")
    if not ck_path.is_file():
        raise SystemExit(f"no checkpoint at {ck_path} -- run the stage-1 gate for {args.arm} first")
    out = args.out or (GATE_ROOT / args.arm)
    out.mkdir(parents=True, exist_ok=True)

    cache = PROJECT / "cache" / "dualstage_24sl_336px"
    uids, C, M = cache_memmap.load(cache)
    ND = np.load(cache / "n_distinct.npy")
    META = normalise_meta(np.load(cache / "slot_meta.npy"), M)
    Y, W, label_src = load_targets(pd.read_csv(PROJECT / "data" / "train.csv"), uids)
    f = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv")
    fm = dict(zip(f["StudyInstanceUID"], f["fold"]))
    folds = np.array([fm[u] for u in uids])
    va = subset_indices(uids, folds, W, A.SCREEN_FOLD, args.subset_n)
    yv = (Y[va] > 0.5).astype(int)
    log(f"tap ablation {args.arm}: {len(va)} studies, ckpt {ck_path}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = st["model"] if "model" in st else st

    def build() -> StudyNetV2:
        # Stage-1 configuration: CLS zeroed and the gate forced open, so the dense branch alone
        # produces the score and a removed tap has somewhere to show up.
        m = StudyNetV2(
            backbone=fl["--backbone"], pretrained=False, use_meta=fl["--meta"] == "1",
            n_meta=META.shape[-1], dpt=True,
            dpt_taps=tuple(int(x) for x in fl.get("--dpt-taps", "6,8,10,12").split(",")),
            dpt_width=int(fl.get("--dpt-width", "128")),
            dpt_levels=tuple(int(x) for x in fl.get("--dpt-levels", "48,24,12,6").split(",")),
            dpt_pool=fl.get("--dpt-pool", "attn"), dpt_join=fl.get("--dpt-join", "add"),
            dpt_gate_init=1.0, dpt_axial=int(fl.get("--dpt-axial", "0")),
            dpt_film=fl.get("--dpt-film") == "1", dpt_recon=fl.get("--dpt-recon") == "1",
            dpt_mask_mode=fl.get("--dpt-mask-mode", "token"),
            dpt_label_q=fl.get("--dpt-label-q") == "1",
            dpt_corr=fl.get("--dpt-corr") == "1", dpt_consist=fl.get("--dpt-consist") == "1",
            cls_off=True)
        miss = m.load_state_dict(sd, strict=False)
        if miss.missing_keys or miss.unexpected_keys:
            raise SystemExit(f"checkpoint mismatch: missing {miss.missing_keys[:4]} "
                             f"unexpected {miss.unexpected_keys[:4]}")
        return m.to(dev)

    def score(m: StudyNetV2) -> tuple[float, int]:
        pv, nb = predict(m, C, ND, META, M, va, dev, int(fl.get("--batch", "4")),
                         int(fl.get("--k-eval", "6")))
        return float(macro_auc(yv, pv)), int(nb)

    base_model = build()
    base, nb = score(base_model)
    taps = [t.strip() for t in fl.get("--dpt-taps", "6,8,10,12").split(",")]
    log(f"  branch-alone baseline: {base:.4f} (nonfinite {nb})")

    res = {"arm": args.arm, "ckpt": str(ck_path), "n": int(len(va)), "label_src": label_src,
           "baseline": base, "taps": {}}
    for i, tap in enumerate(taps):
        m = copy.deepcopy(base_model)
        m.zero_tap(i)                      # AFTER loading -- see the module docstring
        auc, nb_i = score(m)
        res["taps"][f"tap{tap}"] = {"auc": auc, "delta": round(auc - base, 5), "nonfinite": nb_i}
        log(f"  zero tap {tap:>2}: {auc:.4f}  delta {auc - base:+.4f}")
        del m
        torch.cuda.empty_cache()

    # Reported, never auto-judged: a tap whose removal costs nothing was not being used, which is
    # a tap-PLACEMENT finding, not a verdict on the arm.
    res["taps_unused"] = [k for k, v in res["taps"].items() if v["delta"] > -0.005]
    json.dump(res, open(out / "tap_ablation.json", "w"), indent=1)
    log(f"  unused taps: {res['taps_unused'] or 'none'}  -> {out / 'tap_ablation.json'}")


if __name__ == "__main__":
    main()
