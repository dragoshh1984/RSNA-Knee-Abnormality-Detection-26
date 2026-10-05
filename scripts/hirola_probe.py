"""hirola probe 0 (no training): does an existing window-MIL member already score fastMRI+ lesions?

Runs a trained member's patch head over the hirola cache and reports, per group, patch AUROC, slice
AUROC and the top-k hit rate inside the radiologist's boxes vs a shuffled-box control.
Low hit rate => localization headroom (what Stage A would supply); high => any Stage-A gain must
come from the label-criterion effect instead. Spec: NEXT_STEPS_hirola.md, "Cheapest falsifying
experiment" step 0.

Usage:
  uv run python scripts/hirola_probe.py --ckpt models/wmil-mlp-cv5/fold0/best.pt \
      [--cache cache/hirola_fastmri_336] [--split val|all] [--out outputs/hirola/probe0_wmil_fold0.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import monitor_hook  # noqa: F401

import numpy as np
import torch

from dualstage import hirola
from dualstage.infer_v2 import build_member

PROJECT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=PROJECT / "models" / "wmil-mlp-cv5" / "fold0" / "best.pt")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "hirola_fastmri_336")
    ap.add_argument("--comp-cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--split", choices=["val", "all"], default="all",
                    help="the member never saw fastMRI, so every volume is held out for it")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "hirola" / "probe0_wmil_fold0.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = hirola.load_cache(args.cache)
    vols = [v for v in cache["volumes"] if args.split == "all" or v["split"] == "val"]
    raw = np.array([v["meta_raw"] for v in vols], np.float32)
    meta = dict(zip([v["file"] for v in vols], hirola.meta_norm(raw, args.comp_cache)))
    # build_member reads architecture from a manifest entry. A bare best.pt carries the backbone, and
    # newer ones the window-MIL fields too; older ones predate those, so the run's config.json
    # (models/<run>/config.json beside fold<k>/) is the authority when present.
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = {k: ck[k] for k in ("backbone", "meta", "window_mil", "window_head", "window_topk") if k in ck}
    run_cfg = args.ckpt.parent.parent / "config.json"
    if run_cfg.is_file():
        rc = json.loads(run_cfg.read_text())
        cfg.update({k: rc[k] for k in ("backbone", "meta", "window_mil", "window_head", "window_topk") if k in rc})
    del ck
    model = build_member(args.ckpt, cfg, dev)
    hirola.check_model(model)
    topk = int(model.window_topk)
    res = hirola.evaluate(model, cache, vols, meta, dev, batch=args.batch, topk=topk)
    res.update(ckpt=str(args.ckpt), split=args.split, n_volumes=len(vols))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))

    print(f"{'group':<20} {'patchAUC':>8} {'sliceAUC':>8} {'hit@8':>7} {'shuffled':>8} {'area':>7} {'pos_sl':>6}")
    for name, r in res["groups"].items():
        f = lambda k, w=8: f"{r[k]:{w}.4f}" if r.get(k) is not None else " " * (w - 1) + "-"  # noqa: E731
        print(f"{name:<20} {f('patch_auc')} {f('slice_auc')} {f('hit_rate', 7)} {f('hit_rate_shuffled')} "
              f"{f('box_area_frac', 7)} {r['n_pos_slice']:6d}")
    print(f"mean patch AUC {res['mean_patch_auc']}  mean slice AUC {res['mean_slice_auc']}  -> {args.out}")


if __name__ == "__main__":
    main()
