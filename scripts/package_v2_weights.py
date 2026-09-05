"""Package the `v2-dino-frozen6` fold models as a Kaggle weights dataset.

Writes `outputs/kaggle_submission/weights_v2/` holding the five checkpoints, a `manifest.json`
the notebook discovers by walking (never by a hardcoded mount path), and the two things that
would otherwise silently differ between training and the hidden test set:

  * **frozen metadata normalisation statistics** — `v2data.normalise_meta` standardises using
    the statistics of whatever array it is given, so running it on ~1300 test studies would
    normalise against a different population than the model was fitted on, with every shape
    still agreeing and no error raised;
  * **the pixel-group decode parameters** the 24-slice cache was actually built with
    (336 px, 24 slices, crop 130 mm, band 0.20-0.80, native rules), so a slice at test time
    is the same object a slice at train time was.

Each member also carries a **fingerprint**: the model's output on a fixed synthetic input,
recorded here and re-checked on Kaggle. A checkpoint that loads without error into a model
built from slightly different config still produces different numbers; the fingerprint is
what turns that from a silent scoring loss into a loud failure.

Usage:
  uv run python scripts/package_v2_weights.py --run models/v2-dino-frozen6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import numpy as np
import torch

from dualstage import infer_v2
from dualstage.v2data import META_COLS

PROJECT = Path(__file__).parent.parent
OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_v2"


def fingerprint(model, dev, img: int, n_slot: int = 6, k: int = 2) -> dict:
    """Deterministic output on a fixed synthetic study — identity, not a metric."""
    g = torch.Generator().manual_seed(1234)
    imgs = torch.randint(0, 255, (1, n_slot, k, 3, img, img), generator=g, dtype=torch.uint8)
    present = torch.ones(1, n_slot, dtype=torch.bool)
    meta = torch.zeros(1, n_slot, len(META_COLS))
    with torch.no_grad():
        out = model(imgs.to(dev), present.to(dev), meta.to(dev)).float().cpu().numpy()
    return {"k": k, "sum": float(out.sum()), "vals": [float(v) for v in out.ravel()[:6]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2-dino-frozen6")
    ap.add_argument("--cache", type=Path,
                    default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--system", default="v2dino",
                    help="system tag; must be unique per package so the notebook can "
                         "discover and weight them separately")
    ap.add_argument("--folds", default="0,1,2,3,4",
                    help="which fold checkpoints to ship. A single fold is the Efficiency "
                         "track play: one member is ~1/5 the inference of five, and the "
                         "metric trades 0.001 AUC for ~72 s of runtime.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    scores = json.loads((args.run / "scores_folds.json").read_text())
    variant = scores["variant"]
    dev = torch.device(args.device)

    # Frozen metadata statistics, computed over the SAME array training normalised against:
    # all 4407 studies, present slots only.
    meta_raw = np.load(args.cache / "slot_meta.npy")
    mask = np.load(args.cache / "mask.npy")
    stats = infer_v2.meta_stats(meta_raw, mask)
    print(f"metadata stats over {int((mask > 0.5).sum())} present slots")
    for c, mu, sd in zip(stats["cols"], stats["mu"], stats["sd"]):
        print(f"  col {c}: mu {mu:.4f}  sd {sd:.4f}")

    cache_meta = json.loads((args.cache / "meta.json").read_text())
    # `slots` is required by `adopt_config_globals`, which refuses to decode when the
    # pipeline's slot definition differs from the members'. Omitting it cost one failed
    # Kaggle run; it comes from the cache's own meta, i.e. from training.
    pixel_group = {"img": cache_meta["img"], "group": 3, "slices": cache_meta["k_cache"],
                   "crop_mm": cache_meta["crop_mm"], "band": cache_meta["band"],
                   "slots": cache_meta["slots"], "rules": cache_meta["rules"]}

    cfg = {"backbone": variant["backbone"], "img": cache_meta["img"],
           "meta": bool(variant["meta"]), "n_meta": len(META_COLS),
           "k_eval": int(variant["k_eval"]), "unfreeze_last": int(variant["unfreeze_last"])}

    args.out.mkdir(parents=True, exist_ok=True)
    members = []
    for k in [int(x) for x in args.folds.split(',')]:
        src = args.run / f"fold{k}" / "best.pt"
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        dst = args.out / f"{args.system}_fold{k}.pt"
        shutil.copy2(src, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]

        model = infer_v2.build_member(dst, cfg, dev)
        fp = fingerprint(model, dev, cfg["img"])
        infer_v2.release(model, dev)

        members.append({
            "id": f"{args.system}-f{k}-{sha[:8]}", "file": dst.name, "fold": k,
            "tag": args.system, "kind": "dualstage_v2",
            "sha256_16": sha, "config": cfg, "fingerprint": fp,
            "holdout": scores["per_fold"][f"fold{k}"],
            "pixel_group": json.dumps(pixel_group, sort_keys=True),
        })
        print(f"  fold{k}: {dst.name}  {dst.stat().st_size/1e6:.0f} MB  "
              f"holdout {members[-1]['holdout']:.4f}  fp.sum {fp['sum']:+.4f}")

    manifest = {
        "system": args.system,
        "run": args.run.name,
        "created_from": str(args.run),
        "cv_mean": scores["cv_mean"], "cv_sd": scores["cv_sd"],
        "oof_rank": None,
        "meta_stats": stats,
        "pixel_group": pixel_group,
        "members": members,
        "notes": ("StudyNetV2: DINOv2-small, last 6/12 blocks trainable @ lr 8e-6; 3-slice "
                  "triplets through the unmodified patch embed; gated attention pooling over "
                  "triplets; slot embedding + metadata MLP; masked mean across slots; linear "
                  "head. Eval is fp32 with k_eval=6 deterministic triplet centres and NO TTA "
                  "— exactly how the 0.8486 OOF was measured."),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in args.out.glob("*.pt")) / 1e6
    print(f"\nwrote {args.out}  ({total:.0f} MB of weights + manifest)")


if __name__ == "__main__":
    main()
