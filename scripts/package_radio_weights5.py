"""Package the RADIO 5-fold ensemble as a Kaggle weights dataset.

Same contract as `package_v2_weights.py`, with two RADIO-specific jobs:

* **Alias stripping.** `RadioEncoder` re-registers the inner ViT's `blocks`/`norm` so
  `unfreeze_last` can walk them, which makes `state_dict()` carry every one of those tensors
  twice: 4.78 GB on disk instead of 2.43 GB. Five members is the difference between a 24 GB
  and a 12 GB dataset. The alias modules ARE the canonical modules, so loading
  `encoder.radio.model.*` fills them by identity; `infer_v2.build_member` whitelists their
  absence. Every fold's output is fingerprinted before AND after stripping and the package is
  refused if they differ.
* **Offline loading.** Kaggle has no internet, so the hub repo and the base checkpoint ship
  alongside and `RADIO_REPO` / `RADIO_CKPT` point the loader at them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

import thread_guard  # noqa: F401,E402
from dualstage import infer_v2  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from dualstage.v2data import META_COLS  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_radio5"
ALIAS = ("encoder.blocks.", "encoder.norm.")


def fingerprint(model, dev, img=336, n_slot=6, k=2) -> dict:
    """Deterministic forward on a fixed synthetic study — the load-integrity check."""
    g = torch.Generator().manual_seed(1234)  # MUST match kaggle_v2._check_fingerprint
    imgs = torch.randint(0, 255, (1, n_slot, k, 3, img, img), generator=g, dtype=torch.uint8)
    meta = torch.zeros(1, n_slot, len(META_COLS))
    pres = torch.ones(1, n_slot, dtype=torch.bool)
    with torch.no_grad():
        out = model(imgs.to(dev), pres.to(dev), meta.to(dev)).float().cpu()
    return {"k": k, "sum": float(out.sum()), "vals": [float(x) for x in out[0, :6]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PROJECT / "models" / "v2radio-v4h")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--base", type=Path,
                    default=Path.home() / ".cache/torch/hub/checkpoints/c-radio_v4-h_half.pth.tar")
    ap.add_argument("--repo", type=Path, default=Path.home() / ".cache/torch/hub/NVlabs_RADIO_main")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--oof", type=float, default=None, help="rank-pooled OOF, for the manifest")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    folds = [int(x) for x in args.folds.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"backbone": "radio:c-radio_v4-h", "img": 336, "meta": True,
           "n_meta": len(META_COLS), "k_eval": 6, "unfreeze_last": 6, "precision": "fp32"}
    print(f"device {dev}; folds {folds}")

    members, holdouts = [], []
    for f in folds:
        ckpt = args.run / f"fold{f}" / "best.pt"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        full = ck["model"]

        m = StudyNetV2(backbone=cfg["backbone"], pretrained=False, img=cfg["img"],
                       use_meta=True, n_meta=cfg["n_meta"]).to(dev).eval()
        miss, unexp = m.load_state_dict(full, strict=False)
        assert not miss and not unexp, f"fold{f} full load: {len(miss)}/{len(unexp)}"
        fp_full = fingerprint(m, dev, cfg["img"])
        infer_v2.release(m, dev)

        stripped = {k: v for k, v in full.items() if not k.startswith(ALIAS)}
        m2 = StudyNetV2(backbone=cfg["backbone"], pretrained=False, img=cfg["img"],
                        use_meta=True, n_meta=cfg["n_meta"]).to(dev).eval()
        _, unexp2 = m2.load_state_dict(stripped, strict=False)
        assert not unexp2, f"fold{f} stripped load produced unexpected keys: {unexp2[:3]}"
        fp_str = fingerprint(m2, dev, cfg["img"])
        infer_v2.release(m2, dev)

        same = (abs(fp_full["sum"] - fp_str["sum"]) < 1e-4 and
                all(abs(a - b) < 1e-5 for a, b in zip(fp_full["vals"], fp_str["vals"])))
        if not same:
            raise SystemExit(f"fold{f}: stripping changed the output "
                             f"({fp_full['sum']:.6f} vs {fp_str['sum']:.6f}) — refusing")

        name = f"radio_v4h_fold{f}.pt"
        torch.save({"model": stripped, "fold": f, "backbone": cfg["backbone"],
                    "holdout": ck["holdout"], "best_epoch": ck["best_epoch"]}, args.out / name)
        sz = (args.out / name).stat().st_size
        sha = hashlib.sha256((args.out / name).read_bytes()).hexdigest()[:16]
        holdouts.append(float(ck["holdout"]))
        members.append({"id": f"radiov4h-f{f}-{sha[:8]}", "file": name, "fold": f,
                        "tag": "radiov4h", "kind": "dualstage_v2", "sha256_16": sha,
                        "config": dict(cfg), "fingerprint": fp_str,
                        "holdout": float(ck["holdout"]),
                        "best_epoch": int(ck["best_epoch"])})
        print(f"  fold {f}: holdout {ck['holdout']:.4f} @ep{ck['best_epoch']} · "
              f"{sz/1e9:.2f} GB · fp {fp_str['sum']:.4f} · strip-identical")
        del ck, full, stripped

    shutil.copy2(args.base, args.out / args.base.name)
    code = args.out / "NVlabs_RADIO_main"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir()
    shutil.copytree(args.repo / "radio", code / "radio")
    shutil.copy2(args.repo / "hubconf.py", code / "hubconf.py")

    meta_raw = np.load(args.cache / "slot_meta.npy")
    mask = np.load(args.cache / "mask.npy")
    (args.out / "manifest.json").write_text(json.dumps({
        "system": "radiov4h", "run": str(args.run.relative_to(PROJECT)),
        "created_from": str(args.run),
        "cv_mean": float(np.mean(holdouts)), "cv_sd": float(np.std(holdouts, ddof=1)),
        "oof_rank": args.oof,
        "meta_stats": infer_v2.meta_stats(meta_raw, mask),
        "pixel_group": {"img": 336, "group": 3, "slices": 24, "crop_mm": 130.0,
                        "band": [0.2, 0.8],
                        "rules": {"decode_fill": "nearest", "lat": "centre",
                                  "order": "normal", "slot_fallback": False}},
        "members": members,
        "notes": ("StudyNetV2 on NVIDIA C-RADIOv4-H (ViT-H/16, 32 blocks), last 6 trainable "
                  "@ lr 8e-6. Eval fp32, k_eval=6 deterministic triplet centres, NO TTA — "
                  "exactly how CV was measured. Alias keys encoder.blocks.*/encoder.norm.* "
                  "stripped (redundant with encoder.radio.model.*); every fold's fingerprint "
                  "verified identical before and after. Build offline with RADIO_REPO / "
                  "RADIO_CKPT."),
    }, indent=1))
    (args.out / "dataset-metadata.json").write_text(json.dumps({
        "title": "RSNA Knee RADIOv4-H 5-fold weights",
        "id": "dragoshh1984/rsna-knee-radiov4h5-weights",
        "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    tot = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\nCV {np.mean(holdouts):.4f} +/- {np.std(holdouts, ddof=1):.4f} over {len(folds)} folds")
    print(f"wrote {args.out}  total {tot/1e9:.2f} GB")


if __name__ == "__main__":
    main()
