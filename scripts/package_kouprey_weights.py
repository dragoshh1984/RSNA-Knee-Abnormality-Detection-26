"""Package a kouprey token-routed arm (`--arm kouprey --route --features tokens`, e.g. `mangabey`) as a Kaggle weights
dataset for `src/lift3d/infer_kouprey.py`.

Same encoder + PCA as markhor's package (the members read the same `cache/lift3d_tokens_dinob_pca128` tokens), so
the encoder export, PCA copy and fingerprints are `scripts/package_lift3d_weights.py`'s. What differs: the members are
`kouprey.TokenRoutedNet` checkpoints, and the manifest carries a `kouprey` block (ROI table, ROI grid, routing) that
the runtime checks against the code before predicting.

  <system>_fold{k}.pt            the fold's val-optimal best.pt (EMA weights when trained with --ema), copied verbatim
  dinov2_vitb14_336.safetensors  timm `vit_base_patch14_dinov2.lvd142m` @ img_size 336
  pca.npz                        the token cache's PCA (mean + 128 components)
  manifest.json                  kind "lift3d", family "kouprey-tokens"; pixel rules, kouprey constants, fingerprints

Usage:
  PYTHONPATH=src uv run python scripts/package_kouprey_weights.py --system mangabey \
      --fold-ckpt 0=models/mangabey/fold0/best.pt 1=models/mangabey-f1/fold1/best.pt ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lift3d import infer3d as I  # noqa: E402
from lift3d import infer_kouprey as IK  # noqa: E402
from package_lift3d_weights import ENCODER_FILE, save_encoder, sha16  # noqa: E402

NOTES = (
    "kouprey token-routed arm: every slot-series slice decoded at the 2D cache's pixels, frozen DINOv2-B @336 fp16 "
    "patch tokens of the (k-1,k,k+1) triplet -> PCA-128 (markhor's encoder and PCA), sampled by DICOM geometry into 8 "
    "anatomical ROI crops (16^3 each) in the canonical left-knee frame, per-slot adapter + 3D CNN per ROI, per-finding "
    "heads reading [own ROI || whole joint || ROI embedding]. Eval as the trainer's: no jitter, no token/slot dropout, "
    "autocast fp16 on CUDA. Members averaged as per-member pct ranks over the test set.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--fold-ckpt", nargs="+", required=True, help="k=path/to/fold{k}/best.pt")
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca128")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or PROJECT / "outputs" / "kaggle_submission" / f"weights_{args.system}"
    dev = torch.device("cpu")

    folds = {}
    for spec in args.fold_ckpt:
        k, p = spec.split("=", 1)
        folds[int(k)] = PROJECT / p if not Path(p).is_absolute() else Path(p)
        if not folds[int(k)].is_file():
            raise SystemExit(f"missing {folds[int(k)]}")
    tmeta = json.loads((args.tokens / "meta.json").read_text())
    if tmeta["backbone"] != I.BACKBONE or int(tmeta["img"]) != I.IMG:
        raise SystemExit(f"token cache {args.tokens} was dumped with {tmeta['backbone']} @ {tmeta['img']}")
    c_tok = int(tmeta["shape"][-1])

    cks = {}
    for k, p in sorted(folds.items()):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if ck.get("arm") != "kouprey" or int(ck["fold"]) != k:
            raise SystemExit(f"{p}: arm {ck.get('arm')!r} fold {ck.get('fold')}, expected a kouprey fold {k} checkpoint")
        if cfg.get("features") != "tokens" or cfg.get("route") != "True":
            raise SystemExit(f"{p}: features {cfg.get('features')!r} route {cfg.get('route')!r}; this packager is for "
                             "--route --features tokens")
        cks[k] = {"holdout": float(ck["holdout"]), "epoch": int(ck["epoch"]),
                  **{kk: cfg.get(kk) for kk in ("lr", "seed", "batch", "ema", "slot_drop", "token_drop", "roi_jit_mm",
                                                "jitter_scale")}}
        del ck

    mmeta = json.loads((args.manifest / "meta.json").read_text())
    if mmeta["created"] != tmeta["manifest_created"]:
        raise SystemExit("token cache and manifest disagree on the manifest build")
    pixels = {"img": int(mmeta["img"]), "crop_mm": float(mmeta["crop_mm"]), "band": list(mmeta["band"]),
              "cache_slices": int(mmeta["cache_slices"]), "rules": mmeta["rules"], "slots": mmeta["slots"]}

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(f"{args.system}_fold*.pt"):
        stale.unlink()
    enc_info = save_encoder(out / ENCODER_FILE)
    shutil.copyfile(args.tokens / "pca.npz", out / "pca.npz")
    pca_fit = json.loads((args.tokens / "pca_fit.json").read_text())
    (out / "NOTICE.txt").write_text(
        "dinov2_vitb14_336.safetensors: DINOv2 ViT-B/14 (facebookresearch/dinov2, Apache-2.0) as distributed by timm "
        f"(`{I.BACKBONE}`), created at img_size=336.\npca.npz: label-free PCA of those tokens (training studies).\n")
    enc = I.TokenEncoder(out / ENCODER_FILE, out / "pca.npz", c_tok, dev, "fp32")
    enc_fp = enc.fingerprint()
    del enc

    members = []
    for k, src in sorted(folds.items()):
        dst = out / f"{args.system}_fold{k}.pt"
        shutil.copy2(src, dst)
        run_cfg = torch.load(dst, map_location="cpu", weights_only=False).get("config", {})
        cfg = {"c_tok": c_tok, "route_head": run_cfg.get("route_head", "roi"),
               "anywhere_max": run_cfg.get("anywhere_max", "False") == "True"}
        net = IK.build_member(dst, cfg, dev)
        fp = IK.net_fingerprint(net, dev, c_tok)
        del net
        sha = sha16(dst)
        members.append({"id": f"{args.system}-f{k}-{sha[:8]}", "file": dst.name, "fold": k, "kind": "kouprey_tokroute",
                        "sha256_16": sha, "config": cfg, "fingerprint": fp, "holdout": cks[k]["holdout"],
                        "best_epoch": cks[k]["epoch"], "train": {kk: v for kk, v in cks[k].items()
                                                                  if kk not in ("holdout", "epoch")},
                        "source_ckpt": str(src.relative_to(PROJECT))})
        print(f"  fold{k}: {dst.name} holdout {cks[k]['holdout']:.4f} @ep{cks[k]['epoch']} fp.sum {fp['sum']:+.4f}")

    hs = [m["holdout"] for m in members]
    manifest = {
        "system": args.system, "kind": I.KIND, "family": IK.FAMILY,
        "run": f"{args.system} folds {sorted(folds)}", "created_from": [m["source_ckpt"] for m in members],
        "cv_mean": float(np.mean(hs)), "cv_sd": float(np.std(hs)),
        "cv_note": f"mean/sd of the SHIPPED folds' holdouts only ({sorted(folds)})",
        "encoder": {"file": ENCODER_FILE, "backbone": I.BACKBONE, "img": I.IMG, "sha256_16": sha16(out / ENCODER_FILE),
                    "fingerprint": enc_fp, "cuda_precision": "fp16 autocast (as the token dump)", **enc_info},
        "pca": {"file": "pca.npz", "n_comp": c_tok, "sha256_16": sha16(out / "pca.npz"),
                "explained": pca_fit.get(f"explained_{c_tok}"), "source": os.path.relpath(args.tokens / "pca.npz", PROJECT)},
        "tokens": {**tmeta, "cache": os.path.relpath(args.tokens.resolve(), PROJECT)},
        "pixels": pixels, "kouprey": IK.kouprey_constants(),
        "eval": {"jitter": False, "token_drop": 0.0, "slot_drop": 0.0, "tta": False,
                 "net_cuda_precision": "fp16 autocast (trainer eval)",
                 "member_average": "per-member pct rank over the whole test set, then mean"},
        "members": members, "notes": NOTES}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"\nwrote {out}  ({total:.2f} GB)")


if __name__ == "__main__":
    main()
