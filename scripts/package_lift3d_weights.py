"""Package a 3D-lift arm (markhor / kagu: TamarawNet on lifted frozen DINOv2-B PCA-128 tokens) as a Kaggle weights dataset.

A lift3d member needs more than its 15 MB checkpoint, and Kaggle has no internet, so the package carries everything
the test-time path (`src/lift3d/infer3d.py`) reads:

  <system>_fold{k}.pt            the fold's val-optimal best.pt, copied verbatim
  dinov2_vitb14_336.safetensors  state dict of timm `vit_base_patch14_dinov2.lvd142m` created at img_size=336
                                 (position embedding already resampled, exactly as the token dump ran it)
  pca.npz                        the label-free PCA the token cache was projected with (mean + 128 components)
  NOTICE.txt                     DINOv2 licence note
  manifest.json                  kind "lift3d"; pixel rules + lift constants the members were fitted under (checked
                                 at runtime against the code), token-cache meta, encoder / member fingerprints

Fold checkpoints are passed explicitly (fold 0 lives in models/<arm>, other folds in models/<arm>-f<k>). Every
checkpoint must declare the same readout, top-k and token cache, or the script stops.

Usage:
  PYTHONPATH=src uv run python scripts/package_lift3d_weights.py --system markhor --fold-ckpt 0=models/markhor/fold0/best.pt
  PYTHONPATH=src uv run python scripts/package_lift3d_weights.py --system kagu \\
      --fold-ckpt 0=models/kagu/fold0/best.pt 1=models/kagu-f1/fold1/best.pt 2=models/kagu-f2/fold2/best.pt \\
                  3=models/kagu-f3/fold3/best.pt 4=models/kagu-f4/fold4/best.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "16")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lift3d import infer3d as I  # noqa: E402
from lift3d import lift as L  # noqa: E402

ENCODER_FILE = "dinov2_vitb14_336.safetensors"
NOTES = (
    "3D lift (tamaraw family): every slot-series slice decoded at the 2D cache's pixels, frozen DINOv2-B @336 fp16 "
    "patch tokens of the (k-1,k,k+1) triplet -> PCA-128, lifted into a 32^3 x 4.5 mm canonical grid from the DICOM "
    "headers (mixed-position rule), 3D CNN, masked top-k voxel probabilities per label. Eval as the trainer's: no "
    "jitter, no token/slot dropout, autocast fp16 on CUDA. One seed per fold; members averaged as per-member pct "
    "ranks over the test set.")


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def save_encoder(out: Path) -> dict:
    import timm
    from safetensors.torch import save_file
    m = timm.create_model(I.BACKBONE, pretrained=True, num_classes=0, img_size=I.IMG).eval()
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(out))
    out.chmod(0o644)
    return {"timm": timm.__version__, "n_tensors": len(m.state_dict()),
            "n_params": int(sum(v.numel() for v in m.state_dict().values()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--fold-ckpt", nargs="+", required=True, help="k=path/to/fold{k}/best.pt, one per fold")
    ap.add_argument("--tokens", type=Path, default=PROJECT / "cache" / "lift3d_tokens_dinob_pca128")
    ap.add_argument("--manifest", type=Path, default=PROJECT / "cache" / "lift3d_manifest")
    ap.add_argument("--out", type=Path, default=None, help="default outputs/kaggle_submission/weights_<system>")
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
    tok_rel = os.path.relpath(args.tokens.resolve(), PROJECT)

    arch, cks = None, {}
    for k, p in sorted(folds.items()):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if ck.get("arm") != "tamaraw" or int(ck["fold"]) != k:
            raise SystemExit(f"{p}: arm {ck.get('arm')!r} fold {ck.get('fold')} - expected a tamaraw fold {k} checkpoint")
        a = {"readout": int(cfg["readout"]), "topk": int(cfg["topk"]), "tokens": os.path.normpath(cfg["tokens"])}
        if a["tokens"] != tok_rel:
            raise SystemExit(f"{p} trained on tokens {a['tokens']}, packaging against {tok_rel}")
        if arch is None:
            arch = a
        elif a != arch:
            raise SystemExit(f"fold {k} architecture differs from the first fold: {a} vs {arch}")
        cks[k] = {"holdout": float(ck["holdout"]), "epoch": int(ck["epoch"]), "lr": cfg["lr"], "seed": cfg["seed"],
                  "slot_drop": cfg["slot_drop"], "token_drop": cfg["token_drop"], "jitter_scale": cfg["jitter_scale"]}
        del ck

    mmeta = json.loads((args.manifest / "meta.json").read_text())
    if mmeta["created"] != tmeta["manifest_created"]:
        raise SystemExit("token cache and manifest disagree on the manifest build")
    pixels = {"img": int(mmeta["img"]), "crop_mm": float(mmeta["crop_mm"]), "band": list(mmeta["band"]),
              "cache_slices": int(mmeta["cache_slices"]), "rules": mmeta["rules"], "slots": mmeta["slots"]}
    lift = {"grid_n": L.GRID_N, "voxel_mm": L.VOXEL_MM, "token_grid": L.TOKEN_GRID,
            "max_slot_offset_mm": L.MAX_SLOT_OFFSET_MM, "slot_priority": list(L.SLOT_PRIORITY),
            "grid_sample": "trilinear, align_corners=False, padding border", "mirror": "right knee: flip U index"}

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(f"{args.system}_fold*.pt"):
        stale.unlink()
    enc_info = save_encoder(out / ENCODER_FILE)
    shutil.copyfile(args.tokens / "pca.npz", out / "pca.npz")
    pca_fit = json.loads((args.tokens / "pca_fit.json").read_text())
    (out / "NOTICE.txt").write_text(
        "dinov2_vitb14_336.safetensors: DINOv2 ViT-B/14 (facebookresearch/dinov2, Apache-2.0) as distributed by timm "
        f"(`{I.BACKBONE}`), created at img_size=336 so the position embedding is resampled to 24x24 patches.\n"
        "pca.npz: label-free PCA of those tokens fitted on 400 training studies (seed 2026).\n")
    enc = I.TokenEncoder(out / ENCODER_FILE, out / "pca.npz", c_tok, dev, "fp32")
    enc_fp = enc.fingerprint()
    del enc
    print(f"encoder: {ENCODER_FILE} {(out / ENCODER_FILE).stat().st_size / 1e6:.0f} MB  fp.sum {enc_fp['sum']:+.4f}")

    members = []
    for k, src in sorted(folds.items()):
        dst = out / f"{args.system}_fold{k}.pt"
        shutil.copy2(src, dst)
        cfg = {"topk": arch["topk"], "readout": arch["readout"], "c_tok": c_tok}
        net = I.build_member(dst, cfg, dev)                    # strict load
        fp = I.net_fingerprint(net, dev)
        del net
        sha = sha16(dst)
        members.append({"id": f"{args.system}-f{k}-{sha[:8]}", "file": dst.name, "fold": k, "kind": "lift3d_tamaraw",
                        "sha256_16": sha, "config": cfg, "fingerprint": fp, "holdout": cks[k]["holdout"],
                        "best_epoch": cks[k]["epoch"], "train": {kk: v for kk, v in cks[k].items()
                                                                  if kk not in ("holdout", "epoch")},
                        "source_ckpt": str(src.relative_to(PROJECT))})
        print(f"  fold{k}: {dst.name} {dst.stat().st_size / 1e6:.1f} MB  holdout {cks[k]['holdout']:.4f} "
              f"@ep{cks[k]['epoch']}  fp.sum {fp['sum']:+.4f}")

    hs = [m["holdout"] for m in members]
    manifest = {
        "system": args.system, "kind": I.KIND, "family": "tamaraw",
        "run": f"{args.system} folds {sorted(folds)}", "created_from": [m["source_ckpt"] for m in members],
        "cv_mean": float(np.mean(hs)), "cv_sd": float(np.std(hs)),
        "cv_note": f"mean/sd of the SHIPPED folds' holdouts only ({sorted(folds)}), not a 5-fold CV unless all five "
                   "are shipped",
        "encoder": {"file": ENCODER_FILE, "backbone": I.BACKBONE, "img": I.IMG, "sha256_16": sha16(out / ENCODER_FILE),
                    "fingerprint": enc_fp, "cuda_precision": "fp16 autocast (as the token dump)", **enc_info},
        "pca": {"file": "pca.npz", "n_comp": c_tok, "sha256_16": sha16(out / "pca.npz"),
                "explained": pca_fit.get(f"explained_{c_tok}"), "source": os.path.relpath(args.tokens / "pca.npz", PROJECT)},
        "tokens": {**tmeta, "cache": tok_rel},
        "pixels": pixels, "lift": lift,
        "eval": {"jitter": False, "token_drop": 0.0, "slot_drop": 0.0, "tta": False,
                 "net_cuda_precision": "fp16 autocast, lifted volume fp16 (trainer eval)",
                 "member_average": "per-member pct rank over the whole test set, then mean"},
        "members": members, "notes": NOTES}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"\nwrote {out}  ({total:.2f} GB)")


if __name__ == "__main__":
    main()
