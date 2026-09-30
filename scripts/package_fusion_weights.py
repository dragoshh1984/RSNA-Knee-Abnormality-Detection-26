"""Package a two-encoder fusion window-MIL system (binturong: DINOv2-B + TIPSv2-B) as a Kaggle weights dataset.

Same contract as `package_v2_weights.py` — frozen metadata statistics, the training pixel group, a
per-member fingerprint, and a `manifest.json` the notebook discovers by walking — plus the one thing a
timm-only package never needed: the TIPSv2 tower cannot be fetched on Kaggle (no internet, not in timm),
so its snapshot is vendored inside the package: `config.json`, `image_encoder.py` and a VISION-ONLY
`model.safetensors` (text tower dropped: 345 MB instead of 784 MB). Members name that folder in
`config["tips_snapshot"]`; `infer_v2.build_member` resolves it relative to the package directory.

Fold checkpoints are passed explicitly because, while the promotion ladder runs, one system's folds live
in different run directories (fold 0 in models/binturong, fold 2 in models/binturong-f2, folds 1,3,4 in
models/binturong-f134). Every checkpoint must declare the same architecture or the script stops.

Usage:
  uv run python scripts/package_fusion_weights.py --system binturong \\
      --fold-ckpt 0=models/binturong/fold0/best.pt 2=models/binturong-f2/fold2/best.pt
  # all five, once folds 1,3,4 exist:
  uv run python scripts/package_fusion_weights.py --system binturong \\
      --fold-ckpt 0=models/binturong/fold0/best.pt 1=models/binturong-f134/fold1/best.pt \\
                  2=models/binturong-f2/fold2/best.pt 3=models/binturong-f134/fold3/best.pt \\
                  4=models/binturong-f134/fold4/best.pt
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
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dualstage import infer_v2  # noqa: E402
from dualstage.v2data import META_COLS  # noqa: E402
from package_v2_weights import fingerprint  # noqa: E402  -- one definition, shared with v2 packages

SNAPSHOT_DIR = "tipsv2_b14"
ARCH_KEYS = ("backbone", "meta", "unfreeze_last", "window_mil", "window_head", "window_topk",
             "window_zsmooth", "window_depth", "backbone2", "fusion", "fusion_aux", "fusion_drop")
NOTES = (
    "binturong: window-MIL over TWO encoders fused per window. DINOv2-B (timm lvd142m) and TIPSv2-B/14 "
    "(google/tipsv2-b14, vision tower), last 6 of 12 blocks of BOTH fine-tuned @ lr 8e-6; per-stream "
    "LayerNorm+projection; learned per-window gate g = sigmoid(MLP([h1; h2; slot])); training-only "
    "per-branch loss 0.5 + branch dropout 0.2 (inert at inference); top-32 window probabilities per "
    "series -> max over series. Eval fp32, k_eval=6 deterministic triplet centres, no TTA — how the "
    "fold holdouts were measured. One seed (2026) per fold.")


def vendor_tips_snapshot(repo: str, out: Path) -> dict:
    """Copy config + tower code and write a vision-only safetensors. -> file sizes."""
    from safetensors.torch import load_file, save_file
    src = Path(repo)
    if not src.is_dir():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(repo, allow_patterns=["*.json", "*.py", "*.safetensors"],
                                     local_files_only=True))
    out.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "image_encoder.py"):
        shutil.copyfile(src / f, out / f)          # copyfile follows the HF cache symlinks
    full = load_file(str(src / "model.safetensors"))
    vision = {k: v.contiguous() for k, v in full.items() if k.startswith("vision_encoder.")}
    if not vision:
        raise SystemExit(f"{src}/model.safetensors has no vision_encoder.* tensors")
    save_file(vision, str(out / "model.safetensors"))
    (out / "NOTICE.txt").write_text(
        f"TIPSv2 B/14 vision encoder from Hugging Face `{repo}` (google-deepmind/tips), Apache-2.0.\n"
        f"Only the vision_encoder.* tensors are kept ({len(vision)} of {len(full)}); the text tower is "
        "not used. Loaded by src/dualstage/tips_encoder.py; fine-tuned weights come from the checkpoints.\n")
    return {p.name: p.stat().st_size for p in out.iterdir()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="binturong")
    ap.add_argument("--fold-ckpt", nargs="+", required=True, help="k=path/to/fold{k}/best.pt, one per fold")
    ap.add_argument("--out", type=Path, default=None, help="default outputs/kaggle_submission/weights_<system>")
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--k-eval", type=int, default=6, help="the k_eval the fold holdouts were scored with")
    ap.add_argument("--device", default="cpu", help="fingerprints are computed here (the GPU is usually busy)")
    args = ap.parse_args()
    out = args.out or PROJECT / "outputs" / "kaggle_submission" / f"weights_{args.system}"
    dev = torch.device(args.device)

    folds = {}
    for spec in args.fold_ckpt:
        k, p = spec.split("=", 1)
        folds[int(k)] = PROJECT / p if not Path(p).is_absolute() else Path(p)
        if not folds[int(k)].is_file():
            raise SystemExit(f"missing {folds[int(k)]}")

    # Architecture, read from the checkpoints themselves and required to agree.
    arch = None
    for k, p in sorted(folds.items()):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        a = {key: ck.get(key) for key in ARCH_KEYS}
        if not a["backbone2"] or not a["fusion"]:
            raise SystemExit(f"{p} is not a fusion checkpoint (backbone2={a['backbone2']!r}, fusion={a['fusion']!r})")
        if arch is None:
            arch = a
        elif a != arch:
            raise SystemExit(f"fold {k} architecture differs from the first fold: {a} vs {arch}")
        del ck

    meta_raw = np.load(args.cache / "slot_meta.npy")
    mask = np.load(args.cache / "mask.npy")
    stats = infer_v2.meta_stats(meta_raw, mask)
    cache_meta = json.loads((args.cache / "meta.json").read_text())
    pixel_group = {"img": cache_meta["img"], "group": 3, "slices": cache_meta["k_cache"],
                   "crop_mm": cache_meta["crop_mm"], "band": cache_meta["band"],
                   "slots": cache_meta["slots"], "rules": cache_meta["rules"]}

    cfg = {"backbone": arch["backbone"], "img": cache_meta["img"], "meta": bool(arch["meta"]),
           "n_meta": len(META_COLS), "k_eval": int(args.k_eval), "unfreeze_last": int(arch["unfreeze_last"]),
           "window_mil": bool(arch["window_mil"]), "window_head": arch["window_head"],
           "window_topk": int(arch["window_topk"]), "window_zsmooth": arch["window_zsmooth"] or "none",
           "window_depth": arch["window_depth"] or "none", "backbone2": arch["backbone2"],
           "fusion": arch["fusion"], "fusion_aux": float(arch["fusion_aux"]),
           "fusion_drop": float(arch["fusion_drop"]), "tips_snapshot": SNAPSHOT_DIR}

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(f"{args.system}_fold*.pt"):
        stale.unlink()
    tips_repo = next(s.split(":", 1)[1] for s in (arch["backbone"], arch["backbone2"]) if s.startswith("tips:"))
    sizes = vendor_tips_snapshot(tips_repo, out / SNAPSHOT_DIR)
    print(f"vendored {tips_repo} -> {out / SNAPSHOT_DIR}: " +
          ", ".join(f"{n} {s / 1e6:.1f} MB" for n, s in sorted(sizes.items())))

    members = []
    for k, src in sorted(folds.items()):
        dst = out / f"{args.system}_fold{k}.pt"
        shutil.copy2(src, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
        ck = torch.load(dst, map_location="cpu", weights_only=False)
        holdout, best_ep = float(ck["holdout"]), int(ck["best_epoch"])
        del ck
        model = infer_v2.build_member(dst, cfg, dev)       # strict: raises on any key mismatch
        fp = fingerprint(model, dev, cfg["img"])
        infer_v2.release(model, dev)
        members.append({"id": f"{args.system}-f{k}-{sha[:8]}", "file": dst.name, "fold": k,
                        "tag": args.system, "kind": "dualstage_v2", "sha256_16": sha,
                        "config": cfg, "fingerprint": fp, "holdout": holdout, "best_epoch": best_ep,
                        "source_ckpt": str(src.relative_to(PROJECT)),
                        "pixel_group": json.dumps(pixel_group, sort_keys=True)})
        print(f"  fold{k}: {dst.name} {dst.stat().st_size / 1e6:.0f} MB  holdout {holdout:.4f} @ep{best_ep}  "
              f"fp.sum {fp['sum']:+.4f}")

    # Building the tower imports image_encoder.py from the package dir, which writes bytecode there;
    # it must not ship. safetensors writes 0600 files; make the dataset uniformly readable.
    shutil.rmtree(out / SNAPSHOT_DIR / "__pycache__", ignore_errors=True)
    (out / SNAPSHOT_DIR / "model.safetensors").chmod(0o644)

    hs = [m["holdout"] for m in members]
    manifest = {"system": args.system, "run": f"{args.system} folds {sorted(folds)}",
                "created_from": [m["source_ckpt"] for m in members],
                "cv_mean": float(np.mean(hs)), "cv_sd": float(np.std(hs)),
                "cv_note": f"mean/sd of the SHIPPED folds' holdouts only ({sorted(folds)}), not a 5-fold CV "
                           "unless all five are shipped",
                "oof_rank": None, "meta_stats": stats, "pixel_group": pixel_group,
                "members": members, "notes": NOTES}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"\nwrote {out}  ({total:.2f} GB incl. vendored snapshot)")


if __name__ == "__main__":
    main()
