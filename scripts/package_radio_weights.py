"""Package the RADIO fold-1 model as a Kaggle weights dataset.

Mirrors `package_v2_weights.py`'s contract — frozen metadata statistics, pixel-group decode
parameters, and a fingerprint — plus two things specific to RADIO:

  * **the base checkpoint travels with us.** `radio_model` builds the architecture from a
    checkpoint's `args`; on Kaggle there is no network, so the base `.pth.tar` ships in the
    dataset and `RADIO_CKPT` points at it. Our fine-tuned weights are then loaded on top.
  * **the alias keys are stripped.** `RadioEncoder` re-registers `blocks`/`norm`, so every
    encoder tensor appears twice in `state_dict()` (5.13 GB instead of 2.6 GB). They are
    redundant by construction; this drops them and PROVES it by re-checking the fingerprint
    against the unstripped model.

Usage:
  RADIO_REPO=... RADIO_CKPT=... uv run python scripts/package_radio_weights.py
"""
from __future__ import annotations
import sys, json, shutil, hashlib, argparse
from pathlib import Path
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import numpy as np, torch  # noqa: E402
from dualstage import infer_v2  # noqa: E402
from dualstage.v2data import META_COLS  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_radio"


def fingerprint(model, dev, img=336, n_slot=6, k=2) -> dict:
    g = torch.Generator().manual_seed(1234)
    imgs = torch.randint(0, 255, (1, n_slot, k, 3, img, img), generator=g, dtype=torch.uint8)
    present = torch.ones(1, n_slot, dtype=torch.bool)
    meta = torch.zeros(1, n_slot, len(META_COLS))
    with torch.no_grad():
        out = model(imgs.to(dev), present.to(dev), meta.to(dev)).float().cpu().numpy()
    return {"k": k, "sum": float(out.sum()), "vals": [float(v) for v in out.ravel()[:6]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=PROJECT/"models"/"v2radio-v4h"/"fold1"/"best.pt")
    ap.add_argument("--base", type=Path,
                    default=Path.home()/".cache/torch/hub/checkpoints/c-radio_v4-h_half.pth.tar")
    ap.add_argument("--repo", type=Path, default=Path.home()/".cache/torch/hub/NVlabs_RADIO_main")
    ap.add_argument("--cache", type=Path, default=PROJECT/"cache"/"dualstage_24sl_336px")
    ap.add_argument("--fold", type=int, default=1)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"backbone": "radio:c-radio_v4-h", "img": 336, "meta": True,
           "n_meta": len(META_COLS), "k_eval": 6, "unfreeze_last": 6, "precision": "fp32"}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    full = ck["model"]

    # --- fingerprint with the FULL (unstripped) state dict -------------------------------- #
    m = StudyNetV2(backbone=cfg["backbone"], pretrained=False, img=cfg["img"],
                   use_meta=True, n_meta=cfg["n_meta"]).to(dev).eval()
    miss, unexp = m.load_state_dict(full, strict=False)
    assert not miss and not unexp, f"full load mismatch: {len(miss)}/{len(unexp)}"
    fp_full = fingerprint(m, dev, cfg["img"])
    infer_v2.release(m, dev)

    # --- strip the duplicated alias keys --------------------------------------------------- #
    stripped = {k: v for k, v in full.items()
                if not (k.startswith("encoder.blocks.") or k.startswith("encoder.norm."))}
    dropped = len(full) - len(stripped)
    b_full = sum(v.numel()*v.element_size() for v in full.values() if hasattr(v, "numel"))
    b_str = sum(v.numel()*v.element_size() for v in stripped.values() if hasattr(v, "numel"))

    m2 = StudyNetV2(backbone=cfg["backbone"], pretrained=False, img=cfg["img"],
                    use_meta=True, n_meta=cfg["n_meta"]).to(dev).eval()
    miss2, unexp2 = m2.load_state_dict(stripped, strict=False)
    assert not unexp2, f"stripped load produced unexpected keys: {unexp2[:3]}"
    fp_str = fingerprint(m2, dev, cfg["img"])
    infer_v2.release(m2, dev)

    same = (abs(fp_full["sum"] - fp_str["sum"]) < 1e-4 and
            all(abs(a-b) < 1e-5 for a, b in zip(fp_full["vals"], fp_str["vals"])))
    print(f"stripped {dropped} alias tensors: {b_full/1e9:.2f} GB -> {b_str/1e9:.2f} GB")
    print(f"  missing-after-strip {len(miss2)} (aliases, set via encoder.radio.model.*)")
    print(f"  fingerprint full    {fp_full['sum']:.6f}")
    print(f"  fingerprint stripped{fp_str['sum']:.6f}   IDENTICAL: {same}")
    if not same:
        raise SystemExit("stripping changed the model output — refusing to package")

    torch.save({"model": stripped, "fold": args.fold, "backbone": cfg["backbone"],
                "holdout": ck["holdout"], "best_epoch": ck["best_epoch"]},
               OUT / f"radio_v4h_fold{args.fold}.pt")
    shutil.copy2(args.base, OUT / args.base.name)
    code = OUT / "NVlabs_RADIO_main"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir()
    shutil.copytree(args.repo/"radio", code/"radio")
    shutil.copy2(args.repo/"hubconf.py", code/"hubconf.py")

    meta_raw = np.load(args.cache/"slot_meta.npy"); mask = np.load(args.cache/"mask.npy")
    stats = infer_v2.meta_stats(meta_raw, mask)
    sha = hashlib.sha256((OUT/f"radio_v4h_fold{args.fold}.pt").read_bytes()).hexdigest()[:16]

    (OUT/"manifest.json").write_text(json.dumps({
        "system": "radiov4h-solo", "run": "models/v2radio-v4h", "fold": args.fold,
        "holdout": ck["holdout"], "best_epoch": ck["best_epoch"],
        "control_fold1": 0.8372, "delta_vs_control": ck["holdout"] - 0.8372,
        "config": cfg, "meta_stats": stats, "fingerprint": fp_str, "sha256_16": sha,
        "base_ckpt": args.base.name, "radio_repo": "NVlabs_RADIO_main",
        "pixel_group": {"img": 336, "group": 3, "slices": 24, "crop_mm": 130.0,
                        "band": [0.2, 0.8]},
        "note": ("Alias keys encoder.blocks.*/encoder.norm.* stripped — redundant with "
                 "encoder.radio.model.*; fingerprint verified identical. Build offline with "
                 "RADIO_REPO=<NVlabs_RADIO_main> RADIO_CKPT=<base ckpt>."),
    }, indent=1))
    (OUT/"dataset-metadata.json").write_text(json.dumps({
        "title": "RSNA Knee RADIOv4-H single-fold weights",
        "id": "dragoshh1984/rsna-knee-radiov4h-weights",
        "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    tot = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"\nwrote {OUT}  total {tot/1e9:.2f} GB")
    for f in sorted(OUT.iterdir()):
        sz = sum(x.stat().st_size for x in f.rglob('*') if x.is_file()) if f.is_dir() else f.stat().st_size
        print(f"  {f.name:<34}{sz/1e6:>9.1f} MB")


if __name__ == "__main__":
    main()
