"""Package the frozen encoders + fold probes as one Kaggle dataset (`kind: frozen_probe`).

Ships: `dinov2L.pt` (timm state_dict, exported here so Kaggle needs no hub access),
`vjepa2_vitl/` (the HF snapshot, symlinks resolved), `probe_<tag>_fold<k>.npz` (plain arrays),
and a manifest with a per-probe FINGERPRINT: the fold-averaged probe output on a fixed synthetic
study, recomputed on Kaggle before use. A frozen encoder that loads into a slightly different
timm/transformers build still produces different numbers; the fingerprint turns that from a
silent scoring loss into a stop.

Usage:  uv run python scripts/package_frozen_probes.py --blend-w-raptor 0.2 --blend-w-vjepa 0.2
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import torch  # noqa: E402
from dualstage.frozen_probe import FrozenProbe  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission" / "weights_frozen"
HF = Path.home() / ".cache" / "huggingface" / "hub"


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend-w-raptor", type=float, required=True)
    ap.add_argument("--blend-w-vjepa", type=float, required=True)
    ap.add_argument("--probes-dir", type=Path, default=PROJECT / "outputs" / "probes")
    ap.add_argument("--user", default="dragoshh1984")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    # --- DINOv2-L: export the timm state_dict (Kaggle has no hub access) -------------------- #
    import timm
    enc = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=336)
    torch.save(enc.state_dict(), OUT / "dinov2L.pt"); del enc
    print(f"dinov2L.pt  {(OUT / 'dinov2L.pt').stat().st_size / 1e6:.0f} MB")
    # --- V-JEPA 2 ViT-L: copy the HF snapshot with symlinks resolved --------------------- #
    snap = next((HF / "models--facebook--vjepa2-vitl-fpc64-256" / "snapshots").iterdir())
    dst = OUT / "vjepa2_vitl"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir()
    for f in snap.iterdir():
        shutil.copy2(f.resolve(), dst / f.name)
    print(f"vjepa2_vitl/  {sum(p.stat().st_size for p in dst.iterdir()) / 1e6:.0f} MB  ({[p.name for p in dst.iterdir()]})")

    entries = []
    for tag, kind, arch, efile, w in (
        ("raptor", "timm_dinov2", "vit_large_patch14_dinov2.lvd142m", "dinov2L.pt", a.blend_w_raptor),
        ("vjepa", "hf_vjepa2", "facebook/vjepa2-vitl-fpc64-256", "vjepa2_vitl", a.blend_w_vjepa),
    ):
        meta = json.loads((a.probes_dir / f"probe_{tag}_meta.json").read_text())
        files = []
        for k in range(meta["n_folds"]):
            src = a.probes_dir / f"probe_{tag}_fold{k}.npz"
            shutil.copy2(src, OUT / src.name); files.append(src.name)
        entry = {"tag": tag, "encoder_kind": kind, "encoder_arch": arch, "encoder_file": efile,
                 "img": 336, "dim": meta["dim"], "probes": files, "blend_w": w,
                 "probe_oof_rank": meta["probe_oof_rank"], "probe_C": meta["C"],
                 "embedding": meta["embedding"]}
        fp = FrozenProbe(OUT, entry, dev)
        entry["fingerprint"] = fp.fingerprint()
        entry["encoder_sha16"] = sha16(OUT / efile) if (OUT / efile).is_file() else sha16(OUT / efile / "model.safetensors")
        print(f"  {tag}: fingerprint sum {entry['fingerprint']['sum']:+.4f}  sha {entry['encoder_sha16']}")
        del fp; torch.cuda.empty_cache()
        entries.append(entry)

    man = {"kind": "frozen_probe", "system": "frozen", "probes": entries,
           "notes": ("Frozen DINOv2-L (all 24 slices, CLS mean; Raptor-style) and frozen V-JEPA 2 ViT-L "
                     "(16 slices as a clip, token mean) with 5 fold linear probes each, C=0.05, on "
                     "[6 slots x d] + presence. Both PASSED Gate #0 vs wmil-mlp. Blend = "
                     "(rank_wmil + w*rank_probe)/(1+w). OOF (rank, with wmil+TTA): raptor 0.8730, "
                     "vjepa 0.8735 at nested w; fixed-w figures in LEADERBOARD.md.")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "RSNA Knee frozen-encoder probes", "id": f"{a.user}/rsna-knee-frozen-weights",
         "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    tot = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"\nwrote {OUT}  ({tot:.0f} MB)")


if __name__ == "__main__":
    main()
