"""Package the text-aligned latent member for Kaggle: frozen tower + latent + probe + manifest.

The tower ships as a file because Kaggle is offline and timm cannot fetch it. The manifest carries the
fingerprint so the shipped copy can be proven identical to the local one before anything is scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

from dualstage import infer_sil  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=PROJECT / "models" / "antechinus-deploy" / "antechinus.pt")
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "kaggle_submission" / "weights_antechinus")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = infer_sil.build_member(a.ckpt, dev)
    import timm
    name = m["cfg"]["encoder"].split(":", 1)[1]
    ref = timm.create_model(name, pretrained=True, num_classes=0, img_size=int(m["cfg"].get("img", 336)))
    infer_sil.load_encoder_weights(m, ref.state_dict())
    fp = infer_sil.fingerprint(m, dev)

    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(ref.state_dict(), a.out / "tower.pt")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    torch.save({k: ck[k] for k in ("model", "probe_w", "probe_b", "cfg")}, a.out / "antechinus.pt")
    (a.out / "manifest.json").write_text(json.dumps({
        "system": "antechinus", "kind": "sil_latent", "encoder": m["cfg"]["encoder"],
        "tower": "tower.pt", "head": "antechinus.pt", "win_k": int(m["cfg"]["win_k"]),
        "bank_k": infer_sil.BANK_K, "img": int(m["cfg"].get("img", 336)), "fingerprint": fp,
        "cv_mean": 0.8505,
        "note": ("Label-free latent supervised by the radiologist's report (language-residualised embedding). "
                 "Frozen, never-fine-tuned DINOv2-B tower; learned per-series expert -> masked mean -> 12-way "
                 "linear probe. Honest OOF 0.8505 at win_k=6 SPREAD windows. Fold-honest blend with "
                 "bharal-cls-cv5 = 0.8932 vs the shipped blend's 0.8789. Residual correlation 0.755 / 0.751 "
                 "against bharal / wmil, the only member in this project under the 0.80 decorrelation bar.")},
        indent=1))
    print(f"fingerprint {fp:.6f}")
    for f in sorted(a.out.iterdir()):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
