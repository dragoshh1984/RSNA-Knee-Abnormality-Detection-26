"""Prove the Kaggle path for `antechinus` reproduces the cached-feature path it was fitted on.

The model was trained on `cache/featbank_dinov2b_pre`, built offline by `build_featbank_pretrained.py`. The
deploy path re-derives those features from pixels at inference. If the two disagree, every local number is about
a different model than the one that would ship. This checks them on real studies, end to end.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from dualstage import infer_sil  # noqa: E402
from xview_step0_check import load_real  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=PROJECT / "models" / "antechinus-deploy" / "antechinus.pt")
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_dinov2b_pre")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = infer_sil.build_member(a.ckpt, dev)
    # Locally we may fetch the tower from timm; on Kaggle it ships as a file. Load pretrained weights here so the
    # comparison is against the SAME frozen tower the bank used.
    import timm
    ref = timm.create_model(m["cfg"]["encoder"].split(":", 1)[1], pretrained=True, num_classes=0, img_size=336)
    infer_sil.load_encoder_weights(m, ref.state_dict())

    _, uids, C, M, ND, _ = load_real()
    idx = np.arange(a.n)
    got = infer_sil.predict_member(m, C, ND, M, idx, dev, batch=2)

    # Same head, but fed the CACHED features (the training-time path).
    F_ = np.load(a.bank / "feats.npy", mmap_mode="r")
    cols = np.linspace(0, infer_sil.BANK_K - 1, int(m["cfg"]["win_k"])).round().astype(int)
    f = torch.from_numpy(np.asarray(F_[idx][:, :, cols])).float().to(dev)
    mm = torch.from_numpy((M[idx] > 0.5).astype(np.float32)).to(dev)
    with torch.no_grad():
        _, mu, _ = m["model"].experts(f)
        w = mm.unsqueeze(-1)
        z = (mu * w).sum(1) / w.sum(1).clamp_min(1e-6)
        want = torch.sigmoid((z @ m["w"].T + m["b"]).float()).cpu().numpy()

    dmax = float(np.abs(got - want).max())
    rho = float(spearmanr(got.ravel(), want.ravel()).statistic)
    ok = dmax <= 5e-3 and rho >= 0.999
    print(f"  [{'PASS' if ok else 'FAIL'}] deploy path reproduces the cached-feature path: "
          f"max|delta| {dmax:.2e}  spearman {rho:.6f}  n={len(idx)}")
    print(f"  fingerprint {infer_sil.fingerprint(m, dev):.6f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
