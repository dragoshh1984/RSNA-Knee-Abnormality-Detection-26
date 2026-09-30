"""Prove the PACKAGED frozen-probe path reproduces the scored OOF blend on one fold.

Rebuilds each FrozenProbe from `outputs/kaggle_submission/weights_frozen/` ONLY (exported
encoder weights, manifest, exported probe arrays), runs it over a fold's holdout studies from the
training pixel cache in Kaggle-sized chunks, and checks two things:
  1. the probe probabilities match the offline Gate #0 probe OOF for those studies (same GPU,
     same fp16, so agreement should be ~1e-3 or better);
  2. the rank-blend with wmil+TTA at the shipped fixed weight reproduces the registered
     per-fold blend AUC.
Either failing means the shipped path is not the scored path.

Usage:  uv run python scripts/verify_frozen_package.py --fold 0
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap  # noqa: E402
from dualstage.frozen_probe import FrozenProbe  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

PKG = PROJECT / "outputs" / "kaggle_submission" / "weights_frozen"
CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
PRED = [f"pred__{t}" for t in TARGETS]; TRUE = [f"true__{t}" for t in TARGETS]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=48); ap.add_argument("--tags", default="raptor,vjepa")
    a = ap.parse_args()
    dev = torch.device("cuda")
    man = json.loads((PKG / "manifest.json").read_text())
    uids, C, M = cache_memmap.load(str(CACHE))
    tta = pd.read_csv(PROJECT / "models/wmil-mlp-cv5-tta/oof.csv").set_index("StudyInstanceUID")
    fold_uids = [u for u in uids if u in tta.index and tta.loc[u, "fold"] == a.fold]
    pos = {u: i for i, u in enumerate(uids)}; idx = np.array([pos[u] for u in fold_uids])
    y = (tta.loc[fold_uids, TRUE].to_numpy() > 0.5).astype(int)
    r_wmil = pd.DataFrame(tta.loc[fold_uids, PRED].to_numpy()).rank(pct=True).to_numpy()
    print(f"fold {a.fold}: {len(idx)} studies; wmil+TTA AUC {macro_auc(y, r_wmil):.4f}")
    ok = True
    from dualstage.frozen_probe import probe_features, probe_predict
    for tag in a.tags.split(","):
        entry = next(e for e in man["probes"] if e["tag"] == tag)
        fp = FrozenProbe(PKG, entry, dev); fp.check_fingerprint()
        # (a) ENCODER PATH: packaged encoder's embeddings vs the cached offline embeddings.
        name = "raptor_vit_large_patch14_dinov2_k16" if tag == "raptor" else "vjepa2_vitl"
        cached = np.load(PROJECT / "cache/embeddings" / f"{name}_cls.npy")
        cls = np.zeros((len(idx), 6, cached.shape[-1]), np.float32); pres = np.zeros((len(idx), 6), bool)
        for c0 in range(0, len(idx), a.chunk):
            sel = idx[c0:c0 + a.chunk]
            c_, p_ = fp.embed(np.ascontiguousarray(C[sel]), M[sel]); cls[c0:c0 + len(sel)] = c_; pres[c0:c0 + len(sel)] = p_
        ref = cached[idx]
        rel = float(np.abs(cls - ref).mean() / (np.abs(ref).mean() + 1e-9))
        # (b) PROBE PATH: the fold-k probe ONLY on fold-k studies -- that is how the OOF was made.
        #     Averaging all five here would be IN-SAMPLE for 4 of 5 probes (measured: AUC 0.99);
        #     on the hidden test set, where no probe has seen any study, the 5-way average is valid.
        probs = probe_predict(probe_features(cls, pres), [fp.probes[a.fold]])
        off = pd.read_csv(PROJECT / "outputs/gate0" / f"{name}_cls_probe_oof.csv").set_index("StudyInstanceUID").loc[fold_uids, PRED].to_numpy()
        mad = float(np.abs(probs - off).mean()); mx = float(np.abs(probs - off).max())
        # (c) the shipped blend arithmetic at the fixed weight vs the registered per-fold score
        w = entry["blend_w"]; r_p = pd.DataFrame(probs).rank(pct=True).to_numpy()
        auc_blend = macro_auc(y, (r_wmil + w * r_p) / (1 + w))
        reg = json.load(open(PROJECT / "models" / f"blend-wmiltta-{'raptor' if tag == 'raptor' else 'vjepa2'}" / "scores.json"))["cv_per_fold"][f"fold{a.fold}"]
        good = rel < 5e-3 and mad < 2e-3 and abs(auc_blend - reg) < 5e-4
        ok &= good
        print(f"  {tag}: encoder rel|Δ| {rel:.2e} | fold-{a.fold} probe AUC {macro_auc(y, probs):.4f}, vs offline mean|Δ| {mad:.2e} max {mx:.2e} | "
              f"blend w={w}: {auc_blend:.4f} vs registered {reg:.4f} -> {'OK' if good else 'MISMATCH'}")
        del fp; torch.cuda.empty_cache()
    print("\nPASS: packaged frozen-probe path reproduces the scored blend" if ok else "\nFAIL: see above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
