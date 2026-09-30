"""Kaggle inference for the text-aligned latent member (`antechinus`).

Unlike every other member in this project, this one does NOT reuse `StudyNetV2`. It is a small head on a FROZEN,
never-fine-tuned DINOv2-B: the study's series are encoded to CLS vectors, a learned per-series expert maps each to
a latent, the present series are averaged, and a 12-way linear probe reads the findings off that latent.

Three things must match how the training features were built (`scripts/build_featbank_pretrained.py`), or the
shipped model sees a different input than it was fitted on:

- **Encoder**: `timm.create_model(name, pretrained, num_classes=0, img_size=336)`, `forward_features(x)[:, 0]`,
  i.e. the CLS token after the final norm. Input is [0, 1] then ImageNet-normalised.
- **Windows**: the bank used `load_triplets(..., k=16, jitter=False)`, and the deployed model uses `WIN_K` of
  those SPREAD evenly, not the first `WIN_K`. That distinction is worth 0.0229 AUC (0.8505 spread vs 0.8276
  clustered at k=6) because the bank's centres run along the series, so the first six cover only its opening
  third. `triplet_centres` is deterministic, so asking for 16 and taking a spread subset reproduces exactly the
  columns the model was trained on, while encoding only the 6 images we actually use.
- **Precision**: the bank was written fp16 from a bf16-autocast forward. We reproduce the autocast and cast to
  fp16 before the head, so the head sees the numeric range it was fitted on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .sil import SubsetLatent
from .v2data import load_triplets

IMNET_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BANK_K = 16                       # the k the feature bank was built with; the spread is taken from these columns


def build_member(ckpt_path: Path, dev) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    import timm

    enc = timm.create_model(cfg["encoder"].split(":", 1)[1], pretrained=False, num_classes=0,
                            img_size=int(cfg.get("img", 336))).to(dev).eval()
    model = SubsetLatent(feat_dim=cfg["feat_dim"], dz=cfg["dz"], n_slot=cfg["n_slot"],
                         text_dim=cfg["text_dim"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    for p in enc.parameters():
        p.requires_grad_(False)
    return {"enc": enc, "model": model, "cfg": cfg,
            "w": torch.from_numpy(ck["probe_w"]).to(dev), "b": torch.from_numpy(ck["probe_b"]).to(dev),
            "mean": IMNET_M.to(dev), "std": IMNET_S.to(dev)}


def load_encoder_weights(member: dict, state: dict) -> None:
    """The frozen tower ships as its own file: Kaggle is offline, so timm cannot fetch it."""
    missing, unexpected = member["enc"].load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in the frozen encoder state: {list(unexpected)[:5]}")
    if missing:
        raise RuntimeError(f"missing keys in the frozen encoder state: {list(missing)[:5]}")


@torch.no_grad()
def predict_member(member: dict, C, ND, M, idx, dev, batch: int = 4, n_target: int = 12) -> np.ndarray:
    cfg = member["cfg"]
    win_k = int(cfg["win_k"])
    cols = np.linspace(0, BANK_K - 1, win_k).round().astype(int)     # SPREAD, see module docstring
    rng = np.random.default_rng(0)
    out = np.zeros((len(idx), n_target), np.float32)
    for b0 in range(0, len(idx), batch):
        sel = idx[b0:b0 + batch]
        present = torch.from_numpy(M[sel] > 0.5).to(dev)
        # Ask for the bank's 16 deterministic centres, then keep only the spread subset: same columns the model
        # was fitted on, but only `win_k` images are encoded.
        trip = load_triplets(C, ND, sel, BANK_K, False, rng)[:, :, cols]
        imgs = torch.from_numpy(trip).to(dev)
        b, s, k = imgs.shape[:3]
        ii = present.nonzero(as_tuple=False)
        if ii.numel() == 0:
            raise RuntimeError("every slot of every study in this batch is absent")
        x = imgs[ii[:, 0], ii[:, 1]]
        n = x.shape[0]
        x = x.reshape(n * k, *x.shape[2:]).float().div_(255.0)
        x = (x - member["mean"]) / member["std"]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            cls = member["enc"].forward_features(x)[:, 0]
        feats = torch.zeros(b, s, k, cfg["feat_dim"], device=dev, dtype=torch.float16)
        feats[ii[:, 0], ii[:, 1]] = cls.reshape(n, k, -1).half()     # fp16, as the bank stored it
        _, mu, _ = member["model"].experts(feats.float())
        w = present.to(mu.dtype).unsqueeze(-1)
        z = (mu * w).sum(1) / w.sum(1).clamp_min(1e-6)
        logit = z @ member["w"].T + member["b"]
        if not torch.isfinite(logit).all():
            raise RuntimeError("non-finite logits from the latent member")
        out[b0:b0 + len(sel)] = torch.sigmoid(logit.float()).cpu().numpy()
    return out


def fingerprint(member: dict, dev) -> float:
    """Deterministic scalar over a fixed input, so the shipped copy can be proven identical to the local one."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    cfg = member["cfg"]
    f = torch.rand(2, cfg["n_slot"], int(cfg["win_k"]), cfg["feat_dim"], generator=g).to(dev)
    m = torch.ones(2, cfg["n_slot"], device=dev)
    with torch.no_grad():
        _, mu, _ = member["model"].experts(f)
        w = m.unsqueeze(-1)
        z = (mu * w).sum(1) / w.sum(1).clamp_min(1e-6)
        return float((z @ member["w"].T + member["b"]).sum())
