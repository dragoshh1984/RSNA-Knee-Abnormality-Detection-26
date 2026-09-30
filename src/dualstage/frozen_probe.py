"""Frozen-encoder linear probes as blend members, for the Kaggle pipeline.

A FROZEN DINOv2-L reading all 24 slices (Raptor-style) and a FROZEN V-JEPA 2 ViT-L reading 16
slices as a video clip each PASSED Gate #0 against `wmil-mlp`: residual R² +0.03 vs ≤0
shuffled, and a rank-blend with the TTA OOF gains +0.0053 / +0.0058 (0.8677 -> 0.8730 / 0.8735,
nested weight). Both are within-family-or-unknown-offset members whose value is DECORRELATION,
so this module exists to measure them on the LB, not because a blend gain is trusted locally.

Everything here mirrors `scripts/embed_raptor.py` / `scripts/embed_vjepa.py` and
`scripts/fit_probes.py` exactly -- same slice selection, resize, normalisation, token
pooling, feature layout and probe arithmetic -- because the shipped path must be the scored
path. The probes are plain arrays (no sklearn on Kaggle); five fold probes are averaged.

Package layout (`kind: frozen_probe` manifest, discovered by walking like the v2 packages):
    dinov2L.pt                  timm vit_large_patch14_dinov2 state_dict
    vjepa2_vitl/                HF snapshot: config.json, model.safetensors, video_preprocessor_config.json
    probe_<tag>_fold<k>.npz     mean, scale, coef (12, D), intercept (12)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def probe_features(cls: np.ndarray, present: np.ndarray) -> np.ndarray:
    """(n, 6, d) + (n, 6) -> (n, 6d + 6). Absent slots zero; presence appended so the probe
    can tell 'absent' from 'zero feature'. The ONE definition shared by fitting and inference."""
    return np.concatenate([cls.reshape(len(cls), -1), present.astype(np.float32)], 1)


def probe_predict(x: np.ndarray, probes: list[dict]) -> np.ndarray:
    """Mean over fold probes of sigmoid(((x - mean) / scale) @ coef.T + intercept)."""
    out = np.zeros((len(x), probes[0]["coef"].shape[0]), np.float64)
    for z in probes:
        logits = ((x - z["mean"]) / z["scale"]) @ z["coef"].T + z["intercept"]
        out += 1.0 / (1.0 + np.exp(-logits))
    return out / len(probes)


class FrozenProbe:
    """One frozen encoder + its fold probes. ``run_chunk`` maps a decoded pixel cache to
    (n, 12) probabilities."""

    def __init__(self, pkg: Path, entry: dict, dev: torch.device, log=print) -> None:
        self.tag, self.dev, self.entry = entry["tag"], dev, entry
        self.blend_w = float(entry["blend_w"])
        self.probes = [dict(np.load(pkg / f)) for f in entry["probes"]]
        if any(p["coef"].shape[1] != int(entry["dim"]) for p in self.probes):
            raise RuntimeError(f"{self.tag}: probe dim mismatch vs manifest {entry['dim']}")
        kind = entry["encoder_kind"]
        t0 = __import__("time").time()
        if kind == "timm_dinov2":
            import timm
            self.enc = timm.create_model(entry["encoder_arch"], pretrained=False, num_classes=0,
                                         img_size=int(entry.get("img", 336)))
            sd = torch.load(pkg / entry["encoder_file"], map_location="cpu", weights_only=True)
            missing, unexpected = self.enc.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"{self.tag}: encoder state_dict mismatch "
                                   f"missing={missing[:3]} unexpected={list(unexpected)[:3]}")
            self.enc = self.enc.to(dev).eval().half()
        elif kind == "hf_vjepa2":
            from transformers import AutoModel
            self.enc = AutoModel.from_pretrained(str(pkg / entry["encoder_file"]),
                                                 local_files_only=True).to(dev).eval().half()
        else:
            raise ValueError(f"unknown encoder_kind {kind!r}")
        self.mean = torch.tensor(IMNET_MEAN, device=dev).half()
        self.std = torch.tensor(IMNET_STD, device=dev).half()
        n = sum(p.numel() for p in self.enc.parameters()) / 1e6
        log(f"  probe:{self.tag}: {kind} {n:.0f}M params, {len(self.probes)} fold probes, "
            f"blend_w {self.blend_w}, ready in {__import__('time').time() - t0:.0f}s")

    # ---- embedding, identical to the offline extractors ------------------------------ #
    @torch.no_grad()
    def _embed_dinov2(self, C: np.ndarray, present: np.ndarray, batch: int = 48) -> np.ndarray:
        n, n_slot, n_sl = C.shape[:3]
        d = self.enc.embed_dim
        out = np.zeros((n, n_slot, d), np.float32)
        m, s = self.mean.view(1, 3, 1, 1), self.std.view(1, 3, 1, 1)
        for i in range(n):
            for sl in range(n_slot):
                if not present[i, sl]:
                    continue
                x = torch.from_numpy(np.ascontiguousarray(C[i, sl])).to(self.dev)
                x = x.half().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
                x = (x - m) / s
                toks = [self.enc.forward_features(x[b:b + batch]) for b in range(0, n_sl, batch)]
                out[i, sl] = torch.cat(toks, 0)[:, 0].float().mean(0).cpu().numpy()
        return out

    @torch.no_grad()
    def _embed_vjepa(self, C: np.ndarray, present: np.ndarray, batch: int = 8,
                     n_frames: int = 16, res: int = 256) -> np.ndarray:
        n, n_slot, n_sl = C.shape[:3]
        d = self.enc.config.hidden_size
        out = np.zeros((n, n_slot, d), np.float32)
        fidx = np.linspace(0, n_sl - 1, n_frames).round().astype(int)
        m, s = self.mean.view(1, 1, 3, 1, 1), self.std.view(1, 1, 3, 1, 1)
        jobs = [(i, sl) for i in range(n) for sl in range(n_slot) if present[i, sl]]
        for b0 in range(0, len(jobs), batch):
            sel = jobs[b0:b0 + batch]
            clips = np.stack([C[i, sl][fidx] for i, sl in sel])
            x = torch.from_numpy(clips).to(self.dev).half().div_(255)
            x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
            x = x.unsqueeze(2).expand(-1, -1, 3, -1, -1)
            x = (x - m) / s
            tok = self.enc.get_vision_features(pixel_values_videos=x).float()
            for j, (i, sl) in enumerate(sel):
                out[i, sl] = tok[j].mean(0).cpu().numpy()
        return out

    def embed(self, C: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        present = M > 0.5
        kind = self.entry["encoder_kind"]
        cls = self._embed_dinov2(C, present) if kind == "timm_dinov2" else self._embed_vjepa(C, present)
        return cls, present

    def run_chunk(self, C: np.ndarray, M: np.ndarray) -> np.ndarray:
        cls, present = self.embed(C, M)
        p = probe_predict(probe_features(cls, present), self.probes)
        if not np.isfinite(p).all():
            raise RuntimeError(f"probe:{self.tag}: non-finite probabilities")
        return p

    # ---- identity check, same idea as the member fingerprint -------------------------- #
    def fingerprint(self) -> dict:
        g = torch.Generator().manual_seed(4321)
        C = torch.randint(0, 255, (1, 6, 24, 336, 336), generator=g, dtype=torch.uint8).numpy()
        M = np.ones((1, 6), np.float32)
        p = self.run_chunk(C, M)[0]
        return {"sum": float(p.sum()), "vals": [float(v) for v in p[:6]]}

    def check_fingerprint(self, log=print) -> None:
        fp = self.entry.get("fingerprint")
        if not fp:
            log(f"  probe:{self.tag}: no fingerprint recorded, skipping"); return
        got = self.fingerprint()["sum"]
        if abs(got - float(fp["sum"])) > 1e-2:
            raise RuntimeError(f"probe:{self.tag}: fingerprint mismatch — recorded "
                               f"{fp['sum']:.4f}, got {got:.4f}")
        log(f"  probe:{self.tag}: fingerprint ok ({got:+.4f})")


def find_frozen_packages(base="/kaggle/input") -> dict:
    """-> {tag: (pkg_path, entry)} for every mounted frozen-probe package."""
    import os
    found = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("kind") == "frozen_probe":
            for e in man["probes"]:
                found[e["tag"]] = (Path(root), e)
    return found
