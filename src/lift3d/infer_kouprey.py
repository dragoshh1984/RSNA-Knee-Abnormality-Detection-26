"""Test-time pipeline for kouprey token-routed arms (`--arm kouprey --route --features tokens`, e.g. `mangabey`).

Everything up to the token array is markhor's deploy path, inherited unchanged from `infer3d.Lift3DSystem`: slots and
side by the baseline rules, pixels bit-identical to the S2 slice cache, frozen DINOv2-B @336 fp16 tokens of the
(k-1,k,k+1) triplet -> PCA-128, frames by `lift.study_frame`. Only the last step differs: instead of markhor's 32³ lift
+ TamarawNet, each study's tokens are sampled into the 8 anatomical ROI crops (`kouprey.lift_token_rois`, the
trainer's eval call, no jitter) and read by `kouprey.TokenRoutedNet`. Same dataset class as training
(`kouprey.StudyTokenCrops`) with the in-memory token array in place of the cache memmap, so train and deploy share code.

Members are averaged as `infer3d` does: per-member pct rank over the whole test set, then mean.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from rsna_baseline import config as bconfig
from rsna_baseline.config import SLOTS

from . import data3d as D
from . import infer3d as I
from . import kouprey as K
from . import manifest as MF
from . import slice_cache as SC

FAMILY = "kouprey-tokens"


def build_member(ckpt: Path, cfg: dict, dev) -> K.TokenRoutedNet:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    run_cfg = ck.get("config", {})                     # the trainer stores vars(args) as strings in best.pt
    head_mode = cfg.get("route_head", run_cfg.get("route_head", "roi"))
    anywhere = cfg.get("anywhere_max", run_cfg.get("anywhere_max", "False"))
    anywhere = anywhere if isinstance(anywhere, bool) else anywhere == "True"
    net = K.TokenRoutedNet(c_tok=int(cfg["c_tok"]), head_mode=head_mode, anywhere_max=anywhere)
    net.load_state_dict(ck["net"], strict=True)
    return net.to(dev).eval()


@torch.no_grad()
def net_fingerprint(net: K.TokenRoutedNet, dev, c_tok: int) -> dict:
    """fp32 output on a fixed synthetic ROI batch (seeded); packaging and runtime must agree."""
    g = torch.Generator().manual_seed(1234)
    n, R = K.TOK_ROI_N, len(K.ROI_NAMES)
    feat = torch.randn((1, R, K.N_SLOT, c_tok, n, n, n), generator=g)
    mask = torch.rand((1, R, K.N_SLOT, n, n, n), generator=g) > 0.3
    out = net(feat.to(dev), mask.to(dev)).float().cpu().numpy()[0]
    return {"sum": float(out.sum()), "logits": [round(float(v), 6) for v in out]}


def kouprey_constants() -> dict:
    return {"roi_n": K.TOK_ROI_N, "roi_order": list(K.ROI_NAMES), "rois": {r: list(K.ROIS[r]) for r in K.ROI_NAMES},
            "route": dict(K.ROUTE), "max_slot_offset_mm": I.L.MAX_SLOT_OFFSET_MM,
            "slot_priority": list(I.L.SLOT_PRIORITY), "token_grid": I.L.TOKEN_GRID}


class KoupreySystem(I.Lift3DSystem):
    """markhor's decode + encoder, kouprey's ROI routing + TokenRoutedNet members."""

    def __init__(self, *args, **kw):
        if kw.get("tta", "none") != "none":
            raise ValueError("no kouprey TTA has been defined or verified")
        # lift_batch 16 = the trainer's eval batch: fp16 kernels are chosen per batch size, and at 16 the deploy path
        # reproduces preds_val to 4.7e-9 (verify_lift3d_package --family kouprey, 2026-10-04); at 4 it is 1.4e-5.
        kw.setdefault("lift_batch", 16)
        super().__init__(*args, **kw)

    @staticmethod
    def _check_config(man: dict) -> None:
        if man.get("family") != FAMILY:
            raise RuntimeError(f"package family {man.get('family')!r} is not {FAMILY!r}")
        px = man["pixels"]
        problems = []
        if float(bconfig.CROP_MM) != float(px["crop_mm"]) or list(bconfig.SLICE_BAND) != list(px["band"]):
            problems.append(f"crop/band {bconfig.CROP_MM}/{bconfig.SLICE_BAND} vs {px['crop_mm']}/{px['band']}")
        if dict(bconfig.RULES) != dict(px["rules"]):
            problems.append(f"rules {bconfig.RULES} vs {px['rules']}")
        if [s[0] for s in SLOTS] != list(px["slots"]):
            problems.append(f"slots {[s[0] for s in SLOTS]} vs {px['slots']}")
        if MF.CACHE_SLICES != int(px["cache_slices"]) or SC.IMG != int(px["img"]):
            problems.append(f"band slices/img {MF.CACHE_SLICES}/{SC.IMG} vs {px['cache_slices']}/{px['img']}")
        here = json.loads(json.dumps(kouprey_constants()))          # tuples -> lists, as the manifest stores them
        for k, v in here.items():
            if man["kouprey"].get(k) != v:
                problems.append(f"kouprey {k}: code {v} vs package {man['kouprey'].get(k)}")
        if problems:
            raise RuntimeError("kouprey package does not match this code: " + "; ".join(problems))

    @staticmethod
    def _build_member(ckpt: Path, cfg: dict, dev):
        return build_member(ckpt, cfg, dev)

    @staticmethod
    def _net_fingerprint(net, dev, cfg: dict) -> dict:
        return net_fingerprint(net, dev, int(cfg["c_tok"]))

    def encode(self, man, entries, pix):
        """Tokens with matmul TF32 ON, as `scripts/lift3d_dump_tokens.py` built the cache (bit-identical on Ampere+).
        No effect on a T4 (Turing has no TF32)."""
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return super().encode(man, entries, pix)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    @torch.no_grad()
    def predict_entries(self, entries: list[D.StudyEntry], tok: np.ndarray) -> dict[str, np.ndarray]:
        """Lift + nets with matmul TF32 OFF, PyTorch's default and what the trainer's eval ran: with it, cached tokens
        through this path reproduce the trainer's preds_val to 5e-9 (measured 2026-10-04, mangabey fold 0)."""
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self._predict_entries(entries, tok)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _predict_entries(self, entries: list[D.StudyEntry], tok: np.ndarray) -> dict[str, np.ndarray]:
        t0 = time.time()
        ds = K.StudyTokenCrops(entries, np.arange(len(entries)), train=False, jitter=None)
        ds._px = tok                                              # in-memory tokens, same offsets as the manifest
        out = {m["id"]: np.zeros((len(entries), K.N_TARGET), np.float32) for m, _ in self.members}
        for b0 in range(0, len(entries), self.lift_batch):
            sel = range(b0, min(b0 + self.lift_batch, len(entries)))
            items = [ds[j] for j in sel]
            present = torch.from_numpy(np.stack([entries[j].present for j in sel])).to(self.dev)
            feat, mask = K.lift_token_rois(items, self.dev)
            mask = mask & present[:, None, :, None, None, None]
            if not self.half_net:
                feat = feat.float()
            for m, net in self.members:
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.half_net):
                    z = net(feat, mask)
                p = torch.sigmoid(z.float()).cpu().numpy()
                bad = int((~np.isfinite(p)).sum())
                if bad:
                    self.log(f"  {m['id']}: {bad} non-finite probabilities -> 0.5 (as the trainer's eval)")
                    p = np.nan_to_num(p, nan=0.5)
                out[m["id"]][b0:b0 + len(sel)] = p
            del feat, mask
        self.timing["lift_net_s"] += time.time() - t0
        return out


def predict_system(dev, system: str, base="/kaggle/input", log=I.log_default, **kw):
    """`infer3d.predict_system` with `KoupreySystem`: -> (study ids with a prediction, member-rank matrix)."""
    sysm = KoupreySystem(dev, system, base=base, log=log, **kw)
    try:
        slot_map, lat_map, _ = I.test_slots()
        studies = sorted(slot_map)
        log(f"test: {len(studies)} studies with at least one slot")
        sysm.run_studies(studies, slot_map, lat_map, tag=system)
        done = [s for s in studies if s in sysm.probs[sysm.members[0][0]["id"]]]
        log(f"{system}: blended {len(sysm.members)} member(s) over {len(done)}/{len(studies)} studies; "
            f"timing {json.dumps({k: round(v, 3) for k, v in sysm.timing_summary().items()})}")
        return done, sysm.rank_matrix(done)
    finally:
        sysm.close()
