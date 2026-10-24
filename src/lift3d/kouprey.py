"""kouprey-whole: one multi-contrast canonical knee volume per study -> native 3D CNN. Spec: NEXT_STEPS_kouprey.md.

The representation is the point. Every slot-series' RAW pixels (the S2 slice cache, i.e. `read_slot`'s intensity
and crop) are resampled by DICOM geometry into ONE isotropic grid in the study's canonical frame (`lift.study_frame`:
patient-aligned axes, centre = mean crop centre, right knees mirrored). Channels = 6 slot intensities + 6 coverage
masks, so a voxel carries the sagittal, coronal and axial evidence for the same tissue at once. That voxelwise
cross-plane fusion, which no slice-bag model can do, is the hypothesis; `lift3d.net3d.TamarawNet` lifted FROZEN 2D
tokens at 4.5 mm, this lifts pixels at ~1 mm and trains the 3D encoder end to end.

Frame choice (deviation from the spec, recorded in NEXT_STEPS_kouprey.md): the header frame, not bone landmarks.
TotalSegmentator's tibia/fibula/patella task needs a licence key, a data-access question this project now declines;
header geometry registers the planes to <= 2 mm (measured 2026-09-12) and laterality is already read from headers.

Coordinates are computed on the GPU and reproduce `lift.token_coords` (with a 1-px cell) exactly, including the
uneven-slice interpolation of `SeriesGeometry.patient_to_index`; workers only read the memmap. Sampling first
average-pools the 336 px slices by `pool` so a ~1 mm grid does not alias 0.39 mm pixels; `grid_sample`'s
align_corners=False normalisation is resolution-independent, so the same normalised coordinates address either.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data3d import StudyEntry
from .lift import IMG, SLOT_NAMES, RigidJitter
from .net3d import N_SLOT, N_TARGET, ResBlock3d, _down

SLICES = Path(__file__).resolve().parents[2] / "cache" / "lift3d_slices_336"


def _geo_params(ss) -> dict:
    """Everything the GPU needs to map patient mm -> cached-pixel (s, y, x) for one slot-series."""
    g = ss.geom
    return {"p0": torch.from_numpy(g.positions[0].astype(np.float64)),
            "axes": torch.from_numpy(np.stack([g.row_dir, g.col_dir, g.normal]).astype(np.float64)),
            "dr": float(g.spacing_rc[0]), "dc": float(g.spacing_rc[1]),
            "k": torch.from_numpy(g.slice_k.astype(np.float64)), "gap": float(g.slice_gap),
            "r0": int(ss.r0), "c0": int(ss.c0), "h": int(ss.h), "w": int(ss.w),
            "mirror": bool(ss.side == "R" and ss.plane in ("Coronal", "Axial"))}


class StudyPixels(torch.utils.data.Dataset):
    """Per study: each kept slot-series' uint8 slices (S, 336, 336) + its geometry; frame + jitter draw.

    Same slot set and frame as the token arms (`lift.study_frame`). ``coord_partner[i] = j`` samples study i's
    pixels at study j's geometry (the geometry-shuffle probe), with the token arms' semantics.
    """

    def __init__(self, entries: list[StudyEntry], positions: np.ndarray, train: bool, seed: int = 2026,
                 jitter: RigidJitter | None = RigidJitter(), coord_partner: dict[int, int] | None = None,
                 slices_dir: Path = SLICES):
        self.entries, self.positions, self.train = entries, np.asarray(positions), train
        self.seed, self.jitter, self.coord_partner, self.slices_dir = seed, jitter, coord_partner, Path(slices_dir)
        self._px = None

    def _pixels(self) -> np.memmap:
        if self._px is None:
            shape = tuple(json.loads((self.slices_dir / "meta.json").read_text())["shape"])
            self._px = np.memmap(self.slices_dir / "slices.u8", dtype=np.uint8, mode="r", shape=shape)
        return self._px

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        i = int(self.positions[j])
        e = self.entries[i]
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([(wi.seed if wi is not None else self.seed) % (2**32), i])
        src = self.entries[self.coord_partner[i]] if self.coord_partner is not None else e
        jit = self.jitter.sample(rng) if (self.train and self.jitter is not None) else None
        px = self._pixels()
        slots, vols, geos = [], [], []
        for k, name in enumerate(SLOT_NAMES):
            ss = e.series.get(name)
            if ss is None:
                continue
            slots.append(k)
            vols.append(torch.from_numpy(np.array(px[ss.offset:ss.offset + ss.n_slices])))   # copy off the memmap
            geos.append(_geo_params(src.series.get(name, ss)))
        out = {"i": i, "slots": slots, "vols": vols, "geos": geos, "side": e.frame.side,
               "centre": torch.from_numpy(src.frame.centre.astype(np.float64)),
               "faxes": torch.from_numpy(src.frame.axes.astype(np.float64)), "jit": None}
        if jit is not None:
            rot, t, s = jit
            out["jit"] = (torch.from_numpy(rot), torch.from_numpy(np.asarray(t, float)), float(s))
        return out


def voxel_offsets_t(faxes: torch.Tensor, n: int, voxel_mm: float, jit=None) -> torch.Tensor:
    """GPU twin of `lift.voxel_centres` MINUS the frame centre -> (n, n, n, 3) mm, float32.

    Kept relative to the centre so float32 is exact to ~1e-5 mm (absolute patient coordinates reach several
    hundred mm, and consumer GPUs run float64 at a small fraction of float32 speed)."""
    a = (torch.arange(n, dtype=torch.float32, device=faxes.device) - (n - 1) / 2) * voxel_mm
    q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), dim=-1)
    if jit is not None:
        rot, t, s = jit
        q = s * (q @ rot.to(q).T) + t.to(q)
    return q @ faxes.to(q)


def pixel_coords_t(geo: dict, Q: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """GPU twin of `lift.token_coords(ss, P, grid=IMG)` for P = centre + Q: -> (s, y, x) in cached-pixel units.

    Every per-series constant is re-expressed relative to ``centre`` in float64 on the CPU (tiny), then the
    per-voxel arithmetic runs in float32."""
    dev = Q.device
    ax64, c64 = geo["axes"], centre.double().cpu()
    ax = ax64.float().to(dev)
    d0 = (geo["p0"] - c64).float().to(dev)                 # p0 relative to centre
    k = (geo["k"] - c64 @ ax64[2]).float().to(dev)         # slice positions along n, relative to centre
    d = Q - d0
    col = d @ ax[0] / geo["dc"]
    row = d @ ax[1] / geo["dr"]
    kq = Q @ ax[2]
    S = k.numel()
    if S == 1:
        s = (kq - k[0]) / geo["gap"]
    else:
        idx = torch.searchsorted(k, kq.contiguous()).clamp(1, S - 1)
        k0, k1 = k[idx - 1], k[idx]
        s = (idx - 1).to(kq.dtype) + (kq - k0) / (k1 - k0).clamp_min(1e-6)
        s = torch.where(kq < k[0], (kq - k[0]) / geo["gap"], s)
        s = torch.where(kq > k[-1], (S - 1) + (kq - k[-1]) / geo["gap"], s)
    y = (row - geo["r0"] + 0.5) * IMG / geo["h"] - 0.5
    x = (col - geo["c0"] + 0.5) * IMG / geo["w"] - 0.5
    if geo["mirror"]:
        x = (IMG - 1) - x
    return torch.stack([s, y, x], dim=-1)


def lift_pixels(items: list[dict], dev: torch.device, n: int, voxel_mm: float, pool: int,
                int_aug: float = 0.0, generator: torch.Generator | None = None) -> torch.Tensor:
    """Items -> (B, 2*N_SLOT, n, n, n) float16: channels [0:6] intensity in [0, 1] (zero outside coverage),
    [6:12] coverage mask. Right knees flipped along U after sampling, exactly as `lift.lift`.

    ``int_aug`` > 0 (training only): per series, gamma in exp(±int_aug·ln 2) then contrast 1 ± int_aug/2 and
    bias ± int_aug/4, clamped to [0, 1] — series from different scanners differ in exactly these ways."""
    out = torch.zeros((len(items), 2 * N_SLOT, n, n, n), dtype=torch.float16, device=dev)
    for b, it in enumerate(items):
        Q = voxel_offsets_t(it["faxes"].to(dev), n, voxel_mm, it["jit"])
        for k, vol, geo in zip(it["slots"], it["vols"], it["geos"]):
            v = vol.to(dev, non_blocking=True).float().div_(255.0)                 # (S, 336, 336)
            if pool > 1:
                v = F.avg_pool2d(v[:, None], pool)[:, 0]
            if int_aug > 0:
                r = torch.rand(3, device=dev, generator=generator) * 2 - 1
                v = v.clamp_min(1e-6).pow(float(torch.exp(r[0] * int_aug * 0.6931)))
                v = (v * (1 + r[1] * int_aug / 2) + r[2] * int_aug / 4).clamp_(0, 1)
            t = pixel_coords_t(geo, Q, it["centre"])
            S = v.shape[0]
            g = torch.stack([(t[..., 2] + 0.5) / IMG * 2 - 1,
                             (t[..., 1] + 0.5) / IMG * 2 - 1,
                             (t[..., 0] + 0.5) / S * 2 - 1], dim=-1)
            m = (g.abs() <= 1).all(-1)
            val = F.grid_sample(v[None, None], g[None], mode="bilinear", padding_mode="border",
                                align_corners=False)[0, 0]
            out[b, k] = (val * m).half()
            out[b, N_SLOT + k] = m.half()
        if it["side"] == "R":
            out[b] = out[b].flip(1)
    return out


class KoupreyNet(nn.Module):
    """12-ch canonical volume -> pre-activation 3D ResNet (GroupNorm 8, GELU; the net3d blocks) -> GAP||GMP -> 12.

    n=128: stem stride 2 -> w @64³ (2 RB) -> 2w @32³ -> 4w @16³ -> 8w @8³, 2 ResBlocks per stage. The output
    layer is zero-initialised (net3d convention): init prob 0.5, init loss = its analytic value.
    """

    GROUPS = ("stem", "body", "head")

    def __init__(self, width: int = 32, blocks: int = 2):
        super().__init__()
        w = width
        self.stem = nn.Conv3d(2 * N_SLOT, w, 3, stride=2, padding=1)
        layers: list[nn.Module] = []
        chans = [w, 2 * w, 4 * w, 8 * w]
        for si, c in enumerate(chans):
            if si > 0:
                layers.append(_down(chans[si - 1], c))
            layers += [ResBlock3d(c) for _ in range(blocks)]
        layers += [nn.GroupNorm(8, chans[-1]), nn.GELU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * chans[-1], 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, N_TARGET))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        self.embed_dim = 2 * chans[-1]

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        f = self.body(self.stem(x))
        return torch.cat([f.mean((2, 3, 4)), f.amax((2, 3, 4))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


# --------------------------------------------------------------------------------------------- #
# Triad init (NEXT_STEPS_kouprey.md §7.4 mitigation): MRI-pretrained 3D encoder, MIT, public checkpoint
# https://github.com/wangshansong1/Triad — `Triad-PlainConvUNet-MAE.pth` (131k MRI volumes, MAE).

TRIAD_FEATURES = (32, 64, 128, 256, 320, 320)


class _TriadConv(nn.Module):
    """nnU-Net ConvDropoutNormReLU with dropout None: conv(bias) -> InstanceNorm(affine) -> LeakyReLU(0.01)."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=True)
        self.norm = nn.InstanceNorm3d(cout, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class _TriadStage(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.convs = nn.Sequential(_TriadConv(cin, cout, stride), _TriadConv(cout, cout, 1))

    def forward(self, x):
        return self.convs(x)


class TriadNet(nn.Module):
    """Triad PlainConvUNet encoder (6 stages, InstanceNorm, LeakyReLU) on the 12-ch canonical volume -> 12 logits.

    Module names mirror `dynamic_network_architectures`' PlainConvEncoder (`encoder.stages.{s}.0.convs.{c}.conv|norm`)
    so the released state dict loads key-for-key (its `all_modules.*` entries alias the same tensors and are skipped).
    The pretrained stem takes ONE channel; it is inflated to 12: each intensity channel gets the pretrained kernel / 6
    (at init the net sees the mean over contrasts), each coverage channel starts at zero. Readout: GAP||GMP of the last
    two stages -> MLP -> 12, zero-initialised output (init prob 0.5).
    """

    GROUPS = ("stem", "body", "head")

    def __init__(self, ckpt: Path | None = None):
        super().__init__()
        f = TRIAD_FEATURES
        stages = [_TriadStage(2 * N_SLOT if s == 0 else f[s - 1], f[s], 1 if s == 0 else 2) for s in range(len(f))]
        self.stem = nn.ModuleList([nn.ModuleList([stages[0]])])            # encoder.stages.0.0 -> stem.0.0
        self.body = nn.ModuleList([nn.ModuleList([st]) for st in stages[1:]])
        self.head = nn.Sequential(nn.Linear(2 * (f[-1] + f[-2]), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, N_TARGET))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.loaded = None
        if ckpt is not None:
            self.loaded = self.load_triad(ckpt)

    def load_triad(self, ckpt: Path) -> dict:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        own = self.state_dict()
        n_load = 0
        for k, v in sd.items():
            if ".all_modules." in k:
                continue
            parts = k.split(".")                    # encoder.stages.{s}.0.convs.{c}.{conv|norm}.{weight|bias}
            s = int(parts[2])
            tgt = ("stem.0.0." if s == 0 else f"body.{s - 1}.0.") + ".".join(parts[4:])
            if tgt not in own:
                raise KeyError(f"Triad key {k} -> {tgt} not in the model")
            if s == 0 and parts[5] == "0" and parts[6] == "conv" and parts[7] == "weight":
                w = torch.zeros_like(own[tgt])                                 # (32, 12, 3, 3, 3)
                w[:, :N_SLOT] = v.expand(-1, N_SLOT, -1, -1, -1) / N_SLOT
                v = w
            elif own[tgt].shape != v.shape:
                raise ValueError(f"shape mismatch {k} {tuple(v.shape)} vs {tgt} {tuple(own[tgt].shape)}")
            own[tgt] = v
            n_load += 1
        self.load_state_dict(own)
        n_enc = sum(1 for k in own if k.startswith(("stem.", "body.")))
        if n_load != n_enc:
            raise RuntimeError(f"Triad load covered {n_load} of {n_enc} encoder tensors")
        return {"tensors": n_load, "ckpt": str(ckpt)}

    embed_dim = 2 * (TRIAD_FEATURES[-1] + TRIAD_FEATURES[-2])

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem[0][0](x)
        feats = []
        for st in self.body:
            h = st[0](h)
            feats.append(h)
        f4, f5 = feats[-2], feats[-1]
        return torch.cat([f4.mean((2, 3, 4)), f4.amax((2, 3, 4)), f5.mean((2, 3, 4)), f5.amax((2, 3, 4))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x).float())


# --------------------------------------------------------------------------------------------- #
# Anatomical-crop routing (NEXT_STEPS_kouprey.md §2.1.4 / §2.2). ROI centres are the per-finding anatomical
# anchors in the SAME canonical frame (`dualstage.xview` builds its frame from `lift.study_frame`, left-knee
# convention, U medial<0). Measured: the trained anchored-query arms moved these by <= 1.2 mm from the
# anatomical init (models/bharal-cls*/fold0/anchors.json), and that arm gained +0.0157 with them.
# (centre U, V, W mm; box side mm) — every ROI is sampled at ROI_N³, so voxel = side / ROI_N.

ROI_N = 64
ROIS: dict[str, tuple[tuple[float, float, float], float]] = {
    "medial":   ((-22.0, 0.0, -2.5), 56.0),      # Medial Meniscus, Medial OA
    "lateral":  ((22.0, 0.0, -2.5), 56.0),       # Lateral Meniscus, Lateral OA
    "notch":    ((0.6, 7.7, -0.3), 48.0),        # ACL
    "mcl":      ((-42.0, 0.0, 0.0), 56.0),       # MCL
    "pf":       ((0.4, -38.0, 15.4), 56.0),      # PF OA
    "pouch":    ((0.0, -12.4, 12.5), 96.0),      # Effusion, Synovitis
    "fossa":    ((-12.5, 38.5, -7.8), 64.0),     # Baker's
    "whole":    ((0.0, 0.0, 0.0), 128.0),        # Contusion, Fracture; context for every head
}
ROI_NAMES = tuple(ROIS)
ROUTE = {"ACL": "notch", "MCL": "mcl", "Medial Meniscus": "medial", "Lateral Meniscus": "lateral",
         "Medial OA": "medial", "Lateral OA": "lateral", "PF OA": "pf", "Effusion": "pouch",
         "Synovitis": "pouch", "Baker's": "fossa", "Contusion": "whole", "Fracture": "whole"}


def lift_rois(items: list[dict], dev: torch.device, pool: int, int_aug: float = 0.0,
              generator: torch.Generator | None = None, roi_jit_mm: float = 0.0) -> torch.Tensor:
    """Items -> (B, R, 2*N_SLOT, ROI_N, ROI_N, ROI_N) float16, ROIs in ROI_NAMES order.

    Each ROI grid is centred at its anchor (left-knee convention). For a right knee the anchor's U is negated before
    sampling in the un-mirrored frame and the sampled block is flipped along U, which is exactly what `lift_pixels`
    does for the whole cube, so medial stays medial. The study's rigid jitter (if any) is applied about the frame
    centre to every ROI alike; ``roi_jit_mm`` adds an independent per-ROI translation (robustness to anchor error)."""
    R = len(ROI_NAMES)
    out = torch.zeros((len(items), R, 2 * N_SLOT, ROI_N, ROI_N, ROI_N), dtype=torch.float16, device=dev)
    for b, it in enumerate(items):
        faxes = it["faxes"].to(dev).float()
        sgn = -1.0 if it["side"] == "R" else 1.0
        vols = []
        for vol in it["vols"]:
            v = vol.to(dev, non_blocking=True).float().div_(255.0)
            if pool > 1:
                v = F.avg_pool2d(v[:, None], pool)[:, 0]
            if int_aug > 0:
                r = torch.rand(3, device=dev, generator=generator) * 2 - 1
                v = v.clamp_min(1e-6).pow(float(torch.exp(r[0] * int_aug * 0.6931)))
                v = (v * (1 + r[1] * int_aug / 2) + r[2] * int_aug / 4).clamp_(0, 1)
            vols.append(v)
        qs = []
        for name in ROI_NAMES:                                  # all ROI grids stacked -> one sample per series
            (cu, cv, cw), side_mm = ROIS[name]
            a = (torch.arange(ROI_N, dtype=torch.float32, device=dev) - (ROI_N - 1) / 2) * (side_mm / ROI_N)
            q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), dim=-1)
            q = q + torch.tensor([sgn * cu, cv, cw], device=dev)
            if roi_jit_mm > 0:
                q = q + (torch.rand(3, device=dev, generator=generator) * 2 - 1) * roi_jit_mm
            qs.append(q)
        q = torch.stack(qs)                                     # (R, n, n, n, 3)
        if it["jit"] is not None:
            rot, t, s = it["jit"]
            q = s * (q @ rot.to(q).T) + t.to(q)
        Q = q @ faxes
        for k, v, geo in zip(it["slots"], vols, it["geos"]):
            t3 = pixel_coords_t(geo, Q, it["centre"])
            S = v.shape[0]
            g = torch.stack([(t3[..., 2] + 0.5) / IMG * 2 - 1, (t3[..., 1] + 0.5) / IMG * 2 - 1,
                             (t3[..., 0] + 0.5) / S * 2 - 1], dim=-1)                       # (R, n, n, n, 3)
            m = (g.abs() <= 1).all(-1)
            val = F.grid_sample(v[None, None], g.reshape(1, R * ROI_N, ROI_N, ROI_N, 3), mode="bilinear",
                                padding_mode="border", align_corners=False)[0, 0].view(R, ROI_N, ROI_N, ROI_N)
            out[b, :, k] = (val * m).half()
            out[b, :, N_SLOT + k] = m.half()
        if it["side"] == "R":
            out[b] = out[b].flip(2)
    return out


class RoutedNet(nn.Module):
    """Shared 3D encoder over every ROI crop; finding f reads [embed(ROI_f) || embed(whole) || roi_emb(ROI_f)].

    ``base`` is a KoupreyNet or TriadNet; only its encoder (`embed`) is used. Per-finding linear heads over the
    concatenation (12 independent rows of one weight matrix), zero-initialised -> init prob 0.5."""

    GROUPS = ("stem", "body", "head")

    def __init__(self, base: nn.Module):
        super().__init__()
        from rsna_baseline.config import TARGETS
        self.stem, self.body = base.stem, base.body
        self._embed = base.embed
        d = base.embed_dim
        self.roi_idx = torch.tensor([ROI_NAMES.index(ROUTE[t]) for t in TARGETS])
        self.head = nn.ModuleDict({
            "roi_emb": nn.Embedding(len(ROI_NAMES), 64),
            "mlp": nn.Sequential(nn.Linear(2 * d + 64, 256), nn.GELU(), nn.Dropout(0.2)),
            "out": nn.Linear(256, 1)})
        self.head["out"].weight.data.zero_()
        self.head["out"].bias.data.zero_()
        self.head.register_parameter("finding_bias", nn.Parameter(torch.zeros(N_TARGET)))   # head lr group

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x (B, R, C, n, n, n)
        B, R = x.shape[:2]
        e = self._embed(x.flatten(0, 1)).view(B, R, -1).float()   # (B, R, d)
        ri = self.roi_idx.to(x.device)
        own = e[:, ri]                                            # (B, 12, d)
        whole = e[:, ROI_NAMES.index("whole")].unsqueeze(1).expand_as(own)
        h = torch.cat([own, whole, self.head["roi_emb"](ri).expand(B, -1, -1)], dim=-1)
        return self.head["out"](self.head["mlp"](h)).squeeze(-1) + self.head.finding_bias


# --------------------------------------------------------------------------------------------- #
# Token-routed variant (user decision 2026-10-03): the anatomical ROI crops are filled with FROZEN DINOv2-B patch
# tokens (PCA-128, `cache/lift3d_tokens_dinob_pca128`, the markhor input) instead of raw pixels. It combines what
# measurably works here (pretrained 2D features: markhor 0.8417 fold 0; 3D registration: geometry shuffle −0.095)
# with the one mechanism kouprey adds (per-finding anatomical routing). Tokens are 14-px cells, ~5.4 mm in-plane,
# so the crops are sampled at TOK_ROI_N³ (3.5 mm voxels for a 56 mm ROI) rather than ROI_N³.

TOKENS = Path(__file__).resolve().parents[2] / "cache" / "lift3d_tokens_dinob_pca128"
TOK_ROI_N = 16


class StudyTokenCrops(StudyPixels):
    """StudyPixels with the token memmap as the source: vols[k] is (S, 24, 24, C) float16."""

    def __init__(self, *args, tokens_dir: Path = TOKENS, **kw):
        super().__init__(*args, **kw)
        self.tokens_dir = Path(tokens_dir)

    def _pixels(self) -> np.memmap:
        if self._px is None:
            shape = tuple(json.loads((self.tokens_dir / "meta.json").read_text())["shape"])
            self._px = np.memmap(self.tokens_dir / "tokens.f16", dtype=np.float16, mode="r", shape=shape)
        return self._px


def lift_token_rois(items: list[dict], dev: torch.device, n: int = TOK_ROI_N, token_drop: float = 0.0,
                    generator: torch.Generator | None = None, roi_jit_mm: float = 0.0,
                    roi_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Items -> (feat (B, R, 6, C, n, n, n) float16, mask (B, R, 6, n, n, n) bool), ROIs in ROI_NAMES order.

    Same ROI geometry, jitter and right-knee rule as `lift_rois`; the token map tiles the 336 px image, so the
    align_corners=False normalised coordinates of the pixel path address it directly."""
    R = len(ROI_NAMES)
    C = items[0]["vols"][0].shape[-1]
    feat = torch.zeros((len(items), R, N_SLOT, C, n, n, n), dtype=torch.float16, device=dev)
    mask = torch.zeros((len(items), R, N_SLOT, n, n, n), dtype=torch.bool, device=dev)
    for b, it in enumerate(items):
        faxes = it["faxes"].to(dev).float()
        sgn = -1.0 if it["side"] == "R" else 1.0
        qs = []
        for name in ROI_NAMES:
            (cu, cv, cw), side_mm = ROIS[name]
            side_mm = side_mm * (roi_scale if name != "whole" else 1.0)     # --roi-scale widens the anatomical boxes
            a = (torch.arange(n, dtype=torch.float32, device=dev) - (n - 1) / 2) * (side_mm / n)
            q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), dim=-1) + torch.tensor([sgn * cu, cv, cw], device=dev)
            if roi_jit_mm > 0:
                q = q + (torch.rand(3, device=dev, generator=generator) * 2 - 1) * roi_jit_mm
            qs.append(q)
        q = torch.stack(qs)
        if it["jit"] is not None:
            rot, t, s = it["jit"]
            q = s * (q @ rot.to(q).T) + t.to(q)
        Q = q @ faxes
        for k, tok, geo in zip(it["slots"], it["vols"], it["geos"]):
            v = tok.to(dev, non_blocking=True).float().permute(3, 0, 1, 2)          # (C, S, 24, 24)
            if token_drop > 0:
                v = v * (torch.rand(v.shape[1:], device=dev, generator=generator) >= token_drop)
            t3 = pixel_coords_t(geo, Q, it["centre"])
            S = v.shape[1]
            g = torch.stack([(t3[..., 2] + 0.5) / IMG * 2 - 1, (t3[..., 1] + 0.5) / IMG * 2 - 1,
                             (t3[..., 0] + 0.5) / S * 2 - 1], dim=-1)
            m = (g.abs() <= 1).all(-1)
            val = F.grid_sample(v[None], g.reshape(1, R * n, n, n, 3), mode="bilinear", padding_mode="border",
                                align_corners=False)[0].view(C, R, n, n, n).permute(1, 0, 2, 3, 4)
            feat[b, :, k] = (val * m[:, None]).half()
            mask[b, :, k] = m
        if it["side"] == "R":
            feat[b], mask[b] = feat[b].flip(3), mask[b].flip(2)
    return feat, mask


HEAD_MODES = ("roi", "finding", "compartment")
# compartment head (Spirit-Bomb, RSNA-2024 lumbar 13th place: one model per level-SIDE): the medial and lateral
# tibiofemoral findings are ONE task each, read from the medial crop and from the lateral crop mirrored along U onto
# the medial orientation. Every other finding is its own task.
TASKS = ("ACL", "MCL", "Meniscus", "TF OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture")
TASK_OF = {"Medial Meniscus": "Meniscus", "Lateral Meniscus": "Meniscus", "Medial OA": "TF OA", "Lateral OA": "TF OA"}
ANYWHERE = ("Contusion", "Fracture")        # --anywhere-max: max over every ROI (Spirit-Bomb's max over both sides)


class TokenRoutedNet(nn.Module):
    """Per-slot Linear(C->32)+slot embedding (markhor's adapter) -> concat 6x32 + 6 masks + coverage = 199 ch per ROI
    voxel -> Conv1³ 64 -> 2 RB @16³ -> 96 @8³ (2 RB) -> 128 @4³ (2 RB) -> GAP||GMP (256) = ROI embedding; then the
    RoutedNet per-finding heads [embed(ROI_f) || embed(whole) || roi_emb(ROI_f)], zero-initialised output.

    ``head_mode``:
      "roi"          the original head (state dict unchanged). Findings that share an ROI get the SAME input, so
                     their logits differ only by ``finding_bias``: identical rankings, measured on mangabey fold 0
                     (Spearman 1.0000 for Medial Meniscus/Medial OA, Lateral Meniscus/Lateral OA, Effusion/Synovitis,
                     Contusion/Fracture).
      "finding"      adds a per-finding embedding to the head input, so those findings can rank differently.
      "compartment"  "finding" with weight sharing across sides: the lateral crop is mirrored along U (medial
                     orientation), lateral findings use the medial ROI embedding and the medial finding's task
                     embedding, plus a 2-entry side embedding (zero-init) so the sides can still separate.
                     ``finding_bias`` stays per finding (side prevalences differ).
    ``anywhere_max`` (finding/compartment only): Contusion and Fracture take the max logit over every ROI."""

    GROUPS = ("stem", "body", "head")

    def __init__(self, c_tok: int = 128, head_mode: str = "roi", anywhere_max: bool = False):
        super().__init__()
        from rsna_baseline.config import TARGETS

        from .net3d import C_ADAPT, SlotAdapter
        if head_mode not in HEAD_MODES:
            raise ValueError(f"head_mode {head_mode!r} not in {HEAD_MODES}")
        if anywhere_max and head_mode == "roi":
            raise ValueError("anywhere_max needs head_mode finding or compartment (roi has no per-finding input)")
        self.head_mode, self.anywhere_max = head_mode, bool(anywhere_max)
        self.stem = nn.ModuleDict({"adapter": SlotAdapter(c_tok),
                                   "conv_in": nn.Conv3d(N_SLOT * C_ADAPT + N_SLOT + 1, 64, 1)})
        self.body = nn.Sequential(ResBlock3d(64), ResBlock3d(64), _down(64, 96), ResBlock3d(96), ResBlock3d(96),
                                  _down(96, 128), ResBlock3d(128), ResBlock3d(128), nn.GroupNorm(8, 128), nn.GELU())
        self.embed_dim = 256
        self.roi_idx = torch.tensor([ROI_NAMES.index(ROUTE[t]) for t in TARGETS])
        self.lat = ROI_NAMES.index("lateral")
        d_in = 2 * self.embed_dim + 64
        head = {"roi_emb": nn.Embedding(len(ROI_NAMES), 64)}
        if head_mode == "finding":
            self.task_idx = torch.arange(N_TARGET)
            head["task_emb"] = nn.Embedding(N_TARGET, 64)
            d_in += 64
        elif head_mode == "compartment":
            self.task_idx = torch.tensor([TASKS.index(TASK_OF.get(t, t)) for t in TARGETS])
            # lateral findings read the medial ROI embedding: the mirrored lateral crop IS a medial-oriented crop
            self.roi_emb_idx = torch.tensor([ROI_NAMES.index("medial") if ROUTE[t] == "lateral" else ROI_NAMES.index(ROUTE[t])
                                             for t in TARGETS])
            self.side_idx = torch.tensor([1 if ROUTE[t] == "lateral" else 0 for t in TARGETS])
            head["task_emb"] = nn.Embedding(len(TASKS), 64)
            head["side_emb"] = nn.Embedding(2, 16)
            nn.init.zeros_(head["side_emb"].weight)
            d_in += 64 + 16
        self.anywhere = torch.tensor([TARGETS.index(t) for t in ANYWHERE])
        head["mlp"] = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.2))
        head["out"] = nn.Linear(256, 1)
        self.head = nn.ModuleDict(head)
        self.head["out"].weight.data.zero_()
        self.head["out"].bias.data.zero_()
        self.head.register_parameter("finding_bias", nn.Parameter(torch.zeros(N_TARGET)))

    def _logits(self, e: torch.Tensor, roi: torch.Tensor, emb_roi: torch.Tensor, task: torch.Tensor | None,
                side: torch.Tensor | None) -> torch.Tensor:
        """e (B, R, d); roi / emb_roi / task / side (F,) index tensors -> (B, F) logits without finding_bias."""
        B = e.shape[0]
        own = e[:, roi]
        whole = e[:, ROI_NAMES.index("whole")].unsqueeze(1).expand_as(own)
        parts = [own, whole, self.head["roi_emb"](emb_roi).expand(B, -1, -1)]
        if task is not None:
            parts.append(self.head["task_emb"](task).expand(B, -1, -1))
        if side is not None:
            parts.append(self.head["side_emb"](side).expand(B, -1, -1))
        return self.head["out"](self.head["mlp"](torch.cat(parts, dim=-1))).squeeze(-1)

    def forward(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, R = feat.shape[:2]
        if self.head_mode == "compartment":            # lateral crop -> medial orientation (U is the first grid axis)
            feat = torch.cat([feat[:, :self.lat], feat[:, self.lat:self.lat + 1].flip(4), feat[:, self.lat + 1:]], 1)
            mask = torch.cat([mask[:, :self.lat], mask[:, self.lat:self.lat + 1].flip(3), mask[:, self.lat + 1:]], 1)
        ad = self.stem["adapter"]
        chans = []
        for k in range(N_SLOT):
            x = feat[:, :, k].flatten(0, 1).permute(0, 2, 3, 4, 1)                  # (B*R, n, n, n, C)
            mk = mask[:, :, k].flatten(0, 1)
            chans.append((ad(x.float(), k) * mk[..., None]).permute(0, 4, 1, 2, 3))   # (B*R, 32, n, n, n)
        m = mask.flatten(0, 1).float()                                               # (B*R, 6, n, n, n)
        x = torch.cat(chans + [m, m.mean(1, keepdim=True)], dim=1)
        f = self.body(self.stem["conv_in"](x))
        e = torch.cat([f.mean((2, 3, 4)), f.amax((2, 3, 4))], dim=1).view(B, R, -1).float()
        dv = feat.device
        ri = self.roi_idx.to(dv)
        if self.head_mode == "roi":
            own = e[:, ri]
            whole = e[:, ROI_NAMES.index("whole")].unsqueeze(1).expand_as(own)
            h = torch.cat([own, whole, self.head["roi_emb"](ri).expand(B, -1, -1)], dim=-1)
            return self.head["out"](self.head["mlp"](h)).squeeze(-1) + self.head.finding_bias
        task = self.task_idx.to(dv)
        if self.head_mode == "finding":
            emb_roi, side = ri, None
        else:
            emb_roi, side = self.roi_emb_idx.to(dv), self.side_idx.to(dv)
        z = self._logits(e, ri, emb_roi, task, side)
        if self.anywhere_max:
            aw = self.anywhere.to(dv)
            rr = torch.arange(R, device=dv)                                  # every ROI, own embedding, no side
            za = torch.stack([self._logits(e, rr, rr, task[i].expand(R), None if side is None else
                                           torch.zeros(R, dtype=torch.long, device=dv)).amax(1) for i in aw.tolist()], 1)
            z = z.index_copy(1, aw, za)
        return z + self.head.finding_bias


SLICETOK = Path(__file__).resolve().parents[2] / "cache" / "kouprey_slicetok_dinob_pca128"


class StudySliceTokens(torch.utils.data.Dataset):
    """Precomputed voxel-slice DINOv2 tokens (`scripts/kouprey_slice_tokens.py`): per study (R, 6, n, n, n, C) + mask.

    Fixed geometry by construction, so no rigid jitter; `coord_partner` (the geometry-shuffle probe) is refused."""

    def __init__(self, entries: list[StudyEntry], positions: np.ndarray, train: bool, cache: Path = SLICETOK,
                 coord_partner: dict[int, int] | None = None, **_):
        if coord_partner is not None:
            raise ValueError("geometry-shuffle probe is undefined on a fixed-geometry token cache")
        self.entries, self.positions, self.train, self.cache = entries, np.asarray(positions), train, Path(cache)
        self._t = self._m = None

    def _open(self):
        if self._t is None:
            meta = json.loads((self.cache / "meta.json").read_text())
            self._t = np.memmap(self.cache / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(meta["shape"]))
            self._m = np.memmap(self.cache / "mask.u8", dtype=np.uint8, mode="r", shape=tuple(meta["mask_shape"]))

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        self._open()
        i = int(self.positions[j])
        return {"i": i, "tok": torch.from_numpy(np.array(self._t[i])), "mask": torch.from_numpy(np.array(self._m[i]))}


def slicetok_batch(items: list[dict], dev: torch.device, token_drop: float = 0.0,
                   generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (feat (B, R, 6, C, n, n, n) float16, mask (B, R, 6, n, n, n) bool), the `TokenRoutedNet` input."""
    feat = torch.stack([it["tok"] for it in items]).to(dev, non_blocking=True).permute(0, 1, 2, 6, 3, 4, 5)
    mask = torch.stack([it["mask"] for it in items]).to(dev, non_blocking=True).bool()
    if token_drop > 0:
        mask = mask & (torch.rand(mask.shape, device=dev, generator=generator) >= token_drop)
    return (feat * mask[:, :, :, None]).half(), mask


class StudySliceTokensRaw(torch.utils.data.Dataset):
    """No-PCA voxel-slice tokens (`scripts/kouprey_slice_tokens_raw.py`): int8 rows of the study's present slots.

    Workers ship int8 + scale + mask + perm; dequantisation, slice-axis interpolation to 16 and the permutation to
    (U, V, W) happen on the GPU in `rawtok_batch` (a 768-d float study is ~100 MB, its int8 rows ~57 MB)."""

    def __init__(self, entries: list[StudyEntry], positions: np.ndarray, train: bool, cache: Path,
                 coord_partner: dict[int, int] | None = None, **_):
        if coord_partner is not None:
            raise ValueError("geometry-shuffle probe is undefined on a fixed-geometry token cache")
        self.positions, self.train, self.cache = np.asarray(positions), train, Path(cache)
        self.index = np.load(self.cache / "index.npy")
        self.meta = json.loads((self.cache / "meta.json").read_text())
        self._mm = None

    def _open(self):
        if self._mm is None:
            shp = tuple(self.meta["tokens_shape"])
            self._mm = (np.memmap(self.cache / "tokens.i8", dtype=np.int8, mode="r", shape=shp),
                        np.memmap(self.cache / "scale.f16", dtype=np.float16, mode="r", shape=shp[:-1]),
                        np.memmap(self.cache / "mask.u8", dtype=np.uint8, mode="r", shape=shp[:-1]),
                        np.load(self.cache / "perm.npy"))

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        self._open()
        tok, sc, mk, perm = self._mm
        i = int(self.positions[j])
        rows = [(k, int(r)) for k, r in enumerate(self.index[i]) if r >= 0]
        return {"i": i, "slots": [k for k, _ in rows],
                "tok": [torch.from_numpy(np.array(tok[r])) for _, r in rows],
                "scale": [torch.from_numpy(np.array(sc[r])) for _, r in rows],
                "mask": [torch.from_numpy(np.array(mk[r])) for _, r in rows],
                "perm": [tuple(int(x) for x in perm[r]) for _, r in rows]}


def rawtok_batch(items: list[dict], dev: torch.device, n: int = TOK_ROI_N, token_drop: float = 0.0,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (feat (B, R, 6, 768, n, n, n) float16, mask (B, R, 6, n, n, n) bool) for `TokenRoutedNet`."""
    R = len(ROI_NAMES)
    C = items[0]["tok"][0].shape[-1]
    feat = torch.zeros((len(items), R, N_SLOT, C, n, n, n), dtype=torch.float16, device=dev)
    mask = torch.zeros((len(items), R, N_SLOT, n, n, n), dtype=torch.bool, device=dev)
    for b, it in enumerate(items):
        for k, q, sc, mk, perm in zip(it["slots"], it["tok"], it["scale"], it["mask"], it["perm"]):
            x = q.to(dev, non_blocking=True).half() * sc.to(dev, non_blocking=True)[..., None]   # (R, NS, 16, 16, C)
            m = mk.to(dev, non_blocking=True).half()                                             # (R, NS, 16, 16)
            x = x.permute(0, 4, 1, 2, 3)                                                         # (R, C, NS, 16, 16)
            if x.shape[2] != n:                                                                  # slice axis -> n
                x = F.interpolate(x.float(), size=(n, n, n), mode="trilinear", align_corners=False).half()
                m = F.interpolate(m[:, None].float(), size=(n, n, n), mode="trilinear", align_corners=False)[:, 0]
            m = m > 0.5
            if token_drop > 0:
                m = m & (torch.rand(m.shape, device=dev, generator=generator) >= token_drop)
            pu = [p + 1 for p in perm]                                                           # (slice,row,col) -> U,V,W
            feat[b, :, k] = (x * m[:, None]).permute(0, 1, pu[0] + 1, pu[1] + 1, pu[2] + 1)
            mask[b, :, k] = m.permute(0, *pu)
    return feat, mask


class StudyTokenFusion(torch.utils.data.Dataset):
    """Both token sources per study: original-slice tokens sampled into the ROIs (`StudyTokenCrops`, geometry kept
    for `lift_token_rois`) + the voxel-slice cache (`StudySliceTokens`). The voxel-slice cache has FIXED geometry, so
    the fusion arm must run without rigid / ROI jitter or the two grids would disagree; the dataset refuses jitter."""

    def __init__(self, entries: list[StudyEntry], positions: np.ndarray, train: bool, seed: int = 2026,
                 jitter=None, coord_partner: dict[int, int] | None = None, **_):
        if jitter is not None:
            raise ValueError("token fusion needs --jitter 0: the voxel-slice cache cannot be jittered")
        self.a = StudyTokenCrops(entries, positions, train=train, seed=seed, jitter=None, coord_partner=coord_partner)
        self.b = StudySliceTokens(entries, positions, train=train)

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, j: int) -> dict:
        it = self.a[j]
        st = self.b[j]
        it["stok"], it["smask"] = st["tok"], st["mask"]
        return it


def fusion_batch(items: list[dict], dev: torch.device, token_drop: float = 0.0,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (feat (B, R, 6, 128+128, n, n, n), mask = either source present) — channels [original-slice | voxel-slice]."""
    f1, m1 = lift_token_rois(items, dev, token_drop=token_drop, generator=generator, roi_jit_mm=0.0)
    f2, m2 = slicetok_batch([{"tok": it["stok"], "mask": it["smask"]} for it in items], dev, token_drop=token_drop,
                            generator=generator)
    return torch.cat([f1, f2], dim=3), m1 | m2
