"""Crop-cache reader, triplet sampling and on-device augmentation for the Spirit arms (`huia`, ...).

Cache layout (`cache/spirit_crops_v1/`, built by `scripts/build_spirit_crops.py`; format fixed by
NEXT_STEPS_spirit_faithful.md Stage B):

    crops.dat       uint8 memmap [N, C, J, S, R, R]   C compartments x J series x S slices of R x R px
    mask.npy        bool [N, C, J, S]                   slice present
    centre_mm.npy   float32 [N, C, J, S, 3]            slice-crop centre, knee-frame mm (left-canonical)
    inplane.npy     float32 [N, C, J, 3, 3]            rows = u, v, normal axes in the knee frame
    valid_frac.npy  float16 [N, C, J, S]               fraction of the crop inside the acquired FOV
    done.npy        bool [N]                            study processed
    uids.txt        study order (= cache/dualstage_24sl_336px order)
    meta.json       compartments, per-compartment series slot names (J order), S, R, crop_mm, mirrored

PIXEL GEOMETRY (the convention of `spirit.crops`, which writes the cache): `inplane[c, j]` rows are the knee-frame
unit vectors of (increasing column, increasing row, increasing stored slice index), and pixel (row i, col j) of slice s
sits at  centre_mm[s] + (j - (R-1)/2) * px * inplane[0] + (i - (R-1)/2) * px * inplane[1],  px = crop_mm / R.
Positions are PHYSICAL knee-frame mm (LAT_TF pixels are mirrored, its geometry is not), so the XYZ tokens of a
lateral crop still say "lateral". meta.json's descriptive "pixel_axes" string is recorded, not parsed.

Memmaps are opened LAZILY inside the worker (memory `memmap-pickle-oom`): a Dataset holding an open np.memmap
pickles the whole array into every DataLoader worker.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PLANE_ID = {"SAG": 0, "COR": 1, "AX": 2}
CONTRAST_ID = {"FLUID_FS": 0, "T1": 1, "FLUID_NOFS": 2}     # 3 = "no contrast adapter" row in FactorLoRALinear


def slot_tag(name: str) -> tuple[int, int]:
    """'COR_FLUID_FS' -> (plane, contrast), the same mapping indri's grouped series adapters use."""
    plane, rest = name.split("_", 1)
    if plane not in PLANE_ID or rest not in CONTRAST_ID:
        raise ValueError(f"series slot name {name!r} is not <SAG|COR|AX>_<FLUID_FS|T1|FLUID_NOFS>")
    return PLANE_ID[plane], CONTRAST_ID[rest]


def _first(d: dict, *keys, required: bool = True):
    for k in keys:
        if k in d:
            return d[k]
    if required:
        raise KeyError(f"meta.json has none of {keys}; keys present: {sorted(d)}")
    return None


@dataclass
class CropMeta:
    compartments: list[str]
    series: list[list[str]]          # per compartment, J-ordered slot names ('' = no series at that j)
    J: int
    S: int
    R: int
    crop_mm: float
    mirrored: list[str]
    pixel_axes: str = ""

    @property
    def C(self) -> int:
        return len(self.compartments)

    @property
    def P(self) -> int:
        """Number of (compartment, series) stack slots, flattened c-major: p = c * J + j."""
        return self.C * self.J

    def slot_comp(self) -> np.ndarray:
        return np.repeat(np.arange(self.C), self.J)

    def slot_tags(self) -> np.ndarray:
        """(P, 2) long (plane, contrast); (0, 3) for an unused slot (never present, so never encoded)."""
        out = np.zeros((self.P, 2), np.int64)
        out[:, 1] = 3
        for c, names in enumerate(self.series):
            for j, nm in enumerate(names):
                if nm:
                    out[c * self.J + j] = slot_tag(nm)
        return out

    def slot_used(self) -> np.ndarray:
        used = np.zeros(self.P, bool)
        for c, names in enumerate(self.series):
            for j, nm in enumerate(names):
                used[c * self.J + j] = bool(nm)
        return used

    def to_dict(self) -> dict:
        return {"compartments": list(self.compartments), "series": [list(s) for s in self.series], "J": self.J,
                "S": self.S, "R": self.R, "crop_mm": float(self.crop_mm), "mirrored": list(self.mirrored),
                "pixel_axes": self.pixel_axes}

    @classmethod
    def from_dict(cls, d: dict) -> "CropMeta":
        return cls(**d)

    @classmethod
    def load(cls, cache: Path) -> "CropMeta":
        m = json.loads((Path(cache) / "meta.json").read_text())
        comps = list(_first(m, "compartments"))
        ser = _first(m, "series", "series_per_compartment", "compartment_series", "slots")
        if isinstance(ser, dict):
            ser = [list(ser[c]) for c in comps]
        ser = [[(s or "") for s in row] for row in ser]
        J = int(_first(m, "J", "n_series", required=False) or max(len(r) for r in ser))
        ser = [r + [""] * (J - len(r)) for r in ser]
        mir = _first(m, "mirrored", "mirrored_compartments", "mirror", required=False) or []
        if isinstance(mir, dict):
            mir = [k for k, v in mir.items() if v]
        pa = str(m.get("pixel_axes", ""))
        return cls(compartments=comps, series=ser, J=J, S=int(_first(m, "S", "n_slices")),
                   R=int(_first(m, "R", "res", "crop_px")), crop_mm=float(_first(m, "crop_mm")),
                   mirrored=list(mir), pixel_axes=pa)


def read_uids(cache: Path) -> list[str]:
    return [u.strip() for u in (Path(cache) / "uids.txt").read_text().splitlines() if u.strip()]


class CropArrays:
    """Lazily opened views of the cache arrays (open per process / worker, never pickled open)."""

    def __init__(self, cache: Path, meta: CropMeta, n: int) -> None:
        self.cache, self.meta, self.n = Path(cache), meta, int(n)
        self._open = False

    def __getstate__(self):
        st = dict(self.__dict__)
        for k in ("crops", "mask", "centre_mm", "inplane", "valid_frac"):
            st.pop(k, None)
        st["_open"] = False
        return st

    def open(self) -> "CropArrays":
        if not self._open:
            m = self.meta
            self.crops = np.memmap(self.cache / "crops.dat", dtype=np.uint8, mode="r",
                                   shape=(self.n, m.C, m.J, m.S, m.R, m.R))
            self.mask = np.load(self.cache / "mask.npy", mmap_mode="r")
            self.centre_mm = np.load(self.cache / "centre_mm.npy", mmap_mode="r")
            self.inplane = np.load(self.cache / "inplane.npy", mmap_mode="r")
            self._open = True
        return self

    def study(self, i: int) -> dict:
        self.open()
        return {"crops": self.crops[i], "mask": self.mask[i], "centre_mm": self.centre_mm[i],
                "inplane": self.inplane[i]}


def triplet_positions(nv: int, k: int, jitter: bool, rng: np.random.Generator | None,
                      max_jit: float = 1.0) -> np.ndarray:
    """k triplet-centre positions in [0, nv) over a stack's valid slices (centres kept off the ends when nv >= 3)."""
    lo, hi = (1, nv - 2) if nv >= 3 else (0, nv - 1)
    if hi <= lo:
        return np.full(k, lo, np.int64)
    base = np.linspace(lo, hi, k)
    if jitter:
        base = base + rng.uniform(-max_jit, max_jit, k)
    return np.clip(np.round(base), lo, hi).astype(np.int64)


def sample_study(st: dict, meta: CropMeta, k: int, train: bool, rng: np.random.Generator | None,
                 max_jit: float = 1.0) -> dict:
    """One study's arrays -> model inputs at k triplets per present stack.

    ``st``: crops (C,J,S,R,R) uint8, mask (C,J,S) bool, centre_mm (C,J,S,3), inplane (C,J,3,3) - the cache row or
    the test-time builder's output. Deterministic when ``train`` is False (rng unused).
    -> imgs (P,k,3,R,R) uint8, present (P,) bool, centre (P,k,3) float32 (mm of each triplet's centre slice),
       inplane (P,3,3) float32.
    """
    C, J, R = meta.C, meta.J, meta.R
    P = C * J
    imgs = np.zeros((P, k, 3, R, R), np.uint8)
    present = np.zeros(P, bool)
    centre = np.zeros((P, k, 3), np.float32)
    inplane = np.zeros((P, 3, 3), np.float32)
    used = meta.slot_used()
    mask = np.asarray(st["mask"])
    for c in range(C):
        for j in range(J):
            p = c * J + j
            if not used[p]:
                continue
            valid = np.flatnonzero(mask[c, j])
            nv = len(valid)
            if nv == 0:
                continue
            pos = triplet_positions(nv, k, train, rng, max_jit)
            tri = np.clip(np.stack([pos - 1, pos, pos + 1], 1), 0, nv - 1)       # (k, 3) positions
            sl = valid[tri]                                                        # (k, 3) slice indices
            uniq, inv = np.unique(sl, return_inverse=True)
            stack = np.asarray(st["crops"][c, j, uniq])                            # read only the slices used
            imgs[p] = stack[inv.reshape(sl.shape)]
            centre[p] = np.asarray(st["centre_mm"][c, j])[valid[pos]]
            inplane[p] = np.asarray(st["inplane"][c, j])
            present[p] = True
    if not np.isfinite(centre).all() or not np.isfinite(inplane).all():
        raise ValueError("non-finite crop geometry in a present stack")
    return {"imgs": imgs, "present": present, "centre": centre, "inplane": inplane}


def collate(samples: list[dict]) -> dict:
    return {k: np.stack([s[k] for s in samples]) for k in samples[0]}


class WholeArrays:
    """`piopio` whole-knee context: the 2D slot cache (`cache/dualstage_24sl_336px`, [N, 6 slots, 24, 336, 336] uint8,
    130 mm FOV crop, band 0.2-0.8) plus per-(study, slot, cache slice) knee-frame geometry (`whole_geometry`).

    Pixels open lazily per worker (memmap-pickle-oom); M / ND / geometry are small and travel with the pickle.
    """

    def __init__(self, cache: Path, M: np.ndarray, ND: np.ndarray, centre: np.ndarray, axes: np.ndarray,
                 geo_ok: np.ndarray, slots: list[str], rows: np.ndarray | None = None) -> None:
        """M, ND, centre, axes, geo_ok are indexed by crop-cache row; ``rows`` maps a crop-cache row to its 2D-cache
        pixel row (None = identity, the case for spirit_crops_v1, whose order is the 2D cache's)."""
        self.cache = Path(cache)
        self.rows = None if rows is None else np.asarray(rows, np.int64)
        self.meta = json.loads((self.cache / "meta.json").read_text())
        self.shape = tuple(self.meta["shape"])
        self.M, self.ND = np.asarray(M), np.asarray(ND)
        self.centre, self.axes, self.geo_ok = centre, axes, geo_ok
        self.slots = list(slots)
        self._pix = None

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_pix"] = None
        return st

    def study(self, i: int) -> dict:
        if self._pix is None:
            self._pix = np.memmap(self.cache / "cache.dat", dtype=np.uint8, mode="r", shape=self.shape)
        r = i if self.rows is None else int(self.rows[i])
        return {"imgs": self._pix[r], "mask": self.M[i], "nd": self.ND[i], "centre_mm": self.centre[i],
                "axes": self.axes[i], "geo_ok": self.geo_ok[i]}


def whole_geometry(xgeo, rows, n_slot: int, k_cache: int, img: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Knee-frame geometry of the 2D cache images from an `dualstage.xview.XviewGeometry` (training: `from_manifest`;
    deploy: `xview_deploy.geometry_for_chunk`, the rule indri's tokens use).

    A normalised image point (x, y) in [-1, 1] (align_corners=False, x = column) of cache slice ci of slot s sits at
        centre[s, ci] + x * axes[s, 0] + y * axes[s, 1]                                  (knee-frame mm)
    i.e. the axes carry the half-extent of the cropped FOV (w*dc/2, h*dr/2) and the right-knee h-flip.
    -> centre (n, S, K, 3), axes (n, S, 2, 3), ok (n, S) for the cache rows ``rows``; ok False = no pose/frame
    (frame failure, mixed-position dropped slot): those tokens get no position term.
    """
    rows = list(rows)
    centre = np.zeros((len(rows), n_slot, k_cache, 3), np.float32)
    axes = np.zeros((len(rows), n_slot, 2, 3), np.float32)
    ok = np.zeros((len(rows), n_slot), bool)
    for n, i in enumerate(rows):
        frame = xgeo.frames[int(i)]
        if frame is None:
            continue
        for s in range(n_slot):
            pose = xgeo.poses.get((int(i), s))
            if pose is None:
                continue
            # x336 = (x+1)*img/2 - 0.5 (flip: img-1-x336 <=> x -> -x); col = (x336+0.5)*w/img - 0.5 + c0
            sx = -1.0 if pose.flip_x else 1.0
            off = (pose.w / 2 - 0.5 + pose.c0) * pose.dc * pose.row_dir + (pose.h / 2 - 0.5 + pose.r0) * pose.dr \
                * pose.col_dir
            d = pose.d_of_cache[:k_cache]
            centre[n, s] = frame.points(pose.pos[d] + off)
            axes[n, s, 0] = frame.dirs(sx * (pose.w / 2) * pose.dc * pose.row_dir)
            axes[n, s, 1] = frame.dirs((pose.h / 2) * pose.dr * pose.col_dir)
            ok[n, s] = True
    return centre, axes, ok


def sample_whole(st: dict, k: int, train: bool, rng: np.random.Generator | None, max_jit: float = 3.0) -> dict:
    """One study's 2D-cache row -> k triplets per present slot, the exact triplet rule of `dualstage.v2data`
    (centres over the slot's n_distinct cached slices, triplet = [lo, lo+3) with lo = clip(c-1, 0, nd-3)).

    ``st``: imgs (S, 24, H, W) uint8, mask (S,), nd (S,), centre_mm (S, 24, 3), axes (S, 2, 3), geo_ok (S,).
    -> w_imgs (S, k, 3, H, W) uint8, w_present (S,), w_centre (S, k, 3) (mm of each triplet's centre slice),
       w_axes (S, 2, 3), w_ok (S,).
    """
    from dualstage.v2data import triplet_centres
    S, H, W = st["imgs"].shape[0], st["imgs"].shape[-2], st["imgs"].shape[-1]
    imgs = np.zeros((S, k, 3, H, W), np.uint8)
    present = np.zeros(S, bool)
    centre = np.zeros((S, k, 3), np.float32)
    for s in range(S):
        nd = int(st["nd"][s])
        if not (float(st["mask"][s]) > 0.5 and nd > 0):
            continue
        cs = triplet_centres(nd, k, train, rng, max_jit)
        lo = np.maximum(0, np.minimum(cs - 1, nd - 3)) if nd >= 3 else np.zeros(k, np.int64)
        tri = np.clip(lo[:, None] + np.arange(3)[None], 0, nd - 1)
        uniq, inv = np.unique(tri, return_inverse=True)
        stack = np.asarray(st["imgs"][s, uniq])
        imgs[s] = stack[inv.reshape(tri.shape)]
        centre[s] = np.asarray(st["centre_mm"][s])[tri[:, 1]]
        present[s] = True
    return {"w_imgs": imgs, "w_present": present, "w_centre": centre,
            "w_axes": np.asarray(st["axes"], np.float32), "w_ok": np.asarray(st["geo_ok"], bool) & present}


class SpiritBatches(torch.utils.data.Dataset):
    """Item b = one whole batch (list of study indices), sampled with its own seeded generator.

    Seeding per (seed, epoch, batch) makes the slice jitter reproducible and independent of worker scheduling,
    so --resume replays the same draws. ``whole`` (piopio) adds the whole-knee triplets from their OWN generator
    stream ([seed, epoch, b, 1]), so the crop draws are those of the same batch without it.
    """

    def __init__(self, arrays: CropArrays, batches: list[np.ndarray], k: int, train: bool, seed: int,
                 epoch: int, max_jit: float = 1.0, whole: "WholeArrays | None" = None,
                 whole_jit: float = 3.0, whole_k: int | None = None, no_crops: bool = False) -> None:
        """``whole_k``: WHOLE triplets per slot (None = k, piopio). ``no_crops``: return empty crop inputs (present all
        False, k=1, no pixel reads) for the WHOLE-only control; the crop RNG stream is then unused."""
        self.arrays, self.batches, self.k, self.train = arrays, batches, int(k), bool(train)
        self.seed, self.epoch, self.max_jit = int(seed), int(epoch), float(max_jit)
        self.whole, self.whole_jit = whole, float(whole_jit)
        self.whole_k = self.k if whole_k is None else int(whole_k)
        self.no_crops = bool(no_crops)

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, b: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, b]) if self.train else None
        sel = self.batches[b]
        if isinstance(self.arrays, MultiCropArrays):        # multipart view (crop-size extensions); new path
            per = [sample_multi(self.arrays, int(i), self.k, self.train, rng, self.max_jit) for i in sel]
            out = {}
            for p in range(len(self.arrays.parts)):
                out.update({f"{k}__{p}": v for k, v in collate([s_[p] for s_ in per]).items()})
        elif self.no_crops:
            m = self.arrays.meta
            out = {"imgs": np.zeros((len(sel), m.P, 1, 3, m.R, m.R), np.uint8),
                   "present": np.zeros((len(sel), m.P), bool), "centre": np.zeros((len(sel), m.P, 1, 3), np.float32),
                   "inplane": np.zeros((len(sel), m.P, 3, 3), np.float32)}
        else:
            out = collate([sample_study(self.arrays.study(int(i)), self.arrays.meta, self.k, self.train, rng,
                                        self.max_jit) for i in sel])
        if self.whole is not None:
            rw = np.random.default_rng([self.seed, self.epoch, b, 1]) if self.train else None
            out.update(collate([sample_whole(self.whole.study(int(i)), self.whole_k, self.train, rw, self.whole_jit)
                                for i in sel]))
        out["sel"] = np.asarray(sel, np.int64)
        return out


def make_loader(arrays: CropArrays, batches: list[np.ndarray], k: int, train: bool, seed: int, epoch: int,
                workers: int, max_jit: float = 1.0, whole: "WholeArrays | None" = None, whole_jit: float = 3.0,
                whole_k: int | None = None, no_crops: bool = False):
    ds = SpiritBatches(arrays, batches, k, train, seed, epoch, max_jit, whole, whole_jit, whole_k, no_crops)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=int(workers),
                                       pin_memory=torch.cuda.is_available(),
                                       persistent_workers=False, prefetch_factor=(2 if workers > 0 else None))


def crop_augment(imgs: torch.Tensor, rot_deg: float, scale: float, shift: float, intensity: float,
                 generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The package's rigid jitter (rotation, zoom-in only, translation, intensity scale) per image, RETURNING theta.

    ``imgs`` (..., 3, R, R) uint8 on device. -> (augmented, same dtype; theta (M, 2, 3) float32), where theta maps
    OUTPUT normalised coords to INPUT normalised coords (F.affine_grid, align_corners=False). The model applies the
    same theta to each patch centre, so the XYZ tokens describe the tissue the patch actually shows.
    """
    lead = imgs.shape[:-3]
    x = imgs.reshape(-1, *imgs.shape[-3:]).float()
    n, dev = x.shape[0], x.device
    def u(): return torch.rand(n, device=dev, generator=generator)
    rot = (u() - 0.5) * 2 * (rot_deg * math.pi / 180)
    sc = 1.0 + u() * scale
    tx, ty = (u() - 0.5) * 2 * shift, (u() - 0.5) * 2 * shift
    cos, sin = torch.cos(rot) / sc, torch.sin(rot) / sc
    theta = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    gain = 1.0 + (torch.rand(n, 1, 1, 1, device=dev, generator=generator) - 0.5) * 2 * intensity
    x = (x * gain).clamp(0, 255)
    return x.reshape(*lead, *x.shape[-3:]).to(imgs.dtype), theta


# ================================================================================================ multipart views
# NEXT_STEPS_spirit_faithful.md "Crop-size extensions 2026-10-13": a view (built by scripts/build_spirit_parts.py) is
# a list of v1-layout parts, each with its own pixel shape (S, H, W), scale id and per-stack physical extent. A part
# may be a read-only reference to an existing cache (e.g. spirit_crops_v2jl) restricted by a `keep` filter.
# Everything here is new; CropMeta / CropArrays / sample_study / SpiritBatches' single-cache path are unchanged.

N_SCALES = 3        # 0 fine (<= ~0.33 mm/px), 1 context pyramid level, 2 whole-bone view


@dataclass
class PartMeta:
    name: str
    dir: str                  # absolute path of the part's directory
    meta: CropMeta            # compartments / series / J / S / crop_mm (nominal) / mirrored; R = H (unused)
    H: int
    W: int
    scale: int
    keep: list[bool]          # (P,) stacks this view reads
    has_extent: bool          # extent_mm.npy present (else every stack is crop_mm x crop_mm)

    @property
    def P(self) -> int:
        return self.meta.P

    def slot_used(self) -> np.ndarray:
        return self.meta.slot_used() & np.asarray(self.keep, bool)

    def to_dict(self) -> dict:
        return {"name": self.name, "dir": self.dir, "meta": self.meta.to_dict(), "H": self.H, "W": self.W,
                "scale": self.scale, "keep": [bool(x) for x in self.keep], "has_extent": self.has_extent}

    @classmethod
    def from_dict(cls, d: dict) -> "PartMeta":
        return cls(**{**d, "meta": CropMeta.from_dict(d["meta"])})


@dataclass
class MultiCropMeta:
    parts: list[PartMeta]
    compartments: list[str]   # global anatomical compartments (first appearance order); scales share an id

    @property
    def C(self) -> int:
        return len(self.compartments)

    def slot_comp(self, p: int) -> np.ndarray:
        """(P_p,) global compartment id of each stack slot of part p."""
        pm = self.parts[p]
        return np.array([self.compartments.index(pm.meta.compartments[c]) for c in range(pm.meta.C)
                         for _ in range(pm.meta.J)], np.int64)

    def model_parts(self) -> list[dict]:
        """What SpiritNet(parts=...) needs per part."""
        return [{"name": pm.name, "slot_comp": self.slot_comp(p).tolist(), "slot_tags": pm.meta.slot_tags().tolist(),
                 "scale": int(pm.scale), "H": int(pm.H), "W": int(pm.W)} for p, pm in enumerate(self.parts)]

    def to_dict(self) -> dict:
        return {"parts": [p.to_dict() for p in self.parts], "compartments": list(self.compartments)}

    @classmethod
    def from_dict(cls, d: dict) -> "MultiCropMeta":
        return cls(parts=[PartMeta.from_dict(p) for p in d["parts"]], compartments=list(d["compartments"]))

    @classmethod
    def load(cls, cache: Path) -> "MultiCropMeta":
        cache = Path(cache)
        top = json.loads((cache / "meta.json").read_text())
        if top.get("format") != "multipart":
            raise ValueError(f"{cache}: not a multipart view")
        uids = read_uids(cache)
        parts, comps = [], []
        for spec in top["parts"]:
            d = (cache / spec["dir"]).resolve()
            m = json.loads((d / "meta.json").read_text())
            if read_uids(d) != uids:
                raise ValueError(f"{d}: uids.txt differs from the view's {cache / 'uids.txt'}")
            if "H" in m:                                              # a part built by build_spirit_parts
                H, W = int(m["H"]), int(m["W"])
                m = {**m, "R": H}
            else:
                H = W = int(_first(m, "R", "res", "crop_px"))
            cm = CropMeta(compartments=list(m["compartments"]),
                          series=[list(m["series_per_compartment"][c]) for c in m["compartments"]],
                          J=0, S=int(m["S"]), R=int(m["R"]), crop_mm=float(m["crop_mm"]),
                          mirrored=list(m.get("mirrored_compartments", [])), pixel_axes=str(m.get("pixel_axes", "")))
            cm.J = max(len(r) for r in cm.series)
            cm.series = [r + [""] * (cm.J - len(r)) for r in cm.series]
            keep = np.ones(cm.P, bool)
            if spec.get("keep"):
                keep[:] = False
                for c, cn in enumerate(cm.compartments):
                    rule = spec["keep"].get(cn)
                    for j, sn in enumerate(cm.series[c]):
                        if sn and (rule == "*" or (isinstance(rule, list) and sn in rule)):
                            keep[c * cm.J + j] = True
                bad = [k for k in spec["keep"] if k not in cm.compartments]
                if bad:
                    raise ValueError(f"{d}: keep names unknown compartments {bad}")
            for cn in cm.compartments:
                if cn not in comps:
                    comps.append(cn)
            parts.append(PartMeta(name=spec["name"], dir=str(d), meta=cm, H=H, W=W, scale=int(spec["scale"]),
                                  keep=keep.tolist(), has_extent=(d / "extent_mm.npy").is_file()))
        return cls(parts=parts, compartments=comps)


def load_crop_meta(cache: Path):
    """CropMeta (single v1-layout cache) or MultiCropMeta (multipart view)."""
    top = json.loads((Path(cache) / "meta.json").read_text())
    return MultiCropMeta.load(cache) if top.get("format") == "multipart" else CropMeta.load(cache)


class PartArrays:
    """Lazily opened arrays of one part (memmap-pickle-oom: never pickled open)."""

    def __init__(self, pm: PartMeta, n: int) -> None:
        self.pm, self.n, self._open = pm, int(n), False

    def __getstate__(self):
        st = {k: v for k, v in self.__dict__.items() if k in ("pm", "n")}
        st["_open"] = False
        return st

    def open(self) -> "PartArrays":
        if not self._open:
            m, d = self.pm.meta, Path(self.pm.dir)
            self.crops = np.memmap(d / "crops.dat", dtype=np.uint8, mode="r",
                                   shape=(self.n, m.C, m.J, m.S, self.pm.H, self.pm.W))
            self.mask = np.load(d / "mask.npy", mmap_mode="r")
            self.centre_mm = np.load(d / "centre_mm.npy", mmap_mode="r")
            self.inplane = np.load(d / "inplane.npy", mmap_mode="r")
            self.extent = np.load(d / "extent_mm.npy", mmap_mode="r") if self.pm.has_extent else None
            self.done = np.load(d / "done.npy")
            self._open = True
        return self

    def study(self, i: int) -> dict:
        self.open()
        out = {"crops": self.crops[i], "mask": self.mask[i], "centre_mm": self.centre_mm[i], "inplane": self.inplane[i]}
        if self.extent is not None:
            out["extent_mm"] = self.extent[i]
        return out

    def used_mask(self) -> np.ndarray:
        """(N, P) bool: stack present AND kept by the view."""
        self.open()
        m = np.asarray(self.mask).any(-1).reshape(self.n, -1)
        return m & self.pm.slot_used()[None]


class MultiCropArrays:
    def __init__(self, cache: Path, meta: MultiCropMeta, n: int) -> None:
        self.cache, self.meta, self.n = Path(cache), meta, int(n)
        self.parts = [PartArrays(pm, n) for pm in meta.parts]

    def open(self) -> "MultiCropArrays":
        for p in self.parts:
            p.open()
        return self

    def done(self) -> np.ndarray:
        return np.logical_and.reduce([p.open().done for p in self.parts])

    def stacks_per_part(self) -> list[np.ndarray]:
        return [p.used_mask().sum(1) for p in self.parts]

    def has_stack(self) -> np.ndarray:
        return np.logical_or.reduce([p.used_mask().any(1) for p in self.parts])


def sample_part(st: dict, pm: PartMeta, k: int, train: bool, rng: np.random.Generator | None,
                max_jit: float = 1.0) -> dict:
    """`sample_study` for one part of a multipart view: same triplet rule, (H, W) images, the view's keep filter,
    plus half (P, 2) = half the (w_mm, h_mm) of each stack (pixel geometry of `spirit.crops.crops_from_spec`)."""
    m = pm.meta
    C, J, H, W = m.C, m.J, pm.H, pm.W
    P = C * J
    imgs = np.zeros((P, k, 3, H, W), np.uint8)
    present = np.zeros(P, bool)
    centre = np.zeros((P, k, 3), np.float32)
    inplane = np.zeros((P, 3, 3), np.float32)
    half = np.zeros((P, 2), np.float32)
    used = pm.slot_used()
    mask = np.asarray(st["mask"])
    ext = np.asarray(st["extent_mm"]) if "extent_mm" in st else None
    for c in range(C):
        for j in range(J):
            p = c * J + j
            if not used[p]:
                continue
            valid = np.flatnonzero(mask[c, j])
            nv = len(valid)
            if nv == 0:
                continue
            pos = triplet_positions(nv, k, train, rng, max_jit)
            tri = np.clip(np.stack([pos - 1, pos, pos + 1], 1), 0, nv - 1)
            sl = valid[tri]
            uniq, inv = np.unique(sl, return_inverse=True)
            stack = np.asarray(st["crops"][c, j, uniq])
            imgs[p] = stack[inv.reshape(sl.shape)]
            centre[p] = np.asarray(st["centre_mm"][c, j])[valid[pos]]
            inplane[p] = np.asarray(st["inplane"][c, j])
            half[p] = (ext[c, j] / 2.0) if ext is not None else (m.crop_mm / 2.0, m.crop_mm / 2.0)
            present[p] = True
    if not (np.isfinite(centre).all() and np.isfinite(inplane).all() and np.isfinite(half).all()):
        raise ValueError("non-finite crop geometry in a present stack")
    if (half[present] <= 0).any():
        raise ValueError("present stack with a non-positive extent")
    return {"imgs": imgs, "present": present, "centre": centre, "inplane": inplane, "half": half}


PART_KEYS = ("imgs", "present", "centre", "inplane", "half")


def sample_multi(arrays: MultiCropArrays, i: int, k: int, train: bool, rng, max_jit: float) -> list[dict]:
    return [sample_part(pa.study(i), pa.pm, k, train, rng, max_jit) for pa in arrays.parts]


def split_parts(t: dict, n_parts: int) -> list[dict]:
    """Batch dict with keys '<key>__<p>' -> list of per-part dicts."""
    return [{k: t[f"{k}__{p}"] for k in PART_KEYS} for p in range(n_parts)]
