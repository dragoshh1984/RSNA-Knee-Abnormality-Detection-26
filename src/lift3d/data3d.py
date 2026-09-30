"""Study batches for `tamaraw` and `quoll` from the S3 token cache.

Both arms read the SAME items: per kept slot, the series' PCA-64 tokens (S, 24, 24, 64) float16,
plus (for tamaraw) the 32³ voxel -> token coordinates. Slot presence follows `lift.study_frame`
(mixed-position rule), so the two arms see identical bags. quoll ignores the coordinates.

Lifting happens on the GPU in the trainer (`net3d.lift_batch`), so workers only do a memmap read
and the numpy coordinate map - this keeps the CPU free for the job sharing the box.

Geometry-shuffle probe: `coord_partner[i] = j` makes study i's tokens be sampled at study j's
coordinates (j's frame, and j's same-slot geometry where j has that slot, else i's own series
geometry placed in j's frame).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .lift import SLOT_NAMES, CanonicalFrame, RigidJitter, SlotSeries, study_frame, token_coords, voxel_centres
from .manifest import Manifest


@dataclass(frozen=True)
class StudyEntry:
    uid: str
    series: dict[str, SlotSeries]
    frame: CanonicalFrame
    dropped: tuple[str, ...]

    @property
    def present(self) -> np.ndarray:
        return np.array([s in self.series for s in SLOT_NAMES], bool)


def build_index(man: Manifest, uids: list[str]) -> list[StudyEntry]:
    return [StudyEntry(u, *study_frame(man, u)) for u in uids]


class StudyTokens(torch.utils.data.Dataset):
    def __init__(self, entries: list[StudyEntry], tokens_dir: Path, positions: np.ndarray, train: bool,
                 need_coords: bool, seed: int = 2026, jitter: RigidJitter | None = RigidJitter(),
                 coord_partner: dict[int, int] | None = None):
        self.entries, self.positions = entries, np.asarray(positions)
        self.tokens_dir, self.train, self.need_coords = Path(tokens_dir), train, need_coords
        self.seed, self.jitter, self.coord_partner = seed, jitter, coord_partner
        self._tok = None

    def _tokens(self) -> np.memmap:
        if self._tok is None:
            meta = json.loads((self.tokens_dir / "meta.json").read_text())
            self._tok = np.memmap(self.tokens_dir / "tokens.f16", dtype=np.float16, mode="r",
                                  shape=tuple(meta["shape"]))
        return self._tok

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, j: int) -> dict:
        i = int(self.positions[j])
        e = self.entries[i]
        wi = torch.utils.data.get_worker_info()
        base = (wi.seed if wi is not None else self.seed) % (2**32)
        rng = np.random.default_rng([base, i])
        src = self.entries[self.coord_partner[i]] if self.coord_partner is not None else e
        P = None
        if self.need_coords:
            jit = self.jitter.sample(rng) if (self.train and self.jitter is not None) else None
            P = voxel_centres(src.frame, jitter=jit)
        tok = self._tokens()
        slots, toks, coords = [], [], []
        for k, name in enumerate(SLOT_NAMES):
            ss = e.series.get(name)
            if ss is None:
                continue
            slots.append(k)
            toks.append(torch.from_numpy(np.array(tok[ss.offset:ss.offset + ss.n_slices])))   # copy: memmap is read-only
            if P is not None:
                geo = src.series.get(name, ss)
                coords.append(torch.from_numpy(token_coords(geo, P, 24).astype(np.float32)))
        return {"i": i, "slots": slots, "tokens": toks, "coords": coords, "side": e.frame.side}


def collate(items: list[dict]) -> list[dict]:
    return items
