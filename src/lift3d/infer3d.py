"""Test-time pipeline for the 3D-lift arms (`markhor`, `kagu` = `TamarawNet` on lifted frozen DINOv2-B PCA-128 tokens).

DICOM -> 12 probabilities per study, built from the TRAINING modules wherever an import works, so train and
deploy cannot drift:

  slots / side      rsna_baseline.data walk -> annotate -> pick_slots, lat_of           (scripts/lift3d_manifest.py)
  headers, order    lift3d.manifest.read_series_headers: geometry order kept only when it equals the 2D order
                    rule (`manifest._native_order`), exactly the manifest's geom_ok rule
  pixels            lift3d.slice_cache.process_series (S2; bit-identical to the 2D cache)
  tokens            frozen timm DINOv2-B @336, fp16 autocast on CUDA, patch tokens -> PCA-128 (`TokenEncoder`)
  frame + coords    lift3d.data3d.build_index (lift.study_frame, mixed-position rule) + StudyTokens.__getitem__
                    with train=False (no jitter)
  lift + net        lift3d.net3d.lift_batch + TamarawNet, autocast fp16 on CUDA - the trainer's eval path

Two pieces are re-stated rather than imported, because they live in `scripts/lift3d_dump_tokens.py`, which is
not importable on Kaggle (it registers with monitor.py at import): `triplet_index` and the encoder call
(`TokenEncoder.__call__`). `scripts/verify_lift3d_package.py` asserts `triplet_index` equals the script's and
checks the runtime tokens against the cached ones.

Deviation from training, stated: a slot-series whose pixels are ABSENT (no band slice decodes) is dropped from the
lift. The training corpus had 0 such series, so no trained model ever saw the case.

Members are averaged the way the OOF merge pools folds: each member's probabilities are ranked (pct) over the
whole test set, then the ranks are averaged.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_baseline import config as bconfig
from rsna_baseline.config import SLOTS, TARGETS

from . import data3d as D
from . import lift as L
from . import manifest as MF
from . import net3d as N
from . import slice_cache as SC

KIND = "lift3d"
BACKBONE = "vit_base_patch14_dinov2.lvd142m"
IMG, TOK = 336, 24
N_TARGET = len(TARGETS)


def log_default(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------------------------------------------- #
# package discovery + members
# --------------------------------------------------------------------------------------------------------------- #
def find_package(base, system: str) -> tuple[Path, dict]:
    """Walk `base` for a lift3d `manifest.json` of `system`. Mount layouts are never hardcoded."""
    found = {}
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("kind") == KIND:
            found[man.get("system")] = (Path(root), man)
    if system not in found:
        raise FileNotFoundError(f"no lift3d package '{system}' under {base}; found {sorted(found)}")
    return found[system]


def build_member(ckpt: Path, cfg: dict, dev) -> N.TamarawNet:
    """TamarawNet for one fold, weights loaded strictly."""
    net = N.TamarawNet(topk=int(cfg["topk"]), c_tok=int(cfg["c_tok"]), readout=int(cfg["readout"]))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net"], strict=True)
    return net.to(dev).eval()


@torch.no_grad()
def net_fingerprint(net: N.TamarawNet, dev) -> dict:
    """fp32 output on a fixed synthetic lifted volume (seeded); packaging and runtime must agree."""
    g = torch.Generator().manual_seed(1234)
    feat = torch.randn((1, N.N_SLOT, net.c_tok, L.GRID_N, L.GRID_N, L.GRID_N), generator=g)
    mask = torch.rand((1, N.N_SLOT, L.GRID_N, L.GRID_N, L.GRID_N), generator=g) > 0.3
    out = net(feat.to(dev), mask.to(dev)).float().cpu().numpy()[0]
    return {"sum": float(out.sum()), "logits": [round(float(v), 6) for v in out]}


# Test-time augmentation over the SAME tokens: the voxel grid is shifted by fixed offsets in canonical (U, V, W) mm and
# the probabilities of the views are averaged. No extra decode or encoder pass. Evaluated by scripts/lift3d_tta_eval.py
# before any notebook uses it; "none" is the trainer's eval.
HALF_VOXEL_MM = L.VOXEL_MM / 2
TTA_VIEWS = {
    "none": [None],
    "diag2": [None, (HALF_VOXEL_MM,) * 3],
    "diag3": [None, (HALF_VOXEL_MM,) * 3, (-HALF_VOXEL_MM,) * 3],
}


def view_items(items: list[dict], entries: list, offset) -> list[dict]:
    """Items of `StudyTokens.__getitem__` with the voxel grid moved by `offset` (U, V, W) mm; None = unchanged.

    Same coordinate rule as `StudyTokens.__getitem__` (voxel_centres -> token_coords), with lift.voxel_centres'
    `shift_uvw_mm` - the grid moves in the study's canonical frame, the tokens do not change.
    """
    if offset is None:
        return items
    out = []
    for it in items:
        e = entries[it["i"]]
        P = L.voxel_centres(e.frame, shift_uvw_mm=np.asarray(offset, dtype=float))
        coords = [torch.from_numpy(L.token_coords(e.series[L.SLOT_NAMES[k]], P, L.TOKEN_GRID).astype(np.float32))
                  for k in it["slots"]]
        out.append({**it, "coords": coords})
    return out


def triplet_index(n: int, reverse: bool) -> np.ndarray:
    """[n, 3] slice indices per centre k: (k-1, k, k+1) edge-replicated; (k+1, k, k-1) for right sagittal.

    Re-stated from scripts/lift3d_dump_tokens.py (not importable on Kaggle); the verifier asserts equality.
    """
    k = np.arange(n)
    idx = np.stack([np.clip(k - 1, 0, n - 1), k, np.clip(k + 1, 0, n - 1)], 1)
    return idx[:, ::-1].copy() if reverse else idx


class TokenEncoder:
    """Frozen DINOv2-B @336 + PCA, as `lift3d_dump_tokens.Encoder` + its dump callback.

    Weights come from the package (`pretrained=False`, no internet): the state dict of
    `timm.create_model(BACKBONE, pretrained=True, img_size=336)` saved at packaging time, i.e. with the position
    embedding already resampled to 336 exactly as the dump saw it.
    """

    def __init__(self, weights: Path, pca: Path, n_comp: int, dev, precision: str = "fp16"):
        import timm
        from safetensors.torch import load_file
        if precision not in ("fp16", "fp32"):
            raise ValueError(f"precision must be fp16 or fp32, got {precision!r}")
        self.dev, self.n_comp = dev, int(n_comp)
        self.half = precision == "fp16" and dev.type == "cuda"
        m = timm.create_model(BACKBONE, pretrained=False, num_classes=0, img_size=IMG)
        m.load_state_dict(load_file(str(weights)), strict=True)
        if m.num_prefix_tokens != 1:
            raise RuntimeError(f"expected 1 prefix token, got {m.num_prefix_tokens}")
        self.m = m.to(dev).eval()
        p = np.load(pca)
        if p["components"].shape[0] < self.n_comp:
            raise ValueError(f"{pca} holds {p['components'].shape[0]} components, need {self.n_comp}")
        self.mu = torch.from_numpy(p["mean"]).to(dev)
        self.W = torch.from_numpy(p["components"][:self.n_comp]).to(dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def project(self, x_u8: torch.Tensor, half: bool) -> torch.Tensor:
        """(B, 3, 336, 336) uint8 -> (B, 24, 24, n_comp) float32 on the device (before the fp16 storage cast)."""
        x = x_u8.to(self.dev, non_blocking=True).float().div_(255.0)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            t = self.m.forward_features(x)[:, 1:]
        t = t.float()
        return ((t - self.mu) @ self.W.T).reshape(-1, TOK, TOK, self.n_comp)

    def __call__(self, x_u8: torch.Tensor) -> torch.Tensor:
        """-> (B, 24, 24, n_comp) float16 on the CPU: the dump's `((t - mu) @ W.T).half()`."""
        return self.project(x_u8, self.half).half().cpu()

    def fingerprint(self) -> dict:
        """fp32 (autocast off, TF32 off) PCA tokens of a fixed uint8 image pair.

        TF32 is forced off for the check because it changes "fp32" matmuls on Ampere+ cards (measured: sum -45597.06
        with TF32 vs -45579.99 without, rel 3.7e-4); a T4 has no TF32. The caller's setting is restored.
        """
        g = torch.Generator().manual_seed(1234)
        x = torch.randint(0, 256, (2, 3, IMG, IMG), generator=g, dtype=torch.uint8)
        saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            z = self.project(x, half=False).double().cpu()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
        return {"sum": float(z.sum()), "abs_sum": float(z.abs().sum()),
                "first": [round(float(v), 5) for v in z[0, 0, 0, :6]]}


# --------------------------------------------------------------------------------------------------------------- #
# per-series work (runs in worker processes)
# --------------------------------------------------------------------------------------------------------------- #
def decode_series(job: tuple) -> dict:
    """Headers -> geometry + 2D order rule -> every slice at S2 pixels. Pool entry (spawned process)."""
    study, slot, series_dir, files, px, plane, side, expect = job
    t0 = time.time()
    if abs(bconfig.CROP_MM - expect["crop_mm"]) > 0 or tuple(bconfig.SLICE_BAND) != tuple(expect["band"]):
        raise RuntimeError(f"worker pixel config {bconfig.CROP_MM}/{bconfig.SLICE_BAND} != package {expect}")
    out = {"study": study, "slot": slot, "files": list(files), "geom": None, "geom_err": "", "order": list(files),
           "raw_ipp": None, "n_header_fail": 0, "pixels": None, "stats": {}, "sec": 0.0}
    if not files:
        out["geom_err"] = "no .dcm files"
        return out
    res = MF.read_series_headers((0, series_dir, list(files)))
    out.update(geom=res["geom"], geom_err=res["geom_err"], order=res["native_order"], raw_ipp=res["raw_ipp"],
               n_header_fail=res["n_header_fail"])
    band = MF.band_indices(len(out["order"]))
    pix, stats = SC.process_series(series_dir, out["order"], band, px, plane, side)
    out["pixels"], out["stats"], out["sec"] = pix, stats, time.time() - t0
    return out


def _num(v) -> float:
    x = pd.to_numeric(v, errors="coerce")
    return float(x) if x is not None and np.isfinite(x) else float("nan")


def batch_manifest(studies: list[str], slot_map: dict, lat_map: dict,
                   decoded: dict[str, dict[str, dict]]) -> tuple[MF.Manifest, dict[int, np.ndarray | None]]:
    """A `lift3d.manifest.Manifest` for a few test studies, row for row the rule of scripts/lift3d_manifest.py.

    The 2D order rule there is `slice_order.json`; at test time it is `manifest._native_order`, which the manifest
    build proved equal to it on 20,130/20,130 series. -> (manifest, pixels by series_idx).
    """
    table, axes, band, ipp_all, files_all, pix = [], [], [], [], [], {}
    offset = 0
    for study in studies:
        for slot_idx, (name, plane, _, _) in enumerate(SLOTS):
            rec = slot_map[study].get(name)
            if rec is None:
                continue
            r = decoded[study][name]
            i = len(table)
            side = lat_map.get(study)
            side = side if side in ("L", "R") else ""
            g, stored = r["geom"], list(r["order"])
            geom_eq = bool(g is not None and list(g.files) == stored)
            geom_ok, geom_err = geom_eq, r["geom_err"]
            if g is not None and not geom_eq:
                geom_err = "geometry order != 2D slice order"
            if geom_ok and r["pixels"] is None:
                geom_ok, geom_err = False, "absent: no band slice decodes"
            n = len(stored)
            if geom_ok:
                pos, ax = g.positions, np.stack([g.row_dir, g.col_dir, g.normal])
                R, C = g.shape_rc
                dr, dc = g.spacing_rc
                gap, lat_tag = g.slice_gap, g.laterality_tag or ""
            else:
                where = {f: j for j, f in enumerate(r["files"])}
                raw = r["raw_ipp"] if r["raw_ipp"] is not None else np.full((len(r["files"]), 3), np.nan)
                pos = raw[[where[f] for f in stored]] if n else np.zeros((0, 3))
                ax = np.full((3, 3), np.nan)
                hr, hc = _num(rec.get("Rows")), _num(rec.get("Columns"))
                R = int(hr) if np.isfinite(hr) else -1
                C = int(hc) if np.isfinite(hc) else -1
                dr = dc = gap = float("nan")
                lat_tag = ""
            px = float(rec["px"]) if rec.get("px") is not None else float("nan")
            want, crop, r0, c0, h, w = MF.crop_params(px, R, C)
            bidx = MF.band_indices(n) if n else np.zeros(MF.CACHE_SLICES, np.int32)
            table.append({
                "series_idx": i, "study": study, "slot": name, "slot_idx": slot_idx,
                "series_uid": rec["SeriesInstanceUID"], "plane": plane, "side": side, "dir": str(rec["dir"]),
                "n_slices": n, "offset": offset, "px": px, "want": want, "crop": crop, "r0": r0, "c0": c0,
                "h": h, "w": w, "R": R, "C": C, "dr": dr, "dc": dc, "slice_gap": gap, "lat_tag": lat_tag,
                "n_band_distinct": len(np.unique(bidx)), "geom_ok": geom_ok, "geom_err": geom_err,
                "order_source": "geometry" if geom_eq else "native", "order_geom_eq_2d": geom_eq,
                "order_native_eq_2d": True, "n_header_fail": r["n_header_fail"]})
            axes.append(ax)
            band.append(bidx)
            ipp_all.append(pos)
            files_all.extend(stored)
            pix[i] = r["pixels"]
            offset += n
    series = pd.DataFrame(table, columns=MF.SERIES_COLUMNS)
    man = MF.Manifest(series=series, axes=np.stack(axes) if axes else np.zeros((0, 3, 3)),
                      band_idx=np.stack(band) if band else np.zeros((0, MF.CACHE_SLICES), np.int32),
                      ipp=np.concatenate(ipp_all) if ipp_all else np.zeros((0, 3)), files=files_all,
                      meta={"n_slices_total": offset, "n_series": len(table)})
    return man, pix


def fill_2d(C: np.ndarray, Mask: np.ndarray, row_of: dict[str, int], man: MF.Manifest,
            pix: dict[int, np.ndarray | None]) -> None:
    """`build_cache`'s C / mask rows from the full decode: band slices, then its laterality rule.

    S2 already mirrored right coronal/axial horizontally (as `normalise_laterality` does); right sagittal is
    stored in DICOM order, so the 2D rule's slice reversal is applied here.
    """
    for r in man.series.itertuples(index=False):
        arr = pix.get(int(r.series_idx))
        if arr is None:
            continue
        img = arr[man.band_idx[int(r.series_idx)]]
        if r.side == "R" and r.plane == "Sagittal":
            img = img[::-1]
        C[row_of[r.study], int(r.slot_idx)] = img
        Mask[row_of[r.study], int(r.slot_idx)] = 1.0


def spawn_pool(workers: int):
    """Decode worker pool. spawn: the parent holds CUDA and a torch thread pool, neither of which survives fork safely."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def iter_decoded(pool, studies, slot_map: dict, lat_map: dict, expect: dict, lookahead: int, timing: dict):
    """Yield (study, {slot: `decode_series` result}) in study order, `lookahead` studies decoding ahead of the consumer.

    Module-level so every test-time path that needs the full decode (Lift3DSystem, lift3d.infer_tenrec) shares it.
    `timing` gets decode_wait_s / decode_cpu_s added.
    """
    q, it = deque(), iter(studies)

    def submit_one() -> bool:
        s = next(it, None)
        if s is None:
            return False
        jobs = {}
        for name, plane, _, _ in SLOTS:
            rec = slot_map[s].get(name)
            if rec is None:
                continue
            px = float(rec["px"]) if rec.get("px") is not None else float("nan")
            jobs[name] = pool.submit(decode_series, (s, name, str(rec["dir"]), list(rec["files"]), px, plane,
                                                     lat_map.get(s) or "", expect))
        q.append((s, jobs))
        return True

    try:
        for _ in range(lookahead):
            if not submit_one():
                break
        while q:
            s, jobs = q.popleft()
            submit_one()
            t = time.time()
            res = {k: f.result() for k, f in jobs.items()}
            timing["decode_wait_s"] = timing.get("decode_wait_s", 0.0) + time.time() - t
            timing["decode_cpu_s"] = timing.get("decode_cpu_s", 0.0) + sum(r["sec"] for r in res.values())
            yield s, res
    finally:
        for _, jobs in q:
            for f in jobs.values():
                f.cancel()


# --------------------------------------------------------------------------------------------------------------- #
# the system
# --------------------------------------------------------------------------------------------------------------- #
class Lift3DSystem:
    """One packaged 3D-lift arm: the encoder + every fold member, resident; studies streamed through."""

    def __init__(self, dev, system: str, base="/kaggle/input", log=log_default, precision: str | None = None,
                 only_folds: list | None = None, workers: int | None = None, study_batch: int = 8,
                 enc_batch: int = 48, lift_batch: int = 4, lookahead: int = 16, pad_batches: bool = True,
                 tta: str = "none"):
        """`enc_batch` 48 and `pad_batches` are numerics, not speed knobs. fp16 GPU kernels are chosen per batch
        size: measured 2026-09-14 on the dump's own batches, size 48 (+ TF32, the dump's setting) reproduces the
        cached tokens bit for bit, while size 16 differs by relative L2 2.5e-3 - 6e-3 (TF32 off at 48: 2.8e-4).
        Padding the last partial batch keeps every image at one batch size, so a study's tokens do not depend on
        how many images its sub-batch happened to hold."""
        t0 = time.time()
        self.dev, self.log = dev, log
        self.pkg, self.man = find_package(base, system)
        man = self.man
        self._check_config(man)
        precision = precision or ("fp16" if dev.type == "cuda" else "fp32")
        self.half_net = precision == "fp16" and dev.type == "cuda"
        enc = man["encoder"]
        self.enc = TokenEncoder(self.pkg / enc["file"], self.pkg / man["pca"]["file"], int(man["pca"]["n_comp"]),
                                dev, precision)
        _check(self.enc.fingerprint(), enc["fingerprint"], rel=1e-4, what="encoder", log=log)
        members = sorted(man["members"], key=lambda m: m["fold"])
        if only_folds is not None:
            members = [m for m in members if int(m["fold"]) in set(only_folds)]
            if not members:
                raise RuntimeError(f"{system}: only_folds={only_folds} selected no members")
        self.members = []
        for m in members:
            net = self._build_member(self.pkg / m["file"], m["config"], dev)
            got = self._net_fingerprint(net, dev, m["config"])
            if abs(got["sum"] - m["fingerprint"]["sum"]) > 1e-2:
                raise RuntimeError(f"{m['id']}: fingerprint mismatch - recorded {m['fingerprint']['sum']:.4f}, "
                                   f"got {got['sum']:.4f}")
            log(f"  {m['id']} fold {m['fold']}: fingerprint ok ({got['sum']:+.4f})")
            self.members.append((m, net))
        self.expect = {"crop_mm": float(man["pixels"]["crop_mm"]), "band": list(man["pixels"]["band"])}
        self.workers = int(workers or min(4, os.cpu_count() or 1))
        self.study_batch, self.enc_batch, self.lift_batch = study_batch, enc_batch, lift_batch
        self.pad_batches = pad_batches
        if tta not in TTA_VIEWS:
            raise ValueError(f"tta must be one of {sorted(TTA_VIEWS)}, got {tta!r}")
        self.tta = tta
        self.lookahead = max(lookahead, study_batch)
        self.probs = {m["id"]: {} for m, _ in self.members}
        self.no3d: dict[str, str] = {}
        self.timing = {"studies": 0, "decode_wait_s": 0.0, "decode_cpu_s": 0.0, "encode_s": 0.0, "images": 0,
                       "lift_net_s": 0.0, "fill2d_s": 0.0}
        self._pool = None
        log(f"{system}: lift3d, {len(self.members)} member(s) + DINOv2-B encoder readied in {time.time() - t0:.0f}s "
            f"(encoder {'fp16' if self.enc.half else 'fp32'}, net {'fp16' if self.half_net else 'fp32'}, "
            f"{self.workers} decode worker(s))")

    @staticmethod
    def _build_member(ckpt: Path, cfg: dict, dev):
        """Overridable per family (kouprey: `infer_kouprey.build_member`); markhor/kagu default unchanged."""
        return build_member(ckpt, cfg, dev)

    @staticmethod
    def _net_fingerprint(net, dev, cfg: dict) -> dict:
        return net_fingerprint(net, dev)

    @staticmethod
    def _check_config(man: dict) -> None:
        """The pixel rules and lift constants the members were fitted under must be the ones this code runs."""
        px, lf = man["pixels"], man["lift"]
        problems = []
        if float(bconfig.CROP_MM) != float(px["crop_mm"]) or list(bconfig.SLICE_BAND) != list(px["band"]):
            problems.append(f"crop/band {bconfig.CROP_MM}/{bconfig.SLICE_BAND} vs {px['crop_mm']}/{px['band']}")
        if dict(bconfig.RULES) != dict(px["rules"]):
            problems.append(f"rules {bconfig.RULES} vs {px['rules']}")
        if [s[0] for s in SLOTS] != list(px["slots"]):
            problems.append(f"slots {[s[0] for s in SLOTS]} vs {px['slots']}")
        if MF.CACHE_SLICES != int(px["cache_slices"]) or SC.IMG != int(px["img"]):
            problems.append(f"band slices/img {MF.CACHE_SLICES}/{SC.IMG} vs {px['cache_slices']}/{px['img']}")
        here = {"grid_n": L.GRID_N, "voxel_mm": L.VOXEL_MM, "token_grid": L.TOKEN_GRID,
                "max_slot_offset_mm": L.MAX_SLOT_OFFSET_MM, "slot_priority": list(L.SLOT_PRIORITY)}
        for k, v in here.items():
            if lf[k] != v:
                problems.append(f"lift {k} {v} vs {lf[k]}")
        if problems:
            raise RuntimeError("lift3d package does not match this code: " + "; ".join(problems))

    # ---- decode ------------------------------------------------------------------------------------------------ #
    def _get_pool(self):
        if self._pool is None:
            self._pool = spawn_pool(self.workers)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def _decoded(self, studies, slot_map, lat_map):
        """Yield (study, {slot: decode result}) in order, keeping `lookahead` studies decoding ahead of the GPU."""
        return iter_decoded(self._get_pool(), studies, slot_map, lat_map, self.expect, self.lookahead, self.timing)

    # ---- tokens + nets ----------------------------------------------------------------------------------------- #
    def entries(self, man: MF.Manifest, studies: list[str]) -> list[D.StudyEntry]:
        """Frames via the trained arms' rule; a study with no usable reference slot gets no 3D prediction."""
        out = []
        for s in studies:
            try:
                out.append(D.build_index(man, [s])[0])
            except ValueError as exc:
                self.no3d[s] = str(exc)[:160]
        return out

    def encode(self, man: MF.Manifest, entries: list[D.StudyEntry], pix: dict) -> np.ndarray:
        """float16 [n_slices_total, 24, 24, n_comp] indexed by the batch manifest's offsets; kept slots only."""
        t0 = time.time()
        tok = np.zeros((int(man.meta["n_slices_total"]), TOK, TOK, self.enc.n_comp), np.float16)
        buf, rows = [], []

        def flush():
            n_real = len(buf)
            if self.pad_batches and n_real < self.enc_batch:
                buf.extend([buf[-1]] * (self.enc_batch - n_real))
            x = torch.from_numpy(np.stack(buf))
            if self.dev.type == "cuda":
                x = x.pin_memory()
            tok[np.asarray(rows)] = self.enc(x).numpy()[:n_real]
            self.timing["images"] += n_real
            buf.clear()
            rows.clear()

        kept = sorted({ss.series_idx: ss for e in entries for ss in e.series.values()}.values(),
                      key=lambda ss: ss.offset)
        for ss in kept:
            vol = pix[ss.series_idx]
            tri = vol[triplet_index(ss.n_slices, ss.side == "R" and ss.plane == "Sagittal")]
            for k in range(ss.n_slices):
                buf.append(tri[k])
                rows.append(ss.offset + k)
                if len(buf) == self.enc_batch:
                    flush()
        if buf:
            flush()
        self.timing["encode_s"] += time.time() - t0
        return tok

    @torch.no_grad()
    def predict_entries(self, entries: list[D.StudyEntry], tok: np.ndarray) -> dict[str, np.ndarray]:
        """-> {member id: (len(entries), 12) probabilities}. Lift once per batch, every member reads it."""
        t0 = time.time()
        ds = D.StudyTokens(entries, Path("."), np.arange(len(entries)), train=False, need_coords=True, jitter=None)
        ds._tok = tok
        out = {m["id"]: np.zeros((len(entries), N_TARGET), np.float32) for m, _ in self.members}
        for b0 in range(0, len(entries), self.lift_batch):
            sel = range(b0, min(b0 + self.lift_batch, len(entries)))
            items = [ds[j] for j in sel]
            present = torch.from_numpy(np.stack([entries[j].present for j in sel])).to(self.dev)
            views = TTA_VIEWS[self.tta]
            for offset in views:
                feat, mask = N.lift_batch(view_items(items, entries, offset), self.dev)
                mask = mask & present[:, :, None, None, None]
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
                    out[m["id"]][b0:b0 + len(sel)] += p / len(views)
                del feat, mask
        self.timing["lift_net_s"] += time.time() - t0
        return out

    # ---- drivers ----------------------------------------------------------------------------------------------- #
    def run_studies(self, studies: list[str], slot_map: dict, lat_map: dict, C: np.ndarray | None = None,
                    Mask: np.ndarray | None = None, row_of: dict | None = None, on_batch=None,
                    tag: str = "lift3d") -> None:
        """Decode -> (optional 2D cache rows) -> tokens -> lift -> every member, `study_batch` studies at a time."""
        t_run, done, batch = time.time(), 0, []

        def process(batch):
            nonlocal done
            names = [s for s, _ in batch]
            man, pix = batch_manifest(names, slot_map, lat_map, dict(batch))
            if C is not None:
                t = time.time()
                fill_2d(C, Mask, row_of, man, pix)
                self.timing["fill2d_s"] += time.time() - t
            ents = self.entries(man, names)
            tok = self.encode(man, ents, pix)
            probs = self.predict_entries(ents, tok)
            for mid, p in probs.items():
                for j, e in enumerate(ents):
                    self.probs[mid][e.uid] = p[j]
            if on_batch is not None:
                on_batch({"studies": names, "manifest": man, "pixels": pix, "entries": ents, "tokens": tok,
                          "probs": probs})
            done += len(names)
            self.timing["studies"] += len(names)

        stopped = False
        gen = self._decoded(studies, slot_map, lat_map)
        try:
            for s, res in gen:
                batch.append((s, res))
                if len(batch) == self.study_batch:
                    process(batch)
                    batch = []
                    if time.time() - bconfig.T0 > bconfig.TIME_BUDGET:
                        self.log(f"  {tag}: TIME_BUDGET reached after {done}/{len(studies)} studies; the rest get "
                                 f"no 3D prediction")
                        stopped = True
                        break
                    if done in (self.study_batch * 4, self.study_batch * 32):
                        per = (time.time() - t_run) / done
                        self.log(f"  {tag}: {done}/{len(studies)} studies, {per:.2f} s/study -> "
                                 f"~{per * (len(studies) - done) / 60:.0f} min left for this call")
            if batch and not stopped:
                process(batch)
        finally:
            gen.close()
        if self.no3d:
            self.log(f"  {tag}: {len(self.no3d)} studies without a usable reference slot so far (no 3D prediction)")

    def cache_builder(self, slot_map, plane_map, lat_map, tag):
        """Drop-in for `rsna_baseline.data.build_cache` (kaggle_v2.predict_systems(cache_builder=...)).

        One full decode per study serves both branches: the 2D cache rows come from its band slices, and the 3D
        members run on the same slices before the 2D members see the chunk.
        """
        from rsna_baseline.config import N_SLOT
        if int(bconfig.CACHE_SLICES) != MF.CACHE_SLICES or int(bconfig.IMG) != SC.IMG:
            raise RuntimeError(f"2D pixel group {bconfig.CACHE_SLICES} slices @ {bconfig.IMG} px cannot be derived "
                               f"from the lift3d decode ({MF.CACHE_SLICES} @ {SC.IMG})")
        self._check_config(self.man)
        studies = sorted(slot_map)
        C = np.zeros((len(studies), N_SLOT, MF.CACHE_SLICES, SC.IMG, SC.IMG), np.uint8)
        Mask = np.zeros((len(studies), N_SLOT), np.float32)
        self.log(f"{tag}: shared decode (lift3d) cache {C.shape} = {C.nbytes / 1024 ** 3:.1f} GB")
        t0 = time.time()
        self.run_studies(studies, slot_map, lat_map, C=C, Mask=Mask,
                         row_of={s: i for i, s in enumerate(studies)}, tag=tag)
        self.log(f"{tag}: {int(Mask.sum())} slots filled, 3D predicted on {self.n_predicted(studies)}/{len(studies)} "
                 f"studies in {time.time() - t0:.0f}s")
        return studies, C, Mask

    def n_predicted(self, studies) -> int:
        first = self.members[0][0]["id"]
        return sum(s in self.probs[first] for s in studies)

    def rank_matrix(self, studies: list[str]) -> np.ndarray:
        """(n, 12) mean over members of per-member pct ranks over `studies`; NaN rows where no 3D prediction."""
        mats = []
        for m, _ in self.members:
            d = self.probs[m["id"]]
            raw = np.array([d[s] if s in d else np.full(N_TARGET, np.nan) for s in studies], np.float64)
            mats.append(pd.DataFrame(raw).rank(pct=True).to_numpy())
        return np.mean(mats, axis=0)

    def timing_summary(self) -> dict:
        t = dict(self.timing)
        n = max(t["studies"], 1)
        t.update({"s_per_study_decode_wait": t["decode_wait_s"] / n, "cpu_s_per_study_decode": t["decode_cpu_s"] / n,
                  "s_per_study_encode": t["encode_s"] / n, "images_per_study": t["images"] / n,
                  "s_per_study_lift_net": t["lift_net_s"] / n})
        return t


def _check(got: dict, want: dict, rel: float, what: str, log) -> None:
    for k in ("sum", "abs_sum"):
        a, b = float(got[k]), float(want[k])
        if abs(a - b) > rel * max(abs(b), 1.0):
            raise RuntimeError(f"{what} fingerprint mismatch on {k}: recorded {b:.6f}, got {a:.6f}")
    log(f"  {what}: fingerprint ok (sum {got['sum']:+.4f})")


# --------------------------------------------------------------------------------------------------------------- #
# notebook entry points
# --------------------------------------------------------------------------------------------------------------- #
def test_slots():
    """The same header pass `kaggle_v2.predict_systems` runs on the test split."""
    from rsna_baseline.data import annotate, lat_of, pick_slots, walk
    test_series = pd.read_csv(bconfig.ROOT / "test_series.csv")
    plane_map = dict(zip(test_series["SeriesInstanceUID"], test_series["Anatomical_Plane"]))
    hte = annotate(walk("test_series"))
    return pick_slots(hte, plane_map), lat_of(hte, "test "), plane_map


def predict_system(dev, system: str, base="/kaggle/input", log=log_default, **kw):
    """-> (study_ids with a 3D prediction, rank matrix). Studies left out are filled 0.5 by the writer."""
    sysm = Lift3DSystem(dev, system, base=base, log=log, **kw)
    try:
        slot_map, lat_map, _ = test_slots()
        studies = sorted(slot_map)
        log(f"test: {len(studies)} studies with at least one slot")
        sysm.run_studies(studies, slot_map, lat_map, tag=system)
        done = [s for s in studies if s in sysm.probs[sysm.members[0][0]["id"]]]
        log(f"{system}: blended {len(sysm.members)} member(s) over {len(done)}/{len(studies)} studies; "
            f"timing {json.dumps({k: round(v, 3) for k, v in sysm.timing_summary().items()})}")
        return done, sysm.rank_matrix(done)
    finally:
        sysm.close()


def blend_ranks(rank2d: np.ndarray, rank3d: np.ndarray, w3d: float) -> np.ndarray:
    """(1 - w3d) * 2D member-rank mean + w3d * 3D member-rank mean. A study without a 3D prediction keeps its 2D rank."""
    if not 0.0 <= w3d <= 1.0:
        raise ValueError(f"w3d must be in [0, 1], got {w3d}")
    out = (1.0 - w3d) * rank2d + w3d * rank3d
    miss = ~np.isfinite(rank3d).all(1)
    out[miss] = rank2d[miss]
    return out


def predict_blend(dev, system2d: str, system3d: str, w3d: float = 0.5, base="/kaggle/input", log=log_default,
                  tta: bool = False, lift_kw: dict | None = None, **kw2d):
    """2D window-MIL system (kaggle_v2) + a 3D-lift arm over ONE shared decode. -> (study_ids, blended rank).

    Same arithmetic as the OOF blend sweep (scripts/lift3d_cv5_report.py: per label, (1 - w) * rank(ref) + w *
    rank(candidate), pct ranks over the scored studies): every member's probabilities are pct-ranked per label over
    ALL test studies (2D: rank_scope="all"; 3D: `rank_matrix`), averaged within each system, then weighted. No
    re-ranking of the system means before the weighting.
    """
    from dualstage import kaggle_v2
    sys3 = Lift3DSystem(dev, system3d, base=base, log=log, **(lift_kw or {}))
    try:
        studies, acc = kaggle_v2.predict_systems(dev, [system2d], base=base, log=log, tta=tta,
                                                 cache_builder=sys3.cache_builder, rank_scope="all", **kw2d)
        r3 = sys3.rank_matrix(list(studies))
        n3 = int(np.isfinite(r3).all(1).sum())
        log(f"blend: {system2d} x {1 - w3d:.2f} + {system3d} x {w3d:.2f}; 3D present on {n3}/{len(studies)} studies; "
            f"3D timing {json.dumps({k: round(v, 3) for k, v in sys3.timing_summary().items()})}")
        return studies, blend_ranks(acc[system2d], r3, w3d)
    finally:
        sys3.close()
