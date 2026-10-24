"""Spirit-as-residual (NEXT_STEPS_spirit_faithful.md "Spirit-as-residual (2026-10-15)").

    logit(study) = l_indri(study) + g * delta(study)

``l_indri`` = the FROZEN indri member (its own encoder + anchored-query head, eval mode, no grad), exactly as indri
predicts: the 2D slot cache row (`cache/dualstage_24sl_336px` in training, `build_cache` on Kaggle), the metadata
standardised as in training, deterministic triplet centres at k windows per slot, the xview token geometry, fp32.
``delta`` = the trainable Spirit crop branch (`spirit.model.SpiritNet(residual=True)` output before the residual add),
``g`` = per-finding gate (`SpiritNet.res_gate`, init 0), so step 0 reproduces indri exactly.

This module holds only the indri half: building its inputs from the training caches (`IndriInputs`), the one
logit routine shared by training, the cache and deploy (`indri_logits`), and the exact per-study logit cache
(`BaseLogitCache`). Eval-mode indri at jitter=False draws no randomness, so its logits are a pure function of
(checkpoint, study, k) and caching them is exact: the cache is keyed by the checkpoint's sha256 and k.
"""

from __future__ import annotations

import hashlib
import json
import time
import types
from pathlib import Path

import numpy as np
import torch


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_indri_member(ckpt: Path, dev) -> tuple[torch.nn.Module, dict]:
    """An anchored-query v2 member's best.pt (indri, or ruru = indri + ViT-Adapter) -> (StudyNetV2 in eval mode, every
    parameter requires_grad False, the checkpoint's header).

    Built by `dualstage.infer_v2.build_member`, the Kaggle loader, so training and deploy construct the same module.
    The checkpoint carries backbone / factor_lora / xview / vit_adapter (build_member reads each from the checkpoint
    when the manifest dict lacks it); ``cfg`` only supplies backbone and meta, so any architecture recorded in the
    checkpoint header is rebuilt as trained."""
    from dualstage.infer_v2 import build_member
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    head = {k: v for k, v in ck.items() if k != "model"}
    del ck
    if not (head.get("xview") or {}).get("lq"):
        raise ValueError(f"{ckpt}: not an anchored-query (xview lq) member; the residual base needs the xview "
                         "geometry path (indri / ruru family)")
    cfg = {"backbone": head["backbone"], "meta": bool(head.get("meta", True))}
    model = build_member(Path(ckpt), cfg, dev)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model, head


def xgeo_callable(geom, xview_cfg: dict, dev):
    """The deploy geometry callable (`dualstage.xview_deploy.DeployXgeo`) on a training-cache `XviewGeometry`:
    (sel rows, centres, present, k) -> forward(xgeo=...) kwargs; theta None (no augmentation)."""
    from dualstage.xview_deploy import DeployXgeo
    cfg = types.SimpleNamespace(lq=xview_cfg.get("lq", ""), kiang=bool(xview_cfg.get("kiang", False)),
                                jerboa=bool(xview_cfg.get("jerboa", False)),
                                hellbender=bool(xview_cfg.get("hellbender", False)),
                                kiang_radius_mm=float(xview_cfg.get("kiang_radius_mm", 8.0)),
                                kiang_k=int(xview_cfg.get("kiang_k", 16)))
    return DeployXgeo(geom, cfg, dev)


@torch.no_grad()
def indri_logits(model, C, ND, META, M, rows: np.ndarray, dev, k: int, xgeo, batch: int = 4,
                 jitter: bool = False, rng: np.random.Generator | None = None, max_jit: float = 1.0,
                 autocast: bool = False) -> torch.Tensor:
    """(len(rows), 12) raw LOGITS of the frozen member, on ``dev``.

    jitter=False: `dualstage.infer_v2.predict_member`'s single-view path (= `train_v2_folds.predict`) minus the
    sigmoid: deterministic centres (`v2data.load_triplets(..., False, ...)` draws nothing from ``rng``), fp32,
    present = M > 0.5, metadata as given, xgeo from the recorded centres. jitter=True (live training base): indri's
    TRAINING windowing (k random-jittered centres, ``max_jit`` slices, from ``rng``), still eval mode / no grad, no
    affine augmentation and no slot dropout (the member is frozen; it is not being trained on these views)."""
    from dualstage.v2data import load_triplets
    was = model.training
    model.eval()
    out = []
    rng = rng if rng is not None else np.random.default_rng(0)
    for b0 in range(0, len(rows), batch):
        sel = np.asarray(rows[b0:b0 + batch], np.int64)
        present_np = M[sel] > 0.5
        cen = np.full((len(sel), M.shape[1], int(k)), -1, np.int64)
        imgs = torch.from_numpy(load_triplets(C, ND, sel, int(k), bool(jitter), rng, max_jit=max_jit,
                                              centres_out=cen)).to(dev)
        present = torch.from_numpy(present_np).to(dev)
        meta = torch.from_numpy(META[sel]).to(dev) if META is not None else None
        geo = xgeo(sel, cen, present_np, int(k))
        with torch.autocast("cuda", enabled=bool(autocast) and dev.type == "cuda"):
            z = model(imgs, present, meta, xgeo=geo)
        z = z.float()
        if not torch.isfinite(z).all():
            raise RuntimeError("non-finite indri logits")
        out.append(z)
        del imgs, geo
    model.train(was)
    return torch.cat(out) if out else torch.zeros(0, 12, device=dev)


class IndriInputs:
    """indri's study inputs from the training caches, addressed by CROP-cache index.

    Exactly what `train_v2_folds.main` hands indri: `cache_memmap.load(dualstage cache)` pixels + mask, its
    n_distinct, `normalise_meta(slot_meta, M)` (statistics over the whole cache, as in training; the Kaggle package
    freezes the same statistics into its manifest), and `XviewGeometry.from_manifest(lift3d manifest)`."""

    def __init__(self, dualstage_cache: Path, xv_manifest: Path, crop_uids: list[str], seed: int, log=print) -> None:
        from dualstage import cache_memmap
        from dualstage.v2data import normalise_meta
        from dualstage.xview import XviewGeometry
        dc, xm = Path(dualstage_cache), Path(xv_manifest)
        fb = [json.loads((d / "meta.json").read_text()).get("rules", {}).get("plane_fallback") for d in (dc, xm)]
        if fb[0] != fb[1]:
            raise SystemExit(f"{dc} plane_fallback={fb[0]!r} but {xm} plane_fallback={fb[1]!r}")
        w_uids, self.C, self.M = cache_memmap.load(dc)
        self.uids = list(w_uids)
        self.ND = np.load(dc / "n_distinct.npy")
        self.META = normalise_meta(np.load(dc / "slot_meta.npy"), self.M)
        pos = {u: r for r, u in enumerate(self.uids)}
        miss = [u for u in crop_uids if u not in pos]
        if miss:
            raise SystemExit(f"{len(miss)} crop-cache studies are not in {dc}, e.g. {miss[:2]}")
        self.rows = np.array([pos[u] for u in crop_uids], np.int64)      # crop index -> dualstage row
        self.geom = XviewGeometry.from_manifest(xm, self.uids, self.M, self.ND, seed, log)
        self.cache_dir = dc
        log(f"  RESIDUAL BASE inputs: {dc} ({len(self.uids)} studies, rows "
            f"{'identity' if (self.rows == np.arange(len(crop_uids))).all() else 'remapped'} vs the crop cache), "
            f"xview geometry {xm}")


class BaseLogitCache:
    """Exact per-study cache of the frozen member's deterministic logits at k windows per slot.

    One file per (checkpoint sha256, k): ``<root>/<sha[:16]>/k<k>.npz`` with uids (the dualstage cache's order),
    logits (N, 12) float32 (NaN where not computed), done (N,) bool, and a JSON header (checkpoint path, sha, k,
    caches). Rows are computed on demand and appended; a file whose header disagrees is refused."""

    def __init__(self, root: Path, ckpt: Path, inputs: IndriInputs, dev, log=print) -> None:
        self.root, self.ckpt, self.inputs, self.dev, self.log = Path(root), Path(ckpt), inputs, dev, log
        t0 = time.time()
        self.sha = file_sha256(self.ckpt)
        self.dir = self.root / self.sha[:16]
        self.model = None
        self.head = None
        log(f"  RESIDUAL BASE {self.ckpt} sha256 {self.sha[:16]} ({time.time() - t0:.1f}s); cache {self.dir}")

    def _member(self):
        if self.model is None:
            self.model, self.head = load_indri_member(self.ckpt, self.dev)
            self.xgeo = xgeo_callable(self.inputs.geom, self.head["xview"], self.dev)
            va, fl = self.head.get("vit_adapter"), self.head.get("factor_lora") or {}
            self.log(f"  RESIDUAL BASE member: fold {self.head.get('fold')}, {self.head.get('backbone')}, "
                     f"lq {self.head['xview'].get('lq')}, factor-LoRA r{int(fl.get('r', 0))}, "
                     f"ViT-Adapter {'blocks ' + str(list(va['blocks'])) if va else 'off'}, "
                     f"stored holdout {self.head.get('holdout')}")
        return self.model

    def release(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _path(self, k: int) -> Path:
        return self.dir / f"k{int(k)}.npz"

    def _load(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.inputs.uids)
        p = self._path(k)
        if not p.is_file():
            return np.full((n, 12), np.nan, np.float32), np.zeros(n, bool)
        z = np.load(p, allow_pickle=False)
        hdr = json.loads(str(z["header"]))
        if hdr["sha256"] != self.sha or int(hdr["k"]) != int(k) or list(z["uids"]) != self.inputs.uids:
            raise SystemExit(f"{p}: header/uids disagree with {self.ckpt} k{k} / {self.inputs.cache_dir}")
        return z["logits"].astype(np.float32), z["done"].astype(bool)

    def _save(self, k: int, logits: np.ndarray, done: np.ndarray) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        hdr = {"sha256": self.sha, "ckpt": str(self.ckpt), "k": int(k), "dualstage_cache": str(self.inputs.cache_dir),
               "rule": "spirit.residual.indri_logits(jitter=False), fp32, eval mode"}
        tmp = self._path(k).with_suffix(".tmp.npz")
        np.savez(tmp, uids=np.array(self.inputs.uids), logits=logits, done=done, header=json.dumps(hdr))
        tmp.replace(self._path(k))

    def get(self, k: int, crop_idx: np.ndarray, batch: int | None = None, chunk: int = 256) -> np.ndarray:
        """(N_crop, 12) array indexed by CROP index: logits for ``crop_idx`` (computed if missing), NaN elsewhere."""
        logits, done = self._load(k)
        rows = self.inputs.rows[np.asarray(crop_idx, np.int64)]
        todo = np.unique(rows[~done[rows]])
        if len(todo):
            t0 = time.time()
            m = self._member()
            bs = int(batch) if batch else max(1, 32 // int(k))
            self.log(f"  RESIDUAL BASE k{k}: computing {len(todo)} studies ({int(done[rows].sum())} cached), batch {bs}")
            for c0 in range(0, len(todo), chunk):
                r = todo[c0:c0 + chunk]
                z = indri_logits(m, self.inputs.C, self.inputs.ND, self.inputs.META, self.inputs.M, r, self.dev,
                                 int(k), self.xgeo, batch=bs)
                logits[r] = z.cpu().numpy()
                done[r] = True
                self._save(k, logits, done)
            self.log(f"  RESIDUAL BASE k{k}: {len(todo)} studies in {time.time() - t0:.0f}s")
        out = np.full((len(self.inputs.rows), 12), np.nan, np.float32)
        ci = np.asarray(crop_idx, np.int64)
        out[ci] = logits[rows]
        return out

    def live(self, crop_idx: np.ndarray, k: int, max_jit: float, rng: np.random.Generator) -> torch.Tensor:
        """indri's training windowing for one batch (k jittered centres), frozen, eval mode -> logits (B, 12)."""
        m = self._member()
        rows = self.inputs.rows[np.asarray(crop_idx, np.int64)]
        return indri_logits(m, self.inputs.C, self.inputs.ND, self.inputs.META, self.inputs.M, rows, self.dev,
                            int(k), self.xgeo, batch=len(rows), jitter=True, rng=rng, max_jit=float(max_jit),
                            autocast=True)


def member_path(template: str, fold: int, project: Path) -> Path:
    """--residual-base template -> fold ``fold``'s checkpoint ({fold}; {fsuf} = '' for fold 0, '-f<k>' otherwise)."""
    p = Path(str(template).format(fold=fold, fsuf=("" if fold == 0 else f"-f{fold}")))
    return p if p.is_absolute() else Path(project) / p


def checkpoint_fold(path: Path) -> int | None:
    f = torch.load(path, map_location="cpu", weights_only=False).get("fold")
    return None if f is None else int(f)


def oof_base_logits(template: str, folds: np.ndarray, idx: np.ndarray, k: int, root: Path, inputs: IndriInputs,
                    dev, project: Path, exclude_fold: int | None = None, log=print) -> tuple[np.ndarray, dict]:
    """HONEST training base (--residual-base-train oof): every study in ``idx`` (crop indices) gets the logits of the
    indri member of the fold that study is HELD OUT in (``folds[i]``), i.e. indri's genuine out-of-fold logits at k.

    Each member goes through its own exact `BaseLogitCache` (keyed by its sha256 and k), so the OOF cache is shared by
    every arm and every outer fold: building it once for all five folds costs one k-pass over the 4407 studies.
    ``exclude_fold`` (the outer fold being trained) must not appear in ``idx``: its member would see its own holdout.
    -> ((N_crop, 12) array, NaN outside ``idx``; {fold: checkpoint path})."""
    idx = np.asarray(idx, np.int64)
    out = np.full((len(inputs.rows), 12), np.nan, np.float32)
    used = {}
    for j in sorted({int(x) for x in folds[idx]}):
        if exclude_fold is not None and j == int(exclude_fold):
            raise SystemExit(f"oof base: outer fold {j} appears among the training studies")
        ck = member_path(template, j, project)
        cf = checkpoint_fold(ck)
        if cf is not None and cf != j:
            raise SystemExit(f"oof base: {ck} is fold {cf}, not fold {j}: its logits on fold {j} would be in-sample")
        sub = idx[folds[idx] == j]
        bl = BaseLogitCache(root, ck, inputs, dev, log)
        out[sub] = bl.get(int(k), sub)[sub]
        bl.release()
        used[j] = str(ck)
        log(f"  RESIDUAL OOF BASE fold {j}: {len(sub)} studies from {ck} (held out there) at k{k}")
    if not np.isfinite(out[idx]).all():
        raise RuntimeError("oof base: missing logits after the build")
    return out, used
