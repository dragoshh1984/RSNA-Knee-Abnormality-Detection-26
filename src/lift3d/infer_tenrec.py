"""Test-time `tenrec`: wmil ×5 k6 readout + babirusa cross-plane consensus features + per-fold tenrec heads.

Per wmil member k (fold-k checkpoint of wmil-mlp-cv5) and per test study:
  1. k6 probabilities       `infer_v2.predict_member` on the 2D cache (k_eval 6, fp32, no TTA): the production readout
  2. per-slice patch logits the babirusa dump's forward: `StudyNetV2(imgs with ONE slot present, meta, return_aux=True)`
                            -> aux["window_logits"] on the (k-1, k, k+1) triplet of each selected DICOM slice, fp32,
                            stored float16 as the dump did; selected slices = every s-th (step3) or the 2D band (band)
  3. consensus features     `lift3d_babirusa_consensus.study_features` itself, driven through its module globals
                            (same frame, lift, slice subset and top-k) -> 48 features + 6 lifted-slot flags
  4. head                   fold-k tenrec head (per label logistic, C = 0.01, fit on folds != k): the head that produced
                            fold-k's OOF. Input built by `lift3d_tenrec_stack.design`
The five members' head probabilities are pct-ranked per label over ALL test studies and averaged (rank scope "all").

Decode, 2D cache and manifests come from `lift3d.infer3d` (one full decode per study; the 2D cache cut from it is
byte-identical to `build_cache`). Only the dump's 10-line forward loop is re-stated: `scripts/lift3d_babirusa_dump.py`
imports monitor_hook unguarded and cannot be imported on Kaggle. `scripts/verify_tenrec_package.py` checks the logits
against the dump cache.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_baseline import config as bconfig
from rsna_baseline.config import SLOTS, TARGETS

from . import infer3d as I3
from . import lift as L

IMG, TOK = 336, 24
N_TARGET = len(TARGETS)


def stack_modules():
    """The 3D agent's consensus + stacking modules: shipped next to the packages on Kaggle, `scripts/` locally."""
    try:
        import lift3d_babirusa_consensus as BC
        import lift3d_tenrec_stack as S
    except ModuleNotFoundError:
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        if not (scripts / "lift3d_babirusa_consensus.py").is_file():
            raise
        sys.path.append(str(scripts))
        import lift3d_babirusa_consensus as BC
        import lift3d_tenrec_stack as S
    return BC, S


def find_head_package(base) -> tuple[Path, dict]:
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("kind") == "tenrec_head":
            return Path(root), man
    raise FileNotFoundError(f"no tenrec head package under {base}")


def kept_indices(man, ss, slice_step: int, band_only: bool) -> np.ndarray:
    """The slice subset `lift3d_babirusa_consensus.study_features` reads (its own rule, restated for the dump only)."""
    n = ss.n_slices
    idx = np.unique(np.asarray(man.band_idx[int(ss.series_idx)], dtype=int)) if band_only else np.arange(0, n, slice_step)
    return idx[(idx >= 0) & (idx < n)]


class TenrecSystem:
    def __init__(self, dev, variants=("step3",), base="/kaggle/input", log=print, workers: int | None = None,
                 study_batch: int = 8, lookahead: int = 16, dump_chunk: int = 48, k6_batch: int = 4,
                 only_folds: list | None = None):
        from dualstage import infer_v2, kaggle_v2
        from rsna_baseline.inference.package import adopt_config_globals
        t0 = time.time()
        self.dev, self.log, self.infer_v2 = dev, log, infer_v2
        self.BC, self.S = stack_modules()
        pk = kaggle_v2.find_all_packages(base)
        if "wmil" not in pk:
            raise FileNotFoundError(f"wmil weights package not mounted; found {sorted(pk)}")
        self.wpkg, self.wman = pk["wmil"]
        self.tpkg, self.tman = find_head_package(base)
        self.variants = list(variants)
        for v in self.variants:
            if v not in self.tman["variants"]:
                raise ValueError(f"unknown tenrec variant {v!r}; package has {sorted(self.tman['variants'])}")
        if list(self.tman["targets"]) != list(TARGETS) or list(self.tman["features"]) != list(self.BC.FEATS):
            raise RuntimeError("tenrec head package targets / feature order differ from the code")
        adopt_config_globals(infer_v2.pixel_group_of(self.wman))
        members = sorted(self.wman["members"], key=lambda m: m["fold"])
        if only_folds is not None:
            members = [m for m in members if int(m["fold"]) in set(only_folds)]
        self.members = []
        for m in members:
            want = self.tman["wmil_members"][str(m["fold"])]["id"]
            if m["id"] != want:
                raise RuntimeError(f"fold {m['fold']}: mounted wmil member {m['id']} is not the one the head pairs with ({want})")
            model = infer_v2.build_member(self.wpkg / m["file"], m["config"], dev)
            kaggle_v2._check_fingerprint(model, dev, m, log)
            self.members.append((m, model))
        self.heads = {}
        for v in self.variants:
            h = np.load(self.tpkg / self.tman["variants"][v]["file"])
            self.heads[v] = {int(m["fold"]): {k: h[k][int(m["fold"])] for k in ("mean", "scale", "coef", "intercept")}
                             for m, _ in self.members}
        self.expect = {"crop_mm": float(bconfig.CROP_MM), "band": list(bconfig.SLICE_BAND)}
        self.workers = int(workers or min(4, os.cpu_count() or 1))
        self.study_batch, self.lookahead, self.dump_chunk, self.k6_batch = study_batch, lookahead, dump_chunk, k6_batch
        self.probs = {v: {m["id"]: {} for m, _ in self.members} for v in self.variants}
        self.timing = {"studies": 0, "k6_s": 0.0, "k6_images": 0, "dump_s": 0.0, "dump_images": 0, "features_s": 0.0,
                       "head_s": 0.0, "fill2d_s": 0.0}
        log(f"tenrec {self.variants}: {len(self.members)} wmil member(s) + heads readied in {time.time() - t0:.0f}s "
            f"({self.workers} decode worker(s), dump chunk {dump_chunk})")

    # ------------------------------------------------------------------------------------------------------------ #
    def process_batch(self, names: list[str], decoded: dict, slot_map: dict, lat_map: dict) -> dict:
        from rsna_baseline.config import N_SLOT
        iv2, BC, S, dev = self.infer_v2, self.BC, self.S, self.dev
        man, pix = I3.batch_manifest(names, slot_map, lat_map, decoded)
        n = len(names)
        t = time.time()
        C = np.zeros((n, N_SLOT, int(bconfig.CACHE_SLICES), IMG, IMG), np.uint8)
        Mk = np.zeros((n, N_SLOT), np.float32)
        I3.fill_2d(C, Mk, {s: i for i, s in enumerate(names)}, man, pix)
        ND = iv2.distinct_counts(C, Mk)
        META = iv2.apply_meta(iv2.slot_meta_from_headers(names, slot_map, C.shape[1]), Mk, self.wman["meta_stats"])
        self.timing["fill2d_s"] += time.time() - t
        series = {}
        for s in names:
            try:
                series[s] = L.study_frame(man, s)[0]
            except ValueError:
                series[s] = {}                          # no usable reference slot: consensus features stay zero
        rows = {(r.study, r.slot): (int(r.offset), int(r.n_slices))
                for r in man.series.itertuples(index=False) if bool(r.geom_ok)}
        sel = {v: {} for v in self.variants}
        union = {}
        for v in self.variants:
            cfg = self.tman["variants"][v]
            for s in names:
                for slot, ss in series[s].items():
                    idx = kept_indices(man, ss, int(cfg["slice_step"]), bool(cfg["band_only"]))
                    sel[v][(s, slot)] = idx
                    union[(s, slot)] = np.union1d(union.get((s, slot), np.array([], int)), idx).astype(int)
        out = {"studies": names, "manifest": man, "pixels": pix, "C": C, "M": Mk, "series": series, "k6": {},
               "logits": {}, "features": {v: {} for v in self.variants}, "present": {v: {} for v in self.variants},
               "head": {v: {} for v in self.variants}}
        for m, model in self.members:
            fold = int(m["fold"])
            t = time.time()
            p6 = iv2.predict_member(model, C, ND, META, Mk, np.arange(n), dev, k_eval=int(m["config"]["k_eval"]),
                                    batch=self.k6_batch, n_target=N_TARGET, tta=False, precision="fp32")
            self.timing["k6_s"] += time.time() - t
            self.timing["k6_images"] += int((Mk > 0.5).sum()) * int(m["config"]["k_eval"])
            t = time.time()
            lg = np.zeros((int(man.meta["n_slices_total"]), TOK, TOK, N_TARGET), np.float16)
            with torch.no_grad():
                for i, s in enumerate(names):
                    meta = torch.from_numpy(META[i:i + 1]).to(dev)
                    for slot, ss in series[s].items():
                        idx = union[(s, slot)]
                        if not len(idx):
                            continue
                        k = L.SLOT_NAMES.index(slot)
                        present = torch.zeros((1, N_SLOT), dtype=torch.bool, device=dev)
                        present[0, k] = True
                        tri = pix[ss.series_idx][I3.triplet_index(ss.n_slices, ss.side == "R" and ss.plane == "Sagittal")[idx]]
                        for c0 in range(0, len(idx), self.dump_chunk):
                            x = tri[c0:c0 + self.dump_chunk]
                            imgs = torch.zeros((1, N_SLOT, len(x), 3, IMG, IMG), dtype=torch.uint8, device=dev)
                            imgs[0, k] = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
                            _, aux = model(imgs, present, meta, return_aux=True)
                            wl = aux["window_logits"].float()
                            if not torch.isfinite(wl).all():
                                raise RuntimeError(f"{m['id']}: non-finite window logits ({s}/{slot})")
                            lg[ss.offset + idx[c0:c0 + len(x)]] = wl.reshape(len(x), TOK, TOK, N_TARGET).half().cpu().numpy()
                            self.timing["dump_images"] += len(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            self.timing["dump_s"] += time.time() - t
            out["k6"][m["id"]], out["logits"][m["id"]] = p6, lg
            logit = np.log(p6.clip(1e-5, 1 - 1e-5) / (1 - p6.clip(1e-5, 1 - 1e-5))).astype(np.float64)
            for v in self.variants:
                cfg = self.tman["variants"][v]
                t = time.time()
                BC._G.update({"man": man, "topk": int(self.tman["topk"]), "slice_step": int(cfg["slice_step"]),
                              "band_only": bool(cfg["band_only"]), "mm": {0: lg}, "rows": {0: rows}})
                feats = np.zeros((n, N_TARGET * len(BC.FEATS)), np.float32)
                pres = np.zeros((n, N_SLOT), bool)
                for i, s in enumerate(names):
                    if series[s]:
                        _, pres[i], feats[i], _ = BC.study_features((s, 0))
                self.timing["features_s"] += time.time() - t
                t = time.time()
                h = self.heads[v][fold]
                ph = np.zeros((n, N_TARGET))
                for j in range(N_TARGET):
                    X = S.design(logit, feats, pres, j)
                    z = ((X - h["mean"][j]) / h["scale"][j]) @ h["coef"][j] + h["intercept"][j]
                    ph[:, j] = 1.0 / (1.0 + np.exp(-z))
                self.timing["head_s"] += time.time() - t
                out["features"][v][m["id"]], out["present"][v][m["id"]], out["head"][v][m["id"]] = feats, pres, ph
                for i, s in enumerate(names):
                    self.probs[v][m["id"]][s] = ph[i]
        self.timing["studies"] += n
        return out

    def run_studies(self, studies: list[str], slot_map: dict, lat_map: dict, on_batch=None, tag: str = "tenrec") -> None:
        pool = I3.spawn_pool(self.workers)
        gen = I3.iter_decoded(pool, studies, slot_map, lat_map, self.expect, self.lookahead, self.timing)
        t_run, done, batch = time.time(), 0, []
        try:
            for s, res in gen:
                batch.append((s, res))
                if len(batch) == self.study_batch:
                    o = self.process_batch([x for x, _ in batch], dict(batch), slot_map, lat_map)
                    if on_batch is not None:
                        on_batch(o)
                    done += len(batch)
                    batch = []
                    if time.time() - bconfig.T0 > bconfig.TIME_BUDGET:
                        self.log(f"  {tag}: TIME_BUDGET reached after {done}/{len(studies)} studies; the rest keep 0.5")
                        return
                    if done in (self.study_batch * 4, self.study_batch * 32):
                        per = (time.time() - t_run) / done
                        self.log(f"  {tag}: {done}/{len(studies)} studies, {per:.2f} s/study -> "
                                 f"~{per * (len(studies) - done) / 60:.0f} min left")
            if batch:
                o = self.process_batch([x for x, _ in batch], dict(batch), slot_map, lat_map)
                if on_batch is not None:
                    on_batch(o)
        finally:
            gen.close()
            pool.shutdown(wait=True, cancel_futures=True)

    def rank_matrix(self, variant: str, studies: list[str]) -> np.ndarray:
        """Mean over members of per-member pct ranks per label over `studies` (rank scope "all")."""
        mats = []
        for m, _ in self.members:
            d = self.probs[variant][m["id"]]
            raw = np.array([d[s] if s in d else np.full(N_TARGET, np.nan) for s in studies], np.float64)
            mats.append(pd.DataFrame(raw).rank(pct=True).to_numpy())
        return np.mean(mats, axis=0)

    def timing_summary(self) -> dict:
        t = dict(self.timing)
        n = max(t["studies"], 1)
        nm = max(len(self.members), 1)
        t.update({"s_per_study_member_k6": t["k6_s"] / n / nm, "s_per_study_member_dump": t["dump_s"] / n / nm,
                  "images_per_study_member_k6": t["k6_images"] / n / nm,
                  "images_per_study_member_dump": t["dump_images"] / n / nm,
                  "s_per_study_member_features": t["features_s"] / n / nm})
        return t


def predict_system(dev, variant: str = "step3", base="/kaggle/input", log=print, **kw):
    """-> (study_ids with a prediction, rank matrix) for one tenrec variant over the mounted test split."""
    sysm = TenrecSystem(dev, variants=(variant,), base=base, log=log, **kw)
    slot_map, lat_map, _ = I3.test_slots()
    studies = sorted(slot_map)
    log(f"test: {len(studies)} studies with at least one slot")
    sysm.run_studies(studies, slot_map, lat_map, tag=f"tenrec-{variant}")
    first = sysm.members[0][0]["id"]
    done = [s for s in studies if s in sysm.probs[variant][first]]
    log(f"tenrec-{variant}: {len(sysm.members)} member(s) over {len(done)}/{len(studies)} studies; timing "
        f"{json.dumps({k: round(v, 3) for k, v in sysm.timing_summary().items()})}")
    return done, sysm.rank_matrix(variant, done)
