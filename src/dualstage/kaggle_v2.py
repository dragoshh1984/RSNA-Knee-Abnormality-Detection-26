"""Notebook-facing inference for the `v2dino` system on Kaggle.

Returns a **rank matrix**, not a submission, so the caller can either write it alone or
combine it with other systems under one weighting rule.

Why this is not folded into `ensemble_infer.infer`: that function decodes one whole pixel
group at a time and holds it while every member of the group runs. For the baseline systems
the largest such cache is 448 px x 12 slices ~= 17.5 GB for 1300 studies, which fits Kaggle's
~29 GB host. v2 needs **336 px x 24 slices = ~16.3 MB per study**, i.e. **~21 GB at 1300
studies** — more than anything that has run there, on a box where a second copy of anything
is fatal.

So the loop is inverted. The five fold models are tiny (88 MB each, ~440 MB total) and stay
resident on the GPU; the *pixels* are what gets chunked. Peak host RAM is one chunk instead
of the whole test set, and the fixed cost of readying a member is paid once rather than once
per chunk.

Everything else matches how the 0.8486 OOF was measured: fp32, ``k_eval=6`` deterministic
triplet centres, no TTA, frozen metadata statistics from the manifest.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import infer_v2

CHUNK_STUDIES = 384          # ~6.3 GB of pixels at 336px x 24 slices x 6 slots


def find_all_packages(base="/kaggle/input") -> dict:
    """-> {system_name: (path, manifest)} for every mounted StudyNetV2 package."""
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
        members = man.get("members") or []
        if members and members[0].get("kind") == "dualstage_v2":
            found[man["system"]] = (Path(root), man)
        elif man.get("kind") == "sil_latent":
            # The text-aligned latent member is NOT a StudyNetV2: a frozen tower + a small head. It declares the
            # same pixel group (336 px x 24 slices), so it rides the SAME chunked decode as everything else.
            found[man["system"]] = (Path(root), man)
    return found


def find_package(base="/kaggle/input", system: str = "v2dino") -> Path:
    """Locate the mounted v2 weights package by walking for its manifest.

    The mount layout is never hardcoded: it has been ``/kaggle/input/<slug>/`` and is
    ``/kaggle/input/datasets/<owner>/<slug>/``, and the uploader re-extracts a zip under a
    folder named after the archive. Two wrong guesses already cost failed pushes.
    """
    import os
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("system") == system:
            return Path(root)
    raise FileNotFoundError(f"no '{system}' weights manifest found under {base}")


def predict_systems(dev, want: list, base="/kaggle/input", chunk: int = CHUNK_STUDIES,
                    precision: str | None = None, only_folds: list | None = None,
                    sequential: bool = False,
                    batch: int = 4, log=print, tta: bool = False,
                    probes: list | None = None, knn: bool = False, cache_builder=None,
                    rank_scope: str = "chunk", tta_by_system: dict | None = None,
                    devices: list | None = None):
    """-> (study_ids, {system: rank_matrix}) for several StudyNetV2 packages at once.

    ``cache_builder`` replaces ``build_cache`` (same signature and return) for each chunk; None keeps
    ``build_cache``. `lift3d.infer3d.Lift3DSystem.cache_builder` uses it to serve the 2D cache from the
    3D branch's full decode, so a 2D + 3D blend decodes every slice once.

    ``tta_by_system`` gives ONE system its own view list, overriding ``tta`` for that system only:
    ``{"wmil": infer_v2.TTA_VIEWS, "bharalcv5": None}`` runs full TTA on the window-MIL half and a single
    view on the anchored half. A value of None means no TTA for that system. This exists because runtime is
    multiplicative across a blend: 10 members x 16 triplets overran the 9 h cap on submission 56341143, and the
    only way to keep TTA in a two-system blend is to spend the triplet budget unevenly.

    ``rank_scope`` "chunk" (default, what every earlier notebook ran) ranks each member's probabilities within its
    chunk; "all" keeps them raw and ranks each member once over ALL studies - the per-label ranking the OOF blend
    sweeps use (`lift3d.infer3d.predict_blend` passes it).

    **The decode is shared.** Every StudyNetV2 package built from the same cache declares the
    same pixel group (336 px x 24 slices), so decoding once and running every system's members
    over that chunk halves the DICOM cost of a two-system blend rather than doubling it. Since
    the efficiency track scores the notebook's whole wall-clock — pip installs and DICOM reads
    included — that is worth as much as the accuracy the second system buys.

    Each system's value is the mean of its own members' per-column ranks, matching how the OOF
    blend that chose the weights was pooled; combining *across* systems is left to the caller.

    ``devices`` (docs/analysis_d4_blend.md 5.1): members are dealt round-robin across these devices and each device
    runs its own members in a thread, concurrently, on the shared chunk decode. None (default) = every visible CUDA
    device when ``dev`` is CUDA (Kaggle's NvidiaTeslaT4 shape is T4 x2), else ``[dev]``. A member's predictions do
    not depend on which device ran it (per-member deterministic, fingerprint-checked on its own device), so this
    changes wall-clock only. ``dev`` stays the device for probes / kNN / the latent member.
    """
    from rsna_baseline import config
    from rsna_baseline.config import TARGETS
    from rsna_baseline.data import annotate, build_cache, lat_of, pick_slots, walk
    from rsna_baseline.inference.package import adopt_config_globals

    if rank_scope not in ("chunk", "all"):
        raise ValueError(f"rank_scope must be 'chunk' or 'all', got {rank_scope!r}")
    tta_by_system = dict(tta_by_system or {})
    stray = sorted(set(tta_by_system) - set(want))
    if stray:
        raise ValueError(f"tta_by_system names system(s) not in the blend: {stray}")
    avail = find_all_packages(base)
    missing = [w for w in want if w not in avail]
    if missing:
        raise FileNotFoundError(f"missing system(s) {missing}; found {sorted(avail)}")

    # Selected by name rather than "everything mounted": a stray package must not silently
    # join the blend and change the weighting.
    picked = [(w, *avail[w]) for w in want]
    sil_picked = [(w, p, m) for (w, p, m) in picked if m.get("kind") == "sil_latent"]
    picked = [(w, p, m) for (w, p, m) in picked if m.get("kind") != "sil_latent"]
    if not picked:
        raise RuntimeError("at least one StudyNetV2 package is needed; the latent member shares its decode")
    groups = {json.dumps(infer_v2.pixel_group_of(m), sort_keys=True) for _, _, m in picked}
    if len(groups) != 1:
        raise RuntimeError(f"systems declare {len(groups)} different pixel groups; a shared "
                           f"decode would feed some members pixels they were not fitted on")
    adopt_config_globals(infer_v2.pixel_group_of(picked[0][2]))
    log(f"decode (shared by {len(picked)} system(s)): {config.IMG}px x "
        f"{config.CACHE_SLICES} slices, crop {config.CROP_MM}mm, band {config.SLICE_BAND}")

    test_series = pd.read_csv(config.ROOT / "test_series.csv")
    plane_map = dict(zip(test_series["SeriesInstanceUID"], test_series["Anatomical_Plane"]))
    hte = annotate(walk("test_series"))
    slot_map = pick_slots(hte, plane_map)
    lat_map = lat_of(hte, "test ")
    studies = sorted(slot_map)
    log(f"test: {len(hte)} series -> {len(studies)} studies with at least one slot")

    # ---- sequential mode ----------------------------------------------------------- #
    # The shared decode requires every member of every system to be resident at once, which
    # is what makes a two-system blend impossible here: 5 C-RADIO members are 12.2 GB and 5
    # DINOv2-base are ~1.8 GB, so together they fill a 14.56 GB T4 and OOM on a 60 MB alloc.
    # Sequential mode trades the shared decode for memory - each system decodes its own pass,
    # costing one extra full decode (~1758 s at 1322 studies) and capping residency at the
    # largest single system. Same predictions either way; only the schedule differs.
    if sequential and len(picked) > 1:
        if knn or probes:
            raise NotImplementedError("sequential mode does not carry probes / kNN memory")
        merged, studies_ref = {}, None
        for one in picked:
            log(f"=== sequential: {one[0]} ===")
            st_i, acc_i = predict_systems(dev, [one[0]], base=base, chunk=chunk, batch=batch,
                                          log=log, tta=tta, precision=precision,
                                          only_folds=only_folds, sequential=False,
                                          cache_builder=cache_builder, rank_scope=rank_scope,
                                          tta_by_system={k: v for k, v in tta_by_system.items()
                                                         if k == one[0]})
            if studies_ref is None:
                studies_ref = st_i
            elif list(st_i) != list(studies_ref):
                raise RuntimeError("sequential systems disagreed on the study list")
            merged.update(acc_i)
        return studies_ref, merged

    if devices is None:
        n_cuda = torch.cuda.device_count() if dev.type == "cuda" else 0
        devices = [torch.device(f"cuda:{i}") for i in range(n_cuda)] if n_cuda >= 2 else [dev]
    devices = [torch.device(d) for d in devices]
    log(f"devices: {[str(d) for d in devices]} (torch sees {torch.cuda.device_count()} CUDA device(s))")
    dev_of: dict = {}                  # member id -> device it was built, fingerprinted and run on

    t0 = time.time()
    loaded = {}
    sil_cache: dict = {}
    for name, pkg, man in picked:
        log(f"{name}: {len(man['members'])} member(s) at {pkg}, CV {man['cv_mean']:.4f}")
        mods = []
        members = sorted(man["members"], key=lambda x: x["fold"])
        if only_folds is not None:
            members = [m for m in members if int(m["fold"]) in set(only_folds)]
            if not members:
                raise RuntimeError(f"{name}: only_folds={only_folds} selected no members")
            log(f"{name}: restricted to folds {sorted(int(m['fold']) for m in members)} "
                f"of {len(man['members'])}")
        for m in members:
            mdev = devices[len(dev_of) % len(devices)]
            mod = infer_v2.build_member(pkg / m["file"], m["config"], mdev)
            _check_fingerprint(mod, mdev, m, log)
            dev_of[m["id"]] = mdev
            mods.append((m, mod))
        loaded[name] = (man, mods)
    log(f"readied {sum(len(v[1]) for v in loaded.values())} member(s) in {time.time()-t0:.0f}s")

    # Which members carry an in-network xview arm (anchored queries): they need per-token geometry per chunk.
    xv_members = {}
    for name, (_, mods) in loaded.items():
        for m, mod in mods:
            if getattr(mod, "xv_lq", None) is None and getattr(mod, "xv_block", None) is None \
                    and getattr(mod, "xv_pos", None) is None:
                continue
            from .xview import XviewConfig
            xv = m["config"].get("xview") or {}
            if not xv:
                raise RuntimeError(f"member {m['id']} was built with an xview arm but its config carries no "
                                   f"'xview' block; the deploy geometry cannot be configured")
            xv_members[m["id"]] = XviewConfig(**xv)
    if xv_members:
        log(f"xview arms need deploy geometry: {sorted(xv_members)}")

    # Frozen-encoder linear probes ride the SAME decode: they read the chunk's pixel cache after
    # the members do, at no extra DICOM cost. Raw probabilities are accumulated (not ranked per
    # chunk) and returned under `probe:<tag>`; the caller ranks once over the whole test set.
    fps = []
    if probes:
        from .frozen_probe import FrozenProbe, find_frozen_packages
        avail = find_frozen_packages(base)
        for tag in probes:
            if tag not in avail:
                raise FileNotFoundError(f"frozen probe {tag!r} not mounted; found {sorted(avail)}")
            fp = FrozenProbe(avail[tag][0], avail[tag][1], dev, log=log)
            fp.check_fingerprint(log)
            fps.append(fp)
    probe_raw = {fp.tag: np.zeros((len(studies), len(TARGETS)), np.float64) for fp in fps}

    # kNN memory readout (models/knn-memory-wmil): each wmil member votes against its OWN fold's
    # training windows, from one extra (k_eval=6, untransformed) pass — the view the OOF used.
    # Raw scores are accumulated like the probes and ranked once by the caller.
    knn_mem, kman = {}, None
    if knn:
        from .knn_memory import HostMemory, find_memory_package, knn_member_scores
        if "wmil" not in loaded:
            raise RuntimeError("knn=True needs the wmil system")
        kpkg, kman = find_memory_package(base)
        for m, _ in loaded["wmil"][1]:
            fe = next((e for e in kman["folds"] if int(e["fold"]) == int(m["fold"])), None)
            if fe is None:
                raise FileNotFoundError(f"no kNN memory for wmil fold {m['fold']}")
            knn_mem[m["id"]] = HostMemory(kpkg / fe["file"], fe, log=log)
        log(f"knn memory: {len(knn_mem)} fold memories, k={kman['k']}, top-{kman['topk']}, "
            f"k_eval={kman['k_eval']}, frac={kman['frac']}")
    knn_raw = {mid: np.zeros((len(studies), len(TARGETS)), np.float64) for mid in knn_mem}

    n_t = len(TARGETS)
    # Per-member, not pre-summed: the time guard below may drop a member after the first
    # chunk, and a mean is only recoverable if each member's contribution is still separable.
    # Cost is n_members x n_studies x 12 float64 - under 1 MB for five members at 1322 studies.
    per_member = {name: {m["id"]: np.zeros((len(studies), n_t), np.float64)
                         for m, _ in mods} for name, (_, mods) in loaded.items()}
    # The latent member is a single "member" under its own system name, so the existing per-system mean works.
    for _n, _p, _m in sil_picked:
        per_member[_n] = {_n: np.zeros((len(studies), n_t), np.float64)}

    n_chunks = (len(studies) + chunk - 1) // chunk
    for c0 in range(0, len(studies), chunk):
        block = studies[c0:c0 + chunk]
        t0 = time.time()
        st, C, M = (cache_builder or build_cache)({s: slot_map[s] for s in block}, plane_map, lat_map,
                                                  f"v2 chunk {c0 // chunk + 1}")
        if list(st) != block:
            raise RuntimeError("build_cache reordered the chunk's studies")
        ND = infer_v2.distinct_counts(C, M)
        raw = infer_v2.slot_meta_from_headers(block, slot_map, C.shape[1])
        idx = np.arange(len(block))
        t_dec = time.time() - t0

        # Per-token 3D geometry for the anchored query arms, from the headers of the files this decode ordered.
        # Built once per chunk and shared by every member that needs it (they share k_eval and the decode).
        xgeo_of = {}
        if xv_members:
            from . import xview_deploy
            t_g = time.time()
            geom = xview_deploy.geometry_for_chunk(block, slot_map, lat_map, M, ND, log=log)
            for mid, xcfg in xv_members.items():
                xgeo_of[mid] = xview_deploy.DeployXgeo(geom, xcfg, dev_of[mid])
            log(f"  xview geometry for {len(xgeo_of)} member(s) in {time.time() - t_g:.0f}s")

        for name, pkg, man_s in sil_picked:
            from . import infer_sil
            sm = sil_cache.get(name)
            if sm is None:
                sm = infer_sil.build_member(pkg / man_s["head"], dev)
                infer_sil.load_encoder_weights(sm, torch.load(pkg / man_s["tower"], map_location="cpu"))
                got = infer_sil.fingerprint(sm, dev)
                if abs(got - float(man_s["fingerprint"])) > 1e-3:
                    raise RuntimeError(f"{name}: fingerprint {got:.6f} != manifest {man_s['fingerprint']:.6f}")
                log(f"  {name}: latent member ready, fingerprint ok ({got:.4f})")
                sil_cache[name] = sm
            ps = infer_sil.predict_member(sm, C, ND, M, idx, dev, batch=batch, n_target=n_t)
            per_member[name][name][c0:c0 + len(block)] = \
                pd.DataFrame(ps).rank(pct=True).to_numpy() if rank_scope == "chunk" else ps

        jobs = []                      # (system, member, model, META, k_eval, views)
        for name, (man, mods) in loaded.items():
            # Metadata is normalised with each package's OWN frozen training statistics.
            META = infer_v2.apply_meta(raw, M, man["meta_stats"])
            k_eval = int(mods[0][0]["config"]["k_eval"])
            if name in tta_by_system:
                views = tta_by_system[name] or [(k_eval, None)]
                vs = ", ".join(f"k={k}/{t.__name__ if t else 'none'}" for k, t in views)
                # One "unit" = one member forwarding one triplet, measured at 0.059 h over the whole test set.
                # Printed so the Kaggle log states the run's projected cost before it has spent it.
                units = sum(k for k, _ in views) * len(mods)
                log(f"  {name}: per-system policy -> {len(views)} view(s) [{vs}], "
                    f"{units} member-triplet unit(s) ~ {units * 0.059:.1f} h")
            else:
                views = None
                if tta:
                    pol = (infer_v2.TTA_VIEWS_K_ONLY if any(m["id"] in xgeo_of for m, _ in mods)
                           else infer_v2.TTA_VIEWS)
                    vs = ", ".join(f"k={k}/{t.__name__ if t else 'none'}" for k, t in pol)
                    log(f"  {name}: TTA on -> {len(pol)} views [{vs}]"
                        + ("  (k-only: this system carries per-token geometry)"
                           if pol is infer_v2.TTA_VIEWS_K_ONLY else ""))
            for m, mod in mods:
                jobs.append((name, m, mod, META, k_eval, views))

        def _run_device(d, dev_jobs):
            for name, m, mod, META, k_eval, views in dev_jobs:
                p = infer_v2.predict_member(mod, C, ND, META, M, idx, d,
                                            k_eval=k_eval, batch=batch, n_target=n_t,
                                            tta=tta, tta_views=views,
                                            precision=precision
                                            or m["config"].get("precision", "fp32"),
                                            xgeo=xgeo_of.get(m["id"]))
                # each member owns its own array: concurrent device threads never write the same memory
                per_member[name][m["id"]][c0:c0 + len(block)] = \
                    pd.DataFrame(p).rank(pct=True).to_numpy() if rank_scope == "chunk" else p

        by_dev = {str(d): (d, [j for j in jobs if dev_of[j[1]["id"]] == d]) for d in devices}
        t_m = time.time()
        if len(devices) == 1:
            _run_device(*by_dev[str(devices[0])])
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(devices)) as ex:
                futs = [ex.submit(_run_device, d, js) for d, js in by_dev.values() if js]
                for f in futs:
                    f.result()         # re-raises a member's exception (non-finite guard, OOM) in this thread
        log(f"  members: {len(jobs)} on {len(devices)} device(s) in {time.time() - t_m:.0f}s")

        for fp in fps:
            tp = time.time()
            probe_raw[fp.tag][c0:c0 + len(block)] = fp.run_chunk(C, M)
            log(f"  probe:{fp.tag}: {len(block)} studies in {time.time() - tp:.0f}s")

        if knn_mem:
            tk = time.time()
            man_w, mods_w = loaded["wmil"]
            META_w = infer_v2.apply_meta(raw, M, man_w["meta_stats"])
            for m, mod in mods_w:
                mdev = dev_of[m["id"]]
                dm = knn_mem[m["id"]].to(mdev)
                knn_raw[m["id"]][c0:c0 + len(block)] = knn_member_scores(
                    mod, C, ND, META_w, M, idx, mdev, dm, k_eval=int(kman["k_eval"]),
                    batch=batch, topk=int(kman["topk"]), k=int(kman["k"]))
                del dm
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            log(f"  knn: {len(block)} studies x {len(mods_w)} member(s) in {time.time() - tk:.0f}s")

        t_chunk = time.time() - t0
        del C, M, ND, raw
        gc.collect()
        log(f"  chunk {c0 // chunk + 1}: {len(block)} studies · decode {t_dec:.0f}s · "
            f"total {t_chunk:.0f}s")

        # ---- time guard -------------------------------------------------------------- #
        # Measured on the FIRST real chunk, because a 3-study sample cannot see per-chunk
        # cost: it runs one chunk, the hidden test runs several, and the pixel cache alone
        # goes from 0.0 GB to ~6.3 GB per chunk. A 5-member fp32 RADIO run was projected
        # from that sample at 8.0 h, overran the 9 h cap, and scored the 0.5 benchmark - a
        # total loss, because nothing here degraded.
        #
        # Per-member predictions are kept separately, so shedding a member is just dropping
        # it from the mean. No chunk is re-decoded and every study stays scored by the SAME
        # membership - a blend assembled from different member sets per chunk would be a
        # different model on different studies.
        if c0 == 0 and n_chunks > 1:
            n_mem = sum(len(v[1]) for v in loaded.values())
            per_mem = max((t_chunk - t_dec) / max(n_mem, 1), 1e-6)
            left = config.TIME_BUDGET - (time.time() - config.T0)
            need = (n_chunks - 1) * t_chunk
            if need > left:
                fits = int((left / (n_chunks - 1) - t_dec) / per_mem)
                fits = max(1, min(n_mem, fits))
                log(f"  TIME GUARD: {need:.0f}s needed for {n_chunks - 1} more chunk(s), "
                    f"{left:.0f}s of TIME_BUDGET left -> keeping {fits}/{n_mem} member(s)")
                for name, (man, mods) in loaded.items():
                    keep = sorted(mods, key=lambda x: -x[0].get("holdout", 0.0))[:fits]
                    kept_ids = {m["id"] for m, _ in keep}
                    for m, mod in mods:
                        if m["id"] not in kept_ids:
                            infer_v2.release(mod, dev)
                            per_member[name].pop(m["id"], None)
                            knn_raw.pop(m["id"], None)
                    loaded[name] = (man, keep)
                    log(f"    {name}: kept folds {sorted(m['fold'] for m, _ in keep)} "
                        f"(highest holdout)")

    acc = {}
    for name, (_, mods) in loaded.items():
        for _, mod in mods:
            infer_v2.release(mod, dev)
        stack = [per_member[name][m["id"]] for m, _ in mods]
        if rank_scope == "all":
            stack = [pd.DataFrame(s).rank(pct=True).to_numpy() for s in stack]
        acc[name] = np.mean(stack, axis=0)
        log(f"{name}: blended {len(stack)} member(s)")
    for name, _p, _m in sil_picked:
        # One member, so the per-system mean is the member itself; rank it globally when asked, exactly as the
        # StudyNetV2 systems above are ranked, or the two halves would be on different scales in the blend.
        v = per_member[name][name]
        acc[name] = pd.DataFrame(v).rank(pct=True).to_numpy() if rank_scope == "all" else v
        log(f"{name}: latent member done")
    for fp in fps:
        acc[f"probe:{fp.tag}"] = probe_raw[fp.tag]          # RAW probabilities, see above
        infer_v2.release(fp.enc, dev)
    if knn_raw:
        acc["probe:knn"] = np.mean([knn_raw[k_] for k_ in sorted(knn_raw)], axis=0)   # RAW
        log(f"knn: averaged {len(knn_raw)} member memory score(s)")
    return studies, acc


def blend_with_probes(rank_sys: np.ndarray, acc: dict, weights: dict) -> np.ndarray:
    """(rank_sys + Σ w_t · rank(probe_t)) / (1 + Σ w_t) — the registered blends' arithmetic.

    `rank_sys` is a system's per-column rank matrix from `predict_system`; each probe's raw
    probabilities are ranked once over the whole test set here (the OOF blends ranked within
    fold, which is the same operation at the granularity available at test time).
    """
    out = rank_sys.astype(np.float64).copy(); tot = 1.0
    for tag, w in weights.items():
        pr = pd.DataFrame(acc[f"probe:{tag}"]).rank(pct=True).to_numpy()
        out += w * pr; tot += w
        print(f"probe {tag}: weight {w}")
    return out / tot


def blend_systems(acc: dict, weights: dict | None = None) -> np.ndarray:
    """Weighted rank-mean across systems — one rank per system, then one mean.

    Re-ranks each system before weighting so two systems calibrated differently are comparable;
    the metric reads only order, so nothing is lost by doing so.
    """
    names = sorted(acc)
    w = weights or {n: 1.0 / len(names) for n in names}
    if abs(sum(w.values()) - 1) > 1e-6:
        raise ValueError(f"weights {w} must sum to 1")
    out = np.zeros_like(next(iter(acc.values())))
    for n in names:
        out += w[n] * pd.DataFrame(acc[n]).rank(pct=True).to_numpy()
        print(f"system {n}: weight {w[n]:.2f}")
    return out


def predict_system(dev, base="/kaggle/input", chunk: int = CHUNK_STUDIES,
                   precision: str | None = None, only_folds: list | None = None,
                   batch: int = 4, log=print, system: str = "v2dino", tta: bool = False,
                   probes: list | None = None, knn: bool = False):
    """-> (study_ids, rank_matrix (n_study, 12)) for one system. Thin wrapper.
    With ``probes`` or ``knn``, returns (study_ids, rank_matrix, acc) so the caller can blend
    (the kNN memory scores sit in ``acc['probe:knn']``, so `blend_with_probes` applies as is)."""
    studies, acc = predict_systems(dev, [system], base=base, chunk=chunk,
                                   precision=precision, only_folds=only_folds,
                                   batch=batch, log=log, tta=tta, probes=probes, knn=knn)
    if probes or knn:
        return studies, acc[system], acc
    return studies, acc[system]


def _check_fingerprint(model, dev, m, log) -> None:
    """Refuse a member whose rebuilt model does not reproduce its recorded output.

    Weights load into a *slightly* wrong architecture without complaint far more often than
    is comfortable. The fingerprint turns that from a quiet scoring loss into a stop.
    """
    fp = m.get("fingerprint")
    if not fp:
        log(f"  {m['id']}: no fingerprint recorded, skipping check")
        return
    out = infer_v2.fingerprint_forward(model, dev, int(m["config"]["img"]), k=int(fp["k"])).numpy()
    got = float(out.sum())
    if abs(got - float(fp["sum"])) > 1e-2:
        raise RuntimeError(f"{m['id']}: fingerprint mismatch — recorded {fp['sum']:.4f}, "
                           f"got {got:.4f}. These weights are not being read as fitted.")
    log(f"  {m['id']} fold {m['fold']}: fingerprint ok ({got:+.4f})")


def write_submission_from_rank(studies, rank, out_path="submission.csv"):
    """Write the wide submission (one row per study, 12 target columns).

    Delegates to the package's own writer rather than reimplementing the format: it merges
    against `test.csv` so the row set and order are the platform's, and fills 0.5 for any
    study that produced no prediction — a study with no usable series still needs a row, and
    a missing one fails the whole submission rather than costing a few points.
    """
    from rsna_baseline import config
    from rsna_baseline.inference.submission import write_submission

    test_df = pd.read_csv(config.ROOT / "test.csv")
    sub = write_submission(rank, studies, test_df, out_path)
    print(f"wrote {out_path}: {len(sub)} studies, "
          f"{int(sub.isna().sum().sum())} nulls")
    return sub

