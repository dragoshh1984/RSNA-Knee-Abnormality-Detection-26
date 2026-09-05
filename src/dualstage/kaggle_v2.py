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
                    batch: int = 4, log=print, tta: bool = False):
    """-> (study_ids, {system: rank_matrix}) for several StudyNetV2 packages at once.

    **The decode is shared.** Every StudyNetV2 package built from the same cache declares the
    same pixel group (336 px x 24 slices), so decoding once and running every system's members
    over that chunk halves the DICOM cost of a two-system blend rather than doubling it. Since
    the efficiency track scores the notebook's whole wall-clock — pip installs and DICOM reads
    included — that is worth as much as the accuracy the second system buys.

    Each system's value is the mean of its own members' per-column ranks, matching how the OOF
    blend that chose the weights was pooled; combining *across* systems is left to the caller.
    """
    from rsna_baseline import config
    from rsna_baseline.config import TARGETS
    from rsna_baseline.data import annotate, build_cache, lat_of, pick_slots, walk
    from rsna_baseline.inference.package import adopt_config_globals

    avail = find_all_packages(base)
    missing = [w for w in want if w not in avail]
    if missing:
        raise FileNotFoundError(f"missing system(s) {missing}; found {sorted(avail)}")

    # Selected by name rather than "everything mounted": a stray package must not silently
    # join the blend and change the weighting.
    picked = [(w, *avail[w]) for w in want]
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
        merged, studies_ref = {}, None
        for one in picked:
            log(f"=== sequential: {one[0]} ===")
            st_i, acc_i = predict_systems(dev, [one[0]], base=base, chunk=chunk, batch=batch,
                                          log=log, tta=tta, precision=precision,
                                          only_folds=only_folds, sequential=False)
            if studies_ref is None:
                studies_ref = st_i
            elif list(st_i) != list(studies_ref):
                raise RuntimeError("sequential systems disagreed on the study list")
            merged.update(acc_i)
        return studies_ref, merged

    t0 = time.time()
    loaded = {}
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
            mod = infer_v2.build_member(pkg / m["file"], m["config"], dev)
            _check_fingerprint(mod, dev, m, log)
            mods.append((m, mod))
        loaded[name] = (man, mods)
    log(f"readied {sum(len(v[1]) for v in loaded.values())} member(s) in {time.time()-t0:.0f}s")

    n_t = len(TARGETS)
    # Per-member, not pre-summed: the time guard below may drop a member after the first
    # chunk, and a mean is only recoverable if each member's contribution is still separable.
    # Cost is n_members x n_studies x 12 float64 - under 1 MB for five members at 1322 studies.
    per_member = {name: {m["id"]: np.zeros((len(studies), n_t), np.float64)
                         for m, _ in mods} for name, (_, mods) in loaded.items()}

    n_chunks = (len(studies) + chunk - 1) // chunk
    for c0 in range(0, len(studies), chunk):
        block = studies[c0:c0 + chunk]
        t0 = time.time()
        st, C, M = build_cache({s: slot_map[s] for s in block}, plane_map, lat_map,
                               f"v2 chunk {c0 // chunk + 1}")
        if list(st) != block:
            raise RuntimeError("build_cache reordered the chunk's studies")
        ND = infer_v2.distinct_counts(C, M)
        raw = infer_v2.slot_meta_from_headers(block, slot_map, C.shape[1])
        idx = np.arange(len(block))
        t_dec = time.time() - t0

        for name, (man, mods) in loaded.items():
            # Metadata is normalised with each package's OWN frozen training statistics.
            META = infer_v2.apply_meta(raw, M, man["meta_stats"])
            k_eval = int(mods[0][0]["config"]["k_eval"])
            if tta:
                vs = ", ".join(f"k={k}/{t.__name__ if t else 'none'}"
                               for k, t in infer_v2.TTA_VIEWS)
                log(f"  {name}: TTA on -> {len(infer_v2.TTA_VIEWS)} views [{vs}]")
            for m, mod in mods:
                p = infer_v2.predict_member(mod, C, ND, META, M, idx, dev,
                                            k_eval=k_eval, batch=batch, n_target=n_t,
                                            tta=tta,
                                            precision=precision
                                            or m["config"].get("precision", "fp32"))
                per_member[name][m["id"]][c0:c0 + len(block)] = \
                    pd.DataFrame(p).rank(pct=True).to_numpy()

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
                    loaded[name] = (man, keep)
                    log(f"    {name}: kept folds {sorted(m['fold'] for m, _ in keep)} "
                        f"(highest holdout)")

    acc = {}
    for name, (_, mods) in loaded.items():
        for _, mod in mods:
            infer_v2.release(mod, dev)
        stack = [per_member[name][m["id"]] for m, _ in mods]
        acc[name] = np.mean(stack, axis=0)
        log(f"{name}: blended {len(stack)} member(s)")
    return studies, acc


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
                   batch: int = 4, log=print, system: str = "v2dino", tta: bool = False):
    """-> (study_ids, rank_matrix (n_study, 12)) for one system. Thin wrapper."""
    studies, acc = predict_systems(dev, [system], base=base, chunk=chunk,
                                   precision=precision, only_folds=only_folds,
                                   batch=batch, log=log, tta=tta)
    return studies, acc[system]


def _check_fingerprint(model, dev, m, log) -> None:
    """Refuse a member whose rebuilt model does not reproduce its recorded output.

    Weights load into a *slightly* wrong architecture without complaint far more often than
    is comfortable. The fingerprint turns that from a quiet scoring loss into a stop.
    """
    from .v2data import META_COLS
    fp = m.get("fingerprint")
    if not fp:
        log(f"  {m['id']}: no fingerprint recorded, skipping check")
        return
    img = int(m["config"]["img"])
    g = torch.Generator().manual_seed(1234)
    imgs = torch.randint(0, 255, (1, 6, int(fp["k"]), 3, img, img),
                         generator=g, dtype=torch.uint8)
    present = torch.ones(1, 6, dtype=torch.bool)
    meta = torch.zeros(1, 6, len(META_COLS))
    with torch.no_grad():
        out = model(imgs.to(dev), present.to(dev), meta.to(dev)).float().cpu().numpy()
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

