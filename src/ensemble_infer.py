"""System-weighted ensemble inference over one or more weights packages.

`rsna_baseline.inference.infer_from_package` rank-averages every member **flatly**. That is
right for one package of interchangeable members, and wrong for a blend of two systems of
unequal size: pooling our 5 members with their 20 flatly would give ours 20% of the say,
whereas the blend measured on OOF (0.8421 ours / 0.8477 theirs / **0.8496 blended**) weights
the two *systems* 50/50. Reproducing the measured number therefore requires aggregating
within a system first, then across systems.

    per system s:  A_s = mean over its members of rank(pred_member)
    final:         sum_s w_s * rank(A_s),  w summing to 1

Rank at both levels because the metric reads only order (so a member that is confidently
wrong cannot dominate) and because two systems calibrated differently would otherwise not be
comparable.

Everything else — decode, slot selection, laterality, fingerprint checking, TTA windows — is
the package's own code, so a member is read exactly as it was fitted.

Time budget: members are cheap to *load* and expensive to *read over TTA windows*, and the
hidden test is ~1300 studies rather than the 3 visible here. A short probe on a subset
measures the per-window cost before anything long runs, and the window count is then fixed
**uniformly for every member**, because reducing windows for later members only would make
the two systems unequal in a way the blend weights do not account for.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_baseline import config
from rsna_baseline.config import TARGETS
from rsna_baseline.data import annotate, build_cache, lat_of, pick_slots, walk
from rsna_baseline.env import log
from rsna_baseline.inference.fingerprint import check_fingerprint
from rsna_baseline.inference.package import (adopt_config_globals, predict_member,
                                             window_starts)
from rsna_baseline.inference.submission import write_submission
from rsna_baseline.models import build_model

PROBE_STUDIES = 24        # enough to time a window, cheap enough to throw away
SAFETY = 0.85             # of the remaining budget; a submission written late is not written


def discover_systems(base="/kaggle/input") -> list[dict]:
    """Find every mounted weights package and label it by its members' `tag`.

    Mount layout is not something to hardcode: it has been `/kaggle/input/<slug>/` and is
    `/kaggle/input/datasets/<owner>/<slug>/` here, and a wrong guess fails the run after
    the queue wait. Walking for `manifest.json` is what the package's own `find_weights`
    does, and it is indifferent to all of that.

    `package_our_weights.py` stamps `tag="ours"` on our members; the pilkwang package
    leaves it empty. So the system a manifest belongs to is read from its contents rather
    than from where it happens to be mounted.
    """
    import os
    found = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if "manifest.json" not in files:
            continue
        try:
            man = json.loads((Path(root) / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        members = man.get("members")
        if not isinstance(members, list) or not members:
            continue
        tag = members[0].get("tag") or "package"
        found.append({"name": tag, "path": Path(root), "n": len(members)})
    for f in found:
        log(f"discovered system '{f['name']}': {f['n']} member(s) at {f['path']}")
    if not found:
        raise FileNotFoundError(f"no weights manifest found under {base}")
    return found


def _load(path: Path, tag: str) -> list[dict]:
    man = json.loads((Path(path) / "manifest.json").read_text())
    out = []
    for m in man["members"]:
        m = dict(m)
        m["_dir"] = Path(path)
        m["_system"] = tag
        out.append(m)
    return out


def _load_member(m, dev):
    """Build the model and prove it is the one these weights were fitted to."""
    ck = torch.load(m["_dir"] / m["file"], map_location="cpu", weights_only=False)
    model = build_model(int(m["config"]["unfreeze_last"]),
                        variant=m["config"]["variant"],
                        pool=m["config"].get("pool", "cls_mean"),
                        prior=bool(m["config"].get("prior", False))).to(dev)
    model.load_state_dict(ck["model"])
    check_fingerprint(model, dev, config.IMG, ck["fingerprint"], tag=f"{m['id']}: ")
    del ck
    return model


def _release(model, dev):
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _predict_one(m, cache, mask, idx, dev, starts):
    model = _load_member(m, dev)
    p = predict_member(model, cache, mask, idx, dev, config.IMG, starts=starts)
    _release(model, dev)
    return p


def infer(systems, dev, weights=None, out_path="submission.csv"):
    """systems: [{"name": str, "path": str|Path}]; weights: same length, defaults to equal."""
    members = []
    for s in systems:
        got = _load(Path(s["path"]), s["name"])
        log(f"system {s['name']}: {len(got)} member(s) from {s['path']}")
        members += got
    if not members:
        raise RuntimeError("no members found in any system")

    names = [s["name"] for s in systems]
    if weights is None:
        weights = [1.0 / len(names)] * len(names)
    if len(weights) != len(names) or abs(sum(weights) - 1) > 1e-6:
        raise ValueError(f"weights {weights} must match {names} and sum to 1")
    log("system weights: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(names, weights)))

    test_df = pd.read_csv(config.ROOT / "test.csv")
    test_series = pd.read_csv(config.ROOT / "test_series.csv")
    plane_map = dict(zip(test_series["SeriesInstanceUID"], test_series["Anatomical_Plane"]))
    hte = annotate(walk("test_series"))
    log(f"test header pass: {len(hte)} series")

    groups: dict[str, list] = {}
    for m in members:
        groups.setdefault(m["pixel_group"], []).append(m)
    log(f"{len(groups)} pixel group(s) across {len(members)} member(s)")

    # system -> accumulated rank matrix, and the study ids it was computed over
    acc: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    all_ids = None

    for gi, (key, gm) in enumerate(groups.items(), 1):
        adopt_config_globals(json.loads(key))
        log(f"decode group {gi}/{len(groups)}: {config.IMG}px x {config.CACHE_SLICES} "
            f"slices -> {len(gm)} member(s)")
        st_te, Cte, Mte = build_cache(pick_slots(hte, plane_map), plane_map,
                                      lat_of(hte, "test "), f"test g{gi}")
        idx = np.arange(len(st_te))
        if all_ids is None:
            all_ids = list(st_te)
        elif list(st_te) != all_ids:
            raise RuntimeError("decode groups disagree on the study list")

        starts = window_starts(Cte.shape[2], config.GROUP)

        # --- probe: separate the fixed per-member cost from the per-window cost ---
        # Timing load+predict together and dividing by windows prices the fixed part as if
        # it scaled, which inflates the estimate enormously on a small probe and would cut
        # TTA windows that the run could easily have afforded.
        probe_idx = idx[:min(PROBE_STUDIES, len(idx))]
        t0 = time.time()
        model = _load_member(gm[0], dev)
        fixed_s = time.time() - t0
        t0 = time.time()
        predict_member(model, Cte, Mte, probe_idx, dev, config.IMG, starts=starts[:1])
        per_study_per_win = (time.time() - t0) / max(len(probe_idx), 1)
        _release(model, dev)
        need_all = (fixed_s * len(gm)
                    + per_study_per_win * len(idx) * len(starts) * len(gm))
        log(f"  probe: {fixed_s:.1f}s to ready a member, "
            f"{per_study_per_win*1000:.0f}ms per study-window")
        # Read from the module, not a value bound at import: the notebook sets this once
        # the platform's real runtime limit is known, and it must take effect here.
        left = config.TIME_BUDGET - (time.time() - config.T0)
        if need_all > left * SAFETY and per_study_per_win > 0:
            # Only the window-scaled part is tradeable; the fixed part is owed regardless.
            spare = left * SAFETY - fixed_s * len(gm)
            n_win = int(spare / (per_study_per_win * len(idx) * len(gm))) if spare > 0 else 0
            n_win = max(1, min(len(starts), n_win))
            mid = (len(starts) - n_win) // 2
            log(f"  budget: {need_all/60:.0f} min needed vs {left*SAFETY/60:.0f} min usable "
                f"-> {n_win} of {len(starts)} window(s), applied to EVERY member")
            starts = starts[mid:mid + n_win]
        else:
            log(f"  budget: {need_all/60:.1f} min needed vs {left*SAFETY/60:.0f} min usable "
                f"-> all {len(starts)} window(s)")

        for k, m in enumerate(gm, 1):
            t0 = time.time()
            p = _predict_one(m, Cte, Mte, idx, dev, starts)
            r = pd.DataFrame(p).rank(pct=True).to_numpy()
            sysname = m["_system"]
            acc[sysname] = r if sysname not in acc else acc[sysname] + r
            counts[sysname] = counts.get(sysname, 0) + 1
            log(f"  [{k}/{len(gm)}] {m['_system']}/{m['id']} fold {m.get('fold')}: "
                f"{len(idx)} studies x {len(starts)} window(s) in {time.time()-t0:.0f}s")

        del Cte, Mte
        gc.collect()

    # within-system mean of member ranks, then the weighted across-system rank mean
    final = np.zeros((len(all_ids), len(TARGETS)), np.float64)
    for name, w in zip(names, weights):
        if name not in acc:
            raise RuntimeError(f"system {name} produced no predictions")
        a = acc[name] / counts[name]
        final += w * pd.DataFrame(a).rank(pct=True).to_numpy()
        log(f"system {name}: {counts[name]} member(s), weight {w:.2f}")

    sub = write_submission(final, all_ids, test_df, out_path)
    log(f"{out_path} = weighted rank mean of {len(names)} system(s) / {len(members)} "
        f"member(s); {sub.shape}; nulls {int(sub[TARGETS].isna().sum().sum())}")
    return sub
