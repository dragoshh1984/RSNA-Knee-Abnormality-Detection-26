"""Inference from an attached package of trained members — cell 30 of the notebook."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import config
from ..config import (EVAL_BATCH, RULES_LEGACY, RULES_NATIVE, RULES_OPT_IN, SLOTS, TARGETS,
                      TIME_BUDGET)
from ..data import annotate, build_cache, lat_of, pick_slots, walk
from ..env import log
from ..models import build_model
from .fingerprint import WeightsError, check_fingerprint
from .submission import write_submission

def find_weights(name="manifest.json"):
    """Locate a mounted weights package, or return None if none is attached.

    Same shape as `find_label_table`: the notebook must keep working for a reader who
    attaches nothing, so absence is a path rather than an error. What must not be silent
    is a package that is attached and unusable, and that is what `load_weights` refuses.
    """
    import json
    base = Path("/kaggle/input")
    if not base.is_dir():
        return None
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("train_series", "test_series")]
        if name not in files:
            continue
        # The manifest decides, not the filenames beside it. Testing for a naming
        # convention makes the search agree with whatever the packager happened to call
        # its files last, which is a second definition of what a package is.
        try:
            man = json.loads((Path(root) / name).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(man.get("members"), list) and man["members"]:
            missing = [m["file"] for m in man["members"]
                       if not (Path(root) / m["file"]).is_file()]
            if missing:
                raise WeightsError(
                    f"{root} holds a manifest listing {len(man['members'])} members but "
                    f"{len(missing)} of their files are absent (first {missing[0]!r})")
            return Path(root)
    return None

# How a member is read at inference. Overlapping windows over the slices the cache
# already holds cost forward passes and no extra decoding, which is the cheap direction
# to spend; and averaging probabilities rather than logits is an arithmetic mean of risk
# rather than a geometric mean of odds, which orders studies differently. Both were
# chosen by measuring them on the folds each member held out rather than by argument.
TTA_OVERLAP = True
TTA_POOL = "prob"


def window_starts(n_slice, group, overlap=None):
    """Where each TTA window begins."""
    overlap = TTA_OVERLAP if overlap is None else overlap
    if overlap and n_slice >= group:
        return list(range(n_slice - group + 1))
    return [g * group for g in range(max(n_slice // group, 1))]


@torch.no_grad()
def predict_member(model, cache, mask, idx, dev, img_size, group=None, pool=None,
                   starts=None):
    """One member's predictions, averaged over its TTA windows.

    `starts` is a parameter rather than always derived here so that a caller which has
    measured what the remaining time affords can read a member over fewer windows. Passing
    it is how the reduction becomes visible in one place instead of being re-derived.
    """
    group = config.GROUP if group is None else group
    pool = TTA_POOL if pool is None else pool
    starts = window_starts(cache.shape[2], group) if starts is None else list(starts)
    if not starts:
        raise ValueError("predict_member was given no windows to average over")
    model.eval()
    out = []
    for b in range(0, len(idx), EVAL_BATCH):
        sel = idx[b:b + EVAL_BATCH]
        m = torch.from_numpy(mask[sel]).to(dev)
        acc = None
        for st in starts:
            rows = torch.from_numpy(
                np.ascontiguousarray(cache[sel, :, st:st + group])).to(dev)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                z = model(rows, m, img_size).float()
            v = z if pool == "logit" else torch.sigmoid(z)
            acc = v if acc is None else acc + v
        v = acc / len(starts)
        out.append((torch.sigmoid(v) if pool == "logit" else v).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(TARGETS)), np.float32)

def infer_from_package(path, dev):
    """Predict the test split from an attached package of trained members.

    The alternative below - learning the weights inside the scored run - spends the whole
    allowance on the training corpus every time the notebook is submitted, and caps the
    model at what nine hours on one accelerator can fit. Neither is necessary: a notebook
    may attach a dataset, and weights are a dataset. What the scored run then does is the
    part that cannot be done in advance, because the studies are not known in advance.

    Members are grouped by the pixels they need. Two members fitted at different
    resolutions are different functions of the same study and cannot share a decode; two
    fitted alike can, and that is the whole reason the grouping exists rather than a
    decode per member.
    """
    import json
    man = json.loads((Path(path) / "manifest.json").read_text())
    members = man["members"]
    log(f"weights package: {len(members)} member(s) from {path}")

    test_df = pd.read_csv(config.ROOT / "test.csv")
    test_series = pd.read_csv(config.ROOT / "test_series.csv")
    plane_map = dict(zip(test_series["SeriesInstanceUID"],
                         test_series["Anatomical_Plane"]))
    hte = annotate(walk("test_series"))
    log(f"test header pass: {len(hte)} series")

    groups = {}
    for m in members:
        groups.setdefault(m["pixel_group"], []).append(m)

    per_member = []
    fixed_s = per_win_s = None
    for gi, (key, gm) in enumerate(groups.items(), 1):
        cfg = json.loads(key)
        adopt_config_globals(cfg)
        log(f"decode group {gi}/{len(groups)}: {cfg['img']}px x {cfg['slices']} slices, "
            f"crop {cfg['crop_mm']} mm -> {len(gm)} member(s)")
        st_te, Cte, Mte = build_cache(pick_slots(hte, plane_map), plane_map,
                                      lat_of(hte, "test "), f"test g{gi}")
        idx = np.arange(len(st_te))

        # What the remaining time affords. A member costs a fixed part - loading the
        # checkpoint, building the encoder, checking the fingerprint - plus a part that
        # scales with the number of TTA windows it is read over. Only the second is worth
        # trading, and only the first member can measure either, because the size of the
        # test set is not something the notebook is told.
        #
        # Both parts are timed separately. Dividing a member's whole wall time by its
        # window count prices the fixed part as if it scaled, so every reduction inflates
        # the estimate that caused it and the estimate runs away from the truth.
        #
        # Windows are surrendered before members. A dropped window costs one view of a
        # study that other windows also see; a dropped member costs an independent vote,
        # which is what an ensemble is made of. The question asked before each member is
        # whether ONE more fits - not whether all the rest do, which would abandon an
        # ensemble that could still have run most of itself.
        starts = window_starts(Cte.shape[2], config.GROUP)
        order = sorted(gm, key=lambda m: -(m.get("holdout") or 0))
        left_after = sum(len(g) for j, (_, g) in enumerate(groups.items(), 1) if j > gi)
        for k, m in enumerate(order):
            left = TIME_BUDGET - (time.time() - config.T0)
            remaining = (len(order) - k) + left_after
            if fixed_s is not None and per_win_s is not None:
                # Leave a tenth of what is left unspent: the estimate comes from one
                # member on one machine, and a submission written late is not written.
                afford = max(left * 0.9, 0.0)
                need = fixed_s + len(starts) * per_win_s
                if need * remaining > afford:
                    room = afford / max(remaining, 1)
                    n_win = int((room - fixed_s) / per_win_s) if per_win_s > 0 else 0
                    n_win = max(1, min(len(starts), n_win))
                    if fixed_s + per_win_s > afford:
                        log(f"  {left / 60:.0f} min left: stopping after {k} of "
                            f"{len(order)} in this decode group; not one more member "
                            f"fits, at any window count")
                        break
                    if n_win < len(starts):
                        mid = (len(starts) - n_win) // 2
                        log(f"  {left / 60:.0f} min left, {remaining} member(s) to go: "
                            f"{n_win} window(s) each instead of {len(starts)}")
                        starts = starts[mid:mid + n_win]
            t0 = time.time()
            ck = torch.load(Path(path) / m["file"], map_location="cpu",
                            weights_only=False)
            model = build_model(int(m["config"]["unfreeze_last"]),
                                variant=m["config"]["variant"],
                                pool=m["config"].get("pool", "cls_mean"),
                                prior=bool(m["config"].get("prior", False))).to(dev)
            model.load_state_dict(ck["model"])
            check_fingerprint(model, dev, config.IMG, ck["fingerprint"], tag=f"{m['id']}: ")
            t_ready = time.time()
            p = predict_member(model, Cte, Mte, idx, dev, config.IMG, starts=starts)
            per_member.append({"id": m["id"], "ids": st_te, "pred": p,
                               "holdout": m.get("holdout")})
            fixed_s = t_ready - t0
            per_win_s = (time.time() - t_ready) / max(len(starts), 1)
            log(f"  {m['id']} fold {m['fold']}: predicted {len(idx)} studies over "
                f"{len(starts)} window(s) in {time.time() - t0:.0f}s")
            del model, ck
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del Cte, Mte
        gc.collect()

    # Rank rather than probability, because the metric reads order and two members
    # calibrated differently would otherwise have unequal say. Every member covers every
    # test study, so the mean is over the same set each time and needs no weighting to be
    # comparable; weighting by a fold's holdout would import into the test set a
    # difference measured on a few hundred training studies.
    all_ids = sorted({s for m in per_member for s in m["ids"]})
    pos = {s: i for i, s in enumerate(all_ids)}
    acc = np.zeros((len(all_ids), len(TARGETS)), np.float64)
    for m in per_member:
        r = pd.DataFrame(m["pred"]).rank(pct=True).to_numpy()
        acc[[pos[s] for s in m["ids"]]] += r
    acc /= max(len(per_member), 1)

    sub = write_submission(acc, all_ids, test_df, "submission.csv")
    log(f"submission.csv = rank mean of {len(per_member)} member(s); {sub.shape}; "
        f"nulls {int(sub[TARGETS].isna().sum().sum())}")
    return sub


def adopt_config_globals(cfg):
    """Point the pixel path at what one group of members was fitted on."""
    config.CACHE_IMG = config.IMG = int(cfg["img"])
    config.GROUP = int(cfg["group"])
    config.CACHE_SLICES = int(cfg["slices"])
    config.N_GROUP = max(config.CACHE_SLICES // config.GROUP, 1)
    config.CROP_MM = float(cfg["crop_mm"])
    config.SLICE_BAND = tuple(float(x) for x in cfg["band"])
    # The four decisions that change what a slice is. A member fitted under one reading
    # and decoded under another gets pixels its weights never saw, with every shape
    # still agreeing, so an unrecognised name is refused rather than defaulted.
    rules = cfg.get("rules") or RULES_NATIVE
    # `plane_fallback` is an opt-in rule with no legacy twin (absent from both dicts so that
    # every pre-existing package keeps its exact rules); it decides which series fill the
    # slots, so it travels with the member like the four above. Validated by its own owner.
    opt_in = {k: v for k, v in rules.items() if k in RULES_OPT_IN}
    for k, v in opt_in.items():
        if v not in RULES_OPT_IN[k]:
            raise WeightsError(f"the members record {k}={v!r}; this pipeline knows {RULES_OPT_IN[k]}")
    unknown = {k: v for k, v in rules.items()
               if k not in RULES_OPT_IN and (
                   k not in RULES_NATIVE
                   or v not in (RULES_NATIVE[k], RULES_LEGACY[k]))}
    if unknown:
        raise WeightsError(f"the members record pixel rules this pipeline cannot "
                           f"reproduce: {unknown}")
    config.RULES = {**RULES_NATIVE, **rules}
    if [s[0] for s in SLOTS] != list(cfg["slots"]):
        raise WeightsError(
            f"the members were fitted on slots {cfg['slots']} and this pipeline defines "
            f"{[s[0] for s in SLOTS]}; a weight would be read against the wrong slot")
