"""One series per slot per study — cell 16 of the notebook."""

from __future__ import annotations

from .. import config
from ..config import SLOTS

# Slots the opt-in plane fallback may fill, per value of `config.RULES["plane_fallback"]`.
# The key is ABSENT from RULES_NATIVE on purpose: every cache, manifest and package built
# before it existed records rules without it, and those must keep comparing equal.
PLANE_FALLBACK_SLOTS = {
    "fluid_fs": ("SAG_FLUID_FS", "COR_FLUID_FS", "AX_FLUID_FS"),
    "all": None,                       # None = every slot
}


def plane_fallback_mode(rules=None):
    """`None` (off, the default) or a key of PLANE_FALLBACK_SLOTS, validated."""
    mode = (config.RULES if rules is None else rules).get("plane_fallback")
    if mode in (None, False):
        return None
    if mode not in PLANE_FALLBACK_SLOTS:
        raise ValueError(f"RULES['plane_fallback'] = {mode!r}; expected one of "
                         f"{sorted(PLANE_FALLBACK_SLOTS)} or absent")
    return mode


def pick_slots(series_df, plane_map, plane_fallback=None):
    """One series per slot per study.

    Ties are broken toward the stack with the most slices: a thicker stack samples the
    joint more densely, and the three-slice sampler below benefits from the margin.

    ``plane_fallback`` (None = ``config.RULES.get("plane_fallback")``, absent = off, which
    is the strict behaviour every existing cache and member was built under) fills a slot
    that the strict predicate left EMPTY from a series of the same plane that no other slot
    uses (False forces strict): same weighting as the slot first ("prefer fluid-sensitive" for the FLUID slots),
    then same fat-suppression, then any; most slices breaks ties. It runs after the strict
    pass over all slots, so it never changes a strict pick. The returned row is the series'
    own header row, so everything read from it downstream (slot_meta TR/TE/spacing/
    thickness/n_slices, geometry, slice order) is the series' REAL acquisition, not the
    slot's nominal one; only the slot index (and with it the slot embedding) is nominal.
    The 0.949 public notebook fills its plane slots this way; NEXT_STEPS_raptor_reading.md.
    """
    mode = plane_fallback if plane_fallback is not None else plane_fallback_mode()
    mode = None if mode is False else mode             # False = explicitly strict, whatever RULES says
    if mode is not None and mode not in PLANE_FALLBACK_SLOTS:
        raise ValueError(f"plane_fallback={mode!r}; expected one of {sorted(PLANE_FALLBACK_SLOTS)}")
    eligible = PLANE_FALLBACK_SLOTS[mode] if mode is not None else ()
    series_df = series_df.copy()
    series_df["plane"] = series_df["SeriesInstanceUID"].map(plane_map)
    out = {}
    for study, g in series_df.groupby("StudyInstanceUID"):
        chosen = {}
        for name, plane, fluid, fs in SLOTS:
            sel = (g["plane"] == plane) & (g["fatsat"] == fs)
            # fluid=None means "do not condition on weighting" - the public scheme,
            # where the single provided flag stands in for both axes at once.
            if fluid is not None:
                sel &= (g["fluid"] == fluid)
            cand = g[sel]
            # A slot with no series matching its predicate stays empty, and no substitute
            # is admitted from a neighbouring predicate. Relaxing the weighting to fill a
            # T1 slot would draw from the pool `SAG_FLUID_NOFS` selects from, since that
            # pool is what remains once the weighting is dropped: over the training corpus
            # it would put one series in two slots for 2383 of 4407 studies and leave 56%
            # of the T1 slot holding PD or T2. The presence mask would then assert a
            # sequence that was never acquired, and the per-diagnosis softmax of §6 would
            # divide its attention across two identical slots, giving one acquisition
            # about twice the weight it carries in a study that holds both. The mask is
            # there to say a slot is absent, which is what an absent slot is.
            if len(cand) == 0 and config.RULES["slot_fallback"] and fluid is False:
                # The relaxation the paragraph above rejects, reproduced because an
                # imported member was fitted with its T1 slots filled this way: over half
                # of that member's training studies had a T1 slot holding a series that
                # is not T1. Leaving those slots empty would present it with a presence
                # mask it never saw.
                cand = g[(g["plane"] == plane) & (~g["fatsat"])]
            if len(cand):
                chosen[name] = cand.sort_values("n_slices", ascending=False).iloc[0]
        if mode is not None:
            _fill_from_plane(g, chosen, eligible)
        out[study] = chosen
    return out


def _fill_from_plane(g, chosen, eligible):
    """The plane fallback of `pick_slots`, in place on one study's ``chosen``."""
    used = {str(r["SeriesInstanceUID"]) for r in chosen.values()}
    for name, plane, fluid, fs in SLOTS:
        if name in chosen or (eligible is not None and name not in eligible):
            continue
        cand = g[(g["plane"] == plane) & ~g["SeriesInstanceUID"].astype(str).isin(used)]
        if not len(cand):
            continue
        # fluid=None (public scheme) has no weighting to prefer: rank on fat-sat alone.
        key = cand.assign(
            _w=(cand["fluid"] == fluid).astype(int) if fluid is not None else 0,
            _f=(cand["fatsat"] == fs).astype(int), _u=cand["SeriesInstanceUID"].astype(str))
        # Last key the uid: a tie must not resolve by directory-listing order, which differs
        # between this box and the Kaggle mount.
        best = key.sort_values(["_w", "_f", "n_slices", "_u"], ascending=[False, False, False, True],
                               kind="mergesort").index[0]
        chosen[name] = g.loc[best]
        used.add(str(g.at[best, "SeriesInstanceUID"]))
