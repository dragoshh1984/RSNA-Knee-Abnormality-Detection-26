"""Predict a blend's LB score from its members' MEASURED offsets — and refuse to guess.

The governing rule of this project (CLAUDE.md, "OFFSET, NOT DIVERSITY", measured 2026-09-21):

    LB  ~=  local OOF  +  sum over members of  weight_i * offset_i

where `offset_i = LB_i - OOF_i` from that member system's **own solo submission**. It has held to
+/-0.006 on every blend whose answer we know, and it explains all six diversity-blend failures.

The rule that comes with it: **never give blend weight to a member whose own offset has never been
measured solo.** `antechblend` (56431363) broke it — the report-supervised latent had never been
submitted alone, its true offset turned out to be ~+0.019 against the family's +0.066, and a 0.35
weight on it cost 0.034 LB. This script makes that mistake loud instead of silent: any member
without a recorded solo submission is printed as UNMEASURED and the prediction is refused.

  uv run python scripts/offset_predict.py --local 0.8834 \\
      bharal-cls-cv5:0.4 phascogale-cv5:0.4 wmil-mlp-cv5:0.2
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402

# system -> (solo submission ref, its LB, its own OOF). ONLY solo submissions belong here: a
# member's offset read off a blend is not its offset, it is the blend's.
SOLO: dict[str, tuple[str, float, float]] = {
    "bharal-cls-cv5":     ("56313705", 0.939, 0.8688),
    "bharal-cls-ema-cv5": ("56356652", 0.941, 0.8746),
    "wmil-mlp-cv5":       ("56129452", 0.938, 0.8617),
    "binturong-cv5":      ("56220130", 0.939, 0.8658),
    "markhor-cv5":        ("56223710", 0.899, 0.8346),
    "zorse-cv5":          ("56487422", 0.943, 0.8768),   # measured 2026-09-23, offset +0.0662
    "phascogale-cv5":     ("56456903", 0.941, 0.8699),   # measured 2026-09-22, offset +0.0711
}

# Systems that have been shipped ONLY inside a blend. Their offset is unknown, whatever the blend
# scored — that number is the weighted mean of the blend's members, not this member's.
BLEND_ONLY: dict[str, str] = {
    "antechinus":     "shipped only in 56431363 (blend, 0.912); implied ~+0.019, NOT a solo "
                      "measurement — and that blend lost 0.034",
    "aardwolf":       "ordinal arm, never submitted",
    "onager":         "grade-weighted arm, never submitted",
}


# Blends that have scored, used to back-solve an unmeasured member's offset. Each entry is
# (ref, local OOF, LB, {system: weight}).
SCORED_BLENDS: list[tuple[str, float, float, dict[str, float]]] = [
    ("56351610", 0.8789, 0.946, {"bharal-cls-cv5": 0.6, "wmil-mlp-cv5": 0.4}),
    ("56323018", 0.8789, 0.945, {"bharal-cls-cv5": 0.6, "wmil-mlp-cv5": 0.4}),
    ("56370559", 0.8802, 0.945, {"bharal-cls-ema-cv5": 0.6, "wmil-mlp-cv5": 0.4}),
    ("56410381", 0.8813, 0.946, {"bharal-cls-cv5": 0.5, "phascogale-cv5": 0.5}),
    ("56431363", 0.8932, 0.912, {"bharal-cls-cv5": 0.65, "antechinus": 0.35}),
]


def rule_bias(n_systems: int = 2) -> float:
    """How much the rule OVERPREDICTS, as a function of the number of blended SYSTEMS.

    Measured 2026-09-22, once `phascogale`'s offset was finally measured solo (+0.0711) and every
    scored blend could be checked against fully-measured members:

        2-system blends (4 of them): +0.0055 / +0.0065 / +0.0056 / +0.0060   mean +0.0059
        3-system blend  (1 of them): +0.0092

    The bias is NOT a constant. The likely mechanism is degrees of freedom: the blend weights are
    FITTED on local data, so a 3-system blend fits two free weights where a 2-system blend fits
    one, and the extra local gain is partly fitting noise that does not exist on the hidden test.
    That is the arithmetic behind three consecutive 0.946s -- each added system buys less than the
    raw rule says.

    CAVEAT, and it is a big one: the slope rests on a SINGLE 3-system observation. Treat 2 systems
    as measured, 3 as one data point, and 4+ as extrapolation that has never been tested.
    """
    base, slope = 0.0059, 0.0033          # intercept at n=2; slope per extra system
    return base + slope * max(0, n_systems - 2)


def implied(system: str) -> None:
    """Back-solve `system`'s offset from every scored blend it appears in, both ways."""
    bias = rule_bias(2)   # back-solve uses the 2-system blends
    hits = [b for b in SCORED_BLENDS if system in b[3]]
    if not hits:
        print(f"{system}: appears in no scored blend — nothing to back-solve.")
        return
    print(f"rule bias estimated from fully-measured blends: {bias:+.4f} (it overpredicts)\n")
    print(f"{'blend':<10} {'weight':>7} {'off (raw)':>10} {'off (bias-corr)':>16}")
    lo, hi = [], []
    for ref, local, lb, w in hits:
        tw = sum(w.values())
        known = sum(wi * (SOLO[k][1] - SOLO[k][2]) for k, wi in w.items() if k in SOLO) / tw
        wj = w[system] / tw
        raw = (lb - local - known) / wj
        corr = (lb + bias - local - known) / wj
        lo.append(min(raw, corr)); hi.append(max(raw, corr))
        print(f"{ref:<10} {w[system]:>7.2f} {raw:>+10.4f} {corr:>+16.4f}")
    a, b = min(lo), max(hi)
    fam = sum(v[1] - v[2] for v in SOLO.values()) / len(SOLO)
    print(f"\nimplied offset for {system}: {a:+.4f} to {b:+.4f}  "
          f"(family mean of measured systems {fam:+.4f})")
    print(f"gap to the family mean: {min(abs(a - fam), abs(b - fam)):.4f} to "
          f"{max(abs(a - fam), abs(b - fam)):.4f}")
    print("\nThe two columns differ because ONE blend cannot separate this member's offset from "
          "the rule's own bias — they enter the same equation additively. Treat the range as the "
          "honest uncertainty, and a SOLO submission as the only thing that collapses it.")


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--implied", metavar="SYSTEM",
                    help="back-solve this system's offset from the scored blends it appears in, "
                         "instead of predicting a new blend")
    ap.add_argument("members", nargs="*", metavar="system:weight")
    ap.add_argument("--local", type=float, default=None,
                    help="the blend's own local OOF, fold-honest (weights fitted on 4 folds, "
                         "applied to the 5th) — not the in-sample best")
    ap.add_argument("--best", type=float, default=0.946, help="our best LB to beat")
    args = ap.parse_args()

    if args.implied:
        implied(args.implied)
        return
    if args.local is None or not args.members:
        raise SystemExit("need --local and at least one system:weight (or use --implied SYSTEM)")

    rows, unmeasured = [], []
    for spec in args.members:
        name, _, w = spec.rpartition(":")
        if not name:
            raise SystemExit(f"bad spec {spec!r} — expected system:weight")
        w = float(w)
        if name in SOLO:
            ref, lb, oof = SOLO[name]
            rows.append((name, w, lb - oof, f"{ref}  LB {lb:.3f} - OOF {oof:.4f}"))
        else:
            why = BLEND_ONLY.get(name, "no solo submission on record")
            rows.append((name, w, None, why))
            unmeasured.append((name, w, why))

    tw = sum(w for _, w, _, _ in rows)
    print(f"{'system':<22} {'weight':>7} {'offset':>8}   evidence")
    for name, w, off, ev in rows:
        o = f"{off:+.4f}" if off is not None else "UNMEAS."
        print(f"{name:<22} {w:>7.2f} {o:>8}   {ev}")
    if abs(tw - 1.0) > 1e-6:
        print(f"\n  ! weights sum to {tw:.3f}, not 1.0 — normalising for the prediction")

    if unmeasured:
        print(f"\nREFUSING TO PREDICT. {len(unmeasured)} member(s) carry blend weight with no "
              f"solo offset measurement:")
        for name, w, why in unmeasured:
            print(f"  {name} at weight {w:.2f} — {why}")
        print("\nThis is the antechblend failure mode (56431363: local 0.8932 -> LB 0.912, "
              "-0.034). The fix is one solo submission of that member, which also costs a slot "
              "but buys a number instead of a surprise. If you ship it anyway, ship it knowing "
              "the prediction below is an ASSUMPTION about the unmeasured member, not a forecast.")
        fam = sum(off for _, _, off, _ in rows if off is not None)
        n = sum(1 for _, _, off, _ in rows if off is not None)
        if n:
            print(f"  (for reference, the measured members here average {fam / n:+.4f})")
        return

    bias = rule_bias(len(rows))
    pred = args.local + sum(w * off for _, w, off, _ in rows) / tw - bias
    print(f"\nlocal {args.local:.4f}  +  weighted offset "
          f"{sum(w * off for _, w, off, _ in rows) / tw:+.4f}  -  size bias {bias:.4f} "
          f"({len(rows)} systems)  =  **predicted LB {pred:.3f}**")
    if len(rows) > 3:
        print(f"  ! {len(rows)} systems EXTRAPOLATES the size bias past its single 3-system "
              f"observation. Treat the number as a guess, not a forecast.")
    d = pred - args.best
    print(f"  vs our best {args.best:.3f}: {d:+.3f} "
          f"({'worth a slot' if d > 0.002 else 'inside the LB resolution — a tie is the likely outcome'})")


if __name__ == "__main__":
    main()
