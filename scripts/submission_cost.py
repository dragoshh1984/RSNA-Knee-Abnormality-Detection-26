"""Pre-flight runtime cost for a submission, BEFORE the kernel is pushed.

CLAUDE.md: "multiply it out BEFORE every push (learned the expensive way, 2026-09-18)." Until now
the only place that multiplication happened was `kaggle_v2.predict_systems`, which logs it **on
Kaggle** — i.e. after the daily slot is already committed. Submission 56341143 flipped `tta=True`
on a 10-member blend, went 60 -> 160 units (3.5 h -> 9.4 h), overran the 9 h cap and returned an
EMPTY score. This script is that arithmetic, run locally, before the push.

The cost model, calibrated on wmil x5 + TTA (5 x 16 = 80 units in 4.7 h):

    cost_hours = sum over systems of  n_members * (sum of triplet counts over its TTA views) * 0.059

**A view list is counted in TRIPLETS, not views.** `[(10, none), (6, shift)]` is **16**, not 2.
That confusion is the single most expensive recorded mistake on this project, so this script takes
triplet counts directly and refuses anything that looks like a view count.

  # the shipped three-way blend, no TTA
  uv run python scripts/submission_cost.py bharalcv5:5:6 wmil:5:6 phascogale:5:6

  # the same with the measured full TTA policy on the wmil half only
  uv run python scripts/submission_cost.py bharalcv5:5:6 wmil:5:10,6 phascogale:5:6

  # member count read from a merged run dir instead of typed by hand
  uv run python scripts/submission_cost.py bharal:@models/bharal-cls-cv5:6 wmil:5:6
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

H_PER_UNIT = 0.059          # one member forwarding one triplet over the whole hidden test set
CAP_H = 9.0                 # hard runtime limit, confirmed from the rules page 2026-08-17
BUDGET_H = 8.0              # TIME_BUDGET set in our notebooks


def members_from_run(spec: str) -> int:
    """Count finished folds in a merged run dir, so the member count is not typed from memory."""
    run = PROJECT / spec.lstrip("@")
    sf = run / "scores_folds.json"
    if not sf.is_file():
        raise SystemExit(f"{sf} not found — cannot count members for {spec}")
    n = len(json.loads(sf.read_text()).get("per_fold_detail", []))
    if n == 0:
        raise SystemExit(f"{sf} records no finished folds")
    return n


def parse(spec: str) -> tuple[str, int, list[int]]:
    """`name:members:triplets` where members may be `@path` and triplets is comma-separated."""
    parts = spec.split(":")
    if len(parts) != 3:
        raise SystemExit(f"bad spec {spec!r} — expected name:members:triplets, "
                         f"e.g. wmil:5:10,6")
    name, mem, views = parts
    n = members_from_run(mem) if mem.startswith("@") else int(mem)
    ks = [int(x) for x in views.split(",") if x.strip()]
    if not ks:
        raise SystemExit(f"{name}: no triplet counts given")
    for k in ks:
        if k < 2:
            raise SystemExit(
                f"{name}: triplet count {k} looks like a VIEW count, not a triplet count. "
                f"A two-view TTA policy [(10,none),(6,shift)] is written `10,6` = 16 triplets. "
                f"Counting views instead of triplets is what cost submission 56341143 its slot.")
    return name, n, ks


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("systems", nargs="+", metavar="name:members:triplets",
                    help="e.g. wmil:5:6 (no TTA) or wmil:5:10,6 (the measured two-view policy). "
                         "members may be @models/<run> to count finished folds from disk.")
    ap.add_argument("--budget", type=float, default=BUDGET_H,
                    help=f"notebook TIME_BUDGET in hours (default {BUDGET_H})")
    args = ap.parse_args()

    rows = [parse(s) for s in args.systems]
    print(f"{'system':<16} {'members':>8} {'triplets':>20} {'units':>8} {'hours':>8}")
    total = 0
    for name, n, ks in rows:
        u = n * sum(ks)
        total += u
        print(f"{name:<16} {n:>8} {'+'.join(map(str, ks)) + f' = {sum(ks)}':>20} "
              f"{u:>8} {u * H_PER_UNIT:>8.2f}")

    h = total * H_PER_UNIT
    print(f"{'TOTAL':<16} {sum(n for _, n, _ in rows):>8} {'':>20} {total:>8} {h:>8.2f}")
    print(f"\n{total} member-triplet units x {H_PER_UNIT} h = {h:.2f} h projected")
    print(f"  vs TIME_BUDGET {args.budget:.1f} h : "
          f"{'OK' if h <= args.budget else 'OVER by %.2f h' % (h - args.budget)}")
    print(f"  vs hard cap    {CAP_H:.1f} h : "
          f"{'OK' if h <= CAP_H else 'OVER by %.2f h — THE RUN WILL RETURN NO SCORE' % (h - CAP_H)}")
    if h > args.budget:
        room = args.budget / H_PER_UNIT
        print(f"\n  the budget allows {room:.0f} units; this is {total - room:.0f} over. "
              f"Drop members or triplets — TTA is the cheapest thing to cut, since a second view "
              f"is a whole extra pass over every member.")
    else:
        spare = (args.budget - h) / H_PER_UNIT
        print(f"\n  {spare:.0f} units of headroom under TIME_BUDGET "
              f"(~{spare / max(sum(n for _, n, _ in rows), 1):.1f} more triplets per member).")


if __name__ == "__main__":
    main()
