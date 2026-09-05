"""Score our submissions against the competition's Efficiency Prize metric.

Confirmed formula (rules page, 2026-08-17):

    Efficiency = AUC / (Benchmark - maxAUC)  +  RuntimeSeconds / 32400      # MINIMISE

`Benchmark` is the private-LB AUC of `sample_submission.csv`, which is constant 0.5 and so
scores 0.5 by construction. `maxAUC` is the best private-LB AUC across all submissions and is
unknown until the competition closes, so it is a **parameter here, not a constant** — every
number this prints moves with it, and the ranking between two of our own configurations can
in principle flip. That is why the sensitivity sweep is printed rather than one figure.

The denominator is negative (0.5 - ~0.95), so the accuracy term is negative and grows more
negative as AUC rises; runtime is positive. Minimising trades them off at

    seconds per unit AUC = 32400 / (maxAUC - Benchmark)

which at maxAUC 0.95 is 72,000 s per 1.0 AUC, i.e. **+0.001 AUC is worth ~72 s**.

Runtime here is the FULL notebook wall-clock — host-confirmed to include pip installs, weight
loading and DICOM reads, not just the scoring loop. Our runtimes are **estimated** from a
fixed cost plus a per-study cost measured on the T4, and are labelled as such; the only exact
figures will come from the efficiency leaderboard once it refreshes.

Usage:
  uv run python scripts/efficiency_score.py
  uv run python scripts/efficiency_score.py --max-auc 0.96
"""

from __future__ import annotations

import argparse

BENCHMARK = 0.5          # sample_submission.csv is constant 0.5 -> macro AUC 0.5
MAX_RUNTIME = 32400      # 9 hours, confirmed on the rules page
N_TEST = 1322            # from the kernel log's own sizing line

# --- runtime model -------------------------------------------------------------------- #
# Measured on the T4 during the 3-study kernel runs. Two components, because they scale
# differently: decode is paid once per study regardless of how many members run over it,
# member inference is paid per study PER MEMBER. Conflating them is what produced a
# 116-minutes-for-3-studies estimate earlier in this project.
SETUP_S = 60.0           # interpreter, imports, package discovery, test header pass
READY_PER_MEMBER_S = {"small": 3.4, "base": 12.0}   # weight load + fingerprint
DECODE_PER_STUDY_S = 1.33          # 336px x 24 slices x 6 slots, one shared decode
INFER_PER_STUDY_PER_MEMBER_S = {"small": 0.266, "base": 0.86}


def runtime(members: dict, n_test: int = N_TEST) -> float:
    """members: {'small': n, 'base': n} -> estimated notebook wall-clock in seconds."""
    t = SETUP_S + DECODE_PER_STUDY_S * n_test          # decode is shared across members
    for kind, n in members.items():
        t += READY_PER_MEMBER_S[kind] * n
        t += INFER_PER_STUDY_PER_MEMBER_S[kind] * n * n_test
    return t


def efficiency(auc: float, secs: float, max_auc: float) -> float:
    return auc / (BENCHMARK - max_auc) + secs / MAX_RUNTIME


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-auc", type=float, default=0.95,
                    help="best private-LB AUC across ALL teams; unknown until close")
    args = ap.parse_args()

    # auc: measured public LB where we have it, else an estimate flagged in the label.
    #
    # The single-member estimates were originally 0.907/0.911/0.917, built on an assumed
    # ensembling gain of ~0.008 taken from the 20-member baseline package. `soup_probe.py`
    # MEASURED it on fold 0: a 3-model rank-mean beats a single member by **+0.0164**, so
    # 5 members is worth roughly +0.021. The single-member rows are corrected down by that,
    # which very nearly cancels their runtime advantage.
    rows = [
        # label,                        members,                    auc,    measured?
        ("v2dinobase x5 (LB 0.921)",    {"base": 5},                0.921,  True),
        ("dino blend 5+5 (LB 0.921)",   {"small": 5, "base": 5},    0.921,  True),
        ("v2dino x5 (LB 0.915)",        {"small": 5},               0.915,  True),
        ("5-system blend (LB 0.903)",   {"small": 5},               0.903,  True),
        ("v2dino x1 fold4 (LB 0.899)",  {"small": 1},               0.899,  True),
        ("4-system blend (LB 0.895)",   {"small": 0},               0.895,  True),
        ("v2dino x2 (est)",             {"small": 2},               0.906,  False),
        ("v2dino x3 (est)",             {"small": 3},               0.910,  False),
        ("v2dinobase x1 (est)",         {"base": 1},                0.905,  False),
    ]
    # The two blend rows above that are not v2-only need their own runtime, because their
    # members are not StudyNetV2 and do not share our decode. Measured constant from the
    # project's own deployment notes: 23 s to ready a member + 83 ms per study-window.
    override = {
        "5-system blend (LB 0.903)": 25 * 23 + 0.083 * N_TEST * 4 * 20 + runtime({"small": 5}),
        "4-system blend (LB 0.895)": 20 * 23 + 0.083 * N_TEST * 4 * 20,
    }
    _ = {
    }

    print(f"Efficiency = AUC/({BENCHMARK} - maxAUC) + RuntimeSeconds/{MAX_RUNTIME}   [MINIMISE]")
    print(f"assuming maxAUC = {args.max_auc}  ->  1 AUC unit = "
          f"{MAX_RUNTIME/(args.max_auc-BENCHMARK):,.0f} s, i.e. +0.001 AUC ~ "
          f"{MAX_RUNTIME/(args.max_auc-BENCHMARK)/1000:.0f} s\n")
    print(f"{'configuration':<28}{'AUC':>8}{'':>2}{'runtime':>10}{'acc term':>11}"
          f"{'time term':>11}{'EFFICIENCY':>12}")
    scored = []
    for label, members, auc, measured in rows:
        secs = override.get(label) or runtime(members)
        acc_t = auc / (BENCHMARK - args.max_auc)
        time_t = secs / MAX_RUNTIME
        eff = acc_t + time_t
        scored.append((eff, label, auc, secs, measured))
        print(f"{label:<28}{auc:8.3f}{'' if measured else '*':>2}{secs/60:9.0f}m"
              f"{acc_t:11.4f}{time_t:11.4f}{eff:12.4f}")
    print("\n* AUC estimated, not measured on the leaderboard. Runtimes are ALL estimates.")

    print(f"\nranked best (most negative) first:")
    for i, (eff, label, auc, secs, measured) in enumerate(sorted(scored), 1):
        print(f"  {i}. {eff:8.4f}  {label}"
              f"{'' if measured else '   (AUC estimated)'}")

    print(f"\nsensitivity to maxAUC — does the ranking hold?")
    print(f"{'maxAUC':>8}" + "".join(f"{r[0][:14]:>16}" for r in rows[:3] + rows[4:5]))
    for m in (0.92, 0.95, 0.98):
        line = f"{m:8.2f}"
        for label, members, auc, _ in [(r[0], r[1], r[2], r[3]) for r in rows[:3] + rows[4:5]]:
            secs = override.get(label) or runtime(members)
            line += f"{efficiency(auc, secs, m):16.4f}"
        print(line)


if __name__ == "__main__":
    main()
