"""Paired 2-seed fold-0 screen for the DPT arms, with the control RE-RUN rather than recalled.

Why fold 0 alone is defensible here, given the project's full-OOF directive:

  The across-fold sd is 0.0101, which is the number that makes a one-fold SCORE untrustworthy.
  It is not the number that governs a one-fold DELTA. Comparing an arm against the control on
  the SAME fold cancels the fold-specific component -- both terms carry it -- leaving
  seed/optimisation noise, measured at ~0.002 in this repo (`member-44128e3ff3-repro` landed
  -0.0014 against a stated ~0.002 floor). Two seeds drop that to ~0.0014, so the +0.003
  promotion bar sits at ~2x noise and can see the +0.0066-class effects this project actually
  produces (DINOv2-frozen6 over V0 +0.0066, report distillation +0.0070, TTA +0.0027).

  Two caveats stated rather than buried. First, the ~0.002 floor was measured REPRODUCING one
  architecture; a paired delta between two different architectures also carries a
  seed x architecture interaction, which is larger and unmeasured -- so treat a delta inside
  ~2x the floor as inconclusive, never as dead. Second, screening numbers are SCREENS: they do
  not go in LEADERBOARD.md. Only the full 5-fold + genuine OOF confirmation run does.

  Pairing requires the control to be re-run under the same seeds, data order and epoch budget --
  never read off the manifest, which was a different code revision.

Usage (run when the GPU is free -- ~3.4 h per arm-seed-pair, ~44 h for all 13 arms + control):
    uv run python scripts/dpt_screen.py --dry-run
    uv run python scripts/dpt_screen.py --arms a0-spatial-attn,a1-multicls,a2-posk
    uv run python scripts/dpt_screen.py --report-only        # re-table what already ran
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dpt_arms as A  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from rsna_baseline.train.metrics import macro_auc  # noqa: E402

TRAIN = PROJECT / "scripts" / "train_v2_folds.py"
OUT_ROOT = PROJECT / "models" / "dpt-screen"
EPOCHS_OVERRIDE = [None]
HARD = PROJECT / "cache" / "hard_cohort_ids.json"


def cohort_scores(out: Path) -> dict:
    """Overall / hard / typical macro AUC from a fold's held-out predictions.

    The hard cohort is reported because this project's scores are tail-driven: the reference run
    sits at 0.8534 overall against 0.6695 on the 441 hard studies, so a change that lifts the
    average without touching the tail is cosmetic. On fold 0 only ~1/5 of the cohort is present,
    so the hard column carries a much wider error bar than the overall one -- it is context, not
    an arbiter.
    """
    f = out / f"fold{A.SCREEN_FOLD}" / "preds_val.csv"
    if not f.is_file():
        return {"error": f"no predictions at {f}"}
    df = pd.read_csv(f)
    y = df[[f"true__{t}" for t in TARGETS]].to_numpy()
    p = df[[f"pred__{t}" for t in TARGETS]].to_numpy()
    res = {"n": len(df), "overall": float(macro_auc((y > 0.5).astype(int), p))}
    if HARD.is_file():
        # cache/hard_cohort_ids.json is a DICT: {"ids": [...441 uids...], "source_run", "rule",
        # "frozen"}. `set(json.load(...))` silently yields the four KEY names instead of the ids,
        # the .isin() then matches nothing, and the hard column vanishes from every result with no
        # error -- exactly the tail-blind reporting the frozen cohort exists to prevent.
        raw = json.load(open(HARD))
        ids = set(raw["ids"] if isinstance(raw, dict) else raw)
        m = df["StudyInstanceUID"].isin(ids).to_numpy()
        for name, sel in (("hard", m), ("typical", ~m)):
            if sel.sum() >= 30:
                res[name] = float(macro_auc((y[sel] > 0.5).astype(int), p[sel]))
                res[f"n_{name}"] = int(sel.sum())
    return res


def _last_run(rows: list[dict]) -> list[dict]:
    """Isolate the most recent run in a curve file.

    `train_v2_folds` opens `fold<N>_curve.jsonl` in APPEND mode, so re-running into an existing
    output directory concatenates runs and epoch numbers restart at 1. Taking max() over the whole
    file then mixes epochs from different configurations -- it read "97 epochs, best 0.9463@53" for
    a run that was actually 40 stale epochs plus 57 live ones. Split on the last epoch == 1.
    """
    starts = [i for i, r in enumerate(rows) if r.get("epoch") == 1]
    return rows[starts[-1]:] if starts else rows


def run_summary(out: Path) -> dict:
    """Best held-out AUC, the train metric beside it, and the final gate values."""
    f = out / f"fold{A.SCREEN_FOLD}_curve.jsonl"
    if not f.is_file():
        return {"error": f"no curve at {f}"}
    rows = _last_run([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
    if not rows:
        return {"error": "curve is empty"}
    best = max(rows, key=lambda r: r.get("holdout", -1.0))
    return {"best_holdout": best.get("holdout"), "best_epoch": best.get("epoch"),
            "train_at_best": best.get("train"), "last_holdout": rows[-1].get("holdout"),
            "epochs_ran": len(rows),
            "curve_still_falling": bool(len(rows) - (best.get("epoch") or 0) <= 1),
            "gates_final": {k: v for k, v in rows[-1].items() if k.startswith("g_")},
            "nonfinite_preds": sum(int(r.get("nonfinite_preds", 0)) for r in rows),
            **cohort_scores(out)}


def launch(arm: str, seed: int, dry: bool, force: bool) -> dict:
    out = OUT_ROOT / f"{arm}-s{seed}"
    # Completion marker is scores_folds.json, written once at the END of train_v2_folds.main().
    # NOT preds_val.csv: save_fold_artifacts() rewrites that on EVERY new best epoch, so it
    # exists from epoch 1 and a run interrupted at epoch 2 would be silently treated as a
    # finished result and never re-run.
    done = (out / "scores_folds.json").is_file()
    if done and not force:
        print(f"### {arm} seed {seed}: already present, reusing {out}")
        return run_summary(out)
    extra = {"--folds": str(A.SCREEN_FOLD), "--seed": str(seed), "--out": str(out)}
    if EPOCHS_OVERRIDE[0] is not None:
        extra["--epochs"] = str(EPOCHS_OVERRIDE[0])
        extra["--patience"] = "0"        # fixed budget, no early stop
    cmd = [sys.executable, str(TRAIN)] + A.argv(arm, extra)
    print(f"\n### {arm} seed {seed}\n{' '.join(cmd)}")
    if dry:
        return {"dry_run": True}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"fold{A.SCREEN_FOLD}_curve.jsonl").unlink(missing_ok=True)   # trainer appends
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
    r = subprocess.run(cmd, cwd=PROJECT)
    if r.returncode != 0:
        return {"error": f"exit {r.returncode}"}
    return run_summary(out)


def mean_of(runs: list[dict], key: str) -> float | None:
    vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
    return float(np.mean(vals)) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(A.ORDER),
                    help="comma-separated arm names; default is every arm, cheap tier first")
    ap.add_argument("--seeds", default=",".join(str(s) for s in A.SCREEN_SEEDS))
    ap.add_argument("--dry-run", action="store_true", help="print commands, run nothing")
    ap.add_argument("--report-only", action="store_true",
                    help="re-table whatever is already on disk without launching anything")
    ap.add_argument("--force", action="store_true", help="re-run arms that already have results")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the epoch budget. PROBE MODE: a short budget (~5) is not a "
                         "screen -- it cannot reach the val-optimal epoch (~15-21 on every arm "
                         "measured). It answers one question only: does the branch GATE open? "
                         "a0 reached +0.039 by epoch 5 while every decoder arm sat at ~0.000, so "
                         "5 epochs separates 'used' from 'declined' at 1/5 the cost.")
    ap.add_argument("--out-root", default=None,
                    help="write elsewhere than models/dpt-screen (probes must not be mistaken "
                         "for screen results)")
    args = ap.parse_args()

    names = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [n for n in names if n not in A.ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {', '.join(A.ORDER)}")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    global OUT_ROOT
    if args.out_root:
        OUT_ROOT = Path(args.out_root)
    EPOCHS_OVERRIDE[0] = args.epochs
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # The control goes FIRST so every arm below it is compared against a control trained in the
    # same session, same code revision, same seeds.
    results: dict[str, list[dict]] = {}
    for arm in [A.CONTROL] + names:
        results[arm] = []
        for seed in seeds:
            if args.report_only:
                results[arm].append(run_summary(OUT_ROOT / f"{arm}-s{seed}"))
            else:
                results[arm].append(launch(arm, seed, args.dry_run, args.force))

    if args.dry_run:
        print(f"\n{len(names)} arms x {len(seeds)} seeds + control; nothing was run.")
        return

    ctrl = mean_of(results[A.CONTROL], "best_holdout")
    table = []
    for arm in names:
        runs = results[arm]
        m = mean_of(runs, "best_holdout")
        d = None if (m is None or ctrl is None) else round(m - ctrl, 5)
        per_seed = [r.get("best_holdout") for r in runs]
        spread = None
        if all(isinstance(v, (int, float)) for v in per_seed) and len(per_seed) > 1:
            spread = round(float(np.std(per_seed)), 5)
        table.append({
            "arm": arm, "tier": A.ARMS[arm][0], "claim": A.ARMS[arm][1],
            "per_seed": per_seed, "held_out_mean": m, "seed_spread": spread,
            "train_mean": mean_of(runs, "train_at_best"),
            "hard_mean": mean_of(runs, "hard"), "typical_mean": mean_of(runs, "typical"),
            "delta_vs_control": d,
            # Never a kill. A margin inside ~2x the noise floor is INCONCLUSIVE, and the
            # terminal verdict on any direction is the user's, not this script's.
            "verdict": ("promote" if (d is not None and d >= A.PROMOTE_DELTA)
                        else "inconclusive" if (d is not None and d >= -2 * 0.0014)
                        else "below bar" if d is not None else "error"),
            "curve_still_falling": any(r.get("curve_still_falling") for r in runs),
            "gates_final": [r.get("gates_final") for r in runs],
            "flags": A.flags(arm),
        })

    payload = {"control": A.CONTROL, "control_per_seed":
               [r.get("best_holdout") for r in results[A.CONTROL]],
               "control_mean": ctrl, "control_train_mean":
               mean_of(results[A.CONTROL], "train_at_best"),
               "fold": A.SCREEN_FOLD, "seeds": seeds,
               "promote_delta": A.PROMOTE_DELTA, "arms": table}
    json.dump(payload, open(OUT_ROOT / "screen.json", "w"), indent=1)

    print("\n---- FOLD-0 PAIRED SCREEN (a screen, not a leaderboard result) ----")
    print(f"control {A.CONTROL}: held-out {ctrl if ctrl is None else round(ctrl, 4)} "
          f"train {mean_of(results[A.CONTROL], 'train_at_best')}")
    def f4(v: float | None, w: int = 7) -> str:
        return "-".rjust(w) if v is None else f"{v:.4f}".rjust(w)

    hdr = (f"{'arm':18s} {'tier':6s} {'held':>7s} {'sd':>7s} {'train':>7s} "
           f"{'hard':>7s} {'delta':>8s}  verdict")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(table, key=lambda x: -(x["delta_vs_control"] or -9)):
        d = r["delta_vs_control"]
        ds = "-".rjust(8) if d is None else f"{d:+.4f}".rjust(8)
        print(f"{r['arm']:18s} {r['tier']:6s} {f4(r['held_out_mean'])} "
              f"{f4(r['seed_spread'])} {f4(r['train_mean'])} {f4(r['hard_mean'])} "
              f"{ds}  {r['verdict']}")
    print(f"\nwritten to {OUT_ROOT}/screen.json")
    print(f"Promotion bar +{A.PROMOTE_DELTA} on the 2-seed paired delta. 'inconclusive' means "
          "the margin is inside ~2x the noise floor -- it ranks what to try next, it does not "
          "close the direction. Promoted arms go to a full 5-fold + OOF run via "
          "scripts/train_v2_folds.py --folds 0,1,2,3,4.")


if __name__ == "__main__":
    main()
