"""Two-stage plumbing gate for the DPT arms. Nothing here is a RESULT -- it is a wiring check.

Why two stages, and why not the obvious one-stage version:

  Stage 1 -- BRANCH ALONE (--cls-off 1, gate forced to 1.0). The model already carries a fully
      pre-trained CLS pathway, and on 32 studies that path can memorise the answers by itself
      with the dense branch contributing nothing. A plain "overfit a tiny subset" test therefore
      passes whether or not the decoder is wired up, and would certify a corpse. Zeroing the CLS
      contribution makes the branch the only route to the loss, so the test fails loudly when a
      tap is registered under no_grad, a gate is detached, or the neck output never reaches the
      head. Pass condition: train macro AUC -> ~1.0 from the branch alone.

  Stage 2 -- FULL MODEL. A different question: when the shortcut IS available, does the branch
      get used at all? MEASURED answer on 32 studies: no -- train AUC hits 1.0000 by epoch 17-18
      and every gate sits at ~0 (a0 -0.000, a1 +0.003, m1-attn +0.000). That is not a failure,
      it is the known hazard: with the CLS path able to memorise the subset outright there is no
      gradient pressure to open a gate. It becomes meaningful in the SCREEN, where 3,526 studies
      make memorisation impossible and the branch has something to earn.

  Tap ablation -- POST-HOC on the stage-1 checkpoint, delegated to dpt_tap_ablation.py. It is
      deliberately NOT a retrain, for two measured reasons: a retrain lets the decoder reroute
      through the remaining taps (hiding the tap's contribution rather than measuring it), and in
      the stage-2 configuration train AUC is pinned at 1.0000, so the first two ablation runs
      both returned delta 0.0000 and the other 38 would have too -- ~2.8 h for forty zeros.

Note the decoder arms get a LONGER stage-1 horizon (A.GATE_EPOCHS_DPT) than the cheap arms:
m1-attn's branch reached only 0.8619 in 40 epochs and was still climbing at epoch 36, which is a
horizon artefact, not a dead branch.

Usage (run when the GPU is free -- ~2.7 h for all arms; completed runs are reused):
    uv run python scripts/dpt_gate.py --dry-run          # print the commands, run nothing
    uv run python scripts/dpt_gate.py                    # all arms
    uv run python scripts/dpt_gate.py --arms m1-attn,m1-lse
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

import dpt_arms as A  # noqa: E402

TRAIN = PROJECT / "scripts" / "train_v2_folds.py"
OUT_ROOT = PROJECT / "outputs" / "smoke_runs" / "dpt-gate"


def _last_run(rows: list[dict]) -> list[dict]:
    """Isolate the most recent run in a curve file.

    `train_v2_folds` opens `fold<N>_curve.jsonl` in APPEND mode, so re-running into an existing
    output directory concatenates runs and epoch numbers restart at 1. Taking max() over the whole
    file then mixes epochs from different configurations -- it read "97 epochs, best 0.9463@53" for
    a run that was actually 40 stale epochs plus 57 live ones. Split on the last epoch == 1.
    """
    starts = [i for i, r in enumerate(rows) if r.get("epoch") == 1]
    return rows[starts[-1]:] if starts else rows


def curve_summary(out: Path) -> dict:
    """Best train/holdout AUC and the final gate values from a fold-0 curve."""
    f = out / "fold0_curve.jsonl"
    if not f.is_file():
        return {"error": f"no curve at {f}"}
    rows = _last_run([json.loads(x) for x in f.read_text().splitlines() if x.strip()])
    if not rows:
        return {"error": "curve is empty"}
    best = max(rows, key=lambda r: r.get("train", -1.0))
    gates = {k: v for k, v in rows[-1].items() if k.startswith("g_")}
    return {"epochs_ran": len(rows), "best_train": best.get("train"),
            "best_train_epoch": best.get("epoch"), "last_train": rows[-1].get("train"),
            "last_holdout": rows[-1].get("holdout"), "gates_final": gates,
            "nonfinite_preds": sum(int(r.get("nonfinite_preds", 0)) for r in rows),
            "skipped_steps": sum(int(r.get("skipped_steps", 0)) for r in rows)}


def launch(arm: str, tag: str, extra: dict[str, str], dry: bool,
           epochs: int | None = None) -> tuple[Path, dict]:
    out = OUT_ROOT / arm / tag
    ep = epochs if epochs is not None else A.GATE_EPOCHS
    common = {"--folds": str(A.SCREEN_FOLD), "--subset-n": str(A.GATE_SUBSET),
              "--epochs": str(ep), "--patience": "0", "--out": str(out)}
    cmd = [sys.executable, str(TRAIN)] + A.argv(arm, {**common, **extra})
    # Reuse a run that already completed its full horizon. The gate is re-run whenever the
    # harness changes, and re-training arms whose config did not change wastes hours.
    curve = out / f"fold{A.SCREEN_FOLD}_curve.jsonl"
    if curve.is_file():
        done = len(_last_run([json.loads(x) for x in curve.read_text().splitlines() if x.strip()]))
        if done >= ep:
            print(f"\n### {arm} / {tag}: complete ({done} epochs on disk), reusing")
            return out, curve_summary(out)
    print(f"\n### {arm} / {tag}\n{' '.join(cmd)}")
    if dry:
        return out, {"dry_run": True}
    out.mkdir(parents=True, exist_ok=True)
    # Start the curve clean: the trainer appends, so a stale partial curve would be concatenated
    # onto this run's and corrupt every best-epoch reading taken from the file.
    curve.unlink(missing_ok=True)
    (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
    r = subprocess.run(cmd, cwd=PROJECT)
    if r.returncode != 0:
        return out, {"error": f"exit {r.returncode}"}
    return out, curve_summary(out)


def gate_arm(arm: str, dry: bool) -> dict:
    """Both stages for one arm, plus the per-tap ablation for decoder arms."""
    v: dict = {"arm": arm, "claim": A.ARMS[arm][1], "tier": A.ARMS[arm][0],
               "flags": A.flags(arm)}
    branchy = "--spatial-pool" in v["flags"] or v["flags"].get("--dpt") == "1"

    is_dpt = v["flags"].get("--dpt") == "1"
    if branchy:
        _, s1 = launch(arm, "stage1-branch-alone",
                       {"--cls-off": "1", "--dpt-gate-init": "1.0"}, dry,
                       epochs=A.GATE_EPOCHS_DPT if is_dpt else A.GATE_EPOCHS)
        v["stage1"] = s1
        v["stage1_pass"] = bool(not dry and (s1.get("best_train") or 0) >= A.GATE_PASS_AUC)
    else:
        # a1-multicls adds to the CLS feature rather than forming a separate branch, and
        # a2-posk has no branch at all -- `--cls-off` would (correctly) raise for both. Their
        # wiring is a single Linear / a resampled embedding table, verified by the CPU smoke
        # test rather than by burning GPU on a branch-alone run that cannot be constructed.
        v["stage1"] = {"skipped": "arm has no separable dense branch"}
        v["stage1_pass"] = None

    _, s2 = launch(arm, "stage2-full", {}, dry)
    v["stage2"] = s2
    v["stage2_pass"] = bool(not dry and (s2.get("best_train") or 0) >= A.GATE_PASS_AUC)

    if is_dpt:
        # POST-HOC on the stage-1 checkpoint, not a retrain. Retraining with a tap deleted lets
        # the decoder reroute through the others (hiding the tap's contribution), and doing it in
        # the stage-2 configuration measures a train AUC already pinned at 1.0000 by the CLS
        # shortcut -- the first two such runs both returned delta 0.0000, as they had to.
        abl = [sys.executable, str(PROJECT / "scripts" / "dpt_tap_ablation.py"), "--arm", arm]
        print(f"\n### {arm} / tap-ablation (post-hoc)\n{' '.join(abl)}")
        if dry:
            v["tap_ablation"] = {"dry_run": True}
        else:
            r = subprocess.run(abl, cwd=PROJECT)
            f = OUT_ROOT / arm / "tap_ablation.json"
            if r.returncode == 0 and f.is_file():
                d = json.loads(f.read_text())
                v["tap_ablation"] = d["taps"]
                v["taps_unused"] = d["taps_unused"]
                v["branch_alone_baseline"] = d["baseline"]
            else:
                v["tap_ablation"] = {"error": f"exit {r.returncode}"}
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(A.ORDER),
                    help="comma-separated arm names; default is every arm, cheap tier first")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands and exit without training anything")
    args = ap.parse_args()

    names = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [n for n in names if n not in A.ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {', '.join(A.ORDER)}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    verdicts = []
    for arm in names:
        v = gate_arm(arm, args.dry_run)
        verdicts.append(v)
        if not args.dry_run:
            (OUT_ROOT / arm).mkdir(parents=True, exist_ok=True)
            json.dump(v, open(OUT_ROOT / arm / "verdict.json", "w"), indent=1)

    if args.dry_run:
        print(f"\n{len(names)} arms; nothing was run.")
        return

    json.dump(verdicts, open(OUT_ROOT / "verdicts.json", "w"), indent=1)
    print("\n---- PLUMBING GATE (memorisation scores -- NOT results) ----")
    print(f"{'arm':18s} {'s1 branch-alone':>16s} {'s2 full':>9s} {'gates(final)':>34s}  taps unused")
    for v in verdicts:
        s1 = v["stage1"].get("best_train")
        s1s = "skipped" if v["stage1_pass"] is None else \
            f"{s1:.4f} {'PASS' if v['stage1_pass'] else 'FAIL'}" if s1 is not None else "ERROR"
        s2 = v["stage2"].get("best_train")
        s2s = f"{s2:.4f}" if s2 is not None else "ERROR"
        g = ",".join(f"{k[2:]}={val:+.3f}" for k, val in
                     list(v["stage2"].get("gates_final", {}).items())[:3]) or "-"
        print(f"{v['arm']:18s} {s1s:>16s} {s2s:>9s} {g:>34s}  "
              f"{','.join(v.get('taps_unused', [])) or '-'}")
    print(f"\nwritten to {OUT_ROOT}/verdicts.json")
    print("A FAIL is a wiring bug, not a verdict on the idea. A pass licenses the fold-0 "
          "screen (scripts/dpt_screen.py) and nothing more.")


if __name__ == "__main__":
    main()
