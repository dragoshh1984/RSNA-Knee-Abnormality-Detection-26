"""5-fold promotion supervisor for the 3D-lift arms with the training-signal stall rule (coordinator 2026-09-14 ~06:20).

Jobs (seed 2026 first): markhor folds 1/3/4, kagu folds 1/2/3/4 (fold 0 and markhor fold 2 exist already).
At most --maxpar trainers at once; restarts take priority, then markhor, then kagu.

Stall rule, evaluated ONCE per run on its epoch-14 curve row, TRAINING SIGNALS ONLY (never validation).
Final rule (coordinator 2026-09-14 ~06:25, after calibration showed the first draft "stage3 <= 0.002 OR train AUC < 0.78"
fired on healthy markhor f0 / kagu f0):
  markhor (8^3 readout): stage3 grad-norm median <= 0.002
  kagu (16^3 readout):   in-epoch train AUC < 0.75   (its stage3 grads are structurally ~10x smaller; stage3 still logged)
  Both thresholds are post hoc, calibrated on ONE stalled example (markhor-f2 seed 2026: stage3 0.0015, train 0.7223)
  against healthy runs (stage3 0.0038-0.0052 for markhor; train 0.774-0.798).
  v3 refinement (coordinator ~07:2x, also post hoc): the condition must hold at BOTH ep14 and ep15 (markhor-f4 and
  markhor-f1-s2 escaped at ep12-15, right at the single-epoch decision point). Decisions already logged are kept.
  On a trigger: kill that trainer, move its run dir to outputs/lift3d/stalled/<name>/, restart the fold with
  the next seed (2027 -> `<base>-s2`, 2028 -> `<base>-s3`). At most 2 restarts per fold; the 3rd seed always finishes.
Every decision is logged with its numbers to outputs/lift3d/arm_queue.log; state in outputs/lift3d/promote_state.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

QLOG = PROJECT / "outputs/lift3d/arm_queue.log"
STATE = PROJECT / "outputs/lift3d/promote_state.json"
STALLED = PROJECT / "outputs/lift3d/stalled"
PAUSE_FLAG = PROJECT / "outputs/lift3d/promote_restarts_paused"   # present = no further seed restarts (coordinator)
HOLD_FLAG = PROJECT / "outputs/lift3d/promote_hold_launches"      # v4: present = launch nothing new (stall tests first)
SEEDS = (2026, 2027, 2028)
COMMON = ["--tokens", "cache/lift3d_tokens_dinob_pca128", "--batch", "16", "--eval-batch", "16", "--workers", "4",
          "--epochs", "60", "--patience", "60", "--arm", "tamaraw", "--lr", "3e-3", "--head-lr-mult", "1.0",
          "--token-drop", "0.1", "--slot-drop", "0.15", "--jitter-scale", "1.0"]
ARM_ARGS = {"markhor": [], "kagu": ["--readout", "16", "--topk", "128"]}
JOBS = [("markhor", 1), ("markhor", 3), ("markhor", 4), ("kagu", 1), ("kagu", 2), ("kagu", 3), ("kagu", 4)]
STAGE3_MAX, TRAIN_MIN_KAGU, CHECK_EPOCH, CONFIRM_EPOCH = 0.002, 0.75, 14, 15


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with QLOG.open("a") as fh:
        fh.write(line + "\n")


def run_name(arm: str, fold: int, attempt: int) -> str:
    base = f"{arm}-f{fold}"
    return base if attempt == 0 else f"{base}-s{attempt + 1}"


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def find_trainer(name: str) -> psutil.Process | None:
    """The python3 trainer process writing to models/<name> (not its uv wrapper)."""
    for p in psutil.process_iter(["cmdline", "name"]):
        cmd = p.info["cmdline"] or []
        if (len(cmd) > 1 and cmd[0].endswith("python3") and cmd[1] == "scripts/train_lift3d_folds.py"
                and "--out" in cmd and cmd[cmd.index("--out") + 1] == f"models/{name}"):
            return p
    return None


def kill_tree(proc: psutil.Process) -> None:
    """Terminate the trainer, its DataLoader/forkserver descendants and its uv wrapper parent."""
    victims = proc.children(recursive=True) + [proc]
    parent = proc.parent()
    if parent is not None and "uv" in (parent.name() or ""):
        victims.append(parent)
    for v in victims:
        try:
            v.send_signal(signal.SIGTERM)
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(victims, timeout=30)
    for v in alive:
        try:
            v.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=10)


def epoch_row(name: str, fold: int, epoch: int) -> dict | None:
    p = PROJECT / f"models/{name}/fold{fold}_curve.jsonl"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("epoch") == epoch:
                return r
    return None


def stage3_median(name: str, fold: int, epoch: int, row: dict) -> float:
    v = row.get("gnorm_stage3_median")
    if v is not None:
        return float(v)
    vals = [x["g__stage3"] for x in map(json.loads, (PROJECT / f"models/{name}/fold{fold}_steps.jsonl").read_text().splitlines())
            if x.get("epoch") == epoch and x.get("gnorm") is not None and x.get("g__stage3") is not None]
    return float(np.median(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxpar", type=int, default=3)
    ap.add_argument("--gpu-max-mib", type=int, default=24000, help="do not launch while the card is above this")
    ap.add_argument("--spacing", type=int, default=90, help="seconds between launches")
    a = ap.parse_args()
    os.chdir(PROJECT)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", RSNA_KNEE_MAX_THREADS="4", PYTHONPATH="src")
    adj = max(0, 10 - os.nice(0))
    jobs = [{"arm": arm, "fold": fold, "attempt": 0, "status": "pending", "decisions": []} for arm, fold in JOBS]
    say(f"lift3d_promote_supervisor started (pid {os.getpid()}; maxpar {a.maxpar}; nice +{adj} -> 10; "
        f"stall rule at ep{CHECK_EPOCH} AND ep{CONFIRM_EPOCH}: markhor stage3 median <= {STAGE3_MAX}; "
        f"kagu train AUC < {TRAIN_MIN_KAGU}; post hoc, calibrated on few runs)")
    procs: dict[str, psutil.Process] = {}
    # v2: rebuild each fold's state from disk + processes so a restarted supervisor never relaunches a stalled seed.
    logged = QLOG.read_text() if QLOG.exists() else ""
    paused = PAUSE_FLAG.exists()
    for j in jobs:
        for attempt in range(3):
            name = run_name(j["arm"], j["fold"], attempt)
            j["attempt"] = attempt
            if (PROJECT / f"models/{name}/fold{j['fold']}/fold_done.json").exists():
                j["status"] = "done"
                break
            if (p := find_trainer(name)) is not None:
                j["status"] = "running"
                procs[name] = p
                if f"STALL-RULE {name} seed {SEEDS[attempt]} ep{CHECK_EPOCH}" in logged:
                    j["checked_attempt"] = attempt
                say(f"adopted running {name} (seed {SEEDS[attempt]}, trainer pid {p.pid}"
                    f"{', epoch-14 rule already evaluated' if j.get('checked_attempt') == attempt else ''})")
                break
            if (STALLED / name).exists():
                continue          # this seed stalled earlier; look at the next attempt
            if (PROJECT / f"models/{name}").exists():
                j["status"] = "failed"
                say(f"ANOMALY {name}: models/{name} exists, no trainer, no fold_done.json - left alone")
                break
            j["status"] = "pending"
            break
    say("state: " + ", ".join(f"{run_name(j['arm'], j['fold'], j['attempt'])}={j['status']}" for j in jobs)
        + f"; restarts paused: {paused}")
    last_launch = 0.0
    hold_announced = False
    while True:
        for j in jobs:
            name = run_name(j["arm"], j["fold"], j["attempt"])
            if j["status"] != "running":
                continue
            p = procs.get(name)
            try:
                alive = p is not None and p.is_running() and p.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                alive = False
            if not alive:
                if (PROJECT / f"models/{name}/fold{j['fold']}/fold_done.json").exists():
                    j["status"] = "done"
                    say(f"{name} finished (fold_done.json present)")
                else:
                    j["status"] = "failed"
                    say(f"ANOMALY {name} exited WITHOUT fold_done.json - not restarted automatically")
                continue
            if j.get("checked_attempt") == j["attempt"]:
                continue
            row = epoch_row(name, j["fold"], CHECK_EPOCH)
            row2 = epoch_row(name, j["fold"], CONFIRM_EPOCH)
            if row is None or row2 is None:          # v3: decide only once BOTH ep14 and ep15 exist
                continue
            j["checked_attempt"] = j["attempt"]
            s3, tr = stage3_median(name, j["fold"], CHECK_EPOCH, row), float(row["train"])
            s3b, trb = stage3_median(name, j["fold"], CONFIRM_EPOCH, row2), float(row2["train"])
            rule = (f"stage3 <= {STAGE3_MAX} at ep{CHECK_EPOCH} AND ep{CONFIRM_EPOCH}" if j["arm"] == "markhor"
                    else f"train AUC < {TRAIN_MIN_KAGU} at ep{CHECK_EPOCH} AND ep{CONFIRM_EPOCH}")
            enforced = ((s3 <= STAGE3_MAX and s3b <= STAGE3_MAX) if j["arm"] == "markhor"
                        else (tr < TRAIN_MIN_KAGU and trb < TRAIN_MIN_KAGU))
            seed = SEEDS[j["attempt"]]
            d = {"name": name, "seed": seed, "epochs": [CHECK_EPOCH, CONFIRM_EPOCH], "stage3_median": [s3, s3b],
                 "train_auc": [tr, trb], "rule": rule, "fires": enforced}
            # Coordinator pause condition (2026-09-14 ~06:40): a seed-2027+ restart that ALSO fires means seed restarts
            # are not fixing the formulation -> stop launching restarts, leave the run going, report.
            pause_now = enforced and (j["attempt"] >= 1 or paused)
            if pause_now:
                d["action"] = "fires; seed restarts PAUSED (coordinator condition) - run continues, awaiting coordinator"
            elif enforced and j["attempt"] < 2:
                d["action"] = f"STOP + restart with seed {SEEDS[j['attempt'] + 1]}"
            elif enforced:
                d["action"] = "fires but no restarts left - continues"
            else:
                d["action"] = "continue"
            j["decisions"].append(d)
            say(f"STALL-RULE {name} seed {seed} ep{CHECK_EPOCH}+{CONFIRM_EPOCH}: stage3 median {s3:.4f}/{s3b:.4f}, "
                f"train AUC {tr:.4f}/{trb:.4f} | {j['arm']} rule ({rule}): {'FIRE' if enforced else 'pass'} -> {d['action']}")
            if pause_now and not paused:
                paused = True
                PAUSE_FLAG.write_text(f"{time.strftime('%H:%M:%S')} {name} seed {seed}: stage3 {s3:.4f}/{s3b:.4f} "
                                      f"train {tr:.4f}/{trb:.4f}\n")
                say(f"PAUSE seed restarts: {name} (seed {seed}) fired after a restart; no further restarts until the "
                    f"coordinator decides (flag {PAUSE_FLAG.relative_to(PROJECT)})")
            if enforced and not pause_now and j["attempt"] < 2:
                kill_tree(p)
                STALLED.mkdir(parents=True, exist_ok=True)
                dest = STALLED / name
                if dest.exists():
                    dest = STALLED / f"{name}-{int(time.time())}"
                shutil.move(str(PROJECT / f"models/{name}"), str(dest))
                shutil.copy(PROJECT / f"outputs/lift3d/{name}.log", dest / f"{name}.log")
                say(f"{name} stopped and moved to {dest.relative_to(PROJECT)}; fold {j['fold']} requeued as "
                    f"{run_name(j['arm'], j['fold'], j['attempt'] + 1)} (seed {SEEDS[j['attempt'] + 1]})")
                procs.pop(name, None)
                j["attempt"] += 1
                j["status"] = "pending"
        running = sum(j["status"] == "running" for j in jobs)
        pending = sorted((j for j in jobs if j["status"] == "pending"), key=lambda j: (-j["attempt"], JOBS.index((j["arm"], j["fold"]))))
        held = HOLD_FLAG.exists()
        if pending and held != hold_announced:
            say(f"launch HOLD {'ON' if held else 'OFF'} ({HOLD_FLAG.relative_to(PROJECT)}"
                f"{' present: plateau stall tests run first' if held else ' removed'}); pending: "
                + ", ".join(run_name(j["arm"], j["fold"], j["attempt"]) for j in pending))
            hold_announced = held
        if pending and not held and running < a.maxpar and time.time() - last_launch >= a.spacing and gpu_used_mib() <= a.gpu_max_mib:
            j = pending[0]
            name = run_name(j["arm"], j["fold"], j["attempt"])
            if (PROJECT / f"models/{name}/fold{j['fold']}/fold_done.json").exists():
                j["status"] = "done"
                say(f"{name} already done - skipped")
            elif (PROJECT / f"models/{name}").exists():
                j["status"] = "failed"
                say(f"ANOMALY {name}: models/{name} exists without fold_done.json - refused (no appending)")
            else:
                args = ["--folds", str(j["fold"]), "--out", f"models/{name}", *COMMON, *ARM_ARGS[j["arm"]],
                        "--seed", str(SEEDS[j["attempt"]])]
                log = open(PROJECT / f"outputs/lift3d/{name}.log", "w")
                subprocess.Popen(["nice", "-n", str(adj), "ionice", "-c2", "-n7", "uv", "run", "python",
                                  "scripts/train_lift3d_folds.py", *args], stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
                say(f"start {name} (seed {SEEDS[j['attempt']]}) :: scripts/train_lift3d_folds.py {' '.join(args)}")
                deadline = time.time() + 120
                p = None
                while time.time() < deadline and (p := find_trainer(name)) is None:
                    time.sleep(2)
                if p is None:
                    j["status"] = "failed"
                    say(f"ANOMALY {name}: trainer process not found 120 s after launch")
                else:
                    procs[name] = p
                    j["status"] = "running"
                last_launch = time.time()
        STATE.write_text(json.dumps({"updated": time.strftime("%H:%M:%S"), "jobs": jobs}, indent=1))
        if all(j["status"] in ("done", "failed") for j in jobs):
            say("lift3d_promote_supervisor finished: " + ", ".join(f"{run_name(j['arm'], j['fold'], j['attempt'])}={j['status']}" for j in jobs))
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
