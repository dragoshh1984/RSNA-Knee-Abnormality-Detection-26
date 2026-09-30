"""GPU-sharing guard for the 3D-lift arms (coordinator pre-approval, 2026-09-13).

binturong-f134 (another project's long training) has priority on the GPU; its epochs must stay <= 470 s (+25 %).
The contended resource is GPU compute (pmon: binturong 55-96 %, 3D arm 24-41 %; CPU 90 % idle, no IO wait), so
the remedy throttles the lift3d trainer's GPU share from OUTSIDE the process: SIGSTOP its main process for `pause`
seconds out of every `period` seconds, SIGCONT after. Training math is unchanged; the arm only runs slower.

Policy
  - follow binturong's log; a binturong epoch > --limit s while a matching trainer runs -> attach at --pause1
    (8 s / 60 s); a further breach at that level -> --pause2 (15 s / 60 s); further breaches are logged;
  - trainers matched by --match (regex over the command line); default = every lift3d / margay trainer (since
    2026-09-13 23:3x: "same GPU rules and guard" for pudu, quoll-f2 and margay; it was 3D arms only before);
  - a new trainer PID resets the level: later arms are re-attached only if the limit is breached again;
  - only epochs after --after (fold:epoch) count, so already-reported epochs do not trigger it;
  - exit (resuming any paused process) when binturong exits.

Safety
  - the trainers call `subprocess.run(["nvidia-smi", ...], timeout=20)` at epoch boundaries; pausing the parent
    during that call could trip the 20 s timeout on resume. The guard never pauses while the trainer has an
    nvidia-smi child, and re-checks right after SIGSTOP (resuming at once if one appeared);
  - no DataLoader timeout / watchdog exists in the trainers (checked 2026-09-13);
  - SIGTERM / SIGINT / SIGHUP and normal exit always SIGCONT the paused PID (finally + atexit). SIGKILL cannot be
    trapped: the lift3d watcher alerts if a trainer stays in stopped state for > 60 s.

Outputs: outputs/lift3d/dutycycle.log (events), outputs/lift3d/dutycycle_state.json (per-arm pause totals),
         outputs/lift3d/gpu_guard.pid.

Usage:  nohup uv run python scripts/lift3d_gpu_guard.py --after 3:9 >> outputs/lift3d/dutycycle.log 2>&1 &
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
BEP = re.compile(r"\[\s*([\d.]+)s\]\s+fold (\d) epoch (\d+)/60")
STATE = {"paused_pid": None}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def alive(pid: int | None) -> bool:
    return bool(pid) and Path(f"/proc/{pid}").exists()


def resume_any() -> None:
    pid = STATE["paused_pid"]
    if pid and alive(pid):
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
    STATE["paused_pid"] = None


def on_signal(signum, _frame):
    resume_any()
    log(f"guard received signal {signum}: resumed trainer, exiting")
    raise SystemExit(128 + signum)


def find_trainer(match: re.Pattern) -> tuple[int | None, str | None]:
    """Main python process of the running matching trainer (not its uv parent, forkserver or workers)."""
    out = subprocess.run(["pgrep", "-af", r"scripts/train_"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid_s, _, args = line.partition(" ")
        if "python3" in args and "uv run" not in args and "forkserver" not in args and match.search(args):
            m = re.search(r"--out \S*?([^/\s]+)(?:\s|$)", args)
            return int(pid_s), (m.group(1) if m else "?")
    return None, None


def has_nvidia_smi_child(pid: int) -> bool:
    return subprocess.run(["pgrep", "-P", str(pid), "-x", "nvidia-smi"], capture_output=True).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binturong-pid", type=int, default=1201570)
    ap.add_argument("--binturong-log", type=Path, default=PROJECT / "outputs" / "tips_fusion" / "binturong-f134.log")
    ap.add_argument("--limit", type=float, default=470.0)
    ap.add_argument("--pause1", type=float, default=8.0)
    ap.add_argument("--pause2", type=float, default=15.0)
    ap.add_argument("--period", type=float, default=60.0)
    ap.add_argument("--match", default=r"scripts/train_(lift3d|margay)_folds\.py",
                    help="regex over the trainer command line (was 'train_lift3d_folds.py ... --arm tamaraw' before 23:3x)")
    ap.add_argument("--after", default="3:9", help="only binturong epochs strictly after fold:epoch count")
    ap.add_argument("--pidfile", type=Path, default=PROJECT / "outputs" / "lift3d" / "gpu_guard.pid")
    ap.add_argument("--state", type=Path, default=PROJECT / "outputs" / "lift3d" / "dutycycle_state.json")
    args = ap.parse_args()
    after = tuple(int(x) for x in args.after.split(":"))
    match = re.compile(args.match)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    atexit.register(resume_any)
    if args.pidfile.exists() and alive(int(args.pidfile.read_text().strip() or 0)):
        raise SystemExit(f"another guard is running (pid {args.pidfile.read_text().strip()})")
    args.pidfile.write_text(str(os.getpid()))
    state = json.loads(args.state.read_text()) if args.state.exists() else {"arms": {}}

    prev_t, prev_key = None, None
    for line in open(args.binturong_log, errors="replace"):
        m = BEP.search(line)
        if m:
            prev_t, prev_key = float(m.group(1)), (int(m.group(2)), int(m.group(3)))
    offset = args.binturong_log.stat().st_size
    level, level_pid, next_pause_at = 0, None, None
    log(f"guard started (pid {os.getpid()}): limit {args.limit:.0f} s, pauses {args.pause1:g}/{args.pause2:g} s per "
        f"{args.period:g} s, match /{args.match}/, counting binturong epochs after fold {after[0]} epoch {after[1]}; "
        f"last seen {prev_key}")
    try:
        while alive(args.binturong_pid):
            trainer, arm = find_trainer(match)
            if trainer != level_pid:
                if level_pid is not None:
                    resume_any()
                    log(f"trainer changed ({level_pid} -> {trainer} {arm}): duty cycle reset to off")
                level, level_pid, next_pause_at = 0, trainer, None
            size = args.binturong_log.stat().st_size
            if size < offset:
                offset = 0
            if size > offset:
                with open(args.binturong_log, errors="replace") as f:
                    f.seek(offset)
                    chunk = f.read()
                    offset = f.tell()
                for line in chunk.splitlines():
                    m = BEP.search(line)
                    if not m:
                        continue
                    t, key = float(m.group(1)), (int(m.group(2)), int(m.group(3)))
                    dur = t - prev_t if (prev_t is not None and t > prev_t and prev_key and key[0] == prev_key[0]) else None
                    prev_t, prev_key = t, key
                    if dur is None or key <= after:
                        continue
                    pause = (0.0, args.pause1, args.pause2)[level]
                    if dur > args.limit and trainer:
                        if level < 2:
                            level += 1
                            new_pause = (0.0, args.pause1, args.pause2)[level]
                            log(f"{'APPLIED' if level == 1 else 'ESCALATED'} duty cycle {new_pause:g}/{args.period:g} s to "
                                f"{arm} (pid {trainer}): binturong fold {key[0]} epoch {key[1]} = {dur:.0f} s > {args.limit:.0f} s "
                                f"(previous level {pause:g}/{args.period:g})")
                            next_pause_at = time.time() + 5
                        else:
                            log(f"STILL SLOW at {args.pause2:g}/{args.period:g} on {arm}: binturong fold {key[0]} epoch "
                                f"{key[1]} = {dur:.0f} s (no further level; needs a decision)")
                    else:
                        log(f"binturong fold {key[0]} epoch {key[1]} = {dur:.0f} s (limit {args.limit:.0f}); trainer "
                            f"{arm or 'none'} duty {pause:g}/{args.period:g}")
            if level > 0 and trainer and alive(trainer) and next_pause_at is not None and time.time() >= next_pause_at:
                pause = (0.0, args.pause1, args.pause2)[level]
                if has_nvidia_smi_child(trainer):
                    next_pause_at = time.time() + 5
                else:
                    os.kill(trainer, signal.SIGSTOP)
                    STATE["paused_pid"] = trainer
                    if has_nvidia_smi_child(trainer):
                        resume_any()
                        next_pause_at = time.time() + 5
                    else:
                        time.sleep(pause)
                        resume_any()
                        a = state["arms"].setdefault(arm, {"paused_s": 0.0, "cycles": 0, "levels": []})
                        a["paused_s"] += pause
                        a["cycles"] += 1
                        tag = f"{pause:g}/{args.period:g}"
                        if tag not in a["levels"]:
                            a["levels"].append(tag)
                        args.state.write_text(json.dumps(state, indent=1))
                        next_pause_at = time.time() + args.period - pause
            time.sleep(1.0)
        log("binturong finished: duty cycle stopped")
    finally:
        resume_any()
        if args.pidfile.exists() and args.pidfile.read_text().strip() == str(os.getpid()):
            args.pidfile.unlink()
        log("guard exit (any paused trainer resumed)")


if __name__ == "__main__":
    sys.exit(main())
