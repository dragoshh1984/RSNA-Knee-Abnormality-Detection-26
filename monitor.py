"""Live view of this project's running jobs and machine load.

Long-running entrypoints register themselves by touching a JSON line into
``outputs/monitor_registry.jsonl`` via ``register()``; this script shows which
of those are still alive, plus GPU/CPU state.

Usage:  uv run python monitor.py [--watch]
"""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REGISTRY = Path(__file__).parent / "outputs" / "monitor_registry.jsonl"


def register(name: str, pid: int, cmd: str) -> None:
    """Call from any long-running entry script at startup."""
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "name": name,
        "pid": pid,
        "cmd": cmd,
        "started": datetime.now(timezone.utc).isoformat(),
    }
    with REGISTRY.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"<{cmd[0]} unavailable: {e}>"


def show() -> None:
    print(f"=== monitor @ {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")

    print("-- registered jobs --")
    if REGISTRY.exists():
        seen: dict[int, dict] = {}
        for line in REGISTRY.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                seen[e["pid"]] = e
        live = {pid: e for pid, e in seen.items() if _alive(pid)}
        if live:
            for pid, e in live.items():
                print(f"  [{pid}] {e['name']}  since {e['started']}  :: {e['cmd']}")
        else:
            print("  (none alive)")
    else:
        print("  (no registry yet)")

    print("\n-- GPU --")
    print(
        _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ]
        ).strip()
        or "  (no GPU info)"
    )

    print("\n-- load --")
    print("  " + Path("/proc/loadavg").read_text().strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="refresh every 10 s")
    args = parser.parse_args()
    if args.watch:
        while True:
            print("\033[2J\033[H", end="")
            show()
            time.sleep(10)
    else:
        show()


if __name__ == "__main__":
    main()
