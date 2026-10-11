"""Parity of `kaggle_v2.predict_systems` across device layouts (docs/analysis_d4_blend.md 5.1, two-T4 inference).

Runs the notebook path twice on the 3 local sample studies (a CONTRACT test, never a score): once with every member
on one device, once with members dealt round-robin over two devices and run in concurrent threads. Raw
probabilities (rank_scope="all") must agree to fp32 noise. Locally there is one GPU, so the second device is the
CPU: that exercises the dealing, the per-member device threading of build / fingerprint / deploy geometry and the
concurrent writes, which is what can break; CUDA-vs-CUDA numerics are the same code on the same arch.

  uv run python scripts/multidevice_parity.py --pkg outputs/kaggle_submission/weights_zorse --system zorse \
      --pkg outputs/kaggle_submission/weights_dorcopsis --system dorcopsis
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", type=Path, required=True, action="append")
    ap.add_argument("--system", required=True, action="append")
    ap.add_argument("--second", default="cpu", help="the second device (cpu locally; cuda:1 on a 2-GPU box)")
    ap.add_argument("--data", type=Path, default=PROJECT / "data")
    ap.add_argument("--atol", type=float, default=1e-4)
    a = ap.parse_args()
    if len(a.pkg) != len(a.system):
        raise SystemExit(f"{len(a.pkg)} --pkg but {len(a.system)} --system")
    from rsna_baseline import config as bconfig
    from rsna_baseline import pipeline

    bconfig.ROOT = str(a.data)
    bconfig.T0 = time.time()
    pipeline.init()
    from dualstage import kaggle_v2

    d0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "input"          # real mount layout: os.walk does not follow symlinked directories
        for pkg in a.pkg:
            mount = base / pkg.name
            mount.mkdir(parents=True)
            for f in sorted(pkg.iterdir()):
                if f.suffix == ".zip" or f.name == "dataset-metadata.json":
                    continue
                try:
                    os.link(f, mount / f.name)
                except OSError:
                    shutil.copy2(f, mount / f.name)
        runs = {}
        for tag, devs in (("one", [d0]), ("two", [d0, torch.device(a.second)])):
            t0 = time.time()
            studies, mats = kaggle_v2.predict_systems(d0, list(a.system), base=str(base), rank_scope="all",
                                                      devices=devs)
            runs[tag] = (list(studies), mats, time.time() - t0)
            print(f"[{tag}] {[str(d) for d in devs]}: {time.time() - t0:.0f}s", flush=True)
    s1, m1, _ = runs["one"]
    s2, m2, _ = runs["two"]
    if s1 != s2:
        raise SystemExit("study lists differ between device layouts")
    worst = 0.0
    for name in a.system:
        d = float(np.abs(np.asarray(m1[name]) - np.asarray(m2[name])).max())
        worst = max(worst, d)
        print(f"  {name}: max |p_one - p_two| = {d:.2e}  (finite: {np.isfinite(m2[name]).all()})")
    ok = worst <= a.atol
    print(f"{'PASS' if ok else 'FAIL'}: worst {worst:.2e} vs atol {a.atol:.0e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
