"""Run the KAGGLE notebook path locally against the 3 sample test studies (NEXT_STEPS_queries.md).

`kaggle_v2.predict_system` end to end -- package discovery, `build_member`, the fingerprint check, the DICOM
decode, the per-chunk deploy geometry and the forward -- on `data/test_series`. Those 3 studies are a CONTRACT
test, never a score (the real test set replaces them); what it catches is exactly what a Kaggle run would: a
member that cannot be built, a fingerprint that cannot be verified, geometry that cannot be derived from headers.

  uv run python scripts/lq_dryrun_kaggle.py --pkg outputs/kaggle_submission/weights_bharalcls --system bharalcls
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

import argparse  # noqa: E402
import os  # noqa: E402

# IMPORT ONLY WHAT SHIPS. The point of this check is to fail exactly where Kaggle would, so the repo's own
# `src/` must NOT be importable: the code dataset's `src/` is the whole world, as it is in the notebook.
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--code", type=Path, default=PROJECT / "outputs" / "kaggle_submission" / "code_dataset" / "src")
_known, _ = _ap.parse_known_args()
CODE = _known.code.resolve()
if not (CODE / "rsna_baseline" / "__init__.py").is_file():
    raise SystemExit(f"{CODE} is not a built code dataset; run scripts/make_submission_kit.py first")
# Drop only the repo's OWN import roots (src/, scripts/); the venv's site-packages live elsewhere and must stay.
_repo_roots = {str(PROJECT), str(PROJECT / "src"), str(PROJECT / "scripts"), ""}
sys.path[:] = [p for p in sys.path if p not in _repo_roots]
sys.path.insert(0, str(CODE))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", type=Path, required=True, action="append",
                    help="repeat to mount several packages (a blend)")
    ap.add_argument("--system", required=True, action="append",
                    help="repeat, once per --pkg, in the blend order")
    ap.add_argument("--tta-variant", choices=("none", "a", "b"), default="none",
                    help="a: full TTA on the wmil half only. b: both halves at k=(6,4). "
                         "These are the two policies shipped as blendtta-a / blendtta-b; the dry run exists to "
                         "prove the per-system view list reaches predict_member, since that is what a 9 h "
                         "overrun on Kaggle costs to find out (56341143).")
    ap.add_argument("--rank-scope", choices=("chunk", "all"), default="chunk")
    ap.add_argument("--data", type=Path, default=PROJECT / "data")
    ap.add_argument("--code", type=Path, default=None, help="code dataset src (parsed early; see top of file)")
    a = ap.parse_args()
    from rsna_baseline import config as bconfig
    from rsna_baseline import pipeline

    bconfig.ROOT = str(a.data)
    bconfig.T0 = __import__("time").time()
    pipeline.init()
    from dualstage import kaggle_v2

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        # os.walk does not follow a symlinked directory, so `find_all_packages` would see nothing: copy the
        # package's small files and hard-link the weights, reproducing the real mount layout.
        base = Path(tmp) / "input"
        for pkg in a.pkg:
            mount = base / pkg.name
            mount.mkdir(parents=True)
            for f in sorted(pkg.iterdir()):
                if f.suffix == ".zip" or f.name == "dataset-metadata.json":
                    continue
                try:
                    os.link(f, mount / f.name)
                except OSError:
                    __import__("shutil").copy2(f, mount / f.name)
        if len(a.system) != len(a.pkg):
            raise SystemExit(f"{len(a.pkg)} --pkg but {len(a.system)} --system")
        if len(a.system) == 1 and a.tta_variant == "none":
            studies, rank = kaggle_v2.predict_system(dev, base=str(base), system=a.system[0])
            mats = {a.system[0]: rank}
        else:
            from dualstage.infer_v2 import TTA_VIEWS, shift_uint8
            by_sys = {}
            if a.tta_variant == "a":
                by_sys = {"wmil": TTA_VIEWS, "bharalcv5": None}
            elif a.tta_variant == "b":
                by_sys = {"bharalcv5": [(6, None), (4, None)],
                          "wmil": [(6, None), (4, shift_uint8)]}
            by_sys = {k: v for k, v in by_sys.items() if k in a.system}
            studies, mats = kaggle_v2.predict_systems(dev, list(a.system), base=str(base),
                                                      rank_scope=a.rank_scope, tta_by_system=by_sys)
    print(f"\nstudies: {list(studies)}")
    for name, rank in mats.items():
        print(f"  {name}: rank matrix {rank.shape}, finite {np.isfinite(rank).all()}, "
              f"range [{rank.min():.3f}, {rank.max():.3f}]")
        if not np.isfinite(rank).all():
            raise SystemExit(f"non-finite predictions from {name}")
    print("DRY RUN OK: the notebook path builds, fingerprints and forwards "
          f"{len(mats)} system(s), tta_variant={a.tta_variant}")


if __name__ == "__main__":
    main()
