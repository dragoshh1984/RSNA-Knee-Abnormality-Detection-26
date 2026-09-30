"""Assemble a Kaggle code-competition submission that runs OUR package.

This is a **code competition**: a submission is a notebook that Kaggle executes against the
hidden ~1300-study test set with no internet. A `submission.csv` produced locally cannot be
uploaded — only the code that produces one can. So the kit has two pieces:

  1. a Kaggle **dataset** holding `src/rsna_baseline/` (our restructured package), and
  2. a four-line **notebook** that puts it on `sys.path` and calls `pipeline.run()`.

`run()` takes the package-inference branch whenever a weights package is mounted, which is
exactly the path the original notebook scores with, and the path we already reproduced
locally (`models/kernel-baseline-repro-infer`: 20/20 fingerprints matched, rank-mean of 20
members, 3x13 submission, no nulls).

Nothing here contacts Kaggle. It writes the kit to outputs/kaggle_submission/ and prints the
push/submit commands for a human to run, because submitting spends a daily slot and
CLAUDE.md reserves that decision for the user.

Usage:  uv run python scripts/make_submission_kit.py [--user <kaggle-username>]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

PROJECT = Path(__file__).parent.parent
OUT = PROJECT / "outputs" / "kaggle_submission"
COMP = "rsna-knee-abnormality-detection"

PREAMBLE = [
    "# Put our package on the path. Mount layout is not assumed: it has been\n",
    "# /kaggle/input/<slug>/ and is /kaggle/input/datasets/<owner>/<slug>/ here, and the\n",
    "# uploader turns the source tree into an archive Kaggle re-extracts under a folder of\n",
    "# its own name. Searching for the package survives all of that.\n",
    "import sys\n",
    "from pathlib import Path\n",
    "_hit = next(Path('/kaggle/input').rglob('rsna_baseline/__init__.py'), None)\n",
    "if _hit is None:\n",
    "    raise FileNotFoundError('rsna_baseline not found anywhere under /kaggle/input')\n",
    "sys.path.insert(0, str(_hit.parent.parent))\n",
    "print('package path:', _hit.parent.parent)\n",
    "\n",
]

BASELINE_SOURCE = PREAMBLE + [
    "# RSNA Knee — inference from the ATTACHED pilkwang weights package, run through our\n",
    "# restructured `rsna_baseline` package (a verbatim restructuring of the\n",
    "# pilkwang/rsna-knee-baseline-v1 notebook; see baseline_kernel_map.md).\n",
    "#\n",
    "# `pipeline.run()` takes the package-inference branch because a weights dataset is\n",
    "# attached: it decodes the test studies once per pixel-group, checks every member's\n",
    "# fingerprint before trusting it, and writes the rank-mean submission.\n",
    "\n",
    "from rsna_baseline import pipeline\n",
    "\n",
    "pipeline.init()\n",
    "pipeline.run()\n",
]

OURS_SOURCE = PREAMBLE + [
    "# RSNA Knee — OUR five fold models (models/cv5-12sl-60ep), rank-averaged.\n",
    "#\n",
    "# CV 0.8424 +- 0.0093 over the 5 report-hash folds; OOF 0.8421 on 4407 studies.\n",
    "# Every member is fingerprint-checked before it is allowed to contribute, so a\n",
    "# preprocessing mismatch stops the run instead of silently changing the pixels.\n",
    "\n",
    "# Runtime ceiling. The competition's exact notebook limit is NOT verified (it is not\n",
    "# exposed via the API or the static page) - set this to (limit - ~1h) once you know\n",
    "# it. TTA windows then adapt to whatever is left, uniformly across every member.\n",
    "from rsna_baseline import config\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "\n",
    "import torch\n",
    "from rsna_baseline import pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import ensemble_infer\n",
    "\n",
    "pipeline.init()\n",
    "write_benchmark_submission()   # a valid 0.5 file exists from the first second\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "systems = [s for s in ensemble_infer.discover_systems() if s['name'] == 'ours']\n",
    "assert systems, 'our weights dataset is not attached'\n",
    "ensemble_infer.infer(systems, dev, out_path='submission.csv')\n",
]

BLEND_SOURCE = PREAMBLE + [
    "# RSNA Knee — BLEND: our 5 fold models and the 20-member pilkwang package,\n",
    "# weighted 50/50 BY SYSTEM (not 25 flat members: flat pooling would give ours only\n",
    "# 20% of the say, which is not the blend that was measured).\n",
    "#\n",
    "# Measured on OOF over the same 4407 studies: ours 0.8421, package 0.8477,\n",
    "# 50/50 rank blend 0.8496 - better than either alone (per-label Spearman 0.922).\n",
    "#\n",
    "# All 25 members share one pixel_group, so the test set is decoded ONCE.\n",
    "# If the machine is too slow for every TTA window, the window count is reduced\n",
    "# uniformly across all members so the two systems stay comparable.\n",
    "\n",
    "# Runtime ceiling. The competition's exact notebook limit is NOT verified (it is not\n",
    "# exposed via the API or the static page) - set this to (limit - ~1h) once you know\n",
    "# it. TTA windows then adapt to whatever is left, uniformly across every member.\n",
    "from rsna_baseline import config\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "\n",
    "import torch\n",
    "from rsna_baseline import pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import ensemble_infer\n",
    "\n",
    "pipeline.init()\n",
    "write_benchmark_submission()\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "found = {s['name']: s for s in ensemble_infer.discover_systems()}\n",
    "assert {'ours', 'package'} <= set(found), f'need both systems, found {list(found)}'\n",
    "ensemble_infer.infer([found['ours'], found['package']],\n",
    "                     dev, weights=[0.5, 0.5], out_path='submission.csv')\n",
]

ENS4_SOURCE = PREAMBLE + [
    "# RSNA Knee - FOUR-SYSTEM ENSEMBLE, equal weight, 20 members total.\n",
    "#\n",
    "# Measured on OOF over all 4407 training studies (ranked within fold, then averaged):\n",
    "#   cv5-12sl-60ep             0.8421   (the reference system)\n",
    "#   v4-slotdrop015-12sl       0.8447   (+ slot dropout p=0.15, train-time only)\n",
    "#   v1b-density-18sl-band0208 0.8435   (18 slices/slot instead of 12)\n",
    "#   v2-res448-12sl            0.8443   (448 px instead of 336)\n",
    "#   ---- equal-weight rank mean of the four ----  0.8530\n",
    "#\n",
    "# +0.0109 over the reference alone, and larger than any single arm's delta. The gain is\n",
    "# the decorrelation, not the individual scores: mean OOF-rank correlation to the\n",
    "# reference runs 0.90-0.92. 'all but one' subsets land within 0.0002 of this, so the\n",
    "# choice of four is not a selection artifact.\n",
    "#\n",
    "# THREE distinct decodes are needed (336px/12sl for the first two systems, 336px/18sl,\n",
    "# 448px/12sl). `ensemble_infer.infer` groups members by pixel_group and builds ONE cache\n",
    "# at a time, freeing each before the next - which is what keeps this inside Kaggle's\n",
    "# ~29 GB host RAM: the largest single cache is 448px/12sl at ~17.5 GB for 1300 studies,\n",
    "# not the ~43 GB all three would need at once.\n",
    "\n",
    "from rsna_baseline import config\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "\n",
    "# Non-overlapping TTA windows: 4 for a 12-slice cache, 6 for an 18-slice one, instead of\n",
    "# the 10 and 16 that overlapping windows would give. Two reasons. It is how the 0.8530\n",
    "# OOF was actually measured (group-averaged, not sliding-window), so the submission\n",
    "# matches its own reference; and it cuts inference roughly 2.5x, which is what makes 20\n",
    "# members over three decodes fit the budget without the adaptive trimmer kicking in.\n",
    "from rsna_baseline.inference import package as _pkg\n",
    "_pkg.TTA_OVERLAP = False\n",
    "\n",
    "import torch\n",
    "from rsna_baseline import pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import ensemble_infer\n",
    "\n",
    "pipeline.init()\n",
    "write_benchmark_submission()   # a valid 0.5 file exists from the first second\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "\n",
    "WANT = ['cv5-12sl-60ep', 'v4-slotdrop015-12sl',\n",
    "        'v1b-density-18sl-band0208', 'v2-res448-12sl']\n",
    "found = {s['name']: s for s in ensemble_infer.discover_systems()}\n",
    "missing = [w for w in WANT if w not in found]\n",
    "assert not missing, f'missing systems {missing}; found {sorted(found)}'\n",
    "# Selected by name rather than by 'everything discovered': any other weights package that\n",
    "# happens to be mounted must not silently join the ensemble and change the weighting.\n",
    "systems = [found[w] for w in WANT]\n",
    "ensemble_infer.infer(systems, dev, weights=[0.25] * 4, out_path='submission.csv')\n",
]


def build_notebook(source) -> dict:
    return {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": source}],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None, help="Kaggle username for the metadata refs")
    args = ap.parse_args()

    user = args.user
    if user is None:
        try:
            user = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
        except Exception:
            user = "YOUR_KAGGLE_USERNAME"

    code_ds = OUT / "code_dataset"
    if code_ds.exists():
        shutil.rmtree(code_ds)
    (code_ds / "src").mkdir(parents=True)

    # The package only — no data, no weights, no caches. `ensemble_infer` rides along
    # because the ours/blend notebooks import it.
    shutil.copytree(PROJECT / "src" / "rsna_baseline", code_ds / "src" / "rsna_baseline",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(PROJECT / "src" / "ensemble_infer.py", code_ds / "src" / "ensemble_infer.py")
    # `dualstage` carries StudyNetV2 and the chunked Kaggle driver, which every v2/RADIO
    # notebook imports. It was being added to the uploaded dataset by hand; that is how a
    # code change (e.g. build_member's alias tolerance) can silently fail to ship.
    shutil.copytree(PROJECT / "src" / "dualstage", code_ds / "src" / "dualstage",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # `lift3d` carries the DICOM geometry and the canonical knee frame. `dualstage.xview` /
    # `xview_deploy` import it to place every patch token in patient mm, which the anchored query arms need AT
    # INFERENCE. Omitting it cost one failed Kaggle run (ModuleNotFoundError at the fingerprint check).
    shutil.copytree(PROJECT / "src" / "lift3d", code_ds / "src" / "lift3d",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(PROJECT / "src" / "thread_guard.py", code_ds / "src" / "thread_guard.py")
    shutil.copy(PROJECT / "docs" / "baseline_kernel_map.md", code_ds / "baseline_kernel_map.md")

    # A flat archive as well as the tree, because the uploader may not carry directories.
    shutil.make_archive(str(code_ds / "code"), "zip", root_dir=code_ds, base_dir="src")

    json.dump({"title": "RSNA Knee code (rsna_baseline)",
               "id": f"{user}/rsna-knee-code",
               "licenses": [{"name": "CC0-1.0"}]},
              open(code_ds / "dataset-metadata.json", "w"), indent=1)

    variants = [
        ("baseline", BASELINE_SOURCE, "RSNA Knee baseline ours",
         ["pilkwang/rsna-knee-llm-labels", "pilkwang/rsna-knee-weights", f"{user}/rsna-knee-code"]),
        ("ours", OURS_SOURCE, "RSNA Knee ours",
         [f"{user}/rsna-knee-our-weights", f"{user}/rsna-knee-code"]),
        ("blend", BLEND_SOURCE, "RSNA Knee blend",
         ["pilkwang/rsna-knee-weights", f"{user}/rsna-knee-our-weights", f"{user}/rsna-knee-code"]),
        ("ens4", ENS4_SOURCE, "RSNA Knee 4-system ensemble",
         [f"{user}/rsna-knee-ens4-weights", f"{user}/rsna-knee-code"]),
    ]
    for name, source, title, datasets in variants:
        nb_dir = OUT / f"notebook_{name}"
        if nb_dir.exists():
            shutil.rmtree(nb_dir)
        nb_dir.mkdir(parents=True)
        slug = f"rsna-knee-{name}"
        json.dump(build_notebook(source), open(nb_dir / f"{slug}.ipynb", "w"), indent=1)
        json.dump({
            "id": f"{user}/{slug}", "title": title, "code_file": f"{slug}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": False,
            # Pin the accelerator. Left unset, Kaggle may assign a P100 (sm_60), which
            # recent PyTorch/CUDA builds no longer ship kernels for -> the run dies with
            # "no kernel image is available for execution on the device". The original
            # kernel pinned the same T4.
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": datasets,
            "competition_sources": [COMP],
            "model_sources": ["metaresearch/dinov2/PyTorch/small/1"],
        }, open(nb_dir / "kernel-metadata.json", "w"), indent=1)

    n_py = len(list((code_ds / "src").rglob("*.py")))
    wd = OUT / "weights_dataset"
    print(f"kit written to {OUT}")
    print(f"  code_dataset/     {n_py} python files (package + ensemble_infer)")
    print(f"  weights_dataset/  {'present' if wd.exists() else 'MISSING - run scripts/package_our_weights.py'}")
    for name, _, title, _ in variants:
        print(f"  notebook_{name}/{' ' * (9 - len(name))}{title}")

    print("\n--- publish the two datasets once ---")
    print(f"  kaggle datasets create -p {code_ds} -r zip")
    if wd.exists():
        print(f"  kaggle datasets create -p {wd} -r zip")
    print("  # on later updates use: kaggle datasets version -p <dir> -m 'note' -r zip")
    print("\n--- then per submission (each spends a daily slot; yours to run) ---")
    for name, _, _, _ in variants:
        print(f"  kaggle kernels push -p {OUT}/notebook_{name}    "
              f"# then Submit to Competition from the kernel page")
    print(f"\n  kaggle kernels status {user}/rsna-knee-ours")


if __name__ == "__main__":
    main()
