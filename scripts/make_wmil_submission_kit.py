"""Assemble the two window-MIL submissions: `wmil` alone, and `wmil` + the measured TTA policy.

Both run the SAME five checkpoints from the SAME weights dataset; the only difference is the
`tta` flag, so the pair isolates exactly one variable on the real metric. That matters here
because of governing fact #2: model-diversity averaging gained locally three times and
delivered <=0 on the LB, while TTA gained +0.0027 locally and +0.002 on the LB — near 1:1. The
window-MIL readout is new, so whether TTA still behaves that way is not something to assume.

Inference-only: finished checkpoints in a weights dataset, code in the code dataset, nothing
trains on Kaggle. Nothing here contacts Kaggle; it writes the kit and prints the commands.

Usage:  uv run python scripts/make_wmil_submission_kit.py [--user <kaggle-username>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402

OUT = PROJECT / "outputs" / "kaggle_submission"
SYSTEM = "wmil"

PREAMBLE = [
    "import sys\n",
    "from pathlib import Path\n",
    "# The mount layout is never assumed: it has been /kaggle/input/<slug>/, it is now\n",
    "# /kaggle/input/datasets/<owner>/<slug>/, and the uploader re-extracts a zip under a\n",
    "# folder named after the archive. Searching survives all three.\n",
    "_hit = next(Path('/kaggle/input').rglob('rsna_baseline/__init__.py'), None)\n",
    "if _hit is None:\n",
    "    raise FileNotFoundError('rsna_baseline not found under /kaggle/input')\n",
    "sys.path.insert(0, str(_hit.parent.parent))\n",
    "print('package path:', _hit.parent.parent)\n",
    "\n",
    "from rsna_baseline import config, pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import torch\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "pipeline.init()\n",
    "write_benchmark_submission()   # a valid 0.5 file exists from the first second\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "from dualstage import kaggle_v2\n",
    "\n",
]

SHARED_DESC = [
    "# WINDOW-MIL. Same DINOv2-base encoder and the same recipe as v2dinobase (last 6 of 12\n",
    "# blocks trainable @ lr 8e-6, 3-slice triplets through the unmodified patch embed, slot\n",
    "# embedding + metadata MLP). The ONE change is the readout:\n",
    "#\n",
    "#   v2dinobase : pool patch features -> CLS-style vector -> one linear head -> 12 logits\n",
    "#   wmil       : score EVERY patch -> 12 logits per window -> sigmoid\n",
    "#                -> mean of the top-32 window probabilities per series   (level 1)\n",
    "#                -> MAX over present series                              (level 2)\n",
    "#\n",
    "# Both levels are non-linear, which is the whole point: for a linear head and a mean pool,\n",
    "# mean(W.x) == W.mean(x), so 'attention over patch features' is prediction-pooling in\n",
    "# disguise and measured +0.0008. Top-k is not, and it expresses the hypothesis that a study\n",
    "# is positive if ANY window of ANY series shows the finding.\n",
    "#\n",
    "# Local, 5 folds over all 4407 studies on the frozen report-hash split:\n",
    "#   CV 0.8620 +- 0.0085, OOF(rank) 0.8617, hard 0.7027, typical 0.8720\n",
    "#   vs control v2dinobase  0.8534 +- 0.0102 / 0.8532 / 0.6695 / 0.8618\n",
    "#   5/5 folds positive; hard-cohort gain +0.0332 is 3.9x the average gain of +0.0086.\n",
    "#\n",
    "# NOT an LB estimate: the DINOv2-family proxy->LB offset is +0.066/+0.068.\n",
    "\n",
]

NO_TTA = PREAMBLE + SHARED_DESC + [
    "# THIS NOTEBOOK: no TTA. k_eval=6 deterministic triplet centres, fp32 — exactly the eval\n",
    "# path the 0.8617 OOF was measured under, so the LB number it returns is comparable to\n",
    "# that OOF and gives this architecture its own proxy->LB offset.\n",
    "\n",
    "studies, rank = kaggle_v2.predict_system(dev, system='wmil')\n",
    "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n",
]

WITH_TTA = PREAMBLE + SHARED_DESC + [
    "# THIS NOTEBOOK: the measured TTA policy, two views — (k_eval=10, no transform) and\n",
    "# (k_eval=6, 5% shift) — probabilities averaged. Re-measured on THESE weights over all 5\n",
    "# folds rather than assumed from the CLS-readout family: see outputs/wmil_tta.log.\n",
    "#\n",
    "# TTA is the one mechanism that has transferred to this LB near 1:1 (+0.0027 local ->\n",
    "# +0.002 LB), unlike model-diversity averaging which gained locally three times and gave\n",
    "# <=0 on the LB. It also costs ~2x the per-study inference time, which the efficiency\n",
    "# track charges for: +0.001 AUC buys ~72 s of runtime there.\n",
    "#\n",
    "# CAVEAT worth recording: view 1 uses k_eval=10, so a series offers 10x576=5760 candidate\n",
    "# windows instead of 6x576=3456, while top-k stays fixed at 32. The effective quantile\n",
    "# therefore moves from the top 0.93% to the top 0.56% between the two views. That is a real\n",
    "# distribution shift for a top-k readout and does not arise for a mean-pooled one, so this\n",
    "# TTA policy is not the same operation here that it was for v2dinobase.\n",
    "\n",
    "studies, rank = kaggle_v2.predict_system(dev, system='wmil', tta=True)\n",
    "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n",
]


def notebook(src: list[str]) -> dict:
    return {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": src}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def kernel_meta(user: str, slug: str, title: str, nb_file: str, datasets: list[str]) -> dict:
    return {
        "id": f"{user}/{slug}", "title": title, "code_file": nb_file,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": False,
        # Pin the accelerator: unpinned, Kaggle may assign a P100 (sm_60) for which current
        # torch ships no kernels, and the run dies with "no kernel image is available".
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": datasets,
        "competition_sources": ["rsna-knee-abnormality-detection"],
        # Carried over from the v2dinobase kernel that ran green. The members are built with
        # pretrained=False and every weight travels in the checkpoint, so this mount is not
        # read — but matching a known-good kernel config costs nothing and an unexplained
        # difference from one is not worth the push cycle to discover.
        "model_sources": ["metaresearch/dinov2/PyTorch/small/1"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    ap.add_argument("--system", default=SYSTEM, help="package/system name; one weights dataset per system")
    ap.add_argument("--title", default="RSNA Knee window-MIL weights (5 folds)", help="dataset title, 6-50 chars")
    ap.add_argument("--only-tta", action="store_true", help="write only the TTA notebook")
    args = ap.parse_args()
    u = args.user
    SYS = args.system
    if not 6 <= len(args.title) <= 50:
        raise SystemExit(f"dataset title must be 6-50 chars (Kaggle exits 0 on rejection): {args.title!r}")
    wdir = OUT / f"weights_{SYS}"
    if not (wdir / "manifest.json").is_file():
        raise SystemExit(f"{wdir}/manifest.json missing — run package_v2_weights.py first")

    # ---- code dataset: refresh src/dualstage (build_member gained window-MIL support) ----
    dst = OUT / "code_dataset" / "src" / "dualstage"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(PROJECT / "src" / "dualstage", dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"code dataset: refreshed {dst}")

    (wdir / "dataset-metadata.json").write_text(json.dumps(
        # Kaggle rejects a dataset title outside 6-50 characters -- and the CLI still exits 0
        # when it does, so the failure is silent unless the message is read.
        {"title": args.title,
         "id": f"{u}/rsna-knee-{SYS}-weights",
         "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    ds = [f"{u}/rsna-knee-{SYS}-weights", f"{u}/rsna-knee-code"]
    nbs = [(f"rsna-knee-{SYS}", f"rsna knee {SYS}", NO_TTA), (f"rsna-knee-{SYS}-tta", f"rsna knee {SYS} tta", WITH_TTA)]
    for slug, title, src in (nbs[1:] if args.only_tta else nbs):
        src = [line.replace("system='wmil'", f"system='{SYS}'") for line in src]
        d = OUT / f"notebook_{slug.replace('rsna-knee-', '')}"
        d.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
        # A kernel's slug comes from its TITLE, not from the metadata id; if they disagree,
        # `push` updates one kernel while `status` reports on another. Assert they agree.
        assert title.replace(" ", "-") == slug, f"title {title!r} does not slugify to {slug!r}"
        (d / "kernel-metadata.json").write_text(
            json.dumps(kernel_meta(u, slug, title, nb_file, ds), indent=1))
        print(f"notebook: {d / nb_file}")

    mb = sum(p.stat().st_size for p in wdir.glob("*.pt")) / 1e6
    print(f"""
--- push, in this order (nothing below has been run) ---

# 1. weights ({mb:.0f} MB, new dataset)
uv run kaggle datasets create -p {wdir} --dir-mode zip

# 2. code — a new VERSION of the existing dataset (infer_v2 gained window-MIL support)
uv run kaggle datasets version -p {OUT / 'code_dataset'} \\
    -m "infer_v2: build_member reconstructs window-MIL models" --dir-mode zip

# 3. notebooks
uv run kaggle kernels push -p {OUT / f'notebook_{SYS}'}
uv run kaggle kernels push -p {OUT / f'notebook_{SYS}-tta'}

# 4. watch, then submit from the Kaggle UI (or `kaggle competitions submit`)
uv run kaggle kernels status {u}/rsna-knee-{SYS}
uv run kaggle kernels status {u}/rsna-knee-{SYS}-tta
""")


if __name__ == "__main__":
    main()
