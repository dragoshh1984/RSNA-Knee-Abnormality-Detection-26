"""Assemble the two v2 submissions: `v2dino` alone, and the 5-system blend.

Submission A (`rsna-knee-v2dino`) runs the new architecture on its own. It exists to answer
one question — does this thing transfer to the real metric at all — because everything we
know about it comes from agreement with LLM-derived labels, and the LB scores agreement with
radiologists. A blend-only submission could not separate "v2 helped" from "the blend moved".

Submission B (`rsna-knee-ens5`) is the equal-weight rank mean of five systems, which is the
0.8584 OOF configuration.

Both are inference-only: a weights dataset of finished checkpoints, a code dataset, and a
notebook that mounts both. Nothing trains on Kaggle.

Nothing here contacts Kaggle. It writes the kit and prints the push/submit commands.

Usage:  uv run python scripts/make_v2_submission_kit.py [--user <kaggle-username>]
"""

from __future__ import annotations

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
    "# Put our packages on the path. The mount layout is never assumed: it has been\n",
    "# /kaggle/input/<slug>/ and is /kaggle/input/datasets/<owner>/<slug>/, and the uploader\n",
    "# re-extracts the zip under a folder named after the archive. Searching survives all of it.\n",
    "import sys\n",
    "from pathlib import Path\n",
    "_hit = next(Path('/kaggle/input').rglob('rsna_baseline/__init__.py'), None)\n",
    "if _hit is None:\n",
    "    raise FileNotFoundError('rsna_baseline not found anywhere under /kaggle/input')\n",
    "sys.path.insert(0, str(_hit.parent.parent))\n",
    "print('package path:', _hit.parent.parent)\n",
    "\n",
]

V2_ONLY = PREAMBLE + [
    "# RSNA Knee - v2dino ALONE (StudyNetV2, 5 fold models, rank mean).\n",
    "#\n",
    "# DINOv2-small with the last 6 of 12 blocks trainable at lr 8e-6; 3-slice triplets fed\n",
    "# through the UNMODIFIED patch embed (the dual-stage inflated the stem 3->12 channels at\n",
    "# x0.25, which breaks the pretrained input distribution at layer one); gated attention\n",
    "# pooling over triplets; slot embedding + metadata MLP; masked mean across slots.\n",
    "#\n",
    "# Local, over all 4407 training studies on the frozen report-hash 5-fold split:\n",
    "#   CV 0.8490 +- 0.0095, OOF 0.8486, 5/5 folds above the 0.8424 baseline (+0.0066).\n",
    "#\n",
    "# WHY THIS IS SUBMITTED ALONE. Our OOF has moved +0.0109 across three prior submissions\n",
    "# while the public LB moved +0.001 (0.894 -> 0.894 -> 0.895). Either the LB cannot resolve\n",
    "# differences this size, or local gains are not transferring. A blend-only submission\n",
    "# cannot tell those apart, or tell either from 'v2 specifically does not transfer'.\n",
    "#\n",
    "# No TTA and fp32 eval, with k_eval=6 deterministic triplet centres - exactly the\n",
    "# configuration the 0.8486 OOF was measured under. Under autocast fp16 this model emits\n",
    "# 500-700 non-finite logits per epoch; the completed run logged zero.\n",
    "\n",
    "from rsna_baseline import config, pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import torch\n",
    "\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "pipeline.init()\n",
    "write_benchmark_submission()   # a valid 0.5 file exists from the first second\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "\n",
    "from dualstage import kaggle_v2\n",
    "studies, rank = kaggle_v2.predict_system(dev)\n",
    "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n",
]

ENS5 = PREAMBLE + [
    "# RSNA Knee - FIVE-SYSTEM ENSEMBLE, equal weight (25 members total).\n",
    "#\n",
    "# Measured on OOF over all 4407 training studies, ranked within (fold, label):\n",
    "#   cv5-12sl-60ep              0.8421\n",
    "#   v4-slotdrop015-12sl        0.8447\n",
    "#   v1b-density-18sl-band0208  0.8435\n",
    "#   v2-res448-12sl             0.8443\n",
    "#   v2-dino-frozen6            0.8486   <- new, and the least correlated\n",
    "#   ---- equal-weight rank mean of the five ----  0.8584   (was 0.8530 without it)\n",
    "#\n",
    "# The gain is decorrelation, not accuracy: the four older systems sit at Spearman\n",
    "# 0.898-0.906 with each other; v2dino sits at 0.820-0.828 against all four. Every one of\n",
    "# the top 10 of 31 subsets contains it, and the best subset is 0.8590 vs 0.8584 for the\n",
    "# full set, so the choice of five is not a selection artifact.\n",
    "#\n",
    "# FOUR distinct decodes: 336px/12sl, 336px/18sl, 448px/12sl for the baseline family, and\n",
    "# 336px/24sl for v2dino. The last is ~21 GB at 1300 studies - more than anything that has\n",
    "# run on this ~29 GB host - so kaggle_v2 chunks the pixels and keeps its five small models\n",
    "# resident instead, then hands its per-system rank to the same weighting rule as the rest.\n",
    "\n",
    "from rsna_baseline import config\n",
    "config.TIME_BUDGET = 8.0 * 3600\n",
    "\n",
    "# Non-overlapping TTA windows for the baseline family: how the 0.8530 OOF was measured,\n",
    "# and ~2.5x cheaper than sliding windows.\n",
    "from rsna_baseline.inference import package as _pkg\n",
    "_pkg.TTA_OVERLAP = False\n",
    "\n",
    "import torch\n",
    "from rsna_baseline import pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import ensemble_infer\n",
    "from dualstage import kaggle_v2\n",
    "\n",
    "pipeline.init()\n",
    "write_benchmark_submission()\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "\n",
    "# v2dino first: it is the new path, so if anything is going to fail it should fail while\n",
    "# there is still budget left to have run the other four.\n",
    "v2_ids, v2_rank = kaggle_v2.predict_system(dev)\n",
    "\n",
    "WANT = ['cv5-12sl-60ep', 'v4-slotdrop015-12sl',\n",
    "        'v1b-density-18sl-band0208', 'v2-res448-12sl']\n",
    "found = {s['name']: s for s in ensemble_infer.discover_systems()}\n",
    "missing = [w for w in WANT if w not in found]\n",
    "assert not missing, f'missing systems {missing}; found {sorted(found)}'\n",
    "systems = [found[w] for w in WANT]\n",
    "\n",
    "ensemble_infer.infer(systems, dev, weights=[0.2] * 5, out_path='submission.csv',\n",
    "                     extra=[{'name': 'v2dino', 'ids': v2_ids, 'rank': v2_rank}])\n",
]


def notebook(source: list[str]) -> dict:
    return {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": source}],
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
        "competition_sources": [COMP],
        "model_sources": ["metaresearch/dinov2/PyTorch/small/1"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    args = ap.parse_args()
    u = args.user

    # ---- code dataset: add src/dualstage beside the existing rsna_baseline ----
    code_src = OUT / "code_dataset" / "src"
    dst = code_src / "dualstage"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(PROJECT / "src" / "dualstage", dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Training-only modules pull in timm/matplotlib paths the notebook does not need and
    # cannot fetch offline; inference imports none of them.
    for drop in ("cache_memmap.py", "v2train.py"):
        p = dst / drop
        if p.is_file():
            p.unlink()
    print(f"code dataset: {sorted(p.name for p in dst.glob('*.py'))}")

    zip_path = OUT / "code_dataset" / "code"
    if (OUT / "code_dataset" / "code.zip").is_file():
        (OUT / "code_dataset" / "code.zip").unlink()
    shutil.make_archive(str(zip_path), "zip", root_dir=code_src)
    print(f"code dataset: wrote {zip_path}.zip "
          f"({(OUT / 'code_dataset' / 'code.zip').stat().st_size / 1e6:.1f} MB)")

    # ---- weights dataset metadata for the v2 package ----
    (OUT / "weights_v2" / "dataset-metadata.json").write_text(json.dumps(
        {"title": "RSNA Knee v2dino weights (StudyNetV2, 5 folds)",
         "id": f"{u}/rsna-knee-v2dino-weights",
         "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    # ---- notebooks ----
    for slug, title, src, ds in [
        ("rsna-knee-v2dino", "rsna knee v2dino", V2_ONLY,
         [f"{u}/rsna-knee-v2dino-weights", f"{u}/rsna-knee-code"]),
        ("rsna-knee-ens5", "rsna knee ens5", ENS5,
         [f"{u}/rsna-knee-v2dino-weights", f"{u}/rsna-knee-ens4-weights",
          f"{u}/rsna-knee-code"]),
    ]:
        d = OUT / f"notebook_{slug.replace('rsna-knee-', '')}"
        d.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
        (d / "kernel-metadata.json").write_text(
            json.dumps(kernel_meta(u, slug, title, nb_file, ds), indent=1))
        print(f"notebook: {d / nb_file}")

    print(f"""
--- push, in this order ---

# 1. weights (440 MB, new dataset the first time)
uv run kaggle datasets create -p {OUT / 'weights_v2'} --dir-mode zip

# 2. code (now includes src/dualstage) — a new VERSION of the existing dataset
uv run kaggle datasets version -p {OUT / 'code_dataset'} -m "add src/dualstage for v2dino" --dir-mode zip

# 3. notebooks
uv run kaggle kernels push -p {OUT / 'notebook_v2dino'}
uv run kaggle kernels push -p {OUT / 'notebook_ens5'}

# 4. watch, then submit each output when COMPLETE
uv run kaggle kernels status {u}/rsna-knee-v2dino
uv run kaggle kernels status {u}/rsna-knee-ens5
""")


if __name__ == "__main__":
    main()
