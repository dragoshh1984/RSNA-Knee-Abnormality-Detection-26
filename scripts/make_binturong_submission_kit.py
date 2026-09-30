"""Assemble the binturong submissions: fusion window-MIL alone, and with the measured TTA policy.

Reuses the window-MIL kit's notebook preamble, notebook/kernel-metadata builders and conventions
(discovery-based mounts, T4 pinned, title slugifying to the kernel id) — only the description and the
system differ. The weights dataset must already exist (`scripts/package_fusion_weights.py`), and should
have passed `scripts/verify_fusion_package.py`.

Nothing here contacts Kaggle: it refreshes the local code dataset copy, writes the notebooks and prints
the commands. The user uploads and submits.

Usage:  uv run python scripts/make_binturong_submission_kit.py [--user <kaggle-username>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

from make_wmil_submission_kit import OUT, PREAMBLE, kernel_meta, notebook  # noqa: E402

SYSTEM = "binturong"

DESC = [
    "# BINTURONG — window-MIL over TWO encoders fused per window.\n",
    "#   DINOv2-B (timm lvd142m) + TIPSv2-B/14 (google/tipsv2-b14, vision tower, Apache-2.0),\n",
    "#   last 6 of 12 blocks of BOTH fine-tuned @ lr 8e-6. Per-stream LayerNorm + projection,\n",
    "#   learned per-window gate g = sigmoid(MLP([h_dino; h_tips; slot])), fused = g*h_dino + (1-g)*h_tips,\n",
    "#   then the wmil readout: top-32 window probabilities per series -> max over series.\n",
    "#   Training-only per-branch loss (0.5) + branch dropout (0.2) are inert at inference.\n",
    "#\n",
    "# Local, frozen report-hash folds, one seed per fold (vs wmil-mlp-cv5 on the same fold):\n",
    "#   fold 0: 0.8680 vs 0.8649 (+0.0031, hard cohort +0.0123)\n",
    "#   fold 2: 0.8809 vs 0.8747 (+0.0062)  -- see the manifest for the shipped folds' holdouts\n",
    "# TIPSv2 tower is loaded from the snapshot vendored in the weights dataset (no internet).\n",
    "# Two encoders => ~2x the per-study model cost of wmil; the TIME GUARD in kaggle_v2 sheds\n",
    "# lowest-holdout members if the first chunk projects past TIME_BUDGET.\n",
    "\n",
]

NO_TTA = PREAMBLE + DESC + [
    "# THIS NOTEBOOK: no TTA. k_eval=6 deterministic triplet centres, fp32 - the eval path the fold\n",
    "# holdouts were measured under.\n",
    "\n",
    "studies, rank = kaggle_v2.predict_system(dev, system='binturong')\n",
    "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n",
]

WITH_TTA = PREAMBLE + DESC + [
    "# THIS NOTEBOOK: the TTA policy measured on wmil - (k_eval=10, none) + (k_eval=6, 5% shift),\n",
    "# probabilities averaged. NOT re-measured on binturong locally; ~2.7x the model cost of no-TTA.\n",
    "\n",
    "studies, rank = kaggle_v2.predict_system(dev, system='binturong', tta=True)\n",
    "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    ap.add_argument("--title", default="RSNA Knee binturong weights (DINOv2+TIPSv2)")
    args = ap.parse_args()
    u, SYS = args.user, SYSTEM
    if not 6 <= len(args.title) <= 50:
        raise SystemExit(f"dataset title must be 6-50 chars (Kaggle exits 0 on rejection): {args.title!r}")
    wdir = OUT / f"weights_{SYS}"
    man_path = wdir / "manifest.json"
    if not man_path.is_file():
        raise SystemExit(f"{man_path} missing — run scripts/package_fusion_weights.py first")
    man = json.loads(man_path.read_text())
    if not (OUT / f"verify_{SYS}.json").is_file() or not json.loads((OUT / f"verify_{SYS}.json").read_text())["pass"]:
        print(f"WARNING: no passing {OUT / f'verify_{SYS}.json'} — run scripts/verify_fusion_package.py before pushing")

    # ---- code dataset: refresh src/dualstage (infer_v2 gained fusion + TIPSv2 support, tips_encoder.py is new)
    dst = OUT / "code_dataset" / "src" / "dualstage"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(PROJECT / "src" / "dualstage", dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if not (dst / "tips_encoder.py").is_file():
        raise SystemExit("code dataset copy lacks tips_encoder.py")
    print(f"code dataset: refreshed {dst}")

    (wdir / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.title, "id": f"{u}/rsna-knee-{SYS}-weights", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    ds = [f"{u}/rsna-knee-{SYS}-weights", f"{u}/rsna-knee-code"]
    for slug, title, src in ((f"rsna-knee-{SYS}", f"rsna knee {SYS}", NO_TTA),
                             (f"rsna-knee-{SYS}-tta", f"rsna knee {SYS} tta", WITH_TTA)):
        d = OUT / f"notebook_{slug.replace('rsna-knee-', '')}"
        d.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
        assert title.replace(" ", "-") == slug, f"title {title!r} does not slugify to {slug!r}"
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(u, slug, title, nb_file, ds), indent=1))
        print(f"notebook: {d / nb_file}")

    # Any local build/verify imports image_encoder.py from the package and leaves bytecode behind.
    for pc in wdir.rglob("__pycache__"):
        shutil.rmtree(pc)
    gb = sum(p.stat().st_size for p in wdir.rglob("*") if p.is_file()) / 1e9
    folds = sorted(m["fold"] for m in man["members"])
    print(f"""
--- push, in this order (nothing below has been run) ---
# weights dataset: {gb:.2f} GB, folds {folds}

# 1. weights (new dataset; for a re-package with more folds use `datasets version` instead)
uv run kaggle datasets create -p {wdir} --dir-mode zip
#    re-package later:  uv run kaggle datasets version -p {wdir} -m "binturong: folds ..." --dir-mode zip

# 2. code - a new VERSION of the existing dataset (infer_v2 fusion support + tips_encoder.py)
uv run kaggle datasets version -p {OUT / 'code_dataset'} -m "infer_v2: fusion members + vendored TIPSv2" --dir-mode zip

# 3. notebooks
uv run kaggle kernels push -p {OUT / f'notebook_{SYS}'}
uv run kaggle kernels push -p {OUT / f'notebook_{SYS}-tta'}

# 4. watch, then submit (user's call)
uv run kaggle kernels status {u}/rsna-knee-{SYS}
uv run kaggle kernels status {u}/rsna-knee-{SYS}-tta
""")


if __name__ == "__main__":
    main()
