"""Assemble the kNN-memory submission: window-MIL x5 + TTA (the LB 0.942 notebook, unchanged) +
the kNN memory readout (`models/knn-memory-wmil`), rank-blended at w=1.

Reuses the shipped `rsna-knee-wmil-weights` dataset and adds `rsna-knee-knnmem` (per-fold 25 %
memories, `scripts/package_knn_memory.py`). Against submission 56129528 it isolates one variable:
the memory readout. Nothing here contacts Kaggle.

Usage:  uv run python scripts/make_knn_submission_kit.py
"""
from __future__ import annotations

import argparse, json, shutil, sys
from pathlib import Path

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402
from make_wmil_submission_kit import PREAMBLE, kernel_meta, notebook  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission"


def body(w: float, loc: dict) -> list[str]:
    return PREAMBLE + [
        "# WINDOW-MIL x5 + TTA (the LB 0.942 configuration, unchanged) + a kNN MEMORY READOUT.\n",
        "# For every member, one extra (k_eval=6, untransformed) pass returns the 256-d features of the\n",
        "# windows its head scored. Per label, the top-32 windows of each series vote with the mean label\n",
        "# of their 30 nearest TRAINING windows (cosine) in that member's own fold memory (seeded 25 % of\n",
        "# the fold's training windows); mean over the 32 windows, mean over series; 5 members averaged.\n",
        f"#     final = (rank_wmil_tta + {w} * rank_knn) / (1 + {w})\n",
        f"# Local, 5 folds, all 4407 studies: blend OOF {loc['oof_blend_wmil_tta_frac']:.4f} vs "
        f"{loc['wmil_tta_oof']:.4f} for wmil+TTA; kNN alone {loc['oof_standalone_frac']:.4f} vs the head's 0.8617.\n",
        "# Residual corr with the head 0.94: a READOUT change of the same features (the top-k->max class),\n",
        "# not a decorrelated member. Duplicate-leak check passed; k-insensitive. Isolates one variable\n",
        "# vs submission 56129528.\n",
        "\n",
        "studies, rank, acc = kaggle_v2.predict_system(dev, system='wmil', tta=True, knn=True)\n",
        f"final = kaggle_v2.blend_with_probes(rank, acc, {{'knn': {w}}})\n",
        "kaggle_v2.write_submission_from_rank(studies, final, 'submission.csv')\n",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--user", default="dragoshh1984"); u = ap.parse_args().user
    kman = json.loads((OUT / "weights_knnmem" / "manifest.json").read_text())
    dst = OUT / "code_dataset" / "src" / "dualstage"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(PROJECT / "src" / "dualstage", dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"code dataset: refreshed {dst}")
    ds = [f"{u}/rsna-knee-wmil-weights", f"{u}/rsna-knee-knnmem", f"{u}/rsna-knee-code"]
    slug, title = "rsna-knee-wmil-tta-knn", "rsna knee wmil tta knn"
    assert title.replace(" ", "-") == slug, "a kernel's slug comes from its title"
    d = OUT / "notebook_wmil-tta-knn"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.ipynb").write_text(json.dumps(notebook(body(float(kman["blend_w"]), kman["local"])), indent=1))
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(u, slug, title, f"{slug}.ipynb", ds), indent=1))
    print(f"notebook: {d / slug}.ipynb  (w={kman['blend_w']})")


if __name__ == "__main__":
    main()
