"""Assemble the two frozen-probe blend submissions: wmil+TTA+Raptor and wmil+TTA+V-JEPA.

Both reuse the shipped `rsna-knee-wmil-weights` dataset (same five checkpoints as LB 0.942) and
add ONE frozen encoder + its probes from `rsna-knee-frozen-weights`. Against the 0.942 run each
therefore isolates exactly one variable: the blended-in probe. That is the point -- a blend
gain of +0.005 OOF has delivered <=0 on this LB three times when the members were trained
models; this measures whether a FROZEN, decorrelated member behaves differently.

Nothing here contacts Kaggle. Usage:  uv run python scripts/make_frozen_blend_kit.py
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
OUT = PROJECT / "outputs" / "kaggle_submission"

PREAMBLE = [
    "import sys\n", "from pathlib import Path\n",
    "_hit = next(Path('/kaggle/input').rglob('rsna_baseline/__init__.py'), None)\n",
    "if _hit is None:\n", "    raise FileNotFoundError('rsna_baseline not found under /kaggle/input')\n",
    "sys.path.insert(0, str(_hit.parent.parent))\n", "print('package path:', _hit.parent.parent)\n", "\n",
    "from rsna_baseline import config, pipeline\n",
    "from rsna_baseline.inference import write_benchmark_submission\n",
    "import torch, transformers, timm\n",
    "print('transformers', transformers.__version__, '| timm', timm.__version__)   # VJEPA2 needs >= 4.53\n",
    "config.TIME_BUDGET = 8.0 * 3600\n", "pipeline.init()\n",
    "write_benchmark_submission()   # a valid 0.5 file exists from the first second\n",
    "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "from dualstage import kaggle_v2\n", "\n",
]

def body(tag: str, w: float, oof: float, desc: str) -> list[str]:
    return PREAMBLE + [
        f"# WINDOW-MIL x5 + TTA (the LB 0.942 configuration, unchanged) rank-blended with a FROZEN\n",
        f"# {desc} linear probe (5 fold probes averaged) at fixed weight {w}:\n",
        f"#     final = (rank_wmil + {w} * rank_probe) / (1 + {w})\n",
        f"# Local: OOF(rank) {oof:.4f} vs 0.8677 for wmil+TTA alone. Gate #0 PASS (residual R2 +0.03 vs\n",
        f"# <=0 shuffled). The gain sits on the TYPICAL cohort, not the hard one, and diversity blends have\n",
        f"# gone 0-for-3 on this LB -- this submission MEASURES whether a frozen member transfers.\n",
        "\n",
        f"studies, rank, acc = kaggle_v2.predict_system(dev, system='wmil', tta=True, probes=['{tag}'])\n",
        f"final = kaggle_v2.blend_with_probes(rank, acc, {{'{tag}': {w}}})\n",
        "kaggle_v2.write_submission_from_rank(studies, final, 'submission.csv')\n",
    ]

def notebook(src):
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

def kernel_meta(user, slug, title, nb_file, datasets):
    return {"id": f"{user}/{slug}", "title": title, "code_file": nb_file, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets,
            "competition_sources": ["rsna-knee-abnormality-detection"],
            "model_sources": ["metaresearch/dinov2/PyTorch/small/1"]}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--user", default="dragoshh1984"); a = ap.parse_args(); u = a.user
    man = json.loads((OUT / "weights_frozen" / "manifest.json").read_text())
    ws = {e["tag"]: e["blend_w"] for e in man["probes"]}
    oofs = {t: json.load(open(PROJECT / "models" / f"blend-wmiltta-{n}" / "scores.json"))["oof_pooled_rank"]
            for t, n in (("raptor", "raptor"), ("vjepa", "vjepa2"))}
    dst = OUT / "code_dataset" / "src" / "dualstage"
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(PROJECT / "src" / "dualstage", dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"code dataset: refreshed {dst}")
    ds = [f"{u}/rsna-knee-wmil-weights", f"{u}/rsna-knee-frozen-weights", f"{u}/rsna-knee-code"]
    for tag, desc in (("raptor", "DINOv2-L (all 24 slices, Raptor-style)"), ("vjepa", "V-JEPA 2 ViT-L (16 slices as a clip)")):
        slug, title = f"rsna-knee-wmil-tta-{tag}", f"rsna knee wmil tta {tag}"
        assert title.replace(" ", "-") == slug
        d = OUT / f"notebook_wmil-tta-{tag}"; d.mkdir(parents=True, exist_ok=True)
        (d / f"{slug}.ipynb").write_text(json.dumps(notebook(body(tag, ws[tag], oofs[tag], desc)), indent=1))
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(u, slug, title, f"{slug}.ipynb", ds), indent=1))
        print(f"notebook: {d / slug}.ipynb  (w={ws[tag]}, local OOF {oofs[tag]:.4f})")
    print(f"""
--- push order (nothing run) ---
uv run kaggle datasets create -p {OUT / 'weights_frozen'} --dir-mode zip
uv run kaggle datasets version -p {OUT / 'code_dataset'} -m "frozen_probe + kaggle_v2 probes hook" --dir-mode zip
uv run kaggle kernels push -p {OUT / 'notebook_wmil-tta-raptor'}
uv run kaggle kernels push -p {OUT / 'notebook_wmil-tta-vjepa'}""")

if __name__ == "__main__":
    main()
