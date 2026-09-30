"""Assemble the tenrec submissions: wmil ×5 k6 + babirusa consensus + per-fold tenrec heads, step3 and band variants.

Reuses the window-MIL kit's preamble, notebook and kernel-metadata builders (discovery mounts, T4 pinned, no internet,
titles slugify to ids). Needs `outputs/kaggle_submission/weights_wmil` (the wmil-mlp-cv5 package, byte-identical
checkpoints) and `weights_tenrec` (`scripts/package_tenrec_heads.py`), ideally a passing `verify_tenrec_cuda.json` and
`tenrec_timing.json` for the runtime comment.

The code dataset gains `src/lift3d/infer_tenrec.py` (with the refreshed lift3d / dualstage packages) and verbatim
copies of `scripts/lift3d_babirusa_consensus.py` and `scripts/lift3d_tenrec_stack.py` at `src/`, so the notebook
imports the 3D agent's consensus and design code itself.

Nothing here contacts Kaggle. Usage:  uv run python scripts/make_tenrec_submission_kit.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

from make_wmil_submission_kit import OUT, PREAMBLE, kernel_meta, notebook  # noqa: E402

VARIANTS = {"step3": ("tenrec3", "every 3rd DICOM slice of each kept slot-series"),
            "band": ("tenrec-band", "the production 24-slice band (unique indices) of each kept slot-series")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    args = ap.parse_args()
    u = args.user
    wman = json.loads((OUT / "weights_wmil" / "manifest.json").read_text())
    tman = json.loads((OUT / "weights_tenrec" / "manifest.json").read_text())
    ver = OUT / "verify_tenrec_cuda.json"
    if not ver.is_file() or not json.loads(ver.read_text()).get("pass"):
        print(f"WARNING: no passing {ver} - run scripts/verify_tenrec_package.py before pushing")
    timing = json.loads((OUT / "tenrec_timing.json").read_text()) if (OUT / "tenrec_timing.json").is_file() else None

    for pkg in ("lift3d", "dualstage"):
        dst = OUT / "code_dataset" / "src" / pkg
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(PROJECT / "src" / pkg, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("lift3d_babirusa_consensus.py", "lift3d_tenrec_stack.py"):
        shutil.copyfile(PROJECT / "scripts" / name, OUT / "code_dataset" / "src" / name)
    print("code dataset: refreshed src/lift3d, src/dualstage; copied lift3d_babirusa_consensus.py, lift3d_tenrec_stack.py")

    title = "RSNA Knee tenrec stacking heads"
    (OUT / "weights_tenrec" / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{u}/rsna-knee-tenrec-weights", "licenses": [{"name": "CC0-1.0"}]}, indent=1))

    for v, (tag, what) in VARIANTS.items():
        vi = tman["variants"][v]
        proj = (f"# Projected T4 runtime (1,322 studies, NOT measured): ~{timing['variants'][v]['t4_projection_h']:.1f} h "
                f"(outputs/kaggle_submission/tenrec_timing.json).\n") if timing else "# Projected T4 runtime: not measured yet.\n"
        folds = ", ".join(f"f{f} {vi['per_fold_auc'][f]:.4f}" for f in sorted(vi["per_fold_auc"]))
        src = PREAMBLE + ["from lift3d import infer_tenrec\n", "\n",
                          f"# WMIL x5 + TENREC ({v}). Per wmil member (wmil-mlp-cv5 fold k, same weights dataset as the wmil kits):\n",
                          "#   1. k6 window-MIL readout (fp32, no TTA) - the production prediction\n",
                          f"#   2. per-patch 12-label logits on {what} (the babirusa dump's forward)\n",
                          "#   3. lifted into the 32^3 knee frame -> 48 cross-plane consensus features (lift3d_babirusa_consensus)\n",
                          "#   4. fold-k tenrec head: per-label logistic (C=0.01) on [logit k6, 48 features, 6 slot flags], the head\n",
                          "#      that produced fold k's OOF (fit on folds != k)\n",
                          "# Members' head probabilities are ranked per label over ALL test studies and averaged.\n",
                          f"# Local OOF (frozen report-hash folds): {folds}; OOF(rank) {vi['oof_rank_recorded']:.4f} vs wmil k6 0.8617.\n",
                          proj, "\n",
                          f"studies, rank = infer_tenrec.predict_system(dev, variant='{v}')\n",
                          "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
        slug, ttl = f"rsna-knee-wmil-{tag}", f"rsna knee wmil {tag.replace('-', ' ')}"
        d = OUT / f"notebook_wmil-{tag}"
        d.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
        assert ttl.replace(" ", "-") == slug, f"title {ttl!r} does not slugify to {slug!r}"
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(
            u, slug, ttl, nb_file, [f"{u}/rsna-knee-wmil-weights", f"{u}/rsna-knee-tenrec-weights", f"{u}/rsna-knee-code"]),
            indent=1))
        print(f"notebook: {d / nb_file}")
    print(f"""
--- push (nothing below has been run) ---
uv run kaggle datasets create -p {OUT / 'weights_tenrec'} --dir-mode zip
uv run kaggle datasets version -p {OUT / 'code_dataset'} -m "tenrec inference (wmil + babirusa consensus heads)" --dir-mode zip
uv run kaggle kernels push -p {OUT / 'notebook_wmil-tenrec3'}
uv run kaggle kernels push -p {OUT / 'notebook_wmil-tenrec-band'}
""")


if __name__ == "__main__":
    main()
