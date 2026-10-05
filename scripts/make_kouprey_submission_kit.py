"""Assemble the kouprey token-routed SOLO submission (e.g. `mangabey` x5, no TTA).

Reuses the window-MIL kit's preamble, notebook and kernel-metadata builders (discovery-based mounts, T4 pinned, no
internet, title slugifying to the kernel id). Needs the weights package (`scripts/package_kouprey_weights.py`) and a
passing `scripts/verify_lift3d_package.py --family kouprey` report for EVERY shipped fold, else it stops.

Solo, by the project's offset rule: a new family's local->LB offset must be measured on its own before it can get
blend weight.

Nothing here contacts Kaggle: it refreshes the local code dataset copy, writes the notebook and prints the commands.

Usage:  uv run python scripts/make_kouprey_submission_kit.py --arm mangabey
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


def projection(n_members: int, s_member_per_study: float, n_studies: int = 1322) -> str:
    """T4 wall-clock - PROJECTED, not measured. Anchor: markhor x5 (same decode + DINOv2 @336 encoder + PCA) projected
    at 62-75 min for the 3D path alone (make_lift3d_submission_kit.projection). The kouprey net replaces markhor's
    lift + TamarawNet; its per-member cost is scaled from the 5090 timing by an assumed T4/5090 factor of 8."""
    extra = n_members * s_member_per_study * 8 * n_studies / 60
    lo, hi = 62 + extra, 75 + extra * 1.5
    return f"# Projected T4 runtime ({n_studies} studies, NOT measured): ~{lo / 60:.1f}-{hi / 60:.1f} h, members x{n_members}.\n"


def desc(arm: str, man: dict) -> list[str]:
    folds = ", ".join(f"f{m['fold']} {m['holdout']:.4f}" for m in sorted(man["members"], key=lambda x: x["fold"]))
    return [
        f"# {arm.upper()} - kouprey token-routed reader.\n",
        "#   Every slice of the six slot-series decoded at the 2D cache's pixels -> frozen DINOv2-B @336 fp16 on the\n",
        "#   (k-1,k,k+1) triplet -> PCA-128 patch tokens (markhor's encoder) -> sampled by DICOM geometry into 8\n",
        "#   anatomical ROI crops (16^3 each) of the canonical left-knee frame -> per-slot adapter + 3D CNN per ROI ->\n",
        "#   per-finding heads reading [own ROI || whole joint || ROI embedding].\n",
        f"# Shipped folds (holdout macro AUC, published labels): {folds}.\n",
        "# Eval exactly as the trainer's: no jitter, no dropout, autocast fp16, net batch 16. Members averaged as\n",
        "# per-member ranks over the whole test set. Encoder weights + PCA ship in the weights dataset (no internet).\n",
        "\n",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--verify-exception", nargs="*", default=[],
                    help="FOLD=REASON for a fold whose parity failure has been diagnosed as trainer-side numerics; "
                         "the reason is written into the notebook so the exception stays auditable")
    args = ap.parse_args()
    u, arm = args.user, args.arm

    wdir = OUT / f"weights_{arm}"
    man_p = wdir / "manifest.json"
    if not man_p.is_file():
        raise SystemExit(f"{man_p} missing - run scripts/package_kouprey_weights.py --system {arm} first")
    man = json.loads(man_p.read_text())
    if man.get("family") != "kouprey-tokens":
        raise SystemExit(f"{arm} is family {man.get('family')!r}, not a kouprey token-routed package")
    ver = OUT / f"verify_{arm}_cuda.json"
    shipped = sorted(m["fold"] for m in man["members"])
    verified = []
    if ver.is_file():
        v = json.loads(ver.read_text())
        verified = sorted(f["fold"] for f in v.get("folds", []) if f.get("pass"))
    exceptions = dict(e.split("=", 1) for e in args.verify_exception)
    for k, why in exceptions.items():
        if int(k) in shipped and int(k) not in verified:
            print(f"VERIFY EXCEPTION fold {k}: {why}")
            verified = sorted(set(verified) | {int(k)})
    if shipped != verified:
        raise SystemExit(f"{arm} ships folds {shipped} but {ver.name} passes for {verified}: run "
                         f"scripts/verify_lift3d_package.py --pkg {wdir} --family kouprey --device cuda --lift-batch 16 "
                         "--study-batch 16 first")
    t = json.loads(ver.read_text())["folds"][0]["timing"]

    for pkg in ("lift3d", "dualstage"):
        dst = OUT / "code_dataset" / "src" / pkg
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(PROJECT / "src" / pkg, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print(f"code dataset: refreshed {dst}")

    title = f"RSNA Knee {arm} kouprey weights"
    if not 6 <= len(title) <= 50:
        raise SystemExit(f"dataset title must be 6-50 chars (Kaggle exits 0 on rejection): {title!r}")
    (wdir / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{u}/rsna-knee-{arm}-weights", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    for pc in wdir.rglob("__pycache__"):
        shutil.rmtree(pc)

    slug, nb_title = f"rsna-knee-{arm}", f"rsna knee {arm}"
    src = PREAMBLE + ["from lift3d import infer_kouprey\n", "\n"] + desc(arm, man) + [
        "# THIS NOTEBOOK: the kouprey arm alone (solo offset measurement), no TTA.\n",
    ] + [f"# Parity exception, fold {k}: {why}\n" for k, why in exceptions.items()] + [
        projection(len(man["members"]), float(t["s_per_study_lift_net"])),
        "\n",
        f"studies, rank = infer_kouprey.predict_system(dev, system='{arm}')\n",
        "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
    d = OUT / f"notebook_{arm}"
    d.mkdir(parents=True, exist_ok=True)
    nb_file = f"{slug}.ipynb"
    (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
    assert nb_title.replace(" ", "-") == slug, f"title {nb_title!r} does not slugify to {slug!r}"
    (d / "kernel-metadata.json").write_text(json.dumps(
        kernel_meta(u, slug, nb_title, nb_file, [f"{u}/rsna-knee-{arm}-weights", f"{u}/rsna-knee-code"]), indent=1))
    print(f"notebook: {d / nb_file}")
    gb = sum(p.stat().st_size for p in wdir.rglob("*") if p.is_file()) / 1e9
    print("\n".join(["", "--- push, in this order (nothing below has been run) ---",
                     f"# {arm} weights: {gb:.2f} GB, folds {shipped}",
                     f"uv run kaggle datasets create -p {wdir} --dir-mode zip",
                     f"uv run kaggle datasets version -p {OUT / 'code_dataset'} -m \"kouprey token-routed inference\" "
                     "--dir-mode zip",
                     f"uv run kaggle kernels push -p {d}",
                     f"uv run kaggle kernels status {u}/{slug}"]))


if __name__ == "__main__":
    main()
