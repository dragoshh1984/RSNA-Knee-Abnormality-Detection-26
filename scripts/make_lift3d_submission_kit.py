"""Assemble the 3D-lift submissions: each arm standalone (markhor, kagu; no TTA) and binturong + the better 3D arm.

Reuses the window-MIL kit's preamble, notebook and kernel-metadata builders (discovery-based mounts, T4 pinned, no
internet, title slugifying to the kernel id). The weights datasets must exist (`scripts/package_lift3d_weights.py`)
and should have passed `scripts/verify_lift3d_package.py`.

Blend arithmetic (`lift3d.infer3d.blend_ranks`): (1 - W3D) x binturong member-rank mean + W3D x 3D member-rank mean;
a study without a 3D prediction keeps its binturong rank. W3D defaults to 0.5 until the OOF sweep reports. The blend
decodes every slice ONCE: binturong's 2D cache is cut from the 3D branch's full decode
(`kaggle_v2.predict_systems(cache_builder=...)`, bit-identical to `build_cache`, checked by the verifier and the
smoke). No TTA notebook for the blend: binturong x5 + TTA alone is projected at ~7.5 h.

No 3D TTA is shipped: none has been defined or verified.

Nothing here contacts Kaggle: it refreshes the local code dataset copy, writes the notebooks and prints the commands.

Usage:  uv run python scripts/make_lift3d_submission_kit.py [--arms markhor kagu] [--blend-arm kagu] [--w3d 0.5]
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

ARM_DESC = {
    "markhor": "tamaraw recipe at OneCycle max_lr 3e-3: 8^3 voxel readout (18 mm), masked top-16 of 512 per label",
    "kagu": "markhor with ONLY the 16^3 readout (9 mm, stage2 + upsampled stage3), masked top-128 of 4,096 per label",
}


def projection(kind: str, tta: bool, n_members_3d: int, base_2d_hours: float = 3.1) -> str:
    """T4 wall-clock for 1,322 test studies - PROJECTED (NEXT_STEPS_3d_lift.md § Submission kit), not measured on Kaggle.

    Anchors: Kaggle 2D decode ~1,758 s; wmil T4 fp32 ~19.9 ms/image; binturong x5 no-TTA ~3.1 h; wmil x5 no-TTA ~1.8 h
    (TTA/no-TTA model cost 2.75 -> wmil x5 + TTA ~4.1 h). Local ratios: 3D/2D decode work 1.20 (shared decode adds
    ~6 min over the 2D decode), DINOv2 fp16/fp32 x2-3.36 (20-33 min), coordinates ~1.5 min, lift + nets ~4 min, 3D TTA
    +2 views ~ +10 min. `base_2d_hours` = the 2D system's own projected run, decode included.
    """
    if kind == "3d":
        lo, hi = 62, 75                                            # minutes: 3D alone
    else:
        lo, hi = base_2d_hours * 60 + 6 + 26, base_2d_hours * 60 + 6 + 38     # 2D system + 3D over the shared decode
    if tta:
        lo, hi = lo + 10, hi + 10
    return f"# Projected T4 runtime (1,322 studies, NOT measured): ~{lo / 60:.1f}-{hi / 60:.1f} h, 3D members x{n_members_3d}.\n"


def desc(arm: str, man: dict) -> list[str]:
    folds = ", ".join(f"f{m['fold']} {m['holdout']:.4f}" for m in sorted(man["members"], key=lambda x: x["fold"]))
    return [
        f"# {arm.upper()} - 3D lift of frozen DINOv2-B tokens.\n",
        "#   Every slice of the six slot-series decoded at the 2D cache's pixels (130 mm crop, 336 px, percentile\n",
        "#   window of read_slot's band) -> frozen DINOv2-B @336 fp16 on the (k-1,k,k+1) triplet -> PCA-128 patch\n",
        "#   tokens -> placed into a 32^3 x 4.5 mm canonical knee grid from the DICOM headers (right knees mirrored;\n",
        "#   mixed-position slots dropped) -> 3D CNN -> masked top-k voxel probabilities per label.\n",
        f"#   {ARM_DESC.get(arm, man.get('family', ''))}.\n",
        f"# Shipped folds (holdout macro AUC, published labels): {folds}.\n",
        "# Eval exactly as the trainer's: no grid jitter, no dropout, autocast fp16. Members averaged as per-member\n",
        "# ranks over the whole test set. Encoder weights + PCA ship in the weights dataset (no internet).\n",
        "\n",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="dragoshh1984")
    ap.add_argument("--arms", nargs="+", default=["markhor", "kagu"])
    ap.add_argument("--blend-2d", default="binturong")
    ap.add_argument("--blend-arm", default=None, help="3D arm in the blend (default: highest shipped-fold cv_mean)")
    ap.add_argument("--w3d", type=float, default=0.5)
    ap.add_argument("--w3d-note", default="a placeholder until the OOF blend sweep reports",
                    help="provenance of W3D, written into the blend notebooks")
    ap.add_argument("--blend-2d-tta", action="store_true",
                    help="run the 2D system WITH kaggle_v2's measured TTA policy in the blend (slug <2d>-tta-<arm>)")
    ap.add_argument("--blend-2d-hours", type=float, default=3.1,
                    help="projected T4 hours of the 2D system alone, decode included (binturong x5 no-TTA 3.1, wmil x5 + TTA 4.1)")
    ap.add_argument("--only-blend", action="store_true",
                    help="write only the no-3D-TTA blend notebook (leave the arm notebooks untouched)")
    ap.add_argument("--tta", default=None, choices=["diag2", "diag3"],
                    help="ALSO write <arm>-tta notebooks and a binturong(no-TTA) + 3D-TTA blend; only after "
                         "scripts/lift3d_tta_eval.py decided to ship this TTA")
    args = ap.parse_args()
    u = args.user

    mans = {}
    for arm in args.arms:
        p = OUT / f"weights_{arm}" / "manifest.json"
        if not p.is_file():
            raise SystemExit(f"{p} missing - run scripts/package_lift3d_weights.py --system {arm} first")
        mans[arm] = json.loads(p.read_text())
        ver = [OUT / f"verify_{arm}_{d}.json" for d in ("cuda", "cpu")]
        vs = [json.loads(v.read_text()) for v in ver if v.is_file()]
        shipped = sorted(m["fold"] for m in mans[arm]["members"])
        verified = sorted({f["fold"] for v in vs if v.get("pass") for f in v["folds"]})
        if shipped != verified:
            print(f"WARNING: {arm} ships folds {shipped} but verify_{arm}_*.json passes for {verified} - run "
                  f"scripts/verify_lift3d_package.py before pushing")
    blend_arm = args.blend_arm or max(mans, key=lambda a: mans[a]["cv_mean"])
    if blend_arm not in mans:
        raise SystemExit(f"--blend-arm {blend_arm} is not among the packaged arms {sorted(mans)}")
    b2d = OUT / f"weights_{args.blend_2d}" / "manifest.json"
    if not b2d.is_file():
        raise SystemExit(f"{b2d} missing - the blend needs the {args.blend_2d} weights package")

    # ---- code dataset: src/lift3d (new) + src/dualstage (kaggle_v2 gained cache_builder) ----
    for pkg in ("lift3d", "dualstage"):
        dst = OUT / "code_dataset" / "src" / pkg
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(PROJECT / "src" / pkg, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print(f"code dataset: refreshed {dst}")
    rb_src, rb_dst = PROJECT / "src" / "rsna_baseline", OUT / "code_dataset" / "src" / "rsna_baseline"
    stale = [p.relative_to(rb_src) for p in rb_src.rglob("*.py")
             if not (rb_dst / p.relative_to(rb_src)).is_file()
             or (rb_dst / p.relative_to(rb_src)).read_bytes() != p.read_bytes()]
    if stale:
        print(f"WARNING: code_dataset rsna_baseline differs from src on {[str(s) for s in stale]} (not refreshed)")

    for arm, man in mans.items():
        wdir = OUT / f"weights_{arm}"
        title = f"RSNA Knee {arm} 3D-lift weights"
        if not 6 <= len(title) <= 50:
            raise SystemExit(f"dataset title must be 6-50 chars (Kaggle exits 0 on rejection): {title!r}")
        (wdir / "dataset-metadata.json").write_text(json.dumps(
            {"title": title, "id": f"{u}/rsna-knee-{arm}-weights", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
        for pc in wdir.rglob("__pycache__"):
            shutil.rmtree(pc)

    nbs = []
    for arm, man in ({} if args.only_blend else mans).items():
        src = PREAMBLE + ["from lift3d import infer3d\n", "\n"] + desc(arm, man) + [
            "# THIS NOTEBOOK: the 3D arm alone, no TTA.\n",
            projection("3d", False, len(man["members"])),
            "\n",
            f"studies, rank = infer3d.predict_system(dev, system='{arm}')\n",
            "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
        nbs.append((f"rsna-knee-{arm}", f"rsna knee {arm}", src,
                    [f"{u}/rsna-knee-{arm}-weights", f"{u}/rsna-knee-code"]))
    tta2d = args.blend_2d_tta
    n2d = len(json.loads(b2d.read_text())["members"])
    src = PREAMBLE + ["from lift3d import infer3d\n", "\n"] + desc(blend_arm, mans[blend_arm]) + [
        f"# THIS NOTEBOOK: {args.blend_2d} x{n2d} "
        + ("WITH kaggle_v2's measured TTA policy (k_eval=10 none + k_eval=6 5% shift, probabilities averaged)"
           if tta2d else "(no TTA)") + f" + {blend_arm} (no 3D TTA), per-member rank average:\n",
        f"#   (1 - W3D) x mean of {args.blend_2d} member ranks + W3D x mean of {blend_arm} member ranks; every member\n",
        "#   pct-ranked per label over ALL test studies (rank_scope='all'), as the OOF blend sweep ranks per fold.\n",
        "#   One decode serves both branches (the 2D cache is cut from the 3D decode, byte-identical to build_cache).\n",
    ] + ([f"#   NOTE: the {args.blend_2d}-only TTA submission ranked members within 384-study chunks; this one ranks\n",
          "#   globally (outputs/chunk_ranking_audit.json: about +0.001 AUC expected from that alone).\n"] if tta2d else []) + [
        f"# W3D = {args.w3d}: {args.w3d_note}.\n",
        projection("blend", False, len(mans[blend_arm]["members"]), args.blend_2d_hours),
        "\n",
        f"W3D = {args.w3d}\n",
        f"studies, rank = infer3d.predict_blend(dev, system2d='{args.blend_2d}', system3d='{blend_arm}', w3d=W3D"
        + (", tta=True" if tta2d else "") + ")\n",
        "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
    tag2d = f"{args.blend_2d}-tta" if tta2d else args.blend_2d
    nbs.append((f"rsna-knee-{tag2d}-{blend_arm}", f"rsna knee {tag2d.replace('-', ' ')} {blend_arm}", src,
                [f"{u}/rsna-knee-{args.blend_2d}-weights", f"{u}/rsna-knee-{blend_arm}-weights", f"{u}/rsna-knee-code"]))

    if args.tta:
        dec_p = PROJECT / "outputs" / "lift3d" / "tta_eval.json"
        dec = json.loads(dec_p.read_text()).get("decision", {}) if dec_p.is_file() else {}
        if args.tta != "diag3" or not dec.get("ship_diag3"):
            raise SystemExit(f"--tta {args.tta}: {dec_p} does not record a ship decision for it ({dec})")
        tta_note = [
            f"# TTA ({args.tta}): the voxel grid is shifted by fixed half-voxel (2.25 mm) offsets along the canonical\n",
            "# (U, V, W) diagonal - identity, +h, -h - over the SAME tokens; probabilities averaged. No extra decode or\n",
            "# encoder pass. Chosen by outputs/lift3d/tta_eval.json (cached tokens, full val folds).\n",
            "\n"]
        for arm, man in ({} if args.only_blend else mans).items():
            src = PREAMBLE + ["from lift3d import infer3d\n", "\n"] + desc(arm, man) + tta_note + [
                projection("3d", True, len(man["members"])), "\n",
                f"studies, rank = infer3d.predict_system(dev, system='{arm}', tta='{args.tta}')\n",
                "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
            nbs.append((f"rsna-knee-{arm}-tta", f"rsna knee {arm} tta", src,
                        [f"{u}/rsna-knee-{arm}-weights", f"{u}/rsna-knee-code"]))
        src = PREAMBLE + ["from lift3d import infer3d\n", "\n"] + desc(blend_arm, mans[blend_arm]) + tta_note + [
            f"# THIS NOTEBOOK: {args.blend_2d} WITHOUT TTA + {blend_arm} WITH TTA, per-member rank average (as the no-TTA\n",
            "# blend: every member pct-ranked per label over all test studies, averaged per system, then weighted).\n",
            f"# W3D = {args.w3d}: {args.w3d_note}.\n",
            projection("blend", True, len(mans[blend_arm]["members"])),
            "\n",
            f"W3D = {args.w3d}\n",
            f"studies, rank = infer3d.predict_blend(dev, system2d='{args.blend_2d}', system3d='{blend_arm}', w3d=W3D, "
            f"lift_kw={{'tta': '{args.tta}'}})\n",
            "kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')\n"]
        nbs.append((f"rsna-knee-{args.blend_2d}-{blend_arm}-tta", f"rsna knee {args.blend_2d} {blend_arm} tta", src,
                    [f"{u}/rsna-knee-{args.blend_2d}-weights", f"{u}/rsna-knee-{blend_arm}-weights",
                     f"{u}/rsna-knee-code"]))

    for slug, title, src, ds in nbs:
        d = OUT / f"notebook_{slug.replace('rsna-knee-', '')}"
        d.mkdir(parents=True, exist_ok=True)
        nb_file = f"{slug}.ipynb"
        (d / nb_file).write_text(json.dumps(notebook(src), indent=1))
        assert title.replace(" ", "-") == slug, f"title {title!r} does not slugify to {slug!r}"
        (d / "kernel-metadata.json").write_text(json.dumps(kernel_meta(u, slug, title, nb_file, ds), indent=1))
        print(f"notebook: {d / nb_file}")

    lines = ["", "--- push, in this order (nothing below has been run) ---"]
    for arm, man in mans.items():
        wdir = OUT / f"weights_{arm}"
        gb = sum(p.stat().st_size for p in wdir.rglob("*") if p.is_file()) / 1e9
        lines += [f"# {arm} weights: {gb:.2f} GB, folds {sorted(m['fold'] for m in man['members'])}",
                  f"uv run kaggle datasets create -p {wdir} --dir-mode zip",
                  f"#   re-package later: uv run kaggle datasets version -p {wdir} -m \"{arm}: 5 folds\" --dir-mode zip"]
    lines += ["# code - a new VERSION of the existing dataset (src/lift3d added, kaggle_v2 cache_builder)",
              f"uv run kaggle datasets version -p {OUT / 'code_dataset'} -m \"lift3d inference + shared decode hook\" "
              "--dir-mode zip", "# notebooks"]
    for slug, _, _, _ in nbs:
        lines.append(f"uv run kaggle kernels push -p {OUT / ('notebook_' + slug.replace('rsna-knee-', ''))}")
    for slug, _, _, _ in nbs:
        lines.append(f"uv run kaggle kernels status {u}/{slug}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
