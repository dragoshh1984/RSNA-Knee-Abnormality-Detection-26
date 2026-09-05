"""Package our trained fold checkpoints as a weights dataset the inference path can read.

`infer_from_package` discovers weights by finding a `manifest.json` whose `members` list
names files beside it, so our checkpoints only become usable once they carry the same
manifest shape the kernel's package uses. This converts `models/<run>/fold<k>/best.pt` into
that shape.

`pixel_group` is the key that decides which members can share one decode. It must be built
exactly as the kernel builds it — a JSON dump with sorted keys of (img, slices, group,
crop_mm, band, rules, slots) — or our members would decode separately from theirs even when
the pixels are identical, doubling the work for nothing.

Usage:  uv run python scripts/package_our_weights.py models/cv5-12sl-60ep [--out <dir>]
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import thread_guard  # noqa: F401

import torch

from rsna_baseline.config import SLOTS

PROJECT = Path(__file__).parent.parent


def pixel_group_key(cfg: dict) -> str:
    """The kernel's grouping key: sorted-key JSON over everything that decides the pixels."""
    return json.dumps({
        "band": [float(x) for x in cfg["band"]],
        "crop_mm": float(cfg["crop_mm"]),
        "group": int(cfg["group"]),
        "img": int(cfg["img"]),
        "rules": cfg["rules"],
        "slices": int(cfg["slices"]),
        "slots": [s[0] for s in SLOTS],
    }, sort_keys=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "weights_dataset")
    ap.add_argument("--user", default=None)
    args = ap.parse_args()

    user = args.user
    if user is None:
        try:
            user = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
        except Exception:
            user = "YOUR_KAGGLE_USERNAME"

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    members = []
    for ck_path in sorted(args.run_dir.glob("fold*/best.pt")):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        # A stable id from the weights themselves, so re-packaging the same checkpoint
        # yields the same id and a changed one cannot silently reuse it.
        h = hashlib.md5(ck_path.read_bytes()).hexdigest()[:10]
        fname = f"m_{h}.pt"
        # Ship only what inference needs; the optimiser state is not in these files anyway.
        torch.save({"model": ck["model"], "fingerprint": ck["fingerprint"]}, out / fname)
        members.append({
            "id": h, "file": fname, "fold": int(ck["fold"]), "tag": "ours",
            "config": ck["config"], "seed": int(ck["seed"]),
            "epochs_done": int(ck["epochs_done"]),
            "holdout": float(ck["holdout"]),
            "annot": ck.get("annot"),
            "fingerprint": ck["fingerprint"],
            "pixel_group": pixel_group_key(ck["config"]),
            "source_run": args.run_dir.name,
        })
        print(f"  {ck_path} -> {fname}  fold {ck['fold']}  holdout {ck['holdout']:.4f}")

    (out / "manifest.json").write_text(json.dumps({"members": members}, indent=1))
    json.dump({"title": "RSNA Knee our fold weights",
               "id": f"{user}/rsna-knee-our-weights",
               "licenses": [{"name": "CC0-1.0"}]},
              open(out / "dataset-metadata.json", "w"), indent=1)

    groups = {m["pixel_group"] for m in members}
    size_mb = sum(p.stat().st_size for p in out.glob("*.pt")) / 1e6
    print(f"\n{len(members)} members -> {out}  ({size_mb:.0f} MB, {len(groups)} pixel group)")
    print(f"mean holdout {sum(m['holdout'] for m in members)/len(members):.4f}")


if __name__ == "__main__":
    main()
