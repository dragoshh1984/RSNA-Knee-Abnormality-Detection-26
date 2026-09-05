"""Package several trained runs as ONE Kaggle weights dataset, one subdirectory per system.

`ensemble_infer.infer` takes a list of systems, each a directory holding its own
`manifest.json`, and weights them explicitly. `package_our_weights.py` writes a single flat
package, which cannot express "four systems, equal weight" — a flat 20-member package would
rank-average all members together and give a system with more folds more say.

Layout produced:

    <out>/
      dataset-metadata.json
      <system>/manifest.json + m_<hash>.pt   (one directory per run)

`pixel_group` is copied from each checkpoint's own config, so the three distinct decodes in
this ensemble (336px/12sl, 336px/18sl, 448px/12sl) are discovered rather than assumed, and
members that genuinely share pixels still share one decode.

Usage:
  uv run python scripts/package_ensemble.py \
      cv5-12sl-60ep v4-slotdrop015-12sl v1b-density-18sl-band0208 v2-res448-12sl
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


def package_one(run_dir: Path, out: Path, tag: str) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    members = []
    for ck_path in sorted(run_dir.glob("fold*/best.pt")):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        h = hashlib.md5(ck_path.read_bytes()).hexdigest()[:10]
        fname = f"m_{h}.pt"
        torch.save({"model": ck["model"], "fingerprint": ck["fingerprint"]}, out / fname)
        members.append({
            "id": h, "file": fname, "fold": int(ck["fold"]), "tag": tag,
            "config": ck["config"], "seed": int(ck["seed"]),
            "epochs_done": int(ck["epochs_done"]), "holdout": float(ck["holdout"]),
            "annot": ck.get("annot"), "fingerprint": ck["fingerprint"],
            "pixel_group": pixel_group_key(ck["config"]),
            "source_run": run_dir.name,
        })
    if not members:
        raise SystemExit(f"{run_dir} holds no fold*/best.pt")
    (out / "manifest.json").write_text(json.dumps({"members": members}, indent=1))
    mean_h = sum(m["holdout"] for m in members) / len(members)
    size_mb = sum(p.stat().st_size for p in out.glob("*.pt")) / 1e6
    cfg = members[0]["config"]
    print(f"  {tag:26s} {len(members)} members  {size_mb:6.0f} MB  "
          f"{cfg['img']}px/{cfg['slices']}sl  mean holdout {mean_h:.4f}")
    return members


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directory names under models/")
    ap.add_argument("--out", type=Path,
                    default=PROJECT / "outputs" / "kaggle_submission" / "ensemble_weights")
    ap.add_argument("--slug", default="rsna-knee-ens4-weights")
    args = ap.parse_args()

    try:
        user = json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
    except Exception:
        user = "YOUR_KAGGLE_USERNAME"

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    all_members = []
    for r in args.runs:
        all_members += package_one(PROJECT / "models" / r, args.out / r, tag=r)

    groups = {}
    for m in all_members:
        groups.setdefault(m["pixel_group"], []).append(m)
    print(f"\n{len(all_members)} members over {len(args.runs)} systems, "
          f"{len(groups)} distinct decode(s):")
    for k, gm in groups.items():
        c = json.loads(k)
        print(f"  {c['img']}px x {c['slices']}sl -> {len(gm)} member(s) "
              f"({', '.join(sorted({m['tag'] for m in gm}))})")

    json.dump({"title": "RSNA Knee 4-system ensemble weights",
               "id": f"{user}/{args.slug}",
               "licenses": [{"name": "CC0-1.0"}]},
              open(args.out / "dataset-metadata.json", "w"), indent=1)
    total = sum(p.stat().st_size for p in args.out.rglob("*.pt")) / 1e9
    print(f"\n-> {args.out}  ({total:.2f} GB)")


if __name__ == "__main__":
    main()
