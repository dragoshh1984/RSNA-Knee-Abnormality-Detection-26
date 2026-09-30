"""Build the two bharal-EMA Kaggle notebooks once the EMA blend probe has chosen a weight.

Kept separate from `make_submission_kit.py` because the blend weight is DATA, not a constant: the 0.6/0.4 that
scored 0.945 was tuned on the NON-EMA OOF, and weight averaging can move both the optimum and the residual
correlation the blend depends on. This reads the probe output and writes the weight it actually found.

  uv run python scripts/lq_make_ema_notebooks.py --probe outputs/queries/blend_probe_ema.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "kaggle_submission"

PREAMBLE = """import sys
from pathlib import Path
_hit = next(Path('/kaggle/input').rglob('rsna_baseline/__init__.py'), None)
if _hit is None:
    raise FileNotFoundError('rsna_baseline not found under /kaggle/input')
sys.path.insert(0, str(_hit.parent.parent))
print('package path:', _hit.parent.parent)

from rsna_baseline import config, pipeline
from rsna_baseline.inference import write_benchmark_submission
import torch
config.TIME_BUDGET = 8.0 * 3600
pipeline.init()
write_benchmark_submission()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from dualstage import kaggle_v2

"""

META = {
    "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
    "competition_sources": ["rsna-knee-abnormality-detection"],
    "model_sources": ["metaresearch/dinov2/PyTorch/small/1"],
}
W_EMA = "dragoshh1984/rsna-knee-bharalemacv5-weights"
W_WMIL = "dragoshh1984/rsna-knee-wmil-weights"
W_CODE = "dragoshh1984/rsna-knee-code"


def write(tag: str, title: str, body: str, sources: list) -> None:
    d = OUT / f"notebook_{tag}"
    d.mkdir(exist_ok=True)
    fn = f"{title.replace(' ', '-')}.ipynb"
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": (PREAMBLE + body).splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    (d / fn).write_text(json.dumps(nb, indent=1))
    m = dict(META, id=f"dragoshh1984/{title.replace(' ', '-')}", title=title,
             code_file=fn, dataset_sources=sources)
    # The kernel slug comes from the TITLE, not the id (CLAUDE.md); a mismatch updates a different kernel.
    assert m["id"].split("/")[1] == title.lower().replace(" ", "-"), (m["id"], title)
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
    print(f"{d}  id={m['id']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path, default=PROJECT / "outputs" / "queries" / "blend_probe_ema.json")
    a = ap.parse_args()
    p = json.loads(a.probe.read_text())
    # probe runs are ordered [bharal-EMA, wmil]; `w` is the weight on the SECOND run.
    w_wmil = float(p["best"]["w"])
    solo = p["solo_macro_auc"]
    cc = float(p["mean_residual_correlation"])
    blend_oof, delta = float(p["best"]["macro"]), float(p["best"]["delta_vs_best_solo"])
    facts = (f"# Local OOF over all 4407 studies (scripts/lq_blend_probe.py, rank per fold before pooling):\n"
             f"#   bharal-EMA x5 {solo[0]:.4f} | wmil x5 {solo[1]:.4f} | blend at w_wmil={w_wmil:.1f} {blend_oof:.4f} "
             f"({delta:+.4f} vs the better member)\n"
             f"#   members' mean per-label residual correlation {cc:.3f} (the non-EMA pair was 0.866; a HIGHER\n"
             f"#   number means EMA smoothing made the two members more alike and eats part of the blend gain)\n")

    write("bharalemacv5", "rsna knee bharalema", facts + f"""#
# BHARAL-EMA x5 ALONE, no TTA. Same architecture, seed, split and label set as bharal x5 (LB 0.939); the ONLY
# change is that training kept an exponential moving average of the WEIGHTS and shipped whichever of the live
# or EMA copy scored better each epoch. Per-fold gain over the non-EMA run of the same config: see LEADERBOARD.
# This submission isolates what weight averaging is worth ON THE LB for the anchored-query family, which is a
# different question from what it is worth on our derived-label CV.
studies, acc = kaggle_v2.predict_systems(dev, ['bharalemacv5'], rank_scope='all')
kaggle_v2.write_submission_from_rank(studies, acc['bharalemacv5'], 'submission.csv')
""", [W_EMA, W_CODE])

    write("bharalemablend", "rsna knee bharalemablend", facts + f"""#
# BLEND: bharal-EMA x5 + window-MIL x5, rank-mean at {1 - w_wmil:.1f} / {w_wmil:.1f}, rank_scope='all', no TTA.
# This is the 0.945 blend (56323018) with its anchored half REPLACED by the EMA-trained version, and nothing
# else changed -- same window-MIL package, same pooling rule. The window-MIL half is deliberately NOT EMA:
# its own fold-0 gate measured +0.0004, a tie, so the 8.5 GPU-h rebuild was not spent.
# Cost: 10 members x 6 triplets = 60 units ~ 3.5 h at 0.059 h per member-triplet, the same as 56323018.
studies, acc = kaggle_v2.predict_systems(dev, ['bharalemacv5', 'wmil'], rank_scope='all')
rank = kaggle_v2.blend_systems(acc, {{'bharalemacv5': {1 - w_wmil:.1f}, 'wmil': {w_wmil:.1f}}})
kaggle_v2.write_submission_from_rank(studies, rank, 'submission.csv')
""", [W_EMA, W_WMIL, W_CODE])


if __name__ == "__main__":
    main()
