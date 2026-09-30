"""Local per-study cost of ONE wmil member on the tenrec path, per variant, and the T4 projection for the two notebooks.

Measures on the same 16 fold-0 studies, fold-0 member only, fp32 GPU, one variant per pass: k6 readout seconds, per-slice
logit dump seconds, consensus-feature CPU seconds, decode CPU seconds (all per study). A 2-study warm-up pass is run
first and excluded.

T4 projection (1,322 studies, 5 members; PROJECTED, not measured on Kaggle):
  k6 per study-member on T4    = 0.714 s: (wmil x5 no-TTA ~1.8 h - Kaggle 2D decode 1,758 s) / 5 / 1,322
  dump per study-member on T4  = 0.714 s x (local dump s / local k6 s), same member, GPU and batching
  decode                       = 1.20 x 1,758 s (the lift3d full-decode / 2D-decode work ratio measured 2026-09-14)
  features (CPU)               = local s x KAGGLE_CPU_FACTOR (1.5, assumed)
  fixed                        = 5 x 23 s member ready + ~30 s decode pool / imports
Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python scripts/tenrec_timing.py --dump-chunk 8 --k6-batch 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import verify_lift3d_package as VL  # noqa: E402
from lift3d import infer_tenrec as T  # noqa: E402
from rsna_baseline import config as bconfig  # noqa: E402
from rsna_baseline.env import find_root  # noqa: E402

OUT = PROJECT / "outputs" / "kaggle_submission"
N_TEST, MEMBERS = 1322, 5
K6_T4 = (1.8 * 3600 - 1758) / 5 / N_TEST
DECODE_T4 = 1.20 * 1758
KAGGLE_CPU_FACTOR = 1.5
FIXED = 5 * 23 + 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--dump-chunk", type=int, default=8)
    ap.add_argument("--k6-batch", type=int, default=1)
    args = ap.parse_args()
    dev = torch.device("cuda")
    bconfig.ROOT = find_root()
    ref = pd.read_csv(PROJECT / "outputs" / "lift3d" / "tenrec_ref_oof_step3.csv")
    pool_ids = ref.loc[ref["fold"] == 0, "StudyInstanceUID"].to_numpy()
    rng = np.random.default_rng(7)
    pick = sorted(rng.choice(pool_ids, size=args.n + 2, replace=False))
    warm, meas = pick[:2], pick[2:]
    slot_map, lat_map = VL.slot_map_for(pick)
    res = {"device": torch.cuda.get_device_name(0), "dump_chunk": args.dump_chunk, "k6_batch": args.k6_batch,
           "n_studies": len(meas), "note": "shared RTX 5090; small batches to stay <= 2 GB", "variants": {}}
    for v in ("step3", "band"):
        sysm = T.TenrecSystem(dev, variants=(v,), base=OUT, only_folds=[0], workers=8, dump_chunk=args.dump_chunk,
                              k6_batch=args.k6_batch)
        sysm.run_studies(warm, slot_map, lat_map, tag="warm")
        for k in sysm.timing:
            sysm.timing[k] = 0 if isinstance(sysm.timing[k], int) else 0.0
        t0 = time.time()
        sysm.run_studies(meas, slot_map, lat_map, tag=v)
        wall = time.time() - t0
        t = sysm.timing_summary()
        ratio = t["s_per_study_member_dump"] / t["s_per_study_member_k6"]
        per_member_t4 = K6_T4 + K6_T4 * ratio + t["s_per_study_member_features"] * KAGGLE_CPU_FACTOR
        total = FIXED + DECODE_T4 + N_TEST * MEMBERS * per_member_t4
        res["variants"][v] = {"local": {k: round(float(x), 4) for k, x in t.items()}, "local_wall_s": round(wall, 1),
                              "dump_over_k6_time": round(ratio, 3),
                              "dump_over_k6_images": round(t["images_per_study_member_dump"] / t["images_per_study_member_k6"], 3),
                              "t4_per_study_member_s": round(per_member_t4, 3),
                              "t4_projection_h": round(total / 3600, 2),
                              "t4_projection_parts_h": {"fixed": round(FIXED / 3600, 3), "decode": round(DECODE_T4 / 3600, 3),
                                                        "k6": round(N_TEST * MEMBERS * K6_T4 / 3600, 3),
                                                        "dump": round(N_TEST * MEMBERS * K6_T4 * ratio / 3600, 3),
                                                        "features": round(N_TEST * MEMBERS * t["s_per_study_member_features"]
                                                                          * KAGGLE_CPU_FACTOR / 3600, 3)},
                              "within_time_budget_8h": bool(total < 8 * 3600)}
        print(v, json.dumps(res["variants"][v]), flush=True)
        del sysm
        torch.cuda.empty_cache()
    res["anchors"] = {"k6_t4_s_per_study_member": round(K6_T4, 4), "decode_t4_s": DECODE_T4,
                      "kaggle_cpu_factor": KAGGLE_CPU_FACTOR, "fixed_s": FIXED}
    (OUT / "tenrec_timing.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'tenrec_timing.json'}")


if __name__ == "__main__":
    main()
