"""Cache every V-JEPA 2 ViT-L output token for every present series, for FROZEN-encoder heads.

A frozen-encoder window-MIL run recomputes the same 20,130 encoder passes every epoch (~8 min
each). Caching them once as float16 turns a ~4 h two-fold screen into minutes per epoch. Cost:
20,130 x 2,048 x 1,024 x 2 bytes ~= 84 GB on disk. No augmentation is possible on this path;
the unfreeze phase runs on the fly with augmentation.

The cache is produced by `VJepaEncoder` itself (the same class the trainer uses), and checked
against the independently extracted pooled embeddings (`cache/embeddings/vjepa2_vitl_cls.npy`):
the per-series token MEAN must match to float16/autocast rounding, or the script aborts.

Layout (cache/vjepa_tokens/): tokens.f16 (n_series, 2048, 1024) float16 memmap;
row_of.npy (n_study, 6) int32 row or -1; meta.json.

Usage:  uv run python scripts/cache_vjepa_tokens.py --batch 8
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "4")
PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402
import numpy as np, torch  # noqa: E402
from dualstage import cache_memmap  # noqa: E402
from dualstage.vjepa_mil import D_TOK, N_TOK, REPO, VJepaEncoder  # noqa: E402

CACHE = PROJECT / "cache" / "dualstage_24sl_336px"
OUT = PROJECT / "cache" / "vjepa_tokens"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    uids, C, M = cache_memmap.load(str(CACHE))
    n = a.limit or len(uids)
    present = M[:n] > 0.5
    jobs = [(i, s) for i in range(n) for s in range(C.shape[1]) if present[i, s]]
    row_of = np.full((n, C.shape[1]), -1, np.int32)
    for r, (i, s) in enumerate(jobs):
        row_of[i, s] = r
    OUT.mkdir(parents=True, exist_ok=True)
    gb = len(jobs) * N_TOK * D_TOK * 2 / 1e9
    print(f"{len(jobs)} series -> tokens.f16 ({len(jobs)}, {N_TOK}, {D_TOK}) = {gb:.1f} GB", flush=True)
    tok = np.lib.format.open_memmap(OUT / "tokens.npy", mode="w+", dtype=np.float16,
                                    shape=(len(jobs), N_TOK, D_TOK))
    enc = VJepaEncoder(REPO, unfreeze_last=0).to(dev).eval()
    means = np.zeros((len(jobs), D_TOK), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, len(jobs), a.batch):
            sel = jobs[b0:b0 + a.batch]
            stack = torch.from_numpy(np.stack([C[i, s] for i, s in sel])).to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                h = enc(enc.clips(stack))
            if h.shape[1:] != (N_TOK, D_TOK):
                raise RuntimeError(f"unexpected token shape {tuple(h.shape)}")
            if not torch.isfinite(h).all():
                raise RuntimeError(f"non-finite tokens in batch at row {b0}")
            tok[b0:b0 + len(sel)] = h.half().cpu().numpy()
            means[b0:b0 + len(sel)] = h.float().mean(1).cpu().numpy()
            done = b0 + len(sel)
            if done % (a.batch * 250) < a.batch or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)}  {el / 60:.1f} min  eta {(len(jobs) - done) * el / done / 60:.0f} min", flush=True)
    tok.flush(); del tok
    np.save(OUT / "row_of.npy", row_of)
    (OUT / "uids.txt").write_text("\n".join(uids[:n]))
    # consistency with the independent extraction that passed Gate #0
    ref = np.load(PROJECT / "cache" / "embeddings" / "vjepa2_vitl_cls.npy")[:n]
    ref_rows = np.stack([ref[i, s] for i, s in jobs])
    rel = float(np.abs(means - ref_rows).mean() / np.abs(ref_rows).mean())
    print(f"token-mean vs independent vjepa2_vitl_cls.npy: rel|Δ| {rel:.2e}", flush=True)
    (OUT / "meta.json").write_text(json.dumps({"repo": REPO, "n_series": len(jobs), "shape": [len(jobs), N_TOK, D_TOK],
        "dtype": "float16", "frames": 16, "res": 256, "n_study": n, "rel_vs_extraction": rel,
        "minutes": (time.time() - t0) / 60}, indent=1))
    if rel > 2e-2:
        raise SystemExit(f"cache disagrees with the Gate #0 extraction (rel {rel:.2e}) -- not usable")
    print(f"OK: wrote {OUT} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
