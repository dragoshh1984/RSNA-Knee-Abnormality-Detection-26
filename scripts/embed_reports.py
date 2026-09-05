"""Embed the 4,407 radiology reports locally with a multilingual encoder.

**Nothing leaves this machine.** Only model weights are fetched, once, from the Hub; the report
text is never transmitted. Pass ``--offline`` (default once weights are cached) to set
``HF_HUB_OFFLINE=1`` before `transformers` is imported, so the library physically cannot reach
the network during inference rather than merely being trusted not to.

Both supported models are **ungated and permissively licensed** — BAAI/bge-m3 (MIT) and
Qwen/Qwen3-Embedding-0.6B (Apache 2.0). Neither requires accepting an agreement, which is why
they were chosen over gated families.

`Report` is a **train-time-only** field. This produces an auxiliary *target*; it must never
become an inference input, and nothing written here is read by the Kaggle path.

Why two models rather than one: the property we need is cross-lingual *alignment* (the same
finding in Turkish and in English landing in the same place), not retrieval nDCG, and the
leaderboards measure the latter. Embedding both costs minutes and lets
`scripts/alignment_audit.py` decide on evidence.

Usage:
  uv run python scripts/embed_reports.py --model bge-m3
  uv run python scripts/embed_reports.py --model qwen3-0.6b
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).parent.parent

MODELS = {
    # tag: (hub id, pooling, max_tokens, licence)
    "bge-m3": ("BAAI/bge-m3", "cls", 2048, "MIT"),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last", 2048, "Apache-2.0"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="bge-m3")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--allow-download", action="store_true",
                    help="permit the one-time weight fetch; without it the run is fully offline")
    args = ap.parse_args()

    hub_id, pooling, max_tok, licence = MODELS[args.model]
    max_tok = args.max_tokens or max_tok

    # Set BEFORE importing transformers — the flag is read at import time.
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    sys.path.insert(0, str(PROJECT / "src"))
    import thread_guard  # noqa: F401
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = args.out or PROJECT / "cache" / f"report_emb_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROJECT / "data" / "train.csv")
    col = next(c for c in df.columns if c.lower() == "report")
    uids = df["StudyInstanceUID"].tolist()
    texts = df[col].fillna("").astype(str).tolist()
    print(f"{len(texts)} reports · offline={not args.allow_download} · "
          f"{hub_id} ({licence}, ungated) · pooling {pooling} · max {max_tok} tok")

    tok = AutoTokenizer.from_pretrained(hub_id)
    model = AutoModel.from_pretrained(hub_id, dtype=torch.float16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    if pooling == "last":
        tok.padding_side = "left"        # last-token pooling needs the real last token

    n_trunc = sum(1 for t in texts if len(tok(t)["input_ids"]) > max_tok)
    print(f"reports longer than {max_tok} tokens (will truncate): {n_trunc} "
          f"({100*n_trunc/len(texts):.1f}%)")

    embs, t0 = [], time.time()
    with torch.no_grad():
        for b0 in range(0, len(texts), args.batch):
            batch = texts[b0:b0 + args.batch]
            enc = tok(batch, padding=True, truncation=True, max_length=max_tok,
                      return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            if pooling == "cls":
                v = h[:, 0]
            else:
                # left-padded, so the final position is the last real token for every row
                v = h[:, -1]
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            embs.append(v.cpu().numpy().astype(np.float32))
            if (b0 // args.batch) % 50 == 0:
                done = b0 + len(batch)
                el = time.time() - t0
                print(f"  {done}/{len(texts)}  {el:.0f}s  "
                      f"ETA {(len(texts)-done)*el/max(done,1):.0f}s", flush=True)

    E = np.concatenate(embs, 0)
    if not np.isfinite(E).all():
        raise SystemExit("non-finite embeddings — check fp16 range for this model")
    np.save(out / "emb.npy", E)
    np.save(out / "uids.npy", np.array(uids, dtype=object), allow_pickle=True)
    (out / "manifest.json").write_text(json.dumps({
        "model": hub_id, "tag": args.model, "licence": licence, "gated": False,
        "pooling": pooling, "max_tokens": max_tok, "dim": int(E.shape[1]),
        "n": int(E.shape[0]), "l2_normalised": True, "dtype": "float32",
        "truncated_reports": n_trunc,
        "offline": not args.allow_download,
        "note": ("Report is a TRAIN-TIME-ONLY field. These embeddings are an auxiliary target "
                 "for distillation and must never enter the inference path."),
    }, indent=1))
    print(f"\nwrote {out}  shape {E.shape}  in {(time.time()-t0)/60:.1f} min")
    # A quick self-check: the 131 byte-identical duplicate reports must embed identically.
    s = pd.Series(texts)
    dup = s[s.duplicated(keep=False)]
    if len(dup):
        g = dup.groupby(dup).groups
        sims = [float(E[list(idx)[0]] @ E[list(idx)[1]])
                for idx in g.values() if len(idx) == 2]
        if sims:
            print(f"duplicate-report cosine (should be ~1.0): "
                  f"min {min(sims):.4f} mean {np.mean(sims):.4f} over {len(sims)} pairs")


if __name__ == "__main__":
    main()
