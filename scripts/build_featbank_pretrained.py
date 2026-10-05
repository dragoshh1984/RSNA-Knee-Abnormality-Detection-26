"""Frozen-feature bank from a PRETRAINED encoder (no fine-tuning, no cross-fitting).

Why this exists alongside `build_featbank.py`: that script banks features from the *fine-tuned*
`v2-dino-frozen6` fold encoders, which have already adapted to this task, so it must cross-fit
(study i gets encoder of its own fold) to avoid memorised features. A pretrained encoder has never
seen any of our studies, so one encoder serves every study and there is nothing to cross-fit.

That difference also makes this the only FAIR way to compare encoder families: pretrained-frozen
versus pretrained-frozen. Comparing a pretrained RADIO against a task-fine-tuned DINOv2 would be
rigged.

Output schema is identical to `build_featbank.py`, so `train_stage2.py --bank <dir>` consumes it
unchanged. `--out` holds the CLS token per triplet (the original bank). `--out-mpatch` optionally
writes a second bank, same schema, holding the MEAN OF THE PATCH TOKENS per triplet: a CLS probe
cannot see patch quality, which is the thing a dense-feature encoder like TIPSv2 claims.
`--emb-prefix` optionally also writes the per-slot embeddings (mean over triplets) in the format
`scripts/gate0_residual.py --emb` reads (`<prefix>_cls.npy`, `_mpatch.npy`, `_present.npy`,
`_uids.txt`).

  uv run python scripts/build_featbank_pretrained.py --encoder radio:c-radio_v4-h --out cache/featbank_radiov4h
  uv run python scripts/build_featbank_pretrained.py --encoder timm:vit_small_patch14_dinov2.lvd142m --out cache/featbank_dinov2s_pre
  uv run python scripts/build_featbank_pretrained.py --encoder tips:google/tipsv2-b14 \
      --out cache/featbank_tipsv2b_pre --out-mpatch cache/featbank_tipsv2b_pre_mpatch \
      --emb-prefix cache/embeddings/tipsv2b_pre
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402
import monitor_hook  # noqa: F401,E402
import argparse, numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap, config as dcfg  # noqa: E402
from dualstage.data import load_targets, ensure_root  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

IMNET_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Enc:
    """Uniform (name, dim, normalisation, forward) wrapper over the encoder families."""
    def __init__(self, spec: str, img: int, dev):
        kind, name = spec.split(":", 1)
        self.kind, self.name, self.dev = kind, name, dev
        self.n_prefix = None                                 # None: no patch tokens exposed
        if kind == "timm":
            import timm
            kw = dict(img_size=img) if "dinov2" in name else {}
            self.m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(dev).eval()
            self.dim = self.m.num_features
            self.n_prefix = int(self.m.num_prefix_tokens)
            self.mean, self.std = IMNET_M.to(dev), IMNET_S.to(dev)     # ImageNet, as StudyNetV2 does
        elif kind == "mricore":
            from dualstage.mricore_encoder import load_mricore_vit
            self.m = load_mricore_vit(name).to(dev).eval()        # 336 -> 384 inside, 24x24 tokens
            self.dim = self.m.num_features
            self.n_prefix = int(self.m.num_prefix_tokens)
            self.mean, self.std = IMNET_M.to(dev), IMNET_S.to(dev)
        elif kind == "tips":
            from dualstage.tips_encoder import TipsEncoder
            self.m = TipsEncoder(name, img).to(dev).eval()
            self.dim = self.m.num_features
            self.n_prefix = int(self.m.num_prefix_tokens)
            self.mean, self.std = None, None                 # TIPSv2 takes [0,1], no ImageNet norm
        elif kind == "radio":
            self.m = torch.hub.load("NVlabs/RADIO", "radio_model", version=name,
                                    progress=False, skip_validation=True).to(dev).eval()
            r = self.m.get_nearest_supported_resolution(img, img)
            if (r.height, r.width) != (img, img):
                raise ValueError(f"{name} does not natively support {img}px (nearest {r})")
            with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
                s, _ = self.m(torch.zeros(1, 3, img, img, device=dev))
            self.dim = s.shape[-1]
            self.mean, self.std = None, None                 # RADIO takes [0,1] and conditions itself
        else:
            raise ValueError(f"unknown encoder kind {kind!r}")
        for p in self.m.parameters():
            p.requires_grad_(False)

    def __call__(self, x, want_patch: bool = False):
        """x in [0,1] -> (cls (M, d), mean-patch (M, d) | None)."""
        if self.mean is not None:
            x = (x - self.mean) / self.std
        if self.kind == "radio":
            if want_patch:
                raise ValueError("mean-patch view is not implemented for RADIO")
            out = self.m(x)
            return (out[0] if isinstance(out, (tuple, list)) else out), None
        t = self.m.forward_features(x)                       # normed (M, prefix + P, d)
        return t[:, 0], (t[:, self.n_prefix:].mean(1) if want_patch else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, help="timm:<name>, tips:<hf repo or dir>, radio:<version>")
    ap.add_argument("--cache", type=Path, default=REPO / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, required=True, help="CLS bank directory")
    ap.add_argument("--out-mpatch", type=Path, default=None, help="optional mean-patch bank directory")
    ap.add_argument("--emb-prefix", type=Path, default=None,
                    help="optional per-slot embeddings for gate0_residual.py")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda")
    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    if args.limit:
        C, M, ND, uids = C[:args.limit], M[:args.limit], ND[:args.limit], uids[:args.limit]
    tr = pd.read_csv(ensure_root() / "train.csv")
    Y, _, src = load_targets(tr, uids)
    meta = normalise_meta(np.load(args.cache / "slot_meta.npy")[:len(uids)], M)
    folds = pd.read_csv(REPO / "cache" / "folds_k5_reporthash.csv")
    fmap = dict(zip(folds["StudyInstanceUID"], folds["fold"]))
    fold_of = np.array([fmap[u] for u in uids], np.int8)

    enc = Enc(args.encoder, dcfg.IMG, dev)
    want_patch = args.out_mpatch is not None or args.emb_prefix is not None
    print(f"encoder {args.encoder}  dim {enc.dim}  studies {len(uids)}  k {args.k}  "
          f"mean-patch {want_patch}  labels {src}", flush=True)

    n_slot = C.shape[1]
    feats = np.zeros((len(uids), n_slot, args.k, enc.dim), np.float16)
    feats_mp = np.zeros_like(feats) if want_patch else None
    rng = np.random.default_rng(0)
    t0 = time.time()
    for b0 in range(0, len(uids), args.batch):
        sel = np.arange(b0, min(b0 + args.batch, len(uids)))
        imgs = torch.from_numpy(load_triplets(C, ND, sel, args.k, False, rng)).to(dev)
        b, s, kk = imgs.shape[:3]
        present = torch.from_numpy(M[sel] > 0.5).to(dev)
        ii = present.nonzero(as_tuple=False)
        if ii.numel() == 0:
            continue
        x = imgs[ii[:, 0], ii[:, 1]]
        n = x.shape[0]
        x = x.reshape(n * kk, *x.shape[2:]).float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            c, mp = enc(x, want_patch)
        for arr, v in ((feats, c), (feats_mp, mp)):
            if arr is None:
                continue
            buf = torch.zeros(b, s, kk, enc.dim, device=dev, dtype=v.dtype)
            buf[ii[:, 0], ii[:, 1]] = v.reshape(n, kk, enc.dim)
            arr[sel] = buf.float().half().cpu().numpy()
        del imgs, x, c, mp
        if b0 % (args.batch * 50) == 0:
            el = time.time() - t0; done = b0 + b
            print(f"  {done}/{len(uids)}  {el:.0f}s  ETA {(len(uids)-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)

    def write_bank(out: Path, arr: np.ndarray, view: str) -> None:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "feats.npy", arr); np.save(out / "mask.npy", M[:len(uids)])
        np.save(out / "meta.npy", meta);   np.save(out / "y.npy", Y)
        np.save(out / "fold.npy", fold_of)
        (out / "uids.json").write_text(json.dumps(list(uids)))
        (out / "manifest.json").write_text(json.dumps({
            "encoder": args.encoder, "pretrained_frozen": True, "cross_fit": False,
            "view": view, "feat_dim": int(enc.dim), "k": args.k, "img": dcfg.IMG, "label_src": src,
            "note": ("Pretrained encoder, never trained on these studies, so one encoder serves all "
                     "and no cross-fitting is required. Comparable ONLY to other pretrained-frozen "
                     "banks - not to featbank_v2dino_v1, whose encoders were fine-tuned on the task."),
        }, indent=1))
        print(f"wrote {out} [{view}]  feats {arr.shape} {arr.nbytes/1e9:.2f} GB", flush=True)

    write_bank(args.out, feats, "cls")
    if args.out_mpatch is not None:
        write_bank(args.out_mpatch, feats_mp, "mpatch")
    if args.emb_prefix is not None:
        args.emb_prefix.parent.mkdir(parents=True, exist_ok=True)
        p = str(args.emb_prefix)
        np.save(p + "_cls.npy", feats.astype(np.float32).mean(2).astype(np.float16))
        np.save(p + "_mpatch.npy", feats_mp.astype(np.float32).mean(2).astype(np.float16))
        np.save(p + "_present.npy", M[:len(uids)] > 0.5)
        Path(p + "_uids.txt").write_text("\n".join(uids) + "\n")
        print(f"wrote embeddings {p}_{{cls,mpatch,present}}.npy + _uids.txt", flush=True)
    print(f"done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
