"""Frozen-feature bank from a PRETRAINED encoder (no fine-tuning, no cross-fitting).

Why this exists alongside `build_featbank.py`: that script banks features from the *fine-tuned*
`v2-dino-frozen6` fold encoders, which have already adapted to this task, so it must cross-fit
(study i gets encoder of its own fold) to avoid memorised features. A pretrained encoder has never
seen any of our studies, so one encoder serves every study and there is nothing to cross-fit.

That difference also makes this the only FAIR way to compare encoder families: pretrained-frozen
versus pretrained-frozen. Comparing a pretrained RADIO against a task-fine-tuned DINOv2 would be
rigged.

Output schema is identical to `build_featbank.py`, so `train_stage2.py --bank <dir>` consumes it
unchanged.

  uv run python scripts/build_featbank_pretrained.py --encoder radio:c-radio_v4-h --out cache/featbank_radiov4h
  uv run python scripts/build_featbank_pretrained.py --encoder timm:vit_small_patch14_dinov2.lvd142m --out cache/featbank_dinov2s_pre
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402
import argparse, numpy as np, pandas as pd, torch  # noqa: E402
from dualstage import cache_memmap, config as dcfg  # noqa: E402
from dualstage.data import load_targets, ensure_root  # noqa: E402
from dualstage.v2data import load_triplets, normalise_meta  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402

IMNET_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Enc:
    """Uniform (name, dim, normalisation, forward) wrapper over the two encoder families."""
    def __init__(self, spec: str, img: int, dev):
        kind, name = spec.split(":", 1)
        self.kind, self.name, self.dev = kind, name, dev
        if kind == "timm":
            import timm
            kw = dict(img_size=img) if "dinov2" in name else {}
            self.m = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(dev).eval()
            self.dim = self.m.num_features
            self.mean, self.std = IMNET_M.to(dev), IMNET_S.to(dev)     # ImageNet, as StudyNetV2 does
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

    def __call__(self, x):                                   # x uint8-derived float in [0,1]
        if self.mean is not None:
            x = (x - self.mean) / self.std
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, help="timm:<name> or radio:<version>")
    ap.add_argument("--cache", type=Path, default=REPO / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, required=True)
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
    print(f"encoder {args.encoder}  dim {enc.dim}  studies {len(uids)}  k {args.k}", flush=True)

    n_slot = C.shape[1]
    feats = np.zeros((len(uids), n_slot, args.k, enc.dim), np.float16)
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
            f = enc(x).reshape(n, kk, enc.dim)
        buf = torch.zeros(b, s, kk, enc.dim, device=dev, dtype=f.dtype)
        buf[ii[:, 0], ii[:, 1]] = f
        feats[sel] = buf.float().half().cpu().numpy()
        del imgs, x, f, buf
        if b0 % (args.batch * 50) == 0:
            el = time.time() - t0; done = b0 + b
            print(f"  {done}/{len(uids)}  {el:.0f}s  ETA {(len(uids)-done)/max(done/max(el,1e-9),1e-9)/60:.1f} min",
                  flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "feats.npy", feats); np.save(args.out / "mask.npy", M[:len(uids)])
    np.save(args.out / "meta.npy", meta);   np.save(args.out / "y.npy", Y)
    np.save(args.out / "fold.npy", fold_of)
    (args.out / "uids.json").write_text(json.dumps(list(uids)))
    (args.out / "manifest.json").write_text(json.dumps({
        "encoder": args.encoder, "pretrained_frozen": True, "cross_fit": False,
        "feat_dim": int(enc.dim), "k": args.k, "img": dcfg.IMG, "label_src": src,
        "note": ("Pretrained encoder, never trained on these studies, so one encoder serves all "
                 "and no cross-fitting is required. Comparable ONLY to other pretrained-frozen "
                 "banks - not to featbank_v2dino_v1, whose encoders were fine-tuned on the task."),
    }, indent=1))
    print(f"wrote {args.out}  feats {feats.shape} {feats.nbytes/1e9:.2f} GB  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
