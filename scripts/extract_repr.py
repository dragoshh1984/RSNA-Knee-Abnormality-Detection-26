"""Extract final-layer representation maps for the DINOv2 and C-RADIO study models.

Four model states are compared: {dinov2-base, c-radio_v4-h} x {pretrained-frozen, fine-tuned}.
Both members of a family are held in memory at once so the per-position drift between them
can be computed on the same batch, which is the only way to get an honest cosine — the two
encoders must see byte-identical pixels.

Two different token depths are used, deliberately:

* **Representation maps** (`norm`, `pca`, `drift`) come from the FINAL patch tokens, after
  the encoder's output norm. That is "the representation" in the sense the question asks.
* **Attribution maps** (`attr`) come from the input of the LAST block. Gradient w.r.t. the
  final patch tokens is ~0 by construction: at layer L the summary/CLS token attends to the
  patches of layer L-1, so the layer-L patch tokens do not feed the output at all. Attributing
  there would produce an all-zero map and read as "the model looks nowhere".

Absent slots are skipped entirely — they never reach an encoder, exactly as in training.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

import thread_guard  # noqa: F401  (must be first project import)
from dualstage import cache_memmap
from dualstage.v2data import load_triplets, normalise_meta
from dualstage.v2model import StudyNetV2
from rsna_baseline.config import SLOTS, TARGETS

PROJECT = Path(__file__).resolve().parent.parent
_RNG = np.random.default_rng(0)

FAMILIES = {
    "dino": {"backbone": "vit_base_patch14_dinov2.lvd142m",
             "run": "models/v2-dinobase-frozen6", "grid": 24},
    "radio": {"backbone": "radio:c-radio_v4-h",
              "run": "models/v2radio-v4h", "grid": 21},
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------- token capture
class TokenTap:
    """Capture final patch tokens and last-block-input tokens in one forward pass."""

    def __init__(self, model: StudyNetV2, grid: int) -> None:
        self.grid, self.n_pos = grid, grid * grid
        self.final: torch.Tensor | None = None
        self.preblock_raw: torch.Tensor | None = None
        enc = model.encoder
        self.is_radio = hasattr(enc, "radio")
        self.h = []
        self.h.append(enc.blocks[-1].register_forward_pre_hook(self._pre))
        self.h.append(enc.norm.register_forward_hook(self._post))

    def _strip(self, t: torch.Tensor) -> torch.Tensor:
        """(N, T, C) -> (N, n_pos, C). Prefix tokens (CLS/register) sit at the front."""
        pre = t.shape[1] - self.n_pos
        if pre < 0:
            raise RuntimeError(f"sequence {t.shape[1]} shorter than {self.n_pos} patches")
        return t[:, pre:]

    def _pre(self, _mod, args):
        # Keep the ORIGINAL tensor: autograd.grad must target the exact object the block
        # consumed. Slicing here would hand back a fresh view that is not in the graph and
        # the engine reports "differentiated Tensor ... not used in the graph".
        self.preblock_raw = args[0]

    def _post(self, _mod, _in, out):
        self.final = self._strip(out)

    def close(self):
        for h in self.h:
            h.remove()


def build(family: str, fold: int | None, dev, n_meta: int, log_fn=log) -> StudyNetV2:
    """`fold=None` -> pretrained-frozen init. Otherwise load that fold's val-optimal weights.

    ``n_meta`` must come from the checkpoint, not from the cache: the metadata MLP width is
    a property of the run (the DINOv2-base run was fitted with 4 columns), and building at
    the cache's width silently mismatches the frozen twin against the trained one.
    """
    cfg = FAMILIES[family]
    model = StudyNetV2(backbone=cfg["backbone"], use_meta=True, n_meta=n_meta).to(dev).eval()
    if fold is not None:
        ck = PROJECT / cfg["run"] / f"fold{fold}" / "best.pt"
        st = torch.load(ck, map_location=dev, weights_only=False)
        sd = st["model"] if "model" in st else st
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # text_proj is a train-time-only branch; it is the only key allowed to be absent.
        bad = [k for k in missing if not k.startswith("text_proj")]
        if bad or unexpected:
            raise RuntimeError(f"{family} fold{fold}: missing={bad[:4]} unexpected={list(unexpected)[:4]}")
        log_fn(f"  loaded {ck.relative_to(PROJECT)}  (holdout {st.get('holdout', float('nan')):.4f})")
    else:
        log_fn(f"  {family}: pretrained-frozen init (no checkpoint)")
    return model


# --------------------------------------------------------------------------- map helpers
def q8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((a - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255).astype(np.uint8)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def jpeg_b64(img: np.ndarray, size: int = 224) -> str:
    from PIL import Image
    im = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def gradcam(act: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
    """Grad x activation summed over channels, ReLU'd. act/grad: (N, P, C) -> (N, P)."""
    return torch.relu((act * grad).sum(-1)).detach().float().cpu().numpy()


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--cache", type=Path, default=PROJECT / "cache" / "dualstage_24sl_336px")
    ap.add_argument("--out", type=Path, default=PROJECT / "models" / "repr-compare")
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--pca-studies", type=int, default=6,
                    help="studies whose tokens fit the shared PCA basis")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient-checkpoint the encoder during the attribution backward. "
                         "ViT-H at 336px keeps ~32 blocks x 441 tokens of activations alive "
                         "for 36 images; checkpointing trades ~30%% compute for ~10x memory.")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FAMILIES[args.family]
    G, NP = cfg["grid"], cfg["grid"] ** 2
    args.out.mkdir(parents=True, exist_ok=True)

    sel = json.loads((args.out / "selection.json").read_text())
    studies = sel["studies"][: args.limit] if args.limit else sel["studies"]
    log(f"{args.family}: {len(studies)} studies, grid {G}x{G}, k_eval={args.k_eval}, dev={dev}")

    uids, C, M = cache_memmap.load(args.cache)
    ND = np.load(args.cache / "n_distinct.npy")
    META_ALL = normalise_meta(np.load(args.cache / "slot_meta.npy"), M)

    by_fold: dict[int, list] = {}
    for s in studies:
        by_fold.setdefault(int(s["fold"]), []).append(s)

    for fold, group in sorted(by_fold.items()):
        log(f"=== fold {fold}: {len(group)} studies ===")
        ck0 = torch.load(PROJECT / cfg["run"] / f"fold{fold}" / "best.pt",
                         map_location="cpu", weights_only=False)
        n_meta = int((ck0["model"] if "model" in ck0 else ck0)["meta_mlp.0.weight"].shape[1])
        del ck0
        if n_meta > META_ALL.shape[-1]:
            raise SystemExit(f"checkpoint wants {n_meta} cols, cache has {META_ALL.shape[-1]}")
        log(f"  n_meta={n_meta} (cache has {META_ALL.shape[-1]})")
        META = META_ALL[:, :, :n_meta]
        m_tr = build(args.family, fold, dev, n_meta)
        m_fr = build(args.family, None, dev, n_meta)
        if args.grad_ckpt:
            enc = m_tr.encoder
            target = getattr(getattr(enc, "radio", None), "model", None) or enc
            fn = getattr(target, "set_grad_checkpointing", None)
            if fn is None:
                log("  grad-ckpt requested but encoder has no set_grad_checkpointing()")
            else:
                fn(True)
                log("  grad checkpointing ON for the trained encoder")
        tap_tr, tap_fr = TokenTap(m_tr, G), TokenTap(m_fr, G)

        # ---- shared PCA basis, fitted once per (family, fold) on the TRAINED encoder so
        # both states are projected into the same space and their colours are comparable.
        bank = []
        for s in group[: args.pca_studies]:
            i = int(s["cidx"])
            imgs = torch.from_numpy(load_triplets(C, ND, [i], args.k_eval, False, _RNG)).to(dev)
            pres = torch.from_numpy(M[[i]]).to(dev).bool()
            with torch.no_grad():
                m_tr(imgs, pres, torch.from_numpy(META[[i]]).to(dev))
            bank.append(tap_tr.final.reshape(-1, tap_tr.final.shape[-1]).float().cpu())
        Bk = torch.cat(bank)
        mu = Bk.mean(0, keepdim=True)
        # torch.pca_lowrank on the centred bank: q=3 is all we render.
        _, _, V = torch.pca_lowrank(Bk - mu, q=3, niter=4)
        mu_d, V_d = mu.to(dev), V.to(dev)
        log(f"  PCA basis from {len(bank)} studies, {Bk.shape[0]} tokens, d={Bk.shape[1]}")
        del bank, Bk

        for n, s in enumerate(group, 1):
            i, uid = int(s["cidx"]), s["uid"]
            t0 = time.time()
            imgs_np = load_triplets(C, ND, [i], args.k_eval, False, _RNG)
            imgs = torch.from_numpy(imgs_np).to(dev)
            pres = torch.from_numpy(M[[i]]).to(dev).bool()
            meta = torch.from_numpy(META[[i]]).to(dev)
            slots_present = [k for k in range(M.shape[1]) if M[i, k] > 0]
            nS, K = len(slots_present), args.k_eval

            with torch.no_grad():
                logit_tr, attn_tr = m_tr(imgs, pres, meta, return_attn=True)
                fin_tr = tap_tr.final.float()                       # (nS*K, NP, C)
                m_fr(imgs, pres, meta)
                fin_fr = tap_fr.final.float()

            pca_tr = (fin_tr - mu_d) @ V_d                          # (nS*K, NP, 3)
            pca_fr = (fin_fr - mu_d) @ V_d
            nrm_tr = fin_tr.norm(dim=-1)                            # (nS*K, NP)
            nrm_fr = fin_fr.norm(dim=-1)
            drift = 1.0 - torch.nn.functional.cosine_similarity(fin_tr, fin_fr, dim=-1)

            # ---- attribution: one backward per label, on the TRAINED model only
            attr = np.zeros((len(TARGETS), nS * K, NP), np.float32)
            for j in range(len(TARGETS)):
                m_tr.zero_grad(set_to_none=True)
                out = m_tr(imgs, pres, meta)
                raw = tap_tr.preblock_raw
                g, = torch.autograd.grad(out[0, j], raw, retain_graph=False)
                attr[j] = gradcam(tap_tr._strip(raw), tap_tr._strip(g))

            # ---- pack
            def scal(t):
                a = t.detach().float().cpu().numpy().reshape(nS, K, G, G)
                return a
            rec = {
                "uid": uid, "fold": fold, "family": args.family, "grid": G,
                "group": s["group"], "k_eval": K,
                "slots": [SLOTS[k][0] for k in slots_present],
                "slot_ids": slots_present,
                "pred": torch.sigmoid(logit_tr[0].float()).cpu().numpy().round(5).tolist(),
                "true": s["true"], "targets": TARGETS,
                "attn": attn_tr[0].detach().float().cpu().numpy()[slots_present].round(5).tolist(),
                "maps": {},
                "bg": [],
            }
            for name, arr in [("norm_t", scal(nrm_tr)), ("norm_f", scal(nrm_fr)),
                              ("drift", scal(drift))]:
                lo, hi = float(arr.min()), float(np.percentile(arr, 99.5))
                rec["maps"][name] = {"lo": lo, "hi": hi, "shape": [nS, K, G, G],
                                     "data": b64(q8(arr, lo, hi))}
            for name, arr in [("pca_t", pca_tr), ("pca_f", pca_fr)]:
                a = arr.detach().float().cpu().numpy().reshape(nS, K, G, G, 3)
                lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99))
                rec["maps"][name] = {"lo": lo, "hi": hi, "shape": [nS, K, G, G, 3],
                                     "data": b64(q8(a, lo, hi))}
            a = attr.reshape(len(TARGETS), nS, K, G, G)
            # per-label scaling: attribution magnitudes differ by orders of magnitude
            # between labels, and a global scale would render 11 of 12 maps black.
            hi = np.percentile(a.reshape(len(TARGETS), -1), 99.5, axis=1)
            aq = np.stack([q8(a[j], 0.0, max(hi[j], 1e-12)) for j in range(len(TARGETS))])
            rec["maps"]["attr"] = {"lo": 0.0, "hi": hi.tolist(),
                                   "shape": [len(TARGETS), nS, K, G, G], "data": b64(aq)}
            for si, k in enumerate(slots_present):
                rec["bg"].append([jpeg_b64(imgs_np[0, k, t, 1]) for t in range(K)])

            (args.out / f"{args.family}_{uid[-16:]}.json").write_text(json.dumps(rec))
            log(f"  [{n:>2}/{len(group)}] {uid[-12:]} {s['group']:<14} "
                f"{nS} slots  {time.time() - t0:.1f}s")

        tap_tr.close(); tap_fr.close()
        del m_tr, m_fr
        torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
