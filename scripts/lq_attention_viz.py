"""Attention overlays for an anchored-query run: one panel per finding = the (series, window) that receives the most
attention for a positive holdout study, with the query's 24x24 token attention drawn over the centre slice.
Self-contained HTML (base64 PNGs), written to docs/ and meant to be opened in the browser.

  uv run python scripts/lq_attention_viz.py models/bharal-cls --fold 0 --n 120 --out docs/query_attention_bharal_cls.html
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import base64  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import train_v2_folds as T  # noqa: E402
from lq_common import load_state_backfilled  # noqa: E402
from dualstage import xview  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from rsna_baseline.config import SLOTS, TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402

SLOT_NAMES = [s[0] for s in SLOTS]
TOK = 24


def png_b64(img: np.ndarray, heat: np.ndarray, title: str, scale: float = 1.0, fmt: str = "PNG",
            overlay_only: bool = False) -> str:
    """Side by side: the slice, and the slice with the token attention blended in (red-yellow, alpha ~ attention).
    Pillow only (no matplotlib in the env); ``title`` is rendered by the HTML card, not here."""
    from PIL import Image
    g = np.asarray(img, np.float32)
    h = np.kron(heat / max(float(heat.max()), 1e-9), np.ones((g.shape[0] // TOK, g.shape[1] // TOK), np.float32))
    h = h[: g.shape[0], : g.shape[1]]
    base = np.stack([g, g, g], -1)
    colour = np.stack([255 * np.ones_like(h), 255 * np.clip(h * 1.6 - 0.3, 0, 1), np.zeros_like(h)], -1)   # red -> yellow
    alpha = (0.75 * h)[..., None]
    over = base * (1 - alpha) + colour * alpha
    out = over if overlay_only else np.concatenate([base, np.full((g.shape[0], 6, 3), 255.0), over], 1)
    out = out.clip(0, 255).astype(np.uint8)
    im = Image.fromarray(out)
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    buf = io.BytesIO(); im.save(buf, format=fmt, **({"quality": 82} if fmt == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fdir = a.run_dir / f"fold{a.fold}"
    ck = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
    cfg = xview.XviewConfig(**ck["xview"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, uids, C, M, ND, META = load_real()
    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = StudyNetV2(backbone=ck["backbone"], pretrained=False, n_meta=META.shape[-1], use_meta=bool(ck["meta"]),
                       window_mil=bool(ck["window_mil"]), window_head=ck["window_head"],
                       window_topk=int(ck["window_topk"]), window_zsmooth=ck["window_zsmooth"],
                       window_depth=ck["window_depth"], **T.xview_model_kwargs(argparse.Namespace(xview_cfg=cfg))).to(dev)
    load_state_backfilled(model, ck["model"]); model.eval()
    aux = xview.XviewAux(cfg, model, geom, dev, len(TARGETS), 6)
    blk = model.xv_lq
    names = blk.anchor_names
    Q = len(names)
    sigma = blk.log_sigma.detach().exp().cpu().numpy()
    rec = pd.read_csv(fdir / "preds_val.csv").head(a.n)
    pos_of = {u: i for i, u in enumerate(uids)}
    idx = np.array([pos_of[u] for u in rec["StudyInstanceUID"]])
    truth = rec[[f"true__{t}" for t in TARGETS]].to_numpy() > 0.5
    pred = rec[[f"pred__{t}" for t in TARGETS]].to_numpy()

    # per query: best (study, series, window) = highest attention mass on one window, among positive studies (row
    # anchor) or all studies (row compartment); keep the image + 24x24 heat
    best: dict[int, dict] = {}
    K = a.k_eval
    with torch.no_grad():
        for b0 in range(0, len(idx), 4):
            sel = idx[b0:b0 + 4]
            cen = np.full((len(sel), M.shape[1], K), -1, np.int64)
            imgs_np = load_triplets(C, ND, sel, K, False, T._RNG, centres_out=cen)
            imgs = torch.from_numpy(imgs_np).to(dev)
            m = torch.from_numpy(M[sel]).to(dev).bool()
            mt = torch.from_numpy(META[sel]).to(dev)
            prep = aux.prepare(sel, cen, None, M[sel] > 0.5, K, train=False)
            g = prep["g"]
            blk.capture = []
            with torch.autocast("cuda", enabled=False):
                model(imgs, m, mt, xgeo=prep["model"])
            cap = blk.capture[0]; blk.capture = None
            attn, study, pos, w = cap["attn"].numpy(), cap["study"].numpy(), cap["pos"].numpy(), cap["w"]
            slot = g.slot.numpy()
            for n in range(len(study)):
                bi, si = int(study[n]), int(slot[n])
                A = attn[bi][:, pos[n] * w:(pos[n] + 1) * w].reshape(Q, K, TOK * TOK)   # (Q, K, 576)
                mass = A.sum(2)                                                          # (Q, K)
                for q in range(Q):
                    if cfg.lq == "anchor" and not truth[b0 + bi, q]:
                        continue
                    k = int(mass[q].argmax())
                    if q not in best or mass[q, k] > best[q]["mass"]:
                        best[q] = {"mass": float(mass[q, k]), "uid": uids[sel[bi]], "slot": SLOT_NAMES[si], "window": k,
                                   "img": imgs_np[bi, si, k, 1].copy(), "heat": A[q, k].reshape(TOK, TOK).copy(),
                                   "pred": float(pred[b0 + bi, q]) if cfg.lq == "anchor" else None}
            print(f"  {min(b0 + 4, len(idx))}/{len(idx)}", flush=True)

    probe = json.load(open(fdir / "attention_probe.json")) if (fdir / "attention_probe.json").exists() else None
    cards = []
    for q, nm in enumerate(names):
        if q not in best:
            continue
        e = best[q]
        sub = f"{e['slot']} · window {e['window'] + 1}/{K} · {e['mass'] * 100:.0f}% of this query's attention on this window"
        if e["pred"] is not None:
            sub += f" · positive study, p={e['pred']:.2f}"
        extra = ""
        if probe:
            pe = next(x for x in probe["queries"] if x["name"] == nm)
            sm = sorted(pe["slot_mass"].items(), key=lambda kv: -kv[1])[:3]
            extra = (f"centroid {pe['centroid_to_anchor_mm']:.1f} mm from anchor · σ {pe['sigma_mm']:.1f} mm · "
                     f"{pe['mass_within_2sigma'] * 100:.0f}% of attention within 2σ · reads "
                     + ", ".join(f"{k} {v * 100:.0f}%" for k, v in sm))
        img = png_b64(e["img"], e["heat"], f"{nm}: attention (σ {sigma[q]:.0f} mm)")
        cards.append(f"<div class='card'><h3>{html.escape(nm)}</h3><img src='data:image/png;base64,{img}'>"
                     f"<p class='sub'>{html.escape(sub)}</p><p class='sub'>{html.escape(extra)}</p></div>")
    doc = f"""<!doctype html><html><head><meta charset='utf-8'><title>Where the anchored queries look — {html.escape(a.run_dir.name)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}h1{{font-size:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(600px,1fr));gap:18px}}.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}}
.card img{{width:100%}}.sub{{font-size:12px;color:#555;margin:4px 0}}p.lead{{max-width:900px;font-size:14px}}</style></head><body>
<h1>Where the anchored finding queries look — <code>{html.escape(str(a.run_dir))}</code> fold {a.fold}</h1>
<p class='lead'>Each panel is the single window (one series, one 3-slice triplet) that receives the most attention from that finding's
query, for a positive holdout study; the right image overlays the query's attention over the 24×24 DINOv2 token grid of that slice.
Anchors are learned 3D points in the knee frame (initialised from the host's anatomy text); σ is the learned radius. Numbers under each
panel come from <code>attention_probe.json</code> over {probe['n_studies'] if probe else '?'} holdout studies.</p>
<div class='grid'>{''.join(cards)}</div></body></html>"""
    a.out.write_text(doc)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
