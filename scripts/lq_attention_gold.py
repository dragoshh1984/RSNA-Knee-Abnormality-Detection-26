"""Attention overlays on the GOLD studies (the 58 image-read, radiologist-labelled studies in data/train.csv):
for every finding, every gold study, positive AND negative — where the anchored query looked and what the model
predicted. Studies in the run's holdout fold are marked HELD-OUT; the others were in this fold-model's training set
(with gold weight 3.0) and are marked IN-SAMPLE, so read their predictions as fit, not as generalisation.

  uv run python scripts/lq_attention_gold.py models/bharal-cls --fold 0 --out docs/query_attention_gold_bharal_cls.html
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import train_v2_folds as T  # noqa: E402
from lq_common import load_state_backfilled  # noqa: E402
from dualstage import xview  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from lq_attention_viz import SLOT_NAMES, TOK, png_b64  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fdir = a.run_dir / f"fold{a.fold}"
    ck = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
    cfg = xview.XviewConfig(**ck["xview"])
    if cfg.lq not in ("anchor", "compartment"):
        raise SystemExit("needs an anchored row")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, uids, C, M, ND, META = load_real()
    train = pd.read_csv(PROJECT / "data" / "train.csv")
    gold = train.set_index("StudyInstanceUID")[TARGETS]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv").set_index("StudyInstanceUID")["fold"]
    pos_of = {u: i for i, u in enumerate(uids)}
    g_uids = [u for u in gold.index if u in pos_of]
    print(f"gold studies: {len(gold)} labelled, {len(g_uids)} in the cache; "
          f"{sum(folds.get(u, -1) == a.fold for u in g_uids)} in holdout fold {a.fold}")
    idx = np.array([pos_of[u] for u in g_uids])
    Y = gold.loc[g_uids].to_numpy()
    held = np.array([folds.get(u, -1) == a.fold for u in g_uids])

    geom = xview.XviewGeometry.from_manifest(PROJECT / "cache" / "lift3d_manifest", uids, M, ND, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = StudyNetV2(backbone=ck["backbone"], pretrained=False, n_meta=META.shape[-1], use_meta=bool(ck["meta"]),
                       window_mil=bool(ck["window_mil"]), window_head=ck["window_head"],
                       window_topk=int(ck["window_topk"]), window_zsmooth=ck["window_zsmooth"],
                       window_depth=ck["window_depth"], **T.xview_model_kwargs(argparse.Namespace(xview_cfg=cfg))).to(dev)
    load_state_backfilled(model, ck["model"]); model.eval()
    aux = xview.XviewAux(cfg, model, geom, dev, len(TARGETS), 6)
    blk = model.xv_lq
    names = list(blk.anchor_names)
    Q = len(names)
    sigma = blk.log_sigma.detach().exp().cpu().numpy()
    anchor = blk.anchor_mm.detach().cpu().numpy()
    tab = blk.table.cpu().numpy() if cfg.lq == "compartment" else None
    K = a.k_eval

    P = np.zeros((len(idx), len(TARGETS)))
    panels: dict[tuple[int, int], dict] = {}          # (study row, query) -> best window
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
                z = model(imgs, m, mt, xgeo=prep["model"])
            P[b0:b0 + len(sel)] = torch.sigmoid(z.float()).cpu().numpy()
            cap = blk.capture[0]; blk.capture = None
            attn, study, pos, w = cap["attn"].numpy(), cap["study"].numpy(), cap["pos"].numpy(), cap["w"]
            slot, xyz, ok = g.slot.numpy(), g.xyz.numpy(), g.ok.numpy()
            for n in range(len(study)):
                bi, si = int(study[n]), int(slot[n])
                A = attn[bi][:, pos[n] * w:(pos[n] + 1) * w].reshape(Q, K, TOK * TOK)
                mass = A.sum(2)
                for q in range(Q):
                    k = int(mass[q].argmax())
                    key = (b0 + bi, q)
                    if key not in panels or mass[q, k] > panels[key]["mass"]:
                        panels[key] = {"mass": float(mass[q, k]), "slot": SLOT_NAMES[si], "window": k,
                                       "img": imgs_np[bi, si, k, 1].copy(), "heat": A[q, k].reshape(TOK, TOK).copy()}
            print(f"  {min(b0 + 4, len(idx))}/{len(idx)}", flush=True)

    def auc(y, p):
        return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")

    # which query serves finding t (row anchor: t itself; row compartment: its compartment(s) -> first)
    q_of = {t: (t if tab is None else int(np.nonzero(tab[t])[0][0])) for t in range(len(TARGETS))}
    nav, sections = [], []
    summary = {"run": str(a.run_dir), "fold": a.fold, "n_gold": int(len(idx)), "n_held_out": int(held.sum()), "findings": {}}
    for t, tgt in enumerate(TARGETS):
        q = q_of[t]
        y, p = Y[:, t], P[:, t]
        a_all, a_ho = auc(y, p), auc(y[held], p[held])
        summary["findings"][tgt] = {"auc_all57": a_all, "auc_held_out": a_ho, "n_pos": int(y.sum()),
                                    "n_pos_held_out": int(y[held].sum()), "query": names[q], "sigma_mm": float(sigma[q])}
        nav.append(f"<a href='#f{t}'>{html.escape(tgt)}</a>")
        cols = []
        for label, mask in (("POSITIVE (gold says present)", y == 1), ("NEGATIVE (gold says absent)", y == 0)):
            order = [i for i in np.argsort(-p) if mask[i]]
            cards = []
            for i in order:
                e = panels[(i, q)]
                tag = "HELD-OUT" if held[i] else "in-sample"
                cls = "ho" if held[i] else "ins"
                cap_ = (f"p = {p[i]:.2f} · {tag} · fold {folds.get(g_uids[i], -1)} · {e['slot']} w{e['window'] + 1} · "
                        f"{e['mass'] * 100:.0f}% of attention here")
                img = png_b64(e["img"], e["heat"], "", scale=0.5, fmt="JPEG")     # 696 panels: keep the page small
                cards.append(f"<div class='card {cls}'><img src='data:image/jpeg;base64,{img}'>"
                             f"<p class='sub'>{html.escape(cap_)}</p></div>")
            cols.append(f"<div class='col'><h4>{label} — n = {int(mask.sum())}</h4>{''.join(cards)}</div>")
        sections.append(
            f"<section id='f{t}'><h2>{html.escape(tgt)} <span class='meta'>query <b>{html.escape(names[q])}</b> · σ {sigma[q]:.1f} mm · "
            f"anchor U {anchor[q][0]:+.0f} V {anchor[q][1]:+.0f} W {anchor[q][2]:+.0f} mm · gold AUC all-{len(idx)} "
            f"{a_all:.3f} · held-out ({int(held.sum())} studies, {int(y[held].sum())} pos) {a_ho:.3f}</span></h2>"
            f"<div class='two'>{''.join(cols)}</div></section>")
    macro_all = float(np.nanmean([v['auc_all57'] for v in summary['findings'].values()]))
    macro_ho = float(np.nanmean([v['auc_held_out'] for v in summary['findings'].values()]))
    summary.update(macro_auc_all=macro_all, macro_auc_held_out=macro_ho)
    doc = f"""<!doctype html><html><head><meta charset='utf-8'><title>Gold studies — where {html.escape(a.run_dir.name)} looks</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;background:#fafafa;color:#222}}h1{{font-size:20px}}h2{{font-size:16px;margin:26px 0 6px;border-top:1px solid #ccc;padding-top:14px}}
.meta{{font-weight:normal;font-size:12px;color:#555}}nav a{{margin-right:10px;font-size:13px}}.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.col h4{{font-size:13px;margin:6px 0}}.card{{display:inline-block;width:300px;vertical-align:top;margin:0 6px 8px 0;background:#fff;border:1px solid #ddd;border-radius:6px;padding:4px}}
.card img{{width:100%}}.sub{{font-size:11px;color:#444;margin:3px 0}}.card.ho{{border-color:#2a7}}p.lead{{max-width:1000px;font-size:13px}}
body.hoonly .card.ins{{display:none}}</style></head><body>
<h1>Gold studies (radiologist image reads): where the anchored queries look — <code>{html.escape(str(a.run_dir))}</code> fold {a.fold}</h1>
<p class='lead'>Every gold study, every finding, positives and negatives, sorted by the model's predicted probability. Each image: the single
window (series × 3-slice triplet) that receives the most attention from that finding's query, with the attention blended in (red → yellow).
<b>Green border = HELD-OUT</b> ({int(held.sum())} studies in fold {a.fold}); the others were in this fold-model's training set with gold weight 3, so
their predictions are fit, not generalisation. Gold macro AUC: all {len(idx)} = <b>{macro_all:.3f}</b>, held-out only = <b>{macro_ho:.3f}</b>
(the held-out number rests on very few studies; do not rank models on it).
<label><input type='checkbox' onclick="document.body.classList.toggle('hoonly',this.checked)"> show held-out only</label></p>
<nav>{' '.join(nav)}</nav>{''.join(sections)}</body></html>"""
    a.out.write_text(doc)
    (fdir / "gold_attention_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "findings"}))
    for tgt, v in summary["findings"].items():
        print(f"  {tgt:17s} all {v['auc_all57']:.3f} (pos {v['n_pos']:2d})  held-out {v['auc_held_out']:.3f} (pos {v['n_pos_held_out']})")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
