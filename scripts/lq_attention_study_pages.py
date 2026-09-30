"""Per-study attention viewer for an anchored-query run on the GOLD studies: one HTML page per study, and an index.

Study page: for each of the 12 findings -> every series (section) the study has, ordered by the attention that
finding's query put on it -> every window the model read (k_eval triplets, centre slice shown), ordered by attention,
with the query's attention drawn over the 24x24 token grid. Header per finding: predicted p, gold label, held-out
or in-sample (fold), the query's learned sigma. Images are the model's own inputs: the 336 px cache crops, mirrored
to a left knee for right knees.

Each slice is embedded ONCE (a study has k_eval x n_series of them) and every finding's panel is drawn from it on a
canvas with that finding's attention, quantised to bytes -- otherwise the same image would be repeated 12 times and
a page would run to ~11 MB. Panels render lazily as they scroll into view.

  uv run python scripts/lq_attention_study_pages.py models/bharal-cls --fold 0 --out-dir docs/query_attention_gold_bharal_cls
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
from PIL import Image  # noqa: E402

import train_v2_folds as T  # noqa: E402
from lq_common import load_state_backfilled  # noqa: E402
from dualstage import xview  # noqa: E402
from dualstage.v2data import load_triplets  # noqa: E402
from dualstage.v2model import StudyNetV2  # noqa: E402
from lq_attention_viz import SLOT_NAMES, TOK  # noqa: E402
from rsna_baseline.config import TARGETS  # noqa: E402
from xview_step0_check import load_real  # noqa: E402

CSS = """body{font-family:system-ui,sans-serif;margin:18px;background:#fafafa;color:#222}h1{font-size:19px}
h2{font-size:16px;margin:26px 0 4px;border-top:2px solid #bbb;padding-top:12px}
h3{font-size:12px;margin:10px 0 3px;color:#333;font-weight:600}
.meta{font-weight:normal;font-size:12px;color:#555}nav{position:sticky;top:0;background:#fafafa;padding:6px 0;border-bottom:1px solid #ddd;z-index:9}
nav a{margin-right:9px;font-size:13px}.row{white-space:nowrap;overflow-x:auto;padding-bottom:6px}
.win{display:inline-block;width:240px;vertical-align:top;margin-right:6px;background:#fff;border:1px solid #ddd;border-radius:5px;padding:3px}
.win canvas{width:100%;display:block;background:#000}.win.cmp{width:200px}.sub{font-size:11px;color:#444;margin:2px 0}
.pos{color:#a00;font-weight:bold}.neg{color:#070}.ho{background:#dfe;padding:1px 5px;border-radius:4px}.ins{background:#eee;padding:1px 5px;border-radius:4px}
table{border-collapse:collapse;font-size:12px;background:#fff}td,th{border:1px solid #ccc;padding:3px 6px}th{background:#f0f0f0}
p.lead{max-width:1000px;font-size:13px}td.p{color:#a00;font-weight:bold}.ctrl{font-size:12px;margin:6px 0}"""

JS = """
const IMGS = {}, TOK = 24;
function heatDraw(cv, key, bytes, alpha) {
  const img = IMGS[key]; if (!img || !img.complete) { img.addEventListener('load', () => heatDraw(cv, key, bytes, alpha)); return; }
  const W = cv.width, H = cv.height, ctx = cv.getContext('2d');
  ctx.drawImage(img, 0, 0, W, H);
  const cell = W / TOK, mx = Math.max(...bytes) || 1;
  for (let r = 0; r < TOK; r++) for (let c = 0; c < TOK; c++) {
    const v = bytes[r * TOK + c] / mx; if (v <= 0.02) continue;
    ctx.fillStyle = `rgba(255,${Math.round(255 * Math.max(0, Math.min(1, v * 1.6 - 0.3)))},0,${(alpha * v).toFixed(3)})`;
    ctx.fillRect(c * cell, r * cell, cell + 0.5, cell + 0.5);
  }
}
const io_ = new IntersectionObserver((es) => es.forEach(e => {
  if (!e.isIntersecting || e.target.dataset.done) return;
  e.target.dataset.done = 1;
  heatDraw(e.target, e.target.dataset.k, Uint8Array.from(atob(e.target.dataset.a), c => c.charCodeAt(0)),
           parseFloat(document.getElementById('alpha').value));
}), {rootMargin: '400px'});
function boot() {
  for (const [k, src] of Object.entries(SLICES)) { const im = new Image(); im.src = 'data:image/jpeg;base64,' + src; IMGS[k] = im; }
  document.querySelectorAll('canvas.p').forEach(c => io_.observe(c));
  document.getElementById('alpha').addEventListener('input', () => document.querySelectorAll('canvas.p').forEach(c => {
    delete c.dataset.done; io_.unobserve(c); io_.observe(c);
  }));
}
"""


def jpeg_b64(a: np.ndarray, quality: int = 80) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--k-eval", type=int, default=6)
    ap.add_argument("--px", type=int, default=224, help="stored slice size (the model sees 336)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    fdir = a.run_dir / f"fold{a.fold}"
    ck = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
    cfg = xview.XviewConfig(**ck["xview"])
    if cfg.lq not in ("anchor", "compartment"):
        raise SystemExit("needs an anchored row (anchor / compartment)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, uids, C, M, ND, META = load_real()
    train = pd.read_csv(PROJECT / "data" / "train.csv")
    gold = train.set_index("StudyInstanceUID")[TARGETS]
    gold = gold[gold.notna().all(axis=1)].astype(int)
    folds = pd.read_csv(PROJECT / "cache" / "folds_k5_reporthash.csv").set_index("StudyInstanceUID")["fold"]
    pos_of = {u: i for i, u in enumerate(uids)}
    g_uids = [u for u in gold.index if u in pos_of]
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
    q_of = {t: (t if tab is None else int(np.nonzero(tab[t])[0][0])) for t in range(len(TARGETS))}
    K = a.k_eval
    P_all = np.zeros((len(idx), len(TARGETS)))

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
            P = torch.sigmoid(z.float()).cpu().numpy(); P_all[b0:b0 + len(sel)] = P
            cap = blk.capture[0]; blk.capture = None
            attn, study, pos, w = cap["attn"].numpy(), cap["study"].numpy(), cap["pos"].numpy(), cap["w"]
            slot = g.slot.numpy()
            for bi in range(len(sel)):
                i = b0 + bi
                uid = g_uids[i]
                series = [(int(slot[n]), attn[bi][:, pos[n] * w:(pos[n] + 1) * w].reshape(Q, K, TOK * TOK))
                          for n in range(len(study)) if study[n] == bi]
                slices = {}                                     # "slot_window" -> jpeg, embedded once
                for si, _ in series:
                    for k in range(K):
                        im = Image.fromarray(imgs_np[bi, si, k, 1]).resize((a.px, a.px), Image.BILINEAR)
                        slices[f"{si}_{k}"] = jpeg_b64(np.asarray(im))
                tag = (f"<span class='ho'>HELD-OUT (fold {a.fold})</span>" if held[i]
                       else f"<span class='ins'>in-sample (fold {folds.get(uid, -1)})</span>")
                nav = " ".join(f"<a href='#cmp'>compare</a>" if t == 0 else "" for t in [0]) + " " + \
                      " ".join(f"<a href='#f{t}'>{html.escape(x)}</a>" for t, x in enumerate(TARGETS))
                # "compare" strip: all 12 findings' attention on ONE slice, so the differences between queries are
                # visible directly (the per-finding sections below each repeat the same slices).
                cmp_cards = []
                ser_by_slot = {si: A for si, A in series}
                tot = np.zeros((len(series), K))
                for r, (si, A) in enumerate(series):
                    tot[r] = A.sum((0, 2))
                r_, k_ = np.unravel_index(int(tot.argmax()), tot.shape)
                cmp_slot = series[r_][0]
                for t, tgt in enumerate(TARGETS):
                    q = q_of[t]
                    heat = ser_by_slot[cmp_slot][q, k_]
                    b = base64.b64encode((heat / max(heat.max(), 1e-12) * 255).astype(np.uint8).tobytes()).decode()
                    mark = "pos" if Y[i, t] else "neg"
                    cmp_cards.append(
                        f"<div class='win cmp'><canvas class='p' width='{a.px}' height='{a.px}' data-k='{cmp_slot}_{k_}' data-a='{b}'></canvas>"
                        f"<p class='sub'><span class='{mark}'>{html.escape(tgt)}</span> p={P[bi, t]:.2f} · "
                        f"{heat.sum() * 100:.1f}% here · σ {sigma[q]:.0f} mm</p></div>")
                cmp_sec = (f"<section id='cmp'><h2>All 12 findings on the SAME slice <span class='meta'>"
                           f"{html.escape(SLOT_NAMES[cmp_slot])} window {k_ + 1}/{K} — the most attended window of this study. "
                           f"Each panel is a different finding's query on identical pixels: the overlays differ, the image does not.</span></h2>"
                           f"<div class='row'>{''.join(cmp_cards)}</div></section>")
                secs = [cmp_sec]
                for t, tgt in enumerate(TARGETS):
                    q = q_of[t]
                    lab = ("<span class='pos'>gold POSITIVE</span>" if Y[i, t] else "<span class='neg'>gold negative</span>")
                    blocks = []
                    for si, A in sorted(series, key=lambda s_: -float(s_[1][q].sum())):
                        smass = float(A[q].sum())
                        for k in sorted(range(K), key=lambda k_: -float(A[q, k_].sum())):
                            wm = float(A[q, k].sum())
                            heat = A[q, k]
                            b = base64.b64encode((heat / max(heat.max(), 1e-12) * 255).astype(np.uint8).tobytes()).decode()
                            blocks.append(
                                f"<div class='win'><canvas class='p' width='{a.px}' height='{a.px}' data-k='{si}_{k}' data-a='{b}'></canvas>"
                                f"<p class='sub'>w{k + 1}/{K} · {wm * 100:.1f}% · peak {heat.max() * 100:.1f}%</p></div>")
                        blocks.append(f"@@{SLOT_NAMES[si]}|{smass * 100:.0f}")
                    # regroup: headers were appended after each series' cards
                    out, buf = [], []
                    for b_ in blocks:
                        if b_.startswith("@@"):
                            nm, ms = b_[2:].split("|")
                            out.append(f"<h3>{html.escape(nm)} — {ms}% of this query's attention</h3><div class='row'>{''.join(buf)}</div>")
                            buf = []
                        else:
                            buf.append(b_)
                    secs.append(
                        f"<section id='f{t}'><h2>{html.escape(tgt)} <span class='meta'>p = <b>{P[bi, t]:.2f}</b> · {lab} · "
                        f"query {html.escape(names[q])} · σ {sigma[q]:.1f} mm · anchor U{anchor[q][0]:+.0f} V{anchor[q][1]:+.0f} W{anchor[q][2]:+.0f}</span></h2>"
                        f"{''.join(out)}</section>")
                page = (f"<!doctype html><html><head><meta charset='utf-8'><title>{uid[-12:]} — attention</title><style>{CSS}</style></head><body>"
                        f"<h1>Study {html.escape(uid)} {tag} · <a href='index.html'>index</a></h1>"
                        f"<p class='lead'>Per finding: every series this study has, ordered by how much of that finding's query attention it received; "
                        f"inside a series, the {K} windows the model read (centre slice of each 3-slice triplet), most attended first. Attention is drawn "
                        f"red → yellow over the 24×24 token grid, normalised per window; percentages are shares of that query's attention over the whole study, "
                        f"and “peak” is the single strongest token in that window.</p>"
                        f"<p class='ctrl'>overlay opacity <input id='alpha' type='range' min='0' max='1' step='0.05' value='0.65'></p>"
                        f"<nav>{nav}</nav>{''.join(secs)}"
                        f"<script>const SLICES={json.dumps(slices)};{JS}boot();</script></body></html>")
                (a.out_dir / f"{uid}.html").write_text(page)
            print(f"  {min(b0 + 4, len(idx))}/{len(idx)}", flush=True)

    order = sorted(range(len(g_uids)), key=lambda i: (not held[i], g_uids[i]))
    head = "<tr><th>study</th><th>split</th>" + "".join(f"<th>{html.escape(t[:9])}</th>" for t in TARGETS) + "</tr>"
    rows = []
    for i in order:
        uid = g_uids[i]
        cells = "".join(f"<td class='{'p' if Y[i, t] else ''}'>{'+' if Y[i, t] else '·'} {P_all[i, t]:.2f}</td>"
                        for t in range(len(TARGETS)))
        tag = "<span class='ho'>held-out</span>" if held[i] else f"<span class='ins'>in-sample f{folds.get(uid, -1)}</span>"
        rows.append(f"<tr><td><a href='{uid}.html'>{uid[-16:]}</a></td><td>{tag}</td>{cells}</tr>")
    (a.out_dir / "index.html").write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Gold studies — attention viewer</title><style>{CSS}</style></head><body>"
        f"<h1>Gold studies — attention viewer for <code>{html.escape(str(a.run_dir))}</code> fold {a.fold}</h1>"
        f"<p class='lead'>{len(g_uids)} radiologist-read studies, {int(held.sum())} of them held out of this fold-model's training (the rest were trained on, "
        f"with gold weight 3, so their predictions are fit rather than generalisation). Cells: gold label (+ = present, bold red) and the model's predicted "
        f"probability. Click a study to see, for every finding, every series and every window with the query's attention drawn on it.</p>"
        f"<table>{head}{''.join(rows)}</table></body></html>")
    print(f"-> {a.out_dir}/index.html ({len(g_uids)} study pages)")


if __name__ == "__main__":
    main()
