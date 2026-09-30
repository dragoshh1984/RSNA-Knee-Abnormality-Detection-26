"""Self-contained `report.html` for a lift3d training run, built from its incremental JSONL.

Reads, per fold found in the run directory (degrades gracefully when a file is missing):
  fold{k}_curve.jsonl   one row per epoch: epoch, loss, val_loss, holdout, train, lr, sec,
                        pred_std, nonfinite_preds, skipped_steps
  fold{k}_steps.jsonl   one row per step: step, epoch, loss, gnorm (pre-clip), clipped, lr,
                        g__<group> (pre-clip grad norm per module group), uw__<group> (applied
                        update / weight norm, every N steps)
  fold{k}_meta.json     params, n_train, n_val, init_loss, init_loss_expected, arch (traced leaf
                        modules in execution order: name, type, out_shape, n_params), probes (forensics)

Tier 0 (verdict banner, header, loss train/val, AUC with checkpoint marker, overfit gap, pre-clip
gradient norm with clip line + hit rate, NaN log) and the Tier-1 panels the logs support
(per-group gradient heatmap, update/weight ratio per group, LR, prediction-std, traced architecture).
Not implemented (stated on the page): per-example loss panels, fixed-example evolution, activation
stats, per-head trunk-gradient share (single-head nets).

Plots are drawn by a ~150-line inline canvas plotter: no CDN, no external files.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path


def _jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                    # a crash can leave a torn last line
    # --resume can leave duplicate epochs: keep the last occurrence
    if out and "epoch" in out[0] and "step" not in out[0]:
        by = {r["epoch"]: r for r in out}
        out = [by[e] for e in sorted(by)]
    return out


def verdict(curve: list[dict], steps: list[dict], meta: dict) -> tuple[str, list[str]]:
    red, amber = [], []
    nonfinite = sum(r.get("nonfinite_preds", 0) for r in curve) + sum(r.get("skipped_steps", 0) for r in curve)
    def bad_loss(r: dict) -> bool:
        # A skipped non-finite step is logged with "loss": null (margay trainer) or flagged "nonfinite"; both count
        # as non-finite. A row without a loss key is not a loss event.
        if r.get("nonfinite"):
            return True
        if "loss" not in r:
            return False
        v = r["loss"]
        try:
            return v is None or not math.isfinite(float(v))
        except (TypeError, ValueError):
            return True

    if any(bad_loss(r) for r in steps) or nonfinite:
        red.append(f"non-finite loss/predictions ({nonfinite} events)")
    il, ie = meta.get("init_loss"), meta.get("init_loss_expected")
    if il is not None and ie:
        if abs(il - ie) / ie > 0.2:
            red.append(f"loss at init {il:.4f} is >20% off its analytic expectation {ie:.4f}")
    groups = sorted({k[3:] for r in steps for k in r if k.startswith("g__")})
    for g in groups:
        if all((r.get("g__" + g) or 0.0) == 0.0 for r in steps):
            red.append(f"group '{g}' received zero gradient for the whole run")
    if curve and max(r["holdout"] for r in curve) <= 0.5:
        red.append("validation AUC never beat 0.5")
    if steps:
        hit = sum(bool(r.get("clipped")) for r in steps) / len(steps)
        if hit > 0.3:
            amber.append(f"clip hit-rate {hit:.0%} > 30%")
        for g in groups:
            vals = sorted(r["uw__" + g] for r in steps if r.get("uw__" + g))
            if vals:
                med = vals[len(vals) // 2]
                if not (1e-4 <= med <= 1e-2):
                    amber.append(f"update/weight ratio of '{g}' median {med:.1e} outside [1e-4, 1e-2]")
    if curve:
        best = max(curve, key=lambda r: r["holdout"])
        last = curve[-1]["epoch"]
        if best["epoch"] == last:
            amber.append(f"best val at the LAST epoch ({last}) - horizon may be too short")
        if best["epoch"] <= max(1, last // 3) and last >= 9:
            gap_best = (best.get("train") or 0) - best["holdout"]
            gap_last = (curve[-1].get("train") or 0) - curve[-1]["holdout"]
            if gap_last > gap_best + 0.02:
                amber.append(f"best epoch {best['epoch']} in the first third while the train-val gap grew "
                             f"({gap_best:+.3f} -> {gap_last:+.3f})")
    level = "RED" if red else ("AMBER" if amber else "GREEN")
    return level, red + amber


_JS = r"""
function ema(a, span){const k=2/(span+1);let m=null;return a.map(v=>{if(v==null||!isFinite(v))return m;m=(m==null)?v:m+k*(v-m);return m;});}
function chart(id, series, o){
  const c=document.getElementById(id); if(!c) return; const dpr=window.devicePixelRatio||1;
  const W=c.clientWidth, H=c.clientHeight; c.width=W*dpr; c.height=H*dpr; const g=c.getContext('2d'); g.scale(dpr,dpr);
  const css=getComputedStyle(document.documentElement); const fg=css.getPropertyValue('--fg'), mu=css.getPropertyValue('--muted');
  let xs=[], ys=[]; series.forEach(s=>s.x.forEach((x,i)=>{const y=s.y[i]; if(y!=null&&isFinite(y)&&(!o.logy||y>0)){xs.push(x);ys.push(y);}}));
  (o.hlines||[]).forEach(h=>ys.push(h.y));
  if(!xs.length){g.fillStyle=mu;g.fillText('no data',10,20);return;}
  let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  if(o.logy){y0=Math.log10(y0);y1=Math.log10(y1);} if(y1===y0){y1+=1e-9;y0-=1e-9;} if(x1===x0)x1+=1;
  const pl=52,pr=10,pt=10,pb=24, fx=x=>pl+(x-x0)/(x1-x0)*(W-pl-pr), fy=y=>{const v=o.logy?Math.log10(y):y;return pt+(1-(v-y0)/(y1-y0))*(H-pt-pb);};
  g.strokeStyle=mu; g.globalAlpha=0.35; g.beginPath(); for(let i=0;i<=4;i++){const yy=pt+i*(H-pt-pb)/4; g.moveTo(pl,yy); g.lineTo(W-pr,yy);} g.stroke(); g.globalAlpha=1;
  g.fillStyle=mu; g.font='10px system-ui';
  for(let i=0;i<=4;i++){const v=y1-i*(y1-y0)/4; const lab=o.logy?Math.pow(10,v).toExponential(1):(Math.abs(v)<0.01&&v!==0?v.toExponential(1):v.toFixed(3)); g.fillText(lab,2,pt+i*(H-pt-pb)/4+3);}
  g.fillText(o.xlabel||'',W/2-20,H-6); g.fillText(x0.toFixed(0),pl,H-6); g.fillText(x1.toFixed(0),W-pr-24,H-6);
  (o.vlines||[]).forEach(v=>{g.strokeStyle=v.color;g.setLineDash([4,3]);g.beginPath();g.moveTo(fx(v.x),pt);g.lineTo(fx(v.x),H-pb);g.stroke();g.setLineDash([]);g.fillStyle=v.color;g.fillText(v.label||'',fx(v.x)+3,pt+10);});
  (o.hlines||[]).forEach(h=>{g.strokeStyle=h.color;g.setLineDash([2,2]);g.beginPath();g.moveTo(pl,fy(h.y));g.lineTo(W-pr,fy(h.y));g.stroke();g.setLineDash([]);});
  series.forEach(s=>{g.strokeStyle=s.color;g.globalAlpha=s.alpha||1;g.lineWidth=s.width||1.5;g.setLineDash(s.dash||[]);g.beginPath();let pen=false;
    s.x.forEach((x,i)=>{const y=s.y[i]; if(y==null||!isFinite(y)||(o.logy&&y<=0)){pen=false;return;} const X=fx(x),Y=fy(y); if(pen)g.lineTo(X,Y); else g.moveTo(X,Y); pen=true;});
    g.stroke(); g.setLineDash([]); g.globalAlpha=1;
    if(s.markers){g.fillStyle=s.color; s.x.forEach((x,i)=>{const y=s.y[i]; if(y!=null&&isFinite(y)){g.beginPath();g.arc(fx(x),fy(y),2.2,0,6.3);g.fill();}});}});
  let lx=pl+6; series.filter(s=>s.label).forEach(s=>{g.fillStyle=s.color;g.fillRect(lx,pt+2,10,3);g.fillStyle=fg;g.fillText(s.label,lx+13,pt+7);lx+=g.measureText(s.label).width+26;});
}
function heat(id, rows, names, xlabel){
  const c=document.getElementById(id); if(!c||!rows.length) return; const dpr=window.devicePixelRatio||1;
  const W=c.clientWidth,H=c.clientHeight; c.width=W*dpr;c.height=H*dpr; const g=c.getContext('2d'); g.scale(dpr,dpr);
  const pl=90, n=rows.length, m=rows[0].length; let lo=Infinity,hi=-Infinity;
  rows.forEach(r=>r.forEach(v=>{if(v>0){const l=Math.log10(v);lo=Math.min(lo,l);hi=Math.max(hi,l);}}));
  const cw=(W-pl)/m, ch=(H-16)/n;
  rows.forEach((r,i)=>{r.forEach((v,j)=>{let t=v>0?(Math.log10(v)-lo)/Math.max(hi-lo,1e-9):0; g.fillStyle=v>0?`hsl(${220-200*t},70%,${20+45*t}%)`:'#000'; g.fillRect(pl+j*cw,i*ch,Math.ceil(cw),Math.ceil(ch));});
    g.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--fg'); g.font='10px system-ui'; g.fillText(names[i],2,i*ch+ch/2+3);});
  g.fillText(`${xlabel}; colour = log10 norm ${lo.toFixed(1)}..${hi.toFixed(1)}; black = 0`,pl,H-3);
}
"""

_CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e4e2dc;--green:#1f8a4c;--amber:#b7791f;--red:#c0392b}
@media (prefers-color-scheme: dark){:root{--bg:#141416;--fg:#ececef;--muted:#9a9aa2;--card:#1d1d20;--line:#2c2c31}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px}
.wrap{max-width:1200px;margin:0 auto} h1{font-size:20px;margin:0 0 6px} h2{font-size:15px;margin:18px 0 6px}
.banner{padding:10px 14px;border-radius:8px;color:#fff;margin:8px 0} .GREEN{background:var(--green)} .AMBER{background:var(--amber)} .RED{background:var(--red)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}
.card h3{font-size:12px;margin:0 0 4px;color:var(--muted);font-weight:600} canvas{width:100%;height:220px;display:block}
table{border-collapse:collapse;font-size:12px} td,th{border-bottom:1px solid var(--line);padding:3px 8px;text-align:left}
.scroll{overflow-x:auto} details{margin:10px 0} code{font-size:12px} .muted{color:var(--muted)}
"""

COLORS = ["#2f6fdf", "#d9480f", "#2b8a3e", "#9c36b5", "#e67700", "#0b7285", "#c2255c", "#5c940d", "#495057"]


def _fold_section(k: int, curve: list[dict], steps: list[dict], meta: dict) -> tuple[str, str]:
    level, rules = verdict(curve, steps, meta)
    best = max(curve, key=lambda r: r["holdout"]) if curve else None
    groups = sorted({kk[3:] for r in steps for kk in r if kk.startswith("g__")})
    uw_groups = sorted({kk[4:] for r in steps for kk in r if kk.startswith("uw__")})
    n_steps = len(steps)
    hit = (sum(bool(r.get("clipped")) for r in steps) / n_steps) if n_steps else float("nan")
    spe = (max(r["step"] for r in steps) / max(1, max(r["epoch"] for r in steps))) if steps else 1
    data = {
        "ep": [r["epoch"] for r in curve], "ep_step": [r["epoch"] * spe for r in curve],
        "val": [r["holdout"] for r in curve], "tr": [r.get("train") for r in curve],
        "vloss": [r.get("val_loss") for r in curve], "tloss_ep": [r.get("loss") for r in curve],
        "pstd": [r.get("pred_std") for r in curve],
        "lstd_mean": [r.get("val_logit_std_mean") for r in curve],
        "lstd_min": [r.get("val_logit_std_min") for r in curve],
        "gn_med": [r.get("gnorm_median") for r in curve],
        "gn_p95": [r.get("gnorm_p95") for r in curve],
        "st": [r["step"] for r in steps], "sloss": [r.get("loss") for r in steps],
        "gn": [r.get("gnorm") for r in steps], "lr": [r.get("lr") for r in steps],
        "g": {g: [r.get("g__" + g) or 0.0 for r in steps] for g in groups},
        "uw": {g: [(r["step"], r["uw__" + g]) for r in steps if r.get("uw__" + g)] for g in uw_groups},
        "best_ep": best["epoch"] if best else None, "clip": meta.get("clip", 5.0),
        # Generic per-epoch diagnostics (xview arms: aux loss scales, neighbour attention mass, residual scale,
        # grad norm into blocks 6-11; hard/typical holdout). Absent keys -> no extra cards, so old runs are unchanged.
        "extra": {kk: [r.get(kk) for r in curve]
                  for kk in sorted({x for r in curve for x in r if x.startswith("xv_") or x in ("hard", "typical")})},
    }
    # heatmap: downsample steps into <= 300 columns (mean per bin)
    cols = max(1, min(300, n_steps))
    heat_rows = []
    for g in groups:
        v = data["g"][g]
        row = []
        for c in range(cols):
            a, b = c * n_steps // cols, max(c * n_steps // cols + 1, (c + 1) * n_steps // cols)
            seg = v[a:b]
            row.append(sum(seg) / len(seg) if seg else 0.0)
        heat_rows.append(row)
    probes = meta.get("probes") or {}
    arch = meta.get("arch") or []
    head = (f"<p class='muted'>params {meta.get('params', '?'):,} · train {meta.get('n_train', '?')} / val "
            f"{meta.get('n_val', '?')} studies · {len(curve)} epochs · {n_steps} steps · clip hit-rate "
            f"{hit:.1%} · init loss {meta.get('init_loss', float('nan')):.4f} vs expected "
            f"{meta.get('init_loss_expected', float('nan')):.4f}</p>") if meta else ""
    best_txt = (f"best val <b>{best['holdout']:.4f}</b> @ epoch {best['epoch']} (train {best.get('train') or float('nan'):.4f}); "
                f"last epoch {curve[-1]['epoch']} val {curve[-1]['holdout']:.4f}") if best else "no epochs logged"
    rules_html = "".join(f"<li>{html.escape(r)}</li>" for r in rules) or "<li>no rule fired</li>"
    arch_rows = "".join(f"<tr><td>{i}</td><td><code>{html.escape(a['name'])}</code></td><td>{html.escape(a['type'])}</td>"
                        f"<td>{html.escape(str(a.get('out_shape')))}</td><td>{a.get('n_params', 0):,}</td></tr>"
                        for i, a in enumerate(arch))
    svg_nodes = []
    for i, a in enumerate(arch[:80]):
        y = 8 + i * 26
        svg_nodes.append(f"<rect x='4' y='{y}' width='330' height='20' rx='4' fill='none' stroke='currentColor' opacity='.5'/>"
                         f"<text x='10' y='{y + 14}' font-size='11' fill='currentColor'>{html.escape(a['name'])} · "
                         f"{html.escape(a['type'])} → {html.escape(str(a.get('out_shape')))}</text>")
        if i:
            svg_nodes.append(f"<line x1='169' y1='{y - 6}' x2='169' y2='{y}' stroke='currentColor' opacity='.5'/>")
    svg = (f"<svg width='340' height='{8 + 26 * min(80, len(arch))}' style='color:var(--fg)'>{''.join(svg_nodes)}</svg>"
           if arch else "<p class='muted'>no traced architecture logged</p>")
    probe_rows = "".join(f"<tr><td>{html.escape(k2)}</td><td><code>{html.escape(json.dumps(v))}</code></td></tr>"
                         for k2, v in probes.items())
    extra_cards = "".join(f"<div class='card'><h3>{html.escape(kk)} (per epoch)</h3><canvas id='x{k}_{i}'></canvas></div>"
                          for i, kk in enumerate(data["extra"]))
    sec = f"""
<h2>Fold {k}</h2>
<div class="banner {level}"><b>{level}</b> — {best_txt}<ul style="margin:4px 0 0 18px">{rules_html}</ul></div>
{head}
<div class="grid">
 <div class="card"><h3>Loss: train per step (raw, faint; EMA span 50 bold) · train epoch mean · val (dashed, markers)</h3><canvas id="loss{k}"></canvas></div>
 <div class="card"><h3>Macro AUC: train (in-epoch, aug on) vs val · dashed rule = selected checkpoint</h3><canvas id="auc{k}"></canvas></div>
 <div class="card"><h3>Overfit gap (train − val AUC)</h3><canvas id="gap{k}"></canvas></div>
 <div class="card"><h3>Global PRE-clip gradient norm (log) · raw + EMA · clip threshold</h3><canvas id="gn{k}"></canvas></div>
 <div class="card"><h3>Learning rate (log)</h3><canvas id="lr{k}"></canvas></div>
 <div class="card"><h3>Val prediction std (mean over labels) — collapse detector</h3><canvas id="pstd{k}"></canvas></div>
 <div class="card"><h3>Val logit spread per label: mean and min of std(logit) — shrinking toward 0 = settling at the label mean</h3><canvas id="lstd{k}"></canvas></div>
 <div class="card"><h3>Epoch pre-clip gradient norm: median and p95 (log)</h3><canvas id="gnep{k}"></canvas></div>
 <div class="card"><h3>Update / weight ratio per group (log; band 1e-4…1e-2)</h3><canvas id="uw{k}"></canvas></div>
</div>
<div class="grid" style="margin-top:12px">{extra_cards}</div>
<div class="card" style="margin-top:12px"><h3>Per-group pre-clip gradient norm (rows = module groups, columns = steps)</h3><canvas id="heat{k}" style="height:{max(80, 22 * len(groups) + 20)}px"></canvas></div>
<details><summary>Forensics probes logged for this fold</summary><div class="scroll"><table>{probe_rows or '<tr><td>none</td></tr>'}</table></div></details>
<details><summary>Architecture (traced by forward hooks on one real batch; functional ops such as reshape/add/topk/grid_sample are not modules and do not appear)</summary>
<div class="grid"><div class="scroll">{svg}</div><div class="scroll"><table><tr><th>#</th><th>module</th><th>type</th><th>output</th><th>params</th></tr>{arch_rows}</table></div></div></details>
<p class="muted">Not implemented in this report: per-example loss panels, fixed-example prediction evolution,
activation statistics, per-head trunk-gradient share (single-head network).</p>
"""
    js = f"""
(function(){{const d={json.dumps(data)}; const C={json.dumps(COLORS)};
chart('loss{k}',[{{x:d.st,y:d.sloss,color:C[0],alpha:.15,width:1}},{{x:d.st,y:ema(d.sloss,50),color:C[0],label:'train (EMA50)'}},
 {{x:d.ep_step,y:d.tloss_ep,color:C[2],label:'train epoch mean',markers:true}},{{x:d.ep_step,y:d.vloss,color:C[1],dash:[5,4],markers:true,label:'val'}}],
 {{logy:true,xlabel:'step',vlines:d.best_ep?[{{x:d.best_ep*(d.ep_step[0]/d.ep[0]),color:C[1],label:'best'}}]:[]}});
chart('auc{k}',[{{x:d.ep,y:d.tr,color:C[0],markers:true,label:'train'}},{{x:d.ep,y:d.val,color:C[1],markers:true,dash:[5,4],label:'val'}}],
 {{xlabel:'epoch',vlines:d.best_ep?[{{x:d.best_ep,color:C[1],label:'best'}}]:[]}});
chart('gap{k}',[{{x:d.ep,y:d.tr.map((t,i)=>t==null?null:t-d.val[i]),color:C[3],markers:true,label:'train-val'}}],{{xlabel:'epoch'}});
chart('gn{k}',[{{x:d.st,y:d.gn,color:C[4],alpha:.2,width:1}},{{x:d.st,y:ema(d.gn,50),color:C[4],label:'pre-clip norm (EMA50)'}}],
 {{logy:true,xlabel:'step',hlines:[{{y:d.clip,color:C[1]}}]}});
chart('lr{k}',[{{x:d.st,y:d.lr,color:C[5],label:'lr'}}],{{logy:true,xlabel:'step'}});
chart('pstd{k}',[{{x:d.ep,y:d.pstd,color:C[6],markers:true,label:'val pred std'}}],{{xlabel:'epoch'}});
chart('lstd{k}',[{{x:d.ep,y:d.lstd_mean,color:C[0],markers:true,label:'mean over labels'}},{{x:d.ep,y:d.lstd_min,color:C[1],markers:true,dash:[5,4],label:'min over labels'}}],
 {{xlabel:'epoch',vlines:d.best_ep?[{{x:d.best_ep,color:C[1],label:'best'}}]:[]}});
chart('gnep{k}',[{{x:d.ep,y:d.gn_med,color:C[4],markers:true,label:'median'}},{{x:d.ep,y:d.gn_p95,color:C[3],markers:true,dash:[5,4],label:'p95'}}],
 {{logy:true,xlabel:'epoch',hlines:[{{y:d.clip,color:C[1]}}]}});
chart('uw{k}',Object.keys(d.uw).map((g,i)=>({{x:d.uw[g].map(p=>p[0]),y:d.uw[g].map(p=>p[1]),color:C[i%C.length],label:g,markers:true}})),
 {{logy:true,xlabel:'step',hlines:[{{y:1e-4,color:'#888'}},{{y:1e-2,color:'#888'}}]}});
heat('heat{k}',{json.dumps(heat_rows)},{json.dumps(groups)},'steps (binned)');
Object.keys(d.extra).forEach((kk,i)=>chart('x{k}_'+i,[{{x:d.ep,y:d.extra[kk],color:C[i%C.length],markers:true,label:kk}}],{{xlabel:'epoch'}}));
}})();"""
    return sec, js


def write_report(run_dir: Path, title: str | None = None) -> Path:
    run_dir = Path(run_dir)
    folds = sorted(int(p.name[4:].split("_")[0]) for p in run_dir.glob("fold*_curve.jsonl"))
    cfg = {}
    for name in ("config.json", "run_config.json"):
        if (run_dir / name).is_file():
            cfg = json.loads((run_dir / name).read_text())
            break
    secs, jss = [], []
    for k in folds:
        meta_p = run_dir / f"fold{k}_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        s, j = _fold_section(k, _jsonl(run_dir / f"fold{k}_curve.jsonl"), _jsonl(run_dir / f"fold{k}_steps.jsonl"), meta)
        secs.append(s); jss.append(j)
    cfg_rows = "".join(f"<tr><td>{html.escape(str(a))}</td><td><code>{html.escape(json.dumps(b))}</code></td></tr>"
                       for a, b in cfg.items())
    page = f"""<title>{html.escape(title or run_dir.name)} run report</title>
<meta charset="utf-8"><style>{_CSS}</style>
<div class="wrap"><h1>{html.escape(title or run_dir.name)}</h1>
<p class="muted">Self-contained report generated from the run's JSONL (lift3d.run_report). Folds: {folds or 'none yet'}.</p>
<details><summary>Run config</summary><div class="scroll"><table>{cfg_rows}</table></div></details>
{''.join(secs) or '<p>No curve files yet.</p>'}
</div><script>{_JS}{''.join(jss)}</script>"""
    out = run_dir / "report.html"
    out.write_text(page)
    return out


if __name__ == "__main__":
    import sys
    print(write_report(Path(sys.argv[1])))
