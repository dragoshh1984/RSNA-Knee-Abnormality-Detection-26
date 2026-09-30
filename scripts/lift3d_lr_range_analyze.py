"""Re-read an LR range test (`train_lift3d_folds.py --lr-range`) with a noise-robust estimator.

Why: the trainer's built-in rule failed on the first tamaraw sweep (2026-09-13).
- "Steepest descent" landed in the first ~20 steps, where the bias-corrected EMA (beta 0.98, ~50-step time
  constant) is still warming up.
- The EMA-loss minimum sat at the top of the sweep (lr 0.069 of 0.1) on a plateau where the gradient norm had
  fallen ~3x. That is predictions settling toward the label prior, not a learning optimum, so "min / 10" was
  meaningless.

Estimator (all on raw per-step losses, batch 16):
  1. drop the first `--skip` steps (EMA/optimizer warm-up);
  2. smooth the raw loss with a centred moving average (`--window` steps);
  3. slope = d(smoothed loss)/d(log10 lr) by a local linear fit over ±`--half` steps;
  4. instability onset = first step where the smoothed loss rises more than `--rise` above its running minimum
     OR the local mean gradient norm exceeds `--gn-spike` x the running median;
  5. steepest descent = most negative slope between `--skip` and the onset;
  6. suggested max_lr = the highest lr still safely below the onset: min(onset_lr / 2, 3 x steepest_lr),
     but never below steepest_lr.
Also reported: the gradient-norm ratio (last 50 steps / steps before onset), which flags the collapse plateau.

Usage:  uv run python scripts/lift3d_lr_range_analyze.py outputs/lift3d/lr_range_tamaraw.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")[: len(x)]


def analyse(rows: list[dict], skip: int, window: int, half: int, rise: float, gn_spike: float) -> dict:
    lr = np.array([r["lr"] for r in rows])
    loss = np.array([r["loss"] for r in rows])
    gn_raw = np.array([r["gnorm"] for r in rows], dtype=float)
    n = len(rows)
    # fp16 GradScaler steps with overflow report an inf/nan pre-clip norm: count them, treat the first one
    # after warm-up as an instability signal, and interpolate them out of the smoothed norm curve.
    nonfinite = ~np.isfinite(gn_raw)
    gn = gn_raw.copy()
    if nonfinite.any() and (~nonfinite).any():
        gn[nonfinite] = np.interp(np.flatnonzero(nonfinite), np.flatnonzero(~nonfinite), gn_raw[~nonfinite])
    sm = moving_average(loss, window)
    gsm = moving_average(gn, 21)
    llr = np.log10(lr)
    slope = np.full(n, np.nan)
    for i in range(skip, n):
        a, b = max(skip, i - half), min(n, i + half + 1)
        if b - a >= 5:
            slope[i] = np.polyfit(llr[a:b], sm[a:b], 1)[0]
    onset, run_min = None, np.inf
    for i in range(skip, n):
        run_min = min(run_min, sm[i])
        med = float(np.median(gsm[skip:i + 1]))
        if i > skip + half and (sm[i] > run_min + rise or gsm[i] > gn_spike * med or nonfinite[i]):
            onset = i
            break
    end = onset if onset is not None else n
    seg = np.arange(skip, end)
    steep = int(seg[np.nanargmin(slope[seg])]) if len(seg) else None
    lr_steep = float(lr[steep]) if steep is not None else None
    lr_onset = float(lr[onset]) if onset is not None else None
    if lr_steep is None:
        suggested, rule = None, "undefined"
    elif lr_onset is None:
        suggested, rule = 3 * lr_steep, "3 x steepest (no instability inside the sweep)"
    else:
        suggested = max(lr_steep, min(lr_onset / 2, 3 * lr_steep))
        rule = "max(steepest, min(onset/2, 3 x steepest))"
    pre = gn[skip:end] if end > skip else gn
    return {"steps": n, "skip": skip, "window": window,
            "lr_steepest": lr_steep, "slope_at_steepest_per_decade": float(slope[steep]) if steep is not None else None,
            "lr_instability_onset": lr_onset, "onset_step": onset,
            "suggested_max_lr": suggested, "rule": rule,
            "smoothed_loss_min": float(sm[skip:].min()), "lr_at_smoothed_min": float(lr[skip + int(np.argmin(sm[skip:]))]),
            "gnorm_ratio_last50_vs_pre_onset": float(gn[-50:].mean() / max(pre.mean(), 1e-12)),
            "_curves": {"lr": lr, "loss": loss, "sm": sm, "gsm": gsm}}


def plot(path: Path, res: dict, title: str) -> None:
    c = res["_curves"]
    W, H, pl, pr, pt, pb = 900, 560, 70, 70, 40, 60
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x = np.log10(c["lr"])
    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(np.percentile(c["loss"], 2)), float(np.percentile(c["loss"], 98))
    g0, g1 = 0.0, float(np.percentile(c["gsm"], 99)) * 1.1
    fx = lambda v: pl + (v - x0) / (x1 - x0) * (W - pl - pr)  # noqa: E731
    fy = lambda v: pt + (1 - (min(max(v, y0), y1) - y0) / max(y1 - y0, 1e-9)) * (H - pt - pb)  # noqa: E731
    fg = lambda v: pt + (1 - (min(max(v, g0), g1) - g0) / max(g1 - g0, 1e-9)) * (H - pt - pb)  # noqa: E731
    d.rectangle([pl, pt, W - pr, H - pb], outline=(120, 120, 120))
    for e in range(int(math.ceil(x0)), int(math.floor(x1)) + 1):
        d.line([fx(e), pt, fx(e), H - pb], fill=(228, 228, 228))
        d.text((fx(e) - 12, H - pb + 6), f"1e{e}", fill=(60, 60, 60))
    for i in range(5):
        v = y0 + i * (y1 - y0) / 4
        d.text((6, fy(v) - 6), f"{v:.3f}", fill=(30, 80, 200))
        gv = g0 + i * (g1 - g0) / 4
        d.text((W - pr + 6, fg(gv) - 6), f"{gv:.2f}", fill=(200, 110, 0))
    d.line([(fx(a), fy(b)) for a, b in zip(x, c["loss"])], fill=(185, 200, 235), width=1)
    d.line([(fx(a), fy(b)) for a, b in zip(x, c["sm"])], fill=(30, 80, 200), width=3)
    d.line([(fx(a), fg(b)) for a, b in zip(x, c["gsm"])], fill=(230, 140, 20), width=2)
    marks = [("steepest", res["lr_steepest"], (200, 40, 40)), ("instability", res["lr_instability_onset"], (120, 0, 160)),
             ("suggested", res["suggested_max_lr"], (0, 0, 0))]
    for i, (name, v, col) in enumerate(marks):
        if v:
            d.line([fx(np.log10(v)), pt, fx(np.log10(v)), H - pb], fill=col, width=2)
            d.text((fx(np.log10(v)) + 4, pt + 4 + 14 * i), f"{name} {v:.1e}", fill=col)
    d.text((pl, 12), title, fill=(0, 0, 0))
    d.text((pl, H - 34), "blue: raw loss (faint) / moving average (bold, left axis)   orange: grad-norm moving average (right axis)",
           fill=(0, 0, 0))
    d.text((pl, H - 18), f"rule: {res['rule']};  grad-norm last 50 / pre-onset = {res['gnorm_ratio_last50_vs_pre_onset']:.2f}",
           fill=(0, 0, 0))
    img.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=Path)
    ap.add_argument("--skip", type=int, default=60)
    ap.add_argument("--window", type=int, default=41)
    ap.add_argument("--half", type=int, default=20)
    ap.add_argument("--rise", type=float, default=0.015)
    ap.add_argument("--gn-spike", type=float, default=3.0)
    ap.add_argument("--sensitivity", action="store_true",
                    help="also run the 5 standard estimator settings and write median_suggested_max_lr")
    args = ap.parse_args()
    blob = json.loads(args.json_path.read_text())
    res = analyse(blob["rows"], args.skip, args.window, args.half, args.rise, args.gn_spike)
    s = blob["summary"]
    name = s["name"]
    out_png = args.json_path.with_name(f"lr_range_{name}_analysis.png")
    plot(out_png, res, f"LR range re-analysis - {name} ({s['arm']}), {res['steps']} steps, batch {s['batch']}")
    res.pop("_curves")
    res["builtin_rule_choice"] = s["chosen_max_lr"]
    if args.sensitivity:
        # The 5 estimator settings used for the tamaraw / quoll choice (2026-09-13); the chosen lr is their median.
        settings = [(60, 41, 20, 0.015, 3.0), (60, 41, 20, 0.025, 3.0), (60, 61, 30, 0.015, 3.0),
                    (60, 61, 30, 0.025, 4.0), (80, 81, 40, 0.02, 3.0)]
        runs = []
        for sk, wi, ha, ri, gs in settings:
            r = analyse(blob["rows"], sk, wi, ha, ri, gs)
            runs.append({"skip": sk, "window": wi, "half": ha, "rise": ri, "gn_spike": gs,
                         "lr_steepest": r["lr_steepest"], "lr_instability_onset": r["lr_instability_onset"],
                         "suggested_max_lr": r["suggested_max_lr"]})
        sug = [x["suggested_max_lr"] for x in runs if x["suggested_max_lr"]]
        res["sensitivity"] = runs
        res["median_suggested_max_lr"] = float(np.median(sug)) if sug else None
    args.json_path.with_name(f"lr_range_{name}_analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
