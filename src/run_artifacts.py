"""Capture holdout predictions and checkpoints from the kernel's `main()`.

Ours, not the kernel's. The notebook's `main()` holds the val-optimal state in a local
variable, predicts the test split with it and returns — so a completed run leaves scores
in a log and nothing per-study to inspect. `CLAUDE.md` requires every scored run to be
registered with per-entity predictions, so this installs recorders on the pipeline module
rather than editing the reproduced code.

`main()` resolves `predict` and `macro_auc` in its own module namespace at call time, so
rebinding `pipeline.predict` / `pipeline.macro_auc` intercepts them without touching
`rsna_baseline`. Each epoch main() does, in order:

    pv = predict(model, ..., va, ..., img)      <- the holdout, the largest index set
    d  = macro_auc(yv, pv)                      <- the number selection reads
    [g_auc = macro_auc(gold_y, predict(..., gi, ...))]   <- 11 studies, reported only

so pairing "the most recent predict" with "the next macro_auc" recovers (epoch, config,
holdout predictions, score). The best-scoring epoch per configuration is kept, keyed by
the image size main() passes, which is what distinguishes the r224 and r336 arms.

Usage (entry script, before pipeline.run()):

    import run_artifacts
    rec = run_artifacts.install(pipeline, Path("."))
    pipeline.run()
    rec.write(truth=..., study_ids=...)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class Recorder:
    """Keeps the val-optimal holdout predictions for each configuration."""

    def __init__(self, pipeline, outdir: Path):
        self.pipeline = pipeline
        self.outdir = Path(outdir)
        self._last: tuple | None = None          # (idx, preds, img_size) of the last predict
        self._n_holdout = 0                      # the biggest index set seen == the holdout
        self.best: dict[int, dict] = {}          # img_size -> {score, idx, preds, epoch}
        self._epoch: dict[int, int] = {}

        # The index sets above are positions into the training cache's study list, which
        # is also a local of main(); the same rebinding trick recovers it.
        self.train_studies: list | None = None

        self._orig_predict = pipeline.predict
        self._orig_macro_auc = pipeline.macro_auc
        self._orig_build_cache = pipeline.build_cache
        pipeline.predict = self._predict
        pipeline.macro_auc = self._macro_auc
        pipeline.build_cache = self._build_cache

    def _build_cache(self, slot_map, plane_map, lat_map, tag):
        studies, cache, mask = self._orig_build_cache(slot_map, plane_map, lat_map, tag)
        if str(tag).startswith("train"):
            self.train_studies = list(studies)
        return studies, cache, mask

    def _predict(self, model, cache, mask, idx, dev, img_size=None):
        out = self._orig_predict(model, cache, mask, idx, dev, img_size)
        self._last = (np.asarray(idx), np.asarray(out), img_size)
        self._n_holdout = max(self._n_holdout, len(idx))
        return out

    def _macro_auc(self, y, p):
        score = self._orig_macro_auc(y, p)
        last = self._last
        # Only the holdout call: `p` must be exactly what the last predict returned, and
        # that call must be the large index set rather than the handful of gold studies.
        if last is not None and p is last[1] and len(last[0]) == self._n_holdout:
            idx, preds, img_size = last
            self._epoch[img_size] = self._epoch.get(img_size, 0) + 1
            prev = self.best.get(img_size)
            if prev is None or score > prev["score"]:
                self.best[img_size] = {"score": float(score), "idx": idx.copy(),
                                       "preds": preds.copy(), "truth": np.asarray(y).copy(),
                                       "epoch": self._epoch[img_size]}
        return score

    def restore(self) -> None:
        self.pipeline.predict = self._orig_predict
        self.pipeline.macro_auc = self._orig_macro_auc
        self.pipeline.build_cache = self._orig_build_cache

    def write(self, targets, study_ids=None, fold_of=None) -> dict:
        """Write preds_val.csv per configuration; return {config_name: summary}."""
        self.outdir.mkdir(parents=True, exist_ok=True)
        study_ids = self.train_studies if study_ids is None else study_ids
        if study_ids is None:
            raise RuntimeError("no training study list was captured; did main() run?")
        written = {}
        for img_size, b in sorted(self.best.items()):
            ids = [study_ids[i] for i in b["idx"]]
            df = pd.DataFrame({"StudyInstanceUID": ids})
            df["fold"] = [fold_of.get(s, -1) if fold_of else -1 for s in ids]
            for j, t in enumerate(targets):
                df[f"pred__{t}"] = b["preds"][:, j]
            for j, t in enumerate(targets):
                df[f"true__{t}"] = b["truth"][:, j]
            name = f"r{img_size}"
            df.to_csv(self.outdir / f"preds_val_{name}.csv", index=False)
            written[name] = {"best_epoch": b["epoch"], "best_holdout": b["score"],
                             "n_holdout": len(ids)}
        (self.outdir / "recorder.json").write_text(json.dumps(written, indent=1))
        return written


def install(pipeline, outdir) -> Recorder:
    return Recorder(pipeline, outdir)
