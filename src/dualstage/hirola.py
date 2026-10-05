"""hirola — fastMRI+ radiologist boxes as patch-level supervision for the window-MIL scorer.

Spec: ``NEXT_STEPS_hirola.md``. fastMRI+ (github.com/microsoft/fastmri-plus, MIT annotations) has
bounding boxes drawn by an MSK radiologist on every slice of 1,172 coronal knee volumes from the
fastMRI single-coil set. Those are IMAGE reads, the label kind the hidden test is scored on, where
ours are report-derived. Stage A pretrains the window-MIL encoder + patch head on them, then the
standard competition recipe starts from those weights via ``train_v2_folds.py --init-from``.

Three decisions are encoded here, each forced by the data:

* **Merged groups where the side is unknowable.** fastMRI carries no laterality, and our model sees
  every knee mirrored to a left-knee convention, so a box cannot be assigned to the medial or the
  lateral head. Medial/Lateral Meniscus and Medial/Lateral OA are supervised as one group each
  through the MAX of the two heads' logits (logit of the max probability, since sigmoid is
  monotone): a positive patch must light at least one of them, a negative patch must light neither.
  fastMRI+'s "Bone-Fracture/Contusion/dislocation" is one category, so Contusion/Fracture is merged
  the same way.
* **Ambiguous categories are ignored, not negative.** Subchondral edema is part of both OA and
  contusion; it masks those two groups on its patches. Heads with no fastMRI+ counterpart
  (PF OA, Synovitis) get no gradient at all.
* **The boxes were drawn on up/down-flipped pixels** (fastmri-plus README: the DICOM export used for
  labelling flipped each slice to approximate DICOM orientation). Volumes are flipped the same way
  before anything else, which also puts superior at the top like a competition coronal series.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from rsna_baseline.config import SLOTS, TARGETS

from .window_mil import topk_prob_pool

# (group name, competition heads whose logits it reads; >1 head = max over them)
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("ACL", ("ACL",)),
    ("MCL", ("MCL",)),
    ("Meniscus", ("Medial Meniscus", "Lateral Meniscus")),
    ("TF_OA", ("Medial OA", "Lateral OA")),
    ("Effusion", ("Effusion",)),
    ("Baker's", ("Baker's",)),
    ("Contusion_Fracture", ("Contusion", "Fracture")),
]
GROUP_NAMES = [g for g, _ in GROUPS]
N_GROUP = len(GROUPS)

# fastMRI+ knee.csv label -> groups it is POSITIVE for. Labels absent here are positive for nothing
# (PCL, LCL, muscle strain, soft-tissue lesion, retinaculum, artifact): their patches stay negatives.
POSITIVE: dict[str, tuple[str, ...]] = {
    "Ligament - ACL Low Grade sprain": ("ACL",),
    "Ligament - ACL High Grade Sprain": ("ACL",),
    "Ligament - MCL Low-Mod Grade Sprain": ("MCL",),
    "Ligament - MCL High Grade sprain": ("MCL",),
    "Meniscus Tear": ("Meniscus",),
    "Displaced Meniscal Tissue": ("Meniscus",),
    "Cartilage - Partial Thickness loss/defect": ("TF_OA",),
    "Cartilage - Full Thickness loss/defect": ("TF_OA",),
    "Joint Bodies": ("TF_OA",),
    "Joint Effusion": ("Effusion",),
    "Periarticular cysts": ("Baker's",),
    "Bone-Fracture/Contusion/dislocation": ("Contusion_Fracture",),
}
# label -> groups masked (no loss) on its patches
IGNORE: dict[str, tuple[str, ...]] = {
    "Bone- Subchondral edema": ("TF_OA", "Contusion_Fracture"),
    "Bone - Lesion": ("Contusion_Fracture",),
}

SLOT_INDEX = {name: i for i, (name, *_rest) in enumerate(SLOTS)}
# fastMRI knee acquisitions: coronal PD with / without fat suppression.
ACQ_SLOT = {"CORPDFS_FBK": SLOT_INDEX["COR_FLUID_FS"], "CORPD_FBK": SLOT_INDEX["COR_T1"]}

PATCH = 14          # DINOv2 patch size


def head_index() -> list[list[int]]:
    """Per group, the competition-head columns it reads."""
    return [[TARGETS.index(h) for h in heads] for _, heads in GROUPS]


def group_logits(logits12: torch.Tensor) -> torch.Tensor:
    """(..., 12) head logits -> (..., N_GROUP) group logits (max over merged heads)."""
    return torch.stack([logits12[..., cols].amax(-1) for cols in head_index()], dim=-1)


def rasterise(boxes: list[tuple[float, float, float, float, str]], img: int,
              grid: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Boxes already in OUTPUT-pixel coordinates (x, y, w, h, label) -> per-patch coverage.

    Returns ``cover`` (grid, grid, G) float32 in [0, 1] = fraction of each patch covered by a
    positive box of that group, and ``ignore`` (grid, grid, G) bool.
    """
    cover = torch.zeros(N_GROUP, img, img)
    ign = torch.zeros(N_GROUP, img, img, dtype=torch.bool)
    for x, y, w, h, label in boxes:
        x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
        x1, y1 = min(img, int(round(x + w))), min(img, int(round(y + h)))
        if x1 <= x0 or y1 <= y0:
            continue
        for g in POSITIVE.get(label, ()):
            cover[GROUP_NAMES.index(g), y0:y1, x0:x1] = 1.0
        for g in IGNORE.get(label, ()):
            ign[GROUP_NAMES.index(g), y0:y1, x0:x1] = True
    cell = img // grid
    cov = F.avg_pool2d(cover[None], cell)[0]                                  # (G, grid, grid)
    ig = F.max_pool2d(ign[None].float(), cell)[0] > 0
    return cov.permute(1, 2, 0).contiguous(), ig.permute(1, 2, 0).contiguous()


def check_model(model) -> None:
    """The per-patch path below re-implements `_forward_window_mil`'s head for ONE triplet; refuse
    the configurations it does not cover rather than silently diverge from the real forward."""
    if not model.window_mil:
        raise ValueError("hirola needs a window-MIL model (--window-mil 1)")
    if model.encoder2 is not None or model.depth is not None or model.xv_lq is not None:
        raise ValueError("hirola patch path covers plain window-MIL only (no fusion / depth / xview)")
    if model.window_zsmooth not in ("", "none"):
        raise ValueError("hirola patch path assumes window_zsmooth == 'none'")


def patch_logits(model, x: torch.Tensor, slot: torch.Tensor, meta: torch.Tensor | None) -> torch.Tensor:
    """``x`` (N, 3, H, W) uint8 triplets (or float in [0, 1]), ``slot`` (N,) long, ``meta`` (N, F)
    -> (N, P, 12) logits.

    Exactly the window-MIL head path with K = 1: encoder patch tokens -> proj -> + slot_emb
    -> + meta_mlp -> dropout -> win_head. Same modules, so every weight trained here is the weight
    `--init-from` later loads.
    """
    x01 = x.float().div(255.0) if x.dtype == torch.uint8 else x.float()
    xn = x01 if model._skip_norm else (x01 - model.px_mean) / model.px_std
    _, patch, _ = model._encode(xn)
    w = model.proj(patch) + model.slot_emb[slot].unsqueeze(1)
    if model.use_meta and meta is not None:
        w = w + model.meta_mlp(meta.to(w.dtype)).unsqueeze(1)
    w = model.drop(w)
    return model.win_head(w, slot)


def hirola_loss(logits12: torch.Tensor, cover: torch.Tensor, ignore: torch.Tensor,
                pos_weight: torch.Tensor, topk: int, pos_thr: float = 0.5,
                slice_lambda: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Patch BCE + slice-level top-k MIL BCE, both on group logits.

    ``logits12`` (N, P, 12); ``cover`` (N, P, G) coverage; ``ignore`` (N, P, G) bool.
    A patch is positive at coverage >= ``pos_thr``, negative at 0, and ignored in between (a box
    edge clipping a patch is not evidence either way). The slice term trains the SAME top-k pool
    the competition aggregator uses, on "does this slice carry a box of group g".
    """
    gl = group_logits(logits12.float())                                    # (N, P, G)
    pos = cover >= pos_thr
    valid = ~ignore & (pos | (cover <= 0))
    bce = F.binary_cross_entropy_with_logits(gl, pos.float(), reduction="none",
                                             pos_weight=pos_weight.to(gl.device))
    l_patch = (bce * valid).sum() / valid.sum().clamp_min(1)
    # slice level: probability of the top-k mean, against "any positive patch on this slice"
    p_slice = topk_prob_pool(gl, topk).clamp(1e-6, 1 - 1e-6)                 # (N, G)
    y_slice = pos.any(1).float()
    l_slice = F.binary_cross_entropy(p_slice, y_slice)
    loss = l_patch + slice_lambda * l_slice
    return loss, {"l_patch": float(l_patch.detach()), "l_slice": float(l_slice.detach())}


# --------------------------------------------------------------------------------------------- #
# cache access + evaluation (shared by the probe and the pretrain)

def load_cache(root) -> dict:
    """The hirola cache written by scripts/hirola_build_cache.py."""
    import json
    from pathlib import Path
    root = Path(root)
    idx = json.loads((root / "index.json").read_text())
    return {"vol": np.load(root / "vol.npy", mmap_mode="r"), "cover": np.load(root / "cover.npy"),
            "ignore": np.load(root / "ignore.npy"), "volumes": idx["volumes"], "grid": idx["grid"],
            "img": idx["img"]}


def meta_norm(raw: np.ndarray, comp_cache) -> np.ndarray:
    """fastMRI raw slot-meta rows (N, 5) -> normalised (N, 4) with the COMPETITION statistics, the
    same transform `v2data.normalise_meta` applies (log1p, standardise over present slots), so
    meta_mlp sees fastMRI acquisitions on the scale it was trained on."""
    from pathlib import Path

    from .v2data import META_COLS
    comp_cache = Path(comp_cache)
    m = np.load(comp_cache / "slot_meta.npy")[:, :, META_COLS].astype(np.float32)
    present = np.load(comp_cache / "mask.npy") > 0.5
    m = np.log1p(np.clip(np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0), 0, None))
    mu, sd = m[present].mean(0), m[present].std(0)
    sd[sd < 1e-6] = 1.0
    r = np.log1p(np.clip(np.nan_to_num(raw[:, META_COLS].astype(np.float32)), 0, None))
    return ((r - mu) / sd).astype(np.float32)


def triplet(vol, start: int, n: int, c: int) -> np.ndarray:
    """Slices c-1, c, c+1 of a volume (clipped at the ends) -> (3, H, W) uint8."""
    ii = np.clip(np.arange(c - 1, c + 2), 0, n - 1) + start
    return np.asarray(vol[ii])


@torch.no_grad()
def evaluate(model, cache: dict, vols: list[dict], meta: dict[str, np.ndarray], dev,
             batch: int = 48, topk: int = 32, hit_k: int = 8, seed: int = 0) -> dict:
    """Every slice of ``vols`` -> per-group patch AUROC, slice AUROC, and top-``hit_k`` hit rate.

    Hit rate: of a positive slice's ``hit_k`` highest-scoring patches for group g, the fraction
    inside a positive box of g. Its control scores the SAME patch ranking against the box map of a
    different random positive slice of g -- chance level for "lands where lesions usually are".
    fp32, eval mode, like the competition `predict()`.
    """
    was = model.training
    model.eval()
    vol, cover, ignore = cache["vol"], cache["cover"], cache["ignore"]
    G = N_GROUP
    scores, rows = [], []
    for v in vols:
        for c in range(v["n"]):
            rows.append((v, c))
    for b in range(0, len(rows), batch):
        chunk = rows[b:b + batch]
        x = torch.from_numpy(np.stack([triplet(vol, v["start"], v["n"], c) for v, c in chunk])).to(dev)
        slot = torch.tensor([v["slot"] for v, _ in chunk], device=dev)
        mt = torch.from_numpy(np.stack([meta[v["file"]] for v, _ in chunk])).to(dev)
        with torch.autocast("cuda", enabled=False):
            gl = group_logits(patch_logits(model, x, slot, mt).float())
        scores.append(gl.cpu().numpy())
    model.train(was)
    S = np.concatenate(scores)                                               # (n_slices, P, G)
    gi = np.array([v["start"] + c for v, c in rows])
    cov = cover[gi].reshape(len(gi), -1, G).astype(np.float32)
    ign = ignore[gi].reshape(len(gi), -1, G)
    pos = cov >= 0.5
    valid = ~ign & (pos | (cov <= 0))
    p_slice = torch.from_numpy(S).sigmoid().topk(min(topk, S.shape[1]), dim=1).values.mean(1).numpy()
    rng = np.random.default_rng(seed)
    out: dict = {"n_slices": int(len(gi)), "groups": {}}
    for g, name in enumerate(GROUP_NAMES):
        y, s, m = pos[..., g], S[..., g], valid[..., g]
        rec = {"n_pos_patch": int((y & m).sum()), "n_pos_slice": int(y.any(1).sum())}
        rec["patch_auc"] = (float(roc_auc_score(y[m], s[m])) if 0 < (y & m).sum() < m.sum() else None)
        ys = y.any(1)
        rec["slice_auc"] = float(roc_auc_score(ys, p_slice[:, g])) if 0 < ys.sum() < len(ys) else None
        pos_sl = np.where(ys)[0]
        if len(pos_sl) >= 2:
            top = np.argsort(-s[pos_sl], axis=1)[:, :hit_k]                     # (n_pos, hit_k)
            hit = np.take_along_axis(y[pos_sl], top, 1).mean()
            perm = rng.permutation(len(pos_sl))
            perm = np.where(perm == np.arange(len(pos_sl)), np.roll(perm, 1), perm)
            ctl = np.take_along_axis(y[pos_sl][perm], top, 1).mean()
            rec.update(hit_rate=float(hit), hit_rate_shuffled=float(ctl),
                       box_area_frac=float(y[pos_sl].mean()))
        out["groups"][name] = rec
    aucs = [r["patch_auc"] for r in out["groups"].values() if r["patch_auc"] is not None]
    out["mean_patch_auc"] = float(np.mean(aucs)) if aucs else None
    sa = [r["slice_auc"] for r in out["groups"].values() if r["slice_auc"] is not None]
    out["mean_slice_auc"] = float(np.mean(sa)) if sa else None
    return out
