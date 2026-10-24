"""Learned anatomical query tokens over the patch grid (NEXT_STEPS_queries.md).

One read-only cross-attention layer: a small set of learned queries reads the final-layer DINOv2 patch tokens of
EVERY window of EVERY present series (the same tap as window-MIL and the xview arms), and emits one logit per
finding. Four rows (what a query is) x three joins (how its logit meets the base readout):

  row "anchor"       12 finding queries, each with a learned 3D anchor + isotropic radius in the canonical knee
                     frame; attention over all series' tokens with a distance bias; slot embedding on the keys.
  row "series"       6 x 12 factorised queries (finding embedding + slot embedding), attention WITHIN each series
                     only (2D, no coordinates); per-series logits -> max over series like window-MIL.
  row "compartment"  7 anatomical compartment queries with anchors; each finding reads its compartment(s) through a
                     hard table written from host discussion 733343.
  row "free"         row "anchor" with the distance bias removed: the anchor-free reference.
  row "roigrid"      kouprey's anatomical routing on FINE-TUNED tokens: every token is scatter-averaged (by its
                     canonical 3D position) into 8 anatomical ROI voxel grids (`lift3d.kouprey.ROIS`, 8^3 each) +
                     a coverage channel; a shared 3D CNN embeds each ROI; finding f reads [own ROI || whole joint ||
                     ROI embedding]. Logits join the base readout like the other rows (join "add": alpha init 0).

  join "add"         out = base_logit + alpha * query_logit, alpha a scalar initialised at 0 (step 0 == base).
  join "reweight"    the query's pre-softmax token score, standardised per (study, label), is added to the
                     window logits before top-32 (wmil: odds multiplied by exp(beta * score)) or to the triplet
                     attention logits per label (cls); beta initialised at 0 (step 0 == base).
  join "replace"     out = query_logit; the base readout is bypassed (no identity with the base).

Coordinates: `xview.batch_geometry` canonical mm (all knees mirrored to LEFT by `lift3d.lift.canonical_frame`):
+U lateral / -U medial, +V posterior / -V anterior, +W superior (femur) / -W inferior (tibia), origin = the mean
crop centre (~ the joint). Anchor positions below are hand-written from the host's anatomy text and are only the
INITIAL values; the model moves them. Evaluation-time controls (`eval_shuffle`): "coords" permutes token
coordinates within each study, "slots" permutes the slot identities within each study.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import SLOTS, TARGETS

ROWS = ("anchor", "series", "compartment", "free", "roigrid")
GEOMETRY_ROWS = ("anchor", "compartment", "roigrid")      # rows that need per-token 3D coordinates (train AND deploy)
ROI_GRID = 8                                             # roigrid: voxels per ROI side
JOINS = ("add", "reweight", "replace")

# (U, V, W) mm in the canonical frame, and whether the finding is diffuse (large initial radius).
FINDING_ANCHORS: dict[str, tuple[tuple[float, float, float], bool]] = {
    "ACL": ((0.0, 8.0, 0.0), False),                # intercondylar notch, inside the joint
    "MCL": ((-42.0, 0.0, 0.0), False),              # along the inner (medial) side
    "Medial Meniscus": ((-22.0, 0.0, -4.0), False),  # between medial femoral condyle and medial tibial plateau
    "Lateral Meniscus": ((22.0, 0.0, -4.0), False),
    "Medial OA": ((-22.0, 0.0, 0.0), False),        # medial tibiofemoral compartment
    "Lateral OA": ((22.0, 0.0, 0.0), False),
    "PF OA": ((0.0, -38.0, 15.0), False),           # patella <-> femoral trochlea, front of the femur
    "Effusion": ((0.0, -12.0, 12.0), True),         # joint capsule / suprapatellar recess: diffuse
    "Synovitis": ((0.0, -12.0, 12.0), True),        # synovial lining of the joint: diffuse
    "Baker's": ((-12.0, 38.0, -8.0), False),        # soft tissue behind the knee, medial side
    "Contusion": ((0.0, 0.0, 0.0), True),           # marrow of femur / tibia / patella: diffuse
    "Fracture": ((0.0, 0.0, 0.0), True),
}
COMPARTMENTS: dict[str, tuple[tuple[float, float, float], bool]] = {
    "notch": ((0.0, 8.0, 0.0), False),
    "medial": ((-22.0, 0.0, 0.0), False),
    "lateral": ((22.0, 0.0, 0.0), False),
    "patellofemoral": ((0.0, -38.0, 15.0), False),
    "posterior": ((-12.0, 38.0, -8.0), False),
    "marrow": ((0.0, 0.0, 0.0), True),
    "capsule": ((0.0, -12.0, 12.0), True),
}
FINDING_COMPARTMENTS: dict[str, tuple[str, ...]] = {
    "ACL": ("notch",), "MCL": ("medial",), "Medial Meniscus": ("medial",), "Lateral Meniscus": ("lateral",),
    "Medial OA": ("medial",), "Lateral OA": ("lateral",), "PF OA": ("patellofemoral",),
    "Effusion": ("capsule",), "Synovitis": ("capsule",), "Baker's": ("posterior",),
    "Contusion": ("marrow",), "Fracture": ("marrow",),
}


def anchor_table(row: str, sigma_focal_mm: float, sigma_diffuse_mm: float) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """-> (positions (Q, 3) mm, initial sigma (Q,) mm, names) for row "anchor" (Q = 12) or "compartment" (Q = 7)."""
    src = FINDING_ANCHORS if row == "anchor" else COMPARTMENTS
    names = list(TARGETS) if row == "anchor" else list(COMPARTMENTS)
    missing = [n for n in names if n not in src]
    if missing:
        raise KeyError(f"no anchor for {missing}")
    pos = torch.tensor([src[n][0] for n in names], dtype=torch.float32)
    sig = torch.tensor([sigma_diffuse_mm if src[n][1] else sigma_focal_mm for n in names], dtype=torch.float32)
    return pos, sig, names


def compartment_table() -> torch.Tensor:
    """(T, Q) 0/1: finding t reads compartment q."""
    names = list(COMPARTMENTS)
    tab = torch.zeros(len(TARGETS), len(names))
    for t, tgt in enumerate(TARGETS):
        for c in FINDING_COMPARTMENTS[tgt]:
            tab[t, names.index(c)] = 1.0
    if not bool((tab.sum(1) > 0).all()):
        raise ValueError("every finding needs at least one compartment")
    return tab


def _positions_in_study(study: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Series n -> its rank among the series of the same study (series arrive sorted by study). -> (pos, max)."""
    n = study.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=study.device), 1
    change = torch.ones(n, dtype=torch.bool, device=study.device)
    change[1:] = study[1:] != study[:-1]
    starts = torch.nonzero(change).squeeze(1)                  # first series index of each study group
    first = starts[torch.cumsum(change.long(), 0) - 1]
    pos = torch.arange(n, device=study.device) - first
    return pos, int(pos.max().item()) + 1


class LabelQueries(nn.Module):
    """See the module docstring. Built through `xview.build_fresh`; no dropout, so it draws no RNG in forward."""

    def __init__(self, feat_dim: int, n_slot: int, n_target: int, row: str, join: str, mode: str,
                 d: int = 256, heads: int = 4, sigma_focal_mm: float = 15.0, sigma_diffuse_mm: float = 40.0,
                 anchor_init: str = "anatomical", anchor_spread_mm: float = 35.0, series_tags: bool = False) -> None:
        super().__init__()
        # Every-series mode (NEXT_STEPS_series_adapters.md §4.5): the `slot` argument of forward() is a (N, 2) tensor
        # of per-series (plane_id, contrast_id) tags and the key identity is plane_emb + contrast_emb; the six-slot
        # check does not apply. False keeps this module (and its seeded initialisation) exactly as before.
        self.series_tags = bool(series_tags)
        if self.series_tags and row in ("series",):
            raise ValueError("query row 'series' is a 6-slot factorisation; not wired for every-series mode")
        if row not in ROWS:
            raise ValueError(f"query row {row!r} not in {ROWS}")
        if join not in JOINS:
            raise ValueError(f"query join {join!r} not in {JOINS}")
        if mode not in ("wmil", "cls"):
            raise ValueError(f"query mode {mode!r}")
        if d % heads:
            raise ValueError(f"d {d} not divisible by heads {heads}")
        if n_target != len(TARGETS) or (n_slot != len(SLOTS) and not self.series_tags):
            raise ValueError("LabelQueries' anchor tables are written for the 12 TARGETS x 6 SLOTS")
        self.row, self.join, self.mode, self.d, self.heads = row, join, mode, int(d), int(heads)
        self.n_target, self.n_slot = int(n_target), int(n_slot)
        self.tok_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.k_proj, self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out_norm = nn.LayerNorm(d)
        self.anchored = row in ("anchor", "compartment")
        if row == "series":
            n_q = n_target
            self.q_find = nn.Parameter(torch.randn(n_target, d) * 0.02)
            self.q_slot = nn.Parameter(torch.randn(n_slot, d) * 0.02)
        else:
            n_q = len(COMPARTMENTS) if row == "compartment" else n_target
            self.q = nn.Parameter(torch.randn(n_q, d) * 0.02)
            if self.series_tags:
                from .series_tags import N_CONTRAST, N_PLANE
                self.slot_emb = None
                self.plane_emb = nn.Parameter(torch.randn(N_PLANE, d) * 0.02)       # series identity on the keys
                self.contrast_emb = nn.Parameter(torch.randn(N_CONTRAST, d) * 0.02)
            else:
                self.slot_emb = nn.Parameter(torch.randn(n_slot, d) * 0.02)      # slot identity on the keys
        self.n_q = n_q
        if row == "roigrid":
            from lift3d.kouprey import ROI_NAMES, ROIS, ROUTE
            from lift3d.net3d import ResBlock3d, _down
            self.register_buffer("roi_c", torch.tensor([ROIS[r][0] for r in ROI_NAMES], dtype=torch.float32))
            self.register_buffer("roi_side", torch.tensor([ROIS[r][1] for r in ROI_NAMES], dtype=torch.float32))
            self.register_buffer("roi_idx", torch.tensor([ROI_NAMES.index(ROUTE[t]) for t in TARGETS]))
            self.roi_whole = ROI_NAMES.index("whole")
            self.roi_net = nn.Sequential(nn.Conv3d(d + 1, 64, 1), ResBlock3d(64), ResBlock3d(64), _down(64, 128),
                                         ResBlock3d(128), ResBlock3d(128), nn.GroupNorm(8, 128), nn.GELU())
            self.roi_emb = nn.Embedding(len(ROI_NAMES), 32)
            self.roi_head = nn.Sequential(nn.Linear(2 * 256 + 32, 128), nn.GELU(), nn.Linear(128, 1))
        if self.anchored:
            if anchor_init not in ("anatomical", "random", "frozen"):
                raise ValueError(f"anchor_init {anchor_init!r} not in (anatomical, random, frozen)")
            self.anchor_init = anchor_init
            pos, sig, self.anchor_names = anchor_table(row, sigma_focal_mm, sigma_diffuse_mm)
            if anchor_init == "random":
                # MECHANISM CONTROL: positions drawn uniformly in the knee-frame box the coverage grid spans, and
                # ONE shared radius, so nothing anatomical survives -- neither where a query starts nor whether it
                # is told the finding is focal or diffuse. If these migrate toward anatomy, localisation is learned.
                pos = (torch.rand_like(pos) * 2 - 1) * float(anchor_spread_mm)
                sig = torch.full_like(sig, float(sigma_focal_mm + sigma_diffuse_mm) / 2)
            self.anchor_mm = nn.Parameter(pos.clone(), requires_grad=anchor_init != "frozen")
            self.log_sigma = nn.Parameter(sig.log(), requires_grad=anchor_init != "frozen")
            self.register_buffer("anchor_init_mm", pos.clone())          # ships with the weights: shift is readable
            self.register_buffer("anchor_anatomical_mm", anchor_table(row, sigma_focal_mm, sigma_diffuse_mm)[0])
        if row == "compartment":
            self.register_buffer("table", compartment_table())              # (T, Q)
            self.read_w = nn.Parameter(torch.randn(n_target, n_q, d) * (d ** -0.5))
        else:
            self.read_w = nn.Parameter(torch.randn(n_target, d) * (d ** -0.5))
        self.read_b = nn.Parameter(torch.zeros(n_target))
        if join == "add":
            self.alpha = nn.Parameter(torch.zeros(()))
        elif join == "reweight":
            self.beta = nn.Parameter(torch.zeros(()))
        if row == "roigrid":
            # Measured 2026-10-04 (ningaui, first launch): with alpha learned from 0 AND a small default-initialised
            # head, out = base + alpha * route is a product of two near-zero factors, so each gets ~no gradient
            # (alpha 0.002 at ep3 vs bharal's anchor row -0.028). Fix: alpha FIXED at 1, last head layer ZERO-init.
            # Step 0 still equals the base exactly, and the last layer gets gradient from step 1.
            nn.init.zeros_(self.roi_head[-1].weight)
            nn.init.zeros_(self.roi_head[-1].bias)
            if join == "add":
                self.alpha.data.fill_(1.0)
                self.alpha.requires_grad_(False)
        self.eval_shuffle = ""                 # "", "coords", "slots": evaluation-time controls, never in training
        self.shuffle_seed = 0
        self.stat: dict[str, float] = {}
        self.capture: list | None = None       # set to [] by probes: the study-wide rows append their attention here

    def ident(self, slot: torch.Tensor) -> torch.Tensor:
        """Key identity: slot_emb[slot] for (N,) slot ids, plane_emb + contrast_emb for (N, 2) series tags."""
        if self.series_tags:
            if slot.ndim != 2 or slot.shape[1] != 2:
                raise ValueError(f"every-series mode needs (N, 2) tags, got {tuple(slot.shape)}")
            t = slot.long()
            return self.plane_emb[t[:, 0]] + self.contrast_emb[t[:, 1]]
        return self.slot_emb[slot]

    # ------------------------------------------------------------------ controls
    def _shuffled(self, study_tok: torch.Tensor, xyz: torch.Tensor | None, ok: torch.Tensor | None,
                  slot: torch.Tensor, study: torch.Tensor):
        """Eval-time permutations, deterministic per call from `shuffle_seed` (advanced once per batch)."""
        g = torch.Generator().manual_seed(int(self.shuffle_seed))
        self.shuffle_seed += 1
        if self.eval_shuffle == "coords" and xyz is not None:
            xyz, ok = xyz.clone(), ok.clone()
            for b in torch.unique(study_tok).tolist():
                ids = torch.nonzero(study_tok == b).squeeze(1)
                perm = ids[torch.randperm(ids.numel(), generator=g).to(ids.device)]
                xyz[ids], ok[ids] = xyz[perm], ok[perm]
        elif self.eval_shuffle == "slots":
            slot = slot.clone()
            for b in torch.unique(study).tolist():
                ids = torch.nonzero(study == b).squeeze(1)
                perm = ids[torch.randperm(ids.numel(), generator=g).to(ids.device)]
                slot[ids] = slot[perm]
        elif self.eval_shuffle:
            raise ValueError(f"eval_shuffle {self.eval_shuffle!r}")
        return xyz, ok, slot

    # ------------------------------------------------------------------ forward
    def forward(self, patch: torch.Tensor, study: torch.Tensor, slot: torch.Tensor, b: int, k: int,
                present: torch.Tensor, xgeo: dict | None) -> dict[str, torch.Tensor]:
        """patch (N*K, P, feat) post final norm; study / slot (N,); present (B, S); xgeo {"xyz" (N*W, 3),
        "ok" (N*W,)} for the anchored rows (None otherwise).
        -> {"logit": (B, T) fp32 query logits, "score": (N, W, T) fp32 standardised token scores (reweight only)}."""
        # The whole block runs in fp32 with autocast OFF: under autocast nn.Linear emits fp16 while the scatter
        # buffers / distance bias are fp32 (measured: "Index put requires the source and destination dtypes match").
        with torch.autocast(device_type=patch.device.type, enabled=False):
            return self._forward_fp32(patch, study, slot, b, k, present, xgeo)

    def _forward_fp32(self, patch, study, slot, b, k, present, xgeo) -> dict[str, torch.Tensor]:
        n = study.shape[0]
        nk, p, feat = patch.shape
        w_ = k * p
        x = self.tok_proj(patch.float()).reshape(n, w_, self.d)              # fp32: attention scores stay exact
        xyz = ok = None
        if self.row in GEOMETRY_ROWS:
            if xgeo is None or "xyz" not in xgeo:
                raise RuntimeError(f"row {self.row!r} needs xgeo xyz/ok (per-token geometry)")
            xyz, ok = xgeo["xyz"].float(), xgeo["ok"].bool()
            if xyz.shape[0] != n * w_:
                raise RuntimeError(f"geometry has {xyz.shape[0]} tokens, model has {n * w_}")
        if self.eval_shuffle and not self.training:
            xyz, ok, slot = self._shuffled(study.repeat_interleave(w_), xyz, ok, slot, study)
        if self.row == "series":
            return self._forward_series(x, study, slot, b, present)
        if self.row == "roigrid":
            return self._forward_roigrid(x, study, slot, b, xyz, ok)
        return self._forward_study(x, study, slot, b, xyz, ok)

    def _forward_roigrid(self, x, study, slot, b, xyz, ok) -> dict[str, torch.Tensor]:
        """x (N, W, d) projected tokens; xyz (N*W, 3) canonical mm (left-knee frame, the ROI table's frame); ok (N*W,).
        Tokens outside every ROI, or without geometry, contribute nothing; empty voxels are 0 with coverage 0."""
        n, w_, d = x.shape
        G, R = ROI_GRID, self.roi_c.shape[0]
        tok = (x + self.ident(slot)[:, None].float()).reshape(n * w_, d)
        st = study.repeat_interleave(w_)
        grid = x.new_zeros(b * R * G ** 3, d)
        cnt = x.new_zeros(b * R * G ** 3)
        for r in range(R):
            side = self.roi_side[r]
            idx = torch.floor((xyz - (self.roi_c[r] - side / 2)) / (side / G)).long()
            inb = ok & (idx >= 0).all(1) & (idx < G).all(1)
            if not bool(inb.any()):
                continue
            flat = ((st[inb] * R + r) * G + idx[inb, 0]) * G * G + idx[inb, 1] * G + idx[inb, 2]
            grid.index_add_(0, flat, tok[inb])
            cnt.index_add_(0, flat, torch.ones_like(flat, dtype=grid.dtype))
        vol = torch.cat([grid / cnt.clamp_min(1.0)[:, None], (cnt > 0).to(grid.dtype)[:, None]], 1)
        vol = vol.view(b * R, G, G, G, d + 1).permute(0, 4, 1, 2, 3)              # (B*R, d+1, U, V, W)
        f = self.roi_net(vol)
        e = torch.cat([f.mean((2, 3, 4)), f.amax((2, 3, 4))], 1).view(b, R, -1)   # (B, R, 256)
        own = e[:, self.roi_idx]                                                  # (B, T, 256)
        whole = e[:, self.roi_whole][:, None].expand_as(own)
        h = torch.cat([own, whole, self.roi_emb(self.roi_idx)[None].expand(b, -1, -1)], -1)
        self.stat["roigrid_cover"] = float((cnt > 0).float().mean())
        return {"logit": self.roi_head(h).squeeze(-1) + self.read_b}

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        return t.reshape(*t.shape[:-1], self.heads, self.d // self.heads)

    def _read(self, h: torch.Tensor) -> torch.Tensor:
        """h (B, Q, d) -> (B, T) logits."""
        if self.row == "compartment":
            per = torch.einsum("bqd,tqd->btq", h, self.read_w)                 # (B, T, Q)
            tab = self.table / self.table.sum(1, keepdim=True)
            return (per * tab[None]).sum(-1) + self.read_b
        return (h * self.read_w[None]).sum(-1) + self.read_b

    def _forward_study(self, x, study, slot, b, xyz, ok) -> dict[str, torch.Tensor]:
        n, w_, d = x.shape
        pos, s_max = _positions_in_study(study)
        kk = self.k_proj(x) + self.ident(slot)[:, None].float()
        vv = self.v_proj(x)
        L = s_max * w_
        kp = x.new_zeros(b, s_max, w_, d); vp = x.new_zeros(b, s_max, w_, d)
        mask = torch.zeros(b, s_max, w_, dtype=torch.bool, device=x.device)
        kp[study, pos], vp[study, pos], mask[study, pos] = kk, vv, True
        kp, vp, mask = kp.reshape(b, L, d), vp.reshape(b, L, d), mask.reshape(b, L)
        dh = d // self.heads
        qh = self._heads(self.q.float())                                     # (Q, H, dh)
        scores = torch.einsum("qhd,blhd->bhql", qh, self._heads(kp)) / math.sqrt(dh)
        if self.anchored:
            # -|p - a|^2 / (2 sigma^2), shared across heads; tokens without geometry get the study's least
            # favourable bias for that query, so they can never be favoured for lacking a coordinate.
            sig2 = (2.0 * self.log_sigma.exp().float() ** 2)[:, None]                            # (Q, 1)
            dist2 = ((xyz[None] - self.anchor_mm.float()[:, None]) ** 2).sum(-1)                  # (Q, N*W)
            bias_tok = -dist2 / sig2
            bp = x.new_zeros(b, s_max, w_, self.n_q)
            okp = torch.zeros(b, s_max, w_, dtype=torch.bool, device=x.device)
            bp[study, pos] = bias_tok.t().reshape(n, w_, self.n_q)
            okp[study, pos] = ok.reshape(n, w_)
            bp, okp = bp.reshape(b, L, self.n_q).permute(0, 2, 1), okp.reshape(b, L)             # (B, Q, L)
            worst = bp.masked_fill(~okp[:, None], float("inf")).amin(-1, keepdim=True)            # (B, Q, 1)
            worst = torch.where(torch.isfinite(worst), worst, torch.zeros_like(worst))
            bp = torch.where(okp[:, None], bp, worst.expand_as(bp))
            scores = scores + bp[:, None]
        scores = scores.masked_fill(~mask[:, None, None], float("-inf"))
        attn = torch.nan_to_num(scores.softmax(-1))
        if self.capture is not None:
            # (B, Q, L) head-averaged attention over the padded token axis + how to map L back to (series, token)
            self.capture.append({"attn": attn.detach().mean(1).cpu(), "study": study.cpu(), "pos": pos.cpu(),
                                 "w": int(w_), "s_max": int(s_max)})
        out = torch.einsum("bhql,blhd->bqhd", attn, self._heads(vp)).reshape(b, self.n_q, d)
        h = self.out_norm(self.o_proj(out) + self.q.float()[None])
        qmix = getattr(self, "_qmix", None) if self.training else None
        if qmix is not None:
            # `aardvark` manifold mixup on the per-finding query outputs, before the classifier (training only;
            # set by `StudyNetV2.set_query_mixup`, never set = no-op). Geometry is untouched: each study's tokens
            # and anchors were attended to unmixed.
            perm, lam = qmix
            h = lam * h + (1.0 - lam) * h[perm]
        res = {"logit": self._read(h)}
        if self.join == "reweight":
            s = scores.mean(1)                                                 # (B, Q, L) heads averaged
            s = torch.where(mask[:, None], s, torch.zeros_like(s))
            cnt = mask.sum(1).clamp_min(1).float()[:, None, None]
            mu = s.sum(-1, keepdim=True) / cnt
            sd = (((s - mu) ** 2 * mask[:, None]).sum(-1, keepdim=True) / cnt).sqrt().clamp_min(1e-4)
            s = ((s - mu) / sd) * mask[:, None]
            s = s.reshape(b, self.n_q, s_max, w_)[study, :, pos]               # (N, Q, W)
            if self.row == "compartment":
                tab = self.table / self.table.sum(1, keepdim=True)
                s = torch.einsum("nqw,tq->ntw", s, tab)
            res["score"] = s.permute(0, 2, 1)                                  # (N, W, T)
        if self.training:
            self.stat["attn_max"] = self.stat.get("attn_max", 0.0) + float(attn.detach().amax(-1).mean())
            self.stat["n"] = self.stat.get("n", 0.0) + 1.0
        return res

    def _forward_series(self, x, study, slot, b, present) -> dict[str, torch.Tensor]:
        n, w_, d = x.shape
        dh = d // self.heads
        q = (self.q_find[None] + self.q_slot[slot][:, None]).float()          # (N, T, d)
        kk, vv = self.k_proj(x), self.v_proj(x)
        scores = torch.einsum("nqhd,nwhd->nhqw", self._heads(q), self._heads(kk)) / math.sqrt(dh)
        attn = scores.softmax(-1)
        out = torch.einsum("nhqw,nwhd->nqhd", attn, self._heads(vv)).reshape(n, self.n_target, d)
        h = self.out_norm(self.o_proj(out) + q)
        per_series = (h * self.read_w[None]).sum(-1) + self.read_b            # (N, T)
        from .window_mil import max_over_series
        pt = per_series.new_zeros(b, present.shape[1], self.n_target)
        pt[study, slot] = torch.sigmoid(per_series)
        res = {"logit": max_over_series(pt, present)}
        if self.join == "reweight":
            s = scores.mean(1)                                                 # (N, T, W)
            s = (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True, unbiased=False).clamp_min(1e-4)
            res["score"] = s.permute(0, 2, 1)                                  # (N, W, T)
        if self.training:
            self.stat["attn_max"] = self.stat.get("attn_max", 0.0) + float(attn.detach().amax(-1).mean())
            self.stat["n"] = self.stat.get("n", 0.0) + 1.0
        return res

    # ------------------------------------------------------------------ diagnostics
    def report(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.join == "add":
            out["xv_lq_alpha"] = float(self.alpha.detach())
        elif self.join == "reweight":
            out["xv_lq_beta"] = float(self.beta.detach())
        if self.stat.get("n"):
            out["xv_lq_attn_max"] = self.stat["attn_max"] / self.stat["n"]
        self.stat = {}
        if self.anchored:
            # distance to the ANATOMICAL positions: for a random-init arm this is the migration diagnostic
            d_anat = (self.anchor_mm.detach() - self.anchor_anatomical_mm).norm(dim=1)
            d0_anat = (self.anchor_init_mm - self.anchor_anatomical_mm).norm(dim=1)
            out["xv_lq_dist_to_anatomy_mm_mean"] = float(d_anat.mean())
            out["xv_lq_dist_to_anatomy_mm_at_init"] = float(d0_anat.mean())
            shift = (self.anchor_mm.detach() - self.anchor_init_mm).norm(dim=1)
            sig = self.log_sigma.detach().exp()
            out["xv_lq_anchor_shift_mm_mean"] = float(shift.mean())
            out["xv_lq_anchor_shift_mm_max"] = float(shift.max())
            out["xv_lq_sigma_mm_mean"] = float(sig.mean())
            for name, s_, sh in zip(self.anchor_names, sig.tolist(), shift.tolist()):
                key = name.lower().replace(" ", "_").replace("'", "")
                out[f"xv_lq_sigma_mm__{key}"] = float(s_)
                out[f"xv_lq_shift_mm__{key}"] = float(sh)
        return out

    def anchor_state(self) -> dict:
        """Anchor positions / radii for the run's JSON (empty for the unanchored rows)."""
        if not self.anchored:
            return {}
        return {"names": list(self.anchor_names), "init_mm": self.anchor_init_mm.tolist(),
                "anchor_mm": self.anchor_mm.detach().cpu().tolist(),
                "anatomical_mm": self.anchor_anatomical_mm.cpu().tolist(),
                "anchor_init": getattr(self, "anchor_init", "anatomical"),
                "sigma_mm": self.log_sigma.detach().exp().cpu().tolist()}
