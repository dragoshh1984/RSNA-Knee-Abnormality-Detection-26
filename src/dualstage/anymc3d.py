"""AnyMC3D, reimplemented from the paper rather than adapted from this project's models.

Liu et al., "Revisiting 2D Foundation Models for Scalable 3D Medical Image Classification", arXiv 2512.12887 v3
(CVPR 2026). Section numbers below refer to it. Written 2026-10-04 after the user asked that the paper be matched,
not mapped onto our StudyNetV2 recipe (NEXT_STEPS_anymc3d.md §0).

What is the paper's, component by component:
- frozen 2D FM; LoRA (r=8, alpha=16, scale alpha/r, B zero-init) on the patch embedding and on the self-attention
  q/k/v and output projections of every block (Sec. 3.2, Eq. 3, App. A1);
- VIEW-SPECIFIC adapters and queries for multi-view input (Sec. 3.3, Fig. 2b): here one adapter bank per slot;
- every slice of the volume encoded alone, single channel replicated to RGB, ImageNet normalisation (App. A2);
- slice embedding = the last block's class token (Eq. 4);
- permutation-invariant slice fusion: a = softmax(H q / sqrt(d)), v = a^T H, no projections (Eq. 5);
- view fusion: the view embeddings attention-pooled with the task query, same form (Alg. 1);
- one linear head (App. A1); focal loss gamma 2, alpha 0.25 (App. A3).

What is adapted to this competition, and why:
- 12 findings share one model (the paper's multi-label mode, T11/T12), not one model per finding;
- per-target weights `w` multiply the focal loss: they carry the published label set's masking / gold weighting,
  which is part of the label definition here, not a modelling choice;
- the volume is resampled to a fixed depth along its own slice axis (the paper resizes every volume to one shape,
  App. B1); in-plane stays at the cache's 336 px knee crop (ViT/14 needs a multiple of 14; the paper's 320 is not);
- augmentation follows the paper's nnU-Net list (App. A3) in nnU-Net's anisotropic ("dummy 2D") form: rotation and
  zoom act in-plane, identically on every slice of a volume, because knee MRI slices are 3-4x thicker than the
  in-plane spacing and nnU-Net switches to in-plane spatial augmentation at that anisotropy. Flips are drawn per
  study per ANATOMICAL axis and applied consistently to every view; a medial-lateral flip swaps the side labels
  (Medial/Lateral Meniscus, Medial/Lateral OA). The paper's tasks had no side-defined labels.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ViewLoRALinear(nn.Module):
    """W x + (alpha/r) B_v A_v x with one (A, B) pair per view; the active view is set from outside (`set_view`)."""

    def __init__(self, base: nn.Linear, n_views: int, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(n_views, r, base.in_features))
        self.B = nn.Parameter(torch.zeros(n_views, base.out_features, r))
        for v in range(n_views):                       # Hu et al.: A ~ Kaiming-uniform, B = 0
            nn.init.kaiming_uniform_(self.A.data[v], a=math.sqrt(5))
        self.view = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.A[self.view], self.B[self.view]
        return self.base(x) + F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * self.scale


class ViewLoRAConv(nn.Module):
    """LoRA on the patch-embedding convolution: Delta W = (alpha/r) B_v A_v reshaped to the conv kernel."""

    def __init__(self, base: nn.Conv2d, n_views: int, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        k_in = base.in_channels * base.kernel_size[0] * base.kernel_size[1]
        self.A = nn.Parameter(torch.empty(n_views, r, k_in))
        self.B = nn.Parameter(torch.zeros(n_views, base.out_channels, r))
        for v in range(n_views):
            nn.init.kaiming_uniform_(self.A.data[v], a=math.sqrt(5))
        self.view = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw = (self.B[self.view] @ self.A[self.view]).view_as(self.base.weight) * self.scale
        return self.base(x) + F.conv2d(x, dw.to(x.dtype), None, self.base.stride, self.base.padding)


def apply_view_lora(vit: nn.Module, n_views: int, r: int = 8, alpha: float = 16.0, mlp: bool = False) -> int:
    """Freeze ``vit`` and wrap its patch embedding + every block's attn.qkv and attn.proj (the paper's targets),
    plus mlp.fc1 / mlp.fc2 when ``mlp`` (a capacity extension, not in the paper). -> number wrapped."""
    for p in vit.parameters():
        p.requires_grad = False
    vit.patch_embed.proj = ViewLoRAConv(vit.patch_embed.proj, n_views, r, alpha)
    n = 1
    for blk in vit.blocks:
        blk.attn.qkv = ViewLoRALinear(blk.attn.qkv, n_views, r, alpha)
        blk.attn.proj = ViewLoRALinear(blk.attn.proj, n_views, r, alpha)
        n += 2
        if mlp:
            blk.mlp.fc1 = ViewLoRALinear(blk.mlp.fc1, n_views, r, alpha)
            blk.mlp.fc2 = ViewLoRALinear(blk.mlp.fc2, n_views, r, alpha)
            n += 2
    return n


def attention_pool(h: torch.Tensor, q: torch.Tensor, mask: torch.Tensor | None = None,
                   scale: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Eq. 5: a = softmax(H q / sqrt(d)), v = a^T H. ``h`` (N, L, d), ``q`` (d,), ``mask`` (N, L) bool.
    ``scale`` multiplies the logits (1 = the paper; a learnable temperature when enabled)."""
    s = (h @ q.to(h.dtype)) / math.sqrt(h.shape[-1]) * scale
    if mask is not None:
        mask = mask | ~mask.any(dim=1, keepdim=True)     # an all-absent row pools zeros instead of NaN
        s = s.masked_fill(~mask, float("-inf"))
    a = torch.softmax(s.float(), dim=-1).to(h.dtype)
    return (a.unsqueeze(-1) * h).sum(1)


class AnyMC3DNet(nn.Module):
    """Frozen ViT + per-view LoRA + per-view slice queries + task query over views + linear head."""

    def __init__(self, backbone: str, n_views: int, n_out: int, img: int = 336, r: int = 8, alpha: float = 16.0,
                 pretrained: bool = True, grad_ckpt: bool = True, lora_mlp: bool = False, per_finding: bool = False,
                 temperature: bool = False, finetune_last: int = 0) -> None:
        """Defaults = the paper. Opt-in extensions (2026-10-05, after springhare's slice attention measured near-uniform,
        normalised entropy 0.983): ``per_finding`` = one slice query per (view, finding) and one task query per finding,
        each finding pooled and scored separately (the paper's per-task design, inside one multi-label model);
        ``temperature`` = learnable log-scale on both pooling softmaxes (init 0 = the paper's 1/sqrt(d));
        ``lora_mlp`` = LoRA also on mlp.fc1/fc2; ``finetune_last`` > 0 = NO LoRA, the last N blocks fully trainable
        (shared by all views), the control that isolates LoRA vs fine-tuning."""
        super().__init__()
        import timm
        kw = dict(img_size=img) if "dinov2" in backbone or "dinov3" in backbone else {}
        self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kw)
        if finetune_last > 0:
            for p_ in self.vit.parameters():
                p_.requires_grad = False
            for blk in self.vit.blocks[-finetune_last:]:
                for p_ in blk.parameters():
                    p_.requires_grad = True
            for p_ in self.vit.norm.parameters():
                p_.requires_grad = True
            self.n_wrapped = 0
        else:
            self.n_wrapped = apply_view_lora(self.vit, n_views, r, alpha, mlp=lora_mlp)
        self.per_finding, self.n_out = per_finding, n_out
        # Activation checkpointing is done PER VIEW (see forward), never with timm's per-block checkpointing: the active
        # adapter is module state, and a block recomputed during backward would read whichever view was set LAST.
        # Measured 2026-10-04: per-block checkpointing gave gradients up to 177 % off and wrecked the first run (viscacha).
        self.grad_ckpt = grad_ckpt
        d = self.vit.num_features
        self.d, self.n_views = d, n_views
        if per_finding:
            self.view_q = nn.Parameter(torch.empty(n_views, n_out, d))
            self.task_q = nn.Parameter(torch.empty(n_out, d))
            self.head_w = nn.Parameter(torch.zeros(n_out, d))   # one linear readout per finding
            self.head_b = nn.Parameter(torch.zeros(n_out))
            self.head = None
        else:
            self.view_q = nn.Parameter(torch.empty(n_views, d))
            self.task_q = nn.Parameter(torch.empty(d))
            self.head = nn.Linear(d, n_out)
        nn.init.trunc_normal_(self.view_q, std=0.02)      # App. A1: truncated normal, std 0.02
        nn.init.trunc_normal_(self.task_q, std=0.02)
        if per_finding:
            nn.init.normal_(self.head_w, std=d ** -0.5)
        self.log_tau = nn.Parameter(torch.zeros(2)) if temperature else None   # [slice pool, view pool]
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def set_view(self, v: int) -> None:
        for m in self.vit.modules():
            if isinstance(m, (ViewLoRALinear, ViewLoRAConv)):
                m.view = v

    def encode_slices(self, x: torch.Tensor, v: int) -> torch.Tensor:
        """``x`` (M, H, W) single-channel slices (any scale) -> (M, d) last-block class tokens under view v's adapter."""
        self.set_view(v)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1)
        x = (x - self.im_mean.to(x.dtype)) / self.im_std.to(x.dtype)
        return self.vit.forward_features(x)[:, 0]

    def forward(self, vols: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """``vols`` (B, V, S, H, W) float, ``present`` (B, V) bool -> logits (B, n_out)."""
        B, V, S = vols.shape[:3]
        emb = vols.new_zeros(B, V, self.n_out, self.d) if self.per_finding else vols.new_zeros(B, V, self.d)
        for v in range(V):
            idx = present[:, v].nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            xs = vols[idx, v].reshape(-1, *vols.shape[-2:])
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                # the view index travels into the checkpointed call, so recomputation selects the same adapter
                h = torch.utils.checkpoint.checkpoint(self.encode_slices, xs, v, use_reentrant=False)
            else:
                h = self.encode_slices(xs, v)
            h = h.view(len(idx), S, self.d)
            if self.per_finding:
                emb[idx, v] = self._pool_k(h, self.view_q[v], 0).to(emb.dtype)  # (n, K, d)
            else:
                emb[idx, v] = attention_pool(h, self.view_q[v], scale=self._tau(0)).to(emb.dtype)
        if self.per_finding:
            # per finding k: softmax over present views of <e_vk, task_q_k>
            s = torch.einsum("bvkd,kd->bvk", emb.float(), self.task_q.float()) / math.sqrt(self.d) * self._tau(1)
            m = present | ~present.any(dim=1, keepdim=True)
            s = s.masked_fill(~m.unsqueeze(-1), float("-inf"))
            a = torch.softmax(s, dim=1)                                           # (B, V, K)
            e = torch.einsum("bvk,bvkd->bkd", a, emb.float())                     # (B, K, d)
            return (e * self.head_w.float()).sum(-1) + self.head_b.float()
        return self.head(attention_pool(emb, self.task_q, present, scale=self._tau(1)))

    def _tau(self, i: int) -> float | torch.Tensor:
        return 1.0 if self.log_tau is None else self.log_tau[i].exp()

    def _pool_k(self, h: torch.Tensor, q: torch.Tensor, i: int) -> torch.Tensor:
        """Per-finding slice pooling: ``h`` (n, S, d), ``q`` (K, d) -> (n, K, d), softmax over S for each finding."""
        s = torch.einsum("nsd,kd->nks", h.float(), q.float()) / math.sqrt(self.d) * self._tau(i)
        return torch.einsum("nks,nsd->nkd", torch.softmax(s, dim=-1), h.float())

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Only what was trained (adapters, queries, head); the frozen backbone comes from the timm weights."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}

    def param_groups(self, lr_lora: float, wd_lora: float, lr_head: float, wd_head: float,
                     lr_ft: float = 8e-6, wd_ft: float = 0.02) -> list[dict]:
        is_lora = lambda n: n.endswith(".A") or n.endswith(".B")   # noqa: E731
        lora = [p for n, p in self.named_parameters() if p.requires_grad and is_lora(n)]
        ft = [p for n, p in self.named_parameters() if p.requires_grad and n.startswith("vit.") and not is_lora(n)]
        rest = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("vit.")]
        groups = [{"params": rest, "lr": lr_head, "weight_decay": wd_head, "name": "queries+head"}]
        if lora:
            groups.append({"params": lora, "lr": lr_lora, "weight_decay": wd_lora, "name": "lora"})
        if ft:
            groups.append({"params": ft, "lr": lr_ft, "weight_decay": wd_ft, "name": "finetune"})
        return groups


def focal_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor, gamma: float = 2.0,
               alpha: float = 0.25) -> torch.Tensor:
    """App. A3 focal loss, written for soft targets (y in [0, 1]) and per-cell weights, weighted mean over cells."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    p = torch.sigmoid(logits.float())
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (w * a_t * (1 - p_t).pow(gamma) * bce).sum() / w.sum().clamp_min(1e-6)


# ---------------------------------------------------------------------------------------------------- augmentation
# Anatomical axis of each array axis (z = slice axis, h, w) per plane, for the cache's normalised left-knee stacks.
PLANE_AXES = {"Sagittal": ("ML", "SI", "AP"), "Coronal": ("AP", "SI", "ML"), "Axial": ("SI", "AP", "ML")}


def zscore(vols: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Per-volume z-score (App. B1, MRI). ``vols`` (B, V, S, H, W) float; absent views stay 0."""
    m = vols.mean(dim=(2, 3, 4), keepdim=True)
    s = vols.std(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
    return ((vols - m) / s) * present[:, :, None, None, None]


def augment_study(vols: torch.Tensor, present: torch.Tensor, planes: list[str], y: torch.Tensor, w: torch.Tensor,
                  side_pairs: list[tuple[int, int]]):
    """App. A3 nnU-Net augmentation, anisotropic form. ``vols`` (B, V, S, H, W) z-scored float on the GPU.

    -> (vols, y, w). Probabilities and ranges are the paper's: per-axis flips p 0.5; rotation +-30 deg p 0.2; zoom
    0.7-1.4 p 0.2; translation +-10 px p 0.2; noise p 0.25 (std U(0, 0.1)); blur p 0.2 (sigma 0.5-1.0); brightness
    x0.75-1.25 p 0.15; contrast 0.75-1.25 p 0.15 (range kept); low-res p 0.2 (zoom 0.5-1.0, in-plane); gamma
    0.7-1.5 with inversion p 0.1 then without p 0.3, statistics retained (nnU-Net's defaults).
    """
    B, V, S, H, W = vols.shape
    dev = vols.device
    x = vols.reshape(B * V, S, H, W).clone()
    n = B * V

    def coin(p: float, shape=(n,)) -> torch.Tensor:
        return torch.rand(shape, device=dev) < p

    def uni(lo: float, hi: float, shape=(n,)) -> torch.Tensor:
        return torch.empty(shape, device=dev).uniform_(lo, hi)

    # spatial, in-plane, one transform per volume (same on every slice); zero padding = the z-scored mean (nnU-Net)
    rot = uni(-30, 30) * math.pi / 180 * coin(0.2)
    zoom = torch.where(coin(0.2), uni(0.7, 1.4), torch.ones(n, device=dev))
    shift = uni(-10, 10, (n, 2)) * 2.0 / torch.tensor([W, H], device=dev) * coin(0.2).unsqueeze(1)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(rot) / zoom, -torch.sin(rot) / zoom
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(rot) / zoom, torch.cos(rot) / zoom
    theta[:, :, 2] = shift
    moved = (rot != 0) | (zoom != 1) | (shift.abs().sum(1) > 0)
    if bool(moved.any()):
        xs = x[moved]
        grid = F.affine_grid(theta[moved], xs.shape, align_corners=False)
        x[moved] = F.grid_sample(xs, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x = x.view(B, V, S, H, W)

    # flips: one draw per study per anatomical axis, applied to every view; ML flips swap the side labels
    y, w = y.clone(), w.clone()
    for ax in ("ML", "SI", "AP"):
        f = coin(0.5, (B,))
        if not bool(f.any()):
            continue
        for v, plane in enumerate(planes):
            dim = 2 + PLANE_AXES[plane].index(ax)        # 2 = z, 3 = h, 4 = w within (B, V, S, H, W)
            x[f, v] = torch.flip(x[f, v], dims=[dim - 1])
        if ax == "ML":
            for a, b in side_pairs:
                y[f, a], y[f, b] = y[f, b].clone(), y[f, a].clone()
                w[f, a], w[f, b] = w[f, b].clone(), w[f, a].clone()
    x = x.reshape(n, S, H, W)

    # intensity, per volume
    sh = (n, 1, 1, 1)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    x = x + coin(0.25).view(sh) * torch.randn_like(x) * uni(0.0, 0.1).view(sh) * std
    blur = coin(0.2)
    if bool(blur.any()):
        xb = x[blur]
        m = xb.shape[0]
        sig = uni(0.5, 1.0, (m,))
        r = torch.arange(-2, 3, device=dev, dtype=x.dtype)
        k = torch.exp(-(r[None] ** 2) / (2 * sig[:, None] ** 2))
        k = k / k.sum(1, keepdim=True)
        t = xb.transpose(0, 1)                             # (S, m, H, W): volumes as groups
        t = F.conv2d(F.pad(t, (2, 2, 0, 0), mode="replicate"), k.view(m, 1, 1, 5), groups=m)
        t = F.conv2d(F.pad(t, (0, 0, 2, 2), mode="replicate"), k.view(m, 1, 5, 1), groups=m)
        x[blur] = t.transpose(0, 1)
    x = x * torch.where(coin(0.15), uni(0.75, 1.25), torch.ones(n, device=dev)).view(sh)
    c_on = coin(0.15)
    if bool(c_on.any()):
        xc = x[c_on]
        mu = xc.mean(dim=(1, 2, 3), keepdim=True)
        lo, hi = xc.amin(dim=(1, 2, 3), keepdim=True), xc.amax(dim=(1, 2, 3), keepdim=True)
        x[c_on] = ((xc - mu) * uni(0.75, 1.25, (xc.shape[0],)).view(-1, 1, 1, 1) + mu).clamp(lo, hi)
    for i in coin(0.2).nonzero(as_tuple=True)[0].tolist():
        f = float(uni(0.5, 1.0, (1,)))
        small = F.interpolate(x[i:i + 1], size=(max(1, int(H * f)), max(1, int(W * f))), mode="nearest")
        x[i:i + 1] = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)
    for p_g, invert in ((0.1, True), (0.3, False)):
        g = coin(p_g)
        if not bool(g.any()):
            continue
        xg = (-x[g]) if invert else x[g]
        mu, sd = xg.mean(dim=(1, 2, 3), keepdim=True), xg.std(dim=(1, 2, 3), keepdim=True)
        lo, hi = xg.amin(dim=(1, 2, 3), keepdim=True), xg.amax(dim=(1, 2, 3), keepdim=True)
        z = ((xg - lo) / (hi - lo).clamp_min(1e-6)) ** uni(0.7, 1.5, (xg.shape[0],)).view(-1, 1, 1, 1)
        z = z * (hi - lo) + lo
        z = (z - z.mean(dim=(1, 2, 3), keepdim=True)) / z.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6) * sd + mu
        x[g] = (-z) if invert else z
    x = x.view(B, V, S, H, W) * present[:, :, None, None, None]
    return x, y, w
