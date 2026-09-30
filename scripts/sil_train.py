"""Train the SEPARATE subset-invariant latent model (`antechinus`) and measure whether it did what it promises.

Self-supervised: the 12 labels are NEVER used to train, only to read the latent afterwards with a linear probe.
Runs on the frozen pretrained DINOv2-B feature bank, whose encoder never saw these studies, so training on all
4,407 leaks nothing into any fold.

The evaluation is the point. For each held-out fold we fit a logistic-regression probe on the OTHER folds' latents
and score the held-out fold from the latent computed on (a) every series, (b) two random series, (c) one. Two
numbers matter:
  invariance  how far the subset latent sits from the SAME study's full-set latent, in units of the median
              distance between DIFFERENT studies' full-set latents. The frozen classifier embedding scores
              0.31 (drop one) / 0.65 (keep 2) / 1.08 (keep 1) -- this model has to beat that.
  usefulness  the probe AUC gap between the full-set latent and the subset latent. Invariance is worthless if it
              was bought by discarding what the series say.
An untrained mean-pool baseline over the same summaries is reported alongside, because a latent that only matches
a mean pool has earned nothing.

  uv run python scripts/sil_train.py --epochs 40
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from rsna_baseline.config import TARGETS
from dualstage.sil import SubsetLatent, losses, losses_det, random_subset  # noqa: E402


DET = [0]


def macro(y, p):
    s = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if y[:, j].min() != y[:, j].max()]
    return float(np.mean(s))


@torch.no_grad()
def latents(model, F_, M_, dev, mask_override=None, batch=256):
    mu_out, h_out = [], []
    for b0 in range(0, len(F_), batch):
        f = torch.from_numpy(F_[b0:b0 + batch]).float().to(dev)
        m = torch.from_numpy(M_[b0:b0 + batch]).float().to(dev)
        mm = m if mask_override is None else torch.from_numpy(mask_override[b0:b0 + batch]).float().to(dev)
        h, mu, lv = model.experts(f)
        if DET[0]:
            w0 = mm.unsqueeze(-1)
            mj = (mu * w0).sum(1) / w0.sum(1).clamp_min(1e-6)
        else:
            mj, _ = model.poe(mu, lv, mm)
        mu_out.append(mj.cpu().numpy())
        w = mm.unsqueeze(-1)
        h_out.append(((h * w).sum(1) / w.sum(1).clamp_min(1e-6)).cpu().numpy())   # untrained-style mean pool
    return np.concatenate(mu_out), np.concatenate(h_out)


def drift(zs, zf):
    ref = np.median(np.linalg.norm(zf[:, None, :] - zf[None, :200, :], axis=-1)[:, 1:])
    return float(np.median(np.linalg.norm(zs - zf, axis=1) / ref))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=Path, default=PROJECT / "cache" / "featbank_dinov2b_pre")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dz", type=int, default=128)
    ap.add_argument("--depth", type=int, default=0, help="extra residual blocks in the per-series encoder")
    ap.add_argument("--beta", type=float, default=0.01, help="weight on KL(q(z|full) || prior)")
    ap.add_argument("--gamma", type=float, default=1.0, help="weight on held-out series reconstruction")
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--text-emb", type=Path, default=PROJECT / "cache" / "report_emb_bge-m3",
                    help="directory with emb_nolang.npy + uids.npy. The report is train-time only and is used ONLY "
                         "as a decoder target here; it never reaches inference.")
    ap.add_argument("--text-lambda", type=float, default=1.0, help="weight on the report-embedding term; 0 disables")
    ap.add_argument("--text-emb2", type=Path, default=None,
                    help="a SECOND report embedding (different text encoder) as an extra target. The ablation "
                         "showed the report is the whole mechanism (+0.0636); two independent views of the same "
                         "report may carry more of it than one, at no inference cost.")
    ap.add_argument("--no-subset", type=int, default=0,
                    help="drop the subset-agreement and held-out-reconstruction terms, keeping only the report. "
                         "The ablation put those two at +0.0061 combined -- this asks whether they add anything "
                         "at all on top of the text signal.")
    ap.add_argument("--deterministic", type=int, default=0,
                    help="rung 3a: no variance anywhere; cosine alignment of subset to full. Prove the latent "
                         "beats the raw-feature baseline before the posterior goes back in.")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=PROJECT / "outputs" / "subset_latent" / "antechinus.json")
    ap.add_argument("--save-preds", type=Path, default=None,
                    help="write the FULL-SET probe predictions (OOF) so the latent can be correlated against the "
                         "supervised systems -- the only number that decides whether it earns a blend slot")
    ap.add_argument("--rules", default="full,keep2,keep1", help="which subset rules to evaluate")
    ap.add_argument("--eval-spread", type=int, default=0,
                    help="take the eval windows evenly spaced rather than the first k")
    ap.add_argument("--win-k", type=int, default=0,
                    help="window distillation: pull a student that sees only the first WIN_K windows toward the "
                         "full-width latent, so the cheap-to-deploy model inherits the expensive one's accuracy")
    ap.add_argument("--win-lambda", type=float, default=1.0)
    ap.add_argument("--eval-k", type=int, default=0,
                    help="evaluate using only the first K of the bank's 16 windows per series. Deployability "
                         "check: at k=16 a shipped member costs ~96 triplets/study (~5.7 h of the 9 h cap); at "
                         "k=6 it costs ~2.1 h. The window pool is attention-based, so it SHOULD tolerate this.")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    DET[0] = int(a.deterministic)

    F_ = np.load(a.bank / "feats.npy").astype(np.float16)
    F_eval = F_
    # The whole bank is ~620 MB; the card has 32 GB. Keeping it resident and indexing ON the GPU turns these
    # probes from CPU-bound to GPU-bound: previously each batch did a numpy fancy-index gather plus a CPU
    # fp16->fp32 cast of 4.7 M values, which pinned 30 of 32 cores at 0% GPU utilisation.
    M_ = np.load(a.bank / "mask.npy").astype(np.float32)
    FG = torch.from_numpy(F_).to(dev)
    MG = torch.from_numpy(M_).to(dev)
    Y = (np.load(a.bank / "y.npy") > 0.5).astype(int)
    fold = np.load(a.bank / "fold.npy").astype(int)
    print(f"bank {F_.shape}, present per study {np.bincount((M_ > .5).sum(1).astype(int))}", flush=True)

    T = None
    if a.text_lambda > 0:
        te = np.load(a.text_emb / "emb_nolang.npy").astype(np.float32)
        if a.text_emb2 is not None:
            # TWO independent readings of the same report. Each is L2-normalised first so neither encoder's
            # scale dominates, then concatenated: a cosine on the concatenation is the average of the two
            # cosines. The report never reaches inference, so a second target costs nothing at test time.
            t2 = np.load(a.text_emb2 / "emb_nolang.npy").astype(np.float32)
            u2 = [str(x) for x in np.load(a.text_emb2 / "uids.npy", allow_pickle=True)]
            p2 = {u: i for i, u in enumerate(u2)}
            bu0 = json.load(open(a.bank / "uids.json"))
            t2 = t2[[p2[u] for u in bu0]]
            n1 = te / np.clip(np.linalg.norm(te, axis=1, keepdims=True), 1e-6, None)
            n2 = t2 / np.clip(np.linalg.norm(t2, axis=1, keepdims=True), 1e-6, None)
            te = np.concatenate([n1, n2], 1)
            print(f"two report encoders concatenated -> {te.shape}", flush=True)
        tu = [str(x) for x in np.load(a.text_emb / "uids.npy", allow_pickle=True)]
        bu = json.load(open(a.bank / "uids.json"))
        pos = {u: i for i, u in enumerate(tu)}
        miss = [u for u in bu if u not in pos]
        if miss:
            raise SystemExit(f"{len(miss)} bank studies have no report embedding, e.g. {miss[:2]}")
        T = te[[pos[u] for u in bu]]                       # ALIGNED by study id, never by row order
        T = T / np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-6, None)
        print(f"report embeddings {T.shape}, aligned to the bank by uid", flush=True)

    TG = torch.from_numpy(T).to(dev) if T is not None else None
    model = SubsetLatent(feat_dim=F_.shape[-1], dz=a.dz, n_slot=F_.shape[1],
                         text_dim=(T.shape[1] if T is not None else 0), depth=a.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(F_)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * ((n + a.batch - 1) // a.batch))
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(n); tot = {}
        for b0 in range(0, n, a.batch):
            sel = perm[b0:b0 + a.batch]
            si = torch.from_numpy(sel).to(dev)
            f = FG[si].float()
            m = MG[si].float()
            sub = random_subset(m, a.keep_p)
            if a.deterministic:
                tt = TG[si] if T is not None else None
                terms, zstd = losses_det(model, f, m, sub, a.gamma, tt, a.text_lambda, a.win_k, a.win_lambda,
                                         bool(a.no_subset))
            else:
                terms, zstd = losses(model, f, m, sub, a.beta, a.gamma), float("nan")
            loss = sum(w * t for t, w in terms.values())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            for k, (t, _) in terms.items():
                tot[k] = tot.get(k, 0.0) + float(t.detach())
        if ep == 0 or (ep + 1) % 10 == 0:
            nb = (n + a.batch - 1) // a.batch
            print(f"  ep {ep+1:3d}  " + "  ".join(f"{k} {v/nb:.4f}" for k, v in tot.items())
                  + (f"  z_std {zstd:.4f}" if zstd == zstd else ""), flush=True)

    # ---- evaluation ------------------------------------------------------------------
    model.eval()
    rng = np.random.default_rng(a.seed)
    subsets = {"full": M_}
    for name, kx in (("keep2", 2), ("keep1", 1)):
        s = np.zeros_like(M_)
        for i in range(n):
            p = np.flatnonzero(M_[i] > 0.5)
            s[i, rng.choice(p, size=min(kx, len(p)), replace=False)] = 1.0
        subsets[name] = s
    if a.eval_k:
        # The bank's 16 windows are triplet centres spread along the series (linspace), so the FIRST k of them
        # cover only the opening ~k/16 of the stack. `--eval-spread` instead takes k evenly spaced indices, which
        # is what `load_triplets(k)` would actually give at inference. The two are NOT the same input.
        idx = (np.linspace(0, F_.shape[2] - 1, a.eval_k).round().astype(int) if a.eval_spread
               else np.arange(a.eval_k))
        F_eval = F_[:, :, idx]
        print(f"EVAL USES windows {list(idx)} of {F_.shape[2]}", flush=True)
    Z = {k: latents(model, F_eval, M_, dev, mask_override=v) for k, v in subsets.items()}
    # TRUE do-nothing reference: masked mean of the RAW bank features. The "meanpool" column above uses the
    # model's own learned layers, so it is not a baseline -- an untrained model made it read at chance too.
    raw = {}
    for k, v in subsets.items():
        w = (v > 0.5).astype(np.float32)[:, :, None]
        raw[k] = (F_eval.astype(np.float32).mean(2) * w).sum(1) / np.clip(w.sum(1), 1e-6, None)
    res = {"epochs": a.epochs, "dz": a.dz, "beta": a.beta, "gamma": a.gamma, "keep_p": a.keep_p, "rules": {}}
    for name in [r for r in a.rules.split(",") if r]:
        zl, zm = Z[name]
        row = {}
        for tag, z in (("latent", zl), ("meanpool", zm), ("raw", raw[name])):
            pr = np.zeros_like(Y, float)
            for f in range(5):
                tr, te = fold != f, fold == f
                ref_full = raw["full"] if tag == "raw" else Z["full"][0 if tag == "latent" else 1]
                zf_tr = ref_full[tr]                                 # probe always FIT on full-set vectors
                for j in range(Y.shape[1]):
                    if Y[tr, j].min() == Y[tr, j].max():
                        continue
                    lr_ = LogisticRegression(max_iter=2000, C=1.0).fit(zf_tr, Y[tr, j])
                    pr[te, j] = lr_.predict_proba(z[te])[:, 1]
            row[tag] = {"auc": macro(Y, pr), "drift": drift(z, ref_full)}
            if a.save_preds is not None and name == "full" and tag == "latent":
                import pandas as pd
                uu = json.load(open(a.bank / "uids.json"))
                df = pd.DataFrame(pr, columns=[f"pred__{t}" for t in TARGETS])
                df.insert(0, "fold", fold); df.insert(0, "StudyInstanceUID", uu)
                for j, t in enumerate(TARGETS):
                    df[f"true__{t}"] = Y[:, j]
                a.save_preds.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(a.save_preds, index=False)
                print(f"  saved OOF probe predictions -> {a.save_preds}", flush=True)
        res["rules"][name] = row
        print(f"  {name:5s} " + "   ".join(f"{t} AUC {row[t]['auc']:.4f} drift {row[t]['drift']:.3f}"
                                              for t in ("latent", "meanpool", "raw")), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
