"""Multi-fidelity Bayesian hyperparameter search around the indri recipe, on one fold.

Why: every knob of indri (lr-encoder 8e-6, unfreeze-last 9, lr-new 1e-3, adapter lr 1e-5, jitter 3, EMA 0.999,
k_train 4) was inherited or moved one at a time. This searches them JOINTLY.

How:
  * Optuna TPE sampler (multivariate) proposes a config; the trainer (`scripts/train_v2_folds.py`, untouched) is
    launched as a SUBPROCESS into its own run dir `models/<study>-t<NNN>/`.
  * The wrapper tails `fold<F>_curve.jsonl`, reports the running-best holdout macro AUC at k_eval=6 (the selection
    metric) to the pruner every epoch, and kills the trainer's process group when the pruner says so.
    Pruner: successive halving (ASHA-style, rungs min_resource * rf**i epochs: 4/8/16/32 by default) or Hyperband.
  * indri's own fold-0 curve (`models/indri/fold0_curve.jsonl`) is injected as a completed reference trial, so the
    pruner compares the first real trial against indri instead of promoting it blindly. It costs no GPU time.
  * Storage is sqlite (`outputs/hpo/<study>.db`): a crashed wrapper resumes; a trial that was RUNNING when it died is
    marked FAIL and re-enqueued with the same params and the same run dir, and the trainer resumes from resume.pt.
  * Budget: `--gpu-hours` covers search + confirmation. The confirmation reserve (top-N on fold 3 + k16/k22 reads of
    the fold-0 best.pt) is set aside first; the search stops starting new trials when the rest is spent.
  * Final step (`--confirm-top N`, default 2): fold-0 k16/k22 eval-only reads of the top configs, then a full
    unpruned run of each on fold 3 (screen-promotion ladder: fold 0 -> fold 3). Nothing is a gain before that.

Outputs: outputs/hpo/<study>.db, outputs/hpo/<study>_summary.md, models/<study>-t<NNN>/ (config.json written BEFORE
launch so a pruned trial is still rerunnable by path; completed trials are registered with register_folds.py).

Usage (real):  uv run python scripts/hpo_indri.py --study zacatuche --gpu-hours 18
CPU smoke:     see NEXT_STEPS_hpo.md (`--trainer <dummy>` or `--trainer-extra "--subset-n 8"`, `--runs-root
               outputs/smoke_runs/hpo`, `--no-gpu-wait`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "2")
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import thread_guard  # noqa: F401  (first: caps BLAS threads before numpy/optuna load)

# isort: split
import monitor_hook  # noqa: F401

# isort: split
import argparse
import json
import re
import shlex
import signal
import subprocess
import time
import warnings
from datetime import datetime

import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.trial import TrialState

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

MIX_LABELS = "cache/labels_v2jev_mean/report_labels_v2jev_mean.csv"

# indri = outputs/kouprey/queue_v34t.sh INDRI, minus the searched flags (those come from the trial).
INDRI_FIXED = [
    "--k-eval", "6", "--batch", "4", "--seed", "2026", "--meta", "1", "--lr-schedule", "onecycle",
    "--window-mil", "0", "--xv-lq", "anchor", "--backbone", "vit_base_patch14_dinov2.lvd142m",
    "--factor-lora-r", "8", "--factor-lora-alpha", "16", "--factor-lora-lr-ratio", "16", "--xv-lq-join", "add",
    "--patience", "10", "--resume", "--train-label-table", MIX_LABELS,
]

# indri's values of the searched knobs. Injected as the reference trial; must lie inside SPACE.
INDRI_PARAMS = {"lr_encoder": 8e-6, "unfreeze_last": 9, "lr_new": 1e-3, "factor_lora_lr": 1e-5,
                "slice_jitter": 3, "ema_decay": 0.999, "k_train": 4}

SPACE = {
    "lr_encoder": FloatDistribution(3e-6, 3e-5, log=True),
    "unfreeze_last": CategoricalDistribution([6, 9, 12]),
    "lr_new": FloatDistribution(3e-4, 3e-3, log=True),
    "factor_lora_lr": FloatDistribution(3e-6, 3e-5, log=True),
    "slice_jitter": CategoricalDistribution([0, 2, 3, 5]),   # 0 = slice aug OFF (trainer default +-1 jitter)
    "ema_decay": CategoricalDistribution([0.0, 0.999, 0.9995]),
    "k_train": CategoricalDistribution([4, 6, 8]),
}

# indri fold-0 / fold-3 references (models/indri, models/indri-f3, CLAUDE.md k16 row).
REF = {"indri_f0_k6": 0.8827, "indri_f0_k16": 0.8833, "indri_f0_k22": 0.8835, "indri_f3_k6": 0.8783}

# Measured: indri fold 0 / fold 3 on the 5090, k_train 4, unfreeze 9 = ~365 s/epoch (outputs/kouprey/indri*.log);
# best epoch 22 / 24, early stop at 32 / 34 -> ~33 epochs per full unpruned trial.
INDRI_SEC_PER_EPOCH = 365.0
FULL_TRIAL_EPOCHS = 33
OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory")


def log(msg: str) -> None:
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ search space ---
def suggest(trial: optuna.Trial) -> dict:
    return {name: (trial.suggest_float(name, d.low, d.high, log=d.log) if isinstance(d, FloatDistribution)
                   else trial.suggest_categorical(name, list(d.choices)))
            for name, d in SPACE.items()}


def params_to_args(p: dict, ckpt_at_k: int) -> list[str]:
    a = ["--lr-encoder", f"{p['lr_encoder']:.4g}", "--unfreeze-last", str(p["unfreeze_last"]),
         "--lr-new", f"{p['lr_new']:.4g}", "--factor-lora-lr", f"{p['factor_lora_lr']:.4g}",
         "--ema-decay", f"{p['ema_decay']:g}", "--k-train", str(p["k_train"])]
    if p["slice_jitter"] > 0:
        a += ["--slice-aug-from-epoch", "1", "--slice-jitter", str(p["slice_jitter"])]
    else:
        a += ["--slice-aug-from-epoch", "0"]
    # Activation checkpointing: same math, ~30 % more compute; k_train 8 needed it on gelada. factor-LoRA sets its
    # view tags inside the checkpointed function (src/dualstage/lora.py), so it is checkpoint-safe.
    if p["k_train"] >= ckpt_at_k:
        a.append("--grad-ckpt")
    return a


def est_epoch_s(p: dict, base: float, ckpt_at_k: int) -> float:
    """ESTIMATE, not measured: ~75 % of an indri epoch is training (scales with k_train and trainable depth),
    the rest is holdout + train-metric scoring at fixed k_eval."""
    train = 0.75 * (p["k_train"] / 4) * (1 + 0.10 * (p["unfreeze_last"] - 9) / 3)
    if p["k_train"] >= ckpt_at_k:
        train *= 1.3
    return base * (train + 0.25)


# ------------------------------------------------------------------------------------------------ process -------
def kill_group(proc: subprocess.Popen) -> None:
    """SIGTERM the trainer's whole process group (uv -> python), escalate to SIGKILL, then confirm it is gone."""
    if proc.poll() is not None:
        return
    pgid = os.getpgid(proc.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)
        proc.wait(timeout=30)
    # children may outlive the leader; check the group is empty
    for _ in range(30):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)
    raise RuntimeError(f"process group {pgid} still alive after SIGKILL")


def gpu_free_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    used, total = (float(x) for x in out.split(","))
    return (total - used) / 1024


def wait_for_gpu(min_free_gb: float, poll: float) -> None:
    while True:
        free = gpu_free_gb()
        if free is None:
            raise RuntimeError("nvidia-smi unavailable; pass --no-gpu-wait only for CPU smoke runs")
        if free >= min_free_gb:
            return
        log(f"GPU: {free:.1f} GB free < {min_free_gb} GB -> waiting")
        time.sleep(poll)


def read_curve(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:   # a line being written right now
                break
    # a resumed trainer appends; keep the last row per epoch
    by_ep = {int(r["epoch"]): r for r in rows}
    return [by_ep[e] for e in sorted(by_ep)]


def collapsed(rows: list[dict]) -> str | None:
    """Same rule as the queue watchdog (queue_v34t.sh collapsed())."""
    mx = 0.0
    for r in rows:
        mx = max(mx, r["train"])
        if r["epoch"] >= 2 and (r["train"] < 0.70 or r["train"] < mx - 0.10):
            return f"ep{r['epoch']} train {r['train']:.4f} (max {mx:.4f}) val {r['holdout']:.4f}"
    return None


# ------------------------------------------------------------------------------------------------ study ---------
def spent_s(study: optuna.Study) -> float:
    return sum(float(t.user_attrs.get("wall_s", 0.0)) for t in study.get_trials(deepcopy=False)
               if t.user_attrs.get("kind") == "search")


def n_search(study: optuna.Study) -> int:
    """Search trials started, a resumed trial counted once."""
    requeued = set(study.user_attrs.get("requeued_trials", []))
    return sum(1 for t in study.get_trials(deepcopy=False)
               if t.user_attrs.get("kind") == "search" and t.number not in requeued)


def seed_reference(study: optuna.Study, curve: Path) -> None:
    if any(t.user_attrs.get("kind") == "reference" for t in study.get_trials(deepcopy=False)):
        return
    rows = read_curve(curve)
    if not rows:
        raise SystemExit(f"reference curve missing/empty: {curve}")
    best, iv = -1.0, {}
    for r in rows:
        best = max(best, float(r["holdout"]))
        iv[int(r["epoch"])] = best
    study.add_trial(optuna.trial.create_trial(
        params=INDRI_PARAMS, distributions=SPACE, value=best, intermediate_values=iv,
        user_attrs={"kind": "reference", "run_dir": str(curve.parent), "epochs_run": len(rows),
                    "note": "indri fold-0 curve injected as a completed trial (no GPU spent)"}))
    log(f"reference trial injected from {curve}: best {best:.4f} over {len(rows)} epochs")


def _kill_stale_trainer(pid: int | None, run_dir: str) -> None:
    """A wrapper killed with SIGKILL leaves its trainer running (own session). Kill it before resuming, or two
    trainers would write the same run dir. The cmdline check guards against PID reuse."""
    if not pid:
        return
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return
    if run_dir not in cmdline:
        return
    log(f"stale trainer PID {pid} still running on {run_dir} -> killing its process group")
    os.killpg(pid, signal.SIGTERM)
    for _ in range(90):
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(1)
    os.killpg(pid, signal.SIGKILL)
    time.sleep(2)
    if Path(f"/proc/{pid}").exists():
        raise RuntimeError(f"stale trainer {pid} survived SIGKILL")


def recover_orphans(study: optuna.Study) -> None:
    """Trials left unfinished by a crashed or stopped wrapper -- RUNNING (SIGKILL / power loss) or FAIL with
    `interrupted` (SIGTERM / Ctrl-C) -- are re-enqueued with the same params and run dir, so the next trial resumes
    the trainer from resume.pt (--resume) instead of starting over. Each is re-enqueued once."""
    requeued = set(study.user_attrs.get("requeued_trials", []))
    for t in study.get_trials(deepcopy=False):
        stuck = t.state == TrialState.RUNNING
        interrupted = t.state == TrialState.FAIL and t.user_attrs.get("interrupted")
        if not (stuck or interrupted) or t.number in requeued:
            continue
        rd = t.user_attrs.get("run_dir")
        _kill_stale_trainer(t.user_attrs.get("trainer_pid"), rd or "")
        if rd:
            study.enqueue_trial(t.params, user_attrs={
                "resume_run_dir": rd, "resumed_from_trial": t.number,
                "wall_s_carried": float(t.user_attrs.get("wall_s", 0.0)),
                "grad_ckpt_forced": bool(t.user_attrs.get("grad_ckpt_forced", False))})
        requeued.add(t.number)
        study.set_user_attr("requeued_trials", sorted(requeued))   # finished trials are immutable; use the study
        if stuck:
            study._storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
        log(f"unfinished trial {t.number} ({t.state.name}) -> re-enqueued, resumes run dir {rd}")


class Harness:
    def __init__(self, args: argparse.Namespace, study: optuna.Study, search_budget_s: float):
        self.a = args
        self.study = study
        self.search_budget_s = search_budget_s

    def trainer_cmd(self, extra: list[str], run_dir: Path, fold: int) -> list[str]:
        return (shlex.split(self.a.trainer) + INDRI_FIXED + ["--epochs", str(self.a.epochs)] + extra
                + ["--folds", str(fold), "--out", str(run_dir)] + shlex.split(self.a.trainer_extra))

    def objective(self, trial: optuna.Trial) -> float:
        a = self.a
        p = suggest(trial)
        trial.set_user_attr("kind", "search")
        rd = trial.user_attrs.get("resume_run_dir")
        run_dir = Path(rd) if rd else a.runs_root / f"{a.study}-t{trial.number:03d}"
        trial.set_user_attr("run_dir", str(run_dir))
        wall0 = float(trial.user_attrs.get("wall_s_carried", 0.0))
        grad_ckpt_forced = bool(trial.user_attrs.get("grad_ckpt_forced", False))
        while True:
            targs = params_to_args(p, a.ckpt_at_k)
            if grad_ckpt_forced and "--grad-ckpt" not in targs:
                targs.append("--grad-ckpt")
            cmd = self.trainer_cmd(targs + ["--final-k-eval", ""], run_dir, a.fold)
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = {"hpo_study": a.study, "hpo_trial": trial.number, "base_recipe": "indri (queue_v34t.sh INDRI)",
                   "fold": a.fold, "params": p, "train_label_table": MIX_LABELS, "eval_labels": "v2 + gold",
                   "selection": "fold holdout macro AUC at k_eval 6", "rerun_cmd": shlex.join(cmd),
                   "est_sec_per_epoch": round(est_epoch_s(p, a.sec_per_epoch, a.ckpt_at_k), 1)}
            (run_dir / "hpo_trial.json").write_text(json.dumps(cfg, indent=1))
            if not (run_dir / "scores.json").exists():
                (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
            res = self._run(trial, cmd, run_dir, wall0)
            if res == "oom" and not grad_ckpt_forced and "--grad-ckpt" not in targs:
                log(f"trial {trial.number}: OOM -> retrying with --grad-ckpt (same math, more compute)")
                grad_ckpt_forced = True
                trial.set_user_attr("grad_ckpt_forced", True)
                wall0 = float(trial.user_attrs.get("wall_s", wall0))
                continue
            return res

    def _run(self, trial: optuna.Trial, cmd: list[str], run_dir: Path, wall0: float):
        a = self.a
        if not a.no_gpu_wait:
            wait_for_gpu(a.min_free_gb, a.poll)
        logf = run_dir / "trainer.log"
        log(f"trial {trial.number} START {run_dir.name}: {json.dumps(trial.params)}")
        t0 = time.time()
        with logf.open("a") as fh:
            proc = subprocess.Popen(cmd, cwd=PROJECT, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"})
        trial.set_user_attr("trainer_pid", proc.pid)
        curve = run_dir / f"fold{a.fold}_curve.jsonl"
        seen, best, ep_times, last_t = 0, -1.0, [], t0
        try:
            while True:
                done = proc.poll() is not None
                rows = read_curve(curve)
                for r in rows[seen:]:
                    best = max(best, float(r["holdout"]))
                    trial.report(best, step=int(r["epoch"]))
                    now = time.time()
                    if seen > 0 or wall0 == 0:
                        ep_times.append(now - last_t)
                    last_t = now
                    seen += 1
                    wall = wall0 + now - t0
                    trial.set_user_attr("wall_s", wall)
                    trial.set_user_attr("epochs_run", seen)
                    trial.set_user_attr("best_so_far", best)
                    log(f"trial {trial.number} ep{r['epoch']:>2} holdout {r['holdout']:.4f} best {best:.4f} "
                        f"train {r['train']:.4f}  ({wall / 3600:.2f} h)")
                    why = collapsed(rows[:seen])
                    if why:
                        trial.set_user_attr("pruned_by", f"collapse {why}")
                        raise optuna.TrialPruned()
                    if trial.should_prune():
                        trial.set_user_attr("pruned_by", f"pruner @ep{r['epoch']}")
                        raise optuna.TrialPruned()
                wall = wall0 + time.time() - t0
                trial.set_user_attr("wall_s", wall)
                if spent_s(self.study) > self.search_budget_s + a.grace_hours * 3600:
                    trial.set_user_attr("pruned_by", "budget hard stop")
                    raise optuna.TrialPruned()
                if done:
                    break
                time.sleep(a.poll)
        except BaseException as exc:
            kill_group(proc)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                trial.set_user_attr("interrupted", True)
            trial.set_user_attr("wall_s", wall0 + time.time() - t0)
            if ep_times:
                trial.set_user_attr("sec_per_epoch", sorted(ep_times)[len(ep_times) // 2])
            log(f"trial {trial.number} STOPPED ({trial.user_attrs.get('pruned_by', 'interrupted')}) "
                f"after {seen} epochs, best {best:.4f}")
            raise
        trial.set_user_attr("wall_s", wall0 + time.time() - t0)
        if ep_times:
            trial.set_user_attr("sec_per_epoch", sorted(ep_times)[len(ep_times) // 2])
        tail = logf.read_text()[-20000:]
        if proc.returncode != 0 or not re.search(rf"fold {a.fold}: BEST", tail):
            if OOM_RE.search(tail):
                return "oom"
            err = next((ln for ln in reversed(tail.splitlines()) if "Error" in ln), "no BEST line")
            trial.set_user_attr("failure", err[:300])
            raise RuntimeError(f"trial {trial.number}: trainer rc={proc.returncode}: {err[:300]}")
        trial.set_user_attr("finished", True)
        log(f"trial {trial.number} DONE best {best:.4f} after {seen} epochs")
        return best


# ------------------------------------------------------------------------------------------------ after search --
def run_plain(cmd: list[str], logf: Path) -> str:
    with logf.open("a") as fh:
        rc = subprocess.run(cmd, cwd=PROJECT, stdout=fh, stderr=subprocess.STDOUT, check=False,
                            env={**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"}).returncode
    tail = logf.read_text()[-20000:]
    if rc != 0:
        raise RuntimeError(f"{shlex.join(cmd[:6])}... rc={rc}; see {logf}")
    return tail


def register(run_dir: Path, study: str, note: str, py: list[str]) -> None:
    """register_folds.py rewrites config.json; the HPO fields (params, rerun_cmd) are merged back in."""
    if not (run_dir / "oof.csv").exists():
        log(f"register: {run_dir.name} has no oof.csv (pruned/failed) -> left with its pre-launch config.json")
        return
    run_plain(py + ["scripts/register_folds.py", str(run_dir), "--campaign", f"hpo-{study}", "--note", note],
              run_dir / "register.log")
    cfg = json.loads((run_dir / "config.json").read_text())
    hp = json.loads((run_dir / "hpo_trial.json").read_text())
    cfg["hpo"] = hp
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"registered {run_dir.name}")


def top_trials(study: optuna.Study, n: int) -> list[optuna.trial.FrozenTrial]:
    done = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.user_attrs.get("kind") == "search"]
    return sorted(done, key=lambda t: t.value, reverse=True)[:n]


def confirm_get(study: optuna.Study, number: int) -> dict:
    return dict(study.user_attrs.get(f"confirm_t{number:03d}", {}))


def confirm_set(study: optuna.Study, number: int, key: str, value: float) -> None:
    """Finished trials are immutable in Optuna, so confirmation reads live on the study."""
    c = confirm_get(study, number)
    c[key] = value
    study.set_user_attr(f"confirm_t{number:03d}", c)


def confirm(h: Harness, study: optuna.Study) -> None:
    a = h.a
    py = shlex.split(a.trainer)[:-1]   # interpreter prefix (drop the trainer script) for helper scripts
    for t in top_trials(study, a.confirm_top):
        p = dict(t.params)
        run_dir = Path(t.user_attrs["run_dir"])
        targs = params_to_args(p, a.ckpt_at_k)
        if t.user_attrs.get("grad_ckpt_forced") and "--grad-ckpt" not in targs:
            targs.append("--grad-ckpt")
        # (1) fold-0 k16 / k22 reads of the selected best.pt (eval-only; selection stays at k6)
        kdir = a.runs_root / f"{a.study}-keval"
        for k in (16, 22):
            key = f"f{a.fold}_k{k}"
            if key in confirm_get(study, t.number):
                continue
            tag = f"t{t.number:03d}_k{k}"
            kdir.mkdir(parents=True, exist_ok=True)
            cmd = h.trainer_cmd(targs, kdir, a.fold)
            cmd = [c for c in cmd if c != "--resume"]
            cmd[cmd.index("--k-eval") + 1] = str(k)
            cmd += ["--eval-ckpt", str(run_dir / f"fold{a.fold}" / "best.pt"), "--eval-tag", tag]
            if not a.no_gpu_wait:
                wait_for_gpu(a.min_free_gb, a.poll)
            tail = run_plain(cmd, kdir / "trainer.log")
            m = re.findall(rf"EVAL-ONLY \[{re.escape(tag)}\] fold {a.fold}.*?macro\D*([0-9.]+)", tail)
            if m:
                confirm_set(study, t.number, key, float(m[-1]))
                log(f"trial {t.number} fold {a.fold} k{k}: {float(m[-1]):.4f}")
            else:
                log(f"trial {t.number} k{k}: no EVAL-ONLY line parsed; see {kdir / 'trainer.log'}")
        # (2) full unpruned run on the confirmation fold, k16/k22 read at the end by the trainer
        cdir = a.runs_root / f"{a.study}-t{t.number:03d}-f{a.confirm_fold}"
        if f"f{a.confirm_fold}_k6" not in confirm_get(study, t.number):
            cmd = h.trainer_cmd(targs, cdir, a.confirm_fold)
            cdir.mkdir(parents=True, exist_ok=True)
            hp = {"hpo_study": a.study, "hpo_trial": t.number, "confirm_fold": a.confirm_fold, "params": p,
                  "rerun_cmd": shlex.join(cmd), "train_label_table": MIX_LABELS}
            (cdir / "hpo_trial.json").write_text(json.dumps(hp, indent=1))
            (cdir / "config.json").write_text(json.dumps(hp, indent=1))
            if not a.no_gpu_wait:
                wait_for_gpu(a.min_free_gb, a.poll)
            log(f"CONFIRM trial {t.number} on fold {a.confirm_fold} -> {cdir.name}")
            run_plain(cmd, cdir / "trainer.log")
            rows = read_curve(cdir / f"fold{a.confirm_fold}_curve.jsonl")
            best = max(float(r["holdout"]) for r in rows)
            confirm_set(study, t.number, f"f{a.confirm_fold}_k6", best)
            log(f"trial {t.number} fold {a.confirm_fold} best k6 {best:.4f} (indri {REF['indri_f3_k6']})")
            if not a.no_register:
                register(cdir, a.study, f"HPO {a.study} t{t.number:03d} fold-{a.confirm_fold} confirmation", py)


# ------------------------------------------------------------------------------------------------ summary -------
def fmt_params(p: dict) -> str:
    return (f"lrE {p['lr_encoder']:.2g}, unf {p['unfreeze_last']}, lrN {p['lr_new']:.2g}, "
            f"fLoRA {p['factor_lora_lr']:.2g}, jit {p['slice_jitter']}, ema {p['ema_decay']:g}, k {p['k_train']}")


def write_summary(study: optuna.Study, a: argparse.Namespace, search_budget_s: float) -> Path:
    out = a.out_dir / f"{a.study}_summary.md"
    trials = study.get_trials(deepcopy=False)
    lines = [f"# HPO study `{a.study}` — indri recipe, fold {a.fold}",
             "",
             (f"Updated {datetime.now():%Y-%m-%d %H:%M}. Storage `{a.out_dir / (a.study + '.db')}`. Objective: fold-{a.fold} "
             f"holdout macro AUC at k_eval 6 (running best; selection metric). Pruner: {a.pruner} "
             f"(min_resource {a.min_resource}, reduction factor {a.reduction_factor}). "
             f"Search spent {spent_s(study) / 3600:.2f} h of {search_budget_s / 3600:.2f} h "
             f"(+ confirmation reserve; total --gpu-hours {a.gpu_hours})."),
             "",
             (f"References: indri f0 k6 {REF['indri_f0_k6']}, f0 k16 {REF['indri_f0_k16']}, f0 k22 {REF['indri_f0_k22']}, "
             f"f3 k6 {REF['indri_f3_k6']}. One-fold same-seed noise ~0.0044 (wmil); "
             "the best of N trials on one fold is biased upward (winner's curse), so the fold-3 column is the read."),
             "",
             "| trial | params | epochs run | best k6 | pruned? | state | wall h | s/epoch | run dir |",
             "|---|---|---|---|---|---|---|---|---|"]
    def f4(x) -> str:
        return "-" if x is None else f"{x:.4f}"

    for t in trials:
        kind = t.user_attrs.get("kind", "?")
        val = t.value if t.value is not None else t.user_attrs.get("best_so_far")
        if kind == "reference":
            pruned = "reference"
        elif t.state == TrialState.PRUNED:
            pruned = "yes: " + t.user_attrs.get("pruned_by", "pruner")
        else:
            pruned = "no"
        spe = t.user_attrs.get("sec_per_epoch")
        lines.append(f"| {t.number} | {fmt_params(t.params) if t.params else '-'} | "
                     f"{t.user_attrs.get('epochs_run', '-')} | {f4(val)} | {pruned} | {t.state.name} | "
                     f"{float(t.user_attrs.get('wall_s', 0)) / 3600:.2f} | {'-' if spe is None else round(spe)} | "
                     f"{Path(t.user_attrs.get('run_dir', '-')).name} |")
    tops = top_trials(study, a.confirm_top)
    if tops:
        lines += ["", f"## Confirmation (top {a.confirm_top}: fold {a.fold} k16/k22 reads + fold {a.confirm_fold} run)",
                  "", (f"| trial | f{a.fold} k6 | Δ vs indri | f{a.fold} k16 | f{a.fold} k22 | f{a.confirm_fold} k6 | "
                      f"Δ vs indri f{a.confirm_fold} |"), "|---|---|---|---|---|---|---|"]
        for t in tops:
            c = confirm_get(study, t.number)
            f3, k16, k22 = c.get(f"f{a.confirm_fold}_k6"), c.get(f"f{a.fold}_k16"), c.get(f"f{a.fold}_k22")
            d3 = None if f3 is None else f3 - REF["indri_f3_k6"]
            lines.append(f"| {t.number} | {t.value:.4f} | {t.value - REF['indri_f0_k6']:+.4f} | {f4(k16)} | "
                         f"{f4(k22)} | {f4(f3)} | {'-' if d3 is None else f'{d3:+.4f}'} |")
        lines += ["", ("Gate (screen-promotion ladder): a config is a candidate only if BOTH fold 0 and fold 3 beat "
                      "indri by >= +0.004; then 5 folds; then a single-member LB pair.")]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# ------------------------------------------------------------------------------------------------ main ----------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True, help="rare-animal study name; run dirs are <runs-root>/<study>-t<NNN>")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--confirm-fold", type=int, default=3)
    ap.add_argument("--confirm-top", type=int, default=2, help="0 disables the confirmation step")
    ap.add_argument("--confirm-only", action="store_true", help="skip the search; run confirmation + summary")
    ap.add_argument("--n-trials", type=int, default=40, help="cap on SEARCH trials (reference not counted)")
    ap.add_argument("--gpu-hours", type=float, default=18.0, help="search + confirmation, wall-clock GPU hours")
    ap.add_argument("--grace-hours", type=float, default=1.0,
                    help="a running trial is hard-stopped once search spend exceeds its budget by this much")
    ap.add_argument("--sec-per-epoch", type=float, default=INDRI_SEC_PER_EPOCH,
                    help="indri epoch time for cost estimates (measured 365 s on the 5090)")
    ap.add_argument("--epochs", type=int, default=60, help="trainer --epochs (sets the onecycle length; keep 60)")
    ap.add_argument("--pruner", choices=["sha", "hyperband"], default="sha")
    ap.add_argument("--min-resource", type=int, default=4, help="first rung, epochs")
    ap.add_argument("--reduction-factor", type=int, default=2)
    ap.add_argument("--n-startup", type=int, default=6, help="random trials before TPE models the space")
    ap.add_argument("--sampler-seed", type=int, default=2026)
    ap.add_argument("--k-train-choices", default="4,6,8",
                    help="k_train categories; fixed per study (Optuna refuses a changed space on resume). "
                         "'4,6' halves the worst-case trial cost (k8 needs --grad-ckpt, ~2.2x an indri epoch)")
    ap.add_argument("--ckpt-at-k", type=int, default=8, help="add --grad-ckpt when k_train >= this")
    ap.add_argument("--trainer", default="nice -n 10 uv run --no-sync python scripts/train_v2_folds.py")
    ap.add_argument("--trainer-extra", default="", help="appended to every trainer call (smoke: '--subset-n 8')")
    ap.add_argument("--runs-root", type=Path, default=PROJECT / "models")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "outputs" / "hpo", help="sqlite db + summary.md")
    ap.add_argument("--reference-curve", type=Path, default=PROJECT / "models" / "indri" / "fold0_curve.jsonl")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between curve polls")
    ap.add_argument("--min-free-gb", type=float, default=24.0, help="wait until this much GPU memory is free")
    ap.add_argument("--no-gpu-wait", action="store_true", help="CPU smoke only")
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    # SIGTERM -> SystemExit, so the running trial's trainer is killed and the trial is marked resumable
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    SPACE["k_train"] = CategoricalDistribution([int(k) for k in a.k_train_choices.split(",")])
    if INDRI_PARAMS["k_train"] not in SPACE["k_train"].choices:
        raise SystemExit("--k-train-choices must include indri's k_train 4 (the reference trial)")
    a.runs_root = a.runs_root if a.runs_root.is_absolute() else PROJECT / a.runs_root

    a.out_dir = a.out_dir if a.out_dir.is_absolute() else PROJECT / a.out_dir
    db = a.out_dir / f"{a.study}.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    pruner = (optuna.pruners.SuccessiveHalvingPruner(min_resource=a.min_resource, reduction_factor=a.reduction_factor)
              if a.pruner == "sha" else
              optuna.pruners.HyperbandPruner(min_resource=a.min_resource, max_resource=FULL_TRIAL_EPOCHS,
                                             reduction_factor=a.reduction_factor))
    # The sampler's RNG is not persisted: re-seeding with the same value after a restart would replay the same random
    # startup configs, so the seed is offset by the number of trials already in storage.
    n_prior = 0
    if db.exists():
        try:
            n_prior = len(optuna.load_study(study_name=a.study, storage=f"sqlite:///{db}").trials)
        except KeyError:
            n_prior = 0
    sampler = optuna.samplers.TPESampler(n_startup_trials=a.n_startup, multivariate=True,
                                         seed=a.sampler_seed + n_prior)
    study = optuna.create_study(study_name=a.study, storage=f"sqlite:///{db}", sampler=sampler, pruner=pruner,
                                direction="maximize", load_if_exists=True)
    if not a.no_reference and a.fold == 0:
        seed_reference(study, a.reference_curve)
    recover_orphans(study)

    full_s = min(FULL_TRIAL_EPOCHS, a.epochs) * a.sec_per_epoch
    reserve_s = a.confirm_top * (full_s + 2 * 0.25 * a.sec_per_epoch * 4)   # fold-3 run + two eval-only passes
    search_budget_s = a.gpu_hours * 3600 - reserve_s
    log(f"study {a.study} @ {db}: {len(study.trials)} trials so far, search spent {spent_s(study) / 3600:.2f} h; "
        f"budget {a.gpu_hours} h = search {search_budget_s / 3600:.2f} h + confirmation reserve {reserve_s / 3600:.2f} h")
    if search_budget_s <= 0 and not a.confirm_only:
        raise SystemExit(f"--gpu-hours {a.gpu_hours} does not cover the confirmation reserve "
                         f"({reserve_s / 3600:.2f} h); raise it or lower --confirm-top")
    h = Harness(a, study, search_budget_s)

    if not a.confirm_only:
        first_rung_s = a.min_resource * a.sec_per_epoch
        while n_search(study) < a.n_trials:
            # a re-enqueued orphan is resumed regardless of budget (its spend is already counted)
            pending = any(t.state == TrialState.WAITING for t in study.get_trials(deepcopy=False))
            if not pending and spent_s(study) + first_rung_s > search_budget_s:
                log("search budget exhausted -> stop launching trials")
                break
            study.optimize(h.objective, n_trials=1, catch=(RuntimeError,))
            write_summary(study, a, search_budget_s)
    if a.confirm_top > 0:
        confirm(h, study)
    if not a.no_register:
        py = shlex.split(a.trainer)[:-1]
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
            if t.user_attrs.get("kind") == "search":
                register(Path(t.user_attrs["run_dir"]), a.study,
                         f"HPO {a.study} t{t.number:03d} fold {a.fold}: {fmt_params(t.params)}", py)
    out = write_summary(study, a, search_budget_s)
    log(f"summary -> {out}")


if __name__ == "__main__":
    main()
