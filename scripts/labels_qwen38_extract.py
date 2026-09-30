"""Qwen3.8-27B rubric extraction over knee MRI reports (label set labels_qwen38_rubric_v1). LOCAL ONLY.

Runs in the SEPARATE venv /home/babi/llm-env (vLLM 0.29.0), never the project env:
    /home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --uids-file cache/labels_qwen38_rubric_v1/dev_uids.json \
        --out cache/labels_qwen38_rubric_v1/dev_p1.jsonl
    /home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --freeze          # write prompt_freeze.json
    /home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --all --out cache/labels_qwen38_rubric_v1/raw.jsonl
    /home/babi/llm-env/bin/python scripts/labels_qwen38_extract.py --show cache/labels_qwen38_rubric_v1/dev_p1.jsonl

Mechanism: one report per request, fixed cached prefix (system + 10 synthetic few-shots), non-thinking mode, greedy
decoding under a regex grammar that fixes the JSON layout. For every categorical value the distribution over the
allowed values is read from the RAW top-20 logprobs at the value's first token (vLLM logprobs_mode=raw_logprobs, i.e.
before the grammar mask) and renormalised over the allowed set. First tokens are unique per field (asserted at
start-up), so one position gives the whole distribution. ``mass`` records the raw probability the allowed set held.

GPU etiquette: a watchdog polls nvidia-smi. If whole-card usage exceeds --card-limit-mib the process exits at once;
if a new non-self compute process above 1 GiB appears, the run stops after the current chunk (exit code 4) so the
caller can report. The JSONL is appended per chunk and resumable (done UIDs are skipped).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import labels_qwen38_prompt as P  # noqa: E402

# This 5090 is sm120 and FlashInfer JIT-compiles its kernels: the system nvcc is 12.4 ("SM 12.x requires CUDA >= 12.9",
# reported as the misleading "FlashInfer requires GPUs with sm75 or higher"), and with the venv's nvcc 13.4 the build
# then fails inside FlashInfer's bundled CCCL headers. Two paths reach it: the attention backend (see
# --attention-backend, default TRITON_ATTN) and the top-k/top-p sampler, which runs during warm-up even though we
# decode greedily. Must be set before vLLM is imported.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

MODEL = "RedHatAI/Qwen3.8-27B-INT4"
QUANT = "W4A16 int4 group-128 GPTQ (compressed-tensors, RedHatAI); vision tower not loaded (language_model_only)"
OUT_DIR = REPO / "cache" / "labels_qwen38_rubric_v1"
FREEZE = OUT_DIR / "prompt_freeze.json"
csv.field_size_limit(10**8)


# ----------------------------------------------------------------------------------------------- GPU watchdog
class Watchdog:
    def __init__(self, limit_mib: int, poll_s: float = 2.0):
        self.limit, self.poll = limit_mib, poll_s
        self.peak, self.pause_reason = 0, None
        self.me = os.getpid()
        self.baseline = self._apps()
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _apps() -> dict[int, int]:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], text=True)
        apps = {}
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            apps[int(pid)] = int(mem)
        return apps

    def _run(self) -> None:
        k = 0
        while True:
            used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                                "--format=csv,noheader,nounits"], text=True).split()[0])
            self.peak = max(self.peak, used)
            if used > self.limit:
                print(f"!!! WATCHDOG: card usage {used} MiB > limit {self.limit} MiB -- exiting now", flush=True)
                os._exit(3)
            k += 1
            if k % 5 == 0 and self.pause_reason is None:
                for pid, mem in self._apps().items():
                    if pid not in self.baseline and mem > 1024 and not self._is_mine(pid):
                        self.pause_reason = f"new GPU process pid {pid} using {mem} MiB"
                        print(f"!!! WATCHDOG: {self.pause_reason}; stopping after this chunk", flush=True)
            time.sleep(self.poll)

    def _is_mine(self, pid: int) -> bool:
        # vLLM runs the engine core in a child process of this one.
        try:
            ppid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        return pid == self.me or ppid == self.me


# ------------------------------------------------------------------------------------------ token byte tables
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class TokenBytes:
    """Exact bytes of each token id (byte-level BPE), so byte offsets of generated text map to token positions."""

    def __init__(self, tok):
        self.tok = tok
        self.dec = {v: k for k, v in _bytes_to_unicode().items()}
        self.special = set(tok.all_special_ids)
        self.cache: dict[int, bytes] = {}

    def __call__(self, tid: int) -> bytes:
        b = self.cache.get(tid)
        if b is None:
            if tid in self.special:
                b = self.tok.decode([tid]).encode("utf-8")
            else:
                piece = self.tok.convert_ids_to_tokens(tid)
                b = bytes(self.dec[c] for c in piece) if piece is not None else b""
            self.cache[tid] = b
        return b


def first_token_maps(tok) -> dict[tuple[str, str], dict[int, str]]:
    """(finding, field) -> {first token id: surface option}; asserts uniqueness."""
    maps = {}
    for f in P.FINDINGS:
        for field, opts in P.field_options(f).items():
            m: dict[int, str] = {}
            for o in opts:
                ids = tok.encode('x": "' + o + '"', add_special_tokens=False)
                if tok.decode([ids[2]]) != ' "':
                    raise RuntimeError(f"unexpected tokenisation of the value context for {o!r}")
                if ids[3] in m:
                    raise RuntimeError(f"first-token collision in {f}/{field}: {m[ids[3]]} vs {o}")
                m[ids[3]] = o
            maps[(f, field)] = m
    return maps


# ------------------------------------------------------------------------------------------------ read-out
def read_output(out, tb: TokenBytes, maps, parse_rx: re.Pattern) -> dict:
    ids = list(out.token_ids)
    # vLLM keeps the stop token in token_ids; its text (<|im_end|>) would sit past the grammar's final "}" and make
    # the fullmatch fail. Only trailing tokens are dropped, so every earlier index stays aligned with out.logprobs.
    while ids and ids[-1] in tb.special:
        ids.pop()
    pieces = [tb(t) for t in ids]
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    raw = b"".join(pieces)
    text = raw.decode("utf-8", errors="replace")
    rec: dict = {"text": text, "n_out_tokens": len(ids), "flags": []}
    m = parse_rx.fullmatch(text.rstrip())
    if m is None:
        rec["flags"].append("parse_failed")
        return rec
    rec["language"] = m.group("language")

    def byte_off(char_off: int) -> int:
        return len(text[:char_off].encode("utf-8"))

    findings = {}
    for i, f in enumerate(P.FINDINGS):
        ev = json.loads('"' + m.group(f"f{i}_evidence") + '"')
        entry = {"evidence": ev}
        for field, opts in P.field_options(f).items():
            g = f"f{i}_{field}"
            chosen = m.group(g)
            b0 = byte_off(m.start(g))
            k = bisect.bisect_right(starts, b0) - 1
            lp = out.logprobs[k]
            probs = {o: 0.0 for o in opts}
            if starts[k] == b0:
                fmap = maps[(f, field)]
                for tid, v in lp.items():
                    o = fmap.get(tid)
                    if o is not None:
                        probs[o] += math.exp(v.logprob)
                if ids[k] not in fmap:
                    rec["flags"].append(f"noncanon:{f}:{field}")
            else:
                # The value's first token also carries preceding bytes (not expected with this layout): fall back to
                # string consistency against each option's text.
                rec["flags"].append(f"unaligned:{f}:{field}")
                pre = raw[starts[k]:b0]
                for tid, v in lp.items():
                    cb = tb(tid)
                    if not cb.startswith(pre) or len(cb) == len(pre):
                        continue
                    r = cb[len(pre):]
                    hit = [o for o in opts if (o + '"').encode().startswith(r) or r.startswith((o + '"').encode())]
                    if len(hit) == 1:
                        probs[hit[0]] += math.exp(v.logprob)
            mass = sum(probs.values())
            if mass <= 0:
                rec["flags"].append(f"zero_mass:{f}:{field}")
                probs = {o: float(o == chosen) for o in opts}
                mass_n = 0.0
            else:
                probs = {o: p / mass for o, p in probs.items()}
                mass_n = mass
            canon = (lambda s: P.canonical(f, s)) if field == "grade" else (lambda s: s)
            entry[field] = {"value": canon(chosen), "dist": {canon(o): round(p, 6) for o, p in probs.items()},
                            "mass": round(mass_n, 6)}
        entry["certainty"]["soft"] = round(sum(entry["certainty"]["dist"][c] * s
                                               for c, s in P.CERTAINTY_SCORE.items()), 6)
        findings[f] = entry
    rec["findings"] = findings
    return rec


# ------------------------------------------------------------------------------------------------------ main
def load_reports() -> list[tuple[str, str]]:
    with open(REPO / "data" / "train.csv", newline="", encoding="utf-8") as fh:
        return [(r["StudyInstanceUID"], r["Report"]) for r in csv.DictReader(fh)]


def show(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        print(f"\n##### {r['uid'][-8:]} lang={r.get('language')} flags={r['flags'][:6]}")
        for f, e in r.get("findings", {}).items():
            cells = []
            for field in ("mention", "certainty", "grade", "acuity"):
                if field in e:
                    d = e[field]["dist"]
                    chosen = e[field]["value"]
                    ranked = sorted(d.items(), key=lambda x: -x[1])
                    if ranked[0][0] != chosen:
                        # The grammar-forced (greedy) value is not the raw-logprob argmax. Logprobs are read RAW,
                        # before the grammar mask, so this marks a genuinely ambiguous cell rather than an error.
                        note = f"|RAW-TOP {ranked[0][0]}:{ranked[0][1]:.2f}"
                    elif len(ranked) > 1 and ranked[1][1] >= 0.05:
                        note = f"|{ranked[1][0]}:{ranked[1][1]:.2f}"
                    else:
                        note = ""
                    cells.append(f"{chosen}({d[chosen]:.2f}{note})")
            print(f"  {f:16s} {' '.join(cells)}  <- {e['evidence'][:110]!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids-file", type=Path, help="JSON with a 'uids' list (dev set)")
    ap.add_argument("--all", action="store_true", help="every report in data/train.csv (requires a matching freeze)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--freeze", action="store_true", help="write prompt_freeze.json for the current prompt and exit")
    ap.add_argument("--show", type=Path, help="pretty-print a JSONL and exit")
    ap.add_argument("--gpu-util", default="auto",
                    help="vLLM gpu_memory_utilization. vLLM 0.29 reserves total*util and requires that much FREE at "
                         "start-up, so card usage ~= others + total*util. 'auto' = (--budget-mib - used now - 400)/total")
    ap.add_argument("--budget-mib", type=int, default=30500, help="whole-card budget used by --gpu-util auto")
    ap.add_argument("--reserve-mib", type=int, default=2400,
                    help="headroom left free by --gpu-util auto. Covers two things: the 3dgs viewers moving between "
                         "~6.4 and ~7.2 GB after we size, and ~800 MiB that torch/driver allocate outside vLLM's pool "
                         "(measured: sizing predicted 29,091 MiB, actual peak 29,880). At 2,200 the peak lands near "
                         "29.1 GB, i.e. ~1.4 GB under the 30,500 MiB watchdog")
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=16384,
                    help="prefix 10.8k + longest report 1.4k + 2.4k output tokens = 14.6k")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-raw-failures", type=int, default=50,
                    help="for the first N records that fail to parse, also store token ids and the top-20 raw "
                         "logprobs, so they can be recovered offline instead of regenerated. Parsed records already "
                         "carry the per-field distributions, so a mapping change never needs a re-run. ~0.3 MB each")
    ap.add_argument("--card-limit-mib", type=int, default=30500,
                    help="whole-card hard limit; the watchdog exits immediately above it. Matches the 30.5 GB cap "
                         "in the same units nvidia-smi reports (measured peak with these settings: 29,385 MiB)")
    ap.add_argument("--attention-backend", default="TRITON_ATTN",
                    help="force a vLLM attention backend, e.g. TRITON_ATTN. FlashInfer (the auto choice on this card) "
                         "JIT-compiles its kernels and needs nvcc >= 12.9 for sm120; the system nvcc is 12.4, so "
                         "either run with CUDA_HOME=<llm-env>/lib/python3.12/site-packages/nvidia/cu13 (nvcc 13.4) or "
                         "force TRITON_ATTN here")
    args = ap.parse_args()

    if args.show:
        show(args.show)
        return
    if args.freeze:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if FREEZE.exists():
            old = json.loads(FREEZE.read_text())
            raise SystemExit(f"{FREEZE} already exists (hash {old['prompt_hash']}); refusing to overwrite a freeze")
        FREEZE.write_text(json.dumps({
            "prompt_hash": P.prompt_hash(), "prompt_version": P.PROMPT_VERSION, "schema_version": P.SCHEMA_VERSION,
            "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "system": P.SYSTEM, "user_template": P.USER_TEMPLATE,
            "fewshot": [{"report": ex["report"], "output": P.render(ex["language"], ex["findings"])} for ex in P.FEWSHOT],
            "regex": P.output_regex(), "grades": P.GRADES, "rubric_positive": P.RUBRIC_POSITIVE,
            "certainty_score": P.CERTAINTY_SCORE, "surface": {f"{f}|{g}": s for (f, g), s in P.SURFACE.items()},
        }, ensure_ascii=False, indent=1))
        print(f"froze prompt {P.prompt_hash()} -> {FREEZE}")
        return
    if not args.out or not (args.all or args.uids_file):
        raise SystemExit("need --out and one of --all / --uids-file")

    phash = P.prompt_hash()
    reports = load_reports()
    if args.all:
        if not FREEZE.exists() or json.loads(FREEZE.read_text())["prompt_hash"] != phash:
            raise SystemExit("--all requires prompt_freeze.json whose hash matches the current prompt")
        todo = reports
    else:
        want = set(json.loads(args.uids_file.read_text())["uids"])
        todo = [r for r in reports if r[0] in want]
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("prompt_hash") != phash:
                raise SystemExit(f"{args.out} holds records from another prompt ({rec.get('prompt_hash')}); use a new --out")
            done.add(rec["uid"])
    todo = [r for r in todo if r[0] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"prompt {P.PROMPT_VERSION} {phash[:12]}  todo {len(todo)}  already done {len(done)}", flush=True)
    if not todo:
        return

    used, total = [int(x) for x in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).split(",")]
    # The 3dgs viewers move between ~6.4 and ~7.2 GB, so reserve ~1.4 GB on top of what is used at launch: sizing off
    # a low reading would otherwise put the peak within a viewer's growth of the cap and trip the watchdog mid-pass.
    util = (args.budget_mib - used - args.reserve_mib) / total if args.gpu_util == "auto" else float(args.gpu_util)
    # Measured: the int4 weights without the vision tower occupy ~18.6 GiB of the pool, and a usable run needs roughly
    # 1.4 GiB on top for KV plus the per-sequence linear-attention state.
    need_mib = 18600 + 1400
    print(f"card used {used}/{total} MiB before load; gpu_memory_utilization {util:.3f} "
          f"(-> ~{used + util * total:.0f} MiB total)", flush=True)
    if util * total < need_mib:
        raise SystemExit(f"only {util * total:.0f} MiB available within the {args.budget_mib} MiB budget; "
                         f"need ~{need_mib}. Not loading.")
    dog = Watchdog(args.card_limit_mib)
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    t0 = time.time()
    extra = {"attention_backend": args.attention_backend} if args.attention_backend else {}
    llm = LLM(model=MODEL, language_model_only=True, gpu_memory_utilization=util,
              max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, enable_prefix_caching=True,
              logprobs_mode="raw_logprobs", max_logprobs=20, seed=0, disable_log_stats=False, **extra)
    print(f"loaded in {time.time() - t0:.0f}s; card peak so far {dog.peak} MiB", flush=True)
    tok = llm.get_tokenizer()
    tb, maps, parse_rx = TokenBytes(tok), first_token_maps(tok), re.compile(P.parse_regex())
    sp = SamplingParams(temperature=0.0, max_tokens=2400, logprobs=20,
                        structured_outputs=StructuredOutputsParams(regex=P.output_regex()))
    meta = {"model": MODEL, "quant": QUANT, "runtime": f"vllm {vllm.__version__} / torch {torch.__version__}",
            "prompt_hash": phash, "prompt_version": P.PROMPT_VERSION, "schema_version": P.SCHEMA_VERSION,
            "sampling": "greedy, raw_logprobs top-20, regex-constrained, enable_thinking=False"}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_done, n_tok, n_bad, t_run = 0, 0, 0, time.time()
    for c in range(0, len(todo), args.chunk):
        chunk = todo[c:c + args.chunk]
        prompts = [tok.apply_chat_template(P.messages(rep), tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for _, rep in chunk]
        tc = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        secs = (time.time() - tc) / len(chunk)
        with args.out.open("a", encoding="utf-8") as fh:
            for (uid, _), o in zip(chunk, outs):
                rec = {"uid": uid, **meta, **read_output(o.outputs[0], tb, maps, parse_rx),
                       "n_prompt_tokens": len(o.prompt_token_ids), "finish_reason": o.outputs[0].finish_reason,
                       "secs_mean_in_chunk": round(secs, 3)}
                if "findings" not in rec and n_bad < args.keep_raw_failures:
                    rec["raw_token_ids"] = [int(t) for t in o.outputs[0].token_ids]
                    rec["raw_top_logprobs"] = [{int(t): round(v.logprob, 4) for t, v in lp.items()}
                                               for lp in (o.outputs[0].logprobs or [])]
                n_tok += rec["n_out_tokens"]
                n_bad += int("findings" not in rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_done += len(chunk)
        el = time.time() - t_run
        print(f"  {n_done}/{len(todo)}  {el / 60:.1f} min  {n_done / el:.2f} rep/s  {n_tok / el:.0f} out tok/s  "
              f"ETA {(len(todo) - n_done) / max(n_done / el, 1e-9) / 60:.1f} min  card peak {dog.peak} MiB  "
              f"PARSE-FAILED {n_bad}", flush=True)
        if dog.pause_reason:
            print(f"STOPPING: {dog.pause_reason}. Resume with the same command.", flush=True)
            sys.exit(4)
    print(f"done: {n_done} reports, {n_tok} output tokens, {(time.time() - t_run) / 60:.1f} min, "
          f"card peak {dog.peak} MiB", flush=True)


if __name__ == "__main__":
    main()
