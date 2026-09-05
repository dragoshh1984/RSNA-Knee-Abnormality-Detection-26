"""Score knee-MRI reports locally with Qwen3 — one forward pass per report, 12 findings.

Formulation (decided 2026-08-18): NOT generative structured output. For each finding we read the
logit distribution over the three answer tokens {YES, NO, UNK} at a single answer position. That
gives a continuous, tie-free probability per cell, keeps UNK as a first-class class, and cannot
fail to parse — no schema, no regex, no format errors.

Efficiency: the report is encoded once per study and the 12 answers are decoded in lockstep across
a batch, so the cost is one prefill per report plus 12 single-token steps, not 12 prefills.

Everything runs locally. No report text leaves the machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402

import argparse  # noqa: E402
import time  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
           "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]

DEFS = """1. ACL - anterior cruciate ligament tear or rupture (partial or complete).
2. MCL - medial collateral ligament tear or rupture.
3. Medial Meniscus - medial meniscus tear.
4. Lateral Meniscus - lateral meniscus tear.
5. Medial OA - medial compartment osteoarthritis / degenerative change.
6. Lateral OA - lateral compartment osteoarthritis / degenerative change.
7. PF OA - patellofemoral compartment osteoarthritis / chondromalacia patellae.
8. Effusion - joint effusion / fluid in the joint.
9. Synovitis - synovitis, synovial thickening, synovial hypertrophy or synovial enhancement.
10. Baker's - Baker cyst / popliteal cyst.
11. Contusion - bone contusion / bone bruise / bone marrow oedema from injury.
12. Fracture - fracture of any bone in the study."""

# P0 mirrors the framing of the published labeller: definitions + three-way answer, nothing more.
P0 = f"""You read knee MRI radiology reports and decide, for each of twelve findings, whether the
report indicates that finding is present.

The twelve findings are:
{DEFS}

For each finding answer YES, NO or UNK.
YES = the report indicates the finding is present.
NO = the report indicates the finding is absent.
UNK = the report does not let you decide."""

# P1 adds general reading rules, applied symmetrically to all twelve findings. No rule names a
# specific finding, so nothing here is fitted to the gold studies used for validation.
P1 = f"""You read knee MRI radiology reports and decide, for each of twelve findings, whether the
report indicates that finding is present.

The twelve findings are:
{DEFS}

Reading rules, applied equally to every finding:
- Hedged wording is not affirmation. "possible", "suspicious for", "cannot exclude", "query",
  "may represent" do NOT make a finding present.
- Respect negation scope. "no evidence of X", "X is not seen", "without X" mean X is absent.
- A finding the report does not discuss at all is absent (NO), not undecidable. Reports are
  exception-based: what is normal is usually left unwritten.
- Prior, old, healed or post-surgical findings are not current findings. Report the present state.
- Judge only what this report states. Do not infer one finding from another.
- Use the definition above for what counts as each finding, including its listed synonyms.

For each finding answer YES, NO or UNK.
YES = the report states or clearly describes the finding as present.
NO = the report states it is absent, or does not discuss it.
UNK = the report discusses the finding but genuinely does not settle whether it is present."""

PROMPTS = {"p0": P0, "p1": P1}


def build(tok, report: str, system: str) -> str:
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"REPORT:\n{report.strip()}\n\nAnswer for all twelve findings."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return text + "1. ACL:"


@torch.no_grad()
def score_batch(model, tok, reports, system, ids3, dev):
    """-> (B, 12, 3) probabilities over [YES, NO, UNK] for each finding."""
    texts = [build(tok, r, system) for r in reports]
    enc = tok(texts, return_tensors="pt", padding=True, padding_side="left").to(dev)
    out = model(**enc, use_cache=True)
    past, probs = out.past_key_values, []
    logits = out.logits[:, -1, :]
    attn = enc["attention_mask"]

    for i in range(len(TARGETS)):
        p = torch.softmax(logits[:, ids3].float(), dim=-1)      # (B,3) over YES/NO/UNK
        probs.append(p)
        if i == len(TARGETS) - 1:
            break
        pick = ids3[p.argmax(-1)]                               # teacher-force the model's choice
        cont = [f"\n{i + 2}. {TARGETS[i + 1]}:" for _ in reports]
        ct = tok(cont, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        step = torch.cat([pick.view(-1, 1), ct], dim=1)
        attn = torch.cat([attn, torch.ones_like(step)], dim=1)
        out = model(input_ids=step, attention_mask=attn, past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :]
    return torch.stack(probs, dim=1)                            # (B,12,3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", choices=list(PROMPTS), default="p1")
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--dtype", choices=["bf16", "int8", "nf4"], default="nf4")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all reports")
    ap.add_argument("--gold-only", action="store_true", help="score just the 58 annotated studies")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    df = pd.read_csv(REPO / "data" / "train.csv")
    if args.gold_only:
        df = df[df[TARGETS].notna().all(axis=1)]
    if args.limit:
        df = df.head(args.limit)
    print(f"reports: {len(df)}  prompt: {args.prompt}  dtype: {args.dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    q = None
    if args.dtype == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
    elif args.dtype == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=q).eval()
    dev = next(model.parameters()).device
    print(f"loaded in {time.time() - t0:.0f}s  "
          f"vram {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    ids3 = torch.tensor([tok.encode(f" {w}", add_special_tokens=False)[0]
                         for w in ("YES", "NO", "UNK")], device=dev)
    assert len(set(ids3.tolist())) == 3, f"answer tokens collide: {ids3.tolist()}"
    print(f"answer token ids YES/NO/UNK = {ids3.tolist()}", flush=True)

    rows, t0 = [], time.time()
    for b in range(0, len(df), args.batch):
        sub = df.iloc[b:b + args.batch]
        P = score_batch(model, tok, sub["Report"].fillna("").tolist(),
                        PROMPTS[args.prompt], ids3, dev).cpu().numpy()
        for k, uid in enumerate(sub["StudyInstanceUID"]):
            r = {"StudyInstanceUID": uid}
            for j, t in enumerate(TARGETS):
                r[t] = float(P[k, j, 0])                       # p(YES) — the label value
                r[f"{t}__p_no"] = float(P[k, j, 1])
                r[f"{t}__p_unk"] = float(P[k, j, 2])
                r[f"{t}__verdict"] = ["YES", "NO", "UNK"][int(P[k, j].argmax())]
            rows.append(r)
        done = b + len(sub)
        if b % (args.batch * 10) == 0 or done == len(df):
            el = time.time() - t0
            print(f"  {done}/{len(df)}  {el:.0f}s  {done / max(el, 1e-9):.2f} rep/s  "
                  f"ETA {(len(df) - done) / max(done / max(el, 1e-9), 1e-9) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(rows)} rows, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
