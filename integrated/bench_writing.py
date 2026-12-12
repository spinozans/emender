"""WritingBench injection stress test (derived subset, not official score).

WritingBench ships real writing prompts with source material and five
instance-specific criteria per item. This harness keeps the full prompt and
measures what happens when archive material is added at the prefix or suffix.
It is an injection/distortion experiment, not a memory-necessity claim.

Generation uses vLLM on GPU; scoring uses the official WritingBench critic
model and evaluation prompt, one score per criterion. No Claude API is used.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from .bench_qasper import XSA, _argv
from .blocks import SourceMap

DATA = Path("/mnt/nvme2n1/erikg/emend/bench/writingbench.jsonl")
REPO = Path("/mnt/nvme2n1/erikg/emend/bench/WritingBench")
CRITIC = "/mnt/nvme2n1/erikg/emend/bench/writingbench_critic"
HOST = "/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"


def select_tasks(per_domain: int = 5, min_chars: int = 1000) -> list[dict]:
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    by_domain = defaultdict(list)
    for r in rows:
        if len(r["query"]) >= min_chars:
            by_domain[r["domain1"]].append(r)
    chosen = []
    for domain in sorted(by_domain):
        pool = sorted(by_domain[domain], key=lambda r: r["index"])
        rng = random.Random(20261212 + len(domain))
        rng.shuffle(pool)
        chosen.extend(pool[:per_domain])
    return sorted(chosen, key=lambda r: r["index"])


def build_corpus(rows: list[dict], work: Path) -> list[dict]:
    """Global archive chunks; task id is metadata, never injected text."""
    docs = []
    for row in rows:
        text = row["query"]
        step, size = 650, 850
        for start in range(0, len(text), step):
            chunk = text[start:start + size]
            if len(chunk) < 80:
                continue
            docs.append({"paper_id": str(row["index"]),
                         "section": str(start), "paragraph": start,
                         "text": chunk})
    doc_dir = work / "docs"
    doc_dir.mkdir(parents=True, exist_ok=True)
    manifest, total = [], bytearray()
    for docid, d in enumerate(docs):
        raw = d["text"].encode()
        start = len(total)
        total += raw
        manifest.append({**d, "docid": docid, "start": start,
                         "end": len(total)})
        (doc_dir / f"{docid:08d}.txt").write_bytes(raw)
    (work / "manifest.json").write_text(json.dumps(manifest))
    (work / "corpus.bin").write_bytes(bytes(total))
    r = subprocess.run(
        _argv([XSA, "build", "--input", str(doc_dir), "-o",
               str(work / "writing.sxi2"), "--no-resume"]),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    if r.returncode:
        raise RuntimeError(r.stderr[-500:])
    print(f"[writing] corpus {len(manifest)} chunks {len(total):,} B",
          flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "gen", "score"))
    ap.add_argument("--work", default="/mnt/nvme2n1/erikg/emend/bench/writing_dev")
    ap.add_argument("--per-domain", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-tokens", type=int, default=1536)
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    tasks = select_tasks(args.per_domain)
    (work / "tasks.json").write_text(json.dumps(tasks))
    if args.mode == "build":
        build_corpus([json.loads(line) for line in
                      DATA.read_text().splitlines()], work)
        return
    if args.mode == "gen":
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        from .bench_qasper import EmenderLite
        manifest = json.loads((work / "manifest.json").read_text())
        emender = EmenderLite(XSA, str(work / "writing.sxi2"), manifest,
                              str(work / "corpus.bin"))
        arms = ("full", "emender_suffix", "emender_prefix", "marker_suffix",
                "irrelevant_suffix", "irrelevant_prefix")
        prompts, meta = [], []
        for task in tasks:
            query = task["query"]
            hits = emender.search(query, max_blocks=6, max_chars=3000)
            marked = emender.search(query, max_blocks=6, max_chars=3000,
                                    marker=True)
            em_context = "\n\n".join(h["text"] for h in hits)[:3000]
            mk_context = "\n\n".join(h["text"] for h in marked)[:3000]
            other = tasks[(tasks.index(task) * 7 + 3) % len(tasks)]
            random_text = other["query"]
            irr = random_text[:len(em_context)]
            contexts = {"emender_suffix": em_context,
                        "emender_prefix": em_context,
                        "marker_suffix": mk_context,
                        "irrelevant_suffix": irr,
                        "irrelevant_prefix": irr}
            for arm in arms:
                if arm == "full":
                    prompt = query
                    ctx = ""
                else:
                    ctx = contexts[arm]
                    block = ("Additional retrieved material (may be "
                             "irrelevant):\n" + ctx)
                    prompt = (block + "\n\n" + query if arm.endswith("prefix")
                              else query + "\n\n" + block)
                messages = [{"role": "user", "content": prompt}]
                prompts.append(messages)
                meta.append({"index": task["index"], "arm": arm,
                             "domain1": task["domain1"],
                             "prompt_chars": len(prompt),
                             "context_chars": len(ctx),
                             "retrieved_task_ids": list(dict.fromkeys(
                                 h["paper_id"] for h in hits)),
                             "injected_task_id": str(other["index"])})
        tok = AutoTokenizer.from_pretrained(HOST)
        texts = [tok.apply_chat_template(m, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=False)
                 for m in prompts]
        llm = LLM(model=HOST, dtype="bfloat16", tensor_parallel_size=1)
        params = SamplingParams(temperature=0.0, top_p=1.0,
                                max_tokens=args.max_tokens)
        outputs = llm.generate(texts, params)
        out_path = Path(args.out or work / "generations.jsonl")
        with out_path.open("w") as fh:
            for meta_row, out in zip(meta, outputs):
                rec = {**meta_row, "response": out.outputs[0].text,
                       "finish_reason": out.outputs[0].finish_reason,
                       "generated_tokens": len(out.outputs[0].token_ids)}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[writing] wrote {len(outputs)} generations -> {out_path}",
              flush=True)
        return
    # score
    from vllm import LLM, SamplingParams
    import sys
    sys.path.insert(0, str(REPO))
    from prompt import evaluate_system, evaluate_prompt
    gens = [json.loads(line) for line in
            Path(args.out or work / "generations.jsonl").read_text().splitlines()]
    by_index = {t["index"]: t for t in tasks}
    messages, refs = [], []
    for g in gens:
        task = by_index[g["index"]]
        for criterion in task["checklist"]:
            prompt = evaluate_prompt.format(query=task["query"],
                                            response=g["response"],
                                            criteria=criterion)
            messages.append([{"role": "system", "content": evaluate_system},
                             {"role": "user", "content": prompt}])
            refs.append((g["index"], g["arm"], criterion["name"],
                         g["response"]))
    llm = LLM(model=CRITIC, dtype="bfloat16", tensor_parallel_size=1)
    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=2048)
    outs = llm.chat(messages, params)
    scores = defaultdict(list)
    raw_path = work / "critic_raw.jsonl"
    with raw_path.open("w") as fh:
        for out, (idx, arm, criterion, response) in zip(outs, refs):
            text = out.outputs[0].text
            score = None
            try:
                obj = json.loads(text.strip().strip("json|```").strip())
                score = int(obj["score"])
                reason = obj.get("reason", "")
            except Exception:
                import re
                m = re.search(r'"score"\s*:\s*(\d+)', text)
                score = int(m.group(1)) if m else None
                reason = text[:500]
            rec = {"index": idx, "arm": arm, "criterion": criterion,
                   "score": score, "reason": reason,
                   "raw": text[:2000]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if score is not None:
                scores[(idx, arm)].append(score)
    out_path = work / "scored.json"
    out_path.write_text(json.dumps(
        {"scores": {f"{i}|{a}": v for (i, a), v in scores.items()}}, indent=1))
    per_arm = defaultdict(list)
    for (idx, arm), vals in scores.items():
        per_arm[arm].append(sum(vals) / len(vals))
    summary = {arm: {"tasks": len(vals),
                     "mean_score": sum(vals) / len(vals)}
               for arm, vals in per_arm.items()}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
