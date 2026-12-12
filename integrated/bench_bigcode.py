"""BigCodeBench-Hard with a real library-source retrieval corpus.

No synthetic code tasks. Prompts and executable tests are the official
BigCodeBench-Hard v0.1.4 data. Retrieval is over AST-extracted API
signatures/docstrings from the official evaluation image, so context is real
library documentation, not the answer tests.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .bench_qasper import EmenderLite, XSA, bm25_index, bm25_search

BASE = Path("/mnt/nvme2n1/erikg/emend/bench")
TASKS = BASE / "bc_tasks.json"
HOST = "/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("gen",))
    ap.add_argument("--work", default=str(BASE / "bigcode_dev"))
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1280)
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, "/mnt/nvme2n1/erikg/emend/bench/bcbench_pkg")
    from bigcodebench.provider.utility import make_raw_chat_prompt
    from bigcodebench.sanitize import sanitize
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tasks = json.loads(TASKS.read_text())
    if args.limit:
        tasks = tasks[:args.limit]
    manifest = json.loads((BASE / "bc_manifest.json").read_text())
    texts = [m["text"] for m in manifest]
    tokenized, idf, avg = bm25_index(texts)
    emender = EmenderLite(XSA, str(BASE / "bc_chunks.sxi2"), manifest,
                          str(BASE / "bc_corpus.bin"))
    tok = AutoTokenizer.from_pretrained(HOST)
    prompts, meta = [], []
    for i, task in enumerate(tasks):
        query = task["instruct_prompt"]
        libs = set(task["libs"])
        em_hits = emender.search(query, max_blocks=6, max_chars=4000)
        em_lib = emender.search(query, max_blocks=6, max_chars=4000,
                                positions_k=64, allowed_libs=libs)
        em_marked = emender.search(query, max_blocks=6, max_chars=4000,
                                   marker=True)
        lib_indices = {i for i, m in enumerate(manifest)
                       if m["paper_id"] in libs}
        bm_hits = [texts[j] for j in
                   bm25_search(query, tokenized, idf, avg)][:6]
        bm_lib_hits = [texts[j] for j in
                       bm25_search(query, tokenized, idf, avg,
                                   allowed=lib_indices)][:6]
        other_docs = [m for m in manifest if m["paper_id"] not in libs]
        rng = random.Random(1000 + i)
        rng.shuffle(other_docs)
        irrelevant = "\n\n".join(m["text"] for m in other_docs[:4])[:4000]
        contexts = {
            "none": "",
            "emender": "\n\n".join(h["text"] for h in em_hits)[:4000],
            "emender_marker": "\n\n".join(
                h["text"] for h in em_marked)[:4000],
            "emender_lib": "\n\n".join(
                h["text"] for h in em_lib)[:4000],
            "bm25": "\n\n".join(bm_hits)[:4000],
            "bm25_lib": "\n\n".join(bm_lib_hits)[:4000],
            "irrelevant": irrelevant,
        }
        for arm, context in contexts.items():
            task_prompt = query
            if context:
                task_prompt = ("Reference library documentation (may be "
                               "irrelevant):\n" + context + "\n\n"
                               + query)
            prompt = make_raw_chat_prompt(
                task_prompt=task_prompt, subset="hard", split="instruct",
                instruction_prefix=("Please provide a self-contained Python "
                                    "script that solves the following problem "
                                    "in a markdown code block:"),
                response_prefix=("Below is a Python script with a "
                                 "self-contained function that solves the "
                                 "problem and passes corresponding tests:"),
                tokenizer=tok)
            prompts.append(prompt)
            meta.append({"task_id": task["task_id"], "arm": arm,
                         "libs": task["libs"],
                         "context_chars": len(context),
                         "retrieved_libs": sorted({h["paper_id"]
                                                   for h in em_hits})})
    llm = LLM(model=HOST, dtype="bfloat16", tensor_parallel_size=1,
              gpu_memory_utilization=0.90)
    params = SamplingParams(temperature=0.0, top_p=1.0,
                            max_tokens=args.max_tokens,
                            stop=["\n```\n"])
    outputs = llm.generate(prompts, params)
    out_dir = Path(args.out or work / "generations")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_arm = {arm: [] for arm in contexts}
    for meta_row, out in zip(meta, outputs):
        text = out.outputs[0].text
        try:
            solution = sanitize(text, meta_row["entry_point"])
        except Exception:
            solution = text
        arm = meta_row["arm"]
        by_arm[arm].append({
            "task_id": meta_row["task_id"], "solution": solution,
            "raw_solution": text, **{k: v for k, v in meta_row.items()
                                      if k not in ("task_id", "arm")},
            "finish_reason": out.outputs[0].finish_reason,
            "generated_tokens": len(out.outputs[0].token_ids)})
    for arm, rows in by_arm.items():
        clean = out_dir / f"{arm}_samples.jsonl"
        with clean.open("w") as fh:
            for r in rows:
                fh.write(json.dumps({"task_id": r["task_id"],
                                     "solution": r["solution"]}) + "\n")
        raw = out_dir / f"{arm}_raw.jsonl"
        raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(arm, len(rows), clean, flush=True)


if __name__ == "__main__":
    main()
