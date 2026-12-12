"""HotpotQA distractor pilot: real multi-hop questions, fixed KB.

Uses the first N official validation rows. Knowledge base is the supplied
paragraphs only; gold supporting titles are used solely for the oracle and
evidence-recall diagnostics, never by retrieval arms. Answer EM/F1 are the
primary metrics; no judge is involved.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .bench_qasper import (EmenderLite, XSA, answer_score, bm25_index,
                           bm25_search, clean_answer,
                           content_query_variants, words, _argv)

DATA = Path("/mnt/nvme2n1/erikg/emend/bench/hotpotqa/validation300.json")


def context_docs(rows):
    docs, seen = [], set()
    for qi, row in enumerate(rows):
        for title, sents in zip(row["context"]["title"],
                                row["context"]["sentences"]):
            text = title + "\n" + " ".join(x.strip() for x in sents)
            key = (title, text)
            if key in seen:
                continue
            seen.add(key)
            docs.append({"paper_id": title, "section": f"q{qi}",
                         "paragraph": len(docs), "text": text})
    return docs


def build(work: Path):
    rows = json.loads(DATA.read_text())
    docs = context_docs(rows)
    docs.sort(key=lambda d: (d["paper_id"], d["section"], d["paragraph"]))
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
    r = subprocess.run(_argv([XSA, "build", "--input", str(doc_dir), "-o",
                              str(work / "hotpot.sxi2"), "--no-resume"]),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=1800)
    if r.returncode:
        raise RuntimeError(r.stderr[-500:])
    print(f"[hotpot] {len(docs)} docs, {len(total):,} bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "run"))
    ap.add_argument("--work", default="/mnt/nvme2n1/erikg/emend/bench/hotpot_dev")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--arms",
                    default="none,bm25,emender,emender_marker,oracle,full10,irrelevant")
    ap.add_argument("--out",
                    default="/mnt/nvme2n1/erikg/emend/bench/hotpot_dev/run100.jsonl")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    work = Path(args.work)
    if args.mode == "build":
        work.mkdir(parents=True, exist_ok=True)
        build(work)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = json.loads(DATA.read_text())[:args.limit]
    manifest = json.loads((work / "manifest.json").read_text())
    texts = [m["text"] for m in manifest]
    tokenized, idf, avg = bm25_index(texts)
    emender = EmenderLite(XSA, str(work / "hotpot.sxi2"), manifest,
                          str(work / "corpus.bin"))
    host = "/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
    tok = AutoTokenizer.from_pretrained(host)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        host, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(args.device)
    model.eval()
    print(f"[hotpot] model=Qwen3-8B bf16 device={args.device} "
          f"questions={len(rows)}", flush=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for qi, row in enumerate(rows):
            q = row["question"]
            gold_titles = set(row["supporting_facts"]["title"])
            gold_paras, all_paras = [], []
            for title, sents in zip(row["context"]["title"],
                                    row["context"]["sentences"]):
                text = title + "\n" + " ".join(x.strip() for x in sents)
                all_paras.append(text)
                if title in gold_titles:
                    gold_paras.append(text)
            bm_all = [texts[i] for i in
                      bm25_search(q, tokenized, idf, avg)]
            bm_hits = bm_all[:6]
            bm_k10 = bm_all[:10]
            em_hits = emender.search(q)
            em_entity = emender.search(
                q, variants=content_query_variants(q))
            em_marked = emender.search(q, marker=True)
            other = rows[(qi * 7 + 3) % len(rows)]
            irrelevant = "\n\n".join(
                t + "\n" + " ".join(x.strip() for x in s)
                for t, s in zip(other["context"]["title"],
                                other["context"]["sentences"]))[:4000]
            em_texts = [x["text"] for x in em_hits]
            hybrid = []
            for text in bm_hits[:3] + em_texts[:3]:
                if text not in hybrid:
                    hybrid.append(text)
            contexts = {
                "none": "", "bm25": "\n\n".join(bm_hits)[:4000],
                "emender": "\n\n".join(em_texts)[:4000],
                "emender_marker": "\n\n".join(
                    x["text"] for x in em_marked)[:4000],
                "emender_entity": "\n\n".join(
                    x["text"] for x in em_entity)[:4000],
                "hybrid": "\n\n".join(hybrid)[:4000],
                "bm25_k10": "\n\n".join(bm_k10)[:6000],
                "bm25_ranked_full": "\n\n".join(bm_k10)[:12000],
                "oracle": "\n\n".join(gold_paras)[:5000],
                "full10": "\n\n".join(all_paras)[:12000],
                "irrelevant": irrelevant,
            }
            contexts["bm25_prefix"] = contexts["bm25"]
            contexts["emender_prefix"] = contexts["emender"]
            contexts["irrelevant_prefix"] = contexts["irrelevant"]
            for arm in arms:
                context = contexts[arm]
                instruction = ("Answer the multi-hop question using the "
                               "reference passages. Use the shortest exact "
                               "answer span when possible. If the passages "
                               "are insufficient, say UNANSWERABLE.")
                if arm.endswith("_prefix") and context:
                    prompt = (instruction + "\n\nPassages:\n" + context
                              + "\n\nQuestion: " + q + "\n\nAnswer:")
                else:
                    prompt = (instruction + "\n\nQuestion: " + q
                              + (f"\n\nPassages:\n{context}"
                                 if context else "") + "\n\nAnswer:")
                message = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                enc = tok(message, return_tensors="pt",
                          add_special_tokens=False).to(args.device)
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc, max_new_tokens=64, do_sample=False,
                        temperature=None, top_p=None, top_k=None,
                        pad_token_id=tok.pad_token_id)
                gen = clean_answer(tok.decode(
                    out_ids[0, enc["input_ids"].shape[1]:],
                    skip_special_tokens=True))
                f1, em = answer_score(gen, [row["answer"]])
                hit_titles = sorted({x["paper_id"] for x in em_hits}
                                    & gold_titles)
                rec = {"i": qi, "id": row["id"], "type": row["type"],
                       "arm": arm, "question": q, "answer": row["answer"],
                       "generated": gen, "f1": f1, "em": em,
                       "gold_titles": sorted(gold_titles),
                       "retrieved_titles": [x["paper_id"] for x in em_hits]
                       if arm.startswith("emender") else [],
                       "gold_retrieved": hit_titles
                       if arm.startswith("emender") else [],
                       "context_chars": len(context)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            print(f"[hotpot] {qi + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
