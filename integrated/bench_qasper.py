"""QASPER pilot: real research-paper QA with simple retrieval arms.

Primary score is answer-set token F1/EM against the human annotations; no LLM
judge. Retrieval index and metrics are built from the official train/dev/test
split. The default run is validation-only and answerable-only, reported as a
pilot subset rather than an official QASPER leaderboard number.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from .blocks import SourceMap
from .xsa_client import OneShotPositions, _argv

XSA = "/home/erikg/.cargo/bin/xsa-1cfcdd6d757c"
DATA = Path("/mnt/nvme2n1/erikg/emend/bench/qasper")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def norm(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def f1_one(pred: str, ref: str) -> float:
    p, r = words(norm(pred)), words(norm(ref))
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def clean_answer(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^answer\s*:\s*", "", text, flags=re.I)
    return text.strip()


def answer_score(pred: str, refs: list[str]) -> tuple[float, float]:
    if not refs:
        return 0.0, 0.0
    f1 = max(f1_one(pred, r) for r in refs)
    em = max(float(norm(pred) == norm(r)) for r in refs)
    return f1, em


def flatten_paper(row) -> str:
    parts = [f"Title: {row['title']}", f"Abstract: {row['abstract']}"]
    for section, paras in zip(row["full_text"]["section_name"],
                              row["full_text"]["paragraphs"]):
        parts.append(f"Section: {section}")
        parts.extend(paras)
    return "\n\n".join(parts)


def build_corpus(split: str, out_dir: Path) -> dict:
    from datasets import load_from_disk
    data = load_from_disk(str(DATA))[split]
    docs = []
    for row in data:
        for section, paras in zip(row["full_text"]["section_name"],
                                  row["full_text"]["paragraphs"]):
            section = section or ""
            for j, para in enumerate(paras):
                if not para or not para.strip():
                    continue
                docs.append({"paper_id": row["id"], "section": section,
                             "paragraph": j,
                             "text": f"{row['title']}\n{section}\n{para}"})
    docs.sort(key=lambda d: (d["paper_id"], d["section"], d["paragraph"]))
    doc_dir = out_dir / "docs"
    doc_dir.mkdir(parents=True, exist_ok=True)
    manifest, total = [], bytearray()
    for docid, d in enumerate(docs):
        d["docid"] = docid
        raw = d["text"].encode("utf-8")
        start = len(total)
        total += raw
        manifest.append({**d, "start": start, "end": len(total)})
        (doc_dir / f"{docid:08d}.txt").write_bytes(raw)
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    (out_dir / "corpus.bin").write_bytes(bytes(total))
    index = out_dir / "qasper.sxi2"
    r = subprocess.run(
        _argv([XSA, "build", "--input", str(doc_dir), "-o", str(index),
               "--no-resume"]), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    # Sanity: a unique suffix must resolve inside its own manifest document.
    check = manifest[len(manifest) // 2]
    suffix = check["text"].encode()[-48:]
    match = OneShotPositions(XSA, str(index), k=4, min_len=3).query(suffix)
    assert match.positions, "index sanity query has no positions"
    assert any(check["start"] <= p < check["end"] for p in match.positions), \
        "index byte order disagrees with manifest"
    print(f"[qasper] {split}: {len(docs)} paragraph docs, "
          f"{len(total):,} bytes, index {index}", flush=True)
    return {"docs": len(docs), "bytes": len(total), "index": str(index)}


def load_questions(split: str, limit: int = 0) -> list[dict]:
    from datasets import load_from_disk
    rows = load_from_disk(str(DATA))[split]
    out = []
    for row in rows:
        answers = row["qas"]["answers"]
        for i, question in enumerate(row["qas"]["question"]):
            refs, all_answerable = [], True
            for ans in answers[i]["answer"]:
                if ans["unanswerable"]:
                    all_answerable = False
                    continue
                if ans["extractive_spans"]:
                    refs.extend(ans["extractive_spans"])
                if ans["free_form_answer"].strip():
                    refs.append(ans["free_form_answer"])
                if not ans["extractive_spans"] and not ans["free_form_answer"].strip():
                    refs.append("yes" if ans["yes_no"] else "no")
            if not all_answerable or not refs:
                continue
            out.append({"paper_id": row["id"], "title": row["title"],
                        "abstract": row["abstract"],
                        "question": question, "refs": refs,
                        "paper_text": flatten_paper(row)})
            if limit and len(out) >= limit:
                return out
    return out


def bm25_index(texts: list[str]):
    tokenized = [words(t) for t in texts]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))
    n = len(texts)
    avg = sum(len(t) for t in tokenized) / max(1, n)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return tokenized, idf, avg


def bm25_search(query: str, tokenized, idf, avg, k: int = 12,
                allowed: set[int] | None = None) -> list[int]:
    q = words(query)
    scores = []
    for i, toks in enumerate(tokenized):
        if allowed is not None and i not in allowed:
            continue
        tf = Counter(toks)
        score = 0.0
        for term in q:
            if term not in tf:
                continue
            score += idf.get(term, 0.0) * (tf[term] * 2.5) / (
                tf[term] + 1.5 * (0.25 + 0.75 * len(toks) / max(avg, 1)))
        scores.append((score, i))
    scores.sort(reverse=True)
    return [i for score, i in scores[:k] if score > 0]


class EmenderLite:
    """Plain suffix-ladder exact retrieval over the paragraph manifest."""

    def __init__(self, xsa: str, index: str, manifest: list[dict],
                 corpus_path: str):
        self.client = OneShotPositions(xsa, index, k=8, min_len=3, timeout=60)
        self.manifest = manifest
        self.starts = [m["start"] for m in manifest]
        self.source = SourceMap(corpus_path)

    def search(self, query: str, *, before: int = 120, after: int = 420,
               max_blocks: int = 8, max_chars: int = 4000,
               marker: bool = False, variants=None,
               positions_k: int | None = None,
               allowed_libs: set[str] | None = None) -> list[dict]:
        if positions_k is not None:
            self.client.k = positions_k
        text = " ".join(query.strip().split())
        if variants is None:
            variants = []
            for n in (96, 64, 48, 32, 24, 16, 12, 8):
                if len(text) >= n:
                    cand = text[-n:]
                    if cand not in variants:
                        variants.append(cand)
        hits = {}
        for variant in variants:
            match = self.client.query(variant.encode("utf-8", "replace"))
            for p in match.positions:
                if p in hits:
                    continue
                docid = bisect.bisect_right(self.starts, p) - 1
                if docid < 0 or docid >= len(self.manifest):
                    continue
                doc = self.manifest[docid]
                if p >= doc["end"]:
                    continue
                if allowed_libs is not None and doc["paper_id"] not in allowed_libs:
                    continue
                score = (match.mem_len + 1) / math.log2(2 + match.occurrences)
                hits[p] = (score, p, docid, doc, match)
        ranked = sorted(hits.values(),
                        key=lambda h: (-h[0], h[2], h[3]["start"]))
        out, total = [], 0
        for score, p, docid, doc, match in ranked:
            start, end = doc["start"], doc["end"]
            if marker:
                # xsa positions are starts; match.mem_len is the matched
                # suffix length, so the boundary is p + mem_len.
                mark = min(doc["end"], p + match.mem_len)
                raw = self.source.slice(start, end)
                at = max(0, min(len(raw), mark - start))
                raw = raw[:at] + b"\n<MATCH_END>\n" + raw[at:]
                text = raw.decode("utf-8", "replace")
            else:
                text = self.source.slice(start, end).decode("utf-8", "replace")
            if not text.strip():
                continue
            out.append({"docid": docid, "paper_id": doc["paper_id"],
                        "section": doc["section"], "score": score,
                        "text": text})
            total += len(text)
            if len(out) >= max_blocks or total >= max_chars:
                break
        return out


STOP = set("a an the and or of to in on at by for from with without as is are was were "
           "be been being do does did done can could should would may might will shall "
           "what which who whom whose when where why how that this these those it its it's "
           "they them their he she his her you your we our i me my not no than then so such "
           "about into over under between during after before more most other some any each "
           "many much few several both either neither one two three".split())


def content_query_variants(query: str, limit: int = 16) -> list[str]:
    """Structural query compiler: entities and adjacent content phrases.

    Does not use benchmark vocabulary or the answer key. Capitalised spans
    cover names/acronyms; stopword-filtered content n-grams cover ordinary
    prose. The index decides whether those exact strings occur.
    """
    text = " ".join(query.strip().split())
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9_+.-]*", text)
    variants = []

    def add(v):
        v = v.strip()
        if len(v) < 3 or v in variants:
            return
        variants.append(v)

    for m in re.finditer(r"[A-Z][A-Za-z0-9_+.-]*(?:\s+[A-Z][A-Za-z0-9_+.-]*)*", text):
        span = m.group(0)
        if span.split()[0].lower() not in STOP:
            add(span)
    content = [i for i, t in enumerate(toks) if t.lower() not in STOP and len(t) > 2]
    for n in (3, 2):
        for i in range(len(toks) - n + 1):
            span = toks[i:i + n]
            if any(t.lower() in STOP or len(t) <= 2 for t in span):
                continue
            add(" ".join(span))
    return variants[:limit]


def context_for(arm: str, item: dict, aux: dict) -> str:
    if arm == "none":
        return ""
    if arm == "abstract":
        return item["title"] + "\n" + item["abstract"]
    if arm == "full":
        return item["paper_text"][:24000]
    if arm == "oracle":
        return aux["oracle"][:4000]
    if arm == "bm25":
        return "\n\n".join(aux["bm25"])
    if arm == "emender":
        return "\n\n".join(x["text"] for x in aux["emender"])
    if arm == "emender_marker":
        return "\n\n".join(x["text"] for x in aux["emender_marker"])
    if arm == "emender_entity":
        return "\n\n".join(x["text"] for x in aux["emender_entity"])
    if arm == "irrelevant":
        return aux["irrelevant"]
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "run"))
    ap.add_argument("--split", default="validation")
    ap.add_argument("--work", default="/mnt/nvme2n1/erikg/emend/bench/qasper_dev")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/bench/qasper_dev/run.jsonl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arms", default="none,abstract,bm25,emender,emender_marker,irrelevant,oracle,full")
    args = ap.parse_args()
    work = Path(args.work)
    if args.mode == "build":
        work.mkdir(parents=True, exist_ok=True)
        print(build_corpus(args.split, work), flush=True)
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    manifest = json.loads((work / "manifest.json").read_text())
    emender = EmenderLite(XSA, str(work / "qasper.sxi2"), manifest,
                          str(work / "corpus.bin"))
    texts = [m["text"] for m in manifest]
    tokenized, idf, avg = bm25_index(texts)
    questions = load_questions(args.split, args.limit)
    # bounded oracle evidence and max-token control contexts
    annotation_rows = None
    from datasets import load_from_disk
    raw = load_from_disk(str(DATA))[args.split]
    by_q = {}
    for row in raw:
        for i, q in enumerate(row["qas"]["question"]):
            ev = []
            for ans in row["qas"]["answers"][i]["answer"]:
                ev.extend(ans["evidence"])
            by_q[(row["id"], q)] = "\n".join(ev)
    host = "/home/erikg/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
    tok = AutoTokenizer.from_pretrained(host)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        host, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(args.device)
    model.eval()
    print(f"[qasper] model=Qwen3-8B bf16 device={args.device} "
          f"questions={len(questions)}", flush=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for idx, item in enumerate(questions):
            bm_hits = [texts[i] for i in bm25_search(item["question"], tokenized,
                                                     idf, avg)]
            em_hits = emender.search(item["question"])
            em_entity = emender.search(
                item["question"],
                variants=content_query_variants(item["question"]))
            em_marked = emender.search(item["question"], marker=True)
            # Deterministic distractor from a different paper, length-matched
            # to the larger retrieval context.
            other_docs = [m for m in manifest
                          if m["paper_id"] != item["paper_id"]]
            anchor = sum(map(ord, item["question"])) % max(1, len(other_docs))
            irrelevant = "\n\n".join(
                m["text"] for m in other_docs[anchor:anchor + 4])[:4000]
            aux = {"oracle": by_q.get((item["paper_id"], item["question"]), ""),
                   "bm25": bm_hits[:4],
                   "emender": em_hits,
                   "emender_entity": em_entity,
                   "emender_marker": em_marked,
                   "irrelevant": irrelevant}
            for arm in arms:
                context = context_for(arm, item, aux)
                prompt = ("Answer the question using the paper passages. "
                          "If the passages do not contain the answer, say "
                          "UNANSWERABLE. Answer with the shortest exact span "
                          "when possible.\n\n"
                          f"Title: {item['title']}\nQuestion: {item['question']}"
                          + (f"\n\nPassages:\n{context}" if context else "")
                          + "\n\nAnswer:")
                message = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                enc = tok(message, return_tensors="pt",
                          add_special_tokens=False).to(args.device)
                with torch.no_grad():
                    out = model.generate(
                        **enc, max_new_tokens=96, do_sample=False,
                        temperature=None, top_p=None, top_k=None,
                        pad_token_id=tok.pad_token_id)
                gen = clean_answer(tok.decode(
                    out[0, enc["input_ids"].shape[1]:],
                    skip_special_tokens=True))
                f1, em = answer_score(gen, item["refs"])
                rec = {"i": idx, "arm": arm, "paper_id": item["paper_id"],
                       "question": item["question"], "refs": item["refs"],
                       "generated": gen, "f1": f1, "em": em,
                       "prompt_chars": len(prompt), "context_chars": len(context),
                       "retrieved": [{"paper_id": x["paper_id"],
                                      "section": x["section"],
                                      "score": x["score"]}
                                     for x in (em_marked if arm == "emender_marker"
                                               else em_hits)]
                       if arm.startswith("emender") else []}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            print(f"[qasper] {idx + 1}/{len(questions)}", flush=True)


if __name__ == "__main__":
    main()
