"""Real-retrieval training items from the indexed corpus.

For a sampled position in the source tape we take a natural context span and
its true continuation. Memory blocks are the match-local windows the index
returns for that context, clipped to their own documents, with the target
document removed entirely. An item is a *positive* only when the continuation
actually occurs in at least one retrieved block; otherwise it is an absent
control. That makes the requested evidence necessary AND checkable.

The corpus is partitioned into a reserved target pool and a shared memory
pool. Target documents are split train/dev/test and are never evidence; memory
documents can be used by every split because they are never targets. Thus a
test target cannot be memorised as a training target, while its retrieval
distribution matches the training distribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from .blocks import SourceMap
from .docs import DocBounds, DocMap
from .xsa_v2 import MemServeV2


def clean_text(raw: bytes) -> str | None:
    """UTF-8 text without NUL/control bytes. Raw tape contains binary docs;
    a NUL in a serve query is not a legal request and must not reach it."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if any(ord(c) == 0 or ord(c) < 9 or (13 < ord(c) < 32) for c in text):
        return None
    return text


def doc_role(docid: int, modulus: int = 5) -> int:
    """Reserved corpus role: 0 = may be a target, 1..k = memory-only."""
    h = hashlib.sha256(f"doc-role:{docid}".encode()).hexdigest()[:8]
    return int(h, 16) % modulus


def split_of_doc(docid: int) -> str:
    h = hashlib.sha256(f"doc-split:{docid}".encode()).hexdigest()[:8]
    v = int(h, 16) % 100
    return "train" if v < 70 else ("dev" if v < 85 else "test")


def item_id(docid: int, start: int, target: bytes) -> str:
    return hashlib.sha256(
        f"{docid}:{start}:{target!r}".encode()).hexdigest()[:16]


def build(source_path: str, container: str, xsa: str, out_dir: str, *,
          n_positive: int = 2000, n_control: int = 1000,
          query_bytes: int = 192, target_bytes: int = 16,
          suffix_choices: tuple[int, ...] = (16, 24, 32, 48),
          block_before: int = 256, block_after: int = 128,
          k: int = 64, candidates: int = 20000, seed: int = 104729,
          min_depth: int = 512, max_blocks: int = 6,
          client_jobs: int = 2, only_split: str | None = None,
          role_modulus: int = 5,
          seps_path: str = "/mnt/nvme2n1/erikg/pilemap100/seps.bin") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    source = SourceMap(source_path)
    bounds = DocBounds(seps_path, len(source))
    def start_serve():
        return MemServeV2(xsa, container, jobs=client_jobs, min_len=12,
                          k=k, rungs=(), with_docs=True, lf_budget=32,
                          timeout=8.0)

    serve = start_serve()

    def safe_query(payload):
        """A slow/pathological query must not desynchronise the frame stream.

        The server cannot cancel a request already in flight. On any timeout
        or frame error we discard the session, start a fresh one, and reject
        the item; continuing on a stale stream would attribute one query's
        positions to the next item.
        """
        nonlocal serve
        try:
            return serve.query(payload)
        except Exception:
            counts["restarts"] = counts.get("restarts", 0) + 1
            try:
                serve.close()
            except Exception:
                pass
            serve = start_serve()
            return None
    items, control_items = [], []
    counts = {"candidates": 0, "short": 0, "no_retrieval": 0,
              "no_eligible_memory_block": 0, "positive": 0, "control": 0,
              "loc_probes": 0}
    t0 = time.time()
    budget = candidates
    while budget > 0 and (len(items) < n_positive or
                          len(control_items) < n_control):
        batch = min(128, budget)
        budget -= batch
        pos0 = sorted(rng.randrange(0, len(source)) for _ in range(batch))
        for off in pos0:
            counts["candidates"] += 1
            try:
                src_doc = bounds.doc_of(off)
            except ValueError:
                counts["short"] += 1
                continue
            if doc_role(src_doc, role_modulus) != 0:
                counts["source_is_memory_role"] = counts.get(
                    "source_is_memory_role", 0) + 1
                continue
            if only_split is not None and split_of_doc(src_doc) != only_split:
                counts["other_split"] = counts.get("other_split", 0) + 1
                continue
            doc_start, doc_end = bounds.start(src_doc), bounds.end(src_doc)
            if doc_end - doc_start < min_depth:
                counts["short"] += 1
                continue
            lo = doc_start + 64
            hi = doc_end - (query_bytes + target_bytes) - 8
            if hi <= lo:
                counts["short"] += 1
                continue
            qend = rng.randrange(lo + query_bytes, hi)
            qstart = qend - query_bytes
            q = source.slice(qstart, qend)
            target = source.slice(qend, qend + target_bytes)
            query_text = clean_text(q)
            target_text = clean_text(target)
            if query_text is None or target_text is None                     or not target_text.strip():
                counts["non_text"] = counts.get("non_text", 0) + 1
                continue
            if "\n" in target_text or "\r" in target_text:
                counts["non_text"] = counts.get("non_text", 0) + 1
                continue
            # Query compilation is the product's suffix ladder: bind a short
            # suffix so a useful match exists in other documents, while the
            # model still sees the full context window.
            suffix_len = rng.choice(tuple(suffix_choices))
            suffix = q[-suffix_len:]
            if len(suffix.strip()) < 8:
                counts["short"] += 1
                continue
            # A string of one repeated byte can have tens of millions of
            # occurrences and produce no useful match-local evidence.
            if len(set(suffix)) < 5:
                counts["short"] += 1
                continue
            m = safe_query(suffix)
            if m is None or not m["positions"]:
                counts["no_retrieval"] += 1
                continue
            split = split_of_doc(src_doc)
            cands = []
            seen = set()
            for p, d in zip(m["positions"], m["docids"]):
                # Shared memory pool (role != 0); target-pool docs are never
                # evidence, so a held-out target cannot be memorised as memory.
                if d == src_doc or doc_role(d, role_modulus) == 0:
                    continue
                if p in seen:
                    continue
                seen.add(p)
                cands.append((int(p), int(d)))
            if not cands:
                counts["no_eligible_memory_block"] += 1
                continue
            blocks, positives = [], []
            for p, d in cands:
                d = int(d)
                dstart, dend = bounds.start(d), bounds.end(d)
                start = max(dstart, p - block_before)
                end = min(dend, p + block_after)
                if end <= start:
                    continue
                data = source.slice(start, end)
                if not data:
                    continue
                text = data.decode("utf-8", "ignore")
                row = {"docid": d, "pos": p, "start": start, "end": end,
                       "text": text}
                blocks.append(row)
                # xsa positions are the START of the matched suffix. The
                # evidence is the continuation at the match boundary and it
                # must fit inside the same document.
                if (p + suffix_len + len(target) <= dend
                        and source.slice(p + suffix_len,
                                         p + suffix_len + len(target)) == target):
                    positives.append(row)
            if not positives:
                if len(control_items) >= n_control:
                    continue
                control_items.append({
                    "id": item_id(src_doc, qstart, target) + "-ctl",
                    "kind": "span", "mode": "absent",
                    "query": query_text,
                    "blocks": [b["text"] for b in blocks[:max_blocks]],
                    "target": target_text,
                    "docid": src_doc, "split": split,
                    "block_docids": [b["docid"] for b in blocks[:max_blocks]],
                    "suffix_len": suffix_len,
                    "answer_in_blocks": False,
                })
                counts["control"] += 1
                continue
            if len(items) >= n_positive:
                continue
            # Keep answer-bearing blocks among the rest; positive identity is
            # interleaved so the model cannot win by position.
            positive_pos = set(id(b) for b in positives)
            keep = [b for b in blocks if id(b) not in positive_pos]
            keep += [b for b in positives]
            if len(keep) > max_blocks:
                keep = keep[:max_blocks]
                # Ensure at least one answer-bearing block survives truncation.
                if not any(b["text"] in {x["text"] for x in positives}
                           for b in keep):
                    keep[-1] = positives[0]
            rng.shuffle(keep)
            items.append({
                "id": item_id(src_doc, qstart, target),
                "kind": "span", "mode": "optional",
                "query": query_text,
                "blocks": [b["text"] for b in keep],
                "target": target_text,
                "docid": src_doc, "split": split,
                "block_docids": [b["docid"] for b in keep],
                "suffix_len": suffix_len,
                "answer_in_blocks": True,
            })
            counts["positive"] += 1
        n = len(items) + len(control_items)
        if n % 250 < 128:
            print(f"[retrieval-data] items={n} pos={len(items)} "
                  f"ctl={len(control_items)} elapsed={time.time()-t0:.0f}s",
                  flush=True)
    serve.close()
    source.close()
    payload = {"items": items, "control_items": control_items,
               "meta": {"source": source_path, "container": container,
                        "query_bytes": query_bytes,
                        "target_bytes": target_bytes,
                        "block_before": block_before,
                        "block_after": block_after,
                        "suffix_choices": list(suffix_choices),
                        "k": k, "seed": seed,
                        "only_split": only_split,
                        "role_modulus": role_modulus,
                        "seps": seps_path,
                        "alignment": "target at match_start + suffix_len",
                        "counts": counts}}
    (out / "retrieval.json").write_text(json.dumps(payload))
    (out / "receipt.json").write_text(json.dumps(
        {"positive": len(items), "control": len(control_items),
         "counts": counts, "seconds": time.time() - t0,
         "target_doc_disjoint": True, "block_doc_disjoint": True,
         "answer_in_blocks_required_positive": True}, indent=1))
    print(f"[retrieval-data] wrote {len(items)} positive / "
          f"{len(control_items)} control to {out} in {time.time()-t0:.0f}s",
          flush=True)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/mnt/nvme2n1/erikg/pf-10gb.txt")
    ap.add_argument("--container",
                    default="/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2")
    ap.add_argument("--xsa", default="/home/erikg/.cargo/bin/xsa-1cfcdd6d757c")
    ap.add_argument("--out",
                    default="/mnt/nvme2n1/erikg/emend/integrated/retrieval/small")
    ap.add_argument("--positive", type=int, default=2000)
    ap.add_argument("--control", type=int, default=1000)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--target-bytes", type=int, default=16)
    ap.add_argument("--suffixes", default="16,24,32,48")
    ap.add_argument("--seed", type=int, default=104729)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seps",
                    default="/mnt/nvme2n1/erikg/pilemap100/seps.bin")
    ap.add_argument("--only-split", choices=("train", "dev", "test"), default=None)
    args = ap.parse_args()
    build(args.source, args.container, args.xsa, args.out,
          n_positive=args.positive, n_control=args.control,
          candidates=args.candidates, seed=args.seed,
          target_bytes=args.target_bytes,
          suffix_choices=tuple(int(x) for x in args.suffixes.split(",")),
          client_jobs=args.jobs, only_split=args.only_split,
          seps_path=args.seps)
