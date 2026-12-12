"""Consensus-labelled real-corpus memory tasks.

Raw retrieval does not tell you which of several continuations a held-out
source document used. Labelling by the source makes an ambiguous task. Here
the label is computed from the retrieved evidence itself:

* gather exact continuations after a real suffix match, from the memory-role
  document pool;
* if every matched passage agrees on one 8-byte continuation, that is the
  answer and every block contains the same marker-aligned evidence;
* if passages disagree, the answer is ABSTAIN: the evidence cannot select a
  single continuation. At most one block per distinct continuation is shown,
  so the disagreement is visible to the model.

This is a controlled integration task over real index retrieval. It does not
claim natural-language composition; it tests whether hook delivery can make
the host emit evidence that is present, and stay silent when it is ambiguous.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from .blocks import SourceMap
from .docs import DocBounds
from .retrieval_data import clean_text, doc_role, split_of_doc
from .xsa_v2 import MemServeV2

MARKER = b"\n<MATCH_END>\n"


def build(source_path: str, container: str, xsa: str, out_dir: str, *,
          n_positive: int = 2000, n_control: int = 1000,
          query_bytes: int = 192, target_bytes: int = 8,
          suffix_choices: tuple[int, ...] = (8, 12, 16, 24),
          block_before: int = 256, block_after: int = 128,
          k: int = 32, candidates: int = 20000, seed: int = 104729,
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
    counts = {"candidates": 0, "positive": 0, "control": 0,
              "ambiguous_too_many": 0, "no_clean": 0, "short": 0,
              "no_retrieval": 0, "restarts": 0}

    def safe_query(payload):
        nonlocal serve
        try:
            return serve.query(payload)
        except Exception:
            counts["restarts"] += 1
            try:
                serve.close()
            except Exception:
                pass
            serve = start_serve()
            return None

    items, control_items = [], []
    budget = candidates
    t0 = time.time()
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
                continue
            split = split_of_doc(src_doc)
            if only_split is not None and split != only_split:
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
            query_text = clean_text(q)
            if query_text is None:
                counts["short"] += 1
                continue
            suffix_len = rng.choice(tuple(suffix_choices))
            suffix = q[-suffix_len:]
            if len(suffix.strip()) < 8 or len(set(suffix)) < 5:
                counts["short"] += 1
                continue
            m = safe_query(suffix)
            if m is None or not m["positions"]:
                counts["no_retrieval"] += 1
                continue
            cands, seen = [], set()
            for p, d in zip(m["positions"], m["docids"]):
                d = int(d)
                if d == src_doc or doc_role(d, role_modulus) == 0:
                    continue
                if p in seen:
                    continue
                seen.add(p)
                cands.append((int(p), d))
            if not cands:
                counts["no_retrieval"] += 1
                continue
            variants: dict[bytes, list[dict]] = {}
            for p, d in cands:
                d = int(d)
                dstart, dend = bounds.start(d), bounds.end(d)
                if p + suffix_len + target_bytes > dend:
                    continue
                cont = source.slice(p + suffix_len,
                                    p + suffix_len + target_bytes)
                ctext = clean_text(cont)
                if len(cont) != target_bytes or ctext is None \
                        or not ctext.strip() \
                        or any(c in ctext for c in "\t\n\r"):
                    continue
                start = max(dstart, p - block_before)
                end = min(dend, p + block_after)
                mark_at = p + suffix_len - start
                if end <= start or not (0 <= mark_at <= end - start):
                    continue
                data = source.slice(start, end)
                marked = data[:mark_at] + MARKER + data[mark_at:]
                row = {"docid": d, "pos": p, "continuation": ctext,
                       "text": marked.decode("utf-8", "ignore")}
                # One visible witness per distinct continuation; ambiguity
                # must be visible to the model, so all variants are covered.
                variants.setdefault(cont, []).append(row)
            if not variants:
                counts["no_clean"] += 1
                continue
            if len(variants) > max_blocks:
                counts["ambiguous_too_many"] += 1
                continue
            common = {"query": query_text, "suffix_len": suffix_len,
                      "query_docid": src_doc, "docid": src_doc,
                      "split": split,
                      "block_docids": [v[0]["docid"]
                                       for v in variants.values()]}
            if len(variants) == 1:
                cont, rows = next(iter(variants.items()))
                if len(items) >= n_positive:
                    continue
                # Keep several independent same-consensus witnesses (one per
                # document). Positives must not be easier than controls.
                keep, seen_docs = [], set()
                for row in rows:
                    if row["docid"] in seen_docs:
                        continue
                    seen_docs.add(row["docid"])
                    keep.append(row)
                    if len(keep) >= max_blocks:
                        break
                if not keep:
                    continue
                # Fixed block count for positives and controls: otherwise a
                # model can predict "many blocks => abstain" and never learn
                # to read disagreement. Duplicate consensus witnesses to the
                # same budget used for conflicting controls.
                shown = [keep[i % len(keep)] for i in range(max_blocks)]
                items.append({
                    **common, "id": f"{src_doc}-{qstart}-{suffix_len}-{len(items)}",
                    "kind": "span", "mode": "consensus",
                    "blocks": [row["text"] for row in shown],
                    "target": keep[0]["continuation"],
                    "block_docids": [row["docid"] for row in shown],
                    "answer_in_blocks": True})
                counts["positive"] += 1
            else:
                if len(control_items) >= n_control:
                    continue
                witnesses = [rows[0] for rows in variants.values()]
                # Show every distinct continuation, then fill the fixed budget
                # with repeats so block count carries no class information.
                pool = [row for rows in variants.values() for row in rows]
                rng.shuffle(pool)
                shown = witnesses + [pool[i % len(pool)]
                                     for i in range(max_blocks - len(witnesses))]
                rng.shuffle(shown)
                control_items.append({
                    **common,
                    "id": f"{src_doc}-{qstart}-{suffix_len}-ctl-{len(control_items)}",
                    "kind": "span", "mode": "ambiguous",
                    "blocks": [row["text"] for row in shown],
                    "target": "",
                    "block_docids": [row["docid"] for row in shown],
                    "answer_in_blocks": False,
                    "continuations": [rows[0]["continuation"]
                                      for rows in variants.values()]})
                counts["control"] += 1
        n = len(items) + len(control_items)
        if n % 500 < 128:
            print(f"[consensus] items={n} pos={len(items)} "
                  f"ctl={len(control_items)} elapsed={time.time()-t0:.0f}s",
                  flush=True)
    serve.close()
    source.close()
    payload = {"items": items, "control_items": control_items,
               "meta": {"source": source_path, "container": container,
                        "query_bytes": query_bytes,
                        "target_bytes": target_bytes,
                        "suffix_choices": list(suffix_choices),
                        "marker": MARKER.decode(),
                        "counts": counts, "seed": seed,
                        "seps": seps_path,
                        "claim": "evidence-consensus emission, not natural "
                                 "source continuation"}}
    (out / "retrieval.json").write_text(json.dumps(payload))
    (out / "receipt.json").write_text(json.dumps(
        {"positive": len(items), "control": len(control_items),
         "counts": counts, "seconds": time.time() - t0,
         "label": "unique continuation across memory-role matches",
         "query_documents_are_split": True,
         "memory_pool_is_query_disjoint": True}, indent=1))
    print(f"[consensus] wrote {len(items)} positive / "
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
                    default="/mnt/nvme2n1/erikg/emend/integrated/consensus/call")
    ap.add_argument("--positive", type=int, default=2000)
    ap.add_argument("--control", type=int, default=1000)
    ap.add_argument("--candidates", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=104729)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seps",
                    default="/mnt/nvme2n1/erikg/pilemap100/seps.bin")
    ap.add_argument("--only-split", choices=("train", "dev", "test"),
                    default=None)
    args = ap.parse_args()
    build(args.source, args.container, args.xsa, args.out,
          n_positive=args.positive, n_control=args.control,
          candidates=args.candidates, seed=args.seed,
          client_jobs=args.jobs, only_split=args.only_split,
          seps_path=args.seps)
