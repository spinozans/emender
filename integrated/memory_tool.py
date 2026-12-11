"""`memory_search` backend for R2 action rollouts.

One-shot XSA positions (60 ms class on 10 GB; tiny on the R2 index), then
match-local blocks from the source. Blocks are clipped to document boundaries
when a manifest is supplied, so a hit in one document cannot leak the next
document into the agent's context. Every call and returned block is logged by
the runner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .blocks import SourceMap
from .docs import DocMap
from .xsa_client import OneShotPositions


def load_doc_manifest(path):
    rows = json.loads(Path(path).read_text())
    return {int(r["docid"]): (int(r["start"]), int(r["end"])) for r in rows}


def render_hits(xsa: str, container: str, source_path: str, query: str,
                *, k: int = 8, min_len: int = 3, before: int = 160,
                after: int = 480, max_blocks: int = 3,
                max_chars: int = 6000, doc_manifest: dict | None = None) -> str:
    query_b = query.encode("utf-8", errors="replace")
    if not query_b.strip():
        return "[memory] empty query"
    positions = OneShotPositions(xsa, container, k=k, min_len=min_len)
    match = positions.query(query_b)
    if not match.positions:
        return f"[memory] no exact match (mem_len={match.mem_len})"
    docs = DocMap(xsa, container)
    try:
        docids = docs.doc_of(match.positions)
    except Exception:
        docids = {}
    source = SourceMap(source_path)
    seen = set()
    parts = []
    total = 0
    for p in sorted(match.positions):
        start = max(0, p - before)
        end = min(len(source), p + after)
        if doc_manifest is not None and p in docids:
            bounds = doc_manifest.get(docids[p])
            if bounds is not None:
                start = max(start, bounds[0])
                end = min(end, bounds[1])
        if end <= start:
            continue
        key = (start, end)
        if key in seen:
            continue
        seen.add(key)
        text = source.slice(start, end).decode("utf-8", errors="replace")
        header = (f"--- memory hit doc={docids.get(p)} pos={p} "
                  f"mem_len={match.mem_len} ---\n")
        chunk = header + text
        parts.append(chunk)
        total += len(chunk)
        if len(parts) >= max_blocks or total >= max_chars:
            break
    source.close()
    return "\n".join(parts) if parts else "[memory] no blocks"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--doc-manifest", default=None)
    ap.add_argument("--query", nargs="*", required=True)
    ap.add_argument("--max-chars", type=int, default=6000)
    args = ap.parse_args()
    manifest = load_doc_manifest(args.doc_manifest) if args.doc_manifest else None
    print(render_hits(args.xsa, args.index, args.source, " ".join(args.query),
                      max_chars=args.max_chars, doc_manifest=manifest))
