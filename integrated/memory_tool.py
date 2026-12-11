"""`memory_search` backend for R2 action rollouts.

The query compiler is deliberately small and explicit. A natural-language
query like "service svc-knhufd" exact-matches only the alias document (the
space before the identifier is part of the suffix); the bare identifier finds
both the alias and the endpoint document. So the tool issues the full query
plus identifier/suffix kernels, unions positions with provenance, and clips
blocks to document boundaries.

This is a recall-first query compiler; the serving path will later use the
persistent index and a learned router. Every call is logged by the runner.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .blocks import SourceMap
from .docs import DocMap
from .xsa_client import OneShotPositions

STOPWORDS = {
    "a", "an", "the", "for", "and", "with", "from", "into", "your", "you",
    "use", "using", "write", "create", "find", "show", "get", "what", "where",
    "is", "are", "of", "to", "in", "on", "by", "service", "services",
    "handbook", "registry", "endpoint", "endpoints", "host", "port", "token",
    "remediation", "command", "alias", "memory", "please", "exact", "value",
}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def query_variants(query: str, max_variants: int = 8) -> list[str]:
    """Deterministic query kernels: full text, suffix phrases, identifiers."""
    base = " ".join(query.strip().split())
    if not base:
        return []
    out = [base]
    tokens = _TOKEN.findall(base)
    for tok in reversed(tokens):
        low = tok.lower()
        identifier = (any(c.isdigit() for c in tok) or "-" in tok
                      or "_" in tok or len(tok) >= 12)
        if low in STOPWORDS and not identifier:
            continue
        if identifier and tok not in out:
            out.append(tok)
    for n in (3, 2):
        if len(tokens) >= n:
            cand = " ".join(tokens[-n:])
            if cand not in out and not all(
                    t.lower() in STOPWORDS for t in tokens[-n:]):
                out.append(cand)
    return out[:max_variants]


def load_doc_manifest(path):
    rows = json.loads(Path(path).read_text())
    return {int(r["docid"]): (int(r["start"]), int(r["end"])) for r in rows}


def render_hits(xsa: str, container: str, source_path: str, query: str,
                *, k: int = 8, min_len: int = 3, before: int = 160,
                after: int = 480, max_blocks: int = 6,
                max_chars: int = 8000, doc_manifest: dict | None = None,
                variants: list[str] | None = None) -> str:
    variants = variants if variants is not None else query_variants(query)
    if not variants:
        return "[memory] empty query"
    source = SourceMap(source_path)
    docs = DocMap(xsa, container)
    positions_client = OneShotPositions(xsa, container, k=k, min_len=min_len)
    hits = []
    seen_positions = set()
    for variant in variants:
        match = positions_client.query(variant.encode("utf-8", errors="replace"))
        if not match.positions:
            continue
        docids = {}
        try:
            docids = docs.doc_of(match.positions)
        except Exception:
            pass
        for p in match.positions:
            if p in seen_positions:
                continue
            seen_positions.add(p)
            score = (match.mem_len + 1) / math.log2(2 + match.occurrences)
            hits.append((score, p, docids.get(p), variant, match.mem_len))
    if not hits:
        source.close()
        return f"[memory] no exact match (variants={variants})"
    hits.sort(key=lambda h: (-h[0], h[2] if h[2] is not None else -1, h[1]))
    seen_blocks = set()
    parts = []
    total = 0
    for score, p, docid, variant, mem_len in hits:
        start = max(0, p - before)
        end = min(len(source), p + after)
        if doc_manifest is not None and docid is not None:
            bounds = doc_manifest.get(docid)
            if bounds is not None:
                start = max(start, bounds[0])
                end = min(end, bounds[1])
        if end <= start:
            continue
        key = (start, end)
        if key in seen_blocks:
            continue
        seen_blocks.add(key)
        text = source.slice(start, end).decode("utf-8", errors="replace")
        header = (f"--- memory hit doc={docid} pos={p} match={variant!r} "
                  f"mem_len={mem_len} ---\n")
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
    ap.add_argument("--max-chars", type=int, default=8000)
    args = ap.parse_args()
    manifest = load_doc_manifest(args.doc_manifest) if args.doc_manifest else None
    print(render_hits(args.xsa, args.index, args.source, " ".join(args.query),
                      max_chars=args.max_chars, doc_manifest=manifest))
