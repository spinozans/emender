"""`memory_search` backend for R2 action rollouts.

Query compilation is deliberately explicit: identifier and suffix kernels
first, natural-language query last, then up to one bounded identifier hop
(alias -> service, error code -> runbook). Blocks are clipped to document
boundaries, so the first hop cannot leak the second.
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
_HOP_ID = re.compile(r"\b(?:alias|svc|E)-[A-Za-z0-9-]+\b", re.I)


def query_variants(query: str, max_variants: int = 8) -> list[str]:
    """Deterministic query kernels: identifiers first, suffix phrases next,
    full natural-language query last."""
    base = " ".join(query.strip().split())
    if not base:
        return []
    tokens = _TOKEN.findall(base)
    ids = []
    for tok in reversed(tokens):
        low = tok.lower()
        identifier = (any(c.isdigit() for c in tok) or "-" in tok
                      or "_" in tok or len(tok) >= 12)
        if low in STOPWORDS and not identifier:
            continue
        if identifier and tok not in ids:
            ids.append(tok)
    suffixes = []
    for n in (3, 2):
        if len(tokens) >= n:
            cand = " ".join(tokens[-n:])
            if cand not in ids and cand != base and not all(
                    t.lower() in STOPWORDS for t in tokens[-n:]):
                suffixes.append(cand)
    if ids:
        out = ids + suffixes
        if base not in out:
            out.append(base)
    else:
        out = [base] + [s for s in suffixes if s != base]
    return out[:max_variants]


def load_doc_manifest(path):
    rows = json.loads(Path(path).read_text())
    return {int(r["docid"]): (int(r["start"]), int(r["end"])) for r in rows}


def render_hits(xsa: str, container: str, source_path: str, query: str,
                *, k: int = 8, min_len: int = 3, before: int = 160,
                after: int = 480, max_blocks: int = 6,
                max_chars: int = 8000, doc_manifest: dict | None = None,
                variants: list[str] | None = None, hop: int = 1) -> str:
    variants = variants if variants is not None else query_variants(query)
    if not variants:
        return "[memory] empty query"
    source = SourceMap(source_path)
    docs = DocMap(xsa, container)
    positions_client = OneShotPositions(xsa, container, k=k, min_len=min_len)
    query_words = set(re.findall(r"[A-Za-z0-9_.-]+", query.lower()))

    def gather(variants_to_use, seen_positions, score_floor=0.0):
        hits = []
        for variant in variants_to_use:
            match = positions_client.query(variant.encode("utf-8", errors="replace"))
            if not match.positions:
                continue
            try:
                docids = docs.doc_of(match.positions)
            except Exception:
                docids = {}
            score = (match.mem_len + 1) / math.log2(2 + match.occurrences)
            for p in match.positions:
                if p in seen_positions:
                    continue
                seen_positions.add(p)
                hits.append((score + score_floor, p, docids.get(p),
                             variant, match.mem_len))
        return hits

    def render(hits):
        hits = sorted(hits, key=lambda h: (-h[0],
                                           h[2] if h[2] is not None else -1,
                                           h[1]))
        seen_blocks = set()
        per_variant = {}
        parts = []
        part_texts = []
        total = 0
        for score, p, docid, variant, mem_len in hits:
            if per_variant.get(variant, 0) >= 2:
                continue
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
            per_variant[variant] = per_variant.get(variant, 0) + 1
            text = source.slice(start, end).decode("utf-8", errors="replace")
            header = (f"--- memory hit doc={docid} pos={p} match={variant!r} "
                      f"mem_len={mem_len} ---\n")
            parts.append(header + text)
            part_texts.append(text)
            total += len(header) + len(text)
            if len(parts) >= max_blocks or total >= max_chars:
                break
        return parts, part_texts

    seen_positions = set()
    hits = gather(variants, seen_positions)
    parts, part_texts = render(hits)
    if hop > 0 and parts:
        hop_ids = []
        for text in part_texts:
            for tok in _HOP_ID.findall(text):
                low = tok.lower()
                if low not in query_words and low not in hop_ids:
                    hop_ids.append(low)
        new_hits = []
        for hop_id in hop_ids[:2]:
            new_hits.extend(gather([hop_id], seen_positions, score_floor=-100.0))
        if new_hits:
            hits.extend(new_hits)
            parts, part_texts = render(hits)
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
    ap.add_argument("--hops", type=int, default=1)
    args = ap.parse_args()
    manifest = load_doc_manifest(args.doc_manifest) if args.doc_manifest else None
    print(render_hits(args.xsa, args.index, args.source, " ".join(args.query),
                      max_chars=args.max_chars, doc_manifest=manifest,
                      hop=args.hops))
