"""`memory_search` backend for R2 action rollouts.

No task vocabulary, no identifier patterns. Two mechanisms, both measured:

* **Query ladder.** The index reports the longest matching suffix of a query
  (``mem_len``/``qoff``), so the client does not have to guess which part of a
  natural-language query is the useful span. It issues a small ladder of
  suffix lengths and keeps every distinct hit. The ladder is structural
  (lengths only); nothing about token shape is assumed.
* **MEM bridge hop.** A hop is the longest exact substring of the match's
  continuation that also occurs in at least one *other* document. Whether an
  edge exists is decided by the index (positions + m15 document ids), not by
  a pattern in the code. Blocks are clipped to document boundaries so a hop
  cannot leak the neighbouring document.

Both are ablation switches (``--ladder``, ``--hops``) so their contribution is
measurable rather than assumed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .blocks import SourceMap
from .docs import DocMap
from .xsa_client import OneShotPositions

SUFFIX_LADDER = (64, 48, 32, 24, 16, 12, 8)
BRIDGE_MIN_BYTES = 6
BRIDGE_PROBES = 6
BRIDGE_SHRINK = 0.6
# Generic byte classes used only to skip a leading separator before probing a
# prefix. No task vocabulary and no token-shape rules.
_LEAD_DELIMS = b" \t\r\n\"'(),;:[]{}<>|\\/"


def suffix_ladder(query: str, ladder=SUFFIX_LADDER, max_variants: int = 6) -> list[str]:
    """Distinct suffixes of the query at a few lengths (structural only)."""
    text = " ".join(query.strip().split())
    if not text:
        return []
    out: list[str] = []
    for n in ladder:
        if len(text) >= n:
            cand = text[-n:]
            if cand not in out:
                out.append(cand)
        if len(out) >= max_variants:
            break
    if not out:
        out = [text]
    return out


def load_doc_manifest(path):
    rows = json.loads(Path(path).read_text())
    return {int(r["docid"]): (int(r["start"]), int(r["end"])) for r in rows}


def _bridge_probes(continuation: bytes, min_len: int, probes: int,
                   shrink: float) -> list[bytes]:
    """Candidate bridge strings from a continuation.

    Candidates are the whole trimmed continuation, its delimiter-separated
    segments (longest first), and geometrically shorter prefixes. Splitting on
    a byte class and preferring longer strings is structural; whether a
    candidate is a bridge is decided by the index (occurrences and document
    ids), never here. Delimiter segmentation matters because the bytes right
    after a match are usually short function words, so a prefix search alone
    never reaches the content word that recurs elsewhere.
    """
    trimmed = continuation.lstrip(_LEAD_DELIMS)
    cands: list[bytes] = []

    def add(x: bytes):
        if len(x) >= min_len and x not in cands:
            cands.append(x)

    add(trimmed)
    segments = [s for s in _split_delims(trimmed) if len(s) >= min_len]
    for seg in sorted(segments, key=len, reverse=True):
        add(seg)
    n = len(trimmed)
    while n >= min_len:
        add(trimmed[:n])
        n = int(n * shrink)
    return cands[:probes]


def _split_delims(data: bytes) -> list[bytes]:
    out: list[bytes] = []
    start = 0
    for i, byte in enumerate(data):
        if byte in _LEAD_DELIMS:
            if i > start:
                out.append(data[start:i])
            start = i + 1
    if start < len(data):
        out.append(data[start:])
    return out


def render_hits(xsa: str, container: str, source_path: str, query: str,
                *, k: int = 8, min_len: int = 3, before: int = 160,
                after: int = 480, max_blocks: int = 6,
                max_chars: int = 8000, doc_manifest: dict | None = None,
                ladder: bool = True, hop: int = 1,
                variants: list[str] | None = None) -> str:
    if variants is None:
        variants = suffix_ladder(query) if ladder else (
            [" ".join(query.strip().split())] if query.strip() else [])
    if not variants or variants == [""]:
        return "[memory] empty query"
    source = SourceMap(source_path)
    docs = DocMap(xsa, container)
    positions_client = OneShotPositions(xsa, container, k=k, min_len=min_len)

    def probe(text: bytes):
        match = positions_client.query(text)
        if not match.positions:
            return match, {}
        try:
            return match, docs.doc_of(match.positions)
        except Exception:
            return match, {}

    def doc_bounds(docid, p):
        start = max(0, p - before)
        end = min(len(source), p + after)
        if doc_manifest is not None and docid is not None:
            bounds = doc_manifest.get(docid)
            if bounds is not None:
                start = max(start, bounds[0])
                end = min(end, bounds[1])
        return start, end

    seen_positions: set[int] = set()
    hits: list[tuple[float, int, int | None, str, int]] = []

    def collect(text: bytes, label: str, floor: float = 0.0):
        match, docids = probe(text)
        if not match.positions:
            return None
        score = (match.mem_len + 1) / math.log2(2 + match.occurrences) + floor
        for p in match.positions:
            if p in seen_positions:
                continue
            seen_positions.add(p)
            hits.append((score, p, docids.get(p), label, match.mem_len))
        return match, docids

    for variant in variants:
        collect(variant.encode("utf-8", errors="replace"), variant)

    def render(items):
        ranked = sorted(items, key=lambda h: (-h[0],
                                             h[2] if h[2] is not None else -1,
                                             h[1]))
        seen_blocks = set()
        parts = []
        total = 0
        for score, p, docid, label, mem_len in ranked:
            start, end = doc_bounds(docid, p)
            if end <= start:
                continue
            key = (start, end)
            if key in seen_blocks:
                continue
            seen_blocks.add(key)
            text = source.slice(start, end).decode("utf-8", errors="replace")
            parts.append(f"--- memory hit doc={docid} pos={p} match={label!r} "
                         f"mem_len={mem_len} ---\n{text}")
            total += len(text)
            if len(parts) >= max_blocks or total >= max_chars:
                break
        return parts

    parts = render(hits)
    bridge_note = ""
    if hop > 0 and hits:
        top = sorted(hits, key=lambda h: (-h[0], h[1]))[0]
        _score, p0, doc0, _label, mem0 = top
        cont_start = p0 + mem0
        cont_end = min(len(source), cont_start + max(32, after))
        if doc_manifest is not None and doc0 is not None:
            bounds = doc_manifest.get(doc0)
            if bounds is not None:
                cont_end = min(cont_end, bounds[1])
        continuation = source.slice(cont_start, cont_end)
        for cand in _bridge_probes(continuation, BRIDGE_MIN_BYTES,
                                   BRIDGE_PROBES, BRIDGE_SHRINK):
            match, docids = probe(cand)
            if not match.positions or match.occurrences < 2:
                continue
            other = [q for q in match.positions if docids.get(q) != doc0]
            if not other:
                continue
            label = cand.decode("utf-8", errors="replace")[:48]
            for q in other:
                if q in seen_positions:
                    continue
                seen_positions.add(q)
                hits.append((0.0, q, docids.get(q), f"bridge:{label}",
                             match.mem_len))
            bridge_note = (f"\n[bridge] continuation {label!r} occurs in "
                           f"{len({docids.get(q) for q in other})} other "
                           f"document(s)")
            break
        parts = render(hits)
    source.close()
    body = "\n".join(parts) if parts else "[memory] no blocks"
    return body + bridge_note


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--doc-manifest", default=None)
    ap.add_argument("--query", nargs="*", required=True)
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--hops", type=int, default=1)
    ap.add_argument("--no-ladder", action="store_true")
    args = ap.parse_args()
    manifest = load_doc_manifest(args.doc_manifest) if args.doc_manifest else None
    print(render_hits(args.xsa, args.index, args.source, " ".join(args.query),
                      max_chars=args.max_chars, doc_manifest=manifest,
                      ladder=not args.no_ladder, hop=args.hops))
