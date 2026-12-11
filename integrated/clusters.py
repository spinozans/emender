"""Maximal-exact-match clustering with exact provenance.

A query's longest MEM gives a set of corpus positions. We cluster those
positions by (m15 document id, continuation signature). A cluster is the
unit of evidence the gate and writer see: same document, same bytes after the
match. Distinct continuations stay distinct hypotheses; they are never
averaged into a false consensus.

The retrieval clients and caches are separated so the same clusters feed the
analytic prior (A0), the learned gate (A1), and the learned writer (A2).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .blocks import Block, SourceMap
from .docs import DocMap
from .xsa_client import Match, OneShotPositions


@dataclass(frozen=True)
class Cluster:
    docid: int | None
    signature: bytes                 # continuation bytes after the MEM
    positions: tuple[int, ...]       # match-start corpus offsets
    mem_len: int
    block: Block                     # representative match-local block

    @property
    def weight(self) -> int:
        return len(self.positions)

    @property
    def key(self) -> str:
        return f"{self.docid}:{self.signature.hex()}"

    def to_json(self) -> dict:
        return {
            "docid": self.docid,
            "signature_hex": self.signature.hex(),
            "positions": list(self.positions),
            "mem_len": self.mem_len,
            "block": {
                "pos": self.block.pos,
                "start": self.block.start,
                "end": self.block.end,
                "sha256": hashlib.sha256(self.block.data).hexdigest(),
                "data_hex": self.block.data.hex(),
            },
        }


def cluster_positions(match: Match, docids: dict[int, int] | None,
                      source: SourceMap, *, agree_bytes: int,
                      before: int, after: int) -> list[Cluster]:
    """Cluster positions by (document, continuation signature).

    ``docids`` maps match-start positions to m15 document ids; None is allowed
    for synthetic corpora. All positions in a cluster share one document and
    one continuation signature by construction.
    """
    groups: dict[tuple[int | None, bytes], list[int]] = {}
    for pos in match.positions:
        docid = docids.get(pos) if docids is not None else None
        sig = source.slice(pos + match.mem_len, pos + match.mem_len + agree_bytes)
        groups.setdefault((docid, sig), []).append(pos)
    out = []
    for (docid, sig), positions in groups.items():
        first = min(positions)
        start = max(0, first - before)
        end = min(len(source), first + after)
        out.append(Cluster(
            docid=docid,
            signature=sig,
            positions=tuple(sorted(positions)),
            mem_len=match.mem_len,
            block=Block(pos=first, start=start, end=end,
                        data=source.slice(start, end)),
        ))
    out.sort(key=lambda c: (-len(c.positions), -c.mem_len,
                            -1 if c.docid is None else c.docid, c.signature))
    return out


def cluster_summary(clusters: list[Cluster], match: Match) -> dict:
    """Flat, answer-free scalar features for gate/writer models."""
    total = sum(c.weight for c in clusters)
    weights = [c.weight / total for c in clusters] if total else []
    entropy = -sum(w * __import__("math").log2(w) for w in weights if w > 0)
    return {
        "query_len": match.query_len,
        "mem_len": match.mem_len,
        "qoff": match.qoff,
        "occurrences": match.occurrences,
        "n_positions": len(match.positions),
        "positions_truncated": match.truncated,
        "n_clusters": len(clusters),
        "cluster_positions": total,
        "cluster_weight_entropy_bits": entropy,
        "top_cluster_weight": max((c.weight for c in clusters), default=0),
        "top_cluster_share": (max((c.weight for c in clusters), default=0) / total
                              if total else 0.0),
        "doc_diversity": len({c.docid for c in clusters}),
        "agreeing_continuations": sum(
            1 for c in clusters if len(c.signature) > 0),
        "clusters": [c.to_json() for c in clusters],
    }


class MatchClusterer:
    """One-shot query -> m15 doc map -> clusters (30-60 ms path)."""

    def __init__(self, xsa: str, container: str, source_path: str,
                 *, k_positions: int = 32, agree_bytes: int = 32,
                 block_before: int = 750, block_after: int = 750):
        self.source = SourceMap(source_path)
        self.positions = OneShotPositions(xsa, container, k=k_positions)
        self.docs = DocMap(xsa, container)
        self.agree_bytes = agree_bytes
        self.block_before = block_before
        self.block_after = block_after
        self.k_positions = k_positions
        self.container = container
        self.xsa = xsa

    def for_query(self, query: bytes):
        match = self.positions.query(query)
        docids = self.docs.doc_of(match.positions) if match.positions else {}
        clusters = cluster_positions(
            match, docids, self.source,
            agree_bytes=self.agree_bytes,
            before=self.block_before, after=self.block_after)
        return match, clusters

    def record(self, query: bytes) -> dict:
        match, clusters = self.for_query(query)
        return {
            "query_hex": query.hex(),
            "params": {
                "xsa": self.xsa, "container": self.container,
                "k_positions": self.k_positions,
                "agree_bytes": self.agree_bytes,
                "block_before": self.block_before,
                "block_after": self.block_after,
            },
            "match": {
                "query_len": match.query_len, "mem_len": match.mem_len,
                "qoff": match.qoff, "occurrences": match.occurrences,
                "positions": list(match.positions),
                "truncated": match.truncated,
            },
            "summary": cluster_summary(clusters, match),
        }

    def close(self):
        self.source.close()


class ClusterCache:
    """Content-addressed JSON cache for cluster records."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, query: bytes, params: dict) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(params, sort_keys=True).encode())
        h.update(b"\0")
        h.update(query)
        return h.hexdigest()

    def get_or_build(self, query: bytes, params: dict, builder) -> dict:
        key = self.key(query, params)
        path = self.root / key[:2] / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        value = builder()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, sort_keys=True))
        os.replace(tmp, path)
        return value
