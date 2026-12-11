"""Answer-free gate. No predicate here may see the continuation being scored.

The gate answers one question from the query and retrieved evidence only:
is there exact corpus support for this context, in a block that shares the
query's content? Thresholds are frozen in constants.json after DEV selection.
"""
from __future__ import annotations

import re

from .blocks import Block
from .xsa_client import Match

_WORD = re.compile(rb"[A-Za-z]{4,}")


def content_words(data: bytes) -> set[bytes]:
    return set(_WORD.findall(data.lower()))


def query_coverage(query: bytes, block: bytes) -> float:
    q = content_words(query)
    if not q:
        return 0.0
    return len(q & content_words(block)) / len(q)


def decide(match: Match, query: bytes, blocks: list[Block], c: dict) -> tuple[bool, dict]:
    if match.mem_len < c["gate_min_mem_len"]:
        return False, {"reason": "no_exact_support", "mem_len": match.mem_len}
    if match.occurrences < c["gate_min_occ"]:
        return False, {"reason": "below_occurrence_floor", "occurrences": match.occurrences}
    if not blocks:
        return False, {"reason": "all_matches_self_excluded"}
    cov = max(query_coverage(query, b.data) for b in blocks)
    if cov < c["gate_min_coverage"]:
        return False, {"reason": "coverage_below_gate", "coverage": cov}
    return True, {"reason": "open", "coverage": cov,
                  "mem_len": match.mem_len, "occurrences": match.occurrences,
                  "positions": [b.pos for b in blocks]}
