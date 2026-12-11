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


def decide_agreement(match: Match, source, c: dict) -> tuple[bool, dict]:
    """Open only when independent positions agree on the continuation.

    The caller passes positions already stripped of the question's own
    document/window for QA/fresh use. In-index self-included SHOW bypasses
    this gate: there the self position is the mechanism, not evidence to be
    tested. For external evidence, one place is not enough — the agreement
    rule (n_occ >= 2, all following bytes identical) measured 99% precision
    where uniqueness measured 73.5%.
    """
    if match.mem_len < c["gate_min_mem_len"]:
        return False, {"reason": "no_exact_support", "mem_len": match.mem_len}
    if getattr(match, "truncated", False):
        return False, {"reason": "positions_truncated",
                       "mem_len": match.mem_len,
                       "positions": len(match.positions),
                       "occurrences": match.occurrences}
    need = c["agree_bytes"]
    positions = list(match.positions)
    if len(positions) < c["agree_min_occ"] or match.occurrences < c["agree_min_occ"]:
        return False, {"reason": "below_agreement_floor",
                       "mem_len": match.mem_len,
                       "positions": len(positions),
                       "occurrences": match.occurrences}
    tails = {}
    for p in positions:
        tail = source.slice(p + match.mem_len, p + match.mem_len + need)
        if len(tail) == need:
            tails.setdefault(tail, []).append(p)
    if len(tails) != 1:
        return False, {"reason": "continuations_disagree",
                       "mem_len": match.mem_len,
                       "distinct_continuations": len(tails),
                       "positions": positions}
    tail, agreed = next(iter(tails.items()))
    if len(agreed) < c["agree_min_occ"]:
        return False, {"reason": "below_agreement_floor",
                       "mem_len": match.mem_len,
                       "positions": len(positions),
                       "valid_continuations": len(agreed)}
    return True, {"reason": "open", "rule": "agreement",
                  "mem_len": match.mem_len, "agree_bytes": need,
                  "positions": agreed,
                  "occurrences": match.occurrences}
