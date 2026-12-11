"""Source mmap and match-local block extraction.

The representation fix from RESULT_TRAINED_READER: show the bytes around the
match, not a document head. Blocks are cut from the source text at XSA corpus
offsets. Exclusion of the evaluation cut's own neighborhood is mandatory: a
self-match would place the answer key directly in the prompt.
"""
from __future__ import annotations

import mmap
from dataclasses import dataclass

from .xsa_client import Match


@dataclass(frozen=True)
class Block:
    pos: int
    start: int
    end: int
    data: bytes


class SourceMap:
    def __init__(self, path: str):
        self._f = open(path, "rb", buffering=0)
        self.mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self) -> int:
        return len(self.mm)

    def slice(self, start: int, end: int) -> bytes:
        return self.mm[max(0, start):min(len(self.mm), end)]

    def close(self):
        self.mm.close()
        self._f.close()


def extract_blocks(match: Match, source: SourceMap, *, before: int, after: int,
                   max_blocks: int, exclude_center: int | None = None,
                   exclude_radius: int = 0,
                   doc_of: dict[int, int] | None = None,
                   exclude_doc: int | None = None) -> list[Block]:
    """Blocks around retrieved match positions, deduped, self-excluded.

    Two independent self-exclusion mechanisms (use both when available):
    ``exclude_center``/``exclude_radius`` is the window fallback; ``doc_of``
    maps a candidate position to its m15 document id and ``exclude_doc`` is
    the question's document. Document exclusion is exact — a match in the
    question's own document must never place the answer key in the prompt.
    """
    seen: set[tuple[int, int]] = set()
    out: list[Block] = []
    for pos in match.positions:
        if exclude_center is not None and abs(pos - exclude_center) <= exclude_radius:
            continue
        if doc_of is not None and exclude_doc is not None \
                and doc_of.get(pos) == exclude_doc:
            continue
        start = max(0, pos - before)
        end = min(len(source), pos + after)
        key = (start, end)
        if key in seen:
            continue
        seen.add(key)
        out.append(Block(pos=pos, start=start, end=end,
                         data=source.slice(start, end)))
        if len(out) >= max_blocks:
            break
    return out
