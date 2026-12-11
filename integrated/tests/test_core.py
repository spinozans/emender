"""Core tests for integrated consult. ``python -m pytest integrated/tests -q``."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from integrated.blocks import SourceMap, extract_blocks
from integrated.gate import decide, query_coverage
from integrated.xsa_client import Match, OneShotPositions, QueryRejected

CONST = json.loads(Path("integrated/constants.json").read_text())


def test_blocks_are_match_local_and_self_excluded(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(bytes((i * 7) % 251 for i in range(10000)))
    sm = SourceMap(str(src))
    m = Match(query_len=64, mem_len=64, qoff=0, occurrences=3,
              positions=(5000, 100, 9000))
    blocks = extract_blocks(m, sm, before=750, after=750, max_blocks=3,
                            exclude_center=5000, exclude_radius=1000)
    assert [b.pos for b in blocks] == [100, 9000]
    assert blocks[0].data == sm.slice(0, 850)
    assert len(blocks[1].data) == 1500
    sm.close()


def test_all_self_matches_silence_the_gate(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"abcdefgh" * 1000)
    sm = SourceMap(str(src))
    m = Match(query_len=64, mem_len=64, qoff=0, occurrences=1, positions=(5000,))
    blocks = extract_blocks(m, sm, before=750, after=750, max_blocks=3,
                            exclude_center=5000, exclude_radius=65536)
    assert blocks == []
    ok, why = decide(m, b"abcdefgh" * 8, blocks, CONST)
    assert not ok and why["reason"] == "all_matches_self_excluded"
    sm.close()


def test_gate_is_answer_free():
    query = b"the exact corpus phrase"
    assert query_coverage(query, b"prefix the exact corpus phrase suffix") == 1.0
    assert query_coverage(query, b"unrelated bytes only") == 0.0


def test_nul_query_rejected():
    with pytest.raises(QueryRejected):
        OneShotPositions("xsa", "c").query(b"a\0b")


@pytest.mark.skipif(not Path(CONST["container"]).exists(), reason="10 GB container absent")
def test_positions_include_the_source_offset():
    """The SA-stride build is logically complete: a 64-byte source slice must
    be findable at its own corpus offset."""
    src = Path(CONST["source"])
    with src.open("rb") as f:
        f.seek(1_000_000)
        q = f.read(64)
    m = OneShotPositions(CONST["xsa"], CONST["container"], k=8).query(q)
    assert m.mem_len == 64
    assert 1_000_000 in m.positions
