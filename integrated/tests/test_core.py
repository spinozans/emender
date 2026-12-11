"""Core tests for integrated consult. ``python -m pytest integrated/tests -q``."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from integrated.blocks import SourceMap, extract_blocks
from integrated.docs import DocMap
from integrated.gate import decide, decide_agreement, query_coverage
from integrated.xsa_client import (BatchedQuery, LongestMatchServe, Match,
                                  OneShotPositions, QueryRejected)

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


def test_agreement_gate_requires_two_matching_continuations(tmp_path):
    from integrated.gate import decide_agreement
    good = bytearray(b"q" * 400)
    good[100:104] = b"abcd"
    good[104:136] = b"Z" * 32
    good[200:204] = b"abcd"
    good[204:236] = b"Z" * 32
    p = tmp_path / "good.bin"
    p.write_bytes(bytes(good))
    sm = SourceMap(str(p))
    m = Match(query_len=4, mem_len=4, qoff=0, occurrences=2, positions=(100, 200))
    ok, why = decide_agreement(m, sm, {"gate_min_mem_len": 4, "agree_min_occ": 2,
                                      "agree_bytes": 32})
    assert ok and why["rule"] == "agreement"
    sm.close()
    bad = bytearray(good)
    bad[204:236] = b"Y" * 32
    p2 = tmp_path / "bad.bin"
    p2.write_bytes(bytes(bad))
    sm = SourceMap(str(p2))
    ok, why = decide_agreement(m, sm, {"gate_min_mem_len": 4, "agree_min_occ": 2,
                                      "agree_bytes": 32})
    assert not ok and why["reason"] == "continuations_disagree"
    sm.close()
    one = Match(query_len=4, mem_len=4, qoff=0, occurrences=1, positions=(100,))
    ok, why = decide_agreement(one, sm, {"gate_min_mem_len": 4, "agree_min_occ": 2,
                                        "agree_bytes": 32})
    assert not ok and why["reason"] == "below_agreement_floor"


def test_leading_dash_query_is_stripped_to_suffix():
    """A query starting with '-' would be parsed as an option; the client
    must drop leading hyphens and return a true suffix match."""
    src = Path(CONST["source"])
    with src.open("rb") as f:
        data = f.read(2_000_000)
    i = data.find(b"-")
    assert i >= 0
    q = data[i:i + 64]
    m = OneShotPositions(CONST["xsa"], CONST["container"], k=4).query(q)
    assert m.query_len == len(q) - len(q) + len(q.lstrip(b"-"))
    assert m.mem_len <= m.query_len


def test_seam_token_charged_once_and_prefix_tokens_free():
    from integrated.score import target_bits, target_bits_spans
    resp = {"choices": [{"logprobs": {
        "text_offset": [0, 3, 9], "token_logprobs": [None, -1.0, -2.0],
        "tokens": ["The", " quick", " fox"]}}]}
    out = target_bits(resp, prefix_chars=3, target_nchars=6, target_nbytes=6)
    assert out["tokens"] == 1 and out["aligned"] is True
    assert abs(out["bits"] - 1.0 / 0.6931471805599453) < 1e-9
    # A token starting before the boundary and ending after it is charged once.
    resp2 = {"choices": [{"logprobs": {
        "text_offset": [0, 2], "token_logprobs": [None, -3.0],
        "tokens": ["Th", "e quick"]}}]}
    out2 = target_bits(resp2, prefix_chars=3, target_nchars=5, target_nbytes=5)
    assert out2["tokens"] == 1 and out2["aligned"] is False
    assert abs(out2["bits"] - 3.0 / 0.6931471805599453) < 1e-9
    # Union of target spans charges a shared token once.
    resp3 = {"choices": [{"logprobs": {
        "text_offset": [0, 5, 10], "token_logprobs": [None, -1.0, -2.0],
        "tokens": ["aaaaa", "bbbbb", "ccccc"]}}]}
    out3 = target_bits_spans(resp3, [(5, 7), (10, 12)], target_nbytes=4)
    assert out3["tokens"] == 2
    assert abs(out3["bits"] - 3.0 / 0.6931471805599453) < 1e-9


def test_serve_frame_parses_iiq_and_optional_positions():
    head = struct.pack("<IIQ", 64, 0, 2)
    m = LongestMatchServe.parse_payload(64, head, want_positions=False)
    assert (m.mem_len, m.qoff, m.occurrences, m.positions) == (64, 0, 2, ())
    payload = head + struct.pack("<I", 2) + struct.pack("<2Q", 100, 200)
    m = LongestMatchServe.parse_payload(64, payload, want_positions=True)
    assert m.positions == (100, 200)
    with pytest.raises(RuntimeError):
        LongestMatchServe.parse_payload(64, head + b"\x00\x00", want_positions=True)


@pytest.mark.skipif(not Path(CONST["container"]).exists(), reason="10 GB container absent")
def test_docstarts_probe_maps_position_to_document():
    loc = DocMap(CONST["xsa"], CONST["container"]).probe([1_000_000])[0]
    assert loc.docid >= 0
    assert loc.start + loc.depth == 1_000_000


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
