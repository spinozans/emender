"""Match clustering and cache tests (no container needed)."""
from __future__ import annotations

import json

from integrated.blocks import SourceMap
from integrated.clusters import ClusterCache, cluster_positions, cluster_summary
from integrated.gate import decide_agreement
from integrated.xsa_client import Match


def test_clusters_group_by_document_and_continuation(tmp_path):
    data = bytearray(b"q" * 10000)
    for pos, byte in ((100, b"A"), (200, b"A"), (300, b"B")):
        data[pos:pos + 8] = b"matchkey"
        data[pos + 8:pos + 40] = byte * 32
    src = tmp_path / "src.bin"
    src.write_bytes(bytes(data))
    sm = SourceMap(str(src))
    m = Match(query_len=8, mem_len=8, qoff=0, occurrences=3,
              positions=(100, 200, 300))
    clusters = cluster_positions(m, {100: 1, 200: 1, 300: 2}, sm,
                                 agree_bytes=32, before=20, after=40)
    assert len(clusters) == 2
    big = next(c for c in clusters if c.docid == 1)
    assert big.positions == (100, 200)
    assert big.signature == b"A" * 32
    assert big.block.pos == 100
    assert big.block.start == 80 and big.block.end == 140
    summary = cluster_summary(clusters, m)
    assert summary["n_clusters"] == 2
    assert summary["top_cluster_weight"] == 2
    assert summary["doc_diversity"] == 2
    sm.close()


def test_agreement_gate_refuses_truncated_positions(tmp_path):
    data = bytearray(b"q" * 1000)
    data[100:104] = b"abcd"
    data[104:136] = b"Z" * 32
    data[200:204] = b"abcd"
    data[204:236] = b"Z" * 32
    src = tmp_path / "src.bin"
    src.write_bytes(bytes(data))
    sm = SourceMap(str(src))
    m = Match(query_len=4, mem_len=4, qoff=0, occurrences=99,
              positions=(100, 200), truncated=True)
    ok, why = decide_agreement(m, sm, {"gate_min_mem_len": 4,
                                      "agree_min_occ": 2,
                                      "agree_bytes": 32})
    assert not ok and why["reason"] == "positions_truncated"
    sm.close()


def test_cluster_cache_roundtrip_and_no_rebuild(tmp_path):
    cache = ClusterCache(tmp_path / "cache")
    calls = {"n": 0}

    def build():
        calls["n"] += 1
        return {"answer": 42, "blob": "abc"}

    q = b"query bytes"
    params = {"k": 1}
    a = cache.get_or_build(q, params, build)
    b = cache.get_or_build(q, params, lambda: (_ for _ in ()).throw(
        AssertionError("should not rebuild")))
    assert a == b == {"answer": 42, "blob": "abc"}
    assert calls["n"] == 1
    files = list((tmp_path / "cache").rglob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["answer"] == 42
