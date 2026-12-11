"""Retrieval-tool tests: no task vocabulary, measured MEM bridges."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from integrated.memory_tool import (_bridge_probes, load_doc_manifest,
                                    render_hits, suffix_ladder)
from integrated.xsa_client import _argv

CONST = json.loads(Path("integrated/constants.json").read_text())


def test_retrieval_has_no_task_vocabulary():
    """The tool must not encode corpus naming conventions."""
    src = Path("integrated/memory_tool.py").read_text()
    for literal in ("alias-", "svc-", "runbook", "handbook", "registry",
                    "endpoint", "E-"):
        assert literal not in src, f"task-specific literal {literal!r} in tool"


def test_suffix_ladder_is_lengths_only():
    text = "alpha beta gamma delta epsilon"
    variants = suffix_ladder(text, ladder=(16, 8, 4))
    assert variants == [text[-16:], text[-8:], text[-4:]]
    assert suffix_ladder("   ") == []
    # A single short query still yields itself.
    assert suffix_ladder("abc", ladder=(8,)) == ["abc"]


def test_bridge_probes_are_prefixes_of_trimmed_continuation():
    probes = _bridge_probes(b"  wolverine carries it", min_len=6,
                            probes=6, shrink=0.6)
    assert probes[0] == b"wolverine carries it"
    assert b"wolverine" in probes  # a delimiter-separated segment
    assert b"carries" in probes
    assert all(probes[0].startswith(p) or p in probes[1:] for p in probes)


def test_bridge_probes_reach_content_after_short_function_word():
    # The bytes right after a match are usually short function words, so a
    # prefix-only search never reaches the content word.
    probes = _bridge_probes(b" is wolverine\n", min_len=6, probes=6,
                            shrink=0.6)
    assert b"wolverine" in probes


def _corpus(tmp_path: Path, docs: list[bytes]):
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    manifest = []
    offset = 0
    for i, text in enumerate(docs):
        name = f"doc{i:02d}.txt"
        (cdir / name).write_bytes(text)
        manifest.append({"docid": i, "filename": name, "task_id": None,
                         "start": offset, "end": offset + len(text)})
        offset += len(text)
    (tmp_path / "corpus.bin").write_bytes(b"".join(docs))
    (tmp_path / "docs_manifest.json").write_text(json.dumps(manifest))
    index = tmp_path / "c.sxi2"
    r = subprocess.run(_argv([CONST["xsa"], "build", "--input", str(cdir),
                              "-o", str(index), "--no-resume"]),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-300:]
    return index, load_doc_manifest(tmp_path / "docs_manifest.json")


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_mem_bridge_is_discovered_by_the_index_not_by_a_pattern(tmp_path):
    """The bridge word has no identifier shape; only the index can find it."""
    docs = [
        b"the keeper of the gate is wolverine\n",          # 0: query source
        b"filler text about unrelated matters here\n",      # 1: distractor
        b"wolverine holds the code value\n",                # 2: other document
    ]
    index, manifest = _corpus(tmp_path, docs)
    args = dict(xsa=CONST["xsa"], container=str(index),
                source_path=str(tmp_path / "corpus.bin"),
                doc_manifest=manifest)

    no_hop = render_hits(query="keeper of the gate", hop=0, **args)
    assert "wolverine" in no_hop
    assert "holds the code value" not in no_hop

    with_hop = render_hits(query="keeper of the gate", hop=1, **args)
    assert "wolverine" in with_hop
    assert "holds the code value" in with_hop, with_hop
    assert "[bridge]" in with_hop


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_blocks_are_clipped_to_document_boundaries(tmp_path):
    docs = [
        b"alpha marker one two three\n",
        b"leak me if you are sloppy\n",
    ]
    index, manifest = _corpus(tmp_path, docs)
    text = render_hits(xsa=CONST["xsa"], container=str(index),
                       source_path=str(tmp_path / "corpus.bin"),
                       doc_manifest=manifest, query="alpha marker",
                       hop=0, after=400, before=400)
    assert "alpha marker" in text
    assert "leak me if you are sloppy" not in text
