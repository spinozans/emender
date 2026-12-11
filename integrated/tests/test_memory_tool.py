"""Query-compiler and document-bounded retrieval tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrated.memory_tool import load_doc_manifest, query_variants, render_hits
from integrated.microtasks import build, load_tasks

CONST = json.loads(Path("integrated/constants.json").read_text())


def test_query_variants_include_identifier_not_natural_suffix():
    assert query_variants("service svc-knhufd") == [
        "svc-knhufd", "service svc-knhufd"]
    assert "svc-pedjjx" in query_variants(
        "service handbook svc-pedjjx host port token")
    assert "E-3722" in query_variants("E-3722 remediation command")


@pytest.mark.skipif(not Path(CONST["xsa"]).exists(), reason="xsa binary absent")
def test_identifier_query_reaches_endpoint_document(tmp_path):
    out = tmp_path / "r2"
    build(out, xsa=CONST["xsa"], seed=11, n_per_type=1)
    tasks = load_tasks(out / "tasks.jsonl")
    hop = next(t for t in tasks if t["kind"] == "multihop_endpoint")
    files = sorted((out / "corpus").iterdir())
    texts = {i: p.read_text() for i, p in enumerate(files)}
    endpoint_doc = next(d for d in hop["oracle_docids"]
                        if "SERVICE ENDPOINTS" in texts[d])
    service = texts[endpoint_doc].splitlines()[1]
    manifest = load_doc_manifest(out / "docs_manifest.json")
    text = render_hits(CONST["xsa"], str(out / "r2.sxi2"),
                       str(out / "corpus.bin"),
                       f"service {service}", doc_manifest=manifest)
    assert "SERVICE ENDPOINTS" in text
    assert "port =" in text
    for block in text.split("--- memory hit"):
        if "ALIAS REGISTRY" in block:
            assert "SERVICE ENDPOINTS" not in block

    alias_doc = next(d for d in hop["oracle_docids"]
                     if "ALIAS REGISTRY" in texts[d])
    alias = texts[alias_doc].splitlines()[1].split()[0]
    hop0 = render_hits(CONST["xsa"], str(out / "r2.sxi2"),
                       str(out / "corpus.bin"), alias,
                       doc_manifest=manifest, hop=0)
    assert "SERVICE ENDPOINTS" not in hop0
    hop1 = render_hits(CONST["xsa"], str(out / "r2.sxi2"),
                       str(out / "corpus.bin"), alias,
                       doc_manifest=manifest, hop=1)
    assert "ALIAS REGISTRY" in hop1
    assert "SERVICE ENDPOINTS" in hop1
    assert "port =" in hop1
