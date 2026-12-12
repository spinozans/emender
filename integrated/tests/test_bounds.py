"""Document-boundary regression tests for XSEP-derived clipping."""
from __future__ import annotations

import struct

import pytest

from integrated.docs import DocBounds


def test_xsep_ranges_include_text_and_exclude_framing(tmp_path):
    # doc0 "abc\x1e" (start 0), doc1 "\x1e" (start 4, empty text),
    # doc2 "de\x1e" (start 5), doc3 starts exactly at the head cut.
    header = struct.pack("<4sIIIQQQQ", b"XSEP", 1, 1, 64, 4, 8, 1, 0)
    deltas = struct.pack("<4I", 0, 4, 1, 3)
    anchors = struct.pack("<Q", 0)
    path = tmp_path / "seps.bin"
    path.write_bytes(header + deltas + anchors)
    bounds = DocBounds(str(path), 8)
    assert bounds.starts == [0, 4, 5]
    assert bounds.ends == [3, 4, 7]
    assert bounds.length(0) == 3
    assert bounds.length(1) == 0
    assert bounds.doc_of(0) == 0
    assert bounds.doc_of(2) == 0
    assert bounds.doc_of(5) == 2
    assert bounds.doc_of(6) == 2
    for framing_or_outside in (3, 4, 7, 8):
        with pytest.raises(ValueError):
            bounds.doc_of(framing_or_outside)
