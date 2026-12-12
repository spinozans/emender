"""Exact document boundaries from the container's embedded m15 docstarts.

`xsa docstarts probe <container> --positions FILE` reads a raw little-endian
u64 array and prints one line per position:
``PROBE pos=P docid=D start=S depth=O`` (P = S + O). This is the exact
self-exclusion mechanism; no position-window guessing needed.
"""
from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass

from .xsa_client import _argv

_PROBE = re.compile(rb"PROBE pos=(\d+) docid=(\d+) start=(\d+) depth=(\d+)")


@dataclass(frozen=True)
class DocLoc:
    pos: int
    docid: int
    start: int
    depth: int


class DocMap:
    def __init__(self, xsa: str, container: str, timeout: float = 300.0):
        self.xsa = xsa
        self.container = container
        self.timeout = timeout
        self.cache: dict[int, DocLoc] = {}

    def probe(self, positions) -> list[DocLoc]:
        positions = [int(p) for p in positions]
        missing = [p for p in positions if p not in self.cache]
        if missing:
            fd, path = tempfile.mkstemp(prefix="docstarts-", suffix=".u64")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(struct.pack(f"<{len(missing)}Q", *missing))
                r = subprocess.run(
                    _argv([self.xsa, "docstarts", "probe", self.container,
                           "--positions", path]),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=self.timeout)
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if r.returncode != 0:
                raise RuntimeError(f"docstarts probe failed: {r.stderr[-300:]!r}")
            got = {}
            for line in r.stdout.splitlines():
                m = _PROBE.match(line)
                if m:
                    pos, docid, start, depth = (int(x) for x in m.groups())
                    got[pos] = DocLoc(pos=pos, docid=docid, start=start, depth=depth)
            for p in missing:
                if p not in got:
                    raise RuntimeError(f"docstarts probe returned no row for {p}")
                loc = got[p]
                assert loc.start + loc.depth == p
                self.cache[p] = loc
        return [self.cache[p] for p in positions]

    def doc_of(self, positions) -> dict[int, int]:
        return {loc.pos: loc.docid for loc in self.probe(positions)}


class DocBounds:
    """Ground-truth document text ranges from an XSEP v1 ``seps.bin``.

    ``docstarts probe`` gives (docid, start, offset-within-doc) for a
    position; it does **not** give the document length. The XSEP delta stream
    does. These ranges were validated against the probe and exclude the
    framing 0x1E byte where present.
    """

    def __init__(self, seps_path: str, text_len: int):
        import array
        import struct
        import sys
        self.path = str(seps_path)
        self.text_len = int(text_len)
        with open(self.path, "rb") as f:
            header = f.read(48)
            if len(header) != 48 or header[:4] != b"XSEP":
                raise ValueError("XSEP v1 header required")
            (magic, version, _flags, stride, docs, corpus_bytes,
             anchors, base) = struct.unpack("<4sIIIQQQQ", header)
            if version != 1 or base != 0:
                raise ValueError("unsupported XSEP header")
            deltas = array.array("I")
            deltas.frombytes(f.read(4 * docs))
        if sys.byteorder != "little":
            deltas.byteswap()
        starts = [0]
        start = 0
        terminal_start = None
        # delta[0] is the first document's absolute start (required 0);
        # delta[i] for i >= 1 advances from document i-1 to document i.
        for i in range(1, docs):
            delta = int(deltas[i])
            if delta == 0:
                raise ValueError(f"zero-length document at {i}")
            start += delta
            if start >= self.text_len:
                terminal_start = start
                break
            starts.append(start)
        self.starts = starts
        self.ends = []
        end_text = 0
        for i, start in enumerate(starts):
            if i + 1 < len(starts):
                nxt = starts[i + 1]
                # XSEP advances to the next text record, including this
                # record's single framing 0x1E byte when present.
                end = nxt - 1 if self.text_len >= nxt else self.text_len
                if end < start:
                    raise ValueError(f"bad document range {i}")
                self.ends.append(end)
                end_text = end
            else:
                # If the next document starts exactly at the head cut, this
                # document's framing byte is the final byte before the cut.
                # If it starts beyond, the head cut splits this document.
                if terminal_start == self.text_len:
                    self.ends.append(self.text_len - 1)
                else:
                    self.ends.append(self.text_len)
        if len(starts) == 0:
            raise ValueError("no documents in text")
        self.docs = len(starts)
        self.stride = stride
        self.corpus_bytes = corpus_bytes

    def start(self, docid: int) -> int:
        return self.starts[docid]

    def end(self, docid: int) -> int:
        return self.ends[docid]

    def length(self, docid: int) -> int:
        return self.ends[docid] - self.starts[docid]

    def doc_of(self, pos: int) -> int:
        import bisect
        pos = int(pos)
        i = bisect.bisect_right(self.starts, pos) - 1
        if i < 0 or i >= self.docs or not (self.starts[i] <= pos < self.ends[i]):
            raise ValueError(f"position outside mapped text: {pos}")
        return i
