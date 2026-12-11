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
