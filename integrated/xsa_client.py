"""XSA retrieval clients for integrated consult.

Two paths, deliberately separable:

* ``OneShotPositions`` — ``xsa mem <container> <query> -k N --jsonl``.
  Measured 60 ms/query on the 7.3 GB 10 GB-slice container. v1 uses this at
  consult events only (never per token). This is the non-real-time path and
  its latency is reported, not hidden.
* ``LongestMatchServe`` — persistent ``xsa mem --serve``. Returns
  ``(mem_len, qoff, cnt)`` per frame at serve latency; no positions. Used for
  the answer-free gate and as the swap point when sxgc lands a
  serve-positions mode.

Positions are plain corpus byte offsets into the source text (64-bit).
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass


class QueryRejected(ValueError):
    pass


@dataclass(frozen=True)
class Match:
    query_len: int
    mem_len: int
    qoff: int
    occurrences: int
    positions: tuple[int, ...]


def _argv(parts) -> list[bytes]:
    out = []
    for p in parts:
        out.append(p if isinstance(p, bytes) else str(p).encode())
    return out


class OneShotPositions:
    def __init__(self, xsa: str, container: str, k: int = 8, timeout: float = 120.0):
        self.xsa = xsa
        self.container = container
        self.k = k
        self.timeout = timeout
        self.calls = 0
        self.seconds = 0.0

    def query(self, query: bytes, k: int | None = None) -> Match:
        if b"\0" in query:
            raise QueryRejected("NUL byte cannot travel in argv; use file/contexts mode")
        import time
        cmd = _argv([self.xsa, "mem", self.container, query, "-k", k or self.k, "--jsonl"])
        t0 = time.monotonic()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=self.timeout)
        self.calls += 1
        self.seconds += time.monotonic() - t0
        if r.returncode != 0:
            raise RuntimeError(
                f"xsa mem failed rc={r.returncode}: {r.stderr[-300:]!r}")
        row = None
        for line in r.stdout.splitlines():
            if line.startswith(b'{"occurrences"'):
                row = json.loads(line)
                break
        if row is None:
            raise RuntimeError(
                f"no positions JSON in xsa output: {r.stdout[-200:]!r} {r.stderr[-200:]!r}")
        qoff = int(row.get("query_start", 0))
        return Match(
            query_len=len(query),
            mem_len=len(query) - qoff,
            qoff=qoff,
            occurrences=int(row["occurrences"]),
            positions=tuple(int(p) for p in row.get("positions", ())),
        )


class LongestMatchServe:
    """Persistent serve client. One frame in, one longest-match answer out."""

    def __init__(self, xsa: str, container: str, jobs: int = 4, min_len: int = 3,
                 timeout: float = 300.0):
        self.timeout = timeout
        self._err = tempfile.TemporaryFile(prefix="xsa-mem-serve-", suffix=".log")
        self.proc = subprocess.Popen(
            _argv([xsa, "mem", container, "--serve", "-j", jobs,
                   "--min-len", min_len]),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
            bufsize=0)
        self.buf = b""

    def query(self, query: bytes) -> Match:
        if b"\0" in query:
            raise QueryRejected("NUL byte in serve frame is legal, but the matched "
                                "positions path cannot use it; reject for parity")
        self.proc.stdin.write(struct.pack("<I", len(query)) + query)
        self.proc.stdin.flush()
        payload = self._frame()
        mem_len, qoff, cnt = struct.unpack("<III", payload[:12])
        return Match(query_len=len(query), mem_len=mem_len, qoff=qoff,
                     occurrences=cnt, positions=())

    def _frame(self) -> bytes:
        import select
        import time
        deadline = time.monotonic() + self.timeout
        fd = self.proc.stdout.fileno()
        while True:
            while len(self.buf) >= 4:
                n = struct.unpack("<I", self.buf[:4])[0]
                if len(self.buf) >= 4 + n:
                    payload = self.buf[4:4 + n]
                    self.buf = self.buf[4 + n:]
                    return payload
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("xsa mem --serve read timeout")
            r, _, _ = select.select([fd], [], [], min(0.5, remaining))
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                self._err.seek(0)
                raise RuntimeError(
                    f"xsa mem --serve closed: {self._err.read()[-500:]!r}")
            self.buf += chunk

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
