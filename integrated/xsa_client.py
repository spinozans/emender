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
    truncated: bool = False


def _argv(parts) -> list[bytes]:
    out = []
    for p in parts:
        out.append(p if isinstance(p, bytes) else str(p).encode())
    return out


class OneShotPositions:
    def __init__(self, xsa: str, container: str, k: int = 8, timeout: float = 120.0,
                 min_len: int | None = None):
        self.xsa = xsa
        self.container = container
        self.k = k
        self.timeout = timeout
        self.min_len = min_len
        self.calls = 0
        self.seconds = 0.0

    def query(self, query: bytes, k: int | None = None) -> Match:
        if b"\0" in query:
            raise QueryRejected("NUL byte cannot travel in argv; use file/contexts mode")
        # The CLI parses a leading '-' as an option. Dropping leading hyphens
        # leaves a true suffix of the query (same end boundary), so positions
        # remain valid; this is why query_len may be shorter than requested.
        while query.startswith(b"-"):
            query = query[1:]
        if not query:
            return Match(query_len=0, mem_len=0, qoff=0, occurrences=0,
                         positions=(), truncated=False)
        import time
        cmd = _argv([self.xsa, "mem", self.container, query, "-k", k or self.k, "--jsonl"])
        if self.min_len is not None:
            cmd += _argv(["--min-len", self.min_len])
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
            # No MEM at all: xsa writes no JSON row, reports mems=0 on stderr.
            if b"mems=0" in r.stderr:
                return Match(query_len=len(query), mem_len=0, qoff=0,
                             occurrences=0, positions=(), truncated=False)
            raise RuntimeError(
                f"no positions JSON in xsa output: {r.stdout[-200:]!r} {r.stderr[-200:]!r}")
        qoff = int(row.get("query_start", 0))
        return Match(
            query_len=len(query),
            mem_len=len(query) - qoff,
            qoff=qoff,
            occurrences=int(row["occurrences"]),
            positions=tuple(int(p) for p in row.get("positions", ())),
            truncated=bool(row.get("truncated", False)),
        )


class BatchedQuery:
    """Multi-pattern position preload in one process (fixture construction).

    ``xsa query <container> <p1> <p2> ... --limit K --output jsonl`` returns
    one ``{"pattern_id", "count", "offsets"}`` row per pattern after one
    container load. Not a serving path — one process per batch.
    """

    def __init__(self, xsa: str, container: str, limit: int = 64,
                 chunk: int = 2000, timeout: float = 900.0):
        self.xsa = xsa
        self.container = container
        self.limit = limit
        self.chunk = chunk
        self.timeout = timeout
        self.calls = 0
        self.seconds = 0.0

    def query(self, patterns) -> list[dict]:
        import time
        patterns = list(patterns)
        out: list[dict] = [{"count": 0, "offsets": ()} for _ in patterns]
        for base in range(0, len(patterns), self.chunk):
            chunk = patterns[base:base + self.chunk]
            for i, p in enumerate(chunk):
                if b"\0" in p:
                    raise QueryRejected(f"NUL in pattern {base + i}")
                if p.startswith(b"-"):
                    raise QueryRejected(f"leading '-' in pattern {base + i}")
            cmd = _argv([self.xsa, "query", self.container] + chunk +
                        ["--limit", self.limit, "--output", "jsonl"])
            t0 = time.monotonic()
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=self.timeout)
            self.calls += 1
            self.seconds += time.monotonic() - t0
            if r.returncode != 0:
                raise RuntimeError(f"xsa query failed: {r.stderr[-300:]!r}")
            seen = set()
            for line in r.stdout.splitlines():
                if not line.startswith(b'{"pattern_id"'):
                    continue
                row = json.loads(line)
                j = base + int(row["pattern_id"])
                out[j] = {"count": int(row["count"]),
                          "offsets": tuple(int(p) for p in row.get("offsets", ()))}
                seen.add(j)
            if len(seen) != len(chunk):
                missing = sorted(set(range(base, base + len(chunk))) - seen)
                raise RuntimeError(f"xsa query missing pattern rows: {missing[:5]}")
        return out


class LongestMatchServe:
    """Persistent serve client. One frame in, one longest-match answer out.

    Payload (after outer u32 length) is ``<u32 best_len><u32 query_start>
    <u64 occurrences>`` (16 bytes). With the upcoming ``--positions`` mode,
    ``<u32 n><n x u64 positions>`` follows the 16-byte header.
    """

    def __init__(self, xsa: str, container: str, jobs: int = 4, min_len: int = 3,
                 timeout: float = 300.0, positions: bool = False, k: int = 8,
                 positions_lf_budget: int | None = None):
        self.timeout = timeout
        self.want_positions = positions
        self.k = k
        self._err = tempfile.TemporaryFile(prefix="xsa-mem-serve-", suffix=".log")
        args = [xsa, "mem", container, "--serve", "-j", jobs,
                "--min-len", min_len]
        if positions:
            args += ["--positions", "-k", k]
            if positions_lf_budget is not None:
                args += ["--positions-lf-budget", positions_lf_budget]
        self.proc = subprocess.Popen(
            _argv(args),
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
        return self.parse_payload(len(query), payload, self.want_positions, self.k)

    @staticmethod
    def parse_payload(query_len: int, payload: bytes, want_positions: bool,
                      k: int = 8) -> Match:
        if len(payload) < 16:
            raise RuntimeError(f"short mem --serve payload: {len(payload)}")
        mem_len, qoff, cnt = struct.unpack_from("<IIQ", payload, 0)
        positions: tuple[int, ...] = ()
        if want_positions:
            if len(payload) < 20:
                raise RuntimeError("positions frame missing count")
            n = struct.unpack_from("<I", payload, 16)[0]
            if len(payload) < 20 + 8 * n:
                raise RuntimeError("positions frame truncated")
            positions = struct.unpack_from(f"<{n}Q", payload, 20) if n else ()
        truncated = bool(want_positions and len(positions) < min(k, cnt))
        return Match(query_len=query_len, mem_len=mem_len, qoff=qoff,
                     occurrences=cnt, positions=tuple(positions),
                     truncated=truncated)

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
