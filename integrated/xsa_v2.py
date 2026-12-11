"""mem serve protocol v2 client: positions with docids, exclusions, rungs.

Wire (SERVING.md, xsa git 4527fc10+):

    full window: u32 best_len, u32 query_start, u64 occurrences
      if --positions: position_block
      if --rungs:     u32 nrungs, then nrungs entries

    rung entry: u32 effective_depth, u32 query_start, u32 best_len,
                u64 l, u64 r, u64 occurrences,
                position_block (or just u32 0 when --positions is off)

    position_block v1: u32 n, n x u64 offsets
    position_block v2: u32 n, u32 positions_filtered, n x u64 offsets,
                       then n x u64 docids only with --with-docs

Layout is fixed by the startup flags; there is no inline version tag. Parsing
validates that the payload is consumed exactly, so a shape change fails loudly
instead of silently misreading positions.
"""
from __future__ import annotations

import os
import select
import struct
import subprocess
import tempfile
import time

from .xsa_client import _argv


class FrameError(RuntimeError):
    pass


def _u32(payload: bytes, off: int) -> tuple[int, int]:
    if off + 4 > len(payload):
        raise FrameError(f"truncated u32 at {off} (len {len(payload)})")
    return struct.unpack_from("<I", payload, off)[0], off + 4


def _u64s(payload: bytes, off: int, n: int) -> tuple[tuple[int, ...], int]:
    end = off + 8 * n
    if end > len(payload):
        raise FrameError(f"truncated u64 x{n} at {off} (len {len(payload)})")
    return struct.unpack_from(f"<{n}Q", payload, off) if n else (), end


def read_position_block(payload: bytes, off: int, *, v2: bool,
                        with_docs: bool):
    n, off = _u32(payload, off)
    filtered = 0
    if v2:
        filtered, off = _u32(payload, off)
    positions, off = _u64s(payload, off, n)
    docids: tuple[int, ...] = ()
    if with_docs:
        docids, off = _u64s(payload, off, n)
    return {"n": n, "positions_filtered": filtered, "positions": positions,
            "docids": docids}, off


def parse_payload(payload: bytes, *, v2: bool, with_docs: bool,
                  rungs: bool) -> dict:
    if len(payload) < 16:
        raise FrameError(f"short payload: {len(payload)}")
    best_len, qoff, occurrences = struct.unpack_from("<IIQ", payload, 0)
    off = 16
    block, off = read_position_block(payload, off, v2=v2, with_docs=with_docs)
    out = {"best_len": best_len, "query_start": qoff,
           "occurrences": occurrences, "positions": block["positions"],
           "docids": block["docids"],
           "positions_filtered": block["positions_filtered"], "rungs": []}
    if rungs:
        n, off = _u32(payload, off)
        for _ in range(n):
            if off + 12 > len(payload):
                raise FrameError("truncated rung header")
            depth, rqoff, rbest = struct.unpack_from("<III", payload, off)
            off += 12
            l, r, occ = struct.unpack_from("<QQQ", payload, off)
            off += 24
            inner, off = read_position_block(payload, off, v2=v2,
                                             with_docs=with_docs)
            out["rungs"].append({
                "depth": depth, "query_start": rqoff, "best_len": rbest,
                "l": l, "r": r, "occurrences": occ,
                "positions": inner["positions"],
                "docids": inner["docids"],
                "positions_filtered": inner["positions_filtered"],
            })
    if off != len(payload):
        raise FrameError(f"payload not fully consumed: {off} vs {len(payload)}")
    return out


class MemServeV2:
    """Persistent session: one context in, one v2 frame out."""

    def __init__(self, xsa: str, container: str, *, jobs: int = 4,
                 min_len: int = 3, k: int = 8, rungs=(),
                 exclude_docs=(), exclude_radius=(), lf_budget: int | None = None,
                 with_docs: bool = True, timeout: float = 300.0):
        self.with_docs = with_docs
        self.rungs = tuple(rungs)
        self.timeout = timeout
        args = [xsa, "mem", container, "--serve", "-j", str(jobs),
                "--min-len", str(min_len), "--positions", "--positions-v2",
                "-k", str(k)]
        if with_docs:
            args.append("--with-docs")
        for d in exclude_docs:
            args += ["--exclude-doc", str(d)]
        for r in exclude_radius:
            args += ["--exclude-radius-pos", str(r)]
        if lf_budget is not None:
            args += ["--positions-lf-budget", str(lf_budget)]
        if self.rungs:
            args += ["--rungs", ",".join(str(x) for x in self.rungs)]
        self._err = tempfile.TemporaryFile(prefix="xsa-mem-v2-", suffix=".log")
        self.proc = subprocess.Popen(_argv(args), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._err,
                                     bufsize=0)
        self.buf = b""

    def query(self, context: bytes) -> dict:
        self.proc.stdin.write(struct.pack("<I", len(context)) + context)
        self.proc.stdin.flush()
        payload = self._frame()
        return parse_payload(payload, v2=True, with_docs=self.with_docs,
                             rungs=bool(self.rungs))

    def _frame(self) -> bytes:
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
                raise TimeoutError("mem --serve-v2 read timeout")
            r, _, _ = select.select([fd], [], [], min(0.5, remaining))
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                self._err.seek(0)
                raise FrameError(f"serve closed: {self._err.read()[-400:]!r}")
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
