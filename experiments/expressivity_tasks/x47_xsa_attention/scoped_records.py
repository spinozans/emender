"""Revocable, synchronous positional/value capabilities subordinate to a whole-archive branch grant.

The owner must exit this scope before returning its branch grant. Reader metadata and a small
expired token may escape, not the callback environment, document starts or value encoder. This
is a trusted local lifetime discipline, not an ACL against code introspecting private objects.
"""

from dataclasses import replace
from functools import partial
import os
from pathlib import Path
from threading import get_ident

from ndm.memory_program.branch_domain import BranchGrant
from ndm.memory_program.runtime import Hit, Unavailable
from .memory_program_mounts import ArchiveRecords
from .pinned_branch import FilePins
from .workbench_native import EXE, EXE_SHA
from .workbench_run import sha


class ScopedRecords:
    def __init__(self, desc, file_receipt, *, scope, branches, encode=None, excluded_docs=()):
        if scope != "whole" or excluded_docs:
            raise PermissionError("only admitted whole-record scope")
        if not isinstance(branches, BranchGrant):
            raise ValueError("active branch grant required")
        self._owner = os.getpid(), get_ident()
        self._parent = branches
        self._record = self._pins = None
        self._ops = ()
        self._closed = False
        self.final = None
        branches._claim_companion(desc, self._revoke)  # one use; no file or process before admission
        try:
            self._pins = FilePins([EXE])
            if sha(Path(f"/proc/self/fd/{self._pins.fd(0)}")) != EXE_SHA:
                raise ValueError("wrong positional executable")
            self._record = ArchiveRecords(desc, file_receipt, scope=scope, branches=branches, encode=encode)
            self._ops = self._record.readers()
            self.pid = self._record.worker.proc.pid
            self.start_ns = self._record.worker.start_ns
            self._validate()
        except BaseException:
            self._revoke()
            raise

    @property
    def closed(self):
        return self._closed

    def _own(self):
        if self._owner != (os.getpid(), get_ident()):
            raise ValueError("foreign scoped-record owner")

    def _validate(self):
        # Only reached under the owner. Validate even empty, out-of-scope or EOF-only
        # key lists: they cannot be used to observe a retired capability.
        if self.closed:
            raise ValueError("retired record reader")
        rec = self._record
        self._parent.check_descriptor(rec.desc)
        rec.verify()
        self._pins.check()
        if rec.worker.proc.poll() is not None or not os.path.samestat(
            os.fstat(self._pins.fd(0)), os.stat(f"/proc/{self.pid}/exe")
        ):
            raise ValueError("dead or changed positional worker")

    def _check(self):
        self._own()
        if self.closed:
            raise ValueError("retired record reader")
        try:
            self._validate()
        except BaseException:
            self._revoke()
            raise

    def _dispatch(self, i, keys, cap):
        self._check()
        op = self._ops[i]
        if type(cap) is not int or cap < 0 or len(keys) > op.batch_limit:
            raise ValueError("invalid scoped-record batch")
        try:
            answer = op.read_many(keys, cap)
            if len(answer) != len(keys) or any(
                not isinstance(row, Unavailable)
                and (
                    not isinstance(row, (tuple, list))
                    or len(row) > cap
                    or any(not isinstance(h, Hit) for h in row)
                )
                for row in answer
            ):
                raise ValueError("incomplete scoped-record reply")
            self._validate()
            return answer
        except BaseException:
            self._revoke()
            raise

    def check(self):
        """Validate this same synchronous admission without issuing a native request."""
        self._check()

    def readers(self):
        self._check()
        # Do not close over `op` or `op.read_many`: the returned Readers must not
        # keep a raw callback if held past retirement.
        return tuple(replace(op, read_many=partial(self._dispatch, i)) for i, op in enumerate(self._ops))

    def _revoke(self):
        if self.closed:
            return
        self._closed = True
        parent, self._parent = self._parent, None
        parent._return_companion(self._revoke)
        self._ops = ()
        rec, self._record = self._record, None
        pins, self._pins = self._pins, None
        try:
            if rec is not None:
                try:
                    rec._retire_owned()
                finally:
                    self.final = dict(
                        pid=rec.worker.proc.pid,
                        rc=rec.worker.proc.poll(),
                        fd_closed=rec.f.closed,
                        start_ns=rec.worker.start_ns,
                        work=dict(rec.stats),
                    )
                if self.final["rc"] != 0 or not self.final["fd_closed"]:
                    raise ValueError("unclean positional retirement")
        finally:
            if pins is not None:
                pins.close()

    def close(self):
        self._own()
        if not self.closed:
            try:
                self._validate()
            finally:
                self._revoke()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, typ, exc, tb):
        self._own()
        if typ is None:
            self.close()
        else:
            self._revoke()
