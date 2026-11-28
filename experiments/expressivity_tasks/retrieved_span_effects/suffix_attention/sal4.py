"""SAL-4: retrieved-span content through the qualified transport.

The copy channel head-to-head where the count law was null: per role
document, adaptive exact-match anchors are served by the pinned binary's
seeds mode, self-excluded, and bound as per-sub-window retrieval slots
prefixed to the host's input (PROTOCOL-SAL4.md).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..window import ROOT, need
from . import data as sal_data
from . import gate as sal_gate
from . import model as sal_model
from . import run as sal_run
from . import settings as sal_settings
from . import sal3

B4 = ROOT / "output/retrieved-span-effects/sal-4"
DATA4 = B4 / "data"
JOB4 = B4 / "device"
B4.mkdir(mode=0o700, parents=True, exist_ok=True)
JOB4.mkdir(mode=0o700, parents=True, exist_ok=True)

N4 = {"fit": 512, "probe": 128}
ARMS4 = ("local", "content")
CAP4 = 6000
SLOT = 512  # retrieval slot bytes per 64-target sub-window
K_CONT = 32  # continuation bytes per anchor
SEEDS_ARGS = ["-j", "96", "--max-seeds", "16"]
SAL3_RESULT = sal3.B3 / "transport-qualification.json"
XSA = sal3.XSA
CONTAINER = sal3.CONTAINER
CORPUS = sal3.CORPUS
CORPUS100_SHA = sal3.CORPUS100_SHA


def sha(p):
    return sal_settings.sha(p)


def rebind():
    sal_settings.BASE = B4
    sal_settings.DATA = DATA4
    sal_settings.JOB = JOB4
    for mod in (sal_data, sal_run, sal_gate):
        mod.DATA = DATA4
        mod.JOB = JOB4
    sal_data.N = N4
    sal_gate.N = N4
    sal_gate.BASE = B4
    sal_gate.CAMPAIGN_CAP = CAP4
    sal_gate.ARMS = ARMS4
    sal_gate.READY_KEYS = ("rows", "fit", "container")
    sal_gate.qualified = qualified
    sal_gate.CAMPAIGN_END = int(__import__("time").time()) + 99 * 365 * 86400
    sal_data.qualified = qualified
    sal_run.N = N4
    sal_run.PROBE_ENTRY = __package__ + ".sal4"
    sal_run.BIND_ENTRY = (__package__ + ".sal4", "bind-probe")
    sal_run.CONTRASTS = (("content", "local"),)
    sal_model.ARMS = ARMS4
    sal_model.SAL4_SLOT = SLOT
    return sal_data, sal_run, sal_gate


def qualified():
    ref = (B4 / "qualified-ref").read_text().strip()
    q = sal3.get(sal3.HERE / "receipts/sal4-qualification.json")
    need(
        q["cpu_tests"] > 0
        and q["natural_memberships"] == q["natural_documents"] == 0
        and subprocess.check_output(
            ["git", "rev-parse", ref + "^"], cwd=ROOT, text=True
        ).strip()
        == q["registered"],
        "no clean public pre-access qualification",
    )
    return ref


def verify_tools():
    return sal3.verify_tools()


def doc_starts():
    return sal3.doc_starts()


def reserve():
    """In-container roles under the SAL-4 protocol, excluding SAL-3's."""
    rebind()
    ref = qualified()
    sal_settings.cpu()
    if DATA4.exists():
        extra = sorted(
            x.name
            for x in DATA4.iterdir()
            if x.name not in ("container-registry.jsonl", "container-registry.json")
        )
        need(not extra, f"data directory not empty from an earlier run: {extra}")
    else:
        DATA4.mkdir(mode=0o700)
    # the ledger exclusion base: SAL-3's sealed roles + the registry dedup
    sal3_rows = sal3.get(sal3.DATA3 / "rows.json")
    need(
        sal3_rows["roles_amendment"] == "in-container-exclude-source"
        and len(sal3_rows["roles"]["fit"]) + len(sal3_rows["roles"]["probe"]) == 640,
        "unbound SAL-3 roles",
    )
    reg = DATA4 / "container-registry.jsonl"
    if not reg.is_file():
        reg.write_text((sal3.DATA3 / "container-registry.jsonl").read_text())
        (DATA4 / "container-registry.json").write_text(
            (sal3.DATA3 / "container-registry.json").read_text()
        )
    r3 = sal3.get(sal3.DATA3 / "container-registry.json")
    need(
        sal3.sha(reg) == r3["registry_file_sha256"],
        "registry copy mismatch",
    )
    ex4 = {
        row["sha256"] for role in ("fit", "probe") for row in sal3_rows["roles"][role]
    }
    from ...x49_live_trace_memory import panels

    by_hash = {}
    for ln in reg.read_text().splitlines():
        d = json.loads(ln)
        by_hash.setdefault(d["sha256"], d)
    eligible = []
    for hh, d in by_hash.items():
        if (
            d["length"] > 4096
            and hh not in ex4
            and {0: "calibration", 1: "final_test"}.get(int(hh, 16) % 100, "train")
            == "train"
        ):
            eligible.append(
                (panels.digest(("sal4-in-container-v1:" + hh).encode("ascii")), d)
            )
    eligible.sort(key=lambda x: x[0])
    rows = [
        dict(r, start=0, split="train") for _, r in eligible[: N4["fit"] + N4["probe"]]
    ]
    need(len(rows) == N4["fit"] + N4["probe"], "in-container supply exhausted")
    for row in rows:
        need(row["offset"] + row["length"] <= 100_000_000_000, "outside the container")
    sal3.put(
        DATA4 / "rows.json",
        dict(
            qualified=ref,
            source=sal3_rows["source"],
            sal3=sha(sal3.DATA3 / "rows.json"),
            excluded=len(ex4),
            excluded_sha=panels.fingerprint(sorted(ex4)),
            supply=len(eligible) - len(rows),
            roles_amendment="in-container-exclude-source",
            roles=dict(
                fit=rows[: N4["fit"]],
                probe=rows[N4["fit"] :],
            ),
        ),
    )
    sal3.put(
        DATA4 / "reservation.json",
        dict(rows_sha=sha(DATA4 / "rows.json"), qualified=ref, sizes=N4),
    )
    sal3.put(
        DATA4 / "container.json",
        dict(
            container_sha256=sal3.CONTAINER_SHA,
            binary=str(XSA),
            rows=99_983_880_233,
            roles_amendment="in-container-exclude-source",
            bound=False,
        ),
    )
    print(
        f"SAL-4 roles reserved: fit {N4['fit']} + probe {N4['probe']}; "
        f"supply remaining: {len(eligible) - len(rows)}",
        flush=True,
    )


def extract(role):
    """Extract role bytes; the same convention as SAL-3."""
    sal_data.extract(role)


def _windows_file(role, path):
    """One whole-row window per role document (the seeds geometry)."""
    r = sal3.get(DATA4 / "rows.json")
    need(len(r["roles"][role]) == N4[role], "role rows")
    import bisect

    _, starts = doc_starts()
    with open(path, "w") as f:
        for row in r["roles"][role]:
            off, n = row["offset"], row["length"]
            i = bisect.bisect_left(starts, off)
            need(
                i < len(starts)
                and int(starts[i]) == off
                and off + n <= 100_000_000_000
                and row["start"] + 1 + 4096 <= n,
                f"role document {off} not a container document",
            )
            f.write(
                json.dumps(dict(doc=int(i), base=off, start=row["start"] + 1, len=4096))
                + "\n"
            )
    return sha(path)


def anchor_pass(role, windows, out_tsv, out_bin):
    """Serve the anchor table for the role windows; self-exclude + receipt."""
    need(not Path(out_tsv).exists(), "anchor table already exists")
    with open(out_tsv, "wb") as f:
        p = subprocess.run(
            [
                str(XSA),
                "seeds",
                str(CONTAINER),
                "--windows",
                str(windows),
                "--corpus",
                str(CORPUS),
                *SEEDS_ARGS,
            ],
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.PIPE,
            text=True,
        )
    need(p.returncode == 0, f"seeds failed: {p.stderr[-500:]}")
    stats = [ln for ln in p.stderr.splitlines() if ln.startswith("SEEDS_SERVE_STATS")]
    need(len(stats) == 1, "missing seeds stats")
    fields = dict(kv.split("=", 1) for kv in stats[0].split()[1:] if "=" in kv)
    _, starts = doc_starts()
    win_doc = {}
    with open(windows) as f:
        for i, ln in enumerate(f):
            w = json.loads(ln)
            win_doc[i] = int(w["doc"])
    kept, dropped = [], 0
    with open(out_tsv) as f:
        for ln in f:
            if ln.startswith("#") or ln.startswith("window_id"):
                continue
            v = ln.rstrip("\n").split("\t")
            if len(v) != 6:
                continue
            wid, qo, cdoc, coff, mlen, mult = map(int, v)
            if cdoc == win_doc[wid]:
                dropped += 1
                continue
            kept.append((wid, qo, cdoc, coff, mlen, mult))
    rows = np.asarray(kept, np.int64)
    np.save(out_bin, rows)
    sal3.put(
        Path(str(out_bin) + ".json"),
        dict(
            anchors=len(kept),
            self_excluded=dropped,
            seeds_stats=fields,
            windows_sha=sha(windows),
            anchors_sha=sha(out_bin),
            binary_sha256=sal3.XSA_SHA_FULL,
        ),
    )
    return dict(anchors=len(kept), dropped=dropped, fields=fields)


def _continuations(rows, K=K_CONT):
    """Gather the K-byte continuations at each anchor, boundary-truncated."""
    _, starts = doc_starts()
    starts = np.asarray(starts, np.int64)
    with open(CORPUS, "rb", buffering=0) as f:
        out = np.zeros((len(rows), K), np.uint8)
        lens = np.zeros(len(rows), np.int64)
        for j, (wid, qo, cdoc, coff, mlen, mult) in enumerate(rows):
            i = int(np.searchsorted(starts, coff))
            doc_end = int(starts[i + 1])
            n = min(K, doc_end - (coff + mlen))
            if n > 0:
                buf = os.pread(f.fileno(), n, coff + mlen)
                out[j, : len(buf)] = np.frombuffer(buf, np.uint8)
                lens[j] = len(buf)
    return out, lens


def pack_slots(role):
    """Per-sub-window retrieval slots from the self-excluded anchors."""
    rows = np.load(DATA4 / f"anchors-{role}.npy", allow_pickle=False)
    conts, lens = _continuations(rows)
    NW = N4[role] * 64  # sub-windows: 64 per document
    slots = np.zeros((NW, SLOT), np.uint8)
    slot_len = np.zeros(NW, np.int64)
    per_sw = {}
    for j, (wid, qo, cdoc, coff, mlen, mult) in enumerate(rows.tolist()):
        # qo is the 0-based frame position where the seed starts; the seed
        # spans target bytes qo..qo+mlen-1 (they are never placed in the
        # slot); the continuation is relevant from qo+mlen on
        if wid >= N4[role] or qo < 0:
            continue
        sw = wid * 64 + min((qo + mlen) // 64, 63)
        per_sw.setdefault(sw, []).append(j)
    for sw, js in per_sw.items():
        # deterministic order: (query_offset, corpus_offset); packed
        # back-to-front so the nearest content sits adjacent to the targets
        for j in sorted(js, key=lambda j: (rows[j][1], rows[j][3])):
            L = int(lens[j])
            if L > int(slot_len[sw]) + L - SLOT:
                L = SLOT - int(slot_len[sw])
            if L <= 0:
                break
            pos = SLOT - int(slot_len[sw]) - L
            slots[sw, pos : pos + L] = conts[j, :L]
            slot_len[sw] += L
    return slots, slot_len


def bind_all(pack, role, shuffle):
    """The SAL-4 batch binding: the 576-layout (slot + targets), no m/h."""
    import time as _t
    import torch

    t0 = _t.perf_counter()
    x = np.load(DATA4 / (role + ".npy"), allow_pickle=False)
    slots, slot_len = pack_slots(role)
    NW = N4[role] * 64
    ids = np.zeros((NW, SLOT + 64), np.int64)
    targets = np.zeros((NW, 64), np.int64)
    target_index = np.zeros((NW, 64), np.int64)
    for d in range(N4[role]):
        for q in range(64):
            j = d * 64 + q
            ids[j, :SLOT] = slots[j]
            ids[j, SLOT:] = x[d, 1 + q * 64 : 1 + q * 64 + 64]
            targets[j] = x[d, 1 + q * 64 : 1 + q * 64 + 64]
            target_index[j] = np.arange(SLOT, SLOT + 64)
    # the local-pair advice geometry, re-indexed into the 576 layout
    lr = np.asarray(pack.local_rows, np.int64)
    po = np.asarray(pack.pair_owner, np.int64)
    pr = np.asarray(pack.pair_row, np.int64)
    batches = []
    B = 16
    for b in range(NW // B):
        sl = slice(b * B, (b + 1) * B)
        bi_ids = ids[sl].reshape(-1)
        bi_t = targets[sl].reshape(-1)
        bi_ti = target_index[sl] + (np.arange(B)[:, None] * (SLOT + 64)).repeat(64)
        bi_lr = lr + (np.arange(B)[:, None] * (SLOT + 64)).repeat(64)
        batches.append(
            dict(
                ids=torch.as_tensor(bi_ids, dtype=torch.long),
                targets=torch.as_tensor(bi_t, dtype=torch.long),
                target_index=torch.as_tensor(bi_ti.reshape(-1), dtype=torch.long),
                spans=pack.spans,
                lengths=torch.tensor([SLOT + 64] * B),
                rows=pack.rows,
                local_rows=torch.as_tensor(bi_lr.reshape(-1), dtype=torch.long),
                local_succ=torch.as_tensor(
                    np.repeat(
                        np.asarray(
                            [
                                x[d, 1 + q * 64 + i]
                                for d in range(N4[role])
                                for q in range(64)
                                for i in range(63)
                            ],
                            np.int64,
                        ).reshape(NW, 63)[sl],
                        1,
                    ),
                    dtype=torch.long,
                ),
                pair_owner=torch.as_tensor(
                    (po.reshape(B, -1) + (np.arange(B)[:, None] * (SLOT + 64))).reshape(
                        -1
                    ),
                    dtype=torch.long,
                ),
                pair_row=torch.as_tensor(pr, dtype=torch.long),
                slot_len=torch.as_tensor(slot_len[sl], dtype=torch.long),
            )
        )
    return (
        x,
        batches,
        dict(
            preparation_s=_t.perf_counter() - t0,
            batches=len(batches),
            real_targets=sum(len(b["targets"]) for b in batches),
            bound_from_index=True,
        ),
    )


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else None
    which = sys.argv[1] if len(sys.argv) > 1 else None
    if which == "reserve":
        reserve()
    elif which == "verify-tools":
        print(verify_tools())
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    main()
