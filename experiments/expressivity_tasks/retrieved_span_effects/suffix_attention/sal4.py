"""SAL-4: retrieved-span content through the qualified transport.

The copy channel head-to-head where the count law was null: per role
document, adaptive exact-match anchors are served by the pinned binary's
seeds mode, self-excluded, and bound as per-sub-window retrieval slots
prefixed to the host's input (PROTOCOL-SAL4.md).

RATE WARNING: use the framed serve form (--serve -j N) for any bulk
retrieval — thousands of windows/s. The --windows file form is a cold
walk at ~15 positions/s; see the protocol's serving-rate note.
"""

import hashlib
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
    sal_run.bind_all = bind_all
    sal_run.DICT_BYTES = sal3.dict_bytes()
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
        # spans target bytes qo..qo+mlen-1 (never placed in the slot); the
        # continuation is relevant from qo+mlen on
        if wid >= N4[role] or qo < 0:
            continue
        sw = wid * 64 + min((qo + mlen) // 64, 63)
        per_sw.setdefault(sw, []).append(j)
    for sw, js in per_sw.items():
        # deterministic order (query_offset, corpus_offset), packed
        # back-to-front so the nearest content sits adjacent to the targets
        for j in sorted(js, key=lambda q: (rows[q][1], rows[q][3])):
            room = SLOT - int(slot_len[sw])
            L = min(int(lens[j]), room)
            if L <= 0:
                break
            pos = SLOT - int(slot_len[sw]) - L
            slots[sw, pos : pos + L] = conts[j, :L]
            slot_len[sw] += L
    return slots, slot_len


def _slot_arrays(role, slots, pack):
    """The 576-layout batch arrays: slot bytes + target bytes, remapped."""
    x = np.load(DATA4 / (role + ".npy"), allow_pickle=False)
    need(
        x.dtype == np.uint8 and x.shape[0] == N4[role] and x.shape[1] == 4097,
        "role bytes",
    )
    NW = N4[role] * 64
    W = SLOT + 64
    ids = np.zeros((NW, W), np.int64)
    targets = np.zeros((NW, 64), np.int64)
    for d in range(N4[role]):
        for q in range(64):
            j = d * 64 + q
            ids[j, :SLOT] = slots[j]
            # the one-byte shift (SAL-3's convention): the input at position
            # p is the byte BEFORE target p — never the target itself
            ids[j, SLOT:] = x[d, q * 64 : q * 64 + 64]
            targets[j] = x[d, 1 + q * 64 : 1 + q * 64 + 64]
    # the pack's target-geometry pair arrays, remapped: position p in the
    # 64-layout window j -> 512 + j*512 + p in the 576 layout
    lr = np.asarray(pack.local_rows, np.int64)
    po = np.asarray(pack.pair_owner, np.int64)
    pr = np.asarray(pack.pair_row, np.int64)
    shift = 512 * (1 + lr // 64)
    lr5 = lr + shift
    po5 = po + 512 * (1 + po // 64)
    return ids, targets, lr5, po5, pr


def bind_role(role, jobs=96):
    """The off-card binding: seeds serve, self-exclusion, slots, npz seal."""
    rebind()
    qualified()
    sal_settings.cpu()
    verify_tools()
    if role == "probe":
        need(
            (DATA4 / "probe-opened").exists()
            and sal3.get(JOB4 / "freeze-ack.json")["frozen_sha"]
            == sha(JOB4 / "frozen.json"),
            "probe binding before witnessed freeze",
        )
    from .model import SalLM, SalPack

    c = sal3.get(DATA4 / "container.json")
    pack = SalPack(None, SalLM(0, time=64), batch=16, bank=False, rows=int(c["rows"]))
    work = DATA4 / f"passes-{role}"
    work.mkdir(mode=0o700, exist_ok=True)
    w = work / "windows.jsonl"
    if not w.is_file():
        _windows_file(role, w)
    atsv = work / "anchors.tsv"
    abin = DATA4 / f"anchors-{role}.npy"
    if not abin.is_file():
        anchor_pass(role, w, atsv, abin)
    else:
        r = sal3.get(Path(str(abin) + ".json"))
        need(r["anchors_sha"] == sha(abin), "sealed anchor receipt mismatch")
    slots, slot_len = pack_slots(role)
    ids, targets, lr5, po5, pr = _slot_arrays(role, slots, pack)
    NW = N4[role] * 64
    B = 16
    W = SLOT + 64
    zs = {}
    for b in range(NW // B):
        sl = slice(b * B, (b + 1) * B)
        bi = ids[sl]
        zs[f"b{b}_ids"] = bi
        zs[f"b{b}_targets"] = targets[sl]
        ti = np.arange(SLOT, W)[None, :] + (np.arange(B)[:, None] * W)
        zs[f"b{b}_target_index"] = ti
        zs[f"b{b}_local_succ"] = bi[:, SLOT + 1 :]
        zs[f"b{b}_slot_len"] = slot_len[sl]
    zs["local_rows"] = lr5
    zs["pair_owner"] = po5
    zs["pair_row"] = pr
    zpath = DATA4 / f"bound-{role}.npz"
    need(not zpath.exists(), "bound batches already exist")
    np.savez(zpath, **zs)
    rec = sal3.get(Path(str(abin) + ".json"))
    sal3.put(
        DATA4 / f"bound-{role}.json",
        dict(
            batches=NW // B,
            batches_sha=sha(zpath),
            rows_sha=sha(DATA4 / "rows.json"),
            targets=N4[role] * 4096,
            anchors=rec["anchors"],
            self_excluded=rec["self_excluded"],
            slot_bytes=int(slot_len.sum()),
            binary_sha256=sal3.XSA_SHA_FULL,
        ),
    )
    print(
        f"{role} bound: {NW // B} batches, {int(slot_len.sum())} slot bytes sealed",
        flush=True,
    )


def bind_all(pack, role, shuffle):
    """The stage-side loader: the sealed 576-layout batches under receipts."""
    import time as _t
    import torch

    t0 = _t.perf_counter()
    r = sal3.get(DATA4 / f"bound-{role}.json")
    z = np.load(DATA4 / f"bound-{role}.npz", allow_pickle=False)
    need(sha(DATA4 / f"bound-{role}.npz") == r["batches_sha"], "unbound batches")
    need(r["rows_sha"] == sha(DATA4 / "rows.json"), "role cache changed")
    n = r["batches"]
    B = 16
    batches = []
    for i in range(n):
        ids = torch.as_tensor(z[f"b{i}_ids"], dtype=torch.long)
        batches.append(
            dict(
                ids=ids.reshape(-1),
                targets=torch.as_tensor(z[f"b{i}_targets"], dtype=torch.long).reshape(
                    -1
                ),
                target_index=torch.as_tensor(
                    z[f"b{i}_target_index"], dtype=torch.long
                ).reshape(-1),
                spans=pack.spans,
                lengths=torch.tensor([SLOT + 64] * B),
                rows=pack.rows,
                local_rows=torch.as_tensor(z["local_rows"], dtype=torch.long),
                local_succ=torch.as_tensor(
                    z[f"b{i}_local_succ"], dtype=torch.long
                ).reshape(-1),
                pair_owner=torch.as_tensor(z["pair_owner"], dtype=torch.long),
                pair_row=torch.as_tensor(z["pair_row"], dtype=torch.long),
                slot_len=torch.as_tensor(z[f"b{i}_slot_len"], dtype=torch.long),
            )
        )
    x = np.load(DATA4 / (role + ".npy"), allow_pickle=False)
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


def prepare():
    """Reserve, extract the fit role, bind the fit slots, seal ready."""
    rebind()
    qualified()
    sal_settings.cpu()
    if not (DATA4 / "rows.json").is_file():
        reserve()
    else:
        need(
            sha(DATA4 / "rows.json")
            == sal3.get(DATA4 / "reservation.json")["rows_sha"],
            "sealed roles mismatch",
        )
    if not (DATA4 / "fit.npy").is_file():
        extract("fit")
    else:
        m = sal3.get(DATA4 / "fit.json")
        need(
            m["rows_sha"] == sha(DATA4 / "rows.json")
            and m["array_sha"] == sha(DATA4 / "fit.npy"),
            "sealed fit bytes mismatch",
        )
    if not (DATA4 / "bound-fit.npz").is_file():
        bind_role("fit")
    else:
        r = sal3.get(DATA4 / "bound-fit.json")
        need(
            r["batches_sha"] == sha(DATA4 / "bound-fit.npz"),
            "sealed fit slots mismatch",
        )
    c = sal3.get(DATA4 / "container.json")
    c["bound"] = True
    sal3.put(DATA4 / "container.json", c)
    sal3.put(
        DATA4 / "ready.json",
        dict(
            rows=sha(DATA4 / "rows.json"),
            fit=sha(DATA4 / "fit.json"),
            container=sha(DATA4 / "container.json"),
        ),
    )
    print("SAL-4 FIT bound; PROBE locked.", flush=True)


def reprobe():
    """PROBE SUPERSESSION (registered in the protocol before opening).

    The consumed probe role was scored on an invalid binding (the unshifted
    copy task); its bytes stay receipted as consumed-invalid. This draws 128
    FRESH documents from the supply under a distinct salt and replaces only
    the probe role. The FIT role rows and bytes are untouched: fit.json and
    bound-fit.json keep their array_sha/batches_sha and take the amended
    rows.json sha, which is the only seal that changes.
    """
    rebind()
    qualified()
    sal_settings.cpu()
    r = sal3.get(DATA4 / "rows.json")
    need(r["roles_amendment"] == "in-container-exclude-source", "roles amendment")
    am = DATA4 / "probe-amendment.json"
    need(not am.exists(), "probe already superseded")
    consumed = sorted({row["sha256"] for row in r["roles"]["probe"]})
    sal3.put(
        am,
        dict(
            superseded_rows_sha=sal3.get(DATA4 / "reservation.json")["rows_sha"],
            reason=(
                "the probe role was consumed on an invalid binding: the "
                "576-layout fed each target byte as its own input (no shift), "
                "so the sealed 0.002 bpb losses measure a copy task"
            ),
            consumed=len(consumed),
            consumed_sha=hashlib.sha256(
                "\n".join(consumed).encode("ascii")
            ).hexdigest(),
            salt="sal4-probe2-in-container-v1:",
            qualified=sal3.get(DATA4 / "reservation.json")["qualified"],
        ),
    )
    sal3_rows = sal3.get(sal3.DATA3 / "rows.json")
    ex4 = {
        row["sha256"] for role in ("fit", "probe") for row in sal3_rows["roles"][role]
    }
    used = {row["sha256"] for row in r["roles"]["fit"]} | set(consumed)
    reg = DATA4 / "container-registry.jsonl"
    by_hash = {}
    for ln in reg.read_text().splitlines():
        d = json.loads(ln)
        by_hash.setdefault(d["sha256"], d)
    from ...x49_live_trace_memory import panels

    eligible = []
    for hh, d in by_hash.items():
        if (
            d["length"] > 4096
            and hh not in ex4
            and hh not in used
            and {0: "calibration", 1: "final_test"}.get(int(hh, 16) % 100, "train")
            == "train"
        ):
            eligible.append(
                (
                    panels.digest(
                        ("sal4-probe2-in-container-v1:" + hh).encode("ascii")
                    ),
                    d,
                )
            )
    eligible.sort(key=lambda x: x[0])
    fresh = [dict(d, start=0, split="train") for _, d in eligible[: N4["probe"]]]
    need(len(fresh) == N4["probe"], "in-container supply exhausted")
    for row in fresh:
        need(
            row["offset"] + row["length"] <= 100_000_000_000,
            "outside the container",
        )
    r["roles"]["probe"] = fresh
    r["probe_amendment"] = sha(am)
    r["probe_salt"] = "sal4-probe2-in-container-v1:"
    sal3.put(DATA4 / "rows.json", r)
    res = sal3.get(DATA4 / "reservation.json")
    res["rows_sha"] = sha(DATA4 / "rows.json")
    res["probe_amendment"] = sha(am)
    sal3.put(DATA4 / "reservation.json", res)
    for name in ("fit.json",):
        q = sal3.get(DATA4 / name)
        q["rows_sha"] = res["rows_sha"]
        q["rows_amendment"] = sha(am)
        sal3.put(DATA4 / name, q)
    for f in (
        "probe.npy",
        "probe.json",
        "anchors-probe.npy",
        "anchors-probe.npy.json",
        "bound-probe.npz",
        "bound-probe.json",
        "probe-opened",
    ):
        fp = DATA4 / f
        if fp.exists():
            fp.unlink()
    pp = DATA4 / "passes-probe"
    if pp.is_dir():
        for f in sorted(pp.iterdir()):
            f.unlink()
        pp.rmdir()
    print(
        f"PROBE SUPERSEDED: {len(fresh)} fresh docs; supply remaining "
        f"{len(eligible) - len(fresh)}",
        flush=True,
    )


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else None
    rebind()  # every action runs on the SAL-4 campaign paths
    if which == "reserve":
        reserve()
    elif which == "prepare":
        prepare()
    elif which == "bind-fit":
        bind_role("fit")
    elif which == "bind-probe":
        bind_role("probe")
    elif which == "probe":
        extract("probe")
    elif which == "reprobe":
        reprobe()
    elif which == "verify-tools":
        print(verify_tools())
    elif which in ("spawn", "prelease", "check", "watch", "monitor"):
        rebind()
        _gate_cli(sys.argv[1:])
    else:
        raise ValueError("unknown action")


def _gate_cli(argv):
    action, args = argv[0], argv[1:]
    os.umask(0o077)
    if action == "spawn":
        sal_gate.spawn(args[0], int(args[1]), args[2], args[3:] or None)
    elif action == "prelease":
        cap, deadline = sal_gate.prelease(args[0], args[1], args[2])
        print(cap, deadline)
    elif action == "check":
        print(sal_gate.admission(args[0], int(args[1])))
    elif action == "watch":
        try:
            sal_gate.observe()
        except BaseException as exc:
            stage = sal3.get(JOB4 / "admission.json")["stage"]
            (JOB4 / f"watch-failure-{stage}").write_text(repr(exc))
            raise
    elif action == "monitor":
        sal_gate.monitor(args[0])


if __name__ == "__main__":
    main()
