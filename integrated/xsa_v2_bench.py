"""Measure the v2 serve frame against the hand-rolled client path.

Two questions for sxgc: how many index calls does the ladder cost now, and what
row budget does `bridge` need on our containers. Everything is measured on the
same queries, with nothing else reading the same storage.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from .blocks import SourceMap
from .xsa_client import OneShotPositions, _argv
from .xsa_v2 import MemServeV2


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, int(q * len(xs)) - 1)]


def bench_ladder(xsa, container, source, queries, depths):
    ladder = OneShotPositions(xsa, container, k=8)
    one_shot = []
    ladder_calls = []
    ladder_t = []
    for q in queries:
        t = time.monotonic()
        ladder.query(q)
        one_shot.append(time.monotonic() - t)
    for q in queries:
        before = ladder.calls
        t = time.monotonic()
        for d in depths:
            if len(q) >= d:
                ladder.query(q[-d:])
        ladder_t.append(time.monotonic() - t)
        ladder_calls.append(ladder.calls - before)
    serve = MemServeV2(xsa, container, jobs=4, k=8, rungs=depths,
                       with_docs=True)
    rung_t = []
    for q in queries:
        t = time.monotonic()
        frame = serve.query(q)
        rung_t.append(time.monotonic() - t)
    serve.close()
    return {
        "one_shot_ms_p50": statistics.median(one_shot[1:]) * 1e3,
        "client_ladder_calls": statistics.mean(ladder_calls),
        "client_ladder_ms_p50": statistics.median(ladder_t[1:]) * 1e3,
        "v2_rungs_ms_p50": statistics.median(rung_t[1:]) * 1e3,
        "v2_rungs_ms_p95": pct(rung_t[1:], 0.95) * 1e3,
        "v2_rung_count": len(frame["rungs"]),
        "v2_docids_present": all(len(r["docids"]) == len(r["positions"])
                                for r in frame["rungs"]),
    }


def bench_bridge(xsa, container, source, queries, budgets, max_len):
    src = SourceMap(source)
    rows = []
    for budget in budgets:
        times, complete = [], []
        for q in queries:
            pos = src.mm.find(q)
            if pos < 0:
                continue
            cmd = [xsa, "bridge", container, "--from-pos", str(pos),
                   "--exclude-doc", "0", "--corpus", source,
                   "--max-len", str(max_len), "--row-budget", str(budget)]
            t = time.monotonic()
            r = subprocess.run(_argv(cmd), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=600)
            times.append(time.monotonic() - t)
            if r.returncode != 0:
                rows.append({"budget": budget, "error": r.stderr[-200:].decode(
                    "utf-8", "replace")})
                continue
            try:
                out = json.loads(r.stdout.decode("utf-8", "replace")
                                 .strip().splitlines()[-1])
            except Exception:
                rows.append({"budget": budget, "unparsed": r.stdout[:200].decode(
                    "utf-8", "replace")})
                continue
            complete.append(bool(out.get("complete")))
            rows.append({"budget": budget, "keys": sorted(out),
                         "complete": out.get("complete"),
                         "found": out.get("found"), "L": out.get("L"),
                         "rows_examined": out.get("rows_examined")})
        if times:
            rows.append({"budget": budget, "summary": {
                "n": len(times),
                "p50_ms": statistics.median(times) * 1e3,
                "p95_ms": pct(times, 0.95) * 1e3,
                "max_ms": max(times) * 1e3,
                "complete_rate": (sum(complete) / len(complete)) if complete else None,
            }})
    src.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsa", default="/home/erikg/.cargo/bin/xsa-4527fc107c7f")
    ap.add_argument("--container",
                    default="/mnt/nvme2n1/erikg/sal-stride/stride10g/c10g-k6.sxi2")
    ap.add_argument("--source", default="/mnt/nvme2n1/erikg/pf-10gb.txt")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--depths", default="64,48,32,24,16,12")
    ap.add_argument("--budgets", default="8,32,128")
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = SourceMap(args.source)
    queries = []
    for i in range(args.n):
        off = 3_000_000 + i * 7919
        queries.append(src.slice(off, off + 64))
    src.close()
    depths = [int(x) for x in args.depths.split(",")]
    out = {"ladder": bench_ladder(args.xsa, args.container, args.source,
                                  queries, depths)}
    print(json.dumps({"ladder": out["ladder"]}, indent=2), flush=True)
    out["bridge"] = bench_bridge(args.xsa, args.container, args.source,
                                 queries[:6],
                                 [int(x) for x in args.budgets.split(",")],
                                 args.max_len)
    for row in out["bridge"]:
        print(json.dumps(row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
