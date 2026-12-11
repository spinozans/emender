"""Positions-mode latency/yield benchmark for XSA containers.

Used to compare c10g-k6 with the 1/32 and 1/16 companions on identical
queries. Every returned offset is validated against the source bytes, so a
fast empty answer cannot look good.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from .blocks import SourceMap
from .xsa_client import LongestMatchServe


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, int(q * len(xs)) - 1)]


def run(xsa: str, container: str, source_path: str, queries: list[bytes],
        budgets, k: int, jobs: int) -> dict:
    source = SourceMap(source_path)
    out = {"container": container, "queries": len(queries), "k": k,
           "jobs": jobs, "budgets": {}}
    for budget in budgets:
        serve = LongestMatchServe(xsa, container, jobs=jobs, positions=True,
                                  k=k, positions_lf_budget=budget)
        times, counts, skips, valid, invalid = [], [], 0, 0, 0
        for q in queries:
            t0 = time.monotonic()
            m = serve.query(q)
            times.append(time.monotonic() - t0)
            counts.append(len(m.positions))
            if len(m.positions) < min(k, m.occurrences):
                skips += 1
            needle = q[m.qoff:m.qoff + m.mem_len]
            for p in m.positions:
                if source.slice(p, p + len(needle)) == needle:
                    valid += 1
                else:
                    invalid += 1
        serve.close()
        out["budgets"][str(budget)] = {
            "first_ms": times[0] * 1e3,
            "p50_ms": statistics.median(times[1:]) * 1e3 if len(times) > 1 else times[0] * 1e3,
            "p95_ms": pct(times[1:], 0.95) * 1e3 if len(times) > 1 else times[0] * 1e3,
            "p99_ms": pct(times[1:], 0.99) * 1e3 if len(times) > 1 else times[0] * 1e3,
            "max_ms": max(times) * 1e3,
            "mean_ms": statistics.mean(times) * 1e3,
            "skip_frames": skips,
            "positions_per_frame": statistics.mean(counts),
            "valid_offsets": valid,
            "invalid_offsets": invalid,
        }
        print(json.dumps({"budget": budget, **out["budgets"][str(budget)]}),
              flush=True)
    source.close()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--container", required=True)
    ap.add_argument("--source", default="/mnt/nvme2n1/erikg/pf-10gb.txt")
    ap.add_argument("--queries", type=int, default=96)
    ap.add_argument("--bytes", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--budgets", default="0,1,8,24,64")
    ap.add_argument("--out", type=Path,
                    default=Path("/mnt/nvme2n1/erikg/emend/integrated/receipts/positions.json"))
    args = ap.parse_args()
    src = SourceMap(args.source)
    queries = []
    for i in range(args.queries):
        off = 2_000_000 + i * 7919
        queries.append(src.slice(off, off + args.bytes))
    src.close()
    budgets = [int(x) for x in args.budgets.split(",") if x != ""]
    result = run(args.xsa, args.container, args.source, queries, budgets,
                 args.k, args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}", flush=True)
