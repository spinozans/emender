"""Extract memory_search queries from R2 traces and cache cluster features.

The gate must see the queries the agent actually issued, not a paraphrase
constructed afterward. This module extracts those queries from saved commands
and writes content-addressed cluster records for A0/A1/A2.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path

from .clusters import ClusterCache, MatchClusterer
from .memory_tool import query_variants


def extract_queries(command: str) -> list[str]:
    out = []
    for line in command.splitlines():
        if "memory_search" not in line:
            continue
        for chunk in line.split("memory_search")[1:]:
            chunk = re.split(r"[|;&><]", chunk, maxsplit=1)[0].strip()
            if not chunk:
                continue
            try:
                words = shlex.split(chunk)
            except ValueError:
                words = chunk.split()
            if words:
                out.append(" ".join(words))
    return out


def cache_traces(r2_dir: Path, runs_dir: Path, specs: list[tuple[str, str]],
                 out_path: Path, cache_root: Path,
                 xsa: str, k_positions: int = 32,
                 agree_bytes: int = 32) -> dict:
    index = str(r2_dir / "r2.sxi2")
    source = str(r2_dir / "corpus.bin")
    clusterer = MatchClusterer(xsa, index, source, k_positions=k_positions,
                               agree_bytes=agree_bytes)
    cache = ClusterCache(cache_root)
    params = {"xsa": xsa, "container": index, "source": source,
              "k_positions": k_positions, "agree_bytes": agree_bytes,
              "block_before": 750, "block_after": 750}
    rows = []
    try:
        for run_id, arm in specs:
            base = runs_dir / run_id / arm
            for path in sorted(base.glob("*/result.json")):
                result = json.loads(path.read_text())
                for step in result.get("steps", []):
                    command = step.get("command") or ""
                    for query in extract_queries(command):
                        for variant in query_variants(query):
                            vb = variant.encode("utf-8", errors="replace")
                            key = cache.key(vb, params)
                            record = cache.get_or_build(
                                vb, params,
                                lambda vb=vb: clusterer.record(vb))
                            rows.append({
                                "run_id": run_id, "arm": arm,
                                "task_id": result["task_id"],
                                "step": step["step"],
                                "query": query,
                                "variant": variant,
                                "cache_key": key,
                                "task_passed": result.get("verification",
                                                           {}).get("passed"),
                                "subgoals": result.get("verification", {}).get(
                                    "checks", {}),
                                "cluster_summary": {
                                    k: v for k, v in record["summary"].items()
                                    if k != "clusters"
                                },
                            })
    finally:
        clusterer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = {"rows": len(rows), "cache_files": len(list(cache_root.rglob("*.json"))),
               "out": str(out_path)}
    print(f"[query-trace] {summary}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", default="/mnt/nvme2n1/erikg/emend/integrated/r2")
    ap.add_argument("--runs", default="/mnt/nvme2n1/erikg/emend/integrated/r2_runs")
    ap.add_argument("--cache", default="/mnt/nvme2n1/erikg/emend/integrated/cluster_cache/r2")
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/cluster_cache/r2_queries.jsonl")
    ap.add_argument("--xsa", default="xsa-30380a30bc29")
    ap.add_argument("--run", action="append", required=True,
                    help="run_id:arm (repeatable)")
    args = ap.parse_args()
    specs = [tuple(x.rsplit(":", 1)) for x in args.run]
    cache_traces(Path(args.r2), Path(args.runs), specs, Path(args.out),
                 Path(args.cache), args.xsa)
