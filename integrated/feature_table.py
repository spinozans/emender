"""Cartesian feature table for the gate/writer (A1/A2) from cached clusters.

Joins the answer-free fixtures with match-cluster features so a model can learn
"should this evidence be shown?" without re-querying the index. Labels are
computed from structure only (does external evidence exist at all); the
learned target (does opening help NLL) is joined later from scoring runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .clusters import ClusterCache, MatchClusterer
from .docs import DocMap


def build(fixtures: list[Path], out_path: Path, cache_root: Path, *,
          xsa: str, container: str, source: str, k_positions: int = 32,
          agree_bytes: int = 32) -> dict:
    clusterer = MatchClusterer(xsa, container, source,
                               k_positions=k_positions, agree_bytes=agree_bytes)
    cache = ClusterCache(cache_root)
    docs = DocMap(xsa, container)
    params = {"xsa": xsa, "container": container, "source": source,
              "k_positions": k_positions, "agree_bytes": agree_bytes,
              "block_before": 750, "block_after": 750}
    rows = []
    try:
        for fixture in fixtures:
            if not fixture.exists():
                continue
            for line in fixture.read_text().splitlines():
                rec = json.loads(line)
                query = bytes.fromhex(rec["query_hex"])
                record = cache.get_or_build(
                    query, params, lambda q=query: clusterer.record(q))
                summary = record["summary"]
                positions = record["match"]["positions"]
                docids = docs.doc_of(positions) if positions else {}
                own = rec.get("docid")
                external = [p for p in positions if docids.get(p) != own]
                own_docs = sorted({docids.get(p) for p in external
                                   if docids.get(p) is not None})
                rows.append({
                    "id": rec["id"],
                    "corpus": rec.get("corpus"),
                    "cut": rec.get("cut"),
                    "docid": own,
                    "query_hex": rec["query_hex"],
                    "features": {k: v for k, v in summary.items()
                                 if k != "clusters"},
                    "structure": {
                        "n_external_positions": len(external),
                        "n_external_documents": len(own_docs),
                        "has_self_position": any(docids.get(p) == own
                                                 for p in positions),
                    },
                    "cache_key": cache.key(query, params),
                })
    finally:
        clusterer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    stats = {
        "rows": len(rows),
        "with_external": sum(1 for r in rows
                             if r["structure"]["n_external_positions"] > 0),
        "with_external_docs_2plus": sum(
            1 for r in rows
            if r["structure"]["n_external_documents"] >= 2),
        "path": str(out_path),
    }
    print(f"[features] {stats}", flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", nargs="+", default=[
        "/mnt/nvme2n1/erikg/emend/integrated/fixtures/dev-in_index.jsonl",
        "/mnt/nvme2n1/erikg/emend/integrated/fixtures/dev-fresh.jsonl"])
    ap.add_argument("--out", default="/mnt/nvme2n1/erikg/emend/integrated/features/dev.jsonl")
    ap.add_argument("--cache", default="/mnt/nvme2n1/erikg/emend/integrated/cluster_cache/slice10g")
    ap.add_argument("--constants", default="integrated/constants.json")
    args = ap.parse_args()
    c = json.loads(Path(args.constants).read_text())
    build([Path(p) for p in args.fixtures], Path(args.out), Path(args.cache),
          xsa=c["xsa"], container=c["container"], source=c["source"],
          k_positions=c["k_positions"], agree_bytes=c["agree_bytes"])
